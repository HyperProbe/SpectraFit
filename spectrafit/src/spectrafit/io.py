"""Reading hyperspectral cubes from MATLAB .mat files and ENVI files.

Handles both MATLAB file versions (v5/v7 via scipy, v7.3 via h5py) and ENVI
(a binary file plus a .hdr text header, as used by the HELICOID database).
Finds the cube and its wavelengths automatically when possible, calibrates raw
counts with white/dark references, and crops and bins while reading, so a
2048×2048×127 cube never has to be held in memory at full resolution.

Internally a cube is always float32 with axes (T, H, W, B): time, rows,
columns, bands. A single image has T = 1.
"""

from __future__ import annotations

import glob
import copy
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import DataSettings
from .textdata import number_lists, read_text, two_columns

log = logging.getLogger(__name__)

HYPERPROBE_DEFAULT_WAVELENGTHS = np.arange(385.0, 1015.0 + 0.1, 5.0)  # 127 bands
PREFERRED_CUBE_NAMES = ("Ref_hyper", "cube", "hsi", "data", "img", "image", "I", "R")
WAVELENGTH_NAMES = ("wavelengths", "wavelength", "wl", "wls", "lambda", "lambdas", "Wavelengths", "Lambda", "WL")

MAT_NUMERIC = ("double", "single", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "logical")
"""Classes of MATLAB variables that can hold a cube, a reference or wavelengths."""

Progress = Optional[Callable[[float, str], None]]


# --------------------------------------------------------------------------- .mat access
class MatFile:
    """Uniform read access to variables of a v5 or v7.3 .mat file, in MATLAB axis order.

    A v5/v7 file can only be read one whole variable at a time. The variable read last is kept, so reading a cube
    block by block or frame by frame reads the file once.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"File not found: {self.path}")
        self._h5 = None
        self._v5: Optional[Dict[str, Tuple[int, ...]]] = None  # numeric variables of a v5/v7 file and their shapes
        self._last: Tuple[Optional[str], Optional[np.ndarray]] = (None, None)
        try:
            import h5py

            if h5py.is_hdf5(self.path):
                self._h5 = h5py.File(self.path, "r")
        except ImportError:  # pragma: no cover
            pass
        if self._h5 is None:
            from scipy.io import whosmat

            self._v5 = {k: tuple(s) for k, s, kind in whosmat(self.path) if kind in MAT_NUMERIC}

    def close(self) -> None:
        self._last = (None, None)
        if self._h5 is not None:
            self._h5.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def variables(self) -> Dict[str, Tuple[int, ...]]:
        """Numeric variables and their shapes (MATLAB order)."""
        out: Dict[str, Tuple[int, ...]] = {}
        if self._h5 is not None:
            import h5py

            def visit(name, obj):
                if isinstance(obj, h5py.Dataset) and obj.dtype.kind in "fiub" and "#" not in name:
                    out[name] = tuple(reversed(obj.shape))

            self._h5.visititems(visit)
        else:
            out.update(self._v5)
        return out

    def shape(self, name: str) -> Tuple[int, ...]:
        if self._h5 is not None:
            return tuple(reversed(self._h5[name].shape))
        return self._v5[name]

    def read(self, name: str, index: Optional[Tuple] = None) -> np.ndarray:
        """Read a variable (optionally a sub-block given as a tuple of slices in MATLAB order)."""
        if self._h5 is not None:
            ds = self._h5[name]
            if index is None:
                arr = ds[...]
            else:
                arr = ds[tuple(reversed(index))]
            return np.asarray(arr).transpose()
        if self._last[0] != name:
            from scipy.io import loadmat

            self._last = (None, None)  # free the previous variable first
            arr = np.asarray(loadmat(self.path, variable_names=[name])[name])
            if arr.dtype.kind not in "fiub":
                raise ValueError(f"{self.path.name}: variable '{name}' does not hold real numbers.")
            self._last = (name, arr)
        arr = self._last[1]
        return np.asarray(arr if index is None else arr[index])


# --------------------------------------------------------------------------- ENVI files
ENVI_DTYPES = {1: "u1", 2: "i2", 3: "i4", 4: "f4", 5: "f8", 12: "u2", 13: "u4", 14: "i8", 15: "u8"}


def envi_header_path(path: str | Path) -> Optional[Path]:
    """The .hdr belonging to `path` (which may be the header itself or the binary file), if any."""
    p = Path(path)
    if p.suffix.lower() == ".hdr":
        return p if p.is_file() else None
    if p.suffix.lower() == ".mat":
        return None
    for cand in (p.with_name(p.name + ".hdr"), p.with_suffix(".hdr"), p.with_name(p.name + ".HDR"), p.with_suffix(".HDR")):
        if cand.is_file():
            return cand
    return None


def is_envi(path: str | Path) -> bool:
    return envi_header_path(path) is not None


def read_envi_header(path: str | Path) -> Dict[str, str]:
    """Parse an ENVI header. Copes with Windows, Unix and old Mac line endings, and {multi-line} values."""
    text = Path(path).read_bytes().decode("latin-1").replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.strip() for ln in text.split("\n")]
    if not lines or not lines[0].upper().startswith("ENVI"):
        raise ValueError(f"{path} is not an ENVI header (it should start with 'ENVI').")
    out: Dict[str, str] = {}
    i = 1
    while i < len(lines):
        line = lines[i]
        i += 1
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if value.startswith("{") and "}" not in value:
            parts = [value]
            while i < len(lines) and "}" not in lines[i]:
                parts.append(lines[i])
                i += 1
            if i < len(lines):
                parts.append(lines[i])
                i += 1
            value = " ".join(parts)
        out[key.strip().lower()] = value
    return out


def _envi_list(value: str) -> List[str]:
    return [v.strip() for v in value.strip().strip("{}").split(",") if v.strip()]


class EnviFile:
    """Read access to an ENVI cube with the same interface as MatFile.

    The cube appears as variable 'cube' with axes (H, W, B) = (lines, samples, bands);
    the wavelengths from the header appear as variable 'wavelength'.
    """

    def __init__(self, path: str | Path):
        hdr = envi_header_path(path)
        if hdr is None:
            raise FileNotFoundError(f"No ENVI header (.hdr) found for {path}")
        self.header = h = read_envi_header(hdr)
        self.path = self._data_path(hdr)
        try:
            samples, lines, bands = int(h["samples"]), int(h["lines"]), int(h["bands"])
            dtype = np.dtype(ENVI_DTYPES[int(h.get("data type", "4"))])
        except KeyError as e:
            raise ValueError(f"{hdr.name}: missing or unsupported header entry {e}") from None
        dtype = dtype.newbyteorder(">" if int(h.get("byte order", "0")) == 1 else "<")
        offset = int(h.get("header offset", "0"))
        self.interleave = h.get("interleave", "bsq").strip().lower()
        shapes = {"bsq": (bands, lines, samples), "bil": (lines, bands, samples), "bip": (lines, samples, bands)}
        if self.interleave not in shapes:
            raise ValueError(f"{hdr.name}: unknown interleave '{self.interleave}'")
        expected = offset + int(np.prod(shapes[self.interleave])) * dtype.itemsize
        if self.path.stat().st_size != expected:
            raise ValueError(f"{self.path.name} has {self.path.stat().st_size} bytes, but its header describes "
                             f"{expected} ({lines}×{samples}×{bands}, {dtype.name}).")
        self._mm = np.memmap(self.path, dtype=dtype, mode="r", offset=offset, shape=shapes[self.interleave])
        self._shape = (lines, samples, bands)
        self.wavelengths = None
        if "wavelength" in h:
            wl = np.array([float(v) for v in _envi_list(h["wavelength"])])
            if wl.size == bands:
                if "micro" in h.get("wavelength units", "").lower() or wl.max() < 20:
                    wl = wl * 1000.0
                self.wavelengths = wl

    @staticmethod
    def _data_path(hdr: Path) -> Path:
        stem = hdr.name[:-len(hdr.suffix)]  # the extension is added to it, not exchanged: names may hold dots (scan.01)
        for ext in ("", ".raw", ".img", ".dat", ".bin", ".bil", ".bsq", ".bip"):
            for cand in (hdr.with_name(stem + ext), hdr.with_name(stem + ext.upper())):
                if cand.is_file():
                    return cand
        raise FileNotFoundError(f"Found {hdr.name} but not the data file next to it (expected '{stem}', or '{stem}' with "
                                "the extension .raw, .img, .dat, .bin, .bil, .bsq or .bip).")

    def close(self) -> None:
        self._mm = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def variables(self) -> Dict[str, Tuple[int, ...]]:
        out: Dict[str, Tuple[int, ...]] = {"cube": self._shape}
        if self.wavelengths is not None:
            out["wavelength"] = (self.wavelengths.size,)
        return out

    def shape(self, name: str) -> Tuple[int, ...]:
        return self.variables()[name]

    def read(self, name: str, index: Optional[Tuple] = None) -> np.ndarray:
        if name == "wavelength":
            return self.wavelengths.copy()
        r, c, b = index if index is not None else (slice(None),) * 3
        if self.interleave == "bil":
            return np.asarray(self._mm[r, b, c]).transpose(0, 2, 1)
        if self.interleave == "bip":
            return np.asarray(self._mm[r, c, b])
        return np.asarray(self._mm[b, r, c]).transpose(1, 2, 0)


def _with_suffix(folder: Path, suffix: str) -> List[Path]:
    """The files of a folder with this extension, in small or capital letters (Linux tells them apart)."""
    return sorted(f for f in folder.glob("*") if f.suffix.lower() == suffix and f.is_file())


def find_envi_references(path: str | Path) -> Tuple[Optional[str], Optional[str]]:
    """White and dark reference files stored next to an ENVI cube (HELICOID: whiteReference, darkReference)."""
    folder = Path(path).parent
    found = {"white": None, "dark": None}
    for hdr in _with_suffix(folder, ".hdr"):
        name = hdr.stem.lower()
        for kind in found:
            if found[kind] is None and name.startswith(kind) and "ref" in name:
                try:
                    EnviFile._data_path(hdr)
                    found[kind] = str(hdr)
                except FileNotFoundError:
                    pass
    return found["white"], found["dark"]


def recording_file(spec: str | Path) -> str:
    """The (first) file that a data setting stands for: a folder with one ENVI recording is chosen like the recording."""
    try:
        return resolve_files(str(spec))[0]
    except (OSError, ValueError):  # nothing there: loading it gives the message
        return str(spec)


def is_reference_of(spec: Optional[str], recording: str | Path) -> bool:
    """Is `spec` the white or dark reference stored next to this ENVI recording (its file or its folder)?"""
    if not spec or not recording:
        return False
    recording = recording_file(recording)
    if not is_envi(spec) or not is_envi(recording):
        return False
    return envi_header_path(spec).resolve() in [Path(r).resolve() for r in find_envi_references(recording) if r]


def open_data_file(path: str | Path):
    """MatFile for .mat files, EnviFile for ENVI (binary + .hdr)."""
    return EnviFile(path) if is_envi(path) else MatFile(path)


# --------------------------------------------------------------------------- result object
@dataclass
class HyperspectralData:
    cube: np.ndarray
    """Reflectance, float32, axes (T, H, W, B), after crop and binning."""
    wavelengths: np.ndarray
    original_shape: Tuple[int, int]
    """(H, W) before crop and binning."""
    crop: Tuple[int, int, int, int]
    """(row_start, row_stop, col_start, col_stop) actually used, original pixels."""
    binning: int
    files: List[str]
    variable: str
    axes: str
    frame_indices: List[int] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    settings: Optional[DataSettings] = None
    valid_pixels: Optional[np.ndarray] = None
    """(T, H, W) bool: pixels with a valid reflectance in every band."""
    invalid_bands: Optional[np.ndarray] = None
    """(T, H, W, B/8) one bit per band (np.packbits): the bands without a valid reflectance. None when there are none."""

    def valid_in(self, band_idx: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """(T, H, W) bool: pixels with a valid reflectance in all of these bands (default: in every band).
        None when nothing is known about it, i.e. every pixel counts as valid."""
        if band_idx is None or self.invalid_bands is None:
            return self.valid_pixels
        wanted = np.zeros(self.cube.shape[-1], bool)
        wanted[band_idx] = True
        return ~(self.invalid_bands & np.packbits(wanted)).any(axis=-1)

    @property
    def n_frames(self) -> int:
        return self.cube.shape[0]

    @property
    def frame_numbers(self) -> List[int]:
        """Number of every loaded frame in the original recording (counted from 0)."""
        return list(self.frame_indices) if len(self.frame_indices) == self.n_frames else list(range(self.n_frames))

    @property
    def shape(self) -> Tuple[int, int]:
        return self.cube.shape[1], self.cube.shape[2]

    def to_working(self, row: float, col: float) -> Tuple[float, float]:
        """Original pixel coordinates -> coordinates in the (cropped, binned) working image."""
        return (row - self.crop[0]) / self.binning, (col - self.crop[2]) / self.binning

    def to_original(self, row: float, col: float) -> Tuple[float, float]:
        return row * self.binning + self.crop[0], col * self.binning + self.crop[2]

    def rgb(self, bands=(630.0, 540.0, 460.0), frame: int = 0, gamma: float = 1 / 1.8) -> np.ndarray:
        """Colour preview from three bands (red, green, blue), 0–1.

        The three bands are stretched together (1–99.5 percentile of all of them), not each on its own:
        reflectance is already calibrated against white, so this keeps the true colours. Stretching each
        band separately would turn small differences in a flat image into strong colour casts.
        """
        idx = [int(np.argmin(np.abs(self.wavelengths - wl))) for wl in bands]
        rgb = self.cube[frame][:, :, idx].astype(np.float32)
        lo, hi = np.nanpercentile(rgb, [1, 99.5])
        return np.nan_to_num(np.clip((rgb - lo) / (hi - lo + 1e-12), 0, 1) ** gamma)


# --------------------------------------------------------------------------- helpers
def resolve_files(spec: str) -> List[str]:
    """A single file, a folder (all .mat inside) or a glob pattern; sorted in natural order."""
    if not spec:
        raise ValueError("No data file selected.")
    p = Path(spec).expanduser()
    if p.is_dir():
        files = [str(f) for f in _with_suffix(p, ".mat")]
        if not files:  # a folder holding one ENVI cube (HELICOID: raw + raw.hdr + white/dark references)
            cubes = [h for h in _with_suffix(p, ".hdr") if not h.stem.lower().startswith(("white", "dark"))]
            if len(cubes) == 1:
                files = [str(cubes[0])]
    elif p.exists():  # also a name with brackets, such as scan[1].mat
        files = [str(p)]
    elif any(ch in spec for ch in "*?["):
        files = ([str(f) for f in p.parent.glob(p.name)] if p.parent.is_dir() else glob.glob(str(p)))
    else:
        files = [str(p)]
    if not files:
        raise FileNotFoundError(f"No .mat or ENVI files found for '{spec}'")

    def natural(s):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

    return sorted(files, key=natural)


def find_cube_variable(variables: Dict[str, Tuple[int, ...]]) -> str:
    candidates = {k: s for k, s in variables.items() if len([d for d in s if d > 1]) >= 3}
    if not candidates:
        raise ValueError(
            "No 3D or 4D array found in the file. Variables: "
            + ", ".join(f"{k} {list(s)}" for k, s in variables.items())
        )
    for name in PREFERRED_CUBE_NAMES:
        if name in candidates:
            return name
    return max(candidates, key=lambda k: int(np.prod(candidates[k])))


def find_wavelength_variable(mat: MatFile, variables: Dict[str, Tuple[int, ...]], lengths: Sequence[int]):
    """Look for a vector of plausible wavelengths whose length matches one of the cube axes."""
    ordered = [n for n in WAVELENGTH_NAMES if n in variables] + [n for n in variables if n not in WAVELENGTH_NAMES]
    for name in ordered:
        shape = variables[name]
        if len([d for d in shape if d > 1]) != 1:
            continue
        n = max(shape)
        if n not in lengths or n < 3:
            continue
        try:
            v = np.asarray(mat.read(name), dtype=float).ravel()
        except ValueError:  # complex numbers: not wavelengths
            continue
        if name in WAVELENGTH_NAMES and 0.2 <= np.min(v) and np.max(v) <= 3.0:
            v = v * 1000.0  # micrometres
        if _plausible_wavelengths(v):
            return name, v
    return None, None


def _plausible_wavelengths(v: np.ndarray) -> bool:
    """200–3000 nm, steadily rising or steadily falling."""
    d = np.diff(v)
    return bool((np.all(d > 0) or np.all(d < 0)) and 200 <= np.min(v) and np.max(v) <= 3000)


def _read_wavelengths(path: str, lengths: Sequence[int]) -> np.ndarray:
    """A text file with one wavelength per band (nm)."""
    readings = [np.array(v, float) for v in number_lists(read_text(path))]
    fitting = [v for v in readings if v.size in lengths]
    steady = [v for v in fitting if v.size > 1 and _plausible_wavelengths(v)]
    if not fitting:
        found = f" It has {readings[0].size}." if readings and readings[0].size else ""
        raise ValueError(f"{Path(path).name}: expected {' or '.join(str(n) for n in dict.fromkeys(lengths))} wavelengths "
                         f"(nm), one per line or separated by commas.{found}")
    return (steady or fitting)[0]


def _unused_wavelengths_note(variables: Dict[str, Tuple[int, ...]], lengths: Sequence[int]) -> str:
    """Says why a variable that is named like wavelengths was not used ('' when there is none)."""
    for name in WAVELENGTH_NAMES:
        if name in variables:
            n = max(variables[name], default=0)
            why = (f"it has {n} values and the cube has no axis of that length" if n not in lengths
                   else "its values do not rise or fall steadily between 200 and 3000 nm")
            return f"Warning: the variable '{name}' was not used as wavelengths: {why}. "
    return ""


def detect_axes(shape: Tuple[int, ...], n_bands: Optional[int]) -> str:
    """Guess MATLAB axis order from the shape. Returns e.g. 'HWB' or 'HWBT'."""
    nd = len(shape)
    if nd not in (3, 4):
        raise ValueError(f"Expected a 3D (image) or 4D (time series) array, got shape {list(shape)}")
    if n_bands is None and list(shape).count(len(HYPERPROBE_DEFAULT_WAVELENGTHS)) == 1:
        n_bands = len(HYPERPROBE_DEFAULT_WAVELENGTHS)  # the HyperProbe camera: 127 bands
    if n_bands is not None and list(shape).count(n_bands) == 1:
        b = shape.index(n_bands)
    elif nd == 3:
        b = int(np.argmin(shape))
    else:
        b = 2  # default MATLAB layout H×W×B×T
    rest = [i for i in range(nd) if i != b]
    letters = [""] * nd
    letters[b] = "B"
    if nd == 3:
        letters[rest[0]], letters[rest[1]] = "H", "W"
    else:
        # H×W×B×T and B×H×W×T have time last, however long the recording is; with the bands last (T×H×W×B or
        # H×W×T×B) time is the shorter of the two axes it can be
        t = 3 if b in (0, 2) else min(rest, key=lambda i: shape[i])
        hw = [i for i in rest if i != t]
        letters[t] = "T"
        letters[hw[0]], letters[hw[1]] = "H", "W"
    return "".join(letters)


def _cube_axes(settings: DataSettings, mat, shape: Tuple[int, ...]) -> Optional[str]:
    """The axis order when it is known: given in the settings, or an ENVI file (read as rows, columns, bands)."""
    return settings.axes.upper() if settings.axes else ("HWB" if isinstance(mat, EnviFile) else None)


def _resolve_wavelengths(settings: DataSettings, mat: MatFile, variables, shape) -> Tuple[np.ndarray, List[str]]:
    notes: List[str] = []
    wl_spec = settings.wavelengths
    known = _cube_axes(settings, mat, shape)
    lengths = (shape[known.index("B")],) if known and "B" in known and len(known) == len(shape) else shape
    if isinstance(wl_spec, dict):
        start, step = float(wl_spec["start"]), float(wl_spec["step"])
        nb = lengths[0] if len(lengths) == 1 else shape[detect_axes(shape, None).index("B")]
        return start + step * np.arange(nb), notes
    if isinstance(wl_spec, (list, tuple)):
        return np.asarray(wl_spec, dtype=float), notes
    if isinstance(wl_spec, str) and wl_spec:
        if wl_spec.lower().endswith((".csv", ".txt")):
            return _read_wavelengths(wl_spec, lengths), notes
        if wl_spec not in variables:
            raise ValueError(f"Wavelength variable '{wl_spec}' not found. Available: {', '.join(variables)}")
        return np.asarray(mat.read(wl_spec), dtype=float).ravel(), notes
    name, wl = find_wavelength_variable(mat, variables, lengths)
    if wl is not None:
        notes.append(f"Wavelengths read from variable '{name}' ({wl[0]:g}–{wl[-1]:g} nm, {len(wl)} bands).")
        return wl, notes
    unused = _unused_wavelengths_note(variables, lengths)
    if len(HYPERPROBE_DEFAULT_WAVELENGTHS) in lengths:
        notes.append(unused + "No wavelength variable found; assuming 385–1015 nm in 5 nm steps (127 bands).")
        return HYPERPROBE_DEFAULT_WAVELENGTHS.copy(), notes
    raise ValueError(
        unused + "Could not find the wavelengths. Set them in the Data settings "
        "(first wavelength and step, or the name of the wavelength variable)."
    )


def _reference_variable(other: MatFile, spec: str, n_bands: int, kind: str) -> str:
    """The variable of a separate .mat file that holds the white or dark reference."""
    variables = other.variables()
    if len(variables) == 1:
        return next(iter(variables))
    fits = {k: s for k, s in variables.items() if n_bands in s}
    if len(fits) > 1:  # leave out the wavelengths stored next to it
        wl_name, _ = find_wavelength_variable(other, fits, [n_bands])
        fits = {k: s for k, s in fits.items() if k != wl_name and k not in WAVELENGTH_NAMES}
    named = [k for k in fits if kind in k.lower()] or [k for k in fits if k in PREFERRED_CUBE_NAMES]
    if len(fits) == 1 or len(named) == 1:
        return named[0] if len(named) == 1 else next(iter(fits))
    raise ValueError(f"{Path(spec).name}: cannot tell which variable is the {kind} reference with {n_bands} bands. "
                     "Variables: " + ", ".join(f"{k} {list(s)}" for k, s in variables.items()))


def _reference_array(spec: Optional[str], mat: MatFile, axes: str, n_bands: int, H: int, W: int,
                     kind: str = "white", notes: Optional[List[str]] = None) -> Optional[np.ndarray]:
    """White/dark reference as an array broadcastable to (H, W, B) — shape (h, w, B) with h, w ∈ {1, H}/{1, W}.

    A line stored as pixels × bands is laid along the image side it fits. When the image is square it could be either;
    it is then taken as one value per column, as line-scanning cameras record it, and `notes` says so."""
    if not spec:
        return None
    if spec.lower().endswith(".mat") or is_envi(spec):
        with open_data_file(spec) as other:
            var = "cube" if isinstance(other, EnviFile) else _reference_variable(other, spec, n_bands, kind)
            arr = np.asarray(other.read(var), dtype=np.float32)
    elif spec in mat.variables():
        arr = np.asarray(mat.read(spec), dtype=np.float32)
    else:
        raise ValueError(f"The {kind} reference '{spec}' is neither a variable of the data file "
                         f"({', '.join(mat.variables())}) nor a .mat or ENVI file that exists.")
    while arr.ndim > 3 and 1 in arr.shape:
        arr = np.squeeze(arr, axis=arr.shape.index(1))
    shape = arr.shape
    if n_bands not in shape:
        raise ValueError(f"Reference '{spec}' has shape {list(shape)}; none of its axes has {n_bands} bands.")
    if arr.ndim > 3:
        raise ValueError(f"Reference '{spec}' has shape {list(shape)}; use one image, one line or one spectrum.")
    b = len(shape) - 1 - list(reversed(shape)).index(n_bands) if shape.count(n_bands) > 1 else shape.index(n_bands)
    arr = np.moveaxis(arr, b, -1)

    def fits(a):
        return a.shape[0] in (1, H) and a.shape[1] in (1, W)

    if arr.ndim == 1:
        return arr.reshape(1, 1, -1)
    if arr.ndim == 2:  # a line of pixels (n, B), or one spectrum (1, B)
        n = arr.shape[0]
        if n == H == W and n > 1 and notes is not None:
            notes.append(f"The {kind} reference is one line of {n} pixels and the image is square: it was read as one value "
                         f"per column. If it holds one value per row, save it as {n}×1×{n_bands}.")
        arr = arr[:, None, :] if n == H and n != W else arr[None]
    else:
        # MATLAB references are stored like the cube, so with columns first (W before H) swap them to (H, W);
        # ENVI files are always read as (H, W). If only the other order fits the image, use that one.
        swapped = np.swapaxes(arr, 0, 1)
        columns_first = axes.index("W") < axes.index("H") and not is_envi(spec)
        first, second = (swapped, arr) if columns_first else (arr, swapped)
        arr = second if fits(second) and not fits(first) else first
    if not fits(arr):
        raise ValueError(f"The {kind} reference has {arr.shape[0]}×{arr.shape[1]} pixels (rows × columns), but the image has "
                         f"{H}×{W}. It must have the same size, or be a single line or a single spectrum.")
    return arr


def _bin2d(block: np.ndarray, b: int) -> np.ndarray:
    """Average b×b pixels, leaving out values that are not finite; block has axes (h, w, B) with h, w multiples of b."""
    if b == 1:
        return block
    h, w, nb = block.shape
    tiles = block.reshape(h // b, b, w // b, b, nb)
    finite = np.isfinite(tiles)
    if finite.all():
        return tiles.mean(axis=(1, 3))
    n = finite.sum(axis=(1, 3))
    return np.where(n > 0, np.where(finite, tiles, 0).sum(axis=(1, 3)) / np.maximum(n, 1), np.nan).astype(block.dtype)


# --------------------------------------------------------------------------- main entry
def inspect_file(path: str | Path) -> dict:
    """Quick look at a .mat or ENVI file for the GUI: variables, guessed cube, axes, wavelengths, references."""
    with open_data_file(path) as mat:
        variables = mat.variables()
        cube = find_cube_variable(variables)
        shape = variables[cube]
        envi = isinstance(mat, EnviFile)  # its header says which axis holds the bands
        name, wl = find_wavelength_variable(mat, variables, shape[2:] if envi else shape)
        n_bands = shape[2] if envi else len(wl) if wl is not None else (127 if 127 in shape else None)
        axes = "HWB" if envi else detect_axes(shape, n_bands)
    info = {"variables": variables, "cube": cube, "shape": shape, "axes": axes,
            "wavelength_variable": name, "n_bands": n_bands, "format": "ENVI" if is_envi(path) else "MATLAB",
            "white": None, "dark": None}
    if is_envi(path):
        info["white"], info["dark"] = find_envi_references(path)
    return info


def load_data(settings: DataSettings, progress: Progress = None) -> HyperspectralData:
    files = resolve_files(settings.file)
    binning = max(1, int(settings.binning))
    notes: List[str] = []

    # references found next to the data are used for this recording only: the settings stay as they are, so that
    # the next file of a batch looks for its own
    white_spec, dark_spec = settings.white_reference, settings.dark_reference
    if not settings.is_reflectance and not white_spec and is_envi(files[0]):
        white, dark = find_envi_references(files[0])
        if white:
            white_spec, dark_spec = white, dark_spec or dark
            notes.append(f"White/dark references found next to the data: {Path(white).name}"
                         + (f", {Path(dark).name}." if dark else " (no dark reference)."))
    elif not settings.is_reflectance and is_envi(files[0]) and is_envi(white_spec) and not is_reference_of(white_spec, files[0]):
        if find_envi_references(files[0])[0]:
            notes.append(f"Note: the white reference in the settings is used ({white_spec}), not the one next to the data.")
    with open_data_file(files[0]) as mat:
        variables = mat.variables()
        var = settings.variable or find_cube_variable(variables)
        if var not in variables:
            raise ValueError(f"Variable '{var}' not found. Available: {', '.join(variables)}")
        shape = variables[var]
        wavelengths, wl_notes = _resolve_wavelengths(settings, mat, variables, shape)
        notes += wl_notes
        axes = _cube_axes(settings, mat, shape) or detect_axes(shape, len(wavelengths))
        if sorted(axes) not in (sorted("HWB"), sorted("HWBT")) or len(axes) != len(shape):
            raise ValueError(f"Axis order '{axes}' does not fit an array with shape {list(shape)}")
        if shape[axes.index("B")] != len(wavelengths):
            raise ValueError(
                f"The cube has {shape[axes.index('B')]} bands but {len(wavelengths)} wavelengths were given."
            )
        if not settings.axes:
            notes.append(f"Array '{var}' {list(shape)} read with axis order {axes} (H rows, W columns, B bands, T time).")
        H, W = shape[axes.index("H")], shape[axes.index("W")]
        nB = len(wavelengths)
        white = dark = None
        if not settings.is_reflectance:
            white = _reference_array(white_spec, mat, axes, nB, H, W, "white", notes)
            dark = _reference_array(dark_spec, mat, axes, nB, H, W, "dark", notes)
            if white is None:
                raise ValueError("Raw data needs a white reference (variable name or .mat file).")

    # frames: either a T axis inside one file, or one file per frame
    n_t_in_file = shape[axes.index("T")] if "T" in axes else 1
    if len(files) > 1 and n_t_in_file > 1:
        raise ValueError("Several files each containing a time series are not supported; use one or the other.")
    total_frames = len(files) if len(files) > 1 else n_t_in_file
    frame_idx = list(range(total_frames))
    if settings.frames:
        fr = settings.frames
        frame_idx = [i for i in range(total_frames) if i == fr[0]] if len(fr) == 1 else frame_idx[slice(*fr)]
        if not frame_idx:
            raise ValueError(f"No frames selected by frames={settings.frames} (the data has {total_frames}).")

    r0, r1, c0, c1 = settings.crop if settings.crop else (0, H, 0, W)
    r0, c0 = max(0, int(r0)), max(0, int(c0))
    r1, c1 = min(H, int(r1)), min(W, int(c1))
    r1 = r0 + (r1 - r0) // binning * binning
    c1 = c0 + (c1 - c0) // binning * binning
    if r1 <= r0 or c1 <= c0:
        raise ValueError("Crop region is empty (or smaller than one bin).")

    offset = float(settings.normalisation_offset or 0.0)
    if offset:
        notes.append(f"Warning: an offset of {offset:g} is added to the reflectance before taking the log "
                     "(data.normalisation_offset, from an older settings file). This distorts the attenuation and "
                     "biases the concentrations; remove it unless you need to reproduce earlier results.")

    min_refl = settings.min_reflectance
    if min_refl is None:  # as in the research code: HELICOID (raw) 1e-2, Biopsy (reflectance) 1e-3
        min_refl = 1e-3 if settings.is_reflectance else 1e-2

    Hb, Wb = (r1 - r0) // binning, (c1 - c0) // binning
    out = np.empty((len(frame_idx), Hb, Wb, nB), dtype=np.float32)
    valid_pixels = np.ones(out.shape[:3], dtype=bool)
    bad_bands = np.zeros(nB, bool)
    invalid_bands = None  # made when the first value that is not finite turns up
    n_invalid = n_nonpositive = 0
    rows_per_block = binning * max(1, 64 // binning)  # about 64 rows (≈70 MB for 2048 columns × 127 bands)

    total_steps = len(frame_idx) * int(np.ceil((r1 - r0) / rows_per_block))
    step = 0
    order = [axes.index(a) for a in "HWB"] + ([axes.index("T")] if "T" in axes else [])

    def read_frame(mat, ti, t):
        nonlocal invalid_bands, n_invalid, n_nonpositive, step
        if len(files) > 1 and tuple(mat.variables().get(var, ())) != tuple(shape):
            raise ValueError(f"{Path(files[t]).name}: expected '{var}' with shape {list(shape)} as in {Path(files[0]).name}, "
                             f"found {list(mat.variables().get(var, ())) or 'no such variable'}.")
        for rb in range(r0, r1, rows_per_block):
            re_ = min(r1, rb + rows_per_block)
            index = []
            for a in axes:
                index.append({"H": slice(rb, re_), "W": slice(c0, c1), "B": slice(None),
                              "T": slice(t, t + 1) if len(files) == 1 else slice(None)}[a])
            block = np.transpose(mat.read(var, tuple(index)).astype(np.float32), order)
            if block.ndim == 4:
                block = block[..., 0]
            if not settings.is_reflectance:
                wsl = white[_ref_rows(white, rb, re_), _ref_cols(white, c0, c1)]
                dsl = dark[_ref_rows(dark, rb, re_), _ref_cols(dark, c0, c1)] if dark is not None else 0.0
                denom = wsl - dsl
                denom = np.where(np.abs(denom) < 1e-12, np.nan, denom)
                block = (block - dsl) / denom
            block = block + offset
            finite = np.isfinite(block)
            n_invalid += int(finite.size - np.count_nonzero(finite))
            rows = slice((rb - r0) // binning, (re_ - r0) // binning)
            if not finite.all():  # remember in which bands, so that only those inside the fit range count
                bad = ~finite.reshape(finite.shape[0] // binning, binning, Wb, binning, nB).all(axis=(1, 3))
                valid_pixels[ti, rows] = ~bad.any(axis=-1)
                bad_bands[:] |= bad.any(axis=(0, 1))
                if invalid_bands is None:
                    invalid_bands = np.zeros(out.shape[:3] + ((nB + 7) // 8,), np.uint8)
                invalid_bands[ti, rows] = np.packbits(bad, axis=-1)
            # average first and replace afterwards: replacing single noisy values would brighten dark pixels
            block = _bin2d(block, binning)
            positive = np.isfinite(block) & (block > 0)
            n_nonpositive += int(np.count_nonzero(np.isfinite(block) & ~positive))
            out[ti, rows] = np.where(positive, block, min_refl)
            step += 1
            if progress:
                progress(step / total_steps, f"Reading data ({step}/{total_steps})")

    if len(files) == 1:
        with open_data_file(files[0]) as mat:  # once for all frames
            for ti, t in enumerate(frame_idx):
                read_frame(mat, ti, t)
    else:
        for ti, t in enumerate(frame_idx):
            with open_data_file(files[t]) as mat:
                read_frame(mat, ti, t)

    if binning > 1:
        notes.append(f"Binned {binning}×{binning}: working image is {Hb}×{Wb} pixels.")
    if n_invalid:
        where = np.asarray(wavelengths, float)[bad_bands]
        bands = f"{where.min():g} nm" if where.size == 1 else f"{where.size} bands from {where.min():g} to {where.max():g} nm"
        notes.append(f"Warning: {n_invalid} non-finite reflectance values were replaced for display "
                     f"({bands}, in {int((~valid_pixels).sum())} working pixels). Such a pixel is excluded from fitting "
                     "and references when the band lies in the fit range.")
    if n_nonpositive:
        notes.append(f"{n_nonpositive} non-positive reflectance values replaced with {min_refl:g}.")
    if settings.is_reflectance:
        typical = float(np.nanmedian(out[0, ::max(1, Hb // 64), ::max(1, Wb // 64)]))
        if typical > 2.0:
            notes.append(f"Warning: the values (median {typical:.4g}) look like raw counts, not reflectance. "
                         "Set 'Values are' to raw counts and give white/dark references.")
    return HyperspectralData(
        cube=out, wavelengths=np.asarray(wavelengths, float), original_shape=(H, W),
        crop=(r0, r1, c0, c1), binning=binning, files=files, variable=var, axes=axes,
        frame_indices=frame_idx, notes=notes, settings=copy.deepcopy(settings), valid_pixels=valid_pixels,
        invalid_bands=invalid_bands,
    )


def _ref_rows(ref: np.ndarray, r0: int, r1: int):
    return slice(None) if ref.shape[0] == 1 else slice(r0, r1)


def _ref_cols(ref: np.ndarray, c0: int, c1: int):
    return slice(None) if ref.shape[1] == 1 else slice(c0, c1)


def read_spectrum_file(path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Two-column text/CSV file (wavelength_nm, value), with decimal points or decimal commas; header lines are skipped."""
    rows = two_columns(read_text(path).splitlines(), Path(path).name)
    if len(rows) < 2:
        raise ValueError(f"{path}: expected two numeric columns (wavelength, value)")
    a = np.array(rows)
    order = np.argsort(a[:, 0])
    return a[order, 0], a[order, 1]


def read_reference_spectrum(path: str | Path, wavelengths: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Read a reflectance reference from text, NumPy or MATLAB.

    Binary files may contain wavelength/value pairs or a spectrum vector. Bare
    vectors with one value per band of the loaded cube are on its wavelengths;
    others must be HyperProbe spectra of 385–1015 nm (127 bands) or 510–900 nm
    (79 bands).
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in (".npy", ".mat"):
        return read_spectrum_file(path)

    wl = None
    if suffix == ".npy":
        values = np.load(path, allow_pickle=False)
    else:
        with MatFile(path) as mat:
            variables = mat.variables()
            candidates = []
            for name, shape in variables.items():
                dims = [d for d in shape if d > 1]
                if name.rsplit("/", 1)[-1] in WAVELENGTH_NAMES:
                    continue
                if len(dims) == 1 or (len(dims) == 2 and 2 in dims):
                    candidates.append(name)
            preferred = ("reference_spectrum", "reference", "spectrum", "R_ref", "Rref", "ref", "Ref_hyper", "R")
            name = next((n for n in preferred if n in candidates), None)
            if name is None:
                if len(candidates) != 1:
                    raise ValueError(f"{path.name}: expected one reference spectrum; found "
                                     f"{', '.join(candidates) or 'no spectrum vectors or wavelength/value tables'}.")
                name = candidates[0]
            values = np.asarray(mat.read(name)).squeeze()
            if values.ndim == 1:
                _, wl = find_wavelength_variable(mat, variables, [values.size])

    values = np.asarray(values, dtype=float).squeeze()
    if values.ndim == 2 and 2 in values.shape:
        pairs = values if values.shape[1] == 2 else values.T
        wl, values = pairs[:, 0], pairs[:, 1]
    elif values.ndim != 1:
        raise ValueError(f"{path.name}: expected a spectrum vector or a two-column wavelength/value array.")
    if wl is None:
        if values.size == len(wavelengths):
            wl = np.asarray(wavelengths, dtype=float)
        elif values.size == HYPERPROBE_DEFAULT_WAVELENGTHS.size:
            wl = HYPERPROBE_DEFAULT_WAVELENGTHS.copy()
        elif values.size == 79:
            wl = np.arange(510.0, 900.0 + 0.1, 5.0)
        else:
            raise ValueError(f"{path.name}: reference has {values.size} values, but the cube has "
                             f"{len(wavelengths)} bands. Include wavelengths in the reference file, "
                             "or use a 127- or 79-band HyperProbe spectrum.")
    wl = np.asarray(wl, dtype=float).ravel()
    if wl.size != values.size or wl.size < 2 or not np.all(np.isfinite(wl)) or not np.all(np.isfinite(values)):
        raise ValueError(f"{path.name}: reference wavelengths and values must be finite, equal-length vectors.")
    order = np.argsort(wl)
    wl, values = wl[order], values[order]
    if np.any(np.diff(wl) <= 0):
        raise ValueError(f"{path.name}: reference wavelengths must be distinct.")
    return wl, values
