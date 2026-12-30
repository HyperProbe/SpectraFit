"""Run settings. One ``Config`` describes a complete analysis and is saved as YAML
next to every result, so any figure can be reproduced or the same settings
reused on other files.

All pixel coordinates in the config are (row, column) in the ORIGINAL image,
before cropping and binning, so a config stays valid when binning changes.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

DELTA_P1_MODEL = "delta_p1_reflectance"
LINEAR_SLOPE_MODEL = "linear_scattering_slope"
MODES = ("no_scattering", "fixed_b", "free_scattering", LINEAR_SLOPE_MODEL, DELTA_P1_MODEL)
REFERENCE_OFFSET_MODES = (LINEAR_SLOPE_MODEL, DELTA_P1_MODEL)
"""Models that can fit a constant offset (brightness) relative to a reference (model.reference_offset)."""
SLOPE_PATHLENGTH_MODES = ("delta_p1", "jacques")
"""Pathlengths of the linear scattering-slope model: its scattering term needs the PL and μa of the same tissue."""
MODE_LABELS = {
    "no_scattering": "Linear, no scattering",
    "fixed_b": "Linear, empirical scattering term with fixed b",
    "free_scattering": "Empirical scattering term, a and b free",
    LINEAR_SLOPE_MODEL: "Linear, change of scattering slope b (small changes)",
    DELTA_P1_MODEL: "δ-P1 reflectance (pathlength per pixel)",
}

PATHLENGTH_MODES = (
    "constant",
    "gray_matter_table",
    "table_file",
    "delta_p1",
    "jacques",
)
PATHLENGTH_LABELS = {
    "constant": "Constant (e.g. 1 = unitary pathlength)",
    "gray_matter_table": "Gray matter (fixed curve)",
    "table_file": "Table from my own file",
    "delta_p1": "δ-P1 model, tissue baseline",
    "jacques": "Jacques model, tissue baseline",
}
# Names used by the research code (scripts/plot_helicoid_molecular_maps.py --pathlength-mode)
PATHLENGTH_ALIASES = {
    "ones": "constant",
    "pathlength_from_wavelength": "gray_matter_table",
    "gray_matter_delta_p1": "delta_p1",
    "gray_matter_jacques": "jacques",
}
# Per-pixel two-pass pathlengths (removed in 0.2.0): their per-pixel μa and μs′ came from a first fit with
# a 1 cm pathlength and the empirical scattering term, so they had no physical meaning.
REMOVED_PATHLENGTH_MODES = ("delta_p1_pixelwise", "jacques_pixelwise",
                            "pixelwise_delta_p1_from_unitary", "pixelwise_jacques_from_unitary")
REFERENCE_TYPES = ("none", "pixel", "roi", "file", "frame")
REFERENCE_LABELS = {
    "none": "None (absolute, δ-P1 model only)",
    "pixel": "Single pixel",
    "roi": "Mean of a region",
    "file": "Spectrum from a file",
    "frame": "Earlier frame (time series)",
}


@dataclass
class DataSettings:
    file: str = ""
    """.mat file; ENVI file (data file or its .hdr, e.g. HELICOID 'raw'); a folder or glob pattern of .mat files
    (one per time frame); or a folder holding one ENVI cube."""
    variable: Optional[str] = None
    """Name of the cube inside the .mat file. Empty = detect automatically (prefers 'Ref_hyper')."""
    wavelengths: Optional[Any] = None
    """Empty = look for a wavelength variable in the file; else a variable name,
    a list of values, or {start: 385, step: 5}."""
    axes: Optional[str] = None
    """Axis order in MATLAB terms: letters H, W, B (bands) and T (time), e.g. 'HWB' or 'HWBT'.
    Empty = detect automatically."""
    is_reflectance: bool = True
    """True: values are already reflectance. False: raw counts, calibrate with white/dark."""
    white_reference: Optional[str] = None
    """Variable name in the same file, or another .mat or ENVI file (raw data only). For ENVI data, empty =
    use whiteReference/darkReference files next to the cube when they exist (HELICOID layout)."""
    dark_reference: Optional[str] = None
    normalisation_offset: Optional[float] = None
    """Added to the reflectance before taking the log. Empty or 0 = nothing is added (the default). Kept only
    so that settings files of earlier versions (which added 0.1 to raw data, as the HELICOID pipeline does)
    still run; any non-zero value distorts the attenuation and the run notes warn about it."""
    min_reflectance: Optional[float] = None
    """Zero or negative reflectance values are replaced by this, to avoid the log of zero.
    Empty = 0.01 for raw data (HELICOID pipeline), 0.001 for reflectance data (Biopsy pipeline)."""
    crop: Optional[List[int]] = None
    """[row_start, row_stop, col_start, col_stop] in original pixels."""
    binning: int = 1
    """Average n×n pixels. 4 turns a 2048×2048 image into 512×512."""
    frames: Optional[List[int]] = None
    """[start, stop] or [start, stop, step] for time series (stop is not included), or [k] for one frame. Empty = all."""


@dataclass
class ReferenceSettings:
    type: str = "pixel"
    pixel: Optional[List[int]] = None
    """[row, col] in original pixels."""
    roi: Optional[List[List[float]]] = None
    """Polygon vertices [[row, col], ...] in original pixels."""
    file: Optional[str] = None
    """Text wavelength/reflectance pairs, or a .npy/.mat reference spectrum."""
    frame: Optional[List[int]] = None
    """Reference frame(s) [k] or [start, stop] (mean) for type 'frame', or the frame
    the pixel/region is taken from for a time series."""


@dataclass
class ChromophoreSettings:
    names: List[str] = field(default_factory=lambda: ["HbO2", "HHb", "oxCCO", "redCCO", "water", "fat"])
    extra_files: List[str] = field(default_factory=list)
    """Additional chromophore files, used in addition to the built-in library."""
    baselines: Dict[str, float] = field(default_factory=dict)
    """Override the baseline (typical tissue) concentration of a chromophore."""
    calculated_baseline: bool = True
    """With a reference: calculate the HbO2 and HHb baselines from the reference spectrum (an absolute fit of the
    δ-P1 reflectance model, with the other chromophores at their baselines). Not used when `baselines` gives a value
    for HbO2 or HHb. Settings files that name a model but not this setting (written before it existed) are read
    with it off."""


@dataclass
class SpectralSettings:
    range: List[float] = field(default_factory=lambda: [530.0, 750.0])
    exclude: List[List[float]] = field(default_factory=list)
    """Wavelength intervals to leave out, e.g. [[600, 610]]."""


@dataclass
class ScatteringReference:
    method: str = "grid"
    """'grid' = estimate a0, b0 of the reference by grid search (as in the paper code); 'manual' = use a0, b0 below."""
    a0: float = 0.0
    b0: float = 1.0
    a_steps: int = 3
    b_steps: int = 25
    grid_binning: int = 8
    """Extra subsampling of the image during the grid search (speed)."""


@dataclass
class ModelSettings:
    mode: str = DELTA_P1_MODEL
    fixed_b: float = 1.0
    """Scattering power used in 'fixed_b' mode (same for reference and pixels; Δa is fitted)."""
    reference_scattering: ScatteringReference = field(default_factory=ScatteringReference)
    a_max: float = 100.0
    b_max: float = 5.0
    scattering_scale: Optional[float] = None
    """Factor s in front of the empirical scattering term of the Beer–Lambert models. Empty = 1/(1 − g) with the
    tissue anisotropy g (pathlength.tissue.g), so the whole program uses one anisotropy; with the default g = 0.9
    this is 10, as in the paper code. A number overrides it (settings files of earlier versions store 10)."""
    lambda0: float = 500.0
    """Reference wavelength (nm) of the power law a·(λ/λ0)^-b."""
    absolute_offset: bool = True
    """Absolute mode (no reference): fit a wavelength-independent offset G."""
    reference_offset: bool = True
    """With a reference, δ-P1 reflectance and linear scattering-slope models: also fit a wavelength-independent
    offset G per pixel. It absorbs brightness differences between pixel and reference (uneven illumination, tissue
    height or tilt), which change ΔA by the same amount at every wavelength.
    Settings files that name a model but not this setting (written before it existed) are read with it off."""
    offset_max: float = 0.1
    """Limit of that offset, |G| ≤ offset_max, in attenuation units (0.1 ≈ 10 % brightness)."""
    fix_scattering_amplitude: bool = True
    """δ-P1 reflectance model: hold the scattering amplitude a (μs′ at λ0) at the tissue value
    (pathlength.tissue). Reflectance alone only fixes the ratio μs′/μa, so the model needs one anchor
    for the absolute scale: this, or held_chromophores."""
    held_chromophores: List[str] = field(default_factory=list)
    """δ-P1 reflectance and linear scattering-slope models: chromophores held at their baseline concentration instead of fitted
    (e.g. [water] with a fit range reaching ~970 nm, as an anchor for the absolute scale)."""


@dataclass
class TissueSettings:
    """Baseline tissue optics: μs′ = a·(λ/500 nm)^−b in cm⁻¹, anisotropy g, refractive index n.
    Used by the δ-P1 pathlength model and the δ-P1 reflectance model; the Jacques model uses a and b only (each of its
    parameter sets was fitted for its own g and n)."""
    a: float = 40.8
    b: float = 3.089
    g: float = 0.9
    """Anisotropy. Also sets the scattering factor 1/(1 − g) of the Beer–Lambert models (model.scattering_scale)."""
    n: float = 1.36


@dataclass
class PathlengthSettings:
    mode: str = "delta_p1"
    constant: float = 1.0
    file: Optional[str] = None
    """Two-column file wavelength_nm, pathlength_cm (mode 'table_file')."""
    tissue: TissueSettings = field(default_factory=TissueSettings)
    jacques_tissue: str = "gray matter"
    """Parameter set of the Jacques model: 'gray matter', 'tumor', 'blood vessel' or 'general'. 'blood vessel' is
    meant for blood-like optics (μs′/μa ≈ 0.3–30); the run notes warn outside that range."""


@dataclass
class SolverSettings:
    method: str = "fast"
    """'fast' = vectorised solver for the whole image; 'exact' = scipy least_squares pixel by pixel
    (as in the paper code; slow, for checking small regions)."""
    b_step: float = 0.05
    """Grid step for the scattering power b before local refinement (free scattering, fast solver)."""
    max_iterations: int = 100
    """δ-P1 reflectance model, fast solver: iteration limit per pixel (pixels stop as soon as they converge)."""
    chunk_size: int = 20000
    cores: Optional[int] = None
    """Processor cores used for fitting. Empty or 0 = all but one (keeps the computer usable); 1 = no parallel work."""


@dataclass
class MaskSettings:
    min_reflectance: Optional[float] = None
    max_reflectance: Optional[float] = None
    """Exclude pixels whose mean reflectance in the fit range is outside these limits
    (dark background, specular highlights)."""
    polygons: List[List[List[float]]] = field(default_factory=list)
    """Fit only inside these polygons ([[row, col], ...] in original pixels). Empty = whole image."""


@dataclass
class OutputSettings:
    folder: str = "spectrafit_results"
    formats: List[str] = field(default_factory=lambda: ["npz", "tiff", "mat"])


@dataclass
class Config:
    data: DataSettings = field(default_factory=DataSettings)
    reference: ReferenceSettings = field(default_factory=ReferenceSettings)
    chromophores: ChromophoreSettings = field(default_factory=ChromophoreSettings)
    spectral: SpectralSettings = field(default_factory=SpectralSettings)
    model: ModelSettings = field(default_factory=ModelSettings)
    pathlength: PathlengthSettings = field(default_factory=PathlengthSettings)
    solver: SolverSettings = field(default_factory=SolverSettings)
    mask: MaskSettings = field(default_factory=MaskSettings)
    output: OutputSettings = field(default_factory=OutputSettings)

    def scattering_scale(self) -> float:
        """Factor s of the Beer–Lambert scattering term: model.scattering_scale if set, else 1/(1 − g)."""
        s = self.model.scattering_scale
        return float(s) if s else 1.0 / (1.0 - float(self.pathlength.tissue.g))

    # ------------------------------------------------------------------ I/O
    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            fh.write("# SpectraFit settings. Edit and run with:  spectrafit run <this file>\n")
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False, allow_unicode=True)
        return path

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        cfg = _from_dict(cls, d or {})
        model = (d or {}).get("model") or {}
        if "mode" in model and "reference_offset" not in model:
            cfg.model.reference_offset = False  # older settings file: keep reproducing its results
        if "mode" in model and "calculated_baseline" not in ((d or {}).get("chromophores") or {}):
            cfg.chromophores.calculated_baseline = False  # likewise
        cfg.validate()
        return cfg

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        with Path(path).open("r", encoding="utf-8") as fh:
            try:
                d = yaml.safe_load(fh) or {}
            except yaml.YAMLError as e:
                raise ValueError(f"{Path(path).name} is not a valid settings file: {e}") from None
        if not isinstance(d, dict):
            raise ValueError(f"{Path(path).name} is not a SpectraFit settings file.")
        cfg = cls.from_dict(d)
        # relative paths in a config file are relative to the config file
        base = Path(path).resolve().parent
        cfg.resolve_paths(base)
        return cfg

    def resolve_paths(self, base: Path) -> None:
        def fix(p):
            if not p:
                return p
            q = Path(p.replace("\\", "/")).expanduser()
            return str(q if q.is_absolute() else (base / q))

        self.data.file = fix(self.data.file)
        for attr in ("white_reference", "dark_reference"):
            v = getattr(self.data, attr)
            candidate = Path(fix(v)) if v else None
            if v and (v.lower().endswith((".mat", ".hdr")) or "/" in v or "\\" in v
                      or candidate.is_file() or candidate.with_name(candidate.name + ".hdr").is_file()):
                setattr(self.data, attr, fix(v))
        if isinstance(self.data.wavelengths, str) and self.data.wavelengths.lower().endswith((".csv", ".txt")):
            self.data.wavelengths = fix(self.data.wavelengths)
        def nearby(p):
            """A file that is not at its saved place (settings from another computer) is looked for by name next to
            the settings file and in its 'chromophores' folder."""
            q = fix(p)
            if not q or Path(q).is_file():
                return q
            name = Path(p.replace("\\", "/")).name
            return next((str(c) for c in (base / name, base / "chromophores" / name) if c.is_file()), q)

        self.reference.file = nearby(self.reference.file)
        self.pathlength.file = nearby(self.pathlength.file)
        self.chromophores.extra_files = [nearby(f) for f in self.chromophores.extra_files]
        self.output.folder = fix(self.output.folder)

    def validate(self) -> None:
        self.pathlength.mode = PATHLENGTH_ALIASES.get(self.pathlength.mode, self.pathlength.mode)
        _check(self.pathlength.mode not in REMOVED_PATHLENGTH_MODES,
               f"pathlength.mode '{self.pathlength.mode}' (per-pixel pathlength in two passes) was removed in "
               f"SpectraFit 0.2.0. For a pathlength per pixel use  model.mode: {DELTA_P1_MODEL}  (the δ-P1 "
               "reflectance model); otherwise choose one of " + ", ".join(PATHLENGTH_MODES) + ".")
        _check(self.model.mode in MODES, f"model.mode must be one of {MODES}")
        _check(self.pathlength.mode in PATHLENGTH_MODES, f"pathlength.mode must be one of {PATHLENGTH_MODES}")
        _check(self.reference.type in REFERENCE_TYPES, f"reference.type must be one of {REFERENCE_TYPES}")
        _check(self.solver.method in ("fast", "exact"), "solver.method must be 'fast' or 'exact'")
        _check(self.model.reference_scattering.method in ("grid", "manual"),
               "model.reference_scattering.method must be 'grid' or 'manual'")
        _check(len(self.spectral.range) == 2 and self.spectral.range[0] < self.spectral.range[1],
               "spectral.range must be [min_nm, max_nm]")
        _check(int(self.data.binning) >= 1, "data.binning must be 1 or larger")
        _check(len(self.chromophores.names) + len(self.chromophores.extra_files) > 0,
               "select at least one chromophore")
        if self.data.crop is not None:
            _check(len(self.data.crop) == 4, "data.crop must be [row_start, row_stop, col_start, col_stop]")
        if self.pathlength.mode == "table_file" and self.model.mode != DELTA_P1_MODEL:
            _check(bool(self.pathlength.file), "pathlength.file is required for mode 'table_file'")
        fr = self.data.frames
        _check(not fr or (len(fr) <= 3 and (len(fr) != 1 or fr[0] is not None) and (len(fr) < 3 or fr[2] != 0)),
               "data.frames must be [start, stop], [start, stop, step] with a step other than 0, or [k] for one frame")
        for name, value in (("model.offset_max", self.model.offset_max), ("model.lambda0", self.model.lambda0),
                            ("model.a_max", self.model.a_max), ("model.b_max", self.model.b_max),
                            ("solver.b_step", self.solver.b_step), ("data.min_reflectance", self.data.min_reflectance)):
            _check(value is None or 0 < value < math.inf, f"{name} must be a positive number")
        _check(self.solver.chunk_size >= 1, "solver.chunk_size must be 1 or larger")
        if self.model.mode == DELTA_P1_MODEL or self.pathlength.mode in SLOPE_PATHLENGTH_MODES:
            _check(0 < self.pathlength.tissue.a < math.inf, "pathlength.tissue.a (μs′ at 500 nm) must be positive")
        if self.model.mode == DELTA_P1_MODEL or self.pathlength.mode == "delta_p1":
            _check(1.0 <= self.pathlength.tissue.n <= 2.0, "pathlength.tissue.n (refractive index) must be between 1 and 2")
        if self.model.mode == LINEAR_SLOPE_MODEL:
            _check(self.pathlength.mode in SLOPE_PATHLENGTH_MODES,
                   "The linear scattering-slope model needs a pathlength computed from the baseline tissue: choose the "
                   "δ-P1 model (recommended) or the Jacques model (pathlength.mode: delta_p1 or jacques).")
            _check(isinstance(self.model.held_chromophores, list),
                   "model.held_chromophores must be a list of chromophore names")
        _check(int(self.solver.max_iterations) >= 1, "solver.max_iterations must be 1 or larger")
        _check(0.0 <= self.pathlength.tissue.g < 1.0, "pathlength.tissue.g (anisotropy) must be in [0, 1)")
        _check(self.model.scattering_scale is None or self.model.scattering_scale > 0,
               "model.scattering_scale must be positive, or empty for 1/(1 − g)")
        _check(self.reference.type != "none" or self.model.mode == DELTA_P1_MODEL,
               "Fitting without a reference (absolute attenuation) is only available with the δ-P1 reflectance "
               f"model (model.mode: {DELTA_P1_MODEL}). The Beer–Lambert models describe changes relative to a "
               "reference: their pathlength is the differential pathlength ∂A/∂μa, which does not describe the "
               "absolute attenuation. Choose a reference, or the δ-P1 reflectance model.")
        if self.model.mode == DELTA_P1_MODEL:
            _check(isinstance(self.model.held_chromophores, list),
                   "model.held_chromophores must be a list of chromophore names")
            _check(self.model.fix_scattering_amplitude or bool(self.model.held_chromophores),
                   "The δ-P1 reflectance model needs an anchor for the absolute scale: reflectance only fixes the "
                   "ratio μs′/μa. Set model.fix_scattering_amplitude: true, or hold at least one chromophore at its "
                   "baseline (model.held_chromophores, e.g. [water] with a fit range reaching ~970 nm).")


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


_SECTIONS = {"DataSettings": "data", "ReferenceSettings": "reference", "ChromophoreSettings": "chromophores",
             "SpectralSettings": "spectral", "ModelSettings": "model", "ScatteringReference": "model.reference_scattering",
             "PathlengthSettings": "pathlength", "TissueSettings": "pathlength.tissue", "SolverSettings": "solver",
             "MaskSettings": "mask", "OutputSettings": "output"}


def _is_list(value, depth: int) -> bool:
    """A list of numbers (depth 1), a list of such lists (depth 2), …; depth 0: anything."""
    return depth == 0 or (isinstance(value, (list, tuple)) and all(_is_list(v, depth - 1) for v in value))


def _numbers(value, kind: str, where: str):
    """Numbers written as text (YAML reads 1e-1 as text) → numbers, also inside lists and dictionaries."""
    if isinstance(value, (list, tuple)):
        return [_numbers(v, kind, where) for v in value]
    if isinstance(value, dict):
        return {k: _numbers(v, kind, where) for k, v in value.items()}
    if value is None:
        return value
    try:
        if isinstance(value, bool):  # YAML also reads yes, no, on and off as true or false
            raise ValueError
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{where} must be a number, not '{value}'.") from None
    if math.isnan(x):
        raise ValueError(f"{where} must be a number, not '{value}'.")
    if kind == "float":
        return x
    if math.isinf(x) or x != int(x):
        raise ValueError(f"{where} must be a whole number, not '{value}'.")
    return int(x)


def _from_dict(cls, d: dict):
    kwargs = {}
    names = {f.name: f for f in fields(cls)}
    section = _SECTIONS.get(cls.__name__, "")
    if not isinstance(d, dict):
        raise ValueError(f"The section '{section}' of the settings file must hold settings (name: value), not '{d}'.")
    unknown = set(d) - set(names)
    if unknown:
        raise ValueError(f"Unknown setting(s) in section '{cls.__name__}': {', '.join(sorted(map(str, unknown)))}")
    for name, f in names.items():
        if name not in d:
            continue
        value = d[name]
        kind = str(f.type)
        default = f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default  # type: ignore
        if value is None and not kind.startswith("Optional"):
            continue  # an empty section or setting: the default
        where = f"{section}.{name}" if section else name
        if is_dataclass(default):
            value = _from_dict(type(default), value)
        elif "float" in kind or "int" in kind:
            depth = kind.count("List[")  # e.g. 2 for spectral.exclude
            if value is not None and not _is_list(value, depth):
                raise ValueError(f"{where} must be a list{' of lists' * (depth - 1)}, such as "
                                 f"{'[' * depth}…{']' * depth}, not '{value}'.")
            value = _numbers(value, "float" if "float" in kind else "int", where)
        elif kind == "List[str]" and isinstance(value, str):
            value = [value]
        kwargs[name] = value
    return cls(**kwargs)
