"""Run a complete analysis from a Config: load, reference, fit, derived maps, export."""

from __future__ import annotations

import json
import logging
import re
import time
from concurrent.futures import as_completed
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from . import __version__
from .chromophores import (ChromophoreLibrary, absorption_matrix, collinearity_report, common_range,
                           match_names, read_chromophore_file)
from . import dp1
from .config import DELTA_P1_MODEL, Config
from .io import HyperspectralData, load_data
from .model import DP1_A_MIN, Problem, fit
from .parallel import resolve_cores, start_pool
from .pathlength import global_pathlength, jacques_validity_note, tissue_mu_a
from .preprocess import Reference, attenuation, build_mask, build_reference, select_wavelengths

log = logging.getLogger(__name__)
Progress = Optional[Callable[[float, str], None]]


class Cancelled(Exception):
    pass


@dataclass
class Results:
    config: Config
    maps: Dict[str, np.ndarray]
    """Every map has shape (T, H, W); NaN where not fitted."""
    labels: Dict[str, str]
    wavelengths: np.ndarray
    """Wavelengths used in the fit."""
    band_idx: np.ndarray
    chromophores: List[str]
    M: np.ndarray
    pathlength: np.ndarray
    """(W_fit,) shared by all pixels, or (T, H, W, W_fit) per pixel for the δ-P1 reflectance model
    (NaN where a pixel was not fitted)."""
    problem: Problem
    reference: Reference
    a0: float = 0.0
    b0: float = 0.0
    collinearity: dict = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    timing_s: float = 0.0
    grid: Optional[dict] = None

    @property
    def absolute(self) -> bool:
        return self.problem.absolute

    def pixel_fit(self, data: HyperspectralData, frame: int, row: int, col: int) -> Optional[dict]:
        """Measured and modelled attenuation of one pixel, with each component, for the inspector."""
        T, H, W = next(iter(self.maps.values())).shape
        if not (0 <= frame < T and 0 <= row < H and 0 <= col < W):
            return None
        y = attenuation(data, self.reference, self.band_idx, slice(frame, frame + 1))[0, row, col].astype(float)
        names = self.problem.linear_names()
        beta = np.array([self.maps[n][frame, row, col] for n in names])
        if not np.all(np.isfinite(beta)):
            return {"wavelengths": self.wavelengths, "measured": y, "fitted": None, "components": {}}
        PL = self.pathlength if self.pathlength.ndim == 1 else self.pathlength[frame, row, col]
        b = self.maps["b"][frame, row, col] if "b" in self.maps and self.problem.fits_b else None
        fitted = self.problem.predict(beta[None], PL, b)[0]
        p = self.problem
        if p.is_dp1:
            return {"wavelengths": self.wavelengths, "measured": y, "fitted": fitted,
                    "components": _dp1_components(p, beta, b, fitted, self.chromophores),
                    "residual_rms": float(self.maps["residual_rms"][frame, row, col])}
        comps = {}
        for k, n in enumerate(self.chromophores):
            comps[n] = PL * self.M[:, k] * beta[k]
        if p.is_slope:
            comps["scattering"] = p.design(PL)[:, p.K] * beta[p.K]
        elif p.has_scatter:
            bb = p.fixed_b if p.mode == "fixed_b" else b
            term = p.scattering_scale * beta[p.K] * p.power(bb)  # not multiplied by PL (absorption only)
            if p.mode == "free_scattering" and not p.absolute:
                term = term - p.scattering_scale * p.a0 * p.power(p.b0)
            comps["empirical background"] = term
        if p.has_offset:
            comps["offset"] = np.full_like(y, beta[-1])
        return {"wavelengths": self.wavelengths, "measured": y, "fitted": fitted, "components": comps,
                "residual_rms": float(self.maps["residual_rms"][frame, row, col])}

    # ------------------------------------------------------------------ export
    def save(self, folder: str | Path | None = None, formats=None) -> List[Path]:
        folder = Path(folder or self.config.output.folder)
        folder.mkdir(parents=True, exist_ok=True)
        formats = formats or self.config.output.formats
        written: List[Path] = []
        safe = {k: _safe_name(k) for k in self.maps}
        written.append(self.config.save(folder / "settings.yaml"))
        meta = {
            "spectrafit_version": __version__,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mode": self.problem.mode,
            "absolute": self.absolute,
            "chromophores": self.chromophores,
            "fit_wavelengths_nm": self.wavelengths.tolist(),
            "reference": self.reference.description,
            "reference_scattering_a0_b0": [self.a0, self.b0],
            "pathlength": ("per pixel, from the δ-P1 reflectance model (pathlength_used.csv: mean over pixels)"
                           if self.problem.is_dp1 else self.config.pathlength.mode),
            "collinearity": self.collinearity,
            "notes": self.notes,
            "maps": {safe[k]: self.labels.get(k, k) for k in self.maps},
            "run_time_s": round(self.timing_s, 2),
        }
        p = folder / "fit_info.json"
        p.write_text(json.dumps(meta, indent=2, default=_json_default), encoding="utf-8")
        written.append(p)
        pl = self.pathlength if self.pathlength.ndim == 1 else np.nanmean(
            self.pathlength.reshape(-1, self.pathlength.shape[-1]), axis=0)
        p = folder / "pathlength_used.csv"
        np.savetxt(p, np.column_stack([self.wavelengths, pl]), delimiter=",",
                   header="wavelength_nm,pathlength_cm" + ("" if self.pathlength.ndim == 1 else " (mean over fitted pixels)"),
                   comments="")
        written.append(p)
        written.append(self._summary_csv(folder / "summary.csv"))
        if "npz" in formats:
            p = folder / "results.npz"
            np.savez_compressed(p, wavelengths=self.wavelengths, **{safe[k]: v for k, v in self.maps.items()})
            written.append(p)
        if "mat" in formats:
            from scipy.io import savemat

            p = folder / "results.mat"
            savemat(p, {"wavelengths": self.wavelengths,
                        **{safe[k]: np.moveaxis(v, 0, -1) if v.shape[0] > 1 else v[0] for k, v in self.maps.items()}},
                    do_compression=True)
            written.append(p)
        if "tiff" in formats:
            import tifffile

            tdir = folder / "tiff"
            tdir.mkdir(exist_ok=True)
            for k, v in self.maps.items():
                p = tdir / f"{safe[k]}.tif"
                # Three/four time frames must not trigger TIFF's RGB/RGBA
                # heuristic. Every map is scalar, with an optional time axis.
                tifffile.imwrite(p, (v[0] if v.shape[0] == 1 else v).astype(np.float32),
                                 photometric="minisblack", metadata={"axes": "TYX" if v.shape[0] > 1 else "YX"})
                written.append(p)
        return written

    def _summary_csv(self, path: Path) -> Path:
        lines = ["map,label,frame,mean,std,median,p05,p95,n_pixels"]
        for k, v in self.maps.items():
            if v.dtype == bool:
                continue
            for t in range(v.shape[0]):
                x = v[t][np.isfinite(v[t])]
                if x.size == 0:
                    continue
                q = np.percentile(x, [5, 50, 95])
                lines.append(f"{k},\"{self.labels.get(k, k)}\",{t},{x.mean():.6g},{x.std():.6g},"
                             f"{q[1]:.6g},{q[0]:.6g},{q[2]:.6g},{x.size}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path


def _safe_name(k: str) -> str:
    s = re.sub(r"\W", "_", k)
    return s if s and not s[0].isdigit() else f"m_{s}"


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ---------------------------------------------------------------------- run
def run(cfg: Config, data: Optional[HyperspectralData] = None, progress: Progress = None,
        should_stop: Optional[Callable[[], bool]] = None) -> Results:
    t_start = time.time()

    def report(frac, msg):
        if should_stop and should_stop():
            raise Cancelled("Stopped by user")
        if progress:
            progress(float(np.clip(frac, 0, 1)), msg)

    import multiprocessing

    if getattr(multiprocessing.current_process(), "_inheriting", False):
        # We are inside a worker process that is still starting up: it is re-running the user's
        # script because the script lacks the  if __name__ == "__main__":  guard. Stop at once,
        # so the analysis is not repeated in every worker; the main process then uses one core.
        raise RuntimeError('SpectraFit: put the code of your script under  if __name__ == "__main__":')
    cfg.validate()
    if data is None:
        data = load_data(cfg.data, progress=lambda f, m: report(0.15 * f, m))
    elif data.settings is not None and cfg.data != data.settings:
        raise ValueError("Data settings have changed. Press 'Load data' before running the fit.")

    # Several cores only pay off for the non-linear fits: starting the workers takes a second or two,
    # while the linear models finish in about a second on one core.
    n_cores = resolve_cores(cfg.solver.cores)
    heavy = cfg.model.mode in ("free_scattering", DELTA_P1_MODEL) or cfg.solver.method == "exact"
    n_pixels = int(np.prod(data.cube.shape[:3]))
    pool, pool_note = None, None
    if heavy and n_cores > 1 and n_pixels >= 4000:
        report(0.16, f"Starting {n_cores} worker processes")
        try:
            pool = start_pool(n_cores)
            pool_note = f"Fitted on {n_cores} processor cores."
        except Exception:  # e.g. called from a script without the  if __name__ == "__main__":  guard
            log.warning("Could not start worker processes; fitting on one core.", exc_info=True)
            pool_note = ("Could not start worker processes, so one core was used. When calling SpectraFit "
                         "from your own Python script, put the code under  if __name__ == \"__main__\":")
    try:
        results = _run(cfg, data, report, pool)
    finally:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
    results.timing_s = time.time() - t_start
    if pool_note:
        results.notes.append(pool_note)
    report(1.0, f"Done in {results.timing_s:.1f} s")
    return results


def _run(cfg: Config, data: HyperspectralData, report, pool) -> Results:
    notes: List[str] = list(data.notes)

    # ---- chromophores and wavelengths
    lib = ChromophoreLibrary(extra_files=cfg.chromophores.extra_files)
    extra_names = [read_chromophore_file(f).name for f in cfg.chromophores.extra_files]
    names = list(dict.fromkeys(list(cfg.chromophores.names) + extra_names))
    chroms = [lib.get(n) for n in names]
    for n, v in cfg.chromophores.baselines.items():
        if n in names:
            chroms[names.index(n)].baseline = float(v)
    band_idx, wl_notes = select_wavelengths(data.wavelengths, cfg.spectral, common_range(chroms))
    notes += wl_notes
    wl = data.wavelengths[band_idx]
    M = absorption_matrix(chroms, wl)
    coll = collinearity_report(M, names)
    if coll["level"] != "ok":
        a, b, s = coll["most_similar"]
        notes.append(f"Warning: spectra are hard to separate in this range (condition number "
                     f"{coll['condition_number']:.3g}; {a} and {b} similarity {s:.3f}). Results for them may be unreliable.")
    baselines = np.array([c.baseline for c in chroms])

    # ---- reference, attenuation, mask
    reference = build_reference(data, cfg.reference)
    absolute = reference.type == "none"
    y_img = attenuation(data, reference, band_idx)  # (T,H,W,Wf)
    mask = build_mask(data, cfg.mask, band_idx)
    if reference.type == "frame" and data.valid_pixels is not None:
        f0, f1 = reference.frames
        mask &= data.valid_pixels[f0:f1].all(axis=0)[None]
    if not mask.any():
        raise ValueError("No valid pixels remain inside the fit region and reflectance limits.")
    if reference.type == "frame":
        notes.append("Time series: frames used as the reference are fitted too (they give ΔA ≈ 0).")
    T, H, W, Wf = y_img.shape
    y = y_img.reshape(-1, Wf)
    valid = mask.reshape(-1) & np.all(np.isfinite(y), axis=1)
    y = np.where(valid[:, None], y, np.nan)
    report(0.17, "Preparing fit")

    # ---- model
    m = cfg.model
    problem = Problem(wavelengths=wl, M=M, names=names, mode=m.mode, absolute=absolute,
                      offset=m.absolute_offset, scattering_scale=cfg.scattering_scale(), lambda0=m.lambda0,
                      a_max=m.a_max, b_max=m.b_max, fixed_b=m.fixed_b,
                      reference_offset=m.reference_offset, offset_max=m.offset_max)
    dp1_model = m.mode == DELTA_P1_MODEL
    if dp1_model:
        notes += _setup_delta_p1(problem, cfg, names, baselines)
    elif problem.is_slope:
        notes += _setup_linear_slope(problem, cfg, names, baselines)
    elif problem.has_scatter and m.scattering_scale:
        g_s = 1.0 - 1.0 / problem.scattering_scale
        if abs(g_s - cfg.pathlength.tissue.g) > 1e-3:
            notes.append(f"Note: the scattering factor is set to {problem.scattering_scale:g} (model.scattering_scale), "
                         f"i.e. 1/(1 − g) with g = {g_s:.3g}, while the tissue anisotropy is g = "
                         f"{cfg.pathlength.tissue.g:g}. Leave model.scattering_scale empty to use one anisotropy.")
    if not absolute and m.reference_offset:
        notes.append(f"A constant offset G (brightness relative to the reference, |G| ≤ {m.offset_max:g}) is fitted per pixel."
                     if problem.has_offset else "Note: model.reference_offset is ignored by this model; it is available "
                     "for the δ-P1 reflectance and the linear scattering-slope models.")
    if m.mode in ("fixed_b", "free_scattering"):
        notes.append("Note: a and b describe an empirical smooth background, not the tissue's scattering. Real scattering "
                     "changes also appear in the concentrations. For scattering use the δ-P1 reflectance model.")
    free = problem.free_mask()
    n_params = int(free.sum())
    if wl.size <= n_params:
        raise ValueError(f"Only {wl.size} wavelengths for {n_params} fitted parameters. "
                         "Use more wavelengths or fewer fitted parameters.")
    if dp1_model:  # sensitivities at the starting point (the reference tissue)
        x0 = problem.dp1_start(1)
        J = problem.jacobian(x0[:, :-1], None, x0[:, -1])[0][:, free]
    else:
        beta = np.ones((1, len(problem.linear_names())))
        J = problem.jacobian(beta, np.ones_like(wl), 1.0 if m.mode == "free_scattering" else None)
        J = (J[0] if J.ndim == 3 else J)[:, free]
    J = J / np.maximum(np.linalg.norm(J, axis=0), 1e-30)
    if np.linalg.matrix_rank(J) < n_params:
        raise ValueError("The selected spectra and model are rank deficient in this wavelength range. "
                         "Use a wider range or fewer fitted parameters.")
    # the δ-P1 model computes every pixel's pathlength itself; PL is not used by it
    PL = np.ones_like(wl) if dp1_model else global_pathlength(cfg.pathlength, wl, M, baselines)
    if not dp1_model:
        note = jacques_validity_note(cfg.pathlength, wl, M, baselines)
        if note:
            notes.append(note)
    if not dp1_model and cfg.pathlength.mode == "constant" and wl.min() < CONSTANT_PL_WARN_NM:
        notes.append(
            f"Warning: a constant pathlength ({cfg.pathlength.constant:g} cm) is used down to {wl.min():g} nm. In tissue "
            f"the pathlength varies strongly with wavelength below about {CONSTANT_PL_WARN_NM:g} nm (in gray matter "
            "about 0.1 cm at 550 nm and 1.4 cm at 700 nm), so a constant can mix up the chromophores, not only "
            "scale them. Consider a wavelength-dependent pathlength (δ-P1 model, Jacques model or gray-matter table), "
            "or a near-infrared fit range, where the pathlength is nearly flat (≈1.4 cm from 700 to 900 nm in gray matter).")
    grid_info = None
    s = cfg.solver

    # ---- reference scattering a0, b0 (free scattering with a reference)
    if m.mode == "free_scattering" and not absolute:
        rs = m.reference_scattering
        if rs.method == "manual":
            problem.a0, problem.b0 = float(rs.a0), float(rs.b0)
        else:
            problem.a0, problem.b0, grid_info = _grid_search_reference(
                problem, y_img, mask, PL, rs, s, lambda f, msg: report(0.17 + 0.23 * f, msg), pool)
            notes.append(f"Reference scattering from grid search: a0 = {problem.a0:.4g}, b0 = {problem.b0:.4g}.")

    # ---- fit
    res = fit(problem, y, PL, method=s.method, b_step=s.b_step, chunk_size=s.chunk_size, executor=pool,
              max_iterations=s.max_iterations, progress=lambda f, msg: report(0.40 + 0.55 * f, msg))
    if dp1_model:
        report(0.96, "Computing the pathlength of every pixel")
        PL_out = _dp1_pathlengths(problem, res, (T, H, W), s.chunk_size)
        notes += _dp1_scale_warning(problem, res)
    else:
        PL_out = PL

    # ---- data-driven warnings
    notes.append(reference.description)
    notes.append(_typical_errors(res, chroms))
    for n, base in zip(names, baselines):  # is each chromophore actually determined by the data?
        se = _finite_median(res[f"se_{n}"])
        if not np.isfinite(se) or se <= 0:
            continue
        if base > 0 and se > 0.1 * base:
            notes.append(f"Warning: {n} is poorly determined in this range: its standard error ({se:.2g}) is "
                         f"{100 * se / base:.0f}% of its typical tissue concentration ({base:g}). "
                         "Consider a wider wavelength range, where its absorption is stronger.")
        elif base <= 0 and absolute:
            est = np.nanmedian(np.abs(res[n]))
            if se > 0.5 * max(est, 1e-30):
                notes.append(f"Warning: {n} is poorly determined (median standard error {se:.2g}, "
                             f"median value {est:.2g}).")
    n_fail = int((~res["converged"] & valid).sum())
    if n_fail:
        notes.append(f"{n_fail} pixels did not converge; they are marked in the 'flag' map.")

    # ---- maps
    maps, labels = _make_maps(problem, res, names, chroms, baselines, (T, H, W), mask, cfg)
    results = Results(config=cfg, maps=maps, labels=labels, wavelengths=wl, band_idx=band_idx,
                      chromophores=names, M=M, pathlength=PL_out, problem=problem, reference=reference,
                      a0=problem.a0, b0=problem.b0, collinearity=coll, notes=notes, grid=grid_info)
    return results


BACKGROUND = "empirical background, not tissue scattering"
"""Map labels of a and b in the fixed_b and free_scattering models."""

CONSTANT_PL_WARN_NM = 650.0
"""A constant pathlength triggers a warning when the fit range reaches below this wavelength (nm)."""


def _grid_point_cost(problem: Problem, sub, PL, b_step, chunk_size) -> float:
    """Mean least-squares cost of all pixels for one (a0, b0) of the reference (runs in a worker)."""
    r = fit(problem, sub, PL, method="fast", b_step=b_step, chunk_size=chunk_size,
            refine_iterations=8, uncertainties=False)
    cost = 0.5 * (r["residual_rms"] ** 2) * sub.shape[1]  # = scipy least_squares 'cost'
    return float(np.nanmean(cost))


def _grid_search_reference(problem: Problem, y_img, mask, PL, rs, solver, report, pool=None):
    """Grid search for the reference scattering a0, b0, as in the research code (scipy.optimize.brute):
    for every (a0, b0) all pixels are fitted, and the pair with the lowest mean cost wins."""
    step = max(1, int(rs.grid_binning))
    sub = y_img[:, ::step, ::step].reshape(-1, y_img.shape[-1])
    msub = mask[:, ::step, ::step].reshape(-1)
    sub = sub[msub & np.all(np.isfinite(sub), axis=1)].astype(float)
    if sub.shape[0] == 0:
        raise ValueError("No pixels available for the reference scattering grid search.")
    a_grid = np.arange(0.0, problem.a_max, problem.a_max / max(1, rs.a_steps))
    b_grid = np.arange(0.0, problem.b_max, problem.b_max / max(1, rs.b_steps))
    err = np.zeros((a_grid.size, b_grid.size))
    total = err.size
    b_step = max(solver.b_step, 0.1)
    points = [(i, j, replace(problem, a0=float(a0), b0=float(b0)))
              for i, a0 in enumerate(a_grid) for j, b0 in enumerate(b_grid)]
    if pool is not None:
        futures = {pool.submit(_grid_point_cost, pr, sub, PL, b_step, solver.chunk_size): (i, j) for i, j, pr in points}
        try:
            for done, fut in enumerate(as_completed(futures), 1):
                err[futures[fut]] = fut.result()
                report(done / total, f"Reference scattering grid search ({done}/{total})")
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    else:
        for done, (i, j, pr) in enumerate(points, 1):
            err[i, j] = _grid_point_cost(pr, sub, PL, b_step, solver.chunk_size)
            report(done / total, f"Reference scattering grid search ({done}/{total})")
    i, j = np.unravel_index(np.nanargmin(err), err.shape)
    return float(a_grid[i]), float(b_grid[j]), {"a": a_grid, "b": b_grid, "mean_cost": err}


def _finite_median(x) -> float:
    """Median of the finite values; NaN (without a warning) when there are none, e.g. for held parameters."""
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else float("nan")


def _typical_errors(res, chroms) -> str:
    """One line: the median standard error of every fitted quantity.

    The se_* maps of all chromophores show the same pattern as the fit residual (the error at a pixel is
    its residual times a factor set by the model); what differs between them is this size.
    """
    units = {c.name: ("mM" if c.concentration_unit == "mM" else "") for c in chroms}
    parts = []
    for n in res["_param_names"]:
        se = _finite_median(res[f"se_{n}"])
        if np.isfinite(se):
            u = units.get(n, "")
            parts.append(f"{n} ± {se:.2g}{' ' + u if u else ''}")
    return ("Typical standard error (median over pixels): " + ", ".join(parts) + ". Per-pixel standard errors "
            "are in the saved results (se_…); their maps look like the fit residual map, scaled.")


def _held_mask(m, names) -> np.ndarray:
    """(K,) bool: the chromophores of model.held_chromophores."""
    held_names, unknown = match_names(m.held_chromophores, names)
    if unknown:
        raise ValueError(f"Chromophores to hold at their baseline must be among the selected ones "
                         f"({', '.join(names)}); not selected: {', '.join(unknown)}.")
    return np.array([n in held_names for n in names], bool)


def _setup_linear_slope(problem: Problem, cfg: Config, names, baselines) -> List[str]:
    """Reference tissue of the linear scattering-slope model; returns notes for the run."""
    m, t = cfg.model, cfg.pathlength.tissue
    if np.any(baselines < 0):
        bad = ", ".join(n for n, v in zip(names, baselines) if v < 0)
        raise ValueError(f"The linear scattering-slope model needs baseline concentrations ≥ 0 (negative: {bad}).")
    tissue_mu_a(problem.M, baselines)  # the reference tissue must absorb at every wavelength
    if not (0.0 <= t.b <= m.b_max):
        raise ValueError(f"The tissue scattering power b = {t.b:g} is outside 0 to b max = {m.b_max:g}.")
    problem.baselines, problem.b0 = np.asarray(baselines, float), float(t.b)
    problem.a0 = float(t.a * (m.lambda0 / 500.0) ** (-t.b))
    problem.held = _held_mask(m, names)
    notes = [f"Linear scattering-slope model: μs′ at {m.lambda0:g} nm is assumed equal in every pixel and only the slope b "
             "changes; a real change of μs′ there appears as a change of all concentrations. Valid for small changes: "
             "for blood-rich pixels (vessels) use the δ-P1 reflectance model.",
             f"The reference is taken as baseline tissue: the baseline concentrations and μs′ = "
             f"{t.a:g}·(λ/500 nm)^−{t.b:g} cm⁻¹."]
    if problem.held.any():
        notes.append("Held at baseline: " + ", ".join(n for n, h in zip(names, problem.held) if h) + ".")
    return notes


def _setup_delta_p1(problem: Problem, cfg: Config, names, baselines) -> List[str]:
    """Reference tissue, anchor and tissue constants of the δ-P1 reflectance model; returns notes for the run."""
    m, t = cfg.model, cfg.pathlength.tissue
    if np.any(baselines < 0):
        bad = ", ".join(n for n, v in zip(names, baselines) if v < 0)
        raise ValueError(f"The δ-P1 reflectance model needs baseline concentrations ≥ 0 (negative: {bad}).")
    tissue_mu_a(problem.M, baselines)  # the reference tissue must absorb at every wavelength
    held = _held_mask(m, names)
    if not m.fix_scattering_amplitude and not np.any(held & (baselines > 0)):
        raise ValueError("The δ-P1 reflectance model needs an anchor for the absolute scale: hold the scattering "
                         "amplitude a fixed, or hold a chromophore with a baseline above 0 (e.g. water, with a fit "
                         "range reaching ~970 nm).")
    problem.g, problem.boundary_k = float(t.g), float(dp1.carp_boundary_factor(t.n))
    problem.baselines = np.asarray(baselines, float)
    problem.a0 = float(t.a * (m.lambda0 / 500.0) ** (-t.b))  # tissue μs′ = a (λ/500)^−b, re-expressed at λ0
    problem.b0 = float(t.b)
    problem.fix_a = bool(m.fix_scattering_amplitude)
    problem.held = held
    if not (DP1_A_MIN <= problem.a0 <= m.a_max):
        raise ValueError(f"The tissue μs′ at λ0 = {m.lambda0:g} nm is {problem.a0:.4g} cm⁻¹, outside the range of the "
                         f"scattering amplitude a ({DP1_A_MIN:g} to a max = {m.a_max:g}). Raise 'a max' (Advanced).")
    if not (0.0 <= t.b <= m.b_max):
        raise ValueError(f"The tissue scattering power b = {t.b:g} is outside 0 to b max = {m.b_max:g}.")
    notes = ["δ-P1 reflectance model (Carp et al. 2004): every pixel's pathlength follows from its own fitted "
             "μa and μs′. pathlength_used.csv holds the mean over the fitted pixels."]
    anchor = []
    if problem.fix_a:
        anchor.append(f"scattering amplitude held at a = {problem.a0:.4g} cm⁻¹ (μs′ at {m.lambda0:g} nm)")
    if held.any():
        anchor.append("held at baseline: " + ", ".join(f"{n} = {v:g}" for n, v, h in zip(names, baselines, held) if h))
    notes.append("Absolute scale anchored by: " + "; ".join(anchor) + ". Concentrations and pathlengths scale "
                 "with this assumption; StO₂ and other ratios do not.")
    if not problem.absolute:
        notes.append(f"The reference is taken as baseline tissue: the baseline concentrations and μs′ = "
                     f"{t.a:g}·(λ/500 nm)^−{t.b:g} cm⁻¹ (g = {t.g:g}, n = {t.n:g}).")
    if cfg.pathlength.mode not in ("constant", "delta_p1"):
        notes.append("The pathlength setting is not used: the δ-P1 model gives each pixel its own pathlength.")
    return notes


def _dp1_pathlengths(problem: Problem, res, shape, chunk: int) -> np.ndarray:
    """Each fitted pixel's pathlength ∂A/∂μa (cm) at its fitted μa, μs′: (T, H, W, W_fit), NaN where not fitted."""
    beta = np.column_stack([res[n] for n in problem.linear_names()])
    b = res["b"]
    ok = np.all(np.isfinite(beta), axis=1) & np.isfinite(b)
    out = np.full((beta.shape[0], problem.wavelengths.size), np.nan, np.float32)
    rows = np.flatnonzero(ok)
    for s in range(0, rows.size, max(1, int(chunk))):
        r = rows[s:s + chunk]
        mu_a, mu_s = problem.pixel_optics(beta[r], b[r])
        out[r] = dp1.pathlength(mu_a, mu_s, problem.g, problem.boundary_k)
    return out.reshape(*shape, problem.wavelengths.size)


def _dp1_scale_warning(problem: Problem, res) -> List[str]:
    """With a free scattering amplitude the absolute scale rests on the held chromophores; say when it is weak."""
    if problem.fix_a:
        return []
    se_a, a = _finite_median(res["se_a"]), _finite_median(res["a"])
    if np.isfinite(se_a) and np.isfinite(a) and a > 0 and se_a > 0.1 * a:
        return [f"Warning: the absolute scale is poorly determined: the median standard error of a is "
                f"{100 * se_a / a:.0f}% of a. Concentrations and pathlengths share this uncertainty (ratios such as "
                "StO₂ do not). Hold a fixed, or extend the fit range into the water band near 970 nm with water held."]
    return []


def _dp1_components(p: Problem, beta, b, fitted, chromophores) -> Dict[str, np.ndarray]:
    """Attenuation caused by each quantity alone in the non-linear δ-P1 model: the fitted curve minus the curve
    with that chromophore at its reference value (Δc = 0) or absent (no reference), or, with a reference, with
    the scattering of the reference tissue. They do not add up to the fit."""
    comps: Dict[str, np.ndarray] = {}
    held = p.held if p.held is not None else np.zeros(p.K, bool)
    for k, n in enumerate(chromophores):
        if held[k] and not p.absolute:
            continue
        other = np.array(beta, float)
        other[k] = 0.0
        comps[n + (" (held)" if held[k] else "")] = fitted - p.predict(other[None], None, b)[0]
    if not p.absolute:
        other = np.array(beta, float)
        other[p.K] = p.a0
        comps["scattering"] = fitted - p.predict(other[None], None, p.b0)[0]
    if p.has_offset:
        comps["offset"] = np.full_like(fitted, beta[-1])
    return comps


def _make_maps(problem: Problem, res, names, chroms, baselines, shape, mask, cfg: Config):
    T, H, W = shape
    maps: Dict[str, np.ndarray] = {}
    labels: Dict[str, str] = {}
    pre = "" if problem.absolute else "Δ"

    def put(key, arr, label):
        maps[key] = np.asarray(arr, np.float32).reshape(T, H, W)
        labels[key] = label

    for c in chroms:
        unit = "mM" if c.concentration_unit == "mM" else "volume fraction"
        put(c.name, res[c.name], f"{pre}{c.name} [{unit}]")
    if problem.mode == "fixed_b":
        if problem.absolute:
            put("a", res["a"], f"a, {BACKGROUND}")
        else:
            put("delta_a", res["delta_a"], f"Δa, {BACKGROUND} (b = {problem.fixed_b:g})")
    elif problem.mode == "free_scattering":
        put("a", res["a"], f"a, {BACKGROUND}")
        put("b", res["b"], f"b, {BACKGROUND}")
        if not problem.absolute:
            put("delta_a", res["a"] - problem.a0, f"Δa = a − a0, {BACKGROUND} (a0 = {problem.a0:.3g})")
            put("delta_b", res["b"] - problem.b0, f"Δb = b − b0, {BACKGROUND} (b0 = {problem.b0:.3g})")
    elif problem.is_slope:
        put("b", problem.b0 + res["delta_b"], f"Scattering power b = b0 + Δb (reference tissue b0 = {problem.b0:.3g})")
        put("delta_b", res["delta_b"], "Δb (change of the scattering power, a held)")
    elif problem.is_dp1:
        lam0 = problem.lambda0
        put("a", res["a"], f"μs′ at {lam0:g} nm, a [cm⁻¹]" + (" (held fixed)" if problem.fix_a else ""))
        put("b", res["b"], f"Scattering power b (μs′ = a·(λ/{lam0:g} nm)^−b)")
        if not problem.absolute:
            if not problem.fix_a:
                put("delta_a", res["a"] - problem.a0, f"Δa = a − a0 (reference tissue a0 = {problem.a0:.3g} cm⁻¹)")
            put("delta_b", res["b"] - problem.b0, f"Δb = b − b0 (reference tissue b0 = {problem.b0:.3g})")
    if problem.has_offset:
        put("offset", res["offset"],
            "Offset G" if problem.absolute else "Offset G (brightness relative to the reference)")

    # derived maps
    if "HbO2" in names and "HHb" in names:
        put("HbT", res["HbO2"] + res["HHb"], f"{pre}HbT = {pre}HbO2 + {pre}HHb [mM]")
        bo, bh = baselines[names.index("HbO2")], baselines[names.index("HHb")]
        with np.errstate(all="ignore"):
            if problem.absolute:
                st = 100 * res["HbO2"] / (res["HbO2"] + res["HHb"])
                put("StO2", st, "StO₂ [%]")
            else:
                st = 100 * (bo + res["HbO2"]) / (bo + bh + res["HbO2"] + res["HHb"])
                label = f"StO₂ [%] assuming baseline HbO2 = {bo:g} mM, HHb = {bh:g} mM"
                if not problem.is_dp1 and cfg.pathlength.mode == "constant":
                    pl = cfg.pathlength.constant
                    label += (f", with Δc for a constant pathlength of {pl:g} cm"
                              + (" (unitary)" if pl == 1 else ""))
                put("StO2", st, label)
    if "oxCCO" in names and "redCCO" in names:
        put("diffCCO", res["oxCCO"] - res["redCCO"], f"{pre}diffCCO = {pre}oxCCO − {pre}redCCO [mM]")

    put("residual_rms", res["residual_rms"], "Fit residual (RMS of attenuation)")
    for n in res["_param_names"]:
        put(f"se_{n}", res[f"se_{n}"], f"Standard error of {n}")
    flag = np.zeros(T * H * W, np.float32)
    valid = mask.reshape(-1)
    flag[res["at_bound"]] = 1
    flag[~res["converged"] & valid] = 2
    flag[~valid] = np.nan
    put("flag", flag, "Flag: 0 ok, 1 a parameter at its limit, 2 not converged")
    for k in maps:
        if k != "flag":
            maps[k][~mask] = np.nan
    return maps, labels
