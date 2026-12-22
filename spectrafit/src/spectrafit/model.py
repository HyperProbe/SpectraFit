"""Forward models and fitting.

Differential (a reference spectrum is given), y = ΔA = −ln(R / R_ref):

    no_scattering    ΔA = PL · M Δc
    fixed_b          ΔA = PL · M Δc + s · Δa · (λ/λ0)^−b                 b fixed, Δa fitted
    free_scattering  ΔA = PL · M Δc + s · [a (λ/λ0)^−b − a0 (λ/λ0)^−b0]  a ∈ [0, a_max], b ∈ [0, b_max]

    linear_scattering_slope
                     ΔA = PL · M Δc + Δb · μa,ref · PL · ln(λ/λ0) [+ G]

The last one is the δ-P1 (or Jacques) reflectance model below for small changes. In those models A depends on
μa/μs′ only, so ∂A/∂ln μs′ = −μa ∂A/∂μa = −μa·PL, and with μs′ = a (λ/λ0)^−b and a held,
Δln μs′ = −Δb ln(λ/λ0). (a cannot be fitted: its column −PL·M·c_baseline is a mix of the chromophore columns.)

In 'fixed_b' and 'free_scattering' the pathlength multiplies absorption only. The scattering term is an empirical approximation of the
attenuation caused by scattering (it is not the tissue's scattering: in diffuse reflectance more scattering lowers
the attenuation, with the spectral shape μa·PL; read a and b as nuisance parameters; the G term of the modified Beer–Lambert law, A = PL·μa + G), so it
is not multiplied by PL. s is the scattering scale factor (10 in the research code).
Units: M in cm⁻¹ per concentration unit, PL in cm.

These Beer–Lambert models need a reference: the pathlength models give the differential pathlength
∂A/∂μa, which describes changes, not the absolute attenuation. Without a reference only the δ-P1
reflectance model is used (spectrafit.config rejects the other combinations). The Problem class still
supports absolute Beer–Lambert fits for internal tests.

δ-P1 reflectance model (mode 'delta_p1_reflectance'), non-linear, no pathlength input:

    absolute      A  = A_δP1(μa, μs′) + G
    differential  ΔA = A_δP1(μa, μs′) − A_δP1(μa,ref, μs′,ref) [+ G]

with μa = M (c_baseline + Δc) (differential) or M c (absolute), μs′ = a (λ/λ0)^−b, and the
reference tissue μa,ref = M c_baseline, μs′,ref = a0 (λ/λ0)^−b0. A_δP1 = −ln R_d is the δ-P1
diffuse reflectance (spectrafit.dp1). Its derivative ∂A/∂μa is each pixel's own pathlength.
Absolute concentrations are kept ≥ 0. A_δP1 depends only on μs′/μa, so the absolute scale
needs an anchor: a held at a0, or chromophores held at their baseline.

[+ G]: optional offset with a reference (reference_offset), limited to ±offset_max. Lighting, tissue height
and tilt multiply R by one factor at all wavelengths, which adds the same constant to ΔA everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

from . import dp1
from .config import DELTA_P1_MODEL, LINEAR_SLOPE_MODEL, REFERENCE_OFFSET_MODES
from .solvers import solve_box

Progress = Optional[Callable[[float, str], None]]

GOLDEN = (np.sqrt(5) - 1) / 2
DP1_A_MIN = 1e-3
"""Lower bound of the scattering amplitude a (cm⁻¹) in the δ-P1 model; μs′ must stay positive."""
DP1_GTOL = 1e-8
"""δ-P1 fast solver: converged when no free parameter's (unit-norm) Jacobian column has a cosine above
this with the residual, i.e. the projected gradient vanishes."""
DP1_FTOL = 1e-12
"""δ-P1 fast solver: converged when an accepted step lowers the cost by less than this fraction."""
DP1_BLOCK = 4000
"""δ-P1 model: pixels per block (its Jacobian is stored per pixel, so blocks are kept small)."""


@dataclass
class Problem:
    wavelengths: np.ndarray
    M: np.ndarray
    names: List[str]
    mode: str
    absolute: bool
    offset: bool = True
    """Absolute fits: include the offset G (unlimited)."""
    reference_offset: bool = False
    """Fits with a reference (δ-P1 reflectance and linear scattering-slope models): include G, |G| ≤ offset_max."""
    offset_max: float = 0.1
    scattering_scale: float = 10.0
    lambda0: float = 500.0
    a_max: float = 100.0
    b_max: float = 5.0
    fixed_b: float = 1.0
    a0: float = 0.0
    b0: float = 0.0
    """Scattering of the reference: free_scattering (grid search or manual), and in the δ-P1 model the
    reference tissue's μs′ = a0 (λ/λ0)^−b0, which is also every pixel's starting point."""
    # δ-P1 reflectance model; the linear scattering-slope model uses baselines and held too
    g: float = 0.9
    """Anisotropy of the tissue (the same g gives the default scattering_scale 1/(1 − g) = 10)."""
    boundary_k: float = 2.6987
    """δ-P1 boundary factor k(n) (spectrafit.dp1.carp_boundary_factor)."""
    baselines: Optional[np.ndarray] = None
    """(K,) baseline concentrations: the reference tissue (differential) and the starting point."""
    fix_a: bool = True
    """Hold a at a0 (anchors the absolute scale)."""
    held: Optional[np.ndarray] = None
    """(K,) bool: chromophores held at their baseline (Δc = 0, or c = baseline without reference)."""

    # ------------------------------------------------------------ parameters
    @property
    def K(self) -> int:
        return self.M.shape[1]

    @property
    def is_dp1(self) -> bool:
        return self.mode == DELTA_P1_MODEL

    @property
    def is_slope(self) -> bool:
        return self.mode == LINEAR_SLOPE_MODEL

    @property
    def fits_b(self) -> bool:
        """The scattering power b is a fitted (non-linear) parameter, stored after the linear ones."""
        return self.mode in ("free_scattering", DELTA_P1_MODEL)

    @property
    def has_scatter(self) -> bool:
        return self.mode != "no_scattering"

    @property
    def has_offset(self) -> bool:
        if self.absolute:
            return self.offset
        return self.reference_offset and self.mode in REFERENCE_OFFSET_MODES

    def _offset_limit(self) -> float:
        return np.inf if self.absolute else float(self.offset_max)

    def linear_names(self) -> List[str]:
        """Names of the parameters stored before b (in the δ-P1 model they are not linear, but stored alike)."""
        names = list(self.names)
        if self.is_slope:
            names.append("delta_b")
        elif self.has_scatter:
            names.append("delta_a" if (self.mode == "fixed_b" and not self.absolute) else "a")
        if self.has_offset:
            names.append("offset")
        return names

    def free_mask(self) -> np.ndarray:
        """Which parameters (linear ones, then b if fitted) are actually fitted. The δ-P1 and slope models can hold some."""
        n = len(self.linear_names()) + int(self.fits_b)
        free = np.ones(n, bool)
        if self.is_dp1:
            if self.held is not None:
                free[: self.K] = ~np.asarray(self.held, bool)
            free[self.K] = not self.fix_a
        elif self.is_slope and self.held is not None:
            free[: self.K] = ~np.asarray(self.held, bool)
        return free

    def bounds(self):
        K = self.K
        if self.is_dp1:  # absolute concentrations ≥ 0; μs′ > 0
            lo = list(np.zeros(K) if self.absolute else -np.asarray(self.baselines, float)) + [DP1_A_MIN]
            hi = [np.inf] * K + [self.a_max]
            if self.has_offset:
                lo.append(-self._offset_limit())
                hi.append(self._offset_limit())
            return np.array(lo, float), np.array(hi, float)
        lo = [0.0 if self.absolute else -np.inf] * K
        hi = [np.inf] * K
        if self.is_slope:  # b = b0 + Δb stays in [0, b_max]
            lo.append(-self.b0)
            hi.append(self.b_max - self.b0)
        elif self.has_scatter:
            if self.mode == "fixed_b" and not self.absolute:
                lo.append(-np.inf)
                hi.append(np.inf)
            else:
                lo.append(0.0)
                hi.append(self.a_max)
        if self.has_offset:
            lo.append(-self._offset_limit())
            hi.append(self._offset_limit())
        return np.array(lo), np.array(hi)

    # ------------------------------------------------------------ design
    def power(self, b) -> np.ndarray:
        """(λ/λ0)^−b; b scalar → (W,), b (N,) → (N,W)."""
        r = self.wavelengths / self.lambda0
        b = np.asarray(b, float)
        return r ** (-b) if b.ndim == 0 else r[None, :] ** (-b[:, None])

    def design(self, PL: np.ndarray, b=None) -> np.ndarray:
        """Design matrix: (W,P) if PL is (W,) and b scalar, else (N,W,P)."""
        if self.is_dp1:
            raise NotImplementedError("The δ-P1 reflectance model is non-linear and has no design matrix.")
        cols = []
        per_pixel = PL.ndim == 2 or (b is not None and np.ndim(b) == 1)
        PLx = PL if PL.ndim == 2 else (PL[None, :] if per_pixel else PL)
        if per_pixel:
            cols.append(PLx[:, :, None] * self.M[None])
        else:
            cols.append(PLx[:, None] * self.M)
        if self.is_slope:
            mu_a = self.M @ np.asarray(self.baselines, float)
            e = PLx * mu_a * np.log(self.wavelengths / self.lambda0)
            cols.append(e[..., None])
        elif self.has_scatter:
            bb = self.fixed_b if self.mode == "fixed_b" else b
            p = self.power(bb)
            e = self.scattering_scale * p  # not multiplied by PL: the pathlength applies to absorption only
            if per_pixel and e.ndim == 1:
                e = np.broadcast_to(e, (PLx.shape[0] if PLx.ndim == 2 else np.size(b), e.shape[-1]))
            cols.append(e[..., None])
        if self.has_offset:
            shape = cols[0].shape[:-1] + (1,)
            cols.append(np.ones(shape))
        if per_pixel:
            n = max(c.shape[0] for c in cols)
            cols = [np.broadcast_to(c, (n,) + c.shape[1:]) for c in cols]
        X = np.concatenate(cols, axis=-1)
        if self.is_slope:
            X[..., ~self.free_mask()] = 0.0  # held chromophores: Δc = 0
        return X

    def target(self, y: np.ndarray, PL: np.ndarray) -> np.ndarray:
        """Move the known reference scattering term to the measurement side (free mode, differential)."""
        if self.mode == "free_scattering" and not self.absolute and self.a0 != 0.0:
            return y + self.scattering_scale * self.a0 * self.power(self.b0)
        return y

    def predict(self, beta: np.ndarray, PL: np.ndarray, b=None) -> np.ndarray:
        if self.is_dp1:
            return self.dp1_evaluate(beta, b, jacobian=False)[0]
        X = self.design(PL, b)
        pred = beta @ X.T if X.ndim == 2 else np.einsum("nwp,np->nw", X, beta)
        if self.mode == "free_scattering" and not self.absolute and self.a0 != 0.0:
            pred = pred - self.scattering_scale * self.a0 * self.power(self.b0)
        return pred

    # ------------------------------------------------------------ δ-P1 reflectance model
    def reference_optics(self):
        """μa and μs′ (W,) of the reference tissue: baseline concentrations, μs′ = a0 (λ/λ0)^−b0."""
        return self.M @ np.asarray(self.baselines, float), self.a0 * self.power(self.b0)

    def pixel_optics(self, beta: np.ndarray, b) -> tuple:
        """μa and μs′ (N,W) of each pixel from its parameters (δ-P1 model)."""
        beta = np.atleast_2d(np.asarray(beta, float))
        c = beta[:, : self.K]
        if not self.absolute:
            c = c + np.asarray(self.baselines, float)[None, :]
        mu_a = c @ self.M.T
        mu_s = beta[:, self.K][:, None] * self._power2d(b)
        return mu_a, mu_s

    def _power2d(self, b) -> np.ndarray:
        """(λ/λ0)^−b as (1,W) for scalar b or (N,W) for b of shape (N,)."""
        return np.atleast_2d(self.power(np.asarray(b, float)))

    def dp1_evaluate(self, beta: np.ndarray, b, jacobian: bool = True):
        """δ-P1 model prediction (N,W) and, optionally, its Jacobian (N,W,P+1) w.r.t. the linear-slot
        parameters then b. Columns of held parameters are zero."""
        beta = np.atleast_2d(np.asarray(beta, float))
        mu_a, mu_s = self.pixel_optics(beta, b)
        if jacobian:
            A, dA, dS = dp1.attenuation_and_derivatives(mu_a, mu_s, self.g, self.boundary_k)
        else:
            A = dp1.attenuation(mu_a, mu_s, self.g, self.boundary_k)
        if not self.absolute:
            A = A - dp1.attenuation(*self.reference_optics(), self.g, self.boundary_k)[None, :]
        if self.has_offset:
            A = A + beta[:, -1][:, None]
        if not jacobian:
            return A, None
        n, W = A.shape
        cols = [dA[:, :, None] * self.M[None]]                       # ∂/∂c_k = pathlength · M_k
        cols.append((dS * self._power2d(b))[..., None])              # ∂/∂a, as μs′ = a (λ/λ0)^−b
        if self.has_offset:
            cols.append(np.ones((n, W, 1)))
        lnr = np.log(self.wavelengths / self.lambda0)
        cols.append((-dS * mu_s * lnr[None, :])[..., None])          # ∂/∂b
        J = np.concatenate(cols, axis=-1)
        J[:, :, ~self.free_mask()] = 0.0
        return A, J

    def dp1_start(self, n: int) -> np.ndarray:
        """Starting parameters (n, P+1): the reference tissue (baseline concentrations, a0, b0), offset 0."""
        x = np.zeros((n, len(self.linear_names()) + 1))
        if self.absolute:
            x[:, : self.K] = np.asarray(self.baselines, float)[None, :]
        x[:, self.K] = self.a0
        x[:, -1] = self.b0
        return x

    def jacobian(self, beta: np.ndarray, PL: np.ndarray, b=None) -> np.ndarray:
        """Jacobian of the model w.r.t. all fitted parameters (linear ones, then b in free mode)."""
        if self.is_dp1:
            return self.dp1_evaluate(beta, b)[1]
        X = self.design(PL, b)
        if self.mode != "free_scattering":
            return X
        if X.ndim == 2:
            X = np.broadcast_to(X, (beta.shape[0],) + X.shape)
        ia = self.K
        lnr = np.log(self.wavelengths / self.lambda0)
        dXb = -X[:, :, ia] * lnr[None, :] * beta[:, ia][:, None]
        return np.concatenate([X, dXb[..., None]], axis=-1)


# ---------------------------------------------------------------- fitting
def _chunks(n: int, size: int):
    for s in range(0, n, size):
        yield slice(s, min(n, s + size))


def _pl_rows(PL: np.ndarray, sl: slice) -> np.ndarray:
    return PL[sl] if PL.ndim == 2 else PL


def fit(problem: Problem, y: np.ndarray, PL: np.ndarray, method: str = "fast", b_step: float = 0.05,
        chunk_size: int = 20000, progress: Progress = None, refine_iterations: int = 22,
        uncertainties: bool = True, executor=None, max_iterations: int = 100) -> Dict[str, np.ndarray]:
    """Fit every row of y (N × W). Returns parameter arrays (N,), residual RMS, flags and standard errors.

    Pixels are fitted in independent blocks. With an `executor` (a process pool, see
    spectrafit.parallel) the blocks run on several processor cores at once; the results
    are identical to running them one after the other. The δ-P1 model ignores PL (it
    computes each pixel's pathlength itself); `max_iterations` applies to it only.
    """
    y = np.asarray(y)
    N, W = y.shape
    lin_names = problem.linear_names()
    P = len(lin_names)
    nb = 1 if problem.fits_b else 0
    if problem.is_dp1:
        chunk_size = min(chunk_size, DP1_BLOCK)
    beta = np.full((N, P), np.nan)
    bvals = np.full(N, np.nan) if nb else None
    converged = np.zeros(N, bool)
    at_bound = np.zeros((N, P + nb), bool)
    rms = np.full(N, np.nan)
    se = np.full((N, P + nb), np.nan)
    finite = np.all(np.isfinite(y), axis=1)

    workers = getattr(executor, "_max_workers", 1) if executor is not None else 1
    if workers > 1:  # enough blocks to keep every core busy, but not so small that overhead dominates
        chunk_size = int(min(chunk_size, max(2000, np.ceil(N / (3 * workers)))))
    jobs = []
    for sl in _chunks(N, chunk_size):
        idx = np.flatnonzero(finite[sl]) + sl.start
        if idx.size:
            jobs.append(idx)

    def store(idx, res):
        beta[idx] = res["beta"]
        converged[idx] = res["converged"]
        at_bound[idx] = res["at_bound"]
        rms[idx] = res["rms"]
        se[idx] = res["se"]
        if bvals is not None:
            bvals[idx] = res["b"]

    args = (method, b_step, refine_iterations, uncertainties, max_iterations)
    if executor is not None and len(jobs) > 1:
        futures = {executor.submit(fit_block, problem, y[idx].astype(float),
                                   PL[idx] if PL.ndim == 2 else PL, *args): idx for idx in jobs}
        try:
            from concurrent.futures import as_completed

            for done, fut in enumerate(as_completed(futures), 1):
                store(futures[fut], fut.result())
                if progress:
                    progress(done / len(jobs), f"Fitting on {workers} cores ({done}/{len(jobs)} blocks)")
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    else:
        for ji, idx in enumerate(jobs):
            def sub_progress(f, msg, _ji=ji):
                if progress:
                    progress((_ji + f) / len(jobs), msg)

            store(idx, fit_block(problem, y[idx].astype(float), PL[idx] if PL.ndim == 2 else PL, *args,
                                 progress=sub_progress))
            sub_progress(1.0, "Fitting")

    out: Dict[str, np.ndarray] = {name: beta[:, i] for i, name in enumerate(lin_names)}
    se_names = lin_names + (["b"] if bvals is not None else [])
    if bvals is not None:
        out["b"] = bvals
    out["residual_rms"] = rms
    out["converged"] = converged
    out["at_bound"] = at_bound.any(axis=1)
    for i, name in enumerate(se_names):
        out[f"se_{name}"] = se[:, i]
    out["_param_names"] = np.array(se_names)
    return out


def fit_block(problem: Problem, yk: np.ndarray, PLk: np.ndarray, method: str, b_step: float,
              refine_iterations: int, uncertainties: bool, max_iterations: int = 100,
              progress: Progress = None) -> Dict[str, np.ndarray]:
    """Fit one block of pixels (all rows finite). Runs in this process or in a worker process."""
    lo, hi = problem.bounds()
    W = yk.shape[1]
    if problem.is_dp1:
        if method == "exact":
            res = _fit_dp1_exact(problem, yk, lo, hi, progress)
        else:
            res = _fit_dp1_fast(problem, yk, lo, hi, max_iterations, progress)
    elif method == "exact":
        res = _fit_exact(problem, yk, PLk, lo, hi, progress)
    elif problem.mode == "free_scattering":
        res = _fit_free_fast(problem, yk, PLk, lo, hi, b_step, refine_iterations, progress)
    else:
        yt = problem.target(yk, PLk)
        X = problem.design(PLk)
        free = problem.free_mask()
        if free.all():
            bk, conv, ab = solve_box(X, yt, lo, hi)
        else:  # held chromophores stay at Δc = 0
            bk, ab = np.zeros((yk.shape[0], free.size)), np.zeros((yk.shape[0], free.size), bool)
            bk[:, free], conv, ab[:, free] = solve_box(X[..., free], yt, lo[free], hi[free])
        res = {"beta": bk, "converged": conv, "at_bound": ab, "b": None}
    bk, bk_b = res["beta"], res["b"]
    at_bound = res["at_bound"]
    if bk_b is not None:
        ab_b = (np.abs(bk_b) < 1e-6) | (np.abs(bk_b - problem.b_max) < 1e-6)
        at_bound = np.column_stack([at_bound, ab_b])
    r = yk - problem.predict(bk, PLk, bk_b)
    rss = np.sum(r * r, axis=1)
    se = _standard_errors(problem, bk, PLk, bk_b, rss) if uncertainties else np.full(at_bound.shape, np.nan)
    return {"beta": bk, "b": bk_b, "converged": res["converged"], "at_bound": at_bound,
            "rms": np.sqrt(rss / W), "se": se}


def _standard_errors(problem: Problem, beta, PL, b, rss) -> np.ndarray:
    """Standard errors from the Jacobian at the solution, σ² (JᵀJ)⁻¹ with σ² = RSS/(W − fitted parameters).
    Parameters that are held fixed have zero Jacobian columns and get NaN."""
    J = problem.jacobian(beta, PL, b)
    n, W = beta.shape[0], problem.wavelengths.size
    Pp = J.shape[-1]
    free = problem.free_mask()
    dof = max(W - int(free.sum()), 1)
    sigma2 = rss / dof
    JtJ = J.T @ J if J.ndim == 2 else np.matmul(J.transpose(0, 2, 1), J)
    if JtJ.ndim == 2:
        cov = np.linalg.pinv(JtJ)
        d = np.broadcast_to(np.diag(cov), (n, Pp))
    else:
        cov = np.linalg.pinv(JtJ)
        d = np.diagonal(cov, axis1=1, axis2=2)
    se = np.sqrt(np.clip(d * sigma2[:, None], 0, None))
    se[:, ~free] = np.nan
    return se


def _cost(problem: Problem, beta, y, PL, b) -> np.ndarray:
    r = y - problem.predict(beta, PL, b)
    return np.sum(r * r, axis=1)


def _fit_free_fast(problem: Problem, y, PL, lo, hi, b_step, refine_iterations, progress):
    """Free scattering power: grid over b (shared design per grid point), then golden-section refinement per pixel."""
    n = y.shape[0]
    yt = problem.target(y, PL)
    grid = np.arange(0.0, problem.b_max + 1e-9, b_step)
    if grid[-1] < problem.b_max:
        grid = np.append(grid, problem.b_max)
    best_cost = np.full(n, np.inf)
    best_b = np.zeros(n)
    best_beta = np.zeros((n, len(lo)))
    best_conv = np.zeros(n, bool)
    best_ab = np.zeros((n, len(lo)), bool)
    for gi, bg in enumerate(grid):
        X = problem.design(PL, float(bg))
        beta, conv, ab = solve_box(X, yt, lo, hi)
        pred = beta @ X.T if X.ndim == 2 else np.einsum("nwp,np->nw", X, beta)
        c = np.sum((yt - pred) ** 2, axis=1)
        better = c < best_cost
        best_cost[better], best_b[better] = c[better], bg
        best_beta[better], best_conv[better], best_ab[better] = beta[better], conv[better], ab[better]
        if progress and gi % 10 == 0:
            progress(0.6 * gi / len(grid), "Scanning scattering power b")

    # golden-section search on [b - step, b + step] for each pixel
    left = np.clip(best_b - b_step, 0.0, problem.b_max)
    right = np.clip(best_b + b_step, 0.0, problem.b_max)

    def evaluate(bv, rows=None):
        """Cost (and solution) at per-pixel b values, optionally for a subset of pixels."""
        if rows is None:
            rows = np.arange(n)
        PLr = PL[rows] if PL.ndim == 2 else PL
        X = problem.design(PLr, bv)
        beta, conv, ab = solve_box(X, yt[rows], lo, hi)
        pred = np.einsum("nwp,np->nw", X, beta)
        return np.sum((yt[rows] - pred) ** 2, axis=1), beta, conv, ab

    x1 = right - GOLDEN * (right - left)
    x2 = left + GOLDEN * (right - left)
    f1 = evaluate(x1)[0]
    f2 = evaluate(x2)[0]
    for it in range(refine_iterations):
        go_left = f1 < f2
        right = np.where(go_left, x2, right)
        left = np.where(go_left, left, x1)
        # the surviving interior point is reused; only the new one is evaluated
        x1_new = np.where(go_left, right - GOLDEN * (right - left), x2)
        x2_new = np.where(go_left, x1, left + GOLDEN * (right - left))
        f1_new = np.where(go_left, 0.0, f2)
        f2_new = np.where(go_left, f1, 0.0)
        r1 = np.flatnonzero(go_left)
        r2 = np.flatnonzero(~go_left)
        if r1.size:
            f1_new[r1] = evaluate(x1_new[r1], r1)[0]
        if r2.size:
            f2_new[r2] = evaluate(x2_new[r2], r2)[0]
        x1, x2, f1, f2 = x1_new, x2_new, f1_new, f2_new
        if progress:
            progress(0.6 + 0.4 * (it + 1) / refine_iterations, "Refining scattering power b")
    b_ref = 0.5 * (left + right)
    c_ref, beta_ref, conv_ref, ab_ref = evaluate(b_ref)
    use = c_ref < best_cost
    best_b[use] = b_ref[use]
    best_cost[use] = c_ref[use]
    best_beta[use], best_conv[use], best_ab[use] = beta_ref[use], conv_ref[use], ab_ref[use]
    best_beta, best_b = _gauss_newton_polish(problem, yt, PL, best_beta, best_b, best_cost, lo, hi)
    return {"beta": best_beta, "converged": best_conv, "at_bound": best_ab, "b": best_b}


def _gauss_newton_polish(problem: Problem, yt, PL, beta, b, cost, lo, hi, iterations: int = 4):
    """A few joint Gauss–Newton steps on (β, b) from the grid/golden-section solution.

    b and some chromophores (water in the visible) are strongly coupled, so b must be
    known very precisely; Gauss–Newton converges quadratically near the optimum.
    Steps are only accepted where they lower the cost; parameters on a bound stay there.
    """
    lo_all = np.append(lo, 0.0)
    hi_all = np.append(hi, problem.b_max)
    x = np.column_stack([beta, b])
    for _ in range(iterations):
        J = problem.jacobian(x[:, :-1], PL, x[:, -1])  # (N,W,P+1)
        r = yt - _pred_target(problem, x[:, :-1], PL, x[:, -1])
        on_bound = (np.isfinite(lo_all) & (x <= lo_all + 1e-12)) | (np.isfinite(hi_all) & (x >= hi_all - 1e-12))
        J = np.where(on_bound[:, None, :], 0.0, J)
        JtJ = np.matmul(J.transpose(0, 2, 1), J)
        g = np.einsum("nwp,nw->np", J, r)
        d = np.sqrt(np.clip(np.diagonal(JtJ, axis1=1, axis2=2), 1e-300, None))
        A = JtJ / (d[:, :, None] * d[:, None, :]) + 1e-12 * np.eye(JtJ.shape[-1])
        A = A + np.where(on_bound, 1.0, 0.0)[:, :, None] * np.eye(JtJ.shape[-1])[None]
        try:
            step = np.linalg.solve(A, (g / d)[..., None])[..., 0] / d
        except np.linalg.LinAlgError:
            break
        step = np.where(on_bound, 0.0, step)
        x_new = np.clip(x + step, lo_all, hi_all)
        r_new = yt - _pred_target(problem, x_new[:, :-1], PL, x_new[:, -1])
        c_new = np.sum(r_new * r_new, axis=1)
        better = np.isfinite(c_new) & (c_new < cost)
        if not better.any():
            break
        x[better], cost[better] = x_new[better], c_new[better]
    return x[:, :-1], x[:, -1]


def _pred_target(problem: Problem, beta, PL, b):
    """Model prediction on the 'target' side (reference scattering term not subtracted)."""
    X = problem.design(PL, b)
    return np.einsum("nwp,np->nw", X, beta) if X.ndim == 3 else beta @ X.T


def _fit_exact(problem: Problem, y, PL, lo, hi, progress):
    """Pixel-by-pixel scipy.optimize.least_squares, as in the research code (slow; for small regions)."""
    from scipy.optimize import least_squares

    n = y.shape[0]
    P = len(lo)
    free = problem.mode == "free_scattering"
    lo_all = np.append(lo, 0.0) if free else lo
    hi_all = np.append(hi, problem.b_max) if free else hi
    x0 = np.zeros(len(lo_all))
    if problem.absolute:
        x0[: problem.K] = 1e-6
    if problem.has_scatter and not problem.is_slope and not (problem.mode == "fixed_b" and not problem.absolute):
        x0[problem.K] = min(max(problem.a0, 0.0), problem.a_max)
    if free:
        x0[-1] = min(max(problem.b0, 0.0), problem.b_max)
    fi = np.flatnonzero(problem.free_mask())  # held chromophores (linear scattering-slope model) stay at 0
    beta = np.zeros((n, P))
    bvals = np.zeros(n) if free else None
    conv = np.zeros(n, bool)
    for i in range(n):
        PLi = PL[i] if PL.ndim == 2 else PL

        def resid(z, i=i, PLi=PLi):
            x = x0.copy()
            x[fi] = z
            bb = x[-1] if free else None
            return problem.predict(x[None, :P], PLi, bb) [0] - y[i]

        r = least_squares(resid, x0[fi], bounds=(lo_all[fi], hi_all[fi]))
        x = x0.copy()
        x[fi] = r.x
        beta[i] = x[:P]
        if free:
            bvals[i] = x[-1]
        conv[i] = r.success
        if progress and i % 50 == 0:
            progress(i / n, f"Exact fit, pixel {i + 1}/{n}")
    lo_f = np.where(np.isfinite(lo), lo, 0.0)
    hi_f = np.where(np.isfinite(hi), hi, 0.0)
    ab = (np.isfinite(lo) & (np.abs(beta - lo_f) < 1e-7)) | (np.isfinite(hi) & (np.abs(beta - hi_f) < 1e-7))
    return {"beta": beta, "converged": conv, "at_bound": ab, "b": bvals}


# ---------------------------------------------------------------- δ-P1 reflectance model
def _dp1_bounds_all(problem: Problem, lo, hi):
    """Bounds of all parameters (linear-slot ones, then b)."""
    return np.append(lo, 0.0), np.append(hi, problem.b_max)


def _dp1_initial(problem: Problem, y: np.ndarray) -> np.ndarray:
    """Starting point: the reference tissue; without a reference the offset starts at the mean misfit."""
    x = problem.dp1_start(y.shape[0])
    if problem.has_offset and problem.absolute:
        P = x.shape[1] - 1
        f0 = problem.dp1_evaluate(x[:, :P], x[:, P], jacobian=False)[0]
        x[:, P - 1] = np.mean(y - f0, axis=1)
    return x


def _dp1_at_bound(x, lo_all, hi_all, free):
    tol_lo = 1e-9 * (1.0 + np.abs(np.where(np.isfinite(lo_all), lo_all, 0.0)))
    tol_hi = 1e-9 * (1.0 + np.abs(np.where(np.isfinite(hi_all), hi_all, 0.0)))
    at = (np.isfinite(lo_all) & (x <= lo_all + tol_lo)) | (np.isfinite(hi_all) & (x >= hi_all - tol_hi))
    return at & free[None, :]


def _fit_dp1_fast(problem: Problem, y, lo, hi, max_iterations: int, progress):
    """Vectorised bounded Levenberg–Marquardt for the δ-P1 model, all pixels of a block at once.

    Each iteration solves (Ĵᵀ Ĵ + λ I) δ̂ = Ĵᵀ r with unit-norm Jacobian columns, for the free parameters
    that are not pinned on a bound (a parameter on a bound is pinned while the gradient pushes it
    outwards, and released as soon as it points inwards). Steps are clipped to the bounds and accepted
    only if they lower the cost; λ then shrinks, otherwise it grows. A pixel stops when the projected
    gradient vanishes (every free column's cosine with the residual ≤ DP1_GTOL), when a nearly undamped
    accepted step lowers the cost by less than DP1_FTOL, or when no step lowers it any more (λ > 1e15). Pixels still
    running after `max_iterations` are reported as not converged.
    """
    n, W = y.shape
    P = len(lo)
    lo_all, hi_all = _dp1_bounds_all(problem, lo, hi)
    free = problem.free_mask()
    x = np.clip(_dp1_initial(problem, y), lo_all, hi_all)
    f, J = problem.dp1_evaluate(x[:, :P], x[:, P])
    r = y - f
    cost = np.sum(r * r, axis=1)
    lam = np.full(n, 1e-3)
    active = np.isfinite(cost)
    converged = np.zeros(n, bool)
    eye = np.eye(P + 1)
    for it in range(max_iterations):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        Ji, ri, xi = J[idx], r[idx], x[idx]
        JtJ = np.matmul(Ji.transpose(0, 2, 1), Ji)
        g = np.einsum("nwp,nw->np", Ji, ri)               # −½ gradient of the cost
        d = np.sqrt(np.diagonal(JtJ, axis1=1, axis2=2))
        d = np.where(d > 0, d, 1.0)
        lo_hit = np.isfinite(lo_all) & (xi <= lo_all + 1e-12 * (1.0 + np.abs(np.where(np.isfinite(lo_all), lo_all, 0))))
        hi_hit = np.isfinite(hi_all) & (xi >= hi_all - 1e-12 * (1.0 + np.abs(np.where(np.isfinite(hi_all), hi_all, 0))))
        pinned = ~free[None, :] | (lo_hit & (g <= 0)) | (hi_hit & (g >= 0))
        # converged: the projected gradient vanishes (cosines of free columns with the residual)
        rnorm = np.sqrt(cost[idx])
        cosine = np.where(pinned, 0.0, np.abs(g) / d) / np.where(rnorm > 0, rnorm, 1.0)[:, None]
        done = (cost[idx] == 0) | (cosine.max(axis=1) <= DP1_GTOL)
        converged[idx[done]] = True
        active[idx[done]] = False
        keep = ~done
        if not keep.any():
            continue
        idx, JtJ, g, d, pinned, xi = idx[keep], JtJ[keep], g[keep], d[keep], pinned[keep], xi[keep]
        A = JtJ / (d[:, :, None] * d[:, None, :])
        A = np.where(pinned[:, :, None] | pinned[:, None, :], 0.0, A) + (pinned[:, :, None] * eye[None])
        A = A + lam[idx][:, None, None] * eye[None]
        rhs = np.where(pinned, 0.0, g / d)
        try:
            step = np.linalg.solve(A, rhs[..., None])[..., 0] / d
        except np.linalg.LinAlgError:
            step = np.einsum("npq,nq->np", np.linalg.pinv(A), rhs) / d
        step = np.where(pinned, 0.0, step)
        xn = np.clip(xi + step, lo_all, hi_all)
        xn[:, ~free] = xi[:, ~free]
        fn, Jn = problem.dp1_evaluate(xn[:, :P], xn[:, P])
        rn = y[idx] - fn
        cn = np.sum(rn * rn, axis=1)
        better = np.isfinite(cn) & (cn < cost[idx])
        # a tiny decrease only means convergence for a nearly undamped (Gauss–Newton) step
        small = better & ((cost[idx] - cn) <= DP1_FTOL * cost[idx]) & (lam[idx] <= 1e-2)
        acc = idx[better]
        x[acc], J[acc], r[acc], cost[acc] = xn[better], Jn[better], rn[better], cn[better]
        lam[acc] = np.maximum(lam[acc] / 3.0, 1e-12)
        rej = idx[~better]
        lam[rej] *= 4.0
        stuck = rej[lam[rej] > 1e15]          # no step lowers the cost: a minimum to machine precision
        for rows in (idx[small], stuck):
            converged[rows] = True
            active[rows] = False
        if progress:
            progress((it + 1) / max_iterations, f"δ-P1 fit: iteration {it + 1}, {int(active.sum())} pixels left")
    at_bound = _dp1_at_bound(x, lo_all, hi_all, free)
    return {"beta": x[:, :P], "converged": converged, "at_bound": at_bound[:, :P], "b": x[:, P]}


def _fit_dp1_exact(problem: Problem, y, lo, hi, progress):
    """δ-P1 model pixel by pixel with scipy.optimize.least_squares (trust region reflective, analytic Jacobian).
    Slow; for checking the fast solver on small regions."""
    from scipy.optimize import least_squares

    n = y.shape[0]
    P = len(lo)
    lo_all, hi_all = _dp1_bounds_all(problem, lo, hi)
    free = problem.free_mask()
    fi = np.flatnonzero(free)
    x0_all = np.clip(_dp1_initial(problem, y), lo_all, hi_all)
    x = x0_all.copy()
    conv = np.zeros(n, bool)
    for i in range(n):
        base = x0_all[i].copy()

        def full(z, base=base):
            v = base.copy()
            v[fi] = z
            return v

        def resid(z, i=i, full=full):
            v = full(z)
            return problem.dp1_evaluate(v[None, :P], v[P:P + 1], jacobian=False)[0][0] - y[i]

        def jac(z, full=full):
            v = full(z)
            return problem.dp1_evaluate(v[None, :P], v[P:P + 1])[1][0][:, fi]

        r = least_squares(resid, base[fi], jac=jac, bounds=(lo_all[fi], hi_all[fi]), method="trf",
                          x_scale="jac", ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=2000)
        x[i] = full(r.x)
        conv[i] = r.success
        if progress and i % 50 == 0:
            progress(i / n, f"Exact δ-P1 fit, pixel {i + 1}/{n}")
    at_bound = _dp1_at_bound(x, lo_all, hi_all, free)
    return {"beta": x[:, :P], "converged": conv, "at_bound": at_bound[:, :P], "b": x[:, P]}
