"""Optical pathlength PL(λ) in cm, one curve shared by all pixels (Beer–Lambert models).

The tissue-level models need the baseline tissue absorption μa(λ) = M · c_baseline
and reduced scattering μs'(λ) = a·(λ/500)^-b. Because μa is computed from whatever
chromophores are selected (each with its own baseline concentration), all modes work
with any chromophore set, including new ones.

A pathlength per pixel comes from the δ-P1 reflectance model (model.mode
'delta_p1_reflectance', spectrafit.dp1), which fits each pixel's μa and μs' directly.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import numpy as np

from . import _pathlength_formulas as F
from . import dp1
from .config import PathlengthSettings
from .dp1 import carp_boundary_factor  # noqa: F401  (also importable from here, as before)
from .io import read_spectrum_file

JACQUES_TISSUES = tuple(F.JACQUES_M_PARAMS)
MIN_MU = 1e-9

# Jacques model: A = −ln R = μa·δ·N with δ = 1/√(3μa(μa + μs′)) and N = m1 + m2·(μs′/μa)^(1/m3). Each parameter
# set was fitted for its own anisotropy and refractive index, so pathlength.tissue.g and n are not used by it.
#
# The 'blood vessel' set has m3 ≈ 28 700 and m1 ≈ −m2 ≈ 26 300: the power law has degenerated into a logarithm,
# N = (m1 + m2) + (m2/m3)·L + m2/(2·m3²)·L² + …, L = ln(μs′/μa). The first three terms are used (they agree with the
# original to ~1e-7 over μs′/μa = 0.1–10⁴) instead of the difference of two numbers of ~26 000. Unlike the other
# sets, N falls as μs′/μa rises (it reaches 0 near μs′/μa ≈ 1.7·10⁴), which suggests a fit over a narrow range of
# blood-like optics; outside JACQUES_BLOOD_RANGE the run notes warn.
_m1, _m2, _m3 = F.JACQUES_M_PARAMS["blood vessel"]
JACQUES_LOG_FORM = {"blood vessel": (_m1 + _m2, _m2 / _m3, _m2 / (2.0 * _m3 ** 2))}
JACQUES_BLOOD_RANGE = (0.3, 30.0)
"""μs′/μa range where the 'blood vessel' set is taken as valid. Assumed (blood: μs′/μa ≈ 0.5–10 in the visible and
near infrared); the range of the original fit is not recorded."""


def _jacques_log_dA_dmua(mu_a, mu_s, coeffs):
    """∂A/∂μa for A = μa·δ·(c0 + c1·L + c2·L²), L = ln(μs′/μa), by complex step (exact to machine precision)."""
    c0, c1, c2 = coeffs

    def A(m):
        L = np.log(mu_s / m)
        return m * (c0 + c1 * L + c2 * L * L) / np.sqrt(3.0 * m * (m + mu_s))

    h = 1e-20 * mu_a
    return A(mu_a + 1j * h).imag / h


def tissue_mu_a(M: np.ndarray, baselines: np.ndarray) -> np.ndarray:
    mu_a = M @ baselines
    if np.any(~np.isfinite(mu_a)) or np.any(mu_a <= 0):
        bad = float(np.min(mu_a))
        raise ValueError(
            "The baseline tissue absorption μa = M·c_baseline must be positive at every wavelength "
            f"(minimum is {bad:.3g} cm⁻¹). Check the baseline concentrations of the selected chromophores."
        )
    return mu_a


def mu_s_reduced(wavelengths: np.ndarray, a, b, lambda0: float = 500.0) -> np.ndarray:
    wl = np.asarray(wavelengths, float)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return a[..., None] * (wl / lambda0) ** (-b[..., None]) if a.ndim else a * (wl / lambda0) ** (-b)


def _dA_dmua(model: str, mu_a, mu_s, settings: PathlengthSettings) -> np.ndarray:
    mu_a = np.clip(np.asarray(mu_a, float), MIN_MU, None)
    mu_s = np.clip(np.asarray(mu_s, float), MIN_MU, None)
    with np.errstate(all="ignore"):
        if model == "delta_p1":
            # same values as the research code's CARP formula (F.carp_dA_dmua), without its removable singularity
            t = settings.tissue
            pl = dp1.pathlength(mu_a, mu_s, t.g, carp_boundary_factor(t.n))
        else:
            key = settings.jacques_tissue
            if key not in F.JACQUES_M_PARAMS:
                raise ValueError(f"Unknown Jacques tissue '{key}'. Choose one of: {', '.join(JACQUES_TISSUES)}")
            if key in JACQUES_LOG_FORM:
                pl = _jacques_log_dA_dmua(mu_a, mu_s, JACQUES_LOG_FORM[key])
            else:
                pl = F.jacques_dA_dmua(mu_a, mu_s, *F.JACQUES_M_PARAMS[key])
    return np.asarray(pl, float)


def jacques_validity_note(settings: PathlengthSettings, wavelengths: np.ndarray, M: np.ndarray,
                          baselines: np.ndarray) -> str | None:
    """A run note when the Jacques 'blood vessel' set is used outside the μs′/μa range taken as valid, else None."""
    if settings.mode != "jacques" or settings.jacques_tissue != "blood vessel":
        return None
    ratio = mu_s_reduced(wavelengths, settings.tissue.a, settings.tissue.b) / tissue_mu_a(M, baselines)
    lo, hi = JACQUES_BLOOD_RANGE
    if ratio.min() >= lo and ratio.max() <= hi:
        return None
    return (f"Warning: the Jacques 'blood vessel' parameters are used at μs′/μa = {ratio.min():.3g}–{ratio.max():.3g}, "
            f"outside {lo:g}–{hi:g}, where they are taken as valid (they were fitted for blood-like optics). With "
            "tissue baselines, use the 'gray matter', 'tumor' or 'general' set, or the δ-P1 model.")


def gray_matter_table() -> tuple:
    path = Path(str(resources.files("spectrafit") / "data" / "pathlengths" / "gray_matter.csv"))
    return read_spectrum_file(path)


def _from_table(wl_tab, pl_tab, wavelengths, what: str) -> np.ndarray:
    wl = np.asarray(wavelengths, float)
    if wl.min() < wl_tab[0] - 1e-9 or wl.max() > wl_tab[-1] + 1e-9:
        raise ValueError(
            f"The {what} covers {wl_tab[0]:g}–{wl_tab[-1]:g} nm; the fit range "
            f"{wl.min():g}–{wl.max():g} nm is outside it."
        )
    return np.interp(wl, wl_tab, pl_tab)


def global_pathlength(settings: PathlengthSettings, wavelengths: np.ndarray, M: np.ndarray,
                      baselines: np.ndarray) -> np.ndarray:
    """PL(λ) shared by all pixels."""
    mode = settings.mode
    wl = np.asarray(wavelengths, float)
    if mode == "constant":
        if settings.constant <= 0:
            raise ValueError("The constant pathlength must be positive.")
        return np.full_like(wl, float(settings.constant))
    if mode == "gray_matter_table":
        return _from_table(*gray_matter_table(), wl, "gray-matter pathlength table")
    if mode == "table_file":
        return _from_table(*read_spectrum_file(settings.file), wl, f"pathlength file {settings.file}")
    if mode in ("delta_p1", "jacques"):
        mu_a = tissue_mu_a(M, baselines)
        mu_s = mu_s_reduced(wl, settings.tissue.a, settings.tissue.b)
        pl = _dA_dmua(mode, mu_a, mu_s, settings)
        _check_pl(pl, mode)
        return pl
    raise ValueError(f"Unknown pathlength mode '{mode}'")


def _check_pl(pl: np.ndarray, mode: str) -> None:
    if np.any(~np.isfinite(pl)) or np.any(pl <= 0):
        raise ValueError(
            f"The {mode} pathlength is not positive everywhere in this wavelength range; "
            "the model is outside its validity range (check tissue parameters and baselines)."
        )
