"""δ-P1 diffuse reflectance of a homogeneous, semi-infinite medium.

Carp, Prahl & Venugopalan, "Radiative transport in the delta-P1 approximation: accuracy of fluence
rate and optical penetration depth predictions in turbid semi-infinite media", J. Biomed. Opt. 9(3),
632–647 (2004). Planar (wide-field), normally incident irradiation.

The paper gives the diffuse fluence at the surface as φ_d(0) = E0(1 − Rs)(α + β) (Eqs. 18–20) and the
diffuse reflectance as R_d = φ_d(0) / (2·k·E0(1 − Rs)) (Eq. 26), where k is the boundary factor
(called A in the paper; see `carp_boundary_factor`). Putting α + β over one denominator removes the
removable singularity at μeff = μt* (where α and β are individually infinite) and gives

    R_d = μs* · [μt*·(1 − g*) + g*·(μa − μeff)] / (μtr · (μeff + μt*) · (1 + k·h·μeff))

with  μs = μs′/(1 − g),  μs* = μs·(1 − g²),  g* = g/(1 + g),  μt* = μa + μs*,  μtr = μa + μs′,
      μeff = √(3·μa·μtr),  h = 2/(3·μtr).

Without absorption R_d = 1. The attenuation is A = −ln R_d. Its derivative with respect to μa is the
mean optical pathlength of the reflected light (cm); this reproduces the CARP pathlength formula of
the research code (`_pathlength_formulas.carp_dA_dmua`).

R_d depends on the ratio x = μa/μs′ only, so one derivative gives both: ∂A/∂μa = A′(x)/μs′ and
∂A/∂μs′ = −x·∂A/∂μa.

Units: μa and μs′ in cm⁻¹; pathlength in cm.
"""

from __future__ import annotations

import numpy as np

MIN_MU_A = 1e-8
"""Smallest absorption coefficient (cm⁻¹) passed to the model. The pathlength grows without bound as
μa → 0 (it scales as 1/√μa), so μa is clipped to this value."""


def carp_boundary_factor(n: float) -> float:
    """Boundary factor k(n) = (1 + R2)/(1 − R1) for tissue of refractive index n against air.

    Cubic fit from Carp et al. (2004, Eq. 35), as in the research code; it agrees with the exact Fresnel
    moments to about 0.1 % for n = 1.33–1.44.
    """
    return -0.13755 * n**3 + 4.3390 * n**2 - 4.90466 * n + 1.6896


def reflectance(mu_a, mu_s_red, g: float, k: float):
    """Diffuse reflectance R_d (planar irradiation)."""
    mu_s_star = mu_s_red * (1.0 + g)          # μs(1 − g²) = μs′(1 + g)
    g_star = g / (1.0 + g)
    mu_t_star = mu_a + mu_s_star
    mu_tr = mu_a + mu_s_red
    mu_eff = np.sqrt(3.0 * mu_a * mu_tr)
    h = 2.0 / (3.0 * mu_tr)
    num = mu_s_star * (mu_t_star * (1.0 - g_star) + g_star * (mu_a - mu_eff))
    den = mu_tr * (mu_eff + mu_t_star) * (1.0 + k * h * mu_eff)
    return num / den


def attenuation(mu_a, mu_s_red, g: float, k: float) -> np.ndarray:
    """A = −ln R_d."""
    mu_a = np.maximum(np.asarray(mu_a, float), MIN_MU_A)
    return -np.log(reflectance(mu_a, np.asarray(mu_s_red, float), g, k))


def _attenuation_and_pathlength(mu_a, mu_s_red, g: float, k: float):
    """A, ∂A/∂μa and x = μa/μs′. R_d = N/(D1·D2·D3) written in x: N = (1 + g)·[μt*(1 − g*) + g*(μa − μeff)],
    D1 = μtr, D2 = μeff + μt* and D3 = 1 + k·h·μeff, all divided by μs′."""
    mu_a, mu_s_red = np.broadcast_arrays(np.maximum(np.asarray(mu_a, float), MIN_MU_A),
                                         np.asarray(mu_s_red, float))
    x = mu_a / mu_s_red
    g_star = g / (1.0 + g)
    d1 = 1.0 + x
    e = np.sqrt(3.0 * x * d1)                     # μeff/μs′
    de = 1.5 * (d1 + x) / e
    n = (x + 1.0 + g) * (1.0 - g_star) + g_star * (x - e)
    dn = 1.0 - g_star * de
    d2 = e + x + 1.0 + g
    c = 2.0 * k / 3.0
    d3 = d1 + c * e                               # D1·D3
    A = np.log(d2 * d3 / ((1.0 + g) * n))
    dA_dx = (de + 1.0) / d2 + (1.0 + c * de) / d3 - dn / n
    return A, dA_dx / mu_s_red, x


def attenuation_and_derivatives(mu_a, mu_s_red, g: float, k: float):
    """A = −ln R_d, ∂A/∂μa (the pathlength, cm) and ∂A/∂μs′ (cm), all with the broadcast shape of the inputs.

    μa is clipped to MIN_MU_A; at clipped values the derivatives are those at MIN_MU_A.
    """
    A, dA, x = _attenuation_and_pathlength(mu_a, mu_s_red, g, k)
    return A, dA, -x * dA


def pathlength(mu_a, mu_s_red, g: float, k: float) -> np.ndarray:
    """Mean optical pathlength ∂A/∂μa (cm) of the diffusely reflected light."""
    return _attenuation_and_pathlength(mu_a, mu_s_red, g, k)[1]
