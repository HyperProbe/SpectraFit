"""Offset with a reference, and the linear scattering-slope model."""
import numpy as np
import pytest

from spectrafit import dp1
from spectrafit.chromophores import ChromophoreLibrary, absorption_matrix
from spectrafit.config import Config, DELTA_P1_MODEL, LINEAR_SLOPE_MODEL
from spectrafit.model import Problem, fit
from spectrafit.pipeline import run
from number_cubes import write_mat

NAMES = ["HbO2", "HHb", "oxCCO", "redCCO", "water", "fat"]
WL = np.arange(530.0, 751.0, 5.0)
A0, B0, G, N = 40.8, 3.089, 0.9, 1.36
K = dp1.carp_boundary_factor(N)
CHROMS = [ChromophoreLibrary(include_user_dir=False).get(n) for n in NAMES]
BASE = np.array([c.baseline for c in CHROMS])
M = absorption_matrix(CHROMS, WL)
HELD = np.array([False] * 4 + [True] * 2)


def spectra(dc, db, g):
    """Exact δ-P1 ΔA for concentration changes, slope changes and brightness offsets."""
    r = WL / 500.0
    a = dp1.attenuation((BASE + dc) @ M.T, A0 * r[None] ** -(B0 + db)[:, None], G, K)
    return a - dp1.attenuation(M @ BASE, A0 * r ** -B0, G, K) + g[:, None]


def truth(n=40, scale=1.0, seed=0):
    r = np.random.default_rng(seed)
    dc = np.zeros((n, 6))
    dc[:, :4] = BASE[:4] * r.uniform(-0.2, 0.2, (n, 4)) * scale
    return dc, r.uniform(-0.1, 0.1, n) * scale, r.uniform(-0.05, 0.05, n)


def problem(mode, **kw):
    kw = {"reference_offset": True, "held": HELD, **kw}
    return Problem(WL, M, NAMES, mode, False, g=G, boundary_k=K, baselines=BASE, a0=A0, b0=B0, **kw)


@pytest.mark.parametrize("method", ["fast", "exact"])
def test_dp1_recovers_offset(method):
    dc, db, g = truth(8 if method == "exact" else 40)
    o = fit(problem(DELTA_P1_MODEL), spectra(dc, db, g), np.ones_like(WL), method=method)
    assert o["converged"].all()
    np.testing.assert_allclose(o["offset"], g, atol=1e-7)
    np.testing.assert_allclose(o["b"], B0 + db, atol=1e-5)
    np.testing.assert_allclose(o["HbO2"], dc[:, 0], atol=1e-7)


def test_offset_is_off_by_default_and_limited():
    dc, db, g = truth()
    y = spectra(dc, db, g)
    assert "offset" not in fit(problem(DELTA_P1_MODEL, reference_offset=False), y, np.ones_like(WL))
    assert not Problem(WL, M, NAMES, "free_scattering", False, reference_offset=True).has_offset
    o = fit(problem(DELTA_P1_MODEL, offset_max=0.02), y, np.ones_like(WL))
    assert np.abs(o["offset"]).max() <= 0.02
    assert o["at_bound"][np.abs(g) > 0.04].all()


def test_slope_design_is_dp1_jacobian():
    p, q = problem(LINEAR_SLOPE_MODEL), problem(DELTA_P1_MODEL)
    PL = dp1.pathlength(M @ BASE, A0 * (WL / 500.0) ** -B0, G, K)
    J = q.jacobian(q.dp1_start(1)[:, :-1], None, np.array([B0]))[0]  # columns: c…, a, offset, b
    np.testing.assert_allclose(p.design(PL), J[:, [0, 1, 2, 3, 4, 5, 8, 7]], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("method", ["fast", "exact"])
def test_slope_recovers_small_changes(method):
    dc, db, g = truth(8 if method == "exact" else 40, scale=1e-3)
    PL = dp1.pathlength(M @ BASE, A0 * (WL / 500.0) ** -B0, G, K)
    o = fit(problem(LINEAR_SLOPE_MODEL), spectra(dc, db, g), PL, method=method)
    np.testing.assert_allclose(o["offset"], g, atol=1e-6)
    np.testing.assert_allclose(o["delta_b"], db, atol=2e-6)
    np.testing.assert_allclose(o["HbO2"], dc[:, 0], atol=3e-8)
    assert np.all(o["water"] == 0) and np.all(np.isnan(o["se_water"]))


@pytest.mark.parametrize("mode,pl", [(DELTA_P1_MODEL, "constant"), (LINEAR_SLOPE_MODEL, "delta_p1"),
                                     (LINEAR_SLOPE_MODEL, "jacques")])
def test_pipeline(tmp_path, mode, pl):
    dc, db, g = truth(64)
    dc[0], db[0], g[0] = 0, 0, 0
    R = 0.3 * np.exp(-spectra(dc, db, g)).reshape(1, 8, 8, -1)
    write_mat(tmp_path / "c.mat", R, WL)
    cfg = Config()
    cfg.data.file, cfg.reference.pixel, cfg.solver.cores = str(tmp_path / "c.mat"), [0, 0], 1
    cfg.model.mode, cfg.pathlength.mode, cfg.model.reference_offset = mode, pl, True
    cfg.model.held_chromophores = ["water", "fat"]
    cfg = Config.from_dict(cfg.to_dict())
    res = run(cfg)
    assert {"offset", "b", "delta_b", "StO2"} <= set(res.maps)
    assert np.corrcoef(res.maps["offset"].ravel(), g)[0, 1] > 0.99
    pix = res.pixel_fit(res_data(cfg), 0, 3, 3)
    if mode == LINEAR_SLOPE_MODEL:
        np.testing.assert_allclose(sum(pix["components"].values()), pix["fitted"], atol=1e-5)
    res.save(tmp_path / "out")


def res_data(cfg):
    from spectrafit.io import load_data
    return load_data(cfg.data)


def test_slope_needs_model_pathlength():
    cfg = Config()
    cfg.model.mode, cfg.pathlength.mode = LINEAR_SLOPE_MODEL, "constant"
    with pytest.raises(ValueError, match="delta_p1 or jacques"):
        cfg.validate()


# ------------------------------------------------------------------ defaults, labels, spectra, references
def test_defaults_and_older_settings_files():
    cfg = Config()
    assert (cfg.model.mode, cfg.pathlength.mode, cfg.model.reference_offset) == (DELTA_P1_MODEL, "delta_p1", True)
    old = Config.from_dict({"model": {"mode": DELTA_P1_MODEL}, "pathlength": {"mode": "constant"}})
    assert not old.model.reference_offset and old.pathlength.mode == "constant"
    assert Config.from_dict(cfg.to_dict()).model.reference_offset


def test_template_matches_the_defaults():
    from importlib import resources

    import yaml

    d = yaml.safe_load((resources.files("spectrafit") / "data" / "config_template.yaml").read_text(encoding="utf-8"))
    cfg, ref = Config.from_dict({k: d[k] for k in ("model", "pathlength")}), Config()
    assert cfg.model == ref.model and cfg.pathlength == ref.pathlength


@pytest.mark.parametrize("name,start", [("oxCytc", 500), ("redCytc", 500), ("oxCytb", 402), ("redCytb", 402)])
def test_cytochrome_spectra_have_no_zero_padding(name, start):
    c = ChromophoreLibrary(include_user_dir=False).get(name)
    assert c.range == (start, 1000) and c.values[:100].min() > 0
    with pytest.raises(ValueError, match="only tabulated from"):
        c.absorption([start - 1.0])


@pytest.mark.parametrize("axes", ["HWB", "WHB", "BHW", "BWH"])
@pytest.mark.parametrize("shape", [(8, 8), (6, 9)])
@pytest.mark.parametrize("line", [False, True])
def test_references_follow_the_axis_order(tmp_path, axes, shape, line):
    from scipy.io import savemat

    r = np.random.default_rng(0)
    H, W = shape
    R = r.uniform(0.2, 0.8, (H, W, 40))
    white, dark = r.uniform(800, 1200, (1 if line else H, W, 40)), r.uniform(5, 20, (1 if line else H, W, 40))
    order = ["HWB".index(a) for a in axes]
    savemat(tmp_path / "w.mat", {"raw": (R * (white - dark) + dark).transpose(order), "white": white.transpose(order),
                                 "dark": dark.transpose(order), "wavelengths": np.arange(500, 900, 10.0)})
    cfg = Config()
    d = cfg.data
    d.file, d.variable, d.axes, d.is_reflectance = str(tmp_path / "w.mat"), "raw", axes, False
    d.white_reference, d.dark_reference = "white", "dark"
    np.testing.assert_allclose(res_data(cfg).cube[0], R, rtol=1e-4)


def test_empirical_scattering_is_labelled_as_empirical(tmp_path):
    from number_cubes import make_cube

    s = make_cube(shape=(6, 6), mode="free_scattering", a0=5)
    write_mat(tmp_path / "c.mat", s["cube"], s["wavelengths"])
    cfg = Config()
    cfg.data.file, cfg.reference.pixel, cfg.solver.cores = str(tmp_path / "c.mat"), [0, 0], 1
    for mode, keys in (("free_scattering", ("a", "b", "delta_a", "delta_b")), ("fixed_b", ("delta_a",))):
        cfg.model.mode = mode
        cfg.model.reference_scattering.method = "manual"
        res = run(cfg)
        assert all("not tissue scattering" in res.labels[k] for k in keys)
        assert "empirical scattering term" in res.pixel_fit(res_data(cfg), 0, 1, 1)["components"]


def test_default_settings_recover_known_changes(tmp_path):
    """The whole program with its default settings: read a file, fit, and compare with the known changes."""
    dc, db, g = truth(400)
    dc[0], db[0], g[0] = 0, 0, 0
    noise = np.random.default_rng(1).normal(0, 0.001, (400, WL.size))
    write_mat(tmp_path / "c.mat", (0.3 * np.exp(-spectra(dc, db, g)) * (1 + noise)).reshape(1, 20, 20, -1), WL)
    cfg = Config()
    cfg.data.file, cfg.reference.pixel, cfg.solver.cores = str(tmp_path / "c.mat"), [0, 0], 1
    res = run(cfg)
    for k, name in enumerate(("HbO2", "HHb")):
        assert np.nanpercentile(np.abs(res.maps[name].ravel() - dc[:, k]), 95) < 0.1 * np.ptp(dc[:, k])
