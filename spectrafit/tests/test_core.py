"""Tests on synthetic data with known answers."""

import math
from pathlib import Path

import numpy as np
import pytest

from spectrafit.chromophores import (Chromophore, ChromophoreLibrary, absorption_matrix, read_chromophore_file,
                                     write_chromophore_file)
from spectrafit.config import Config
from spectrafit.io import load_data
from spectrafit.pathlength import global_pathlength
from spectrafit.pipeline import run
from spectrafit.synthetic import make_cube, write_mat

CHROMS = ["HbO2", "HHb", "oxCCO", "redCCO", "water", "fat"]


def _cfg(tmp_path, mat, mode="free_scattering", ref="pixel", **kw):
    cfg = Config()
    cfg.data.file = str(mat)
    cfg.data.binning = 1
    cfg.reference.type = ref
    cfg.reference.pixel = [0, 0]
    cfg.model.mode = mode
    cfg.pathlength.mode = "constant"  # the synthetic cubes use a 1 cm pathlength …
    cfg.model.reference_offset = False  # … and have no brightness offset
    cfg.output.folder = str(tmp_path / "out")
    for k, v in kw.items():
        sec, attr = k.split("__")
        setattr(getattr(cfg, sec), attr, v)
    return cfg


def _rel_err(est, true):
    m = np.isfinite(est)
    scale = max(np.abs(true[m]).max(), 1e-12)
    return np.abs(est[m] - true[m]).max() / scale


# ------------------------------------------------------------------ chromophores
def test_unit_conversion_matches_research_code():
    lib = ChromophoreLibrary(include_user_dir=False)
    c = lib.get("HbO2")
    wl = np.array([550.0, 600.0])
    raw = np.interp(wl, c.wavelengths, c.values)
    assert np.allclose(c.absorption(wl), raw * math.log(10) / 1000)  # research code: *LN10 /1000
    w = lib.get("water")
    assert np.allclose(w.absorption(wl), np.interp(wl, w.wavelengths, w.values))


def test_custom_chromophore_roundtrip(tmp_path):
    wl = np.arange(450, 800, 2.0)
    ch = Chromophore("dye", wl, np.exp(-((wl - 620) / 30) ** 2) * 1e4, "eps10_per_mM_cm", baseline=0.01)
    p = write_chromophore_file(ch, tmp_path / "dye.csv")
    back = read_chromophore_file(p)
    assert back.name == "dye" and back.unit == "eps10_per_mM_cm" and back.baseline == 0.01
    assert np.allclose(back.absorption([620.0]), 1e4 * math.log(10))
    with pytest.raises(ValueError):
        back.absorption([440.0])  # outside its range


# ------------------------------------------------------------------ reading data
@pytest.mark.parametrize("v73", [False, True])
def test_mat_versions_and_wavelengths(tmp_path, v73):
    sim = make_cube(shape=(12, 10), mode="no_scattering")
    p = write_mat(tmp_path / "c.mat", sim["cube"], sim["wavelengths"], v73=v73)
    cfg = Config()
    cfg.data.file = str(p)
    d = load_data(cfg.data)
    assert d.cube.shape == (1, 12, 10, 127)
    assert np.allclose(d.cube, sim["cube"], rtol=1e-6)
    assert np.allclose(d.wavelengths, sim["wavelengths"])


def test_axis_order_binning_crop(tmp_path):
    sim = make_cube(shape=(16, 12), mode="no_scattering")
    cube = sim["cube"][0]
    from scipy.io import savemat

    savemat(tmp_path / "b.mat", {"img": np.transpose(cube, (2, 0, 1))})  # B×H×W, no wavelength variable
    cfg = Config()
    cfg.data.file = str(tmp_path / "b.mat")
    cfg.data.wavelengths = {"start": 385, "step": 5}
    cfg.data.crop = [2, 14, 1, 11]
    cfg.data.binning = 2
    d = load_data(cfg.data)
    assert d.axes == "BHW"
    expected = cube[2:14, 1:11].reshape(6, 2, 5, 2, 127).mean(axis=(1, 3))
    assert np.allclose(d.cube[0], expected, rtol=1e-6)
    assert d.to_working(2, 1) == (0, 0) and d.to_original(1, 1) == (4, 3)


def test_raw_calibration_with_offset(tmp_path):
    rng = np.random.default_rng(0)
    H, W, B = 6, 5, 127
    R = rng.uniform(0.1, 0.8, (H, W, B))
    white = rng.uniform(900, 1000, (1, W, B))
    dark = rng.uniform(5, 10, (1, W, B))
    raw = R * (white - dark) + dark
    from scipy.io import savemat

    savemat(tmp_path / "raw.mat", {"raw": raw, "white": white, "dark": dark,
                                   "wavelengths": np.arange(385, 1016, 5.0)})
    cfg = Config()
    cfg.data.file = str(tmp_path / "raw.mat")
    cfg.data.variable = "raw"
    cfg.data.is_reflectance = False
    cfg.data.white_reference = "white"
    cfg.data.dark_reference = "dark"
    d = load_data(cfg.data)
    assert np.allclose(d.cube[0], R, rtol=1e-5)  # no offset is added by default
    assert not any("offset" in n for n in d.notes)
    cfg.data.normalisation_offset = 0.1  # older settings files: still applied, with a warning
    d = load_data(cfg.data)
    assert np.allclose(d.cube[0], R + 0.1, rtol=1e-5)
    assert any("offset of 0.1" in n and "distorts" in n for n in d.notes)


def test_time_series_4d_and_files(tmp_path):
    sim = make_cube(shape=(8, 8), mode="no_scattering", n_frames=3)
    write_mat(tmp_path / "ts.mat", sim["cube"], sim["wavelengths"])
    cfg = Config()
    cfg.data.file = str(tmp_path / "ts.mat")
    d = load_data(cfg.data)
    assert d.axes == "HWBT" and d.cube.shape == (3, 8, 8, 127)
    assert np.allclose(d.cube, sim["cube"], rtol=1e-6)
    for t in range(3):
        write_mat(tmp_path / f"frame_{t + 1}.mat", sim["cube"][t:t + 1], sim["wavelengths"])
    cfg.data.file = str(tmp_path / "frame_*.mat")
    cfg.data.frames = [1, 3]
    d2 = load_data(cfg.data)
    assert d2.cube.shape == (2, 8, 8, 127) and np.allclose(d2.cube, sim["cube"][1:3], rtol=1e-6)


# ------------------------------------------------------------------ recovery
@pytest.mark.parametrize("mode", ["no_scattering", "fixed_b", "free_scattering"])
@pytest.mark.parametrize("pathlength", ["constant", "gray_matter_table"])
def test_recovery_all_modes(tmp_path, mode, pathlength):
    absolute = False  # absolute Beer–Lambert fits are not offered (see test_absolute_beer_lambert_is_rejected)
    wl_all = np.arange(385, 1016, 5.0)
    PL = None
    if pathlength == "gray_matter_table":  # the pathlength multiplies absorption only, not the scattering term
        from spectrafit.pathlength import gray_matter_table

        PL = np.interp(wl_all, *gray_matter_table())
    sim = make_cube(shape=(14, 14), mode=mode, absolute=absolute, a0=20, b0=1.2, fixed_b=1.2, seed=1, pathlength=PL)
    mat = write_mat(tmp_path / "s.mat", sim["cube"], sim["wavelengths"])
    cfg = _cfg(tmp_path, mat, mode=mode, ref="pixel")
    cfg.pathlength.mode = pathlength
    cfg.spectral.range = [500, 900]
    cfg.model.fixed_b = 1.2
    cfg.model.reference_scattering.method = "manual"
    cfg.model.reference_scattering.a0, cfg.model.reference_scattering.b0 = 20, 1.2
    res = run(cfg)
    for name in CHROMS:  # data are stored as float32, which limits the precision
        assert _rel_err(res.maps[name][0], sim[name][0]) < 2e-3, name
    if mode == "fixed_b":
        key = "a" if absolute else "delta_a"
        assert _rel_err(res.maps[key][0], sim[key][0]) < 2e-3
    if mode == "free_scattering":
        assert _rel_err(res.maps["a"][0], sim["a"][0]) < 1e-3
        assert _rel_err(res.maps["b"][0], sim["b"][0]) < 1e-3
    if absolute:
        assert _rel_err(res.maps["offset"][0], sim["offset"][0]) < 1e-3
    assert np.nanmax(res.maps["residual_rms"]) < 1e-5 * max(1.0, float(np.nanmax(np.abs(-np.log(sim["cube"])))))


@pytest.mark.parametrize("mode", ["no_scattering", "fixed_b", "free_scattering"])
def test_absolute_beer_lambert_is_rejected(tmp_path, mode):
    """Without a reference only the δ-P1 reflectance model is available: the Beer–Lambert pathlengths are
    differential pathlengths, which do not describe the absolute attenuation."""
    cfg = Config()
    cfg.reference.type = "none"
    cfg.model.mode = mode
    with pytest.raises(ValueError, match="only available with the δ-P1 reflectance"):
        cfg.validate()
    cfg.model.mode = "delta_p1_reflectance"
    cfg.validate()


def test_constant_pathlength_warning_and_sto2_label(tmp_path):
    sim = make_cube(shape=(8, 8), mode="no_scattering", seed=2)
    mat = write_mat(tmp_path / "c.mat", sim["cube"], sim["wavelengths"])
    cfg = _cfg(tmp_path, mat, mode="no_scattering")
    res = run(cfg)  # default range 530–750 nm, constant 1 cm
    assert any("constant pathlength" in n and "550 nm" in n for n in res.notes)
    assert "constant pathlength of 1 cm (unitary)" in res.labels["StO2"]
    cfg.spectral.range = [700, 900]
    res = run(cfg)
    assert not any("constant pathlength" in n for n in res.notes)
    cfg.spectral.range = [530, 750]
    cfg.pathlength.mode = "gray_matter_table"
    res = run(cfg)
    assert not any("constant pathlength" in n for n in res.notes)
    assert "constant pathlength" not in res.labels["StO2"]


def test_grid_search_finds_reference_scattering(tmp_path):
    sim = make_cube(shape=(24, 24), mode="free_scattering", a0=33.333333, b0=1.6, seed=4)
    mat = write_mat(tmp_path / "g.mat", sim["cube"], sim["wavelengths"])
    cfg = _cfg(tmp_path, mat)
    cfg.model.reference_scattering.grid_binning = 2
    res = run(cfg)
    assert abs(res.a0 - 100 / 3) < 1e-6 and abs(res.b0 - 1.6) < 1e-9
    assert _rel_err(res.maps["HbO2"][0], sim["HbO2"][0]) < 1e-3


@pytest.mark.parametrize("pl_mode", ["gray_matter_table", "delta_p1", "jacques"])
def test_recovery_with_tissue_pathlength(tmp_path, pl_mode):
    cfg0 = Config()
    cfg0.pathlength.mode = pl_mode
    lib = ChromophoreLibrary(include_user_dir=False)
    chroms = [lib.get(n) for n in CHROMS]
    wl = np.arange(385, 1016, 5.0)
    sel = (wl >= 530) & (wl <= 750)
    M = absorption_matrix(chroms, wl[sel])
    PL_fit = global_pathlength(cfg0.pathlength, wl[sel], M, np.array([c.baseline for c in chroms]))
    PL_full = np.ones_like(wl)
    PL_full[sel] = PL_fit
    sim = make_cube(shape=(10, 10), mode="free_scattering", pathlength=PL_full, seed=2)
    mat = write_mat(tmp_path / "p.mat", sim["cube"], sim["wavelengths"])
    cfg = _cfg(tmp_path, mat)
    cfg.pathlength.mode = pl_mode
    cfg.model.reference_scattering.method = "manual"
    cfg.model.reference_scattering.a0, cfg.model.reference_scattering.b0 = 20, 1.2
    res = run(cfg)
    assert _rel_err(res.maps["HbO2"][0], sim["HbO2"][0]) < 1e-3
    assert _rel_err(res.maps["b"][0], sim["b"][0]) < 1e-3


# ------------------------------------------------------------------ δ-P1 reflectance model
def _dp1_cube(tmp_path, shape=(8, 9), n_frames=1, held=(), a_free=False, noise=0.0, seed=0, name="dp1.mat"):
    """Reflectance cube made with the δ-P1 forward model. Pixel (0, 0) of every frame is baseline tissue, and so is
    all of frame 0 of a time series (the model takes the reference as baseline tissue)."""
    from spectrafit import dp1

    lib = ChromophoreLibrary(include_user_dir=False)
    chroms = [lib.get(n) for n in CHROMS]
    base = np.array([c.baseline for c in chroms])
    wl = np.arange(500.0, 1001.0, 5.0)  # the CCO spectra start at 500 nm
    M = absorption_matrix(chroms, wl)
    rng = np.random.default_rng(seed)
    n = n_frames * shape[0] * shape[1]
    c = np.tile(base, (n, 1))
    c[:, 0] *= rng.uniform(0.4, 2.5, n)
    c[:, 1] *= rng.uniform(0.4, 3.0, n)
    c[:, 2] *= rng.uniform(0.6, 1.4, n)
    c[:, 3] *= rng.uniform(0.6, 1.4, n)
    for j, nm in enumerate(CHROMS):
        if nm in held:
            c[:, j] = base[j]
    a = rng.uniform(25.0, 60.0, n) if a_free else np.full(n, 40.8)
    b = rng.uniform(2.0, 4.0, n)
    ref = np.arange(n_frames) * shape[0] * shape[1]  # pixel (0, 0) of each frame
    if n_frames > 1:
        ref = np.unique(np.concatenate([ref, np.arange(shape[0] * shape[1])]))  # all of frame 0
    c[ref], a[ref], b[ref] = base, 40.8, 3.089
    R = np.exp(-dp1.attenuation(c @ M.T, a[:, None] * (wl / 500) ** -b[:, None], 0.9, dp1.carp_boundary_factor(1.36)))
    R = R * (1 + noise * rng.standard_normal(R.shape))
    cube = R.reshape(n_frames, shape[0], shape[1], wl.size)
    truth = {"c": c.reshape(n_frames, *shape, -1), "a": a.reshape(n_frames, *shape), "b": b.reshape(n_frames, *shape),
             "base": base, "M": M, "wl": wl}
    return write_mat(tmp_path / name, cube, wl), truth


def test_dp1_reflectance_matches_paper_and_research_pathlength():
    """Closed form = Carp et al. (2004) α + β form; ∂A/∂μa = the research code's CARP formula; exact derivatives."""
    from spectrafit import dp1
    from spectrafit._pathlength_formulas import carp_dA_dmua

    rng = np.random.default_rng(1)
    mua, mus = 10 ** rng.uniform(-3, 2, 5000), 10 ** rng.uniform(0, 2.5, 5000)
    g, k = rng.uniform(0.5, 0.98, 5000), dp1.carp_boundary_factor(rng.uniform(1.33, 1.5, 5000))
    muss, gs = mus * (1 + g), g / (1 + g)  # paper: φ_d(0)/(2k) = (α + β)/(2k)
    mut, mutr = mua + muss, mua + mus
    mueff, h = np.sqrt(3 * mua * mutr), 2 / (3 * mutr)
    alpha = 3 * muss * (mut + gs * mua) / (mueff ** 2 - mut ** 2)
    beta = (-alpha * (1 + k * h * mut) - 3 * k * h * gs * muss) / (1 + k * h * mueff)
    far = np.abs(mueff ** 2 - mut ** 2) > 1e-3 * mut ** 2  # away from the paper form's removable singularity
    R = dp1.reflectance(mua, mus, g, k)
    np.testing.assert_allclose(R[far], ((alpha + beta) / (2 * k))[far], rtol=1e-9)
    assert np.all((R > 0) & (R < 1)) and abs(dp1.reflectance(1e-14, 30.0, 0.85, 2.7) - 1) < 1e-6
    A, dA, dS = dp1.attenuation_and_derivatives(mua, mus, g, k)
    with np.errstate(all="ignore"):
        np.testing.assert_allclose(dA[far], carp_dA_dmua(mua, mus, g, k)[far], rtol=1e-7)
    e = 1e-6
    fd_a = (dp1.attenuation(mua * (1 + e), mus, g, k) - dp1.attenuation(mua * (1 - e), mus, g, k)) / (2 * e * mua)
    fd_s = (dp1.attenuation(mua, mus * (1 + e), g, k) - dp1.attenuation(mua, mus * (1 - e), g, k)) / (2 * e * mus)
    np.testing.assert_allclose(dA, fd_a, rtol=1e-6)
    np.testing.assert_allclose(dS, fd_s, rtol=1e-5, atol=1e-6 * np.abs(dA).max())
    np.testing.assert_allclose(dp1.attenuation(2 * mua, 2 * mus, g, k), A, rtol=0, atol=1e-12)  # depends on μs′/μa only
    # smooth where the paper form divides 0 by 0 (μeff = μt*, here at μs′/μa ≈ 0.669 for g = 0.85)
    x = np.array([0.6689853156356765 * (1 - 1e-6), 0.6689853156356765, 0.6689853156356765 * (1 + 1e-6)])
    pl = dp1.pathlength(20.0 / x, 20.0, 0.85, 2.7)
    assert np.all(np.isfinite(pl)) and abs(pl[0] - 2 * pl[1] + pl[2]) < 1e-9 * pl[1]  # no spike


@pytest.mark.parametrize("ref", ["pixel", "none", "frame"])
def test_dp1_model_recovery(tmp_path, ref):
    """Noise-free δ-P1 data: concentrations, b, StO₂ and every pixel's pathlength are recovered."""
    from spectrafit import dp1

    mat, t = _dp1_cube(tmp_path, n_frames=2 if ref == "frame" else 1)
    cfg = _cfg(tmp_path, mat, mode="delta_p1_reflectance", ref=ref)
    if ref == "frame":
        cfg.reference.frame = [0]
    res = run(cfg)
    frames = [1] if ref == "frame" else [0]
    for f in frames:
        for j, nm in enumerate(CHROMS[:4]):  # haemoglobins and CCO; float32 data limit the precision
            est = res.maps[nm][f] + (0 if ref == "none" else t["base"][j])
            assert _rel_err(est, t["c"][f, ..., j]) < 1e-4, nm
        assert np.nanmax(np.abs(res.maps["b"][f] - t["b"][f])) < 1e-4
        st = 100 * t["c"][f, ..., 0] / (t["c"][f, ..., 0] + t["c"][f, ..., 1])
        assert np.nanmax(np.abs(res.maps["StO2"][f] - st)) < 1e-2
    assert np.all(res.maps["flag"][np.isfinite(res.maps["flag"])] == 0)
    assert res.pathlength.shape == res.maps["HbO2"].shape + (res.wavelengths.size,)
    f = frames[0]  # the pathlength map is each pixel's ∂A/∂μa at its true optics
    sel = np.isin(t["wl"], res.wavelengths)
    mua = t["c"][f] @ t["M"][sel].T
    mus = t["a"][f][..., None] * (res.wavelengths / 500) ** -t["b"][f][..., None]
    np.testing.assert_allclose(res.pathlength[f], dp1.pathlength(mua, mus, 0.9, dp1.carp_boundary_factor(1.36)),
                               rtol=1e-3)
    assert any(n.startswith("Absolute scale anchored by: scattering amplitude held") for n in res.notes)
    assert np.all(np.isnan(res.maps["se_a"]))  # held parameters have no standard error
    assert np.isfinite(res.maps["se_HbO2"][frames[0]]).any()
    fit = res.pixel_fit(load_data(cfg.data), frames[0], 3, 4)
    np.testing.assert_allclose(fit["fitted"], fit["measured"], atol=1e-4)
    files = res.save()
    pl_csv = np.loadtxt(next(f for f in files if f.name == "pathlength_used.csv"), delimiter=",", skiprows=1)
    np.testing.assert_allclose(pl_csv[:, 1], np.nanmean(res.pathlength.reshape(-1, res.wavelengths.size), axis=0),
                               rtol=1e-5)


def test_dp1_model_water_anchor(tmp_path):
    """With a free, water held at its baseline and a range reaching the 970 nm water band fix the scale."""
    mat, t = _dp1_cube(tmp_path, held=("water", "fat"), a_free=True)
    cfg = _cfg(tmp_path, mat, mode="delta_p1_reflectance", ref="none")
    cfg.spectral.range = [500, 1000]
    cfg.model.fix_scattering_amplitude = False
    cfg.model.held_chromophores = ["water", "fat"]
    res = run(cfg)
    assert _rel_err(res.maps["a"][0], t["a"][0]) < 1e-4
    assert _rel_err(res.maps["HbO2"][0], t["c"][0, ..., 0]) < 1e-4
    np.testing.assert_allclose(res.maps["water"][0], t["base"][CHROMS.index("water")], rtol=1e-6)
    assert np.all(np.isnan(res.maps["se_water"])) and np.isfinite(res.maps["se_a"]).all()
    assert any("held at baseline: water = 0.73, fat = 0.1" in n for n in res.notes)


def test_dp1_model_fast_matches_exact(tmp_path):
    mat, _ = _dp1_cube(tmp_path, shape=(4, 5), noise=0.003, seed=3)
    out = {}
    for method in ("fast", "exact"):
        cfg = _cfg(tmp_path, mat, mode="delta_p1_reflectance")
        cfg.solver.method = method
        out[method] = run(cfg)
    rf, re = out["fast"].maps["residual_rms"], out["exact"].maps["residual_rms"]
    assert np.all(rf <= re * (1 + 1e-6) + 1e-9)  # the fast solver is never worse
    assert _rel_err(out["fast"].maps["HbO2"][0], out["exact"].maps["HbO2"][0]) < 1e-3


def test_dp1_model_needs_an_anchor_and_valid_settings(tmp_path):
    with pytest.raises(ValueError, match="anchor"):
        Config.from_dict({"model": {"mode": "delta_p1_reflectance", "fix_scattering_amplitude": False}})
    mat, _ = _dp1_cube(tmp_path, shape=(3, 3))
    cfg = _cfg(tmp_path, mat, mode="delta_p1_reflectance")
    cfg.model.fix_scattering_amplitude = False
    cfg.model.held_chromophores = ["oxCytc"]  # not selected
    with pytest.raises(ValueError, match="not selected: oxCytc"):
        run(cfg)
    cfg.chromophores.names = CHROMS + ["oxCytc"]  # selected, but its baseline is 0: no anchor
    with pytest.raises(ValueError, match="anchor"):
        run(cfg)
    cfg = _cfg(tmp_path, mat, mode="delta_p1_reflectance")
    cfg.pathlength.tissue.a = 150.0  # above a max = 100
    with pytest.raises(ValueError, match="a max"):
        run(cfg)


@pytest.mark.parametrize("extra", [False, True])
def test_dp1_model_runs_with_any_chromophore_set(tmp_path, extra):
    sim = make_cube(shape=(6, 6), mode="free_scattering", seed=5)
    mat = write_mat(tmp_path / "x.mat", sim["cube"], sim["wavelengths"])
    cfg = _cfg(tmp_path, mat, mode="delta_p1_reflectance")
    if extra:  # a new chromophore with no baseline, plus cytochrome c
        wl = np.arange(400, 1001, 1.0)
        dye = Chromophore("dye", wl, 2e3 * np.exp(-((wl - 650) / 20) ** 2), "eps10_per_mM_cm")
        cfg.chromophores.extra_files = [str(write_chromophore_file(dye, tmp_path / "dye.csv"))]
        cfg.chromophores.names = CHROMS + ["oxCytc"]
    res = run(cfg)
    assert res.pathlength.ndim == 4 and np.all(res.pathlength[np.isfinite(res.pathlength)] > 0)
    assert np.isfinite(res.maps["HbO2"]).all()
    if extra:  # absolute concentrations stay ≥ 0: a chromophore with baseline 0 can only increase
        assert np.nanmin(res.maps["dye"]) >= 0 and np.nanmin(res.maps["oxCytc"]) >= 0


def test_dp1_model_parallel_matches_serial(tmp_path):
    mat, _ = _dp1_cube(tmp_path, shape=(64, 64), noise=0.002, seed=11)
    out = {}
    for cores in (1, 2):
        cfg = _cfg(tmp_path, mat, mode="delta_p1_reflectance")
        cfg.solver.cores = cores
        out[cores] = run(cfg)
    assert any("2 processor cores" in n for n in out[2].notes)
    for k in ("HbO2", "HHb", "b", "residual_rms", "se_HbO2", "flag"):
        np.testing.assert_allclose(out[2].maps[k], out[1].maps[k], rtol=1e-6, atol=1e-9, equal_nan=True)  # float32
    np.testing.assert_allclose(out[2].pathlength, out[1].pathlength, rtol=1e-6, equal_nan=True)


def test_fast_matches_exact_solver(tmp_path):
    sim = make_cube(shape=(5, 5), mode="free_scattering", noise=0.003, seed=7)
    mat = write_mat(tmp_path / "e.mat", sim["cube"], sim["wavelengths"])
    out = {}
    for method in ("fast", "exact"):
        cfg = _cfg(tmp_path, mat)
        cfg.solver.method = method
        cfg.model.reference_scattering.method = "manual"
        cfg.model.reference_scattering.a0, cfg.model.reference_scattering.b0 = 20, 1.2
        out[method] = run(cfg)
    # with noise both are local optima of the same problem; the fast one should never be worse
    assert np.all(out["fast"].maps["residual_rms"] <= out["exact"].maps["residual_rms"] * (1 + 1e-5) + 1e-8)
    assert _rel_err(out["fast"].maps["HbO2"][0], out["exact"].maps["HbO2"][0]) < 0.05


def test_matches_research_code_model(tmp_path):
    """Our free-scattering model and the research code's compute_delta_A agree term by term.

    The research code computes ΔA = PL·(M Δc + S). SpectraFit multiplies only the absorption by the
    pathlength, ΔA = PL·M Δc + S, so its absorption part equals the research code's with no scattering
    change (a = a0, b = b0), and its scattering part equals the research code's with Δc = 0 and PL = 1."""
    import importlib.util

    rc_file = Path(__file__).resolve().parents[2] / "src" / "scattering_model" / "scatter.py"
    if not rc_file.exists():
        pytest.skip("research code not present (standalone copy of the spectrafit folder)")
    spec = importlib.util.spec_from_file_location("rc_scatter", rc_file)
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    from spectrafit.model import Problem

    lib = ChromophoreLibrary(include_user_dir=False)
    wl = np.arange(530, 751, 5.0)
    M = absorption_matrix([lib.get(n) for n in CHROMS], wl)
    PL = np.linspace(0.5, 1.5, wl.size)
    dc = np.array([0.01, -0.005, 0.002, -0.001, 0.03, -0.02])
    p = Problem(wavelengths=wl, M=M, names=CHROMS, mode="free_scattering", absolute=False, a0=20, b0=1.2)
    ours = p.predict(np.append(dc, 25.0)[None], PL, np.array([1.5]))[0]
    absorption = rc.compute_delta_A(M=M, delta_c_i=dc, a_i=20.0, b_i=1.2, b_0=1.2, a_0=20, x=wl, PL=PL)
    scattering = rc.compute_delta_A(M=M, delta_c_i=0 * dc, a_i=25.0, b_i=1.5, b_0=1.2, a_0=20, x=wl,
                                    PL=np.ones_like(wl))
    assert np.allclose(ours, absorption + scattering, rtol=1e-12)
    # with a unitary pathlength the two models are identical
    ones = np.ones_like(wl)
    assert np.allclose(p.predict(np.append(dc, 25.0)[None], ones, np.array([1.5]))[0],
                       rc.compute_delta_A(M=M, delta_c_i=dc, a_i=25.0, b_i=1.5, b_0=1.2, a_0=20, x=wl, PL=ones),
                       rtol=1e-12)


# ------------------------------------------------------------------ references, masks, export
def test_reference_types(tmp_path):
    sim = make_cube(shape=(12, 12), mode="no_scattering", seed=3)
    mat = write_mat(tmp_path / "r.mat", sim["cube"], sim["wavelengths"])
    # ROI around the reference pixel only
    cfg = _cfg(tmp_path, mat, mode="no_scattering", ref="roi")
    cfg.reference.roi = [[-0.49, -0.49], [-0.49, 0.49], [0.49, 0.49], [0.49, -0.49]]
    r1 = run(cfg)
    assert _rel_err(r1.maps["HbO2"][0], sim["HbO2"][0]) < 1e-4
    # reference from a file
    spec = tmp_path / "ref.csv"
    np.savetxt(spec, np.column_stack([sim["wavelengths"], sim["cube"][0, 0, 0]]), delimiter=",",
               header="wavelength_nm,reflectance")
    cfg = _cfg(tmp_path, mat, mode="no_scattering", ref="file")
    cfg.reference.file = str(spec)
    r2 = run(cfg)
    assert _rel_err(r2.maps["HbO2"][0], sim["HbO2"][0]) < 1e-4


@pytest.mark.parametrize("file_format", ["npy", "mat", "mat73"])
def test_binary_reference_fit(tmp_path, file_format):
    """HyperProbe reference vectors work in the same pipeline as a picked pixel."""
    sim = make_cube(shape=(12, 12), mode="no_scattering", seed=3)
    cube = write_mat(tmp_path / "cube.mat", sim["cube"], sim["wavelengths"])
    spectrum = sim["cube"][0, 0, 0]
    path = tmp_path / ("reference.npy" if file_format == "npy" else "reference.mat")
    if file_format == "npy":
        np.save(path, spectrum)
    elif file_format == "mat":
        from scipy.io import savemat

        savemat(path, {"reference_spectrum": spectrum[None]})
    else:
        import h5py

        with h5py.File(path, "w") as f:
            f.create_dataset("reference_spectrum", data=spectrum[:, None])
    cfg = _cfg(tmp_path, cube, mode="no_scattering", ref="file")
    cfg.reference.file = str(path)
    result = run(cfg)
    assert _rel_err(result.maps["HbO2"][0], sim["HbO2"][0]) < 1e-4


def test_legacy_hyperprobe_reference_grid(tmp_path):
    """79-band references retain 510–900 nm even with a 127-band cube."""
    from spectrafit.io import read_reference_spectrum
    from spectrafit.preprocess import attenuation, build_reference

    sim = make_cube(shape=(8, 8), mode="no_scattering", seed=3)
    cube = write_mat(tmp_path / "cube.mat", sim["cube"], sim["wavelengths"])
    wl = np.arange(510.0, 901.0, 5.0)
    spectrum = np.interp(wl, sim["wavelengths"], sim["cube"][0, 0, 0])
    path = tmp_path / "reference.npy"
    np.save(path, spectrum)
    cfg = _cfg(tmp_path, cube, mode="no_scattering", ref="file")
    cfg.reference.file = str(path)
    data = load_data(cfg.data)
    actual_wl, actual_spectrum = read_reference_spectrum(path, data.wavelengths)
    np.testing.assert_array_equal(actual_wl, wl)
    np.testing.assert_array_equal(actual_spectrum, spectrum)
    ref = build_reference(data, cfg.reference)
    idx = np.flatnonzero((data.wavelengths >= 530) & (data.wavelengths <= 750))
    np.testing.assert_allclose(attenuation(data, ref, idx)[0, 0, 0], 0, atol=1e-7)
    with pytest.raises(ValueError, match="covers 510–900"):
        attenuation(data, ref, np.arange(data.wavelengths.size))


@pytest.mark.parametrize("file_format", ["npy_columns", "npy_rows", "mat_wavelengths", "mat_table"])
def test_binary_reference_explicit_wavelengths(tmp_path, file_format):
    from spectrafit.io import read_reference_spectrum

    wl = np.array([550.0, 600.0, 700.0, 800.0])
    values = np.array([0.2, 0.3, 0.4, 0.5])
    path = tmp_path / ("reference.npy" if file_format.startswith("npy") else "reference.mat")
    if file_format.startswith("npy"):
        table = np.column_stack([wl, values])
        np.save(path, table if file_format == "npy_columns" else table.T)
    else:
        from scipy.io import savemat

        contents = ({"wavelengths": wl, "spectrum": values}
                    if file_format == "mat_wavelengths" else {"spectrum": np.column_stack([wl, values])})
        savemat(path, contents)
    actual_wl, actual_values = read_reference_spectrum(path, np.arange(385, 1016, 5.0))
    np.testing.assert_array_equal(actual_wl, wl)
    np.testing.assert_array_equal(actual_values, values)


def test_binary_reference_rejects_ambiguous_data(tmp_path):
    from scipy.io import savemat
    from spectrafit.io import read_reference_spectrum

    wl = np.arange(385, 1016, 5.0)
    np.save(tmp_path / "short.npy", np.ones(10))
    with pytest.raises(ValueError, match="reference has 10 values"):
        read_reference_spectrum(tmp_path / "short.npy", wl)
    savemat(tmp_path / "ambiguous.mat", {"first": np.ones(127), "second": np.ones(127)})
    with pytest.raises(ValueError, match="expected one reference spectrum"):
        read_reference_spectrum(tmp_path / "ambiguous.mat", wl)


def test_polygon_uses_napari_pixel_centres():
    from spectrafit.preprocess import polygon_mask

    polygon = np.array([[1.6, 1.6], [1.6, 2.4], [2.4, 2.4], [2.4, 1.6]])
    for vertices in (polygon, polygon[::-1]):
        mask = polygon_mask((5, 5), [vertices])
        assert np.argwhere(mask).tolist() == [[2, 2]]


def test_invalid_reflectance_is_excluded_after_binning(tmp_path):
    from scipy.io import savemat
    from spectrafit.preprocess import build_reference

    sim = make_cube(shape=(8, 8), mode="no_scattering", realistic=True)
    cube = sim["cube"][0].copy()
    cube[5, 5, 30] = np.nan
    path = tmp_path / "invalid.mat"
    savemat(path, {"Ref_hyper": cube, "wavelengths": sim["wavelengths"]})
    cfg = _cfg(tmp_path, path, mode="no_scattering")
    cfg.data.binning = 2
    data = load_data(cfg.data)
    assert not data.valid_pixels[0, 2, 2] and data.valid_pixels.sum() == 15
    assert any("excluded from fitting" in note for note in data.notes)
    result = run(cfg, data=data)
    assert np.isnan(result.maps["HbO2"][0, 2, 2]) and np.isnan(result.maps["flag"][0, 2, 2])
    cfg.reference.pixel = [5, 5]
    with pytest.raises(ValueError, match="invalid reflectance"):
        build_reference(data, cfg.reference)


def test_fit_rejects_insufficient_or_dependent_bands(tmp_path):
    sim = make_cube(shape=(8, 8), mode="no_scattering", realistic=True)
    path = write_mat(tmp_path / "cube.mat", sim["cube"], sim["wavelengths"])
    cfg = _cfg(tmp_path, path)
    cfg.spectral.range = [530, 540]
    with pytest.raises(ValueError, match="3 wavelengths for 8 fitted parameters"):
        run(cfg)
    cfg.spectral.range = [530, 750]
    # a second copy of HbO2 under another name: two identical columns
    src = Path(__file__).resolve().parents[1] / "src" / "spectrafit" / "data" / "chromophores" / "HbO2.csv"
    copy = tmp_path / "HbO2_copy.csv"
    copy.write_text(src.read_text(encoding="utf-8").replace("# name: HbO2", "# name: HbO2_copy"), encoding="utf-8")
    cfg.chromophores.extra_files = [str(copy)]
    with pytest.raises(ValueError, match="rank deficient"):
        run(cfg)


def test_cached_cube_rejects_changed_data_settings(tmp_path):
    sim = make_cube(shape=(8, 8), mode="no_scattering", realistic=True)
    path = write_mat(tmp_path / "cube.mat", sim["cube"], sim["wavelengths"])
    cfg = _cfg(tmp_path, path, mode="no_scattering")
    data = load_data(cfg.data)
    cfg.data.binning = 2
    with pytest.raises(ValueError, match="Load data"):
        run(cfg, data=data)


def test_time_series_frame_reference(tmp_path):
    sim = make_cube(shape=(8, 8), mode="fixed_b", n_frames=3, seed=8)
    # make frame 0 the per-pixel reference: dividing by it gives ΔA(t) - ΔA(0)
    mat = write_mat(tmp_path / "t.mat", sim["cube"], sim["wavelengths"])
    cfg = _cfg(tmp_path, mat, mode="fixed_b", ref="frame")
    cfg.reference.frame = [0]
    cfg.model.fixed_b = 1.2
    res = run(cfg)
    assert res.maps["HbO2"].shape == (3, 8, 8)
    expected = sim["HbO2"][2] - sim["HbO2"][0]
    assert _rel_err(res.maps["HbO2"][2], expected) < 1e-4
    assert np.nanmax(np.abs(res.maps["HbO2"][0])) < 1e-8


def test_mask_exclude_and_export(tmp_path):
    sim = make_cube(shape=(10, 10), mode="no_scattering", seed=9)
    mat = write_mat(tmp_path / "m.mat", sim["cube"], sim["wavelengths"])
    cfg = _cfg(tmp_path, mat, mode="no_scattering")
    cfg.mask.polygons = [[[0, 0], [0, 5], [5, 5], [5, 0]]]
    cfg.spectral.exclude = [[600, 620]]
    res = run(cfg)
    assert not np.any(np.isin(res.wavelengths, [600, 605, 610, 615, 620]))
    hb = res.maps["HbO2"][0]
    assert np.isfinite(hb[:5, :5]).all() and np.isnan(hb[6:, :]).all()
    files = res.save()
    names = {Path(f).name for f in files}
    assert {"settings.yaml", "results.npz", "results.mat", "summary.csv", "fit_info.json", "HbO2.tif"} <= names
    back = Config.load(Path(cfg.output.folder) / "settings.yaml")
    assert back.mask.polygons == cfg.mask.polygons
    from scipy.io import loadmat

    m = loadmat(Path(cfg.output.folder) / "results.mat")
    assert m["HbO2"].shape == (10, 10)


@pytest.mark.parametrize("frames", [2, 3, 4])
def test_time_series_tiff_preserves_scalar_frames(tmp_path, frames):
    import tifffile

    sim = make_cube(shape=(6, 8), mode="no_scattering", n_frames=frames, seed=2, realistic=True)
    mat = write_mat(tmp_path / "time.mat", sim["cube"], sim["wavelengths"])
    result = run(_cfg(tmp_path, mat, mode="no_scattering"))
    result.save(tmp_path / "export", formats=["tiff"])
    for name in ("HbO2", "flag"):
        path = tmp_path / "export" / "tiff" / f"{name}.tif"
        with tifffile.TiffFile(path) as file:
            assert len(file.pages) == frames
            assert all(page.photometric == tifffile.PHOTOMETRIC.MINISBLACK for page in file.pages)
            assert file.series[0].axes == "TYX"
            np.testing.assert_array_equal(file.asarray(), result.maps[name])


def test_config_aliases_and_validation():
    cfg = Config.from_dict({"pathlength": {"mode": "gray_matter_jacques"}})
    assert cfg.pathlength.mode == "jacques"
    for removed in ("delta_p1_pixelwise", "jacques_pixelwise", "pixelwise_delta_p1_from_unitary"):
        with pytest.raises(ValueError, match="delta_p1_reflectance"):  # removed, with the replacement named
            Config.from_dict({"pathlength": {"mode": removed}})
    with pytest.raises(ValueError):
        Config.from_dict({"model": {"mode": "magic"}})
    with pytest.raises(ValueError):
        Config.from_dict({"modle": {}})


def test_collinearity_warning(tmp_path):
    sim = make_cube(shape=(6, 6), mode="no_scattering", seed=10)
    mat = write_mat(tmp_path / "c.mat", sim["cube"], sim["wavelengths"])
    cfg = _cfg(tmp_path, mat, mode="no_scattering")
    cfg.chromophores.names = CHROMS + ["oxCytb", "redCytb", "oxCytc", "redCytc"]
    res = run(cfg)
    assert res.collinearity["condition_number"] > 1
    assert any("hard to separate" in n for n in res.notes) == (res.collinearity["level"] != "ok")


def test_parallel_matches_serial(tmp_path):
    """Several cores give exactly the same maps and a0/b0 as one core."""
    sim = make_cube(shape=(64, 64), mode="free_scattering", a0=100 / 3, b0=1.2, noise=0.002, seed=11, realistic=True)
    mat = write_mat(tmp_path / "p.mat", sim["cube"], sim["wavelengths"])
    out = {}
    for cores in (1, 2):
        cfg = _cfg(tmp_path, mat)
        cfg.solver.cores = cores
        cfg.model.reference_scattering.grid_binning = 4
        out[cores] = run(cfg)
    assert (out[1].a0, out[1].b0) == (out[2].a0, out[2].b0)
    assert any("2 processor cores" in n for n in out[2].notes)
    for k in ("HbO2", "HHb", "oxCCO", "b", "residual_rms", "se_HbO2"):
        np.testing.assert_allclose(out[2].maps[k], out[1].maps[k], rtol=1e-6, atol=1e-9, equal_nan=True)  # float32


# ------------------------------------------------------------------ ENVI (HELICOID format)
@pytest.mark.parametrize("interleave", ["bil", "bip", "bsq"])
def test_envi_layouts(tmp_path, interleave):
    from spectrafit.synthetic import write_envi

    sim = make_cube(shape=(12, 10), mode="no_scattering", realistic=True)
    cube = sim["cube"][0].astype(np.float32)
    write_envi(tmp_path / "cube", cube, sim["wavelengths"], interleave=interleave, dtype="<f4")
    cfg = Config()
    cfg.data.file = str(tmp_path / "cube.hdr")  # the header or the data file can be chosen
    d = load_data(cfg.data)
    assert d.cube.shape == (1, 12, 10, 127)
    assert np.allclose(d.cube[0], cube) and np.allclose(d.wavelengths, sim["wavelengths"])


def test_helicoid_layout_raw_counts(tmp_path):
    """A HELICOID sample folder: 12-bit counts, one-line white/dark references, old Mac line endings."""
    from spectrafit.synthetic import write_envi

    rng = np.random.default_rng(3)
    H, W, B = 16, 14, 127
    wl = np.linspace(400.5, 1000.7, B)
    R = rng.uniform(0.05, 0.4, (H, W, B))
    white = rng.uniform(600, 1400, (1, W, B)).round()
    dark = rng.uniform(17, 43, (1, W, B)).round()
    raw = (R * (white - dark) + dark).round()
    folder = tmp_path / "004-02"
    folder.mkdir()
    write_envi(folder / "raw", raw, wl, mac_line_endings=True)
    write_envi(folder / "whiteReference", white, wl, mac_line_endings=True)
    write_envi(folder / "darkReference", dark, wl, mac_line_endings=True)
    from spectrafit.io import inspect_file

    info = inspect_file(folder / "raw")
    assert info["format"] == "ENVI" and info["white"].endswith("whiteReference.hdr")
    cfg = Config()
    cfg.data.file = str(folder)  # the sample folder itself
    cfg.data.is_reflectance = False
    cfg.data.binning = 2
    cfg.data.crop = [2, 14, 0, 14]
    d = load_data(cfg.data)
    expected = ((raw - dark) / (white - dark))[2:14].reshape(6, 2, 7, 2, B).mean(axis=(1, 3))  # no offset
    assert d.cube.shape == (1, 6, 7, B)
    assert np.allclose(d.cube[0], expected, rtol=1e-5)
    assert any("references found next to the data" in n for n in d.notes)
    cfg.data.is_reflectance = True
    assert any("look like raw counts" in n for n in load_data(cfg.data).notes)


def test_helicoid_fit_runs(tmp_path):
    from spectrafit.synthetic import write_envi

    sim = make_cube(shape=(20, 20), mode="fixed_b", fixed_b=1.2, seed=4, realistic=True,
                    wavelengths=np.linspace(400.5, 1000.7, 826))
    write_envi(tmp_path / "raw", sim["cube"][0], sim["wavelengths"], dtype="<f4")
    cfg = _cfg(tmp_path, tmp_path / "raw", mode="fixed_b")
    cfg.model.fixed_b = 1.2
    res = run(cfg)
    assert res.wavelengths.size > 290  # every HELICOID band in 530–750 nm is used
    assert _rel_err(res.maps["HbO2"][0], sim["HbO2"][0]) < 2e-3


def test_tissue_example_is_physical_and_recoverable(tmp_path):
    """The vessel pattern stays a valid reflectance (0..1) and its haemoglobin maps are recovered."""
    sim = make_cube(shape=(48, 48), mode="no_scattering", seed=3, realistic=True, pattern="tissue")
    R = sim["cube"]
    assert R.min() >= 0 and R.max() < 1
    r, c = sim["reference_pixel"]
    hbt = sim["HbO2"][0] + sim["HHb"][0]
    assert hbt[r, c] == 0 and hbt.min() > -1e-4 and hbt.max() > 1e-3  # blood only adds absorption
    cfg = Config()
    cfg.data.file = str(write_mat(tmp_path / "t.mat", R, sim["wavelengths"]))
    cfg.data.binning = 1
    cfg.reference.type, cfg.reference.pixel = "pixel", [int(r), int(c)]
    cfg.chromophores.names = ["HbO2", "HHb", "oxCCO", "redCCO", "water", "fat"]
    cfg.model.mode, cfg.pathlength.mode = "no_scattering", "constant"
    res = run(cfg)
    for k in ("HbO2", "HHb"):
        assert np.nanmax(np.abs(res.maps[k] - sim[k])) < 0.02 * np.ptp(sim[k])


def test_example_command_writes_tissue_example(tmp_path):
    from spectrafit.cli import main

    assert main(["example", str(tmp_path)]) == 0
    truth = np.load(tmp_path / "example_truth.npz")
    r, c = truth["reference_pixel"]
    text = (tmp_path / "example_settings.yaml").read_text()
    assert f"pixel: [{r}, {c}]" in text


def test_held_chromophore_names_ignore_case(tmp_path):
    from spectrafit.chromophores import match_names

    assert match_names([" Water", "FAT", "ICG"], ["HbO2", "water", "fat"]) == (["water", "fat"], ["ICG"])
    sim = make_cube(shape=(6, 6), mode="no_scattering", seed=6, realistic=True)
    mat = write_mat(tmp_path / "h.mat", sim["cube"], sim["wavelengths"])
    cfg = _cfg(tmp_path, mat, mode="delta_p1_reflectance")
    cfg.model.held_chromophores = ["Water", "FAT"]
    res = run(cfg)
    assert np.all(np.isnan(res.maps["se_water"])) and np.all(np.isnan(res.maps["se_fat"]))  # held: not fitted
    assert np.all(res.maps["water"][np.isfinite(res.maps["water"])] == 0)  # Δc = 0 for a held chromophore
    cfg.model.held_chromophores = ["Waterr"]
    with pytest.raises(ValueError, match="not selected: Waterr"):
        run(cfg)


def test_cco_spectra_measured_from_500_nm():
    """oxCCO and redCCO start at 500 nm (no zero padding), join smoothly at 520 nm and keep the α band at 605 nm."""
    lib = ChromophoreLibrary(include_user_dir=False)
    for name in ("oxCCO", "redCCO"):
        c = lib.get(name)
        assert c.range == (500.0, 1000.0)
        assert np.all(c.values > 0)
        v = c.absorption([519.0, 520.0])
        assert abs(v[0] / v[1] - 1) < 0.01  # Lübbers/Heinrich below 520 nm is scaled to meet Moody at 520 nm
    d605 = (lib.get("redCCO").absorption([605.0]) - lib.get("oxCCO").absorption([605.0]))[0] / math.log(10)
    assert abs(d605 - 23.7) < 0.5  # reduced − oxidised at 605 nm, mM⁻¹ cm⁻¹ (base 10)


def test_one_anisotropy_sets_the_scattering_factor(tmp_path):
    """The Beer–Lambert scattering factor is 1/(1 − g) with the tissue g unless a value is given explicitly."""
    cfg = Config()
    assert cfg.pathlength.tissue.g == 0.9 and cfg.model.scattering_scale is None
    assert cfg.scattering_scale() == pytest.approx(10.0)
    cfg.pathlength.tissue.g = 0.85
    assert cfg.scattering_scale() == pytest.approx(1 / 0.15)
    cfg.model.scattering_scale = 10.0  # settings files of earlier versions: the explicit value is kept
    assert cfg.scattering_scale() == 10.0
    sim = make_cube(shape=(6, 6), mode="fixed_b", seed=2, scattering_scale=10.0)
    mat = write_mat(tmp_path / "s.mat", sim["cube"], sim["wavelengths"])
    run_cfg = _cfg(tmp_path, mat, mode="fixed_b", model__scattering_scale=10.0)
    run_cfg.pathlength.tissue.g = 0.85
    res = run(run_cfg)
    assert res.problem.scattering_scale == 10.0
    assert any("tissue anisotropy is g = 0.85" in n for n in res.notes)


def test_jacques_blood_vessel_log_form_matches_original():
    """The 'blood vessel' set, rewritten as a logarithm, gives the original formula's pathlengths."""
    from spectrafit import _pathlength_formulas as F
    from spectrafit.config import PathlengthSettings
    from spectrafit.pathlength import _dA_dmua

    rng = np.random.default_rng(4)
    mu_a = 10 ** rng.uniform(-1, 2, 2000)
    mu_s = mu_a * 10 ** rng.uniform(-1, 3, 2000)  # μs′/μa = 0.1–1000
    new = _dA_dmua("jacques", mu_a, mu_s, PathlengthSettings(mode="jacques", jacques_tissue="blood vessel"))
    old = F.jacques_dA_dmua(mu_a, mu_s, *F.JACQUES_M_PARAMS["blood vessel"])
    np.testing.assert_allclose(new, old, rtol=1e-6)


def test_jacques_blood_vessel_range_note():
    from spectrafit.config import PathlengthSettings
    from spectrafit.pathlength import jacques_validity_note

    lib = ChromophoreLibrary(include_user_dir=False)
    chroms = [lib.get(n) for n in CHROMS]
    wl = np.arange(530.0, 751.0, 5.0)
    M, base = absorption_matrix(chroms, wl), np.array([c.baseline for c in chroms])
    settings = PathlengthSettings(mode="jacques", jacques_tissue="blood vessel")
    assert "outside 0.3–30" in jacques_validity_note(settings, wl, M, base)  # gray-matter baselines: μs′/μa up to ~100
    blood = base.copy()
    blood[:2] = [2.3 * 0.7, 2.3 * 0.3]  # whole blood, mM: μs′/μa ≈ 1–20 at 600–750 nm (below 0.3 near 540 nm)
    red = wl >= 600
    assert jacques_validity_note(settings, wl[red], M[red], blood) is None
    settings.jacques_tissue = "gray matter"
    assert jacques_validity_note(settings, wl, M, base) is None


def test_default_haemoglobin_baseline():
    lib = ChromophoreLibrary(include_user_dir=False)
    o, h = lib.get("HbO2").baseline, lib.get("HHb").baseline
    assert o + h == pytest.approx(0.076) and 100 * o / (o + h) == pytest.approx(70.0)
