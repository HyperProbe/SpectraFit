"""Files as people really have them: decimal commas, odd names, several recordings, settings from another computer."""

import shutil

import numpy as np
import pytest
import yaml
from scipy.io import savemat

from number_cubes import make_cube, write_envi, write_mat
from spectrafit import dp1
from spectrafit.chromophores import (Chromophore, ChromophoreLibrary, absorption_matrix, read_chromophore_file,
                                     write_chromophore_file)
from spectrafit.cli import _batch_names, main
from spectrafit.config import DELTA_P1_MODEL, Config, DataSettings
from spectrafit.io import detect_axes, inspect_file, load_data, read_reference_spectrum, read_spectrum_file, resolve_files
from spectrafit.pipeline import _file_names, fresh_folder, run

WL = np.arange(385.0, 1015.1, 5.0)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("SPECTRAFIT_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def cube(shape=(6, 7), bands=WL.size, seed=0):
    return np.random.default_rng(seed).uniform(0.2, 0.8, (*shape, bands)).astype("f4")


def data(file, **kw):
    return load_data(DataSettings(file=str(file), **kw))


# ------------------------------------------------------------------ text files
@pytest.mark.parametrize("text", [
    "nm;value\n600;0,0123\n605;1234,5\n", "600,0;0,0123\n605,0;1.234,5\n", "600\t0,0123\n605\t1234,5\n",
    "600 0,0123\n605 1234,5\n", "600,0.0123\n605,1234.5\n", "600, 0.0123\n605, 1234.5\n", "600;0.0123\n605;1,234.5\n",
    "# note: 1,5\n600 0.0123 9\n605 1234.5 9\n", '"600";"0,0123"\n"605";"1234,5"\n'])
def test_decimal_points_and_commas(tmp_path, text):
    (tmp_path / "s.csv").write_text(text, encoding="utf-8")
    wl, v = read_spectrum_file(tmp_path / "s.csv")
    np.testing.assert_allclose(wl, [600, 605])
    np.testing.assert_allclose(v, [0.0123, 1234.5])
    (tmp_path / "c.csv").write_text("# unit: mua_per_cm\n# baseline: 0,5\n" + text, encoding="utf-8")
    c = read_chromophore_file(tmp_path / "c.csv")
    np.testing.assert_allclose(c.values, [0.0123, 1234.5])
    assert c.baseline == 0.5


@pytest.mark.parametrize("text,message", [("600,0,0123\n605,0,0456\n", "could separate columns"),
                                          ("600.0;0,1\n605.0;0,2\n", "decimal point"), ("600;nan\n605;1\n", "finite")])
def test_ambiguous_numbers_are_refused(tmp_path, text, message):
    (tmp_path / "s.csv").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_spectrum_file(tmp_path / "s.csv")


# ------------------------------------------------------------------ recordings
def test_brackets_in_file_names(tmp_path):
    folder = tmp_path / "run [1]"
    folder.mkdir()
    for n in ("scan[1].mat", "scan[2].mat"):
        write_mat(folder / n, cube()[None], WL)
    assert data(folder / "scan[1].mat").shape == (6, 7)
    assert data(folder / "*.mat").n_frames == 2


def test_envi_axes_come_from_the_header(tmp_path):
    c = cube((50, 80), 60)
    write_envi(tmp_path / "raw", c, None, dtype="<f4")  # fewer lines than bands, no wavelengths
    d = data(tmp_path / "raw", wavelengths={"start": 500, "step": 5})
    assert d.axes == "HWB" and inspect_file(tmp_path / "raw")["axes"] == "HWB"
    np.testing.assert_allclose(d.cube[0], c)
    c = cube((60, 40), 60)  # as many lines as bands
    write_envi(tmp_path / "square", c, np.linspace(500, 900, 60), dtype="<f4")
    np.testing.assert_allclose(data(tmp_path / "square").cube[0], c)


def test_wavelengths_falling_in_micrometres_or_unusable(tmp_path):
    c = cube()
    savemat(tmp_path / "falling.mat", {"cube": c, "wavelengths": WL[::-1]})
    assert data(tmp_path / "falling.mat").wavelengths[0] == 1015
    savemat(tmp_path / "um.mat", {"cube": c, "wavelengths": WL / 1000})
    np.testing.assert_allclose(data(tmp_path / "um.mat").wavelengths, WL)
    savemat(tmp_path / "bad.mat", {"cube": c, "wavelengths": np.arange(5.0)})
    assert any("'wavelengths' was not used" in n and "5 values" in n for n in data(tmp_path / "bad.mat").notes)


def test_white_reference_files(tmp_path):
    R, white = cube(), np.random.default_rng(1).uniform(900, 1000, (7, WL.size))
    write_mat(tmp_path / "raw.mat", (R * white[None])[None], WL)
    raw = dict(file=str(tmp_path / "raw.mat"), is_reflectance=False)
    for name, value in (("line", white), ("image", np.broadcast_to(white, (6, 7, WL.size)))):
        savemat(tmp_path / f"{name}.mat", {"white": value, "wavelengths": WL})  # with its wavelengths next to it
        np.testing.assert_allclose(load_data(DataSettings(**raw, white_reference=str(tmp_path / f"{name}.mat"))).cube[0], R,
                                   rtol=1e-5)
    savemat(tmp_path / "spectrum.mat", {"white": white[0][:, None], "wavelengths": WL})
    load_data(DataSettings(**raw, white_reference=str(tmp_path / "spectrum.mat")))
    savemat(tmp_path / "large.mat", {"white": np.ones((20, 7, WL.size))})
    with pytest.raises(ValueError, match="20×7 pixels"):
        load_data(DataSettings(**raw, white_reference=str(tmp_path / "large.mat")))
    with pytest.raises(ValueError, match="neither a variable"):
        load_data(DataSettings(**raw, white_reference="whitee"))


def test_dark_pixels_are_not_brightened_by_binning(tmp_path):
    noisy = 0.002 + np.random.default_rng(0).normal(0, 0.01, (64, 64, WL.size))
    write_mat(tmp_path / "dark.mat", noisy[None].astype("f4"), WL)
    assert data(tmp_path / "dark.mat", binning=8).cube.mean() == pytest.approx(0.002, abs=5e-4)
    c = cube()
    c[0, 0, 3] = np.nan
    write_mat(tmp_path / "nan.mat", c[None], WL)
    d = data(tmp_path / "nan.mat", binning=2)
    assert not d.valid_pixels[0, 0, 0] and d.valid_pixels[0, 1:].all() and np.isfinite(d.cube).all()


def test_a_time_series_is_read_once_and_keeps_its_frame_numbers(tmp_path, monkeypatch):
    import scipy.io

    from spectrafit import io

    c = np.stack([cube(seed=t) for t in range(8)])
    write_mat(tmp_path / "ts.mat", c, WL)
    reads, original = [], scipy.io.loadmat
    monkeypatch.setattr(scipy.io, "loadmat", lambda *a, **k: (reads.append(k["variable_names"][0]), original(*a, **k))[1])
    io.inspect_file(tmp_path / "ts.mat")
    assert "Ref_hyper" not in reads  # listing the variables does not read the cube
    d = data(tmp_path / "ts.mat", frames=[4, 8])
    assert reads.count("Ref_hyper") == 1
    np.testing.assert_allclose(d.cube, c[4:])
    assert d.frame_numbers == [4, 5, 6, 7]
    cfg = Config()
    cfg.data = d.settings
    cfg.chromophores.calculated_baseline = False
    cfg.reference.type, cfg.reference.frame, cfg.solver.cores = "frame", [5, 7], 1
    res = run(cfg, data=d)
    assert "mean of frames 5–6" in res.reference.description and res.reference.frames == (1, 3)
    res.save(tmp_path / "out")
    frames = {line.split('",')[1].split(",")[0] for line in (tmp_path / "out/summary.csv").read_text("utf-8").splitlines()[1:]}
    assert frames == {"4", "5", "6", "7"}
    cfg.reference.frame = [0]
    with pytest.raises(ValueError, match="loaded frames are 4–7"):
        run(cfg, data=d)


def test_long_recordings_of_small_images():
    """More frames than rows: time is still the last axis (H×W×B×T)."""
    assert detect_axes((64, 60, 127, 200), 127) == "HWBT" and detect_axes((127, 64, 60, 200), 127) == "BHWT"
    assert detect_axes((5, 64, 60, 127), 127) == "THWB" and detect_axes((64, 60, 5, 127), 127) == "HWTB"


# ------------------------------------------------------------------ batches and saving
def _helicoid(folder, white):
    folder.mkdir(parents=True)
    R = cube(seed=3)
    w = np.broadcast_to(white, (1, 7, WL.size))
    write_envi(folder / "raw", R * w, WL, dtype="<f4")
    write_envi(folder / "whiteReference", w, WL, dtype="<f4")
    return R


def test_batch_uses_each_recordings_own_reference_and_folder(tmp_path, capsys):
    R = _helicoid(tmp_path / "d/patient1", np.full(WL.size, 1000.0))
    _helicoid(tmp_path / "d/patient2", np.linspace(500, 1500, WL.size))
    (tmp_path / "d/patient3").mkdir()
    (tmp_path / "d/patient3/raw.hdr").write_text("not a header")
    cfg = Config()
    cfg.data.file, cfg.data.is_reflectance, cfg.output.folder = "x", False, str(tmp_path / "out")
    cfg.reference.pixel, cfg.solver.cores, cfg.output.formats = [0, 0], 1, ["npz"]
    cfg.save(tmp_path / "s.yaml")
    assert main(["run", str(tmp_path / "s.yaml"), "--batch", str(tmp_path / "d/*/raw.hdr")]) == 1  # patient3 is not readable
    text = capsys.readouterr()
    assert "2 of 3 files done" in text.out and "patient3" in text.out and "Traceback" not in text.err
    a, b = (np.load(tmp_path / f"out/{p}_raw/results.npz") for p in ("patient1", "patient2"))
    np.testing.assert_allclose(a["HbO2"], b["HbO2"], atol=1e-4)  # the same tissue under two lamps
    d = load_data(DataSettings(file=str(tmp_path / "d/patient2/raw"), is_reflectance=False))
    np.testing.assert_allclose(d.cube[0], R, rtol=1e-5)
    assert d.settings.white_reference is None  # the settings stay as they were given


def test_batch_names():
    assert _batch_names(["/a/m1.mat", "/a/m2.mat"]) == ["m1", "m2"]
    assert _batch_names(["/a/raw", "/b/raw", "/b/x"]) == ["a_raw", "b_raw", "x"]
    assert len(set(_batch_names(["/1/a/raw", "/2/a/raw", "/2/a/RAW"]))) == 3


def _small_run(tmp_path, names=("HbO2", "HHb"), **chrom):
    sim = make_cube(shape=(6, 6), mode="no_scattering", seed=3, realistic=True)
    cfg = Config()
    cfg.data.file = str(write_mat(tmp_path / "c.mat", sim["cube"], sim["wavelengths"]))
    cfg.reference.pixel, cfg.solver.cores, cfg.chromophores.names = [0, 0], 1, list(names)
    for k, v in chrom.items():
        setattr(cfg.chromophores, k, v)
    cfg.output.folder = str(tmp_path / "results")
    return cfg


def test_results_are_kept_and_never_mixed(tmp_path, capsys):
    cfg = _small_run(tmp_path, ("HbO2", "HHb", "water"))
    cfg.save(tmp_path / "a.yaml")
    cfg.chromophores.names = ["HbO2", "HHb"]
    cfg.output.formats = ["tiff"]
    cfg.save(tmp_path / "b.yaml")
    assert main(["run", str(tmp_path / "a.yaml")]) == 0 and main(["run", str(tmp_path / "b.yaml")]) == 0
    assert (tmp_path / "results/tiff/water.tif").exists() and "was kept" in capsys.readouterr().out
    assert len(list(tmp_path.glob("results_2*"))) == 1  # the second run got a folder of its own
    own = tmp_path / "results/notes.txt"
    own.write_text("mine")
    assert main(["run", str(tmp_path / "b.yaml"), "--overwrite"]) == 0
    assert not (tmp_path / "results/tiff/water.tif").exists() and not (tmp_path / "results/results.npz").exists()
    assert own.exists() and (tmp_path / "results/tiff/HbO2.tif").exists()
    assert fresh_folder(tmp_path / "new") == tmp_path / "new" and fresh_folder(tmp_path / "results") != tmp_path / "results"


def test_command_line_errors_are_one_line(tmp_path, capsys):
    assert main(["run", str(tmp_path / "missing.yaml")]) == 1
    err = capsys.readouterr().err
    assert err.startswith("Error: ") and "Traceback" not in err


def test_output_that_cannot_write_greek(tmp_path):
    import os
    import subprocess
    import sys

    _small_run(tmp_path).save(tmp_path / "s.yaml")
    r = subprocess.run([sys.executable, "-m", "spectrafit.cli", "run", str(tmp_path / "s.yaml")], capture_output=True,
                       env={**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"})
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "results/results.npz").exists()


# ------------------------------------------------------------------ chromophores
def _dye(path, name="dye", centre=650):
    wl = np.arange(400.0, 1001.0)
    return write_chromophore_file(Chromophore(name, wl, 1e4 * np.exp(-((wl - centre) / 40) ** 2), "eps10_per_M_cm"), path)


def test_an_unreadable_file_does_not_stop_the_program(tmp_path, home, capsys):
    _dye(home / "chromophores/dye.csv")
    (home / "chromophores/notes.txt").write_text("my notes")
    lib = ChromophoreLibrary()
    assert "dye" in lib and len(lib.problems) == 1 and "notes.txt" in lib.problems[0]
    assert main(["chromophores"]) == 0 and "notes.txt" in capsys.readouterr().out
    assert any("notes.txt" in n for n in run(_small_run(tmp_path)).notes)


def test_results_with_an_own_chromophore_work_on_another_computer(tmp_path):
    own = _dye(tmp_path / "alice/chromophores/ICG.csv", "ICG")
    cfg = _small_run(tmp_path, extra_files=[str(own)])
    first = run(cfg)
    first.save(tmp_path / "shared")
    cfg.save(tmp_path / "bob/settings.yaml")  # 'Save settings…' keeps the full path …
    shutil.copy(own, tmp_path / "bob/ICG.csv")  # … and the file is shared alongside
    shutil.rmtree(tmp_path / "alice")
    for settings in (tmp_path / "shared/settings.yaml", tmp_path / "bob/settings.yaml"):
        again = run(Config.load(settings))
        np.testing.assert_allclose(again.maps["ICG"], first.maps["ICG"], atol=1e-9)
    assert yaml.safe_load((tmp_path / "shared/settings.yaml").read_text("utf-8"))["chromophores"]["extra_files"] == [
        "chromophores/ICG.csv"]
    (tmp_path / "bob/ICG.csv").unlink()
    with pytest.raises(ValueError, match="ICG.csv was not found"):
        run(Config.load(tmp_path / "bob/settings.yaml"))


def test_an_own_spectrum_in_place_of_a_built_in_one_is_named(tmp_path, home):
    _dye(home / "chromophores/HbO2.csv", "HbO2", 560)
    assert any("spectrum of HbO2 comes from your file" in n for n in run(_small_run(tmp_path)).notes)


@pytest.mark.parametrize("name", ["b", "offset", "hbt", "wavelengths", "file", "se_x"])
def test_names_of_other_maps_are_refused(tmp_path, name):
    cfg = _small_run(tmp_path, extra_files=[str(_dye(tmp_path / "x.csv", name))])
    with pytest.raises(ValueError, match="cannot be the name"):
        run(cfg)


def test_similar_names_get_separate_files():
    names = _file_names(["dye-1", "dye_1", "Dye_1", "1x", "_y"])
    assert len({v.lower() for v in names.values()}) == 5 and all(v[0].isalpha() for v in names.values())


# ------------------------------------------------------------------ settings files
def test_settings_files_with_gaps_and_text_numbers():
    cfg = Config.from_dict({"data": None, "model": {"mode": DELTA_P1_MODEL, "offset_max": "1e-1"},
                            "spectral": {"range": ["5.3e2", 750]}, "chromophores": {"names": "HbO2", "baselines": {"water": "7e-1"}},
                            "solver": {"max_iterations": "50"}})
    assert cfg.model.offset_max == 0.1 and cfg.spectral.range == [530.0, 750.0] and cfg.solver.max_iterations == 50
    assert cfg.chromophores.names == ["HbO2"] and cfg.chromophores.baselines == {"water": 0.7} and cfg.data.binning == 1
    with pytest.raises(ValueError, match="model.offset_max must be a number, not 'much'"):
        Config.from_dict({"model": {"offset_max": "much"}})
    with pytest.raises(ValueError, match="section 'data' .* must hold settings"):
        Config.from_dict({"data": "file.mat"})


def test_settings_file_that_is_not_yaml(tmp_path):
    (tmp_path / "s.yaml").write_text("data: [1, 2")
    with pytest.raises(ValueError, match="not a valid settings file"):
        Config.load(tmp_path / "s.yaml")


# ------------------------------------------------------------------ fit
def test_grid_search_skips_repeated_points(tmp_path, monkeypatch):
    from spectrafit import pipeline

    calls, original = [], pipeline._grid_point_cost
    monkeypatch.setattr(pipeline, "_grid_point_cost", lambda p, *a: (calls.append((p.a0, p.b0)), original(p, *a))[1])
    cfg = _small_run(tmp_path)
    cfg.model.mode, cfg.model.reference_scattering.b_steps, cfg.model.reference_scattering.grid_binning = "free_scattering", 5, 1
    res = run(cfg)
    assert len(calls) == 1 + 2 * 5 and res.grid["mean_cost"].shape == (3, 5) and np.ptp(res.grid["mean_cost"][0]) == 0


NAMES = ["HbO2", "HHb", "oxCCO", "redCCO", "water", "fat"]


def _tissue(tmp_path, hbo, hhb, gain=1.0, noise=0.002, frames=1):
    """δ-P1 spectra around a reference tissue (rows 0–2) with these haemoglobin concentrations (mM)."""
    r = np.random.default_rng(1)
    wl = np.arange(505.0, 1000.0, 5.0)
    chroms = [ChromophoreLibrary(include_user_dir=False).get(n) for n in NAMES]
    base = np.array([c.baseline for c in chroms])
    base[:2] = hbo, hhb
    c = np.repeat(base[None], 400, axis=0)
    c[60:, 0] += r.uniform(-0.3 * hbo, hbo, 340)
    c[60:, 1] += r.uniform(-0.3 * hhb, hhb, 340)
    k = dp1.carp_boundary_factor(1.36)
    R = np.exp(-dp1.attenuation(c @ absorption_matrix(chroms, wl).T, 40.8 * (wl / 500) ** -3.089, 0.9, k)) * gain
    R = np.repeat(R[None], frames, axis=0)
    R = R * (1 + noise * r.standard_normal(R.shape))
    cfg = Config()
    cfg.data.file = str(write_mat(tmp_path / "t.mat", R.reshape(frames, 20, 20, -1).astype("f4"), wl))
    cfg.reference.type, cfg.reference.roi, cfg.solver.cores = "roi", [[-.4, -.4], [-.4, 19.4], [2.4, 19.4], [2.4, -.4]], 1
    cfg.model.held_chromophores = ["water", "fat"]
    return cfg, (100 * c[:, 0] / (c[:, 0] + c[:, 1])).reshape(20, 20)


@pytest.mark.parametrize("hbo,hhb,gain", [(0.034, 0.0416, 1), (0.051, 0.009, 0.85), (0.6, 0.3, 1)])
def test_baseline_is_calculated_from_the_reference(tmp_path, hbo, hhb, gain):
    cfg, sto2 = _tissue(tmp_path, hbo, hhb, gain)
    res = run(cfg)
    assert res.baseline_calculated and res.baselines["water"] == 0.73
    assert res.baselines["HbO2"] == pytest.approx(hbo, rel=0.03) and res.baselines["HHb"] == pytest.approx(hhb, rel=0.03)
    assert np.median(np.abs(res.maps["StO2"][0] - sto2)) < 1
    assert "calculated from the reference" in res.labels["StO2"]
    cfg.chromophores.baselines = {"HHb": 0.02}  # a value given by hand wins
    assert not run(cfg).baseline_calculated


def test_baseline_from_reference_frames(tmp_path):
    cfg, _ = _tissue(tmp_path, 0.034, 0.0416, frames=2)
    cfg.reference.type, cfg.reference.frame = "frame", [0]
    res = run(cfg)
    assert res.baseline_calculated and 40 < 100 * res.baselines["HbO2"] / (res.baselines["HbO2"] + res.baselines["HHb"]) < 50


def test_typical_baselines_when_the_reference_is_not_tissue(tmp_path):
    cfg = _small_run(tmp_path, NAMES)
    write_mat(tmp_path / "c.mat", np.full((1, 6, 6, WL.size), 0.4) * cube((6, 6)) ** 0.01, WL)  # a flat, grey surface
    res = run(cfg)
    assert not res.baseline_calculated and res.baselines["HbO2"] == 0.0532
    assert any("could not be calculated from the reference" in n for n in res.notes)


def test_older_settings_files_keep_their_baselines():
    assert Config().chromophores.calculated_baseline
    assert not Config.from_dict({"model": {"mode": DELTA_P1_MODEL}}).chromophores.calculated_baseline
    assert Config.from_dict(Config().to_dict()).chromophores.calculated_baseline
    from importlib import resources

    d = yaml.safe_load((resources.files("spectrafit") / "data" / "config_template.yaml").read_text(encoding="utf-8"))
    assert Config.from_dict(d).chromophores == Config().chromophores


# ------------------------------------------------------------------ 0.5.1
@pytest.mark.parametrize("text", ["600,0.5 # peak\n605,0.6\n", "600,0.5,blue sky\n605,0.6,red\n", "600,0.5 my note\n605,0.6\n",
                                  "600 0,5 # peak\n605 0,6\n", "600;0,5;blue sky\n605;0,6;red\n", "600\t0.5\tblue sky\n605\t0.6\t\n"])
def test_text_after_the_numbers_is_ignored(tmp_path, text):
    (tmp_path / "s.csv").write_text(text, encoding="utf-8")
    np.testing.assert_allclose(read_spectrum_file(tmp_path / "s.csv"), [[600, 605], [0.5, 0.6]])


def test_whole_numbers_and_a_text_column(tmp_path):
    """Two numbers and a text: the commas can only separate columns. Three numbers stay ambiguous."""
    (tmp_path / "s.csv").write_text("600,10,blue sky\n605,20,red\n", encoding="utf-8")
    np.testing.assert_allclose(read_spectrum_file(tmp_path / "s.csv"), [[600, 605], [10, 20]])
    (tmp_path / "s.csv").write_text("600,0,0123,blue\n605,0,0456,red\n", encoding="utf-8")
    with pytest.raises(ValueError, match="could separate columns"):
        read_spectrum_file(tmp_path / "s.csv")


@pytest.mark.parametrize("text", ["600;1.234,5\n605;1,234.5\n", "600;1.234,5\n605;0.5\n", "600;1,234.5\n605;0,5\n"])
def test_two_ways_of_writing_numbers_in_one_file_are_refused(tmp_path, text):
    (tmp_path / "s.csv").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="decimal point and others a decimal comma"):
        read_spectrum_file(tmp_path / "s.csv")


@pytest.mark.parametrize("name,text", [
    ("header.csv", "wavelength (nm)\n" + "\n".join(f"{w:g}" for w in WL)), ("row.csv", ",".join(f"{w:g}" for w in WL)),
    ("comma.csv", "nm\n" + "\n".join(f"{w:.1f}".replace(".", ",") for w in WL)), ("spaces.txt", " ".join(f"{w:.3e}" for w in WL)),
    ("semicolon.csv", ";".join(f"{w:.1f}".replace(".", ",") for w in WL))])
def test_wavelength_files(tmp_path, name, text):
    write_mat(tmp_path / "c.mat", cube()[None], WL + 1)  # the file is used, not the variable
    (tmp_path / name).write_text(text, encoding="utf-8")
    np.testing.assert_allclose(data(tmp_path / "c.mat", wavelengths=str(tmp_path / name)).wavelengths, WL)
    (tmp_path / name).write_text("nm\n400\n405\n", encoding="utf-8")
    with pytest.raises(ValueError, match="127 wavelengths.*It has 2"):
        data(tmp_path / "c.mat", wavelengths=str(tmp_path / name))


def test_names_with_dots_and_capital_extensions(tmp_path):
    c = cube()
    write_envi(tmp_path / "x", c, WL, dtype="<f4")
    binary = next(p for p in tmp_path.glob("x*") if p.suffix.lower() != ".hdr")
    hdr = next(tmp_path.glob("x*.hdr"))
    for stem, ext, head in (("scan.01", ".img", ".hdr"), ("scan.02", "", ".hdr"), ("scan03", ".RAW", ".HDR")):
        folder = tmp_path / stem
        folder.mkdir()
        shutil.copy(binary, folder / (stem + ext))
        shutil.copy(hdr, folder / (stem + head))
        for opened in (folder / (stem + head), folder / (stem + ext), folder):
            np.testing.assert_allclose(data(opened).cube[0], c)
    folder = tmp_path / "other"
    folder.mkdir()
    shutil.copy(hdr, folder / "scan.01.hdr")
    shutil.copy(binary, folder / "scan.raw")  # belongs to another recording
    with pytest.raises(FileNotFoundError, match="scan.01"):
        data(folder / "scan.01.hdr")
    folder = tmp_path / "frames"
    folder.mkdir()
    for n in ("a1.MAT", "a2.mat"):
        shutil.copy(write_mat(tmp_path / "c.mat", c[None], WL), folder / n)
    (folder / "backup.mat").mkdir()  # a folder is not a recording
    assert [f[-6:] for f in resolve_files(str(folder))] == ["a1.MAT", "a2.mat"]


def test_one_frame_and_wrong_frames(tmp_path):
    c = np.stack([cube(seed=t) for t in range(5)])
    write_mat(tmp_path / "ts.mat", c, WL)
    d = data(tmp_path / "ts.mat", frames=[2])
    assert d.frame_numbers == [2]
    np.testing.assert_allclose(d.cube[0], c[2])
    assert data(tmp_path / "ts.mat", frames=[1, None, 2]).frame_numbers == [1, 3]
    with pytest.raises(ValueError, match="No frames selected"):
        data(tmp_path / "ts.mat", frames=[5])


@pytest.mark.parametrize("section,name,value", [
    ("model", "lambda0", 0), ("model", "a_max", -1), ("model", "b_max", 0), ("model", "a_max", float("inf")), ("solver", "b_step", 0),
    ("solver", "chunk_size", 0), ("data", "min_reflectance", -1), ("data", "frames", [0, 5, 0]), ("data", "binning", True),
    ("data", "frames", 2), ("reference", "frame", 2), ("spectral", "exclude", [600, 610]), ("spectral", "range", 530),
    ("data", "binning", float("nan")), ("data", "binning", float("inf")), ("model", "b_max", "nan")])
def test_impossible_settings_are_named(section, name, value):
    with pytest.raises(ValueError, match=f"{section}.{name}"):
        Config.from_dict({section: {name: value}})


@pytest.mark.parametrize("n", [0.5, -1])
def test_the_refractive_index_is_checked_for_the_pathlength_too(n):
    d = {"model": {"mode": "no_scattering"}, "pathlength": {"mode": "delta_p1", "tissue": {"n": n}}}
    with pytest.raises(ValueError, match="pathlength.tissue.n"):
        Config.from_dict(d)
    d["pathlength"]["mode"] = "constant"  # not used
    Config.from_dict(d)


def test_a_white_reference_along_the_rows(tmp_path):
    """A line of white values is laid along the side of the image it fits; for a square image the notes say which."""
    R = cube()
    for H, W in ((6, 7), (7, 6)):
        R = cube((H, W))
        rows, cols = (np.linspace(1, 2, n)[:, None] * np.linspace(900, 1100, WL.size) for n in (H, W))
        for line, lamp in ((rows, rows[:, None]), (cols, cols[None])):
            write_mat(tmp_path / "raw.mat", (R * lamp)[None].astype("f4"), WL)
            savemat(tmp_path / "white.mat", {"white": line})
            d = data(tmp_path / "raw.mat", is_reflectance=False, white_reference=str(tmp_path / "white.mat"))
            np.testing.assert_allclose(d.cube[0], R, rtol=1e-5)
    R, line = cube((6, 6)), np.linspace(1, 2, 6)[:, None] * np.full(WL.size, 1000.0)
    for stored, lamp, told in ((line, line[None], True), (line[:, None], line[:, None], False), (line[None], line[None], False)):
        write_mat(tmp_path / "raw.mat", (R * lamp)[None].astype("f4"), WL)
        savemat(tmp_path / "white.mat", {"white": stored})
        d = data(tmp_path / "raw.mat", is_reflectance=False, white_reference=str(tmp_path / "white.mat"))
        np.testing.assert_allclose(d.cube[0], R, rtol=1e-5)
        assert any("one value per column" in n and "6×1×127" in n for n in d.notes) == told


def test_reference_spectra_follow_the_cube(tmp_path):
    """A bare spectrum with one value per band is on the wavelengths of the cube, also with 79 or 127 bands."""
    for n in (79, 127):
        wl = np.linspace(400, 1000, n)
        np.save(tmp_path / "ref.npy", np.linspace(0.2, 0.5, n))
        np.testing.assert_allclose(read_reference_spectrum(tmp_path / "ref.npy", wl)[0], wl)
    np.save(tmp_path / "ref.npy", np.linspace(0.2, 0.5, 79))
    assert read_reference_spectrum(tmp_path / "ref.npy", WL)[0][[0, -1]].tolist() == [510, 900]


@pytest.mark.parametrize("binning", [1, 2])
def test_dead_bands_count_only_inside_the_fit_range(tmp_path, binning):
    sim = make_cube(shape=(8, 8), mode="no_scattering", realistic=True)
    c = sim["cube"][0].copy()
    wl = sim["wavelengths"]
    c[:4, :, 0] = np.nan  # 385 nm, in half of the image
    c[7, 7, np.argmin(np.abs(wl - 600))] = np.inf
    write_mat(tmp_path / "c.mat", c[None], wl)
    cfg = Config()
    cfg.data = DataSettings(file=str(tmp_path / "c.mat"), binning=binning)
    cfg.model.mode, cfg.reference.pixel, cfg.solver.cores = "no_scattering", [1, 1], 1
    d = load_data(cfg.data)
    assert any("2 bands from 385 to 600 nm" in n for n in d.notes) and np.isfinite(d.cube).all()
    n = 8 // binning
    assert d.valid_pixels.sum() == n * n / 2 - 1
    res = run(cfg, data=d)
    expected = np.ones((n, n), bool)
    expected[-1, -1] = False
    np.testing.assert_array_equal(np.isfinite(res.maps["HbO2"][0]), expected)
    assert any(f"1 of {n * n} pixels are left out" in note for note in res.notes)
    cfg.reference.pixel = [7, 7]
    with pytest.raises(ValueError, match="invalid reflectance"):
        run(cfg, data=d)
    cfg.reference.pixel, cfg.spectral.exclude = [1, 1], [[598, 602]]  # without that band the pixel can be fitted
    assert np.isfinite(run(cfg, data=d).maps["HbO2"]).all()


def _recording(folder, lamp, tissue, wl, references=True, dark=True):
    folder.mkdir(parents=True)
    white = np.broadcast_to(lamp, (1, tissue.shape[1], wl.size)).astype("f4")
    write_envi(folder / "raw", (tissue * lamp).astype("f4"), wl, dtype="<f4")
    if references:
        write_envi(folder / "whiteReference", white, wl, dtype="<f4")
        if dark:
            write_envi(folder / "darkReference", white * 0, wl, dtype="<f4")


@pytest.mark.parametrize("chosen,pattern", [("p1/raw.hdr", "b/*/raw.hdr"), ("p1", "b/*/raw.hdr"), ("p1/raw.hdr", "b/*"), ("p1", "b/*")])
@pytest.mark.parametrize("dark", ["used", "none there", "taken out"])
def test_batch_over_files_and_folders(tmp_path, chosen, pattern, dark):
    """A recording can be chosen as its file or its folder. A dark reference that only the first recording lacks is
    used for the others; one taken out of the settings stays out."""
    wl = np.arange(505.0, 1000.0, 5.0)
    tissue, lamp = np.random.default_rng(1).uniform(0.3, 0.6, (6, 7, wl.size)), np.full((1, 1, wl.size), 1000.0)
    _recording(tmp_path / "p1", lamp, tissue, wl, dark=dark != "none there")
    _recording(tmp_path / "b/p2", lamp * np.linspace(1, 1.3, 7)[None, :, None], tissue, wl)
    cfg = Config()
    cfg.data = DataSettings(file=str(tmp_path / chosen), is_reflectance=False, white_reference=str(tmp_path / "p1/whiteReference.hdr"),
                            dark_reference=str(tmp_path / "p1/darkReference.hdr") if dark == "used" else None)
    cfg.model.mode, cfg.reference.pixel, cfg.solver.cores, cfg.output.formats = "no_scattering", [0, 0], 1, ["npz"]
    cfg.output.folder = str(tmp_path / "out")
    cfg.save(tmp_path / "s.yaml")
    assert main(["run", str(tmp_path / "s.yaml"), "--batch", str(tmp_path / pattern)]) == 0
    used = Config.load(next((tmp_path / "out").glob("*/settings.yaml"))).data
    assert "p2" in used.white_reference
    assert used.dark_reference is None if dark == "taken out" else "p2" in used.dark_reference


def test_batch_with_settings_saved_from_the_window(tmp_path, capsys):
    """The window writes the references of the open recording into the settings; the others of a batch use their own."""
    wl = np.arange(505.0, 1000.0, 5.0)
    tissue = np.random.default_rng(1).uniform(0.3, 0.6, (6, 7, wl.size))
    bright = np.linspace(500, 1500, wl.size)[None, None] * np.linspace(1, 1.3, 7)[None, :, None]
    _recording(tmp_path / "p1", np.full((1, 1, wl.size), 1000.0), tissue, wl)
    _recording(tmp_path / "p2", bright, tissue, wl)
    _recording(tmp_path / "p3", np.full((1, 1, wl.size), 1000.0), tissue, wl, references=False)
    cfg = Config()
    cfg.data = DataSettings(file=str(tmp_path / "p1/raw.hdr"), is_reflectance=False,
                            white_reference=str(tmp_path / "p1/whiteReference.hdr"), dark_reference=str(tmp_path / "p1/darkReference.hdr"))
    cfg.model.mode, cfg.reference.pixel, cfg.solver.cores, cfg.output.formats = "no_scattering", [0, 0], 1, ["npz"]
    cfg.output.folder = str(tmp_path / "out")
    cfg.save(tmp_path / "s.yaml")
    assert main(["run", str(tmp_path / "s.yaml"), "--batch", str(tmp_path / "p*/raw.hdr")]) == 0
    printed = capsys.readouterr().out
    assert printed.count("references next to this recording are used") == 1 and printed.count("no white reference next to") == 1
    maps = [np.load(tmp_path / f"out/p{i}_raw/results.npz")["HbO2"] for i in (1, 2, 3)]
    np.testing.assert_allclose(maps[1], maps[0], atol=1e-6)
    np.testing.assert_allclose(maps[2], maps[0], atol=1e-6)
    used = [Config.load(tmp_path / f"out/p{i}_raw/settings.yaml").data for i in (1, 2, 3)]
    assert ["p1" in used[0].white_reference, "p2" in used[1].white_reference, "p2" in used[1].dark_reference] == [True] * 3
    # a reference kept elsewhere was chosen for all recordings
    _recording(tmp_path / "lamp", np.full((1, 1, wl.size), 2000.0), tissue, wl)
    cfg.data.white_reference = str(tmp_path / "lamp/whiteReference")
    cfg.data.dark_reference = None
    cfg.save(tmp_path / "s.yaml")
    assert main(["run", str(tmp_path / "s.yaml"), "--batch", str(tmp_path / "p[12]/raw.hdr"), "-o", str(tmp_path / "all")]) == 0
    assert "references next to" not in capsys.readouterr().out
    used = Config.load(tmp_path / "all/p2_raw/settings.yaml").data
    assert "lamp" in used.white_reference and used.dark_reference is None
    assert "not the one next to the data" in (tmp_path / "all/p2_raw/fit_info.json").read_text("utf-8")


def test_saturation_stays_between_0_and_100(tmp_path):
    """A linear model can give negative concentrations; there is no saturation then, and the notes say so."""
    sim = make_cube(shape=(12, 12), mode="no_scattering", realistic=True, seed=2)
    inside = (sim["wavelengths"] >= 500) & (sim["wavelengths"] <= 800)
    M = absorption_matrix([ChromophoreLibrary().get("HHb")], sim["wavelengths"][inside])
    c = sim["cube"][0].copy()
    c[3, 3] = c[0, 0]
    c[3, 3, inside] *= np.exp(0.2 * 0.1 * M[:, 0])  # much less HHb than the baseline holds
    write_mat(tmp_path / "c.mat", c[None], sim["wavelengths"])
    cfg = Config()
    cfg.data = DataSettings(file=str(tmp_path / "c.mat"), binning=1)
    cfg.model.mode, cfg.reference.pixel, cfg.solver.cores = "no_scattering", [0, 0], 1
    cfg.chromophores.calculated_baseline = False
    res = run(cfg)
    st, hhb = res.maps["StO2"][0], res.maps["HHb"][0]
    assert np.isnan(st[3, 3]) and np.isfinite(hhb[3, 3]) and hhb[3, 3] < -res.baselines["HHb"]
    assert np.nanmin(st) >= 0 and np.nanmax(st) <= 100 and np.isfinite(st[0, 0])
    assert any("StO₂ is left empty in" in n for n in res.notes)


def test_a_highlight_has_no_saturation_warning_in_the_dp1_model(tmp_path):
    """A pixel without haemoglobin has no saturation, but nothing is negative and the model is not to blame."""
    wl = np.arange(530.0, 751.0, 5.0)
    c = np.full((4, 4, wl.size), 0.3, "f4")
    c[2, 2] = 10.0
    write_mat(tmp_path / "c.mat", c[None], wl)
    cfg = Config()
    cfg.data = DataSettings(file=str(tmp_path / "c.mat"), binning=1)
    cfg.reference.pixel, cfg.model.reference_offset, cfg.solver.cores = [0, 0], False, 1
    cfg.chromophores.names, cfg.chromophores.calculated_baseline = ["HbO2", "HHb"], False
    res = run(cfg)
    assert np.isnan(res.maps["StO2"][0, 2, 2]) and np.isfinite(res.maps["StO2"][0, 0, 0])
    assert not any("left empty" in n for n in res.notes)


def test_names_with_quotes_and_overwriting(tmp_path):
    import csv

    sim = make_cube(shape=(8, 8), mode="no_scattering", realistic=True)
    write_mat(tmp_path / "c.mat", sim["cube"], sim["wavelengths"])
    wl = np.arange(400.0, 1001.0)
    dye = write_chromophore_file(Chromophore('dye, "blue"', wl, 1e4 * np.exp(-((wl - 650) / 40) ** 2), "eps10_per_M_cm"),
                                 tmp_path / "dye.csv")
    cfg = Config()
    cfg.data = DataSettings(file=str(tmp_path / "c.mat"), binning=1)
    cfg.model.mode, cfg.reference.pixel, cfg.solver.cores, cfg.chromophores.extra_files = "no_scattering", [0, 0], 1, [str(dye)]
    out = tmp_path / "out"
    run(cfg).save(out)
    with (out / "summary.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert {len(r) for r in rows} == {9} and 'dye, "blue"' in [r[0] for r in rows]
    (out / "chromophores/mine.csv").write_text("not from the program")
    cfg.chromophores.extra_files = []
    run(cfg).save(out)
    assert [p.name for p in (out / "chromophores").iterdir()] == ["mine.csv"]


@pytest.mark.parametrize("kind", ["pixel", "frame", "none"])
def test_the_inspector_reads_one_pixel(tmp_path, monkeypatch, kind):
    """One click must not compute the attenuation of the whole image, and must give the same curve."""
    from spectrafit import pipeline
    from spectrafit.preprocess import attenuation

    sim = make_cube(shape=(9, 10), mode="no_scattering", realistic=True, n_frames=3)
    write_mat(tmp_path / "c.mat", sim["cube"], sim["wavelengths"])
    cfg = Config()
    cfg.data = DataSettings(file=str(tmp_path / "c.mat"), binning=1)
    cfg.reference.type, cfg.reference.pixel, cfg.solver.cores = kind, [0, 0], 1
    cfg.chromophores.calculated_baseline = False
    d = load_data(cfg.data)
    res = run(cfg, data=d)
    sizes = []
    monkeypatch.setattr(pipeline, "attenuation", lambda *a: (lambda y: (sizes.append(y.size), y)[1])(attenuation(*a)))
    fit = res.pixel_fit(d, 2, 4, 5)
    assert sizes == [res.wavelengths.size]
    np.testing.assert_array_equal(fit["measured"], attenuation(d, res.reference, res.band_idx)[2, 4, 5].astype(float))
