"""The window: loading, references, baselines, saving and small screens."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("qtpy")
napari = pytest.importorskip("napari")

from number_cubes import make_cube, write_envi, write_mat  # noqa: E402
from qtpy.QtCore import Qt  # noqa: E402
from qtpy.QtWidgets import QFileDialog, QMessageBox  # noqa: E402

from spectrafit.chromophores import ChromophoreLibrary  # noqa: E402
from spectrafit.config import Config  # noqa: E402
from spectrafit.napari_plugin.widget import (AddChromophoreDialog, SpectraFitWidget, _format_frames,  # noqa: E402
                                             _parse_frames, _parse_intervals, _set_combo_data)

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("SPECTRAFIT_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(QMessageBox, "show", lambda self: None)
    return tmp_path / "home"


@pytest.fixture
def window(qtbot):
    viewer = napari.Viewer(show=False)
    w = SpectraFitWidget(viewer)
    w.autosave.setChecked(False)
    w.binning.setValue(1)
    w.wait = lambda: qtbot.waitUntil(lambda: w._worker is None, timeout=60000)
    yield w
    w.wait()
    viewer.close()


def _cube(tmp_path, name="c.mat", shape=(12, 14), frames=1):
    sim = make_cube(shape=shape, mode="no_scattering", seed=3, realistic=True, n_frames=frames)
    return write_mat(tmp_path / name, sim["cube"], sim["wavelengths"]), sim


def _load(w, path):
    w.file_edit.setText(str(path))
    w._load_data()
    w.wait()


def _row(w, name):
    return next(r for r in range(w.chrom_table.rowCount()) if w.chrom_table.item(r, 1).text() == name)


def _helicoid(folder):
    folder.mkdir()
    _, sim = _cube(folder)
    white = np.full((1, 14, sim["wavelengths"].size), 1000.0)
    write_envi(folder / "raw", sim["cube"][0] * white, sim["wavelengths"], dtype="<f4")
    write_envi(folder / "whiteReference", white, sim["wavelengths"], dtype="<f4")
    return folder / "raw"


# ------------------------------------------------------------------ tab 1
def test_settings_with_an_automatic_white_reference_can_be_run(tmp_path, window):
    cfg = Config()
    cfg.data.file, cfg.data.is_reflectance = str(_helicoid(tmp_path / "h")), False
    cfg.reference.pixel, cfg.solver.cores = [0, 0], 1
    cfg.save(tmp_path / "s.yaml")
    window.load_settings(str(tmp_path / "s.yaml"))
    assert window.white_edit.text() == ""
    window._load_data()
    window.wait()
    window._run_fit()
    window.wait()
    assert window.results is not None, window.status.text()


def test_a_pasted_path_is_looked_into(tmp_path, window):
    w = window
    w._inspect_path(str(_helicoid(tmp_path / "h")))
    assert not w.var_combo.isEnabled() and w.kind_combo.currentData() == "raw"
    path, _ = _cube(tmp_path)
    _load(w, f'"{path}"')  # with the quotation marks of 'Copy as path'
    assert w.data is not None and w.data.shape == (12, 14) and w.var_combo.isEnabled()


def test_mistakes_in_other_tabs_do_not_stop_loading(tmp_path, window):
    window.mask_poly_on.setChecked(True)  # no region drawn
    window.exclude_edit.setText("600 to 610")
    _load(window, _cube(tmp_path)[0])
    assert window.data is not None
    with pytest.raises(ValueError, match="600-610, 700-705"):
        window.gather_config()


def test_time_frames_field(tmp_path, window):
    assert [_parse_frames(t) for t in ("", "0-49", " 3 ", "0-49:2")] == [None, [0, 50], [3, 4], [0, 50, 2]]
    assert [_format_frames(f) for f in (None, [0, 50], [0, 50, 2])] == ["", "0-49", "0-49:2"]
    for bad in ("0, 50", "9-3", "all"):
        with pytest.raises(ValueError, match="for example 0-49"):
            _parse_frames(bad)
    window.frames_edit.setText("2-4")
    _load(window, _cube(tmp_path, frames=6)[0])
    assert window.data.frame_numbers == [2, 3, 4] and window.ref_f0.value() == 2  # numbered as in the recording
    _set_combo_data(window.ref_type, "frame")
    window._run_fit()
    window.wait()
    assert window.results.reference.frames == (0, 1), window.status.text()


def test_crop_follows_the_drawn_pixels(tmp_path, window):
    w = window
    w.binning.setValue(4)
    _load(w, _cube(tmp_path, shape=(32, 32))[0])
    w._start_shape_layer("Crop", "add_rectangle", "yellow")
    w.viewer.layers["Crop"].add_rectangles(np.array([[1.5, 2.5], [1.5, 6.5], [5.5, 6.5], [5.5, 2.5]]))
    w._apply_crop()
    w.wait()
    assert w._crop == [8, 24, 12, 28] and w.data.shape == (4, 4)


# ------------------------------------------------------------------ references and inspector
def test_first_run_without_a_reference_goes_to_tab_2(tmp_path, window, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: pytest.fail("there is no previous image to ask about"))
    _load(window, _cube(tmp_path)[0])
    window._run_fit()
    assert window.tabs.currentIndex() == 1 and window._worker is None and "Choose the reference pixel" in window.status.text()


def test_reference_plot_is_not_replaced_by_an_earlier_pixel(tmp_path, window):
    w = window
    _load(w, _cube(tmp_path)[0])
    w.ref_row.setValue(1)
    w._run_fit()
    w.wait()
    w.viewer.cursor.position = (0,) * (w.viewer.dims.ndim - 2) + (4, 5)
    next(w._on_click(w.viewer, SimpleNamespace(type="mouse_press")), None)
    assert "row 4, col 5" in w.inspector.plot.ax.get_title()
    w._plot_reference()
    w.inspector.show_components.toggle()
    assert w.inspector.plot.ax.get_title() == "Reference spectrum" and "Reference pixel (row 1" in w.inspector.info.text()


def test_pathlength_plot_names_original_pixels(tmp_path, window):
    w = window
    w.binning.setValue(2)
    _load(w, _cube(tmp_path)[0])
    w.ref_row.setValue(1)
    w._run_fit()
    w.wait()
    w._mark_inspected(3, 5)
    w._plot_pathlength()
    assert [line.get_label() for line in w.inspector.plot.ax.get_lines()] == ["reference pixel", "pixel row 6, col 10"]


# ------------------------------------------------------------------ baselines and '± resolvable'
def test_baselines_are_read_only_unless_set_by_hand(tmp_path, window):
    w = window
    cell = w.chrom_table.item(_row(w, "water"), 2)
    assert not cell.flags() & Qt.ItemFlag.ItemIsEditable and w.gather_config().chromophores.calculated_baseline
    w.manual_baseline.setChecked(True)
    cell = w.chrom_table.item(_row(w, "water"), 2)
    assert cell.flags() & Qt.ItemFlag.ItemIsEditable
    cell.setText("0,8")  # decimal comma
    assert w.gather_config().chromophores.baselines == {"water": 0.8}
    assert not w.gather_config().chromophores.calculated_baseline
    cell.setText("much")
    assert cell.background().color().name() == "#c62828"
    with pytest.raises(ValueError, match="baseline of water"):
        w.gather_config()
    cell.setText("0.8")
    w.gather_config().save(tmp_path / "s.yaml")
    w.manual_baseline.setChecked(False)
    assert w.gather_config().chromophores.baselines == {}
    w.load_settings(str(tmp_path / "s.yaml"))
    assert w.manual_baseline.isChecked() and w.gather_config().chromophores.baselines == {"water": 0.8}


def test_resolvable_column_follows_baseline_and_left_out_range(window):
    w = window
    w.manual_baseline.setChecked(True)
    row = _row(w, "oxCCO")

    def colour():
        return w.chrom_table.item(row, 4).foreground().color().name()
    assert colour() == "#2e7d32"
    w.chrom_table.item(row, 2).setText("0.00001")  # far less than can be resolved
    assert colour() == "#c62828"

    def limit():
        return float(w.chrom_table.item(_row(w, "HbO2"), 4).text())
    before = limit()
    w.exclude_edit.setText("530-590")
    w.exclude_edit.editingFinished.emit()
    assert limit() > 5 * before
    w.t_a.setValue(0.0)  # not possible: tissue scatters
    assert w.t_a.value() > 0


def test_calculated_baseline_is_shown(tmp_path, window):
    from test_files_and_settings import _tissue

    w = window
    cfg, _ = _tissue(tmp_path, 0.034, 0.0416)
    cfg.save(tmp_path / "s.yaml")
    w.load_settings(str(tmp_path / "s.yaml"))
    w._load_data()
    w.wait()
    w.tabs.setCurrentIndex(3)
    assert float(w.chrom_table.item(_row(w, "HbO2"), 2).text()) == pytest.approx(0.034, rel=0.03)
    assert "Calculated from the reference" in w.baseline_label.text()
    assert w.gather_config().chromophores.baselines == {}  # calculated again in every run


# ------------------------------------------------------------------ chromophores and settings
def test_adding_a_chromophore_protects_existing_ones(tmp_path, window, home, monkeypatch):
    warnings, answers = [], []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a[2]))
    monkeypatch.setattr(QMessageBox, "question", lambda *a: answers.pop())
    (tmp_path / "s.csv").write_text("nm;value\n" + "".join(f"{x};0,5\n" for x in range(400, 1001)))

    def add(name):
        d = AddChromophoreDialog(window)
        d.file.setText(str(tmp_path / "s.csv"))
        d.name.setText(name)
        d._accept()
        return d.result_path
    assert add("hbo2") is None and "chromophore of the program" in warnings.pop()
    assert add("HbT") is None and "another result map" in warnings.pop()
    assert add("dye") is not None and set(ChromophoreLibrary().get("dye").values) == {0.5}
    answers.append(QMessageBox.StandardButton.No)
    assert add("dye") is None and not warnings
    answers.append(QMessageBox.StandardButton.Yes)
    assert add("dye") is not None


def test_unreadable_chromophore_files_are_reported(qtbot, home):
    (home / "chromophores").mkdir(parents=True)
    (home / "chromophores/notes.txt").write_text("my notes")
    viewer = napari.Viewer(show=False)
    try:
        w = SpectraFitWidget(viewer)
        assert "notes.txt" in w.library_label.text() and "could not be read" in w.status.text()
    finally:
        viewer.close()


def test_settings_with_a_missing_chromophore_change_nothing(tmp_path, window):
    cfg = Config()
    cfg.chromophores.extra_files, cfg.data.binning = ["/nowhere/ICG.csv"], 7
    cfg.save(tmp_path / "s.yaml")
    window.load_settings(str(tmp_path / "s.yaml"))
    assert "ICG.csv was not found" in window.status.text() and window.binning.value() == 1
    window._refresh_chromophore_table(["HbO2"])


# ------------------------------------------------------------------ saving and the screen
def test_save_results_makes_a_new_folder(tmp_path, window, monkeypatch):
    w = window
    _load(w, _cube(tmp_path)[0])
    w.ref_row.setValue(1)
    w._run_fit()
    w.wait()
    (tmp_path / "out").mkdir()
    (tmp_path / "out/summary.csv").write_text("earlier")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path / "out"))
    for _ in range(2):
        w._save_results()
        w.wait()
    assert (tmp_path / "out/summary.csv").read_text() == "earlier"
    folders = [p for p in (tmp_path / "out").iterdir() if p.is_dir()]
    assert len(folders) == 2 and all((p / "results.mat").exists() and not (p / "results.npz").exists() for p in folders)


def test_a_saving_problem_does_not_lose_the_fit(tmp_path, window):
    w = window
    _load(w, _cube(tmp_path)[0])
    w.ref_row.setValue(1)
    (tmp_path / "file").write_text("not a folder")
    w.out_edit.setText(str(tmp_path / "file"))
    w.autosave.setChecked(True)
    w._run_fit()
    w.wait()
    assert w.results is not None and w.map_list.count() > 0 and w.status.text().startswith("Saving")


def test_window_fits_a_laptop_screen(qtbot):
    viewer = napari.Viewer(show=False)
    try:
        w = SpectraFitWidget(viewer)
        viewer.window.add_dock_widget(w, name="SpectraFit", area="right")
        # about 610 and 505 on Linux; fonts and margins differ between systems
        assert viewer.window._qt_window.minimumSizeHint().height() <= 700
        assert w.minimumSizeHint().height() + w.inspector.minimumSizeHint().height() <= 640
    finally:
        viewer.close()


def test_left_out_ranges():
    assert _parse_intervals("600-610; 700 – 705, 650") == [[600, 610], [700, 705], [650, 650]]
    for bad in ("600 to 610", "600,5-610", "abc"):
        with pytest.raises(ValueError, match="not a wavelength range"):
            _parse_intervals(bad)


# ------------------------------------------------------------------ 0.5.1
def test_resolvable_changes_belong_to_their_chromophore(window):
    """Slope model: the values stay next to their chromophore whichever ones are held."""
    w = window
    _set_combo_data(w.mode_combo, "linear_scattering_slope")

    def shown(held):
        w.dp1_held.setText(held)
        w._update_chromophore_plot()
        return {n: w.chrom_table.item(_row(w, n), 4).text() for n in ("HbO2", "HHb", "oxCCO", "redCCO", "water", "fat")}

    for offset in (True, False):
        w.ref_offset.setChecked(offset)
        free = shown("")
        for held in ("HbO2", "HbO2, HHb", "water, fat", "oxCCO"):
            values = shown(held)
            for name, text in values.items():
                if name in held:
                    assert text == "held"
                else:  # fewer unknowns: a little smaller, never another chromophore's size
                    assert 0.05 * float(free[name]) < float(text) <= 1.01 * float(free[name]), (held, name)


def test_typed_variable_name(window, tmp_path):
    from scipy.io import savemat

    sim = make_cube(shape=(8, 9), mode="no_scattering", realistic=True)
    c = sim["cube"][0]
    savemat(tmp_path / "two.mat", {"Ref_hyper": c, "second": c * 0.5, "wavelengths": sim["wavelengths"]})
    w = window
    _load(w, tmp_path / "two.mat")
    w.var_combo.setEditText("second")
    assert w._gather_data().variable == "second"
    w._load_data()
    w.wait()
    np.testing.assert_allclose(w.data.cube[0], c * 0.5, rtol=1e-6)
    w.var_combo.setEditText("not there")
    assert w._gather_data().variable == "not there"  # and not the one chosen before
    w.var_combo.setEditText("")
    assert w._gather_data().variable is None


def test_a_map_without_values(window, tmp_path):
    w = window
    path, _ = _cube(tmp_path)
    _load(w, path)
    _set_combo_data(w.mode_combo, "no_scattering")
    w.ref_row.setValue(1)
    w._run_fit()
    w.wait()
    w.results.maps["StO2"][:] = np.nan
    if w._map_layer("StO2") is not None:
        w.viewer.layers.remove(w._map_layer("StO2"))
    active = w._map_key(w.viewer.layers.selection.active)
    w._focus_map("StO2")
    assert "no values" in w.status.text() and w._map_layer("StO2") is None
    assert w._map_key(w.viewer.layers.selection.active) == active


def test_settings_without_a_reference_pixel_ask_for_one(window, tmp_path, monkeypatch):
    w = window
    path, _ = _cube(tmp_path)
    cfg = Config()
    cfg.data.file, cfg.data.binning, cfg.reference.pixel = str(path), 1, None
    cfg.save(tmp_path / "s.yaml")
    told = []
    monkeypatch.setattr(w, "_info", told.append)
    w.load_settings(str(tmp_path / "s.yaml"))
    w._load_data()
    w.wait()
    w._run_fit()
    assert w._worker is None and "Choose the reference pixel" in told[-1]


@pytest.mark.parametrize("chosen", ["p1/raw.hdr", "p1"])
def test_references_of_loaded_settings_leave_with_their_recording(window, tmp_path, chosen):
    w = window
    _helicoid(tmp_path / "p1")
    for f in (tmp_path / "p1").glob("*.mat"):
        f.unlink()  # leave only the ENVI recording
    path, _ = _cube(tmp_path)
    w.file_edit.setText(str(tmp_path / chosen))
    w._path_edited()
    w._gather_data()
    w.gather_config().save(tmp_path / "s.yaml")
    w.white_edit.clear()
    w.load_settings(str(tmp_path / "s.yaml"))
    assert "p1" in w.white_edit.text()
    w.file_edit.setText(str(path))
    w._path_edited()
    assert w.white_edit.text() == "" and w._gather_data().is_reflectance


def test_a_reference_typed_by_hand_is_kept(window, tmp_path):
    """The window filled the field in, but the user changed it: the settings hold what the user wrote."""
    w = window
    _helicoid(tmp_path / "p1")
    _helicoid(tmp_path / "p2")
    w.file_edit.setText(str(tmp_path / "p1/raw.hdr"))
    w._path_edited()
    w.white_edit.setText(str(tmp_path / "p2/whiteReference.hdr"))
    assert "p2" in w._gather_data().white_reference


def test_pathlength_plot_names_what_the_reference_was(window, tmp_path):
    w = window
    path, _ = _cube(tmp_path)
    _load(w, path)
    labels = []
    for kind in ("pixel", "none"):
        _set_combo_data(w.ref_type, kind)
        w.ref_row.setValue(1)
        w._ref_confirmed = True
        w._run_fit()
        w.wait()
        w._plot_pathlength()
        labels.append([line.get_label() for line in w.inspector.plot.ax.get_lines()])
    assert labels == [["reference pixel"], ["mean over the fitted pixels"]]


def test_plot_reference_accepts_the_same_pixels_as_the_fit(window, tmp_path, monkeypatch):
    w = window
    sim = make_cube(shape=(8, 9), mode="no_scattering", realistic=True)
    c, wl = sim["cube"][0].copy(), sim["wavelengths"]
    c[1, 1, np.argmin(np.abs(wl - 600))] = np.nan
    _load(w, write_mat(tmp_path / "c.mat", c[None], wl))
    w.ref_row.setValue(1)
    w.ref_col.setValue(1)
    errors, shown = [], []
    monkeypatch.setattr(w, "_error", lambda where, e: errors.append(str(e)))
    monkeypatch.setattr(w.inspector, "show_reflectance", lambda *a: shown.append(a[2]))
    w._plot_reference()
    assert "invalid reflectance" in errors.pop() and not shown
    w.exclude_edit.setText("598-602")
    w._plot_reference()
    assert shown == ["Reference spectrum"] and not errors


def test_plot_reference_before_the_model_is_set(window, tmp_path, monkeypatch):
    """Tab 2 comes before tabs 3 and 4: an image outside the fit range, or no chromophore, is no reason to refuse."""
    w = window
    wl = np.arange(760.0, 1001.0, 5.0)
    errors, shown = [], []
    monkeypatch.setattr(w, "_error", lambda where, e: errors.append(str(e)))
    monkeypatch.setattr(w.inspector, "show_reflectance", lambda *a: shown.append(a[2]))
    _load(w, write_mat(tmp_path / "c.mat", np.random.default_rng(0).uniform(0.2, 0.8, (1, 6, 7, wl.size)).astype("f4"), wl))
    w.ref_row.setValue(1)
    shown.clear()
    w._plot_reference()
    for r in range(w.chrom_table.rowCount()):
        w.chrom_table.item(r, 0).setCheckState(Qt.CheckState.Unchecked)
    w._plot_reference()
    assert shown == ["Reference spectrum"] * 2 and not errors


def test_a_task_that_ends_after_closing_is_ignored(qtbot, monkeypatch):
    """The answer of a task that was still running reaches a window that no longer exists."""
    import threading

    viewer = napari.Viewer(show=False)
    w = SpectraFitWidget(viewer)
    go, answers = threading.Event(), []
    monkeypatch.setattr(w, "_error", lambda *a: answers.append(a))

    def task(fail):
        go.wait(20)
        if fail:
            raise ValueError("too late")

    for fail in (True, False):
        go.clear()
        w._run_in_thread(task, fail, answers.append, "Fitting")
        w._closed = True
        go.set()
        qtbot.waitUntil(lambda: w._worker is None, timeout=20000)
        qtbot.wait(50)
        assert not answers and not w.load_button.isEnabled()
    viewer.close()


def test_closing_during_a_fit_asks_and_stops_it(qtbot, monkeypatch):
    from qtpy.QtCore import QEvent, QObject

    viewer = napari.Viewer(show=False)
    w = SpectraFitWidget(viewer)
    answers, asked = [QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes], []
    monkeypatch.setattr(QMessageBox, "question", lambda *a: (asked.append(a[1]), answers.pop(0))[1])
    window = QObject()
    assert not w.eventFilter(window, QEvent(QEvent.Type.Close)) and not asked  # nothing runs: no question
    w._worker = object()
    w.stop_button.setEnabled(True)
    try:
        assert w.eventFilter(window, QEvent(QEvent.Type.Close)) and not w._stop
        assert not w.eventFilter(window, QEvent(QEvent.Type.Close)) and w._stop
    finally:
        w._worker = None
        viewer.close()
    assert len(asked) == 2
