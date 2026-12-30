"""Smoke test of the napari widget (skipped when napari is not installed).

Run headless on Linux with:  xvfb-run -a python -m pytest tests/test_gui.py
"""

import numpy as np
import pytest

napari = pytest.importorskip("napari")


def test_widget_full_workflow(tmp_path, qtbot):
    from spectrafit.napari_plugin.widget import SpectraFitWidget, _set_combo_data
    from number_cubes import make_cube, write_mat

    sim = make_cube(shape=(24, 20), mode="fixed_b", fixed_b=1.2, seed=2, realistic=True)
    mat = write_mat(tmp_path / "cube.mat", sim["cube"], sim["wavelengths"])
    viewer = napari.Viewer(show=False)
    try:
        w = SpectraFitWidget(viewer)
        w.file_edit.setText(str(mat))
        w._inspect(str(mat))
        w.binning.setValue(1)
        cfg = w.gather_config()
        w._loaded(w._do_load(cfg.data))
        assert "SpectraFit: colour preview" in viewer.layers
        w.ref_row.setValue(0)
        w.ref_col.setValue(0)
        w.ref_row.editingFinished.emit()  # row 0, column 0 is confirmed by leaving the field
        _set_combo_data(w.mode_combo, "fixed_b")
        w.fixed_b.setValue(1.2)
        _set_combo_data(w.pl_mode, "constant")
        w.out_edit.setText(str(tmp_path / "out"))
        cfg = w.gather_config()
        assert cfg.reference.pixel == [0, 0] and cfg.model.mode == "fixed_b"
        w._run_fit()  # fits and saves beside the window
        qtbot.waitUntil(lambda: w._worker is None and w.results is not None, timeout=60000)
        assert "SpectraFit map: HbT" in viewer.layers
        est = w.results.maps["HbO2"][0]
        assert np.nanmax(np.abs(est - sim["HbO2"][0])) < 1e-4
        assert any((tmp_path / "out").rglob("results.mat")) and "Saved to" in w.status.text()
        # settings survive a save/load round trip through the widget
        cfg.save(tmp_path / "s.yaml")
        w2 = SpectraFitWidget(viewer)
        w2.load_settings(str(tmp_path / "s.yaml"))
        assert w2.gather_config().to_dict() == cfg.to_dict()
    finally:
        viewer.close()


@pytest.fixture
def fitted_maps(tmp_path, qtbot):
    from spectrafit.napari_plugin.widget import SpectraFitWidget, _set_combo_data
    from number_cubes import make_cube, write_mat

    sim = make_cube(shape=(12, 12), mode="no_scattering", seed=3, realistic=True)
    mat = write_mat(tmp_path / "cube.mat", sim["cube"], sim["wavelengths"])
    viewer = napari.Viewer(show=False)
    try:
        widget = SpectraFitWidget(viewer)
        widget.file_edit.setText(str(mat))
        widget.binning.setValue(1)
        widget.autosave.setChecked(False)
        _set_combo_data(widget.mode_combo, "no_scattering")
        widget._loaded(widget._do_load(widget.gather_config().data))
        widget.ref_row.setValue(0)
        widget.ref_col.setValue(0)
        widget._fitted(widget._do_fit(widget.gather_config()))
        yield viewer, widget
    finally:
        viewer.close()


def test_selected_map_is_the_visible_edited_layer(fitted_maps):
    from qtpy.QtWidgets import QComboBox

    viewer, widget = fitted_maps
    widget._focus_map("HbO2")
    widget._focus_map("HbT")
    selected = viewer.layers["SpectraFit map: HbO2"]
    previous = viewer.layers["SpectraFit map: HbT"]
    old_colormap = previous.colormap.name
    viewer.layers.selection.active = selected  # select a lower map in napari's left-hand list
    assert selected.visible and previous.visible  # preserve layers used for blending
    assert next(layer for layer in reversed(viewer.layers)
                if layer.name.startswith("SpectraFit map: ")) is selected
    controls = viewer.window._qt_viewer.controls.currentWidget()
    assert controls.layer is selected
    combo = controls.findChild(QComboBox, "colormapComboBox")
    combo.setCurrentIndex(combo.findData("viridis"))
    assert selected.metadata["base_colormap"].name == "viridis" and previous.colormap.name == old_colormap
    assert viewer.text_overlay.text == widget.results.labels["HbO2"]


def test_grid_labels_follow_maps_and_selection(fitted_maps):
    viewer, widget = fitted_maps
    widget._focus_map("HbO2")
    widget.side_by_side.setChecked(True)
    first = viewer.layers["SpectraFit map: HbO2"]
    second = viewer.layers["SpectraFit map: HbT"]
    maps = [layer for layer in viewer.layers if layer.name.startswith("SpectraFit map: ")]
    assert all(layer.name_overlay.visible for layer in maps)
    assert not viewer.text_overlay.visible
    order = list(viewer.layers)
    viewer.layers.selection.active = first
    assert list(viewer.layers) == order and first.visible and second.visible
    viewer.layers.move(viewer.layers.index(first), 0)
    assert first.name_overlay.visible
    second.visible = False
    assert first.name_overlay.visible and not second.visible
    widget.side_by_side.setChecked(False)
    assert not any(layer.name_overlay.visible for layer in maps)
    assert viewer.text_overlay.visible
    viewer.grid.enabled = True  # the native grid button also gets labels
    assert all(layer.name_overlay.visible for layer in maps)
    viewer.grid.enabled = False
    assert not any(layer.name_overlay.visible for layer in maps)


def test_numeric_two_slope_scale_preserves_values(fitted_maps):
    viewer, widget = fitted_maps
    widget._focus_map("HbO2")
    layer = widget._map_layer("HbO2")
    original = layer.data.copy()
    for name, value in (("Min", "-2e-6"), ("Centre", "0"), ("Max", "8e-6")):
        widget.scale_fields[name].setText(value)
    widget._apply_scale()
    np.testing.assert_allclose(layer.contrast_limits, [-2e-6, 8e-6])
    np.testing.assert_allclose(layer.colormap.map([0.2]), layer.metadata["base_colormap"].map([0.5]), atol=1e-6)
    layer.reset_contrast_limits()  # native auto contrast must keep the chosen centre
    lo, hi = layer.contrast_limits
    assert lo < 0 < hi
    np.testing.assert_allclose(layer.colormap.map([(0 - lo) / (hi - lo)]),
                               layer.metadata["base_colormap"].map([0.5]), atol=1e-6)
    widget._auto_scale()
    np.testing.assert_array_equal(layer.data, original)
    limits = layer.contrast_limits
    widget.scale_fields["Min"].setText("1")
    widget._apply_scale()
    assert layer.contrast_limits == limits and "Min" in widget.status.text()


def test_hidden_settings_survive_widget_roundtrip(fitted_maps):
    _, widget = fitted_maps
    cfg = widget.gather_config()
    cfg.data.wavelengths = widget.data.wavelengths.tolist()
    cfg.data.min_reflectance = 0.04
    cfg.solver.chunk_size = 73
    cfg.model.mode = "delta_p1_reflectance"
    cfg.model.fix_scattering_amplitude = False
    cfg.model.held_chromophores = ["water", "fat"]
    cfg.solver.max_iterations = 37
    widget.apply_config(cfg)
    restored = widget.gather_config()
    assert restored.data.wavelengths == cfg.data.wavelengths
    assert restored.data.min_reflectance == 0.04 and restored.solver.chunk_size == 73
    assert restored.model.mode == "delta_p1_reflectance" and not restored.model.fix_scattering_amplitude
    assert restored.model.held_chromophores == ["water", "fat"] and restored.solver.max_iterations == 37


def test_changed_data_requires_reload(fitted_maps, monkeypatch):
    _, widget = fitted_maps
    started = []
    monkeypatch.setattr(widget, "_run_in_thread", lambda *a, **k: started.append(True))
    widget.binning.setValue(2)
    widget._run_fit()
    assert not started and widget.tabs.currentIndex() == 0
    assert "Load data" in widget.status.text()
    widget._loaded(widget._do_load(widget.gather_config().data))
    result = widget._do_fit(widget.gather_config())
    assert result.maps["HbO2"].shape == (1, 6, 6) and result.config.data.binning == 2


def test_regions_keep_original_coordinates_after_reload(fitted_maps):
    viewer, widget = fitted_maps
    polygon = np.array([[2., 2.], [2., 6.], [6., 6.], [6., 2.]])
    for name in ("Reference region", "Fit region"):
        viewer.add_shapes([polygon], name=name, shape_type="polygon")
    widget.mask_poly_on.setChecked(True)
    original = widget.gather_config()
    widget.binning.setValue(2)
    widget._loaded(widget._do_load(widget.gather_config().data))
    widget._crop = [2, 10, 2, 10]
    widget._loaded(widget._do_load(widget.gather_config().data))
    restored = widget.gather_config()
    assert restored.reference.roi == original.reference.roi
    assert restored.mask.polygons == original.mask.polygons
    viewer.layers.remove("Fit region")
    with pytest.raises(ValueError, match="no fit region"):
        widget.gather_config()


def test_renamed_map_and_reference_survive_grid(fitted_maps):
    viewer, widget = fitted_maps
    layer = widget._map_layer("HbT")
    count = len(viewer.layers)
    layer.name = "My haemoglobin map"
    widget._focus_map("HbT")
    assert widget._map_layer("HbT") is layer and len(viewer.layers) == count
    widget.ref_row.setValue(1)
    marker = viewer.layers["Reference pixel"]
    assert marker.visible
    widget.side_by_side.setChecked(True)
    widget.side_by_side.setChecked(False)
    assert marker.visible
    widget._clear_results()
    assert layer not in viewer.layers


def test_reference_marker_pick_and_drag(tmp_path, qtbot):
    """The cross snaps to the pixel it is drawn on, can be dragged, stays above the image after reloading."""
    from spectrafit.napari_plugin.widget import SpectraFitWidget
    from number_cubes import make_cube, write_mat

    sim = make_cube(shape=(40, 40), mode="no_scattering", seed=1, realistic=True)
    mat = write_mat(tmp_path / "cube.mat", sim["cube"], sim["wavelengths"])
    viewer = napari.Viewer(show=False)
    try:
        w = SpectraFitWidget(viewer)
        w.file_edit.setText(str(mat))
        w.binning.setValue(2)
        w._loaded(w._do_load(w.gather_config().data))
        w._start_pick_pixel()
        viewer.layers["Reference pixel"].add(np.array([[10.7, 5.2]]))
        assert viewer.layers["Reference pixel"].data.tolist() == [[11.0, 5.0]]
        assert (w.ref_row.value(), w.ref_col.value()) == (22, 10)  # binning 2

        class Ev:
            type = "mouse_press"

        ev = Ev()
        viewer.cursor.position = (11.2, 4.9)
        gen = w._on_click(viewer, ev)
        next(gen)
        assert viewer.camera.mouse_pan is False
        ev.type = "mouse_move"
        viewer.cursor.position = (15.4, 8.6)
        next(gen)
        ev.type = "mouse_release"
        with pytest.raises(StopIteration):
            next(gen)
        assert viewer.camera.mouse_pan is True
        assert (w.ref_row.value(), w.ref_col.value()) == (30, 18)

        w._loaded(w._do_load(w.gather_config().data))  # reloading must not hide the cross
        assert viewer.layers[-1].name == "Reference pixel"
    finally:
        viewer.close()


def test_clickable_image_cues(tmp_path, qtbot):
    """Crosshair cursor over the image, hand over the reference cross, yellow square on the inspected pixel."""
    from spectrafit.napari_plugin.widget import INSPECTED, SpectraFitWidget
    from number_cubes import make_cube, write_mat

    sim = make_cube(shape=(40, 40), mode="no_scattering", seed=1, realistic=True)
    mat = write_mat(tmp_path / "cube.mat", sim["cube"], sim["wavelengths"])
    viewer = napari.Viewer(show=False)
    try:
        w = SpectraFitWidget(viewer)
        w.file_edit.setText(str(mat))
        w.binning.setValue(1)
        w._loaded(w._do_load(w.gather_config().data))
        w.ref_row.setValue(5)
        w.ref_col.setValue(5)

        class Ev:
            type = "mouse_move"

        for pos, style in (((20, 20), "crosshair"), ((5, 5), "pointing"), ((-10, -10), "standard")):
            viewer.cursor.position = pos
            w._on_mouse_move(viewer, Ev())
            assert viewer.cursor.style == style

        active = viewer.layers.selection.active
        ev = Ev()
        ev.type = "mouse_press"
        viewer.cursor.position = (30.3, 12.8)
        gen = w._on_click(viewer, ev)
        with pytest.raises(StopIteration):
            next(gen)
        assert viewer.layers[INSPECTED].data.tolist() == [[30.0, 13.0]]
        assert np.all(viewer.layers[INSPECTED].size == 1)  # outlines exactly that one pixel
        assert viewer.layers.selection.active is active  # the marker must not steal the selection
        assert viewer.layers[-1].name == "Reference pixel"

        w._loaded(w._do_load(w.gather_config().data))  # a new image clears the old marker
        assert INSPECTED not in viewer.layers
    finally:
        viewer.close()


def test_map_list_tick_and_untick(tmp_path, qtbot):
    """Clicking a tick box ticks/unticks the map; clicking a name shows that map."""
    from qtpy.QtCore import QPoint, Qt
    from qtpy.QtTest import QTest

    from spectrafit.napari_plugin.widget import SpectraFitWidget
    from number_cubes import make_cube, write_mat

    sim = make_cube(shape=(20, 20), mode="no_scattering", seed=1, realistic=True)
    mat = write_mat(tmp_path / "cube.mat", sim["cube"], sim["wavelengths"])
    viewer = napari.Viewer(show=False)
    try:
        w = SpectraFitWidget(viewer)
        w.file_edit.setText(str(mat))
        w.binning.setValue(1)
        w._loaded(w._do_load(w.gather_config().data))
        w.ref_row.setValue(0)
        w.ref_col.setValue(0)
        w.autosave.setChecked(False)
        w._fitted(w._do_fit(w.gather_config()))
        w.show()
        lw = w.map_list
        it = lw.item(0)
        it.setCheckState(Qt.CheckState.Unchecked)  # it is one of the maps shown after a fit
        key = it.data(Qt.ItemDataRole.UserRole)
        layer = f"SpectraFit map: {key}"

        def click(x):
            lw.scrollToItem(it)
            r = lw.visualItemRect(it)
            QTest.mouseClick(lw.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(r.left() + x, r.center().y()))

        def ticked():
            return it.checkState() == Qt.CheckState.Checked

        assert not ticked() and layer not in viewer.layers
        click(10)  # tick box
        assert ticked() and layer in viewer.layers
        click(10)  # tick box again: must untick
        assert not ticked() and layer not in viewer.layers
        click(80)  # the name: shows it
        assert ticked() and viewer.layers[layer].visible and viewer.layers.selection.active.name == layer
        click(80)  # the name again: stays shown
        assert ticked()
        w._check_maps(lambda k: False)  # "Hide all"
        assert not any(l.name.startswith("SpectraFit map: ") for l in viewer.layers)
        click(80)  # the name right after "Hide all" still shows it
        assert ticked() and layer in viewer.layers
    finally:
        viewer.close()


def test_new_image_starts_clean(tmp_path, qtbot, monkeypatch):
    """After a fit, loading another image clears the fit and everything drawn on the old image;
    reloading the same image (e.g. other binning) keeps crop and reference."""
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QMessageBox

    from spectrafit.napari_plugin.widget import INSPECTED, SpectraFitWidget
    from number_cubes import make_cube, write_envi, write_mat

    a = make_cube(shape=(20, 20), mode="no_scattering", seed=1, realistic=True)
    b = make_cube(shape=(16, 18), mode="no_scattering", seed=2, realistic=True)
    mat_a = write_mat(tmp_path / "a.mat", a["cube"], a["wavelengths"])
    mat_b = write_mat(tmp_path / "b.mat", b["cube"], b["wavelengths"])
    envi_dir = tmp_path / "envi"
    envi_dir.mkdir()
    write_envi(envi_dir / "raw", (a["cube"][0] * 1000).astype("u2"), a["wavelengths"])
    write_envi(envi_dir / "whiteReference", np.full((1, 20, a["wavelengths"].size), 1000, "u2"), a["wavelengths"])
    viewer = napari.Viewer(show=False)
    try:
        w = SpectraFitWidget(viewer)
        w.binning.setValue(1)
        w.autosave.setChecked(False)
        w.file_edit.setText(str(mat_a))
        w._loaded(w._do_load(w.gather_config().data))
        w.ref_row.setValue(3)
        w.ref_col.setValue(4)
        w._crop = [0, 18, 0, 18]
        w._loaded(w._do_load(w.gather_config().data))
        w._fitted(w._do_fit(w.gather_config()))
        lw = w.map_list
        assert lw.count() > 0 and any(l.name.startswith("SpectraFit map: ") for l in viewer.layers)
        w.inspector.info.setText("pixel row 1, col 1: HbO2 0.1")

        # same image again (e.g. other binning): fit cleared, crop and reference kept
        w._loaded(w._do_load(w.gather_config().data))
        assert w.results is None and lw.count() == 0
        assert w._crop == [0, 18, 0, 18] and w._ref_confirmed and "Reference pixel" in viewer.layers

        # another image: everything from the first one is gone
        w._fitted(w._do_fit(w.gather_config()))
        w.file_edit.setText(str(mat_b))
        cfg = w.gather_config()
        cfg.data.crop = None  # the Load data button clears a previous image's crop
        w._loaded(w._do_load(cfg.data))
        assert w.results is None and lw.count() == 0 and w.notes.toPlainText() == ""
        assert not any(l.name.startswith("SpectraFit map: ") for l in viewer.layers) and INSPECTED not in viewer.layers
        assert w.inspector.info.text().startswith("Click a pixel") and w.inspector._last is None
        assert not viewer.text_overlay.visible and w.progress.value() == 0
        assert w._crop is None and not w.undo_crop_button.isEnabled() and "Reference pixel" not in viewer.layers
        assert w.data.shape == (16, 18)  # loaded without the old crop
        assert "previous image were cleared" in w.data_info.toPlainText()

        # running now asks before reusing the old reference pixel; "No" goes to tab 2
        monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No)
        started = []
        monkeypatch.setattr(w, "_run_in_thread", lambda *a, **k: started.append(1))
        w._run_fit()
        assert not started and w.tabs.currentIndex() == 1
        monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
        w._run_fit()
        assert started and w._ref_confirmed and "Reference pixel" in viewer.layers

        # white/dark references found next to an ENVI file are not carried over to the next file
        w._inspect(str(envi_dir / "raw.hdr"))
        assert w.white_edit.text() and w.kind_combo.currentData() == "raw"
        w._inspect(str(mat_a))
        assert w.white_edit.text() == "" and w.kind_combo.currentData() == "refl"
    finally:
        viewer.close()


def test_error_maps_not_listed_and_pathlength_plot(tmp_path, qtbot):
    """se_* maps are saved but not listed; the δ-P1 model's pathlength plot shows real per-pixel curves after a fit."""
    from qtpy.QtCore import Qt

    from spectrafit.napari_plugin.widget import INSPECTED, SpectraFitWidget, _set_combo_data
    from number_cubes import make_cube, write_mat

    sim = make_cube(shape=(24, 24), mode="no_scattering", seed=3, realistic=True)
    mat = write_mat(tmp_path / "t.mat", sim["cube"], sim["wavelengths"])
    r, c = 0, 0
    viewer = napari.Viewer(show=False)
    try:
        w = SpectraFitWidget(viewer)
        w.file_edit.setText(str(mat))
        w.binning.setValue(1)
        w.autosave.setChecked(False)
        w._loaded(w._do_load(w.gather_config().data))
        w.ref_row.setValue(r)
        w.ref_col.setValue(c)
        _set_combo_data(w.mode_combo, "delta_p1_reflectance")
        # the pathlength choice does not apply; the tissue optics and the anchor do
        assert w.pl_mode.isHidden() and not w.tissue_row1.isHidden() and not w.tissue_row2.isHidden()
        assert not w.dp1_fix_a.isHidden() and not w.dp1_held.isHidden() and "Tissue optics" in w.pl_box.title()
        assert w.chrom_table.item(0, 4).text() not in ("", "held")  # resolvable estimate from the δ-P1 sensitivities

        w._plot_pathlength()  # before the fit: the reference tissue's curve
        lines = w.inspector.plot.ax.get_lines()
        assert len(lines) == 1 and np.ptp(lines[0].get_ydata()) > 0
        assert "baseline" in w.inspector.info.text()

        w._fitted(w._do_fit(w.gather_config()))
        keys = [w.map_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(w.map_list.count())]
        assert "residual_rms" in keys and not any(k.startswith("se_") for k in keys)
        assert any(k.startswith("se_") for k in w.results.maps)  # still saved
        assert any(n.startswith("Typical standard error") for n in w.results.notes)

        w._mark_inspected(5, 7)
        w._plot_pathlength()  # after the fit: reference pixel and inspected pixel
        labels = [l.get_label() for l in w.inspector.plot.ax.get_lines()]
        assert labels == ["reference pixel", "pixel row 5, col 7"]
        y = w.inspector.plot.ax.get_lines()[1].get_ydata()
        assert np.allclose(y, w.results.pixel_pathlength(0, 5, 7))
        assert not np.allclose(y, w.inspector.plot.ax.get_lines()[0].get_ydata())  # pixels differ

        fit = w.results.pixel_fit(w.data, 0, 5, 7)  # the inspector's fit and its components
        assert fit["fitted"] is not None and "HbO2" in fit["components"] and "scattering" in fit["components"]

        _set_combo_data(w.mode_combo, "free_scattering")  # back to a Beer–Lambert model
        assert not w.pl_mode.isHidden() and w.dp1_fix_a.isHidden() and w.pl_box.title() == "Optical pathlength"
    finally:
        viewer.close()


def test_band_slider_shows_reflectance_and_wavelength(fitted_maps):
    """Moving the band slider shows the reflectance at that band; the slider is labelled with the wavelength."""
    from spectrafit.napari_plugin.widget import REFLECTANCE

    viewer, w = fitted_maps
    layer = viewer.layers[REFLECTANCE]
    ax = w._band_axis()
    wl = layer.metadata["wavelengths"]
    assert ax == viewer.dims.ndim - 3 and not layer.visible  # hidden until the slider is moved
    assert viewer.dims.axis_labels[ax].startswith("λ ") and viewer.dims.axis_labels[ax].endswith(" nm")
    w._focus_map("HbT")
    viewer.dims.set_current_step(ax, 40)
    assert layer.visible
    names = [la.name for la in viewer.layers]
    assert names.index(REFLECTANCE) > names.index("SpectraFit map: HbT")  # above the maps …
    for overlay in ("Reference pixel",):
        if overlay in names:
            assert names.index(overlay) > names.index(REFLECTANCE)  # … but below the reference marker
    assert viewer.dims.axis_labels[ax] == "λ " + f"{wl[40]:.1f}".rstrip("0").rstrip(".") + " nm"
    w._focus_map("HbO2")  # choosing a map brings it back on top
    names = [la.name for la in viewer.layers]
    assert names.index("SpectraFit map: HbO2") > names.index(REFLECTANCE)


def test_band_slider_time_series_and_grid(tmp_path, qtbot):
    from spectrafit.napari_plugin.widget import REFLECTANCE, SpectraFitWidget
    from number_cubes import make_cube, write_mat

    sim = make_cube(shape=(8, 8), mode="no_scattering", n_frames=3, seed=5)
    mat = write_mat(tmp_path / "ts.mat", sim["cube"], sim["wavelengths"])
    viewer = napari.Viewer(show=False)
    try:
        w = SpectraFitWidget(viewer)
        w.file_edit.setText(str(mat))
        w.binning.setValue(1)
        w._loaded(w._do_load(w.gather_config().data))
        ax = w._band_axis()
        assert viewer.layers[REFLECTANCE].ndim == 4
        assert viewer.dims.axis_labels[ax].startswith("λ ") and viewer.dims.axis_labels[ax + 1] == "frame"
        viewer.dims.set_current_step(ax + 1, 2)  # the time slider does not show the reflectance
        assert not viewer.layers[REFLECTANCE].visible
        viewer.grid.enabled = True  # side by side: the band slider does not add a panel
        viewer.dims.set_current_step(ax, 10)
        assert not viewer.layers[REFLECTANCE].visible
        viewer.grid.enabled = False
        viewer.dims.set_current_step(ax, 20)
        assert viewer.layers[REFLECTANCE].visible
    finally:
        viewer.close()


def test_hold_at_baseline_field(tmp_path, qtbot):
    from spectrafit.config import DELTA_P1_MODEL, PATHLENGTH_LABELS
    from spectrafit.napari_plugin.widget import SpectraFitWidget, _set_combo_data

    viewer = napari.Viewer(show=False)
    try:
        w = SpectraFitWidget(viewer)
        assert PATHLENGTH_LABELS["gray_matter_table"] == "Gray matter (fixed curve)"
        assert w.dp1_held.placeholderText() == "names, e.g. water, fat"
        _set_combo_data(w.mode_combo, DELTA_P1_MODEL)
        w._update_visibility()
        assert not w.dp1_held.isHidden() and "baseline" in w.dp1_held.toolTip()
        _set_combo_data(w.mode_combo, "fixed_b")
        w._update_visibility()
        assert w.dp1_held.isHidden()
    finally:
        viewer.close()


def test_model_tab_fits_the_panel_width(qtbot):
    """No model may need sideways scrolling, and the fields must not move right when the model changes."""
    from qtpy.QtWidgets import QApplication

    from spectrafit.config import MODES
    from spectrafit.napari_plugin.widget import SpectraFitWidget, _set_combo_data

    viewer = napari.Viewer(show=False)
    try:
        w = SpectraFitWidget(viewer)
        w.resize(520, 900)
        w.show()
        w.tabs.setCurrentIndex(2)
        starts = []
        for mode in MODES:
            _set_combo_data(w.mode_combo, mode)
            for _ in range(8):
                QApplication.processEvents()
            assert w.tabs.widget(2).horizontalScrollBar().maximum() == 0, mode
            starts.append(w.mode_combo.x())
        assert max(starts) - min(starts) < 60
    finally:
        viewer.close()


def test_unneeded_napari_controls_stay_hidden(qtbot):
    from qtpy.QtWidgets import QApplication

    from spectrafit.napari_plugin.widget import simplify_window

    viewer = napari.Viewer(show=False)
    try:
        simplify_window(viewer)
        viewer.window._qt_window.show()
        layer = viewer.add_image(np.zeros((5, 5)))
        viewer.add_points(np.zeros((1, 2)))  # changing the layer changes the hint text and buttons
        viewer.layers.selection.active = layer
        viewer.window._qt_window.resize(1300, 800)
        for _ in range(8):
            QApplication.processEvents()
        buttons, bar = viewer.window._qt_viewer.viewerButtons, viewer.window._status_bar
        for part in (buttons.consoleButton, buttons.ndisplayButton, bar._activity_item):
            assert not part.isVisible()
        assert viewer.help and bar._help.text() == ""  # napari has a hint for this layer, but it is not shown
        assert buttons.resetViewButton.isVisible() and buttons.gridViewButton.isVisible()  # the useful ones stay
        assert bar.isVisible()  # with the value under the mouse
    finally:
        viewer.close()


def test_default_maps_and_colorbars(fitted_maps):
    viewer, widget = fitted_maps
    maps = {widget._map_key(la): la for la in viewer.layers if widget._map_key(la) is not None}
    assert {"HbT", "HbO2", "HHb", "oxCCO", "redCCO", "diffCCO", "residual_rms"} == set(maps)
    assert "StO2" in widget.results.maps  # still computed, in the list
    assert all(la.colorbar.visible for la in maps.values())
    widget._focus_map("StO2")
    assert widget._map_layer("StO2").colorbar.visible
    assert [k for k, la in maps.items() if la.visible] == []  # one map, so one colour bar on the image


def test_automatic_scale_leaves_room_around_zero():
    from spectrafit.napari_plugin.widget import _two_sided

    np.testing.assert_allclose(_two_sided(1e-4, 0.3), (-0.015, 0.3))
    np.testing.assert_allclose(_two_sided(-0.2, -0.1), (-0.2, 0.01))
    np.testing.assert_allclose(_two_sided(-0.1, 0.28), (-0.1, 0.3))
    np.testing.assert_allclose(_two_sided(-0.0008, 0.0009), (-0.0008, 0.001))  # labels at 0 and 0.001
    assert _two_sided(0.0, 0.0)[0] < 0 < _two_sided(0.0, 0.0)[1]


def test_side_by_side_redraws_once_and_shows_whole_maps(fitted_maps):
    viewer, widget = fitted_maps
    canvas = viewer.window._qt_viewer.canvas
    built, original = [], canvas._init_or_update_grid
    canvas._init_or_update_grid = lambda *a, **k: (built.append(viewer.grid.enabled), original(*a, **k))[1]
    try:
        viewer.camera.zoom = 3.21
        before = (tuple(viewer.camera.center), viewer.camera.zoom)
        widget.side_by_side.setChecked(True)
        assert viewer.grid.enabled and sum(built) == 1  # not once per layer
        maps = [la for la in viewer.layers if widget._map_key(la) is not None]
        assert len(canvas.grid_cameras) >= len(maps) and all(la.visible for la in maps)
        height, width = widget._map_layer("HbT").data.shape[-2:]
        rows, cols = viewer.grid.actual_shape(viewer.layers)
        panel_h, panel_w = np.array(canvas.size) / (rows, cols)
        assert viewer.camera.zoom * height <= panel_h * 1.01 and viewer.camera.zoom * width <= panel_w * 1.01
        widget.side_by_side.setChecked(False)
        assert not viewer.grid.enabled
        np.testing.assert_allclose(viewer.camera.center, before[0])
        assert viewer.camera.zoom == pytest.approx(before[1])  # back to the zoom of the single view
    finally:
        del canvas._init_or_update_grid


def test_only_dp1_without_reference(fitted_maps):
    from spectrafit.napari_plugin.widget import _set_combo_data
    widget = fitted_maps[1]

    def enabled():
        return [widget.mode_combo.itemData(i) for i in range(widget.mode_combo.count())
                if widget.mode_combo.model().item(i).isEnabled()]
    _set_combo_data(widget.ref_type, "pixel")
    _set_combo_data(widget.mode_combo, "fixed_b")
    _set_combo_data(widget.ref_type, "none")
    assert widget.mode_combo.currentData() == "delta_p1_reflectance" and enabled() == ["delta_p1_reflectance"]
    widget.gather_config().validate()
    _set_combo_data(widget.ref_type, "roi")  # the earlier model comes back
    assert widget.mode_combo.currentData() == "fixed_b" and len(enabled()) == widget.mode_combo.count()
    _set_combo_data(widget.mode_combo, "delta_p1_reflectance")
    _set_combo_data(widget.ref_type, "none")
    _set_combo_data(widget.ref_type, "pixel")  # δ-P1 was the user's own choice: it stays
    assert widget.mode_combo.currentData() == "delta_p1_reflectance"


def test_loaded_settings_do_not_bring_back_an_older_model(fitted_maps, tmp_path):
    from spectrafit.napari_plugin.widget import _set_combo_data
    widget = fitted_maps[1]
    _set_combo_data(widget.ref_type, "none")
    path = tmp_path / "absolute.yaml"
    widget.gather_config().save(path)
    _set_combo_data(widget.ref_type, "pixel")
    _set_combo_data(widget.mode_combo, "fixed_b")
    widget.load_settings(str(path))
    assert widget.mode_combo.currentData() == "delta_p1_reflectance"
    _set_combo_data(widget.ref_type, "pixel")
    assert widget.mode_combo.currentData() == "delta_p1_reflectance"


def test_pixel_filters_are_not_hidden_in_advanced(fitted_maps, tmp_path):
    widget = fitted_maps[1]
    for box in widget._mask_boxes():
        box.setChecked(False)
    widget.adv_box.setChecked(False)
    assert widget.adv_box.isAncestorOf(widget.mask_min_on) and widget.mask_min_on.isHidden()
    assert widget.adv_box.title() == "Advanced"
    widget.adv_box.setChecked(True)
    assert not widget.mask_min_on.isHidden() and widget.mask_min_on.isEnabled()
    widget.mask_min_on.setChecked(True)
    widget.adv_box.setChecked(False)  # folded, but the filter still works: the title says so
    assert "filter on" in widget.adv_box.title() and widget.gather_config().mask.min_reflectance is not None
    path = tmp_path / "mask.yaml"
    widget.gather_config().save(path)
    widget.mask_min_on.setChecked(False)
    widget.load_settings(str(path))
    assert widget.adv_box.isChecked() and widget.mask_min_on.isChecked()
