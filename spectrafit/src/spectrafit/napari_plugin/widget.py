"""SpectraFit dock widget for napari.

Tabs: 1 Data · 2 Reference · 3 Model · 4 Chromophores · 5 Run.
A second dock, the fit inspector, plots the spectrum and fit of any clicked pixel.
All settings map one-to-one to the YAML settings file (spectrafit.config.Config).
"""

from __future__ import annotations

import copy
import re
import traceback
from contextlib import nullcontext
from pathlib import Path
from typing import List, Optional

import numpy as np
from qtpy.QtCore import QEvent, QObject, Qt, QTimer, Signal
from qtpy.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDockWidget,
                            QDoubleSpinBox,
                            QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                            QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                            QScrollArea, QSpinBox, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from ..chromophores import (UNIT_DESCRIPTIONS, Chromophore, ChromophoreLibrary, absorption_matrix, builtin_dir,
                            collinearity_report, common_range, detection_limits, match_names, read_chromophore_file,
                            reserved_name, user_dir, write_chromophore_file)
from .. import dp1
from ..config import (DELTA_P1_MODEL, LINEAR_SLOPE_MODEL, MODE_LABELS, PATHLENGTH_LABELS, PATHLENGTH_MODES,
                      REFERENCE_LABELS, REFERENCE_OFFSET_MODES, REFERENCE_TYPES, Config, DataSettings, ModelSettings,
                      PathlengthSettings, TissueSettings)
from ..io import inspect_file, is_reference_of, read_spectrum_file, resolve_files
from ..paths import find_guide
from ..pathlength import JACQUES_TISSUES, global_pathlength
from ..pipeline import fresh_folder, reference_baseline

AXES_CHOICES = ["(automatic)", "HWB", "WHB", "BHW", "BWH", "HBW", "WBH", "HWBT", "WHBT", "BHWT", "THWB", "HWTB"]
MAIN_MAPS = ["HbT", "HbO2", "HHb", "diffCCO", "oxCCO", "redCCO", "b", "delta_a", "residual_rms"]
"""Maps ticked after a fit; the others are in the list."""
OVERLAYS = ("Fit region", "Crop", "Reference region", "Inspected pixel", "Reference pixel")
INSPECTED = "Inspected pixel"
REFLECTANCE = "SpectraFit: reflectance"
"""Marker layers that must always be drawn above the images (last = topmost)."""


# ---------------------------------------------------------------------------- small helpers
def _dspin(lo, hi, val, step=0.1, dec=3, suffix="") -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(val)
    if suffix:
        s.setSuffix(suffix)
    return s


def _ispin(lo, hi, val) -> QSpinBox:
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(val)
    return s


def _combo(items, data=None) -> QComboBox:
    c = QComboBox()
    for i, it in enumerate(items):
        c.addItem(it, data[i] if data else it)
    return c


def simplify_window(viewer) -> None:
    """Hide napari controls that SpectraFit does not need: the Python console button, the 2D/3D button, the
    shortcut hints ("use <2> for transform") and the activity button. Only for SpectraFit's own window, not when it
    runs as a plugin in someone's napari. These are private parts of napari, so a missing one is skipped."""
    for path in ("_qt_viewer.viewerButtons.consoleButton", "_qt_viewer.viewerButtons.ndisplayButton",
                 "_status_bar._activity_item"):
        part = viewer.window
        for name in path.split("."):
            part = getattr(part, name, None)
        if part is not None:
            part.hide()
    bar = getattr(viewer.window, "_status_bar", None)
    if hasattr(bar, "setHelpText"):  # napari shows the hint again with every new text, so keep it empty instead
        bar.setHelpText("")
        bar.setHelpText = lambda text: None


def _two_sided(lo, hi, centre=0.0, fraction=0.05):
    """Colour limits with room on both sides of the centre: each side reaches at least `fraction` of the other. Without
    it a map with almost no negative values shows its noise around zero in the strongest negative colour. The longer
    side is rounded up to a neat number, so that the colour bar has more labels than just the centre."""
    below, above = max(centre - lo, 0.0), max(hi - centre, 0.0)
    if max(below, above) > 0:
        power = 10.0 ** np.floor(np.log10(max(below, above)))
        neat = next(s * power for s in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10)
                    if s * power >= max(below, above) * (1 - 1e-9))
        below, above = (neat, above) if below > above else (below, neat)
    eps = max(abs(lo), abs(hi), abs(centre), 1.0) * 1e-12
    return centre - max(below, fraction * above, eps), centre + max(above, fraction * below, eps)


def _compact_combo(c: QComboBox) -> None:
    """Let a dropdown shrink with the panel (instead of forcing the panel as wide as its longest option),
    while the opened list stays wide enough to show every option in full."""
    from qtpy.QtWidgets import QSizePolicy

    c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    c.setMinimumContentsLength(10)
    c.setMinimumWidth(120)  # otherwise some styles still take the longest option as the minimum
    c.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    view = c.view()
    view.setMinimumWidth(max((view.fontMetrics().horizontalAdvance(c.itemText(i)) for i in range(c.count())),
                             default=0) + 40)
    view.setTextElideMode(Qt.TextElideMode.ElideNone)


def _set_combo_data(c: QComboBox, value) -> None:
    i = c.findData(value)
    if i >= 0:
        c.setCurrentIndex(i)


def _browse_row(edit: QLineEdit, callback) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.addWidget(edit, 1)
    b = QPushButton("Browse…")
    b.clicked.connect(callback)
    lay.addWidget(b)
    return w


def _hint(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet("color: #8a8a8a; font-size: 11px;")
    return lab


def _scrollable(content: QWidget) -> QScrollArea:
    """Put a tab's content in a vertical scroll area: a scroll bar appears when the window is too short."""
    area = QScrollArea()
    area.setWidget(content)
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    # normally nothing is wider than the panel; if it is (large fonts), scroll instead of cutting it off
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    return area


GUIDE_URL = "https://github.com/HyperProbe/SpectraFit/blob/main/spectrafit/README.md"


def _source_key(files) -> tuple:
    """Identifies an image (its file or files), to tell a new image from a reload of the same one."""
    return tuple(sorted(str(Path(f).expanduser().resolve()) for f in files))


class _Signals(QObject):
    progress = Signal(float, str)


# ---------------------------------------------------------------------------- matplotlib panel
class PlotPanel(QWidget):
    def __init__(self, height=3.0):
        super().__init__()
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        self.fig = Figure(figsize=(4.5, height), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.ax = self.fig.add_subplot(111)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.canvas)
        self.canvas.setMinimumHeight(int(height * 45))  # small enough for a laptop screen; it grows with the window

    def clear(self, title=""):
        self.ax.clear()
        self.ax.set_title(title, fontsize=9)
        self.ax.tick_params(labelsize=8)

    def draw(self):
        self.ax.grid(alpha=0.3)
        if self.ax.get_legend_handles_labels()[0]:
            self.ax.legend(fontsize=6, loc="best", ncol=2, framealpha=0.6, handlelength=1.5, columnspacing=0.8)
        self.canvas.draw_idle()


class InspectorWidget(QWidget):
    """Shows the clicked pixel: measured attenuation, fitted model and each component."""

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        self.info = QLabel("Click a pixel in the image to see its spectrum and fit.")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        self.plot = PlotPanel(height=3.0)
        lay.addWidget(self.plot)
        self.show_components = QCheckBox("Show contribution of each chromophore")
        self.show_components.setChecked(True)
        lay.addWidget(self.show_components)
        self._last = None
        self.show_components.toggled.connect(lambda: self._last and self.show_fit(*self._last))

    def reset(self):
        """Forget the last pixel (used when new data are loaded)."""
        self._last = None
        self.info.setText("Click a pixel in the image to see its spectrum and fit.")
        self.plot.clear("")
        self.plot.canvas.draw_idle()

    def show_reflectance(self, wl, spec, title, info=None):
        self._last = None  # the contributions box must not bring an earlier pixel back
        self.info.setText(info or title)
        self.plot.clear(title)
        self.plot.ax.plot(wl, spec, "k-", lw=1.2, label="reflectance")
        self.plot.ax.set_xlabel("Wavelength (nm)", fontsize=8)
        self.plot.ax.set_ylabel("Reflectance", fontsize=8)
        self.plot.draw()

    def show_fit(self, fit: dict, title: str, absolute: bool):
        self._last = (fit, title, absolute)
        self.plot.clear(title)
        ax = self.plot.ax
        wl = fit["wavelengths"]
        ax.plot(wl, fit["measured"], "k.", ms=4, label="measured")
        if fit["fitted"] is not None:
            ax.plot(wl, fit["fitted"], "r-", lw=1.5, label=f"fit (RMS {fit.get('residual_rms', np.nan):.2g})")
            if self.show_components.isChecked():
                for name, comp in fit["components"].items():
                    ax.plot(wl, comp, "--", lw=0.9, label=name)
        ax.set_xlabel("Wavelength (nm)", fontsize=8)
        ax.set_ylabel("Attenuation A = −ln R" if absolute else "ΔA = −ln(R / R_ref)", fontsize=8)
        self.plot.draw()


# ---------------------------------------------------------------------------- add-chromophore dialog
class AddChromophoreDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add a chromophore")
        lay = QFormLayout(self)
        lay.addRow(_hint("A text or CSV file with two columns: wavelength in nm, and the absorption value. "
                         "Header lines are ignored. The chromophore is saved to your library and stays available."))
        self.file = QLineEdit()
        lay.addRow("Spectrum file", _browse_row(self.file, self._browse))
        self.name = QLineEdit()
        self.name.setPlaceholderText("short name, e.g. ICG")
        lay.addRow("Name", self.name)
        self.label = QLineEdit()
        self.label.setPlaceholderText("description (optional)")
        lay.addRow("Description", self.label)
        self.unit = QComboBox()
        for k, d in UNIT_DESCRIPTIONS.items():
            self.unit.addItem(d, k)
        lay.addRow("Values are", self.unit)
        self.baseline = _dspin(0, 1e6, 0.0, 0.001, 5)
        lay.addRow("Concentration in the reference", self.baseline)
        lay.addRow(_hint("How much of it the reference tissue contains, in mM (volume fraction for 'pure substance' "
                         "spectra). 0 for a dye that is not there yet: with the δ-P1 model its concentration can then "
                         "only rise."))
        self.source = QLineEdit()
        self.source.setPlaceholderText("reference / where the spectrum comes from (optional)")
        lay.addRow("Source", self.source)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self.result_path: Optional[Path] = None

    def _browse(self):
        f, _ = QFileDialog.getOpenFileName(self, "Spectrum file", "", "Text files (*.txt *.csv *.dat);;All files (*)")
        if f:
            self.file.setText(f)
            if not self.name.text():
                self.name.setText(Path(f).stem)
            try:  # a file already in library format fills the form
                c = read_chromophore_file(f)
                self.name.setText(c.name)
                self.label.setText(c.label)
                _set_combo_data(self.unit, c.unit)
                self.baseline.setValue(c.baseline)
                self.source.setText(c.source)
            except Exception:
                pass

    def _accept(self):
        try:
            name = self.name.text().strip()
            if not name or not name.replace("_", "").replace("-", "").isalnum():
                raise ValueError("Use a short name with letters, digits, - or _ only.")
            library = ChromophoreLibrary()
            if name.casefold() in {n.casefold() for n in library.builtin_names}:
                raise ValueError(f"'{name}' is a chromophore of the program. Choose another name, for example {name}_own.")
            if reserved_name(name):
                raise ValueError(f"'{name}' is the name of another result map. Choose another name.")
            if not Path(self.file.text().strip()).is_file():
                raise ValueError("Choose the file with the spectrum.")
            wl, val = read_spectrum_file(self.file.text().strip())
            target = user_dir() / f"{name}.csv"
            if name in library:
                target = Path(library.get(name).path)
            if target.exists() and QMessageBox.question(
                    self, "Replace chromophore", f"Your library already has '{name}'. Replace it?\n\nLater analyses will "
                    "use the new spectrum.") != QMessageBox.StandardButton.Yes:
                return
            c = Chromophore(name=name, wavelengths=wl, values=val, unit=self.unit.currentData(),
                            label=self.label.text().strip() or name, baseline=self.baseline.value(),
                            source=self.source.text().strip())
            self.result_path = write_chromophore_file(c, target)
            self.accept()
        except Exception as e:
            QMessageBox.warning(self, "Cannot add chromophore", str(e))


# ---------------------------------------------------------------------------- main widget
class SpectraFitWidget(QWidget):
    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        self.data = None
        self.results = None
        self._worker = None
        self._stop = False
        self._signals = _Signals()
        self._signals.progress.connect(self._on_progress)
        self.library = ChromophoreLibrary()
        self._file_info = None
        self._image_key = None  # which image the crop, reference and regions belong to
        self._ref_confirmed = False  # reference pixel chosen for the current image
        self._previous_reference = False  # an earlier image had a reference pixel, which can be used again
        self._inspected = None  # the path whose variables are listed in tab 1
        self._height_shared = False
        self._calculated = {}  # HbO2 and HHb baselines calculated from the reference
        self._auto_refs = False  # white/dark references were filled in automatically for the current file
        self._config = Config()
        self._updating_scale = False
        self._closed = False  # the window is gone, but a task beside it may still report back
        self.destroyed.connect(lambda: setattr(self, "_closed", True))

        outer = QVBoxLayout(self)
        top = QHBoxLayout()
        b_load = QPushButton("Load settings…")
        b_load.clicked.connect(self._load_settings_dialog)
        b_save = QPushButton("Save settings…")
        b_save.clicked.connect(self._save_settings_dialog)
        b_guide = QPushButton("User guide")
        b_guide.setToolTip("Open the user guide in your web browser.")
        b_guide.clicked.connect(self._open_guide)
        top.addWidget(b_load)
        top.addWidget(b_save)
        top.addWidget(b_guide)
        outer.addLayout(top)

        self.tabs = QTabWidget()
        # the chromophore checks depend on the fit range and model, so Model comes before Chromophores
        data_tab, ref_tab = self._build_data_tab(), self._build_reference_tab()
        chrom_tab = self._build_chromophore_tab()
        model_tab, run_tab = self._build_model_tab(), self._build_run_tab()
        self.tabs.addTab(_scrollable(data_tab), "1 Data")
        self.tabs.addTab(_scrollable(ref_tab), "2 Reference")
        self.tabs.addTab(_scrollable(model_tab), "3 Model")
        self.tabs.addTab(_scrollable(chrom_tab), "4 Chromophores")
        self.tabs.addTab(_scrollable(run_tab), "5 Run")
        # tabs scroll, so they would otherwise shrink to nothing next to the Fit inspector; low enough for a laptop
        self.tabs.setMinimumHeight(200)
        self.tabs.currentChanged.connect(lambda i: i == 3 and self._refresh_baseline())
        outer.addWidget(self.tabs, 1)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.status = QLabel("Start by choosing a data file in tab 1.")
        self.status.setWordWrap(True)
        outer.addWidget(self.progress)
        outer.addWidget(self.status)

        self.inspector = InspectorWidget()
        try:
            self.viewer.window.add_dock_widget(self.inspector, name="Fit inspector", area="right")
        except Exception:  # e.g. when napari opens us as a plugin before the window exists
            pass
        self.viewer.mouse_drag_callbacks.append(self._on_click)
        self.viewer.mouse_move_callbacks.append(self._on_mouse_move)
        # the name of the map on screen is written on the image and always follows what is visible
        for ev in (self.viewer.layers.events.inserted, self.viewer.layers.events.removed,
                   self.viewer.layers.events.moved):
            ev.connect(self._update_map_label)
        self.viewer.layers.selection.events.active.connect(self._on_layer_selected)
        self.viewer.grid.events.enabled.connect(self._grid_changed)
        self._band_step = None  # last position of the band slider, to notice when the user moves it
        self.viewer.dims.events.current_step.connect(self._on_dims_step)
        self.setMinimumWidth(460)
        self._update_visibility()
        self._refresh_chromophore_table(Config().chromophores.names)
        for combo in self.findChildren(QComboBox):
            _compact_combo(combo)
        if self.library.problems:
            self.status.setText(f"Start by choosing a data file in tab 1. {len(self.library.problems)} file(s) in your "
                                "chromophore folder could not be read: see tab 4.")

    def showEvent(self, event):
        super().showEvent(event)
        if not self._height_shared:  # once; afterwards the two panels keep their proportions, or what the user chose
            self._height_shared = True
            try:
                self.viewer.window._qt_window.installEventFilter(self)  # see eventFilter
            except (AttributeError, RuntimeError):  # another napari version
                pass
            QTimer.singleShot(0, self._share_height)

    def _share_height(self):
        """Give the Fit inspector about a third of the height on the right and the settings the rest."""
        def dock_of(widget):
            while widget is not None and not isinstance(widget, QDockWidget):
                widget = widget.parentWidget()
            return widget

        try:
            docks = [dock_of(self.inspector), dock_of(self)]
            window = self.viewer.window._qt_window
            if None in docks or any(d.isFloating() or window.dockWidgetArea(d) != window.dockWidgetArea(docks[0]) for d in docks):
                return
            total = sum(d.height() for d in docks)
            window.resizeDocks(docks, [int(0.36 * total), total - int(0.36 * total)], Qt.Orientation.Vertical)
        except (AttributeError, RuntimeError):  # another napari version, or the window is already closing
            pass

    # ======================================================================== tab 1: data
    def _build_data_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        form = QFormLayout()
        self.file_edit = QLineEdit()
        self.file_edit.setPlaceholderText(".mat or ENVI file, or a folder (time series / HELICOID sample)")
        self.file_edit.editingFinished.connect(self._path_edited)
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.file_edit, 1)
        b1 = QPushButton("File…")
        b1.clicked.connect(self._browse_data_file)
        b2 = QPushButton("Folder…")
        b2.clicked.connect(self._browse_data_folder)
        rl.addWidget(b1)
        rl.addWidget(b2)
        form.addRow("Data", row)
        self.var_combo = QComboBox()
        self.var_combo.setEditable(True)
        form.addRow("Cube variable", self.var_combo)
        self.axes_combo = _combo(AXES_CHOICES)
        self.axes_combo.setEditable(True)
        self.axes_combo.setToolTip("MATLAB order of the array: H rows, W columns, B bands, T time. Usually detected automatically.")
        form.addRow("Axis order", self.axes_combo)
        self.wl_mode = _combo(["Read from file (automatic)", "First wavelength and step"], ["auto", "startstep"])
        self.wl_mode.currentIndexChanged.connect(self._update_visibility)
        form.addRow("Wavelengths", self.wl_mode)
        self.wl_start = _dspin(100, 3000, 385, 1, 2, " nm")
        self.wl_step = _dspin(0.01, 100, 5, 0.5, 3, " nm")
        self.wl_row = QWidget()
        wr = QHBoxLayout(self.wl_row)
        wr.setContentsMargins(0, 0, 0, 0)
        wr.addWidget(QLabel("start"))
        wr.addWidget(self.wl_start)
        wr.addWidget(QLabel("step"))
        wr.addWidget(self.wl_step)
        form.addRow("", self.wl_row)
        self.kind_combo = _combo(["Reflectance (already calibrated)", "Raw counts (white/dark calibration)"],
                                 ["refl", "raw"])
        self.kind_combo.currentIndexChanged.connect(self._update_visibility)
        form.addRow("Values are", self.kind_combo)
        self.white_edit = QLineEdit()
        self.white_edit.setPlaceholderText("variable name in the file, or a .mat file")
        self.dark_edit = QLineEdit()
        self.dark_edit.setPlaceholderText("variable name in the file, or a .mat file")
        self.white_row = _browse_row(self.white_edit, lambda: self._browse_into(self.white_edit, "*.mat *.hdr"))
        self.dark_row = _browse_row(self.dark_edit, lambda: self._browse_into(self.dark_edit, "*.mat *.hdr"))
        form.addRow("White reference", self.white_row)
        form.addRow("Dark reference", self.dark_row)
        # data.normalisation_offset has no control: it is 0 unless an older settings file sets it, and then
        # it is kept (so such a file still reproduces its results) with a warning in the run notes
        self._norm_offset = None
        self.binning = _ispin(1, 32, 4)
        self.binning.setToolTip("Averages n×n pixels. 4 turns 2048×2048 into 512×512: 16× faster and less noisy.")
        form.addRow("Binning (n×n)", self.binning)
        self.frames_edit = QLineEdit()
        self.frames_edit.setPlaceholderText("all frames  (or e.g. 0-49, or 0-49:2 for every second one)")
        self.frames_edit.setToolTip("First and last frame, both included, counted from 0. ':2' takes every second frame.")
        form.addRow("Time frames", self.frames_edit)
        lay.addLayout(form)

        crop_box = QGroupBox("Crop")
        cl = QHBoxLayout(crop_box)
        self.crop_label = QLabel("whole image")
        b_crop = QPushButton("Crop to drawn rectangle")
        b_crop.setToolTip("Draw a rectangle in the 'Crop' layer, then press this. The data is reloaded.")
        b_crop.clicked.connect(self._apply_crop)
        b_draw = QPushButton("Draw…")
        b_draw.clicked.connect(lambda: self._start_shape_layer("Crop", "add_rectangle", "yellow"))
        self.undo_crop_button = QPushButton("Undo crop")
        self.undo_crop_button.setToolTip("Go back to the whole image (the data is reloaded).")
        self.undo_crop_button.setEnabled(False)
        self.undo_crop_button.clicked.connect(self._reset_crop)
        cl.addWidget(self.crop_label, 1)
        cl.addWidget(b_draw)
        cl.addWidget(b_crop)
        cl.addWidget(self.undo_crop_button)
        lay.addWidget(crop_box)
        self._crop = None

        self.load_button = QPushButton("Load data")
        self.load_button.setStyleSheet("font-weight: bold; padding: 6px;")
        self.load_button.clicked.connect(self._load_data)
        lay.addWidget(self.load_button)
        self.data_info = QPlainTextEdit()
        self.data_info.setReadOnly(True)
        self.data_info.setMaximumHeight(110)
        lay.addWidget(self.data_info)
        lay.addStretch(1)
        return w

    def _browse_data_file(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "Hyperspectral data", "",
            "Hyperspectral data (*.mat *.hdr);;MATLAB files (*.mat);;ENVI headers (*.hdr);;All files (*)")
        if f:
            self.file_edit.setText(f)
            self._inspect_path(f)

    def _browse_data_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Folder: one .mat file per time frame, or one ENVI cube (HELICOID)")
        if d:
            self.file_edit.setText(d)
            self._inspect_path(d)

    def _data_path(self) -> str:
        """The path in tab 1, without the quotation marks that 'Copy as path' on Windows adds."""
        return self.file_edit.text().strip().strip('"').strip()

    def _path_edited(self):
        """A path that was typed or pasted: look into the file, as after choosing it with 'File…'."""
        path = self._data_path()
        if path and path != self._inspected:
            self._inspect_path(path)

    def _inspect_path(self, path: str):
        self._inspected = path
        try:
            files = resolve_files(path)
        except (FileNotFoundError, ValueError) as e:
            self.data_info.setPlainText(str(e))
            return
        self._inspect(files[0], n_files=len(files))

    def _browse_into(self, edit: QLineEdit, pattern: str):
        f, _ = QFileDialog.getOpenFileName(self, "Select file", "", f"Files ({pattern});;All files (*)")
        if f:
            edit.setText(f)

    def _inspect(self, path: str, n_files: int = 1):
        try:
            info = inspect_file(path)
        except Exception as e:
            self.data_info.setPlainText(f"Could not read the file: {e}")
            return
        self._file_info = info
        self.var_combo.clear()
        for k, s in info["variables"].items():
            self.var_combo.addItem(f"{k}", k)
            self.var_combo.setItemData(self.var_combo.count() - 1, f"shape {list(s)}", Qt.ItemDataRole.ToolTipRole)
        _set_combo_data(self.var_combo, info["cube"])
        _compact_combo(self.var_combo)
        if info.get("format") == "ENVI":
            lines = [f"ENVI file: {info['shape'][0]} rows × {info['shape'][1]} columns × {info['shape'][2]} bands."]
            self.var_combo.setEnabled(False)
            self.axes_combo.setEnabled(False)
            if info.get("white"):
                _set_combo_data(self.kind_combo, "raw")
                self.white_edit.setText(info["white"])
                self.dark_edit.setText(info.get("dark") or "")
                self._auto_refs = True
                lines.append("White/dark references found next to it: values set to raw counts, references filled in.")
            else:
                self._forget_auto_refs(lines)
        else:
            self.var_combo.setEnabled(True)
            self.axes_combo.setEnabled(True)
            lines = ["Variables: " + ", ".join(f"{k} {list(s)}" for k, s in info["variables"].items()),
                     f"Cube: '{info['cube']}' {list(info['shape'])}, detected axis order {info['axes']}"]
            self._forget_auto_refs(lines)
        if info["wavelength_variable"]:
            lines.append(f"Wavelengths found in variable '{info['wavelength_variable']}'.")
        elif info["n_bands"] == 127:
            lines.append("No wavelength variable: 385–1015 nm in 5 nm steps will be assumed (change below if wrong).")
        else:
            lines.append("No wavelength variable found: set the first wavelength and step.")
            _set_combo_data(self.wl_mode, "startstep")
        if n_files > 1:
            lines.append(f"{n_files} files in the folder: one time frame each.")
        self.data_info.setPlainText("\n".join(lines))
        self.status.setText("Check the settings, then press 'Load data'.")

    def _forget_auto_refs(self, lines):
        """White/dark references filled in for the previous file do not belong to this one."""
        if self._auto_refs:
            self.white_edit.clear()
            self.dark_edit.clear()
            _set_combo_data(self.kind_combo, "refl")
            self._auto_refs = False
            lines.append("The white/dark references of the previous file were cleared.")

    # ------------------------------------------------------------------ load
    def _load_data(self):
        try:
            self._path_edited()
            data = self._gather_data()  # tab 1 only: a mistake in another tab does not stop loading
            new_image = _source_key(resolve_files(data.file)) != self._image_key
        except Exception as e:
            return self._error("Data settings", e)
        if new_image:
            data.crop = None  # a crop drawn on another image does not apply
        self._run_in_thread(self._do_load, data, on_done=self._loaded, label="Loading")

    def _do_load(self, data_settings):
        from ..io import load_data

        return load_data(data_settings, progress=self._emit)

    def _clear_results(self):
        """Forget the last fit: maps, map list, inspector, run notes, progress."""
        self.results = None
        self._remove_layers(prefix="SpectraFit map: ", names=[INSPECTED])
        self.map_list.blockSignals(True)
        self.map_list.clear()
        self.map_list.blockSignals(False)
        self.viewer.text_overlay.visible = False
        self.notes.clear()
        self.progress.setValue(0)
        self.inspector.reset()

    def _forget_image_geometry(self):
        """Forget what was drawn or chosen on the previous image: crop, reference pixel/region, fit region."""
        self._crop = None
        self.crop_label.setText("whole image")
        self.undo_crop_button.setEnabled(False)
        self._roi_original = None
        self._mask_polys_original = []
        self._previous_reference = self._previous_reference or self._ref_confirmed
        self._ref_confirmed = False
        self._remove_layers(names=["Crop", "Reference region", "Fit region", "Reference pixel"])

    def _loaded(self, data):
        key = _source_key(data.files)
        new_image = key != self._image_key
        if not new_image and self.data is not None:
            self._roi_original = self._reference_region()
            self._mask_polys_original = self._fit_regions()
            self._remove_layers(names=["Reference region", "Fit region"])
        self.data = data
        self._clear_results()
        if new_image:
            self._forget_image_geometry()
            self._image_key = key
        self._remove_layers(prefix="SpectraFit: ", names=[INSPECTED])
        T = data.n_frames
        self._calculated = {}
        if T > 1 and self.ref_f0.value() not in data.frame_numbers:  # frames are numbered as in the recording
            self.ref_f0.setValue(data.frame_numbers[0])
            self.ref_f1.setValue(data.frame_numbers[0])
        rgb = np.stack([data.rgb(frame=t) for t in range(T)]) if T > 1 else data.rgb()
        self._add_or_replace_image("SpectraFit: colour preview", rgb, rgb=True)
        # bands first: napari aligns trailing axes, so maps (T, H, W) share the time axis with the cube (B, T, H, W)
        cube = np.moveaxis(data.cube, -1, 0) if T > 1 else np.moveaxis(data.cube[0], -1, 0)
        lay = self._add_or_replace_image(REFLECTANCE, cube, colormap="gray", visible=False)
        lay.metadata["wavelengths"] = data.wavelengths
        self._band_step = None
        self._on_dims_step()  # label the band (and time) slider
        self._sync_geometry_layers()
        H, W = data.shape
        numbers = data.frame_numbers
        frames = f"{T} frames ({numbers[0]}–{numbers[-1]})" if T > 1 else "1 frame"
        lines = [f"Loaded {len(data.files)} file(s); working image {H}×{W} pixels, {frames}, "
                 f"{data.wavelengths.size} bands {data.wavelengths[0]:g}–{data.wavelengths[-1]:g} nm."] + data.notes
        if new_image:
            lines.append("New image: results, crop, reference and regions of the previous image were cleared; "
                         "the other settings were kept.")
        self.data_info.setPlainText("\n".join(lines))
        self.status.setText("Data loaded. Next: choose the reference in tab 2.")
        self.viewer.reset_view()
        self._update_chromophore_plot()
        self._update_visibility()

    # ------------------------------------------------------------------ crop
    def _apply_crop(self):
        if self.data is None:
            return self._info("Load the data first.")
        poly = self._first_shape("Crop")
        if poly is None:
            return self._info("Draw a rectangle in the 'Crop' layer first (button 'Draw…').")
        # napari draws pixel i from i − 0.5 to i + 0.5, so the edge at i − 0.5 is where original pixel i·binning starts
        b, crop = self.data.binning, []
        for v, size, start in ((poly[:, -2], self.data.shape[0], self.data.crop[0]),
                               (poly[:, -1], self.data.shape[1], self.data.crop[2])):
            lo, hi = (float(np.clip(e + 0.5, 0, size)) * b + start for e in (v.min(), v.max()))
            crop += [int(np.floor(lo + 1e-6)), int(np.ceil(hi - 1e-6))]
        if crop[1] - crop[0] < b or crop[3] - crop[2] < b:
            return self._info("The rectangle is outside the image or too small. Draw it again.")
        self._crop = crop
        self.crop_label.setText(f"rows {self._crop[0]}–{self._crop[1]}, cols {self._crop[2]}–{self._crop[3]}")
        self.undo_crop_button.setEnabled(True)
        self._remove_layers(names=["Crop"])
        self._load_data()

    def _reset_crop(self):
        self._crop = None
        self.crop_label.setText("whole image")
        self.undo_crop_button.setEnabled(False)
        if self.data is not None:
            self._load_data()

    # ======================================================================== tab 2: reference
    def _build_reference_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        form = QFormLayout()
        self.ref_type = _combo([REFERENCE_LABELS[t] for t in REFERENCE_TYPES], list(REFERENCE_TYPES))
        _set_combo_data(self.ref_type, "pixel")
        self.ref_type.currentIndexChanged.connect(self._update_visibility)
        form.addRow("Reference", self.ref_type)
        lay.addLayout(form)
        lay.addWidget(_hint("With a reference, changes ΔA = −ln(R/R_ref) are fitted (differential Beer–Lambert law). "
                            "Without, the absolute attenuation −ln R is fitted with concentrations ≥ 0; only the δ-P1 "
                            "reflectance model can do this, so it is selected in tab 3."))

        self.ref_pixel_box = QGroupBox("Reference pixel")
        pl = QFormLayout(self.ref_pixel_box)
        b_pick = QPushButton("Pick on image")
        b_pick.setToolTip("Click once on the image to place the reference pixel.")
        b_pick.clicked.connect(self._start_pick_pixel)
        pl.addRow(b_pick)
        pl.addRow(_hint("Drag the cross to move it, or press 'Pick on image' and click the new position."))
        self.ref_row = _ispin(0, 100000, 0)
        self.ref_col = _ispin(0, 100000, 0)
        pl.addRow("Row", self.ref_row)
        pl.addRow("Column", self.ref_col)
        pl.addRow(_hint("Row and column in the original image (before cropping and binning)."))
        for box in (self.ref_row, self.ref_col):
            box.valueChanged.connect(self._reference_boxes_changed)
            box.editingFinished.connect(self._reference_boxes_changed)  # also confirms an unchanged value
        lay.addWidget(self.ref_pixel_box)

        self.ref_roi_box = QGroupBox("Reference region")
        rl2 = QVBoxLayout(self.ref_roi_box)
        b_roi = QPushButton("Draw region (polygon)")
        b_roi.clicked.connect(lambda: self._start_shape_layer("Reference region", "add_polygon", "orange"))
        rl2.addWidget(b_roi)
        rl2.addWidget(_hint("Click the corners, double-click to close. The mean spectrum inside is the reference."))
        lay.addWidget(self.ref_roi_box)

        self.ref_file_box = QGroupBox("Reference spectrum file")
        fl = QFormLayout(self.ref_file_box)
        self.ref_file = QLineEdit()
        fl.addRow(_browse_row(self.ref_file, lambda: self._browse_into(self.ref_file, "*.csv *.txt *.npy *.mat")))
        fl.addRow(_hint("CSV/TXT: wavelength in nm and reflectance. NPY/MAT: a spectrum or wavelength/value pairs. "
                        "Bare HyperProbe spectra: 127 bands (385–1015 nm) or 79 bands (510–900 nm)."))
        lay.addWidget(self.ref_file_box)

        self.ref_frame_box = QGroupBox("Reference frame(s)")
        ff = QFormLayout(self.ref_frame_box)
        self.ref_f0 = _ispin(0, 100000, 0)
        self.ref_f1 = _ispin(0, 100000, 0)
        ff.addRow("From frame", self.ref_f0)
        ff.addRow("To frame (inclusive)", self.ref_f1)
        self.ref_frame_hint = _hint("Each pixel is compared with itself in these frames (their mean). "
                                    "For a pixel or region reference in a time series, the 'From frame' is used.")
        ff.addRow(self.ref_frame_hint)
        lay.addWidget(self.ref_frame_box)

        b_show = QPushButton("Plot reference spectrum")
        b_show.clicked.connect(self._plot_reference)
        lay.addWidget(b_show)
        lay.addStretch(1)
        return w

    def _reference_boxes_changed(self, *_):
        self._ref_confirmed = True
        self._sync_geometry_layers()
        self.status.setText(f"Reference pixel: row {self.ref_row.value()}, column {self.ref_col.value()} (original image).")

    def _start_pick_pixel(self):
        if self.data is None:
            return self._info("Load the data first.")
        layer = self._get_points_layer()
        layer.data = np.empty((0, 2))
        layer.mode = "add"
        self._raise_overlays()
        self.viewer.layers.selection.active = layer
        self.status.setText("Click on the image to set the reference pixel.")

    def _get_points_layer(self):
        name = "Reference pixel"
        if name in self.viewer.layers:
            return self.viewer.layers[name]
        layer = self.viewer.add_points(np.empty((0, 2)), name=name, size=max(1.0, max(self.data.shape) / 40),
                                       face_color="transparent", border_color="cyan", border_width=0.25,
                                       symbol="cross", ndim=2)
        layer.events.data.connect(self._points_changed)
        return layer

    def _points_changed(self, event=None):
        # napari announces a change before making it (adding/changing/removing); act only once it is done
        action = str(getattr(event, "action", "") or "").lower()
        if action in ("adding", "changing", "removing"):
            return
        layer = self.viewer.layers["Reference pixel"]
        if len(layer.data) == 0 or self.data is None:
            return
        if len(layer.data) > 1:
            layer.data = layer.data[-1:]
            return
        H, W = self.data.shape
        r, c = layer.data[-1][-2:]
        # napari draws pixel i centred on coordinate i, so the pixel under a point is the rounded coordinate
        ri = int(np.clip(np.floor(r + 0.5), 0, H - 1))
        ci = int(np.clip(np.floor(c + 0.5), 0, W - 1))
        if (ri, ci) != (r, c):  # snap the marker onto the pixel centre
            with layer.events.data.blocker():
                layer.data = np.array([[ri, ci]], dtype=float)
            layer.refresh()
        orow, ocol = self.data.to_original(ri, ci)
        for s, v in ((self.ref_row, orow), (self.ref_col, ocol)):
            s.blockSignals(True)
            s.setValue(int(v))
            s.blockSignals(False)
        self._ref_confirmed = True
        if layer.mode == "add":  # one click places the marker; go back to normal clicking
            layer.mode = "pan_zoom"
        _set_combo_data(self.ref_type, "pixel")
        self.status.setText(f"Reference pixel set to row {int(orow)}, column {int(ocol)} (original image).")
        self._plot_reference()

    def _plot_reference(self):
        if self.data is None:
            return self._info("Load the data first.")
        try:
            from ..preprocess import build_reference, select_wavelengths

            cfg = self.gather_config()
            chroms = [self.library.get(n) for n in self._selected_chromophores()[0]]
            try:
                bands, _ = select_wavelengths(self.data.wavelengths, cfg.spectral, common_range(chroms))
            except ValueError:  # tabs 3 and 4 are not set for this image yet: the spectrum can be shown all the same
                bands = None
            ref = build_reference(self.data, cfg.reference, bands)  # accepts the same pixels as the fit
        except Exception as e:
            return self._error("Reference", e)
        if ref.spectrum is None:
            return self._info(ref.description)
        self.inspector.show_reflectance(self.data.wavelengths, ref.spectrum, "Reference spectrum", ref.description)

    # ======================================================================== tab 4: chromophores
    def _build_chromophore_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(_hint("Tick the absorbers to fit. The baseline is the concentration in the reference tissue: the δ-P1 "
                            "model, the pathlength models and StO₂ start from it. HbO2 and HHb are calculated from the "
                            "reference you chose; the others are typical values. The checks below use the fit range and "
                            "model of tab 3."))
        self.chrom_table = QTableWidget(0, 5)
        self.chrom_table.setHorizontalHeaderLabels(["Fit", "Chromophore", "Baseline", "Unit", "± resolvable"])
        self.chrom_table.horizontalHeaderItem(4).setToolTip(
            "Smallest change the fit can resolve (1 standard deviation) for noise of 0.001 in ΔA, "
            "with the current wavelength range, model and pathlength. Orange/red: large compared with the baseline.")
        header = self.chrom_table.horizontalHeader()
        for col, mode in ((0, QHeaderView.ResizeMode.ResizeToContents), (1, QHeaderView.ResizeMode.ResizeToContents),
                          (2, QHeaderView.ResizeMode.Interactive), (3, QHeaderView.ResizeMode.ResizeToContents),
                          (4, QHeaderView.ResizeMode.Stretch)):
            header.setSectionResizeMode(col, mode)
        self.chrom_table.setColumnWidth(2, 80)
        self.chrom_table.verticalHeader().setVisible(False)
        self.chrom_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.chrom_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.chrom_table.itemChanged.connect(self._chromophore_edited)
        self.chrom_table.verticalHeader().setDefaultSectionSize(24)
        lay.addWidget(self.chrom_table)
        self.baseline_label = QLabel("")
        self.baseline_label.setWordWrap(True)
        lay.addWidget(self.baseline_label)
        self.library_label = QLabel("")
        self.library_label.setWordWrap(True)
        self.library_label.setStyleSheet("color: #e65100;")
        lay.addWidget(self.library_label)
        row = QHBoxLayout()
        b_add = QPushButton("Add chromophore from file…")
        b_add.clicked.connect(self._add_chromophore)
        b_folder = QPushButton("Open my chromophore folder")
        b_folder.clicked.connect(self._open_user_folder)
        row.addWidget(b_add)
        row.addWidget(b_folder)
        lay.addLayout(row)
        self.coll_label = QLabel("")
        self.coll_label.setWordWrap(True)
        lay.addWidget(self.coll_label)
        self.chrom_plot = PlotPanel(height=2.3)
        lay.addWidget(self.chrom_plot)
        lay.addStretch(1)
        return w

    def _fit_table_height(self):
        """Make the chromophore table exactly as tall as its rows (no empty block, no inner scrolling)."""
        t = self.chrom_table
        rows = sum(t.rowHeight(r) for r in range(t.rowCount()))
        height = t.horizontalHeader().sizeHint().height() + rows + 2 * t.frameWidth() + 2
        t.setFixedHeight(height)

    def _refresh_chromophore_table(self, selected: List[str], baselines: Optional[dict] = None):
        self.library = ChromophoreLibrary(extra_files=getattr(self, "_extra_files", []))
        baselines = baselines or {}
        t = self.chrom_table
        t.blockSignals(True)
        t.setRowCount(0)
        for name in self.library.names():
            c = self.library.get(name)
            r = t.rowCount()
            t.insertRow(r)
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            chk.setCheckState(Qt.CheckState.Checked if name in selected else Qt.CheckState.Unchecked)
            t.setItem(r, 0, chk)
            it = QTableWidgetItem(name)
            it.setData(Qt.ItemDataRole.UserRole, name)
            it.setToolTip(f"{c.label}\n{c.range[0]:g}–{c.range[1]:g} nm; {UNIT_DESCRIPTIONS[c.unit]}\n{c.source}")
            it.setFlags(Qt.ItemFlag.ItemIsEnabled)
            t.setItem(r, 1, it)
            t.setItem(r, 2, QTableWidgetItem(f"{baselines.get(name, c.baseline):g}"))
            u = QTableWidgetItem(c.concentration_unit)
            u.setFlags(Qt.ItemFlag.ItemIsEnabled)
            t.setItem(r, 3, u)
            d = QTableWidgetItem("")
            d.setFlags(Qt.ItemFlag.ItemIsEnabled)
            t.setItem(r, 4, d)
        t.resizeColumnsToContents()
        t.setColumnWidth(2, max(80, t.columnWidth(2)))
        t.blockSignals(False)
        self._fit_table_height()
        problems = self.library.problems
        self.library_label.setText("Not read: " + "\n".join(problems) if problems else "")
        self.library_label.setVisible(bool(problems))
        self._refresh_baseline()

    # ------------------------------------------------------------------ baselines
    def _by_hand(self) -> bool:
        return hasattr(self, "manual_baseline") and self.manual_baseline.isChecked()

    def _typed_baseline(self, row: int) -> Optional[float]:
        """The number in a baseline cell (0.08 or 0,08), or None when it is not a concentration."""
        try:
            v = float(self.chrom_table.item(row, 2).text().strip().replace(",", "."))
        except ValueError:
            return None
        return v if np.isfinite(v) and v >= 0 else None

    def _selected_chromophores(self):
        """Ticked chromophores, and the baselines that differ from the library's (typed ones, or from a settings file)."""
        names, baselines = [], {}
        for r in range(self.chrom_table.rowCount()):
            name = self.chrom_table.item(r, 1).data(Qt.ItemDataRole.UserRole)
            if self._by_hand():
                b = self._typed_baseline(r)
                if b is not None and b != self.library.get(name).baseline:
                    baselines[name] = b
            if self.chrom_table.item(r, 0).checkState() == Qt.CheckState.Checked:
                names.append(name)
        if not self._by_hand():
            baselines = {n: v for n, v in self._config.chromophores.baselines.items() if n not in ("HbO2", "HHb")}
        return names, baselines

    def _baselines_of(self, names) -> np.ndarray:
        """Baselines in use: typed, calculated from the reference, from the settings file, or typical values."""
        _, given = self._selected_chromophores()
        calculated = {} if self._by_hand() else self._calculated
        return np.array([calculated.get(n, given.get(n, self.library.get(n).baseline)) for n in names], float)

    def _chromophore_edited(self, item):
        if item.column() == 0 and not self._by_hand():
            return self._refresh_baseline()
        if item.column() == 2:
            self._mark_baselines()
        self._update_chromophore_plot()

    def _mark_baselines(self):
        """Cells can be edited only when baselines are set by hand; a cell that is not a number turns red."""
        from qtpy.QtGui import QBrush, QColor

        t, by_hand = self.chrom_table, self._by_hand()
        t.blockSignals(True)
        for r in range(t.rowCount()):
            cell = t.item(r, 2)
            bad = by_hand and self._typed_baseline(r) is None
            cell.setFlags(Qt.ItemFlag.ItemIsEnabled | (Qt.ItemFlag.ItemIsEditable if by_hand else Qt.ItemFlag.NoItemFlags))
            cell.setForeground(QColor("#ffffff") if bad else QBrush())
            cell.setBackground(QColor("#c62828") if bad else QBrush())
            cell.setToolTip("Not a concentration. Enter a number of 0 or more, such as 0.05." if bad else "" if by_hand else
                            "To change it, tick 'set baselines by hand' under Advanced in tab 3.")
        t.blockSignals(False)

    def _refresh_baseline(self, results=None):
        """Calculate the haemoglobin baselines from the reference (or take those of the last fit) and show them."""
        if not hasattr(self, "manual_baseline"):
            return
        self._calculated, note = {}, ("Baselines are set by hand. To calculate HbO2 and HHb from the reference, untick "
                                  "'set baselines by hand' under Advanced in tab 3.")
        if not self._by_hand():
            ref = self.ref_type.currentData()
            note = "Typical values. HbO2 and HHb will be calculated once data are loaded and a reference is chosen."
            if ref == "none":
                note = "Typical values: without a reference they are only the starting point of the fit."
            elif results is not None and results.baseline_calculated:
                self._calculated = {n: results.baselines[n] for n in ("HbO2", "HHb")}
            elif self.data is not None and (ref != "pixel" or self._ref_confirmed):
                try:
                    self._calculated = reference_baseline(self.data, self.gather_config())
                    if not self._calculated:
                        note = "Typical values (HbO2 and HHb are calculated when both are ticked)."
                except Exception as e:
                    note = f"HbO2 and HHb could not be calculated from the reference: {e} Typical values are used."
            if self._calculated:
                bo, bh = self._calculated["HbO2"], self._calculated["HHb"]
                note = (f"Calculated from the reference: HbO2 {1000 * bo:.3g} µM, HHb {1000 * bh:.3g} µM "
                        f"(StO₂ {100 * bo / (bo + bh):.3g} %). The others are typical values.")
            t = self.chrom_table
            t.blockSignals(True)
            for r in range(t.rowCount()):
                name = t.item(r, 1).data(Qt.ItemDataRole.UserRole)
                value = self._baselines_of([name])[0]
                t.item(r, 2).setText(f"{value:.4g}" if name in self._calculated else f"{value:g}")
            t.blockSignals(False)
        self.baseline_label.setText(note)
        self._mark_baselines()
        self._update_chromophore_plot()

    def _without_left_out(self, wl: np.ndarray) -> np.ndarray:
        """The wavelengths that remain after 'Leave out' (tab 3)."""
        try:
            intervals = _parse_intervals(self.exclude_edit.text())
        except ValueError:
            return wl
        keep = np.ones(wl.size, bool)
        for a, b in intervals:
            keep &= ~((wl >= min(a, b)) & (wl <= max(a, b)))
        return wl[keep]

    def _update_chromophore_plot(self):
        if not hasattr(self, "chrom_plot") or not hasattr(self, "range_lo"):
            return
        names, _ = self._selected_chromophores()
        self.chrom_plot.clear("Absorption per unit concentration")
        if not names:
            self.coll_label.setText("Select at least one chromophore.")
            self.chrom_plot.draw()
            return
        chroms = [self.library.get(n) for n in names]
        lo, hi = common_range(chroms)
        lo, hi = max(lo, self.range_lo.value()), min(hi, self.range_hi.value())
        if hi <= lo:
            self.coll_label.setText("The fit range lies outside the tabulated range of the selected spectra.")
            self.chrom_plot.draw()
            return
        wl = self.data.wavelengths if self.data is not None else np.arange(lo, hi + 1, 1.0)
        wl = self._without_left_out(wl[(wl >= lo) & (wl <= hi)])
        if wl.size < 3:
            self.coll_label.setText("Fewer than three wavelengths remain in the fit range.")
            self.chrom_plot.draw()
            return
        M = absorption_matrix(chroms, wl)
        for k, n in enumerate(names):
            self.chrom_plot.ax.semilogy(wl, np.clip(M[:, k], 1e-6, None), lw=1.2, label=n)
        self.chrom_plot.ax.set_xlabel("Wavelength (nm)", fontsize=8)
        self.chrom_plot.ax.set_ylabel("cm⁻¹ per mM (or per fraction)", fontsize=8)
        self.chrom_plot.draw()
        self._update_detection_limits(names, chroms, wl, M)
        rep = collinearity_report(M, names)
        a, b, s = rep["most_similar"]
        colour = {"ok": "#2e7d32", "warning": "#e65100", "bad": "#c62828"}[rep["level"]]
        msg = {"ok": "Spectra are distinguishable in this range.",
               "warning": "Some spectra are similar in this range; check their standard-error maps.",
               "bad": "Spectra are nearly indistinguishable in this range; results for them will be unreliable."}
        pair = f" Most similar: {a} and {b} ({s:.3f})." if a else ""
        self.coll_label.setText(f"<span style='color:{colour}'>●</span> {msg[rep['level']]} "
                                f"Condition number {rep['condition_number']:.3g}.{pair}")

    def _update_detection_limits(self, names, chroms, wl, M):
        """Fill the '± resolvable' column for the current model (scattering terms included)."""
        from qtpy.QtGui import QColor

        cols = [M]
        mode = self.mode_combo.currentData() if hasattr(self, "mode_combo") else "no_scattering"
        lam0 = self.lambda0.value() if hasattr(self, "lambda0") else 500.0
        held = set()
        pl_missing = False
        if mode != DELTA_P1_MODEL and hasattr(self, "jacques_tissue"):  # the pathlength widgets exist
            # Beer–Lambert models: the fit's absorption columns are PL·M, so the resolvable change scales with 1/PL
            PL = self._fit_pathlength(names, chroms, wl, M)
            if PL is None:
                pl_missing = True
            else:
                cols = [PL[:, None] * M]
        if mode == DELTA_P1_MODEL and hasattr(self, "t_a"):
            held = set(match_names(_parse_names(self.dp1_held.text()), names)[0])
            cols = self._dp1_sensitivities(names, chroms, wl, M, lam0, held)
            if cols is None:  # baseline tissue does not absorb everywhere: plain spectra instead
                cols = [M[:, [k for k, n in enumerate(names) if n not in held]]]
        b = self.fixed_b.value() if mode == "fixed_b" else (self.b0.value() if hasattr(self, "b0") else 1.0)
        if mode == LINEAR_SLOPE_MODEL and hasattr(self, "t_a"):
            held = set(match_names(_parse_names(self.dp1_held.text()), names)[0])
            mu_a = M @ self._baselines_of(names)
            X = cols[0]  # PL·M (M alone while the pathlength cannot be computed)
            slope = (np.ones_like(wl) if pl_missing else PL) * mu_a * np.log(wl / lam0)
            cols = [X[:, [k for k, n in enumerate(names) if n not in held]], slope[:, None]]
        elif mode not in ("no_scattering", DELTA_P1_MODEL):
            S = (wl / lam0) ** (-b)
            cols.append(S[:, None])
            if mode == "free_scattering":
                cols.append((-S * np.log(wl / lam0))[:, None])
        if self.ref_type.currentData() == "none" and getattr(self, "abs_offset", None) and self.abs_offset.isChecked():
            cols.append(np.ones((wl.size, 1)))
        elif (self.ref_type.currentData() != "none" and mode in REFERENCE_OFFSET_MODES
              and hasattr(self, "ref_offset") and self.ref_offset.isChecked()):
            cols.append(np.ones((wl.size, 1)))
        design, base_values = np.hstack(cols), self._baselines_of(names)
        fitted = [n for n in names if n not in held]  # order of the chromophore columns; the model has set `held`
        lim = detection_limits(design) if np.all(np.isfinite(design)) else np.full(design.shape[1], np.nan)
        self.chrom_table.blockSignals(True)
        for r in range(self.chrom_table.rowCount()):
            name = self.chrom_table.item(r, 1).data(Qt.ItemDataRole.UserRole)
            item = self.chrom_table.item(r, 4)
            if name not in names:
                item.setText("")
                continue
            item.setToolTip("")
            if name in held:
                item.setText("held")
                item.setForeground(QColor("#8a8a8a"))
                continue
            if pl_missing:
                item.setText("–")
                item.setForeground(QColor("#8a8a8a"))
                item.setToolTip("The pathlength cannot be computed for this fit range yet (choose a pathlength file, "
                                "or check that the table covers the range: 'Plot pathlength' shows why).")
                continue
            col = fitted.index(name)
            item.setText(f"{lim[col]:.2g}")
            base = base_values[names.index(name)]
            colour = None
            if base > 0:
                ratio = lim[col] / base
                colour = "#2e7d32" if ratio < 0.05 else ("#e65100" if ratio < 0.5 else "#c62828")
            item.setForeground(QColor(colour) if colour else QColor("#8a8a8a"))
        self.chrom_table.blockSignals(False)

    def _scat_scale_follow_g(self, *_):
        """Keep the scattering factor at 1/(1 − g) when the anisotropy changes (one anisotropy for the whole program)."""
        if hasattr(self, "scat_scale"):
            self.scat_scale.setValue(1.0 / (1.0 - self.t_g.value()))

    def _fit_pathlength(self, names, chroms, wl, M):
        """The pathlength curve (cm) a Beer–Lambert fit would use on these wavelengths, or None when it cannot be
        computed yet (no pathlength file chosen, a table that does not cover the range, baseline tissue that does not
        absorb everywhere)."""
        base = self._baselines_of(names)
        settings = PathlengthSettings(
            mode=self.pl_mode.currentData(), constant=self.pl_const.value(),
            file=self.pl_file.text().strip() or None, jacques_tissue=self.jacques_tissue.currentText(),
            tissue=TissueSettings(a=self.t_a.value(), b=self.t_b.value(), g=self.t_g.value(), n=self.t_n.value()))
        try:
            PL = global_pathlength(settings, wl, M, base)
        except Exception:
            return None
        return PL if np.all(np.isfinite(PL)) and np.all(PL > 0) else None

    def _dp1_sensitivities(self, names, chroms, wl, M, lam0, held):
        """Columns of the δ-P1 model's Jacobian at the baseline tissue: pathlength·spectrum for each fitted
        chromophore, then a (if fitted) and b. None when the baseline tissue does not absorb at every wavelength."""
        mu_a = M @ self._baselines_of(names)
        if np.any(~np.isfinite(mu_a)) or np.any(mu_a <= 0):
            return None
        mus = self.t_a.value() * (wl / 500.0) ** (-self.t_b.value())
        _, dA, dS = dp1.attenuation_and_derivatives(mu_a, mus, self.t_g.value(), dp1.carp_boundary_factor(self.t_n.value()))
        keep = [k for k, n in enumerate(names) if n not in held]
        cols = [dA[:, None] * M[:, keep]]
        if not self.dp1_fix_a.isChecked():  # a = μs′ at λ0, so ∂μs′/∂a = (λ/λ0)^−b
            cols.append((dS * (wl / lam0) ** (-self.t_b.value()))[:, None])
        cols.append((-dS * mus * np.log(wl / lam0))[:, None])
        return cols

    def _add_chromophore(self):
        dlg = AddChromophoreDialog(self)
        if dlg.exec() and dlg.result_path:
            names, baselines = self._selected_chromophores()
            new = read_chromophore_file(dlg.result_path)
            self._refresh_chromophore_table(names + [new.name], baselines)
            self.status.setText(f"Added '{new.name}' to your chromophore library: {new.values.size} values between "
                                f"{new.values.min():.4g} and {new.values.max():.4g}, {new.range[0]:g}–{new.range[1]:g} nm "
                                f"({dlg.result_path}).")

    def _open_user_folder(self):
        from qtpy.QtCore import QUrl
        from qtpy.QtGui import QDesktopServices

        user_dir().mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(user_dir())))

    # ======================================================================== tab 3: model
    def _build_model_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        f1 = QFormLayout()
        # macOS keeps fields at their preferred size by default, which cuts off the model name
        f1.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.range_lo = _dspin(200, 3000, 530, 5, 1, " nm")
        self.range_hi = _dspin(200, 3000, 750, 5, 1, " nm")
        self.range_lo.valueChanged.connect(self._update_chromophore_plot)
        self.range_hi.valueChanged.connect(self._update_chromophore_plot)
        rr = QWidget()
        rl = QHBoxLayout(rr)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.range_lo)
        rl.addWidget(QLabel("to"))
        rl.addWidget(self.range_hi)
        f1.addRow("Fit range", rr)
        self.exclude_edit = QLineEdit()
        self.exclude_edit.setPlaceholderText("e.g. 600-610, 700-705")
        self.exclude_edit.editingFinished.connect(self._update_chromophore_plot)
        f1.addRow("Leave out (nm)", self.exclude_edit)
        self.mode_combo = _combo([MODE_LABELS[m] for m in MODE_LABELS], list(MODE_LABELS))
        _set_combo_data(self.mode_combo, ModelSettings().mode)
        self.mode_combo.currentIndexChanged.connect(self._update_visibility)
        self.mode_combo.currentIndexChanged.connect(self._update_chromophore_plot)
        f1.addRow("Model", self.mode_combo)
        self.fixed_b = _dspin(0, 10, 1.0, 0.05, 3)
        self.fixed_b_label = QLabel("Scattering power b")
        f1.addRow(self.fixed_b_label, self.fixed_b)
        self.dp1_fix_a = QCheckBox("hold μs′ amplitude a at the tissue value")
        self.dp1_fix_a.setChecked(True)
        self.dp1_fix_a.setToolTip("Reflectance only determines the ratio μs′/μa. Holding a fixes the absolute scale "
                                  "of concentrations and pathlengths (StO₂ does not depend on it).")
        self.dp1_fix_a.toggled.connect(self._update_chromophore_plot)
        self.dp1_anchor_label = QLabel("Absolute scale")
        f1.addRow(self.dp1_anchor_label, self.dp1_fix_a)
        self.dp1_held = QLineEdit()
        self.dp1_held.setPlaceholderText("names, e.g. water, fat")
        held_tip = ("<qt>Chromophores to keep at their baseline (tab 4) instead of fitting them, separated by commas. "
                    "They must be ticked in tab 4; their absorption stays in the model.<br><br>"
                    "<b>Example:</b> water, fat in 530–750 nm, where the data barely determine them.<br><br>"
                    "<b>δ-P1 model:</b> water can also fix the absolute scale instead of a. Use a fit range up to about "
                    "970 nm and untick the box above.</qt>")  # <qt>: Qt only wraps rich text
        self.dp1_held.setToolTip(held_tip)
        self.dp1_held.editingFinished.connect(self._update_chromophore_plot)
        self.dp1_held_label = QLabel("Hold at baseline")
        self.dp1_held_label.setToolTip(held_tip)
        f1.addRow(self.dp1_held_label, self.dp1_held)
        self.ref_offset = QCheckBox("fit, up to ±")
        self.ref_offset.setToolTip("Brightness of each pixel relative to the reference (uneven light, tissue height or "
                                   "tilt). It shifts ΔA equally at every wavelength; without G it leaks into the "
                                   "chromophores, above all CCO. 0.1 is about 10 % brightness.")
        self.ref_offset.setChecked(ModelSettings().reference_offset)
        self.offset_max = _dspin(0.001, 10, 0.1, 0.01, 3)
        self.ref_offset.toggled.connect(self._update_chromophore_plot)
        # short label: a long one widens the label column and pushes every field of this tab to the right
        self.ref_offset_label = QLabel("Brightness offset")
        self.ref_offset_row = QWidget()
        ol = QHBoxLayout(self.ref_offset_row)
        ol.setContentsMargins(0, 0, 0, 0)
        ol.addWidget(self.ref_offset)
        ol.addWidget(self.offset_max, 1)
        f1.addRow(self.ref_offset_label, self.ref_offset_row)
        lay.addLayout(f1)
        self.model_hint = _hint("")
        lay.addWidget(self.model_hint)

        self.refscat_box = QGroupBox("Scattering of the reference (a0, b0)")
        rf = QFormLayout(self.refscat_box)
        self.refscat_method = _combo(["Grid search (as in the paper code)", "Enter values"], ["grid", "manual"])
        self.refscat_method.currentIndexChanged.connect(self._update_visibility)
        rf.addRow(self.refscat_method)
        self.a0 = _dspin(0, 1e4, 0.0, 1, 3)
        self.b0 = _dspin(0, 10, 1.0, 0.05, 3)
        self.a_steps = _ispin(1, 200, 3)
        self.b_steps = _ispin(1, 200, 25)
        self.grid_bin = _ispin(1, 64, 8)
        self.a0_row = self._pair("a0", self.a0, "b0", self.b0)
        self.grid_row = self._pair("a steps", self.a_steps, "b steps", self.b_steps)
        rf.addRow(self.a0_row)
        rf.addRow(self.grid_row)
        self.grid_bin_label = QLabel("Use every n-th pixel")
        rf.addRow(self.grid_bin_label, self.grid_bin)
        lay.addWidget(self.refscat_box)

        pbox = QGroupBox("Optical pathlength")
        self.pl_box = pbox
        pf = QFormLayout(pbox)
        self.pl_mode = _combo([PATHLENGTH_LABELS[m] for m in PATHLENGTH_MODES], list(PATHLENGTH_MODES))
        _set_combo_data(self.pl_mode, PathlengthSettings().mode)
        self.pl_mode.currentIndexChanged.connect(self._update_visibility)
        pf.addRow(self.pl_mode)
        self.pl_const = _dspin(1e-4, 1e3, 1.0, 0.1, 4, " cm")
        self.pl_const_label = QLabel("Pathlength")
        pf.addRow(self.pl_const_label, self.pl_const)
        self.pl_file = QLineEdit()
        self.pl_file_row = _browse_row(self.pl_file, lambda: (self._browse_into(self.pl_file, "*.csv *.txt"),
                                                              self._update_chromophore_plot()))
        self.pl_file_label = QLabel("File (nm, cm)")
        pf.addRow(self.pl_file_label, self.pl_file_row)
        self.t_a = _dspin(0.001, 1e4, 40.8, 1, 3)  # a tissue without scattering reflects nothing
        self.t_b = _dspin(0, 10, 3.089, 0.05, 3)
        self.t_g = _dspin(0, 0.999, 0.9, 0.01, 3)
        self.t_n = _dspin(1, 2, 1.36, 0.01, 3)
        for spin in (self.t_a, self.t_b, self.t_g, self.t_n):  # the δ-P1 model's '± resolvable' depends on them
            spin.valueChanged.connect(self._update_chromophore_plot)
        self.tissue_row1 = self._pair("μs′ a", self.t_a, "b", self.t_b)
        self.tissue_row2 = self._pair("g", self.t_g, "n", self.t_n)
        pf.addRow(self.tissue_row1)
        pf.addRow(self.tissue_row2)
        self.jacques_tissue = _combo(list(JACQUES_TISSUES))
        self.jacques_label = QLabel("Jacques parameters")
        pf.addRow(self.jacques_label, self.jacques_tissue)
        # the Beer–Lambert models' '± resolvable' depends on the pathlength
        self.pl_mode.currentIndexChanged.connect(self._update_chromophore_plot)
        self.pl_const.valueChanged.connect(self._update_chromophore_plot)
        self.pl_file.editingFinished.connect(self._update_chromophore_plot)
        self.jacques_tissue.currentIndexChanged.connect(self._update_chromophore_plot)
        self.pl_hint = _hint("")
        pf.addRow(self.pl_hint)
        b_pl = QPushButton("Plot pathlength")
        b_pl.clicked.connect(self._plot_pathlength)
        pf.addRow(b_pl)
        lay.addWidget(pbox)

        mbox = QGroupBox("Pixels to fit")
        mf = QFormLayout(mbox)
        self.mask_min_on = QCheckBox("skip mean reflectance below")
        self.mask_min = _dspin(0, 10, 0.02, 0.01, 4)
        self.mask_max_on = QCheckBox("skip mean reflectance above")
        self.mask_max = _dspin(0, 10, 0.95, 0.01, 4)
        mf.addRow(self.mask_min_on, self.mask_min)
        mf.addRow(self.mask_max_on, self.mask_max)
        self.mask_poly_on = QCheckBox("fit only inside the 'Fit region' shapes")
        b_fr = QPushButton("Draw…")
        b_fr.clicked.connect(lambda: (self._start_shape_layer("Fit region", "add_polygon", "lime"),
                                      self.mask_poly_on.setChecked(True)))
        mf.addRow(self.mask_poly_on, b_fr)

        self.adv_box = QGroupBox("Advanced")
        self.adv_box.setCheckable(True)
        self.adv_box.setChecked(False)
        af = QFormLayout(self.adv_box)
        af.addRow(mbox)
        self.a_max = _dspin(0.001, 1e5, 100, 1, 3)
        self.b_max = _dspin(0.1, 20, 5, 0.1, 3)
        af.addRow(self._pair("a max", self.a_max, "b max", self.b_max))
        self.scat_scale = _dspin(0.001, 1e4, 10, 1, 4)
        self.scat_scale.setToolTip("Factor s of the scattering term of the Beer–Lambert models. It follows the anisotropy "
                                   "g of the tissue optics (s = 1/(1 − g)); enter another value to override it.")
        self.t_g.valueChanged.connect(self._scat_scale_follow_g)
        self.lambda0 = _dspin(100, 3000, 500, 10, 1, " nm")
        af.addRow("Scattering factor 1/(1−g)", self.scat_scale)
        af.addRow("λ0 of a·(λ/λ0)^−b", self.lambda0)
        self.abs_offset = QCheckBox("fit a constant offset (no reference, δ-P1 reflectance model)")
        self.abs_offset.setChecked(True)
        af.addRow(self.abs_offset)
        self.manual_baseline = QCheckBox("set baselines by hand (tab 4)")
        self.manual_baseline.setToolTip("Normally HbO2 and HHb are calculated from the reference spectrum and the other "
                                        "baselines are typical tissue values.")
        self.manual_baseline.toggled.connect(lambda *_: self._refresh_baseline())
        af.addRow(self.manual_baseline)
        self.solver_method = _combo(["Fast (whole image)", "Exact (scipy, pixel by pixel — slow)"], ["fast", "exact"])
        af.addRow("Solver", self.solver_method)
        self.b_step = _dspin(0.005, 1, 0.05, 0.01, 3)
        af.addRow("b search step", self.b_step)
        self.max_iter = _ispin(1, 100000, 100)
        self.max_iter.setToolTip("δ-P1 reflectance model: iteration limit per pixel (pixels stop as soon as they converge)")
        af.addRow("δ-P1 iteration limit", self.max_iter)
        for child in self.adv_box.findChildren(QWidget):
            child.setVisible(False)
        self.adv_box.toggled.connect(lambda on: [c.setVisible(on) for c in self.adv_box.findChildren(QWidget)])
        for part in (self.adv_box, *self._mask_boxes()):
            part.toggled.connect(self._update_advanced_title)
        lay.addWidget(self.adv_box)
        lay.addStretch(1)
        return w

    def _mask_boxes(self):
        return self.mask_min_on, self.mask_max_on, self.mask_poly_on

    def _update_advanced_title(self, *_):
        """The pixel filters keep working while the section is folded, so the title says when one is on."""
        hidden = not self.adv_box.isChecked() and any(box.isChecked() for box in self._mask_boxes())
        self.adv_box.setTitle("Advanced (pixel filter on)" if hidden else "Advanced")

    @staticmethod
    def _pair(l1, w1, l2, w2) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(QLabel(l1))
        lay.addWidget(w1, 1)
        lay.addWidget(QLabel(l2))
        lay.addWidget(w2, 1)
        return w

    def _plot_pathlength(self):
        try:
            cfg = self.gather_config()
            names, _ = self._selected_chromophores()
            chroms = [self.library.get(n) for n in names]
            lo, hi = cfg.spectral.range
            wl = self.data.wavelengths if self.data is not None else np.arange(lo, hi + 1, 5.0)
            wl = wl[(wl >= max(lo, common_range(chroms)[0])) & (wl <= min(hi, common_range(chroms)[1]))]
            M = absorption_matrix(chroms, wl)
            self._refresh_baseline()
            baselines = self._baselines_of(names)
            mode = cfg.pathlength.mode
            curves = []  # (wavelengths, pathlength, label)
            per_pixel = cfg.model.mode == DELTA_P1_MODEL
            info = MODE_LABELS[DELTA_P1_MODEL] + "." if per_pixel else PATHLENGTH_LABELS[mode] + "."
            r = self.results
            if per_pixel and r is not None and r.problem.is_dp1 \
                    and r.config.model.mode == DELTA_P1_MODEL and self.data is not None:
                # after a fit: the curves of the fitted pixels
                steps = self.viewer.dims.current_step
                frame = int(steps[-3]) if self.data.n_frames > 1 and len(steps) >= 3 else 0
                T, H, W = next(iter(r.maps.values())).shape
                frame = min(max(frame, 0), T - 1)
                ref = r.reference.pixel_working  # None when the fit used a region, a file or earlier frames
                rr, rc = ref if ref is not None else (-1, -1)
                if 0 <= rr < H and 0 <= rc < W:
                    curves.append((r.wavelengths, r.pixel_pathlength(frame, rr, rc), "reference pixel"))
                else:
                    curves.append((r.wavelengths, r.pathlength, "mean over the fitted pixels"))
                if INSPECTED in self.viewer.layers and len(self.viewer.layers[INSPECTED].data):
                    ir, ic = (int(v) for v in self.viewer.layers[INSPECTED].data[0][-2:])
                    if 0 <= ir < H and 0 <= ic < W:
                        orow, ocol = (int(v) for v in self.data.to_original(ir, ic))
                        curves.append((r.wavelengths, r.pixel_pathlength(frame, ir, ic), f"pixel row {orow}, col {ocol}"))
                info += (" Pathlengths of the last fit, from each pixel's fitted μa and μs′; click a pixel and press "
                         "'Plot pathlength' again to add it.")
            elif per_pixel:
                # before a fit: the reference tissue (baseline concentrations, tissue μs′)
                pc = copy.copy(cfg.pathlength)
                pc.mode = "delta_p1"
                curves.append((wl, global_pathlength(pc, wl, M, baselines), "tissue at baseline concentrations"))
                info += (" Curve for tissue at the baseline concentrations and the tissue μs′. The fit gives every "
                         "pixel its own curve; run it to see them.")
            else:
                curves.append((wl, global_pathlength(cfg.pathlength, wl, M, baselines), "used for every pixel"))
        except Exception as e:
            return self._error("Pathlength", e)
        self.inspector.info.setText(info)
        self.inspector._last = None
        self.inspector.plot.clear("Pathlength")
        for x, y, label in curves:
            self.inspector.plot.ax.plot(x, y, "-", label=label)
        self.inspector.plot.ax.set_xlabel("Wavelength (nm)", fontsize=8)
        self.inspector.plot.ax.set_ylabel("Pathlength (cm)", fontsize=8)
        self.inspector.plot.draw()

    # ======================================================================== tab 5: run
    def _build_run_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        f = QFormLayout()
        self.out_edit = QLineEdit(str(Path.home() / "spectrafit_results"))
        f.addRow("Save results to", _browse_row(self.out_edit, self._browse_out))
        fr = QWidget()
        fl = QHBoxLayout(fr)
        fl.setContentsMargins(0, 0, 0, 0)
        self.fmt = {}
        for k, label in (("npz", ".npz"), ("mat", ".mat"), ("tiff", "TIFF")):
            cb = QCheckBox(label)
            cb.setChecked(k == "mat")  # one format is enough: all three hold the same maps
            self.fmt[k] = cb
            fl.addWidget(cb)
        f.addRow("Formats", fr)
        self.autosave = QCheckBox("save after each run (with the settings file)")
        self.autosave.setChecked(True)
        f.addRow(self.autosave)
        from ..parallel import available_cores, resolve_cores

        n_avail = available_cores()
        self.n_cores_max = resolve_cores(None)  # leaves one core free, capped for Windows process pools
        self.cores = _ispin(1, self.n_cores_max, self.n_cores_max)
        self.cores.setSuffix(f"  of {n_avail}")
        self.cores.setToolTip(f"Processor cores used by the non-linear fits (a and b free, δ-P1 reflectance) and the a0/b0 "
                              f"grid search (1 to {self.n_cores_max}; one core is left free). The linear models are fast "
                              "and always use one core.")
        f.addRow("Processor cores", self.cores)
        lay.addLayout(f)
        row = QHBoxLayout()
        self.run_button = QPushButton("Run fit")
        self.run_button.setStyleSheet("font-weight: bold; padding: 8px;")
        self.run_button.clicked.connect(self._run_fit)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self._request_stop)
        self.save_button = QPushButton("Save results")
        self.save_button.clicked.connect(self._save_results)
        row.addWidget(self.run_button, 2)
        row.addWidget(self.stop_button, 1)
        row.addWidget(self.save_button, 1)
        lay.addLayout(row)
        mh = QHBoxLayout()
        mh.addWidget(QLabel("Maps (click a name to view it):"), 1)
        self.side_by_side = QCheckBox("side by side")
        self.side_by_side.toggled.connect(self._set_grid)
        mh.addWidget(self.side_by_side)
        lay.addLayout(mh)
        self.map_list = QListWidget()
        self._toggled_item = None  # item whose tick box the current mouse click changed
        self.map_list.itemChanged.connect(self._map_toggled)
        self.map_list.pressed.connect(lambda *_: setattr(self, "_toggled_item", None))
        self.map_list.itemClicked.connect(self._map_clicked)
        lay.addWidget(self.map_list, 1)
        scale_box = QGroupBox("Colour scale of selected map")
        sf = QVBoxLayout(scale_box)
        fields = QHBoxLayout()
        self.scale_fields = {}
        for name in ("Min", "Centre", "Max"):
            fields.addWidget(QLabel(name))
            edit = QLineEdit()
            edit.setMaximumWidth(105)
            edit.setToolTip("Enter a number, including scientific notation such as 1e-6.")
            fields.addWidget(edit)
            self.scale_fields[name] = edit
        sf.addLayout(fields)
        actions = QHBoxLayout()
        self.scale_apply = QPushButton("Apply limits")
        self.scale_apply.clicked.connect(self._apply_scale)
        self.scale_auto = QPushButton("Auto (1–99%)")
        self.scale_auto.clicked.connect(self._auto_scale)
        actions.addWidget(self.scale_apply)
        actions.addWidget(self.scale_auto)
        sf.addLayout(actions)
        lay.addWidget(scale_box)
        self._sync_scale_controls()
        mrow = QHBoxLayout()
        b_all = QPushButton("Show all chromophores")
        b_all.clicked.connect(self._show_all_chromophores)
        b_none = QPushButton("Hide all")
        b_none.clicked.connect(lambda: self._check_maps(lambda k: False))
        mrow.addWidget(b_all)
        mrow.addWidget(b_none)
        lay.addLayout(mrow)
        self.notes = QPlainTextEdit()
        self.notes.setReadOnly(True)
        self.notes.setMaximumHeight(140)
        lay.addWidget(self.notes)
        return w

    def _browse_out(self):
        d = QFileDialog.getExistingDirectory(self, "Folder for results", self.out_edit.text())
        if d:
            self.out_edit.setText(d)

    def _run_fit(self):
        if self.data is None:
            return self._info("Load the data first (tab 1).")
        try:
            cfg = self.gather_config()
            cfg.validate()
            if self.data.settings is not None and cfg.data != self.data.settings:
                self.tabs.setCurrentIndex(0)
                return self._info("Data settings have changed. Press 'Load data' before running the fit.")
        except Exception as e:
            return self._error("Settings", e)
        if cfg.reference.type == "pixel" and not self._ref_confirmed:
            if not self._previous_reference:
                self.tabs.setCurrentIndex(1)
                return self._info("Choose the reference pixel first: press 'Pick on image' and click the pixel, or type its "
                                  "row and column.")
            r, c = cfg.reference.pixel
            ok = QMessageBox.question(self, "Reference pixel", "No reference pixel has been chosen for this image yet.\n\n"
                                      f"Use row {r}, column {c} (the one from the previous image)?\n\n"
                                      "Choose No to pick one in tab 2 first.")
            if ok != QMessageBox.StandardButton.Yes:
                self.tabs.setCurrentIndex(1)
                self.status.setText("Choose the reference pixel: 'Pick on image', or type its row and column.")
                return
            self._ref_confirmed = True
            self._sync_geometry_layers()
        n_px = int(np.prod(self.data.cube.shape[:3]))
        if cfg.solver.method == "exact" and n_px > 5000:
            ok = QMessageBox.question(self, "Exact solver", f"The exact solver fits {n_px} pixels one by one; this can "
                                      "take a long time. Use it for small regions (crop or fit region). Continue?")
            if ok != QMessageBox.StandardButton.Yes:
                return
        self._stop = False
        self.stop_button.setEnabled(True)
        folder = self._output_folder(self.out_edit.text()) if self.autosave.isChecked() else None
        self._run_in_thread(self._fit_and_save, (cfg, folder, self._formats()), on_done=lambda out: self._fitted(*out),
                            label="Fitting")

    def _fit_and_save(self, job):
        """Runs beside the window: the fit and, when wanted, saving its results. A saving problem does not lose the fit."""
        cfg, folder, formats = job
        results = self._do_fit(cfg)
        if folder is None:
            return results, None, None
        self._emit(1.0, "Saving the results…")
        try:
            results.save(folder, formats)
        except Exception as e:
            return results, None, e
        return results, folder, None

    def _do_fit(self, cfg):
        from ..pipeline import run

        return run(cfg, data=self.data, progress=self._emit, should_stop=lambda: self._stop)

    def eventFilter(self, watched, event):
        """Closing the program while a fit runs: ask, then stop the fit. Otherwise the program would go on invisibly
        until the fit is done."""
        if event.type() == QEvent.Type.Close and self._worker is not None and self.stop_button.isEnabled():
            ok = QMessageBox.question(self, "A fit is running", "A fit is still running. Stop it and close SpectraFit?\n\n"
                                      "The results of this fit are not saved.")
            if ok != QMessageBox.StandardButton.Yes:
                event.ignore()
                return True
            self._request_stop()
        return super().eventFilter(watched, event)

    def _request_stop(self):
        self._stop = True
        self.status.setText("Stopping…")

    def _fitted(self, results, folder=None, problem=None):
        self.results = results
        self.stop_button.setEnabled(False)
        self._remove_layers(prefix="SpectraFit map: ")
        self.map_list.blockSignals(True)
        self.map_list.clear()
        # standard-error maps are saved but not listed: they all show the fit residual's pattern, scaled
        order = results.chromophores + [k for k in results.maps
                                        if k not in results.chromophores and not k.startswith("se_")]
        main = [k for k in MAIN_MAPS if not (k in ("b", "delta_a")
                                             and results.problem.mode in ("fixed_b", "free_scattering"))]
        default = set(main)
        if len(results.chromophores) <= 3:
            default |= set(results.chromophores)
        for k in order:
            it = QListWidgetItem(results.labels.get(k, k))
            it.setData(Qt.ItemDataRole.UserRole, k)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if k in default else Qt.CheckState.Unchecked)
            self.map_list.addItem(it)
        self.map_list.blockSignals(False)
        shown = [self.map_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.map_list.count())
                 if self.map_list.item(i).checkState() == Qt.CheckState.Checked]
        for k in reversed(shown):
            self._show_map(k)
        first = next((k for k in ("HbT", "HbO2") if k in shown), shown[0] if shown else None)
        if first:
            self._focus_map(first)
        self.notes.setPlainText("\n".join(results.notes))
        msg = f"Fit finished in {results.timing_s:.1f} s."
        if folder is not None:
            msg += f" Saved to {folder}."
        self._refresh_baseline(results)
        self.status.setText(msg + " Click any pixel to inspect its fit.")
        self.tabs.setCurrentIndex(4)
        if problem is not None:
            self._error("Saving", problem)

    def _output_folder(self, base) -> Path:
        """A new time-stamped folder for one result."""
        import time

        stem = Path(self.data.files[0]).stem if self.data else "results"
        return fresh_folder(Path(base).expanduser() / f"{stem}_{time.strftime('%Y%m%d_%H%M%S')}")

    def _formats(self):
        return [k for k, cb in self.fmt.items() if cb.isChecked()]

    def _save_results(self):
        if self.results is None:
            return self._info("Run a fit first.")
        base = QFileDialog.getExistingDirectory(self, "Save results into a new folder inside", self.out_edit.text())
        if base:
            folder, formats, results = self._output_folder(base), self._formats(), self.results
            self._run_in_thread(lambda _: results.save(folder, formats), None, label="Saving",
                                on_done=lambda _: self.status.setText(f"Saved to {folder}."))

    def _show_all_chromophores(self):
        if self.results is None:
            return
        self._check_maps(lambda k: k in self.results.chromophores)
        if self.results.chromophores:
            self._focus_map(self.results.chromophores[0])

    @staticmethod
    def _map_key(layer):
        if layer is None:
            return None
        return layer.metadata.get("spectrafit_key") or (
            layer.name.removeprefix("SpectraFit map: ") if layer.name.startswith("SpectraFit map: ") else None)

    def _map_layer(self, key):
        return next((layer for layer in self.viewer.layers if self._map_key(layer) == key), None)

    def _update_map_label(self, *_, grid: Optional[bool] = None):
        """Write the name of the map on screen onto the image (top left) and into the status line."""
        overlay = self.viewer.text_overlay
        grid = self.viewer.grid.enabled if grid is None else grid
        for layer in self.viewer.layers:
            if self._map_key(layer) is not None and hasattr(layer, "name_overlay"):
                layer.name_overlay.visible = grid
                layer.name_overlay.position = "top_left"
                layer.name_overlay.color = "white"
                layer.name_overlay.font_size = 8
                self._size_colorbar(layer, grid)
        if grid:
            overlay.visible = False
            if self.results is not None:
                self.status.setText("Side by side: each panel is labelled with its map name.")
            return
        shown = next((layer for layer in reversed(self.viewer.layers)
                      if layer.visible and self._map_key(layer) is not None), None)
        if shown is None:
            overlay.visible = False
            if self.results is not None:
                self.status.setText("No map shown: click a name in the list to view it.")
            return
        key = self._map_key(shown)
        label = self.results.labels.get(key, key) if self.results is not None else key
        overlay.text = label
        overlay.position = "top_left"
        overlay.color = "white"
        overlay.font_size = 12
        overlay.visible = True
        self.status.setText(f"Showing {label}. Click a pixel to inspect its fit.")

    def _check_maps(self, pred):
        for i in range(self.map_list.count()):
            it = self.map_list.item(i)
            it.setCheckState(Qt.CheckState.Checked if pred(it.data(Qt.ItemDataRole.UserRole)) else Qt.CheckState.Unchecked)

    def _map_toggled(self, item: QListWidgetItem):
        self._toggled_item = item
        key = item.data(Qt.ItemDataRole.UserRole)
        layer = self._map_layer(key)
        if item.checkState() == Qt.CheckState.Checked:
            self._show_map(key)
        elif layer is not None:
            self.viewer.layers.remove(layer)
            self._update_map_label()

    def _map_clicked(self, item: QListWidgetItem):
        """Clicking a name shows that map; clicking its tick box only ticks or unticks it."""
        toggled, self._toggled_item = self._toggled_item is item, None
        if toggled and item.checkState() != Qt.CheckState.Checked:
            return  # just unticked: leave it removed
        self._focus_map(item.data(Qt.ItemDataRole.UserRole))

    def _set_grid(self, on: bool):
        """Side-by-side box. Napari rebuilds all panels whenever a layer is shown or hidden while its grid is on, which
        took seconds with ten maps. So the layers are prepared first and the grid is switched on last (one rebuild)."""
        if on and not self.viewer.grid.enabled:
            with self._one_redraw():
                self._show_all_maps()
            self._grid_prepared = True
        try:
            self.viewer.grid.enabled = on  # calls _grid_changed
        finally:
            self._grid_prepared = False

    def _one_redraw(self):
        """Napari redraws once at the end instead of after every layer. Only while its grid is off: with the grid on,
        a pause leaves panels without a camera. Older versions of napari cannot do this and are only slower."""
        batch = getattr(self.viewer.layers, "batched_update", None)
        return nullcontext() if batch is None or self.viewer.grid.enabled else batch()

    def _grid_changed(self, event):
        on = bool(event.value)
        self.side_by_side.blockSignals(True)
        self.side_by_side.setChecked(on)
        self.side_by_side.blockSignals(False)
        self._toggle_grid(on)

    def _toggle_grid(self, on: bool):
        if on:
            if not getattr(self, "_grid_prepared", False):  # switched on with napari's own button
                self._show_all_maps()
            self.viewer.reset_view()  # the whole map in every panel
        else:
            with self._one_redraw():
                for layer, visible in getattr(self, "_grid_visibility", {}).items():
                    if layer in self.viewer.layers:
                        layer.visible = visible
                key = self._map_key(self.viewer.layers.selection.active)
                if key is not None:
                    self._focus_map(key)
            if getattr(self, "_single_view", None) is not None:  # back to the zoom from before
                self.viewer.camera.center, self.viewer.camera.zoom = self._single_view
            self._update_map_label()

    def _show_all_maps(self):
        """Show every map and hide the other layers, with the small labels and colour bars of the side-by-side view."""
        self._single_view = (tuple(self.viewer.camera.center), self.viewer.camera.zoom)
        self._grid_visibility = {layer: layer.visible for layer in self.viewer.layers if self._map_key(layer) is None}
        for layer in self.viewer.layers:
            layer.visible = self._map_key(layer) is not None
        self._update_map_label(grid=True)

    def _on_layer_selected(self, event):
        """Keep the edited result map visible when selected from napari's layer list."""
        layer = event.value
        self._sync_scale_controls()
        if self.results is None or layer is None or self.viewer.grid.enabled:
            return
        if self._map_key(layer) is not None:
            layer.visible = True
            self.viewer.layers.move(self.viewer.layers.index(layer), len(self.viewer.layers))
            self._raise_overlays()
            self._update_map_label()

    def _focus_map(self, key: str):
        """Show this map on top; hide the other maps unless side-by-side view is on."""
        layer = self._map_layer(key)
        if layer is None:
            item = next((self.map_list.item(i) for i in range(self.map_list.count())
                         if self.map_list.item(i).data(Qt.ItemDataRole.UserRole) == key), None)
            if item is None:
                return
            item.setCheckState(Qt.CheckState.Checked)  # adds the layer
            if self._map_layer(key) is None:  # it was ticked already: add it directly
                if self.results is None:
                    return
                self._show_map(key)
        layer = self._map_layer(key)
        if layer is None:  # no pixel has a value: _show_map has said so
            return
        if not self.viewer.grid.enabled:
            for other in self.viewer.layers:
                if self._map_key(other) is not None:
                    other.visible = other is layer
            self.viewer.layers.move(self.viewer.layers.index(layer), len(self.viewer.layers))
            self._raise_overlays()
        layer.visible = True
        self.viewer.layers.selection.active = layer
        self._update_map_label()

    def _show_map(self, key: str):
        if self._map_layer(key) is not None:
            return
        r = self.results
        arr = r.maps[key]
        data = arr if arr.shape[0] > 1 else arr[0]
        finite = data[np.isfinite(data)]
        if finite.size == 0:
            self.status.setText(f"'{r.labels.get(key, key)}' has no values to show.")
            return
        lo, hi = np.percentile(finite, [1, 99])
        diverging = (not r.absolute and (key in r.chromophores or key in ("HbT", "diffCCO", "delta_a", "delta_b"))) \
            or key == "offset"
        if diverging:
            (lo, hi), cmap = _two_sided(lo, hi), "PiYG"
        elif key == "flag":
            lo, hi, cmap = 0, 2, "inferno"
        else:
            cmap = "viridis"
        if hi <= lo:
            hi = lo + 1e-12
        layer = self._add_or_replace_image(f"SpectraFit map: {key}", data, colormap=cmap, contrast_limits=(lo, hi),
                                           visible=self.side_by_side.isChecked(),
                                           metadata={"spectrafit_key": key, "label": r.labels.get(key, key),
                                                     "diverging": diverging, "centre": 0.0})
        layer.metadata["base_colormap"] = layer.colormap
        layer.events.visible.connect(self._update_map_label)  # e.g. the eye icon in the layer list
        layer.events.name.connect(self._update_map_label)
        layer.events.contrast_limits.connect(lambda event, layer=layer: self._update_scale(layer))
        layer.events.colormap.connect(lambda event, layer=layer: self._colormap_changed(layer))
        self._update_scale(layer)
        if hasattr(layer, "colorbar"):  # napari 0.6.5 and later
            bar = layer.colorbar
            bar.position, bar.color = "bottom_right", "white"
            bar.box, bar.box_color = True, (0, 0, 0, 0.75)  # readable on light maps too
            bar.visible = True  # follows the layer: shown only while its map is shown
            self._size_colorbar(layer)

    def _size_colorbar(self, layer, grid: Optional[bool] = None):
        """Tall enough for several numbers; slimmer in the small panels of the side-by-side view."""
        if hasattr(layer, "colorbar"):
            grid = self.viewer.grid.enabled if grid is None else grid
            layer.colorbar.size = (12, 130) if grid else (22, 240)
            layer.colorbar.font_size = 7 if grid else 10

    def _sync_scale_controls(self):
        if not hasattr(self, "scale_fields"):
            return
        layer = self.viewer.layers.selection.active
        enabled = self._map_key(layer) is not None
        for edit in self.scale_fields.values():
            edit.setEnabled(enabled)
        self.scale_apply.setEnabled(enabled)
        self.scale_auto.setEnabled(enabled)
        if enabled:
            lo, hi = layer.contrast_limits
            for name, value in (("Min", lo), ("Centre", layer.metadata.get("centre", 0)), ("Max", hi)):
                self.scale_fields[name].setText(f"{value:.4g}")
            self.scale_fields["Centre"].setEnabled(layer.metadata.get("diverging", False))

    def _update_scale(self, layer):
        if self._updating_scale:
            return
        self._updating_scale = True
        try:
            if layer.metadata.get("diverging"):
                from napari.utils.colormaps import Colormap

                lo, hi = layer.contrast_limits
                centre = layer.metadata["centre"]
                eps = max(abs(lo), abs(hi), abs(centre), 1.0) * 1e-12
                lo, hi = min(lo, centre - eps), max(hi, centre + eps)
                layer.contrast_limits = (lo, hi)
                t = np.linspace(0, 1, 257)
                controls = np.interp(t, [0, 0.5, 1], [0, (centre - lo) / (hi - lo), 1])
                base = layer.metadata["base_colormap"]
                layer.colormap = Colormap(colors=base.map(t), controls=controls,
                                          name="two_slope_" + self._map_key(layer),
                                          display_name=base.name + " (two-slope)")
        finally:
            self._updating_scale = False
        if self.viewer.layers.selection.active is layer:
            self._sync_scale_controls()

    def _colormap_changed(self, layer):
        if not self._updating_scale:
            layer.metadata["base_colormap"] = layer.colormap
            self._update_scale(layer)

    def _apply_scale(self):
        layer = self.viewer.layers.selection.active
        if self._map_key(layer) is None:
            return
        try:
            lo, centre, hi = (float(self.scale_fields[n].text()) for n in ("Min", "Centre", "Max"))
            if not np.all(np.isfinite([lo, centre, hi])) or not lo < hi:
                raise ValueError("Enter finite colour limits with Min < Max.")
            if layer.metadata.get("diverging") and not lo < centre < hi:
                raise ValueError("For two-slope scaling, use Min < Centre < Max.")
        except ValueError as e:
            return self._info(str(e))
        layer.gamma = 1
        layer.metadata["centre"] = centre
        layer.contrast_limits = (lo, hi)
        self._update_scale(layer)

    def _auto_scale(self):
        layer = self.viewer.layers.selection.active
        if self._map_key(layer) is None:
            return
        values = np.asarray(layer.data)
        values = values[np.isfinite(values)]
        if values.size:
            layer.gamma = 1
            lo, hi = np.percentile(values, [1, 99])
            if layer.metadata.get("diverging"):
                lo, hi = _two_sided(lo, hi, layer.metadata.get("centre", 0.0))
            layer.contrast_limits = (lo, max(hi, lo + 1e-12))
            self._update_scale(layer)

    # ======================================================================== pixel inspector
    def _on_click(self, viewer, event):
        if event.type != "mouse_press" or self.data is None:
            return
        active = viewer.layers.selection.active
        if active is not None and getattr(active, "mode", "") in ("add", "add_polygon", "add_rectangle", "add_ellipse",
                                                                    "add_path", "add_line", "direct", "select"):
            return
        if self._near_reference_marker(viewer):
            yield from self._drag_reference_marker(viewer, event)
            return
        pos = viewer.cursor.position
        row, col = int(np.floor(pos[-2] + 0.5)), int(np.floor(pos[-1] + 0.5))
        H, W = self.data.shape
        if not (0 <= row < H and 0 <= col < W):
            return
        steps = viewer.dims.current_step  # time is the third axis from the end (layers align trailing axes)
        frame = int(steps[-3]) if self.data.n_frames > 1 and len(steps) >= 3 else 0
        frame = min(max(frame, 0), self.data.n_frames - 1)
        orow, ocol = self.data.to_original(row, col)
        self._mark_inspected(row, col)
        number = self.data.frame_numbers[frame]
        where = f"pixel row {int(orow)}, col {int(ocol)}" + (f", frame {number}" if self.data.n_frames > 1 else "")
        if self.results is None:
            self.inspector.show_reflectance(self.data.wavelengths, self.data.cube[frame, row, col], where)
            return
        fit = self.results.pixel_fit(self.data, frame, row, col)
        if fit is None:
            return
        vals = []
        for k in self.results.chromophores[:4] + (["b"] if "b" in self.results.maps else []):
            v = self.results.maps[k][frame, row, col]
            vals.append(f"{k} {v:.3g}")
        self.inspector.info.setText(where + ":  " + ",  ".join(vals))
        self.inspector.show_fit(fit, where, self.results.absolute)

    def _on_mouse_move(self, viewer, event):
        """Cursor shows what a click does: crosshair over the image (inspect), hand over the reference cross (drag)."""
        if self.data is None:
            return
        active = viewer.layers.selection.active
        if active is not None and getattr(active, "mode", "pan_zoom") != "pan_zoom":
            return  # drawing / picking tools keep napari's own cursor
        pos = viewer.cursor.position
        H, W = self.data.shape
        row, col = np.floor(pos[-2] + 0.5), np.floor(pos[-1] + 0.5)
        if self._near_reference_marker(viewer):
            style = "pointing"
        elif 0 <= row < H and 0 <= col < W:
            style = "crosshair"
        else:
            style = "standard"
        if viewer.cursor.style != style:
            viewer.cursor.style = style

    def _mark_inspected(self, row: int, col: int):
        """Yellow square on the pixel shown in the Fit inspector.

        It is exactly one image pixel, so zooming in shows precisely which pixel it is,
        but never smaller than 14 screen pixels, so it stays visible when zoomed out.
        """
        if INSPECTED not in self.viewer.layers:
            previous = self.viewer.layers.selection.active  # adding a layer would make it the active one
            self.viewer.add_points(np.empty((0, 2)), name=INSPECTED, ndim=2, symbol="square", size=1,
                                   face_color="transparent", border_color="yellow", border_width=0.15,
                                   canvas_size_limits=(14, 100000))
            self._raise_overlays()
            if previous is not None:
                self.viewer.layers.selection.active = previous
        layer = self.viewer.layers[INSPECTED]
        with layer.events.data.blocker():
            layer.data = np.array([[row, col]], dtype=float)
        layer.size = 1
        layer.refresh()

    def _near_reference_marker(self, viewer) -> bool:
        """Is the mouse on the visible reference-pixel cross?"""
        name = "Reference pixel"
        if name not in viewer.layers or self.ref_type.currentData() != "pixel":
            return False
        layer = viewer.layers[name]
        if not layer.visible or len(layer.data) != 1:
            return False
        pos = np.asarray(viewer.cursor.position[-2:], float)
        size = float(np.max(layer.size)) if np.size(layer.size) else 3.0
        return float(np.hypot(*(pos - layer.data[0][-2:]))) <= max(1.5, 0.5 * size)

    def _drag_reference_marker(self, viewer, event):
        """Press on the cross and drag: the marker follows the mouse, snapping to pixels."""
        layer = viewer.layers["Reference pixel"]
        H, W = self.data.shape
        old_pan = viewer.camera.mouse_pan
        viewer.camera.mouse_pan = False  # the image must not pan while the marker is dragged
        try:
            yield
            while event.type == "mouse_move":
                r, c = viewer.cursor.position[-2:]
                ri = int(np.clip(np.floor(r + 0.5), 0, H - 1))
                ci = int(np.clip(np.floor(c + 0.5), 0, W - 1))
                with layer.events.data.blocker():
                    layer.data = np.array([[ri, ci]], dtype=float)
                layer.refresh()
                orow, ocol = self.data.to_original(ri, ci)
                self.status.setText(f"Moving reference pixel: row {int(orow)}, column {int(ocol)}")
                yield
        finally:
            viewer.camera.mouse_pan = old_pan
            self._points_changed()

    # ======================================================================== settings <-> widgets
    def _gather_data(self) -> DataSettings:
        """The settings of tab 1."""
        d = copy.deepcopy(self._config.data)
        d.file = self._data_path()
        if d.file and (Path(d.file).expanduser().exists() or not any(ch in d.file for ch in "*?[")):
            d.file = str(Path(d.file).expanduser().resolve())
        typed = self.var_combo.currentText().strip()  # the field can be typed in; the list only holds what was found
        k = self.var_combo.findText(typed, Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchCaseSensitive)
        d.variable = (self.var_combo.itemData(k) if k >= 0 else None) or typed or None
        ax = self.axes_combo.currentText().strip()
        d.axes = None if ax.startswith("(") or not ax else ax.upper()
        if self.wl_mode.currentData() == "startstep":
            d.wavelengths = {"start": self.wl_start.value(), "step": self.wl_step.value()}
        elif isinstance(d.wavelengths, dict):
            d.wavelengths = None
        d.is_reflectance = self.kind_combo.currentData() == "refl"
        d.white_reference = self.white_edit.text().strip() or None
        d.dark_reference = self.dark_edit.text().strip() or None
        d.normalisation_offset = self._norm_offset
        d.binning = self.binning.value()
        d.crop = list(self._crop) if self._crop else None
        d.frames = _parse_frames(self.frames_edit.text())
        return d

    def _reference_region(self):
        """Corners of the drawn reference region in original pixels (or None)."""
        poly = self._first_shape("Reference region")
        if poly is not None and self.data is not None:
            return [list(map(float, self.data.to_original(p[-2], p[-1]))) for p in poly]
        return getattr(self, "_roi_original", None) if self.data is None else None

    def _fit_regions(self):
        """Corners of the drawn fit regions in original pixels."""
        if "Fit region" in self.viewer.layers and self.data is not None:
            return [[list(map(float, self.data.to_original(q[-2], q[-1]))) for q in shape]
                    for shape in self.viewer.layers["Fit region"].data]
        return (getattr(self, "_mask_polys_original", []) or []) if self.data is None else []

    def gather_config(self) -> Config:
        cfg = copy.deepcopy(self._config)
        cfg.data = self._gather_data()

        r = cfg.reference
        r.type = self.ref_type.currentData()
        r.pixel = [self.ref_row.value(), self.ref_col.value()]
        r.roi = self._reference_region()
        r.file = self.ref_file.text().strip() or None
        if r.type == "frame":
            r.frame = [self.ref_f0.value(), self.ref_f1.value() + 1]
        elif self.data is not None and self.data.n_frames > 1:
            r.frame = [self.ref_f0.value()]
        elif self.data is not None:
            r.frame = None

        names, baselines = self._selected_chromophores()
        if self._by_hand():
            for row in range(self.chrom_table.rowCount()):
                name = self.chrom_table.item(row, 1).data(Qt.ItemDataRole.UserRole)
                if name in names and self._typed_baseline(row) is None:
                    raise ValueError(f"The baseline of {name} in tab 4 is not a concentration: "
                                     f"'{self.chrom_table.item(row, 2).text()}'.")
        builtin = builtin_dir().resolve()
        plain, extra = [], []
        for n in names:  # chromophores not shipped with the program are referenced by file, so settings travel
            c = self.library.get(n)
            if c.path and builtin not in Path(c.path).resolve().parents:
                extra.append(str(Path(c.path).resolve()))
            else:
                plain.append(n)
        cfg.chromophores.names = plain
        cfg.chromophores.extra_files = extra
        cfg.chromophores.baselines = baselines
        cfg.chromophores.calculated_baseline = not self._by_hand()

        cfg.spectral.range = [self.range_lo.value(), self.range_hi.value()]
        cfg.spectral.exclude = _parse_intervals(self.exclude_edit.text())

        m = cfg.model
        m.mode = self.mode_combo.currentData()
        m.fixed_b = self.fixed_b.value()
        rs = m.reference_scattering
        rs.method = self.refscat_method.currentData()
        rs.a0, rs.b0 = self.a0.value(), self.b0.value()
        rs.a_steps, rs.b_steps, rs.grid_binning = self.a_steps.value(), self.b_steps.value(), self.grid_bin.value()
        m.a_max, m.b_max = self.a_max.value(), self.b_max.value()
        # empty = 1/(1 − g) from the tissue anisotropy; a number only when it was overridden
        s, s_g = self.scat_scale.value(), 1.0 / (1.0 - self.t_g.value())
        m.scattering_scale = None if abs(s - s_g) <= 1e-4 * max(1.0, s_g) else s
        m.lambda0 = self.lambda0.value()
        m.absolute_offset = self.abs_offset.isChecked()
        m.reference_offset = self.ref_offset.isChecked()
        m.offset_max = self.offset_max.value()
        m.fix_scattering_amplitude = self.dp1_fix_a.isChecked()
        m.held_chromophores = _parse_names(self.dp1_held.text())

        p = cfg.pathlength
        p.mode = self.pl_mode.currentData()
        p.constant = self.pl_const.value()
        p.file = self.pl_file.text().strip() or None
        p.tissue.a, p.tissue.b, p.tissue.g, p.tissue.n = self.t_a.value(), self.t_b.value(), self.t_g.value(), self.t_n.value()
        p.jacques_tissue = self.jacques_tissue.currentText()

        cfg.solver.method = self.solver_method.currentData()
        cfg.solver.b_step = self.b_step.value()
        cfg.solver.max_iterations = self.max_iter.value()
        cfg.solver.cores = None if self.cores.value() >= self.n_cores_max else self.cores.value()

        mk = cfg.mask
        mk.min_reflectance = self.mask_min.value() if self.mask_min_on.isChecked() else None
        mk.max_reflectance = self.mask_max.value() if self.mask_max_on.isChecked() else None
        mk.polygons = []
        if self.mask_poly_on.isChecked():
            mk.polygons = self._fit_regions()
            if not mk.polygons:
                raise ValueError("'Fit only inside' is checked, but no fit region exists. "
                                 "Draw a region or untick it to fit the whole image.")
        cfg.output.folder = self.out_edit.text().strip()
        cfg.output.formats = self._formats()
        return cfg

    def apply_config(self, cfg: Config):
        self._config = copy.deepcopy(cfg)
        d = cfg.data
        self.file_edit.setText(d.file or "")
        self._inspected = None
        self._path_edited()
        if d.variable:
            if self.var_combo.findData(d.variable) < 0:
                self.var_combo.addItem(d.variable, d.variable)
            _set_combo_data(self.var_combo, d.variable)
        self.axes_combo.setCurrentText(d.axes or AXES_CHOICES[0])
        if isinstance(d.wavelengths, dict):
            _set_combo_data(self.wl_mode, "startstep")
            self.wl_start.setValue(float(d.wavelengths["start"]))
            self.wl_step.setValue(float(d.wavelengths["step"]))
        else:
            _set_combo_data(self.wl_mode, "auto")
        _set_combo_data(self.kind_combo, "refl" if d.is_reflectance else "raw")
        self.white_edit.setText(d.white_reference or "")
        self.dark_edit.setText(d.dark_reference or "")
        self._norm_offset = d.normalisation_offset
        self.binning.setValue(int(d.binning))
        self._crop = list(d.crop) if d.crop else None
        self.crop_label.setText("whole image" if not self._crop else
                                f"rows {self._crop[0]}–{self._crop[1]}, cols {self._crop[2]}–{self._crop[3]}")
        self.frames_edit.setText(_format_frames(d.frames))

        r = cfg.reference
        self._remove_layers(names=["Reference region", "Fit region"])
        _set_combo_data(self.ref_type, r.type)
        if r.pixel:
            self.ref_row.setValue(int(r.pixel[0]))
            self.ref_col.setValue(int(r.pixel[1]))
        self._roi_original = r.roi
        self.ref_file.setText(r.file or "")
        if r.frame:
            self.ref_f0.setValue(int(r.frame[0]))
            self.ref_f1.setValue(int(r.frame[1]) - 1 if len(r.frame) > 1 else int(r.frame[0]))

        self._extra_files = list(cfg.chromophores.extra_files)
        c = cfg.chromophores
        self.manual_baseline.setChecked(not c.calculated_baseline or "HbO2" in c.baselines or "HHb" in c.baselines)
        self._refresh_chromophore_table(list(cfg.chromophores.names) + self._extra_names(), cfg.chromophores.baselines)
        self.range_lo.setValue(cfg.spectral.range[0])
        self.range_hi.setValue(cfg.spectral.range[1])
        self.exclude_edit.setText(", ".join(f"{a:g}-{b:g}" for a, b in cfg.spectral.exclude))
        m = cfg.model
        _set_combo_data(self.mode_combo, m.mode)
        self._mode_with_reference = None  # the model comes from the file, not from an earlier choice
        self.fixed_b.setValue(m.fixed_b)
        rs = m.reference_scattering
        _set_combo_data(self.refscat_method, rs.method)
        self.a0.setValue(rs.a0)
        self.b0.setValue(rs.b0)
        self.a_steps.setValue(rs.a_steps)
        self.b_steps.setValue(rs.b_steps)
        self.grid_bin.setValue(rs.grid_binning)
        self.a_max.setValue(m.a_max)
        self.b_max.setValue(m.b_max)
        self.lambda0.setValue(m.lambda0)
        self.abs_offset.setChecked(m.absolute_offset)
        self.ref_offset.setChecked(m.reference_offset)
        self.offset_max.setValue(m.offset_max)
        self.dp1_fix_a.setChecked(m.fix_scattering_amplitude)
        self.dp1_held.setText(", ".join(m.held_chromophores))
        p = cfg.pathlength
        _set_combo_data(self.pl_mode, p.mode)
        self.pl_const.setValue(p.constant)
        self.pl_file.setText(p.file or "")
        self.t_a.setValue(p.tissue.a)
        self.t_b.setValue(p.tissue.b)
        self.t_g.setValue(p.tissue.g)
        self.scat_scale.setValue(cfg.scattering_scale())  # after g: an override in the file wins
        self.t_n.setValue(p.tissue.n)
        self.jacques_tissue.setCurrentText(p.jacques_tissue)
        _set_combo_data(self.solver_method, cfg.solver.method)
        self.b_step.setValue(cfg.solver.b_step)
        self.max_iter.setValue(int(cfg.solver.max_iterations))
        self.cores.setValue(self.n_cores_max if not cfg.solver.cores else min(int(cfg.solver.cores), self.n_cores_max))
        mk = cfg.mask
        self.mask_min_on.setChecked(mk.min_reflectance is not None)
        if mk.min_reflectance is not None:
            self.mask_min.setValue(mk.min_reflectance)
        self.mask_max_on.setChecked(mk.max_reflectance is not None)
        if mk.max_reflectance is not None:
            self.mask_max.setValue(mk.max_reflectance)
        self._mask_polys_original = mk.polygons
        self.mask_poly_on.setChecked(bool(mk.polygons))
        if any(box.isChecked() for box in self._mask_boxes()):
            self.adv_box.setChecked(True)  # show the pixel filters that the file switches on
        if cfg.output.folder:
            self.out_edit.setText(cfg.output.folder)
        for k, cb in self.fmt.items():
            cb.setChecked(k in cfg.output.formats)
        self._update_visibility()
        self._sync_geometry_layers()

    def _extra_names(self) -> List[str]:
        out = []
        for f in getattr(self, "_extra_files", []):
            try:
                out.append(read_chromophore_file(f).name)
            except Exception:
                pass
        return out

    def load_settings(self, path: str):
        try:
            cfg = Config.load(path)
            ChromophoreLibrary(extra_files=cfg.chromophores.extra_files)  # all its spectra must be there …
        except Exception as e:
            return self._error("Settings file", e)  # … else nothing is changed
        self.apply_config(cfg)
        try:  # the crop, reference and regions in the file belong to its data file: keep them when it is loaded
            self._image_key = _source_key(resolve_files(cfg.data.file))
        except Exception:
            self._image_key = None
        self._ref_confirmed = bool(cfg.reference.pixel)  # without one the fit asks for it, as for a new image
        # filled in by the window for that recording: they go when another file is chosen
        self._auto_refs = is_reference_of(cfg.data.white_reference, cfg.data.file)
        self.undo_crop_button.setEnabled(bool(self._crop))
        self.status.setText(f"Settings loaded from {path}. Press 'Load data' in tab 1.")

    def _open_guide(self):
        from qtpy.QtCore import QUrl
        from qtpy.QtGui import QDesktopServices

        path = find_guide()
        url = QUrl.fromLocalFile(str(path)) if path else QUrl(GUIDE_URL)
        if not QDesktopServices.openUrl(url):
            self._info(f"Could not open a web browser. The user guide is at {path or GUIDE_URL}")

    def _load_settings_dialog(self):
        f, _ = QFileDialog.getOpenFileName(self, "Load settings", "", "Settings (*.yaml *.yml)")
        if f:
            self.load_settings(f)

    def _save_settings_dialog(self):
        f, _ = QFileDialog.getSaveFileName(self, "Save settings", "spectrafit_settings.yaml", "Settings (*.yaml)")
        if f:
            try:
                self.gather_config().save(f)
                self.status.setText(f"Settings saved to {f}. Run them later with:  spectrafit run {Path(f).name}")
            except Exception as e:
                self._error("Settings", e)

    # ======================================================================== geometry layers
    def _start_shape_layer(self, name, mode, colour):
        if self.data is None:
            return self._info("Load the data first.")
        if name not in self.viewer.layers:
            self.viewer.add_shapes(name=name, edge_color=colour, face_color=[0, 0, 0, 0], edge_width=1.5, ndim=2)
        layer = self.viewer.layers[name]
        self._raise_overlays()
        self.viewer.layers.selection.active = layer
        layer.mode = mode
        self.status.setText(f"Draw in the '{name}' layer. Press Esc or choose the pan/zoom tool when done.")

    def _first_shape(self, name):
        if name not in self.viewer.layers or not len(self.viewer.layers[name].data):
            return None
        return np.asarray(self.viewer.layers[name].data[0])

    def _sync_geometry_layers(self):
        """Redraw reference pixel / regions from the original-pixel coordinates (e.g. after changing binning)."""
        if self.data is None:
            return
        if self._ref_confirmed:  # no cross until a reference pixel is chosen for this image
            r, c = self.data.to_working(self.ref_row.value(), self.ref_col.value())
            layer = self._get_points_layer()
            layer.events.data.disconnect(self._points_changed)
            layer.data = np.array([[np.floor(r), np.floor(c)]])
            layer.events.data.connect(self._points_changed)
        for name, polys in (("Reference region", [self._roi_original] if getattr(self, "_roi_original", None) else []),
                            ("Fit region", getattr(self, "_mask_polys_original", []) or [])):
            if polys and name not in self.viewer.layers:
                work = [np.array([self.data.to_working(p[0], p[1]) for p in poly]) for poly in polys]
                self.viewer.add_shapes(work, shape_type="polygon", name=name, edge_width=1.5, face_color=[0, 0, 0, 0],
                                       edge_color="orange" if name.startswith("Ref") else "lime")
        self._raise_overlays()

    def _raise_overlays(self):
        """Keep the reference pixel, regions and crop rectangle above all images (napari draws the last layer on top)."""
        layers = self.viewer.layers
        for name in OVERLAYS:
            if name in layers and layers.index(name) != len(layers) - 1:
                layers.move(layers.index(name), len(layers))

    # ======================================================================== layers & threads
    def _add_or_replace_image(self, name, data, **kw):
        if name in self.viewer.layers:
            self.viewer.layers.remove(name)
        layer = self.viewer.add_image(data, name=name, **kw)
        self._raise_overlays()
        return layer

    # ------------------------------------------------------------------ band slider
    def _band_axis(self) -> Optional[int]:
        """Viewer axis of the bands of the reflectance layer (its first axis; napari aligns trailing axes)."""
        if REFLECTANCE not in self.viewer.layers:
            return None
        ax = self.viewer.dims.ndim - self.viewer.layers[REFLECTANCE].ndim
        return ax if ax >= 0 else None

    def _on_dims_step(self, event=None):
        """Moving the band slider shows the reflectance at that band; the slider is labelled with its wavelength."""
        ax = self._band_axis()
        if ax is None:
            self._band_step = None
            return
        step = int(self.viewer.dims.current_step[ax])
        moved = self._band_step is not None and step != self._band_step
        self._band_step = step
        if moved and not self.viewer.grid.enabled:
            layers = self.viewer.layers
            layer = layers[REFLECTANCE]
            layer.visible = True
            if layers.index(layer) != len(layers) - 1:
                layers.move(layers.index(layer), len(layers))
            self._raise_overlays()
        wl = self.viewer.layers[REFLECTANCE].metadata.get("wavelengths")
        labels = list(self.viewer.dims.axis_labels)
        if wl is not None and 0 <= step < len(wl):
            labels[ax] = "λ " + f"{float(wl[step]):.1f}".rstrip("0").rstrip(".") + " nm"
        if self.viewer.layers[REFLECTANCE].ndim == 4:  # time series: bands, frames, rows, columns
            numbers = self.data.frame_numbers if self.data is not None else []
            frame = int(self.viewer.dims.current_step[ax + 1])
            renumbered = frame < len(numbers) and numbers[frame] != frame  # only part of the recording is loaded
            labels[ax + 1] = f"frame {numbers[frame]}" if renumbered else "frame"
        if tuple(labels) != tuple(self.viewer.dims.axis_labels):
            self.viewer.dims.axis_labels = labels

    def _remove_layers(self, prefix=None, names=None):
        for layer in list(self.viewer.layers):
            if (prefix and (layer.name.startswith(prefix) or
                            (prefix == "SpectraFit map: " and self._map_key(layer) is not None))) or (names and layer.name in names):
                self.viewer.layers.remove(layer)

    def _emit(self, frac, msg):
        self._signals.progress.emit(float(frac), str(msg))

    def _on_progress(self, frac, msg):
        self.progress.setValue(int(1000 * frac))
        self.status.setText(msg)

    def _run_in_thread(self, func, arg, on_done, label):
        from napari.qt.threading import create_worker

        if self._worker is not None:
            return self._info("Please wait until the current task has finished.")
        self.load_button.setEnabled(False)
        self.run_button.setEnabled(False)
        self.status.setText(f"{label}…")
        # Pass the error handler at creation: otherwise superqt adds its own handler that re-raises the error
        # in the window thread, which PyQt6 turns into a crash (or a duplicate napari error notification).
        worker = create_worker(func, arg, _connect={"errored": lambda e: self._closed or self._error(label, e)},
                               _start_thread=False)

        def finished():
            self._worker = None
            if self._closed:
                return
            self.load_button.setEnabled(True)
            self.run_button.setEnabled(True)
            self.stop_button.setEnabled(False)

        worker.returned.connect(lambda result: self._closed or on_done(result))
        worker.finished.connect(finished)
        self._worker = worker
        worker.start()

    # ======================================================================== misc
    def _limit_models(self, absolute: bool):
        """Without a reference only the δ-P1 reflectance model applies: select it and grey out the others. The model
        chosen before comes back with a reference, unless another choice was made since."""
        items = self.mode_combo.model()
        for i in range(self.mode_combo.count()):
            blocked = absolute and self.mode_combo.itemData(i) != DELTA_P1_MODEL
            items.item(i).setEnabled(not blocked)
            items.item(i).setToolTip("Needs a reference (tab 2): this model describes changes, not the absolute "
                                     "attenuation." if blocked else "")
        mode = self.mode_combo.currentData()
        if absolute and mode != DELTA_P1_MODEL:
            self._mode_with_reference = mode
            _set_combo_data(self.mode_combo, DELTA_P1_MODEL)
        elif not absolute:
            earlier, self._mode_with_reference = getattr(self, "_mode_with_reference", None), None
            if earlier is not None:
                _set_combo_data(self.mode_combo, earlier)

    def _update_visibility(self, *_):
        raw = self.kind_combo.currentData() == "raw"
        self.white_row.setEnabled(raw)
        self.dark_row.setEnabled(raw)
        self.wl_row.setVisible(self.wl_mode.currentData() == "startstep")
        t = self.ref_type.currentData()
        self._limit_models(t == "none")
        self.ref_pixel_box.setVisible(t == "pixel")
        self.ref_roi_box.setVisible(t == "roi")
        self.ref_file_box.setVisible(t == "file")
        ts = self.data is not None and self.data.n_frames > 1
        self.ref_frame_box.setVisible(t == "frame" or (ts and t in ("pixel", "roi")))
        self.ref_type.setToolTip({"none": "Fit the absolute attenuation −ln R (concentrations ≥ 0); "
                                          "only with the δ-P1 reflectance model",
                                  "pixel": "Changes relative to one pixel", "roi": "Changes relative to the mean of a region",
                                  "file": "Changes relative to a reflectance spectrum from a file",
                                  "frame": "Time series: each pixel compared with itself in earlier frame(s)"}.get(t, ""))
        for name, show in (("Reference pixel", t == "pixel"), ("Reference region", t == "roi")):
            if hasattr(self, "viewer") and name in self.viewer.layers:
                self.viewer.layers[name].visible = show
        mode = self.mode_combo.currentData()
        dp1_model = mode == DELTA_P1_MODEL
        self.fixed_b.setVisible(mode == "fixed_b")
        self.fixed_b_label.setVisible(mode == "fixed_b")
        for wdg in (self.dp1_fix_a, self.dp1_anchor_label):
            wdg.setVisible(dp1_model)
        for wdg in (self.dp1_held, self.dp1_held_label):
            wdg.setVisible(dp1_model or mode == LINEAR_SLOPE_MODEL)
        for wdg in (self.ref_offset_label, self.ref_offset_row, self.ref_offset, self.offset_max):
            wdg.setVisible(mode in REFERENCE_OFFSET_MODES and t != "none")
        self.refscat_box.setVisible(mode == "free_scattering" and t != "none")
        grid = self.refscat_method.currentData() == "grid"
        self.a0_row.setVisible(not grid)
        self.grid_row.setVisible(grid)
        self.grid_bin.setVisible(grid)
        self.grid_bin_label.setVisible(grid)
        hints = {
            "no_scattering": "ΔA = PL · M Δc. Fast and linear; ignores scattering changes.",
            "fixed_b": "ΔA = PL · M Δc + s·Δa·(λ/λ0)^−b with b fixed: only Δa is fitted. Linear and fast.",
            "free_scattering": "ΔA = PL · M Δc + s·[a(λ/λ0)^−b − a0(λ/λ0)^−b0]: a and b are fitted per pixel.",
            LINEAR_SLOPE_MODEL: "ΔA = PL · M Δc + Δb·μa·PL·ln(λ/λ0): the δ-P1 reflectance model for small changes, with "
                                "μs′ held at λ0 and the scattering slope b fitted. Linear and fast; choose the δ-P1 "
                                "pathlength below. Not for blood-rich pixels (vessels).",
            DELTA_P1_MODEL: "ΔA = A(μa, μs′) − A(reference): the δ-P1 diffuse reflectance of each pixel, with μa = Σ c·spectrum "
                            "and μs′ = a(λ/λ0)^−b. Non-linear; each pixel gets its own pathlength. The reference is "
                            "taken as baseline tissue (baselines in tab 4, tissue optics below).",
        }
        extra = "" if t != "none" else ("  No reference (tab 2): absolute A = −ln R, concentrations ≥ 0. The other "
                                        "models describe changes and need a reference.")
        self.model_hint.setText(hints[mode] + extra)
        pm = self.pl_mode.currentData()
        self.pl_box.setTitle("Tissue optics (the pathlength follows from the model)" if dp1_model else "Optical pathlength")
        self.pl_mode.setVisible(not dp1_model)
        self.pl_const.setVisible(pm == "constant" and not dp1_model)
        self.pl_const_label.setVisible(pm == "constant" and not dp1_model)
        self.pl_file_row.setVisible(pm == "table_file" and not dp1_model)
        self.pl_file_label.setVisible(pm == "table_file" and not dp1_model)
        self.tissue_row1.setVisible(dp1_model or pm in ("delta_p1", "jacques"))
        self.tissue_row2.setVisible(dp1_model or pm == "delta_p1")
        jac = pm == "jacques" and not dp1_model
        self.jacques_tissue.setVisible(jac)
        self.jacques_label.setVisible(jac)
        pl_hints = {
            "constant": "The same pathlength at every wavelength (1 cm = unitary pathlength).",
            "gray_matter_table": "Simulated (Monte Carlo) gray-matter curve, 450–950 nm, for about 85 % oxygen saturation "
                                 "and g = 0.85. It does not follow your baselines; the δ-P1 model does.",
            "table_file": "Your own curve: two columns, wavelength (nm) and pathlength (cm).",
            "delta_p1": "From baseline tissue optics: μa = Σ baseline·spectrum, μs′ = a(λ/500)^−b.",
            "jacques": "From baseline tissue optics with the Jacques model (μa and μs′ as for δ-P1). Each parameter set "
                       "was fitted for its own anisotropy and refractive index, so g and n are not used. 'blood vessel' "
                       "is meant for blood-like optics (μs′/μa ≈ 0.3–30).",
        }
        self.pl_hint.setText(
            "Baseline tissue: μs′ = a(λ/500 nm)^−b in cm⁻¹, anisotropy g and refractive index n. It is the reference "
            "tissue and every pixel's starting point; a is held there if ticked above. Each pixel's pathlength comes "
            "from its fitted μa and μs′." if dp1_model else pl_hints[pm])

    def _info(self, msg):
        self.status.setText(msg)

    def _error(self, where, e):
        self.stop_button.setEnabled(False)
        text = str(e) or e.__class__.__name__
        if e.__class__.__name__ == "Cancelled":
            self.status.setText("Stopped.")
            return
        import logging

        logging.getLogger(__name__).error("%s failed", where, exc_info=(type(e), e, e.__traceback__))
        self.status.setText(f"{where}: {text}")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(f"SpectraFit — {where}")
        box.setText(text)
        box.setDetailedText("".join(traceback.format_exception(type(e), e, e.__traceback__)))
        box.show()


def _parse_names(text: str) -> List[str]:
    """'water, fat' → ['water', 'fat'] (commas or semicolons separate names)."""
    return [t.strip() for t in text.replace(";", ",").split(",") if t.strip()]


def _parse_intervals(text: str):
    """'600-610, 700' → [[600, 610], [700, 700]] (nm)."""
    out = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:nm)?\s*(?:[-–]\s*(\d+(?:\.\d+)?)\s*(?:nm)?)?", part)
        ends = [float(v) for v in m.groups() if v is not None] if m else []
        if not ends or min(ends) < 100:
            raise ValueError(f"'Leave out' (tab 3): '{part}' is not a wavelength range. Write ranges like this: "
                             "600-610, 700-705.")
        out.append([ends[0], ends[-1]])
    return out


def _parse_frames(text: str) -> Optional[List[int]]:
    """'0-49' → [0, 50], '0-49:2' → [0, 50, 2], '' → None. The last frame is included, as everywhere in the window;
    the settings file stores [start, stop) as Python does."""
    if not text.strip():
        return None
    m = re.fullmatch(r"\s*(\d+)\s*(?:[-–]\s*(\d+)\s*)?(?::\s*(\d+)\s*)?", text)
    first, last, step = (int(v) if v else None for v in m.groups()) if m else (None, None, None)
    if first is None or (last is not None and last < first) or step == 0:
        raise ValueError(f"'Time frames' (tab 1): '{text.strip()}' is not understood. Write the first and the last frame, "
                         "for example 0-49, or 0-49:2 for every second one.")
    return [first, (first if last is None else last) + 1] + ([step] if step else [])


def _format_frames(frames: Optional[List[int]]) -> str:
    if not frames:
        return ""
    if len(frames) == 1:
        return str(frames[0])
    return f"{frames[0]}-{frames[1] - 1}" + (f":{frames[2]}" if len(frames) > 2 and frames[2] != 1 else "")
