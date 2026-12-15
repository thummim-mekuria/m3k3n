"""3D Scatter Viewer — Qt + PyVista (GPU-accelerated) rewrite.

Loads NumPy (.npy/.npz) and FITS (.fits/.fit/.fts) files and displays the
data as an interactive 3D scatter plot, rendered by VTK (via PyVista)
instead of matplotlib's software rasterizer: rotate by left-drag, zoom with
the scroll wheel, pan with a middle/right-drag.

Run with:  python3 app.py [optional/path/to/file]
"""

import colorsys
import os
import sys

os.environ.setdefault("QT_API", "pyside6")  # this machine also has PyQt5 installed;
# pyvistaqt/pyvista pick a Qt binding via qtpy, which would otherwise find that
# first and mix it with the PySide6 widgets below, crashing on construction.

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6 import QtCore, QtWidgets

import data_io
import dust3d_overlay

COLORMAPS = ["magma_r", "magma", "viridis", "plasma", "Greys", "rainbow", "cividis", "coolwarm"]
DEFAULT_VIEW = dict(elev=30.0, azim=-60.0, roll=0.0)
DEFAULT_AXIS_SCALE = dict(x=1.0, y=1.0, z=0.07)  # z is commonly a distance axis spanning far more units than x/y
MIN_ALPHA = 0.15  # fully-transparent low-density points would make sparse structure invisible
POINT_SIZE = 4.4  # screen pixels, for the (non-"show all voxels") point-cloud mode
N99_POINT_SIZE = POINT_SIZE + 4  # drawn bigger than ordinary points so the n > n_99 overlay stands out
N99_PERCENTILE = 99.0
RANGE_SLIDER_STEPS = 1000
REDRAW_DEBOUNCE_MS = 50  # coalesce a slider drag's flood of value changes into one redraw
PAN_RANGE_STEPS = 1000  # pan scrollbars: 0 = full left/up, middle = centered, max = full right/down


def _spherical_camera(center, distance, elev, azim, roll):
    """Camera (position, up) for elev/azim/roll in degrees, matching the
    convention of matplotlib's Axes3D.view_init, at `distance` from `center`.

    VTK's own camera rotations (azimuth()/elevation()/roll()) are relative
    nudges, not absolute angles, so an absolute "set to exactly this angle"
    control has to be built from the angle's own position + up-vector math.
    """
    e, a, r = np.radians([elev, azim, roll])
    direction = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    position = np.asarray(center, dtype=float) + direction * distance

    forward = -direction
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(forward, world_up)) > 0.999:
        world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up = up / np.linalg.norm(up)
    up = up * np.cos(r) + right * np.sin(r)  # roll: rotate up around the forward axis
    return tuple(position), tuple(up)


class ScatterViewerApp(QtWidgets.QMainWindow):
    def __init__(self, initial_path=None):
        super().__init__()
        self.setWindowTitle("3D Scatter Viewer")
        self.resize(1300, 900)

        self.stats = None
        self.points = None  # (x, y, z)
        self.values = None  # per-point scalar used for color, or None to fall back to z
        self.current_path = None
        self.current_cube_name = None
        self.multi_cube_names = None  # set when current_path is a named-cube .npz
        self._suspend_redraw = False
        self._last_cyl_meshes = None
        self._moment_dialog = None
        self._rotate_dial_last = 0  # last QDial value seen, to turn its ticks into a delta angle
        self._cylinder_frame_cache = None  # (origin, basis) set by on_cylinder_coords_toggle

        # The cylinder-overlay surface/spine actors are expensive to (re)compute
        # (disk I/O in dust3d_overlay) and only ever change with the cloud, the
        # show/hide toggle, or the cylinder-coordinates frame -- never with a
        # colormap or crop tweak -- so they're rebuilt only when this key changes,
        # not on every redraw(). _cyl_overlay_cache holds the raw (pre-transform,
        # index-space) geometry, keyed on cloud name alone, separately from
        # _cyl_overlay_added_key (what's currently actually in the scene).
        self._cyl_overlay_cache = {"key": None, "meshes": None, "spine": None}
        self._cyl_overlay_added_key = None
        self._cyl_actor_names = []

        self._redraw_timer = QtCore.QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.timeout.connect(self.redraw)

        # Full (uncropped) per-axis data extent, set by _init_range_controls();
        # used for marker/cube-glyph sizing and the default camera frame.
        self.data_ranges = {}
        self._color_bounds = (0.0, 1.0)

        # Persistent camera state: carries the user's current zoom/pan across
        # ordinary redraws (colormap change, toggles), and is only reset
        # explicitly by reset_view() / loading a new file / fitting to the
        # cylinder overlay.
        self._cam_center = None
        self._cam_distance = None

        self._build_ui()

        if initial_path:
            # Deferred until the window (and its GL surface) is actually shown:
            # loading immediately here would do the first render on a hidden
            # widget, before the GL context exists, so nothing would appear.
            QtCore.QTimer.singleShot(0, lambda: self.load_file(initial_path))

    # ---------------------------------------------------------- UI setup
    def _build_ui(self):
        toolbar = self.addToolBar("Main")
        toolbar.addAction("Open File…", self.open_file_dialog)
        toolbar.addAction("Reload File", self.reload_file)
        toolbar.addAction("Change Cube…", self.change_cube)
        toolbar.addAction("Reset View", self.reset_view)
        toolbar.addAction("Export PNG…", self.export_png)
        toolbar.addAction("Zeroth Moment Map…", self.make_moment_map)

        toolbar.addWidget(QtWidgets.QLabel("  Colormap:"))
        self.colormap_box = QtWidgets.QComboBox()
        self.colormap_box.addItems(COLORMAPS)
        self.colormap_box.currentTextChanged.connect(self.redraw)
        toolbar.addWidget(self.colormap_box)

        self.show_all_check = QtWidgets.QCheckBox("Show all voxels above threshold")
        self.show_all_check.toggled.connect(self.on_show_all_toggle)
        toolbar.addWidget(self.show_all_check)

        self.highlight_n99_check = QtWidgets.QCheckBox("Highlight n > n_99 (black)")
        self.highlight_n99_check.toggled.connect(self.redraw)
        toolbar.addWidget(self.highlight_n99_check)

        self.show_cylinder_check = QtWidgets.QCheckBox("Draw cylinder surface (dust_3d)")
        self.show_cylinder_check.toggled.connect(self.on_show_cylinder_toggle)
        toolbar.addWidget(self.show_cylinder_check)

        self.cylinder_coords_check = QtWidgets.QCheckBox("Cylinder coordinates (dust_3d)")
        self.cylinder_coords_check.toggled.connect(self.on_cylinder_coords_toggle)
        toolbar.addWidget(self.cylinder_coords_check)

        toolbar.addAction("Refresh Cylinder Fit", self.refresh_cylinder_fit)

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QHBoxLayout(central)

        self.plotter = QtInteractor(central)

        # A horizontal scrollbar above and a vertical one beside the 3D view,
        # for panning the whole scene by dragging rather than right/middle-
        # mouse-drag -- both just nudge the camera (see _on_pan_change), so
        # they're cheap and update live while dragging.
        viewer_box = QtWidgets.QWidget()
        viewer_grid = QtWidgets.QGridLayout(viewer_box)
        viewer_grid.setContentsMargins(0, 0, 0, 0)
        viewer_grid.setSpacing(0)

        self.pan_x_scroll = QtWidgets.QScrollBar(QtCore.Qt.Horizontal)
        self.pan_y_scroll = QtWidgets.QScrollBar(QtCore.Qt.Vertical)
        for bar in (self.pan_x_scroll, self.pan_y_scroll):
            bar.setRange(0, PAN_RANGE_STEPS)
            bar.setPageStep(PAN_RANGE_STEPS // 5)
            bar.setValue(PAN_RANGE_STEPS // 2)
        self.pan_x_scroll.valueChanged.connect(self._on_pan_change)
        self.pan_y_scroll.valueChanged.connect(self._on_pan_change)

        viewer_grid.addWidget(self.pan_x_scroll, 0, 0)
        viewer_grid.addWidget(self.plotter.interactor, 1, 0)
        viewer_grid.addWidget(self.pan_y_scroll, 1, 1)
        layout.addWidget(viewer_box, stretch=1)

        side = QtWidgets.QWidget()
        side.setFixedWidth(300)
        side_layout = QtWidgets.QVBoxLayout(side)
        layout.addWidget(side)

        side_layout.addWidget(self._bold_label("Stats"))
        self.stats_label = QtWidgets.QLabel("No data loaded.")
        self.stats_label.setWordWrap(True)
        side_layout.addWidget(self.stats_label)

        side_layout.addWidget(self._hline())
        side_layout.addWidget(self._bold_label("Interaction"))
        side_layout.addWidget(QtWidgets.QLabel(
            "Left-drag: rotate\n"
            "Scroll wheel: zoom\n"
            "Right/middle-drag: pan\n"
            "Reset View: default camera"
        ))

        side_layout.addWidget(self._hline())
        side_layout.addWidget(self._bold_label("View (rotate / tilt)"))
        self.view_sliders = {}
        self.view_labels = {}
        self._add_view_slider(side_layout, "elev", "Elevation (tilt)", -90, 90, DEFAULT_VIEW["elev"])
        self._add_view_slider(side_layout, "azim", "Azimuth (rotate)", -180, 180, DEFAULT_VIEW["azim"])
        self._add_view_slider(side_layout, "roll", "Roll", -180, 180, DEFAULT_VIEW["roll"])

        side_layout.addWidget(QtWidgets.QLabel("Rotate (dial)"))
        # A circular knob that rolls the view in the screen plane -- around
        # whatever direction the camera currently faces, not the world
        # z-axis the azimuth slider turns around -- so it works the same way
        # regardless of how the view got there, including a mouse-drag that
        # never touched the sliders (see _on_rotate_dial_change).
        self.rotate_dial = QtWidgets.QDial()
        self.rotate_dial.setRange(-180, 180)
        self.rotate_dial.setWrapping(True)
        self.rotate_dial.setNotchesVisible(True)
        self.rotate_dial.setValue(0)
        self.rotate_dial.valueChanged.connect(self._on_rotate_dial_change)
        side_layout.addWidget(self.rotate_dial)

        side_layout.addWidget(QtWidgets.QLabel("Zoom"))
        row = QtWidgets.QHBoxLayout()
        self.zoom_spin = QtWidgets.QDoubleSpinBox()
        self.zoom_spin.setRange(0.05, 50.0)
        self.zoom_spin.setDecimals(2)
        self.zoom_spin.setSingleStep(0.1)
        self.zoom_spin.setValue(1.0)
        self.zoom_spin.valueChanged.connect(self._on_zoom_change)
        row.addWidget(self.zoom_spin)
        side_layout.addLayout(row)

        side_layout.addWidget(self._hline())
        side_layout.addWidget(self._bold_label("Colormap stretch"))
        self.range_sliders = {}
        self.range_labels = {}
        self._add_range_slider(side_layout, "color_min", "Color min")
        self._add_range_slider(side_layout, "color_max", "Color max")

        reset_range_btn = QtWidgets.QPushButton("Reset Color Stretch")
        reset_range_btn.clicked.connect(self.reset_ranges)
        side_layout.addWidget(reset_range_btn)

        side_layout.addWidget(self._hline())
        side_layout.addWidget(self._bold_label("Axis range (crop)"))
        self.crop_spins = {}
        for axis in ("x", "y", "z"):
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel(f"{axis}:"))
            row.addWidget(self._add_crop_spin(axis, "min"))
            row.addWidget(QtWidgets.QLabel("to"))
            row.addWidget(self._add_crop_spin(axis, "max"))
            side_layout.addLayout(row)

        reset_crop_btn = QtWidgets.QPushButton("Reset Axis Range")
        reset_crop_btn.clicked.connect(self.reset_axis_range)
        side_layout.addWidget(reset_crop_btn)

        side_layout.addWidget(self._hline())
        side_layout.addWidget(self._bold_label("Axis scale (stretch each axis)"))
        self.scale_spins = {}
        for axis in ("x", "y", "z"):
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel(f"{axis} scale"))
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(0.01, 1000.0)
            spin.setDecimals(2)
            spin.setSingleStep(0.1)
            spin.setValue(DEFAULT_AXIS_SCALE[axis])
            spin.valueChanged.connect(self._on_axis_scale_change)
            row.addWidget(spin)
            side_layout.addLayout(row)
            self.scale_spins[axis] = spin

        reset_scale_btn = QtWidgets.QPushButton("Reset Axis Scale")
        reset_scale_btn.clicked.connect(self.reset_axis_scale)
        side_layout.addWidget(reset_scale_btn)

        side_layout.addStretch(1)

    @staticmethod
    def _bold_label(text):
        lbl = QtWidgets.QLabel(text)
        font = lbl.font()
        font.setBold(True)
        font.setPointSize(12)
        lbl.setFont(font)
        return lbl

    @staticmethod
    def _hline():
        line = QtWidgets.QFrame()
        line.setFrameShape(QtWidgets.QFrame.Shape.HLine)
        line.setFrameShadow(QtWidgets.QFrame.Shadow.Sunken)
        return line

    def _add_view_slider(self, layout, key, label, lo, hi, default):
        layout.addWidget(QtWidgets.QLabel(label))
        row = QtWidgets.QHBoxLayout()
        slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        slider.setRange(int(lo), int(hi))
        slider.setValue(int(default))
        value_lbl = QtWidgets.QLabel(f"{default:.0f}")
        slider.valueChanged.connect(lambda v, k=key, lbl=value_lbl: self._on_view_change(k, v, lbl))
        row.addWidget(slider)
        row.addWidget(value_lbl)
        layout.addLayout(row)
        self.view_sliders[key] = slider
        self.view_labels[key] = value_lbl

    def _add_range_slider(self, layout, key, label):
        layout.addWidget(QtWidgets.QLabel(label))
        row = QtWidgets.QHBoxLayout()
        slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        slider.setRange(0, RANGE_SLIDER_STEPS)
        value_lbl = QtWidgets.QLabel("0")
        slider.valueChanged.connect(lambda v, k=key, lbl=value_lbl: self._on_range_change(k, lbl))
        row.addWidget(slider)
        row.addWidget(value_lbl)
        layout.addLayout(row)
        self.range_sliders[key] = slider
        self.range_labels[key] = value_lbl

    def _add_crop_spin(self, axis, bound):
        key = f"{axis}_{bound}"
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(-1e12, 1e12)
        spin.setDecimals(4)
        spin.setSingleStep(1.0)
        spin.valueChanged.connect(lambda _v, k=key: self._on_crop_change(k))
        self.crop_spins[key] = spin
        return spin

    # --------------------------------------------------- colormap stretch
    def _range_slider_to_value(self, key):
        lo, hi = self._color_bounds
        frac = self.range_sliders[key].value() / RANGE_SLIDER_STEPS
        return lo + frac * (hi - lo)

    def _value_to_range_slider(self, value):
        lo, hi = self._color_bounds
        frac = 0.0 if hi <= lo else (value - lo) / (hi - lo)
        return int(round(np.clip(frac, 0.0, 1.0) * RANGE_SLIDER_STEPS))

    def _on_range_change(self, key, label):
        if self._suspend_redraw:
            return
        val = self._range_slider_to_value(key)
        label.setText(f"{val:.4g}")
        # keep each axis's min slider from crossing above its own max (and vice versa)
        other = "color_max" if key == "color_min" else "color_min"
        other_val = self._range_slider_to_value(other)
        if (key == "color_min" and val > other_val) or (key == "color_max" and val < other_val):
            self.range_sliders[other].blockSignals(True)
            self.range_sliders[other].setValue(self.range_sliders[key].value())
            self.range_labels[other].setText(label.text())
            self.range_sliders[other].blockSignals(False)
        self._schedule_redraw()

    def _init_range_controls(self):
        """Record the active x/y/z extent -- index-space, or the fitted
        cylinder's own frame when that's toggled on -- for the default
        camera frame and voxel-glyph sizing, and reset the color-stretch
        sliders to its full range."""
        x, y, z = self._active_xyz()
        color_values = self.values if self.values is not None else z
        self.data_ranges = {
            "x": (float(x.min()), float(x.max())),
            "y": (float(y.min()), float(y.max())),
            "z": (float(z.min()), float(z.max())),
        }
        lo, hi = float(color_values.min()), float(color_values.max())
        self._color_bounds = (lo, hi)
        self._suspend_redraw = True
        for key in ("color_min", "color_max"):
            val = lo if key == "color_min" else hi
            self.range_sliders[key].setValue(self._value_to_range_slider(val))
            self.range_labels[key].setText(f"{val:.4g}")
        self._suspend_redraw = False
        self._reset_crop_spins()

    def reset_ranges(self):
        if self.points is None:
            return
        self._init_range_controls()
        self.redraw()

    # ------------------------------------------------------- axis range crop
    def _on_crop_change(self, key):
        if self._suspend_redraw:
            return
        axis, bound = key.rsplit("_", 1)
        other_bound = "max" if bound == "min" else "min"
        other_key = f"{axis}_{other_bound}"
        val = self.crop_spins[key].value()
        other_val = self.crop_spins[other_key].value()
        # keep each axis's min from crossing above its own max (and vice versa)
        if (bound == "min" and val > other_val) or (bound == "max" and val < other_val):
            self.crop_spins[other_key].blockSignals(True)
            self.crop_spins[other_key].setValue(val)
            self.crop_spins[other_key].blockSignals(False)
        self._schedule_redraw()

    def _reset_crop_spins(self):
        self._suspend_redraw = True
        for axis in ("x", "y", "z"):
            lo, hi = self.data_ranges[axis]
            self.crop_spins[f"{axis}_min"].setValue(lo)
            self.crop_spins[f"{axis}_max"].setValue(hi)
        self._suspend_redraw = False

    def reset_axis_range(self):
        if self.points is None:
            return
        self._reset_crop_spins()
        self.redraw()

    def _crop_mask(self, x, y, z):
        mask = np.ones(len(x), dtype=bool)
        for axis, vals in (("x", x), ("y", y), ("z", z)):
            lo = self.crop_spins[f"{axis}_min"].value()
            hi = self.crop_spins[f"{axis}_max"].value()
            mask &= (vals >= lo) & (vals <= hi)
        return mask

    # --------------------------------------------------- axis pixel scaling
    def _scaled_axes_bounds(self):
        """(bounds, axes_ranges) for show_bounds: the *currently cropped*
        extent (the axis-range spinboxes, not the full data_ranges -- so the
        drawn box shrinks to match a crop instead of leaving empty space past
        it), scaled by the current per-axis sliders (so the box's physical
        size matches the stretched/squashed points), paired with the
        *un*scaled extent (so the printed tick values stay the real data
        values).

        Needed because vtkCubeAxesActor.SetScale() -- what the renderer's
        set_scale() would otherwise use to stretch it like any other actor
        -- has no visual effect: its box geometry is rebuilt from its own
        Bounds property every time, not from its inherited actor transform.
        """
        sx = self.scale_spins["x"].value()
        sy = self.scale_spins["y"].value()
        sz = self.scale_spins["z"].value()
        crop = {a: (self.crop_spins[f"{a}_min"].value(), self.crop_spins[f"{a}_max"].value())
                for a in ("x", "y", "z")}
        scaled = (
            crop["x"][0] * sx, crop["x"][1] * sx,
            crop["y"][0] * sy, crop["y"][1] * sy,
            crop["z"][0] * sz, crop["z"][1] * sz,
        )
        original = (*crop["x"], *crop["y"], *crop["z"])
        return scaled, original

    def _update_axes_box(self):
        if self.points is None:
            return
        scaled, original = self._scaled_axes_bounds()
        if self._cylinder_frame_cache is None:
            xtitle, ytitle, ztitle = "x", "y", "z"
        else:
            xtitle, ytitle, ztitle = "e1 (cross-section)", "e2 (cross-section)", "height (along spine)"
        self.plotter.show_bounds(
            bounds=scaled, axes_ranges=original,
            xtitle=xtitle, ytitle=ytitle, ztitle=ztitle, grid=False, location="outer", color="gray",
        )

    def _on_axis_scale_change(self, _value):
        if self._suspend_redraw:
            return
        self.plotter.set_scale(
            xscale=self.scale_spins["x"].value(),
            yscale=self.scale_spins["y"].value(),
            zscale=self.scale_spins["z"].value(),
            reset_camera=False,
        )
        self._update_axes_box()
        # Unlike a cosmetic redraw (colormap, toggles), this changes the
        # scene's actual physical size, so the old camera distance/center no
        # longer frames it right -- refit, same as reset_view() does on load,
        # but keep whatever zoom level the user has dialed in.
        zoom = self.zoom_spin.value()
        self._apply_camera(center=self._bbox_center(), distance=self._default_distance() / max(zoom, 1e-6))

    def _default_axis_scale(self):
        """DEFAULT_AXIS_SCALE's z=0.07 squash assumes "z" is index space's
        distance axis -- once cylinder coordinates are on, "z" means the
        cylinder's own height instead, which that same squash would flatten
        just as badly, so don't carry it over into that frame."""
        if self._cylinder_frame_cache is None:
            return DEFAULT_AXIS_SCALE
        return dict(x=1.0, y=1.0, z=1.0)

    def reset_axis_scale(self):
        default = self._default_axis_scale()
        self._suspend_redraw = True
        for axis in ("x", "y", "z"):
            self.scale_spins[axis].setValue(default[axis])
        self._suspend_redraw = False
        self.plotter.set_scale(xscale=default["x"], yscale=default["y"], zscale=default["z"], reset_camera=False)
        self._update_axes_box()
        if self.points is not None:
            zoom = self.zoom_spin.value()
            self._apply_camera(center=self._bbox_center(), distance=self._default_distance() / max(zoom, 1e-6))

    # ---------------------------------------------------------- actions
    def open_file_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open data file",
            "",
            "All supported (*.npy *.npz *.fits *.fit *.fts);;"
            "NumPy files (*.npy *.npz);;FITS files (*.fits *.fit *.fts);;All files (*)",
        )
        if path:
            self.load_file(path)

    def _ask_select_cube(self, names):
        choice, ok = QtWidgets.QInputDialog.getItem(
            self, "Select cloud / cube", "Choose a cube to load:", names, 0, False
        )
        return choice if ok else None

    def load_file(self, path, cube_name=None):
        is_npz = str(path).lower().endswith(".npz")
        kwargs = {"cube_name": cube_name} if is_npz else {}
        if self.show_all_check.isChecked():
            kwargs["max_points"] = None
        try:
            x, y, z, values, stats = data_io.load_file(path, **kwargs)
        except data_io.MultiCubeArchive as exc:
            choice = self._ask_select_cube(exc.names)
            if choice is None:
                return
            self.multi_cube_names = exc.names
            self.current_path = path
            return self.load_file(path, cube_name=choice)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Could not load file", f"{path}\n\n{exc}")
            return

        self.points = (x, y, z)
        self.values = values
        self.stats = stats
        self.current_path = path
        self.current_cube_name = cube_name
        self.multi_cube_names = data_io.list_npz_cubes(path) if is_npz else None
        self.stats_label.setText(str(stats))
        title = f"3D Scatter Viewer — {path}"
        if cube_name:
            title += f"  [{cube_name}]"
        self.setWindowTitle(title)
        self._cam_center = None
        self._cam_distance = None
        self._cylinder_frame_cache = None  # belonged to the previous cube, if any
        # redraw() no longer wipes the scene itself (see _update_cyl_overlay_actors),
        # so a brand new file needs one explicit clear; its cached overlay geometry
        # and "what's currently in the scene" key belonged to the old cube too.
        self.plotter.clear_actors()
        self._cyl_overlay_cache = {"key": None, "meshes": None, "spine": None}
        self._cyl_overlay_added_key = None
        self._cyl_actor_names = []
        self._suspend_redraw = True
        self.cylinder_coords_check.setChecked(False)
        self._suspend_redraw = False
        self._init_range_controls()
        self.reset_axis_scale()
        self.reset_view()

    def on_show_all_toggle(self, _checked):
        if self.current_path:
            self.load_file(self.current_path, cube_name=self.current_cube_name)

    def reload_file(self):
        """Re-read the current file from disk -- e.g. after it was
        regenerated or overwritten -- keeping the same cube selection."""
        if not self.current_path:
            QtWidgets.QMessageBox.information(self, "No file loaded", "Open a file first.")
            return
        self.load_file(self.current_path, cube_name=self.current_cube_name)

    def change_cube(self):
        if not self.current_path:
            QtWidgets.QMessageBox.information(self, "No file loaded", "Open a file first.")
            return
        names = self.multi_cube_names
        if names is None and str(self.current_path).lower().endswith(".npz"):
            names = data_io.list_npz_cubes(self.current_path)
        if not names:
            QtWidgets.QMessageBox.information(
                self, "Not a multi-cube file", "The current file doesn't contain multiple named cubes."
            )
            return
        self.multi_cube_names = names
        choice = self._ask_select_cube(names)
        if choice is not None:
            self.load_file(self.current_path, cube_name=choice)

    # ---------------------------------------------------------- camera
    def _axis_scale(self):
        return np.array([self.scale_spins[a].value() for a in ("x", "y", "z")])

    def _bbox_center(self):
        unscaled = np.array([0.5 * (self.data_ranges[a][0] + self.data_ranges[a][1]) for a in ("x", "y", "z")])
        return unscaled * self._axis_scale()  # actors are rendered in scaled world space

    def _default_distance(self):
        spans = np.array([self.data_ranges[a][1] - self.data_ranges[a][0] for a in ("x", "y", "z")])
        spans = spans * self._axis_scale()
        return max(float(np.linalg.norm(spans)), 1.0) * 1.5

    def _apply_camera(self, center=None, distance=None, reorient=False):
        """(Re)place the camera at the given/current center and distance.

        With no center/distance override, keeps whatever the camera is
        already at (so e.g. a pan nudge doesn't undo the user's own mouse
        zoom), falling back to the full data bounding box the first time a
        file is loaded.

        `reorient=True` points the camera at the elev/azim/roll sliders'
        angles -- for an intentional rotation change (dragging those
        sliders) or an explicit view reset. Otherwise (the default) the
        camera's own current direction/up are kept as they are: a mouse
        left-drag rotates by moving the camera directly, through VTK's own
        interactor, without ever touching those sliders, so re-deriving the
        angle from them on every pan/zoom/rescale would silently snap a
        mouse-applied rotation back to the sliders' stale values.
        """
        if self.points is None:
            return
        cam = self.plotter.camera
        if center is not None:
            self._cam_center = np.asarray(center, dtype=float)
        elif self._cam_center is None:
            self._cam_center = self._bbox_center()
        else:
            live_center = np.array(cam.focal_point)
            if np.all(np.isfinite(live_center)):
                self._cam_center = live_center
        if distance is not None:
            self._cam_distance = distance
        elif self._cam_distance is None:
            self._cam_distance = self._default_distance()
        else:
            live_distance = float(np.linalg.norm(np.array(cam.position) - np.array(cam.focal_point)))
            if live_distance > 1e-6:
                self._cam_distance = live_distance

        if reorient:
            position, up = _spherical_camera(
                self._cam_center,
                self._cam_distance,
                self.view_sliders["elev"].value(),
                self.view_sliders["azim"].value(),
                self.view_sliders["roll"].value(),
            )
            cam.position = position
            cam.focal_point = tuple(self._cam_center)
            cam.up = up
        else:
            live_dir = np.array(cam.position) - np.array(cam.focal_point)
            norm = np.linalg.norm(live_dir)
            direction = live_dir / norm if norm > 1e-9 else np.array([0.0, -1.0, 0.0])
            cam.position = tuple(self._cam_center + direction * self._cam_distance)
            cam.focal_point = tuple(self._cam_center)
            # cam.up is left untouched -- whatever orientation it's already at
        self.plotter.render()

    def _on_view_change(self, key, value, label):
        label.setText(f"{value:.0f}")
        if self._suspend_redraw:
            return
        self._apply_camera(reorient=True)

    def _on_rotate_dial_change(self, value):
        """Roll the live camera, in screen space, by however far the dial has
        turned since last time -- not through the azim/elev/roll sliders, so
        it rotates around whatever axis the view currently faces (including
        one reached by mouse-drag, which never touches those sliders -- see
        _apply_camera's `reorient` docstring), rather than around the world
        z-axis the azimuth slider uses."""
        delta = value - self._rotate_dial_last
        # The dial wraps at +-180, so a jump bigger than that is the wrap
        # itself (e.g. 179 -> -179), not the knob actually spinning ~360 deg.
        if delta > 180:
            delta -= 360
        elif delta < -180:
            delta += 360
        self._rotate_dial_last = value
        if delta == 0 or self._suspend_redraw or self.points is None:
            return
        cam = self.plotter.camera
        right, up = self._camera_right_up()
        r = np.radians(delta)
        new_up = up * np.cos(r) + right * np.sin(r)
        cam.up = tuple(new_up / np.linalg.norm(new_up))
        self.plotter.render()

    def _on_zoom_change(self, value):
        if self._suspend_redraw or self.points is None:
            return
        self._apply_camera(distance=self._default_distance() / max(value, 1e-6))

    def _camera_right_up(self):
        """The current view's screen-space (right, up) unit vectors, read
        from the live camera -- not the elev/azim/roll sliders, which go
        stale the moment the view is rotated by mouse-drag (that moves the
        camera directly, through VTK's own interactor, without ever
        touching those sliders -- see _apply_camera's `reorient` docstring)
        -- so panning always follows whatever orientation is actually on
        screen right now, not whatever the sliders last said."""
        cam = self.plotter.camera
        forward = np.array(cam.focal_point) - np.array(cam.position)
        norm = np.linalg.norm(forward)
        forward = forward / norm if norm > 1e-9 else np.array([0.0, 1.0, 0.0])
        up = np.array(cam.up)
        right = np.cross(forward, up)
        rnorm = np.linalg.norm(right)
        right = right / rnorm if rnorm > 1e-9 else np.array([1.0, 0.0, 0.0])
        up = np.cross(right, forward)  # re-orthogonalize against forward/right
        up /= np.linalg.norm(up)
        return right, up

    def _on_pan_change(self, _value=None):
        """Shift the camera (and its focal point together, so the view
        direction doesn't change) left/right and up/down on screen, by an
        amount set by the pan scrollbars' position relative to their own
        middle -- not a running mouse-drag total, so re-centering a
        scrollbar always undoes exactly its own shift."""
        if self._suspend_redraw or self.points is None:
            return
        mid = PAN_RANGE_STEPS / 2.0
        frac_x = (self.pan_x_scroll.value() - mid) / mid
        frac_y = -(self.pan_y_scroll.value() - mid) / mid  # scrollbar down -> view shifts down
        right, up = self._camera_right_up()
        span = self._default_distance() / 1.5  # back out _default_distance()'s own 1.5x pad
        offset = right * frac_x * span + up * frac_y * span
        self._apply_camera(center=self._bbox_center() + offset)

    def reset_view(self):
        if self.points is None:
            return
        self._suspend_redraw = True
        self.pan_x_scroll.setValue(PAN_RANGE_STEPS // 2)
        self.pan_y_scroll.setValue(PAN_RANGE_STEPS // 2)
        for key, val in DEFAULT_VIEW.items():
            self.view_sliders[key].setValue(int(val))
            self.view_labels[key].setText(f"{val:.0f}")
        self.zoom_spin.setValue(1.0)
        self.rotate_dial.setValue(0)
        self._rotate_dial_last = 0
        self._suspend_redraw = False
        self.redraw()
        self._apply_camera(center=self._bbox_center(), distance=self._default_distance(), reorient=True)

    def _fit_camera_to(self, ranges):
        # `ranges` is in raw (unscaled) data units, same as self.data_ranges --
        # but actors render in scaled world space (see _bbox_center /
        # _default_distance), so center/distance need the same axis-scale
        # factor or the camera ends up aimed at the wrong point, at the
        # wrong distance, whenever any axis scale isn't 1.0 (the default).
        scale = self._axis_scale()
        center = np.array([0.5 * (ranges[a][0] + ranges[a][1]) for a in ("x", "y", "z")]) * scale
        spans = np.array([ranges[a][1] - ranges[a][0] for a in ("x", "y", "z")]) * scale
        distance = max(float(np.linalg.norm(spans)), 1.0) * 1.5
        self._suspend_redraw = True
        # Reflect the fitted distance in the zoom spinbox's own "multiple of
        # _default_distance()" convention (see _on_zoom_change), not a bare
        # 1.0 -- otherwise nudging zoom right after this jumps the camera
        # back out to the full data extent instead of adjusting from here.
        self.zoom_spin.setValue(float(np.clip(self._default_distance() / max(distance, 1e-6), 0.05, 50.0)))
        self._suspend_redraw = False
        self._apply_camera(center=center, distance=distance)

    # ---------------------------------------------------------- drawing
    def _schedule_redraw(self):
        """Coalesce rapid-fire slider drags into one redraw() REDRAW_DEBOUNCE_MS
        after the last change, instead of rebuilding the scene on every tick."""
        self._redraw_timer.start(REDRAW_DEBOUNCE_MS)

    def redraw(self):
        if self.points is None:
            return
        x, y, z = self._active_xyz()
        color_values = self.values if self.values is not None else z

        vmin, vmax = self._range_slider_to_value("color_min"), self._range_slider_to_value("color_max")
        if vmax <= vmin:
            vmin, vmax = self._color_bounds
        span = max(vmax - vmin, 1e-12)
        normed = np.clip((color_values - vmin) / span, 0.0, 1.0)
        alpha = MIN_ALPHA + (1 - MIN_ALPHA) * normed

        crop_mask = self._crop_mask(x, y, z)
        x, y, z = x[crop_mask], y[crop_mask], z[crop_mask]
        color_values, alpha = color_values[crop_mask], alpha[crop_mask]

        # The touching-cube glyph assumes 1-unit-apart index-space voxels,
        # which no longer holds once points are rotated into the cylinder's
        # own frame -- fall back to plain points there.
        touching = self.show_all_check.isChecked() and self._cylinder_frame_cache is None

        self._update_cyl_overlay_actors()

        try:
            self.plotter.remove_scalar_bar()
        except Exception:
            pass

        cloud = pv.PolyData(np.column_stack([x, y, z]))
        cloud["color"] = color_values
        cloud["opacity"] = alpha

        common_kwargs = dict(
            scalars="color", cmap=self.colormap_box.currentText(), clim=(vmin, vmax),
            opacity="opacity", lighting=False, name="points", show_scalar_bar=False,
        )
        if touching:
            # Index-space voxel coordinates are 1 unit apart, so a 1x1x1 cube
            # glyph touches its neighbors exactly, in data units — no
            # screen-pixel size calibration needed.
            cube = pv.Cube(x_length=1.0, y_length=1.0, z_length=1.0)
            glyphed = cloud.glyph(geom=cube, scale=False, orient=False)
            glyphed["color"] = np.repeat(color_values, cube.n_points)
            glyphed["opacity"] = np.repeat(alpha, cube.n_points)
            actor = self.plotter.add_mesh(glyphed, **common_kwargs)
        else:
            actor = self.plotter.add_mesh(
                cloud, point_size=POINT_SIZE, render_points_as_spheres=False, **common_kwargs
            )
        self.plotter.add_scalar_bar(title=self.stats.color_label, mapper=actor.mapper, n_labels=5)

        try:
            self.plotter.remove_actor("highlight_n99")
        except Exception:
            pass
        if self.highlight_n99_check.isChecked() and len(color_values):
            n99 = np.percentile(color_values, N99_PERCENTILE)
            mask99 = color_values > n99
            if mask99.any():
                highlight = pv.PolyData(np.column_stack([x[mask99], y[mask99], z[mask99]]))
                self.plotter.add_mesh(
                    highlight, color="black", point_size=N99_POINT_SIZE,
                    render_points_as_spheres=True, lighting=False, name="highlight_n99",
                )

        try:
            self.plotter.remove_actor("title_text")
        except Exception:
            pass
        cropped_note = " (cropped)" if len(x) < self.stats.n_shown else ""
        self.plotter.add_text(
            f"{len(x):,} points shown{cropped_note}, colored by {self.stats.color_label}",
            font_size=10, name="title_text",
        )
        self._update_axes_box()
        self.plotter.render()

    def _add_line(self, xs, ys, zs, color, width, opacity, name=None):
        pts = np.column_stack([xs, ys, zs])
        poly = pv.PolyData(pts)
        poly.lines = np.hstack([[len(pts)], np.arange(len(pts))])
        self.plotter.add_mesh(poly, color=color, line_width=width, opacity=opacity, lighting=False, name=name)

    def _remove_cyl_actors(self):
        for name in self._cyl_actor_names:
            try:
                self.plotter.remove_actor(name)
            except Exception:
                pass
        self._cyl_actor_names = []

    def _get_cyl_overlay_raw(self):
        """(cyl_meshes, spine_lines) in raw index space, cached per cloud --
        both come from disk (dust3d_overlay._load_fits) and don't depend on
        the colormap, crop or cylinder-coordinates frame, so there's no need
        to recompute them on every redraw()."""
        cloud = self.current_cube_name
        if self._cyl_overlay_cache["key"] != cloud:
            meshes = self._compute_cylinder_meshes()
            spine = self._compute_spine_lines() if meshes is not None else None
            self._cyl_overlay_cache = {"key": cloud, "meshes": meshes, "spine": spine}
        return self._cyl_overlay_cache["meshes"], self._cyl_overlay_cache["spine"]

    def _update_cyl_overlay_actors(self):
        """Add/replace/remove the cylinder surface + spine-line actors, but
        only when something that actually changes their geometry has changed
        since the last redraw (the cloud, the show/hide toggle, or the
        cylinder-coordinates frame) -- not on every colormap/crop tweak."""
        show_cyl = self.show_cylinder_check.isChecked()
        overlay_key = (self.current_cube_name, show_cyl, self._cylinder_frame_cache is not None)
        if overlay_key == self._cyl_overlay_added_key:
            return
        self._cyl_overlay_added_key = overlay_key
        self._remove_cyl_actors()

        if not show_cyl:
            self._last_cyl_meshes = None
            return

        cyl_meshes, spine_lines = self._get_cyl_overlay_raw()
        if cyl_meshes is not None:
            cyl_meshes = [self._transform_components(X, Y, Z) for X, Y, Z in cyl_meshes]
            for i, (X, Y, Z) in enumerate(cyl_meshes):
                surf = pv.StructuredGrid(X, Y, Z).extract_surface(algorithm="dataset_surface")
                name = f"cyl_mesh_{i}"
                self.plotter.add_mesh(
                    surf, color="limegreen", opacity=0.25, show_edges=True,
                    edge_color="magenta", line_width=1.0, lighting=False, name=name,
                )
                self._cyl_actor_names.append(name)
        if spine_lines is not None:
            samples = spine_lines["samples"]
            n = len(samples)
            for i, (sx, sy, sz) in enumerate(samples):
                sx, sy, sz = self._transform_components(sx, sy, sz)
                name = f"spine_sample_{i}"
                # Evenly spaced hues around the wheel so each posterior-sample
                # spine is visually distinguishable from its neighbors, instead
                # of all 40-odd samples overlapping in one indistinguishable
                # cyan blob.
                color = colorsys.hsv_to_rgb(i / max(n, 1), 0.85, 1.0)
                self._add_line(sx, sy, sz, color=color, width=1.0, opacity=0.9, name=name)
                self._cyl_actor_names.append(name)
            mx, my, mz = self._transform_components(*spine_lines["mean"])
            self._add_line(mx, my, mz, color="deepskyblue", width=3.0, opacity=0.9, name="spine_mean")
            self._cyl_actor_names.append("spine_mean")
        self._last_cyl_meshes = cyl_meshes

    def _compute_cylinder_meshes(self):
        """dust_3d-only: the fitted cylinder's surface meshes, for a cloud cube
        loaded from healpix_dustcubes.npz (self.stats.cube_shape/box_extent
        set), or None (after reporting why) if it can't be computed."""
        cloud = self.current_cube_name
        if not cloud or self.stats.cube_shape is None or self.stats.box_extent is None:
            QtWidgets.QMessageBox.information(
                self, "Cylinder surface unavailable",
                "This isn't a named cloud cube from dust_3d's healpix_dustcubes.npz "
                "(no cube shape/box extent recorded), so there's no cylinder to fit.",
            )
            self.show_cylinder_check.setChecked(False)
            return None
        try:
            return dust3d_overlay.cylinder_mesh_index_space(cloud, self.stats.box_extent, self.stats.cube_shape)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Could not draw cylinder surface", f"{cloud}:\n\n{exc}")
            self.show_cylinder_check.setChecked(False)
            return None

    def _compute_spine_lines(self):
        """dust_3d-only: the fitted spine curves for the current cube (mean +
        each posterior sample), in the same index space as the cylinder/voxels.
        Assumes _compute_cylinder_meshes() already validated cloud/cube/box."""
        try:
            return dust3d_overlay.spine_lines_index_space(
                self.current_cube_name, self.stats.box_extent, self.stats.cube_shape
            )
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Could not draw spine", f"{self.current_cube_name}:\n\n{exc}")
            return None

    def _current_view_bounds(self, meshes):
        """The cylinder's own region (bounding box, padded 10%), so fitting
        the camera to it zooms to where it actually sits rather than the
        full data extent."""
        ranges = {}
        for axis, idx in (("x", 0), ("y", 1), ("z", 2)):
            lo = min(float(np.nanmin(mesh[idx])) for mesh in meshes)
            hi = max(float(np.nanmax(mesh[idx])) for mesh in meshes)
            pad = 0.1 * max(hi - lo, 1e-6)
            ranges[axis] = (lo - pad, hi + pad)
        return ranges

    def on_show_cylinder_toggle(self, checked):
        self.redraw()
        if checked and self._last_cyl_meshes:
            self._fit_camera_to(self._current_view_bounds(self._last_cyl_meshes))

    def refresh_cylinder_fit(self):
        """Drop the cached cylinder/spine geometry (and, if cylinder
        coordinates are on, the fitted frame too) and recompute from
        whatever's newest under dust3d_overlay.DUST3D_RUNS -- for picking up
        a dust_3d pipeline run finished after this cube was loaded, without
        reloading the point cloud itself."""
        if self.points is None:
            QtWidgets.QMessageBox.information(self, "Nothing loaded", "Load a file first.")
            return
        self._cyl_overlay_cache = {"key": None, "meshes": None, "spine": None}
        self._cyl_overlay_added_key = None
        if self._cylinder_frame_cache is not None:
            frame = self._cylinder_frame()
            if frame is not None:
                self._cylinder_frame_cache = frame
        self.redraw()

    # ------------------------------------------------- cylinder coordinates
    def _cylinder_frame(self):
        """(origin, basis) for the fitted cylinder's own coordinate system,
        in dust3d_lib's true physical xyz: basis columns are (e1, e2, u) --
        two directions spanning the circular cross-section, and u along the
        cylinder's height (its fitted spine's own direction).

        Deliberately not in index space: index space's l/b pixel scales and
        its distance-bin "z" aren't comparable units, so a basis built
        there isn't actually orthonormal in any physical sense, and the
        cylinder's circular cross-section renders as an ellipse -- only in
        dust3d_overlay's physical xyz is it a true circle.

        Returns None (after reporting why) if there's no fitted cylinder
        for the current cube.
        """
        cloud = self.current_cube_name
        if not cloud or self.stats.cube_shape is None or self.stats.box_extent is None:
            QtWidgets.QMessageBox.information(
                self, "Cylinder coordinates unavailable",
                "This isn't a named cloud cube from dust_3d's healpix_dustcubes.npz "
                "(no cube shape/box extent recorded), so there's no cylinder to align to.",
            )
            return None
        try:
            origin, basis, _r_t = dust3d_overlay.cylinder_frame_xyz(cloud)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Could not align to cylinder", f"{cloud}:\n\n{exc}")
            return None
        return origin, basis

    def _active_xyz(self):
        """The x/y/z currently being plotted: raw index-space coordinates,
        or the fitted cylinder's own (e1, e2, height) frame when that's
        toggled on."""
        x, y, z = self.points
        if self._cylinder_frame_cache is None:
            return x, y, z
        return self._transform_components(x, y, z)

    def _transform_components(self, X, Y, Z):
        """Re-express an (X, Y, Z) mesh or line, given in raw index-space
        components, into the active cylinder frame -- a no-op unless
        cylinder coordinates are toggled on, so it's safe to call either
        way, same as _active_xyz()."""
        if self._cylinder_frame_cache is None:
            return X, Y, Z
        origin, basis = self._cylinder_frame_cache
        shp = np.shape(X)
        xyz_phys = np.column_stack(dust3d_overlay.index_to_xyz(
            np.ravel(X), np.ravel(Y), np.ravel(Z), self.stats.box_extent, self.stats.cube_shape
        ))
        local = (xyz_phys - origin) @ basis
        return local[:, 0].reshape(shp), local[:, 1].reshape(shp), local[:, 2].reshape(shp)

    def on_cylinder_coords_toggle(self, checked):
        if self._suspend_redraw:
            return
        if checked:
            frame = self._cylinder_frame()
            if frame is None:
                self.cylinder_coords_check.setChecked(False)
                return
            self._cylinder_frame_cache = frame
        else:
            self._cylinder_frame_cache = None
        self._init_range_controls()
        self.reset_axis_scale()
        self.reset_view()

    def export_png(self):
        if self.points is None:
            QtWidgets.QMessageBox.information(self, "Nothing to export", "Load a file first.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export PNG", "", "PNG image (*.png)")
        if path:
            self.plotter.screenshot(path)

    # ---------------------------------------------------------- moment map
    def _camera_los_direction(self):
        """Unit vector, in data (unscaled) units, pointing from the scene out
        through the screen at the camera's current orientation.

        The camera itself sits in scaled render space (self._axis_scale()),
        so a straight line there is a bent one in true data space when axes
        are scaled unevenly -- correct for that before using the direction
        for anything data-space, like this projection.
        """
        cam = self.plotter.camera
        forward_render = np.array(cam.position) - np.array(cam.focal_point)
        forward_data = forward_render / self._axis_scale()
        norm = np.linalg.norm(forward_data)
        if norm < 1e-12:
            return np.array([0.0, 0.0, 1.0])
        return forward_data / norm

    @staticmethod
    def _perpendicular_basis(direction):
        """Two unit vectors spanning the plane perpendicular to `direction`."""
        world_up = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(direction, world_up)) > 0.999:
            world_up = np.array([0.0, 1.0, 0.0])
        e1 = np.cross(world_up, direction)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(direction, e1)
        e2 /= np.linalg.norm(e2)
        return e1, e2

    def make_moment_map(self):
        """Project all points onto the plane perpendicular to the current
        line of sight and sum their values (or just count them, with no
        per-point value) into 2D bins -- a zeroth moment / integrated
        intensity map for whatever angle the view is currently at."""
        if self.points is None:
            QtWidgets.QMessageBox.information(self, "Nothing to project", "Load a file first.")
            return

        x, y, z = self._active_xyz()
        weights = self.values if self.values is not None else np.ones_like(x)
        direction = self._camera_los_direction()
        e1, e2 = self._perpendicular_basis(direction)

        center = np.array([0.5 * (self.data_ranges[a][0] + self.data_ranges[a][1]) for a in ("x", "y", "z")])
        pts = np.column_stack([x, y, z]) - center
        u = pts @ e1
        v = pts @ e2

        if self._moment_dialog is None:
            self._moment_dialog = MomentMapDialog(self)
        self._moment_dialog.compute(u, v, weights, direction, self.values is not None, self.colormap_box.currentText())
        self._moment_dialog.show()
        self._moment_dialog.raise_()
        self._moment_dialog.activateWindow()


class MomentMapDialog(QtWidgets.QDialog):
    """Shows a projected zeroth-moment map, with a bin-count control and a
    button to recompute from whatever angle the main 3D view is currently
    at (rather than the angle it had when the dialog was first opened)."""

    def __init__(self, viewer):
        super().__init__(viewer)
        self.viewer = viewer
        self.setWindowTitle("Zeroth Moment Map")
        self.resize(650, 650)
        self._last_direction = None

        # Imported here, not at module load, so this heavier (and otherwise
        # unused) dependency only loads if this dialog is actually opened.
        import matplotlib
        matplotlib.use("QtAgg")
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
        from matplotlib.figure import Figure

        self._Figure = Figure
        layout = QtWidgets.QVBoxLayout(self)

        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(QtWidgets.QLabel("Bins:"))
        self.bins_spin = QtWidgets.QSpinBox()
        self.bins_spin.setRange(10, 2000)
        self.bins_spin.setValue(200)
        controls.addWidget(self.bins_spin)
        recompute_btn = QtWidgets.QPushButton("Recompute From Current View")
        recompute_btn.clicked.connect(self._recompute)
        controls.addWidget(recompute_btn)
        controls.addStretch(1)
        layout.addLayout(controls)

        self.direction_label = QtWidgets.QLabel("")
        layout.addWidget(self.direction_label)

        self.fig = Figure(figsize=(6, 6))
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)
        self.ax = self.fig.add_subplot(111)

    def _recompute(self):
        self.viewer.make_moment_map()

    def compute(self, u, v, weights, direction, weighted_by_value, cmap):
        self._last_direction = direction
        bins = self.bins_spin.value()
        H, u_edges, v_edges = np.histogram2d(u, v, bins=bins, weights=weights)

        self.fig.clear()  # also drops the previous colorbar's own axes, not just self.ax's content
        self.ax = self.fig.add_subplot(111)
        im = self.ax.imshow(
            H.T, origin="lower", cmap=cmap,
            extent=[u_edges[0], u_edges[-1], v_edges[0], v_edges[-1]], aspect="auto",
        )
        self.fig.colorbar(im, ax=self.ax, label="summed density" if weighted_by_value else "point count")
        self.ax.set_xlabel("projected u")
        self.ax.set_ylabel("projected v")
        self.ax.set_title(f"{bins}x{bins} bins, summed along the current line of sight")
        self.fig.tight_layout()
        self.canvas.draw_idle()

        d = direction
        self.direction_label.setText(f"Line-of-sight direction (data units): ({d[0]:.3f}, {d[1]:.3f}, {d[2]:.3f})")


def main():
    initial_path = sys.argv[1] if len(sys.argv) > 1 else None
    app = QtWidgets.QApplication(sys.argv)
    window = ScatterViewerApp(initial_path=initial_path)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
