"""The application window: menu bar, toolbar, multi-mode canvas (Mask, Crop,
Ruler), before/after comparison, and tabbed editing panels (Adjustments,
Pixel-Preserving Crop, Background Replacement, Matrix Transforms, Math Lab).
"""
from __future__ import annotations

import os
from typing import Optional

from PIL import Image, UnidentifiedImageError
from PyQt5 import QtCore, QtGui, QtWidgets

from core.background import BackgroundSegmenter, compose_background
from core.image_ops import (
    SUPPORTED_INPUT_EXTENSIONS,
    apply_adjustments,
    apply_matrix_transform,
    load_image,
    pixel_preserving_crop,
)
from gui.adjustments import AdjustmentsPanel
from gui.background_panel import BackgroundPanel
from gui.canvas import (
    MODE_CROP,
    MODE_MASK,
    MODE_RULER,
    TOOL_ELLIPSE,
    TOOL_FREEHAND,
    TOOL_RECTANGLE,
    MaskCanvas,
)
from gui.compare_widget import CompareWidget
from gui.crop_panel import CropPanel
from gui.export_dialog import ExportDialog
from gui.icons import get_icon
from gui.inference_worker import run_callable_async, run_inference_async
from gui.math_panel import MathPanel
from gui.transform_panel import TransformPanel
from inference.engine import InpaintEngine

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(APP_DIR, "models")
ICON_PATH = os.path.join(APP_DIR, "gui", "icon.png")
IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.webp)"
MAX_RECENT = 6
MAX_IMAGE_UNDO = 15


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PaintnRemove — Math-Driven Photo Editor")
        self.resize(1380, 860)
        self.setMinimumSize(980, 640)
        self.setAcceptDrops(True)
        if os.path.isfile(ICON_PATH):
            self.setWindowIcon(QtGui.QIcon(ICON_PATH))

        self.settings = QtCore.QSettings("PaintnRemove", "InpaintingApp")
        self.engine = InpaintEngine(MODELS_DIR)
        self.segmenter = BackgroundSegmenter()

        self._current_path: Optional[str] = None
        self._original_image: Optional[Image.Image] = None  # immutable uploaded image
        self._working_image: Optional[Image.Image] = None   # committed edited state
        self._preview_image: Optional[Image.Image] = None   # working + unapplied live preview
        self._last_inpaint_mask: Optional[Image.Image] = None
        self._fg_rgba: Optional[Image.Image] = None
        self._image_undo_stack: list[Image.Image] = []
        self._image_redo_stack: list[Image.Image] = []

        self._thread = None
        self._worker = None
        self._busy = False

        self._build_ui()
        self._load_default_model()
        self._refresh_recent_menu()
        self._update_actions()

    # ------------------------------------------------------------- UI build
    def _build_ui(self):
        self._build_toolbar()
        self._build_menu()
        self._build_central()
        self._build_status_bar()

    def _build_toolbar(self):
        tb = QtWidgets.QToolBar("Main")
        tb.setMovable(False)
        tb.setIconSize(QtCore.QSize(20, 20))
        tb.setContextMenuPolicy(QtCore.Qt.PreventContextMenu)
        self.addToolBar(tb)

        if os.path.isfile(ICON_PATH):
            logo = QtWidgets.QLabel()
            logo.setPixmap(
                QtGui.QPixmap(ICON_PATH).scaledToHeight(28, QtCore.Qt.SmoothTransformation)
            )
            tb.addWidget(logo)
        title_box = QtWidgets.QWidget()
        title_layout = QtWidgets.QVBoxLayout(title_box)
        title_layout.setContentsMargins(8, 0, 14, 0)
        title_layout.setSpacing(0)
        name = QtWidgets.QLabel("PaintnRemove")
        name.setObjectName("brandTitle")
        tag = QtWidgets.QLabel("Math-Driven Image Editing")
        tag.setObjectName("brandTag")
        title_layout.addWidget(name)
        title_layout.addWidget(tag)
        tb.addWidget(title_box)
        tb.addSeparator()

        self.act_open = QtWidgets.QAction(get_icon("open"), "Open", self)
        self.act_open.setShortcut(QtGui.QKeySequence.Open)
        self.act_open.setToolTip("Open an image (Ctrl+O)")
        self.act_open.triggered.connect(self.open_image_dialog)
        tb.addAction(self.act_open)

        self.act_save = QtWidgets.QAction(get_icon("save"), "Export", self)
        self.act_save.setShortcut(QtGui.QKeySequence.Save)
        self.act_save.setToolTip("Export edited image as PNG or JPEG (Ctrl+S)")
        self.act_save.triggered.connect(self.save_result_dialog)
        tb.addAction(self.act_save)
        tb.addSeparator()

        # Exclusive tool group across Mask shapes + Crop + Ruler
        self.tool_group = QtWidgets.QActionGroup(self)
        self.tool_group.setExclusive(True)

        self.act_freehand = self._make_tool_action(tb, "freehand", "Freehand mask brush")
        self.act_rectangle = self._make_tool_action(tb, "rectangle", "Rectangle mask")
        self.act_ellipse = self._make_tool_action(tb, "ellipse", "Ellipse mask")
        self.act_crop_tool = self._make_tool_action(tb, "crop", "Pixel-Preserving Crop")
        self.act_ruler_tool = self._make_tool_action(tb, "ruler", "2-Point Distance Ruler")
        self.act_freehand.setChecked(True)

        self.act_eraser = QtWidgets.QAction(get_icon("eraser"), "Eraser", self)
        self.act_eraser.setCheckable(True)
        self.act_eraser.setToolTip("Erase parts of the inpainting mask")
        tb.addAction(self.act_eraser)
        tb.addSeparator()

        brush_box = QtWidgets.QWidget()
        brush_layout = QtWidgets.QHBoxLayout(brush_box)
        brush_layout.setContentsMargins(4, 0, 4, 0)
        brush_layout.addWidget(QtWidgets.QLabel("Brush"))
        self.brush_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.brush_slider.setRange(3, 100)
        self.brush_slider.setValue(24)
        self.brush_slider.setFixedWidth(100)
        self.brush_slider.setToolTip("Brush size (px)")
        brush_layout.addWidget(self.brush_slider)
        self.brush_value_label = QtWidgets.QLabel("24px")
        self.brush_value_label.setFixedWidth(34)
        brush_layout.addWidget(self.brush_value_label)
        tb.addWidget(brush_box)
        tb.addSeparator()

        self.act_undo = QtWidgets.QAction(get_icon("undo"), "Undo Mask", self)
        self.act_undo.setShortcut(QtGui.QKeySequence.Undo)
        self.act_undo.setToolTip("Undo mask stroke (Ctrl+Z)")
        tb.addAction(self.act_undo)

        self.act_redo = QtWidgets.QAction(get_icon("redo"), "Redo Mask", self)
        self.act_redo.setShortcut(QtGui.QKeySequence.Redo)
        self.act_redo.setToolTip("Redo mask stroke (Ctrl+Shift+Z)")
        tb.addAction(self.act_redo)

        self.act_clear = QtWidgets.QAction(get_icon("clear"), "Clear Mask", self)
        self.act_clear.setToolTip("Clear the mask")
        tb.addAction(self.act_clear)
        tb.addSeparator()

        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        tb.addWidget(spacer)

        self.model_combo = QtWidgets.QComboBox()
        self.model_combo.setToolTip("Select PConvUNet inpainting checkpoint")
        tb.addWidget(self.model_combo)

        self.act_gpu = QtWidgets.QAction(get_icon("chip"), "GPU", self)
        self.act_gpu.setCheckable(True)
        self.act_gpu.setEnabled(self.engine.gpu_available())
        self.act_gpu.setToolTip(
            "Run PyTorch inference on CUDA GPU"
            if self.engine.gpu_available()
            else "No CUDA GPU detected (using CPU)"
        )
        tb.addAction(self.act_gpu)
        tb.addSeparator()

        self.fill_button = QtWidgets.QPushButton(" Fill (Remove Object)")
        self.fill_button.setObjectName("primaryButton")
        self.fill_button.setIcon(get_icon("wand", color="#0d1117"))
        self.fill_button.setToolTip("Run AI inpainting on masked region (Ctrl+Return)")
        self.fill_button.setShortcut(QtGui.QKeySequence("Ctrl+Return"))
        tb.addWidget(self.fill_button)

        # Connections
        self.act_freehand.toggled.connect(lambda on: on and self._select_mask_tool(TOOL_FREEHAND))
        self.act_rectangle.toggled.connect(lambda on: on and self._select_mask_tool(TOOL_RECTANGLE))
        self.act_ellipse.toggled.connect(lambda on: on and self._select_mask_tool(TOOL_ELLIPSE))
        self.act_crop_tool.toggled.connect(lambda on: on and self._activate_crop_mode())
        self.act_ruler_tool.toggled.connect(lambda on: on and self._activate_ruler_mode())
        self.act_eraser.toggled.connect(self._on_eraser_toggled)
        self.brush_slider.valueChanged.connect(self._on_brush_size_changed)
        self.act_undo.triggered.connect(self._on_undo_mask)
        self.act_redo.triggered.connect(self._on_redo_mask)
        self.act_clear.triggered.connect(self._on_clear_mask)
        self.model_combo.currentTextChanged.connect(self._on_model_changed)
        self.act_gpu.toggled.connect(self._on_gpu_toggled)
        self.fill_button.clicked.connect(self._on_fill_clicked)

    def _make_tool_action(self, toolbar, icon_name, label):
        action = QtWidgets.QAction(get_icon(icon_name), label, self)
        action.setCheckable(True)
        action.setToolTip(label)
        action.setActionGroup(self.tool_group)
        toolbar.addAction(action)
        return action

    def _build_menu(self):
        menubar = self.menuBar()

        file_menu = menubar.addMenu("&File")
        file_menu.addAction(self.act_open)
        self.recent_menu = file_menu.addMenu("Open &Recent")
        file_menu.addAction(self.act_save)
        self.act_save_mask = QtWidgets.QAction("Save Mask…", self)
        self.act_save_mask.triggered.connect(self.save_mask_dialog)
        file_menu.addAction(self.act_save_mask)
        file_menu.addSeparator()
        act_exit = QtWidgets.QAction("Exit", self)
        act_exit.setShortcut(QtGui.QKeySequence.Quit)
        act_exit.triggered.connect(self.close)
        file_menu.addAction(act_exit)

        edit_menu = menubar.addMenu("&Edit")
        edit_menu.addAction(self.act_undo)
        edit_menu.addAction(self.act_redo)
        edit_menu.addAction(self.act_clear)
        edit_menu.addSeparator()
        self.act_undo_img = QtWidgets.QAction("Undo Image Edit", self)
        self.act_undo_img.setShortcut(QtGui.QKeySequence("Ctrl+Alt+Z"))
        self.act_undo_img.triggered.connect(self._undo_image_edit)
        edit_menu.addAction(self.act_undo_img)

        self.act_redo_img = QtWidgets.QAction("Redo Image Edit", self)
        self.act_redo_img.triggered.connect(self._redo_image_edit)
        edit_menu.addAction(self.act_redo_img)

        self.act_reset_orig = QtWidgets.QAction("Revert to Original Image", self)
        self.act_reset_orig.triggered.connect(self._revert_to_original)
        edit_menu.addAction(self.act_reset_orig)

        tools_menu = menubar.addMenu("&Tools")
        tools_menu.addAction(self.act_freehand)
        tools_menu.addAction(self.act_rectangle)
        tools_menu.addAction(self.act_ellipse)
        tools_menu.addAction(self.act_eraser)
        tools_menu.addSeparator()
        tools_menu.addAction(self.act_crop_tool)
        tools_menu.addAction(self.act_ruler_tool)

        help_menu = menubar.addMenu("&Help")
        act_about = QtWidgets.QAction("About PaintnRemove", self)
        act_about.triggered.connect(self._show_about)
        help_menu.addAction(act_about)

    def _build_central(self):
        central = QtWidgets.QWidget()
        outer = QtWidgets.QVBoxLayout(central)
        outer.setContentsMargins(6, 6, 6, 6)

        h_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        h_split.setHandleWidth(6)

        # Left: Canvas + Coordinate Bar
        canvas_frame = QtWidgets.QFrame()
        canvas_frame.setObjectName("canvasFrame")
        canvas_layout = QtWidgets.QVBoxLayout(canvas_frame)
        canvas_layout.setContentsMargins(6, 4, 6, 6)
        canvas_layout.setSpacing(4)
        self.canvas_title = QtWidgets.QLabel("CANVAS — DRAW MASK OVER OBJECT TO REMOVE")
        self.canvas_title.setObjectName("panelTitle")
        canvas_layout.addWidget(self.canvas_title)

        self.canvas = MaskCanvas()
        canvas_layout.addWidget(self.canvas, 1)

        self.coord_label = QtWidgets.QLabel("No image loaded")
        self.coord_label.setObjectName("coordBadge")
        canvas_layout.addWidget(self.coord_label)

        # Right: Vertical splitter (Compare on top, Editing Tabs on bottom)
        compare_frame = QtWidgets.QFrame()
        compare_frame.setObjectName("compareFrame")
        compare_layout = QtWidgets.QVBoxLayout(compare_frame)
        compare_layout.setContentsMargins(6, 4, 6, 6)
        compare_layout.setSpacing(4)
        compare_title = QtWidgets.QLabel("PREVIEW & ORIGINAL VS EDITED COMPARISON")
        compare_title.setObjectName("panelTitle")
        compare_layout.addWidget(compare_title)

        v_split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.compare = CompareWidget()
        v_split.addWidget(self.compare)

        self.tabs = QtWidgets.QTabWidget()
        self.adjust_panel = AdjustmentsPanel()
        self.crop_panel = CropPanel()
        self.bg_panel = BackgroundPanel()
        self.transform_panel = TransformPanel()
        self.math_panel = MathPanel()

        self.tabs.addTab(self.adjust_panel, get_icon("wand"), "Adjust & Filters")
        self.tabs.addTab(self.crop_panel, get_icon("crop"), "Crop (Lossless)")
        self.tabs.addTab(self.bg_panel, get_icon("background"), "Background")
        self.tabs.addTab(self.transform_panel, get_icon("transform"), "Transform")
        self.tabs.addTab(self.math_panel, get_icon("math"), "Math Lab")
        v_split.addWidget(self.tabs)
        v_split.setSizes([380, 340])

        compare_layout.addWidget(v_split, 1)

        h_split.addWidget(canvas_frame)
        h_split.addWidget(compare_frame)
        h_split.setSizes([660, 700])
        outer.addWidget(h_split)
        self.setCentralWidget(central)

        # Wire canvas signals
        self.canvas.historyChanged.connect(self._on_mask_history_changed)
        self.canvas.maskChanged.connect(self._update_actions)
        self.canvas.cursorInfoChanged.connect(self._on_cursor_info)
        self.canvas.cropChanged.connect(self._on_canvas_crop_changed)
        self.canvas.rulerChanged.connect(self._on_canvas_ruler_changed)

        # Wire tabs
        self.tabs.currentChanged.connect(self._on_tab_changed)

        # Wire Adjustments
        self.adjust_panel.changed.connect(self._preview_adjustments)
        self.adjust_panel.applied.connect(self._apply_adjustments_commit)
        self.adjust_panel.cancelled.connect(self._cancel_preview)

        # Wire Crop
        self.crop_panel.aspectChanged.connect(self.canvas.set_crop_aspect_ratio)
        self.crop_panel.rectEdited.connect(self.canvas.set_crop_rect)
        self.crop_panel.resetRequested.connect(self.canvas.reset_crop_full)
        self.crop_panel.previewRequested.connect(self._preview_crop)
        self.crop_panel.applyRequested.connect(self._apply_crop)
        self.crop_panel.cancelRequested.connect(self._cancel_crop)

        # Wire Background
        self.bg_panel.extractRequested.connect(self._extract_foreground)
        self.bg_panel.previewRequested.connect(self._preview_background)
        self.bg_panel.applyRequested.connect(self._apply_background)
        self.bg_panel.cancelRequested.connect(self._cancel_background)

        # Wire Transform
        self.transform_panel.changed.connect(self._preview_transform)
        self.transform_panel.applied.connect(self._apply_transform)
        self.transform_panel.cancelled.connect(self._cancel_preview)

        # Wire Math Lab
        self.math_panel.compute_btn.clicked.connect(self._refresh_math_lab)
        self.math_panel.region_combo.currentIndexChanged.connect(self._refresh_math_lab)
        self.math_panel.requestRulerMode.connect(lambda: self.act_ruler_tool.setChecked(True))

    def _build_status_bar(self):
        bar = self.statusBar()
        self.status_label = QtWidgets.QLabel("Open a PNG or JPEG image to get started.")
        bar.addWidget(self.status_label, 1)

        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFixedWidth(140)
        self.progress_bar.hide()
        bar.addWidget(self.progress_bar)

        self.device_badge = QtWidgets.QLabel("CPU")
        self.device_badge.setObjectName("statusBadge")
        bar.addPermanentWidget(self.device_badge)

    # -------------------------------------------------------------- models
    def _load_default_model(self):
        names = self.engine.available_models()
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItems(names)
        self.model_combo.blockSignals(False)
        if not names:
            self.status_label.setText("Warning: no .pth inpainting checkpoint found in models/.")
            return
        try:
            with self._busy_cursor():
                self.engine.load_model(names[0])
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "Inpainting model note", str(exc))

    def _on_model_changed(self, name: str):
        if not name:
            return
        try:
            with self._busy_cursor():
                self.engine.load_model(name)
            self.status_label.setText(f"Loaded inpainting model: {name}")
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Failed to load model", str(exc))

    def _on_gpu_toggled(self, checked: bool):
        try:
            self.engine.set_device(checked)
            self.segmenter.set_device(checked)
        except RuntimeError as exc:
            self.act_gpu.blockSignals(True)
            self.act_gpu.setChecked(False)
            self.act_gpu.blockSignals(False)
            QtWidgets.QMessageBox.warning(self, "GPU unavailable", str(exc))
            return
        self.device_badge.setText("GPU" if checked else "CPU")

    # ---------------------------------------------------------- image i/o
    def open_image_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open Image", "", IMAGE_FILTER)
        if path:
            self._load_image_path(path)

    def _load_image_path(self, path: str):
        try:
            image = load_image(path)
        except (UnidentifiedImageError, OSError, FileNotFoundError) as exc:
            QtWidgets.QMessageBox.critical(self, "Couldn't open image", f"{path}\n\n{exc}")
            return

        self._current_path = path
        self._original_image = image.copy()
        self._working_image = image.copy()
        self._preview_image = image.copy()
        self._last_inpaint_mask = None
        self._fg_rgba = None
        self._image_undo_stack.clear()
        self._image_redo_stack.clear()

        self.canvas.set_image(self._working_image)
        self.compare.set_images(self._original_image, self._preview_image)
        self._reset_subpanels_for_new_image()

        self.setWindowTitle(f"PaintnRemove — {os.path.basename(path)} ({image.width}×{image.height})")
        self.coord_label.setText(f"{image.width} × {image.height} px  |  Mode: {image.mode}")
        self.status_label.setText(
            f"Loaded {os.path.basename(path)} ({image.width}×{image.height}, {image.mode})"
        )
        self._remember_recent(path)
        self._update_actions()

    def _reset_subpanels_for_new_image(self):
        has_img = self._working_image is not None
        self.adjust_panel.setEnabled(has_img)
        self.adjust_panel.reset(emit_signal=False)
        self.transform_panel.setEnabled(has_img)
        self.transform_panel.reset(emit_signal=False)
        self.bg_panel.setEnabled(has_img)
        self.bg_panel.set_foreground_ready(False)
        if has_img:
            self.crop_panel.set_image_bounds(self._working_image.width, self._working_image.height)
            rect = self.canvas.get_crop_rect()
            if rect:
                self.crop_panel.set_rect(*rect)
            self.math_panel.setEnabled(True)
            self._refresh_math_lab()
        else:
            self.crop_panel.setEnabled(False)
            self.math_panel.setEnabled(False)

    def _commit_working_image(self, new_image: Image.Image, status_msg: str):
        if self._working_image is not None:
            self._image_undo_stack.append(self._working_image.copy())
            if len(self._image_undo_stack) > MAX_IMAGE_UNDO:
                self._image_undo_stack.pop(0)
            self._image_redo_stack.clear()

        self._working_image = new_image.copy()
        self._preview_image = new_image.copy()
        self._fg_rgba = None
        self.canvas.set_image(self._working_image, preserve_mode=True)
        self.compare.set_images(self._original_image, self._preview_image)

        self.adjust_panel.reset(emit_signal=False)
        self.transform_panel.reset(emit_signal=False)
        self.bg_panel.set_foreground_ready(False)
        self.crop_panel.set_image_bounds(self._working_image.width, self._working_image.height)
        rect = self.canvas.get_crop_rect()
        if rect:
            self.crop_panel.set_rect(*rect)

        self.coord_label.setText(
            f"{self._working_image.width} × {self._working_image.height} px  |  Mode: {self._working_image.mode}"
        )
        self.status_label.setText(status_msg)
        self._refresh_math_lab()
        self._update_actions()

    def _undo_image_edit(self):
        if not self._image_undo_stack or self._working_image is None:
            return
        self._image_redo_stack.append(self._working_image.copy())
        restored = self._image_undo_stack.pop()
        self._working_image = restored
        self._preview_image = restored.copy()
        self._fg_rgba = None
        self.canvas.set_image(self._working_image, preserve_mode=True)
        self.compare.set_images(self._original_image, self._preview_image)
        self.adjust_panel.reset(emit_signal=False)
        self.transform_panel.reset(emit_signal=False)
        self.bg_panel.set_foreground_ready(False)
        self.crop_panel.set_image_bounds(self._working_image.width, self._working_image.height)
        self._refresh_math_lab()
        self._update_actions()
        self.status_label.setText("Undid last image edit.")

    def _redo_image_edit(self):
        if not self._image_redo_stack or self._working_image is None:
            return
        self._image_undo_stack.append(self._working_image.copy())
        restored = self._image_redo_stack.pop()
        self._working_image = restored
        self._preview_image = restored.copy()
        self._fg_rgba = None
        self.canvas.set_image(self._working_image, preserve_mode=True)
        self.compare.set_images(self._original_image, self._preview_image)
        self.crop_panel.set_image_bounds(self._working_image.width, self._working_image.height)
        self._refresh_math_lab()
        self._update_actions()
        self.status_label.setText("Redid image edit.")

    def _revert_to_original(self):
        if self._original_image is None:
            return
        self._commit_working_image(
            self._original_image.copy(),
            f"Reverted to original image ({self._original_image.width}×{self._original_image.height}).",
        )

    def save_result_dialog(self):
        target = self._preview_image or self._working_image
        if target is None:
            return
        default_dir = os.path.dirname(self._current_path) if self._current_path else ""
        default_base = (
            os.path.splitext(os.path.basename(self._current_path))[0]
            if self._current_path
            else "photo"
        )
        dlg = ExportDialog(target, default_dir=default_dir, default_base=default_base, parent=self)
        if dlg.exec_() == QtWidgets.QDialog.Accepted and dlg.saved_path:
            w, h, fmt = dlg.saved_info
            self.status_label.setText(f"Exported {fmt} ({w}×{h}) to {dlg.saved_path}")

    def save_mask_dialog(self):
        if not self.canvas.has_image():
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save Mask", "mask.png", "PNG (*.png)")
        if path:
            try:
                self.canvas.get_mask_image().save(path)
                self.status_label.setText(f"Saved mask to {path}")
            except OSError as exc:
                QtWidgets.QMessageBox.critical(self, "Save Failed", str(exc))

    # -------------------------------------------------------------- tool modes
    def _select_mask_tool(self, tool_id: str):
        self.canvas.set_mode(MODE_MASK)
        self.canvas.set_tool(tool_id)
        self.canvas_title.setText("CANVAS — DRAW MASK OVER OBJECT TO REMOVE")

    def _activate_crop_mode(self):
        self.canvas.set_mode(MODE_CROP)
        self.canvas_title.setText("PIXEL-PRESERVING CROP — DRAG BOUNDARIES OR ENTER EXACT COORDINATES")
        self.tabs.blockSignals(True)
        self.tabs.setCurrentWidget(self.crop_panel)
        self.tabs.blockSignals(False)
        if self._working_image is not None:
            rect = self.canvas.get_crop_rect()
            if rect:
                self.crop_panel.set_rect(*rect)

    def _activate_ruler_mode(self):
        self.canvas.set_mode(MODE_RULER)
        self.canvas_title.setText("ANALYTICAL GEOMETRY RULER — DRAG BETWEEN TWO POINTS")
        self.tabs.blockSignals(True)
        self.tabs.setCurrentWidget(self.math_panel)
        self.tabs.blockSignals(False)

    def _on_tab_changed(self, index: int):
        w = self.tabs.widget(index)
        if w is self.crop_panel:
            self.act_crop_tool.setChecked(True)
        elif self.canvas.mode == MODE_CROP:
            self.act_freehand.setChecked(True)
        if w is self.math_panel and self._working_image is not None:
            self._refresh_math_lab()

    def _on_eraser_toggled(self, checked: bool):
        self.canvas.set_eraser(checked)

    def _on_brush_size_changed(self, value: int):
        self.canvas.set_brush_size(value)
        self.brush_value_label.setText(f"{value}px")

    def _on_undo_mask(self):
        self.canvas.undo()

    def _on_redo_mask(self):
        self.canvas.redo()

    def _on_clear_mask(self):
        self.canvas.clear_mask()

    def _on_mask_history_changed(self, can_undo: bool, can_redo: bool):
        self.act_undo.setEnabled(can_undo)
        self.act_redo.setEnabled(can_redo)

    def _on_cursor_info(self, x: int, y: int, px_info: str):
        if self._working_image is None:
            return
        self.coord_label.setText(
            f"(x={x}, y={y})  |  {px_info}  |  {self._working_image.width}×{self._working_image.height} px"
        )
        if self.tabs.currentWidget() is self.math_panel:
            self.math_panel.update_live_geometry(
                self._preview_image or self._working_image,
                (x, y),
                (self.canvas._ruler_p1, self.canvas._ruler_p2),
                self.canvas.get_crop_rect(),
            )

    def _on_canvas_crop_changed(self, x1: int, y1: int, x2: int, y2: int):
        self.crop_panel.set_rect(x1, y1, x2, y2)

    def _on_canvas_ruler_changed(self, p1, p2):
        if self._working_image is None:
            return
        self.math_panel.update_live_geometry(
            self._preview_image or self._working_image,
            (0, 0),
            (p1, p2),
            self.canvas.get_crop_rect(),
        )

    # ------------------------------------------------------------- inpainting
    def _on_fill_clicked(self):
        if self._working_image is None:
            return
        if self.engine.model is None:
            QtWidgets.QMessageBox.warning(
                self, "No model loaded", "Load a valid .pth checkpoint in models/ before running Fill."
            )
            return
        if not self.canvas.has_mask_strokes():
            QtWidgets.QMessageBox.information(
                self, "Nothing masked", "Draw a mask over the object you want removed first."
            )
            return

        image = self._working_image.convert("RGB")
        mask = self.canvas.get_mask_image()
        self._last_inpaint_mask = mask.copy()

        self._set_busy(True, "Running AI inpainting (PConvUNet)…")
        self._thread, self._worker = run_inference_async(
            self.engine, image, mask, self._on_inference_done, self._on_inference_failed
        )

    def _on_inference_done(self, result: Image.Image):
        self._set_busy(False)
        self._commit_working_image(
            result,
            "Inpainting complete. Drag the Compare slider or refine further.",
        )

    def _on_inference_failed(self, message: str):
        self._set_busy(False, "Inpainting failed.")
        QtWidgets.QMessageBox.critical(self, "Inpainting Failed", message)

    # ------------------------------------------------------------- crop
    def _preview_crop(self):
        if self._working_image is None:
            return
        rect = self.canvas.get_crop_rect()
        if not rect:
            return
        try:
            cropped = pixel_preserving_crop(self._working_image, *rect)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid Crop", str(exc))
            return
        self._preview_image = cropped
        self.compare.set_after_image(cropped)
        self.status_label.setText(
            f"Previewing pixel-preserving crop: {cropped.width}×{cropped.height} px (not yet applied)."
        )

    def _apply_crop(self):
        if self._working_image is None:
            return
        rect = self.canvas.get_crop_rect()
        if not rect:
            return
        try:
            cropped = pixel_preserving_crop(self._working_image, *rect)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid Crop", str(exc))
            return
        self.act_freehand.setChecked(True)
        self._commit_working_image(
            cropped,
            f"Applied pixel-preserving crop: {cropped.width}×{cropped.height} px from {rect}.",
        )

    def _cancel_crop(self):
        self.canvas._reset_crop_to_default()
        self.act_freehand.setChecked(True)
        self._cancel_preview()

    # ------------------------------------------------------------- adjustments
    def _preview_adjustments(self):
        if self._working_image is None:
            return
        f = self.adjust_panel.factors()
        img = apply_adjustments(
            self._working_image,
            brightness=f["brightness"],
            contrast=f["contrast"],
            saturation=f["saturation"],
            sharpness=f["sharpness"],
            grayscale=f["grayscale"],
            filter_name=f["filter_name"],
        )
        self._preview_image = img
        self.compare.set_after_image(img)
        self.status_label.setText("Previewing adjustments (click Apply Adjustments to commit).")

    def _apply_adjustments_commit(self):
        if self._working_image is None:
            return
        self._preview_adjustments()
        if self._preview_image is not None:
            self._commit_working_image(self._preview_image, "Applied image adjustments & filters.")

    def _cancel_preview(self):
        if self._working_image is None:
            return
        self._preview_image = self._working_image.copy()
        self.compare.set_after_image(self._preview_image)
        self.status_label.setText("Discarded unapplied preview.")

    # ------------------------------------------------------------- background
    def _extract_foreground(self, threshold: float, feather: float):
        if self._working_image is None:
            return
        src = self._working_image.copy()
        self._set_busy(True, "Segmenting foreground subject…")

        def job():
            return self.segmenter.segment_foreground(src, threshold=threshold, feather_radius=feather)

        self._thread, self._worker = run_callable_async(
            job, self._on_fg_extracted, self._on_fg_failed
        )

    def _on_fg_extracted(self, payload):
        rgba_fg, _mask_l, method = payload
        self._set_busy(False)
        self._fg_rgba = rgba_fg
        self.bg_panel.set_foreground_ready(True, method)
        self._preview_background()
        self.status_label.setText(f"Foreground separated via {method}. Choose replacement and click Apply.")

    def _on_fg_failed(self, msg: str):
        self._set_busy(False, "Background segmentation failed.")
        QtWidgets.QMessageBox.critical(self, "Background Segmentation Failed", msg)

    def _preview_background(self):
        if self._fg_rgba is None or self._working_image is None:
            return
        mode = self.bg_panel.selected_mode()
        bg_img = None
        if mode == "image":
            p = self.bg_panel.bg_image_path()
            if p and os.path.isfile(p):
                try:
                    bg_img = load_image(p)
                except Exception as exc:  # noqa: BLE001
                    QtWidgets.QMessageBox.warning(self, "Background Image Error", str(exc))
                    return
        composed = compose_background(
            self._fg_rgba,
            mode=mode,
            solid_color=self.bg_panel.solid_rgb(),
            bg_image=bg_img,
            original_image=self._working_image,
            blur_radius=self.bg_panel.blur_radius(),
        )
        self._preview_image = composed
        self.compare.set_after_image(composed)

    def _apply_background(self):
        if self._fg_rgba is None:
            return
        self._preview_background()
        if self._preview_image is not None:
            self._commit_working_image(
                self._preview_image,
                f"Applied background edit ({self.bg_panel.selected_mode()}).",
            )

    def _cancel_background(self):
        self._fg_rgba = None
        self.bg_panel.set_foreground_ready(False)
        self._cancel_preview()

    # ------------------------------------------------------------- transform
    def _preview_transform(self):
        if self._working_image is None:
            return
        p = self.transform_panel.params()
        out, mat = apply_matrix_transform(self._working_image, **p)
        self.transform_panel.set_matrix_display(mat)
        self._preview_image = out
        self.compare.set_after_image(out)
        self.status_label.setText(f"Previewing transform ({out.width}×{out.height} px).")

    def _apply_transform(self):
        if self._working_image is None:
            return
        p = self.transform_panel.params()
        out, mat = apply_matrix_transform(self._working_image, **p)
        self.transform_panel.set_matrix_display(mat)
        self._commit_working_image(out, f"Applied matrix transform ({out.width}×{out.height} px).")

    # ------------------------------------------------------------- math lab
    def _refresh_math_lab(self):
        if self._working_image is None:
            return
        mask = self._last_inpaint_mask
        if mask is None and self.canvas.has_image() and self.canvas.has_mask_strokes():
            mask = self.canvas.get_mask_image()
        self.math_panel.update_analysis(
            self._original_image,
            self._preview_image or self._working_image,
            mask,
            self.canvas.get_crop_rect(),
        )

    # -------------------------------------------------------------- state
    def _set_busy(self, busy: bool, status_text: str | None = None):
        self._busy = busy
        self.progress_bar.setVisible(busy)
        self.fill_button.setEnabled(not busy and self._working_image is not None)
        self.act_open.setEnabled(not busy)
        self.model_combo.setEnabled(not busy)
        self.bg_panel.extract_btn.setEnabled(not busy)
        if status_text:
            self.status_label.setText(status_text)

    def _update_actions(self):
        has_image = self._working_image is not None
        self.fill_button.setEnabled(has_image and not self._busy)
        self.act_save.setEnabled(has_image)
        self.act_save_mask.setEnabled(has_image)
        self.act_undo_img.setEnabled(bool(self._image_undo_stack))
        self.act_redo_img.setEnabled(bool(self._image_redo_stack))
        self.act_reset_orig.setEnabled(has_image)

    def _busy_cursor(self):
        return _BusyCursor()

    # -------------------------------------------------------- recent files
    def _remember_recent(self, path: str):
        recent = self.settings.value("recentFiles", [], type=list)
        recent = [p for p in recent if p != path]
        recent.insert(0, path)
        recent = recent[:MAX_RECENT]
        self.settings.setValue("recentFiles", recent)
        self._refresh_recent_menu()

    def _refresh_recent_menu(self):
        self.recent_menu.clear()
        recent = self.settings.value("recentFiles", [], type=list)
        if not recent:
            empty = self.recent_menu.addAction("(no recent files)")
            empty.setEnabled(False)
            return
        for path in recent:
            action = self.recent_menu.addAction(os.path.basename(path))
            action.setToolTip(path)
            action.triggered.connect(lambda checked=False, p=path: self._open_recent(p))

    def _open_recent(self, path: str):
        if os.path.isfile(path):
            self._load_image_path(path)
        else:
            QtWidgets.QMessageBox.warning(self, "File not found", f"{path}\n\nThis file no longer exists.")

    # -------------------------------------------------------- drag & drop
    def dragEnterEvent(self, event: QtGui.QDragEnterEvent):
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and self._is_image_path(url.toLocalFile()):
                    event.acceptProposedAction()
                    return

    def dropEvent(self, event: QtGui.QDropEvent):
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if self._is_image_path(path):
                self._load_image_path(path)
                return

    @staticmethod
    def _is_image_path(path: str) -> bool:
        return path.lower().endswith(SUPPORTED_INPUT_EXTENSIONS)

    def _show_about(self):
        QtWidgets.QMessageBox.about(
            self,
            "About PaintnRemove",
            "<b>PaintnRemove — Math-Driven Image Editing</b><br>"
            "AI Object Removal (PConvUNet), Pixel-Preserving Cropping, "
            "Background Segmentation (DeepLabV3), Non-Destructive Adjustments, "
            "and Calculus &amp; Analytical Geometry Visualization.",
        )

    def closeEvent(self, event: QtGui.QCloseEvent):
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(2000)
        super().closeEvent(event)


class _BusyCursor:
    def __enter__(self):
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        return self

    def __exit__(self, *exc):
        QtWidgets.QApplication.restoreOverrideCursor()
        return False
