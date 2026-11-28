"""Background Removal & Replacement UI panel."""
from __future__ import annotations

from PyQt5 import QtCore, QtGui, QtWidgets


class BackgroundPanel(QtWidgets.QWidget):
    extractRequested = QtCore.pyqtSignal(float, float)  # threshold, feather_radius
    previewRequested = QtCore.pyqtSignal()
    applyRequested = QtCore.pyqtSignal()
    cancelRequested = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._solid_color = QtGui.QColor(255, 255, 255)
        self._bg_image_path: str | None = None
        self._has_foreground = False

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        desc = QtWidgets.QLabel(
            "Separate the foreground subject using PyTorch DeepLabV3 segmentation, "
            "then keep transparency or composite onto a solid color, custom image, or blurred backdrop."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #9a9ba5; font-size: 12px;")
        layout.addWidget(desc)

        # Segmentation step
        seg_row = QtWidgets.QHBoxLayout()
        self.extract_btn = QtWidgets.QPushButton("1. Separate Foreground")
        self.extract_btn.setObjectName("primaryButton")
        self.extract_btn.clicked.connect(self._emit_extract)
        seg_row.addWidget(self.extract_btn)
        self.method_label = QtWidgets.QLabel("Status: Not extracted yet")
        self.method_label.setStyleSheet("color: #9a9ba5; font-size: 11.5px;")
        seg_row.addWidget(self.method_label, 1)
        layout.addLayout(seg_row)

        # Sensitivity & feather sliders
        param_grid = QtWidgets.QGridLayout()
        param_grid.setHorizontalSpacing(10)
        param_grid.addWidget(QtWidgets.QLabel("Threshold"), 0, 0)
        self.thresh_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.thresh_slider.setRange(15, 85)
        self.thresh_slider.setValue(45)
        self.thresh_lbl = QtWidgets.QLabel("0.45")
        self.thresh_lbl.setFixedWidth(36)
        self.thresh_slider.valueChanged.connect(
            lambda v: self.thresh_lbl.setText(f"{v / 100.0:.2f}")
        )
        param_grid.addWidget(self.thresh_slider, 0, 1)
        param_grid.addWidget(self.thresh_lbl, 0, 2)

        param_grid.addWidget(QtWidgets.QLabel("Edge Feather"), 1, 0)
        self.feather_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.feather_slider.setRange(0, 60)
        self.feather_slider.setValue(15)
        self.feather_lbl = QtWidgets.QLabel("1.5px")
        self.feather_lbl.setFixedWidth(36)
        self.feather_slider.valueChanged.connect(
            lambda v: self.feather_lbl.setText(f"{v / 10.0:.1f}px")
        )
        param_grid.addWidget(self.feather_slider, 1, 1)
        param_grid.addWidget(self.feather_lbl, 1, 2)
        layout.addLayout(param_grid)

        # Replacement mode controls
        rep_group = QtWidgets.QGroupBox("2. Background Replacement")
        rep_layout = QtWidgets.QVBoxLayout(rep_group)

        mode_row = QtWidgets.QHBoxLayout()
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItem("Transparent (PNG Alpha)", "transparent")
        self.mode_combo.addItem("Solid Color", "color")
        self.mode_combo.addItem("Custom Image", "image")
        self.mode_combo.addItem("Blur Original Background", "blur")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        mode_row.addWidget(QtWidgets.QLabel("Mode:"))
        mode_row.addWidget(self.mode_combo, 1)
        rep_layout.addLayout(mode_row)

        # Solid color row
        self.color_row_widget = QtWidgets.QWidget()
        c_row = QtWidgets.QHBoxLayout(self.color_row_widget)
        c_row.setContentsMargins(0, 0, 0, 0)
        self.color_btn = QtWidgets.QPushButton("Pick Color…")
        self.color_btn.clicked.connect(self._pick_color)
        self.color_swatch = QtWidgets.QLabel("  #FFFFFF  ")
        self.color_swatch.setStyleSheet("background: #ffffff; color: #000; border-radius: 4px; padding: 3px 8px;")
        c_row.addWidget(self.color_btn)
        c_row.addWidget(self.color_swatch)
        for name, hex_c in [("White", "#ffffff"), ("Black", "#111317"), ("Studio Blue", "#2563eb"), ("Green", "#16a34a")]:
            pbtn = QtWidgets.QPushButton(name)
            pbtn.setStyleSheet("padding: 3px 8px; font-size: 11px;")
            pbtn.clicked.connect(lambda _, h=hex_c: self._set_color(QtGui.QColor(h)))
            c_row.addWidget(pbtn)
        c_row.addStretch(1)
        rep_layout.addWidget(self.color_row_widget)

        # Custom image row
        self.image_row_widget = QtWidgets.QWidget()
        i_row = QtWidgets.QHBoxLayout(self.image_row_widget)
        i_row.setContentsMargins(0, 0, 0, 0)
        self.bg_img_btn = QtWidgets.QPushButton("Choose Background Image…")
        self.bg_img_btn.clicked.connect(self._pick_bg_image)
        self.bg_img_lbl = QtWidgets.QLabel("No image selected")
        self.bg_img_lbl.setStyleSheet("color: #9a9ba5; font-size: 11px;")
        i_row.addWidget(self.bg_img_btn)
        i_row.addWidget(self.bg_img_lbl, 1)
        rep_layout.addWidget(self.image_row_widget)

        # Blur radius row
        self.blur_row_widget = QtWidgets.QWidget()
        b_row = QtWidgets.QHBoxLayout(self.blur_row_widget)
        b_row.setContentsMargins(0, 0, 0, 0)
        b_row.addWidget(QtWidgets.QLabel("Blur Radius:"))
        self.blur_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.blur_slider.setRange(2, 35)
        self.blur_slider.setValue(12)
        self.blur_slider.valueChanged.connect(lambda _: self._maybe_preview())
        b_row.addWidget(self.blur_slider, 1)
        rep_layout.addWidget(self.blur_row_widget)

        layout.addWidget(rep_group)

        btn_row = QtWidgets.QHBoxLayout()
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.cancelRequested.emit)
        self.apply_btn = QtWidgets.QPushButton("Apply Background")
        self.apply_btn.setObjectName("successButton")
        self.apply_btn.clicked.connect(self.applyRequested.emit)
        btn_row.addStretch(1)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.apply_btn)
        layout.addLayout(btn_row)
        layout.addStretch(1)

        self._on_mode_changed()
        self.set_foreground_ready(False)
        self.setEnabled(False)

    def _emit_extract(self):
        self.extractRequested.emit(
            self.thresh_slider.value() / 100.0,
            self.feather_slider.value() / 10.0,
        )

    def _on_mode_changed(self):
        mode = self.selected_mode()
        self.color_row_widget.setVisible(mode == "color")
        self.image_row_widget.setVisible(mode == "image")
        self.blur_row_widget.setVisible(mode == "blur")
        self._maybe_preview()

    def _maybe_preview(self):
        if self._has_foreground:
            self.previewRequested.emit()

    def _pick_color(self):
        color = QtWidgets.QColorDialog.getColor(self._solid_color, self, "Select Background Color")
        if color.isValid():
            self._set_color(color)

    def _set_color(self, color: QtGui.QColor):
        self._solid_color = color
        lum = 0.299 * color.red() + 0.587 * color.green() + 0.114 * color.blue()
        fg = "#000000" if lum > 140 else "#ffffff"
        self.color_swatch.setText(f"  {color.name().upper()}  ")
        self.color_swatch.setStyleSheet(
            f"background: {color.name()}; color: {fg}; border-radius: 4px; padding: 3px 8px;"
        )
        self._maybe_preview()

    def _pick_bg_image(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select Background Image", "", "Images (*.png *.jpg *.jpeg *.bmp *.webp)"
        )
        if path:
            self._bg_image_path = path
            import os
            self.bg_img_lbl.setText(os.path.basename(path))
            self._maybe_preview()

    def set_foreground_ready(self, ready: bool, method: str = ""):
        self._has_foreground = ready
        self.apply_btn.setEnabled(ready)
        self.cancel_btn.setEnabled(ready)
        if method:
            self.method_label.setText(f"Method: {method}")
        elif not ready:
            self.method_label.setText("Status: Not extracted yet")

    def selected_mode(self) -> str:
        return self.mode_combo.currentData()

    def solid_rgb(self) -> tuple[int, int, int]:
        return (self._solid_color.red(), self._solid_color.green(), self._solid_color.blue())

    def bg_image_path(self) -> str | None:
        return self._bg_image_path

    def blur_radius(self) -> float:
        return float(self.blur_slider.value())
