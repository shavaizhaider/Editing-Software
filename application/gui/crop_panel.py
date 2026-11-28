"""Pixel-preserving Crop inspector panel with aspect ratio presets, exact
integer coordinate spinboxes (x1, y1, x2, y2), live W x H math readout, and
Preview / Apply / Cancel actions.
"""
from __future__ import annotations

import numpy as np
from PyQt5 import QtCore, QtWidgets

from gui.canvas import ASPECT_RATIOS


class CropPanel(QtWidgets.QWidget):
    aspectChanged = QtCore.pyqtSignal(object)          # float | None
    rectEdited = QtCore.pyqtSignal(int, int, int, int) # x1, y1, x2, y2
    resetRequested = QtCore.pyqtSignal()
    previewRequested = QtCore.pyqtSignal()
    applyRequested = QtCore.pyqtSignal()
    cancelRequested = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._img_w = 0
        self._img_h = 0

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        info = QtWidgets.QLabel(
            "Drag handles on the canvas or enter exact integer coordinates below.\n"
            "Cropping slices original pixels directly with zero resizing or resampling."
        )
        info.setWordWrap(True)
        info.setStyleSheet("color: #9a9ba5; font-size: 12px;")
        layout.addWidget(info)

        # Aspect ratio buttons
        ar_row = QtWidgets.QHBoxLayout()
        ar_row.addWidget(QtWidgets.QLabel("Aspect:"))
        self._ar_group = QtWidgets.QButtonGroup(self)
        for label, ratio in ASPECT_RATIOS.items():
            btn = QtWidgets.QPushButton(label)
            btn.setCheckable(True)
            if ratio is None:
                btn.setChecked(True)
            btn.setStyleSheet("padding: 4px 10px;")
            self._ar_group.addButton(btn)
            btn.clicked.connect(lambda _, r=ratio: self.aspectChanged.emit(r))
            ar_row.addWidget(btn)
        ar_row.addStretch(1)
        layout.addLayout(ar_row)

        # Exact integer coordinate spinboxes
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        self._spins = {}
        for idx, (key, title) in enumerate([("x1", "x₁ (Left)"), ("y1", "y₁ (Top)"), ("x2", "x₂ (Right)"), ("y2", "y₂ (Bottom)")]):
            r, c = divmod(idx, 2)
            lbl = QtWidgets.QLabel(title)
            sp = QtWidgets.QSpinBox()
            sp.setRange(0, 100000)
            sp.valueChanged.connect(self._on_spin_changed)
            grid.addWidget(lbl, r, c * 2)
            grid.addWidget(sp, r, c * 2 + 1)
            self._spins[key] = sp
        layout.addLayout(grid)

        self._math_label = QtWidgets.QLabel("")
        self._math_label.setObjectName("mathReadout")
        layout.addWidget(self._math_label)

        btn_row = QtWidgets.QHBoxLayout()
        self.reset_btn = QtWidgets.QPushButton("Full Image")
        self.reset_btn.clicked.connect(self.resetRequested.emit)

        self.preview_btn = QtWidgets.QPushButton("Preview Crop")
        self.preview_btn.setToolTip("Show exact cropped pixels in the Compare tab before applying")
        self.preview_btn.clicked.connect(self.previewRequested.emit)

        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.cancelRequested.emit)

        self.apply_btn = QtWidgets.QPushButton("Apply Crop")
        self.apply_btn.setObjectName("successButton")
        self.apply_btn.clicked.connect(self.applyRequested.emit)

        btn_row.addWidget(self.reset_btn)
        btn_row.addWidget(self.preview_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.apply_btn)
        layout.addLayout(btn_row)
        layout.addStretch(1)

        self.setEnabled(False)

    def set_image_bounds(self, width: int, height: int):
        self._img_w = width
        self._img_h = height
        self._spins["x1"].setRange(0, max(0, width - 1))
        self._spins["y1"].setRange(0, max(0, height - 1))
        self._spins["x2"].setRange(1, max(1, width))
        self._spins["y2"].setRange(1, max(1, height))
        self.setEnabled(width > 0 and height > 0)

    def set_rect(self, x1: int, y1: int, x2: int, y2: int):
        for k, val in [("x1", x1), ("y1", y1), ("x2", x2), ("y2", y2)]:
            self._spins[k].blockSignals(True)
            self._spins[k].setValue(val)
            self._spins[k].blockSignals(False)
        cw = max(0, x2 - x1)
        ch = max(0, y2 - y1)
        diag = float(np.hypot(cw, ch))
        self._math_label.setText(
            f"Width  = x₂ - x₁ = {x2} - {x1} = {cw} px\n"
            f"Height = y₂ - y₁ = {y2} - {y1} = {ch} px\n"
            f"Area   = {cw * ch:,} px²   |   Diagonal = √(W² + H²) = {diag:.2f} px\n"
            f"Source = {self._img_w} × {self._img_h} px   (exact slice arr[y₁:y₂, x₁:x₂])"
        )

    def _on_spin_changed(self):
        x1 = self._spins["x1"].value()
        y1 = self._spins["y1"].value()
        x2 = max(x1 + 1, self._spins["x2"].value())
        y2 = max(y1 + 1, self._spins["y2"].value())
        self.rectEdited.emit(x1, y1, x2, y2)
