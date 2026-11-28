"""Linear Algebra Matrix Transformation panel: rotation, scaling, translation,
and flipping backed by an explicit 3x3 homogeneous transformation matrix.
"""
from __future__ import annotations

import numpy as np
from PyQt5 import QtCore, QtWidgets


class TransformPanel(QtWidgets.QWidget):
    changed = QtCore.pyqtSignal()
    applied = QtCore.pyqtSignal()
    cancelled = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        quick_row = QtWidgets.QHBoxLayout()
        btn_ccw = QtWidgets.QPushButton("↺ 90°")
        btn_cw = QtWidgets.QPushButton("↻ 90°")
        self.flip_h_btn = QtWidgets.QPushButton("Flip H")
        self.flip_h_btn.setCheckable(True)
        self.flip_v_btn = QtWidgets.QPushButton("Flip V")
        self.flip_v_btn.setCheckable(True)
        btn_ccw.clicked.connect(lambda: self._bump_angle(-90))
        btn_cw.clicked.connect(lambda: self._bump_angle(90))
        self.flip_h_btn.toggled.connect(lambda _: self._debounce.start())
        self.flip_v_btn.toggled.connect(lambda _: self._debounce.start())
        quick_row.addWidget(btn_ccw)
        quick_row.addWidget(btn_cw)
        quick_row.addWidget(self.flip_h_btn)
        quick_row.addWidget(self.flip_v_btn)
        layout.addLayout(quick_row)

        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(10)

        self.angle_slider, self.angle_lbl = self._add_slider(grid, 0, "Rotation", -180, 180, 0, "°")
        self.scale_slider, self.scale_lbl = self._add_slider(grid, 1, "Scale", 25, 200, 100, "%")
        self.tx_slider, self.tx_lbl = self._add_slider(grid, 2, "Shift X", -300, 300, 0, "px")
        self.ty_slider, self.ty_lbl = self._add_slider(grid, 3, "Shift Y", -300, 300, 0, "px")
        layout.addLayout(grid)

        self.expand_check = QtWidgets.QCheckBox("Expand canvas to fit rotated/scaled bounds")
        self.expand_check.setChecked(True)
        self.expand_check.toggled.connect(lambda _: self._debounce.start())
        layout.addWidget(self.expand_check)

        self.matrix_label = QtWidgets.QLabel("3×3 Homogeneous Matrix M = I")
        self.matrix_label.setObjectName("mathReadout")
        layout.addWidget(self.matrix_label)

        btn_row = QtWidgets.QHBoxLayout()
        self.reset_btn = QtWidgets.QPushButton("Reset")
        self.reset_btn.clicked.connect(self.reset)
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self._on_cancel)
        self.apply_btn = QtWidgets.QPushButton("Apply Transform")
        self.apply_btn.setObjectName("successButton")
        self.apply_btn.clicked.connect(self.applied.emit)
        btn_row.addWidget(self.reset_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.apply_btn)
        layout.addLayout(btn_row)
        layout.addStretch(1)

        self._debounce = QtCore.QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(45)
        self._debounce.timeout.connect(self.changed.emit)

        self.setEnabled(False)

    def _add_slider(self, grid, row, title, low, high, default, suffix):
        grid.addWidget(QtWidgets.QLabel(title), row, 0)
        s = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        s.setRange(low, high)
        s.setValue(default)
        lbl = QtWidgets.QLabel(f"{default}{suffix}")
        lbl.setFixedWidth(48)
        s.valueChanged.connect(lambda v, l=lbl, sf=suffix: self._on_slider(l, v, sf))
        grid.addWidget(s, row, 1)
        grid.addWidget(lbl, row, 2)
        return s, lbl

    def _on_slider(self, lbl, value, suffix):
        lbl.setText(f"{value}{suffix}")
        self._debounce.start()

    def _bump_angle(self, delta: int):
        val = ((self.angle_slider.value() + delta + 180) % 360) - 180
        self.angle_slider.setValue(val)

    def _on_cancel(self):
        self.reset(emit_signal=False)
        self.cancelled.emit()

    def params(self) -> dict:
        return {
            "angle_deg": float(self.angle_slider.value()),
            "scale": self.scale_slider.value() / 100.0,
            "tx": float(self.tx_slider.value()),
            "ty": float(self.ty_slider.value()),
            "flip_h": self.flip_h_btn.isChecked(),
            "flip_v": self.flip_v_btn.isChecked(),
            "expand_canvas": self.expand_check.isChecked(),
        }

    def is_identity(self) -> bool:
        p = self.params()
        return (
            p["angle_deg"] == 0.0
            and p["scale"] == 1.0
            and p["tx"] == 0.0
            and p["ty"] == 0.0
            and not p["flip_h"]
            and not p["flip_v"]
        )

    def set_matrix_display(self, mat: np.ndarray):
        rows = ["  [ " + "  ".join(f"{v:8.3f}" for v in row) + " ]" for row in mat]
        self.matrix_label.setText(
            "3×3 Homogeneous Affine Matrix (x' = M · [x, y, 1]ᵀ):\n" + "\n".join(rows)
        )

    def reset(self, emit_signal: bool = True):
        for s, val, lbl, txt in [
            (self.angle_slider, 0, self.angle_lbl, "0°"),
            (self.scale_slider, 100, self.scale_lbl, "100%"),
            (self.tx_slider, 0, self.tx_lbl, "0px"),
            (self.ty_slider, 0, self.ty_lbl, "0px"),
        ]:
            s.blockSignals(True)
            s.setValue(val)
            lbl.setText(txt)
            s.blockSignals(False)
        self.flip_h_btn.blockSignals(True)
        self.flip_h_btn.setChecked(False)
        self.flip_h_btn.blockSignals(False)
        self.flip_v_btn.blockSignals(True)
        self.flip_v_btn.setChecked(False)
        self.flip_v_btn.blockSignals(False)
        self.set_matrix_display(np.eye(3))
        if emit_signal:
            self.changed.emit()
