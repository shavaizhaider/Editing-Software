"""Non-destructive post-processing controls: brightness, contrast, saturation,
sharpness, grayscale, and basic filters, with live preview and Apply / Cancel /
Reset workflow.
"""
from PyQt5 import QtCore, QtWidgets

from core.image_ops import FILTER_NAMES

_SLIDERS = [
    ("brightness", "Brightness"),
    ("contrast", "Contrast"),
    ("saturation", "Saturation"),
    ("sharpness", "Sharpness"),
]

DEBOUNCE_MS = 50


class AdjustmentsPanel(QtWidgets.QWidget):
    changed = QtCore.pyqtSignal()
    applied = QtCore.pyqtSignal()
    cancelled = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._sliders = {}
        self._value_labels = {}

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(8)

        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)

        for row, (key, label) in enumerate(_SLIDERS):
            name_label = QtWidgets.QLabel(label)
            name_label.setFixedWidth(78)
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            slider.setRange(0, 200)
            slider.setValue(100)
            slider.setToolTip(f"{label}: 100% = unchanged")
            value_label = QtWidgets.QLabel("100%")
            value_label.setFixedWidth(40)

            slider.valueChanged.connect(
                lambda v, k=key, lbl=value_label: self._on_value_changed(k, v, lbl)
            )

            grid.addWidget(name_label, row, 0)
            grid.addWidget(slider, row, 1)
            grid.addWidget(value_label, row, 2)

            self._sliders[key] = slider
            self._value_labels[key] = value_label

        outer.addLayout(grid)

        options_row = QtWidgets.QHBoxLayout()
        self.grayscale_check = QtWidgets.QCheckBox("Grayscale")
        self.grayscale_check.setToolTip("Convert luminance to grayscale")
        self.grayscale_check.toggled.connect(lambda _: self._debounce.start())
        options_row.addWidget(self.grayscale_check)

        options_row.addSpacing(12)
        options_row.addWidget(QtWidgets.QLabel("Filter:"))
        self.filter_combo = QtWidgets.QComboBox()
        self.filter_combo.addItems(FILTER_NAMES)
        self.filter_combo.currentTextChanged.connect(lambda _: self._debounce.start())
        options_row.addWidget(self.filter_combo, 1)
        outer.addLayout(options_row)

        btn_row = QtWidgets.QHBoxLayout()
        self.reset_button = QtWidgets.QPushButton("Reset")
        self.reset_button.setToolTip("Reset all adjustment sliders and filters")
        self.reset_button.clicked.connect(self.reset)

        self.cancel_button = QtWidgets.QPushButton("Cancel")
        self.cancel_button.setToolTip("Discard unapplied adjustment preview")
        self.cancel_button.clicked.connect(self._on_cancel)

        self.apply_button = QtWidgets.QPushButton("Apply Adjustments")
        self.apply_button.setObjectName("successButton")
        self.apply_button.setToolTip("Commit adjustments to the working image")
        self.apply_button.clicked.connect(self.applied.emit)

        btn_row.addWidget(self.reset_button)
        btn_row.addStretch(1)
        btn_row.addWidget(self.cancel_button)
        btn_row.addWidget(self.apply_button)
        outer.addLayout(btn_row)
        outer.addStretch(1)

        self._debounce = QtCore.QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(DEBOUNCE_MS)
        self._debounce.timeout.connect(self.changed.emit)

        self.setEnabled(False)

    def _on_value_changed(self, key, value, label):
        label.setText(f"{value}%")
        self._debounce.start()

    def _on_cancel(self):
        self.reset(emit_signal=False)
        self.cancelled.emit()

    def factors(self) -> dict:
        data = {key: self._sliders[key].value() / 100.0 for key, _ in _SLIDERS}
        data["grayscale"] = self.grayscale_check.isChecked()
        data["filter_name"] = self.filter_combo.currentText()
        return data

    def is_identity(self) -> bool:
        f = self.factors()
        return (
            all(f[k] == 1.0 for k, _ in _SLIDERS)
            and not f["grayscale"]
            and f["filter_name"] == "None"
        )

    def reset(self, emit_signal: bool = True):
        for key, _ in _SLIDERS:
            self._sliders[key].blockSignals(True)
            self._sliders[key].setValue(100)
            self._value_labels[key].setText("100%")
            self._sliders[key].blockSignals(False)
        self.grayscale_check.blockSignals(True)
        self.grayscale_check.setChecked(False)
        self.grayscale_check.blockSignals(False)
        self.filter_combo.blockSignals(True)
        self.filter_combo.setCurrentIndex(0)
        self.filter_combo.blockSignals(False)
        if emit_signal:
            self.changed.emit()
