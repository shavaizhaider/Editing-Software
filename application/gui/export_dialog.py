"""High-quality image export dialog supporting lossless PNG (with alpha
transparency preservation) and JPEG (with configurable quality and alpha
background flattening) at exact native image resolution.
"""
from __future__ import annotations

import os

from PIL import Image
from PyQt5 import QtCore, QtWidgets

from core.image_ops import export_image


class ExportDialog(QtWidgets.QDialog):
    def __init__(self, image: Image.Image, default_dir: str = "", default_base: str = "edited", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export Image")
        self.setModal(True)
        self.resize(440, 290)
        self._image = image
        self._default_dir = default_dir or os.path.expanduser("~")
        self._default_base = default_base
        self.saved_path: str | None = None
        self.saved_info: tuple[int, int, str] | None = None

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(10)

        # Resolution & Mode card
        info_lbl = QtWidgets.QLabel(
            f"Output Resolution: <b>{image.width} × {image.height} px</b> (100% preserved, no resizing)<br>"
            f"Color Mode: <b>{image.mode}</b>"
            + (" (Alpha transparency supported in PNG)" if image.mode == "RGBA" else "")
        )
        info_lbl.setObjectName("subCard")
        info_lbl.setStyleSheet("padding: 10px;")
        layout.addWidget(info_lbl)

        form = QtWidgets.QFormLayout()
        self.format_combo = QtWidgets.QComboBox()
        self.format_combo.addItem("PNG — Lossless (Recommended)", "PNG")
        self.format_combo.addItem("JPEG — Compressed (.jpg)", "JPEG")
        self.format_combo.currentIndexChanged.connect(self._on_format_changed)
        form.addRow("Format:", self.format_combo)

        q_row = QtWidgets.QHBoxLayout()
        self.quality_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.quality_slider.setRange(50, 100)
        self.quality_slider.setValue(95)
        self.quality_lbl = QtWidgets.QLabel("95%")
        self.quality_lbl.setFixedWidth(40)
        self.quality_slider.valueChanged.connect(lambda v: self.quality_lbl.setText(f"{v}%"))
        q_row.addWidget(self.quality_slider)
        q_row.addWidget(self.quality_lbl)
        self.quality_widget = QtWidgets.QWidget()
        self.quality_widget.setLayout(q_row)
        form.addRow("JPEG Quality:", self.quality_widget)

        self.bg_combo = QtWidgets.QComboBox()
        self.bg_combo.addItem("White (#FFFFFF)", (255, 255, 255))
        self.bg_combo.addItem("Black (#000000)", (0, 0, 0))
        form.addRow("Alpha Fill (JPEG):", self.bg_combo)
        layout.addLayout(form)

        self.alpha_note = QtWidgets.QLabel(
            "Note: JPEG does not support transparency; transparent pixels will use the selected fill color."
        )
        self.alpha_note.setWordWrap(True)
        self.alpha_note.setStyleSheet("color: #9a9ba5; font-size: 11.5px;")
        layout.addWidget(self.alpha_note)

        layout.addStretch(1)

        btns = QtWidgets.QHBoxLayout()
        cancel_btn = QtWidgets.QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        export_btn = QtWidgets.QPushButton("Save As…")
        export_btn.setObjectName("primaryButton")
        export_btn.clicked.connect(self._do_export)
        btns.addStretch(1)
        btns.addWidget(cancel_btn)
        btns.addWidget(export_btn)
        layout.addLayout(btns)

        self._on_format_changed()

    def _on_format_changed(self):
        is_jpeg = self.format_combo.currentData() == "JPEG"
        self.quality_widget.setEnabled(is_jpeg)
        self.bg_combo.setEnabled(is_jpeg and self._image.mode == "RGBA")
        self.alpha_note.setVisible(is_jpeg and self._image.mode == "RGBA")

    def _do_export(self):
        fmt = self.format_combo.currentData()
        ext = ".png" if fmt == "PNG" else ".jpg"
        filt = "PNG Image (*.png)" if fmt == "PNG" else "JPEG Image (*.jpg *.jpeg)"
        suggested = os.path.join(self._default_dir, f"{self._default_base}_edited{ext}")

        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export Edited Image", suggested, filt)
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ext

        try:
            w, h, used_fmt = export_image(
                self._image,
                path,
                fmt=fmt,
                jpeg_quality=self.quality_slider.value(),
                jpeg_bg=self.bg_combo.currentData(),
            )
            # Reopen briefly to validate readability & exact dimensions
            with Image.open(path) as check:
                if check.size != (w, h):
                    raise RuntimeError(f"Exported dimension mismatch: {check.size} vs {(w, h)}")
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Export Failed", f"Could not save image:\n{exc}")
            return

        self.saved_path = path
        self.saved_info = (w, h, used_fmt)
        QtWidgets.QMessageBox.information(
            self,
            "Export Successful",
            f"Saved {used_fmt} image at {w} × {h} px:\n{path}",
        )
        self.accept()
