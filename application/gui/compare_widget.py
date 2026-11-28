"""Original vs Edited comparison widget with multiple inspection modes:
  * Slider       - Interactive drag-to-reveal wipe between Original and Edited
  * Side-by-Side - Both images rendered simultaneously with dimension badges
  * Original     - Full view of untouched Original image
  * Edited       - Full view of current Edited result

Gracefully handles differing dimensions (e.g., after pixel-preserving crop).
"""
from __future__ import annotations

from PIL import Image
from PyQt5 import QtCore, QtGui, QtWidgets

from gui.canvas import draw_checkerboard, pil_to_qimage

COMPARE_SLIDER = "slider"
COMPARE_SIDE_BY_SIDE = "side_by_side"
COMPARE_ORIGINAL = "original"
COMPARE_EDITED = "edited"


class _CompareCanvas(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(220, 220)
        self._before: QtGui.QImage | None = None
        self._after: QtGui.QImage | None = None
        self._before_has_alpha = False
        self._after_has_alpha = False
        self._mode = COMPARE_SLIDER
        self._split = 0.5
        self._dragging = False
        self.setMouseTracking(True)

    def set_mode(self, mode: str):
        self._mode = mode
        self.update()

    def set_images(self, before: Image.Image, after: Image.Image):
        self._before_has_alpha = before.mode == "RGBA"
        self._after_has_alpha = after.mode == "RGBA"
        self._before = pil_to_qimage(before)
        self._after = pil_to_qimage(after)
        self._split = 0.5
        self.update()

    def set_after_image(self, after: Image.Image):
        if self._before is None:
            return
        self._after_has_alpha = after.mode == "RGBA"
        self._after = pil_to_qimage(after)
        self.update()

    def has_images(self) -> bool:
        return self._before is not None and self._after is not None

    def clear(self):
        self._before = None
        self._after = None
        self.update()

    @staticmethod
    def _fit_rect(img: QtGui.QImage, bounds: QtCore.QRectF) -> QtCore.QRectF:
        iw, ih = max(1, img.width()), max(1, img.height())
        bw, bh = max(1.0, bounds.width()), max(1.0, bounds.height())
        scale = min(bw / iw, bh / ih)
        w, h = iw * scale, ih * scale
        x = bounds.left() + (bw - w) / 2.0
        y = bounds.top() + (bh - h) / 2.0
        return QtCore.QRectF(x, y, w, h)

    def _draw_one(self, painter: QtGui.QPainter, img: QtGui.QImage, has_alpha: bool, bounds: QtCore.QRectF, tag: str):
        rect = self._fit_rect(img, bounds)
        if has_alpha:
            draw_checkerboard(painter, rect)
        painter.drawImage(rect, img)
        label = f"{tag} ({img.width()}×{img.height()})"
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(label) + 12
        badge = QtCore.QRectF(rect.left() + 6, rect.top() + 6, tw, fm.height() + 4)
        painter.fillRect(badge, QtGui.QColor(13, 17, 23, 195))
        painter.setPen(QtGui.QColor(233, 233, 236))
        painter.drawText(badge, QtCore.Qt.AlignCenter, label)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), self.palette().window())

        if not self.has_images():
            painter.setPen(self.palette().color(QtGui.QPalette.Disabled, QtGui.QPalette.WindowText))
            painter.drawText(
                self.rect(),
                QtCore.Qt.AlignCenter,
                "Edited result & comparison will appear here",
            )
            return

        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        full = QtCore.QRectF(self.rect()).adjusted(4, 4, -4, -4)

        if self._mode == COMPARE_ORIGINAL:
            self._draw_one(painter, self._before, self._before_has_alpha, full, "Original")
            return

        if self._mode == COMPARE_EDITED:
            self._draw_one(painter, self._after, self._after_has_alpha, full, "Edited")
            return

        same_dims = (
            self._before.width() == self._after.width()
            and self._before.height() == self._after.height()
        )
        if self._mode == COMPARE_SIDE_BY_SIDE or not same_dims:
            gap = 8.0
            half_w = max(10.0, (full.width() - gap) / 2.0)
            left_bounds = QtCore.QRectF(full.left(), full.top(), half_w, full.height())
            right_bounds = QtCore.QRectF(full.left() + half_w + gap, full.top(), half_w, full.height())
            self._draw_one(painter, self._before, self._before_has_alpha, left_bounds, "Original")
            self._draw_one(painter, self._after, self._after_has_alpha, right_bounds, "Edited")
            if not same_dims and self._mode == COMPARE_SLIDER:
                note = "Dimensions differ after crop/transform — showing side-by-side"
                painter.setPen(QtGui.QColor(154, 155, 165))
                painter.drawText(
                    QtCore.QRectF(full.left(), full.bottom() - 18, full.width(), 18),
                    QtCore.Qt.AlignCenter,
                    note,
                )
            return

        # Slider mode with matching dimensions
        rect = self._fit_rect(self._before, full)
        split_x = rect.left() + rect.width() * self._split

        if self._after_has_alpha or self._before_has_alpha:
            draw_checkerboard(painter, rect)
        painter.drawImage(rect, self._after)

        before_clip = QtCore.QRectF(rect.left(), rect.top(), split_x - rect.left(), rect.height())
        painter.save()
        painter.setClipRect(before_clip)
        painter.drawImage(rect, self._before)
        painter.restore()

        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 2))
        painter.drawLine(QtCore.QPointF(split_x, rect.top()), QtCore.QPointF(split_x, rect.bottom()))

        painter.setBrush(QtGui.QColor(255, 255, 255))
        painter.drawEllipse(QtCore.QPointF(split_x, rect.center().y()), 9, 9)

        painter.setPen(QtGui.QColor(255, 255, 255))
        painter.drawText(rect.adjusted(8, 6, 0, 0), QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop, "Original")
        painter.drawText(rect.adjusted(0, 6, -8, 0), QtCore.Qt.AlignRight | QtCore.Qt.AlignTop, "Edited")

    def mousePressEvent(self, event):
        if self.has_images() and self._mode == COMPARE_SLIDER and event.button() == QtCore.Qt.LeftButton:
            self._dragging = True
            self._update_split_from_x(event.pos().x())

    def mouseMoveEvent(self, event):
        if self._dragging:
            self._update_split_from_x(event.pos().x())

    def mouseReleaseEvent(self, event):
        self._dragging = False

    def _update_split_from_x(self, x: float):
        if self._before is None:
            return
        full = QtCore.QRectF(self.rect()).adjusted(4, 4, -4, -4)
        rect = self._fit_rect(self._before, full)
        if rect.width() <= 0:
            return
        frac = (x - rect.left()) / rect.width()
        self._split = min(max(frac, 0.0), 1.0)
        self.update()


class CompareWidget(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        bar = QtWidgets.QHBoxLayout()
        bar.setSpacing(4)
        bar.addWidget(QtWidgets.QLabel("View:"))
        self._group = QtWidgets.QButtonGroup(self)
        self._buttons = {}
        for mode_id, label in [
            (COMPARE_SLIDER, "Before / After Slider"),
            (COMPARE_SIDE_BY_SIDE, "Side-by-Side"),
            (COMPARE_ORIGINAL, "Original"),
            (COMPARE_EDITED, "Edited"),
        ]:
            btn = QtWidgets.QPushButton(label)
            btn.setCheckable(True)
            btn.setStyleSheet("padding: 4px 10px; font-size: 12px;")
            self._group.addButton(btn)
            self._buttons[mode_id] = btn
            btn.clicked.connect(lambda _, m=mode_id: self._set_mode(m))
            bar.addWidget(btn)
        self._buttons[COMPARE_SLIDER].setChecked(True)
        bar.addStretch(1)

        self._dim_label = QtWidgets.QLabel("")
        self._dim_label.setObjectName("coordBadge")
        bar.addWidget(self._dim_label)
        layout.addLayout(bar)

        self._canvas = _CompareCanvas()
        layout.addWidget(self._canvas, 1)

    def _set_mode(self, mode: str):
        self._canvas.set_mode(mode)

    def set_images(self, before: Image.Image, after: Image.Image):
        self._canvas.set_images(before, after)
        self._dim_label.setText(
            f"Orig: {before.width}×{before.height}  |  Edited: {after.width}×{after.height}"
        )

    def set_after_image(self, after: Image.Image):
        self._canvas.set_after_image(after)
        if self._canvas._before is not None:
            bw, bh = self._canvas._before.width(), self._canvas._before.height()
            self._dim_label.setText(
                f"Orig: {bw}×{bh}  |  Edited: {after.width}×{after.height}"
            )

    def has_images(self) -> bool:
        return self._canvas.has_images()

    def clear(self):
        self._canvas.clear()
        self._dim_label.setText("")
