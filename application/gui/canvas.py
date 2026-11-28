"""The interactive drawing, cropping, and coordinate-inspection surface.

Supports three canvas interaction modes while keeping the mask stored at the
photo's NATIVE resolution:
  * MODE_MASK  - Freehand / Rectangle / Ellipse / Eraser mask painting + brush preview
  * MODE_CROP  - Pixel-preserving integer crop box with 8 draggable handles,
                 inside-box drag, and optional aspect ratio constraint
  * MODE_RULER - Two-point Euclidean distance & coordinate inspector
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from PyQt5 import QtCore, QtGui, QtWidgets

HOLE_COLOR = QtGui.QColor(220, 40, 40, 130)  # translucent red = "hole"
MAX_UNDO_DEPTH = 25

TOOL_FREEHAND = "freehand"
TOOL_RECTANGLE = "rectangle"
TOOL_ELLIPSE = "ellipse"

MODE_MASK = "mask"
MODE_CROP = "crop"
MODE_RULER = "ruler"

ASPECT_RATIOS = {
    "Free": None,
    "1:1": 1.0,
    "4:3": 4.0 / 3.0,
    "3:2": 3.0 / 2.0,
    "16:9": 16.0 / 9.0,
}

_HANDLE_SIZE = 9
_HANDLE_HIT = 12


def pil_to_qimage(pil_image: Image.Image) -> QtGui.QImage:
    """Convert PIL RGB or RGBA image to detached QImage."""
    if pil_image.mode == "RGBA":
        rgba = pil_image.convert("RGBA")
        data = rgba.tobytes("raw", "RGBA")
        qimg = QtGui.QImage(
            data, rgba.width, rgba.height, rgba.width * 4, QtGui.QImage.Format_RGBA8888
        )
        return qimg.copy()
    rgb = pil_image.convert("RGB")
    data = rgb.tobytes("raw", "RGB")
    qimg = QtGui.QImage(
        data, rgb.width, rgb.height, rgb.width * 3, QtGui.QImage.Format_RGB888
    )
    return qimg.copy()


def draw_checkerboard(painter: QtGui.QPainter, rect: QtCore.QRectF, cell: int = 12):
    """Draw a subtle dark checkerboard behind transparent images."""
    painter.save()
    painter.setClipRect(rect)
    c1 = QtGui.QColor(46, 48, 54)
    c2 = QtGui.QColor(60, 62, 70)
    painter.fillRect(rect, c1)
    x0 = int(rect.left())
    y0 = int(rect.top())
    x1 = int(rect.right()) + cell
    y1 = int(rect.bottom()) + cell
    for row, y in enumerate(range(y0, y1, cell)):
        for col, x in enumerate(range(x0, x1, cell)):
            if (row + col) % 2 == 1:
                painter.fillRect(QtCore.QRectF(x, y, cell, cell), c2)
    painter.restore()


class MaskCanvas(QtWidgets.QWidget):
    maskChanged = QtCore.pyqtSignal()
    historyChanged = QtCore.pyqtSignal(bool, bool)  # can_undo, can_redo
    cursorInfoChanged = QtCore.pyqtSignal(int, int, str)  # x, y, pixel summary
    cropChanged = QtCore.pyqtSignal(int, int, int, int)   # x1, y1, x2, y2
    rulerChanged = QtCore.pyqtSignal(object, object)      # (x1,y1)|None, (x2,y2)|None

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(240, 240)
        self.setMouseTracking(True)
        self.setCursor(QtCore.Qt.CrossCursor)

        self._source_pil: Image.Image | None = None
        self._source_qimage: QtGui.QImage | None = None
        self._mask: QtGui.QImage | None = None  # ARGB32, alpha>0 == hole

        self._undo_stack: list[QtGui.QImage] = []
        self._redo_stack: list[QtGui.QImage] = []

        self.mode = MODE_MASK
        self.tool = TOOL_FREEHAND
        self.brush_display_size = 24
        self.eraser = False

        # Mask painting state
        self._drawing = False
        self._last_native_pt: QtCore.QPointF | None = None
        self._shape_start_native: QtCore.QPointF | None = None
        self._shape_end_native: QtCore.QPointF | None = None
        self._hover_native_pt: QtCore.QPointF | None = None

        # Crop state in integer native image coordinates [x1, y1, x2, y2]
        self._crop_rect: list[int] | None = None
        self._crop_aspect: float | None = None
        self._crop_drag_mode: str | None = None  # 'move','nw','n','ne','e','se','s','sw','w','new'
        self._crop_drag_start_native: QtCore.QPointF | None = None
        self._crop_start_rect: list[int] | None = None

        # Ruler state (two points in native image coordinates)
        self._ruler_p1: tuple[float, float] | None = None
        self._ruler_p2: tuple[float, float] | None = None
        self._ruler_dragging = False

        # cached geometry
        self._scale = 1.0
        self._offset = QtCore.QPointF(0, 0)

    # ------------------------------------------------------------------ API
    def has_image(self) -> bool:
        return self._source_pil is not None

    def set_image(self, pil_image: Image.Image, preserve_mode: bool = False):
        self._source_pil = pil_image.copy()
        self._source_qimage = pil_to_qimage(self._source_pil)
        self._mask = QtGui.QImage(self._source_qimage.size(), QtGui.QImage.Format_ARGB32)
        self._mask.fill(QtCore.Qt.transparent)
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._ruler_p1 = None
        self._ruler_p2 = None
        self._reset_crop_to_default()
        if not preserve_mode:
            self.mode = MODE_MASK
        self._recompute_geometry()
        self.historyChanged.emit(False, False)
        self.maskChanged.emit()
        self.rulerChanged.emit(None, None)
        self.update()

    def get_source_image(self) -> Image.Image:
        return self._source_pil

    def set_mode(self, mode: str):
        if mode not in (MODE_MASK, MODE_CROP, MODE_RULER):
            return
        self.mode = mode
        if mode == MODE_CROP and self._source_pil is not None and self._crop_rect is None:
            self._reset_crop_to_default()
        self._update_cursor()
        self.update()

    # --- Crop API ---
    def _reset_crop_to_default(self):
        if self._source_pil is None:
            self._crop_rect = None
            return
        w, h = self._source_pil.size
        pad_x = max(0, int(w * 0.1)) if w > 20 else 0
        pad_y = max(0, int(h * 0.1)) if h > 20 else 0
        self._crop_rect = [pad_x, pad_y, max(pad_x + 1, w - pad_x), max(pad_y + 1, h - pad_y)]
        if self._crop_aspect is not None:
            self.set_crop_aspect_ratio(self._crop_aspect)
        else:
            self.cropChanged.emit(*self._crop_rect)

    def reset_crop_full(self):
        if self._source_pil is None:
            return
        w, h = self._source_pil.size
        self._crop_rect = [0, 0, w, h]
        self.cropChanged.emit(*self._crop_rect)
        self.update()

    def get_crop_rect(self) -> tuple[int, int, int, int] | None:
        if self._crop_rect is None:
            return None
        return tuple(self._crop_rect)  # type: ignore[return-value]

    def set_crop_rect(self, x1: int, y1: int, x2: int, y2: int):
        if self._source_pil is None:
            return
        w, h = self._source_pil.size
        left = max(0, min(int(x1), w - 1))
        top = max(0, min(int(y1), h - 1))
        right = max(left + 1, min(int(x2), w))
        bottom = max(top + 1, min(int(y2), h))
        self._crop_rect = [left, top, right, bottom]
        self.cropChanged.emit(left, top, right, bottom)
        self.update()

    def set_crop_aspect_ratio(self, ratio: float | None):
        self._crop_aspect = ratio
        if self._source_pil is None or self._crop_rect is None or ratio is None:
            return
        w, h = self._source_pil.size
        x1, y1, x2, y2 = self._crop_rect
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        cw, ch = x2 - x1, y2 - y1
        # Fit aspect ratio inside current box or image bounds
        if cw / max(1, ch) > ratio:
            cw = max(1, int(round(ch * ratio)))
        else:
            ch = max(1, int(round(cw / ratio)))
        cw = min(cw, w)
        ch = min(ch, h)
        if cw / max(1, ch) > ratio:
            cw = max(1, int(round(ch * ratio)))
        else:
            ch = max(1, int(round(cw / ratio)))
        nx1 = max(0, min(int(round(cx - cw / 2.0)), w - cw))
        ny1 = max(0, min(int(round(cy - ch / 2.0)), h - ch))
        self._crop_rect = [nx1, ny1, nx1 + cw, ny1 + ch]
        self.cropChanged.emit(*self._crop_rect)
        self.update()

    # --- Ruler API ---
    def clear_ruler(self):
        self._ruler_p1 = None
        self._ruler_p2 = None
        self.rulerChanged.emit(None, None)
        self.update()

    # --- Mask API ---
    def _mask_alpha_array(self) -> np.ndarray:
        alpha_img = self._mask.convertToFormat(QtGui.QImage.Format_Alpha8)
        w, h, stride = alpha_img.width(), alpha_img.height(), alpha_img.bytesPerLine()
        ptr = alpha_img.constBits()
        ptr.setsize(stride * h)
        return np.frombuffer(ptr, dtype=np.uint8).reshape((h, stride))[:, :w].copy()

    def get_mask_image(self) -> Image.Image:
        """255 = keep, 0 = hole."""
        if self._mask is None:
            raise RuntimeError("No image loaded.")
        hole = self._mask_alpha_array() > 0
        arr = np.where(hole, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="L")

    def has_mask_strokes(self) -> bool:
        if self._mask is None:
            return False
        return bool(self._mask_alpha_array().any())

    def clear_mask(self):
        if self._mask is None:
            return
        self._push_undo()
        self._mask.fill(QtCore.Qt.transparent)
        self._redo_stack.clear()
        self._emit_history()
        self.maskChanged.emit()
        self.update()

    def set_tool(self, tool: str):
        self.tool = tool

    def set_brush_size(self, size: int):
        self.brush_display_size = max(1, size)
        self.update()

    def set_eraser(self, enabled: bool):
        self.eraser = enabled

    def undo(self):
        if not self._undo_stack:
            return
        self._redo_stack.append(self._mask.copy())
        self._mask = self._undo_stack.pop()
        self._emit_history()
        self.maskChanged.emit()
        self.update()

    def redo(self):
        if not self._redo_stack:
            return
        self._undo_stack.append(self._mask.copy())
        self._mask = self._redo_stack.pop()
        self._emit_history()
        self.maskChanged.emit()
        self.update()

    # ------------------------------------------------------------ internals
    def _emit_history(self):
        self.historyChanged.emit(bool(self._undo_stack), bool(self._redo_stack))

    def _push_undo(self):
        self._undo_stack.append(self._mask.copy())
        if len(self._undo_stack) > MAX_UNDO_DEPTH:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def _recompute_geometry(self):
        if self._source_qimage is None:
            return
        iw, ih = self._source_qimage.width(), self._source_qimage.height()
        ww, wh = max(1, self.width()), max(1, self.height())
        self._scale = min(ww / iw, wh / ih)
        disp_w, disp_h = iw * self._scale, ih * self._scale
        self._offset = QtCore.QPointF((ww - disp_w) / 2.0, (wh - disp_h) / 2.0)

    def resizeEvent(self, event):
        self._recompute_geometry()
        super().resizeEvent(event)

    def _widget_to_native(self, pt: QtCore.QPointF) -> QtCore.QPointF | None:
        if self._source_qimage is None or self._scale <= 0:
            return None
        x = (pt.x() - self._offset.x()) / self._scale
        y = (pt.y() - self._offset.y()) / self._scale
        return QtCore.QPointF(x, y)

    def _native_to_widget(self, x: float, y: float) -> QtCore.QPointF:
        return QtCore.QPointF(x * self._scale + self._offset.x(), y * self._scale + self._offset.y())

    def _brush_native_width(self) -> float:
        return max(1.0, self.brush_display_size / max(self._scale, 1e-6))

    def _update_cursor(self):
        self.setCursor(QtCore.Qt.CrossCursor)

    # ------------------------------------------------------------- painting
    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), self.palette().window())

        if self._source_qimage is None:
            painter.setPen(self.palette().color(QtGui.QPalette.Disabled, QtGui.QPalette.WindowText))
            painter.drawText(
                self.rect(),
                QtCore.Qt.AlignCenter,
                "Open an image to get started\n(PNG, JPG, JPEG — or drag & drop here)",
            )
            return

        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        target = QtCore.QRectF(
            self._offset,
            QtCore.QSizeF(
                self._source_qimage.width() * self._scale,
                self._source_qimage.height() * self._scale,
            ),
        )
        if self._source_pil is not None and self._source_pil.mode == "RGBA":
            draw_checkerboard(painter, target)
        painter.drawImage(target, self._source_qimage)

        if self.mode == MODE_MASK:
            painter.drawImage(target, self._mask)
            if self.tool in (TOOL_RECTANGLE, TOOL_ELLIPSE) and self._drawing and self._shape_start_native:
                pen = QtGui.QPen(QtGui.QColor(255, 255, 255, 210), 1.5, QtCore.Qt.DashLine)
                painter.setPen(pen)
                painter.setBrush(QtCore.Qt.NoBrush)
                r = self._native_rect_to_widget(self._shape_start_native, self._shape_end_native)
                if self.tool == TOOL_RECTANGLE:
                    painter.drawRect(r)
                else:
                    painter.drawEllipse(r)
            elif self.tool == TOOL_FREEHAND and self._hover_native_pt is not None:
                if self._point_in_image(self._hover_native_pt):
                    wpt = self._native_to_widget(self._hover_native_pt.x(), self._hover_native_pt.y())
                    rad = self.brush_display_size / 2.0
                    c = QtGui.QColor(255, 255, 255, 190) if not self.eraser else QtGui.QColor(91, 140, 255, 220)
                    painter.setPen(QtGui.QPen(c, 1.2))
                    painter.setBrush(QtCore.Qt.NoBrush)
                    painter.drawEllipse(wpt, rad, rad)

        elif self.mode == MODE_CROP and self._crop_rect is not None:
            self._paint_crop_overlay(painter, target)

        elif self.mode == MODE_RULER:
            self._paint_ruler_overlay(painter)

    def _paint_crop_overlay(self, painter: QtGui.QPainter, img_rect: QtCore.QRectF):
        x1, y1, x2, y2 = self._crop_rect
        tl = self._native_to_widget(x1, y1)
        br = self._native_to_widget(x2, y2)
        crop_w = QtCore.QRectF(tl, br)

        # Darken area outside crop rectangle
        outer = QtGui.QPainterPath()
        outer.addRect(img_rect)
        inner = QtGui.QPainterPath()
        inner.addRect(crop_w)
        dim_path = outer.subtracted(inner)
        painter.fillPath(dim_path, QtGui.QColor(0, 0, 0, 145))

        # Rule-of-thirds guides
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 70), 1, QtCore.Qt.DotLine))
        for frac in (1 / 3, 2 / 3):
            gx = crop_w.left() + crop_w.width() * frac
            gy = crop_w.top() + crop_w.height() * frac
            painter.drawLine(QtCore.QPointF(gx, crop_w.top()), QtCore.QPointF(gx, crop_w.bottom()))
            painter.drawLine(QtCore.QPointF(crop_w.left(), gy), QtCore.QPointF(crop_w.right(), gy))

        # Crop border
        painter.setPen(QtGui.QPen(QtGui.QColor(91, 140, 255), 2))
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawRect(crop_w)

        # 8 draggable handles
        painter.setPen(QtGui.QPen(QtGui.QColor(13, 17, 23), 1))
        painter.setBrush(QtGui.QColor(255, 255, 255))
        for _, pt in self._crop_handle_points(crop_w).items():
            painter.drawRect(
                QtCore.QRectF(
                    pt.x() - _HANDLE_SIZE / 2.0,
                    pt.y() - _HANDLE_SIZE / 2.0,
                    _HANDLE_SIZE,
                    _HANDLE_SIZE,
                )
            )

        # Dimension badge
        label = f"{x2 - x1} × {y2 - y1} px  ({x1},{y1})→({x2},{y2})"
        metrics = painter.fontMetrics()
        tw = metrics.horizontalAdvance(label) + 12
        th = metrics.height() + 6
        bx = max(img_rect.left() + 4, min(crop_w.left(), img_rect.right() - tw - 4))
        by = crop_w.top() - th - 4 if crop_w.top() - th - 4 >= img_rect.top() else crop_w.top() + 6
        badge_rect = QtCore.QRectF(bx, by, tw, th)
        painter.fillRect(badge_rect, QtGui.QColor(13, 17, 23, 210))
        painter.setPen(QtGui.QColor(233, 233, 236))
        painter.drawText(badge_rect, QtCore.Qt.AlignCenter, label)

    def _paint_ruler_overlay(self, painter: QtGui.QPainter):
        if self._ruler_p1 is None:
            return
        w1 = self._native_to_widget(*self._ruler_p1)
        painter.setPen(QtGui.QPen(QtGui.QColor(91, 140, 255), 2))
        painter.setBrush(QtGui.QColor(255, 255, 255))
        painter.drawEllipse(w1, 5, 5)
        if self._ruler_p2 is not None:
            w2 = self._native_to_widget(*self._ruler_p2)
            painter.drawLine(w1, w2)
            painter.drawEllipse(w2, 5, 5)
            dx = self._ruler_p2[0] - self._ruler_p1[0]
            dy = self._ruler_p2[1] - self._ruler_p1[1]
            dist = float(np.hypot(dx, dy))
            mid = QtCore.QPointF((w1.x() + w2.x()) / 2.0, (w1.y() + w2.y()) / 2.0)
            txt = f"d = {dist:.2f} px"
            rect = QtCore.QRectF(mid.x() - 48, mid.y() - 24, 96, 20)
            painter.fillRect(rect, QtGui.QColor(13, 17, 23, 210))
            painter.setPen(QtGui.QColor(233, 233, 236))
            painter.drawText(rect, QtCore.Qt.AlignCenter, txt)

    @staticmethod
    def _crop_handle_points(r: QtCore.QRectF) -> dict[str, QtCore.QPointF]:
        return {
            "nw": r.topLeft(),
            "n": QtCore.QPointF(r.center().x(), r.top()),
            "ne": r.topRight(),
            "e": QtCore.QPointF(r.right(), r.center().y()),
            "se": r.bottomRight(),
            "s": QtCore.QPointF(r.center().x(), r.bottom()),
            "sw": r.bottomLeft(),
            "w": QtCore.QPointF(r.left(), r.center().y()),
        }

    def _hit_crop_handle(self, widget_pt: QtCore.QPointF) -> str | None:
        if self._crop_rect is None:
            return None
        x1, y1, x2, y2 = self._crop_rect
        crop_w = QtCore.QRectF(self._native_to_widget(x1, y1), self._native_to_widget(x2, y2))
        for name, hpt in self._crop_handle_points(crop_w).items():
            if np.hypot(widget_pt.x() - hpt.x(), widget_pt.y() - hpt.y()) <= _HANDLE_HIT:
                return name
        if crop_w.contains(widget_pt):
            return "move"
        return "new"

    def _native_rect_to_widget(self, p1: QtCore.QPointF, p2: QtCore.QPointF) -> QtCore.QRectF:
        x1 = p1.x() * self._scale + self._offset.x()
        y1 = p1.y() * self._scale + self._offset.y()
        x2 = p2.x() * self._scale + self._offset.x()
        y2 = p2.y() * self._scale + self._offset.y()
        return QtCore.QRectF(
            QtCore.QPointF(min(x1, x2), min(y1, y2)),
            QtCore.QPointF(max(x1, x2), max(y1, y2)),
        )

    # --------------------------------------------------------------- mouse
    def mousePressEvent(self, event):
        if self._source_qimage is None or event.button() != QtCore.Qt.LeftButton:
            return
        wpt = QtCore.QPointF(event.pos())
        native = self._widget_to_native(wpt)
        if native is None:
            return

        if self.mode == MODE_CROP:
            hit = self._hit_crop_handle(wpt)
            clamped = self._clamp_to_image(native)
            self._crop_drag_mode = hit
            self._crop_drag_start_native = clamped
            self._crop_start_rect = list(self._crop_rect) if self._crop_rect else [0, 0, 1, 1]
            if hit == "new" and self._point_in_image(native):
                ix, iy = int(round(clamped.x())), int(round(clamped.y()))
                w, h = self._source_pil.size
                ix = min(ix, w - 1)
                iy = min(iy, h - 1)
                self._crop_rect = [ix, iy, ix + 1, iy + 1]
                self.cropChanged.emit(*self._crop_rect)
            self.update()
            return

        if self.mode == MODE_RULER:
            if not self._point_in_image(native):
                return
            clamped = self._clamp_to_image(native)
            pt = (round(clamped.x(), 1), round(clamped.y(), 1))
            self._ruler_p1 = pt
            self._ruler_p2 = pt
            self._ruler_dragging = True
            self.rulerChanged.emit(self._ruler_p1, self._ruler_p2)
            self.update()
            return

        # MODE_MASK
        if not self._point_in_image(native):
            return
        self._push_undo()
        self._drawing = True
        if self.tool == TOOL_FREEHAND:
            self._last_native_pt = native
            self._stroke_dab(native)
        else:
            self._shape_start_native = native
            self._shape_end_native = native
        self.update()

    def mouseMoveEvent(self, event):
        if self._source_qimage is None:
            return
        wpt = QtCore.QPointF(event.pos())
        native = self._widget_to_native(wpt)
        if native is not None:
            self._hover_native_pt = native
            self._emit_cursor_pixel_info(native)

        if self.mode == MODE_CROP:
            if self._crop_drag_mode and native is not None:
                self._update_crop_drag(self._clamp_to_image(native))
                self.update()
            else:
                self._update_crop_hover_cursor(wpt)
            return

        if self.mode == MODE_RULER:
            if self._ruler_dragging and native is not None:
                c = self._clamp_to_image(native)
                self._ruler_p2 = (round(c.x(), 1), round(c.y(), 1))
                self.rulerChanged.emit(self._ruler_p1, self._ruler_p2)
                self.update()
            return

        if not self._drawing or native is None:
            if self.mode == MODE_MASK and self.tool == TOOL_FREEHAND:
                self.update()
            return

        native = self._clamp_to_image(native)
        if self.tool == TOOL_FREEHAND:
            self._stroke_line(self._last_native_pt, native)
            self._last_native_pt = native
            self.maskChanged.emit()
        else:
            self._shape_end_native = native
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() != QtCore.Qt.LeftButton:
            return
        if self.mode == MODE_CROP:
            self._crop_drag_mode = None
            self.update()
            return
        if self.mode == MODE_RULER:
            self._ruler_dragging = False
            self.update()
            return
        if not self._drawing:
            return
        self._drawing = False
        if self.tool in (TOOL_RECTANGLE, TOOL_ELLIPSE) and self._shape_start_native:
            self._commit_shape(self._shape_start_native, self._shape_end_native)
            self._shape_start_native = None
            self._shape_end_native = None
        self._emit_history()
        self.maskChanged.emit()
        self.update()

    def leaveEvent(self, event):
        self._hover_native_pt = None
        self.update()
        super().leaveEvent(event)

    def _emit_cursor_pixel_info(self, native: QtCore.QPointF):
        if self._source_pil is None or not self._point_in_image(native):
            return
        w, h = self._source_pil.size
        ix = max(0, min(int(native.x()), w - 1))
        iy = max(0, min(int(native.y()), h - 1))
        px = self._source_pil.getpixel((ix, iy))
        if isinstance(px, tuple):
            if len(px) == 4:
                info = f"RGBA({px[0]}, {px[1]}, {px[2]}, {px[3]})"
            else:
                info = f"RGB({px[0]}, {px[1]}, {px[2]})"
        else:
            info = f"I({px})"
        self.cursorInfoChanged.emit(ix, iy, info)

    def _update_crop_hover_cursor(self, wpt: QtCore.QPointF):
        hit = self._hit_crop_handle(wpt)
        cursors = {
            "nw": QtCore.Qt.SizeFDiagCursor,
            "se": QtCore.Qt.SizeFDiagCursor,
            "ne": QtCore.Qt.SizeBDiagCursor,
            "sw": QtCore.Qt.SizeBDiagCursor,
            "n": QtCore.Qt.SizeVerCursor,
            "s": QtCore.Qt.SizeVerCursor,
            "e": QtCore.Qt.SizeHorCursor,
            "w": QtCore.Qt.SizeHorCursor,
            "move": QtCore.Qt.SizeAllCursor,
        }
        self.setCursor(cursors.get(hit, QtCore.Qt.CrossCursor))

    def _update_crop_drag(self, cur: QtCore.QPointF):
        if self._source_pil is None or self._crop_start_rect is None:
            return
        w, h = self._source_pil.size
        x1, y1, x2, y2 = self._crop_start_rect
        cx = int(round(cur.x()))
        cy = int(round(cur.y()))
        mode = self._crop_drag_mode

        if mode == "move":
            dx = int(round(cur.x() - self._crop_drag_start_native.x()))
            dy = int(round(cur.y() - self._crop_drag_start_native.y()))
            bw, bh = x2 - x1, y2 - y1
            nx1 = max(0, min(x1 + dx, w - bw))
            ny1 = max(0, min(y1 + dy, h - bh))
            self._crop_rect = [nx1, ny1, nx1 + bw, ny1 + bh]
            self.cropChanged.emit(*self._crop_rect)
            return

        if mode == "new":
            sx = int(round(self._crop_drag_start_native.x()))
            sy = int(round(self._crop_drag_start_native.y()))
            nx1, nx2 = min(sx, cx), max(sx, cx)
            ny1, ny2 = min(sy, cy), max(sy, cy)
            if self._crop_aspect is not None and (nx2 - nx1) > 0:
                desired_h = max(1, int(round((nx2 - nx1) / self._crop_aspect)))
                if cy >= sy:
                    ny2 = min(h, ny1 + desired_h)
                    nx2 = min(w, nx1 + max(1, int(round((ny2 - ny1) * self._crop_aspect))))
                else:
                    ny1 = max(0, ny2 - desired_h)
                    nx1 = max(0, nx2 - max(1, int(round((ny2 - ny1) * self._crop_aspect))))
            nx1 = max(0, min(nx1, w - 1))
            ny1 = max(0, min(ny1, h - 1))
            nx2 = max(nx1 + 1, min(nx2, w))
            ny2 = max(ny1 + 1, min(ny2, h))
            self._crop_rect = [nx1, ny1, nx2, ny2]
            self.cropChanged.emit(*self._crop_rect)
            return

        nx1, ny1, nx2, ny2 = x1, y1, x2, y2
        if "w" in mode:
            nx1 = max(0, min(cx, x2 - 1))
        if "e" in mode:
            nx2 = min(w, max(cx, x1 + 1))
        if "n" in mode:
            ny1 = max(0, min(cy, y2 - 1))
        if "s" in mode:
            ny2 = min(h, max(cy, y1 + 1))

        if self._crop_aspect is not None:
            cw = max(1, nx2 - nx1)
            ch = max(1, int(round(cw / self._crop_aspect)))
            if "n" in mode:
                ny1 = max(0, ny2 - ch)
                cw = max(1, int(round((ny2 - ny1) * self._crop_aspect)))
                nx1 = max(0, nx2 - cw) if "w" in mode else nx1
                nx2 = min(w, nx1 + cw)
            else:
                ny2 = min(h, ny1 + ch)
                cw = max(1, int(round((ny2 - ny1) * self._crop_aspect)))
                if "w" in mode:
                    nx1 = max(0, nx2 - cw)
                else:
                    nx2 = min(w, nx1 + cw)

        self._crop_rect = [nx1, ny1, max(nx1 + 1, nx2), max(ny1 + 1, ny2)]
        self.cropChanged.emit(*self._crop_rect)

    def _point_in_image(self, pt: QtCore.QPointF) -> bool:
        return 0 <= pt.x() <= self._source_qimage.width() and 0 <= pt.y() <= self._source_qimage.height()

    def _clamp_to_image(self, pt: QtCore.QPointF) -> QtCore.QPointF:
        x = min(max(pt.x(), 0), self._source_qimage.width())
        y = min(max(pt.y(), 0), self._source_qimage.height())
        return QtCore.QPointF(x, y)

    # ------------------------------------------------------------- drawing
    def _pen_for_stroke(self, width: float) -> QtGui.QPen:
        pen = QtGui.QPen()
        pen.setWidthF(width)
        pen.setCapStyle(QtCore.Qt.RoundCap)
        pen.setJoinStyle(QtCore.Qt.RoundJoin)
        pen.setColor(QtCore.Qt.transparent if self.eraser else HOLE_COLOR)
        return pen

    def _begin_mask_painter(self) -> QtGui.QPainter:
        p = QtGui.QPainter(self._mask)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        if self.eraser:
            p.setCompositionMode(QtGui.QPainter.CompositionMode_Clear)
        return p

    def _stroke_dab(self, pt: QtCore.QPointF):
        width = self._brush_native_width()
        p = self._begin_mask_painter()
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtCore.Qt.transparent if self.eraser else HOLE_COLOR)
        p.drawEllipse(pt, width / 2, width / 2)
        p.end()

    def _stroke_line(self, p1: QtCore.QPointF, p2: QtCore.QPointF):
        width = self._brush_native_width()
        p = self._begin_mask_painter()
        p.setPen(self._pen_for_stroke(width))
        p.drawLine(p1, p2)
        p.end()

    def _commit_shape(self, p1: QtCore.QPointF, p2: QtCore.QPointF):
        rect = QtCore.QRectF(
            QtCore.QPointF(min(p1.x(), p2.x()), min(p1.y(), p2.y())),
            QtCore.QPointF(max(p1.x(), p2.x()), max(p1.y(), p2.y())),
        )
        p = self._begin_mask_painter()
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtCore.Qt.transparent if self.eraser else HOLE_COLOR)
        if self.tool == TOOL_RECTANGLE:
            p.drawRect(rect)
        else:
            p.drawEllipse(rect)
        p.end()
