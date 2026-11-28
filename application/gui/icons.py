"""A small set of flat, single-color vector icons drawn at runtime with
QPainter. This keeps the toolbar visually consistent without shipping
binary icon assets or leaning on emoji/system font glyphs, which render
inconsistently across platforms and fonts.
"""
from PyQt5 import QtCore, QtGui

_CACHE = {}


def _build(draw_fn, size=28, stroke=2.0, color="#e9e9ec"):
    pixmap = QtGui.QPixmap(size, size)
    pixmap.fill(QtCore.Qt.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    pen = QtGui.QPen(QtGui.QColor(color))
    pen.setWidthF(stroke)
    pen.setCapStyle(QtCore.Qt.RoundCap)
    pen.setJoinStyle(QtCore.Qt.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(QtCore.Qt.NoBrush)
    draw_fn(painter, size)
    painter.end()
    return pixmap


def _open(p, s):
    tab = QtCore.QRectF(s * 0.16, s * 0.2, s * 0.34, s * 0.12)
    p.drawRoundedRect(tab, 2, 2)
    body = QtCore.QRectF(s * 0.16, s * 0.3, s * 0.68, s * 0.5)
    p.drawRoundedRect(body, 3, 3)


def _save(p, s):
    r = QtCore.QRectF(s * 0.18, s * 0.18, s * 0.64, s * 0.64)
    p.drawRoundedRect(r, 3, 3)
    notch = QtCore.QRectF(s * 0.5, s * 0.18, s * 0.24, s * 0.2)
    p.drawRect(notch)
    p.drawLine(QtCore.QPointF(s * 0.28, s * 0.62), QtCore.QPointF(s * 0.72, s * 0.62))


def _freehand(p, s):
    path = QtGui.QPainterPath()
    path.moveTo(s * 0.16, s * 0.72)
    path.cubicTo(s * 0.28, s * 0.28, s * 0.46, s * 0.88, s * 0.6, s * 0.36)
    path.cubicTo(s * 0.68, s * 0.14, s * 0.78, s * 0.24, s * 0.84, s * 0.3)
    p.drawPath(path)


def _rectangle(p, s):
    r = QtCore.QRectF(s * 0.2, s * 0.28, s * 0.6, s * 0.44)
    p.drawRoundedRect(r, 3, 3)


def _ellipse(p, s):
    r = QtCore.QRectF(s * 0.18, s * 0.22, s * 0.64, s * 0.56)
    p.drawEllipse(r)


def _eraser(p, s):
    p.save()
    p.translate(s * 0.5, s * 0.5)
    p.rotate(-35)
    r = QtCore.QRectF(-s * 0.28, -s * 0.16, s * 0.56, s * 0.32)
    p.drawRoundedRect(r, 4, 4)
    p.drawLine(QtCore.QPointF(-s * 0.28, s * 0.02), QtCore.QPointF(s * 0.28, s * 0.02))
    p.restore()


def _arrowhead(p, s, x, y, angle_deg):
    p.save()
    p.translate(x, y)
    p.rotate(angle_deg)
    a = s * 0.09
    path = QtGui.QPainterPath()
    path.moveTo(-a, -a)
    path.lineTo(a, 0)
    path.lineTo(-a, a)
    p.drawPath(path)
    p.restore()


def _undo(p, s):
    r = QtCore.QRectF(s * 0.2, s * 0.2, s * 0.6, s * 0.6)
    p.drawArc(r, 30 * 16, 260 * 16)
    _arrowhead(p, s, s * 0.24, s * 0.32, -150)


def _redo(p, s):
    r = QtCore.QRectF(s * 0.2, s * 0.2, s * 0.6, s * 0.6)
    p.drawArc(r, 150 * 16, -260 * 16)
    _arrowhead(p, s, s * 0.76, s * 0.32, -30)


def _clear(p, s):
    body = QtCore.QRectF(s * 0.28, s * 0.34, s * 0.44, s * 0.4)
    p.drawRoundedRect(body, 2, 2)
    p.drawLine(QtCore.QPointF(s * 0.2, s * 0.32), QtCore.QPointF(s * 0.8, s * 0.32))
    p.drawLine(QtCore.QPointF(s * 0.42, s * 0.32), QtCore.QPointF(s * 0.44, s * 0.2))
    p.drawLine(QtCore.QPointF(s * 0.58, s * 0.32), QtCore.QPointF(s * 0.56, s * 0.2))
    p.drawLine(QtCore.QPointF(s * 0.44, s * 0.2), QtCore.QPointF(s * 0.56, s * 0.2))


def _star(p, cx, cy, r):
    p.drawLine(QtCore.QPointF(cx - r, cy), QtCore.QPointF(cx + r, cy))
    p.drawLine(QtCore.QPointF(cx, cy - r), QtCore.QPointF(cx, cy + r))


def _wand(p, s):
    p.drawLine(QtCore.QPointF(s * 0.26, s * 0.8), QtCore.QPointF(s * 0.58, s * 0.44))
    _star(p, s * 0.7, s * 0.26, s * 0.14)
    _star(p, s * 0.85, s * 0.5, s * 0.07)


def _chip(p, s):
    body = QtCore.QRectF(s * 0.3, s * 0.3, s * 0.4, s * 0.4)
    p.drawRoundedRect(body, 2, 2)
    for f in (0.38, 0.5, 0.62):
        p.drawLine(QtCore.QPointF(s * f, s * 0.18), QtCore.QPointF(s * f, s * 0.3))
        p.drawLine(QtCore.QPointF(s * f, s * 0.7), QtCore.QPointF(s * f, s * 0.82))
        p.drawLine(QtCore.QPointF(s * 0.18, s * f), QtCore.QPointF(s * 0.3, s * f))
        p.drawLine(QtCore.QPointF(s * 0.7, s * f), QtCore.QPointF(s * 0.82, s * f))


def _crop(p, s):
    p.drawLine(QtCore.QPointF(s * 0.28, s * 0.14), QtCore.QPointF(s * 0.28, s * 0.72))
    p.drawLine(QtCore.QPointF(s * 0.28, s * 0.72), QtCore.QPointF(s * 0.86, s * 0.72))
    p.drawLine(QtCore.QPointF(s * 0.14, s * 0.28), QtCore.QPointF(s * 0.72, s * 0.28))
    p.drawLine(QtCore.QPointF(s * 0.72, s * 0.28), QtCore.QPointF(s * 0.72, s * 0.86))


def _ruler(p, s):
    p.save()
    p.translate(s * 0.5, s * 0.5)
    p.rotate(-45)
    r = QtCore.QRectF(-s * 0.38, -s * 0.14, s * 0.76, s * 0.28)
    p.drawRoundedRect(r, 2, 2)
    for x in (-0.22, -0.07, 0.08, 0.23):
        p.drawLine(QtCore.QPointF(s * x, -s * 0.14), QtCore.QPointF(s * x, -s * 0.02))
    p.restore()


def _background(p, s):
    back = QtCore.QRectF(s * 0.18, s * 0.18, s * 0.44, s * 0.44)
    p.drawRoundedRect(back, 2, 2)
    front = QtCore.QRectF(s * 0.38, s * 0.38, s * 0.44, s * 0.44)
    p.drawRoundedRect(front, 2, 2)


def _transform(p, s):
    r = QtCore.QRectF(s * 0.22, s * 0.22, s * 0.56, s * 0.56)
    p.drawArc(r, 40 * 16, 280 * 16)
    _arrowhead(p, s, s * 0.74, s * 0.32, 60)


def _math(p, s):
    path = QtGui.QPainterPath()
    path.moveTo(s * 0.72, s * 0.2)
    path.lineTo(s * 0.28, s * 0.2)
    path.lineTo(s * 0.54, s * 0.5)
    path.lineTo(s * 0.28, s * 0.8)
    path.lineTo(s * 0.72, s * 0.8)
    p.drawPath(path)


def _check(p, s):
    p.drawLine(QtCore.QPointF(s * 0.2, s * 0.54), QtCore.QPointF(s * 0.42, s * 0.74))
    p.drawLine(QtCore.QPointF(s * 0.42, s * 0.74), QtCore.QPointF(s * 0.8, s * 0.26))


def _close(p, s):
    p.drawLine(QtCore.QPointF(s * 0.24, s * 0.24), QtCore.QPointF(s * 0.76, s * 0.76))
    p.drawLine(QtCore.QPointF(s * 0.76, s * 0.24), QtCore.QPointF(s * 0.24, s * 0.76))


_DRAW_FNS = {
    "open": _open,
    "save": _save,
    "freehand": _freehand,
    "rectangle": _rectangle,
    "ellipse": _ellipse,
    "eraser": _eraser,
    "undo": _undo,
    "redo": _redo,
    "clear": _clear,
    "wand": _wand,
    "chip": _chip,
    "crop": _crop,
    "ruler": _ruler,
    "background": _background,
    "transform": _transform,
    "math": _math,
    "check": _check,
    "close": _close,
}


def get_icon(name: str, color: str = "#e9e9ec", size: int = 26) -> QtGui.QIcon:
    key = (name, color, size)
    if key not in _CACHE:
        _CACHE[key] = QtGui.QIcon(_build(_DRAW_FNS[name], size=size, color=color))
    return _CACHE[key]
