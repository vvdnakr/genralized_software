"""
views.py  -  zoomable picture view for the Colour Blob window (the same
behaviour as part_train/views.py, kept here so Colour Blob also works on a
PC without Part Train).

ZoomView: mouse wheel = zoom at the cursor, middle / right drag = move,
double-click = zoom; only the VISIBLE part of the picture is resized and
drawn, so big pictures stay smooth.  Subclasses draw on top with
render_overlay() and paint_extra().
"""
import cv2
import numpy as np
from PyQt6.QtCore import Qt, QPointF, pyqtSignal
from PyQt6.QtGui import QImage, QPainter, QColor, QFont
from PyQt6.QtWidgets import QWidget, QHBoxLayout, QPushButton, QLabel

C_FIELD = "#080a17"


def np_to_qimage(rgb_or_rgba):
    h, w = rgb_or_rgba.shape[:2]
    if rgb_or_rgba.ndim == 3 and rgb_or_rgba.shape[2] == 4:
        return QImage(rgb_or_rgba.data, w, h, 4 * w,
                      QImage.Format.Format_RGBA8888).copy()
    return QImage(rgb_or_rgba.data, w, h, 3 * w,
                  QImage.Format.Format_RGB888).copy()


class ZoomView(QWidget):
    view_changed = pyqtSignal()
    MAX_ZOOM = 40.0

    def __init__(self, parent=None, pan_with_left=True, placeholder=""):
        super().__init__(parent)
        self.setMinimumSize(200, 150)
        self.setMouseTracking(True)
        self.img = None
        self.zoom = 1.0
        self.pan = QPointF(0, 0)
        self._fit = True
        self.pan_with_left = pan_with_left
        self.placeholder = placeholder
        self._drag = None
        self._cache_key = None
        self._cache = None
        self._ov_version = 0

    def set_image(self, img, keep_view=True):
        same = (self.img is not None and img is not None
                and self.img.shape[:2] == img.shape[:2])
        self.img = img
        if not (keep_view and same):
            self._fit = True
            self.zoom = 1.0
        self._cache_key = None
        self.update()

    def invalidate(self):
        self._ov_version += 1
        self._cache_key = None
        self.update()

    def _base(self):
        if self.img is None:
            return 1.0
        h, w = self.img.shape[:2]
        return min(self.width() / w, self.height() / h)

    def scale(self):
        return self._base() * self.zoom

    def _origin(self):
        if self.img is not None and self._fit:
            h, w = self.img.shape[:2]
            s = self.scale()
            self.pan = QPointF((self.width() - w * s) / 2,
                               (self.height() - h * s) / 2)
            self._fit = False
        return self.pan

    def to_img(self, p):
        o, s = self._origin(), self.scale()
        return ((p.x() - o.x()) / s, (p.y() - o.y()) / s)

    def to_widget(self, x, y):
        o, s = self._origin(), self.scale()
        return QPointF(o.x() + x * s, o.y() + y * s)

    def resizeEvent(self, e):
        if self.zoom <= 1.0001:
            self._fit = True
        self._cache_key = None
        super().resizeEvent(e)

    def zoom_at(self, wx, wy, factor):
        if self.img is None:
            return
        before = self.to_img(QPointF(wx, wy))
        self.zoom = float(np.clip(self.zoom * factor, 0.25, self.MAX_ZOOM))
        s = self.scale()
        self.pan = QPointF(wx - before[0] * s, wy - before[1] * s)
        self._cache_key = None
        self.update()
        self.view_changed.emit()

    def zoom_in(self):
        self.zoom_at(self.width() / 2, self.height() / 2, 1.4)

    def zoom_out(self):
        self.zoom_at(self.width() / 2, self.height() / 2, 1 / 1.4)

    def fit(self):
        self.zoom = 1.0
        self._fit = True
        self._cache_key = None
        self.update()
        self.view_changed.emit()

    def one_to_one(self):
        if self.img is None:
            return
        self.zoom_at(self.width() / 2, self.height() / 2,
                     (1.0 / self._base()) / self.zoom)

    def render_overlay(self, x0, y0, x1, y1, dw, dh):
        return None

    def paint_extra(self, p):
        pass

    def _render(self):
        o, s = self._origin(), self.scale()
        h, w = self.img.shape[:2]
        x0 = max(0, int(np.floor(-o.x() / s)))
        y0 = max(0, int(np.floor(-o.y() / s)))
        x1 = min(w, int(np.ceil((self.width() - o.x()) / s)) + 1)
        y1 = min(h, int(np.ceil((self.height() - o.y()) / s)) + 1)
        key = (id(self.img), x0, y0, x1, y1, round(s, 6), self._ov_version,
               self.width(), self.height())
        if key == self._cache_key and self._cache is not None:
            return self._cache
        if x1 <= x0 or y1 <= y0:
            self._cache_key, self._cache = key, None
            return None
        dw = max(1, int(round((x1 - x0) * s)))
        dh = max(1, int(round((y1 - y0) * s)))
        crop = self.img[y0:y1, x0:x1]
        interp = (cv2.INTER_AREA if s < 1 else
                  cv2.INTER_NEAREST if s >= 3 else cv2.INTER_LINEAR)
        disp = cv2.resize(crop, (dw, dh), interpolation=interp)
        rgb = cv2.cvtColor(disp, cv2.COLOR_GRAY2RGB if disp.ndim == 2
                           else cv2.COLOR_BGR2RGB)
        ov = self.render_overlay(x0, y0, x1, y1, dw, dh)
        if ov is not None:
            a = ov[..., 3:4].astype(np.float32) / 255.0
            rgb = (rgb.astype(np.float32) * (1 - a)
                   + ov[..., :3].astype(np.float32) * a).astype(np.uint8)
        qimg = np_to_qimage(np.ascontiguousarray(rgb))
        pos = (o.x() + x0 * s, o.y() + y0 * s)
        self._cache_key, self._cache = key, (qimg, pos)
        return self._cache

    def paintEvent(self, _e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(C_FIELD))
        if self.img is None:
            p.setPen(QColor("#9aa3d0"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       self.placeholder)
            return
        r = self._render()
        if r is not None:
            qimg, (x, y) = r
            p.drawImage(QPointF(x, y), qimg)
        self.paint_extra(p)
        if abs(self.zoom - 1.0) > 0.01:
            p.setPen(QColor("#ffd43b"))
            f = QFont()
            f.setPointSize(8)
            f.setBold(True)
            p.setFont(f)
            p.drawText(8, self.height() - 8, f"{self.scale() * 100:.0f} %")

    def wheelEvent(self, e):
        f = 1.2 if e.angleDelta().y() > 0 else 1 / 1.2
        self.zoom_at(e.position().x(), e.position().y(), f)

    def _start_pan(self, e):
        self._drag = (e.position(), QPointF(self._origin()))

    def mousePressEvent(self, e):
        if self.img is None:
            return
        b = e.button()
        if b in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton) \
                or (b == Qt.MouseButton.LeftButton and self.pan_with_left):
            self._start_pan(e)

    def mouseMoveEvent(self, e):
        if self._drag is not None:
            start, pan0 = self._drag
            self.pan = pan0 + (e.position() - start)
            self._cache_key = None
            self.update()

    def mouseReleaseEvent(self, e):
        if self._drag is not None:
            self._drag = None
            self.view_changed.emit()

    def mouseDoubleClickEvent(self, e):
        if self.zoom > 1.01:
            self.fit()
        else:
            self.zoom_at(e.position().x(), e.position().y(), 3.0)


def _small_btn(text, fn, tip=""):
    b = QPushButton(text)
    b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    b.setFixedHeight(28)
    b.setMinimumWidth(38)
    b.setStyleSheet("QPushButton { background: #2a2e52; color: white;"
                    " border: none; border-radius: 6px; padding: 2px 10px;"
                    " font-weight: 600; } QPushButton:hover"
                    " { background: #3a4078; }")
    if tip:
        b.setToolTip(tip)
    b.clicked.connect(lambda *_: fn())
    return b


def zoom_bar(view, hint=True):
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(4)
    lay.addWidget(_small_btn("−", view.zoom_out, "Zoom out"))
    lay.addWidget(_small_btn("Fit", view.fit, "Whole picture"))
    lay.addWidget(_small_btn("1:1", view.one_to_one,
                             "1 picture pixel = 1 screen pixel"))
    lay.addWidget(_small_btn("+", view.zoom_in, "Zoom in"))
    if hint:
        l = QLabel("wheel = zoom · middle drag = move · double-click = zoom")
        l.setStyleSheet("color: #6f78a8; font-size: 8pt; padding-left: 6px;")
        lay.addWidget(l)
    lay.addStretch()
    return w
