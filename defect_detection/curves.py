"""
curves.py  -  small live line chart (no plotting library needed).

ChartWidget.set_series({"name": [values or None per point]}, xs)
Hover shows the step and the values.  (From Part Train, with steps instead of
epochs.)
"""
import math

from PyQt6.QtCore import Qt, QPointF, QRectF
from PyQt6.QtGui import QPainter, QColor, QPen, QFont, QPainterPath
from PyQt6.QtWidgets import QWidget

COLORS = ["#4f7cff", "#10b981", "#f59e0b", "#f43f5e", "#8b5cf6", "#06b6d4",
          "#eab308", "#ec4899"]


class ChartWidget(QWidget):
    def __init__(self, title="", percent=False, parent=None):
        super().__init__(parent)
        self.title = title
        self.percent = percent
        self.series = {}
        self.colors = {}
        self.best_key = None
        self.hover = None
        self.xs = []
        self.setMinimumSize(230, 150)
        self.setMouseTracking(True)

    def set_series(self, series, xs=None, best_key=None):
        self.xs = list(xs or [])
        self.series = {k: list(v) for k, v in series.items()
                       if any(x is not None for x in v)}
        for i, k in enumerate(self.series):
            self.colors.setdefault(k, COLORS[len(self.colors) % len(COLORS)])
        self.best_key = best_key
        self.update()

    def _range(self):
        vals = [x for v in self.series.values() for x in v
                if x is not None and not math.isnan(x)]
        if not vals:
            return 0.0, 1.0
        lo, hi = min(vals), max(vals)
        if self.percent:
            lo, hi = 0.0, max(1.0, hi)
        if hi - lo < 1e-9:
            hi = lo + 1.0
        pad = 0.05 * (hi - lo)
        return (lo - pad if not self.percent else lo), hi + pad

    def _plot_rect(self):
        return QRectF(44, 24, max(10, self.width() - 56),
                      max(10, self.height() - 52))

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#0d1024"))
        f = QFont()
        f.setPointSize(8)
        p.setFont(f)
        p.setPen(QColor("#cfd3f5"))
        p.drawText(8, 15, self.title)
        r = self._plot_rect()
        n = max((len(v) for v in self.series.values()), default=0)
        lo, hi = self._range()
        p.setPen(QPen(QColor("#272c58"), 1))
        for k in range(5):
            y = r.bottom() - r.height() * k / 4
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            v = lo + (hi - lo) * k / 4
            p.setPen(QColor("#6f78a8"))
            p.drawText(QRectF(0, y - 7, 40, 14),
                       Qt.AlignmentFlag.AlignRight,
                       f"{100 * v:.0f}%" if self.percent else
                       (f"{v:.2f}" if abs(v) < 10 else f"{v:.0f}"))
            p.setPen(QPen(QColor("#272c58"), 1))
        if n == 0:
            p.setPen(QColor("#6f78a8"))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "no data yet")
            return

        def X(i):
            return r.left() + (r.width() * i / max(1, n - 1) if n > 1
                               else r.width() / 2)

        def Y(v):
            return r.bottom() - r.height() * (v - lo) / (hi - lo)
        p.setPen(QColor("#6f78a8"))
        p.drawText(QRectF(r.left(), r.bottom() + 2, r.width(), 14),
                   Qt.AlignmentFlag.AlignRight, f"step {self.xs[-1] if self.xs else n}")
        p.drawText(QRectF(r.left(), r.bottom() + 2, 60, 14),
                   Qt.AlignmentFlag.AlignLeft,
                   str(self.xs[0] if self.xs else 1))
        lx = r.left()
        for k, vals in self.series.items():
            col = QColor(self.colors[k])
            path = QPainterPath()
            started = False
            for i, v in enumerate(vals):
                if v is None or math.isnan(v):
                    started = False
                    continue
                pt = QPointF(X(i), Y(v))
                if not started:
                    path.moveTo(pt)
                    started = True
                else:
                    path.lineTo(pt)
            p.setPen(QPen(col, 2))
            p.drawPath(path)
            if len(vals) == 1 and vals[0] is not None:
                p.setBrush(col)
                p.drawEllipse(QPointF(X(0), Y(vals[0])), 3, 3)
            if k == self.best_key:
                good = [(v, i) for i, v in enumerate(vals) if v is not None]
                if good:
                    v, i = max(good)
                    p.setBrush(col)
                    p.setPen(QPen(QColor("white"), 1))
                    p.drawEllipse(QPointF(X(i), Y(v)), 4.5, 4.5)
            # legend
            p.setPen(col)
            txt = k
            p.drawText(QPointF(lx, self.height() - 6), "■ " + txt)
            lx += 14 + p.fontMetrics().horizontalAdvance(txt) + 12
        if self.hover is not None and 0 <= self.hover < n:
            x = X(self.hover)
            p.setPen(QPen(QColor(255, 255, 255, 80), 1, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            lines = [f"step {self.xs[self.hover]}" if self.hover < len(self.xs)
                     else f"point {self.hover + 1}"]
            for k, vals in self.series.items():
                v = vals[self.hover] if self.hover < len(vals) else None
                if v is not None:
                    lines.append(f"{k}: " + (f"{100 * v:.1f}%" if self.percent
                                             else f"{v:.4g}"))
            w = max(p.fontMetrics().horizontalAdvance(t) for t in lines) + 12
            h = 14 * len(lines) + 6
            bx = min(x + 8, self.width() - w - 2)
            p.fillRect(QRectF(bx, r.top(), w, h), QColor(20, 22, 48, 230))
            p.setPen(QColor("#eef0ff"))
            for i, t in enumerate(lines):
                p.drawText(QPointF(bx + 6, r.top() + 14 + 14 * i), t)

    def mouseMoveEvent(self, e):
        r = self._plot_rect()
        n = max((len(v) for v in self.series.values()), default=0)
        if n == 0 or not r.contains(e.position()):
            self.hover = None
        else:
            self.hover = int(round((e.position().x() - r.left())
                                   / max(1e-6, r.width()) * max(1, n - 1)))
        self.update()

    def leaveEvent(self, _e):
        self.hover = None
        self.update()
