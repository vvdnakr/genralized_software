"""
mask_editor.py  -  mark the parts in one shot.

Tools
    Box        drag a box around ONE part -> automatic cut (SAM / empty
               station / GrabCut).  The result becomes the selected part.
    Brush +    paint pixels that belong to the selected part
    Brush -    erase pixels from the selected part
    Hint       left click = "this is part", right click = "this is not
               part": the selected part is cut again with these hints
Zoom: mouse wheel at the cursor, double-click, or the zoom buttons.
Move: middle button drag (right button drag too, except with Hint).
Ctrl+Z = undo.

Built on ZoomView: only the visible part of the shot and of the masks is
drawn, so big pictures stay smooth while painting.

Tip shown to the operator: the mask must hold the WHOLE part, including its
bright edge / highlight; leave its shadow on the table out.
"""
import threading

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QPointF, QRectF, pyqtSignal, QObject
from PyQt6.QtGui import QImage, QPen, QColor

from .segment import auto_mask
from .views import ZoomView

PALETTE = [(0, 220, 90), (255, 140, 0), (0, 150, 255), (255, 60, 200),
           (0, 230, 230), (240, 230, 0), (150, 90, 255), (255, 70, 70)]

TOOL_BOX, TOOL_ADD, TOOL_ERASE, TOOL_HINT = "box", "add", "erase", "hint"


class _Bridge(QObject):
    done = pyqtSignal(object)


def to_qimage(bgr):
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class MaskEditor(ZoomView):
    """objects = [{"cls": int, "mask": uint8 0/255}] of the shown shot."""
    changed = pyqtSignal()          # objects changed
    busy_changed = pyqtSignal(bool)
    message = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent, pan_with_left=False,
                         placeholder="No shot selected")
        self.setMinimumSize(420, 300)
        self.objects = []
        self.sel = -1
        self.tool = TOOL_BOX
        self.cls = 0
        self.brush = 8
        self.background = None      # empty-station picture (same size)
        self._box = None            # box being drawn (image px)
        self._cur = None            # mouse pos (image px)
        self._painting = False
        self._last_paint = None
        self._fg, self._bg = [], []
        self._undo = []
        self.busy = False
        self._bridge = _Bridge()
        self._bridge.done.connect(self._on_done)

    # ----------------------------------------------------------- data
    def set_image(self, img, objects=(), keep_view=False):
        super().set_image(img, keep_view=keep_view)
        self.objects = [{"cls": int(c), "mask": m.copy()} for c, m in objects]
        self.sel = len(self.objects) - 1
        self._fg, self._bg, self._undo = [], [], []
        self.invalidate()

    def result(self):
        return [(o["cls"], o["mask"]) for o in self.objects
                if cv2.countNonZero(o["mask"]) >= 16]

    def _push_undo(self):
        self._undo.append(([{"cls": o["cls"], "mask": o["mask"].copy()}
                            for o in self.objects], self.sel))
        self._undo = self._undo[-30:]

    def undo(self):
        if self._undo:
            self.objects, self.sel = self._undo.pop()
            self.invalidate()
            self.changed.emit()

    def select(self, i):
        self.sel = i if 0 <= i < len(self.objects) else -1
        self._fg, self._bg = [], []
        self.invalidate()

    def delete_selected(self):
        if 0 <= self.sel < len(self.objects):
            self._push_undo()
            del self.objects[self.sel]
            self.sel = len(self.objects) - 1
            self.invalidate()
            self.changed.emit()

    def set_selected_class(self, cls):
        if 0 <= self.sel < len(self.objects):
            self._push_undo()
            self.objects[self.sel]["cls"] = int(cls)
            self.invalidate()
            self.changed.emit()

    def set_objects(self, objs):
        """Replace all objects (e.g. found automatically)."""
        self._push_undo()
        self.objects = [{"cls": int(c), "mask": m} for c, m in objs]
        self.sel = len(self.objects) - 1
        self.invalidate()
        self.changed.emit()

    # ------------------------------------------------------- drawing
    def render_overlay(self, x0, y0, x1, y1, dw, dh):
        if not self.objects:
            return None
        ov = np.zeros((dh, dw, 4), np.uint8)
        for i, o in enumerate(self.objects):
            crop = o["mask"][y0:y1, x0:x1]
            if not crop.any():
                continue
            m = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_NEAREST)
            col = PALETTE[o["cls"] % len(PALETTE)]
            a = 140 if i == self.sel else 80
            ov[m > 0] = (col[0], col[1], col[2], a)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ov, cnts, -1, (255, 255, 255, 255)
                             if i == self.sel else (*col, 255), 1)
        return ov

    def paint_extra(self, p):
        s = self.scale()
        if self._box is not None and self._cur is not None:
            (x0, y0), (x1, y1) = self._box, self._cur
            a = self.to_widget(min(x0, x1), min(y0, y1))
            p.setPen(QPen(QColor("#f59e0b"), 2, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(a.x(), a.y(), abs(x1 - x0) * s,
                              abs(y1 - y0) * s))
        for pts, col in ((self._fg, "#10b981"), (self._bg, "#f43f5e")):
            p.setPen(QPen(QColor("white"), 1))
            p.setBrush(QColor(col))
            for x, y in pts:
                p.drawEllipse(self.to_widget(x, y), 5, 5)
        if self.tool in (TOOL_ADD, TOOL_ERASE) and self._cur is not None:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("#10b981" if self.tool == TOOL_ADD
                                 else "#f43f5e"), 1))
            p.drawEllipse(self.to_widget(*self._cur), self.brush * s,
                          self.brush * s)
        if self.busy:
            p.fillRect(self.rect(), QColor(0, 0, 0, 90))
            p.setPen(QColor("white"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "Cutting the part out…")

    # ---------------------------------------------------------- mouse
    def mousePressEvent(self, e):
        if self.img is None or self.busy:
            return
        b = e.button()
        if b == Qt.MouseButton.MiddleButton or (
                b == Qt.MouseButton.RightButton and self.tool != TOOL_HINT):
            self._start_pan(e)
            return
        pt = self.to_img(e.position())
        if self.tool == TOOL_BOX and b == Qt.MouseButton.LeftButton:
            self._box = pt
            self._cur = pt
        elif self.tool in (TOOL_ADD, TOOL_ERASE) and \
                b == Qt.MouseButton.LeftButton:
            if not (0 <= self.sel < len(self.objects)):
                if self.tool == TOOL_ERASE:
                    return
                h, w = self.img.shape[:2]
                self._push_undo()
                self.objects.append({"cls": self.cls,
                                     "mask": np.zeros((h, w), np.uint8)})
                self.sel = len(self.objects) - 1
            else:
                self._push_undo()
            self._painting = True
            self._last_paint = None
            self._paint(pt)
        elif self.tool == TOOL_HINT:
            if not (0 <= self.sel < len(self.objects)):
                self.message.emit("Select a part (or draw a box) first")
                return
            (self._fg if b == Qt.MouseButton.LeftButton
             else self._bg).append(pt)
            self._run_auto(None)

    def mouseMoveEvent(self, e):
        if self.img is None:
            return
        if self._drag is not None:
            super().mouseMoveEvent(e)
            return
        self._cur = self.to_img(e.position())
        if self._painting:
            self._paint(self._cur)
        else:
            self.update()

    def mouseReleaseEvent(self, e):
        if self._drag is not None:
            super().mouseReleaseEvent(e)
            return
        if self._painting:
            self._painting = False
            self.changed.emit()
            return
        if self._box is not None:
            x0, y0 = self._box
            x1, y1 = self.to_img(e.position())
            self._box = None
            h, w = self.img.shape[:2]
            bx = (int(max(0, min(x0, x1))), int(max(0, min(y0, y1))))
            bw = int(min(w, max(x0, x1))) - bx[0]
            bh = int(min(h, max(y0, y1))) - bx[1]
            if bw >= 6 and bh >= 6:
                self._fg, self._bg = [], []
                self.sel = -1                 # a box = a NEW part
                self._run_auto((bx[0], bx[1], bw, bh))
            self.update()

    def mouseDoubleClickEvent(self, e):
        if self.tool == TOOL_BOX:
            super().mouseDoubleClickEvent(e)

    def leaveEvent(self, _e):
        self._cur = None
        self.update()

    def _paint(self, pt):
        o = self.objects[self.sel]
        p = (int(round(pt[0])), int(round(pt[1])))
        val = 255 if self.tool == TOOL_ADD else 0
        if self._last_paint is not None:        # no gaps on fast strokes
            cv2.line(o["mask"], self._last_paint, p, val,
                     max(1, int(2 * self.brush)))
        cv2.circle(o["mask"], p, int(self.brush), val, -1)
        self._last_paint = p
        self.invalidate()

    # ---------------------------------------------------- auto cut
    def _run_auto(self, box):
        if self.busy:
            return
        prev = None
        if box is None and 0 <= self.sel < len(self.objects):
            prev = self.objects[self.sel]["mask"]
            x, y, w, h = cv2.boundingRect(prev)
            pad = int(0.15 * max(w, h)) + 4
            H, W = prev.shape
            box = (max(0, x - pad), max(0, y - pad),
                   min(W - max(0, x - pad), w + 2 * pad),
                   min(H - max(0, y - pad), h + 2 * pad))
        img, bgp = self.img, self.background
        fg = [(int(a), int(b)) for a, b in self._fg]
        bg = [(int(a), int(b)) for a, b in self._bg]
        target = self.sel
        self.busy = True
        self.busy_changed.emit(True)
        self.update()

        def work():
            try:
                m, how = auto_mask(img, box=box, background=bgp, fg=fg, bg=bg,
                                   prev=prev)
                res = ("one", m, how, target, None)
            except Exception as ex:                       # noqa: BLE001
                res = ("one", None, "", target, f"{type(ex).__name__}: {ex}")
            self._bridge.done.emit(res)
        threading.Thread(target=work, daemon=True).start()

    def _on_done(self, res):
        if res[0] == "many":
            self._many_done(res[1], res[2])
        else:
            self._auto_done(res[1:])

    def _auto_done(self, res):
        m, how, target, err = res
        self.busy = False
        self.busy_changed.emit(False)
        if err or m is None or cv2.countNonZero(m) < 16:
            self.message.emit("Automatic cut found nothing - draw the box "
                              "closer, or paint the part with Brush +"
                              + (f" ({err})" if err else ""))
            self.update()
            return
        self._push_undo()
        if 0 <= target < len(self.objects):
            self.objects[target]["mask"] = m
            self.sel = target
        else:
            self.objects.append({"cls": self.cls, "mask": m})
            self.sel = len(self.objects) - 1
        self.message.emit(f"Part cut out ({how}). Correct it with Brush +/-"
                          " or Hint clicks if needed.")
        self.invalidate()
        self.changed.emit()

    def auto_mark_like(self, boxes):
        """Cut every part again in this shot from the boxes of another shot
        (same layout): [(cls, (x, y, w, h))].  Runs one after the other."""
        if self.busy or not boxes:
            return
        img, bgp = self.img, self.background
        self.busy = True
        self.busy_changed.emit(True)
        self.update()

        def work():
            out, err = [], None
            try:
                for cls, bx in boxes:
                    m, _ = auto_mask(img, box=bx, background=bgp)
                    if m is not None and cv2.countNonZero(m) >= 16:
                        out.append((cls, m))
            except Exception as ex:                       # noqa: BLE001
                err = f"{type(ex).__name__}: {ex}"
            self._bridge.done.emit(("many", out, err))
        threading.Thread(target=work, daemon=True).start()

    def _many_done(self, out, err):
        self.busy = False
        self.busy_changed.emit(False)
        self.set_objects(out)
        self.message.emit(f"{len(out)} part(s) marked like the other shot - "
                          "check each one" + (f" ({err})" if err else ""))


__all__ = ["MaskEditor", "PALETTE", "TOOL_BOX", "TOOL_ADD", "TOOL_ERASE",
           "TOOL_HINT", "to_qimage", "QPointF"]
