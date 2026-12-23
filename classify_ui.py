"""
classify_ui.py  -  window of a classification area (opened from the scene
builder, "Classification" in STEP 3): select the object, store it as an OK
master or an NG object, choose the model and the threshold, test.

    dlg = ClassifyDialog(parent, U, ccfg, masters, grab=lambda: region)
    if dlg.exec() == QDialog.DialogCode.Accepted:
        ccfg, masters = dlg.result_cfg, dlg.result_masters

U = the main program's module (styled_btn, btn_row, colours).
"""
import os

import cv2
import numpy as np

from PyQt6.QtCore import Qt, QThread, QRect, QPoint, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QIcon
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QGridLayout,
                             QLabel, QComboBox, QLineEdit, QSpinBox,
                             QDoubleSpinBox, QGroupBox, QWidget, QScrollArea,
                             QFrame, QListWidget, QListWidgetItem,
                             QAbstractItemView)

import classify_area as ca
import classify_engine as ce

OTHER = "__other__"


def _qss(U):
    return (f"QDialog {{ background: {U.C_BG}; }}"
            f"QLabel {{ color: {U.C_TEXT}; font-size: 10pt; }}"
            f"QGroupBox {{ color: {U.C_MUTED}; border: 1px solid {U.C_LINE};"
            " border-radius: 8px; margin-top: 10px; padding: 8px;"
            " font-weight: bold; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; }"
            f"QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{"
            f" color: {U.C_TEXT}; background: {U.C_FIELD};"
            f" border: 1px solid {U.C_LINE}; border-radius: 6px;"
            " padding: 4px 6px; font-size: 10pt; }"
            f"QComboBox QAbstractItemView {{ color: {U.C_TEXT};"
            f" background: {U.C_PANEL}; }}"
            f"QListWidget {{ color: {U.C_TEXT}; background: {U.C_FIELD};"
            f" border: 1px solid {U.C_LINE}; border-radius: 6px;"
            " font-size: 10pt; }"
            f"QListWidget::item:selected {{ background: {U.C_LINE}; }}"
            "QScrollArea { border: none; background: transparent; }")


def _hint(text):
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet("color: #9aa3d0; font-size: 9pt;")
    return lab


def _combo(items, current):
    c = QComboBox()
    for key, label in items:
        c.addItem(label, key)
    c.setCurrentIndex(max(0, c.findData(current)))
    return c


def _pix(img):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return QPixmap.fromImage(QImage(
        rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1],
        QImage.Format.Format_RGB888).copy())


class Picture(QLabel):
    """The area; drag a rectangle over the object."""
    picked = pyqtSignal(list)

    def __init__(self, U):
        super().__init__()
        self.setMinimumSize(460, 340)
        self.setStyleSheet(f"background: {U.C_FIELD}; border: 1px solid"
                           f" {U.C_LINE}; border-radius: 8px;"
                           f" color: {U.C_MUTED};")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.img = self.pm = self.box = self._a = self._b = None

    def show_image(self, img, box=None):
        self.img, self.pm = img, _pix(img)
        self.box = box
        self.setText("")
        self.update()

    def _view(self):
        """scale, left, top of the picture in the widget"""
        w, h = self.pm.width(), self.pm.height()
        s = min((self.width() - 8) / w, (self.height() - 8) / h)
        return s, (self.width() - w * s) / 2, (self.height() - h * s) / 2

    def to_picture(self, p):
        s, ox, oy = self._view()
        h, w = self.img.shape[:2]
        return (min(w, max(0, int(round((p.x() - ox) / s)))),
                min(h, max(0, int(round((p.y() - oy) / s)))))

    def paintEvent(self, ev):
        super().paintEvent(ev)
        if self.pm is None:
            return
        s, ox, oy = self._view()
        q = QPainter(self)
        q.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        q.drawPixmap(QRect(int(ox), int(oy), int(self.pm.width() * s),
                           int(self.pm.height() * s)), self.pm)
        if self.box:
            x, y, w, h = self.box
            q.setPen(QPen(QColor("#f59f00"), 2))
            q.drawRect(QRect(int(ox + x * s), int(oy + y * s), int(w * s),
                             int(h * s)))
        if self._a is not None:
            q.setPen(QPen(QColor("#4f7cff"), 2, Qt.PenStyle.DashLine))
            q.drawRect(QRect(self._a, self._b).normalized())
        q.end()

    def mousePressEvent(self, ev):
        if self.pm is not None and ev.button() == Qt.MouseButton.LeftButton:
            self._a = self._b = ev.position().toPoint()

    def mouseMoveEvent(self, ev):
        if self._a is not None:
            self._b = ev.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, ev):
        if self._a is None:
            return
        r = QRect(self._a, ev.position().toPoint()).normalized()
        self._a = self._b = None
        x0, y0 = self.to_picture(r.topLeft())
        x1, y1 = self.to_picture(r.bottomRight() + QPoint(1, 1))
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            self.picked.emit([x0, y0, x1 - x0, y1 - y0])
        self.update()


class _Job(QThread):
    """Model work outside the screen thread (a first use downloads)."""
    done = pyqtSignal(object, str)

    def __init__(self, fn, parent):
        super().__init__(parent)
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn(), "")
        except Exception as e:                       # noqa: BLE001
            self.done.emit(None, str(e) or type(e).__name__)


class ClassifyDialog(QDialog):
    """grab(): the area as it looks NOW (BGR), None or an exception."""

    def __init__(self, parent, U, ccfg=None, masters=None, grab=None,
                 title=""):
        super().__init__(parent)
        self.U, self._grab = U, grab
        self.cfg = ca.area_defaults(ccfg)
        self.masters = [dict(m) for m in masters or []]
        self.result_cfg = self.result_masters = None
        self.box = list(self.cfg["box"]) if self.cfg["box"] else None
        self.at = None                   # where the object is in THIS picture
        self._job = None
        self.setWindowTitle("Classification" + (f" - {title}" if title
                                                else ""))
        self.setStyleSheet(_qss(U))
        self.resize(1320, 820)
        root = QHBoxLayout(self)

        # --------------------------------------------- left: object, masters
        left = QVBoxLayout()
        root.addLayout(left, 5)
        b1 = QGroupBox(" 1   SELECT THE OBJECT (drag on the picture) ")
        v1 = QVBoxLayout(b1)
        self.pic = Picture(U)
        self.pic.picked.connect(self._picked)
        v1.addWidget(self.pic, 1)
        self.b_new = U.styled_btn(self, "New picture", self.new_picture)
        self.b_all = U.styled_btn(self, "Object = whole area",
                                  self._whole, color="#44444e")
        v1.addWidget(U.btn_row([self.b_new, self.b_all]))
        self.lbl_box = _hint("")
        v1.addWidget(self.lbl_box)
        left.addWidget(b1, 3)

        b2 = QGroupBox(" 2   STORE IT AS A MASTER ")
        v2 = QVBoxLayout(b2)
        r = QHBoxLayout()
        r.addWidget(QLabel("Name"))
        self.ed_name = QLineEdit()
        self.ed_name.setPlaceholderText("e.g.  screw M4,  no screw,  "
                                        "wrong colour")
        r.addWidget(self.ed_name, 1)
        v2.addLayout(r)
        self.b_ok = U.styled_btn(self, "Add as OK master",
                                 lambda: self._add("ok"), color="#2f9e44")
        self.b_ng = U.styled_btn(self, "Add as NG object",
                                 lambda: self._add("ng"), color="#e03131")
        v2.addWidget(U.btn_row([self.b_ok, self.b_ng]))
        self.lst = QListWidget()
        self.lst.setIconSize(self.lst.iconSize() * 2.5)
        self.lst.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection)
        self.lst.setMinimumHeight(120)
        v2.addWidget(self.lst, 1)
        self.b_flip = U.styled_btn(self, "Change OK / NG", self._flip,
                                   color="#44444e")
        self.b_del = U.styled_btn(self, "Remove", self._remove,
                                  color="#44444e")
        v2.addWidget(U.btn_row([self.b_flip, self.b_del]))
        left.addWidget(b2, 2)

        # ------------------------------------------ right: compare, test
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.viewport().setStyleSheet(f"background: {U.C_BG};")
        rw = QWidget()
        rw.setObjectName("clsright")
        rw.setStyleSheet(f"QWidget#clsright {{ background: {U.C_BG}; }}")
        right = QVBoxLayout(rw)
        right.setContentsMargins(6, 0, 0, 0)
        scroll.setWidget(rw)
        root.addWidget(scroll, 4)

        c = self.cfg
        b3 = QGroupBox(" 3   HOW TO COMPARE ")
        g = QGridLayout(b3)
        self.cmb_model = _combo([(m[0], m[1]) for m in ce.MODELS]
                                + [(OTHER, "Other model (timm name)")],
                                c["model"])
        self.ed_other = QLineEdit()
        self.ed_other.setPlaceholderText("e.g.  resnet34.a1_in1k")
        if str(c["model"]).startswith("timm:"):
            self.cmb_model.setCurrentIndex(self.cmb_model.findData(OTHER))
            self.ed_other.setText(c["model"][5:])
        self.lbl_model = _hint("")
        self.cmb_size = _combo(ca.SIZES, c["size"])
        self.cmb_cmp = _combo(ca.COMPARE, c["compare"])
        self.cmb_focus = _combo(ca.FOCUS, c["focus"])
        self.cmb_metric = _combo(ca.METRICS, c["metric"])
        self.sp_search = QSpinBox()
        self.sp_search.setRange(0, 500)
        self.sp_search.setSuffix(" px")
        self.sp_search.setValue(int(c["search"]))
        self.cmb_turn = _combo(ca.TURNS, c["turn"])
        for i, (t, w) in enumerate([
                ("Model", self.cmb_model), ("", self.ed_other),
                ("", self.lbl_model), ("Picture size", self.cmb_size),
                ("Compare", self.cmb_cmp),
                ("Places that count", self.cmb_focus),
                ("Similarity", self.cmb_metric),
                ("Object may move up to", self.sp_search),
                ("Object may be turned", self.cmb_turn)]):
            if t:
                g.addWidget(QLabel(t), i, 0)
            g.addWidget(w, i, 1)
        g.setColumnStretch(1, 1)
        right.addWidget(b3)

        b4 = QGroupBox(" 4   WHEN IS IT OK? ")
        g4 = QGridLayout(b4)
        self.sp_thr = QDoubleSpinBox()
        self.sp_mar = QDoubleSpinBox()
        for s, v in ((self.sp_thr, c["threshold"]),
                     (self.sp_mar, c["margin"])):
            s.setRange(0, 100)
            s.setDecimals(1)
            s.setSingleStep(0.5)
            s.setSuffix(" %")
            s.setValue(100 * float(v))
        g4.addWidget(QLabel("Like an OK master at least"), 0, 0)
        g4.addWidget(self.sp_thr, 0, 1)
        g4.addWidget(QLabel("OK must beat the NG objects by"), 1, 0)
        g4.addWidget(self.sp_mar, 1, 1)
        self.b_sugg = U.styled_btn(self, "Suggest threshold", self._suggest,
                                   color="#44444e")
        g4.addWidget(self.b_sugg, 2, 0, 1, 2)
        g4.addWidget(_hint(
            "The numbers depend on the model and the settings above: set "
            "the threshold again after changing them. Even different "
            "objects can be 60-80% alike."), 3, 0, 1, 2)
        right.addWidget(b4)

        b5 = QGroupBox(" 5   TEST ")
        v5 = QVBoxLayout(b5)
        self.lbl_dev = _hint("")
        v5.addWidget(self.lbl_dev)
        self.b_test = U.styled_btn(self, "Test the area now", self._test,
                                   color="#f59f00")
        v5.addWidget(self.b_test)
        self.lbl_res = QLabel("")
        self.lbl_res.setWordWrap(True)
        self.lbl_res.setTextFormat(Qt.TextFormat.PlainText)
        v5.addWidget(self.lbl_res)
        right.addWidget(b5)
        right.addStretch()
        self.b_cancel = U.styled_btn(self, "Cancel", self.reject,
                                     color="#44444e")
        self.b_save = U.styled_btn(self, "Use these settings", self._save,
                                   color="#2f9e44")
        right.addWidget(U.btn_row([self.b_cancel, self.b_save]))

        self.cmb_model.currentIndexChanged.connect(self._sync)
        self.cmb_cmp.currentIndexChanged.connect(self._sync)
        self._refill()
        self._sync()
        self.new_picture()
        ce.preload(self._model())

    # ---------------------------------------------------------- small helpers
    def _say(self, text, ok=None):
        col = {True: "#10b981", False: "#f43f5e"}.get(ok, "#c8c8d0")
        self.lbl_res.setStyleSheet(f"color: {col}; font-size: 10pt;"
                                   " font-weight: bold;")
        self.lbl_res.setText(text)

    def _model(self):
        k = self.cmb_model.currentData()
        return "timm:" + self.ed_other.text().strip() if k == OTHER else k

    def _sync(self, *_):
        k = self.cmb_model.currentData()
        self.ed_other.setVisible(k == OTHER)
        self.cmb_focus.setEnabled(self.cmb_cmp.currentData() != "whole")
        here = k != OTHER and os.path.isfile(ce.weights_file(k))
        t = ("The model is on this PC." if here else
             "The first use downloads the model (internet needed once).")
        if str(k).startswith("dinov3"):
            t += " DINOv3 has its own Meta licence - check it for your use."
        self.lbl_model.setText(t)

    def current(self):
        rs = None if self.pic.img is None else \
            [int(v) for v in self.pic.img.shape[1::-1]]
        return ca.area_defaults({
            "model": self._model(), "size": self.cmb_size.currentData(),
            "compare": self.cmb_cmp.currentData(),
            "metric": self.cmb_metric.currentData(),
            "focus": self.cmb_focus.currentData(),
            "threshold": round(self.sp_thr.value() / 100.0, 4),
            "margin": round(self.sp_mar.value() / 100.0, 4),
            "search": self.sp_search.value(),
            "turn": self.cmb_turn.currentData(),
            "box": self.box, "reg_size": rs or self.cfg["reg_size"]})

    # ---------------------------------------------------------- the object
    def new_picture(self):
        try:
            img = self._grab() if self._grab else None
        except Exception as e:                       # noqa: BLE001
            self._say(f"No picture: {e}", False)
            return False
        if img is None or not img.size:
            self._say("No picture of the area yet.", False)
            return False
        rs = self.cfg["reg_size"]
        if self.box and rs and list(rs) != list(img.shape[1::-1]):
            self.box = None              # the area was drawn again
            self._say("The area was drawn again: select the object again.",
                      False)
        self.cfg["reg_size"] = [int(v) for v in img.shape[1::-1]]
        self.pic.show_image(img)
        self._place()
        return True

    def _place(self):
        """Show where the object is in the picture on the screen."""
        img = self.pic.img
        h, w = img.shape[:2]
        home = self.box or [0, 0, w, h]
        self.at = ca.locate(img, home, self.masters,
                            self.sp_search.value())
        self.pic.box = list(self.at)
        self.pic.update()
        self.lbl_box.setText(
            f"Object: {home[2]} x {home[3]} px"
            + ("" if self.box else "  (the whole area)")
            + (f", found {self.at[0] - home[0]:+d},"
               f"{self.at[1] - home[1]:+d} px from its place"
               if self.at != list(home) else "")
            + ".  All masters use the same frame.")

    def _picked(self, box):
        self._set_box([int(v) for v in box])

    def _whole(self):
        self._set_box(None)

    def _set_box(self, box):
        if self.pic.img is None or self._job:
            return
        h, w = self.pic.img.shape[:2]
        new = box or [0, 0, w, h]
        old = self.box or [0, 0, w, h]
        self.box = box
        # the masters are cut again with the new frame, each moved as before
        far = 0
        for m in self.masters:
            mh, mw = m["img"].shape[:2]
            if (mw, mh) != (w, h):
                far += 1                 # picture of another area size
                continue
            mb = m["box"] or [0, 0, mw, mh]
            m["box"] = [min(max(0, new[0] + mb[0] - old[0]), w - new[2]),
                        min(max(0, new[1] + mb[1] - old[1]), h - new[3]),
                        new[2], new[3]]
        self.at = list(new)
        self.pic.box = list(new)
        self.pic.update()
        self.lbl_box.setText(f"Object: {new[2]} x {new[3]} px.  All masters "
                             "use the same frame."
                             + (f"  {far} master(s) are from another area "
                                "size and keep their old frame - better "
                                "remove them and add them again."
                                if far else ""))
        self._refill()

    # ---------------------------------------------------------- masters
    def _refill(self):
        self.lst.clear()
        for m in self.masters:
            c = cv2.resize(ca.crop(m["img"], m["box"]), (64, 64),
                           interpolation=cv2.INTER_AREA)
            it = QListWidgetItem(QIcon(_pix(c)),
                                 f"{'OK' if m['kind'] == 'ok' else 'NG'}   "
                                 f"{m['name']}")
            it.setForeground(QColor("#10b981" if m["kind"] == "ok"
                                    else "#f43f5e"))
            self.lst.addItem(it)

    def _add(self, kind):
        if self.pic.img is None or self._job:
            return
        name = self.ed_name.text().strip()
        if not name:
            n = sum(m["kind"] == kind for m in self.masters) + 1
            name = f"{'OK' if kind == 'ok' else 'NG'} {n}"
        self.masters.append({"img": self.pic.img.copy(), "kind": kind,
                             "name": name, "box": list(self.at)})
        self.ed_name.clear()
        self._refill()
        self._say(f"'{name}' stored. Put the next part in place and press "
                  "New picture, or test.")

    def _rows(self):
        return sorted(self.lst.row(i) for i in self.lst.selectedItems())

    def _flip(self):
        if self._job:
            return
        for i in self._rows():
            m = self.masters[i]
            m["kind"] = "ng" if m["kind"] == "ok" else "ok"
        self._refill()

    def _remove(self):
        if self._job:
            return
        for i in reversed(self._rows()):
            del self.masters[i]
        self._refill()

    # ---------------------------------------------------------- model work
    def _run(self, fn, then, text):
        if self._job:
            return
        if self._model() == "timm:":
            self._say("Type the timm name of the model.", False)
            return
        self._say(text)
        for b in (self.b_test, self.b_sugg, self.b_save, self.b_cancel,
                  self.b_new, self.b_all, self.b_ok, self.b_ng,
                  self.b_flip, self.b_del):
            b.setEnabled(False)
        self._job = _Job(fn, self)

        def done(res, err):
            self._job.wait()
            self._job = None
            for b in (self.b_test, self.b_sugg, self.b_save, self.b_cancel,
                      self.b_new, self.b_all, self.b_ok, self.b_ng,
                      self.b_flip, self.b_del):
                b.setEnabled(True)
            self._sync()
            if err:
                self._say(err, False)
                return
            self.lbl_dev.setText(
                f"Runs on: {ce.device_label()}"
                + ("\nSlow on a CPU: choose ResNet-18 with picture size 224, "
                   "or use the GPU." if ce.device_short() == "CPU" else ""))
            then(res)
        self._job.done.connect(done)
        self._job.start()

    def _test(self):
        if self._job or not self.new_picture():
            return
        cfg, ms, img = self.current(), list(self.masters), self.pic.img
        why = ca.problem(cfg, ms, img.shape[1::-1])
        if why:
            self._say(why, False)
            return

        def then(res):
            e, box, cells = res
            self.pic.show_image(ca.draw(img, box, e, cells), None)
            self.pic.img = img           # masters never get the drawing
            self.at = list(box) if not e["angle"] else self.at
            lines = [f"{'OK' if e['ok'] else 'NG'}   {e['label']}   "
                     f"({ca.time_text(e)}"
                     + (f", turned {e['angle']} deg)" if e["angle"]
                        else ")")] + e["why"] + [""]
            for s, m in sorted(zip(e["all"], ms), key=lambda t: -t[0]):
                lines.append(f"{100 * s:5.1f}%  "
                             f"{'OK' if m['kind'] == 'ok' else 'NG'}  "
                             f"{m['name']}")
            self._say("\n".join(lines[:16]), e["ok"])
        self._run(lambda: ca.classify(img, cfg, ms), then,
                  "Comparing...  (the first time the model is loaded or "
                  "downloaded - this can take minutes)")

    def _suggest(self):
        cfg, ms = self.current(), list(self.masters)

        def then(r):
            if r["threshold"] is not None:
                self.sp_thr.setValue(100 * r["threshold"])
            self._say(r["text"], None if r["threshold"] is not None
                      else False)
        self._run(lambda: ca.suggest_threshold(cfg, ms), then,
                  "Comparing the masters with each other...")

    # ---------------------------------------------------------- end
    def _save(self):
        if self._job:
            return
        cfg = self.current()
        why = ca.problem(cfg, self.masters, cfg["reg_size"])
        if self._model() == "timm:":
            why = "type the timm name of the model"
        if why:
            self._say(why, False)
            return
        self.result_cfg, self.result_masters = cfg, self.masters
        self.accept()

    def reject(self):
        if self._job:                    # never leave a running thread
            self._say("Please wait - the model is still working.")
            return
        super().reject()
