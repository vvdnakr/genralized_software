"""
region_dialog.py  -  "The area was changed": fit the shots to the new area
(region_fit.py), or start again.  Opened by the Part Train wizard.
"""
import cv2
import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QGridLayout,
                             QLabel, QSpinBox, QComboBox, QApplication)

from . import region_fit as rf
from . import synth
from .export import mask_to_label
from .views import ZoomView, zoom_bar

FIT, AGAIN, LATER = "fit", "again", "later"


class RegionDialog(QDialog):
    """answer: FIT (done, .report), AGAIN or LATER."""

    def __init__(self, parent, project, size, rect, live, why, btn, hint,
                 title, style):
        super().__init__(parent)
        self.p, self.size_, self.rect, self.live = project, size, rect, live
        self.answer, self.report = LATER, None
        self.k = 0
        self.items = ([("shot", s) for s in project.shots]
                      or [("bg", b) for b in project.backgrounds])
        old = project.data["region_size"]
        self.setWindowTitle("The area was changed")
        self.setStyleSheet(style)
        v = QVBoxLayout(self)
        v.addWidget(title("The area was changed"))
        n, nb = len(project.shots), len(project.backgrounds)
        v.addWidget(QLabel(
            f"Shots were taken with {old[0]} x {old[1]} px, the area is now "
            f"{size[0]} x {size[1]} px." if why == "size" else
            f"The area ({size[0]} x {size[1]} px) is now at another place."))
        v.addWidget(hint(
            f"Your {n} shot(s) and {nb} empty-station picture(s) can be used "
            "for the new area: they are cut or extended, the marks are kept. "
            "Check in the picture that the parts sit where they sit in the "
            "new area."))
        self.view = ZoomView(placeholder="no picture")
        self.view.setMinimumSize(420, 260)
        v.addWidget(self.view, stretch=1)
        row = QHBoxLayout()
        row.addWidget(zoom_bar(self.view, hint=False))
        row.addStretch()
        self.cmb_show = QComboBox()
        self.cmb_show.addItem("Show the fitted shot", 0)
        if live is not None:
            self.cmb_show.addItem("Half shot, half camera now", 1)
        self.cmb_show.currentIndexChanged.connect(self.preview)
        row.addWidget(self.cmb_show)
        row.addWidget(btn("◀", lambda: self._step(-1), "#44444e"))
        self.lbl_k = QLabel("")
        row.addWidget(self.lbl_k)
        row.addWidget(btn("▶", lambda: self._step(1), "#44444e"))
        v.addLayout(row)
        g = QGridLayout()
        self.cmb_scale = QComboBox()
        self.cmb_scale.addItem("Only the area was drawn again (usual)", 1.0)
        s = (size[0] / old[0] * size[1] / old[1]) ** 0.5
        if abs(s - 1) > 0.02:
            self.cmb_scale.addItem("Camera zoom or resolution changed - "
                                   f"resize the shots x {s:.2f}", s)
        self.cmb_scale.setToolTip(
            "Usual: the parts keep their size in pixels.  Choose the second "
            "one only when the parts now look bigger or smaller to the "
            "camera.")
        self.cmb_scale.currentIndexChanged.connect(self._scale_changed)
        g.addWidget(QLabel("What changed"), 0, 0)
        g.addWidget(self.cmb_scale, 0, 1, 1, 4)
        self.sp = []
        for c, lab in enumerate(("Move left / right (px)",
                                 "up / down (px)")):
            b = QSpinBox()
            b.setRange(-20000, 20000)
            b.valueChanged.connect(self.preview)
            g.addWidget(QLabel(lab), 1, 2 * c)
            g.addWidget(b, 1, 2 * c + 1)
            self.sp.append(b)
        self.cmb_fill = QComboBox()
        self.cmb_fill.addItem("Fill softly (safe)", rf.SMOOTH)
        if live is not None:
            self.cmb_fill.addItem("Use the camera picture of now", rf.LIVE)
        self.cmb_fill.setToolTip(
            "The old shots do not show this border.  'Camera picture of "
            "now' looks more real, but use it only when NO part lies in the "
            "new border: a part without a mark teaches the model to miss "
            "it.")
        self.cmb_fill.currentIndexChanged.connect(self.preview)
        self.lbl_fill = QLabel("New border")
        g.addWidget(self.lbl_fill, 2, 0)
        g.addWidget(self.cmb_fill, 2, 1, 1, 4)
        g.setColumnStretch(4, 1)
        v.addLayout(g)
        self.lbl = hint("")
        v.addWidget(self.lbl)
        v.addWidget(hint(
            "The generated pictures belong to the old area and are deleted; "
            "make them again in step 5. Trained models are kept."))
        row = QHBoxLayout()
        row.addWidget(btn("Decide later", self.reject, "#44444e"))
        row.addWidget(btn("Delete all shots, start again", self._again,
                          "#f43f5e"))
        row.addStretch()
        self.btn_fit = btn("✔  Use my shots for the new area", self._fit,
                           "#10b981")
        row.addWidget(self.btn_fit)
        v.addLayout(row)
        sg = rf.suggest(project, size, rect, live)
        self.how = sg["how"]
        self._base = (sg["dx"], sg["dy"])
        self._set_offset(*self._base)
        self.resize(900, 760)
        self.preview()

    # ------------------------------------------------------------ values
    def _set_offset(self, dx, dy):
        for b, val in zip(self.sp, (dx, dy)):
            b.blockSignals(True)
            b.setValue(int(round(val)))
            b.blockSignals(False)

    def scale(self):
        return float(self.cmb_scale.currentData())

    def _scale_changed(self, *_):
        s, old = self.scale(), self.p.data["region_size"]
        if s == 1.0:
            self._set_offset(*self._base)
        else:                                  # centre on centre
            self._set_offset((old[0] - self.size_[0] / s) / 2,
                             (old[1] - self.size_[1] / s) / 2)
        self.preview()

    def _step(self, d):
        if self.items:
            self.k = (self.k + d) % len(self.items)
            self.preview()

    # ----------------------------------------------------------- preview
    def preview(self, *_):
        old = self.p.data["region_size"]
        dx, dy = (b.value() for b in self.sp)
        seen = rf.seen_share(old, self.size_, dx, dy, self.scale())
        self.lbl_fill.setEnabled(seen < 0.999)
        self.cmb_fill.setEnabled(seen < 0.999)
        self.btn_fit.setEnabled(seen > 0.02)
        t = {"known": "The place of the new area is known exactly.",
             "found": "The new place was found by comparing the pictures - "
                      "please check it.",
             "centre": "The new place is NOT known: set it with the two "
                       "numbers until the picture is right."}[self.how]
        t += f"  The shots show {100 * seen:.0f} % of the new area."
        if seen < 0.3:
            t += "  That is little - starting again may be better."
        self.lbl.setText(t)
        self.lbl.setStyleSheet("font-size: 9pt; color: %s;" % (
            "#f59e0b" if self.how == "centre" or seen < 0.3 else "#9aa3d0"))
        if not self.items:
            return
        kind, it = self.items[self.k]
        self.lbl_k.setText(f"{self.k + 1} / {len(self.items)}")
        img = cv2.imread(self.p.path(it["file"]))
        if img is None:
            self.view.set_image(None)
            return
        m = [self.scale(), float(dx), float(dy)]
        pic, seen_px = rf.warp_image(img, m, self.size_,
                                     self.cmb_fill.currentData(), self.live)
        if kind == "shot":
            lab = {"objects": []}
            for c, mk in self.p.objects_of(it["id"]):
                o = mask_to_label(rf.warp_mask(mk, m, self.size_), c)
                if o:
                    lab["objects"].append(o)
            pic = synth.draw_labels(pic, lab, self.p.classes)
        if self.cmb_show.currentData() == 1 and \
                self.live.shape[:2] == pic.shape[:2]:
            pic = cv2.addWeighted(pic, 0.5, self.live, 0.5, 0)
        cs, _ = cv2.findContours(seen_px, cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_SIMPLE)
        if seen < 0.999:
            pic = np.ascontiguousarray(pic)
            cv2.drawContours(pic, cs, -1, (0, 200, 255), 1)
        self.view.set_image(pic)

    # ----------------------------------------------------------- answers
    def _again(self):
        self.answer = AGAIN
        self.accept()

    def _fit(self):
        dx, dy = (b.value() for b in self.sp)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.report = rf.fit(
                self.p, self.size_, dx, dy, self.scale(), self.rect,
                self.cmb_fill.currentData(), self.live)
        except (OSError, ValueError, cv2.error) as e:
            self.lbl.setText(f"Not done, nothing was changed: {e}")
            self.lbl.setStyleSheet("font-size: 9pt; color: #f43f5e;")
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.answer = FIT
        self.accept()
