"""
gen_panel.py  -  the generation settings of the Part Train wizard:
grouped tabs, every setting with a slider + number + help, and an instant
PREVIEW of 4 sample pictures that follows every change.

The preview keeps the prepared generator (cut-outs, backgrounds) in memory
and only re-makes 4 pictures when a setting changes, so it answers in about
a second even on big pictures.
"""
import json
import threading

import cv2
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt6.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QGridLayout,
                             QLabel, QSlider, QDoubleSpinBox, QSpinBox,
                             QCheckBox, QTabWidget, QScrollArea, QPushButton)

from . import synth
from .views import ZoomView, ImageViewer

# (key, label, kind, lo, hi, step, help, only for layout or None)
#   kind: float | int | bool | "dir" (shadow direction, -1 = random)
GROUPS = [
    ("Parts", [
        ("count_min", "Parts per picture: from", int, 0, 50, 1,
         "Loose parts: the least number of parts in a picture. "
         "0 and 0 = like in your shots.", "loose"),
        ("count_max", "Parts per picture: up to", int, 0, 50, 1,
         "Loose parts: the most parts in a picture (3 and 3 = always "
         "three).", "loose"),
        ("place_spread", "Place spread", float, 0, 10, 0.1,
         "Loose parts go where your REAL parts were. 1 = spread as much as "
         "they spread in your shots, 2 = twice as far. If your part is "
         "always in the centre, it stays near the centre.", "loose"),
        ("place_anywhere", "Place anywhere: chance", float, 0, 1, 0.05,
         "Chance that a part is put anywhere in the area instead. Keep 0 "
         "when the part can never be elsewhere.", "loose"),
        ("edge_cut", "May be cut by the edge", float, 0, 0.5, 0.05,
         "How much of a part may lie outside the area (0 = always "
         "complete). Only if real parts can be cut by the area edge.",
         "loose"),
        ("rotate", "Turn ± (degrees)", float, 0, 180, 1,
         "How much each part may be turned in the picture plane.", None),
        ("view_angle", "View angle ± (degrees)", float, 0, 45, 1,
         "The part seen from a tilted angle (real perspective: the far "
         "side gets smaller). Only views close to your shots look real: "
         "take shots of the other sides for big changes.", None),
        ("scale", "Size change ±", float, 0, 0.5, 0.01,
         "0.05 = up to 5 % bigger or smaller (camera height).", None),
        ("jitter", "Place spread", float, 0, 0.1, 0.002,
         "Fixed layout: how far a part may sit from its place (part of "
         "the picture diagonal).", "fixed"),
        ("part_var", "Part variation", float, 0, 1, 0.05,
         "How different one copy looks from the next: brightness, "
         "contrast, colour strength, sharpness.", None),
        ("hue_shift", "Colour change ± (degrees)", float, 0, 90, 1,
         "Changes the colour tone of the parts. Keep 0 when colour "
         "matters (wires, LEDs, labels).", None),
        ("min_visible", "Label if visible at least", float, 0.05, 1, 0.05,
         "A part that is covered more than this gets no label.", None),
    ]),
    ("Occlusion + other objects", [
        ("overlap", "Covered at most", float, 0, 0.8, 0.05,
         "How much of a part other parts or objects may cover (0.3 = up "
         "to 30 %).", None),
        ("occl_chance", "Cover a part on purpose", float, 0, 1, 0.05,
         "Chance that an other object is put over part of a part.", None),
        ("clutter", "Other objects: chance", float, 0, 1, 0.05,
         "Chance that a picture has other objects (your cut-outs from "
         "step 4, and small loose bits made from the station's own "
         "surface).", None),
        ("clutter_max", "Other objects: at most", int, 1, 20, 1,
         "Most other objects in one picture.", None),
        ("clutter_size_min", "Their size: from", float, 0.1, 3, 0.05,
         "Size of other objects compared with a part.", None),
        ("clutter_size_max", "Their size: up to", float, 0.1, 3, 0.05,
         "", None),
        ("dust", "Dust", float, 0, 1, 0.05,
         "Tiny specks on everything.", None),
        ("fibers", "Hairs / threads", float, 0, 1, 0.05,
         "Thin hairs lying on the station or on parts.", None),
    ]),
    ("Shadow", [
        ("shadow", "Shadow chance", float, 0, 1, 0.05,
         "How often a part throws a soft contact shadow.", None),
        ("shadow_strength", "Darkness", float, 0, 0.9, 0.05,
         "How dark the shadow is.", None),
        ("shadow_soft", "Softness", float, 0.005, 0.2, 0.005,
         "How blurred the shadow edge is (part of the part size).", None),
        ("shadow_dist", "Distance", float, 0, 0.2, 0.005,
         "How far the shadow falls from the part (part of its size).",
         None),
        ("shadow_dir", "Light direction (°)", "dir", -1, 359, 5,
         "Where the light comes from. -1 = random in every picture.",
         None),
    ]),
    ("Background", [
        ("bg_var", "Station variation", float, 0, 1, 0.05,
         "Light level, contrast and colour of the station itself.", None),
        ("bg_move", "Move / turn station", float, 0, 1, 0.05,
         "Small move, size change and turn of EMPTY-station pictures.",
         None),
        ("bg_flip_h", "Mirror station left-right", bool, 0, 1, 1,
         "Empty-station pictures only.", None),
        ("bg_flip_v", "Mirror station up-down", bool, 0, 1, 1,
         "Empty-station pictures only.", None),
        ("scratches", "Scratches", float, 0, 1, 0.05,
         "Fine marks on the station surface (under the parts).", None),
        ("smudges", "Smudges", float, 0, 1, 0.05,
         "Soft blotches: fingerprints, oil, wear.", None),
        ("negatives", "Pictures with no part", float, 0, 0.5, 0.01,
         "Share of pictures of an empty station (needs empty-station "
         "pictures).", None),
    ]),
    ("Lighting", [
        ("light", "Camera changes", float, 0, 1, 0.05,
         "Exposure, gamma, white balance, gain noise, focus - for the "
         "whole picture.", None),
        ("light_grad", "Uneven light", float, 0, 1, 0.05,
         "Light coming more from one side, soft brighter / darker "
         "patches.", None),
        ("spot", "Light spot chance", float, 0, 1, 0.05,
         "Chance of a shine / hot spot (lamp reflection).", None),
        ("spot_strength", "Spot / glare strength", float, 0, 1.5, 0.05,
         "How bright the spot and glare are (high = burns out).", None),
        ("spot_size", "Spot size", float, 0.02, 0.6, 0.01,
         "Size of the spot (part of the picture diagonal).", None),
        ("glare", "Glare streak chance", float, 0, 1, 0.05,
         "A long thin shine, like from a lamp tube.", None),
        ("shade_band", "Shadow band chance", float, 0, 1, 0.05,
         "A soft dark band, like something between lamp and station.",
         None),
    ]),
    ("Other", [
        ("flip_h", "Mirror parts left-right", bool, 0, 1, 1,
         "Only if a mirrored part is still a GOOD part.", None),
        ("flip_v", "Mirror parts up-down", bool, 0, 1, 1, "", None),
        ("keep_real", "Also train on the real shots", bool, 0, 1, 1,
         "Your real source shots are added to the training pictures.",
         None),
        ("seed", "Seed", int, 0, 999999, 1,
         "Same seed = the same pictures again.", None),
    ]),
]
ALL_KEYS = [k for _g, rows in GROUPS for k, *_ in rows]


class ParamRow(QWidget):
    """label | slider | number  (one setting)."""
    changed = pyqtSignal()

    def __init__(self, key, label, kind, lo, hi, step, help_text):
        super().__init__()
        self.key, self.kind = key, kind
        lay = QGridLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setHorizontalSpacing(8)
        lab = QLabel(label)
        lab.setToolTip(help_text)
        lab.setMinimumWidth(180)
        lay.addWidget(lab, 0, 0)
        if kind is bool:
            self.chk = QCheckBox()
            self.chk.setToolTip(help_text)
            self.chk.toggled.connect(lambda _v: self.changed.emit())
            lay.addWidget(self.chk, 0, 1)
            self.spin = self.slider = None
        else:
            self.lo, self.hi, self.step = lo, hi, step
            self.slider = QSlider(Qt.Orientation.Horizontal)
            self.n = max(1, int(round((hi - lo) / step)))
            self.slider.setRange(0, self.n)
            if kind in (int, "dir"):
                self.spin = QSpinBox()
                self.spin.setRange(int(lo), int(hi))
                if kind == "dir":
                    self.spin.setSpecialValueText("random")
            else:
                self.spin = QDoubleSpinBox()
                self.spin.setRange(lo, hi)
                self.spin.setDecimals(3 if step < 0.01 else 2)
            self.spin.setSingleStep(step)
            self.spin.setFixedWidth(90)
            for wdg in (self.slider, self.spin):
                wdg.setToolTip(help_text)
            self.slider.valueChanged.connect(self._from_slider)
            self.spin.valueChanged.connect(self._from_spin)
            lay.addWidget(self.slider, 0, 1)
            lay.addWidget(self.spin, 0, 2)
        if help_text:
            h = QLabel(help_text)
            h.setWordWrap(True)
            h.setStyleSheet("color: #6f78a8; font-size: 8pt;")
            lay.addWidget(h, 1, 0, 1, 3)
        self._busy = False

    def _from_slider(self, v):
        if self._busy:
            return
        self._busy = True
        self.spin.setValue(self.lo + v * self.step)
        self._busy = False
        self.changed.emit()

    def _from_spin(self, v):
        if self._busy:
            return
        self._busy = True
        self.slider.setValue(int(round((v - self.lo) / self.step)))
        self._busy = False
        self.changed.emit()

    def value(self):
        if self.kind is bool:
            return self.chk.isChecked()
        v = self.spin.value()
        return int(v) if self.kind in (int, "dir") else float(v)

    def set_value(self, v):
        self._busy = True
        if self.kind is bool:
            self.chk.setChecked(bool(v))
        else:
            self.spin.setValue(type(self.spin.value())(v))
            self.slider.setValue(int(round((float(v) - self.lo)
                                           / self.step)))
        self._busy = False


class _Bridge(QObject):
    done = pyqtSignal(object)


class SettingsPanel(QWidget):
    """All generation settings in tabs + the instant preview."""
    changed = pyqtSignal()

    def __init__(self, project, style=""):
        super().__init__()
        self.p = project
        self.style = style
        self.rows = {}
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        for name, rows in GROUPS:
            page = QWidget()
            v = QVBoxLayout(page)
            for key, label, kind, lo, hi, step, help_text, only in rows:
                r = ParamRow(key, label, kind, lo, hi, step, help_text)
                r.only = only
                r.changed.connect(self._changed)
                self.rows[key] = r
                v.addWidget(r)
            v.addStretch()
            sc = QScrollArea()
            sc.setWidgetResizable(True)
            sc.setWidget(page)
            self.tabs.addTab(sc, name)
        lay.addWidget(self.tabs, 5)
        # ---- preview
        right = QVBoxLayout()
        top = QHBoxLayout()
        t = QLabel("Preview")
        t.setStyleSheet("font-size: 12pt; font-weight: 700;")
        top.addWidget(t)
        self.lbl_pv = QLabel("")
        self.lbl_pv.setStyleSheet("color: #9aa3d0; font-size: 8pt;")
        top.addWidget(self.lbl_pv, stretch=1)
        self.chk_auto = QCheckBox("Auto")
        self.chk_auto.setChecked(True)
        self.chk_auto.setToolTip("Make new samples after every change")
        top.addWidget(self.chk_auto)
        self.chk_lbl = QCheckBox("Labels")
        self.chk_lbl.toggled.connect(lambda _v: self._show_pv())
        top.addWidget(self.chk_lbl)
        right.addLayout(top)
        grid = QGridLayout()
        self.pv_views = []
        for i in range(4):
            v = ZoomView(placeholder="press Preview")
            v.setMinimumSize(220, 160)
            self.pv_views.append(v)
            grid.addWidget(v, i // 2, i % 2)
        right.addLayout(grid, stretch=1)
        brow = QHBoxLayout()
        for txt, fn, tip in (
                ("Preview", self.preview, "Make 4 samples with these "
                 "settings"),
                ("New samples", self.new_samples, "Other random pictures"),
                ("Open big", self.open_big, "Look at the samples zoomed")):
            b = QPushButton(txt)
            b.setToolTip(tip)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setMinimumHeight(30)
            b.setStyleSheet("QPushButton { background: #2a2e52; color: "
                            "white; border: none; border-radius: 6px; "
                            "padding: 4px 12px; font-weight: 600; }")
            b.clicked.connect(lambda *_a, f=fn: f())
            brow.addWidget(b)
        right.addLayout(brow)
        lay.addLayout(right, 6)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.preview)
        self._bridge = _Bridge()
        self._bridge.done.connect(self._pv_done)
        self._gen = None
        self._gen_sig = None
        self._running = False
        self._again = False
        self._seed0 = 900000
        self._samples = []

    # ------------------------------------------------------------ values
    def load(self):
        g = self.p.data["gen"]
        lay = g.get("layout", "fixed")
        for k, r in self.rows.items():
            r.set_value(g.get(k, 0))
            r.setEnabled(r.only in (None, lay))
        self._samples = []
        for v in self.pv_views:
            v.set_image(None)

    def values(self):
        return {k: r.value() for k, r in self.rows.items()}

    def store(self):
        self.p.data["gen"].update(self.values())
        self.p.save()

    def _changed(self):
        self.changed.emit()
        if self.chk_auto.isChecked():
            self._timer.start(500)

    # ------------------------------------------------------------ preview
    def _data_sig(self):
        d = self.p.data
        return json.dumps([d.get("shots"), d.get("backgrounds"),
                           d.get("distractors"), d.get("use_backgrounds"),
                           d.get("classes")], sort_keys=True, default=str)

    def new_samples(self):
        self._seed0 += 101
        self.preview()

    def preview(self):
        ok, probs = self.p.readiness()
        if not ok:
            self.lbl_pv.setText("Not ready: " + probs[0])
            return
        if self._running:
            self._again = True
            return
        self._running = True
        g = dict(self.p.data["gen"])
        g.update(self.values())
        sig = self._data_sig()
        seed0 = self._seed0
        self.lbl_pv.setText("making samples…" if self._gen_sig == sig else
                            "preparing the cut-outs (once)…")

        def work():
            out, err = [], None
            try:
                if self._gen is None or self._gen_sig != sig:
                    self._gen = synth.Generator(self.p)
                    self._gen_sig = sig
                gen = self._gen
                gen.g = dict(g, _mono=gen.data["mono"])
                k = 0
                while len(out) < 4 and k < 16:
                    r = gen.make(seed0 + k)
                    k += 1
                    if r is not None:
                        out.append(r)
            except Exception as e:                    # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
            self._bridge.done.emit((out, err))
        threading.Thread(target=work, daemon=True).start()

    def _pv_done(self, res):
        out, err = res
        self._running = False
        if err:
            self.lbl_pv.setText("preview failed: " + err[:120])
        else:
            self._samples = out
            n = sum(len(lab["objects"]) for _im, lab in out)
            msg = f"{len(out)} samples, {n} labelled parts"
            g = self.values()
            gen = self._gen
            if gen is not None and not gen.data["empty_bgs"] and \
                    int(g.get("count_max") or 0) > 0 and \
                    self.p.data["gen"].get("layout") == "loose":
                msg += ("  -  an exact number of parts needs empty-station "
                        "pictures (step 4); without them every part of a "
                        "shot is put back, so there can be more")
            self.lbl_pv.setText(msg)
            self._show_pv()
        if self._again:
            self._again = False
            self.preview()

    def _show_pv(self):
        for i, v in enumerate(self.pv_views):
            if i < len(self._samples):
                im, lab = self._samples[i]
                if self.chk_lbl.isChecked():
                    im = synth.draw_labels(im, lab, self.p.classes)
                v.set_image(im, keep_view=True)
            else:
                v.set_image(None)

    def open_big(self):
        if not self._samples:
            return
        smp = list(self._samples)

        def loader(i):
            im, lab = smp[i]
            return (im, synth.draw_labels(im, lab, self.p.classes),
                    f"{len(lab['objects'])} labelled part(s), "
                    f"{lab.get('clutter', 0)} other object(s)")
        ImageViewer(self, list(range(len(smp))), loader, 0,
                    title="Preview samples", style=self.style).exec()


__all__ = ["SettingsPanel", "GROUPS", "ALL_KEYS", "cv2"]
