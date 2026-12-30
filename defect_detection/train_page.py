"""
train_page.py  -  step 3 of the Defect detection window: TRAIN, laid out like
the Train step of Part Train.

  left    the algorithms with their 4 levels; ★ = suggested
  middle  this PC, where to train (this PC / Kaggle), all training settings,
          filled in for the chosen level and free to change
  right   live training: graphs, progress, time left, log, both stop buttons
  below   trained models (compare, use, delete), what the result means, all
          scores against the limit, result pictures with heat map
"""
import glob
import json
import os
import re
import sys
import time

from PyQt6.QtCore import (Qt, QProcess, QProcessEnvironment, QSize, QTimer,
                          QUrl)
from PyQt6.QtGui import QBrush, QColor, QDesktopServices
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFrame, QGridLayout,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QListWidget,
    QListWidgetItem, QProgressBar, QRadioButton, QScrollArea, QSpinBox,
    QSplitter, QTableWidget, QTableWidgetItem, QTextEdit, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget)

from . import KINDS, KIND_NAME, LEVELS, advice, infer, kaggle_job
from .curves import ChartWidget
from .kaggle_box import KaggleBox
from .project import MIN_OK, GOOD_OK, read_image, read_json, write_json
from .views import ZoomView, zoom_bar

COL = {"good": "#10b981", "info": "#4f7cff", "warn": "#f59e0b",
       "bad": "#f43f5e"}
ICON = {"good": "✔", "info": "ℹ", "warn": "⚠", "bad": "✖"}
GREY = "#44444e"
KEYS = ("step", "train", "val", "ok", "ng", "cover")


def package_env():
    env = QProcessEnvironment.systemEnvironment()
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env.insert("PYTHONPATH", here + os.pathsep + env.value("PYTHONPATH"))
    env.insert("PYTHONIOENCODING", "utf-8")
    return env


class TrainPage(QWidget):
    def __init__(self, wizard, h):
        """h: helpers of the window (btn, hint, title, say, ask, style,
        icon, ScorePlot)"""
        super().__init__()
        self.w, self.p, self.h = wizard, wizard.p, h
        self.hw = None
        self.proc = None
        self.mode = None                   # local / kaggle / finish
        self.url = None
        self.run_id = None
        self.hist = {k: [] for k in KEYS}
        self.kind_now = "featcae"          # of the graphs
        self._result = None
        self._buf = b""
        self._t0, self._p0 = None, 0.0
        self._filling = False
        self.set_w = {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        top = QSplitter(Qt.Orientation.Horizontal)
        top.addWidget(self._build_browser())
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.Shape.NoFrame)
        sc.setWidget(self._build_settings())
        sc.setMinimumWidth(425)
        sc.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        top.addWidget(sc)
        top.addWidget(self._build_live())
        top.setSizes([370, 440, 550])
        vs = QSplitter(Qt.Orientation.Vertical)
        vs.addWidget(top)
        vs.addWidget(self._build_results())
        vs.setSizes([500, 270])
        lay.addWidget(vs)
        d = self.p.d
        rec = advice.recommend(None, 99, d["kind"])
        self._pick(d["kind"], d["level"] or rec["level"])
        if d.get("params_for") == [d["kind"], d["level"]]:
            self._set_values(d["params"])
        self._where()
        self.refresh()

    # ========================================================== browser
    def _build_browser(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 4, 0)
        v.addWidget(self.h.title("Choose a model"))
        self.lbl_adv = QLabel("Looking at this PC...")
        self.lbl_adv.setWordWrap(True)
        self.lbl_adv.setStyleSheet("background: #121530; border-left: 4px "
                                   "solid #10b981; padding: 8px;")
        v.addWidget(self.lbl_adv)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Model", "Network", "Picture",
                                   "CPU ms", "Steps"])
        self.tree.setStyleSheet(
            "QTreeWidget { background: #080a17; color: #eef0ff; border: 1px "
            "solid #272c58; } QTreeWidget::item:selected { background: "
            "#2c3478; }")
        self.tree.header().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        self.tree.setMinimumHeight(180)
        for k, t in KINDS:
            top = QTreeWidgetItem([t])
            top.setFirstColumnSpanned(True)
            self.tree.addTopLevelItem(top)
            top.setFirstColumnSpanned(True)
            for lv in LEVELS:
                c = advice.PARAMS[k][lv]
                ms = advice.CPU_MS[k][lv]
                it = QTreeWidgetItem([
                    advice.level_name(k, lv),
                    advice.NET_NAME[c.get("backbone") or c["size"]],
                    f"{c['img']} px", f"{ms}" if ms else "slow",
                    f"{c['steps']}" if "steps" in c else "none"])
                it.setData(0, Qt.ItemDataRole.UserRole, (k, lv))
                top.addChild(it)
        self.tree.expandAll()
        self.tree.currentItemChanged.connect(lambda *_: self._model())
        v.addWidget(self.tree, stretch=1)
        self.lbl_about = self.h.hint()
        v.addWidget(self.lbl_about)
        self.b_adv = self.h.btn("Use the recommendation", self.use_advice,
                                GREY)
        v.addWidget(self.b_adv)
        return w

    def _items(self):
        for i in range(self.tree.topLevelItemCount()):
            t = self.tree.topLevelItem(i)
            for j in range(t.childCount()):
                yield t.child(j)

    def _pick(self, kind, level):
        for it in self._items():
            if it.data(0, Qt.ItemDataRole.UserRole) == (kind, level):
                self.tree.setCurrentItem(it)

    def model(self):
        """(kind, level) chosen in the list"""
        it = self.tree.currentItem()
        d = it.data(0, Qt.ItemDataRole.UserRole) if it else None
        return d or self._last

    _last = ("featcae", 1)

    def _model(self):
        it = self.tree.currentItem()
        if it is None or not it.data(0, Qt.ItemDataRole.UserRole):
            return
        kind, _lv = self._last = it.data(0, Qt.ItemDataRole.UserRole)
        self._about()
        self.fill()

    def _about(self):
        kind = self._last[0]
        t = advice.ABOUT[kind]
        if kind == "efficientad" and self.hw is not None and \
                not self.hw["gpu"]:
            t += ("\nThis PC has no usable NVIDIA card: each check is slower "
                  "here than with FeatCAE or PatchCore level 1.")
        self.lbl_about.setText(t)

    def set_hw(self, hw):
        first = self.hw is None
        self.hw = hw
        self.advise()
        self._about()
        if first and not self.p.runs() and not self.p.d["level"]:
            self.use_advice()

    def advise(self):
        if self.hw is None:
            self.b_adv.setEnabled(False)
            return
        r = advice.recommend(self.hw, len(self.p.shots("ok")))
        hw = (self.hw["gpu"] or "Processor only"
              + (f" ({self.hw['why']})" if self.hw.get("why") else ""))
        self.lbl_adv.setText(
            f"This PC: {hw}<br>Recommended: <b>{KIND_NAME[r['kind']]}, level "
            f"{r['level']}</b>. {r['why']}")
        self.b_adv.setEnabled(True)
        for it in self._items():
            k, lv = it.data(0, Qt.ItemDataRole.UserRole)
            star = (k, lv) == (r["kind"], r["level"])
            it.setText(0, ("★ " if star else "") + advice.level_name(k, lv))
            it.setForeground(0, QBrush(QColor("#ffd43b" if star else
                                              "#eef0ff")))
        self._size_hint()

    def use_advice(self):
        r = advice.recommend(self.hw, len(self.p.shots("ok")))
        self._pick(r["kind"], r["level"])

    # ========================================================= settings
    def _build_settings(self):
        w = QWidget()
        w.setObjectName("page")
        v = QVBoxLayout(w)
        v.setContentsMargins(4, 0, 8, 0)
        d = self.p.d
        g = QGroupBox("Where to train")
        gl = QVBoxLayout(g)
        self.rb_local = QRadioButton("This PC")
        self.rb_kaggle = QRadioButton("Online - Kaggle (free NVIDIA card)")
        for r in (self.rb_local, self.rb_kaggle):
            r.setStyleSheet("color: #eef0ff;")
            gl.addWidget(r)
        (self.rb_kaggle if d["where"] == "kaggle" else
         self.rb_local).setChecked(True)
        self.kg = KaggleBox(self.p, self.h.btn, self.h.hint, self.h.say,
                            self.h.style)
        v.addWidget(g)
        v.addWidget(self.kg)
        self.rb_kaggle.toggled.connect(lambda *_: self._where())
        self.g_set = QGroupBox("Training settings (filled in for you)")
        self.grid = QGridLayout(self.g_set)
        v.addWidget(self.g_set)
        self.lbl_small = self.h.hint()
        v.addWidget(self.lbl_small)
        v.addWidget(self.h.btn("Fill in again automatically", self.fill,
                               GREY))
        g = QGroupBox("Pictures and limit")
        gl = QGridLayout(g)
        self.sp_var = QSpinBox()
        self.sp_var.setRange(1, 50)
        self.sp_var.setValue(int(d["variations"]))
        self.sp_var.setToolTip("Training pictures made from each OK picture "
                               "(step 2 shows examples).")
        self.sp_k = QDoubleSpinBox()
        self.sp_k.setRange(1, 10)
        self.sp_k.setSingleStep(0.5)
        self.sp_k.setValue(float(d["k"]))
        self.sp_k.setToolTip("The limit without NG pictures: average OK score "
                             "+ this many times its spread. Higher = fewer "
                             "false NG, but mild defects can be missed.")
        self.cmb_dev = QComboBox()
        self.cmb_dev.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_dev.setMinimumContentsLength(10)
        self.cmb_dev.addItem("NVIDIA card when there is one", "auto")
        self.cmb_dev.addItem("Processor (CPU)", "cpu")
        self.cmb_dev.setCurrentIndex(max(0, self.cmb_dev.findData(
            d["device"])))
        for i, (t, x) in enumerate((
                ("Pictures from each OK picture", self.sp_var),
                ("Limit safety", self.sp_k), ("Run on", self.cmb_dev))):
            gl.addWidget(QLabel(t), i, 0)
            gl.addWidget(x, i, 1)
        v.addWidget(g)
        v.addStretch()
        return w

    def _where(self):
        self.kg.setVisible(self.rb_kaggle.isChecked())
        self.cmb_dev.setEnabled(self.rb_local.isChecked())
        self.buttons()

    def fill(self):
        """The settings of the chosen level"""
        kind, lv = self._last
        while self.grid.count():
            it = self.grid.takeAt(0)
            if it.widget():
                it.widget().hide()
                it.widget().deleteLater()
        self.set_w = {}
        for r, (k, val) in enumerate(advice.PARAMS[kind][lv].items()):
            if k in ("backbone", "size", "img"):
                x = QComboBox()
                for o in {"backbone": (advice.R18, advice.R50, advice.W50),
                          "size": ("small", "medium"),
                          "img": (256, 320, 384, 512)}[k]:
                    x.addItem(str(o) if k == "img" else advice.NET_NAME[o],
                              o)
                x.currentIndexChanged.connect(lambda *_: self._changed())
            elif k == "amp":
                x = QCheckBox(advice.LABEL[k])
                x.toggled.connect(lambda *_: self._changed())
            elif k == "lr":
                x = QDoubleSpinBox()
                x.setDecimals(6)
                x.setRange(0.000001, 0.1)
                x.setSingleStep(0.0001)
                x.valueChanged.connect(lambda *_: self._changed())
            else:
                x = QSpinBox()
                lo, hi, st = {
                    "steps": (50, 500000, 500), "latent": (4, 1024, 10),
                    "batch": (1, 65536, 1 if kind == "efficientad" else 256),
                    "patience": (0, 100, 1), "memory": (100, 100000, 500),
                    "pool": (1000, 1000000, 10000)}[k]
                x.setRange(lo, hi)
                x.setSingleStep(st)
                if k == "patience":
                    x.setSpecialValueText("off")
                x.valueChanged.connect(lambda *_: self._changed())
            x.setMinimumWidth(110)
            if isinstance(x, QComboBox):
                x.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy
                                      .AdjustToMinimumContentsLengthWithIcon)
                x.setMinimumContentsLength(8)
            x.setToolTip(advice.WHY[k])
            if k != "amp":
                l = QLabel(advice.LABEL[k])
                l.setToolTip(advice.WHY[k])
                self.grid.addWidget(l, r, 0)
            self.grid.addWidget(x, r, 1)
            self.set_w[k] = x
        self.chk_conv3 = None
        if kind == "featcae":
            self.chk_conv3 = QCheckBox("3x3 instead of 1x1 (as your script)")
            self.chk_conv3.setToolTip("Looks at the neighbour places too: "
                                      "slower, can miss small defects.")
            self.grid.addWidget(self.chk_conv3, 20, 0, 1, 2)
        self._set_values(advice.PARAMS[kind][lv])

    def _set_values(self, d):
        self._filling = True
        for k, x in self.set_w.items():
            if k not in d:
                continue
            if isinstance(x, QComboBox):
                x.setCurrentIndex(max(0, x.findData(d[k])))
            elif isinstance(x, QCheckBox):
                x.setChecked(bool(d[k]))
            else:
                x.setValue(d[k])
        if self.chk_conv3 is not None:
            self.chk_conv3.setChecked(bool(self.p.d["conv3"]))
        self._filling = False
        self._changed()

    def values(self):
        return {k: x.currentData() if isinstance(x, QComboBox) else
                x.isChecked() if isinstance(x, QCheckBox) else x.value()
                for k, x in self.set_w.items()}

    def _changed(self):
        if self._filling:
            return
        std = advice.PARAMS[self._last[0]][self._last[1]]
        n = sum(abs(v - std[k]) > 1e-9 if isinstance(v, float) else
                v != std[k] for k, v in self.values().items())
        self.g_set.setTitle("Training settings (filled in for you)" if not n
                            else f"Training settings ({n} changed by you)")
        self._size_hint()

    def _size_hint(self):
        d = advice.smallest_defect(self.p.size(), self.values().get("img"))
        self.lbl_small.setText("" if d is None else (
            f"Defects smaller than about {d} x {d} pixels of the area can be "
            "missed." + (" Draw the area smaller or use a bigger picture "
                         "size for smaller ones." if d > 4 else "")))

    def store(self):
        """into project.d (the window saves it)"""
        kg, extra = self.kg.values()
        kind, lv = self._last
        self.p.d.update(
            kind=kind, level=lv, params=self.values(), params_for=[kind, lv],
            where="kaggle" if self.rb_kaggle.isChecked() else "local",
            kaggle=kg, extra=extra, device=self.cmb_dev.currentData(),
            k=self.sp_k.value(), variations=self.sp_var.value(),
            conv3=self.chk_conv3 is not None and self.chk_conv3.isChecked())

    # ============================================================= live
    def _build_live(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(4, 0, 0, 0)
        r = QHBoxLayout()
        b = self.h.btn
        self.b_start = b("▶  Start training", self.start, "#10b981")
        self.b_save = b("■  Stop and save", lambda: self.stop("save"),
                        "#f59e0b", "Ends the training now and makes a "
                        "finished model from what was learned so far")
        self.b_kill = b("✖  Stop now", lambda: self.stop("kill"), "#f43f5e",
                        "Ends without a model")
        for x in (self.b_start, self.b_save, self.b_kill):
            r.addWidget(x)
        v.addLayout(r)
        self.lbl_live = QLabel("Not started")
        self.lbl_live.setWordWrap(True)
        self.lbl_live.setStyleSheet("font-size: 12pt; font-weight: 700;")
        v.addWidget(self.lbl_live)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        v.addWidget(self.bar)
        r = QHBoxLayout()
        self.ch_loss = ChartWidget("Loss (lower = better)")
        self.ch_score = ChartWidget("Score of pictures it does not learn")
        self.ch_score.colors = {"worst OK": "#10b981",
                                "mildest NG": "#f43f5e"}
        self.ch_score.setToolTip(
            "Green: the highest score of good pictures that are kept back. "
            "Red: the lowest score of your NG pictures. The gap between the "
            "lines is what separates good from bad. FeatCAE: the lines can "
            "be nearly flat from the start, because the comparison place by "
            "place needs no training.")
        r.addWidget(self.ch_loss)
        r.addWidget(self.ch_score)
        v.addLayout(r, stretch=1)
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMinimumHeight(70)
        self.log_box.setMaximumHeight(130)
        v.addWidget(self.log_box)
        r = QHBoxLayout()
        self.b_page = b("Open on Kaggle", lambda: self.url and
                        QDesktopServices.openUrl(QUrl(self.url)))
        self.b_follow = b("Follow / download the last Kaggle run",
                          self.follow, GREY, "The window was closed or the "
                          "download failed: get the model again. Nothing is "
                          "trained twice.")
        r.addWidget(self.b_page)
        r.addWidget(self.b_follow)
        r.addStretch()
        v.addLayout(r)
        return w

    def log(self, t):
        self.log_box.append(t)

    def _charts(self):
        h, pc = self.hist, self.kind_now == "patchcore"
        self.ch_loss.title = ("Farthest place not in the memory (lower = "
                              "better)" if pc else "Loss (lower = better)")
        # the first points are huge and would hide everything else
        i = min(2, len(h["step"]) // 8)
        xs = h["step"][i:]
        self.ch_loss.set_series({"distance": h["cover"][i:]} if pc else {
            "training": h["train"][i:], "not learned OK": h["val"][i:]}, xs)
        self.ch_score.setVisible(not pc)
        self.ch_score.set_series({"worst OK": h["ok"][i:],
                                  "mildest NG": h["ng"][i:]}, xs)

    # ============================================================= runs
    def running(self):
        return self.proc is not None

    def start(self):
        if self.running():
            return
        cloud = self.rb_kaggle.isChecked()
        say, ask = self.h.say, self.h.ask
        if cloud:
            why = self.kg.usable()
        else:
            ok, why = infer.can_train()
            why = "" if ok else why
        if why:
            say(self, "error", "Cannot train yet", why)
            return
        n = len(self.p.shots("ok"))
        if n < MIN_OK:
            say(self, "warn", "Not enough pictures",
                f"{n} OK pictures. At least {MIN_OK} are needed, {GOOD_OK} "
                "or more are better.")
            return
        if n < 10 and not ask(
                self, "Very few pictures",
                f"Only {n} OK pictures. The model will start, but the limit "
                f"will not be reliable. {GOOD_OK} or more pictures of "
                "different good parts are recommended.",
                yes="Train anyway", no="Take more"):
            return
        self.w._settings()
        d = self.p.d
        if cloud and not kaggle_job.state(self.p).get("sent") and not ask(
                self, "Upload the pictures to Kaggle?",
                f"{n + len(self.p.shots('ng'))} pictures of this area leave "
                "this PC. They go into a PRIVATE data set of the account '"
                f"{d['kaggle'].get('user')}'. Make sure your customer and "
                "your company allow it.", yes="Upload and train",
                no="Cancel"):
            return
        if not cloud and d["kind"] == "efficientad" and \
                self.hw is not None and not self.hw["gpu"] and not ask(
                    self, "EfficientAD without an NVIDIA card",
                    advice.recommend(self.hw, n, "efficientad")["why"],
                    yes="Train here anyway", no="Back"):
            return
        self.run_id = self.p.new_run(d["kind"], d["level"])
        write_json(os.path.join(self.p.run_dir(self.run_id), "job.json"), d)
        self.kind_now = d["kind"]
        self._launch("kaggle" if cloud else "local", [
            "-m", "defect_detection." + ("kaggle_job" if cloud else
                                         "train_worker"),
            os.path.abspath(self.p.area_dir), self.run_id])

    def follow(self):
        rid = kaggle_job.state(self.p).get("run")
        if not rid or self.running():
            return
        rd = self.p.run_dir(rid)
        os.makedirs(rd, exist_ok=True)
        if os.path.exists(os.path.join(rd, "stop")):
            os.remove(os.path.join(rd, "stop"))
        self.run_id = rid
        job = read_json(os.path.join(rd, "job.json"), {})
        self.kind_now = job.get("kind", "featcae")
        self._launch("kaggle", [
            "-m", "defect_detection.kaggle_job",
            os.path.abspath(self.p.area_dir), rid, "--follow"])

    def measure(self):
        r = self.picked()
        if r and not self.running():
            self.run_id = r
            infer.close()                  # frees the file and the card
            self._launch("finish", [
                "-m", "defect_detection.finish",
                os.path.abspath(self.p.area_dir), r])

    def _launch(self, mode, args):
        self.mode, self.url, self._result = mode, None, None
        self._t0, self._p0, self._buf = None, 0.0, b""
        self.log_box.clear()
        self.bar.setValue(0)
        if mode != "finish":
            self.hist = {k: [] for k in KEYS}
            self._charts()
        self.lbl_live.setText("Starting...")
        self.proc = QProcess(self)
        self.proc.setProcessEnvironment(package_env())
        self.proc.setProcessChannelMode(
            QProcess.ProcessChannelMode.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(lambda *_: self._finished())
        self.proc.errorOccurred.connect(self._proc_error)
        self.proc.start(sys.executable, args)
        self.buttons()

    def _proc_error(self, e):
        if e == QProcess.ProcessError.FailedToStart:
            self._result = ("failed", "The training process could not "
                                      "start.")
            self._finished()

    def _read(self):
        if self.proc is None:
            return
        self._buf += bytes(self.proc.readAllStandardOutput())
        *lines, self._buf = self._buf.split(b"\n")
        redraw = False
        for raw in lines:
            t = raw.decode("utf-8", "replace").rstrip()
            if not t.startswith("@@DD "):
                if t:
                    print("[defect training]", t)
                continue
            m = json.loads(t[5:])
            ev = m.pop("ev")
            if ev == "point":
                self._point(**m)
                redraw = True
            elif ev == "log":
                self.log(m["text"])
                redraw |= self._from_log(m["text"])
            elif ev == "phase":
                self.lbl_live.setText(m["text"])
                self.log(m["text"])
            elif ev == "cloud":
                self.url = m["url"]
                self.buttons()
            elif ev == "progress":
                self.bar.setValue(max(self.bar.value(),
                                      int(1000 * m["value"])))
                self._time_left(m["value"])
            elif ev in ("done", "failed", "stopped"):
                if m.get("trace"):
                    print(m["trace"])
                self._result = (ev, m.get("text", ""))
        if redraw:
            self._charts()

    def _point(self, **q):
        for k in KEYS:
            self.hist[k].append(q.get(k))

    def _from_log(self, t):
        """A training of the previous version sends no points: read the loss
        from its log."""
        m = re.match(r"step (\d+)/\d+\s+loss ([\d.]+)", t)
        if not m or any(v is not None for v in self.hist["val"]):
            return False
        s = int(m[1])
        if s > (self.hist["step"] or [0])[-1]:
            self._point(step=s, train=float(m[2]))
        return True

    def _time_left(self, q):
        now = time.time()
        if self._t0 is None or q < self._p0:
            self._t0, self._p0 = now, q
        elif now - self._t0 > 10 and q > self._p0 + 0.005 and q < 0.85:
            s = (now - self._t0) / (q - self._p0) * (0.88 - q)
            self.lbl_live.setText(
                "Training  -  " + (
                    f"about {s:.0f} seconds left" if s < 90 else
                    f"about {s / 60:.0f} minutes left" if s < 5400 else
                    f"about {s / 3600:.1f} hours left"))

    def stop(self, word):
        if not self.running():
            return
        with open(os.path.join(self.p.run_dir(self.run_id), "stop"),
                  "w") as f:
            f.write(word)
        self.lbl_live.setText("Finishing..." if word == "save" else
                              "Stopping...")
        p = self.proc
        if self.mode != "kaggle" and word == "kill":
            QTimer.singleShot(8000, lambda: p.kill() if self.proc is p
                              else None)

    def _finished(self):
        if self.proc is None:
            return
        self._read()
        p, self.proc = self.proc, None
        p.deleteLater()
        ev, txt = self._result or (
            "failed", "The training ended without a result (see the "
                      "console).")
        rid, mode, self.mode = self.run_id, self.mode, None
        say = self.h.say
        if mode == "finish":
            infer.close()
            self.lbl_live.setText("Measured" if ev == "done" else txt)
            if ev != "done":
                say(self, "warn", "Not finished", txt)
        elif ev != "done" and mode == "kaggle" and \
                kaggle_job.state(self.p).get("run") == rid:
            self.lbl_live.setText("Not finished: " + txt)
            say(self, "warn", "Kaggle", txt + "\n\nThe run on Kaggle is not "
                "lost: press 'Follow / download the last Kaggle run' to try "
                "again.")
        elif ev != "done":
            f = os.path.join(self.p.run_dir(rid), "stop")
            stopped = ev == "stopped" or (read_word(f) == "kill")
            self.p.delete_run(rid)
            self.lbl_live.setText("Stopped. Nothing was changed." if stopped
                                  else "Failed: " + txt)
            if not stopped:
                say(self, "error", "Training failed", txt)
        else:
            self.bar.setValue(1000)
            hf = os.path.join(self.p.run_dir(rid), "history.json")
            if not os.path.isfile(hf) and self.hist["step"]:
                write_json(hf, self.hist)
            self.p.load()
            if not self.p.d["active"]:
                self.p.use(rid)
                self.w._scores = {}
                self.lbl_live.setText("Finished - this model is in use now")
            else:
                self.lbl_live.setText("Finished - compare it below and press "
                                      "'Use this model' if it is better")
        self.refresh(rid)
        self.w._show_status()

    # ========================================================== results
    def _build_results(self):
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 4, 0, 0)
        v = QVBoxLayout()
        v.addWidget(self.h.title("Trained models"))
        self.tbl = QTableWidget(0, 6)
        self.tbl.setHorizontalHeaderLabels(
            ["Model", "NG caught", "Worst OK", "Mildest NG", "One check",
             "Trained"])
        self.tbl.horizontalHeaderItem(2).setToolTip(
            "In % of the limit, from good pictures the model did not learn. "
            "Well under 100 is good.")
        self.tbl.horizontalHeaderItem(3).setToolTip(
            "In % of the limit. Well over 100 is good.")
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows)
        self.tbl.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        hh = self.tbl.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.tbl.setMinimumHeight(90)
        self.tbl.itemSelectionChanged.connect(self._show_run)
        v.addWidget(self.tbl, stretch=1)
        r = QHBoxLayout()
        self.b_use = self.h.btn("Use this model", self.use, "#10b981")
        self.b_del = self.h.btn("Delete", self.delete, GREY)
        self.b_meas = self.h.btn("Measure again on this PC", self.measure,
                                 GREY)
        for x in (self.b_use, self.b_del, self.b_meas):
            r.addWidget(x)
        r.addStretch()
        v.addLayout(r)
        lay.addLayout(v, stretch=6)
        v = QVBoxLayout()
        v.addWidget(self.h.title("What it means"))
        self.lbl_mean = QLabel()
        self.lbl_mean.setObjectName("page")
        self.lbl_mean.setWordWrap(True)
        self.lbl_mean.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_mean.setAlignment(Qt.AlignmentFlag.AlignTop)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.Shape.NoFrame)
        sc.setWidget(self.lbl_mean)
        v.addWidget(sc, stretch=1)
        lay.addLayout(v, stretch=4)
        v = QVBoxLayout()
        self.plot = self.h.ScorePlot()
        self.plot.setMinimumHeight(110)
        self.plot.setMaximumHeight(130)
        v.addWidget(self.plot)
        self.pics = QListWidget()
        self.pics.setViewMode(QListWidget.ViewMode.IconMode)
        self.pics.setIconSize(QSize(110, 110))
        self.pics.setMovement(QListWidget.Movement.Static)
        self.pics.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.pics.setToolTip("Result pictures with heat map; double-click = "
                             "big. The number is % of the limit.")
        self.pics.itemDoubleClicked.connect(self._big)
        v.addWidget(self.pics, stretch=1)
        lay.addLayout(v, stretch=5)
        return w

    def refresh(self, select=None):
        self.p.load()
        select = select or self.picked() or self.p.d["active"]
        runs = self.p.runs()
        self._ids = [r for r, _ in runs]
        self.tbl.blockSignals(True)
        self.tbl.setRowCount(len(runs))
        for i, (rid, r) in enumerate(runs):
            t = r["threshold"]
            ok = [x for _n, s in r["ok_val"] for x in s]
            ng = [s for _n, s in r["ng"]]
            hit = sum(s >= t for s in ng)
            act = rid == self.p.d["active"]
            rt = r.get("runtime_name") or (
                "ONNX" if r.get("runtime") == "onnx" else "")
            for c, x in enumerate((
                    ("✔ " if act else "")
                    + f"{KIND_NAME[r['kind']].split(' (')[0]} L{r['level']}"
                    + ("" if r["network"] != "pdn" else
                       "  (built-in network)"),
                    f"{hit} of {len(ng)}" if ng else "-",
                    f"{100 * max(ok) / t:.0f} %",
                    f"{100 * min(ng) / t:.0f} %" if ng else "-",
                    f"{r['ms']:.0f} ms  {rt}",
                    r["made"][5:] + ("  Kaggle" if r.get("trained_on") else ""),
                    )):
                it = QTableWidgetItem(x)
                if act:
                    it.setForeground(QColor(COL["good"]))
                if c == 1 and ng and hit < len(ng):
                    it.setForeground(QColor(COL["bad"]))
                self.tbl.setItem(i, c, it)
        self.tbl.blockSignals(False)
        if select in self._ids:
            self.tbl.selectRow(self._ids.index(select))
        self._show_run()

    def picked(self):
        i = self.tbl.currentRow() if hasattr(self, "tbl") else -1
        return self._ids[i] if getattr(self, "_ids", None) and \
            self.tbl.selectedItems() and 0 <= i < len(self._ids) else None

    def _show_run(self):
        self.buttons()
        rid = self.picked()
        self.pics.clear()
        if rid is None:
            self.lbl_mean.setText(
                '<span style="color:#9aa3d0">After the first training this '
                "says in plain words how good the model is and what would "
                "make it better.</span>")
            self.plot.set([], [], None)
            return
        rd = self.p.run_dir(rid)
        r = read_json(os.path.join(rd, "result.json"))
        h = read_json(os.path.join(rd, "history.json"))
        self.lbl_mean.setText("<br>".join(
            f'<span style="color:{COL[c]}">{ICON[c]}</span> {t}'
            for c, t in advice.explain(r, h)))
        self.plot.set([x for _n, s in r["ok_val"] for x in s],
                      [s for _n, s in r["ng"]], r["threshold"])
        for f in sorted(glob.glob(os.path.join(rd, "pic_*.jpg"))):
            im = read_image(f)
            if im is None:
                continue
            cls, _i, q = os.path.basename(f)[4:-4].split("_")
            ic = self.h.icon(im, 110)
            it = QListWidgetItem(ic, f"{cls.upper()} {q}%")
            z = ic.actualSize(QSize(110, 110))
            it.setSizeHint(QSize(z.width() + 12, z.height() + 30))
            it.setForeground(QColor(COL["good" if (int(q) < 100) ==
                                        (cls == "ok") else "bad"]))
            it.setData(Qt.ItemDataRole.UserRole, f)
            self.pics.addItem(it)
        if not (self.running() and self.mode != "finish"):
            self.kind_now = r["kind"]
            self.hist = {k: (h or {}).get(k) or [None] * len(
                (h or {}).get("step", [])) for k in KEYS}
            self._charts()

    def _big(self, it):
        d = QDialog(self)
        d.setWindowTitle(it.text())
        d.setStyleSheet(self.h.style)
        d.resize(1000, 700)
        l = QVBoxLayout(d)
        v = ZoomView()
        v.set_image(read_image(it.data(Qt.ItemDataRole.UserRole)))
        l.addWidget(v, stretch=1)
        l.addWidget(zoom_bar(v))
        d.exec()

    def buttons(self):
        if not hasattr(self, "b_use"):
            return
        r, run = self.picked(), self.running()
        other = r is not None and r != self.p.d["active"]
        self.b_use.setEnabled(other and not run)
        self.b_del.setEnabled(other and not run)
        self.b_meas.setEnabled(r is not None and not run)
        self.b_start.setEnabled(not run)
        tr = run and self.mode != "finish"
        self.b_save.setEnabled(tr)
        self.b_kill.setEnabled(tr)
        self.b_page.setVisible(self.url is not None)
        self.b_follow.setVisible(
            not run and bool(kaggle_job.state(self.p).get("run")))
        for x in (self.tree, self.g_set, self.rb_local, self.rb_kaggle):
            x.setEnabled(not run)

    def use(self):
        r = self.picked()
        if r:
            self.p.use(r)
            self.w._scores = {}
            self.refresh(r)
            self.w._show_status()

    def delete(self):
        r = self.picked()
        if r and self.h.ask(self, "Delete this model?", r, yes="Delete",
                            no="Keep"):
            self.p.delete_run(r)
            self.refresh()

    # ========================================================== closing
    def may_close(self):
        """False = stay.  Ends the process when the window closes."""
        if not self.running():
            return True
        if self.mode == "kaggle" and not self.h.ask(
                self, "Training on Kaggle is running",
                "Close the window? The training goes on at Kaggle. Get the "
                "model later with 'Follow / download the last Kaggle run'."
                if self.url else
                "Close the window? The upload is not finished, so the "
                "training will not start.", yes="Close", no="Stay here"):
            return False
        if self.mode == "local" and not self.h.ask(
                self, "Training is running",
                "Close the window and stop the training?",
                yes="Stop and close", no="Keep training"):
            return False
        p, self.proc = self.proc, None
        if p is not None:
            p.blockSignals(True)
            p.kill()
            p.waitForFinished(3000)
            if self.mode == "local":
                self.p.delete_run(self.run_id)
        return True


def read_word(f):
    try:
        with open(f) as x:
            return x.read().strip()
    except OSError:
        return ""
