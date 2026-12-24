"""
train_page.py  -  step 7 of the Part Train wizard: TRAIN.

  left   model browser: kind of result (boxes / outlines / turned boxes),
         families as folders, every model with size, speed, accuracy and
         licence; sort lightest / fastest / most accurate; ★ = suggested
  middle this PC (detected), training settings filled in automatically
         (every value says why), where to train: this PC or Kaggle (free
         cloud GPU, kaggle_worker.py)
  right  live training: epoch, time left, charts, short log; Stop (finish
         the batch, check, save) and Stop now
  below  results: what the curves mean (plain words), generated vs REAL
         test score, result pictures, "Use this model"

Training runs in its own process (train_worker.py), so the window stays
free and Stop always works.
"""
import datetime
import glob
import json
import os
import shutil
import sys
import time

from PyQt6.QtCore import Qt, QProcess, QProcessEnvironment, QTimer, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtGui import QColor, QBrush
from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QGridLayout, QLabel, QComboBox,
    QTreeWidget, QTreeWidgetItem, QSpinBox, QDoubleSpinBox, QCheckBox,
    QGroupBox, QProgressBar, QTextEdit, QSplitter, QHeaderView, QScrollArea,
    QRadioButton, QButtonGroup, QTableWidget, QTableWidgetItem, QLineEdit,
    QDialog, QFileDialog, QApplication)

from . import zoo, hardware, analysis, start_from
from . import kaggle_cloud as kc
from .curves import ChartWidget
from .views import ImageViewer
from .train_worker import parse, MARK

LEVEL_COL = {"good": "#10b981", "info": "#4f7cff", "warn": "#f59e0b",
             "bad": "#f43f5e"}
LEVEL_ICON = {"good": "✔", "info": "ℹ", "warn": "⚠", "bad": "✖"}


def _pkg_root():
    """Folder that holds the part_train package (for the worker)."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TrainPage(QWidget):
    def __init__(self, wizard, btn, hint, title, say, ask, style):
        super().__init__()
        self.wz = wizard
        self.p = wizard.p
        self._btn, self._hint, self._say, self._ask = btn, hint, say, ask
        self.style = style
        self.hw = None
        self.proc = None
        self.run_dir = None
        self.history = []
        self.events = []
        self.test = None
        self.final = None
        self.state = "idle"          # idle | running | done | failed
        self.raw_tail = []
        self._buf = ""
        self._t0 = None
        self.model = None
        self.src = None               # trained model to start from, or None
        self.base = None              # its score before the training
        self.cloud = False            # the current / last run is on Kaggle
        self.cloud_url = None
        self._stage = ""
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self._build_browser(title))
        sc = QScrollArea()                 # never squeezed on small screens
        sc.setWidgetResizable(True)
        sc.setFrameShape(QScrollArea.Shape.NoFrame)
        sc.setWidget(self._build_settings())
        sc.setMinimumWidth(300)
        split.addWidget(sc)
        split.addWidget(self._build_live())
        split.setSizes([520, 360, 560])
        vs = QSplitter(Qt.Orientation.Vertical)
        vs.addWidget(split)
        vs.addWidget(self._build_results())
        vs.setSizes([560, 260])
        lay.addWidget(vs)
        self._tick = QTimer(self)
        self._tick.timeout.connect(self._update_time)
        self._tick.start(1000)

    # ============================================================ browser
    def _build_browser(self, title):
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(title("Choose a model"))
        row = QHBoxLayout()
        self.cmb_task = QComboBox()
        for k, t in zoo.TASKS.items():
            self.cmb_task.addItem(t, k)
        self.cmb_task.setToolTip(
            "Boxes: where the part is.  Outlines: its exact pixels (best "
            "for measuring, touching parts).  Turned boxes: tight boxes "
            "for long / tilted parts.")
        self.cmb_task.currentIndexChanged.connect(self._fill_tree)
        row.addWidget(self.cmb_task)
        self.cmb_sort = QComboBox()
        for k, t in (("light", "Lightest first"), ("fast", "Fastest first"),
                     ("accurate", "Most accurate first")):
            self.cmb_sort.addItem(t, k)
        self.cmb_sort.currentIndexChanged.connect(self._fill_tree)
        row.addWidget(self.cmb_sort)
        self.cmb_group = QComboBox()
        self.cmb_group.addItem("Group by family", "family")
        self.cmb_group.addItem("Group by size", "size")
        self.cmb_group.addItem("No groups", "none")
        self.cmb_group.currentIndexChanged.connect(self._fill_tree)
        row.addWidget(self.cmb_group)
        v.addLayout(row)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Model", "Params M", "GFLOPs",
                                   "COCO acc.", "CPU ms", "GPU ms", "Licence",
                                   "Status"])
        self.tree.setRootIsDecorated(True)
        self.tree.setAlternatingRowColors(False)
        self.tree.header().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.itemSelectionChanged.connect(self._model_picked)
        self.tree.setStyleSheet("QTreeWidget { background: #080a17; "
                                "color: #eef0ff; border: 1px solid #272c58; }"
                                "QTreeWidget::item:selected { background: "
                                "#2c3478; } QHeaderView::section { "
                                "background: #121530; color: #9aa3d0; "
                                "border: none; padding: 4px; }")
        v.addWidget(self.tree, stretch=1)
        self.lbl_model = self._hint("")
        v.addWidget(self.lbl_model)
        v.addWidget(self._hint(
            "COCO accuracy = how capable a model is on a big general data "
            "set, not how well it finds YOUR part. For one part on a fixed "
            "station even the smallest model usually scores very high - "
            "start small, go bigger only if the results ask for it. "
            "★ = suggested for this PC. GPU ms: NVIDIA T4 with TensorRT."))
        return w

    def _fill_tree(self):
        task = self.cmb_task.currentData()
        how = self.cmb_sort.currentData()
        grp = self.cmb_group.currentData()
        rec = zoo.recommend(task, self.hw or {"gpus": []})
        sel = self.model["id"] if self.model else None
        self.tree.clear()
        items = sorted([m for m in zoo.CATALOG if m["task"] == task],
                       key=lambda m: zoo.sort_key(m, how))
        groups = {}
        if grp == "family":
            order = [f for f in zoo.FAMILIES
                     if any(m["family"] == f for m in items)]
            for f in order:
                gi = QTreeWidgetItem([f])
                gi.setFirstColumnSpanned(True)
                self.tree.addTopLevelItem(gi)
                groups[f] = gi
        elif grp == "size":
            names = {"n": "Nano / tiny", "t": "Tiny", "s": "Small",
                     "m": "Medium", "b": "Base", "l": "Large",
                     "x": "Extra large", "c": "Compact", "e": "Extended"}
            for size in zoo.SIZES:
                if any(m["size"] == size for m in items):
                    gi = QTreeWidgetItem([names.get(size, size)])
                    gi.setFirstColumnSpanned(True)
                    self.tree.addTopLevelItem(gi)
                    groups[size] = gi
        pick = None
        for m in items:
            ok, st = zoo.status(m)
            acc = m["mask_map"] if task == "segment" and m["mask_map"] else \
                m["map"]
            it = QTreeWidgetItem([
                ("★ " if m["id"] == rec["id"] else "") + m["name"],
                f"{m['params']:.1f}",
                "-" if m["gflops"] is None else f"{m['gflops']:.1f}",
                "-" if acc is None else (f"{acc:.1f}" + (" (DOTA50)"
                                                          if task == "obb"
                                                          else "")),
                "-" if not m["cpu_ms"] else f"{m['cpu_ms']:.0f}",
                "-" if not m["gpu_ms"] else f"{m['gpu_ms']:.1f}",
                m["license"].split(" ")[0], st])
            it.setData(0, Qt.ItemDataRole.UserRole, m["id"])
            it.setToolTip(0, m["note"] + "\n\nLicence: " + m["license"])
            it.setToolTip(7, st)
            if not ok:
                for c in range(8):
                    it.setForeground(c, QBrush(QColor("#6a72a3")))
            if m["id"] == rec["id"]:
                it.setForeground(0, QBrush(QColor("#ffd43b")))
            parent = groups.get(m["family"] if grp == "family" else
                                m["size"]) if groups else None
            (parent.addChild(it) if parent is not None
             else self.tree.addTopLevelItem(it))
            if m["id"] == (sel or rec["id"]):
                pick = it
        self.tree.expandAll()
        for c in range(1, 8):
            self.tree.resizeColumnToContents(c)
        if pick is not None:
            self.tree.setCurrentItem(pick)

    def _model_picked(self):
        it = self.tree.currentItem()
        mid = it.data(0, Qt.ItemDataRole.UserRole) if it else None
        if not mid:
            return
        self.model = zoo.BY_ID[mid]
        if self.src is not None and self.src["model_id"] != mid:
            # another model kind cannot take these weights
            self._set_src(None)
        ok, st = zoo.status(self.model)
        self.lbl_model.setText(
            f"{self.model['name']}: {self.model['note']}  Licence: "
            f"{self.model['license']}." + ("" if ok else f"  ({st})"))
        self.lbl_model.setStyleSheet("color: %s; font-size: 9pt;"
                                     % ("#9aa3d0" if ok else "#f59e0b"))
        self.auto()

    # ============================================================ settings
    def _build_settings(self):
        w = QWidget()
        v = QVBoxLayout(w)
        gb0 = QGroupBox("Start from")
        g0 = QVBoxLayout(gb0)
        self.cmb_src = QComboBox()
        self.cmb_src.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_src.setMinimumContentsLength(20)
        self.cmb_src.setToolTip(
            "General: learns your parts from the beginning.  A trained "
            "model: goes on from what it already knows - for more pictures, "
            "a changed area or a similar part. Much faster.")
        self.cmb_src.activated.connect(self._src_picked)
        g0.addWidget(self.cmb_src)
        self.lbl_src = self._hint("")
        g0.addWidget(self.lbl_src)
        v.addWidget(gb0)
        gb = QGroupBox("This PC")
        g = QVBoxLayout(gb)
        self.lbl_hw = self._hint("detecting…")
        g.addWidget(self.lbl_hw)
        g.addWidget(self._btn("Detect again", self.detect, "#44444e"))
        v.addWidget(gb)
        gb2 = QGroupBox("Where to train")
        g2 = QVBoxLayout(gb2)
        self.rb_local = QRadioButton("This PC")
        self.rb_kaggle = QRadioButton("Online - Kaggle (free cloud GPU)")
        self.rb_local.setChecked(True)
        grp = QButtonGroup(w)
        grp.addButton(self.rb_local)
        grp.addButton(self.rb_kaggle)
        g2.addWidget(self.rb_local)
        g2.addWidget(self.rb_kaggle)
        g2.addWidget(self._build_kaggle())
        self.rb_kaggle.toggled.connect(self._where_changed)
        v.addWidget(gb2)
        gb3 = QGroupBox("Training settings (filled in for you)")
        gl = QGridLayout(gb3)
        self.cmb_dev = QComboBox()
        self.sp_epochs = QSpinBox()
        self.sp_epochs.setRange(1, 2000)
        self.sp_batch = QSpinBox()
        self.sp_batch.setRange(1, 512)
        self.sp_imgsz = QSpinBox()
        self.sp_imgsz.setRange(64, 4096)
        self.sp_imgsz.setSingleStep(32)
        self.sp_pat = QSpinBox()
        self.sp_pat.setRange(1, 1000)
        self.sp_workers = QSpinBox()
        self.sp_workers.setRange(0, 32)
        self.sp_lr = QDoubleSpinBox()
        self.sp_lr.setRange(0.0, 1.0)
        self.sp_lr.setDecimals(5)
        self.sp_lr.setSingleStep(0.001)
        self.sp_lr.setSpecialValueText("auto")
        self.chk_amp = QCheckBox("Mixed precision (AMP)")
        self.rows_why = {}
        for r, (key, lab, wdg) in enumerate((
                ("device", "Run on", self.cmb_dev),
                ("epochs", "Epochs", self.sp_epochs),
                ("batch", "Batch size", self.sp_batch),
                ("imgsz", "Image size (px)", self.sp_imgsz),
                ("patience", "Stop after no gain for", self.sp_pat),
                ("workers", "Data loader workers", self.sp_workers),
                ("lr0", "Learning rate", self.sp_lr),
                ("amp", "", self.chk_amp))):
            if lab:
                gl.addWidget(QLabel(lab), r, 0)
            gl.addWidget(wdg, r, 1)
            self.rows_why[key] = wdg
        v.addWidget(gb3)
        v.addWidget(self._btn("Fill in again automatically", self.auto,
                              "#44444e"))
        self.lbl_guess = self._hint("")
        v.addWidget(self.lbl_guess)
        v.addStretch()
        return w

    # -------------------------------------------------------- start from
    def _fill_src(self):
        """The list of trained models that can be gone on from."""
        c = self.cmb_src
        c.blockSignals(True)
        c.clear()
        c.addItem("General pretrained model (from the beginning)", None)
        try:
            groups = start_from.sources(self.p)
        except OSError:
            groups = []
        n = 0
        for _title, items in groups:
            if items:
                c.insertSeparator(c.count())
            for s in items:
                c.addItem(s["label"], s)
                c.setItemData(c.count() - 1, s["label"],
                              Qt.ItemDataRole.ToolTipRole)
                n += 1
        c.insertSeparator(c.count())
        c.addItem("Open a model file…", "file")
        c.setItemData(c.count() - 1, "A trained .pt / .pth file. Open only "
                      "files you trust: model files can contain program "
                      "code.", Qt.ItemDataRole.ToolTipRole)
        i = 0
        if self.src is not None:
            i = next((k for k in range(c.count())
                      if isinstance(c.itemData(k), dict) and
                      c.itemData(k)["path"] == self.src["path"]), -1)
            if i < 0:                             # an opened file
                if os.path.isfile(self.src["path"]):
                    c.insertItem(1, self.src["label"], self.src)
                    i = 1
                else:
                    self.src, i = None, 0
            else:                    # newest facts (after 'Use this model')
                self.src = c.itemData(i)
        c.setCurrentIndex(i)
        c.blockSignals(False)
        self._n_src = n
        self._show_src()

    def _show_src(self):
        if self.src is None:
            n = getattr(self, "_n_src", 0)
            self.lbl_src.setText(
                "Added pictures or changed the area? Choose your trained "
                "model here and it goes on from there." if n else
                "No trained model here yet. After the first training you can "
                "go on from it.")
            return
        t = [f"Goes on from {zoo.BY_ID[self.src['model_id']]['name']}.",
             start_from.parts_note(self.src, self.p.classes)]
        rs, now = self.src.get("region_size"), self.p.data.get("region_size")
        if rs and now and list(rs) != list(now):
            t.append(f"It was trained with an area of {rs[0]}x{rs[1]} px; "
                     f"now {now[0]}x{now[1]} px - the image size is set so "
                     "the parts look as big as before.")
        self.lbl_src.setText("  ".join(x for x in t if x))

    def _set_src(self, src):
        self.src = src
        self._fill_src()

    def _src_picked(self, i):
        d = self.cmb_src.itemData(i)
        if d == "file":
            d = self._src_file()
            if d is None:
                self._fill_src()
                return
        self.src = d
        self._fill_src()
        if self.src is None:
            self.auto()
            return
        m = zoo.BY_ID[self.src["model_id"]]       # same kind of model
        self.model = m
        j = self.cmb_task.findData(m["task"])
        if j != self.cmb_task.currentIndex():
            self.cmb_task.setCurrentIndex(j)      # fills the list
        else:
            self._fill_tree()
        self.auto()

    def _src_file(self):
        fn, _ = QFileDialog.getOpenFileName(
            self, "Trained model to start from", "",
            "Trained models (*.pt *.pth)")
        if not fn:
            return None
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            return start_from.identify(fn, self.model)
        except ValueError as e:
            err = str(e)
        finally:
            QApplication.restoreOverrideCursor()
        self._say(self, "warn", "This file cannot be used", err)
        return None

    # ------------------------------------------------------------ Kaggle
    def _build_kaggle(self):
        self.kg_box = QWidget()
        g = QGridLayout(self.kg_box)
        g.setContentsMargins(18, 4, 0, 4)
        ks = kc.settings()
        self.ed_kuser = QLineEdit(ks.get("username", ""))
        self.ed_kuser.setPlaceholderText("Kaggle user name")
        self.ed_ktoken = QLineEdit()
        self.ed_ktoken.setEchoMode(QLineEdit.EchoMode.Password)
        self.ed_ktoken.setPlaceholderText("paste the API token (KGAT_...)")
        self.btn_ktoken = self._btn("Save token", self._save_token,
                                    "#44444e")
        self.lbl_ktok = self._hint("")
        self.cmb_kmach = QComboBox()
        for key, lab, _acc, _gpu in kc.MACHINES:
            self.cmb_kmach.addItem(lab, key)
        i = self.cmb_kmach.findData(ks.get("machine", "t4"))
        self.cmb_kmach.setCurrentIndex(max(0, i))
        self.cmb_kmach.currentIndexChanged.connect(
            lambda _i: (self._fill_devices(), self.auto()))
        self.chk_relay = QCheckBox("Stop buttons work during the run "
                                   "(relay)")
        self.chk_relay.setChecked(bool(ks.get("relay", True)))
        self.chk_relay.setToolTip(
            "Stop and save / Stop now reach the Kaggle notebook through "
            "ntfy.sh, a free public message service (a random channel per "
            "run; only the words 'stop' or 'kill' are sent - never "
            "pictures).\nOff: no other service is used; live progress "
            "still works, but the run can only be cancelled on the Kaggle "
            "page, and then the epochs so far are lost.")
        g.addWidget(QLabel("User"), 0, 0)
        g.addWidget(self.ed_kuser, 0, 1, 1, 2)
        g.addWidget(QLabel("Token"), 1, 0)
        g.addWidget(self.ed_ktoken, 1, 1)
        g.addWidget(self.btn_ktoken, 1, 2)
        g.addWidget(self.lbl_ktok, 2, 0, 1, 3)
        g.addWidget(QLabel("Machine"), 3, 0)
        g.addWidget(self.cmb_kmach, 3, 1, 1, 2)
        g.addWidget(self.chk_relay, 4, 0, 1, 3)
        row = QHBoxLayout()
        row.addWidget(self._btn("Check connection", self._kg_check,
                                "#44444e"))
        row.addWidget(self._btn("No account? Guide", self._kg_guide,
                                "#44444e"))
        g.addLayout(row, 5, 0, 1, 3)
        self.btn_kresume = self._btn(
            "Follow / download the last Kaggle run", self._kg_resume,
            "#44444e", "When the window was closed during a Kaggle "
            "training: follow it again, or download its result")
        g.addWidget(self.btn_kresume, 6, 0, 1, 3)
        g.addWidget(self._hint(
            "Kaggle gives about 30 GPU hours per week; one run may last up "
            "to 12 h. The pictures are uploaded once as a PRIVATE data set "
            "(again only when they change)."), 7, 0, 1, 3)
        self._kg_show_token()
        self.kg_box.setVisible(False)
        return self.kg_box

    def kaggle(self):
        return self.rb_kaggle.isChecked()

    def _kg_show_token(self):
        ok, why = kc.installed()
        if not ok:
            self.lbl_ktok.setText(why)
            self.lbl_ktok.setStyleSheet("color: #f59e0b; font-size: 9pt;")
        elif kc.has_token():
            self.lbl_ktok.setText("A token is saved on this PC (only you "
                                  "can read it).  Paste a new one to "
                                  "replace it.")
            self.lbl_ktok.setStyleSheet("color: #10b981; font-size: 9pt;")
        else:
            self.lbl_ktok.setText("No token yet: kaggle.com -> Settings -> "
                                  "API -> 'Generate New Token', paste it "
                                  "here and press Save token.")
            self.lbl_ktok.setStyleSheet("color: #f59e0b; font-size: 9pt;")
        self.btn_kresume.setVisible(bool(kc.load_state(self.p).get(
            "kernel")))

    def _save_token(self):
        try:
            kc.save_token(self.ed_ktoken.text())
        except (ValueError, OSError) as e:
            self._say(self, "warn", "Token not saved", str(e))
            return
        self.ed_ktoken.clear()
        if self.ed_kuser.text().strip():
            kc.save_settings(username=self.ed_kuser.text().strip())
        self._kg_show_token()
        self._kg_check()

    def _kg_check(self):
        """Connection test in a small separate process (no freezing)."""
        self.lbl_ktok.setText("Checking the connection to Kaggle…")
        self.lbl_ktok.setStyleSheet("color: #9aa3d0; font-size: 9pt;")
        pr = QProcess(self)
        pr.setProcessEnvironment(self._env())
        pr.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)

        def done(_c, _s):
            out = bytes(pr.readAllStandardOutput()).decode("utf-8",
                                                           "replace")
            res = None
            for ln in out.splitlines()[::-1]:
                if ln.startswith("{"):
                    try:
                        res = json.loads(ln)
                        break
                    except ValueError:
                        pass
            res = res or {"ok": False, "text": out[-300:] or "no answer"}
            if res.get("user") and not self.ed_kuser.text().strip():
                self.ed_kuser.setText(res["user"])
            self.lbl_ktok.setText(res["text"])
            self.lbl_ktok.setStyleSheet("color: %s; font-size: 9pt;" % (
                "#10b981" if res.get("ok") else "#f43f5e"))
        pr.finished.connect(done)
        pr.start(sys.executable, ["-c", "import json; from part_train import "
                                  "kaggle_cloud as k; print(json.dumps("
                                  "k.check()))"])
        self._kg_proc = pr

    def _kg_guide(self):
        d = QDialog(self)
        d.setWindowTitle("Kaggle account - 3 steps")
        d.setStyleSheet(self.style)
        v = QVBoxLayout(d)
        for txt, url, lab in (
                ("1. Make a free Kaggle account (signing in with Google is "
                 "fine).", kc.URL_SIGNUP, "Open the sign-up page"),
                ("2. Verify your phone number - without it Kaggle notebooks "
                 "get no GPU and no internet.", kc.URL_PHONE,
                 "Open Settings (Phone verification)"),
                ("3. Settings -> API -> 'Generate New Token'. Copy the token, "
                 "paste it into the Token box here and press Save token. "
                 "Your user name is shown at the top of your Kaggle "
                 "profile.", kc.URL_API, "Open the API page")):
            v.addWidget(self._hint(txt))
            v.addWidget(self._btn(lab, lambda u=url: QDesktopServices.openUrl(
                QUrl(u)), "#4f7cff"))
        v.addWidget(self._hint("Keep the token secret like a password. If it "
                               "was shown to someone, make a new one (the "
                               "old one stops working)."))
        v.addWidget(self._btn("Close", d.accept, "#44444e"))
        d.resize(560, 420)
        d.exec()

    def _where_changed(self):
        on = self.kaggle()
        self.kg_box.setVisible(on)
        if on:
            self._kg_show_token()
        self._fill_devices()
        self.auto()

    def _fill_devices(self):
        self.cmb_dev.clear()
        if self.kaggle():
            gpu = kc.MACHINE[self.cmb_kmach.currentData() or "t4"][3]
            self.cmb_dev.addItem("Kaggle GPU" if gpu else "Kaggle CPU",
                                 "0" if gpu else "cpu")
            return
        if self.hw is None:
            return
        for gpu in self.hw["gpus"]:
            self.cmb_dev.addItem(f"GPU {gpu['index']}: {gpu['name']}",
                                 str(gpu["index"]))
        if self.hw["mps"]:
            self.cmb_dev.addItem("Apple GPU (MPS)", "mps")
        self.cmb_dev.addItem("CPU", "cpu")

    def _kg_resume(self):
        st = kc.load_state(self.p)
        if not st.get("kernel") or self.state == "running":
            return
        m = zoo.BY_ID.get(st.get("model_id"))
        if m is None:
            return
        self.model = m
        self.run_dir = st.get("run_dir") or os.path.abspath(self.p.path(
            "runs", datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            + "_" + m["id"] + "_kaggle"))
        os.makedirs(self.run_dir, exist_ok=True)
        self._launch({"area_dir": os.path.abspath(os.path.dirname(
            self.p.root)), "model_id": m["id"],
            "settings": st.get("settings") or {}, "run_dir": self.run_dir,
            "kaggle": {"user": self.ed_kuser.text().strip(),
                       "resume": True}}, cloud=True)

    def _env(self):
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        # never let a library pip-install things by itself (it would pull
        # in a second OpenCV) - install_training.py does that properly
        env.insert("YOLO_AUTOINSTALL", "false")
        env.insert("PYTHONPATH", _pkg_root() + os.pathsep
                   + env.value("PYTHONPATH", ""))
        return env

    def detect(self):
        self.hw = hardware.detect(self.p.root)
        self.lbl_hw.setText("\n".join(hardware.describe(self.hw)))
        self._fill_devices()
        self._fill_tree()

    def _n_train(self):
        n = len(self.p.generated())
        val = float(self.p.data["split"].get("val", 0.15))
        n = int(n * (1 - val))
        if self.p.data["gen"].get("keep_real", True):
            n += len([s for s in self.p.source_shots() if s["objects"]])
        return max(1, n)

    def auto(self):
        if self.model is None or self.hw is None:
            return
        hw = (kc.kaggle_hw(self.cmb_kmach.currentData() or "t4")
              if self.kaggle() else self.hw)
        st = hardware.auto_settings(hw, self.model, self._n_train(),
                                    self.p.data.get("region_size"))
        why = st.pop("why")
        if self.src is not None:          # it knows a lot already
            ep = max(20, st["epochs"] // 2)
            st["minutes_guess"] *= ep / max(1, st["epochs"])
            st["epochs"], st["patience"] = ep, max(10, ep // 4)
            why["epochs"] = ("going on from a trained model needs fewer "
                             "epochs")
            size = start_from.image_size(
                self.src, self.p, int(self.model.get("stride", 32)))
            if size and not self.model.get("fixed_imgsz"):
                st["imgsz"] = size
                why["imgsz"] = ("shows the parts as big as the start model "
                                "knows them")
        i = self.cmb_dev.findData(st["device"])
        self.cmb_dev.setCurrentIndex(max(0, i))
        self.sp_epochs.setValue(st["epochs"])
        self.sp_batch.setValue(st["batch"])
        self.sp_imgsz.setValue(st["imgsz"])
        self.sp_imgsz.setEnabled(not self.model.get("fixed_imgsz"))
        self.sp_pat.setValue(st["patience"])
        self.sp_workers.setValue(st["workers"])
        self.sp_lr.setValue(0.0)
        self.chk_amp.setChecked(st["amp"])
        self.chk_amp.setEnabled(bool(hw["gpus"]))
        self._cache = st.get("cache", False)
        for k, wdg in self.rows_why.items():
            if k in why:
                wdg.setToolTip(why[k])
        self.lbl_guess.setText(
            f"Rough time on {'Kaggle' if self.kaggle() else 'this PC'}: "
            f"about {st['minutes_guess']:.0f} min "
            f"for {st['epochs']} epochs (training usually stops earlier). "
            "Hover a value to see why it was chosen.")

    def settings(self):
        return {"device": self.cmb_dev.currentData() or "cpu",
                "epochs": self.sp_epochs.value(),
                "batch": self.sp_batch.value(),
                "imgsz": self.sp_imgsz.value(),
                "patience": self.sp_pat.value(),
                "workers": self.sp_workers.value(),
                "lr0": self.sp_lr.value() or None,
                "amp": self.chk_amp.isChecked(),
                "cache": getattr(self, "_cache", False)}

    # ============================================================ live
    def _build_live(self):
        w = QWidget()
        v = QVBoxLayout(w)
        top = QHBoxLayout()
        self.btn_start = self._btn("▶  Start training", self.start,
                                   "#10b981")
        self.btn_stop = self._btn("■  Stop and save", self.stop, "#f59e0b",
                                  "Finishes the current batch, checks the "
                                  "model and saves it")
        self.btn_kill = self._btn("✖  Stop now", self.kill, "#f43f5e",
                                  "Ends at once; the last finished epoch "
                                  "is kept")
        top.addWidget(self.btn_start)
        top.addWidget(self.btn_stop)
        top.addWidget(self.btn_kill)
        v.addLayout(top)
        self.lbl_live = QLabel("Not started")
        self.lbl_live.setStyleSheet("font-size: 12pt; font-weight: 700;")
        self.lbl_live.setWordWrap(True)
        v.addWidget(self.lbl_live)
        self.pb_epoch = QProgressBar()
        self.pb_epoch.setFormat("epoch %v / %m")
        self.pb_batch = QProgressBar()
        self.pb_batch.setFormat("this epoch %p %")
        self.pb_batch.setMaximumHeight(14)
        v.addWidget(self.pb_epoch)
        v.addWidget(self.pb_batch)
        charts = QHBoxLayout()
        self.ch_loss = ChartWidget("Loss (lower = better)")
        self.ch_map = ChartWidget("Score on validation pictures",
                                  percent=True)
        charts.addWidget(self.ch_loss)
        charts.addWidget(self.ch_map)
        v.addLayout(charts, stretch=1)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(110)
        v.addWidget(self.log)
        row = QHBoxLayout()
        row.addWidget(self._btn("Full log", self._show_full_log, "#44444e"))
        self.btn_kopen = self._btn(
            "Open on Kaggle", lambda: self.cloud_url and
            QDesktopServices.openUrl(QUrl(self.cloud_url)), "#4f7cff",
            "The notebook page on kaggle.com: its status, log and output")
        self.btn_kopen.setVisible(False)
        row.addWidget(self.btn_kopen)
        row.addStretch()
        v.addLayout(row)
        self._buttons()
        return w

    def _buttons(self):
        run = self.state == "running"
        self.btn_start.setEnabled(not run)
        self.btn_stop.setEnabled(run)
        self.btn_kill.setEnabled(run)
        for wdg in (self.tree, self.cmb_task, self.cmb_dev, self.sp_epochs,
                    self.sp_batch, self.sp_imgsz, self.sp_pat,
                    self.sp_workers, self.sp_lr, self.chk_amp,
                    self.cmb_src):
            wdg.setEnabled(not run)
        if self.model is not None and self.model.get("fixed_imgsz"):
            self.sp_imgsz.setEnabled(False)

    def running(self):
        return self.state == "running"

    def _log(self, text, level="info"):
        col = {"error": "#f43f5e", "warn": "#f59e0b"}.get(level, "#cfd3f5")
        self.log.append(f'<span style="color:{col}">{text}</span>')

    def start(self):
        if self.src is not None:       # an old result may be shown now
            self.model = zoo.BY_ID[self.src["model_id"]]
        if self.model is None:
            self._say(self, "warn", "Choose a model first")
            return
        ok, st = zoo.status(self.model)
        if self.kaggle():
            ok = True            # the library is installed ON Kaggle
        if not ok:
            self._say(self, "warn", "This model cannot be trained yet",
                      f"{st}\n\nRun  python install_training.py"
                      + (" --rfdetr" if self.model["backend"] == "rfdetr"
                         else "") + "  next to the program (it keeps the "
                      "OpenCV setup of Vision Suite intact).")
            return
        if not self.p.generated():
            self._say(self, "warn", "No training pictures",
                      "Generate pictures in step 5 first.")
            return
        cloud = self.kaggle()
        kg = None
        if cloud:
            ok, why = kc.installed()
            user = self.ed_kuser.text().strip()
            if not ok or not kc.has_token() or not user:
                self._say(self, "warn", "Kaggle is not set up yet",
                          why if not ok else
                          "Type your Kaggle user name and save your API "
                          "token first (No account? Guide).")
                return
            kc.save_settings(username=user,
                             machine=self.cmb_kmach.currentData(),
                             relay=self.chk_relay.isChecked())
            kg = {"user": user, "machine": self.cmb_kmach.currentData(),
                  "relay": self.chk_relay.isChecked()}
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.abspath(self.p.path(
            "runs", f"{stamp}_{self.model['id']}"
            + ("_kaggle" if cloud else "")))
        os.makedirs(self.run_dir, exist_ok=True)
        job = {"area_dir": os.path.abspath(os.path.dirname(self.p.root)),
               "model_id": self.model["id"], "settings": self.settings(),
               "run_dir": self.run_dir}
        if kg:
            job["kaggle"] = kg
        if self.src is not None:
            try:
                job["start"] = start_from.take_copy(self.src, self.run_dir)
            except OSError as e:
                shutil.rmtree(self.run_dir, ignore_errors=True)
                self._say(self, "error", "The model to start from cannot be "
                          "read", str(e))
                self._set_src(None)
                return
        self._launch(job, cloud)

    def _launch(self, job, cloud):
        jp = os.path.join(self.run_dir, "job.json")
        with open(jp, "w") as f:
            json.dump(job, f, indent=2)
        self.history, self.events, self.test, self.final = [], [], None, None
        self.base, self._job = None, job
        self._run_area = {
            "region_size": self.p.data.get("region_size"),
            "part_scale": self.p.data.get("part_scale", 1.0),
            "classes": list(self.p.classes)}
        self.raw_tail, self._buf = [], ""
        self.cloud, self.cloud_url, self._stage = cloud, None, ""
        self.btn_kopen.setVisible(False)
        self.log.clear()
        self._clear_results()
        self.proc = QProcess(self)
        self.proc.setProcessEnvironment(self._env())
        self.proc.setWorkingDirectory(os.getcwd())
        self.proc.setProcessChannelMode(
            QProcess.ProcessChannelMode.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._finished)
        self.proc.start(sys.executable, [
            "-m", "part_train.kaggle_worker" if cloud else
            "part_train.train_worker", jp])
        self.state = "running"
        self._t0 = time.time()
        self.lbl_live.setText(
            f"Starting {self.model['name']} on Kaggle… (data upload first)"
            if cloud else f"Starting {self.model['name']}… (the first start "
            "downloads the model weights)")
        self.pb_epoch.setRange(0, int(job["settings"].get(
            "epochs", self.sp_epochs.value())))
        self.pb_epoch.setValue(0)
        self.pb_batch.setValue(0)
        self._buttons()

    def stop(self):
        if self.run_dir and self.state == "running":
            open(os.path.join(self.run_dir, "STOP"), "w").close()
            self.lbl_live.setText("Stopping: finishing the batch, checking "
                                  "and saving…")

    def kill(self):
        if self.proc is not None and self.state == "running" and self.cloud:
            relay = bool(self.events and any(
                e.get("ev") == "cloud" and e.get("relay")
                for e in self.events))
            if not self._ask(self, "Stop now on Kaggle?",
                             "The Kaggle run ends at once; the last FINISHED "
                             "epoch is kept and downloaded." if relay else
                             "This run has no relay: it can only be cancelled "
                             "on the Kaggle page (the epochs so far are "
                             "lost). Open the page?", yes="Stop now" if relay
                             else "Open Kaggle", no="Go on"):
                return
            if relay:
                open(os.path.join(self.run_dir, "KILL"), "w").close()
                self.lbl_live.setText("Stopping on Kaggle…")
            elif self.cloud_url:
                QDesktopServices.openUrl(QUrl(self.cloud_url))
            return
        if self.proc is not None and self.state == "running":
            if not self._ask(self, "Stop now?", "Training ends at once. The "
                             "last FINISHED epoch is kept (the epoch running "
                             "now is lost).", yes="Stop now", no="Go on"):
                return
            self._killed = True
            self.proc.kill()

    def _read(self):
        data = bytes(self.proc.readAllStandardOutput()).decode(
            "utf-8", "replace")
        self._buf += data.replace("\r", "\n")
        lines = self._buf.split("\n")
        self._buf = lines.pop()
        for line in lines:
            e = parse(line)
            if e is None:
                s = line.strip()
                if s:
                    self.raw_tail.append(s)
                    self.raw_tail = self.raw_tail[-400:]
                    low = s.lower()
                    if ("error" in low or "traceback" in low) and \
                            MARK not in s:
                        self._log(s[:300], "warn")
                continue
            self._event(e)

    def _event(self, e):
        ev = e["ev"]
        self.events.append(e)
        if ev == "start":
            c = e.get("counts", {})
            self._log(f"Data: {c.get('train', 0)} training, "
                      f"{c.get('val', 0)} validation, {c.get('test', 0)} "
                      "real test pictures")
        elif ev == "log":
            self._log(e["text"], e.get("level", "info"))
        elif ev == "batch":
            if e.get("n"):
                self.pb_batch.setRange(0, int(e["n"]))
                self.pb_batch.setValue(int(e["i"]))
            self.pb_epoch.setRange(0, int(e.get("epochs") or
                                          self.pb_epoch.maximum()))
            self._cur_epoch = int(e["epoch"])
        elif ev == "epoch":
            self.history.append(e)
            self.pb_epoch.setRange(0, int(e["epochs"]))
            self.pb_epoch.setValue(int(e["epoch"]))
            self.pb_batch.setValue(self.pb_batch.maximum())
            self._charts()
        elif ev == "final":
            self.final = e.get("metrics")
        elif ev == "test":
            self.test = e.get("metrics")
            self._n_test = e.get("n", 0)
            self._log(f"Real test shots ({e.get('n', 0)}): found "
                      f"{analysis._pct(self.test.get('mAP50'))}")
        elif ev == "base":
            self.base = {k: e.get(k) for k in ("part", "n", "metrics")}
            self._log("The start model before this training, on "
                      + (f"the {e.get('n')} real test shots"
                         if e.get("part") == "test" else
                         "the validation pictures") + ": found "
                      f"{analysis._pct(e['metrics'].get('mAP50'))}")
        elif ev == "stage":
            self._stage = e.get("text", "")
            self._log(self._stage)
            if not self.history:
                self.lbl_live.setText(self._stage)
        elif ev == "cloud":
            self.cloud_url = e.get("url")
            self.btn_kopen.setVisible(bool(self.cloud_url))
            self._log(f'Kaggle notebook: <a href="{self.cloud_url}" '
                      f'style="color:#4f7cff">{self.cloud_url}</a>')
        elif ev == "done":
            self._done = e
        elif ev == "failed":
            self._log(e.get("text", "failed"), "error")
            self._failed = e

    def _charts(self):
        h = self.history
        loss = {}
        names = []
        for e in h:
            for k in (e.get("loss") or {}):
                if k not in names:
                    names.append(k)
        for k in names:
            loss[k] = [(e.get("loss") or {}).get(k) for e in h]
        vtot = [analysis._total(e.get("val_loss")) for e in h]
        if any(v is not None for v in vtot):
            loss["validation (total)"] = vtot
        self.ch_loss.set_series(loss)
        task = self.model["task"] if self.model else "detect"
        mets = {}
        for k, lab in (("mAP50", "found (mAP50)"),
                       ("mAP50-95", "fit (mAP50-95)"),
                       ("mask_mAP50-95", "outline fit"),
                       ("recall", "recall"), ("precision", "precision")):
            mets[lab] = analysis._series(h, k)
        best = "outline fit" if task == "segment" else "fit (mAP50-95)"
        self.ch_map.set_series(mets, best_key=best)

    def _update_time(self):
        if self.state != "running" or not self._t0:
            return
        el = time.time() - self._t0
        h = self.history
        txt = f"{self.model['name']}  -  running {el / 60:.1f} min"
        if self.cloud and not h and self._stage:
            txt = f"{self._stage}  ({el / 60:.1f} min)"
        if h:
            ep, tot = h[-1]["epoch"], h[-1]["epochs"]
            per = sum(e.get("sec") or 0 for e in h[-5:]) / len(h[-5:])
            left = per * (tot - ep)
            key = analysis.main_metric(self.model["task"])
            vals = [v for v in analysis._series(h, key) if v is not None]
            txt += (f"  ·  epoch {ep}/{tot}  ·  about {left / 60:.0f} min "
                    "left (or earlier)" + (f"  ·  best so far "
                                           f"{analysis._pct(max(vals))}"
                                           if vals else ""))
        self.lbl_live.setText(txt)

    def _finished(self, code, _status):
        killed = getattr(self, "_killed", False)
        self._killed = False
        done = getattr(self, "_done", None)
        failed = getattr(self, "_failed", None)
        self._done = self._failed = None
        if self._buf.strip():
            self._read()
        if done:
            self.state = "done"
            st = "stopped and saved" if done.get("stopped") else "finished"
            self.lbl_live.setText(f"Training {st} after "
                                  f"{len(self.history)} epoch(s).")
        elif killed:
            self.state = "done"
            self.lbl_live.setText(f"Stopped at once after "
                                  f"{len(self.history)} finished epoch(s); "
                                  "the last finished epoch is kept.")
            done = self._weights_after_kill()
        else:
            self.state = "failed"
            msg = (failed or {}).get("text") or (
                "The training process ended with an error - see the full "
                "log.")
            self.lbl_live.setText("Training failed: " + msg[:240])
            self._say(self, "error", "Training failed", msg)
        self._save_run(done, killed)
        self._buttons()
        if self.state == "done":
            self._show_results()

    def _weights_after_kill(self):
        for name in ("weights/best.pt", "weights/last.pt",
                     "checkpoint_best_total.pth", "checkpoint.pth"):
            p = os.path.join(self.run_dir, name)
            if os.path.isfile(p):
                return {"best": p, "last": p, "run_dir": self.run_dir,
                        "stopped": True}
        return None

    def _save_run(self, done, killed):
        if not self.run_dir:
            return
        info = {"model_id": self.model["id"], "settings": self.settings(),
                **getattr(self, "_run_area", {}), "base": self.base,
                "start": ((getattr(self, "_job", None) or {}).get("start")
                          or {}).get("label"),
                "history": self.history, "test": self.test,
                "n_test": getattr(self, "_n_test", 0), "final": self.final,
                "done": done, "killed": killed, "state": self.state,
                "kaggle": self.cloud_url if self.cloud else None,
                "when": datetime.datetime.now().isoformat(timespec="seconds")}
        with open(os.path.join(self.run_dir, "run.json"), "w") as f:
            json.dump(info, f, indent=1, default=float)
        with open(os.path.join(self.run_dir, "output.log"), "w") as f:
            f.write("\n".join(self.raw_tail))
        self._fill_runs()
        self._fill_src()

    def _show_full_log(self):
        from PyQt6.QtWidgets import QDialog
        d = QDialog(self)
        d.setWindowTitle("Training log")
        d.setStyleSheet(self.style)
        v = QVBoxLayout(d)
        t = QTextEdit()
        t.setReadOnly(True)
        t.setPlainText("\n".join(self.raw_tail[-400:]))
        v.addWidget(t)
        d.resize(1000, 600)
        d.exec()

    # ============================================================ results
    def _build_results(self):
        w = QWidget()
        h = QHBoxLayout(w)
        left = QVBoxLayout()
        row = QHBoxLayout()
        lab = QLabel("Results")
        lab.setStyleSheet("font-size: 12pt; font-weight: 700;")
        row.addWidget(lab)
        self.cmb_runs = QComboBox()
        self.cmb_runs.setToolTip("Earlier trainings of this area")
        self.cmb_runs.activated.connect(self._load_run)
        row.addWidget(self.cmb_runs, stretch=1)
        left.addLayout(row)
        self.fb_box = QVBoxLayout()
        fbw = QWidget()
        fbw.setLayout(self.fb_box)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(fbw)
        left.addWidget(sc, stretch=1)
        h.addLayout(left, 3)
        right = QVBoxLayout()
        self.tbl = QTableWidget(0, 3)
        self.tbl.setHorizontalHeaderLabels(["", "Generated (val)",
                                            "REAL test shots"])
        self.tbl.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch)
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setStyleSheet("QTableWidget { background: #080a17; color: "
                               "#eef0ff; gridline-color: #272c58; } "
                               "QHeaderView::section { background: #121530;"
                               " color: #9aa3d0; border: none; }")
        right.addWidget(self.tbl, stretch=1)
        br = QHBoxLayout()
        self.btn_pics = self._btn("Result pictures", self._pictures,
                                  "#44444e", "Curves, confusion matrix, "
                                  "PR curve, predictions on validation and "
                                  "on the real test shots")
        self.btn_use = self._btn("✔  Use this model", self._use, "#10b981",
                                 "This area will find its parts with this "
                                 "trained model")
        br.addWidget(self.btn_pics)
        br.addWidget(self.btn_use)
        right.addLayout(br)
        self.lbl_used = self._hint("")
        right.addWidget(self.lbl_used)
        h.addLayout(right, 2)
        self._clear_results()
        return w

    def _clear_results(self):
        while self.fb_box.count():
            it = self.fb_box.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self.fb_box.addWidget(self._hint("Results appear here when a "
                                         "training ends."))
        self.fb_box.addStretch()
        self.tbl.setRowCount(0)
        self.btn_use.setEnabled(False)
        self.btn_pics.setEnabled(False)

    def _show_results(self):
        while self.fb_box.count():
            it = self.fb_box.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        task = self.model["task"] if self.model else "detect"
        fb = analysis.feedback(self.history, self.test, self.final,
                               stopped=bool(self.events and any(
                                   e.get("stopped") for e in self.events
                                   if e["ev"] == "done")),
                               planned=self.sp_epochs.value(), task=task,
                               n_test=getattr(self, "_n_test", 0))
        final = self.final or (self.history[-1].get("metrics")
                               if self.history else None)
        b = self.base or {}
        real = b.get("part") == "test"
        vd = start_from.verdict(b.get("metrics"),
                                self.test if real else final, b.get("n"),
                                real)
        if vd:
            fb.insert(0, vd)
        for level, title, text in fb:
            lab = QLabel(f'<b style="color:{LEVEL_COL[level]}">'
                         f'{LEVEL_ICON[level]}  {title}</b><br>'
                         f'<span style="color:#cfd3f5">{text}</span>')
            lab.setWordWrap(True)
            lab.setTextFormat(Qt.TextFormat.RichText)
            lab.setStyleSheet("padding: 4px;")
            self.fb_box.addWidget(lab)
        self.fb_box.addStretch()
        rows = analysis.summary_rows(final, self.test, task)
        self.tbl.setRowCount(len(rows))
        for r, (lab, a, b) in enumerate(rows):
            for c, v in enumerate((lab, analysis._pct(a), analysis._pct(b))):
                self.tbl.setItem(r, c, QTableWidgetItem(v))
        self.btn_pics.setEnabled(bool(self._result_images()))
        self.btn_use.setEnabled(self._best_weights() is not None)

    def _result_images(self):
        if not self.run_dir:
            return []
        out = []
        for pat in ("*.png", "*.jpg", "test/*.png", "test/*.jpg"):
            out += sorted(glob.glob(os.path.join(self.run_dir, pat)))
        return out

    def _pictures(self):
        import cv2
        files = self._result_images()
        if not files:
            return
        ImageViewer(self, files, lambda f: (cv2.imread(f), None,
                                            os.path.relpath(f, self.run_dir)),
                    0, title="Result pictures", style=self.style).exec()

    def _best_weights(self):
        if not self.run_dir:
            return None
        done = None
        try:
            with open(os.path.join(self.run_dir, "run.json")) as f:
                done = json.load(f).get("done")
        except (OSError, ValueError):
            pass
        for p in ([(done or {}).get("best"), (done or {}).get("last")]
                  + [os.path.join(self.run_dir, n) for n in (
                      "weights/best.pt", "weights/last.pt",
                      "checkpoint_best_total.pth")]):
            if p and os.path.isfile(p):
                return p
        return None

    def _run_info(self):
        """run.json of the training shown now (it may be an old one, made
        with another area size, image size or other part names)."""
        try:
            with open(os.path.join(self.run_dir, "run.json")) as f:
                return json.load(f)
        except (OSError, ValueError, TypeError):
            return {}

    def _use(self):
        best = self._best_weights()
        if best is None or self.model is None:
            return
        from .infer import forget, model_dir
        forget(os.path.dirname(self.p.root))
        d = model_dir(os.path.dirname(self.p.root))
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d)
        ext = os.path.splitext(best)[1]
        shutil.copy2(best, os.path.join(d, "best" + ext))
        final = self.final or (self.history[-1].get("metrics")
                               if self.history else None)
        info = {"model_id": self.model["id"], "family": self.model["family"],
                "task": self.model["task"], "backend": self.model["backend"],
                "name": self.model["name"], "classes":
                (list(self.p.classes) if len(self.p.classes) == len(
                    self._run_info().get("classes") or self.p.classes)
                 else self._run_info()["classes"]),
                "imgsz": (self._run_info().get("settings")
                          or self.settings())["imgsz"] if not self.model.get(
                    "fixed_imgsz") else self.model["fixed_imgsz"],
                "weights": "best" + ext, "val": final, "test": self.test,
                "run_dir": self.run_dir, "region_size":
                self._run_info().get("region_size")
                or self.p.data.get("region_size"),
                "part_scale": self._run_info().get("part_scale", 1.0),
                "zoom": float(self.p.data.get("part_scale", 1.0))
                / float(self._run_info().get("part_scale") or 1.0),
                "trained": datetime.datetime.now().isoformat(
                    timespec="seconds")}
        with open(os.path.join(d, "model.json"), "w") as f:
            json.dump(info, f, indent=2, default=float)
        self.lbl_used.setText(f"In use: {self.model['name']} from "
                              f"{os.path.basename(self.run_dir)}")
        self._fill_src()
        self._say(self, "info", "Model in use",
                  "This area now uses the trained model - Test Detect in "
                  "the scene works now.\n\nOptional next step 8 'Deploy': "
                  "faster versions for this PC (ONNX / OpenVINO / TensorRT, "
                  "FP16 / INT8) and the best score cutoff.")

    def _fill_runs(self):
        self.cmb_runs.clear()
        runs = sorted(glob.glob(self.p.path("runs", "*", "run.json")),
                      reverse=True)
        for r in runs:
            try:
                with open(r) as f:
                    d = json.load(f)
            except (OSError, ValueError):
                continue
            m = zoo.BY_ID.get(d.get("model_id"), {"name": d.get("model_id")})
            key = analysis.main_metric(m.get("task", "detect"))
            vals = [v for v in analysis._series(d.get("history") or [], key)
                    if v is not None]
            t = d.get("test") or {}
            self.cmb_runs.addItem(
                f"{os.path.basename(os.path.dirname(r))}  ·  {m['name']}  ·  "
                f"{len(d.get('history') or [])} ep  ·  val "
                f"{analysis._pct(max(vals) if vals else None)}  ·  real "
                f"{analysis._pct(t.get(key, t.get('mAP50-95')))}",
                os.path.dirname(r))
        used = None
        try:
            from .infer import model_info
            used = model_info(os.path.dirname(self.p.root))
        except Exception:                           # noqa: BLE001
            pass
        if used:
            self.lbl_used.setText(f"In use: {used.get('name')} "
                                  f"(trained {used.get('trained', '')[:16]})")

    def _load_run(self, i):
        rd = self.cmb_runs.itemData(i)
        if not rd or self.state == "running":
            return
        try:
            with open(os.path.join(rd, "run.json")) as f:
                d = json.load(f)
        except (OSError, ValueError):
            return
        self.run_dir = rd
        self.model = zoo.BY_ID.get(d.get("model_id"), self.model)
        self.history = d.get("history") or []
        self.test, self.final = d.get("test"), d.get("final")
        self.base = d.get("base")
        self._n_test = d.get("n_test", 0)
        self.events = [{"ev": "done", **(d.get("done") or {})}]
        self._charts()
        self._show_results()

    # ============================================================ enter
    def enter(self):
        self._fill_src()
        if self.hw is None:
            self.detect()
        else:
            self._fill_tree()
        self._fill_runs()