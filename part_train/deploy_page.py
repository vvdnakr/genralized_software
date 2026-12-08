"""
deploy_page.py  -  wizard step 8: make the trained model fast for the line.

Builds the chosen versions (ONNX / OpenVINO / TensorRT, FP32 / FP16 /
INT8) in a separate process (deploy_worker.py), checks every one against
the original on the same pictures (generated check pictures + real TEST
shots), shows size, time per picture and accuracy loss, suggests the
score cutoff, and makes the scene use the version picked.
"""
import json
import os
import sys
import time

from PyQt6.QtCore import Qt, QProcess, QProcessEnvironment, QTimer
from PyQt6.QtGui import QColor, QBrush
from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QGridLayout, QLabel, QComboBox,
    QDoubleSpinBox, QSpinBox, QCheckBox, QGroupBox, QProgressBar, QTextEdit,
    QTableWidget, QTableWidgetItem, QHeaderView, QScrollArea, QSplitter)

from . import deploy
from .train_worker import parse

STATE_COL = {"ok": "#10b981", "loss": "#f59e0b", "failed": "#f43f5e",
             "skipped": "#6a72a3", "stopped": "#f59e0b"}
COLS = ["Version", "Runs on", "Size MB", "ms / picture", "Faster",
        "Found", "Box fit", "Found (real)", "Change found / fit", "Result"]


def _pkg_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _pct(v):
    return "-" if v is None else f"{100 * v:.1f} %"


class DeployPage(QWidget):
    def __init__(self, wizard, btn, hint, title, say, ask, style):
        super().__init__()
        self.wz = wizard
        self.p = wizard.p
        self.area_dir = os.path.abspath(os.path.dirname(self.p.root))
        self._btn, self._hint, self._say, self._ask = btn, hint, say, ask
        self.env = None
        self.info = None
        self.proc = None
        self.state = "idle"
        self.results = {}
        self.best = None
        self._buf = ""
        self.raw_tail = []
        self.checks = {}

        root = QHBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        split = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(split)

        # ---------------------------------------------------- left side
        lw = QWidget()
        left = QVBoxLayout(lw)
        left.setContentsMargins(4, 0, 8, 0)
        left.addWidget(title("Make it fast for production"))
        self.lbl_model = QLabel("")
        self.lbl_model.setWordWrap(True)
        self.lbl_model.setStyleSheet("font-weight: 600;")
        left.addWidget(self.lbl_model)
        gb = QGroupBox("This PC")
        g = QVBoxLayout(gb)
        self.lbl_env = hint("checking…")
        g.addWidget(self.lbl_env)
        left.addWidget(gb)

        gb = QGroupBox("Versions to build and check")
        self.var_box = QVBoxLayout(gb)
        left.addWidget(gb)

        gb = QGroupBox("Accuracy check")
        gg = QGridLayout(gb)
        self.sp_d50 = QDoubleSpinBox()
        self.sp_d50.setRange(0.0, 20.0)
        self.sp_d50.setSingleStep(0.5)
        self.sp_d50.setValue(1.0)
        self.sp_d50.setSuffix(" points")
        self.sp_d50.setToolTip("A version may find parts at most this much "
                               "worse than the original (mAP50, in % "
                               "points). Otherwise it is marked 'loses "
                               "accuracy' and not suggested.")
        self.sp_d95 = QDoubleSpinBox()
        self.sp_d95.setRange(0.0, 30.0)
        self.sp_d95.setSingleStep(0.5)
        self.sp_d95.setValue(2.0)
        self.sp_d95.setSuffix(" points")
        self.sp_d95.setToolTip("How much worse the box FIT may be (mAP50-95, "
                               "% points). Matters for measuring and "
                               "position checks.")
        self.sp_nval = QSpinBox()
        self.sp_nval.setRange(10, 1000)
        self.sp_nval.setValue(80)
        self.sp_nval.setToolTip("Generated validation pictures used for the "
                                "check (all real TEST shots are always "
                                "used). More = surer, slower.")
        gg.addWidget(QLabel("Allowed loss: found"), 0, 0)
        gg.addWidget(self.sp_d50, 0, 1)
        gg.addWidget(QLabel("Allowed loss: box fit"), 1, 0)
        gg.addWidget(self.sp_d95, 1, 1)
        gg.addWidget(QLabel("Generated check pictures"), 2, 0)
        gg.addWidget(self.sp_nval, 2, 1)
        left.addWidget(gb)

        self.btn_go = btn("▶  Build and check", self.start, "#10b981")
        self.btn_stop = btn("■  Stop", self.stop, "#44444e",
                            "Ends after the current picture; what is "
                            "checked is kept")
        self.btn_kill = btn("✖  Stop now", self.kill, "#f43f5e")
        row = QHBoxLayout()
        for b in (self.btn_go, self.btn_stop, self.btn_kill):
            row.addWidget(b)
        left.addLayout(row)
        self.lbl_inst = hint("")
        left.addWidget(self.lbl_inst)
        left.addStretch()
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(lw)
        sc.setMinimumWidth(300)
        split.addWidget(sc)

        # --------------------------------------------------- right side
        rw = QWidget()
        right = QVBoxLayout(rw)
        right.setContentsMargins(8, 0, 4, 0)
        self.lbl_live = QLabel("Choose the versions and press 'Build and "
                               "check'.")
        self.lbl_live.setWordWrap(True)
        self.lbl_live.setStyleSheet("font-size: 12pt; font-weight: 700;")
        right.addWidget(self.lbl_live)
        self.pb = QProgressBar()
        self.pb.setFormat("%v / %m pictures")
        right.addWidget(self.pb)
        self.tbl = QTableWidget(0, len(COLS))
        self.tbl.setHorizontalHeaderLabels(COLS)
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows)
        self.tbl.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        hh = self.tbl.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(len(COLS) - 1, QHeaderView.ResizeMode.Stretch)
        self.tbl.itemSelectionChanged.connect(self._row_picked)
        self.tbl.setMinimumHeight(140)
        right.addWidget(self.tbl, stretch=2)
        self.lbl_fb = QLabel("")
        self.lbl_fb.setWordWrap(True)
        self.lbl_fb.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_fb.setStyleSheet("padding: 6px;")
        right.addWidget(self.lbl_fb)

        gb = QGroupBox("Use in the scene")
        gu = QGridLayout(gb)
        self.cmb_use = QComboBox()
        self.cmb_use.currentIndexChanged.connect(self._use_picked)
        self.sp_conf = QDoubleSpinBox()
        self.sp_conf.setRange(0.01, 0.99)
        self.sp_conf.setSingleStep(0.01)
        self.sp_conf.setDecimals(2)
        self.sp_conf.setValue(0.5)
        self.sp_conf.setToolTip("A find counts as a part only from this "
                                "score on. Lower = misses fewer parts but "
                                "more false finds.")
        self.lbl_conf = hint("")
        self.btn_use = btn("✓  Use this version", self.use, "#10b981")
        self.lbl_used = hint("")
        gu.addWidget(QLabel("Version"), 0, 0)
        gu.addWidget(self.cmb_use, 0, 1)
        gu.addWidget(QLabel("Lowest score that counts"), 1, 0)
        gu.addWidget(self.sp_conf, 1, 1)
        gu.addWidget(self.lbl_conf, 2, 0, 1, 2)
        gu.addWidget(self.btn_use, 3, 0, 1, 2)
        gu.addWidget(self.lbl_used, 4, 0, 1, 2)
        right.addWidget(gb)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(50)
        self.log.setMaximumHeight(90)
        right.addWidget(self.log)
        split.addWidget(rw)
        split.setSizes([420, 900])
        self._buttons()

    # ----------------------------------------------------------- enter
    def enter(self):
        from .infer import model_info
        self.info = model_info(self.area_dir)
        if self.info is None:
            self.lbl_model.setText("No model in use yet. Train in step 7 "
                                   "and press 'Use this model' first.")
            self.lbl_model.setStyleSheet("font-weight: 600; color: "
                                         "#f59e0b;")
        else:
            i = self.info
            self.lbl_model.setText(
                f"Model in use: {i.get('name')}  ·  {i.get('task')}  ·  "
                f"{i.get('imgsz')} px  ·  trained "
                f"{str(i.get('trained', ''))[:16].replace('T', ' ')}")
            self.lbl_model.setStyleSheet("font-weight: 600;")
        if self.env is None:
            self.lbl_env.setText("checking…")
            QTimer.singleShot(30, self._detect_env)
        else:
            self._fill_variants()
        rep = deploy.load_report(self.area_dir)
        if rep and self.state != "running":
            self.results = rep.get("results", {})
            self.best = rep.get("best")
            self._fill_table()
            self._feedback(rep)
        elif self.state != "running":
            self.results, self.best = {}, None
            self._fill_table()
            self.lbl_fb.setText("")
        self._show_used()
        self._buttons()

    def _detect_env(self):
        self.env = deploy.environment()
        self.lbl_env.setText(deploy.describe_env(self.env))
        self._fill_variants()
        self._buttons()

    def _fill_variants(self):
        while self.var_box.count():
            it = self.var_box.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self.checks = {}
        if self.info is None or self.env is None:
            return
        sug = deploy.suggested(self.info, self.env)
        missing = False
        for v in deploy.VARIANTS:
            ok, why = deploy.available(v["id"], self.info, self.env)
            cb = QCheckBox(v["name"] + ("   (reference)" if v["id"] == "pt"
                                        else ""))
            cb.setToolTip(deploy.HELP[v["id"]] + ("" if ok else
                                                  "\n\nNot here: " + why))
            cb.setChecked(v["id"] in sug)
            cb.setEnabled(ok and v["id"] != "pt")
            if v["id"] == "pt":
                cb.setChecked(True)
            self.var_box.addWidget(cb)
            if not ok:
                short = why.split(" - ")[0]
                lab = self._hint("      " + short)
                self.var_box.addWidget(lab)
                missing = missing or "install" in why
            self.checks[v["id"]] = cb
        self.lbl_inst.setText(("Missing libraries:  " + deploy.INSTALL)
                              if missing else "")

    # ------------------------------------------------------------ run
    def running(self):
        return self.state == "running"

    def _buttons(self):
        run = self.state == "running"
        self.btn_go.setEnabled(not run and self.info is not None
                               and self.env is not None)
        self.btn_stop.setEnabled(run)
        self.btn_kill.setEnabled(run)
        self.btn_use.setEnabled(not run and self.cmb_use.count() > 0)
        for cb in self.checks.values():
            if run:
                cb.setEnabled(False)
        if not run and self.info is not None and self.env is not None:
            for vid, cb in self.checks.items():
                cb.setEnabled(vid != "pt" and deploy.available(
                    vid, self.info, self.env)[0])

    def _jobdir(self):
        from .infer import model_dir
        d = os.path.join(model_dir(self.area_dir), "deploy")
        os.makedirs(d, exist_ok=True)
        return d

    def start(self):
        if self.info is None:
            return
        vids = [k for k, cb in self.checks.items() if cb.isChecked()]
        if vids == ["pt"] and not self._ask(
                self, "Only the original?", "No faster version is ticked. "
                "Check just the original (useful for the score cutoff)?",
                yes="Check original", no="Cancel"):
            return
        d = self._jobdir()
        jp = os.path.join(d, "job.json")
        with open(jp, "w") as f:
            json.dump({"area_dir": self.area_dir, "variants": vids,
                       "max_drop50": self.sp_d50.value(),
                       "max_drop5095": self.sp_d95.value(),
                       "max_val": self.sp_nval.value()}, f, indent=2)
        self.stop_file = os.path.join(d, "STOP")
        if os.path.isfile(self.stop_file):
            os.remove(self.stop_file)
        self.results, self.best, self._buf, self.raw_tail = {}, None, "", []
        self._order = []
        self.log.clear()
        self.lbl_fb.setText("")
        self._fill_table()
        self.proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        # never let a library pip-install things by itself (it would pull
        # in a second OpenCV) - install_training.py does that properly
        env.insert("YOLO_AUTOINSTALL", "false")
        env.insert("PYTHONPATH", _pkg_root() + os.pathsep
                   + env.value("PYTHONPATH", ""))
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(os.getcwd())
        self.proc.setProcessChannelMode(
            QProcess.ProcessChannelMode.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._finished)
        self._killed = False
        self._failed = None
        self.proc.start(sys.executable, ["-m", "part_train.deploy_worker",
                                         jp])
        self.state = "running"
        self._t0 = time.time()
        self.lbl_live.setText("Starting… (loading the pictures and the "
                              "model)")
        self._buttons()

    def stop(self):
        if self.state == "running":
            open(self.stop_file, "w").close()
            self.lbl_live.setText("Stopping after the current picture…")

    def kill(self):
        if self.proc is not None and self.state == "running":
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
                    self.raw_tail = (self.raw_tail + [s])[-300:]
                continue
            self._event(e)

    def _event(self, e):
        ev = e.get("ev")
        if ev == "start":
            self._log(f"Checking on {e['n_val']} generated + {e['n_test']} "
                      f"real test pictures.")
            self._order = e["variants"]
            for v in self._order:
                self.results.setdefault(v, {"id": v, "name": deploy.BY_ID[v]
                                            ["name"], "state": "waiting"})
            self._fill_table()
        elif ev == "stage":
            self.lbl_live.setText(e["text"])
            self._log(e["text"])
            r = self.results.setdefault(e["variant"], {"id": e["variant"]})
            r["state"] = "working"
            self._fill_table()
        elif ev == "progress":
            self.pb.setRange(0, int(e["n"]))
            self.pb.setValue(int(e["i"]))
        elif ev == "result":
            self.results[e["id"]] = e
            if e.get("state") in ("failed",):
                self._log(f"{e['name']}: failed - {e.get('error')}", "error")
            elif e.get("state") == "ok":
                self._log(f"{e['name']}: {e.get('ms')} ms / picture, "
                          f"{e.get('size_mb')} MB")
            self._fill_table()
        elif ev == "log":
            if e.get("level") != "debug":
                self._log(e.get("text", ""))
            else:
                self.raw_tail = (self.raw_tail + [e.get("text", "")])[-300:]
        elif ev == "done":
            self.best = e.get("best")
        elif ev == "failed":
            self._failed = e.get("error")

    def _finished(self, code, _status):
        self.state = "idle"
        self.pb.setValue(self.pb.maximum())
        rep = deploy.load_report(self.area_dir)
        if rep:
            self.results = rep.get("results", self.results)
            self.best = rep.get("best", self.best)
        if self._killed:
            self.lbl_live.setText("Stopped. The versions checked so far are "
                                  "kept.")
        elif self._failed or (code != 0 and not rep):
            msg = self._failed or ("the worker ended unexpectedly:\n"
                                   + "\n".join(self.raw_tail[-15:]))
            self.lbl_live.setText("Check failed: " + msg[:200])
            self._say(self, "error", "Check failed", msg)
        else:
            self.lbl_live.setText(
                f"Done in {(time.time() - self._t0) / 60:.1f} min.")
        self._fill_table()
        k = self.cmb_use.findData(self.best)
        if k >= 0:
            self.cmb_use.setCurrentIndex(k)
        self._feedback(rep)
        self._buttons()

    def _log(self, text, level="info"):
        col = {"error": "#f43f5e", "warn": "#f59e0b"}.get(level, "#cfd3f5")
        self.log.append(f'<span style="color:{col}">{text}</span>')

    # -------------------------------------------------------- results
    def _ordered(self):
        ids = [v["id"] for v in deploy.VARIANTS]
        return sorted(self.results.values(),
                      key=lambda r: ids.index(r["id"]) if r["id"] in ids
                      else 99)

    def _fill_table(self):
        rows = self._ordered()
        self.tbl.setRowCount(len(rows))
        for r, res in enumerate(rows):
            st = res.get("state", "")
            verdict = res.get("verdict")
            if st == "ok":
                if res["id"] == "pt":
                    txt, key = "reference", "ok"
                elif verdict == "loss":
                    txt, key = "⚠ loses accuracy", "loss"
                else:
                    txt, key = "✔ OK", "ok"
                if res["id"] == self.best:
                    txt += "   ★ suggested"
            elif st in ("failed", "skipped", "stopped"):
                txt, key = f"{st}: {res.get('error', '')}", st
            else:
                txt, key = st, None
            allm = res.get("all") or {}
            test = res.get("test") or {}
            loss = ("-" if res.get("drop50") is None or res["id"] == "pt"
                    else f"{round(-res['drop50'], 1) + 0.0:+.1f} / "
                    f"{round(-res['drop5095'], 1) + 0.0:+.1f}")
            vals = [res.get("name", res["id"]), res.get("device", ""),
                    "-" if res.get("size_mb") is None else
                    f"{res['size_mb']:.1f}",
                    "-" if res.get("ms") is None else f"{res['ms']:.1f}",
                    "-" if not res.get("speedup") or res["id"] == "pt" else
                    f"{res['speedup']:.1f}x",
                    _pct(allm.get("mAP50")), _pct(allm.get("mAP50-95")),
                    _pct(test.get("mAP50")), loss, txt]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(str(v))
                it.setData(Qt.ItemDataRole.UserRole, res["id"])
                if c == len(vals) - 1:
                    it.setToolTip(str(v))
                    if key:
                        it.setForeground(QBrush(QColor(STATE_COL[key])))
                self.tbl.setItem(r, c, it)
        self._fill_use()

    def _fill_use(self):
        cur = self.cmb_use.currentData()
        self.cmb_use.blockSignals(True)
        self.cmb_use.clear()
        for res in self._ordered():
            if res.get("state") != "ok":
                continue
            lab = res["name"]
            if res.get("ms"):
                lab += f"  ·  {res['ms']:.1f} ms"
            if res.get("verdict") == "loss":
                lab += "  ·  ⚠ loses accuracy"
            if res["id"] == self.best:
                lab += "  ·  ★ suggested"
            self.cmb_use.addItem(lab, res["id"])
        want = cur or self.best
        if self.info and not cur and self.info.get("runtime"):
            want = self.info["runtime"].get("variant", want)
        k = self.cmb_use.findData(want)
        if k < 0:
            k = self.cmb_use.findData(self.best)
        self.cmb_use.setCurrentIndex(max(0, k))
        self.cmb_use.blockSignals(False)
        self._use_picked()
        self._buttons()

    def _row_picked(self):
        it = self.tbl.selectedItems()
        if it:
            k = self.cmb_use.findData(it[0].data(Qt.ItemDataRole.UserRole))
            if k >= 0:
                self.cmb_use.setCurrentIndex(k)

    def _use_picked(self, *_):
        res = self.results.get(self.cmb_use.currentData())
        if not res:
            self.lbl_conf.setText("")
            return
        c = res.get("cutoff") or {}
        used = None
        if self.info and "conf" in self.info:
            used = (self.info.get("runtime") or {}).get("variant", "pt")
        if used == res["id"]:
            self.sp_conf.setValue(float(self.info["conf"]))
        elif c:
            self.sp_conf.setValue(max(0.01, min(0.99, c["thr"])))
        if c:
            gap = ""
            if c.get("lowest_hit") is not None:
                gap = (f"  The weakest real part scored "
                       f"{c['lowest_hit']:.2f}")
                gap += (f", the strongest false find {c['highest_false']:.2f}"
                        if c.get("highest_false") is not None else
                        ", there were no false finds")
                gap += "."
            self.lbl_conf.setText(
                f"Suggested {c['thr']:.2f}: on {c.get('on')} it found "
                f"{c['tp']} of {c['n_gt']} parts with {c['fp']} false "
                f"find(s).{gap}")
            col = "#10b981" if c["f1"] >= 0.98 else (
                "#f59e0b" if c["f1"] >= 0.9 else "#f43f5e")
            self.lbl_conf.setStyleSheet(f"color: {col}; font-size: 9pt;")

    def _feedback(self, rep):
        if not self.results:
            self.lbl_fb.setText("")
            return
        base = self.results.get("pt", {})
        best = self.results.get(self.best) if self.best else None
        lines = []
        if best and best["id"] != "pt" and base.get("ms"):
            lines.append(
                f'<b style="color:#10b981">★ Suggested: {best["name"]}</b> - '
                f'{best["ms"]:.1f} ms per picture instead of '
                f'{base["ms"]:.1f} ms ({best.get("speedup") or 1:.1f}x '
                f'faster), {best["size_mb"]:.1f} MB, accuracy change '
                f'{-(best.get("drop50") or 0):+.1f} / '
                f'{-(best.get("drop5095") or 0):+.1f} points.')
        elif best and best["id"] == "pt":
            lines.append('<b style="color:#4f7cff">The original is the '
                         'fastest version that keeps the accuracy here.</b>')
        loss = [r["name"] for r in self.results.values()
                if r.get("verdict") == "loss"]
        if loss:
            lines.append(
                f'<b style="color:#f59e0b">⚠ {", ".join(loss)}</b> lose more '
                'accuracy than allowed. INT8 needs varied calibration '
                'pictures: generate more, or keep FP16 / FP32.')
        fails = [r["name"] for r in self.results.values()
                 if r.get("state") == "failed"]
        if fails:
            lines.append(f'<b style="color:#f43f5e">✖ {", ".join(fails)}'
                         '</b> could not be built - hover the row for the '
                         'reason.')
        c = (best or base).get("cutoff") if (best or base) else None
        if c and c["f1"] < 0.9:
            lines.append(
                '<b style="color:#f43f5e">The model itself is not good '
                'enough yet</b>: even at the best cutoff it misses parts or '
                'finds false ones. Train longer or with more varied '
                'pictures before using it on the line.')
        if rep and rep.get("n_test", 0) == 0:
            lines.append('<span style="color:#f59e0b">No real TEST shots: '
                         'the check used only generated pictures.</span>')
        if any(r["id"].startswith("trt") and r.get("state") == "ok"
               for r in self.results.values()):
            lines.append('<span style="color:#9aa3d0">TensorRT versions '
                         'only run on this GPU type and TensorRT version - '
                         'build again on another PC.</span>')
        self.lbl_fb.setText("<br>".join(lines))

    # ------------------------------------------------------------ use
    def use(self):
        vid = self.cmb_use.currentData()
        res = self.results.get(vid)
        if res is None:
            return
        if res.get("verdict") == "loss" and not self._ask(
                self, "This version loses accuracy",
                f"{res['name']} finds parts {res.get('drop50', 0):.1f} "
                f"points worse than the original. Use it anyway?",
                yes="Use it", no="Cancel"):
            return
        self.info = deploy.use_variant(self.area_dir, res,
                                       self.sp_conf.value())
        self._show_used()
        self._say(self, "info", "Version in use",
                  f"The scene now runs {res['name']} with score cutoff "
                  f"{self.sp_conf.value():.2f}. Test Detect in the scene to "
                  "see it.")

    def _show_used(self):
        if not self.info:
            self.lbl_used.setText("")
            return
        rt = self.info.get("runtime")
        name = rt.get("name", rt.get("variant")) if rt else \
            "Original (PyTorch)"
        self.lbl_used.setText(f"In use now: {name}, score cutoff "
                              f"{self.info.get('conf', 0.5):.2f}")
