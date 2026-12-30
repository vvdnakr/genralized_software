"""
convert_page.py  -  step 5 of the Defect detection window: MAKE FAST.
Converter and quantization, like step 8 of Part Train: choose versions
(ONNX, OpenVINO, TensorRT; FP32 / FP16 / INT8), build them on this PC, check
each with the real pictures, use the best one.
"""
import json
import os
import shutil
import sys

from PyQt6.QtCore import Qt, QProcess
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QProgressBar, QScrollArea,
    QTableWidget, QTableWidgetItem, QTextEdit, QVBoxLayout, QWidget)

from . import KIND_NAME, convert, infer
from .project import read_json, write_json
from .train_page import package_env

GREEN, RED, AMBER, GREY = "#10b981", "#f43f5e", "#f59e0b", "#44444e"
COLS = ["Version", "Runs on", "MB", "ms", "Speed", "Score change",
        "OK as NG", "NG missed", "Result"]
HELP = {
    "pt": "The trained model as it is. All others are compared with it.",
    "onnx": "One file that runs on any PC with onnxruntime, without "
            "PyTorch. Same scores.",
    "onnx_fp16": "Half-size numbers for an NVIDIA card: faster, scores "
                 "nearly the same.",
    "onnx_int8": "8-bit numbers for the processor, tuned with your OK "
                 "pictures: much smaller file, often faster.",
    "ov": "Intel's own runtime: usually faster on an Intel processor. Same "
          "scores.",
    "ov_fp16": "As OpenVINO FP32 with half the file size.",
    "ov_int8": "8-bit OpenVINO, tuned with your OK pictures: usually the "
               "fastest on an Intel processor.",
    "trt_fp16": "NVIDIA TensorRT: usually the fastest on an NVIDIA card. "
                "Built for THIS card."}


class ConvertPage(QWidget):
    def __init__(self, wizard, h):
        super().__init__()
        self.w, self.p, self.h = wizard, wizard.p, h
        self.env = None
        self.proc = None
        self.what = None                          # env / build
        self.checks = {}
        self.report = None
        self._buf, self._end = b"", None
        lay = QHBoxLayout(self)
        lw = QWidget()
        lw.setObjectName("page")
        v = QVBoxLayout(lw)
        v.setContentsMargins(0, 0, 8, 0)
        v.addWidget(h.title("Make it fast for production"))
        self.lbl_model = QLabel()
        self.lbl_model.setWordWrap(True)
        self.lbl_model.setStyleSheet("font-weight: 600;")
        v.addWidget(self.lbl_model)
        g = QGroupBox("This PC")
        gl = QVBoxLayout(g)
        self.lbl_env = h.hint("checking...")
        gl.addWidget(self.lbl_env)
        v.addWidget(g)
        g = QGroupBox("Versions to build and check")
        self.box = QVBoxLayout(g)
        v.addWidget(g)
        g = QGroupBox("Accuracy check")
        gl = QGridLayout(g)
        self.sp = QDoubleSpinBox()
        self.sp.setRange(0.5, 50)
        self.sp.setValue(10)
        self.sp.setSuffix(" % of the limit")
        self.sp.setToolTip("No score near the limit may change by more than "
                           "this, otherwise the version is marked with "
                           "⚠ and is not suggested.")
        gl.addWidget(QLabel("Allowed score change"), 0, 0)
        gl.addWidget(self.sp, 0, 1)
        v.addWidget(g)
        self.b_go = h.btn("▶  Build and check", self.start, GREEN)
        self.b_stop = h.btn("■  Stop", self.stop, GREY)
        r = QHBoxLayout()
        r.addWidget(self.b_go)
        r.addWidget(self.b_stop)
        v.addLayout(r)
        self.lbl_inst = h.hint()
        self.lbl_inst.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.lbl_inst)
        v.addStretch()
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.Shape.NoFrame)
        sc.setWidget(lw)
        sc.setMinimumWidth(360)
        sc.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        lay.addWidget(sc, stretch=2)
        v = QVBoxLayout()
        self.lbl_live = QLabel("Choose the versions and press 'Build and "
                               "check'.")
        self.lbl_live.setWordWrap(True)
        self.lbl_live.setStyleSheet("font-size: 12pt; font-weight: 700;")
        v.addWidget(self.lbl_live)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        v.addWidget(self.bar)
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
        self.tbl.itemSelectionChanged.connect(self.buttons)
        v.addWidget(self.tbl, stretch=3)
        self.lbl_fb = QLabel()
        self.lbl_fb.setWordWrap(True)
        self.lbl_fb.setTextFormat(Qt.TextFormat.RichText)
        v.addWidget(self.lbl_fb)
        self.b_use = h.btn("✓  Use this version", self.use, GREEN)
        self.b_copy = h.btn("Save a copy...", self.copy, GREY,
                            "The converted model file, for another program "
                            "or PC")
        self.lbl_used = h.hint()
        r = QHBoxLayout()
        r.addWidget(self.b_use)
        r.addWidget(self.b_copy)
        r.addWidget(self.lbl_used, stretch=1)
        v.addLayout(r)
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(90)
        v.addWidget(self.log_box)
        lay.addLayout(v, stretch=5)
        self.buttons()

    # ------------------------------------------------------------ enter
    def rid(self):
        return self.p.d["active"]

    def enter(self):
        r = self.p.active_result()
        self.lbl_model.setText(
            "No model in use yet. Train one first (step 3)." if r is None
            else f"Model in use: {KIND_NAME[r['kind']]}, level {r['level']}"
                 f", {r['img']} px, trained {r['made']}")
        if self.env is None and self.proc is None:
            self._run("env", ["env"])
        else:
            self._fill()
        if self.what != "build":
            self.report = read_json(os.path.join(
                self.p.run_dir(self.rid()), "fast", "report.json")) \
                if r is not None else None
            self._table()

    def _fill(self):
        if self.env is None or self.checks:
            return
        try:
            d = convert.dep()
        except RuntimeError as e:
            self.lbl_env.setText(str(e))
            return
        missing, sug = False, set(d.suggested(convert.INFO, self.env))
        for v in convert.variants():
            vid = v["id"]
            ok, why = d.available(vid, convert.INFO, self.env)
            c = QCheckBox(v["name"] + ("   (reference)" if vid == "pt"
                                       else ""))
            c.setToolTip(HELP[vid] + ("" if ok else "\n\nNot here: " + why))
            c.setChecked(ok and (vid in sug or vid in (
                "onnx", "onnx_int8")))
            c.setEnabled(ok and vid != "pt")
            self.box.addWidget(c)
            if not ok:
                self.box.addWidget(self.h.hint("      "
                                               + why.split(" - ")[0]))
                missing |= "install" in why
            self.checks[vid] = c
        self.lbl_inst.setText("For the missing ones:\npython "
                              "install_training.py --deploy" if missing
                              else "")

    # ------------------------------------------------------------- run
    def running(self):
        return self.proc is not None and self.what == "build"

    def _run(self, what, args):
        self.what, self._buf, self._end = what, b"", None
        self.proc = QProcess(self)
        self.proc.setProcessEnvironment(package_env())
        self.proc.setProcessChannelMode(
            QProcess.ProcessChannelMode.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(lambda *_: self._finished())
        self.proc.errorOccurred.connect(
            lambda e: self._finished()
            if e == QProcess.ProcessError.FailedToStart else None)
        self.proc.start(sys.executable,
                        ["-m", "defect_detection.convert"] + args)
        self.buttons()

    def start(self):
        if self.proc is not None or not self.rid():
            return
        rid = self.rid()
        fast = os.path.join(self.p.run_dir(rid), "fast")
        os.makedirs(fast, exist_ok=True)
        f = os.path.join(fast, "job.json")
        write_json(f, {"allowed": self.sp.value(), "variants": [
            k for k, c in self.checks.items() if c.isChecked()]})
        r = self.p.active_result()
        if r.get("runtime") not in (None, "torch", "onnx"):
            self.p.set_runtime(rid, "onnx" if os.path.isfile(os.path.join(
                self.p.run_dir(rid), "model.onnx")) else "torch")
        infer.close()               # the files must be free (Windows)
        self.report = {"results": {}}
        self.log_box.clear()
        self.bar.setValue(0)
        self._table()
        self._run("build", [os.path.abspath(self.p.area_dir), rid, f])

    def stop(self):
        if self.running():
            with open(os.path.join(self.p.run_dir(self.rid()), "fast",
                                   "stop"), "w"):
                pass
            self.lbl_live.setText("Stopping...")

    def _read(self):
        if self.proc is None:
            return
        self._buf += bytes(self.proc.readAllStandardOutput())
        *lines, self._buf = self._buf.split(b"\n")
        for raw in lines:
            t = raw.decode("utf-8", "replace").rstrip()
            if not t.startswith("@@DD "):
                continue
            m = json.loads(t[5:])
            ev = m["ev"]
            if ev == "env":
                self.env = m["env"]
                self.lbl_env.setText(m["text"])
                self._fill()
            elif ev in ("phase", "log"):
                if ev == "phase":
                    self.lbl_live.setText(m["text"])
                self.log_box.append(m["text"])
            elif ev == "progress":
                self.bar.setValue(int(1000 * m["value"]))
            elif ev == "result":
                r = m["result"]
                self.report["results"][r["id"]] = r
                self._table()
            elif ev in ("done", "failed"):
                if m.get("trace"):
                    print(m["trace"])
                self._end = (ev, m.get("text", ""))

    def _finished(self):
        if self.proc is None:
            return
        self._read()
        p, self.proc = self.proc, None
        p.deleteLater()
        what, self.what = self.what, None
        ev, txt = self._end or ("", "")
        if what == "env":
            if self.env is None:
                self.lbl_env.setText(txt or "This PC could not be checked.")
        else:
            self.bar.setValue(1000 if ev == "done" else 0)
            self.lbl_live.setText(
                "Finished. Choose a version and press 'Use this version'."
                if ev == "done" else "Not finished: "
                + (txt or "the converter ended without a result"))
            self.report = read_json(os.path.join(
                self.p.run_dir(self.rid()), "fast", "report.json"),
                self.report)
            self._table()
        self.buttons()

    # --------------------------------------------------------- results
    def _table(self):
        res = (self.report or {}).get("results") or {}
        best = (self.report or {}).get("best")
        order = [v for v in HELP if v in res]
        self._ids = order
        self.tbl.setRowCount(len(order))
        for i, k in enumerate(order):
            r = res[k]
            if r["state"] != "ok":
                vals = [r["name"]] + ["-"] * 7 + [
                    ("not possible here: " if r["state"] == "skipped" else
                     "failed: ") + r["error"]]
                col = AMBER if r["state"] == "skipped" else RED
            else:
                txt = ("reference" if k == "pt" else "✔ OK"
                       if r["verdict"] == "ok" else
                       "⚠ loses accuracy" if r["flips"] else
                       "⚠ scores change, verdicts stay the same")
                col = GREEN if r["verdict"] == "ok" else AMBER
                if k == best:
                    txt += "   ★ suggested"
                vals = [r["name"], {"cpu": "processor", "cuda":
                                    "NVIDIA card"}.get(r["device"],
                                                       r["device"]),
                        f"{r['size_mb']:.0f}", f"{r['ms']:.0f}",
                        f"{r['speedup']:.1f}x", f"{r['change']:.1f} %",
                        f"{r['false_ng']} of {r['n_ok']}",
                        f"{r['missed']} of {r['n_ng']}" if r["n_ng"] else
                        "-", txt]
            for c, x in enumerate(vals):
                it = QTableWidgetItem(x)
                it.setToolTip(x)
                if c == len(vals) - 1:
                    it.setForeground(QColor(col))
                self.tbl.setItem(i, c, it)
        if best in order:
            self.tbl.selectRow(order.index(best))
        self._feedback(res, best)
        self.buttons()

    def _feedback(self, res, best):
        out = []
        a = self.p.active_result()
        cur = {"torch": "pt"}.get((a or {}).get("runtime"),
                                  (a or {}).get("runtime"))
        if best:
            b, p = res[best], res.get("pt") or {}
            out.append(
                f'<b style="color:{GREEN}">★ Suggested: {b["name"]}</b>: '
                f'{b["ms"]:.0f} ms per check' + (
                    f' instead of {p["ms"]:.0f} ms' if p.get("ms") and
                    best != "pt" else "")
                + f', scores change by at most {b["change"]:.1f} % of the '
                "limit.")
        bad = [r["name"] for r in res.values() if r.get("verdict") == "loss"]
        if bad:
            out.append(f'<b style="color:{AMBER}">⚠ {", ".join(bad)}</b> '
                       "change the scores more than allowed. More OK pictures "
                       "help INT8.")
        if res and not any(r.get("n_ng") for r in res.values()):
            out.append(f'<span style="color:{AMBER}">No NG pictures: whether '
                       "defects are still found cannot be checked.</span>")
        self.lbl_fb.setText("<br>".join(out))
        self.lbl_used.setText("" if a is None else "In use now: " + (
            a.get("runtime_name") or {"pt": "PyTorch", "onnx": "ONNX FP32"}
            .get(cur, "PyTorch")) + f", {a['ms']:.0f} ms")

    def picked(self):
        i = self.tbl.currentRow()
        ids = getattr(self, "_ids", [])
        k = ids[i] if self.tbl.selectedItems() and 0 <= i < len(ids) else None
        return k if k and self.report["results"][k]["state"] == "ok" \
            else None

    def buttons(self):
        if not hasattr(self, "b_use"):
            return
        run, k = self.proc is not None, self.picked()
        self.b_go.setEnabled(not run and bool(self.rid())
                             and bool(self.checks))
        self.b_stop.setEnabled(self.running())
        self.b_use.setEnabled(not run and k is not None)
        self.b_copy.setEnabled(not run and k not in (None, "pt"))

    def use(self):
        k = self.picked()
        r = self.report["results"][k]
        if r["verdict"] == "loss" and not self.h.ask(
                self, "This version changes the scores",
                f"{r['name']} changes scores by up to {r['change']:.0f} % of "
                "the limit. Use it anyway?", yes="Use it", no="Cancel"):
            return
        convert.use(self.p, self.rid(), k)
        self._table()
        self.tbl.selectRow(self._ids.index(k))
        self.w.train.refresh()
        self.lbl_live.setText(f"{r['name']} is in use now. Look at it in the "
                              "Test step.")

    def copy(self):
        k = self.picked()
        src = os.path.join(self.p.run_dir(self.rid()),
                           self.report["results"][k]["runtime"]["path"])
        ext = os.path.splitext(src)[1]
        f, _ = QFileDialog.getSaveFileName(
            self, "Save a copy", f"defect_{k}{ext}", f"Model (*{ext})")
        if not f:
            return
        try:
            shutil.copy2(src, f)
            if ext == ".xml":
                shutil.copy2(src[:-4] + ".bin",
                             os.path.splitext(f)[0] + ".bin")
        except OSError as e:
            self.h.say(self, "error", "Not saved", str(e))

    def close(self):
        p, self.proc = self.proc, None
        if p is not None:
            p.blockSignals(True)
            p.kill()
            p.waitForFinished(3000)
