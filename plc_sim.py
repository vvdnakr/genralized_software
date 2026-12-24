"""
plc_sim.py  -  a simulated Siemens PLC for Vision Suite (real S7 server,
python-snap7).  Its buttons come from the PLC signals saved in the program.

    python plc_sim.py                          127.0.0.1 port 1102
    python plc_sim.py --port 102               like a real PLC (admin rights)
    python plc_sim.py --models path/to/models

In Vision Suite: PLC window -> "Start PLC simulator", Save, switch ON.
"""
import argparse
import ctypes
import os
import sys
import time

import plc_station as ps

DB_SIZE = 2048


class SimCore:
    """S7 server + one data block.  Usable without a window."""

    def __init__(self, port=1102, db=1):
        from snap7.server import Server
        try:
            from snap7.type import SrvArea
            area = SrvArea.DB
        except ImportError:                      # python-snap7 1.x
            from snap7.types import srvAreaDB as area
        self.port, self.db = port, db
        self.server = Server()
        try:
            buf = bytearray(DB_SIZE)
            self.server.register_area(area, db, buf)
        except TypeError:                        # 1.x wants a ctypes array
            self.server = Server()
            buf = (ctypes.c_ubyte * DB_SIZE)()
            self.server.register_area(area, db, buf)
        self._buf, self.mem = buf, memoryview(buf).cast("B")

    def start(self):
        for kw in ({"tcp_port": self.port}, {"tcpport": self.port}):
            try:
                self.server.start(**kw)
                return
            except TypeError:
                continue
        raise RuntimeError("this python-snap7 version is not supported")

    def stop(self):
        try:
            self.server.stop()
            self.server.destroy()
        except Exception:                        # noqa: BLE001
            pass

    def get(self, a):
        return a.decode(self.mem, a.start)

    def put(self, a, v):
        if a.kind == "X":
            b = self.mem[a.start]
            self.mem[a.start] = b | 1 << a.bit if v else b & ~(1 << a.bit)
            return
        raw = bytes(a.size) if a.kind == "S" and not v else bytes(a.encode(v))
        self.mem[a.start:a.start + len(raw)] = raw


class Plan:
    """What the PLC of this station does, from the saved settings."""

    def __init__(self, models_dir):
        self.dir = models_dir
        self.g = ps.load_global(models_dir)
        self.models, heads = {}, os.path.join(models_dir, "heads")
        for h in sorted(os.listdir(heads)) if os.path.isdir(heads) else []:
            if os.path.isfile(ps.model_file(os.path.join(heads, h))):
                self.models[h] = ps.load_model(os.path.join(heads, h))
        self.sig = self.signature(models_dir)

    @staticmethod
    def signature(models_dir):
        out, heads = [], os.path.join(models_dir, "heads")
        files = [ps.global_file(models_dir)]
        if os.path.isdir(heads):
            files += [ps.model_file(os.path.join(heads, h))
                      for h in os.listdir(heads)]
        for f in files:
            try:
                out.append((f, os.stat(f).st_mtime_ns))
            except OSError:
                pass
        return sorted(out)

    def addr(self, typ, word):
        try:
            return ps.address(self.g["db"], typ, word)
        except ValueError:
            return None

    def rows(self, model):
        """[(name, address, 'PC' or 'PLC' writes it, {value: meaning})]"""
        out, g = [], self.g
        if g["heartbeat"]["on"]:
            out.append(("Heartbeat", self.addr("W", g["heartbeat"]["word"]),
                        "PC", {}))
        out.append(("Model select", self.addr("W", g["model_word"]), "PLC",
                    {str(c["number"]): m for m, c in self.models.items()}))
        cfg = self.models.get(model) or ps.MODEL
        for t in cfg["triggers"]:
            n = ps.trigger_label(t)
            out.append((f"Trigger: {n}", self.addr(t["type"], t["word"]),
                        "PLC", {}))
            if t["ack_word"]:
                out.append((f"ACK: {n}", self.addr(t["ack_type"],
                                                   t["ack_word"]), "PC", {}))
        for r in cfg["receivers"]:
            out.append((ps.label(r), self.addr(ps.r_type(r), r["word"]),
                        "PC", {} if ps.is_text(r) else
                        {str(r["ng"]): "NG", str(r["ok"]): "OK"}))
        return [x for x in out if x[1] is not None]

    def results_of(self, cfg, t):
        """Addresses the PLC clears before it raises trigger t."""
        out = []
        if t["ack_word"]:
            out.append(self.addr(t["ack_type"], t["ack_word"]))
        for r in cfg["receivers"]:
            if t["do"] == "all" or ps.scenes_of(r) & set(t["scenes"]) or \
                    (t["do"] == "qr" and r["kind"] in ("qr", "barcode")):
                out.append(self.addr(ps.r_type(r), r["word"]))
        return [a for a in out if a is not None]


def window(core, models_dir):
    from PyQt6.QtCore import Qt, QTimer
    from PyQt6.QtGui import QColor
    from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox,
                                 QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                                 QLineEdit, QPlainTextEdit, QPushButton,
                                 QSpinBox, QTableWidget, QTableWidgetItem,
                                 QVBoxLayout, QWidget)

    look = """
    QWidget { background: #f1f3f5; color: #212529; font-size: 10pt; }
    QLineEdit, QComboBox, QSpinBox, QPlainTextEdit, QTableWidget,
    QAbstractItemView { background: white; color: #212529;
        border: 1px solid #adb5bd; border-radius: 3px; padding: 2px; }
    QHeaderView::section { background: #dee2e6; color: #212529;
        border: none; padding: 4px; }
    QGroupBox { border: 1px solid #adb5bd; border-radius: 5px;
        margin-top: 10px; padding-top: 6px; font-weight: bold; }
    QGroupBox::title { subcontrol-origin: margin; left: 8px; color: #495057;
        background: #f1f3f5; }
    QPushButton { background: #1c7ed6; color: white; border: none;
        border-radius: 4px; padding: 6px 14px; font-weight: bold; }
    QPushButton:pressed { background: #1864ab; }
    """

    class Sim(QWidget):
        def __init__(self):
            super().__init__()
            self.core, self.plan = core, Plan(models_dir)
            self.prev, self.at, self.hb_t = {}, {}, 0.0
            self.t0, self.acks, self.lamps = {}, [], []
            self.resize(1100, 740)
            self.setStyleSheet(look)
            root = QVBoxLayout(self)
            r = QHBoxLayout()
            self.hb = QLabel()
            self.hb.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.hb.setMinimumWidth(230)
            r.addWidget(self.hb)
            r.addWidget(QLabel("Model"))
            self.model = QComboBox()
            self.model.setMinimumWidth(160)
            self.model.activated.connect(lambda _i: self.select())
            r.addWidget(self.model)
            self.drop = QCheckBox("Trigger back to 0 after the ACK, after")
            self.drop.setChecked(True)
            self.ms = QSpinBox()
            self.ms.setRange(0, 5000)
            self.ms.setValue(200)
            self.ms.setSuffix(" ms")
            self.clear = QCheckBox("Clear old results before a trigger")
            self.clear.setChecked(True)
            for w in (self.drop, self.ms, self.clear):
                r.addWidget(w)
            r.addStretch()
            root.addLayout(r)
            self.box = QGroupBox("Triggers of this model")
            self.box_lay = QVBoxLayout(self.box)
            root.addWidget(self.box)
            body = QHBoxLayout()
            self.tab = QTableWidget(0, 5)
            self.tab.setHorizontalHeaderLabels(
                ["Address", "Signal", "Written by", "Value", "Meaning"])
            self.tab.verticalHeader().setVisible(False)
            self.tab.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            self.tab.horizontalHeader().setSectionResizeMode(
                QHeaderView.ResizeMode.ResizeToContents)
            self.tab.horizontalHeader().setSectionResizeMode(
                1, QHeaderView.ResizeMode.Stretch)
            body.addWidget(self.tab, 3)
            v = QVBoxLayout()
            m = QHBoxLayout()
            m.addWidget(QLabel("Manual write   DBW"))
            self.m_w, self.m_v = QLineEdit("0"), QLineEdit("0")
            for e in (self.m_w, self.m_v):
                e.setFixedWidth(60)
            m.addWidget(self.m_w)
            m.addWidget(QLabel("="))
            m.addWidget(self.m_v)
            b = QPushButton("Write")
            b.clicked.connect(lambda: self.manual())
            m.addWidget(b)
            b = QPushButton("All to 0")
            b.clicked.connect(lambda: self.reset())
            m.addWidget(b)
            v.addLayout(m)
            self.time_lbl = QLabel("Last test: -")
            v.addWidget(self.time_lbl)
            self.log = QPlainTextEdit()
            self.log.setReadOnly(True)
            self.log.setMaximumBlockCount(1000)
            v.addWidget(self.log, 1)
            body.addLayout(v, 2)
            root.addLayout(body, 1)
            self.say(f"S7 server on port {core.port}, DB{core.db}")
            self.rebuild()
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.poll)
            self.timer.start(20)

        def say(self, t):
            now = time.time()
            self.log.appendPlainText(
                time.strftime("%H:%M:%S", time.localtime(now))
                + f".{int(now * 1000) % 1000:03d}  {t}")

        # ---- signals of the chosen model
        def rebuild(self, keep=None):
            self.model.clear()
            for m, c in self.plan.models.items():
                self.model.addItem(f"{c['number']} - {m}", m)
            i = self.model.findData(keep)
            self.model.setCurrentIndex(max(0, i))
            self.setWindowTitle(f"PLC simulator  -  DB{core.db}, port "
                                f"{core.port}")
            self.select()
            if not self.plan.models:
                self.say("No PLC signals are saved in the program yet - "
                         "save them there, they appear here by themselves")
            if int(self.plan.g["db"]) != core.db:
                self.say(f"The program uses DB{self.plan.g['db']} now - "
                         "start the simulator again")

        def select(self):
            m = self.model.currentData()
            cfg = self.plan.models.get(m)
            a = self.plan.addr("W", self.plan.g["model_word"])
            if cfg and a:
                try:
                    core.put(a, ps.number(a, cfg["number"]) or 0)
                    self.say(f"PLC: model select {a.text} = {cfg['number']} "
                             f"({m})")
                except ValueError:
                    pass
            self.rows = self.plan.rows(m)
            self.tab.setRowCount(len(self.rows))
            for i, (n, a, who, _m) in enumerate(self.rows):
                for j, t in enumerate((a.text.split(".", 1)[1] if a.kind !=
                                       "S" else f"STRING {a.start}", n,
                                       who, "", "")):
                    self.tab.setItem(i, j, QTableWidgetItem(t))
                self.prev[a.key] = core.get(a)
            while self.box_lay.count():
                w = self.box_lay.takeAt(0).widget()
                if w:
                    w.hide()
                    w.deleteLater()
            self.lamps, self.acks = [], []
            for t in (cfg or ps.MODEL)["triggers"]:
                a = self.plan.addr(t["type"], t["word"])
                if a is None:
                    continue
                line = QWidget()
                h = QHBoxLayout(line)
                h.setContentsMargins(0, 0, 0, 0)
                lamp = QLabel("0")
                lamp.setFixedWidth(60)
                lamp.setAlignment(Qt.AlignmentFlag.AlignCenter)
                h.addWidget(lamp)
                h.addWidget(QLabel(f"{a.text} = {t['value']}    "
                                   f"{ps.trigger_label(t)}"), 1)
                for text, fn in (
                        ("Raise", lambda _=0, x=t: self.fire(x)),
                        ("Drop to 0", lambda _=0, x=a: self.low(x)),
                        ("Pulse", lambda _=0, x=t: self.pulse(x))):
                    b = QPushButton(text)
                    b.clicked.connect(fn)
                    h.addWidget(b)
                self.box_lay.addWidget(line)
                self.lamps.append((lamp, a))
                k = self.plan.addr(t["ack_type"], t["ack_word"])
                if k is not None:
                    self.acks.append((k, a, t))

        def fire(self, t):
            cfg = self.plan.models[self.model.currentData()]
            a = self.plan.addr(t["type"], t["word"])
            if self.clear.isChecked():
                for x in self.plan.results_of(cfg, t):
                    core.put(x, "" if x.kind == "S" else 0)
                    self.prev[x.key] = core.get(x)
            core.put(a, 0)
            v = ps.number(a, t["value"])
            QTimer.singleShot(60, lambda: core.put(a, v))   # a clean 0 -> 1
            self.t0[ps.trigger_label(t)] = (time.time(), t)
            self.say(f"PLC: {a.text} = {t['value']}  "
                     f"({ps.trigger_label(t)})")

        def low(self, a):
            core.put(a, 0)
            self.say(f"PLC: {a.text} = 0")

        def pulse(self, t):
            self.fire(t)
            a = self.plan.addr(t["type"], t["word"])
            QTimer.singleShot(60 + max(50, self.ms.value()),
                              lambda: self.low(a))

        def manual(self):
            try:
                a = ps.address(core.db, "W", self.m_w.text())
                core.put(a, ps.number(a, self.m_v.text()) or 0)
                self.say(f"PLC: {a.text} = {self.m_v.text()}")
            except (ValueError, IndexError) as e:
                self.say(f"not written: {e}")

        def reset(self):
            core.mem[:] = bytes(DB_SIZE)
            self.say("PLC: everything 0")
            self.select()

        # ---- what the PC writes
        def poll(self):
            now = time.time()
            if now - getattr(self, "_chk", 0) > 1:
                self._chk = now
                if Plan.signature(models_dir) != self.plan.sig:
                    self.plan = Plan(models_dir)
                    self.rebuild(self.model.currentData())
                    self.say("signals read again from the program")
            for i, (n, a, who, mean) in enumerate(self.rows):
                v = core.get(a)
                txt = v if a.kind == "S" else str(int(v))
                if v != self.prev.get(a.key):
                    self.prev[a.key], self.at[a.key] = v, now
                    if n == "Heartbeat":
                        self.hb_t = now
                    elif who == "PC":
                        self.say(f"PC : {a.text} = {txt}  {n}  "
                                 f"{mean.get(txt, '')}".rstrip())
                        self._acked(a, v)
                        self._timed(n, txt, mean, now)
                it = self.tab.item(i, 3)
                if it.text() != txt:
                    it.setText(txt)
                    self.tab.item(i, 4).setText(mean.get(txt, ""))
                new = now - self.at.get(a.key, 0) < 0.6
                it.setBackground(QColor("#ffe066" if new else "white"))
                it.setForeground(QColor("black"))
            ok = now - self.hb_t < 2
            self.hb.setText("Vision PC is ALIVE" if ok
                            else "Vision PC: no heartbeat")
            self.hb.setStyleSheet("color: white; font-weight: bold; padding:"
                                  " 6px; background: "
                                  + ("#2e8b57;" if ok else "#c0392b;"))
            for lamp, a in self.lamps:
                v = int(core.get(a))
                lamp.setText(str(v))
                lamp.setStyleSheet("color: white; font-weight: bold;"
                                   " background: "
                                   + ("#d35400;" if v else "#777;"))

        def _acked(self, a, v):
            for k, trig, t in self.acks:
                if k.key == a.key and v == ps.number(k, t["ack_value"]) \
                        and core.get(trig) and self.drop.isChecked():
                    QTimer.singleShot(self.ms.value(),
                                      lambda x=trig: self.low(x))

        def _timed(self, name, txt, mean, now):
            for k, (t0, t) in list(self.t0.items()):
                last = "model result" if t["do"] == "all" else \
                    f"scene {t['scenes'][-1]}" if t["scenes"] else ""
                if name == last and mean.get(txt):
                    self.time_lbl.setText(f"Last test: {k}  {mean[txt]}  "
                                          f"after {now - t0:.2f} s")
                    del self.t0[k]

        def closeEvent(self, e):
            self.timer.stop()
            core.stop()
            e.accept()

    app = QApplication.instance() or QApplication(sys.argv[:1])
    w = Sim()
    return app, w


def main():
    ap = argparse.ArgumentParser(description="Simulated Siemens PLC")
    ap.add_argument("--port", type=int, default=1102)
    ap.add_argument("--models", default="models")
    a = ap.parse_args()
    core = SimCore(a.port, int(ps.load_global(a.models)["db"]))
    try:
        core.start()
    except Exception as e:                       # noqa: BLE001
        sys.exit(f"Cannot open port {a.port}: {e}  (another simulator open? "
                 "port 102 needs administrator rights)")
    app, w = window(core, a.models)
    w.show()
    rc = app.exec()
    core.stop()
    sys.exit(rc)


if __name__ == "__main__":
    main()
