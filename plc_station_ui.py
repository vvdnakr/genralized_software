"""
plc_station_ui.py  -  the window of the PLC communication (plc_station.py).

    PlcWindow(parent, U, app, head).show()        U = the program's module
"""
import copy
import os
import subprocess
import sys

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                             QDoubleSpinBox, QGroupBox, QHBoxLayout,
                             QHeaderView,
                             QLabel, QLineEdit, QListWidget, QListWidgetItem,
                             QPlainTextEdit, QPushButton, QSpinBox,
                             QSplitter, QTableWidget, QVBoxLayout, QWidget)

import plc_station as ps

SIM_IP, SIM_PORT = "127.0.0.1", 1102


def _qss(U):
    return (f"QDialog {{ background: {U.C_BG}; }}"
            f"QLabel, QCheckBox {{ color: {U.C_TEXT}; font-size: 10pt; }}"
            f"QGroupBox {{ color: {U.C_MUTED}; border: 1px solid {U.C_LINE};"
            " border-radius: 8px; margin-top: 10px; padding: 6px;"
            " font-weight: bold; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; }"
            f"QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTableWidget,"
            f" QListWidget,"
            f" QPlainTextEdit {{ color: {U.C_TEXT}; background: {U.C_FIELD};"
            f" border: 1px solid {U.C_LINE}; border-radius: 5px;"
            " padding: 2px 5px; font-size: 10pt; }"
            f"QComboBox QAbstractItemView {{ color: {U.C_TEXT};"
            f" background: {U.C_PANEL}; }}"
            f"QHeaderView::section {{ background: {U.C_ELEV};"
            f" color: {U.C_MUTED}; border: none; padding: 5px; }}"
            f"QPushButton#row {{ color: {U.C_TEXT}; background: {U.C_ELEV};"
            f" border: 1px solid {U.C_LINE}; border-radius: 5px;"
            " padding: 3px 8px; }")


def _small(text, width=62, hint=""):
    e = QLineEdit(str(text))
    e.setFixedWidth(width)
    e.setPlaceholderText(hint)
    return e


def _btn(text, fn, tip=""):
    b = QPushButton(text)
    b.setObjectName("row")
    b.setToolTip(tip)
    b.setAutoDefault(False)
    b.clicked.connect(lambda _=False: fn())
    return b


def _box(*widgets):
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(4, 1, 4, 1)
    h.setSpacing(4)
    for x in widgets:
        h.addWidget(x)
    h.addStretch()
    return w


def _pick(parent, title, names, chosen):
    """Tick list -> names or None."""
    d = QDialog(parent)
    d.setWindowTitle(title)
    d.setStyleSheet(parent.styleSheet())
    lay = QVBoxLayout(d)
    lst = QListWidget()
    for n in names:
        i = QListWidgetItem(n)
        i.setFlags(i.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        i.setCheckState(Qt.CheckState.Checked if n in chosen
                        else Qt.CheckState.Unchecked)
        lst.addItem(i)
    lay.addWidget(lst)
    bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                          | QDialogButtonBox.StandardButton.Cancel)
    bb.accepted.connect(d.accept)
    bb.rejected.connect(d.reject)
    lay.addWidget(bb)
    d.resize(380, 420)
    if d.exec() != QDialog.DialogCode.Accepted:
        return None
    return [lst.item(i).text() for i in range(lst.count())
            if lst.item(i).checkState() == Qt.CheckState.Checked]


class PlcWindow(QDialog):
    T_COLS = ["PLC -> PC   word", "=  value", "starts", "ACK word",
              "=  value", "ACK 0 at end", "PLC now", ""]
    R_COLS = ["PC -> PLC   sends", "word", "OK", "NG", "only if this is OK",
              "PLC now", ""]

    def __init__(self, parent, U, app, head):
        super().__init__(parent)
        self.U, self.app, self.head, self.plc = U, app, head, app.plc
        self.struct = {s: list(a) for s, a in
                       app.heads.structure(head).items()}
        self.areas = [f"{s}/{a}" for s, ar in self.struct.items()
                      for a in ar]
        self.cfg = self.plc.model(head)
        self.g = copy.deepcopy(self.plc.g)
        self.trows, self.rrows = [], []
        self._log_seq, self.sim = 0, None
        self.setWindowTitle(f"PLC communication (snap7)  -  {head}")
        self.setStyleSheet(_qss(U))
        self.resize(*U.fit_size(1240, 860))
        root = QVBoxLayout(self)
        root.setSpacing(6)

        # ------------------------------------------------ 1 connection
        b1 = QGroupBox(" 1   CONNECTION  (all models) ")
        v1 = QVBoxLayout(b1)
        r = QHBoxLayout()
        self.ip = _small(self.g["ip"], 130)
        self.port = _small(self.g["port"], 60)
        self.rack, self.slot = QSpinBox(), QSpinBox()
        self.rack.setRange(0, 7)
        self.slot.setRange(0, 31)
        self.rack.setValue(int(self.g["rack"]))
        self.slot.setValue(int(self.g["slot"]))
        self.db = QSpinBox()
        self.db.setRange(1, 65535)
        self.db.setValue(int(self.g["db"]))
        self.db.setStyleSheet("font-weight: bold;")
        for t, w in (("IP", self.ip), ("Port", self.port),
                     ("Rack", self.rack), ("Slot", self.slot),
                     ("DB number", self.db)):
            r.addWidget(QLabel(t))
            r.addWidget(w)
        self.poll = QSpinBox()
        self.poll.setRange(5, 1000)
        self.poll.setSuffix(" ms")
        self.poll.setValue(int(self.g["poll_ms"]))
        r.addWidget(QLabel("read every"))
        r.addWidget(self.poll)
        r.addStretch()
        self.b_on = U.styled_btn(self, "", self.toggle, color="#2f9e44")
        r.addWidget(self.b_on)
        v1.addLayout(r)
        r = QHBoxLayout()
        h = self.g["heartbeat"]
        self.c_hb = QCheckBox("Heartbeat   DBW")
        self.c_hb.setChecked(bool(h["on"]))
        self.hb = _small(h["word"])
        self.hb_s, self.hb_max = QDoubleSpinBox(), QSpinBox()
        self.hb_s.setRange(0.1, 60)
        self.hb_s.setSingleStep(0.1)
        self.hb_s.setDecimals(1)
        self.hb_s.setSuffix(" s")
        self.hb_s.setValue(float(h["period_s"]))
        self.hb_max.setRange(1, 32767)
        self.hb_max.setValue(int(h["max"]))
        self.c_cam = QCheckBox("only with camera")
        self.c_cam.setChecked(bool(h["only_camera_ok"]))
        self.mw = _small(self.g["model_word"], hint="none")
        for w in (self.c_hb, self.hb, QLabel("every"), self.hb_s,
                  QLabel("counts 1 to"), self.hb_max, self.c_cam,
                  QLabel("   Model select   DBW"), self.mw):
            r.addWidget(w)
        r.addStretch()
        self.b_sim = U.styled_btn(self, "Start PLC simulator",
                                  self.start_sim, color="#845ef7")
        r.addWidget(self.b_sim)
        v1.addLayout(r)
        self.state = QLabel("")
        v1.addWidget(self.state)
        root.addWidget(b1)

        # ------------------------------------------------ 2 this model
        r = QHBoxLayout()
        q = QLabel(f"2   Model '{head}'   is number")
        q.setStyleSheet("font-weight: bold;")
        r.addWidget(q)
        self.no = _small(self.cfg["number"])
        r.addWidget(self.no)
        self.c_clear = QCheckBox("write 0 into the old results when a test "
                                 "starts")
        self.c_clear.setChecked(bool(self.cfg["clear"]))
        r.addWidget(self.c_clear)
        r.addStretch()
        r.addWidget(U.styled_btn(self, "Add rows for all scenes",
                                 self.suggest, color="#44444e"))
        r.addWidget(U.styled_btn(self, "Copy from model", self.copy_from,
                                 color="#44444e"))
        self.b_old = U.styled_btn(self, "Take over old PLC settings",
                                  self.take_over, color="#f59f00")
        self.b_old.setVisible(app.engine.protocol == "siemens_s7")
        r.addWidget(self.b_old)
        root.addLayout(r)
        split = QSplitter(Qt.Orientation.Vertical)
        self.tt = self._table(self.T_COLS, 7)
        self.rt = self._table(self.R_COLS, 0)
        for title, tab, fn in (("TRIGGERS   the PLC writes, the PC starts",
                                self.tt, self.add_trigger),
                               ("RECEIVERS   the PC writes, the PLC reads",
                                self.rt, self.add_receiver)):
            w = QWidget()
            v = QVBoxLayout(w)
            v.setContentsMargins(0, 0, 0, 0)
            hr = QHBoxLayout()
            t = QLabel(title)
            t.setStyleSheet("font-weight: bold;")
            hr.addWidget(t)
            hr.addStretch()
            hr.addWidget(U.styled_btn(self, "+ Add", lambda f=fn: f(),
                                      color="#2563c9"))
            v.addLayout(hr)
            v.addWidget(tab)
            split.addWidget(w)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        split.addWidget(self.log)
        split.setSizes([210, 340, 110])
        root.addWidget(split, 1)
        self.msg = QLabel("An empty OK or NG box = nothing is sent for it.")
        self.msg.setWordWrap(True)
        r = QHBoxLayout()
        r.addWidget(self.msg, 1)
        r.addWidget(U.styled_btn(self, "Close", self.close, color="#44444e"))
        r.addWidget(U.styled_btn(self, "Save", self.save, color="#2f9e44"))
        root.addLayout(r)
        self._fill()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(200)
        self._tick()

    def _table(self, cols, stretch):
        t = QTableWidget(0, len(cols))
        t.setHorizontalHeaderLabels(cols)
        t.verticalHeader().setVisible(False)
        t.verticalHeader().setDefaultSectionSize(38)
        t.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        hh = t.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(stretch, QHeaderView.ResizeMode.Stretch)
        return t

    # ------------------------------------------------------------ rows
    def _type(self, cur):
        c = QComboBox()
        for k, n in ps.TYPES:
            c.addItem(n, k)
        c.setCurrentIndex(max(0, c.findData(cur)))
        c.setFixedWidth(92)
        return c

    def _fill(self):
        self.no.setText(str(self.cfg["number"]))
        for t, rows in ((self.tt, self.trows), (self.rt, self.rrows)):
            t.setRowCount(0)
            rows.clear()
        for t in self.cfg["triggers"]:
            self.add_trigger(t)
        for r in self.cfg["receivers"]:
            self.add_receiver(r)

    def _place(self, table, rows, w, cells):
        i = table.rowCount()
        table.insertRow(i)
        for c, x in enumerate(cells):
            table.setCellWidget(i, c, x)
        rows.append(w)

    def _drop(self, table, rows, w):
        i = rows.index(w)
        table.removeRow(i)
        del rows[i]

    def add_trigger(self, t=None):
        t = copy.deepcopy(t or ps.TRIGGER)
        w = {"scenes": list(t["scenes"])}
        w["type"], w["word"] = self._type(t["type"]), _small(t["word"])
        w["value"] = _small(t["value"])
        do = w["do"] = QComboBox()
        do.addItem("all scenes", "all")
        for s in self.struct:
            do.addItem(f"scene {s}", ("one", s))
        do.addItem("several scenes ...", "many")
        do.addItem("read the QR with the camera", "qr")
        if t["do"] in ("all", "qr"):
            do.setCurrentIndex(do.findData(t["do"]))
        elif len(t["scenes"]) == 1 and t["scenes"][0] in self.struct:
            do.setCurrentText(f"scene {t['scenes'][0]}")
        elif t["scenes"]:
            self._many(w, do)
        elif self.struct:
            used = {s for o in self.trows for s in self._t(o)["scenes"]}
            free = [s for s in self.struct if s not in used]
            do.setCurrentText(f"scene {(free or list(self.struct))[0]}")
        do.setMinimumWidth(190)
        do.activated.connect(lambda _i: self._do_changed(w))
        w["ack_type"] = self._type(t["ack_type"])
        w["ack_word"] = _small(t["ack_word"], hint="none")
        w["ack_value"] = _small(t["ack_value"])
        w["ack_off"] = QCheckBox()
        w["ack_off"].setToolTip("Write 0 into the ACK word when the PLC "
                                "takes the trigger back")
        w["ack_off"].setChecked(bool(t["ack_off"]))
        w["now"] = QLabel("-")
        self._place(self.tt, self.trows, w, [
            _box(w["type"], w["word"]), _box(w["value"]), do,
            _box(w["ack_type"], w["ack_word"]), _box(w["ack_value"]),
            _box(w["ack_off"]), _box(w["now"]),
            _box(_btn("Simulate", lambda: self.simulate(w),
                      "Start it as if the PLC had written the value"),
                 _btn("X", lambda: self._drop(self.tt, self.trows, w),
                      "Remove"))])

    def _many(self, w, do):
        i = do.findData("many")
        do.setItemText(i, "scenes " + " + ".join(w["scenes"])
                       if w["scenes"] else "several scenes ...")
        do.setCurrentIndex(i)

    def _do_changed(self, w):
        if w["do"].currentData() == "many":
            got = _pick(self, "Scenes, tested one after the other",
                        list(self.struct), w["scenes"])
            if got is not None:
                w["scenes"] = got
            self._many(w, w["do"])

    def _t(self, w):
        d = w["do"].currentData()
        return {"type": w["type"].currentData(),
                "word": w["word"].text().strip(),
                "value": w["value"].text().strip(),
                "do": d if d in ("all", "qr") else "scenes",
                "scenes": [d[1]] if isinstance(d, tuple) else
                list(w["scenes"]) if d == "many" else [],
                "ack_type": w["ack_type"].currentData(),
                "ack_word": w["ack_word"].text().strip(),
                "ack_value": w["ack_value"].text().strip(),
                "ack_off": w["ack_off"].isChecked()}

    def add_receiver(self, r=None):
        r = copy.deepcopy(r or dict(ps.RECEIVER, scene=next(
            iter(self.struct), "")))
        w = {"group": list(r["areas"])}
        k = w["kind"] = QComboBox()
        for s in self.struct:
            k.addItem(f"result of scene {s}", ("scene", s))
        for a in self.areas:
            k.addItem(f"result of area {a}", ("area", a))
        k.addItem("result of a group of areas ...", ("group",))
        k.addItem("result of the model (all scenes)", ("model",))
        for a in self.areas:
            k.addItem(f"text read by area {a}", ("text", a))
        k.addItem("part barcode / QR text", ("barcode",))
        k.addItem("QR read OK / NG", ("qr",))
        k.addItem("MES upload failed (instead of the results)",
                  ("mes_fail",))
        k.addItem("number of the open model", ("model_no",))
        want = {"scene": ("scene", r["scene"]),
                "text": ("text", (r["areas"] or [""])[0])}.get(
                    r["kind"], (r["kind"],))
        if r["kind"] == "areas":
            want = ("area", r["areas"][0]) if len(r["areas"]) == 1 \
                else ("group",)
        at = next((i for i in range(k.count()) if k.itemData(i) == want), -1)
        if at < 0:                       # its scene / area was deleted
            k.addItem(f"MISSING: {ps.label(r)}", ("missing", r))
            at = k.count() - 1
        k.setCurrentIndex(at)
        if want == ("group",):
            self._group_text(w)
        k.activated.connect(lambda _i: self._kind_changed(w, True))
        start, _, size = str(r["word"]).partition(".")
        text = ps.is_text(r)
        w["type"] = self._type(r["type"])
        w["word"] = _small(start if text else r["word"])
        w["str"] = QLabel("STRING")
        n = w["len"] = QSpinBox()
        n.setRange(1, 254)
        n.setValue(int(size) if text and size.isdigit() else 254)
        n.setToolTip("Length of the text in the DB: STRING[50] = 50")
        w["ok"], w["ng"] = _small(r["ok"]), _small(r["ng"])
        o = w["only_if"] = QComboBox()
        o.setMinimumWidth(130)
        o.addItem("always send", "")
        for a in self.areas:
            o.addItem(a, a)
        if r["only_if"] and r["only_if"] not in self.areas:
            o.addItem(f"MISSING: {r['only_if']}", r["only_if"])
        o.setCurrentIndex(max(0, o.findData(r["only_if"])))
        w["now"] = QLabel("-")
        w["now"].setMaximumWidth(150)
        self._place(self.rt, self.rrows, w, [
            k, _box(w["type"], w["str"], w["word"], w["len"]), _box(w["ok"]),
            _box(w["ng"]), o, _box(w["now"]),
            _box(_btn("OK", lambda: self.write(w, "ok"),
                      "Write the OK value now"),
                 _btn("NG", lambda: self.write(w, "ng"),
                      "Write the NG value now"),
                 _btn("0", lambda: self.write(w, None), "Write 0 now"),
                 _btn("X", lambda: self._drop(self.rt, self.rrows, w),
                      "Remove"))])
        self._kind_changed(w, False)

    def _group_text(self, w):
        i = next(i for i in range(w["kind"].count())
                 if w["kind"].itemData(i) == ("group",))
        w["kind"].setItemText(i, "group:  " + " + ".join(w["group"])
                              if w["group"] else
                              "result of a group of areas ...")

    def _kind_changed(self, w, ask):
        k = w["kind"].currentData()[0]
        if k == "group" and ask:
            got = _pick(self, "All of these must be OK", self.areas,
                        w["group"])
            if got is not None:
                w["group"] = got
            self._group_text(w)
        text = k in ("text", "barcode")
        w["str"].setVisible(text)
        w["len"].setVisible(text)
        w["type"].setVisible(not text)
        w["ok"].setVisible(not text and k != "model_no")
        w["ng"].setVisible(k not in ("text", "barcode", "model_no",
                                     "mes_fail"))
        w["only_if"].setVisible(k in ("scene", "area", "group", "model"))

    def _r(self, w):
        d = w["kind"].currentData()
        out = {"type": w["type"].currentData(),
               "word": w["word"].text().strip(), "kind": d[0], "scene": "",
               "areas": [], "ok": w["ok"].text().strip(),
               "ng": w["ng"].text().strip(),
               "only_if": w["only_if"].currentData() or ""}
        if d[0] == "missing":
            out.update({k: d[1][k] for k in ("kind", "scene", "areas")})
        elif d[0] == "scene":
            out["scene"] = d[1]
        elif d[0] in ("area", "text"):
            out.update(kind="areas" if d[0] == "area" else "text",
                       areas=[d[1]])
        elif d[0] == "group":
            out.update(kind="areas", areas=list(w["group"]))
        if d[0] == "mes_fail":
            out["ng"] = ""
        if ps.is_text(out) and out["word"] and w["len"].value() != 254:
            out["word"] += f".{w['len'].value()}"
        if d[0] not in ("scene", "area", "group", "model", "missing"):
            out["only_if"] = ""
        return out

    # ------------------------------------------------------------ read / save
    def _read(self):
        g = copy.deepcopy(self.g)
        port = self.port.text().strip()
        g.update(ip=self.ip.text().strip(),
                 port=int(port) if port.isdigit() else 0,
                 rack=self.rack.value(), slot=self.slot.value(),
                 db=self.db.value(), poll_ms=self.poll.value(),
                 model_word=self.mw.text().strip())
        g["heartbeat"].update(on=self.c_hb.isChecked(),
                              word=self.hb.text().strip(),
                              period_s=round(self.hb_s.value(), 1),
                              max=self.hb_max.value(),
                              only_camera_ok=self.c_cam.isChecked())
        return g, {"number": self.no.text().strip(),
                   "clear": self.c_clear.isChecked(),
                   "triggers": [self._t(w) for w in self.trows],
                   "receivers": [self._r(w) for w in self.rrows]}

    def _say(self, text, ok=None):
        self.msg.setStyleSheet("" if ok is None else
                               f"color: {self.U.C_OK if ok else '#ff8787'};")
        self.msg.setText(text)

    def save(self):
        g, cfg = self._read()
        others = {h: self.plc.model(h) for h in self.app.heads.list_heads()
                  if h != self.head and os.path.isfile(ps.model_file(
                      self.app.heads._head_dir(h)))}
        bad = ps.problems(g, self.head, cfg, others, self.struct)
        if not g["ip"]:
            bad.insert(0, "The IP address is missing")
        if not 1 <= g["port"] <= 65535:
            bad.insert(0, "The port is not a number from 1 to 65535")
        if bad:
            self._say("Not saved:  " + "\n".join(bad[:4])
                      + (f"\n... and {len(bad) - 4} more"
                         if len(bad) > 4 else ""), False)
            return False
        g["enabled"] = self.plc.g.get("enabled", False)
        try:
            ps.save_model(self.app.heads._head_dir(self.head), cfg)
            ps.save_global(self.plc.dir, g)
        except OSError as e:
            self._say(f"Not saved: {e}", False)
            return False
        self.cfg, self.g = cfg, g
        self.plc.restart()
        self._say("Saved.", True)
        return True

    def toggle(self):
        if self.plc.enabled:
            self.plc.set_enabled(False)
        elif self.save() and not self.plc.set_enabled(True):
            self._say("The old PLC mode is still on - press 'Take over old "
                      "PLC settings'.", False)
        self._tick()

    def suggest(self):
        g, cfg = self._read()
        self.cfg = ps.suggest(g, self.struct, cfg)
        self._fill()
        self._say("Rows added on free words. Change the numbers to the ones "
                  "of your PLC, then Save.")

    def copy_from(self):
        names = [h for h in self.app.heads.list_heads() if h != self.head
                 and os.path.isfile(ps.model_file(
                     self.app.heads._head_dir(h)))]
        if not names:
            self._say("No other model has PLC signals yet.", False)
            return
        d = QDialog(self)
        d.setWindowTitle("Copy the signals of model")
        d.setStyleSheet(self.styleSheet())
        lay = QVBoxLayout(d)
        c = QComboBox()
        c.addItems(names)
        lay.addWidget(c)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        lay.addWidget(bb)
        if d.exec() == QDialog.DialogCode.Accepted:
            self.copy_rows(c.currentText())

    def copy_rows(self, src):
        self.cfg, lost = ps.copy_model(
            self.plc.model(src), {s: list(a) for s, a in
                                  self.app.heads.structure(src).items()},
            self.struct)
        self._fill()
        self._say(f"Copied from '{src}'. Type the number of this model, then "
                  "Save." + (f"  Left out: {', '.join(lost)}" if lost
                             else ""), not lost)
        self.no.setFocus()

    def take_over(self):
        if not self.U.Message.confirm(
                self, "Take over the old PLC settings?",
                "The PLC signals of ALL models move from the socket page to "
                "this window. The socket page goes back to text messages. "
                "A copy of every old file is kept (.before_plc)."):
            return
        lines = ps.take_over(self.app, self.U.CommConfig)
        self.g, self.cfg = copy.deepcopy(self.plc.g), \
            self.plc.model(self.head)
        self.U.Message.info(self, "TAKEN OVER", "\n".join(lines))
        parent, head = self.parent(), self.head
        self.close()
        PlcWindow(parent, self.U, self.app, head).show()

    # ------------------------------------------------------------ test
    def simulate(self, w):
        if not self._same():
            return
        try:
            self.plc.simulate(self._t(w))
        except ValueError as e:
            self._say(str(e), False)

    def _same(self):
        g, cfg = self._read()
        g["enabled"] = self.g.get("enabled", False)
        if cfg != self.cfg or g != self.g:
            self._say("Save first, then test.", False)
            return False
        return True

    def write(self, w, which):
        if not self.plc.online():
            self._say("The PLC is not connected.", False)
            return
        r = self._r(w)
        try:
            a = ps.address(self.db.value(), ps.r_type(r), r["word"])
            if ps.is_text(r):
                v = "" if which is None else f"TEST-{which.upper()}-123"
            else:
                v = 0 if which is None else ps.number(a, r[which])
            if v is None:
                self._say("This box is empty: nothing is written.", False)
                return
            self.plc.test_write(a, v)
        except ValueError as e:
            self._say(str(e), False)

    def start_sim(self):
        """The simulator as its own program; the PLC address is switched to
        it only in the boxes (Save uses it)."""
        if self.sim is not None and self.sim.poll() is None:
            self._say("The simulator is open already.")
            return
        here = os.path.dirname(os.path.abspath(__file__))
        self.sim = subprocess.Popen(
            [sys.executable, os.path.join(here, "plc_sim.py"), "--port",
             str(SIM_PORT), "--models", os.path.abspath(self.plc.dir)])
        real = f"{self.ip.text()}:{self.port.text()}"
        self.ip.setText(SIM_IP)
        self.port.setText(str(SIM_PORT))
        self._say("Simulator started. IP and port now point to it: press "
                  f"Save, then switch the PLC ON. Real PLC before: {real}",
                  True)

    # ------------------------------------------------------------ live
    def _tick(self):
        p, U = self.plc, self.U
        self.b_on.setText("Switch PLC OFF" if p.enabled else "Switch PLC ON")
        sim = str(p.g["ip"]).startswith(("127.", "localhost"))
        self.state.setText(p.status_text() + (
            "   -   THIS IS THE SIMULATOR, not the real PLC" if sim and
            p.enabled else ""))
        self.state.setStyleSheet("color: " + (
            U.C_MUTED if not p.enabled else "#ff8787" if not p.connected
            else U.C_WARN if sim else U.C_OK) + "; font-weight: bold;")
        want = []
        for rows, get, typ in ((self.trows, self._t, lambda r: r["type"]),
                               (self.rrows, self._r, ps.r_type)):
            for w in rows:
                txt = "-"
                try:
                    r = get(w)
                    a = ps.address(p.g["db"], typ(r), r["word"])
                    want.append(a)
                    if p.online() and a.key in p.values:
                        v = p.values[a.key]
                        txt = repr(v) if a.kind == "S" else str(int(v))
                except ValueError:
                    pass
                if w["now"].text() != txt:
                    w["now"].setText(txt)
        p.watch = want
        new = p.log.since(self._log_seq)
        if new:
            self._log_seq = new[-1][0]
            self.log.appendPlainText("\n".join(t for _, t in new[-300:]))

    def done(self, r):
        self.timer.stop()
        self.plc.watch = []
        super().done(r)

    def closeEvent(self, e):
        self.timer.stop()
        self.plc.watch = []
        e.accept()
