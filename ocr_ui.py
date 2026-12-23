"""
ocr_ui.py  -  settings window of an OCR area (opened from the scene builder,
"OCR settings" in STEP 3).

The look comes from the main program: the caller passes its own module as
`U` (styled_btn, btn_row, colours), so nothing here imports
ui_pyqt6_improved.

    dlg = OcrDialog(parent, U, area_cfg.get("ocr"), grab=lambda: region)
    if dlg.exec() == QDialog.DialogCode.Accepted:
        area_cfg["ocr"] = dlg.result_cfg
"""
import cv2
import numpy as np

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QGridLayout,
                             QLabel, QComboBox, QCheckBox, QLineEdit,
                             QSpinBox, QTableWidget,
                             QHeaderView, QGroupBox, QWidget, QScrollArea,
                             QApplication, QFrame)

import ocr_area as oa
import ocr_engine as oe
import ocr_rules as orl


def _qss(U):
    return (f"QDialog {{ background: {U.C_BG}; }}"
            f"QLabel {{ color: {U.C_TEXT}; font-size: 10pt; }}"
            f"QGroupBox {{ color: {U.C_MUTED}; border: 1px solid {U.C_LINE};"
            " border-radius: 8px; margin-top: 10px; padding: 8px;"
            " font-weight: bold; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; }"
            f"QCheckBox {{ color: {U.C_TEXT}; font-size: 10pt; }}"
            f"QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{"
            f" color: {U.C_TEXT}; background: {U.C_FIELD};"
            f" border: 1px solid {U.C_LINE}; border-radius: 6px;"
            " padding: 4px 6px; font-size: 10pt; }"
            f"QComboBox QAbstractItemView {{ color: {U.C_TEXT};"
            f" background: {U.C_PANEL}; }}"
            f"QTableWidget {{ color: {U.C_TEXT}; background: {U.C_FIELD};"
            f" gridline-color: {U.C_LINE}; font-size: 10pt; }}"
            f"QHeaderView {{ background: {U.C_PANEL}; }}"
            f"QHeaderView::section {{ color: {U.C_MUTED};"
            f" background: {U.C_PANEL}; border: 1px solid {U.C_LINE};"
            " padding: 4px; }"
            "QScrollArea { border: none; background: transparent; }")


def _hint(text):
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet("color: #9aa3d0; font-size: 9pt;")
    return lab


def _say(lab, text, ok=None):
    col = {True: "#10b981", False: "#f43f5e"}.get(ok, "#c8c8d0")
    lab.setStyleSheet(f"color: {col}; font-size: 10pt; font-weight: bold;")
    lab.setText(text)


def _combo(items, current):
    c = QComboBox()
    for key, label in items:
        c.addItem(label, key)
    i = c.findData(current)
    c.setCurrentIndex(max(0, i))
    return c


def _pixmap(img, max_w, max_h):
    if img is None or not getattr(img, "size", 0):
        return QPixmap()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    s = min(max_w / w, max_h / h, 4.0)
    if s != 1.0:
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))),
                         interpolation=cv2.INTER_AREA if s < 1
                         else cv2.INTER_NEAREST)
    rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    q = QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1],
               QImage.Format.Format_RGB888)
    return QPixmap.fromImage(q.copy())


class OcrDialog(QDialog):
    """Reading settings, OK / NG checks and client output of ONE OCR area.
    grab(): the area's region as it looks NOW (BGR) or None."""

    def __init__(self, parent, U, ocfg=None, grab=None, title="",
                 earlier_text=None):
        super().__init__(parent)
        self.U, self._grab = U, grab
        self.cfg = oa.area_defaults(ocfg)
        self.samples = []
        self.result_cfg = None
        self.setWindowTitle(f"Text reading (OCR){' - ' + title if title else ''}")
        self.setStyleSheet(_qss(U))
        self.resize(1320, 800)
        root = QHBoxLayout(self)

        # ---------------------------------------------------------- left
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        left = QWidget()
        left.setObjectName("ocrleft")
        left.setStyleSheet(f"QWidget#ocrleft {{ background: {U.C_BG}; }}")
        scroll.viewport().setStyleSheet(f"background: {U.C_BG};")
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 6, 0)
        scroll.setWidget(left)
        root.addWidget(scroll, 5)

        rd = self.cfg["read"]
        box = QGroupBox(" 1   HOW TO READ ")
        g = QGridLayout(box)
        self.cmb_level = QComboBox()
        for lv, lbl, _d in oe.LEVELS:
            self.cmb_level.addItem(lbl, lv)
        self.cmb_level.setCurrentIndex(rd["level"] - 1)
        self.lbl_level = _hint("")
        self.cmb_type = _combo(oe.TEXT_TYPES, rd["text_type"])
        self.cmb_rot = _combo(oe.ROTATIONS, rd["rotation"])
        self.cmb_pol = _combo(oe.POLARITIES, rd["polarity"])
        self.cmb_cs = _combo([("latin", "A-Z, 0-9 and symbols"),
                              ("all", "Any language")], rd["charset"])
        self.ed_allowed = QLineEdit(rd["allowed"])
        self.ed_allowed.setPlaceholderText("empty = all of the above")
        self.ed_mask = QLineEdit(rd["mask"])
        self.ed_mask.setPlaceholderText("e.g.  AAA-9999   (A letter, 9 digit,"
                                        " X either, ? any; lines with |)")
        self.chk_multi = QCheckBox("Read every line (off = only the biggest)")
        self.chk_multi.setChecked(rd["multi_line"])
        self.spn_minh = QSpinBox()
        self.spn_minh.setRange(0, 500)
        self.spn_minh.setSuffix(" px")
        self.spn_minh.setValue(int(rd["min_char_h"]))
        self.cmb_up = _combo([(0.0, "Automatic"), (1.0, "No"), (1.5, "1.5 x"),
                              (2.0, "2 x"), (3.0, "3 x")],
                             float(rd["upscale"]))
        rows = [("Level", self.cmb_level), ("", self.lbl_level),
                ("Text type", self.cmb_type), ("Turned", self.cmb_rot),
                ("Text colour", self.cmb_pol), ("Characters", self.cmb_cs),
                ("Only these characters", self.ed_allowed),
                ("Format", self.ed_mask), ("", self.chk_multi),
                ("Ignore text lower than", self.spn_minh),
                ("Enlarge small text", self.cmb_up)]
        for i, (lbl, w) in enumerate(rows):
            if lbl:
                g.addWidget(QLabel(lbl), i, 0)
            g.addWidget(w, i, 1)
        g.setColumnStretch(1, 1)
        g.addWidget(_hint(
            "Format fixes typical mix-ups (O/0, I/1, S/5, B/8) where only a "
            "digit or only a letter can be, and is also an OK/NG check."),
            len(rows), 0, 1, 2)
        ll.addWidget(box)

        ru = self.cfg["rules"]
        box2 = QGroupBox(" 2   WHEN IS IT OK? ")
        v2 = QVBoxLayout(box2)
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Every character at least"))
        self.spn_conf = QSpinBox()
        self.spn_conf.setRange(0, 100)
        self.spn_conf.setSuffix(" % sure")
        self.spn_conf.setValue(int(round(100 * ru["min_conf"])))
        r1.addWidget(self.spn_conf)
        r1.addStretch()
        v2.addLayout(r1)
        self.chk_must = QCheckBox("Nothing read = NG")
        self.chk_must.setChecked(ru["must_read"])
        self.chk_case = QCheckBox("Ignore upper / lower case")
        self.chk_case.setChecked(ru["ignore_case"])
        self.chk_space = QCheckBox("Ignore spaces")
        self.chk_space.setChecked(ru["ignore_spaces"])
        r2 = QHBoxLayout()
        for w in (self.chk_must, self.chk_case, self.chk_space):
            r2.addWidget(w)
        r2.addStretch()
        v2.addLayout(r2)
        v2.addWidget(_hint("All checks must pass. Line 0 = the whole text. "
                           "A value may use {barcode}, {barcode[3:10]} "
                           "(3rd to 10th character), {part}, {serial}, "
                           "{today:DDMMYY}."))
        self.tbl = QTableWidget(0, 6)
        self.tbl.setHorizontalHeaderLabels(["Check", "Value", "Line",
                                            "From char", "Date must be",
                                            "Days"])
        hh = self.tbl.horizontalHeader()
        for c, wid in enumerate([150, 0, 52, 72, 170, 66]):
            if wid:
                hh.setSectionResizeMode(c, QHeaderView.ResizeMode.Fixed)
                self.tbl.setColumnWidth(c, wid)
            else:
                hh.setSectionResizeMode(c, QHeaderView.ResizeMode.Stretch)
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.verticalHeader().setDefaultSectionSize(38)
        self.tbl.setMinimumHeight(170)
        v2.addWidget(self.tbl)
        for c in ru["checks"]:
            self._add_check(c)
        v2.addWidget(U.btn_row([
            U.styled_btn(self, "Add check", lambda: self._add_check(),
                         color="#44444e"),
            U.styled_btn(self, "Remove check", self._del_check,
                         color="#e03131")]))
        ll.addWidget(box2)

        out = self.cfg["output"]
        box3 = QGroupBox(" 3   SEND THE TEXT TO THE CLIENT ")
        g3 = QGridLayout(box3)
        self.chk_send = QCheckBox("Send the text to the client")
        self.chk_send.setChecked(out["send"])
        self.ed_prefix = QLineEdit(out["prefix"])
        self.ed_prefix.setPlaceholderText("e.g.  OCR1=")
        self.ed_sep = QLineEdit(out["line_sep"])
        self.ed_noread = QLineEdit(out["noread"])
        self.chk_ng = QCheckBox("Also when NG")
        self.chk_ng.setChecked(out["send_on_ng"])
        self.chk_res = QCheckBox("Add ;OK / ;NG at the end")
        self.chk_res.setChecked(out["add_result"])
        self.cmb_order = _combo(orl.ORDER, out["order"])
        g3.addWidget(self.chk_send, 0, 0, 1, 2)
        for i, (lbl, w) in enumerate([("Prefix", self.ed_prefix),
                                      ("Between lines", self.ed_sep),
                                      ("Nothing read", self.ed_noread),
                                      ("When", self.cmb_order)], 1):
            g3.addWidget(QLabel(lbl), i, 0)
            g3.addWidget(w, i, 1)
        g3.addWidget(self.chk_ng, 5, 0)
        g3.addWidget(self.chk_res, 5, 1)
        self.lbl_out = _hint("")
        g3.addWidget(self.lbl_out, 6, 0, 1, 2)
        g3.setColumnStretch(1, 1)
        ll.addWidget(box3)
        ll.addStretch()

        # ---------------------------------------------------------- right
        right = QVBoxLayout()
        root.addLayout(right, 3)
        self.lbl_dev = _hint(f"OCR runs on: {oe.device_label()}")
        right.addWidget(self.lbl_dev)
        self.pic = QLabel("Press Test to read the area as it is now.")
        self.pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pic.setMinimumSize(420, 300)
        self.pic.setStyleSheet(f"background: {U.C_FIELD}; border: 1px solid"
                               f" {U.C_LINE}; border-radius: 8px;"
                               f" color: {U.C_MUTED};")
        right.addWidget(self.pic, 1)
        r3 = QHBoxLayout()
        r3.addWidget(QLabel("Test barcode"))
        self.ed_bc = QLineEdit()
        self.ed_bc.setPlaceholderText("for {barcode} / {part} in checks")
        r3.addWidget(self.ed_bc, 1)
        right.addLayout(r3)
        self.b_test = U.styled_btn(self, "Test", self._test, color="#f59f00")
        self.b_add = U.styled_btn(self, "Keep as sample", self._add_sample,
                                  color="#44444e")
        self.b_sugg = U.styled_btn(self, "Suggest level", self._suggest,
                                   color="#3b6ef5")
        for b in (self.b_test, self.b_add, self.b_sugg):
            b.setEnabled(grab is not None)
        right.addWidget(U.btn_row([self.b_test, self.b_add, self.b_sugg]))
        r4 = QHBoxLayout()
        r4.addWidget(QLabel("Right text"))
        self.ed_truth = QLineEdit()
        self.ed_truth.setPlaceholderText("optional: what the samples say "
                                         "(lines with |)")
        r4.addWidget(self.ed_truth, 1)
        right.addLayout(r4)
        self.lbl_samples = _hint("Samples: 0  (Suggest level uses the "
                                 "samples, or the picture now)")
        right.addWidget(self.lbl_samples)
        self.lbl_res = QLabel("")
        self.lbl_res.setWordWrap(True)
        self.lbl_res.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        right.addWidget(self.lbl_res)
        right.addWidget(U.btn_row([
            U.styled_btn(self, "Cancel", self.reject, color="#44444e"),
            U.styled_btn(self, "Save", self._save, color="#2f9e44")]))

        self.cmb_level.currentIndexChanged.connect(self._sync)
        self.chk_send.toggled.connect(self._sync)
        for w in (self.ed_prefix, self.ed_sep, self.ed_noread):
            w.textChanged.connect(self._sync)
        for w in (self.chk_ng, self.chk_res):
            w.toggled.connect(self._sync)
        self._last = None
        self._sync()

    # ---------------------------------------------------------- checks table
    def _add_check(self, c=None):
        c = orl.check_defaults(c or {"kind": "exact"})
        i = self.tbl.rowCount()
        self.tbl.insertRow(i)
        kind = _combo(orl.KINDS, c["kind"])
        self.tbl.setCellWidget(i, 0, kind)
        ed = QLineEdit(c["value"])
        self.tbl.setCellWidget(i, 1, ed)
        line = QSpinBox()
        line.setRange(0, 20)
        line.setValue(c["line"])
        self.tbl.setCellWidget(i, 2, line)
        pos = QSpinBox()
        pos.setRange(1, 200)
        pos.setValue(c["pos"])
        self.tbl.setCellWidget(i, 3, pos)
        when = _combo(orl.WHEN, c["when"])
        self.tbl.setCellWidget(i, 4, when)
        days = QSpinBox()
        days.setRange(0, 3650)
        days.setValue(c["days"])
        self.tbl.setCellWidget(i, 5, days)

        def sync(_=None, kind=kind, ed=ed, pos=pos, when=when, days=days):
            k = kind.currentData()
            pos.setEnabled(k == "position")
            when.setEnabled(k == "date")
            days.setEnabled(k == "date" and when.currentData() != "today"
                            and when.currentData() != "valid")
            ed.setPlaceholderText({
                "date": "date format, e.g. DD/MM/YY, YYDDD, WWYY",
                "mask": "e.g. AAA-9999", "length": "e.g. 10 or 8-12",
                "lines": "e.g. 2 or 1-3", "regex": r"e.g. ^LOT\d{4}$"}
                .get(k, "text (placeholders allowed)"))
        kind.currentIndexChanged.connect(sync)
        when.currentIndexChanged.connect(sync)
        sync()

    def _del_check(self):
        i = self.tbl.currentRow()
        if i < 0:
            i = self.tbl.rowCount() - 1
        if i >= 0:
            self.tbl.removeRow(i)

    def _checks(self):
        out = []
        for i in range(self.tbl.rowCount()):
            w = [self.tbl.cellWidget(i, c) for c in range(6)]
            c = {"kind": w[0].currentData(), "value": w[1].text().strip(),
                 "line": w[2].value(), "pos": w[3].value(),
                 "when": w[4].currentData(), "days": w[5].value()}
            if c["value"] or c["kind"] == "date":
                out.append(c)
        return out

    # ---------------------------------------------------------- form
    def current(self):
        return oa.area_defaults({
            "read": {"level": self.cmb_level.currentData(),
                     "text_type": self.cmb_type.currentData(),
                     "rotation": self.cmb_rot.currentData(),
                     "polarity": self.cmb_pol.currentData(),
                     "charset": self.cmb_cs.currentData(),
                     "allowed": self.ed_allowed.text(),
                     "mask": self.ed_mask.text().strip(),
                     "multi_line": self.chk_multi.isChecked(),
                     "min_char_h": self.spn_minh.value(),
                     "upscale": self.cmb_up.currentData()},
            "rules": {"checks": self._checks(),
                      "min_conf": self.spn_conf.value() / 100.0,
                      "must_read": self.chk_must.isChecked(),
                      "ignore_case": self.chk_case.isChecked(),
                      "ignore_spaces": self.chk_space.isChecked()},
            "output": {"send": self.chk_send.isChecked(),
                       "prefix": self.ed_prefix.text(),
                       "line_sep": self.ed_sep.text(),
                       "noread": self.ed_noread.text(),
                       "send_on_ng": self.chk_ng.isChecked(),
                       "add_result": self.chk_res.isChecked(),
                       "order": self.cmb_order.currentData()}})

    def _sync(self, *_):
        lv = self.cmb_level.currentData()
        self.lbl_level.setText(dict((k, d) for k, _l, d in oe.LEVELS)[lv])
        on = self.chk_send.isChecked()
        for w in (self.ed_prefix, self.ed_sep, self.ed_noread, self.chk_ng,
                  self.chk_res, self.cmb_order):
            w.setEnabled(on)
        if not on:
            self.lbl_out.setText("Nothing is sent - only OK / NG counts.")
            return
        out = self.current()["output"]
        lines = (self._last or {}).get("lines") or ["LOT A7K-2291",
                                                   "MFG 14/12/26"]
        ex = orl.client_message({"ok": True, "lines": lines}, out)
        ex_none = orl.client_message({"ok": False, "lines": []}, out)
        self.lbl_out.setText(f"Sent: {ex}\nNothing read: "
                             f"{ex_none if ex_none else '(nothing sent)'}")

    def _ctx(self):
        code = self.ed_bc.text().strip() or None
        part = None
        if code:
            try:
                import cycle_rules as cr
                part = cr.map_barcode(code, cr.load_map(
                    getattr(self, "head_dir", "") or "."))[0]
            except Exception:              # noqa: BLE001
                part = None
        return {"barcode": code, "part": part, "serial": code}

    # ---------------------------------------------------------- actions
    def _region(self):
        try:
            img = self._grab() if self._grab else None
        except Exception as e:             # noqa: BLE001
            _say(self.lbl_res, f"No picture: {e}", False)
            return None
        if img is None or not getattr(img, "size", 0):
            _say(self.lbl_res, "No picture of the area yet.", False)
            return None
        return img

    def _test(self):
        img = self._region()
        if img is None:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            cfg = self.current()
            res, jd = oa.read_region(img, cfg, self._ctx())
            e = oa.entry(res, jd, cfg)
        finally:
            QApplication.restoreOverrideCursor()
        self._last = e
        self.pic.setPixmap(_pixmap(oe.draw(img, res, jd["ok"]),
                                   self.pic.width() - 8,
                                   self.pic.height() - 8))
        lines = [f"{'OK' if e['ok'] else 'NG'}   "
                 + (" | ".join(e["lines"]) or "nothing read"),
                 f"Level {e['level']}  ·  {e['time_ms']:.0f} ms  ·  "
                 f"{e['device']}  ·  sure {100 * e['conf']:.0f}%"
                 + (f"  ·  {e['fixed']} fixed by the format"
                    if e["fixed"] else "")]
        if e["date"]:
            lines.append(f"date found: {e['date']}")
        lines += [f"NG: {w}" for w in e["why"]]
        if e["send"]:
            lines.append(f"to client: {e['send']}")
        if res.error:
            lines.append(f"error: {res.error}")
        _say(self.lbl_res, "\n".join(lines), e["ok"])
        self.lbl_dev.setText(f"OCR runs on: {oe.device_label()}")
        self._sync()

    def _add_sample(self):
        img = self._region()
        if img is None:
            return
        self.samples.append(img.copy())
        self.lbl_samples.setText(f"Samples: {len(self.samples)}  (change "
                                 "the part, then keep another)")

    def _suggest(self):
        imgs = self.samples or [self._region()]
        if imgs[0] is None:
            return
        truth = self.ed_truth.text().strip()
        expected = [truth.replace("|", "\n")] * len(imgs) if truth else None
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            cfg = self.current()["read"]
            rows, best = oe.suggest_level(
                imgs, cfg, expected, self.spn_conf.value() / 100.0)
        finally:
            QApplication.restoreOverrideCursor()
        if not rows:
            return
        txt = [f"Level {r['level']}: {r['correct']}/{r['total']} right, "
               f"avg {r['avg_ms']:.0f} ms (max {r['max_ms']:.0f} ms), "
               f"lowest sure {100 * r['min_conf']:.0f}%" for r in rows]
        if best:
            txt.insert(0, f"Suggested: Level {best} (the fastest that reads "
                          "every sample right)"
                       + ("" if expected else " - compared with what "
                          "Level 4 reads; type the Right text to be sure"))
            self.cmb_level.setCurrentIndex(best - 1)
        else:
            txt.insert(0, "No level read every sample right - check the "
                          "light, the focus, the text type or the format.")
        _say(self.lbl_res, "\n".join(txt), bool(best))

    def _save(self):
        cfg = self.current()
        for c in cfg["rules"]["checks"]:
            if c["kind"] == "regex":
                import re
                try:
                    re.compile(orl.fill(c["value"], {"barcode": "X",
                                                     "part": "X",
                                                     "serial": "X"})[0])
                except re.error as e:
                    _say(self.lbl_res, f"Pattern '{c['value']}' is not "
                                       f"valid: {e}", False)
                    return
            if c["kind"] == "date" and not c["value"]:
                _say(self.lbl_res, "A date check needs its format, e.g. "
                                   "DD/MM/YY", False)
                return
        self.result_cfg = cfg
        self.accept()
