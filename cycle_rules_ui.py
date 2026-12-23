"""
cycle_rules_ui.py  -  screens for cycle_rules.py (barcode -> part, part rules)

Opened from the scene builder (box "BARCODE & PART RULES"):
    BarcodeDialog   where this scene gets its barcode + the model's part list
    RulesDialog     per part, how each area of this scene is judged

The look comes from the main program: the caller passes its own module as
`U` (styled_btn, colours), so nothing here imports ui_pyqt6_improved.
"""
import cycle_rules as cr

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QGridLayout,
                             QLabel, QComboBox, QCheckBox, QLineEdit,
                             QSpinBox, QDoubleSpinBox, QTableWidget,
                             QTableWidgetItem, QHeaderView, QAbstractItemView,
                             QGroupBox, QWidget, QApplication)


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
            f"QTableCornerButton::section {{ background: {U.C_PANEL};"
            f" border: 1px solid {U.C_LINE}; }}"
            f"QHeaderView::section {{ color: {U.C_MUTED};"
            f" background: {U.C_PANEL}; border: 1px solid {U.C_LINE};"
            " padding: 4px; }")


def _hint(text):
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet("color: #9aa3d0; font-size: 9pt;")
    return lab


def _say(lab, text, ok=None):
    col = {True: "#10b981", False: "#f43f5e"}.get(ok, "#c8c8d0")
    lab.setStyleSheet(f"color: {col}; font-size: 10pt; font-weight: bold;")
    lab.setText(text)


# ============================================================ barcode dialog
class BarcodeDialog(QDialog):
    """Barcode source of ONE scene + the part list of the WHOLE model."""

    def __init__(self, parent, U, head_dir, scene_dir, scene):
        super().__init__(parent)
        self.U, self.head_dir, self.scene_dir = U, head_dir, scene_dir
        self.setWindowTitle(f"Barcode and part list - scene '{scene}'")
        self.setStyleSheet(_qss(U))
        self.resize(820, 640)
        self.rules = cr.load_rules(scene_dir)
        self.table_data = cr.load_map(head_dir)
        lay = QVBoxLayout(self)

        # -- where the barcode comes from ------------------------------------
        box = QGroupBox(" 1   WHERE DOES THIS SCENE GET ITS BARCODE? ")
        bl = QVBoxLayout(box)
        self.cmb_src = QComboBox()
        for key, label in cr.SOURCES:
            self.cmb_src.addItem(label, key)
        bc = self.rules["barcode"]
        self.cmb_src.setCurrentIndex(
            max(0, [k for k, _ in cr.SOURCES].index(bc["source"])))
        bl.addWidget(self.cmb_src)
        row = QHBoxLayout()
        self.chk_wait = QCheckBox("Wait limit for the handheld scanner")
        self.chk_wait.setChecked(bc["wait_limit"])
        self.spn_wait = QDoubleSpinBox()
        self.spn_wait.setRange(1, 600)
        self.spn_wait.setDecimals(0)
        self.spn_wait.setSuffix(" s")
        self.spn_wait.setValue(bc["wait_s"])
        row.addWidget(self.chk_wait)
        row.addStretch()
        row.addWidget(self.spn_wait)
        bl.addLayout(row)
        self.src_hint = _hint("")
        bl.addWidget(self.src_hint)
        lay.addWidget(box)

        # -- part list ---------------------------------------------------------
        box2 = QGroupBox(" 2   PART LIST  (barcode -> part name, whole model) ")
        pl = QVBoxLayout(box2)
        pl.addWidget(_hint("The first row that matches gives the part name. "
                           "'From' is only used for 'Characters at position' "
                           "(1 = first character)."))
        self.tbl = QTableWidget(0, 4)
        self.tbl.setHorizontalHeaderLabels(["Match", "Text", "From",
                                            "Part name"])
        hh = self.tbl.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.tbl.verticalHeader().setDefaultSectionSize(38)
        pl.addWidget(self.tbl)
        for r in self.table_data["rows"]:
            self._add_row(r)
        b_add = U.styled_btn(self, "Add row", lambda: self._add_row(),
                             color="#44444e")
        b_del = U.styled_btn(self, "Remove row", self._del_row,
                             color="#e03131")
        b_up = U.styled_btn(self, "Move up", lambda: self._move(-1),
                            color="#44444e")
        b_dn = U.styled_btn(self, "Move down", lambda: self._move(1),
                            color="#44444e")
        pl.addWidget(U.btn_row([b_add, b_del, b_up, b_dn]))
        g = QGridLayout()
        self.chk_case = QCheckBox("Ignore upper / lower case")
        self.chk_case.setChecked(self.table_data["ignore_case"])
        g.addWidget(self.chk_case, 0, 0, 1, 2)
        g.addWidget(QLabel("Barcode not in the list ->"), 1, 0)
        self.ed_default = QLineEdit(self.table_data["default_part"])
        self.ed_default.setPlaceholderText("empty = NG  (or type a part name)")
        g.addWidget(self.ed_default, 1, 1)
        g.addWidget(QLabel("Try a barcode:"), 2, 0)
        self.ed_try = QLineEdit()
        self.ed_try.setPlaceholderText("type or scan a barcode here")
        g.addWidget(self.ed_try, 2, 1)
        pl.addLayout(g)
        self.lbl_try = QLabel("")
        pl.addWidget(self.lbl_try)
        lay.addWidget(box2)

        self.lbl_msg = QLabel("")
        lay.addWidget(self.lbl_msg)
        b_cancel = U.styled_btn(self, "Cancel", self.reject, color="#44444e")
        b_save = U.styled_btn(self, "Save", self._save, color="#2f9e44")
        lay.addWidget(U.btn_row([b_cancel, b_save]))

        self.cmb_src.currentIndexChanged.connect(self._src_changed)
        self.chk_wait.toggled.connect(self._src_changed)
        self.ed_try.textChanged.connect(self._try)
        self.tbl.itemChanged.connect(lambda _i: self._try())
        self._src_changed()

    # -- rows -------------------------------------------------------------------
    def _add_row(self, r=None):
        r = r or {"match": "starts", "text": "", "from": 1, "part": ""}
        i = self.tbl.rowCount()
        self.tbl.insertRow(i)
        cmb = QComboBox()
        for key, label in cr.MATCH_KINDS:
            cmb.addItem(label, key)
        cmb.setCurrentIndex([k for k, _ in cr.MATCH_KINDS].index(r["match"]))
        cmb.currentIndexChanged.connect(lambda _i: self._try())
        self.tbl.setCellWidget(i, 0, cmb)
        self.tbl.setItem(i, 1, QTableWidgetItem(r["text"]))
        spn = QSpinBox()
        spn.setRange(1, 999)
        spn.setValue(int(r.get("from", 1) or 1))
        spn.valueChanged.connect(lambda _v: self._try())
        self.tbl.setCellWidget(i, 2, spn)
        self.tbl.setItem(i, 3, QTableWidgetItem(r["part"]))

    def _del_row(self):
        i = self.tbl.currentRow()
        if i >= 0:
            self.tbl.removeRow(i)
            self._try()

    def _move(self, d):
        i = self.tbl.currentRow()
        rows = self._rows(keep_empty=True)
        j = i + d
        if i < 0 or not 0 <= j < len(rows):
            return
        rows[i], rows[j] = rows[j], rows[i]
        self.tbl.setRowCount(0)
        for r in rows:
            self._add_row(r)
        self.tbl.setCurrentCell(j, 1)
        self._try()

    def _rows(self, keep_empty=False):
        out = []
        for i in range(self.tbl.rowCount()):
            txt = self.tbl.item(i, 1).text() if self.tbl.item(i, 1) else ""
            part = self.tbl.item(i, 3).text() if self.tbl.item(i, 3) else ""
            r = {"match": self.tbl.cellWidget(i, 0).currentData(),
                 "text": txt, "from": self.tbl.cellWidget(i, 2).value(),
                 "part": part.strip()}
            if keep_empty or txt or r["part"]:
                out.append(r)
        return out

    def _map(self):
        return {"rows": self._rows(), "ignore_case": self.chk_case.isChecked(),
                "default_part": self.ed_default.text().strip()}

    # -- live feedback ------------------------------------------------------------
    def _src_changed(self):
        src = self.cmb_src.currentData()
        self.chk_wait.setEnabled(src == "scanner")
        self.spn_wait.setEnabled(src == "scanner" and self.chk_wait.isChecked())
        self.src_hint.setText({
            "none": "This scene reads no barcode.  It can still use the part "
                    "name read by an earlier scene in its rules.",
            "camera": "The camera reads the code when the scene runs.  If "
                      "this scene has a QR region (step 5), only that region "
                      "is read, else the whole picture.",
            "scanner": "When the scene is triggered a scan box opens.  "
                       + ("No scan within the wait limit -> NG."
                          if self.chk_wait.isChecked() else
                          "It waits until the operator scans (Esc = cancel "
                          "-> NG)."),
            "serial": "The part serial scanned at the start of the cycle is "
                      "used - nothing extra to scan."}[src])

    def _try(self):
        code = self.ed_try.text().strip()
        if not code:
            self.lbl_try.setText("")
            return
        part, text = cr.map_barcode(code, self._map())
        _say(self.lbl_try, ("-> " if part else "NG: ") + text, part is not None)

    def _save(self):
        rows = self._rows()
        for n, r in enumerate(rows, 1):
            bad = cr.check_row(r)
            if bad:
                _say(self.lbl_msg, f"Row {n}: {bad}", False)
                return
        self.rules["barcode"] = {"source": self.cmb_src.currentData(),
                                 "wait_limit": self.chk_wait.isChecked(),
                                 "wait_s": self.spn_wait.value()}
        try:
            cr.save_map(self.head_dir, self._map())
            cr.save_rules(self.scene_dir, self.rules)
        except OSError as e:
            _say(self.lbl_msg, f"Could not save: {e}", False)
            return
        self.accept()


# ============================================================ one cell
class CellDialog(QDialog):
    """How ONE area is judged for ONE part."""

    def __init__(self, parent, U, part, area, cell, check):
        super().__init__(parent)
        self.check = check
        self.setWindowTitle("Rule for one area")
        self.setStyleSheet(_qss(U))
        self.resize(560, 330)
        lay = QVBoxLayout(self)
        who = "every part" if part == cr.ANY_PART else f"part '{part}'"
        lay.addWidget(QLabel(f"Area '{area}'  -  {who}"))
        cell = cell or {"want": "normal", "count": None, "cond": ""}
        self.cmb = QComboBox()
        for key, label in cr.WANTS:
            self.cmb.addItem(label, key)
        self.cmb.setCurrentIndex([k for k, _ in cr.WANTS].index(cell["want"]))
        lay.addWidget(self.cmb)
        row = QHBoxLayout()
        self.chk_cnt = QCheckBox("How many must be found")
        self.spn_cnt = QSpinBox()
        self.spn_cnt.setRange(0, 999)
        self.chk_cnt.setChecked(cell["count"] is not None)
        self.spn_cnt.setValue(cell["count"] or 0)
        row.addWidget(self.chk_cnt)
        row.addStretch()
        row.addWidget(self.spn_cnt)
        lay.addLayout(row)
        lay.addWidget(QLabel("Own condition (optional):"))
        self.ed = QLineEdit(cell["cond"])
        self.ed.setPlaceholderText(f"e.g.  {cr.ident(area)}.dist < 8")
        lay.addWidget(self.ed)
        lay.addWidget(_hint(
            f"Names: part, barcode, {cr.ident(area)}.ok .found .dist .score "
            ".parts.<name> .blobs .text (OCR) .label .sim (class), "
            "other areas, earlier "
            "scenes "  # OCR
            "(scene.area.ok).  Use and / or / not, == != < <= > >=, 'text'."))
        self.lbl = QLabel("")
        lay.addWidget(self.lbl)
        b_clear = U.styled_btn(self, "No rule", self._clear, color="#44444e")
        b_cancel = U.styled_btn(self, "Cancel", self.reject, color="#44444e")
        b_ok = U.styled_btn(self, "OK", self._ok, color="#2f9e44")
        lay.addWidget(U.btn_row([b_clear, b_cancel, b_ok]))
        self.cmb.currentIndexChanged.connect(self._sync)
        self.chk_cnt.toggled.connect(self._sync)
        self._sync()
        self.cell_out = cell

    def _sync(self):
        normal = self.cmb.currentData() == "normal"
        self.chk_cnt.setEnabled(normal)
        self.spn_cnt.setEnabled(normal and self.chk_cnt.isChecked())
        self.ed.setEnabled(normal)

    def _clear(self):
        self.cell_out = None
        self.accept()

    def _ok(self):
        want = self.cmb.currentData()
        cond = self.ed.text().strip() if want == "normal" else ""
        if cond:
            bad = self.check(cond)
            if bad:
                _say(self.lbl, f"Condition: {bad}", False)
                return
        self.cell_out = {"want": want,
                       "count": (self.spn_cnt.value() if want == "normal"
                                 and self.chk_cnt.isChecked() else None),
                       "cond": cond}
        if want == "normal" and self.cell_out["count"] is None and not cond:
            self.cell_out = None             # nothing extra = no rule
        self.accept()


def cell_text(cell):
    if not cell:
        return "normal"
    if cell["want"] == "ng":
        return "Must be NG"
    bits = []
    if cell["count"] is not None:
        bits.append(f"count = {cell['count']}")
    if cell["cond"]:
        bits.append(cell["cond"])
    return " and ".join(bits) or "normal"


# ============================================================ rules dialog
class RulesDialog(QDialog):
    """Rows = parts, columns = areas of this scene.  Empty cell = the area
    is judged normally.  Every area is always judged; the scene is OK only
    when all areas are OK."""

    def __init__(self, parent, U, head_dir, scene_dir, scene, areas,
                 earlier, test_run=None):
        super().__init__(parent)
        self.U, self.scene_dir, self.scene = U, scene_dir, scene
        self.areas, self.earlier, self.test_run = list(areas), earlier, test_run
        self.setWindowTitle(f"Part rules - scene '{scene}'")
        self.setStyleSheet(_qss(U))
        self.resize(940, 640)
        self.rules = cr.load_rules(scene_dir)
        self.map = cr.load_map(head_dir)
        self.cells = {p: dict(row) for p, row in self.rules["table"].items()}
        lay = QVBoxLayout(self)
        self.chk_on = QCheckBox("Use part rules in this scene")
        self.chk_on.setChecked(self.rules["enabled"])
        lay.addWidget(self.chk_on)
        lay.addWidget(_hint(
            "Every area is always checked.  An empty cell ('normal') judges "
            "the area as before.  A rule is checked TOGETHER with the area's "
            "own result.  The scene is OK only when ALL areas are OK.  "
            "Click a cell to change it."))
        self.parts = [cr.ANY_PART] + cr.parts_of(self.map)
        for p in self.cells:                       # parts no longer listed
            if p not in self.parts:
                self.parts.append(p)
        if len(self.parts) == 1:
            lay.addWidget(_hint("No part list yet: open 'Barcode and part "
                                "list' first.  Only the 'every part' row "
                                "can be used now."))
        self.tbl = QTableWidget(len(self.parts), len(self.areas))
        self.tbl.setHorizontalHeaderLabels(self.areas)
        self.tbl.setVerticalHeaderLabels(
            ["every part" if p == cr.ANY_PART else
             p + ("" if p in cr.parts_of(self.map) else "  (not in list)")
             for p in self.parts])
        self.tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self.tbl.verticalHeader().setDefaultSectionSize(40)
        self.tbl.cellClicked.connect(self._edit)
        lay.addWidget(self.tbl)
        self._fill()

        tb = QGroupBox(" TEST ON THE LIVE PICTURE ")
        tl = QHBoxLayout(tb)
        self.ed_code = QLineEdit()
        self.ed_code.setPlaceholderText("barcode to test with (or empty)")
        tl.addWidget(self.ed_code, 1)
        b_test = U.styled_btn(self, "Test", self._test, color="#3b6ef5")
        b_test.setEnabled(test_run is not None)
        tl.addWidget(b_test)
        lay.addWidget(tb)
        self.lbl_test = QLabel("")
        self.lbl_test.setWordWrap(True)
        self.lbl_test.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.lbl_test)

        b_cancel = U.styled_btn(self, "Cancel", self.reject, color="#44444e")
        b_save = U.styled_btn(self, "Save", self._save, color="#2f9e44")
        lay.addWidget(U.btn_row([b_cancel, b_save]))

    def _fill(self):
        for i, p in enumerate(self.parts):
            for j, a in enumerate(self.areas):
                cell = self.cells.get(p, {}).get(a)
                it = QTableWidgetItem(cell_text(cell))
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if cell:
                    it.setForeground(Qt.GlobalColor.yellow)
                self.tbl.setItem(i, j, it)

    def _check(self, cond):
        return cr.check_condition(cond, self.areas, self.earlier)

    def _edit(self, i, j):
        p, a = self.parts[i], self.areas[j]
        dlg = CellDialog(self, self.U, p, a, self.cells.get(p, {}).get(a),
                         self._check)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        row = self.cells.setdefault(p, {})
        if dlg.cell_out:
            row[a] = dlg.cell_out
        else:
            row.pop(a, None)
        self._fill()

    def _current(self):
        return {"enabled": self.chk_on.isChecked(),
                "barcode": self.rules["barcode"],
                "table": {p: r for p, r in self.cells.items() if r}}

    def _test(self):
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            found, err = self.test_run()
        finally:
            QApplication.restoreOverrideCursor()
        if found is None:
            _say(self.lbl_test, err or "Test not possible.", False)
            return
        cyc = cr.CycleData()
        code = self.ed_code.text().strip()
        if code:
            ok, part, text = cr.judge_barcode(code, self.map)
            cyc.set_barcode("test", code, part, text)
        rules = dict(self._current(), enabled=True)
        ok, why, areas = cr.judge_scene(rules, self.scene, found, cyc)
        lines = [f"Scene {'OK' if ok else 'NG'}   ({cyc.describe()})"]
        for a, v in areas.items():
            lines.append(f"  {a}: {'OK' if v['ok'] else 'NG'}"
                         + ("  [part rule]" if v["rule"] else "")
                         + (f"  - {'; '.join(v['why'])}" if v["why"] else ""))
        _say(self.lbl_test, "\n".join(lines), ok)

    def _save(self):
        try:
            cr.save_rules(self.scene_dir, self._current())
        except OSError as e:
            _say(self.lbl_test, f"Could not save: {e}", False)
            return
        self.accept()


def summary(head_dir, scene_dir):
    """One line for the scene builder box."""
    r = cr.load_rules(scene_dir)
    src = r["barcode"]["source"]
    bits = []
    if src != "none":
        bits.append("barcode: " + {"camera": "camera", "scanner":
                    "handheld scanner" + (f" ({r['barcode']['wait_s']:g}s "
                                          "limit)" if r["barcode"]
                                          ["wait_limit"] else ""),
                    "serial": "part serial"}[src])
    n = len(cr.parts_of(cr.load_map(head_dir)))
    if n:
        bits.append(f"{n} part(s) in the list")
    if cr.rules_active(r):
        k = sum(len(row) for row in r["table"].values())
        bits.append(f"part rules ON ({k} rule(s))")
    return " · ".join(bits) or "Not used in this scene."
