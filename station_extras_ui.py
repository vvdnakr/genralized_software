"""
station_extras_ui.py  -  the windows of station_extras.py:
  CopySettingsDialog   cameras / MES / machine signals of another model
  CompareView          master and current side by side, labels ABOVE
  ValidationDialog     every test of the validation parts
U = the main program's module (styled_btn, colours, VideoCanvas ...).
"""
import os

import cv2

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPixmap
from PyQt6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog,
                             QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                             QListWidget, QListWidgetItem, QScrollArea,
                             QTableWidget, QTableWidgetItem, QVBoxLayout,
                             QWidget)

import station_extras as se


def _qss(U):
    return (f"QDialog {{ background: {U.C_BG}; }}"
            f"QLabel, QCheckBox {{ color: {U.C_TEXT}; font-size: 10pt; }}"
            "QCheckBox:disabled { color: #6b6b75; }"
            f"QLineEdit, QComboBox, QListWidget, QTableWidget {{"
            f" color: {U.C_TEXT}; background: {U.C_FIELD};"
            f" border: 1px solid {U.C_LINE}; border-radius: 6px;"
            " padding: 4px; font-size: 10pt; }"
            f"QComboBox QAbstractItemView {{ color: {U.C_TEXT};"
            f" background: {U.C_PANEL}; }}"
            f"QHeaderView::section {{ background: {U.C_ELEV};"
            f" color: {U.C_MUTED}; border: none; padding: 5px; }}"
            f"QTableWidget::item:selected, QListWidget::item:selected {{"
            f" background: {U.C_LINE}; }}"
            "QScrollArea { border: none; background: transparent; }")


def _muted(U, text):
    q = QLabel(text)
    q.setWordWrap(True)
    q.setStyleSheet(f"color: {U.C_MUTED}; font-size: 9pt;")
    return q


# ============================================================ copy settings
class CopySettingsDialog(QDialog):
    """`done` = set of "cameras", "mes", "comm" after exec()."""

    def __init__(self, parent, U, app, head, preset=("cameras", "mes",
                                                     "comm")):
        super().__init__(parent)
        self.U, self.app, self.head = U, app, head
        self.done_parts = set()
        self.setWindowTitle(f"Copy settings to '{head}'")
        self.setStyleSheet(_qss(U))
        self.setMinimumWidth(560)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 14)
        lay.setSpacing(8)
        r = QHBoxLayout()
        r.addWidget(QLabel("Copy from model"))
        self.src = QComboBox()
        self.src.addItems([h for h in app.heads.list_heads() if h != head])
        r.addWidget(self.src, 1)
        lay.addLayout(r)
        lay.addWidget(_muted(U, f"What is ticked replaces the settings of "
                                f"'{head}'. Scenes, areas and master "
                                "pictures are never copied."))
        self.c_cam = QCheckBox("Cameras  (which cameras, order, settings)")
        self.c_mes = QCheckBox("MES settings")
        self.c_com = QCheckBox("Machine communication  (all signals)")
        self.n_cam, self.n_mes, self.n_com = [_muted(U, "") for _ in "abc"]
        self.has_scenes = bool(app.heads.list_parents(head))
        for k, c, n in (("cameras", self.c_cam, self.n_cam),
                        ("mes", self.c_mes, self.n_mes),
                        ("comm", self.c_com, self.n_com)):
            c.setChecked(k in preset)
            n.setContentsMargins(24, 0, 0, 0)
            lay.addWidget(c)
            lay.addWidget(n)
        self.c_scan = QCheckBox("Barcode scanner settings too")
        self.c_scan.setChecked(True)
        self.sel_row = QWidget()
        s = QHBoxLayout(self.sel_row)
        s.setContentsMargins(24, 0, 0, 0)
        s.addWidget(QLabel(f"Select signal of '{head}'"))
        self.sel = QLineEdit(str(U.CommConfig(app.heads, head)
                                 .data["head"].get("SELECT", "")))
        self.sel.setPlaceholderText("must be different for every model")
        s.addWidget(self.sel, 1)
        w = QWidget()
        wl = QHBoxLayout(w)
        wl.setContentsMargins(24, 0, 0, 0)
        wl.addWidget(self.c_scan)
        lay.addWidget(self.sel_row)
        lay.addWidget(w)
        self.scan_row = w
        self.msg = QLabel("")
        self.msg.setWordWrap(True)
        self.msg.setStyleSheet("color: #ff8787; font-size: 10pt;")
        lay.addWidget(self.msg)
        self.b_copy = U.styled_btn(self, "Copy", self.copy, color="#2f9e44")
        lay.addWidget(U.btn_row([U.styled_btn(self, "Cancel", self.reject,
                                              color="#44444e"),
                                 self.b_copy]))
        self.src.currentIndexChanged.connect(self._sync)
        self.c_com.toggled.connect(self._sync)
        self._sync()

    def _sync(self, *_):
        h, src = self.app.heads, self.src.currentText()
        ok_cam = bool(src) and h.camera_store(src).has_cameras()
        ok_mes = bool(src) and os.path.isfile(h.mes_path(src))
        ok_com = bool(src) and os.path.isfile(h.comm_yaml_path(src))
        self.n_cam.setText(
            "The other model has no cameras chosen." if not ok_cam else
            ", ".join(c.get("name", c["id"])
                      for c in h.camera_store(src).d["cameras"])
            + (". The areas of this model were made with the old camera "
               "settings: test them again." if self.has_scenes else ""))
        self.n_mes.setText(
            "The other model has no MES settings." if not ok_mes else
            "Check the Stage and Product afterwards. The validation "
            "barcodes are not copied.")
        self.n_com.setText(
            "Build the scenes first, then copy the signals."
            if not self.has_scenes else
            "The other model has no signals saved." if not ok_com else
            "Scenes with the same name get the same signals, the others by "
            "their order. Only the Select signal must be new:")
        for c, ok in ((self.c_cam, ok_cam), (self.c_mes, ok_mes),
                      (self.c_com, ok_com and self.has_scenes)):
            c.setEnabled(ok)
        on = self.c_com.isEnabled() and self.c_com.isChecked()
        self.sel_row.setVisible(on)
        self.scan_row.setVisible(on)

    def _want(self, c):
        return c.isEnabled() and c.isChecked()

    def copy(self):
        U, h, src = self.U, self.app.heads, self.src.currentText()
        cam, mes, com = map(self._want, (self.c_cam, self.c_mes, self.c_com))
        if not (cam or mes or com):
            self.msg.setText("Tick what to copy.")
            return
        lines, new = [], None
        if com:                              # everything is checked first
            sel = self.sel.text().strip()
            if not sel:
                self.msg.setText("Type the Select signal of this model.")
                self.sel.setFocus()
                return
            cfg = U.CommConfig(h, self.head)
            new, lines, empty = se.merge_comm(U.CommConfig(h, src).data,
                                              cfg.data, sel)
            s7 = self.app.engine.protocol == "siemens_s7"
            if s7:
                try:
                    U.plc_s7.parse_condition(sel)
                except ValueError as e:
                    self.msg.setText(f"Not a PLC signal: {e}")
                    return
            bad = [b for b in se.signal_problems(
                new, True, U.other_signals(self.app, self.head), s7)
                if "Select signal" in b]
            if bad:
                self.msg.setText(bad[0])
                self.sel.setFocus()
                return
            if empty:
                lines.append("still empty: " + ", ".join(empty))
        try:
            if cam:
                se.copy_cameras(h, src, self.head)
                self.done_parts.add("cameras")
                if self.has_scenes:
                    lines.append("check the camera of every scene "
                                 "(Edit Scene)")
            if mes:
                se.copy_mes(h, src, self.head)
                self.done_parts.add("mes")
            if com:
                se._keep_old(cfg.path)
                cfg.data = new
                cfg.save()
                if self.c_scan.isChecked():
                    se._keep_old(h.scanner_path(self.head))
                    h.set_scanner(self.head, **h.get_scanner(src))
                self.done_parts.add("comm")
        except (OSError, ValueError) as e:
            self.msg.setText(f"Not copied: {e}")
            return
        self.app.comm_log.add("EVT", f"settings of '{src}' copied to "
                                     f"'{self.head}': "
                                     + ", ".join(sorted(self.done_parts)))
        words = {"cameras": "cameras", "mes": "MES", "comm": "communication"}
        U.Message.ok(self, "COPIED",
                     f"From '{src}': " + ", ".join(
                         words[k] for k in ("cameras", "mes", "comm")
                         if k in self.done_parts)
                     + ("\n" + "\n".join(lines) if lines else ""))
        self.accept()


# ============================================================ compare
def make_compare_view(U):
    class Linked(U.VideoCanvas):
        """Zoom / move one picture = both."""
        partner = None

        def refresh(self):
            super().refresh()
            p = self.partner
            if p is not None and p.isVisible() and (
                    p.zoom != self.zoom or p.pan != self.pan):
                p.zoom, p.pan = self.zoom, list(self.pan)
                U.VideoCanvas.refresh(p)

    class CompareView(QWidget):
        def __init__(self):
            super().__init__()
            lay = QVBoxLayout(self)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(6)
            row = QHBoxLayout()
            row.setSpacing(8)
            self.cols, self.titles, self.canvas = [], [], []
            for col in ("#2563c9", "#0ca678"):
                w = QWidget()
                v = QVBoxLayout(w)
                v.setContentsMargins(0, 0, 0, 0)
                v.setSpacing(4)
                t = QLabel("")
                t.setAlignment(Qt.AlignmentFlag.AlignCenter)
                t.setFixedHeight(32)
                t.setStyleSheet(f"background: {col}; color: white;"
                                " font-size: 12pt; font-weight: 700;"
                                " border-radius: 6px;")
                c = Linked(w)
                c.setMinimumSize(200, 200)
                v.addWidget(t)
                v.addWidget(c, 1)
                row.addWidget(w, 1)
                self.cols.append(w)
                self.titles.append(t)
                self.canvas.append(c)
            a, b = self.canvas
            a.partner, b.partner = b, a
            lay.addLayout(row, 1)
            self.info = QLabel("")
            self.info.setWordWrap(True)
            self.info.setStyleSheet(f"color: {U.C_WARN}; font-size: 10pt;")
            lay.addWidget(self.info)
            lay.addWidget(U.zoom_controls(self, a))

        def show_pair(self, master, current, overlay=False, warn=""):
            self.cols[1].setVisible(not overlay)
            self.info.setText(warn)
            self.info.setVisible(bool(warn))
            if overlay:
                self.titles[0].setText("MASTER + CURRENT")
                self.canvas[0].show(cv2.addWeighted(master, 0.5, current,
                                                    0.5, 0))
                return
            self.titles[0].setText("MASTER")
            self.titles[1].setText("CURRENT")
            self.canvas[0].show(master)
            self.canvas[1].show(current)

        def fit(self):
            for c in self.canvas:
                c.fit()

        def message(self, text):
            self.info.setText(text)
            self.info.setVisible(True)
            self.canvas[1].show_message(text)

    return CompareView()


# ============================================================ validation
class ValidationDialog(QDialog):
    """Left: the validation parts with OK / NG; right: every test of the
    chosen part, newest first, with its areas and pictures."""

    def __init__(self, hs, U, serial=None):
        super().__init__(hs)
        self.hs, self.U = hs, U
        self.dir = hs.app.heads._head_dir(hs.head)
        self.setWindowTitle(f"Validation parts - {hs.head}")
        self.setStyleSheet(_qss(U))
        self.resize(*U.fit_size(1120, 720))
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        left.addWidget(QLabel("VALIDATION PARTS"))
        self.parts = QListWidget()
        self.parts.setMinimumWidth(260)
        self.parts.setTextElideMode(Qt.TextElideMode.ElideNone)
        left.addWidget(self.parts, 1)
        left.addWidget(_muted(U, "Not counted in the OK / NG counter and "
                                 "not sent to MES. " + self._keep_text()))
        left.addWidget(U.styled_btn(self, "Refresh", self.reload,
                                    color="#44444e"))
        root.addLayout(left, 1)
        right = QVBoxLayout()
        self.head = QLabel("")
        self.head.setStyleSheet("font-size: 12pt; font-weight: 700;")
        right.addWidget(self.head)
        self.tab = QTableWidget(0, 5)
        self.tab.setHorizontalHeaderLabels(
            ["Date / time", "Result", "Failed areas", "Time taken",
             "Operator"])
        self.tab.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        self.tab.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection)
        self.tab.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tab.verticalHeader().setVisible(False)
        self.tab.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        self.tab.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeMode.Stretch)
        right.addWidget(self.tab, 2)
        self.areas = QLabel("")
        self.areas.setWordWrap(True)
        self.areas.setTextFormat(Qt.TextFormat.PlainText)
        right.addWidget(self.areas)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.viewport().setStyleSheet(f"background: {U.C_BG};")
        self.pics = QWidget()
        self.pics.setObjectName("vpics")
        self.pics.setStyleSheet(f"QWidget#vpics {{ background: {U.C_BG}; }}")
        self.pics_lay = QHBoxLayout(self.pics)
        sc.setWidget(self.pics)
        sc.setMinimumHeight(240)
        right.addWidget(sc, 2)
        root.addLayout(right, 3)
        self.rows = []
        self.want = serial
        self.parts.currentItemChanged.connect(self._part)
        self.tab.itemSelectionChanged.connect(self._test)
        self.reload()

    def _keep_text(self):
        d = se._days(self.hs.keep_days())
        return "Kept for ever." if d <= 0 else f"Kept for {d:g} day(s)."

    def reload(self):
        it = self.parts.currentItem()
        want = it.data(Qt.ItemDataRole.UserRole) if it else self.want
        self.recs = se.val_records(self.dir, self.hs.keep_days())
        self.parts.blockSignals(True)
        self.parts.clear()
        pick = None
        for s, ok, ng in se.val_summary(
                self.recs, self.hs.mes_cfg.get("validation_serials") or []):
            i = QListWidgetItem(f"{s}     OK {ok}   NG {ng}")
            i.setData(Qt.ItemDataRole.UserRole, s)
            self.parts.addItem(i)
            if s == want or pick is None:
                pick = i
        self.parts.blockSignals(False)
        self.parts.setCurrentItem(pick)
        self._part()

    def _part(self, *_):
        it = self.parts.currentItem()
        s = it.data(Qt.ItemDataRole.UserRole) if it else None
        self.rows = [r for r in self.recs if r.get("serial") == s][::-1]
        ok = sum(bool(r["ok"]) for r in self.rows)
        self.head.setText("No validation part yet" if s is None else
                          f"{s}     tested {len(self.rows)} time(s)     "
                          f"OK {ok}     NG {len(self.rows) - ok}")
        self.tab.setRowCount(len(self.rows))
        for i, r in enumerate(self.rows):
            sec = r.get("seconds")
            for j, t in enumerate((
                    f"{r.get('date', '')}  {r.get('end') or r.get('time')}",
                    "OK" if r["ok"] else "NG",
                    ", ".join(self._failed(r)) or "-",
                    "-" if sec is None else f"{sec:g} s",
                    r.get("operator") or "-")):
                c = QTableWidgetItem(t)
                if j == 1:
                    c.setForeground(QColor("#10b981" if r["ok"]
                                           else "#f43f5e"))
                self.tab.setItem(i, j, c)
        if self.rows:
            self.tab.selectRow(0)
        self._test()

    @staticmethod
    def _failed(r):
        return [f"{sc}/{a}" for sc, ar in (r.get("scenes") or {}).items()
                for a, v in ar.items() if v is False]

    def _test(self):
        self.U.clear_layout(self.pics_lay)
        i = self.tab.currentRow()
        if not 0 <= i < len(self.rows):
            self.areas.setText("")
            return
        r = self.rows[i]
        self.areas.setText("     ".join(
            f"{sc}/{a}: {'OK' if v else 'NG'}"
            for sc, ar in sorted((r.get("scenes") or {}).items())
            for a, v in sorted(ar.items())))
        d = se.val_dir(self.dir, r.get("serial"))
        for label, fn in r.get("pictures") or []:
            pm = QPixmap(os.path.join(d, fn))
            if pm.isNull():
                continue
            w = QWidget()
            v = QVBoxLayout(w)
            v.setContentsMargins(0, 0, 0, 0)
            v.addWidget(QLabel(label))
            p = QLabel()
            p.setPixmap(pm.scaledToHeight(
                200, Qt.TransformationMode.SmoothTransformation))
            p.setCursor(Qt.CursorShape.PointingHandCursor)
            p.setToolTip("Click: full size")
            p.mousePressEvent = lambda _e, m=pm, t=label: self._big(m, t)
            v.addWidget(p)
            v.addStretch()
            self.pics_lay.addWidget(w)
        self.pics_lay.addStretch()

    def _big(self, pm, title):
        d = QDialog(self)
        d.setWindowTitle(title)
        w, h = self.U.fit_size(pm.width() + 24, pm.height() + 24)
        d.resize(w, h)
        lay = QVBoxLayout(d)
        q = QLabel()
        q.setAlignment(Qt.AlignmentFlag.AlignCenter)
        q.setPixmap(pm.scaled(w - 24, h - 24,
                              Qt.AspectRatioMode.KeepAspectRatio,
                              Qt.TransformationMode.SmoothTransformation))
        lay.addWidget(q)
        d.show()
