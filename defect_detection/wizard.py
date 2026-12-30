"""
wizard.py  -  the Defect detection window (opens from the scene builder when
an area's method is "Defect detection", like Part Train).

  1 PICTURES   good parts (20+), a few NG parts if there are any, and the
               last NG pictures of production
  2 VARIATION  how much good parts may differ (light, small movement) - makes
               more training pictures from the good ones; aligning
  3 TRAIN      FeatCAE / PatchCore / EfficientAD, 4 levels, all settings,
               live graphs, results (train_page.py)
  4 LIMIT      scores of all pictures, the OK / NG limit
  5 MAKE FAST  converter and quantization (convert_page.py)
  6 TEST       live camera or a picture, with heat map

grab_region() -> BGR picture of the area NOW (or None).  The window never
touches the camera itself and never loads PyTorch.
"""
import os
import sys
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
from PyQt6.QtCore import (Qt, QTimer, QSize, pyqtSignal, QObject, QPointF)
from PyQt6.QtGui import (QIcon, QPixmap, QKeySequence, QShortcut, QColor,
                         QPen, QPainter, QGuiApplication)
from PyQt6.QtWidgets import (
    QDialog, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QGridLayout, QStackedWidget, QListWidget, QListWidgetItem, QCheckBox,
    QDoubleSpinBox, QFileDialog, QAbstractItemView, QSlider, QGroupBox,
    QScrollArea, QFrame, QTableWidget, QTableWidgetItem, QHeaderView,
    QTabWidget)

from . import KIND_NAME, infer
from .project import DDProject, MIN_OK, GOOD_OK, read_image
from .views import ZoomView, zoom_bar, np_to_qimage
from .train_page import TrainPage
from .convert_page import ConvertPage

C_BG, C_PANEL, C_LINE, C_FIELD = "#0a0c1a", "#121530", "#272c58", "#080a17"
C_TEXT, C_MUTED = "#eef0ff", "#9aa3d0"
C_OK, C_NG, C_WARN, C_BLUE, C_GREY = ("#10b981", "#f43f5e", "#f59e0b",
                                      "#4f7cff", "#44444e")
QSS = f"""
QDialog, QWidget#page {{ background: {C_BG}; color: {C_TEXT}; }}
QLabel {{ color: {C_TEXT}; }}
QGroupBox {{ border: 1px solid {C_LINE}; border-radius: 8px; margin-top: 14px;
            color: {C_MUTED}; font-weight: 600; padding: 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; }}
QSpinBox, QDoubleSpinBox, QComboBox, QTextEdit, QLineEdit {{
    background: {C_FIELD}; color: {C_TEXT}; border: 1px solid {C_LINE};
    border-radius: 6px; padding: 4px 6px; }}
QComboBox QAbstractItemView {{ background: {C_PANEL}; color: {C_TEXT}; }}
QListWidget, QTableWidget {{ background: {C_FIELD}; color: {C_TEXT};
              border: 1px solid {C_LINE}; border-radius: 6px; }}
QListWidget::item:selected, QTableWidget::item:selected {{
              background: #2c3478; }}
QHeaderView::section {{ background: {C_PANEL}; color: {C_MUTED};
                       border: none; padding: 4px; }}
QCheckBox, QRadioButton {{ color: {C_TEXT}; }}
QRadioButton::indicator {{ width: 14px; height: 14px; border-radius: 8px;
                          border: 2px solid {C_MUTED}; background: {C_FIELD}; }}
QRadioButton::indicator:checked {{ background: {C_BLUE};
                                  border: 2px solid white; }}
QProgressBar {{ background: {C_FIELD}; border: 1px solid {C_LINE};
               border-radius: 6px; color: {C_TEXT}; text-align: center; }}
QProgressBar::chunk {{ background: {C_OK}; border-radius: 6px; }}
QTabWidget::pane {{ border: 1px solid {C_LINE}; border-radius: 6px; }}
QTabBar::tab {{ background: {C_PANEL}; color: {C_MUTED}; padding: 6px 12px;
               border: 1px solid {C_LINE}; }}
QTabBar::tab:selected {{ background: {C_BLUE}; color: white; }}
QScrollArea {{ border: none; background: {C_BG}; }}
QSlider::groove:horizontal {{ height: 5px; background: {C_LINE};
                             border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {C_BLUE}; width: 14px;
                             margin: -5px 0; border-radius: 7px; }}
"""
TABS = (("ok", "OK pictures"), ("ng", "NG pictures (optional)"),
        ("recent_ng", "Recent NG of production"))


def btn(text, fn, color=C_BLUE, tip=""):
    b = QPushButton(text)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    b.setFocusPolicy(Qt.FocusPolicy.NoFocus)     # scanner Enter-safe
    b.setMinimumHeight(34)
    b.setStyleSheet(
        f"QPushButton {{ background: {color}; color: white; border: none;"
        " border-radius: 7px; padding: 6px 14px; font-weight: 600; }"
        "QPushButton:disabled { background: #2a2e52; color: #6a72a3; }"
        "QPushButton:hover { border: 1px solid white; }")
    if tip:
        b.setToolTip(tip)
    b.clicked.connect(lambda *_: fn())
    return b


def hint(text="", color=C_MUTED):
    l = QLabel(text)
    l.setWordWrap(True)
    l.setStyleSheet(f"color: {color}; font-size: 9pt;")
    return l


def title(text):
    l = QLabel(text)
    l.setStyleSheet("font-size: 14pt; font-weight: 700;")
    return l


def row(*widgets, stretch=True):
    r = QHBoxLayout()
    for w in widgets:
        r.addWidget(w)
    if stretch:
        r.addStretch()
    return r


def icon(img, size=130):
    h, w = img.shape[:2]
    s = size / max(h, w)
    t = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))),
                   interpolation=cv2.INTER_AREA if s < 1 else
                   cv2.INTER_LINEAR)
    return QIcon(QPixmap.fromImage(np_to_qimage(
        np.ascontiguousarray(cv2.cvtColor(t, cv2.COLOR_BGR2RGB)))))


def _message():
    for name in ("__main__", "ui_pyqt6_improved"):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "Message"):
            return mod.Message
    return None


def say(parent, kind, head, body=""):
    M = _message()
    if M is not None:
        getattr(M, kind)(parent, head, body)
        return
    from PyQt6.QtWidgets import QMessageBox
    {"error": QMessageBox.critical, "warn": QMessageBox.warning}.get(
        kind, QMessageBox.information)(parent, head, body)


def ask(parent, head, body, yes="Yes", no="No"):
    M = _message()
    if M is not None:
        return M.confirm(parent, head, body, yes=yes, no=no)
    from PyQt6.QtWidgets import QMessageBox
    return QMessageBox.question(parent, head, body) == \
        QMessageBox.StandardButton.Yes


class _Bridge(QObject):
    call = pyqtSignal(object)


class ScorePlot(QWidget):
    """Every picture as a dot on one line (100 = the limit); the limit line
    can be dragged."""
    moved = pyqtSignal(float)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(170)
        self.ok, self.ng, self.limit = [], [], None

    def set(self, ok, ng, limit):
        self.ok, self.ng, self.limit = ok, ng, limit
        self.update()

    def _range(self):
        v = self.ok + ([self.limit * 1.3] if self.limit else [])
        v += [min(x, 4 * (self.limit or x)) for x in self.ng]
        return max(v or [1.0]) * 1.08

    def _x(self, s):
        return 20 + (self.width() - 40) * min(1.0, s / self._range())

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(C_FIELD))
        h = self.height()
        for y, vals, col, t in ((h * .30, self.ok, C_OK, "OK"),
                                (h * .66, self.ng, C_NG, "NG")):
            p.setPen(QColor(C_LINE))
            p.drawLine(QPointF(20, y), QPointF(self.width() - 20, y))
            p.setPen(QColor(C_MUTED))
            p.drawText(QPointF(20, y - 18), f"{t}  ({len(vals)})")
            p.setPen(Qt.PenStyle.NoPen)
            c = QColor(col)
            c.setAlpha(190)
            p.setBrush(c)
            for i, s in enumerate(vals):
                p.drawEllipse(QPointF(self._x(s), y + (i % 3 - 1) * 5), 5, 5)
        if self.limit:
            x = self._x(self.limit)
            p.setPen(QPen(QColor("white"), 2))
            p.drawLine(QPointF(x, 8), QPointF(x, h - 24))
            p.drawText(QPointF(min(x + 5, self.width() - 60), h - 10),
                       "limit")
            p.setPen(QColor(C_MUTED))
            p.drawText(QPointF(20, h - 10), "looks normal")
            p.drawText(QPointF(self.width() - 130, 16), "looks different  >")

    def _drag(self, e):
        q = (e.position().x() - 20) / max(1, self.width() - 40)
        self.moved.emit(max(0.001, min(1.0, q)) * self._range())

    def mousePressEvent(self, e):
        self._drag(e)

    def mouseMoveEvent(self, e):
        self._drag(e)


HELPERS = SimpleNamespace(btn=btn, hint=hint, title=title, say=say, ask=ask,
                          icon=icon, style=QSS, ScorePlot=ScorePlot)


# =========================================================================
class DefectWizard(QDialog):
    STEPS = ["1  Pictures", "2  Variation", "3  Train", "4  Limit",
             "5  Make fast", "6  Test"]

    def __init__(self, parent, area_dir, grab_region, area_name="area",
                 grab_seq=None):
        super().__init__(parent)
        self.setWindowTitle(f"Defect detection  -  {area_name}")
        self.setStyleSheet(QSS)
        self.setModal(True)
        self.setWindowFlags(self.windowFlags()
                            | Qt.WindowType.WindowMinMaxButtonsHint
                            | Qt.WindowType.WindowCloseButtonHint)
        self.p = DDProject(area_dir)
        if not self.p.exists():
            self.p.save()
        self._grab, self._seq = grab_region, grab_seq
        self._last_seq = object()
        self.frame = None
        self._icons = {}
        self._busy = False                 # a check is running
        self._closed = False
        self._scores = {}                  # path -> score of the active model
        self._bridge = _Bridge()
        self._bridge.call.connect(lambda f: f() if not self._closed else None)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        bar = QHBoxLayout()
        self.step_btns = []
        for i, t in enumerate(self.STEPS):
            b = QPushButton(t)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=i: self.go(k))
            bar.addWidget(b)
            self.step_btns.append(b)
        root.addLayout(bar)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet(
            f"background: {C_PANEL}; border: 1px solid {C_LINE};"
            " border-radius: 8px; padding: 8px 12px; font-weight: 600;")
        root.addWidget(self.status)
        self.stack = QStackedWidget()
        root.addWidget(self.stack, stretch=1)
        for build in (self._page_pictures, self._page_variation,
                      self._page_train, self._page_limit,
                      self._page_convert, self._page_test):
            w = QWidget()
            w.setObjectName("page")
            build(w)
            sa = QScrollArea()
            sa.setWidgetResizable(True)
            sa.setFrameShape(QFrame.Shape.NoFrame)
            sa.setWidget(w)
            self.stack.addWidget(sa)
        nav = QHBoxLayout()
        self.btn_back = btn("◀  Back", lambda: self.go(
            self.stack.currentIndex() - 1), C_GREY)
        self.btn_next = btn("Next  ▶", lambda: self.go(
            self.stack.currentIndex() + 1), C_OK)
        nav.addWidget(self.btn_back)
        nav.addStretch()
        nav.addWidget(btn("Save and close", self.accept, C_GREY))
        nav.addWidget(self.btn_next)
        root.addLayout(nav)
        QShortcut(QKeySequence("Space"), self, activated=self._space)

        r = (self.screen() or QGuiApplication.primaryScreen()) \
            .availableGeometry()
        self.setMaximumSize(r.width(), r.height())
        self.resize(min(1400, int(r.width() * .92)),
                    min(900, int(r.height() * .88)))
        self._live = QTimer(self)
        self._live.timeout.connect(self._tick)
        self._live.start(120)
        self._refresh_lists()
        self.train.advise()
        threading.Thread(target=self._probe, daemon=True).start()
        self.go(0 if len(self.p.shots("ok")) < MIN_OK else
                2 if not infer.is_trained(area_dir) else 5)

    def ui(self, f):
        """run f in the screen thread"""
        self._bridge.call.emit(f)

    def summary(self):
        return infer.summary_of(self.p.area_dir)

    # ------------------------------------------------------------- moving
    def go(self, i):
        i = max(0, min(len(self.STEPS) - 1, i))
        self.stack.setCurrentIndex(i)
        for k, b in enumerate(self.step_btns):
            b.setStyleSheet(
                f"QPushButton {{ background: {C_BLUE if k == i else C_PANEL};"
                f" color: {'white' if k == i else C_MUTED}; border: 1px solid"
                f" {C_LINE}; border-radius: 7px; padding: 8px;"
                " font-weight: 600; }")
        self.btn_back.setEnabled(i > 0)
        self.btn_next.setVisible(i < len(self.STEPS) - 1)
        if i == 1:
            self._preview()
        if i == 2:
            self.train.advise()
        if i == 3:
            self._show_limit()
        if i == 4:
            self.conv.enter()
        self._show_status()

    def _show_status(self):
        i = self.stack.currentIndex()
        n, m = len(self.p.shots("ok")), len(self.p.shots("ng"))
        act = self.p.active_result()
        if i == 0:
            t = (f"{n} OK pictures. " + (
                f"Take at least {MIN_OK}, better {GOOD_OK} or more, of "
                "DIFFERENT good parts (other parts, usual light changes)."
                if n < GOOD_OK else "Enough to start.")
                 + (f" {m} NG pictures." if m else
                    " NG pictures are optional; they only help to set and "
                    "check the limit."))
        elif i == 1:
            t = ("These pictures are made from your good parts. They must all "
                 "still look like GOOD parts - if one does not, lower the "
                 "values.")
        elif i == 2:
            t = ("Train one model, or several and compare them. "
                 + ("In use: " + self._name(act) if act else
                    "No model in use yet."))
        elif i == 3:
            t = ("Left of the limit = OK, right = NG. " if act else
                 "Train a model first.")
        elif i == 4:
            t = ("Build faster versions of the model in use and check them "
                 "with your pictures. Optional." if act else
                 "Train a model first.")
        else:
            t = ("Put good and bad parts under the camera and look at the "
                 "verdict." if act else "Train a model first.")
        self.status.setText(t)

    @staticmethod
    def _name(r):
        return f"{KIND_NAME[r['kind']]}, level {r['level']}"

    # ------------------------------------------------------ 1 pictures
    def _page_pictures(self, w):
        lay = QHBoxLayout(w)
        left = QVBoxLayout()
        left.addWidget(title("The area now"))
        self.live = ZoomView(placeholder="No picture of the area. The area "
                                         "must be fully in the picture.")
        self.live.setMinimumSize(420, 300)
        left.addWidget(self.live, stretch=1)
        left.addWidget(zoom_bar(self.live, hint=False))
        self.b_ok = btn("Take OK picture  (Space)", lambda: self.take("ok"),
                        C_OK)
        self.b_ng = btn("Take NG picture", lambda: self.take("ng"), C_NG)
        left.addLayout(row(self.b_ok, self.b_ng))
        self.chk_auto = QCheckBox("Take an OK picture by itself every")
        self.sp_auto = QDoubleSpinBox()
        self.sp_auto.setRange(0.5, 30)
        self.sp_auto.setValue(2)
        self.sp_auto.setSuffix(" s")
        self._t_auto = 0.0
        left.addLayout(row(self.chk_auto, self.sp_auto))
        left.addWidget(hint("Do not turn the part on purpose. Take it as it "
                            "comes in production: small movement, usual "
                            "light, several good parts. One defect among the "
                            "OK pictures teaches the model that the defect "
                            "is normal."))
        lay.addLayout(left, stretch=3)
        right = QVBoxLayout()
        self.tabs = QTabWidget()
        self.lists = {}
        for cls, t in TABS:
            l = QListWidget()
            l.setViewMode(QListWidget.ViewMode.IconMode)
            l.setIconSize(QSize(130, 130))
            l.setResizeMode(QListWidget.ResizeMode.Adjust)
            l.setMovement(QListWidget.Movement.Static)
            l.setSpacing(6)
            l.setSelectionMode(
                QAbstractItemView.SelectionMode.ExtendedSelection)
            l.itemDoubleClicked.connect(self._open_picture)
            self.lists[cls] = l
            self.tabs.addTab(l, t)
        self.tabs.currentChanged.connect(lambda *_: self._tab_buttons())
        right.addWidget(self.tabs, stretch=1)
        self.b_to_ok = btn("This is OK", lambda: self._move("ok"), C_OK,
                           "Moves the selected pictures to the OK pictures.")
        self.b_to_ng = btn("This is NG", lambda: self._move("ng"), C_NG,
                           "Moves the selected pictures to the NG pictures.")
        self.b_del = btn("Delete", self._delete, C_GREY)
        self.b_imp = btn("Add files...", self._import, C_GREY,
                         "Pictures of the AREA (same size as the area).")
        right.addLayout(row(self.b_to_ok, self.b_to_ng, self.b_del,
                            self.b_imp))
        self.lbl_recent = hint(
            "The area was NG with these pictures. If a part was really good, "
            "press 'This is OK', then train again: that is how false NG "
            "disappear.")
        right.addWidget(self.lbl_recent)
        lay.addLayout(right, stretch=4)

    @staticmethod
    def _cell(ic, size):
        z = ic.actualSize(QSize(size, size))
        return QSize(z.width() + 12, z.height() + 12)

    def _cls(self):
        return TABS[self.tabs.currentIndex()][0]

    def _tab_buttons(self):
        c = self._cls()
        self.b_to_ok.setVisible(c != "ok")
        self.b_to_ng.setVisible(c != "ng")
        self.b_imp.setVisible(c != "recent_ng")
        self.lbl_recent.setVisible(c == "recent_ng")

    def _refresh_lists(self):
        for i, (cls, t) in enumerate(TABS):
            l = self.lists[cls]
            l.clear()
            ps = self.p.shots(cls)
            for f in ps:
                k = (f, os.path.getmtime(f))
                if k not in self._icons:
                    im = read_image(f)
                    if im is None:
                        continue
                    self._icons[k] = icon(im)
                it = QListWidgetItem(self._icons[k], "")
                it.setData(Qt.ItemDataRole.UserRole, f)
                it.setToolTip(os.path.basename(f))
                it.setSizeHint(self._cell(self._icons[k], 130))
                l.addItem(it)
            self.tabs.setTabText(i, f"{t}  {len(ps)}")
        self._tab_buttons()
        self._show_status()

    def _size_ok(self, img):
        s = self.p.size()
        return s is None or (img.shape[1], img.shape[0]) == s

    def take(self, cls):
        if self.frame is None:
            return
        if not self._size_ok(self.frame):
            w, h = self.p.size()
            if not ask(self, "The area has another size now",
                       f"The pictures here are {w} x {h}, the area is now "
                       f"{self.frame.shape[1]} x {self.frame.shape[0]}. Old "
                       "pictures cannot be used for the new area. Put them "
                       "aside (they stay in the folder) and start new?",
                       yes="Start new", no="Cancel"):
                self.chk_auto.setChecked(False)
                return
            tag = time.strftime("_old_%Y%m%d_%H%M%S")
            for c, _t in TABS:
                if os.path.isdir(self.p.folder(c)):
                    os.rename(self.p.folder(c), self.p.folder(c) + tag)
        try:
            self.p.add(cls, self.frame)
        except OSError as e:
            self.chk_auto.setChecked(False)
            say(self, "error", "Picture not saved", str(e))
            return
        self.tabs.setCurrentIndex(0 if cls == "ok" else 1)
        self._refresh_lists()
        self.lists[cls].scrollToBottom()

    def _space(self):
        if self.stack.currentIndex() == 0:
            self.take("ok")

    def _selected(self):
        return [i.data(Qt.ItemDataRole.UserRole)
                for i in self.lists[self._cls()].selectedItems()]

    def _move(self, cls):
        for f in self._selected():
            self.p.move(f, cls)
        self._refresh_lists()

    def _delete(self):
        fs = self._selected()
        if fs and ask(self, "Delete pictures?", f"{len(fs)} picture(s) are "
                      "deleted for good.", yes="Delete", no="Keep"):
            for f in fs:
                os.remove(f)
            self._refresh_lists()

    def _import(self):
        cls = self._cls()
        fs, _ = QFileDialog.getOpenFileNames(
            self, "Pictures of the area", "",
            "Pictures (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        want = self.p.size()
        if want is None and self.frame is not None:
            want = self.frame.shape[1], self.frame.shape[0]
        bad = 0
        for f in fs:
            im = read_image(f)
            if im is None or (want and (im.shape[1], im.shape[0]) != want):
                bad += 1
                continue
            want = want or (im.shape[1], im.shape[0])
            self.p.add(cls, im)
        self._refresh_lists()
        if bad:
            say(self, "warn", f"{bad} picture(s) not added",
                "They cannot be read or do not have the size of the area"
                + (f" ({want[0]} x {want[1]} pixels)." if want else "."))

    def _open_picture(self, it):
        d = QDialog(self)
        d.setWindowTitle(it.toolTip())
        d.setStyleSheet(QSS)
        d.resize(1000, 700)
        l = QVBoxLayout(d)
        v = ZoomView()
        v.set_image(read_image(it.data(Qt.ItemDataRole.UserRole)))
        l.addWidget(v, stretch=1)
        l.addWidget(zoom_bar(v))
        d.exec()

    def _tick(self):
        i = self.stack.currentIndex()
        if i not in (0, 5) or self._grab is None:
            return
        seq = self._seq() if self._seq else None
        new = seq is None or seq != self._last_seq
        if new:
            self._last_seq = seq
            try:
                self.frame = self._grab()
            except Exception:                            # noqa: BLE001
                self.frame = None
            if i == 0:
                self.live.set_image(self.frame)
        for b in (self.b_ok, self.b_ng):
            b.setEnabled(self.frame is not None)
        if i == 0 and new and self.chk_auto.isChecked() and \
                time.time() - self._t_auto > self.sp_auto.value():
            self._t_auto = time.time()
            self.take("ok")
        if i == 5 and new and self.chk_live.isChecked():
            self._test(self.frame)

    # ------------------------------------------------------ 2 variation
    def _page_variation(self, w):
        lay = QHBoxLayout(w)
        left = QVBoxLayout()
        g = QGroupBox("The part is almost fixed")
        gl = QVBoxLayout(g)
        self.chk_align = QCheckBox("Align the part before checking "
                                   "(recommended)")
        self.chk_align.setChecked(self.p.d["align"])
        gl.addWidget(self.chk_align)
        gl.addWidget(hint("Every picture is first moved exactly onto the "
                          "first OK picture. Small movement is then no "
                          "defect, and a missing or misplaced thing is found "
                          "much better. Switch off only when the content has "
                          "no fixed place (fabric, sheet metal)."))
        gr = QGridLayout()
        self.sp_shift = self._spin(1, 25, self.p.d["max_shift"], " %")
        self.sp_turn = self._spin(1, 20, self.p.d["max_turn"], " °")
        gr.addWidget(QLabel("Largest movement"), 0, 0)
        gr.addWidget(self.sp_shift, 0, 1)
        gr.addWidget(QLabel("Largest turn"), 1, 0)
        gr.addWidget(self.sp_turn, 1, 1)
        gl.addLayout(gr)
        self.lbl_moves = hint()
        gl.addWidget(self.lbl_moves)
        left.addWidget(g)
        g = QGroupBox("Good parts may differ by")
        gr = QGridLayout(g)
        self.aug_w = {}
        for i, (k, t, hi, suf) in enumerate((
                ("light", "Light", 40, " %"),
                ("shift", "Movement", 10, " %"),
                ("turn", "Turn", 10, " °"),
                ("blur", "Sharpness", 3, ""), ("noise", "Noise", 3, ""))):
            self.aug_w[k] = self._spin(0, hi, self.p.d["aug"][k], suf, 0.5)
            gr.addWidget(QLabel(t), i, 0)
            gr.addWidget(self.aug_w[k], i, 1)
        left.addWidget(g)
        left.addWidget(btn("Show new examples", self._preview))
        left.addWidget(hint("No defects are drawn: the model learns only what "
                            "GOOD looks like, so it also reacts to defects "
                            "nobody has seen before."))
        left.addStretch()
        lay.addLayout(left, stretch=2)
        self.grid = QListWidget()
        self.grid.setViewMode(QListWidget.ViewMode.IconMode)
        self.grid.setIconSize(QSize(210, 210))
        self.grid.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.grid.setMovement(QListWidget.Movement.Static)
        self.grid.setSpacing(8)
        self.grid.setSelectionMode(
            QAbstractItemView.SelectionMode.NoSelection)
        lay.addWidget(self.grid, stretch=4)

    @staticmethod
    def _spin(lo, hi, v, suf="", step=1.0):
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(1)
        s.setSingleStep(step)
        s.setValue(float(v))
        s.setSuffix(suf)
        return s

    def _aug(self):
        return {k: w.value() for k, w in self.aug_w.items()}

    def _preview(self):
        from .engine_base import variation
        from .align import Aligner
        fs = self.p.shots("ok")
        self.grid.clear()
        self.lbl_moves.setText("")
        if not fs:
            return
        rng = np.random.default_rng()
        for f in rng.choice(fs, 12):
            im = read_image(str(f))
            if im is not None:
                ic = icon(variation(im, rng, self._aug()), 210)
                it = QListWidgetItem(ic, "")
                it.setSizeHint(self._cell(ic, 210))
                self.grid.addItem(it)
        ref = read_image(fs[0])
        al = Aligner(ref, self.sp_shift.value(), self.sp_turn.value())
        inf = [al.find(im)[1] for im in (read_image(f) for f in fs[1:41])
               if im is not None]
        good = [i for i in inf if i["ok"]]
        if inf:
            t = f"{len(good)} of {len(inf)} OK pictures can be aligned"
            if good:
                t += (". Largest movement: "
                      f"{max(max(abs(i['dx']), abs(i['dy'])) for i in good):.0f}"
                      f" pixels, {max(abs(i['turn']) for i in good):.1f}°")
            if len(good) < len(inf):
                t += ("  -  the others: " + ", ".join(sorted(
                    {i.get("why", "?") for i in inf if not i["ok"]})))
            self.lbl_moves.setText(t)
            self.lbl_moves.setStyleSheet(
                f"color: {C_OK if len(good) == len(inf) else C_WARN};"
                " font-size: 9pt;")

    # ---------------------------------------------------------- 3 train
    def _page_train(self, w):
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 4, 4, 4)
        self.train = TrainPage(self, HELPERS)
        lay.addWidget(self.train)

    def _page_convert(self, w):
        lay = QVBoxLayout(w)
        self.conv = ConvertPage(self, HELPERS)
        lay.addWidget(self.conv)

    def _probe(self):
        try:
            hw = infer.probe()
        except Exception as e:                           # noqa: BLE001
            hw = {"gpu": "", "why": str(e)}
        self.ui(lambda: self.train.set_hw(hw))

    def _settings(self):
        self.p.load()
        self.train.store()
        self.p.d.update(
            align=self.chk_align.isChecked(),
            max_shift=self.sp_shift.value(), max_turn=self.sp_turn.value(),
            aug=self._aug())
        self.p.save()

    # ---------------------------------------------------------- 4 limit
    def _page_limit(self, w):
        lay = QVBoxLayout(w)
        self.plot = ScorePlot()
        self.plot.moved.connect(self._set_limit)
        lay.addWidget(self.plot)
        self.lbl_lim = QLabel()
        self.lbl_lim.setWordWrap(True)
        self.lbl_lim.setStyleSheet("font-size: 11pt; font-weight: 600;")
        lay.addWidget(self.lbl_lim)
        self.sl = QSlider(Qt.Orientation.Horizontal)
        self.sl.setRange(20, 400)
        self.sl.valueChanged.connect(self._slider)
        a, b = hint("stricter: more NG"), hint("looser: more OK")
        r = QHBoxLayout()
        r.addWidget(a)
        r.addWidget(self.sl, stretch=1)
        r.addWidget(b)
        lay.addLayout(r)
        self.b_rec = btn("Recommended limit", self._recommended, C_OK)
        self.b_all = btn("Check all pictures now", self._check_all, C_BLUE,
                         "Runs the model in use over all OK and NG pictures, "
                         "also those added after the training.")
        lay.addLayout(row(self.b_rec, self.b_all))
        self.tbl_s = QTableWidget(0, 4)
        self.tbl_s.setHorizontalHeaderLabels(
            ["Picture", "You said", "Of the limit", "The model says"])
        self.tbl_s.verticalHeader().setVisible(False)
        self.tbl_s.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_s.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows)
        self.tbl_s.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self.tbl_s.itemDoubleClicked.connect(self._open_scored)
        lay.addWidget(self.tbl_s, stretch=1)
        lay.addWidget(hint("Double-click a row to see the picture with its "
                           "heat map in the Test step. The limit is saved at "
                           "once and used by the next run."))

    def _score_rows(self):
        """[(name, 'ok'/'ng', score)]: the training result, replaced by
        newer checks of the same picture"""
        r = self.p.active_result()
        if not r:
            return []
        rows = {("ok", n): max(s) for n, s in r["ok_val"]}
        rows.update({("ng", n): s for n, s in r["ng"]})
        for cls in ("ok", "ng"):
            names = {os.path.basename(f): f for f in self.p.shots(cls)}
            for k in [k for k in rows if k[0] == cls and k[1] not in names]:
                del rows[k]                        # deleted or moved
            for n, f in names.items():
                if f in self._scores and not (
                        cls == "ok" and (cls, n) in rows):
                    rows[(cls, n)] = self._scores[f]
        return [(n, c, s) for (c, n), s in rows.items()]

    def _show_limit(self, table=True):
        r = self.p.active_result()
        on = r is not None
        for x in (self.sl, self.b_rec, self.b_all):
            x.setEnabled(on and not self._busy)
        if not on:
            self.plot.set([], [], None)
            self.lbl_lim.setText("No model in use yet.")
            self.tbl_s.setRowCount(0)
            return
        lim = self.p.d["limit"] or r["threshold"]
        rows = self._score_rows()
        ok = [s for _n, c, s in rows if c == "ok"]
        ng = [s for _n, c, s in rows if c == "ng"]
        self.plot.set(ok, ng, lim)
        fa, mi = sum(s >= lim for s in ok), sum(s < lim for s in ng)
        t = (f"Limit {100 * lim / r['threshold']:.0f} % of the trained one.  "
             f"Good parts called NG: {fa} of {len(ok)}.  ")
        t += (f"Defects missed: {mi} of {len(ng)}." if ng else
              "No NG pictures yet, so missed defects cannot be counted.")
        self.lbl_lim.setText(t)
        self.lbl_lim.setStyleSheet(
            "font-size: 11pt; font-weight: 600; color: "
            + (C_NG if mi else C_WARN if fa or not ng else C_OK) + ";")
        self.sl.blockSignals(True)
        self.sl.setValue(int(round(100 * lim / r["threshold"])))
        self.sl.blockSignals(False)
        if not table:
            for i in range(self.tbl_s.rowCount()):
                it = self.tbl_s.item(i, 0)
                self._verdict_cells(i, *it.data(Qt.ItemDataRole.UserRole),
                                    lim)
            return
        rows.sort(key=lambda x: (x[1] == "ok", -x[2] if x[1] == "ok"
                                 else x[2]))
        self.tbl_s.setRowCount(len(rows))
        for i, (n, c, s) in enumerate(rows):
            it = QTableWidgetItem(n)
            it.setData(Qt.ItemDataRole.UserRole, (c, s))
            self.tbl_s.setItem(i, 0, it)
            self.tbl_s.setItem(i, 1, QTableWidgetItem(c.upper()))
            self._verdict_cells(i, c, s, lim)

    def _verdict_cells(self, i, c, s, lim):
        says = "ok" if s < lim else "ng"
        self.tbl_s.setItem(i, 2, QTableWidgetItem(f"{100 * s / lim:.0f} %"))
        it = QTableWidgetItem(says.upper() + ("" if says == c else
                                              "   - WRONG"))
        it.setForeground(QColor(C_OK if says == c else C_NG))
        self.tbl_s.setItem(i, 3, it)

    def _set_limit(self, v):
        if self.p.active_result() is None or self._busy:
            return
        self.p.d["limit"] = float(v)
        self.p.save()
        self._show_limit(table=False)

    def _slider(self, v):
        r = self.p.active_result()
        if r:
            self._set_limit(r["threshold"] * v / 100.0)

    def _recommended(self):
        from .engine_base import auto_threshold, split_threshold
        r = self.p.active_result()
        rows = self._score_rows()
        ok = [x for _n, s in r["ok_val"] for x in s] + [
            s for _n, c, s in rows if c == "ok"]
        ng = [s for _n, c, s in rows if c == "ng"]
        k = self.p.d["k"]
        self._set_limit(split_threshold(ok, ng, k)[0] if ng else
                        auto_threshold(ok, k))

    def _check_all(self):
        if self._busy:
            return
        self._busy = True
        self._show_limit()
        fs = self.p.shots("ok") + self.p.shots("ng")
        rd = self.p.run_dir(self.p.d["active"])

        def work():
            out, err = {}, None
            for i, f in enumerate(fs):
                if self._closed:
                    return
                try:
                    out[f] = infer.check(read_image(f), run_dir=rd)["score"]
                except Exception as e:                   # noqa: BLE001
                    err = str(e)
                self.ui(lambda i=i: self.lbl_lim.setText(
                    f"Checking picture {i + 1} of {len(fs)}..."))

            def done():
                self._busy = False
                self._scores = out
                self._show_limit()
                if err:
                    say(self, "warn", "Some pictures were not checked", err)
            self.ui(done)
        threading.Thread(target=work, daemon=True).start()

    def _open_scored(self, it):
        i = it.row()
        n = self.tbl_s.item(i, 0).text()
        c = self.tbl_s.item(i, 0).data(Qt.ItemDataRole.UserRole)[0]
        self.go(5)
        self.chk_live.setChecked(False)
        self._test(read_image(os.path.join(self.p.folder(c), n)))

    # ----------------------------------------------------------- 5 test
    def _page_test(self, w):
        lay = QHBoxLayout(w)
        left = QVBoxLayout()
        self.view = ZoomView(placeholder="Press 'Check now'")
        left.addWidget(self.view, stretch=1)
        left.addWidget(zoom_bar(self.view))
        lay.addLayout(left, stretch=5)
        right = QVBoxLayout()
        self.big = QLabel("-")
        self.big.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.big.setMinimumWidth(300)
        self._big("-", C_PANEL)
        right.addWidget(self.big)
        self.lbl_res = QLabel()
        self.lbl_res.setWordWrap(True)
        right.addWidget(self.lbl_res)
        right.addWidget(btn("Check now", lambda: self._test(self.frame),
                            C_OK))
        self.chk_live = QCheckBox("Check the camera picture all the time")
        self.chk_heat = QCheckBox("Show the heat map")
        self.chk_heat.setChecked(True)
        self.chk_heat.toggled.connect(lambda *_: self._draw_test())
        right.addWidget(self.chk_live)
        right.addWidget(self.chk_heat)
        right.addWidget(btn("Test a file...", self._test_file, C_GREY))
        g = QGroupBox("Is the verdict wrong?")
        gl = QVBoxLayout(g)
        gl.addWidget(btn("Add this picture as OK",
                         lambda: self._add_tested("ok"), C_OK))
        gl.addWidget(btn("Add this picture as NG",
                         lambda: self._add_tested("ng"), C_NG))
        gl.addWidget(hint("Then train again (step 3), or only set the limit "
                          "again (step 4)."))
        right.addWidget(g)
        self.chk_keep = QCheckBox("Keep the NG pictures of production\n"
                                  "(the last 40, for step 1)")
        self.chk_keep.setChecked(self.p.d["keep_ng"])
        self.chk_keep.toggled.connect(self._keep)
        right.addWidget(self.chk_keep)
        right.addStretch()
        lay.addLayout(right, stretch=2)
        self._tested = None

    def _keep(self, on):
        self.p.d["keep_ng"] = bool(on)
        self.p.save()

    def _big(self, t, color):
        self.big.setText(t)
        self.big.setStyleSheet(f"background: {color}; color: white;"
                               " border-radius: 10px; padding: 14px;"
                               " font-size: 26pt; font-weight: 800;")

    def _test(self, img):
        if img is None or self._busy or self.p.active_result() is None:
            return
        self._busy = True
        img = img.copy()

        def work():
            try:
                r, err = infer.check(img, self.p.area_dir), None
            except Exception as e:                       # noqa: BLE001
                r, err = None, str(e)

            def show():
                self._busy = False
                self._tested = (img, r)
                if err:
                    self._big("NG", C_NG)
                    self.lbl_res.setText("Not checked: " + err)
                    self.chk_live.setChecked(False)
                self._draw_test()
            self.ui(show)
        threading.Thread(target=work, daemon=True).start()

    def _draw_test(self):
        if not self._tested:
            return
        img, r = self._tested
        if r is None:
            self.view.set_image(img)
            return
        self.view.set_image(infer.draw(img, r, self.chk_heat.isChecked()))
        self._big("OK" if r["ok"] else "NG", C_OK if r["ok"] else C_NG)
        al = r["align"]
        self.lbl_res.setText(
            f"{r['percent']:.0f} % of the limit\n"
            f"{len(r['boxes'])} defect place(s)\n"
            + ("" if al is None else
               f"Part moved {al['dx']:+.0f}, {al['dy']:+.0f} pixels, "
               f"{al['turn']:+.1f}°\n" if al["ok"] else
               f"Part NOT aligned: {al.get('why')}\n")
            + f"{r['ms']:.0f} ms, "
            + ("NVIDIA card" if r["device"] == "cuda" else "processor"))

    def _test_file(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "Picture of the area", "",
            "Pictures (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if f:
            self.chk_live.setChecked(False)
            self._test(read_image(f))

    def _add_tested(self, cls):
        if not self._tested:
            return
        if not self._size_ok(self._tested[0]):
            say(self, "warn", "Not added", "The picture has another size "
                "than the pictures of this area.")
            return
        self.p.add(cls, self._tested[0])
        self._refresh_lists()
        self.status.setText(f"Added to the {cls.upper()} pictures.")

    # ---------------------------------------------------------- closing
    def done(self, code):
        if not self.train.may_close():
            return
        self.conv.close()
        self._live.stop()
        self._settings()
        self._closed = True
        super().done(code)
