"""
window.py  -  the Colour Blob window (opens from the scene builder when an
area's method is "Colour blob", like Part Train).

  1 SHOTS    4-6 shots of the area: bright, darker, other parts - the
             variation production will have
  2 MARK     mark the blob(s) in every shot: magic wand (click), brush +/-,
             ignore brush (screws, labels, glare); "mark with the model"
             after a first training
  3 TRAIN    light / colour variation, glossy, background may change;
             train + self-check (leave one shot out) -> the table of all
             techniques, Auto picks one
  4 BLOBS    the taught blobs and their area limits, blob rules, units
  5 TEST     live camera or a stored shot, any technique, probability map

grab_region() -> BGR picture of the area NOW (or None).  The window never
touches the camera itself.
"""
import os
import sys
import threading

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer, QSize, pyqtSignal, QObject
from PyQt6.QtGui import (QIcon, QPixmap, QKeySequence, QShortcut, QColor,
                         QPen, QGuiApplication)
from PyQt6.QtWidgets import (
    QDialog, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QGridLayout, QStackedWidget, QListWidget, QListWidgetItem, QComboBox,
    QCheckBox, QRadioButton, QSpinBox, QDoubleSpinBox, QProgressBar,
    QTextEdit, QFileDialog, QAbstractItemView, QSlider, QGroupBox,
    QScrollArea, QFrame, QTableWidget, QTableWidgetItem, QHeaderView)

from .model import (ColourBlobModel, TIERS, TIER_LABEL, TIER_HELP,
                    LAB_BG, LAB_IGNORE, LAB_BLOB, params_of, make_slots,
                    judge, draw, self_check, choose_tier, mask_blobs)
from .project import CBProject, MIN_SHOTS, GOOD_SHOTS, MAX_SHOTS
from .views import ZoomView, zoom_bar, np_to_qimage
from . import infer

C_BG, C_PANEL, C_LINE, C_FIELD = "#0a0c1a", "#121530", "#272c58", "#080a17"
C_TEXT, C_MUTED = "#eef0ff", "#9aa3d0"
C_OK, C_NG, C_WARN, C_BLUE, C_ACCENT = ("#10b981", "#f43f5e", "#f59e0b",
                                         "#4f7cff", "#0ea5a4")

QSS = f"""
QDialog, QWidget#page {{ background: {C_BG}; color: {C_TEXT}; }}
QLabel {{ color: {C_TEXT}; }}
QGroupBox {{ border: 1px solid {C_LINE}; border-radius: 8px; margin-top: 14px;
            color: {C_MUTED}; font-weight: 600; padding: 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextEdit {{
    background: {C_FIELD}; color: {C_TEXT}; border: 1px solid {C_LINE};
    border-radius: 6px; padding: 3px 6px; }}
QComboBox QAbstractItemView {{ background: {C_PANEL}; color: {C_TEXT}; }}
QListWidget, QTableWidget {{ background: {C_FIELD}; color: {C_TEXT};
              border: 1px solid {C_LINE}; border-radius: 6px; }}
QListWidget::item:selected {{ background: #2c3478; }}
QHeaderView::section {{ background: {C_PANEL}; color: {C_MUTED};
                       border: none; padding: 4px; }}
QCheckBox, QRadioButton {{ color: {C_TEXT}; }}
QProgressBar {{ background: {C_FIELD}; border: 1px solid {C_LINE};
               border-radius: 6px; color: {C_TEXT}; text-align: center; }}
QProgressBar::chunk {{ background: {C_OK}; border-radius: 6px; }}
QScrollArea {{ border: none; background: {C_BG}; }}
QScrollArea > QWidget > QWidget {{ background: {C_BG}; }}
QSlider::groove:horizontal {{ height: 5px; background: {C_LINE};
                             border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {C_BLUE}; width: 14px;
                             margin: -5px 0; border-radius: 7px; }}
"""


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


def hint(text, color=C_MUTED):
    l = QLabel(text)
    l.setWordWrap(True)
    l.setStyleSheet(f"color: {color}; font-size: 9pt;")
    return l


def title(text):
    l = QLabel(text)
    l.setStyleSheet("font-size: 14pt; font-weight: 700;")
    return l


def row(widgets, stretch=False):
    r = QHBoxLayout()
    for w in widgets:
        if isinstance(w, QWidget):
            r.addWidget(w)
        else:
            r.addLayout(w)
    if stretch:
        r.addStretch()
    return r


def thumb(img, size=120, text=None, color=None):
    if img is None:
        return QIcon()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    s = size / max(h, w)
    t = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))),
                   interpolation=cv2.INTER_AREA if s < 1 else
                   cv2.INTER_LINEAR)
    if text:
        bar = np.full((16, t.shape[1], 3), (40, 20, 20), np.uint8)
        cv2.putText(bar, text, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    color or (255, 255, 255), 1, cv2.LINE_AA)
        t = np.vstack([bar, t])
    rgb = cv2.cvtColor(np.ascontiguousarray(t), cv2.COLOR_BGR2RGB)
    return QIcon(QPixmap.fromImage(np_to_qimage(rgb)))


def overlay_mark(img, lab):
    """Picture with the mark drawn (blob green, ignore orange)."""
    out = img.copy()
    if lab is None:
        return out
    g = lab == LAB_BLOB
    o = lab == LAB_IGNORE
    out[g] = (0.55 * out[g] + 0.45 * np.array([60, 220, 60])).astype(np.uint8)
    out[o] = (0.55 * out[o] + 0.45 * np.array([0, 150, 255])).astype(np.uint8)
    cnts, _ = cv2.findContours(g.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _app_message():
    for name in ("__main__", "ui_pyqt6_improved"):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "Message"):
            return mod.Message
    return None


def say(parent, kind, head, body=""):
    M = _app_message()
    if M is not None:
        getattr(M, kind)(parent, head, body)
        return
    from PyQt6.QtWidgets import QMessageBox
    {"error": QMessageBox.critical, "warn": QMessageBox.warning}.get(
        kind, QMessageBox.information)(parent, head, body)


def ask(parent, head, body, yes="Yes", no="No"):
    M = _app_message()
    if M is not None:
        return M.confirm(parent, head, body, yes=yes, no=no)
    from PyQt6.QtWidgets import QMessageBox
    return QMessageBox.question(parent, head, body) == \
        QMessageBox.StandardButton.Yes


class _Bridge(QObject):
    progress = pyqtSignal(int, int)
    log = pyqtSignal(str)
    done = pyqtSignal(object)


# =========================================================================
# the mark editor
# =========================================================================
TOOL_WAND, TOOL_ADD, TOOL_ERASE, TOOL_IGNORE = "wand", "add", "erase", "ign"


class BlobEditor(ZoomView):
    """lab = uint8 mark of the shown shot (0 bg, 255 blob, 128 ignore)."""
    changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent, pan_with_left=False,
                         placeholder="No shot selected")
        self.setMinimumSize(420, 300)
        self.lab = None
        self.tool = TOOL_WAND
        self.brush = 8
        self.wand_tol = 14
        self._work = None             # picture for the magic wand
        self._painting = False
        self._last = None
        self._cur = None
        self._undo = []

    def set_shot(self, img, lab):
        self.set_image(img, keep_view=True)
        self.lab = lab.copy() if lab is not None else (
            np.zeros(img.shape[:2], np.uint8) if img is not None else None)
        self._undo = []
        self._work = None
        if img is not None:
            # magic wand compares colour more than brightness (shadows)
            labc = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0),
                                cv2.COLOR_BGR2LAB).astype(np.float32)
            labc[..., 0] *= 0.45
            self._work = np.clip(labc, 0, 255).astype(np.uint8)
        self.invalidate()

    def _push(self):
        if self.lab is not None:
            self._undo.append(self.lab.copy())
            self._undo = self._undo[-30:]

    def undo(self):
        if self._undo:
            self.lab = self._undo.pop()
            self.invalidate()
            self.changed.emit()

    def clear(self):
        if self.lab is not None:
            self._push()
            self.lab[:] = LAB_BG
            self.invalidate()
            self.changed.emit()

    def set_lab(self, lab):
        if self.lab is not None and lab is not None and \
                lab.shape == self.lab.shape:
            self._push()
            self.lab = lab.copy()
            self.invalidate()
            self.changed.emit()

    def render_overlay(self, x0, y0, x1, y1, dw, dh):
        if self.lab is None:
            return None
        crop = self.lab[y0:y1, x0:x1]
        if not crop.any():
            return None
        m = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_NEAREST)
        ov = np.zeros((dh, dw, 4), np.uint8)
        ov[m == LAB_BLOB] = (60, 230, 90, 110)
        ign = m == LAB_IGNORE
        if ign.any():
            yy, xx = np.mgrid[0:dh, 0:dw]
            stripe = ((xx + yy) // 6) % 2 == 0
            ov[ign & stripe] = (255, 150, 0, 150)
            ov[ign & ~stripe] = (255, 150, 0, 60)
        g = (m == LAB_BLOB).astype(np.uint8)
        cnts, _ = cv2.findContours(g, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, cnts, -1, (255, 255, 255, 255), 1)
        return ov

    def paint_extra(self, p):
        if self.tool != TOOL_WAND and self._cur is not None:
            s = self.scale()
            col = {TOOL_ADD: "#10b981", TOOL_ERASE: "#f43f5e",
                   TOOL_IGNORE: "#f59e0b"}[self.tool]
            p.setPen(QPen(QColor(col), 1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(self.to_widget(*self._cur), self.brush * s,
                          self.brush * s)

    def mousePressEvent(self, e):
        if self.img is None or self.lab is None:
            return
        b = e.button()
        pt = self.to_img(e.position())
        if b == Qt.MouseButton.MiddleButton or (
                b == Qt.MouseButton.RightButton and self.tool != TOOL_WAND):
            self._start_pan(e)
            return
        if self.tool == TOOL_WAND:
            self._wand(pt, add=(b == Qt.MouseButton.LeftButton))
            return
        if b == Qt.MouseButton.LeftButton:
            self._push()
            self._painting = True
            self._last = None
            self._paint(pt)

    def mouseMoveEvent(self, e):
        if self.img is None:
            return
        if self._drag is not None:
            super().mouseMoveEvent(e)
            return
        self._cur = self.to_img(e.position())
        if self._painting:
            self._paint(self._cur)
        else:
            self.update()

    def mouseReleaseEvent(self, e):
        if self._drag is not None:
            super().mouseReleaseEvent(e)
            return
        if self._painting:
            self._painting = False
            self.changed.emit()

    def mouseDoubleClickEvent(self, e):
        pass                                  # double-click = wand twice

    def leaveEvent(self, _e):
        self._cur = None
        self.update()

    def _paint(self, pt):
        p = (int(round(pt[0])), int(round(pt[1])))
        val = {TOOL_ADD: LAB_BLOB, TOOL_ERASE: LAB_BG,
               TOOL_IGNORE: LAB_IGNORE}[self.tool]
        if self._last is not None:
            cv2.line(self.lab, self._last, p, val, max(1, int(2 * self.brush)))
        cv2.circle(self.lab, p, int(self.brush), val, -1)
        self._last = p
        self.invalidate()

    def _wand(self, pt, add=True):
        h, w = self.lab.shape
        x, y = int(round(pt[0])), int(round(pt[1]))
        if not (0 <= x < w and 0 <= y < h) or self._work is None:
            return
        t = int(self.wand_tol)
        ff = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill(self._work.copy(), ff, (x, y), (0, 0, 0),
                      (t, t, t), (t, t, t),
                      8 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
                      | (255 << 8))
        m = ff[1:-1, 1:-1] > 0
        # close tiny gaps (noise, glare dots) inside the picked region
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                       (5, 5))) > 0
        self._push()
        self.lab[m] = LAB_BLOB if add else LAB_BG
        self.invalidate()
        self.changed.emit()


# =========================================================================
class ColourBlobWindow(QDialog):
    STEPS = ["1  Shots", "2  Mark blobs", "3  Train", "4  Blobs + limits",
             "5  Test"]

    def __init__(self, parent, area_dir, grab_region, area_name="area",
                 grab_seq=None):
        super().__init__(parent)
        self.setWindowTitle(f"Colour Blob  -  {area_name}")
        self.setStyleSheet(QSS)
        self.setModal(True)
        self.setWindowFlags(self.windowFlags()
                            | Qt.WindowType.WindowMinMaxButtonsHint
                            | Qt.WindowType.WindowCloseButtonHint)
        self._fitted = False
        self.resize(1280, 820)
        self.area_dir = area_dir
        self.p = CBProject(area_dir)
        if not self.p.exists():
            self.p.save()
        self._region = grab_region
        self._region_seq = grab_seq
        self._last_seq = None
        self._thread = None
        self._stop = False
        self.model = None                 # model of this window
        try:
            if self.p.is_trained():
                self.model = ColourBlobModel.load(self.p.model_dir)
                self.model.set_params(self.p.setup)
        except Exception:                  # noqa: BLE001
            self.model = None
        self._bridge = _Bridge()
        self._bridge.progress.connect(self._train_progress)
        self._bridge.log.connect(self._train_log)
        self._bridge.done.connect(self._train_done)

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
        root.addWidget(self.status)
        self.stack = QStackedWidget()
        root.addWidget(self.stack, stretch=1)
        nav = QHBoxLayout()
        self.btn_back = btn("◀  Back", lambda: self.go(
            self.stack.currentIndex() - 1), "#44444e")
        self.btn_next = btn("Next  ▶", lambda: self.go(
            self.stack.currentIndex() + 1), C_OK)
        self.btn_close = btn("Save and close", self.accept, "#44444e")
        nav.addWidget(self.btn_back)
        nav.addStretch()
        nav.addWidget(self.btn_close)
        nav.addWidget(self.btn_next)
        root.addLayout(nav)
        for build in (self._page_shots, self._page_mark, self._page_train,
                      self._page_blobs, self._page_test):
            w = QWidget()
            w.setObjectName("page")
            build(w)
            sa = QScrollArea()
            sa.setWidgetResizable(True)
            sa.setFrameShape(QFrame.Shape.NoFrame)
            sa.setWidget(w)
            self.stack.addWidget(sa)
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self.editor.undo)
        self._live = QTimer(self)
        self._live.timeout.connect(self._live_tick)
        self._live.start(120)
        self.go(self._first_step())

    # ------------------------------------------------------------ window
    def _screen_rect(self):
        scr = None
        par = self.parentWidget()
        if par is not None and par.window().screen() is not None:
            scr = par.window().screen()
        scr = scr or self.screen() or QGuiApplication.primaryScreen()
        return scr.availableGeometry() if scr is not None else None

    def showEvent(self, ev):
        super().showEvent(ev)
        if not self._fitted:
            self._fitted = True
            QTimer.singleShot(0, self._fit_screen)

    def _fit_screen(self):
        r = self._screen_rect()
        if r is None:
            return
        self.setMaximumSize(r.width(), r.height())
        if r.width() < 1500 or r.height() < 950:
            self.showMaximized()
            return
        w, h = min(1600, int(r.width() * 0.92)), min(1000,
                                                     int(r.height() * 0.92))
        self.resize(w, h)
        self.move(r.x() + (r.width() - w) // 2, r.y() + (r.height() - h) // 2)

    def _first_step(self):
        if len(self.p.shots) < MIN_SHOTS:
            return 0
        if len(self.p.marked()) < len(self.p.shots):
            return 1
        if not self.p.is_current():
            return 2
        return 4

    def go(self, k):
        k = max(0, min(len(self.STEPS) - 1, k))
        cur = self.stack.currentIndex()
        if self._busy() and k != 2:
            say(self, "warn", "Training is running",
                "Wait for it to finish or press Stop first.")
            return
        if cur == 1:
            self._save_mark()
        if k > cur and not self._can_go(k):
            return
        self.stack.setCurrentIndex(k)
        for i, b in enumerate(self.step_btns):
            on = i == k
            b.setStyleSheet(
                f"QPushButton {{ background: {C_ACCENT if on else C_PANEL};"
                f" color: {'white' if on else C_MUTED}; border: 1px solid "
                f"{C_LINE}; border-radius: 7px; padding: 7px; "
                f"font-weight: {700 if on else 500}; }}")
        self.btn_back.setEnabled(k > 0)
        self.btn_next.setVisible(k < len(self.STEPS) - 1)
        if k != 4:
            self._test_live(False)
        (self._enter_shots, self._enter_mark, self._enter_train,
         self._enter_blobs, self._enter_test)[k]()

    def _can_go(self, k):
        if k >= 1 and len(self.p.shots) < MIN_SHOTS:
            say(self, "warn", f"Take at least {MIN_SHOTS} shots",
                f"{GOOD_SHOTS}-6 shots are best: bright, darker, other parts.")
            return False
        if k >= 2 and len(self.p.marked()) < MIN_SHOTS:
            say(self, "warn", "Mark the blobs first",
                f"At least {MIN_SHOTS} shots must have the blob marked.")
            return False
        if k >= 3 and self.model is None:
            say(self, "warn", "Train first", "Press 'Train + self-check'.")
            return False
        return True

    def _set_status(self, t, color=C_TEXT):
        self.status.setStyleSheet(
            f"background: {C_PANEL}; border: 1px solid {C_LINE};"
            f" border-radius: 8px; padding: 8px 12px; font-weight: 600;"
            f" color: {color};")
        self.status.setText(t)

    def _grab(self):
        return self._region() if self._region else None

    def _live_tick(self):
        k = self.stack.currentIndex()
        if self._region is None:
            return
        if k == 0:
            view = self.live_shots
        elif k == 4 and self._live_test:
            view = None
        else:
            return
        if self._region_seq is not None:
            seq = self._region_seq()
            if seq == self._last_seq and (view is None or
                                          view.img is not None):
                return
            self._last_seq = seq
        img = self._grab()
        if img is None:
            if view is not None:
                view.placeholder = "No camera picture"
                view.set_image(None)
            return
        if view is not None:
            view.set_image(img, keep_view=True)
        else:
            self._test_on(img, "live")

    # ============================================================ 1 SHOTS
    def _page_shots(self, w):
        lay = QHBoxLayout(w)
        left = QVBoxLayout()
        left.addWidget(title("Take 4-6 shots of the area"))
        self.live_shots = ZoomView(placeholder="camera")
        self.live_shots.setMinimumSize(320, 220)
        left.addWidget(self.live_shots, stretch=1)
        left.addWidget(zoom_bar(self.live_shots))
        left.addLayout(row([
            btn("📷  Take shot", self._take, C_OK,
                "The area as the camera sees it now"),
            btn("Add shots from files…", self._from_files, "#44444e",
                "Pictures of exactly the area size")]))
        left.addWidget(hint(
            "Show the variation production will have: a bright shot and a "
            "darker one, a part with a little more and a little less glue, "
            "another part / batch, the shadow of the operator's hand.  The "
            "model can only learn what it has seen."))
        lay.addLayout(left, 3)
        right = QVBoxLayout()
        self.lbl_shot_count = QLabel("")
        self.lbl_shot_count.setStyleSheet("font-size: 12pt; font-weight: 700;")
        right.addWidget(self.lbl_shot_count)
        self.lst_shots = QListWidget()
        self.lst_shots.setViewMode(QListWidget.ViewMode.IconMode)
        self.lst_shots.setIconSize(QSize(140, 110))
        self.lst_shots.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.lst_shots.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection)
        self.lst_shots.itemDoubleClicked.connect(self._shot_open)
        right.addWidget(self.lst_shots, stretch=1)
        right.addWidget(hint("Double-click a shot to mark it."))
        right.addWidget(btn("Delete selected", self._del_shots, C_NG))
        lay.addLayout(right, 2)

    def _enter_shots(self):
        self._fill_shots()

    def _fill_shots(self):
        self.lst_shots.clear()
        for s in self.p.shots:
            img = self.p.shot_image(s["id"])
            if img is None:
                continue
            mk = s.get("marked")
            lab = self.p.label(s["id"]) if mk else None
            it = QListWidgetItem(thumb(overlay_mark(img, lab), 140,
                                       s["id"][-7:] + ("  marked" if mk
                                                       else ""),
                                       (90, 220, 0) if mk else (0, 200, 255)),
                                 "")
            it.setData(Qt.ItemDataRole.UserRole, s["id"])
            self.lst_shots.addItem(it)
        n = len(self.p.shots)
        col = C_OK if n >= GOOD_SHOTS else C_WARN
        self.lbl_shot_count.setText(f"{n} shot(s)   ({GOOD_SHOTS}-6 best, "
                                    f"at most {MAX_SHOTS})")
        self.lbl_shot_count.setStyleSheet(f"font-size: 12pt; font-weight: 700;"
                                          f" color: {col};")
        self._set_status(
            "Step 1: take shots of the area with the blob(s) on it."
            if n < GOOD_SHOTS else
            "Enough shots. Next: mark the blobs.", C_TEXT if n < GOOD_SHOTS
            else C_OK)

    def _take(self):
        img = self._grab()
        if img is None:
            say(self, "error", "No camera picture",
                "The camera gives no picture right now (the area must be "
                "fully inside the picture).")
            return
        self._add_shot(img)

    def _add_shot(self, img):
        try:
            self.p.add_shot(img)
        except ValueError as e:
            if "area is" in str(e) and ask(
                    self, "The area size changed", f"{e}\n\nDelete all shots "
                    "and start again with the new area?", yes="Start again",
                    no="Cancel"):
                for s in list(self.p.shots):
                    self.p.remove_shot(s["id"])
                self.p.add_shot(img)
            else:
                say(self, "warn", "Shot not added", str(e))
                return
        self._fill_shots()
        self.lst_shots.scrollToBottom()

    def _from_files(self):
        fs, _ = QFileDialog.getOpenFileNames(
            self, "Shots of the area", "",
            "Pictures (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        for f in fs:
            img = cv2.imread(f, cv2.IMREAD_COLOR)
            if img is not None:
                self._add_shot(img)

    def _del_shots(self):
        ids = [i.data(Qt.ItemDataRole.UserRole)
               for i in self.lst_shots.selectedItems()]
        if ids and ask(self, f"Delete {len(ids)} shot(s)?",
                       "Their marks are deleted too.", yes="Delete",
                       no="Keep"):
            for sid in ids:
                self.p.remove_shot(sid)
            self._fill_shots()

    def _shot_open(self, item):
        self._open_sid = item.data(Qt.ItemDataRole.UserRole)
        self.go(1)

    # ============================================================ 2 MARK
    def _page_mark(self, w):
        lay = QHBoxLayout(w)
        left = QVBoxLayout()
        left.addWidget(QLabel("Shots"))
        self.lst_mark = QListWidget()
        self.lst_mark.setIconSize(QSize(120, 90))
        self.lst_mark.setFixedWidth(170)
        self.lst_mark.currentRowChanged.connect(self._mark_pick)
        left.addWidget(self.lst_mark, stretch=1)
        lay.addLayout(left)
        mid = QVBoxLayout()
        self.editor = BlobEditor()
        self.editor.changed.connect(self._mark_changed)
        mid.addWidget(self.editor, stretch=1)
        mid.addWidget(zoom_bar(self.editor, hint=False))
        mid.addWidget(hint(
            "Magic wand: LEFT click on the blob adds the area of that colour, "
            "RIGHT click removes it.  Mark the WHOLE blob, its shadowed and "
            "shiny parts too.  Ignore = places that must not teach anything "
            "(screws, labels, a reflection).  Wheel = zoom, middle button = "
            "move, Ctrl+Z = undo."))
        lay.addLayout(mid, stretch=1)
        right = QVBoxLayout()
        gb = QGroupBox("Tool")
        g = QVBoxLayout(gb)
        self.tool_btns = {}
        for key, txt, tip in (
                (TOOL_WAND, "✦  Magic wand", "Click on the blob"),
                (TOOL_ADD, "✚  Brush: blob", "Paint what is blob"),
                (TOOL_ERASE, "✖  Brush: erase", "Paint what is NOT blob"),
                (TOOL_IGNORE, "▨  Brush: ignore",
                 "Paint what must not teach anything")):
            b = QRadioButton(txt)
            b.setToolTip(tip)
            b.toggled.connect(lambda on, k=key: on and setattr(
                self.editor, "tool", k))
            g.addWidget(b)
            self.tool_btns[key] = b
        g.addWidget(QLabel("Wand tolerance"))
        self.sl_tol = QSlider(Qt.Orientation.Horizontal)
        self.sl_tol.setRange(2, 60)
        self.sl_tol.setValue(14)
        self.sl_tol.valueChanged.connect(
            lambda v: setattr(self.editor, "wand_tol", v))
        g.addWidget(self.sl_tol)
        g.addWidget(QLabel("Brush size"))
        self.sl_brush = QSlider(Qt.Orientation.Horizontal)
        self.sl_brush.setRange(1, 60)
        self.sl_brush.setValue(8)
        self.sl_brush.valueChanged.connect(
            lambda v: setattr(self.editor, "brush", v))
        g.addWidget(self.sl_brush)
        right.addWidget(gb)
        gb2 = QGroupBox("Faster")
        g2 = QVBoxLayout(gb2)
        g2.addWidget(btn("Copy mark of previous shot", self._mark_copy_prev,
                         "#44444e", "The area is fixed: the blobs are at "
                         "about the same place - copy, then correct"))
        self.btn_mark_model = btn("Mark with the model", self._mark_model,
                                  "#44444e", "After a first training: the "
                                  "model marks this shot, you correct it")
        g2.addWidget(self.btn_mark_model)
        g2.addWidget(btn("Clear this mark", self.editor.clear, C_NG))
        right.addWidget(gb2)
        self.lbl_mark_info = hint("")
        right.addWidget(self.lbl_mark_info)
        right.addStretch()
        lay.addLayout(right)
        self.tool_btns[TOOL_WAND].setChecked(True)
        self._mark_sid = None
        self._open_sid = None

    def _enter_mark(self):
        self.lst_mark.blockSignals(True)
        self.lst_mark.clear()
        for s in self.p.shots:
            img = self.p.shot_image(s["id"])
            mk = s.get("marked")
            it = QListWidgetItem(thumb(
                overlay_mark(img, self.p.label(s["id"]) if mk else None), 120,
                s["id"][-7:], (90, 220, 0) if mk else (0, 200, 255)), "")
            it.setData(Qt.ItemDataRole.UserRole, s["id"])
            self.lst_mark.addItem(it)
        self.lst_mark.blockSignals(False)
        ids = [s["id"] for s in self.p.shots]
        first = ids.index(self._open_sid) if self._open_sid in ids else next(
            (i for i, s in enumerate(self.p.shots) if not s.get("marked")), 0)
        self._open_sid = None
        if self.lst_mark.count():
            self.lst_mark.setCurrentRow(first)
            self._mark_pick(first)
        self.btn_mark_model.setEnabled(self.model is not None)
        self._set_status("Step 2: mark the blob(s) in every shot (magic wand "
                         "on the blob, correct with the brushes).")

    def _mark_pick(self, r):
        self._save_mark()
        if r < 0 or r >= self.lst_mark.count():
            return
        sid = self.lst_mark.item(r).data(Qt.ItemDataRole.UserRole)
        self._mark_sid = sid
        self.editor.set_shot(self.p.shot_image(sid), self.p.label(sid))
        self._mark_info()

    def _save_mark(self):
        if self._mark_sid is None or self.editor.lab is None:
            return
        try:
            self.p.set_label(self._mark_sid, self.editor.lab)
        except KeyError:
            return
        r = self.lst_mark.currentRow()
        if 0 <= r < self.lst_mark.count() and self.editor.img is not None:
            mk = self.p.shot(self._mark_sid).get("marked")
            self.lst_mark.item(r).setIcon(thumb(
                overlay_mark(self.editor.img, self.editor.lab), 120,
                self._mark_sid[-7:], (90, 220, 0) if mk else (0, 200, 255)))

    def _mark_changed(self):
        self._save_mark()
        self._mark_info()

    def _mark_info(self):
        lab = self.editor.lab
        if lab is None:
            self.lbl_mark_info.setText("")
            return
        bl = mask_blobs(lab, params_of(self.p.setup))
        n_ok = len(self.p.marked())
        self.lbl_mark_info.setText(
            f"This shot: {len(bl)} blob(s), "
            f"{int((lab == LAB_BLOB).sum())} px marked, "
            f"{int((lab == LAB_IGNORE).sum())} px ignored.\n"
            f"Marked shots: {n_ok} of {len(self.p.shots)}.")

    def _mark_copy_prev(self):
        r = self.lst_mark.currentRow()
        for k in range(r - 1, -1, -1):
            sid = self.lst_mark.item(k).data(Qt.ItemDataRole.UserRole)
            if self.p.shot(sid).get("marked"):
                lab = self.p.label(sid)
                if self.editor.lab is not None and \
                        lab.shape == self.editor.lab.shape:
                    self.editor.set_lab(lab)
                return
        say(self, "warn", "No marked shot before this one")

    def _mark_model(self):
        if self.model is None or self.editor.img is None:
            return
        res = self.model.predict(self.editor.img, "accurate")
        lab = self.editor.lab.copy()
        keep_ign = lab == LAB_IGNORE
        lab[:] = LAB_BG
        lab[res.mask > 0] = LAB_BLOB
        lab[keep_ign] = LAB_IGNORE
        self.editor.set_lab(lab)
        self._set_status("Marked by the model - check the edges and correct "
                         "with the brushes.", C_OK)

    # ============================================================ 3 TRAIN
    def _page_train(self, w):
        lay = QHBoxLayout(w)
        left = QVBoxLayout()
        left.addWidget(title("How much may change?"))
        gb = QGroupBox("Variation the model must accept")
        g = QGridLayout(gb)
        self.sl_light = QSlider(Qt.Orientation.Horizontal)
        self.sl_light.setRange(0, 80)
        self.lbl_light = QLabel("")
        self.sl_light.valueChanged.connect(
            lambda v: self.lbl_light.setText(f"± {v} %"))
        g.addWidget(QLabel("Light / shadow"), 0, 0)
        g.addWidget(self.sl_light, 0, 1)
        g.addWidget(self.lbl_light, 0, 2)
        g.addWidget(hint("How much darker or brighter than in the shots a "
                         "blob may still be (shadow, lamp ageing)."), 1, 0,
                    1, 3)
        self.sl_color = QSlider(Qt.Orientation.Horizontal)
        self.sl_color.setRange(5, 25)
        self.lbl_color = QLabel("")
        self.sl_color.valueChanged.connect(lambda v: self.lbl_color.setText(
            ("strict" if v <= 7 else "normal" if v <= 12 else "loose"
             if v <= 18 else "very loose") + f"  ({v / 10:.1f}x)"))
        g.addWidget(QLabel("Colour of the blob"), 2, 0)
        g.addWidget(self.sl_color, 2, 1)
        g.addWidget(self.lbl_color, 2, 2)
        g.addWidget(hint("How much the colour itself may differ (batches, "
                         "thickness).  Looser finds more, but also more "
                         "background."), 3, 0, 1, 3)
        self.chk_gloss = QCheckBox("Glossy blob (wet glue, grease) - fill "
                                   "glare spots")
        self.chk_bgch = QCheckBox("Background may change (other material / "
                                  "colour) - decide by the blob colour only")
        g.addWidget(self.chk_gloss, 4, 0, 1, 3)
        g.addWidget(self.chk_bgch, 5, 0, 1, 3)
        self.sp_band = QSpinBox()
        self.sp_band.setRange(0, 15)
        self.sp_band.setSuffix(" px")
        self.sp_band.setToolTip("Pixels along the drawn edge that are not "
                                "used to learn (hand-drawn edges are never "
                                "exact).")
        self.cmb_noise = QComboBox()
        for txt, v in (("Auto (chosen by training)", -1.0), ("Off", 0.0),
                       ("Light", 1.0), ("Medium", 2.0), ("Strong", 3.5)):
            self.cmb_noise.addItem(txt, v)
        self.cmb_noise.setToolTip(
            "Smooths camera noise before the colour test.  Needed when the "
            "blob colour is close to the background (webcams, low light); "
            "Auto tries each level on your marks and keeps the best.")
        self.sp_shades = QSpinBox()
        self.sp_shades.setRange(1, 6)
        self.sp_shades.setToolTip("Most different shades of the blob colour")
        g.addWidget(QLabel("Edge band"), 6, 0)
        g.addWidget(self.sp_band, 6, 1)
        g.addWidget(QLabel("Most shades"), 7, 0)
        g.addWidget(self.sp_shades, 7, 1)
        g.addWidget(QLabel("Camera noise smoothing"), 8, 0)
        g.addWidget(self.cmb_noise, 8, 1, 1, 2)
        left.addWidget(gb)
        gb2 = QGroupBox("Technique")
        g2 = QGridLayout(gb2)
        self.cmb_tier = QComboBox()
        self.cmb_tier.addItem("Auto (fastest that is accurate enough)", "auto")
        for t in TIERS:
            self.cmb_tier.addItem(TIER_LABEL[t], t)
        self.cmb_tier.currentIndexChanged.connect(self._tier_changed)
        g2.addWidget(self.cmb_tier, 0, 0, 1, 2)
        self.lbl_tier_help = hint("")
        g2.addWidget(self.lbl_tier_help, 1, 0, 1, 2)
        self.sp_tol = QDoubleSpinBox()
        self.sp_tol.setRange(0.5, 50)
        self.sp_tol.setSuffix(" %")
        self.sp_time = QSpinBox()
        self.sp_time.setRange(5, 5000)
        self.sp_time.setSuffix(" ms")
        g2.addWidget(QLabel("Auto: area error at most"), 2, 0)
        g2.addWidget(self.sp_tol, 2, 1)
        g2.addWidget(QLabel("Auto: time at most"), 3, 0)
        g2.addWidget(self.sp_time, 3, 1)
        left.addWidget(gb2)
        left.addLayout(row([
            btn("▶  Train + self-check", lambda: self._train(True), C_OK,
                "Trains, then measures every technique with each shot left "
                "out once (honest numbers).  2-30 s."),
            btn("Train only", lambda: self._train(False), "#44444e",
                "Quick: no self-check"),
        ]))
        self.btn_stop = btn("■  Stop", self._stop_train, C_NG)
        left.addWidget(self.btn_stop)
        self.pb = QProgressBar()
        left.addWidget(self.pb)
        left.addStretch()
        lay.addLayout(left, 2)
        right = QVBoxLayout()
        right.addWidget(title("Result"))
        self.tbl_sc = QTableWidget(len(TIERS), 6)
        self.tbl_sc.setHorizontalHeaderLabels(
            ["Technique", "Time", "Area err. mean", "Area err. worst",
             "Overlap", ""])
        self.tbl_sc.setToolTip("Measured on shots the model did NOT learn "
                               "from (each shot left out once).  Overlap = "
                               "how well the found blob covers the marked "
                               "one.")
        self.tbl_sc.verticalHeader().setVisible(False)
        self.tbl_sc.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_sc.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self.tbl_sc.setFixedHeight(32 + 30 * len(TIERS))
        right.addWidget(self.tbl_sc)
        self.lbl_choice = QLabel("")
        self.lbl_choice.setWordWrap(True)
        self.lbl_choice.setStyleSheet("font-size: 11pt; font-weight: 700;")
        self.lbl_choice.setMinimumHeight(52)
        right.addWidget(self.lbl_choice)
        self.txt_train = QTextEdit()
        self.txt_train.setReadOnly(True)
        right.addWidget(self.txt_train, stretch=1)
        lay.addLayout(right, 3)

    def _enter_train(self):
        s = self.p.setup
        self.sl_light.setValue(int(round(100 * float(s["light_var"]))))
        self.sl_color.setValue(int(round(10 * float(s["color_var"]))))
        self.chk_gloss.setChecked(bool(s["glossy"]))
        self.chk_bgch.setChecked(bool(s["bg_may_change"]))
        self.sp_band.setValue(int(s["edge_band"]))
        self.sp_shades.setValue(int(s["max_shades"]))
        nv = float(s.get("noise", -1.0))
        self.cmb_noise.setCurrentIndex(max(0, min(
            range(self.cmb_noise.count()),
            key=lambda i: abs(self.cmb_noise.itemData(i) - nv))))
        self.cmb_tier.setCurrentIndex(max(0, self.cmb_tier.findData(
            s.get("tier", "auto"))))
        self.sp_tol.setValue(float(s["area_tol_pct"]))
        self.sp_time.setValue(int(s["time_limit_ms"]))
        self._tier_changed()
        self._show_selfcheck()
        self._train_buttons()
        st = ("Trained and up to date." if self.p.is_current() else
              "Changed since the last training - train again."
              if self.p.is_trained() else "Not trained yet.")
        self._set_status(f"Step 3: set the variation and press Train + "
                         f"self-check.   {st}",
                         C_OK if self.p.is_current() else C_TEXT)

    def _tier_changed(self):
        t = self.cmb_tier.currentData() or "auto"
        self.lbl_tier_help.setText(
            TIER_HELP.get(t, "The self-check measures every technique on "
                             "your shots and picks the fastest one within "
                             "the area error and the time below."))

    def _read_train_form(self):
        s = self.p.setup
        s["light_var"] = self.sl_light.value() / 100.0
        s["color_var"] = self.sl_color.value() / 10.0
        s["glossy"] = self.chk_gloss.isChecked()
        s["bg_may_change"] = self.chk_bgch.isChecked()
        s["edge_band"] = int(self.sp_band.value())
        s["max_shades"] = int(self.sp_shades.value())
        s["noise"] = float(self.cmb_noise.currentData())
        s["tier"] = self.cmb_tier.currentData() or "auto"
        s["area_tol_pct"] = float(self.sp_tol.value())
        s["time_limit_ms"] = int(self.sp_time.value())
        if self.p.data.get("selfcheck"):
            self.p.data["auto_tier"] = choose_tier(self.p.data["selfcheck"],
                                                   params_of(s))
        self.p.save()
        if self.model is not None:
            self.model.set_params(s)

    def _busy(self):
        return self._thread is not None and self._thread.is_alive()

    def _train_buttons(self):
        run = self._busy()
        self.btn_stop.setEnabled(run)
        self.btn_close.setEnabled(not run)

    def _train(self, check):
        if self._busy():
            return
        self._read_train_form()
        imgs, labs, ids = self.p.training_data()
        if len(imgs) < MIN_SHOTS:
            say(self, "warn", "Mark the blobs first",
                f"At least {MIN_SHOTS} marked shots are needed.")
            return
        setup = dict(self.p.setup)
        ref = self.p.ref_index(ids)
        self._stop = False
        n_steps = (len(imgs) if check else 0) + 1
        self.pb.setRange(0, n_steps)
        self.pb.setValue(0)
        self.txt_train.clear()
        self._set_status("Training…" + (" then the self-check (each shot "
                                        "left out once)." if check else ""),
                         C_WARN)

        def work():
            try:
                m = ColourBlobModel(setup)
                rep = m.train(imgs, labs, log=self._bridge.log.emit)
                self._bridge.progress.emit(1, n_steps)
                p = params_of(setup)
                slots = make_slots(labs, p, ref, old=setup.get("slots"))
                sc, best = None, None
                if check:
                    sc, best = self_check(
                        imgs, labs, setup,
                        progress=lambda d, t: self._bridge.progress.emit(
                            1 + d, n_steps),
                        stop=lambda: self._stop)
                self._bridge.done.emit(("ok", m, rep, slots, sc, best))
            except Exception as e:                   # noqa: BLE001
                self._bridge.done.emit(("err", f"{type(e).__name__}: {e}"))
        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()
        self._train_buttons()

    def _stop_train(self):
        self._stop = True
        self._set_status("Stopping after the current step…", C_WARN)

    def _train_progress(self, d, t):
        self.pb.setMaximum(t)
        self.pb.setValue(d)

    def _train_log(self, t):
        self.txt_train.append(t)

    def _train_done(self, res):
        self._thread = None
        self._train_buttons()
        if res[0] != "ok":
            self._set_status("Training failed: " + res[1][:200], C_NG)
            say(self, "error", "Training failed", res[1])
            return
        _, m, rep, slots, sc, best = res
        try:
            m.save(self.p.model_dir)
        except Exception as e:                       # noqa: BLE001
            say(self, "error", "Model not saved", str(e))
            return
        self.model = m
        s = self.p.setup
        s["slots"] = slots
        self.p.data["trained_sig"] = self.p.signature()
        if sc:
            self.p.data["selfcheck"] = sc
            self.p.data["auto_tier"] = best
        self.p.save()
        m.set_params(s)
        infer.forget(self.area_dir)
        lines = [f"Trained in {rep.get('seconds')} s on {rep['shots']} shots "
                 f"({rep['blob_px']} blob px, {rep['bg_px']} background px).",
                 f"Blob colour: {rep['shades']} shade(s).  Background: "
                 + (f"{rep['bg_colours']} colour(s)." if rep['bg_colours']
                    else "not used."),
                 f"Pixel classifier (Accurate / Max): "
                 + ({"cv_forest": "OpenCV forest", "sk_forest":
                     "scikit-learn forest", "mlp": "small network"}.get(
                     rep.get("rf_kind"), "yes") if rep.get("rf")
                    else "not used (see the lines above)") + ".",
                 f"Camera noise smoothing: {rep.get('noise_sigma', 0):g} px.",
                 "Shape finder: " + ("trained." if rep.get("shape_finder")
                                     else "not used (see the lines above)."),
                 f"{len(slots)} blob(s) taught from the reference shot."]
        if rep["colour_false_pct"] > 1.0:
            lines.append(f"WARNING: {rep['colour_false_pct']:.1f}% of the "
                         "background has the blob colour - use Accurate / "
                         "Max, mark that place 'ignore', or make the colour "
                         "stricter.")
        if rep["colour_false_pct"] > 1.0:
            lines.append("TIP: other things have the blob colour (hair, "
                         "beard, text, shadow).  If the blob has its own "
                         "SHAPE (lens, hole, tongue, dot), use the technique "
                         "'Shape finder': it finds candidate regions and "
                         "keeps the ones that look like your marks.  Auto "
                         "picks it when it is the best in the table.")
        if rep["colour_miss_pct"] > 5.0:
            lines.append(f"WARNING: {rep['colour_miss_pct']:.1f}% of the "
                         "blob pixels are outside the learned colour - "
                         "loosen the colour or check the marks.")
        self.txt_train.append("\n".join(lines))
        self._show_selfcheck()
        self._set_status("Trained.  Next: check the blobs and set the area "
                         "limits.", C_OK)

    def _show_selfcheck(self):
        sc = self.p.data.get("selfcheck") or {}
        p = params_of(self.p.setup)
        chosen = self.p.run_tier()
        for r, t in enumerate(TIERS):
            v = sc.get(t)
            cells = [t.capitalize()] + ([f"{v['ms']:.0f} ms",
                                        f"{v['err_mean']:.1f} %",
                                        f"{v['err_worst']:.1f} %",
                                        f"{100 * v['iou']:.1f} %"]
                                       if v else ["-"] * 4)
            ok = bool(v) and v["err_worst"] <= p["area_tol_pct"] and \
                v["ms"] <= p["time_limit_ms"] and v.get("iou", 1.0) >= 0.7
            cells.append(("◀ used" if t == chosen else "") +
                         ("  ✓" if ok else "  ✗" if v else ""))
            for c, txt in enumerate(cells):
                it = QTableWidgetItem(txt)
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if t == chosen:
                    it.setForeground(QColor(C_OK))
                self.tbl_sc.setItem(r, c, it)
        if not sc:
            self.lbl_choice.setText("No self-check yet: the run uses "
                                    f"{TIER_LABEL.get(chosen, chosen)}.")
        else:
            src = "chosen by Auto" if p["tier"] == "auto" else "set by you"
            self.lbl_choice.setText(
                f"Run technique: {TIER_LABEL.get(chosen, chosen)} ({src}).  "
                "The numbers come from shots the model did NOT learn from.")

    # ============================================================ 4 BLOBS
    def _page_blobs(self, w):
        lay = QHBoxLayout(w)
        left = QVBoxLayout()
        left.addWidget(title("Taught blobs"))
        self.view_ref = ZoomView(placeholder="reference shot")
        left.addWidget(self.view_ref, stretch=1)
        left.addWidget(zoom_bar(self.view_ref, hint=False))
        rr = QHBoxLayout()
        rr.addWidget(QLabel("Reference shot (blob places):"))
        self.cmb_ref = QComboBox()
        self.cmb_ref.currentIndexChanged.connect(self._ref_changed)
        rr.addWidget(self.cmb_ref, stretch=1)
        rr.addWidget(btn("Make blobs from the marks", self._remake_slots,
                         "#44444e", "Places from the reference shot, area "
                         "range from all marked shots"))
        left.addLayout(rr)
        lay.addLayout(left, 3)
        right = QVBoxLayout()
        self.tbl_slots = QTableWidget(0, 5)
        self.tbl_slots.setHorizontalHeaderLabels(
            ["Blob", "Taught area", "Seen in shots", "Min", "Max"])
        self.tbl_slots.verticalHeader().setVisible(False)
        self.tbl_slots.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_slots.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self.tbl_slots.setMinimumHeight(150)
        right.addWidget(self.tbl_slots)
        r2 = QHBoxLayout()
        r2.addWidget(QLabel("All limits: seen range ±"))
        self.sp_slot_tol = QDoubleSpinBox()
        self.sp_slot_tol.setRange(0, 200)
        self.sp_slot_tol.setSuffix(" %")
        r2.addWidget(self.sp_slot_tol)
        r2.addWidget(btn("Apply", self._apply_slot_tol, "#44444e"))
        r2.addStretch()
        right.addLayout(r2)
        gb = QGroupBox("Rules")
        g = QGridLayout(gb)
        self.cmb_id = QComboBox()
        self.cmb_id.addItem("by position (each blob has its place)",
                            "position")
        self.cmb_id.addItem("anywhere in the area (largest = blob 1)", "size")
        self.chk_shape = QCheckBox("Only blobs SHAPED like the marked ones "
                                   "(others ignored)")
        self.chk_shape.setToolTip(
            "Roundness, dents, length/width and spread are learned from "
            "your marks.  A dark beard, text or shadow of the same colour "
            "but another shape is ignored (drawn thin grey).")
        self.cmb_shape_tol = QComboBox()
        for txt, v in (("strict", 0.6), ("normal", 1.0), ("loose", 1.6),
                       ("very loose", 2.5)):
            self.cmb_shape_tol.addItem(txt, v)
        self.sp_size_tol = QSpinBox()
        self.sp_size_tol.setRange(0, 500)
        self.sp_size_tol.setSuffix(" %")
        self.sp_size_tol.setSpecialValueText("size not checked")
        self.sp_size_tol.setToolTip("A blob smaller / bigger than the marked "
                                    "ones by more than this is ignored")
        self.chk_largest = QCheckBox("Keep only the largest ('Most blobs'); "
                                     "smaller look-alikes are ignored")
        self.sp_maxb = QSpinBox()
        self.sp_maxb.setRange(0, 999)
        self.sp_maxb.setSpecialValueText("as taught")
        self.chk_extra = QCheckBox("A blob that was not taught = NG")
        self.sp_minb = QSpinBox()
        self.sp_minb.setRange(1, 10 ** 7)
        self.sp_minb.setSuffix(" px")
        self.sp_merge = QSpinBox()
        self.sp_merge.setRange(0, 500)
        self.sp_merge.setSuffix(" px")
        self.chk_fill = QCheckBox("Fill holes inside a blob")
        self.sp_tmin = QDoubleSpinBox()
        self.sp_tmax = QDoubleSpinBox()
        for sp in (self.sp_tmin, self.sp_tmax):
            sp.setRange(0, 10 ** 8)
            sp.setDecimals(0)
            sp.setSuffix(" px")
            sp.setSpecialValueText("off")
        self.sp_mm = QDoubleSpinBox()
        self.sp_mm.setRange(0, 100)
        self.sp_mm.setDecimals(5)
        self.sp_mm.setSingleStep(0.001)
        self.sp_mm.setSpecialValueText("pixels only")
        self.sp_mm.setSuffix(" mm/px")
        items = [("Blob place", self.cmb_id), ("", self.chk_shape),
                 ("Shape similarity", self.cmb_shape_tol),
                 ("Size range around marked", self.sp_size_tol),
                 ("Most blobs", self.sp_maxb), ("", self.chk_largest),
                 ("", self.chk_extra), ("Smallest blob", self.sp_minb),
                 ("Join pieces closer than", self.sp_merge),
                 ("", self.chk_fill), ("Total area at least", self.sp_tmin),
                 ("Total area at most", self.sp_tmax),
                 ("Size of one pixel", self.sp_mm)]
        for i, (lbl, wdg) in enumerate(items):
            if lbl:
                g.addWidget(QLabel(lbl), i, 0)
                g.addWidget(wdg, i, 1)
            else:
                g.addWidget(wdg, i, 0, 1, 2)
        right.addWidget(gb)
        gb2 = QGroupBox("Sensitivity and safety")
        g2 = QGridLayout(gb2)
        self.sp_hi = QDoubleSpinBox()
        self.sp_lo = QDoubleSpinBox()
        for sp in (self.sp_hi, self.sp_lo):
            sp.setRange(0.05, 0.98)
            sp.setSingleStep(0.05)
        self.sp_smooth = QSpinBox()
        self.sp_smooth.setRange(0, 10)
        self.sp_smooth.setSuffix(" px")
        self.sp_unsure = QSpinBox()
        self.sp_unsure.setRange(1, 100)
        self.sp_unsure.setSuffix(" %")
        self.sp_near = QSpinBox()
        self.sp_near.setRange(0, 2000)
        self.sp_near.setSuffix(" px")
        self.sp_near.setSpecialValueText("whole area")
        self.sp_grow = QSpinBox()
        self.sp_grow.setRange(0, 200)
        self.sp_grow.setSuffix(" px")
        self.sp_grow.setSpecialValueText("no limit")
        self.chk_light = QCheckBox("NG when the light is out of the taught "
                                   "range")
        self.chk_drift = QCheckBox("NG when the colour cast is too big "
                                   "(Accurate / Max)")
        for i, (lbl, wdg, tip) in enumerate((
                ("Sure blob from", self.sp_hi, "Pixels at least this sure "
                 "start a blob"),
                ("Grow blob down to", self.sp_lo, "Connected pixels at "
                 "least this sure are added (shadowed parts)"),
                ("Smooth outline", self.sp_smooth, "Removes specks and "
                 "closes small gaps"),
                ("Unsure area -> NG above", self.sp_unsure, "Share of the "
                 "area that is neither clearly blob nor background"),
                ("Search near marked blobs", self.sp_near, "Look for blobs "
                 "only this far around the places marked in the shots "
                 "(stops look-alike colours elsewhere).  'whole area' = "
                 "everywhere"),
                ("Grow at most", self.sp_grow, "How far a blob may grow "
                 "from its sure part into unsure pixels (shadowed edge)"))):
            l = QLabel(lbl)
            l.setToolTip(tip)
            wdg.setToolTip(tip)
            g2.addWidget(l, i, 0)
            g2.addWidget(wdg, i, 1)
        g2.addWidget(self.chk_light, 6, 0, 1, 2)
        g2.addWidget(self.chk_drift, 7, 0, 1, 2)
        right.addWidget(gb2)
        right.addWidget(hint("These values need no new training; they are "
                             "used by the next run.  Test them in step 5."))
        right.addStretch()
        lay.addLayout(right, 2)
        for wdg in (self.cmb_id, self.sp_maxb, self.chk_extra, self.sp_minb,
                    self.sp_merge, self.chk_fill, self.sp_tmin, self.sp_tmax,
                    self.sp_mm, self.sp_hi, self.sp_lo, self.sp_smooth,
                    self.sp_unsure, self.chk_light, self.chk_drift,
                    self.sp_near, self.sp_grow, self.chk_shape,
                    self.cmb_shape_tol, self.sp_size_tol, self.chk_largest):
            sig = (wdg.currentIndexChanged if isinstance(wdg, QComboBox) else
                   wdg.toggled if isinstance(wdg, QCheckBox) else
                   wdg.valueChanged)
            sig.connect(self._rules_changed)
        self._slot_spins = []
        self._filling = False

    def _enter_blobs(self):
        self._filling = True
        s = self.p.setup
        self.cmb_id.setCurrentIndex(max(0, self.cmb_id.findData(
            s.get("blob_id", "position"))))
        self.sp_maxb.setValue(int(s["max_blobs"]))
        self.chk_shape.setChecked(bool(s.get("shape_filter", False)))
        tv = float(s.get("shape_tol", 1.0))
        self.cmb_shape_tol.setCurrentIndex(min(
            range(self.cmb_shape_tol.count()),
            key=lambda i: abs(self.cmb_shape_tol.itemData(i) - tv)))
        self.sp_size_tol.setValue(int(round(100 * float(s.get("size_tol",
                                                               0.35)))))
        self.chk_largest.setChecked(bool(s.get("keep_largest", False)))
        self.chk_extra.setChecked(bool(s["extra_blob_ng"]))
        self.sp_minb.setValue(int(s["min_blob_area"]))
        self.sp_merge.setValue(int(s["merge_dist"]))
        self.chk_fill.setChecked(bool(s["fill_holes"]))
        self.sp_tmin.setValue(float(s["total_min"]))
        self.sp_tmax.setValue(float(s["total_max"]))
        self.sp_mm.setValue(float(s["mm_per_px"]))
        self.sp_hi.setValue(float(s["thr_hi"]))
        self.sp_lo.setValue(float(s["thr_lo"]))
        self.sp_smooth.setValue(int(s["smooth"]))
        self.sp_unsure.setValue(int(round(100 * float(s["max_uncertain"]))))
        self.sp_near.setValue(int(s.get("near_px", 0)))
        self.sp_grow.setValue(int(s.get("grow_px", 6)))
        self.chk_light.setChecked(bool(s["light_alarm"]))
        self.chk_drift.setChecked(bool(s["drift_alarm"]))
        self.sp_slot_tol.setValue(float(s["slot_tol_pct"]))
        self.cmb_ref.blockSignals(True)
        self.cmb_ref.clear()
        _i, _l, ids = self.p.training_data()
        for sid in ids:
            self.cmb_ref.addItem(sid, sid)
        if ids:
            self.cmb_ref.setCurrentIndex(self.p.ref_index(ids))
        self.cmb_ref.blockSignals(False)
        self._filling = False
        self._fill_slots()
        self._draw_ref()
        self._set_status("Step 4: check the numbered blobs and their area "
                         "limits.  Everything here works without a new "
                         "training.")

    def _fill_slots(self):
        slots = self.p.setup.get("slots") or []
        mm2 = float(self.p.setup.get("mm_per_px") or 0) ** 2
        for r in range(self.tbl_slots.rowCount()):      # old number boxes
            for c in (3, 4):
                old = self.tbl_slots.cellWidget(r, c)
                if old is not None:
                    old.blockSignals(True)
                    self.tbl_slots.removeCellWidget(r, c)
        self.tbl_slots.clearContents()
        self.tbl_slots.setRowCount(len(slots))
        self._slot_spins = []

        def a(v):
            return f"{v:.0f} px" + (f" ({v * mm2:.3f} mm²)" if mm2 > 0 else "")
        for i, s in enumerate(slots):
            for c, txt in enumerate([f"#{i + 1}", a(s["area"]),
                                     f"{min(s['seen']):.0f} - "
                                     f"{max(s['seen']):.0f} px"
                                     if s.get("seen") else "-"]):
                it = QTableWidgetItem(txt)
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.tbl_slots.setItem(i, c, it)
            pair = []
            for c, key in ((3, "min"), (4, "max")):
                sp = QDoubleSpinBox()
                sp.setRange(0, 10 ** 8)
                sp.setDecimals(0)
                sp.setSuffix(" px")
                sp.setValue(float(s[key]))
                sp.valueChanged.connect(
                    lambda v, k=i, kk=key: self._slot_edit(k, kk, v))
                self.tbl_slots.setCellWidget(i, c, sp)
                pair.append(sp)
            self._slot_spins.append(pair)
        self.tbl_slots.setFixedHeight(min(320, 32 + 30 * max(1, len(slots))))

    def _slot_edit(self, i, key, v):
        slots = self.p.setup.get("slots") or []
        if i < len(slots):
            slots[i][key] = float(v)
            slots[i]["user"] = True
            self.p.save()
            if self.model is not None:
                self.model.set_params(self.p.setup)

    def _apply_slot_tol(self):
        t = self.sp_slot_tol.value() / 100.0
        self.p.setup["slot_tol_pct"] = float(self.sp_slot_tol.value())
        for s in self.p.setup.get("slots") or []:
            seen = s.get("seen") or [s["area"]]
            s["min"] = round(min(seen) * (1 - t), 1)
            s["max"] = round(max(seen) * (1 + t), 1)
            s.pop("user", None)
        self.p.save()
        if self.model is not None:
            self.model.set_params(self.p.setup)
        self._fill_slots()

    def _ref_changed(self):
        sid = self.cmb_ref.currentData()
        if sid and sid != self.p.data.get("ref_shot"):
            self.p.data["ref_shot"] = sid
            self._remake_slots()

    def _remake_slots(self):
        imgs, labs, ids = self.p.training_data()
        if not labs:
            return
        p = params_of(self.p.setup)
        self.p.setup["slots"] = make_slots(labs, p, self.p.ref_index(ids),
                                           old=None)
        self.p.save()
        if self.model is not None:
            self.model.set_params(self.p.setup)
        self._fill_slots()
        self._draw_ref()

    def _rules_changed(self, *_a):
        if self._filling:
            return
        s = self.p.setup
        old_shape = (int(s["min_blob_area"]), int(s["merge_dist"]),
                     s.get("blob_id", "position"))
        s["blob_id"] = self.cmb_id.currentData() or "position"
        s["shape_filter"] = self.chk_shape.isChecked()
        s["shape_tol"] = float(self.cmb_shape_tol.currentData())
        s["size_tol"] = self.sp_size_tol.value() / 100.0
        s["keep_largest"] = self.chk_largest.isChecked()
        s["max_blobs"] = int(self.sp_maxb.value())
        s["extra_blob_ng"] = self.chk_extra.isChecked()
        s["min_blob_area"] = int(self.sp_minb.value())
        s["merge_dist"] = int(self.sp_merge.value())
        s["fill_holes"] = self.chk_fill.isChecked()
        s["total_min"] = float(self.sp_tmin.value())
        s["total_max"] = float(self.sp_tmax.value())
        s["mm_per_px"] = float(self.sp_mm.value())
        s["thr_hi"] = float(self.sp_hi.value())
        s["thr_lo"] = float(min(self.sp_lo.value(), self.sp_hi.value() - 0.02))
        s["smooth"] = int(self.sp_smooth.value())
        s["max_uncertain"] = self.sp_unsure.value() / 100.0
        s["near_px"] = int(self.sp_near.value())
        s["grow_px"] = int(self.sp_grow.value())
        s["light_alarm"] = self.chk_light.isChecked()
        s["drift_alarm"] = self.chk_drift.isChecked()
        self.p.save()
        if self.model is not None:
            self.model.set_params(s)
        if old_shape != (int(s["min_blob_area"]), int(s["merge_dist"]),
                         s["blob_id"]):
            # what counts as one blob / how blobs are matched changed:
            # the taught blobs too
            imgs, labs, ids = self.p.training_data()
            if labs:
                s["slots"] = make_slots(labs, params_of(s),
                                        self.p.ref_index(ids),
                                        old=s.get("slots"))
                self.p.save()
                if self.model is not None:
                    self.model.set_params(s)
        self._fill_slots()
        self._draw_ref()

    def _draw_ref(self):
        imgs, labs, ids = self.p.training_data()
        if not imgs:
            self.view_ref.set_image(None)
            return
        i = self.p.ref_index(ids)
        out = overlay_mark(imgs[i], labs[i])
        for k, s in enumerate(self.p.setup.get("slots") or []):
            c = (int(s["center"][0]), int(s["center"][1]))
            sc = max(0.5, out.shape[1] / 700.0)
            txt = f"#{k + 1}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX,
                                          0.7 * sc, 2)
            cv2.rectangle(out, (c[0] - 3, c[1] - th - 5),
                          (c[0] + tw + 3, c[1] + 4), (20, 20, 20), -1)
            cv2.putText(out, txt, c, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * sc,
                        (80, 255, 80), 2, cv2.LINE_AA)
        self.view_ref.set_image(out, keep_view=True)

    # ============================================================ 5 TEST
    def _page_test(self, w):
        lay = QHBoxLayout(w)
        left = QVBoxLayout()
        self.view_test = ZoomView(placeholder="press Test live or pick a "
                                  "shot")
        left.addWidget(self.view_test, stretch=1)
        left.addWidget(zoom_bar(self.view_test))
        lay.addLayout(left, 3)
        right = QVBoxLayout()
        right.addWidget(title("Test"))
        self.cmb_test_tier = QComboBox()
        self.cmb_test_tier.addItem("Run technique", None)
        for t in TIERS:
            self.cmb_test_tier.addItem(TIER_LABEL[t], t)
        right.addWidget(QLabel("Technique"))
        right.addWidget(self.cmb_test_tier)
        self.chk_prob = QCheckBox("Show how sure each pixel is (heat map)")
        right.addWidget(self.chk_prob)
        self.btn_live = btn("▶  Test live", lambda: self._test_live(
            not self._live_test), C_OK, "Runs on every new camera picture")
        right.addWidget(self.btn_live)
        right.addWidget(btn("Test the camera picture once",
                            self._test_once, "#44444e"))
        right.addWidget(QLabel("Or a stored shot:"))
        self.lst_test = QListWidget()
        self.lst_test.setIconSize(QSize(110, 80))
        self.lst_test.setMaximumHeight(220)
        self.lst_test.itemClicked.connect(self._test_shot)
        right.addWidget(self.lst_test)
        right.addWidget(btn("Add the current camera picture as a shot",
                            self._test_add_shot, "#44444e",
                            "A picture the model got wrong: add it, mark it "
                            "and train again"))
        self.txt_test = QTextEdit()
        self.txt_test.setReadOnly(True)
        right.addWidget(self.txt_test, stretch=1)
        lay.addLayout(right, 2)
        self._live_test = False
        self._last_test_img = None

    def _enter_test(self):
        self.lst_test.clear()
        for s in self.p.shots:
            img = self.p.shot_image(s["id"])
            it = QListWidgetItem(thumb(img, 110, s["id"][-7:]), "")
            it.setData(Qt.ItemDataRole.UserRole, s["id"])
            self.lst_test.addItem(it)
        self._set_status("Step 5: test on the live camera.  A wrong result? "
                         "Add that picture as a shot, mark it, train again.")

    def _test_live(self, on):
        self._live_test = bool(on) and self.model is not None
        if hasattr(self, "btn_live"):
            self.btn_live.setText("■  Stop live" if self._live_test
                                  else "▶  Test live")
        self._last_seq = None

    def _test_once(self):
        img = self._grab()
        if img is None:
            say(self, "error", "No camera picture")
            return
        self._test_on(img, "camera")

    def _test_shot(self, item):
        self._test_live(False)
        sid = item.data(Qt.ItemDataRole.UserRole)
        self._test_on(self.p.shot_image(sid), f"shot {sid[-7:]}")

    def _test_add_shot(self):
        img = self._last_test_img if self._last_test_img is not None \
            else self._grab()
        if img is None:
            say(self, "error", "No camera picture")
            return
        self._add_shot(img)
        self._enter_test()
        self._set_status("Shot added.  Mark it in step 2 and train again.",
                         C_OK)

    def _test_on(self, img, src):
        if self.model is None or img is None:
            return
        tier = self.cmb_test_tier.currentData() or self.p.run_tier()
        try:
            res = self.model.predict(img, tier)
        except Exception as e:                       # noqa: BLE001
            self.txt_test.setPlainText(f"Error: {e}")
            return
        p = self.model.p
        jd = judge(res, p, self.model)
        self._last_test_img = img
        self.view_test.set_image(draw(img, res, jd, p,
                                      show_prob=self.chk_prob.isChecked()),
                                 keep_view=True)
        mm2 = float(p.get("mm_per_px") or 0) ** 2
        lines = [f"{'OK' if jd['ok'] else 'NG'}   ({src}, "
                 f"{TIER_LABEL.get(tier, tier)}, {res.ms:.0f} ms)", ""]
        slots = p.get("slots") or []
        order = sorted(range(len(res.blobs)), key=lambda i: (
            jd["blobs"][i]["slot"] is None, jd["blobs"][i]["slot"] or 0))
        for i in order:
            b = res.blobs[i]
            inf = jd["blobs"][i]
            num = f"#{inf['slot'] + 1}" if inf["slot"] is not None else "?"
            lim = ""
            if inf["slot"] is not None and inf["slot"] < len(slots):
                s = slots[inf["slot"]]
                lim = f"   allowed {s['min']:.0f}-{s['max']:.0f}"
            a = b["area"]
            lines.append(f"{num}  area {a:.0f} px"
                         + (f" = {a * mm2:.3f} mm²" if mm2 > 0 else "")
                         + f"  (strict {b['strict']}, loose {b['loose']})"
                         + lim + ("" if inf["ok"] else f"   NG {inf['why']}"))
        lines += ["", f"total {jd['total']:.0f} px   unsure "
                  f"{100 * res.uncertain:.1f}%   glare {100 * res.glare:.1f}%"
                  f"   brightness {res.gray:.0f}"
                  + (f"   colour cast {100 * res.drift:.1f}%"
                     if res.adapted or res.drift_bad else "")]
        if res.rejected:
            why = {}
            for rj in res.rejected:
                k = rj["why"].split(" (")[0]
                why[k] = why.get(k, 0) + 1
            lines += ["", f"ignored (thin grey): {len(res.rejected)}  - "
                      + ", ".join(f"{v} {k}" for k, v in why.items())]
        if jd["text"]:
            lines += ["", "Why NG:"] + ["  - " + t for t in jd["text"]]
        self.txt_test.setPlainText("\n".join(lines))

    # ============================================================ close
    def accept(self):
        if self._busy():
            if not ask(self, "Training is running",
                       "Stop it and close?", yes="Stop and close",
                       no="Wait"):
                return
            self._stop = True
            self._thread.join(timeout=60)
        if self.stack.currentIndex() == 1:
            self._save_mark()
        if self.stack.currentIndex() == 2:
            self._read_train_form()
        self._live.stop()
        infer.forget(self.area_dir)
        super().accept()

    def reject(self):
        self.accept()

    def summary(self):
        return self.p.summary()


def summary_of(area_dir):
    p = CBProject(area_dir)
    return p.summary() if p.exists() else "Not started"
