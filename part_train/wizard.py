"""
wizard.py  -  the Part Train wizard (opens from the scene builder when an
area's method is "Part train").

  1 PARTS      part names (classes) and layout (fixed product / loose parts)
  2 SHOTS      take 10+ shots of the region, part turned / every side shown;
               plus a few TEST shots that are never used for generation
  3 MARK       cut each part out (box -> automatic, then brush / hints)
  4 BACKGROUND optional empty-station pictures (camera or files)
  5 GENERATE   how many pictures (100 / 300 / 700 / ...), settings, go
  6 REVIEW     look through every picture, delete bad ones, top up, split

grab_region() -> BGR picture of the area NOW (or None).  The wizard never
touches the camera itself.
"""
import os
import sys
import threading

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer, QSize, pyqtSignal, QObject
from PyQt6.QtGui import (QIcon, QPixmap, QKeySequence, QShortcut, QColor,
                         QGuiApplication)
from PyQt6.QtWidgets import (
    QDialog, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QStackedWidget, QListWidget, QListWidgetItem, QComboBox,
    QLineEdit, QCheckBox, QRadioButton, QButtonGroup, QSpinBox,
    QDoubleSpinBox, QProgressBar, QTextEdit, QFileDialog,
    QAbstractItemView, QInputDialog, QSlider, QGroupBox, QScrollArea,
    QFrame)

from .project import PartProject, MIN_SOURCE_SHOTS, LAYOUT_DEFAULTS
from .mask_editor import (MaskEditor, PALETTE, TOOL_BOX, TOOL_ADD,
                          TOOL_ERASE, TOOL_HINT, to_qimage)
from .segment import find_objects, sam_available
from . import synth
from .export import make_split, export, FORMATS, mask_to_label
from .views import ZoomView, ImageViewer, zoom_bar
from .gen_panel import SettingsPanel
from . import region_fit

C_BG, C_PANEL, C_LINE, C_FIELD = "#0a0c1a", "#121530", "#272c58", "#080a17"
C_TEXT, C_MUTED = "#eef0ff", "#9aa3d0"
C_OK, C_NG, C_WARN, C_BLUE, C_ACCENT = ("#10b981", "#f43f5e", "#f59e0b",
                                         "#4f7cff", "#8b5cf6")

QSS = f"""
QDialog, QWidget#page {{ background: {C_BG}; color: {C_TEXT}; }}
QLabel {{ color: {C_TEXT}; }}
QGroupBox {{ border: 1px solid {C_LINE}; border-radius: 8px; margin-top: 14px;
            color: {C_MUTED}; font-weight: 600; padding: 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextEdit {{
    background: {C_FIELD}; color: {C_TEXT}; border: 1px solid {C_LINE};
    border-radius: 6px; padding: 4px 6px; }}
QComboBox QAbstractItemView {{ background: {C_PANEL}; color: {C_TEXT}; }}
QListWidget {{ background: {C_FIELD}; color: {C_TEXT};
              border: 1px solid {C_LINE}; border-radius: 6px; }}
QListWidget::item:selected {{ background: #2c3478; }}
QCheckBox, QRadioButton {{ color: {C_TEXT}; }}
QProgressBar {{ background: {C_FIELD}; border: 1px solid {C_LINE};
               border-radius: 6px; color: {C_TEXT}; text-align: center; }}
QProgressBar::chunk {{ background: {C_OK}; border-radius: 6px; }}
QTabWidget::pane {{ border: 1px solid {C_LINE}; border-radius: 6px; }}
QTabBar::tab {{ background: {C_PANEL}; color: {C_MUTED}; padding: 6px 12px;
               border: 1px solid {C_LINE}; border-bottom: none;
               border-top-left-radius: 6px; border-top-right-radius: 6px; }}
QTabBar::tab:selected {{ background: {C_ACCENT}; color: white; }}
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
    l.setStyleSheet("font-size: 15pt; font-weight: 700;")
    return l


def thumb_icon(img, size=150, text=None, color=None, box=None):
    """Icon of a picture.  The name goes in a strip ABOVE the picture (never
    over it - a wide, thin area would be hidden).  box=(w, h): fit into
    that tile; otherwise the longer side becomes `size`."""
    if img.ndim == 3 and img.shape[2] == 4:       # cut-out: on dark grey
        a = img[..., 3:4].astype(np.float32) / 255
        img = (img[..., :3] * a + 45 * (1 - a)).astype(np.uint8)
    elif img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    strip = 16 if text else 0
    if box is not None:
        s = min(box[0] / w, max(1, box[1] - strip) / h)
    else:
        s = size / max(h, w)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    t = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1
                   else cv2.INTER_NEAREST if s > 3 else cv2.INTER_LINEAR)
    if text:
        bar = np.full((strip, max(nw, 60), 3), (40, 20, 20), np.uint8)
        cv2.putText(bar, text, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    color or (255, 255, 255), 1, cv2.LINE_AA)
        if bar.shape[1] > nw:
            t = np.hstack([t, np.full((nh, bar.shape[1] - nw, 3), 25,
                                      np.uint8)])
        t = np.vstack([bar, t])
    return QIcon(QPixmap.fromImage(to_qimage(np.ascontiguousarray(t))))


def _app_message():
    """The app's own Message popup when the app runs, else None."""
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
class PartTrainWizard(QDialog):
    STEPS = ["1  Parts", "2  Shots", "3  Mark parts", "4  Background",
             "5  Generate", "6  Review", "7  Train", "8  Deploy"]

    def __init__(self, parent, area_dir, grab_region, area_name="area",
                 grab_seq=None):
        super().__init__(parent)
        self.setWindowTitle(f"Part Train  -  {area_name}")
        self.setStyleSheet(QSS)
        self.setModal(True)
        self.setWindowFlags(self.windowFlags()
                            | Qt.WindowType.WindowMinMaxButtonsHint
                            | Qt.WindowType.WindowCloseButtonHint)
        self._fitted = False
        self.resize(1280, 820)              # fitted to the screen on show
        self.p = PartProject(area_dir)
        if not self.p.exists():
            self.p.save()
        self._region = grab_region
        self._region_seq = grab_seq        # -> number of the newest picture
        self._last_seq = None
        self._thumbs = {}                  # (path, mtime, size) -> small img
        self._gen_thread = None
        self._stop = False
        self._bridge = _Bridge()
        self._bridge.progress.connect(self._gen_progress)
        self._bridge.log.connect(self._log)
        self._bridge.done.connect(self._gen_done)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        # step bar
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
        nav = QHBoxLayout()
        self.btn_back = btn("◀  Back", lambda: self.go(self.stack.currentIndex()
                                                      - 1), "#44444e")
        self.btn_next = btn("Next  ▶", lambda: self.go(
            self.stack.currentIndex() + 1), C_OK)
        self.btn_close = btn("Save and close", self.accept, "#44444e")
        nav.addWidget(self.btn_back)
        nav.addStretch()
        nav.addWidget(self.btn_close)
        nav.addWidget(self.btn_next)
        root.addLayout(nav)

        for build in (self._page_parts, self._page_shots, self._page_mark,
                      self._page_bg, self._page_gen, self._page_review,
                      self._page_train, self._page_deploy):
            w = QWidget()
            w.setObjectName("page")
            build(w)
            # a page that does not fit a small screen scrolls instead of
            # pushing the window (and its buttons) off the screen
            sa = QScrollArea()
            sa.setWidgetResizable(True)
            sa.setFrameShape(QFrame.Shape.NoFrame)
            sa.setWidget(w)
            self.stack.addWidget(sa)
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self.editor.undo)
        self._live = QTimer(self)
        self._live.timeout.connect(self._live_tick)
        self._live.start(120)
        self.go(self._first_open_step())

    # ---------------------------------------------------- fit the screen
    def _screen_rect(self):
        scr = None
        par = self.parentWidget()
        if par is not None and par.window().screen() is not None:
            scr = par.window().screen()
        scr = scr or self.screen() or QGuiApplication.primaryScreen()
        return scr.availableGeometry() if scr is not None else None

    def fit_to_screen(self):
        """Use the screen the program is on: the whole window (step bar,
        page, Back / Save and close / Next) always stays visible."""
        r = self._screen_rect()
        if r is None:
            return
        self.setMaximumSize(r.width(), r.height())
        # frame (title bar + borders) of the window manager
        fw = max(0, self.frameGeometry().width() - self.width())
        fh = max(0, self.frameGeometry().height() - self.height())
        fh = fh or 32
        if r.width() < 1500 or r.height() < 950:
            self.showMaximized()            # small screen: use all of it
            return
        w = min(1600, int(r.width() * 0.92)) - fw
        h = min(1000, int(r.height() * 0.92)) - fh
        self.resize(w, h)
        self.move(r.x() + (r.width() - w - fw) // 2,
                  r.y() + (r.height() - h - fh) // 2)

    def showEvent(self, ev):
        super().showEvent(ev)
        if not self._fitted:
            self._fitted = True
            QTimer.singleShot(0, self.fit_to_screen)
            QTimer.singleShot(300, self._area_check)

    # ------------------------------------------- the area was drawn again
    def _area_rect(self):
        """[x, y, w, h] of the area in the camera picture (the scene
        builder knows it); None for nested areas - they move with their
        outer object, so their place says nothing."""
        par = self.parentWidget()
        reg = getattr(par, "reg", None)
        if getattr(par, "inside", None) or not isinstance(
                reg, (tuple, list)) or len(reg) != 4:
            return None
        return [int(v) for v in reg]

    def _area_check(self, live=None):
        """The area is not the one the shots were taken with -> offer to fit
        them.  True = shots and area belong together now."""
        rect = self._area_rect()
        if live is None and self._region is not None:
            live = self._region()
        size = ((live.shape[1], live.shape[0]) if live is not None else
                tuple(rect[2:]) if rect else None)
        if size is None:
            return True                           # nothing to compare with
        if rect and tuple(rect[2:]) != tuple(size):
            rect = None
        why = region_fit.change(self.p, size, rect)
        if why is None:
            if rect and self.p.data.get("region_size") and \
                    not self.p.data.get("region_rect"):
                self.p.data["region_rect"] = rect
                self.p.save()
            return True
        if self._gen_running() or self.train_page.running() or \
                self.deploy_page.running():
            return False
        if self.stack.currentIndex() == 2:
            self._save_marks()
        from .region_dialog import RegionDialog, FIT, AGAIN
        from .project import as_bgr
        dlg = RegionDialog(self, self.p, size, rect, as_bgr(live), why, btn,
                           hint, title, QSS)
        dlg.exec()
        if dlg.answer == FIT:
            self._area_new()
            say(self, "info", "Shots fitted to the new area",
                region_fit.report_text(dlg.report))
            return True
        if dlg.answer == AGAIN and ask(
                self, "Delete all shots?", f"{len(self.p.shots)} shot(s), "
                f"{len(self.p.backgrounds)} empty-station picture(s) and the "
                "generated pictures are deleted.", yes="Delete", no="Keep"):
            for s in list(self.p.shots):
                self.p.remove_shot(s["id"])
            for b in list(self.p.backgrounds):
                self.p.remove_background(b["id"])
            self.p.data["region_size"] = None
            self.p.data["region_rect"] = None
            self.p.clear_generated()
            self.p.save()
            self._area_new()
            return True
        self._set_status("The shots do not belong to the area as it is now. "
                         "'Take shot' asks again.", C_WARN)
        return False

    def _area_new(self):
        """Shots changed on disk: forget what is shown, open a fitting
        step."""
        self._mark_sid = None
        self._thumbs.clear()
        k = self.stack.currentIndex()
        self.go(min(k, max(1, self._first_open_step())))

    # ------------------------------------------------------- navigation
    def _first_open_step(self):
        if not self.p.classes:
            return 0
        if len(self.p.source_shots()) < MIN_SOURCE_SHOTS:
            return 1
        if any(not s["objects"] for s in self.p.source_shots()):
            return 2
        if self.p.generated():
            return 5
        return 4

    def go(self, k):
        k = max(0, min(len(self.STEPS) - 1, k))
        cur = self.stack.currentIndex()
        if k > cur and not self._can_leave(cur, k):
            return
        if self._gen_running() and k != 4:
            say(self, "warn", "Generation is running",
                "Wait for it to finish or press Stop first.")
            return
        if getattr(self, "train_page", None) is not None and \
                self.train_page.running() and k != 6:
            say(self, "warn", "Training is running",
                "Stay on step 7 while it trains (the pictures it learns "
                "from must not change), or stop it first.")
            return
        if getattr(self, "deploy_page", None) is not None and \
                self.deploy_page.running() and k != 7:
            say(self, "warn", "Versions are being built",
                "Stay on step 8 until it ends, or press Stop first.")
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
        {0: self._enter_parts, 1: self._enter_shots, 2: self._enter_mark,
         3: self._enter_bg, 4: self._enter_gen,
         5: self._enter_review, 6: self._enter_train,
         7: self._enter_deploy}[k]()

    def _can_leave(self, cur, k):
        if cur == 2:
            self._save_marks()
        if k >= 1 and not self.p.classes:
            say(self, "warn", "Add a part name first",
                "Type the name of the part (for example 'connector') and "
                "press Add.")
            return False
        if k >= 2 and len(self.p.source_shots()) < MIN_SOURCE_SHOTS:
            say(self, "warn", f"Take at least {MIN_SOURCE_SHOTS} shots",
                f"You have {len(self.p.source_shots())}. Turn the part a "
                "little, show its other sides, then take the next shot.")
            return False
        if k >= 6 and not self.p.generated():
            say(self, "warn", "No training pictures yet",
                "Generate pictures in step 5 first.")
            return False
        if k >= 4:
            ok, probs = self.p.readiness()
            if not ok:
                say(self, "warn", "Not ready yet", "\n".join(probs))
                return False
        return True

    def _set_status(self, t, color=C_TEXT):
        self.status.setStyleSheet(
            f"background: {C_PANEL}; border: 1px solid {C_LINE};"
            f" border-radius: 8px; padding: 8px 12px; font-weight: 600;"
            f" color: {color};")
        self.status.setText(t)

    def _live_tick(self):
        k = self.stack.currentIndex()
        if k not in (1, 3) or self._region is None:
            return
        view = self.live_shots if k == 1 else self.live_bg
        if self._region_seq is not None:
            seq = self._region_seq()
            if seq == self._last_seq and view.img is not None:
                return                      # no new camera picture
            self._last_seq = seq
        img = self._region()
        if img is None:
            view.placeholder = "No camera picture"
            view.set_image(None)
            return
        view.set_image(img, keep_view=True)

    def _thumb(self, path, size, text=None, color=None, box=None):
        """Thumbnail icon; the small picture is made once per file."""
        try:
            mt = os.path.getmtime(path)
        except OSError:
            mt = 0
        key = (path, mt, size)
        small = self._thumbs.get(key)
        if small is None:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                return None
            h, w = img.shape[:2]
            s = (2 * size) / max(h, w)
            small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))),
                               interpolation=cv2.INTER_AREA) if s < 1 else img
            if len(self._thumbs) > 3000:
                self._thumbs.clear()
            self._thumbs[key] = small
        return thumb_icon(small, size, text, color, box=box)

    def _labelled_shot(self, sid):
        img = self.p.shot_image(sid)
        lab = {"objects": [l for l in (mask_to_label(m, c) for c, m in
                                       self.p.objects_of(sid)) if l]}
        return img, lab

    # ================================================== 1. PARTS + LAYOUT
    def _page_parts(self, w):
        lay = QHBoxLayout(w)
        left = QVBoxLayout()
        left.addWidget(title("What parts should the model find?"))
        left.addWidget(hint(
            "One name per kind of part. Several kinds in one area are fine "
            "(for example 'connector' and 'screw'). The names are what the "
            "model reports."))
        row = QHBoxLayout()
        self.ed_cls = QLineEdit()
        self.ed_cls.setPlaceholderText("part name, e.g. connector")
        self.ed_cls.returnPressed.connect(self._add_cls)
        row.addWidget(self.ed_cls)
        row.addWidget(btn("Add", self._add_cls, C_OK))
        left.addLayout(row)
        self.lst_cls = QListWidget()
        left.addWidget(self.lst_cls, stretch=1)
        left.addLayout(self._row([btn("Rename", self._ren_cls, "#44444e"),
                                  btn("Remove", self._del_cls, C_NG)]))
        lay.addLayout(left, 1)

        right = QVBoxLayout()
        right.addWidget(title("How do the parts sit?"))
        self.rb_fixed = QRadioButton(
            "Fixed layout  -  an assembled product (PCB, assembly, fixture)")
        self.rb_loose = QRadioButton(
            "Loose parts  -  lying freely (tray, conveyor, light table, bin)")
        grp = QButtonGroup(w)
        grp.addButton(self.rb_fixed)
        grp.addButton(self.rb_loose)
        right.addWidget(self.rb_fixed)
        right.addWidget(hint(
            "Every part has its own place. Generated pictures keep each part "
            "on its place (small spread) and change the part copy, light "
            "and noise - no part ever floats somewhere impossible."))
        right.addSpacing(8)
        right.addWidget(self.rb_loose)
        right.addWidget(hint(
            "Parts can be anywhere and turned any way; the number per "
            "picture varies. Move the parts to other places between shots: "
            "the empty station is then rebuilt from your shots by itself."))
        right.addStretch()
        self.rb_fixed.toggled.connect(self._layout_changed)
        lay.addLayout(right, 1)

    def _row(self, widgets):
        r = QHBoxLayout()
        for x in widgets:
            r.addWidget(x)
        return r

    def _enter_parts(self):
        self.lst_cls.clear()
        for i, c in enumerate(self.p.classes):
            it = QListWidgetItem(f"{i}:  {c}")
            col = PALETTE[i % len(PALETTE)]
            it.setForeground(QColor(*col))
            self.lst_cls.addItem(it)
        lay = self.p.data["gen"].get("layout", "fixed")
        self.rb_fixed.blockSignals(True)
        (self.rb_fixed if lay == "fixed" else self.rb_loose).setChecked(True)
        self.rb_fixed.blockSignals(False)
        self._set_status("Step 1: name the part(s) and say how they sit. "
                         "Then Next.")

    def _add_cls(self):
        t = self.ed_cls.text().strip()
        if not t:
            return
        try:
            self.p.add_class(t)
        except ValueError as e:
            say(self, "warn", "Name not added", str(e))
        self.ed_cls.clear()
        self._enter_parts()

    def _ren_cls(self):
        i = self.lst_cls.currentRow()
        if i < 0:
            return
        t, ok = QInputDialog.getText(self, "Rename", "New name:",
                                     text=self.p.classes[i])
        if ok and t.strip():
            try:
                self.p.rename_class(i, t)
            except ValueError as e:
                say(self, "warn", "Not renamed", str(e))
        self._enter_parts()

    def _del_cls(self):
        i = self.lst_cls.currentRow()
        if i < 0:
            return
        n = sum(1 for s in self.p.shots for o in s["objects"]
                if o["cls"] == i)
        if n and not ask(self, "Remove this part name?",
                         f"{n} marked part(s) of '{self.p.classes[i]}' are "
                         "removed too.", yes="Remove", no="Keep"):
            return
        self.p.remove_class(i)
        self._enter_parts()

    def _layout_changed(self):
        lay = "fixed" if self.rb_fixed.isChecked() else "loose"
        g = self.p.data["gen"]
        if g.get("layout") != lay:
            g["layout"] = lay
            g.update(LAYOUT_DEFAULTS[lay])
            self.p.save()

    # ========================================================== 2. SHOTS
    def _page_shots(self, w):
        lay = QHBoxLayout(w)
        left = QVBoxLayout()
        left.addWidget(title("Take shots of the area"))
        self.live_shots = ZoomView(placeholder="camera")
        self.live_shots.setMinimumSize(320, 220)
        left.addWidget(self.live_shots, stretch=1)
        left.addWidget(zoom_bar(self.live_shots))
        left.addLayout(self._row([
            btn("📷  Take shot", lambda: self._take("source"), C_OK,
                "A shot used to learn and to cut the part out"),
            btn("📷  Take TEST shot", lambda: self._take("test"), "#44444e",
                "Never used to learn - only to measure the model honestly "
                "at the end. Take 2-5 of them, like real production.")]))
        self.lbl_shot_hint = hint("")
        left.addWidget(self.lbl_shot_hint)
        lay.addLayout(left, 3)
        right = QVBoxLayout()
        self.lbl_shot_count = QLabel("")
        self.lbl_shot_count.setStyleSheet("font-size: 12pt;"
                                          " font-weight: 700;")
        right.addWidget(self.lbl_shot_count)
        self.lst_shots = QListWidget()
        self.lst_shots.setViewMode(QListWidget.ViewMode.IconMode)
        self.lst_shots.setIconSize(QSize(130, 100))
        self.lst_shots.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.lst_shots.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection)
        self.lst_shots.itemDoubleClicked.connect(self._view_shots)
        right.addWidget(self.lst_shots, stretch=1)
        right.addWidget(hint("Double-click a shot to look at it big."))
        right.addLayout(self._row([
            btn("Test / Source", self._toggle_role, "#44444e",
                "Switch the selected shots between learning and test"),
            btn("Delete", self._del_shots, C_NG)]))
        right.addWidget(btn("Add shots from files…", self._shots_from_files,
                            "#44444e", "Pictures of exactly the area size"))
        lay.addLayout(right, 2)

    def _enter_shots(self):
        self._fill_shots()
        lay = self.p.data["gen"].get("layout", "fixed")
        self.lbl_shot_hint.setText(
            "Between shots: turn the part a little, show its other sides, "
            "use other parts of the same kind, change the light a bit. "
            + ("Keep the product in its fixture." if lay == "fixed" else
               "Move the parts to OTHER places each time (the empty table "
               "is then rebuilt from the shots)."))

    def _fill_shots(self):
        self.lst_shots.clear()
        for s in self.p.shots:
            test = s.get("role") == "test"
            txt = f"{s['id'][-4:]} {'TEST' if test else ''} " \
                  f"{len(s['objects'])} part(s)"
            icon = self._thumb(self.p.path(s["file"]), 130, txt,
                               (80, 180, 255) if test else
                               ((90, 220, 0) if s["objects"]
                                else (0, 200, 255)))
            if icon is None:
                continue
            it = QListWidgetItem(icon, "")
            it.setData(Qt.ItemDataRole.UserRole, s["id"])
            self.lst_shots.addItem(it)
        ns, nt = len(self.p.source_shots()), len(self.p.test_shots())
        col = C_OK if ns >= MIN_SOURCE_SHOTS else C_WARN
        self.lbl_shot_count.setText(f"{ns} / {MIN_SOURCE_SHOTS}+ shots   "
                                    f"·   {nt} test shot(s)")
        self.lbl_shot_count.setStyleSheet(f"font-size: 12pt; font-weight:"
                                          f" 700; color: {col};")
        self._set_status(
            f"Step 2: take at least {MIN_SOURCE_SHOTS} shots (part turned, "
            "every side) and 2-5 test shots." if ns < MIN_SOURCE_SHOTS else
            "Enough shots. More different shots = a better model. Next "
            "when ready.", C_TEXT if ns < MIN_SOURCE_SHOTS else C_OK)

    def _too_similar(self, img):
        """A shot nearly the same as one already taken teaches nothing."""
        h = synth.dhash(img)
        for s in self.p.shots[-30:]:
            o = cv2.imread(self.p.path(s["file"]))
            if o is not None and o.shape == img.shape and \
                    synth.hamming(h, synth.dhash(o)) <= 2 and \
                    float(cv2.absdiff(o, img).mean()) < 2.0:
                return True
        return False

    def _take(self, role):
        img = self._region() if self._region else None
        if img is None:
            say(self, "error", "No camera picture", "The camera gives no "
                "picture right now.")
            return
        if not self._area_check(img):
            return
        if self._too_similar(img) and not ask(
                self, "This shot looks the same as one you have",
                "Turn or move the part first - the same picture again "
                "teaches nothing. Keep it anyway?", yes="Keep", no="Skip"):
            return
        try:
            self.p.add_shot(img, role)
        except ValueError as e:
            say(self, "warn", "Shot not added", str(e))
            return
        if not self.p.data.get("region_rect") and self._area_rect():
            self.p.data["region_rect"] = self._area_rect()
            self.p.save()
        self._fill_shots()
        self.lst_shots.scrollToBottom()

    def _shots_from_files(self):
        fs, _ = QFileDialog.getOpenFileNames(
            self, "Shots of the area", "",
            "Pictures (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        bad = 0
        for f in fs:
            img = cv2.imread(f, cv2.IMREAD_UNCHANGED)
            try:
                self.p.add_shot(img, "source")
            except (ValueError, AttributeError):
                bad += 1
        if bad:
            say(self, "warn", f"{bad} file(s) not added",
                "They do not have the size of the area (or are not "
                "pictures).")
        self._fill_shots()

    def _view_shots(self, item):
        ids = [self.lst_shots.item(i).data(Qt.ItemDataRole.UserRole)
               for i in range(self.lst_shots.count())]
        sid = item.data(Qt.ItemDataRole.UserRole)

        def loader(k):
            img, lab = self._labelled_shot(k)
            s = self.p.shot(k)
            return (img, synth.draw_labels(img, lab, self.p.classes),
                    f"{'TEST shot' if s.get('role') == 'test' else 'shot'}"
                    f", {len(lab['objects'])} part(s) marked")
        ImageViewer(self, ids, loader, ids.index(sid), title="Shots",
                    style=QSS).exec()

    def _sel_shot_ids(self):
        return [i.data(Qt.ItemDataRole.UserRole)
                for i in self.lst_shots.selectedItems()]

    def _toggle_role(self):
        for sid in self._sel_shot_ids():
            s = self.p.shot(sid)
            self.p.set_role(sid, "source" if s.get("role") == "test"
                            else "test")
        self._fill_shots()

    def _del_shots(self):
        ids = self._sel_shot_ids()
        if ids and ask(self, f"Delete {len(ids)} shot(s)?",
                       "Their marked parts are deleted too.", yes="Delete",
                       no="Keep"):
            for sid in ids:
                self.p.remove_shot(sid)
            self._fill_shots()

    # ========================================================== 3. MARK
    def _page_mark(self, w):
        lay = QHBoxLayout(w)
        left = QVBoxLayout()
        self.lst_mark = QListWidget()
        self.lst_mark.setIconSize(QSize(110, 80))
        self.lst_mark.setFixedWidth(170)
        self.lst_mark.currentRowChanged.connect(self._mark_pick)
        left.addWidget(QLabel("Shots"))
        left.addWidget(self.lst_mark, stretch=1)
        lay.addLayout(left)
        mid = QVBoxLayout()
        self.editor = MaskEditor()
        self.editor.message.connect(lambda t: self._set_status(t))
        self.editor.changed.connect(self._mark_changed)
        self.editor.busy_changed.connect(lambda b: self.lst_mark.setEnabled(
            not b))
        mid.addWidget(self.editor, stretch=1)
        mid.addWidget(zoom_bar(self.editor, hint=False))
        mid.addWidget(hint(
            "Mark the WHOLE part, with its bright edge or shine; leave its "
            "shadow on the table out.  Wheel = zoom, middle button = move, "
            "Ctrl+Z = undo."))
        lay.addLayout(mid, stretch=1)
        right = QVBoxLayout()
        gb = QGroupBox("Tool")
        g = QVBoxLayout(gb)
        self.tool_btns = {}
        for key, txt, tip in (
                (TOOL_BOX, "▭  Box  (auto cut)",
                 "Drag a box around ONE part - it is cut out by itself"),
                (TOOL_ADD, "✚  Brush +", "Paint what belongs to the part"),
                (TOOL_ERASE, "✖  Brush −", "Erase what is not the part"),
                (TOOL_HINT, "◎  Hint clicks",
                 "Left click = part, right click = not part; the selected "
                 "part is cut again")):
            b = QRadioButton(txt)
            b.setToolTip(tip)
            b.toggled.connect(lambda on, k=key: on and self._set_tool(k))
            g.addWidget(b)
            self.tool_btns[key] = b
        self.sl_brush = QSlider(Qt.Orientation.Horizontal)
        self.sl_brush.setRange(1, 60)
        self.sl_brush.setValue(8)
        self.sl_brush.valueChanged.connect(
            lambda v: setattr(self.editor, "brush", v))
        g.addWidget(QLabel("Brush size"))
        g.addWidget(self.sl_brush)
        right.addWidget(gb)
        gb2 = QGroupBox("Part")
        g2 = QVBoxLayout(gb2)
        self.cmb_mark_cls = QComboBox()
        self.cmb_mark_cls.currentIndexChanged.connect(self._mark_cls_changed)
        g2.addWidget(QLabel("Name for new / selected part"))
        g2.addWidget(self.cmb_mark_cls)
        self.lst_objs = QListWidget()
        self.lst_objs.setMaximumHeight(150)
        self.lst_objs.currentRowChanged.connect(
            lambda i: (self.editor.select(i), self._sync_cls_combo()))
        g2.addWidget(self.lst_objs)
        g2.addWidget(btn("Delete selected part",
                         self.editor.delete_selected, C_NG))
        right.addWidget(gb2)
        gb3 = QGroupBox("Faster")
        g3 = QVBoxLayout(gb3)
        g3.addWidget(btn("Mark like previous shot", self._mark_like_prev,
                         "#44444e", "Cuts the parts again at the places "
                         "marked in the shot before (same layout)"))
        self.btn_find_all = btn("Find all parts (empty station)",
                                self._find_all, "#44444e",
                                "Needs an empty-station picture (step 4)")
        g3.addWidget(self.btn_find_all)
        right.addWidget(gb3)
        self.lbl_cut = hint("")
        right.addWidget(self.lbl_cut)
        right.addStretch()
        lay.addLayout(right)
        self.tool_btns[TOOL_BOX].setChecked(True)
        self._mark_sid = None

    def _set_tool(self, k):
        self.editor.tool = k

    def _enter_mark(self):
        self.cmb_mark_cls.blockSignals(True)
        self.cmb_mark_cls.clear()
        for c in self.p.classes:
            self.cmb_mark_cls.addItem(c)
        self.cmb_mark_cls.blockSignals(False)
        self.editor.cls = max(0, self.cmb_mark_cls.currentIndex())
        bgs = self.p.background_images()
        self.editor.background = bgs[0] if bgs else None
        self.btn_find_all.setEnabled(bool(bgs))
        ok, _why = sam_available()
        self.lbl_cut.setText("Automatic cut: SAM (best)" if ok else
                             "Automatic cut: GrabCut" + (
                                 " + empty station" if bgs else "")
                             + ".  For the best cut: pip install ultralytics")
        self.lst_mark.blockSignals(True)
        self.lst_mark.clear()
        for s in self.p.shots:
            n = len(s["objects"])
            icon = self._thumb(
                self.p.path(s["file"]), 110,
                f"{s['id'][-4:]} {'T' if s.get('role') == 'test' else ''}"
                f" {n}", (90, 220, 0) if n else (0, 200, 255))
            if icon is None:
                continue
            it = QListWidgetItem(icon, "")
            it.setData(Qt.ItemDataRole.UserRole, s["id"])
            self.lst_mark.addItem(it)
        self.lst_mark.blockSignals(False)
        first = next((i for i, s in enumerate(self.p.shots)
                      if not s["objects"]), 0)
        if self.lst_mark.count():
            self.lst_mark.setCurrentRow(first)
            self._mark_pick(first)
        self._set_status("Step 3: in every shot, draw a box around each "
                         "part. Test shots must be marked too.")

    def _mark_pick(self, row):
        self._save_marks()
        if row < 0 or row >= self.lst_mark.count():
            return
        sid = self.lst_mark.item(row).data(Qt.ItemDataRole.UserRole)
        self._mark_sid = sid
        self.editor.set_image(self.p.shot_image(sid), self.p.objects_of(sid))
        self._fill_objs()

    def _save_marks(self):
        if self._mark_sid is None:
            return
        try:
            self.p.set_objects(self._mark_sid, self.editor.result())
        except KeyError:
            return
        row = self.lst_mark.currentRow()
        if 0 <= row < self.lst_mark.count():
            s = self.p.shot(self._mark_sid)
            n = len(s["objects"])
            self.lst_mark.item(row).setIcon(thumb_icon(
                self.editor.img, 110, f"{s['id'][-4:]} "
                f"{'T' if s.get('role') == 'test' else ''} {n}",
                (90, 220, 0) if n else (0, 200, 255)))

    def _mark_changed(self):
        self._fill_objs()
        self._save_marks()

    def _fill_objs(self):
        self.lst_objs.blockSignals(True)
        self.lst_objs.clear()
        for i, o in enumerate(self.editor.objects):
            name = (self.p.classes[o["cls"]] if o["cls"] < len(self.p.classes)
                    else "?")
            self.lst_objs.addItem(f"{i + 1}. {name}  "
                                  f"({cv2.countNonZero(o['mask'])} px)")
        self.lst_objs.setCurrentRow(self.editor.sel)
        self.lst_objs.blockSignals(False)
        self._sync_cls_combo()

    def _sync_cls_combo(self):
        e = self.editor
        if 0 <= e.sel < len(e.objects):
            self.cmb_mark_cls.blockSignals(True)
            self.cmb_mark_cls.setCurrentIndex(e.objects[e.sel]["cls"])
            self.cmb_mark_cls.blockSignals(False)

    def _mark_cls_changed(self, i):
        if i < 0:
            return
        self.editor.cls = i
        self.editor.set_selected_class(i)

    def _mark_like_prev(self):
        row = self.lst_mark.currentRow()
        src = None
        for r in range(row - 1, -1, -1):
            sid = self.lst_mark.item(r).data(Qt.ItemDataRole.UserRole)
            if self.p.shot(sid)["objects"]:
                src = sid
                break
        if src is None:
            say(self, "warn", "No marked shot before this one")
            return
        H, W = self.editor.img.shape[:2]
        boxes = []
        for o in self.p.shot(src)["objects"]:
            x, y, w, h = o["bbox"]
            pad = int(0.15 * max(w, h)) + 4
            x0, y0 = max(0, x - pad), max(0, y - pad)
            boxes.append((o["cls"], (x0, y0, min(W - x0, w + 2 * pad),
                                     min(H - y0, h + 2 * pad))))
        self.editor.auto_mark_like(boxes)

    def _find_all(self):
        bgs = self.p.background_images()
        if not bgs:
            return
        ms = find_objects(self.editor.img, bgs[0])
        if not ms:
            say(self, "warn", "Nothing found", "The shot does not differ "
                "from the empty station (or it was taken from another "
                "place).")
            return
        self.editor.set_objects([(self.editor.cls, m) for m in ms])

    # ===================================================== 4. BACKGROUND
    def _page_bg(self, w):
        lay = QHBoxLayout(w)
        left = QVBoxLayout()
        left.addWidget(title("Pictures of the EMPTY station (optional)"))
        self.chk_bg = QCheckBox("Use empty-station pictures")
        self.chk_bg.toggled.connect(self._bg_toggled)
        left.addWidget(self.chk_bg)
        left.addWidget(hint(
            "Take the part(s) away and take a picture of the same area. "
            "This gives the most real backgrounds, and pictures with no "
            "part at all (so the model learns what 'nothing' looks like). "
            "Without it, the parts are painted out of your shots and a new "
            "part is always put back over that place."))
        self.live_bg = ZoomView(placeholder="camera")
        self.live_bg.setMinimumSize(320, 220)
        left.addWidget(self.live_bg, stretch=1)
        left.addWidget(zoom_bar(self.live_bg))
        self.btn_bg_take = btn("📷  Take empty-station picture",
                               self._bg_take, C_OK)
        self.btn_bg_files = btn("Add pictures from files…", self._bg_files,
                                "#44444e", "Other pictures are cut / resized "
                                "to the area size")
        left.addLayout(self._row([self.btn_bg_take, self.btn_bg_files]))
        lay.addLayout(left, 3)
        right = QVBoxLayout()
        right.addWidget(QLabel("Backgrounds"))
        self.lst_bg = QListWidget()
        self.lst_bg.setViewMode(QListWidget.ViewMode.IconMode)
        self.lst_bg.setIconSize(QSize(130, 100))
        self.lst_bg.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection)
        self.lst_bg.itemDoubleClicked.connect(self._view_bgs)
        right.addWidget(self.lst_bg, stretch=1)
        right.addWidget(btn("Delete", self._bg_del, C_NG))
        # other objects (clutter): not parts, never labelled
        gb = QGroupBox("Other objects (NOT parts)")
        g = QVBoxLayout(gb)
        g.addWidget(hint(
            "Things that may lie near the parts: screws, tools, labels, "
            "cable ties, other parts... Put one on YOUR station, take a "
            "picture and mark it - so it has the real light and camera. "
            "They are pasted into some pictures (step 5: 'Other objects') "
            "and teach the model what is NOT the part."))
        self.lst_obj = QListWidget()
        self.lst_obj.setViewMode(QListWidget.ViewMode.IconMode)
        self.lst_obj.setIconSize(QSize(90, 70))
        self.lst_obj.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection)
        self.lst_obj.setMinimumHeight(110)
        g.addWidget(self.lst_obj)
        g.addLayout(self._row([
            btn("📷  From camera", self._obj_camera, C_OK,
                "Put the object in the area, then mark it"),
            btn("From files…", self._obj_files, "#44444e",
                "PNG with transparency is used as it is; other pictures "
                "are marked first"),
            btn("Delete", self._obj_del, C_NG)]))
        right.addWidget(gb)
        lay.addLayout(right, 2)

    def _enter_bg(self):
        self.chk_bg.blockSignals(True)
        self.chk_bg.setChecked(bool(self.p.data.get("use_backgrounds")))
        self.chk_bg.blockSignals(False)
        self._bg_toggled()

    def _bg_toggled(self):
        on = self.chk_bg.isChecked()
        if self.p.data.get("use_backgrounds") != on:
            self.p.data["use_backgrounds"] = on
            self.p.save()
        for b in (self.btn_bg_take, self.btn_bg_files, self.lst_bg,
                  self.live_bg):
            b.setEnabled(on)
        self.lst_bg.clear()
        for b in self.p.backgrounds:
            icon = self._thumb(self.p.path(b["file"]), 130, b["id"])
            if icon is not None:
                it = QListWidgetItem(icon, "")
                it.setData(Qt.ItemDataRole.UserRole, b["id"])
                self.lst_bg.addItem(it)
        self._fill_objs_list()
        self._set_status(
            "Step 4: with empty-station pictures: take 2-5 (other light, "
            "small changes). Or leave it off and press Next."
            if on else "Step 4: no backgrounds - press Next. (Loose parts "
            "moved between shots: the empty station is rebuilt by itself.)")

    def _bg_take(self):
        img = self._region() if self._region else None
        if img is None:
            say(self, "error", "No camera picture")
            return
        if not self._area_check(img):
            return
        self.p.add_background(img)
        self._bg_toggled()

    def _bg_files(self):
        fs, _ = QFileDialog.getOpenFileNames(
            self, "Background pictures", "",
            "Pictures (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        for f in fs:
            img = cv2.imread(f, cv2.IMREAD_UNCHANGED)
            if img is not None:
                self.p.add_background(img)
        self._bg_toggled()

    def _view_bgs(self, item):
        ids = [b["id"] for b in self.p.backgrounds]
        files = {b["id"]: b["file"] for b in self.p.backgrounds}
        k0 = item.data(Qt.ItemDataRole.UserRole)
        ImageViewer(self, ids, lambda k: (cv2.imread(self.p.path(files[k])),
                                          None, "empty station"),
                    ids.index(k0) if k0 in ids else 0,
                    title="Empty-station pictures", style=QSS).exec()

    def _fill_objs_list(self):
        self.lst_obj.clear()
        for d in self.p.distractors:
            icon = self._thumb(self.p.path(d["file"]), 90, d["id"])
            if icon is not None:
                it = QListWidgetItem(icon, "")
                it.setData(Qt.ItemDataRole.UserRole, d["id"])
                self.lst_obj.addItem(it)

    def _cut_objects(self, img):
        """Let the operator mark the other object(s) in `img`; store them."""
        bgs = self.p.background_images()
        dlg = CutoutDialog(self, img, bgs[0] if bgs and
                           bgs[0].shape == img.shape else None)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return 0
        n = 0
        for _c, m in dlg.result():
            try:
                self.p.add_distractor(img, m)
                n += 1
            except ValueError as e:
                say(self, "warn", "Object not added", str(e))
        return n

    def _obj_camera(self):
        img = self._region() if self._region else None
        if img is None:
            say(self, "error", "No camera picture")
            return
        self._cut_objects(img.copy())
        self._fill_objs_list()

    def _obj_files(self):
        fs, _ = QFileDialog.getOpenFileNames(
            self, "Pictures of other objects", "",
            "Pictures (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        for f in fs:
            img = cv2.imread(f, cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            if img.ndim == 3 and img.shape[2] == 4 and \
                    img[..., 3].min() < 128:          # has transparency
                try:
                    self.p.add_distractor(img)
                except ValueError as e:
                    say(self, "warn", "Object not added", str(e))
            else:
                self._cut_objects(img[..., :3] if img.ndim == 3 else img)
        self._fill_objs_list()

    def _obj_del(self):
        for it in self.lst_obj.selectedItems():
            self.p.remove_distractor(it.data(Qt.ItemDataRole.UserRole))
        self._fill_objs_list()

    def _bg_del(self):
        for it in self.lst_bg.selectedItems():
            self.p.remove_background(it.data(Qt.ItemDataRole.UserRole))
        self._bg_toggled()

    # ======================================================= 5. GENERATE
    def _page_gen(self, w):
        lay = QVBoxLayout(w)
        top = QHBoxLayout()
        top.addWidget(title("How many training pictures?"))
        self.count_btns = QButtonGroup(w)
        for n in (100, 300, 700, 1000, 2000):
            b = QRadioButton(str(n))
            b.toggled.connect(lambda on, v=n: on and self.sp_count.setValue(v))
            self.count_btns.addButton(b)
            top.addWidget(b)
        self.sp_count = QSpinBox()
        self.sp_count.setRange(10, 50000)
        self.sp_count.setSingleStep(50)
        top.addWidget(QLabel("  or:"))
        top.addWidget(self.sp_count)
        top.addSpacing(20)
        top.addWidget(QLabel("Validation share"))
        self.sp_val = QDoubleSpinBox()
        self.sp_val.setRange(0.05, 0.4)
        self.sp_val.setSingleStep(0.05)
        self.sp_val.setToolTip("Share of generated pictures kept aside to "
                               "check the training (validation).")
        top.addWidget(self.sp_val)
        top.addStretch()
        lay.addLayout(top)
        self.lbl_ready = hint("")
        lay.addWidget(self.lbl_ready)
        self.panel = SettingsPanel(self.p, QSS)
        lay.addWidget(self.panel, stretch=1)
        bot = QHBoxLayout()
        self.btn_gen = btn("▶  Generate pictures", self._gen_start, C_OK)
        self.btn_gen_more = btn("Top up to the number", lambda:
                                self._gen_start(append=True), "#44444e",
                                "Keeps the pictures you have and makes new "
                                "ones until the number is reached")
        self.btn_gen_new = btn("Add pictures for the new shots",
                               self._gen_new, C_ACCENT,
                               "Keeps all pictures and makes more, using the "
                               "parts of the new shots first")
        self.btn_gen_stop = btn("■  Stop", self._gen_stop, C_NG)
        col = QVBoxLayout()
        col.addLayout(self._row([self.btn_gen, self.btn_gen_more,
                                 self.btn_gen_new, self.btn_gen_stop]))
        self.pb = QProgressBar()
        col.addWidget(self.pb)
        self.log_gen = QTextEdit()
        self.log_gen.setReadOnly(True)
        self.log_gen.setFixedHeight(70)
        col.addWidget(self.log_gen)
        bot.addLayout(col, 3)
        self.gen_last = ZoomView(placeholder="last picture made")
        self.gen_last.setFixedHeight(150)
        bot.addWidget(self.gen_last, 2)
        lay.addLayout(bot)

    def _enter_gen(self):
        g = self.p.data["gen"]
        self.sp_count.setValue(int(g["count"]))
        for b in self.count_btns.buttons():
            b.blockSignals(True)
            b.setChecked(int(b.text()) == int(g["count"]))
            b.blockSignals(False)
        self.sp_val.setValue(float(self.p.data["split"]["val"]))
        self.panel.load()
        ok, probs = self.p.readiness()
        have = len(self.p.generated())
        self.lbl_ready.setText(
            ("Ready.  " if ok else "Not ready:  " + "  ".join(probs))
            + (f"  {have} pictures made already." if have else "")
            + "   Every change shows 4 samples on the right.")
        self.lbl_ready.setStyleSheet(f"color: {C_OK if ok else C_WARN};")
        self._gen_buttons()
        self._set_status("Step 5: tune the settings (tabs) and watch the "
                         "samples, choose the number and press Generate.")
        if ok:
            self.panel.preview()

    def _read_gen_form(self):
        self.p.data["gen"]["count"] = int(self.sp_count.value())
        self.p.data["split"]["val"] = float(self.sp_val.value())
        self.panel.store()

    def _gen_running(self):
        return self._gen_thread is not None and self._gen_thread.is_alive()

    def _gen_buttons(self):
        run = self._gen_running()
        self.btn_gen.setEnabled(not run)
        self.btn_gen_more.setEnabled(not run and bool(self.p.generated()))
        new = [] if run else self.p.new_shots()
        self.btn_gen_new.setVisible(bool(new))
        self.btn_gen_new.setText(f"Add {self._n_for_new(new)} pictures for "
                                 f"{len(new)} new shot(s)")
        self.btn_gen_stop.setEnabled(run)
        self.btn_close.setEnabled(not run)

    def _n_for_new(self, new):
        """As many pictures per new shot as the old shots have, 30 at
        least."""
        have = len(self.p.generated())
        old = max(1, len(self.p.source_shots()) - len(new))
        return int(max(30, min(have, round(have * len(new) / old))))

    def _gen_new(self):
        new = self.p.new_shots()
        if new:
            self.sp_count.setValue(len(self.p.generated())
                                   + self._n_for_new(new))
            self._gen_start(append=True, focus=new)

    def _gen_start(self, append=False, focus=None):
        ok, probs = self.p.readiness()
        if not ok:
            say(self, "warn", "Not ready yet", "\n".join(probs))
            return
        self._read_gen_form()
        if not append and self.p.generated() and not ask(
                self, "Make all pictures again?",
                f"The {len(self.p.generated())} pictures you have are "
                "replaced.", yes="Make again", no="Cancel"):
            return
        self._stop = False
        self.pb.setRange(0, int(self.p.data["gen"]["count"]))
        self.pb.setValue(len(self.p.generated()) if append else 0)
        self.log_gen.clear()
        self._set_status("Generating… (you can stop at any time; what is "
                         "made is kept)", C_WARN)

        def work():
            err = None
            try:
                synth.generate(
                    self.p, progress=lambda d, t: self._bridge.progress.emit(
                        d, t), stop=lambda: self._stop,
                    log=self._bridge.log.emit, append=append, focus=focus)
            except Exception as e:                       # noqa: BLE001
                err = f"{e}"
            self._bridge.done.emit(err)
        self._gen_thread = threading.Thread(target=work, daemon=True)
        self._gen_thread.start()
        self._gen_buttons()

    def _gen_stop(self):
        self._stop = True
        self._set_status("Stopping after the current pictures…", C_WARN)

    def _gen_progress(self, done, total):
        self.pb.setMaximum(total)
        self.pb.setValue(done)
        items = self.p.generated()
        if items:
            it = items[-1]
            img = self.p.gen_image(it["name"])
            if img is not None:
                self.gen_last.set_image(synth.draw_labels(
                    img, self.p.gen_label(it["name"]), self.p.classes))

    def _log(self, t):
        self.log_gen.append(t)

    def _gen_done(self, err):
        self._gen_thread = None
        self._gen_buttons()
        n = len(self.p.generated())
        if err:
            self._set_status("Generation stopped: " + err[:200], C_NG)
            say(self, "error", "Generation stopped", err)
        else:
            self._set_status(f"{n} pictures ready. Next: look through them.",
                             C_OK)

    # ========================================================= 6. REVIEW
    def _page_review(self, w):
        lay = QVBoxLayout(w)
        top = QHBoxLayout()
        self.lbl_rev = QLabel("")
        self.lbl_rev.setStyleSheet("font-size: 12pt; font-weight: 700;")
        top.addWidget(self.lbl_rev)
        top.addStretch()
        self.chk_lbl = QCheckBox("Show labels")
        self.chk_lbl.setChecked(True)
        self.chk_lbl.toggled.connect(lambda _v: self._fill_gallery())
        top.addWidget(self.chk_lbl)
        self.cmb_filter = QComboBox()
        self.cmb_filter.addItems(["All pictures", "Only with no part",
                                  "Real shots (train/test)"])
        self.cmb_filter.currentIndexChanged.connect(
            lambda _i: self._fill_gallery())
        top.addWidget(self.cmb_filter)
        lay.addLayout(top)
        self.gal = QListWidget()
        self.gal.setViewMode(QListWidget.ViewMode.IconMode)
        self.gal.setIconSize(QSize(220, 160))
        self.gal.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.gal.setUniformItemSizes(True)
        self.gal.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection)
        self.gal.itemDoubleClicked.connect(self._view_big)
        lay.addWidget(self.gal, stretch=1)
        bot = QHBoxLayout()
        bot.addWidget(btn("Delete selected", self._gal_delete, C_NG,
                          "Delete key works too"))
        bot.addWidget(btn("Top up to the number", self._gal_topup,
                          "#44444e"))
        bot.addStretch()
        self.lbl_split = hint("")
        bot.addWidget(self.lbl_split)
        bot.addWidget(btn("Make split + labels", self._make_split, C_OK,
                          "train / val from generated pictures, test from "
                          "your real TEST shots; labels for every model "
                          "family"))
        lay.addLayout(bot)
        QShortcut(QKeySequence(Qt.Key.Key_Delete), self.gal,
                  activated=self._gal_delete)
        self._gal_timer = QTimer(self)
        self._gal_timer.timeout.connect(self._gal_batch)
        self._gal_todo = []

    def _gal_box(self):
        """Gallery tile size: the shape of the area (wide areas -> wide,
        flat tiles), so the pictures are not hidden or squeezed."""
        rs = self.p.data.get("region_size") or [4, 3]
        rw, rh = max(1, rs[0]), max(1, rs[1])
        w = 300 if rw / rh > 2.5 else 220
        h = int(min(220, max(36, w * rh / rw))) + 16
        return w, h

    def _enter_review(self):
        bw, bh = self._gal_box()
        self.gal.setIconSize(QSize(bw, bh))
        self._fill_gallery()
        self._show_split_info()
        self._set_status("Step 6: double-click to see a picture big. Select "
                         "bad pictures and delete them (Delete key). Then "
                         "'Make split + labels'.")

    def _fill_gallery(self):
        self.gal.clear()
        f = self.cmb_filter.currentIndex()
        todo = []
        if f in (0, 1):
            for it in self.p.generated():
                if f == 1 and not it.get("negative"):
                    continue
                todo.append(("gen", it["name"]))
        if f == 2:
            for s in self.p.shots:
                todo.append(("real", s["id"]))
        self._gal_todo = todo
        n = len(self.p.generated())
        self.lbl_rev.setText(f"{n} generated pictures   ·   "
                             f"{len(self.p.source_shots())} real shots   ·   "
                             f"{len(self.p.test_shots())} test shots")
        self._gal_timer.start(1)

    def _gal_batch(self):
        """Thumbnails in small batches, so the window stays responsive."""
        for _ in range(24):
            if not self._gal_todo:
                self._gal_timer.stop()
                return
            kind, key = self._gal_todo.pop(0)
            if kind == "gen":
                path = self.p.path("generated", "images", key + ".png")
                img = None
                if not self.chk_lbl.isChecked():
                    icon = self._thumb(path, 220, key, box=self._gal_box())
                    if icon is not None:
                        it = QListWidgetItem(icon, "")
                        it.setData(Qt.ItemDataRole.UserRole, (kind, key))
                        self.gal.addItem(it)
                    continue
                img = self.p.gen_image(key)
                lab = self.p.gen_label(key)
            else:
                img, lab = self._labelled_shot(key)
            if img is None:
                continue
            if self.chk_lbl.isChecked():
                img = synth.draw_labels(img, lab, self.p.classes)
            txt = key if kind == "gen" else (
                key + (" TEST" if self.p.shot(key).get("role") == "test"
                       else " real"))
            it = QListWidgetItem(thumb_icon(img, 220, txt,
                                            box=self._gal_box()), "")
            it.setData(Qt.ItemDataRole.UserRole, (kind, key))
            self.gal.addItem(it)

    def _gal_delete(self):
        names = [i.data(Qt.ItemDataRole.UserRole)[1]
                 for i in self.gal.selectedItems()
                 if i.data(Qt.ItemDataRole.UserRole)[0] == "gen"]
        if not names:
            return
        left = self.p.delete_generated(names)
        for i in list(self.gal.selectedItems()):
            self.gal.takeItem(self.gal.row(i))
        self.lbl_rev.setText(f"{left} generated pictures (deleted "
                             f"{len(names)})")
        self._show_split_info(stale=True)

    def _gal_topup(self):
        self.go(4)
        self._gen_start(append=True)

    def _view_big(self, item):
        keys = [self.gal.item(i).data(Qt.ItemDataRole.UserRole)
                for i in range(self.gal.count())]
        k0 = item.data(Qt.ItemDataRole.UserRole)

        def loader(k):
            kind, key = k
            if kind == "gen":
                img, lab = self.p.gen_image(key), self.p.gen_label(key)
                info = (f"{len(lab['objects'])} part(s), background "
                        f"{lab.get('background')}, other objects "
                        f"{lab.get('clutter', 0)}, seed {lab.get('seed')}")
            else:
                img, lab = self._labelled_shot(key)
                info = "real shot"
            return img, synth.draw_labels(img, lab, self.p.classes), info

        def delete(k):
            if k[0] != "gen":
                return False
            self.p.delete_generated([k[1]])
            return True
        v = ImageViewer(self, keys, loader, keys.index(k0) if k0 in keys
                        else 0, on_delete=delete, title="Pictures",
                        style=QSS)
        v.deleted.connect(self._gal_removed)
        v.exec()

    def _gal_removed(self, k):
        for i in range(self.gal.count()):
            if self.gal.item(i).data(Qt.ItemDataRole.UserRole) == k:
                self.gal.takeItem(i)
                break
        self.lbl_rev.setText(f"{len(self.p.generated())} generated pictures"
                             f"   ·   {len(self.p.source_shots())} real shots"
                             f"   ·   {len(self.p.test_shots())} test shots")
        self._show_split_info(stale=True)

    def _show_split_info(self, stale=False):
        sp_file = self.p.path("dataset", "split.json")
        if os.path.isfile(sp_file) and not stale:
            import json
            with open(sp_file) as f:
                sp = json.load(f)
            self.lbl_split.setText("Split: " + "  ".join(
                f"{k} {len(v)}" for k, v in sp.items()))
        else:
            self.lbl_split.setText("Split not made yet" if not stale else
                                   "Pictures changed - make the split again")

    def _make_split(self):
        if not self.p.generated():
            say(self, "warn", "No pictures yet")
            return
        if not self.p.test_shots():
            if not ask(self, "No TEST shots",
                       "Without real test shots the final score is measured "
                       "only on generated pictures and looks better than "
                       "reality. Continue anyway?", yes="Continue",
                       no="Take test shots"):
                self.go(1)
                return
        sp = make_split(self.p)
        self._set_status("Writing labels for every model family…", C_WARN)
        self.repaint()
        done = []
        for fmt in FORMATS:
            try:
                export(self.p, fmt, sp)
                done.append(fmt)
            except Exception as e:                       # noqa: BLE001
                self._log(f"{fmt}: {e}")
        self._show_split_info()
        self._set_status("Split and labels ready (" + ", ".join(done)
                         + "). Training comes next.", C_OK)

    # ========================================================== 7. TRAIN
    def _page_train(self, w):
        from .train_page import TrainPage
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        self.train_page = TrainPage(self, btn, hint, title, say, ask, QSS)
        lay.addWidget(self.train_page)

    def _enter_train(self):
        self.train_page.enter()
        self._set_status("Step 7: pick a model (★ = suggested for this PC), "
                         "check the settings and press Start. When it ends, "
                         "read the results and press 'Use this model'.")

    # ========================================================= 8. DEPLOY
    def _page_deploy(self, w):
        from .deploy_page import DeployPage
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        self.deploy_page = DeployPage(self, btn, hint, title, say, ask, QSS)
        lay.addWidget(self.deploy_page)

    def _enter_deploy(self):
        self.deploy_page.enter()
        self._set_status("Step 8 (optional): build faster versions for this "
                         "PC, check that they still find the parts, pick "
                         "one and the score cutoff, and press 'Use this "
                         "version'.")

    # ------------------------------------------------------------ close
    def accept(self):
        dp = getattr(self, "deploy_page", None)
        if dp is not None and dp.running() and dp.proc is not None:
            if not ask(self, "Building versions",
                       "Stop building and close? Versions checked so far "
                       "are kept.", yes="Stop and close", no="Wait"):
                return
            dp._killed = True
            dp.proc.kill()
            dp.proc.waitForFinished(5000)
        tp = getattr(self, "train_page", None)
        if tp is not None and tp.running() and tp.proc is not None and \
                tp.cloud:
            # the training itself runs on Kaggle: closing only stops
            # watching it
            if not ask(self, "Training runs on Kaggle",
                       "Close anyway? The training goes on at Kaggle. Open "
                       "step 7 later and press 'Follow / download the last "
                       "Kaggle run' to get the result.", yes="Close",
                       no="Stay"):
                return
            tp._killed = True
            tp.proc.kill()
            tp.proc.waitForFinished(5000)
        elif tp is not None and tp.running() and tp.proc is not None:
            if not ask(self, "Training is running",
                       "Stop the training now and close? (The last finished "
                       "epoch is kept.)", yes="Stop and close",
                       no="Keep training"):
                return
            tp._killed = True
            tp.proc.kill()
            tp.proc.waitForFinished(5000)
        if self._gen_running():
            say(self, "warn", "Generation is running", "Press Stop first.")
            return
        if self.stack.currentIndex() == 2:
            self._save_marks()
        self._live.stop()
        super().accept()

    def reject(self):
        self.accept()

    def summary(self):
        """Short text for the scene builder."""
        p = self.p
        return (f"{len(p.classes)} part name(s), "
                f"{len(p.source_shots())} shots, {len(p.test_shots())} "
                f"test, {len(p.generated())} pictures")


class CutoutDialog(QDialog):
    """Mark one or more OTHER objects in a picture (box -> automatic cut,
    brush to correct)."""

    def __init__(self, parent, img, background=None):
        super().__init__(parent)
        self.setWindowTitle("Mark the other object(s)")
        self.setStyleSheet(QSS)
        v = QVBoxLayout(self)
        v.addWidget(hint("Draw a box around each object (it is cut out by "
                         "itself), correct with the brush, then OK."))
        row = QHBoxLayout()
        self.ed = MaskEditor()
        self.ed.background = background
        self.ed.set_image(img, [])
        tools = QVBoxLayout()
        for key, txt in ((TOOL_BOX, "▭  Box"), (TOOL_ADD, "✚  Brush +"),
                         (TOOL_ERASE, "✖  Brush −"),
                         (TOOL_HINT, "◎  Hint clicks")):
            b = QRadioButton(txt)
            b.toggled.connect(lambda on, k=key: on and setattr(self.ed,
                                                               "tool", k))
            b.setChecked(key == TOOL_BOX)
            tools.addWidget(b)
        sl = QSlider(Qt.Orientation.Horizontal)
        sl.setRange(1, 60)
        sl.setValue(8)
        sl.valueChanged.connect(lambda x: setattr(self.ed, "brush", x))
        tools.addWidget(QLabel("Brush size"))
        tools.addWidget(sl)
        tools.addWidget(btn("Delete selected", self.ed.delete_selected,
                            C_NG))
        tools.addStretch()
        row.addWidget(self.ed, stretch=1)
        row.addLayout(tools)
        v.addLayout(row, stretch=1)
        v.addWidget(zoom_bar(self.ed))
        self.msg = hint("")
        self.ed.message.connect(self.msg.setText)
        v.addWidget(self.msg)
        v.addLayout(self._buttons())
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self.ed.undo)
        self.resize(1100, 760)

    def _buttons(self):
        r = QHBoxLayout()
        r.addStretch()
        r.addWidget(btn("Cancel", self.reject, "#44444e"))
        r.addWidget(btn("OK - keep these objects", self.accept, C_OK))
        return r

    def result(self):
        return self.ed.result()


def summary_of(area_dir):
    """Short state text of an area's Part Train data (no window)."""
    p = PartProject(area_dir)
    if not p.exists():
        return "Not started"
    txt = (f"{len(p.classes)} part name(s), {len(p.source_shots())} shots, "
           f"{len(p.test_shots())} test, {len(p.generated())} pictures")
    from .infer import model_info
    was = (model_info(area_dir) or {}).get("region_size")
    now = p.data.get("region_size")
    if was and now and list(was) != list(now):
        txt += (f"  -  the model was trained with {was[0]}x{was[1]} px, the "
                f"shots now have {now[0]}x{now[1]} px: train again")
    return txt
