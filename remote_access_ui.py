"""
remote_access_ui.py  -  Remote access inside Vision Suite (Qt part).

    install(app)     called once by the main window

* The remote user sees the windows of THIS program only (not the desktop)
  and, after "Take control", uses them with mouse and keyboard.
* While only looking, production goes on as normal.
* While in control, NO signal goes to the machine (socket and PLC).
* The bar at the top of the station shows who is connected; "Stop" there
  ends it at once.  The remote user can neither see nor press that bar.
"""
import functools
import time
import traceback

import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import (QObject, Qt, QTimer, QPoint, QPointF, QRect,
                          QEvent, pyqtSignal, QCoreApplication)
from PyQt6.QtGui import QImage, QMouseEvent, QWheelEvent, QKeyEvent
from PyQt6.QtNetwork import QAbstractSocket, QNetworkInterface
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QGridLayout,
                             QHBoxLayout, QInputDialog, QLabel, QLineEdit,
                             QPushButton, QRadioButton, QSpinBox,
                             QVBoxLayout, QWidget)

import remote_access as ra

K = Qt.Key
KEYS = {"Enter": K.Key_Return, "Backspace": K.Key_Backspace,
        "Delete": K.Key_Delete, "Tab": K.Key_Tab, "Escape": K.Key_Escape,
        "ArrowLeft": K.Key_Left, "ArrowRight": K.Key_Right,
        "ArrowUp": K.Key_Up, "ArrowDown": K.Key_Down, "Home": K.Key_Home,
        "End": K.Key_End, "PageUp": K.Key_PageUp,
        "PageDown": K.Key_PageDown, "Insert": K.Key_Insert,
        " ": K.Key_Space}
KEYS.update({f"F{i}": getattr(K, f"Key_F{i}") for i in range(1, 13)})
QSS = ("QDialog, QWidget#bar { background: #121530; } QLabel, QCheckBox, "
       "QRadioButton { "
       "color: #eef0ff; font-size: 11pt; } QLineEdit { background: #080a17; "
       "color: #eef0ff; border: 1px solid #39407a; border-radius: 6px; "
       "padding: 5px 8px; font-size: 11pt; min-height: 22px; } "
       "QRadioButton::indicator { width: 14px; height: 14px; border-radius: "
       "9px; border: 2px solid #8fa8ff; background: #080a17; } "
       "QRadioButton::indicator:checked { background: qradialgradient(cx:0.5,"
       "cy:0.5,radius:0.5,fx:0.5,fy:0.5,stop:0 #8b5cf6,stop:0.55 #8b5cf6,"
       "stop:0.65 #080a17,stop:1 #080a17); } "
       "QPushButton { background: #3b55d9; "
       "color: white; border: none; border-radius: 7px; padding: 8px 16px; "
       "font-weight: 600; }")


def _safe(fn):
    """An error here must never stop the inspection program."""
    @functools.wraps(fn)
    def run(self, *a):
        try:
            return fn(self, *a)
        except Exception as e:                           # noqa: BLE001
            now = time.time()
            if now - getattr(self, "_t_err", 0) > 10:
                self._t_err = now
                print("Remote access:", traceback.format_exc())
                ra.write_log(self.base, f"ERROR in {fn.__name__}: {e}")
    return run


def _button(text, fn, color=None):
    b = QPushButton(text)
    b.setFocusPolicy(Qt.FocusPolicy.NoFocus)          # scanner Enter-safe
    b.setAutoDefault(False)
    if color:
        b.setStyleSheet(f"background: {color};")
    b.clicked.connect(lambda *_: fn())
    return b


class Bar(QWidget):
    """'Remote user connected' on the station."""

    def __init__(self, parent, remote):
        super().__init__(parent, Qt.WindowType.Tool
                         | Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setObjectName("bar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setStyleSheet(QSS + "QWidget#bar { border: 2px solid #f59e0b; }")
        h = QHBoxLayout(self)
        h.setContentsMargins(14, 6, 8, 6)
        self.lbl = QLabel("")
        h.addWidget(self.lbl)
        self.yes = _button("Allow control", lambda: remote.answer(True),
                           "#0b8159")
        self.no = _button("Refuse", lambda: remote.answer(False), "#44444e")
        h.addWidget(self.yes)
        h.addWidget(self.no)
        h.addWidget(_button("Stop remote", lambda: remote.stop_user(
            "Stopped at the station."), "#c42343"))


class Remote(QObject):
    _status = pyqtSignal(str)
    _open = pyqtSignal(int, str, bool)
    _text = pyqtSignal(int, object)
    _data = pyqtSignal(int, object)
    _closed = pyqtSignal(int)

    def __init__(self, app, base="models"):
        super().__init__(app)
        self.app, self.base = app, base
        self.set = ra.Settings(base)
        self.vid, self.who = None, ""
        self.control = self.asking = False
        self.mode = "fast"
        self.region = None             # piece of the screen, when zoomed
        self.layout_ = []              # [(widget, QRect in the picture)]
        self.size_ = (1, 1)
        self.buttons = Qt.MouseButton.NoButton
        self.press_w = None
        self.last_click = (0.0, QPoint(), None)
        self.inbox = ra.Inbox()
        self.bar = None
        self._t_grab = 0.0
        self._native = None
        q = Qt.ConnectionType.QueuedConnection
        self._open.connect(self._opened, q)
        self._text.connect(self._message, q)
        self._data.connect(self._file_data, q)
        self._closed.connect(self._gone, q)
        self.link = ra.RemoteLink(self.set, self.log, self._status.emit,
                                  self._open.emit, self._text.emit,
                                  self._data.emit, self._closed.emit)
        self.sender = ra.Sender(self.link)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._was_master = False
        self._relock = QTimer(self)
        self._relock.setInterval(120_000)
        self._relock.timeout.connect(self._lock_again)
        self._gate_signals()
        self._held = 0.0               # when a user in control was cut off
        self._warned = False
        QCoreApplication.instance().aboutToQuit.connect(self.link.end)
        self._clock = QTimer(self)
        self._clock.timeout.connect(self._time_over)
        self._clock.start(5000)
        if self.set.is_open() and not self.set.problems():
            QTimer.singleShot(1500, self.link.start)
        elif not self.set.d["key"] and not self.set.d["asked"]:
            QTimer.singleShot(4000, self._first_time)

    @_safe
    def _first_time(self):
        """Once, when remote access was never set up."""
        if self.set.d["key"] or self.set.d["asked"]:
            return
        busy = getattr(self.app, "process_running", lambda: False)()
        if busy or QApplication.activeModalWidget() is not None or \
                not self.app.isVisible():
            QTimer.singleShot(20000, self._first_time)
            return
        d = QDialog(self.app)
        d.setWindowTitle("Remote access")
        d.setStyleSheet(QSS)
        v = QVBoxLayout(d)
        v.setContentsMargins(24, 20, 24, 20)
        v.setSpacing(14)
        t = QLabel("Use this station from another place?")
        t.setStyleSheet("font-size: 16pt; font-weight: 700;")
        v.addWidget(t)
        t = QLabel("Remote access is not set up yet. You can do it now, or "
                   "later under Master -> Remote access. The master password "
                   "is needed.")
        t.setWordWrap(True)
        v.addWidget(t)
        row = QHBoxLayout()
        row.addWidget(_button("Do not ask again", lambda: d.done(2),
                              "#44444e"))
        row.addStretch()
        row.addWidget(_button("Later", lambda: d.done(0), "#44444e"))
        row.addWidget(_button("Set up now", lambda: d.done(1), "#0b8159"))
        v.addLayout(row)
        d.setMinimumWidth(620)
        a = d.exec()
        if a == 2:
            self.set.d["asked"] = True
            self.set.save()
        elif a == 1:
            if not getattr(self.app, "master_mode", False):
                self.app.ask_master()
            if getattr(self.app, "master_mode", False):
                self.open_settings()

    @_safe
    def _time_over(self):
        """The chosen time (1 day, 10 days ...) is over: close by itself."""
        s = self.set
        if not s.d["enabled"] or not s.d["until"]:
            return
        left = s.d["until"] - time.time()
        if left > 0:
            if left < 600 and self.vid is not None and not self._warned:
                self._warned = True
                self._state("Remote access closes in "
                            f"{int(left / 60) + 1} min. Save your work.")
            return
        s.d["enabled"] = False
        try:
            s.save()
        except OSError as e:
            print("Remote access:", e)
        self.log("the time is over - remote access switched off")
        self.stop_user("The time for remote access is over.")
        # a moment, so the user still gets this message
        QTimer.singleShot(1500, lambda: self.set.d["enabled"]
                          or self.link.end())

    def log(self, text):
        ra.write_log(self.base, text)
        cl = getattr(self.app, "comm_log", None)
        if cl is not None:
            try:
                self.app.after(0, lambda: cl.add("EVT", "REMOTE: " + text))
            except Exception:                            # noqa: BLE001
                pass

    # ---------------------------------------------------- machine signals
    def _gate_signals(self):
        """Every signal to the machine passes here; while a remote user is in
        control nothing is sent."""
        def gate(fn, what):
            def send(*a, **k):
                if self.control:
                    now = time.time()
                    if now - getattr(self, "_t_gate", 0) > 5:
                        self._t_gate = now
                        self.log(f"{what} NOT sent - remote user in control")
                    return 0
                return fn(*a, **k)
            return send
        for e in getattr(getattr(self.app, "engine", None), "engines",
                         {}).values():
            e.send = gate(e.send, "machine signal")
        try:
            import plc_s7
            if not getattr(plc_s7.S7Link, "_remote_gate", False):
                raw, me = plc_s7.S7Link.write, self

                def write(link, addr, value):
                    return gate(lambda: raw(link, addr, value),
                                "PLC write")()
                plc_s7.S7Link.write = write
                plc_s7.S7Link._remote_gate = me
        except Exception as e:                           # noqa: BLE001
            print("Remote access: PLC writes not guarded:", e)

    # ------------------------------------------------------------ session
    @_safe
    def _opened(self, vid, who, back=False):
        if vid != self.link.active:
            return
        self.vid, self.who = vid, who
        self.region = None
        self.control = self.asking = False
        self.sender.fresh()
        self.log(f"'{who}' " + ("came back after a lost connection" if back
                                else "connected (looking)"))
        self.link.text(vid, {"t": "in", "text": self._text_now(),
                             "back": self.link.token()})
        self._timer.start(60)
        self._show_bar()
        held, self._held = self._held, 0.0
        if back and time.time() - held < ra.BACK_S:
            # was in control when the line was cut: goes on where it was
            if getattr(self.app, "process_running", lambda: False)():
                self._state("You are back, looking only: a part is being "
                            "checked. Take control again when it is done.")
            else:
                self._begin_control()

    @_safe
    def _gone(self, vid):
        if vid != self.vid:
            return
        self._held = time.time() if self.control else 0.0
        self._end_control()
        self.log(f"'{self.who}' disconnected")
        self.vid = None
        self._timer.stop()
        if self.bar is not None and not sip.isdeleted(self.bar):
            self.bar.close()
            self.bar.deleteLater()
        self.bar = None

    @_safe
    def stop_user(self, why):
        if self.vid is not None:
            self.link.kick(self.vid, why)
            # do not wait for the server
            self._gone(self.vid)
            self._held = 0.0

    def _text_now(self):
        if self.control:
            return "You are in control. NO signals go to the machine."
        if self.asking:
            return "Waiting: somebody at the station must press Allow."
        return "Looking only. Production goes on as normal." + (
            f" Open {self.set.until_text()}." if self.set.d["until"] else "")

    def _state(self, text=None):
        if self.vid is not None:
            self.link.text(self.vid, {"t": "state", "control": self.control,
                                      "text": text or self._text_now()})
        self._show_bar()

    def _want_control(self):
        busy = getattr(self.app, "process_running", None)
        try:
            running = bool(busy and busy())
        except Exception:                                # noqa: BLE001
            running = True
        if running:
            self._state("A part is being checked right now. Try again when "
                        "it is finished.")
        elif self.set.d.get("ask_here", True):
            self.asking = True
            self.log(f"'{self.who}' asks for control")
            self._state()
        else:
            self._begin_control()

    @_safe
    def answer(self, yes):
        if not self.asking:
            return
        self.asking = False
        if yes:
            self._begin_control()
        else:
            self.log("control refused at the station")
            self._state("The station refused. Looking only.")

    @_safe
    def _begin_control(self):
        self.asking, self.control = False, True
        if not self._relock.isActive():      # opened by the remote user?
            self._was_master = bool(getattr(self.app, "master_mode", False))
        self._relock.stop()
        # file windows of the desktop cannot be shown to the remote user
        A = Qt.ApplicationAttribute.AA_DontUseNativeDialogs
        self._native = QCoreApplication.testAttribute(A)
        QCoreApplication.setAttribute(A, True)
        self.log(f"'{self.who}' IN CONTROL - machine signals stopped")
        self._state()

    def _end_control(self, tell=False):
        self.asking = False
        if self.control:
            self._release_button()
            self.control = False
            QCoreApplication.setAttribute(
                Qt.ApplicationAttribute.AA_DontUseNativeDialogs,
                bool(self._native))
            self.inbox.cancel()
            self.log("control ended - machine signals on again")
            if getattr(self.app, "master_mode", False) and \
                    not self._was_master:
                self._relock.start()
        if tell:
            self._state()

    @_safe
    def _lock_again(self):
        """Master mode that the remote user opened does not stay open.  Two
        minutes to come back after a lost connection; an open window (a
        training, for example) is never closed for this."""
        if self.control or QApplication.activeModalWidget() is not None:
            return                       # the timer asks again
        if getattr(self.app, "process_running", lambda: False)():
            return
        self._relock.stop()
        if getattr(self.app, "master_mode", False):
            self.log("master mode closed after the remote session")
            self.app.leave_master()

    # -------------------------------------------------- bar at the station
    def _show_bar(self):
        if self.vid is None:
            return
        # an open dialog blocks every window that does not belong to it
        par = QApplication.activeModalWidget() or self.app
        if self.bar is not None and sip.isdeleted(self.bar):
            self.bar = None                   # went with its dialog
        if self.bar is None or self.bar.parentWidget() is not par:
            if self.bar is not None:
                self.bar.hide()
                self.bar.deleteLater()
            self.bar = Bar(par, self)
        b = self.bar
        b.yes.setVisible(self.asking)
        b.no.setVisible(self.asking)
        b.lbl.setText(
            f"Remote user '{self.who}' wants to use this station" if
            self.asking else f"Remote user '{self.who}' IN CONTROL  -  no "
            "signals to the machine" if self.control else
            f"Remote user '{self.who}' is looking")
        b.adjustSize()
        g = self.app.geometry()
        b.move(g.x() + (g.width() - b.width()) // 2, g.y() + 4)
        if not b.isVisible():
            b.show()
            b.raise_()

    # ------------------------------------------------------------ picture
    def _windows(self):
        """Our visible windows, lowest first."""
        skip = {"_Shield", "Bar"}
        tops = [w for w in QApplication.topLevelWidgets()
                if w.isVisible() and w is not self.app
                and type(w).__name__ not in skip
                and w.width() > 1 and w.height() > 1
                and not w.testAttribute(
                    Qt.WidgetAttribute.WA_DontShowOnScreen)]
        modal, pop = QApplication.activeModalWidget(), \
            QApplication.activePopupWidget()
        act = QApplication.activeWindow()

        def rank(w):
            depth, p = 0, w.parentWidget()
            while p is not None:
                depth, p = depth + 1, p.parentWidget()
            popup = w.windowType() in (Qt.WindowType.Popup,
                                       Qt.WindowType.ToolTip)
            return (w is pop, popup, w is modal, w.isModal(), w is act,
                    depth)
        return [self.app] + sorted(tops, key=rank)

    def _arrange(self):
        base = self.app.size()
        W, H = base.width(), base.height()
        org = self.app.mapToGlobal(QPoint(0, 0))
        out = []
        for w in self._windows():
            if w is self.app:
                out.append((w, QRect(0, 0, W, H)))
                continue
            p = w.mapToGlobal(QPoint(0, 0)) - org
            if QApplication.platformName().startswith("wayland") and \
                    w.windowType() != Qt.WindowType.Popup and p == -org:
                p = QPoint((W - w.width()) // 2, (H - w.height()) // 2)
            x = max(0, min(p.x(), W - w.width()))
            y = max(0, min(p.y(), H - w.height()))
            out.append((w, QRect(x, y, w.width(), w.height())))
        self.layout_, self.size_ = out, (W, H)
        return W, H

    @_safe
    def _tick(self):
        if self.vid is None:
            return
        self._show_bar()
        now = time.time()
        # looking only: few pictures, so the inspection is not disturbed
        gap = max(0.4 if self.mode == "fast" else 0.12, 6 * self._t_grab)
        if not self.control:
            gap = max(gap, 0.5)
        if now - getattr(self, "_last", 0) < gap or not self.sender.free():
            return
        self._last = now
        try:
            W, H = self._arrange()
            t0 = time.time()
            pic = None
            for w, r in self.layout_:
                a = self._grab(w, r)
                if pic is None:
                    pic = a
                else:
                    x, y = r.x(), r.y()
                    h2, w2 = min(a.shape[0], H - y), min(a.shape[1], W - x)
                    pic[y:y + h2, x:x + w2] = a[:h2, :w2]
            self._t_grab = time.time() - t0
        except RuntimeError:                  # a window closed just now
            return
        r = self.region
        if r is not None:                     # zoomed: only this piece
            x0, y0 = int(r[0] * W), int(r[1] * H)
            x1 = min(W, max(x0 + 16, int(round((r[0] + r[2]) * W))))
            y1 = min(H, max(y0 + 16, int(round((r[1] + r[3]) * H))))
            x0, y0 = min(x0, x1 - 16), min(y0, y1 - 16)
            pic = pic[y0:y1, x0:x1].copy()
            r = (x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H)
        self.sender.put(self.vid, pic, self.mode, r)

    @staticmethod
    def _grab(w, r):
        img = w.grab().toImage().convertToFormat(QImage.Format.Format_RGB888)
        if img.width() != r.width() or img.height() != r.height():
            img = img.scaled(r.width(), r.height(),
                             Qt.AspectRatioMode.IgnoreAspectRatio,
                             Qt.TransformationMode.SmoothTransformation)
        p = img.constBits()
        p.setsize(img.sizeInBytes())
        a = np.frombuffer(p, np.uint8).reshape(img.height(),
                                               img.bytesPerLine())
        return a[:, :3 * img.width()].reshape(
            img.height(), img.width(), 3)[..., ::-1].copy()

    # -------------------------------------------------------------- input
    @_safe
    def _message(self, vid, d):
        if vid != self.vid:
            return
        t = d.get("t")
        try:
            if t == "hi":
                self.link.text(vid, {"t": "hi"})
            elif t == "ack":
                self.sender.ack()
            elif t == "v":
                r = d.get("r")
                if r is not None:
                    r = [min(1.0, max(0.0, float(v))) for v in r]
                    if len(r) != 4 or not (r[2] > 0 and r[3] > 0
                                           and r[0] < 1 and r[1] < 1):
                        return
                self.region = r
                self._last = 0
            elif t == "q":
                self.mode = str(d.get("v"))
                self.sender.fresh()
            elif t == "control" and not self.control and not self.asking:
                self._want_control()
            elif t == "release":
                self._end_control(tell=True)
            elif not self.control:
                return
            elif t == "m":
                self._mouse(d)
            elif t == "w":
                self._wheel(d)
            elif t == "text":
                self._type(str(d.get("v", ""))[:5000])
            elif t == "k":
                self._key(str(d.get("v", "")), int(d.get("k", 0)))
            elif t == "file":
                name = str(d.get("name", ""))
                self.log(f"file from the remote user: {name[:120]}")
                if self.inbox.begin(name, d.get("size", -1)):
                    self._filed()
                else:
                    self.link.text(vid, {"t": "more"})
        except (ValueError, TypeError, KeyError, IndexError, OSError) as e:
            if t == "file":
                self.link.text(vid, {"t": "filed", "text": f"Not sent: {e}"})
        except RuntimeError:
            pass                              # the window closed meanwhile

    @staticmethod
    def _mods(k):
        M = Qt.KeyboardModifier
        m = M.NoModifier
        for bit, x in ((1, M.ShiftModifier), (2, M.ControlModifier),
                       (4, M.AltModifier)):
            if k & bit:
                m |= x
        return m

    def _hit(self, p):
        """(window, point in it) for a place in the picture 0..1."""
        W, H = self.size_
        pt = QPoint(int(min(max(float(p[0]), 0), 1) * (W - 1)),
                    int(min(max(float(p[1]), 0), 1) * (H - 1)))
        if self.press_w is not None:
            for w, r in self.layout_:
                if w is self.press_w:
                    return w, pt - r.topLeft()
        for w, r in reversed(self.layout_):
            if r.contains(pt) and w.windowType() != Qt.WindowType.ToolTip:
                return w, pt - r.topLeft()
        return self.app, pt

    def _blocked(self, w):
        """A window behind an open dialog takes no input."""
        if QApplication.activePopupWidget() is not None:
            return False
        m = QApplication.activeModalWidget()
        if m is None or w is m:
            return False
        p = w
        while p is not None:
            if p is m:
                return False
            p = p.parentWidget()
        return True

    def _mouse(self, d):
        if d.get("a") == "down" and self.press_w is None:
            self._arrange()          # a list may have closed just now
        w, pt = self._hit(d["p"])
        a = d.get("a")
        B, T = Qt.MouseButton, QEvent.Type
        btn = {0: B.LeftButton, 1: B.MiddleButton,
               2: B.RightButton}.get(d.get("n", 0), B.LeftButton)
        if w is None or not w.isVisible() or w.windowHandle() is None:
            self.press_w, self.buttons = None, B.NoButton
            return
        if self._blocked(w) and self.press_w is None:
            return
        if a == "down":
            now = time.time()
            t0, p0, w0 = self.last_click
            dbl = (now - t0 < 0.45 and w0 is w and btn == B.LeftButton
                   and (pt - p0).manhattanLength() < 8)
            self.last_click = (0.0 if dbl else now, pt, w)
            self.press_w = w
            self.buttons |= btn
            typ = T.MouseButtonDblClick if dbl else T.MouseButtonPress
            if w.isWindow() and not w.isActiveWindow() and \
                    w.windowType() != Qt.WindowType.Popup:
                w.activateWindow()
        elif a == "up":
            if not self.buttons & btn:
                return                        # its press was not taken
            self.buttons &= ~btn
            typ = T.MouseButtonRelease
            if self.buttons == B.NoButton:
                self.press_w = None
        else:
            btn, typ = B.NoButton, T.MouseMove
        self._send_mouse(w, pt, typ, btn, self._mods(int(d.get("k", 0))))

    def _send_mouse(self, w, pt, typ, btn, mods):
        lp = QPointF(pt)
        QCoreApplication.sendEvent(w.windowHandle(), QMouseEvent(
            typ, lp, lp, QPointF(w.mapToGlobal(pt)), btn, self.buttons,
            mods))

    def _release_button(self):
        w, b = self.press_w, self.buttons
        self.press_w, self.buttons = None, Qt.MouseButton.NoButton
        if w is not None and b != Qt.MouseButton.NoButton:
            try:
                self._send_mouse(w, QPoint(-5, -5),
                                 QEvent.Type.MouseButtonRelease,
                                 Qt.MouseButton.LeftButton,
                                 Qt.KeyboardModifier.NoModifier)
            except (RuntimeError, AttributeError):
                pass

    def _wheel(self, d):
        w, pt = self._hit(d["p"])
        if self._blocked(w) or w.windowHandle() is None:
            return

        def lim(v):
            return int(max(-960, min(960, float(v) * 1.2)))
        QCoreApplication.sendEvent(w.windowHandle(), QWheelEvent(
            QPointF(pt), QPointF(w.mapToGlobal(pt)), QPoint(),
            QPoint(lim(d["x"]), lim(d["y"])), self.buttons,
            self._mods(int(d.get("k", 0))),
            Qt.ScrollPhase.NoScrollPhase, False))

    def _target(self):
        """The widget that gets the keys."""
        pop = QApplication.activePopupWidget()
        if pop is not None:
            return pop.focusWidget() or pop
        m = QApplication.activeModalWidget()
        f = QApplication.focusWidget()
        if f is not None and (m is None or m is f or m.isAncestorOf(f)):
            return f
        top = m or QApplication.activeWindow() or self.app
        return top.focusWidget() or top

    def _type(self, text):
        for ch in text.replace("\r\n", "\n"):
            if ch in "\n\r":
                self._key("Enter", 0)
                continue
            w = self._target()
            up = ch.upper()
            k = ord(up) if len(up) == 1 and 32 <= ord(up) < 127 else 0
            for typ in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
                QCoreApplication.sendEvent(w, QKeyEvent(
                    typ, k, Qt.KeyboardModifier.NoModifier, ch))

    def _key(self, name, k):
        key = KEYS.get(name)
        if key is None and len(name) == 1 and 32 <= ord(name.upper()) < 127:
            key = Qt.Key(ord(name.upper()))
        if key is None:
            return
        mods = self._mods(k)
        if key == K.Key_Tab and k & 1:
            key = K.Key_Backtab
        QTest.keyClick(self._target(), key, mods)      # shortcuts too

    # -------------------------------------------------------------- files
    @_safe
    def _file_data(self, vid, b):
        if vid != self.vid or not self.control:
            return
        try:
            if self.inbox.add(b):
                self._filed()
            else:
                self.link.text(vid, {"t": "more"})
        except (ValueError, OSError) as e:
            self.inbox.cancel()
            self.link.text(vid, {"t": "filed", "text": f"Not sent: {e}"})

    def _filed(self):
        self.log(f"file saved: {self.inbox.path}")
        self.link.text(self.vid, {"t": "filed", "text":
                                  f"Saved on the station: {self.inbox.path}"})

    # ----------------------------------------------------------- settings
    def open_settings(self):
        if self.vid is not None:             # also: not by the remote user
            M = getattr(__import__("sys").modules.get("__main__"),
                        "Message", None)
            if M:
                M.warn(self.app, "A remote user is connected",
                       "Press 'Stop remote' first.")
            return
        SettingsDialog(self.app, self).exec()


def own_addresses(port):
    """Addresses of this PC for the browser."""
    out = []
    for i in QNetworkInterface.allInterfaces():
        F = QNetworkInterface.InterfaceFlag
        n = i.name().lower()
        if not i.flags() & F.IsUp or i.flags() & F.IsLoopBack or \
                n.startswith(("docker", "br-", "veth", "virbr")):
            continue
        for e in i.addressEntries():
            a = e.ip()
            if a.protocol() == QAbstractSocket.NetworkLayerProtocol \
                    .IPv4Protocol and not a.toString().startswith("169.254."):
                out.append(f"https://{a.toString()}:{port}")
    return out


class SettingsDialog(QDialog):
    def __init__(self, parent, remote):
        super().__init__(parent)
        self.r = remote
        d = remote.set.d
        first = not d["key"]
        self.setWindowTitle("Remote access")
        self.setStyleSheet(QSS)
        self.setMinimumWidth(760)
        v = QVBoxLayout(self)
        v.setContentsMargins(22, 16, 22, 16)
        v.setSpacing(8)

        def head(t):
            w = QLabel(t)
            w.setStyleSheet("font-size: 12.5pt; font-weight: 700; "
                            "margin-top: 6px;")
            v.addWidget(w)

        def note(t):
            w = QLabel(t)
            w.setWordWrap(True)
            w.setStyleSheet("color: #aab2df; font-size: 10pt;")
            return w
        t = QLabel("Remote access")
        t.setStyleSheet("font-size: 17pt; font-weight: 700;")
        v.addWidget(t)
        v.addWidget(note(
            "Use this program from another place in a web browser. While the "
            "remote user is in control, no signals go to the machine."))
        # ---- where
        head("1.  How do you want to connect?")
        self.r_local = QRadioButton("Server on this PC  -  same network or "
                                    "VPN. Starts by itself, nothing to type")
        self.r_cloud = QRadioButton("Cloud or other server  -  from "
                                    "everywhere with internet")
        (self.r_local if d["mode"] == "local" else self.r_cloud).setChecked(
            True)
        v.addWidget(self.r_local)
        self.w_local = QWidget()
        h = QHBoxLayout(self.w_local)
        h.setContentsMargins(28, 0, 0, 0)
        self.addr = note("")
        self.addr.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        h.addWidget(self.addr, stretch=1)
        v.addWidget(self.w_local)
        v.addWidget(self.r_cloud)
        # every server has its own address, key and fingerprint
        self.servers = [dict(s) for s in d["servers"]]
        self.cmb = QComboBox()
        box = ("QComboBox, QSpinBox, QComboBox QAbstractItemView { "
               "background: #080a17; color: #eef0ff; border: 1px solid "
               "#39407a; padding: 6px; font-size: 11pt; }")
        self.cmb.setStyleSheet(box)
        pick = QWidget()
        h = QHBoxLayout(pick)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.cmb, stretch=1)
        h.addWidget(_button("Add", self._add, "#44444e"))
        h.addWidget(_button("Remove", self._remove, "#44444e"))
        self.url = QLineEdit()
        self.url.setPlaceholderText("https://...")
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.pin = QLineEdit()
        self.pin.setPlaceholderText(
            "only for a server with its own certificate, else leave empty")
        self.cur = 0
        self._list(next((i for i, s in enumerate(self.servers)
                         if s["name"] == d["server"]), 0))
        self.cmb.currentIndexChanged.connect(self._picked)

        def grid(rows, left=0):
            w = QWidget()
            g = QGridLayout(w)
            g.setContentsMargins(left, 0, 0, 0)
            g.setVerticalSpacing(6)
            g.setColumnMinimumWidth(0, 190 - left)
            for i, (lab, x) in enumerate(rows):
                g.addWidget(QLabel(lab), i, 0)
                g.addWidget(x, i, 1)
            v.addWidget(w)
            return w
        self.w_cloud = grid((("Server", pick), ("Address", self.url),
                             ("Server key", self.key),
                             ("Certificate fingerprint", self.pin)), 28)
        # ---- who
        head("2.  Login")
        self.sid = QLineEdit(d["station_id"])
        self.pw = QLineEdit()
        self.pw.setEchoMode(QLineEdit.EchoMode.Password)
        self.pw.setPlaceholderText(
            f"at least {ra.MIN_PASSWORD} characters" if first
            else "set - type here only to change it")
        self.pw2 = QLineEdit()
        self.pw2.setEchoMode(QLineEdit.EchoMode.Password)
        both = QWidget()
        h = QHBoxLayout(both)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.pw)
        h.addWidget(self.pw2)
        self.pw2.setPlaceholderText("the same password again")
        grid((("Station name", self.sid), ("Remote password", both)))
        # ---- how long
        head("3.  How long?")
        self.num = QSpinBox()
        self.num.setRange(1, 365)
        self.num.setValue(int(d["span"][0]))
        self.unit = QComboBox()
        for lab, k in (("hours", "hours"), ("days", "days"),
                       ("without a time limit", "always")):
            self.unit.addItem(lab, k)
        self.unit.setCurrentIndex(max(0, self.unit.findData(d["span"][1])))
        for w in (self.num, self.unit):
            w.setStyleSheet(box)
        row = QHBoxLayout()
        self.on = QCheckBox("Remote access is ON for")
        self.on.setChecked(bool(d["enabled"]) or first)
        row.addWidget(self.on)
        row.addWidget(self.num)
        row.addWidget(self.unit)
        row.addStretch()
        v.addLayout(row)
        self.new = QCheckBox("Start this time again from now")
        self.lim = note("")
        self.new.setVisible(remote.set.is_open() and bool(d["until"]))
        v.addWidget(self.new)
        v.addWidget(self.lim)
        self.auto = QCheckBox("The remote user may take control without "
                              "anybody at the station")
        self.auto.setChecked(not d["ask_here"])
        v.addWidget(self.auto)
        v.addWidget(note(
            "Without the tick somebody here must press 'Allow control' each "
            "time. Tick it only when nobody can be hurt or disturbed at the "
            "machine."))
        self.msg = QLabel("")
        self.msg.setWordWrap(True)
        self.msg.setMinimumHeight(44)
        self.msg.setStyleSheet("color: #ffb347;")
        v.addWidget(self.msg)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(_button("Close", self.reject, "#44444e"))
        row.addWidget(_button("Save", self.save, "#0b8159"))
        v.addLayout(row)
        self.r_local.toggled.connect(self._mode)
        for s in (self.num.valueChanged, self.unit.currentIndexChanged,
                  self.on.toggled, self.new.toggled):
            s.connect(self._time)
        self._mode()
        self._time()
        remote._status.connect(self._show)
        self._show(remote.link.status)

    def _mode(self, *_):
        loc = self.r_local.isChecked()
        self.w_local.setVisible(loc)
        self.w_cloud.setVisible(not loc)
        port = self.r.set.d["local_port"]
        a = own_addresses(port) if port else []
        self.addr.setText(
            "Open in your browser:  " + "   or   ".join(a) + "\nThe browser "
            "warns once, because this server made its certificate itself."
            if a else "The address for your browser is shown here after Save."
            if not port else "This PC has no network connection now.")
        QTimer.singleShot(0, self._fit_size)

    def _fit_size(self):
        """As high as needed (adjustSize stops at 2/3 of the screen)."""
        lay = self.layout()
        lay.activate()
        w = max(self.width(), 760)
        self.resize(w, max(lay.totalSizeHint().height(),
                           lay.totalHeightForWidth(w)))

    def _time(self, *_):
        s, k = self.r.set, self.unit.currentData()
        self.num.setVisible(k != "always")
        if not self.on.isChecked():
            t = "Remote access is off."
        elif k == "always":
            t = "Stays open until somebody switches it off."
        elif self._keeps():
            t = f"Open {s.until_text()}. Then it closes by itself."
        else:
            sec = self.num.value() * (3600 if k == "hours" else 86400)
            t = ("Starts with Save and closes by itself: "
                 + time.strftime("%d.%m.%Y %H:%M",
                                 time.localtime(time.time() + sec)))
        self.lim.setText(t)

    def _keeps(self):
        """The running time is not touched (only something else changed)."""
        s = self.r.set
        return (s.is_open() and not self.new.isChecked() and list(
            s.d["span"]) == [self.num.value(), self.unit.currentData()])

    # -- list of servers
    def _list(self, i):
        self.cmb.blockSignals(True)
        self.cmb.clear()
        self.cmb.addItems([s["name"] for s in self.servers])
        self.cmb.setCurrentIndex(i)
        self.cmb.blockSignals(False)
        self.cur = i
        s = self.servers[i]
        self.url.setText(s["url"])
        self.key.setText(s["relay_key"])
        self.pin.setText(s["pin"])

    def _keep(self):
        """What is typed belongs to the server shown until now."""
        self.servers[self.cur].update(
            url=self.url.text().strip().rstrip("/"),
            relay_key=self.key.text().strip(), pin=self.pin.text().strip())

    def _picked(self, i):
        self._keep()
        self._list(i)
        self.msg.setText("Press Save to use this server.")

    def _add(self):
        name, ok = QInputDialog.getText(self, "Add a server",
                                        "Name of the server")
        name = name.strip()[:40]
        if not ok or not name:
            return
        if any(s["name"].lower() == name.lower() for s in self.servers):
            self.msg.setText("This name is already in the list.")
            return
        self._keep()
        self.servers.append({"name": name, "url": "", "relay_key": "",
                             "pin": ""})
        self._list(len(self.servers) - 1)

    def _remove(self):
        if len(self.servers) < 2:
            self.msg.setText("One server must stay in the list.")
            return
        gone = self.servers.pop(self.cur)["name"]
        self._list(0)
        self.msg.setText(f"'{gone}' is removed when you press Save.")

    def _show(self, t):
        self.msg.setText(f"Status: {t}")
        if t.startswith("ready"):
            self._mode()                      # the address is known now

    def save(self):
        s = self.r.set
        old = dict(s.d)
        keeps = self._keeps()
        self._keep()
        s.use_server(self.servers, self.servers[self.cur]["name"])
        s.d.update(station_id=self.sid.text().strip(), asked=True,
                   mode="local" if self.r_local.isChecked() else "cloud",
                   ask_here=not self.auto.isChecked(),
                   enabled=self.on.isChecked())
        if not keeps:
            s.open_for(self.num.value(), self.unit.currentData())
        pw, bad = self.pw.text(), []
        if pw or self.pw2.text():
            e = ("The two passwords are not the same."
                 if pw != self.pw2.text() else ra.password_problem(pw))
            if e:
                bad.append(e)
            else:
                s.set_password(pw)
        if s.d["enabled"]:
            bad += s.problems()
        if bad:
            s.d.clear()
            s.d.update(old)
            self.msg.setText("Not saved.  " + "  ".join(bad))
            return
        try:
            s.save()
        except OSError as e:
            self.msg.setText(f"Not saved: {e}")
            return
        if s.d["key"]:
            self.pw.setPlaceholderText(
                "set - type here only to change it")
        self.pw.clear()
        self.pw2.clear()
        self.r.log("settings saved - remote access "
                   + (f"ON {s.until_text()}" if s.d["enabled"] else "OFF")
                   + (", server on this PC" if s.d["mode"] == "local"
                      else f", server '{s.d['server']}'")
                   + ("" if s.d["ask_here"] else
                      ", control without Allow"))
        self.r._warned = False
        self.new.setChecked(False)
        self.new.setVisible(s.is_open() and bool(s.d["until"]))
        self._time()
        if s.d["enabled"]:
            self.r.link.start()
        else:
            self.r.link.end()


def install(app, base="models"):
    """Called once by the main window.  Never stops the program."""
    try:
        app.remote = Remote(app, base)
        app.add_master_feature("Remote access", app.remote.open_settings)
        return app.remote
    except Exception as e:                               # noqa: BLE001
        print("Remote access is not available:", e)
        return None
