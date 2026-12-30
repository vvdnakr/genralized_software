"""
kaggle_box.py  -  the Kaggle account box of the Train step (same account and
token as Part Train).
"""
import json
import os
import sys

from PyQt6.QtCore import QProcess, QProcessEnvironment, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QGridLayout,
                             QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                             QVBoxLayout)

C_OK, C_NG, C_WARN = "#10b981", "#f43f5e", "#f59e0b"


class KaggleBox(QGroupBox):
    def __init__(self, project, btn, hint, say, style):
        super().__init__("Kaggle (free online NVIDIA card)")
        self.p, self._btn, self._hint, self._say = project, btn, hint, say
        self._style = style
        self._proc = None
        self.kc, self.why = None, ""
        try:
            from .kaggle_job import kc
            self.kc = kc()
        except RuntimeError as e:
            self.why = str(e)
        g = QGridLayout(self)
        self.lbl = hint(self.why, C_WARN)
        g.addWidget(self.lbl, 3, 0, 1, 3)
        if self.kc is None:
            return
        kc, d = self.kc, project.d["kaggle"]
        self.ed_user = QLineEdit(d.get("user") or
                                 kc.settings().get("username") or "")
        self.ed_user.setPlaceholderText("Kaggle user name")
        self.ed_tok = QLineEdit()
        self.ed_tok.setEchoMode(QLineEdit.EchoMode.Password)
        self.ed_tok.setPlaceholderText("paste a new token here")
        for i, (t, w) in enumerate((("User", self.ed_user),
                                    ("Token", self.ed_tok))):
            g.addWidget(QLabel(t), i, 0)
            g.addWidget(w, i, 1)
        g.addWidget(btn("Save token", self._save, "#44444e"), 1, 2)
        self.cmb = QComboBox()
        self.cmb.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb.setMinimumContentsLength(12)
        for x in (self.ed_user, self.ed_tok):
            x.setMinimumWidth(110)
        for m in kc.MACHINES:
            if m[0] != "p100":             # replaced / not usable any more
                self.cmb.addItem(m[1], m[0])
        self.cmb.setCurrentIndex(max(0, self.cmb.findData(d["machine"])))
        g.addWidget(QLabel("Machine"), 2, 0)
        g.addWidget(self.cmb, 2, 1, 1, 2)
        r = QHBoxLayout()
        r.addWidget(btn("Check connection", self.check, "#44444e"))
        r.addWidget(btn("No account? Guide", self._guide, "#44444e"))
        r.addStretch()
        g.addLayout(r, 4, 0, 1, 3)
        self.chk_relay = QCheckBox("Stop buttons also work on Kaggle")
        self.chk_relay.setChecked(bool(d["relay"]))
        self.chk_relay.setToolTip(
            "Only the word 'save' or 'kill' is sent through the free service ntfy.sh "
            "on a random channel - never pictures. Off: a run can only be "
            "cancelled on the Kaggle page.")
        g.addWidget(self.chk_relay, 5, 0, 1, 3)
        self.chk_extra = QCheckBox("EfficientAD: add everyday pictures")
        self.chk_extra.setChecked(bool(project.d["extra"]))
        self.chk_extra.setToolTip(
            "Uses the public Kaggle data set ImageNet mini, as in the published "
            "method; can make EfficientAD better. "
            "ImageNet has its own terms of use (research) - check first "
            "whether they fit your commercial use.")
        g.addWidget(self.chk_extra, 6, 0, 1, 3)
        g.addWidget(hint("The pictures of this area are uploaded to Kaggle as "
                         "a PRIVATE data set in your account."), 7, 0, 1, 3)
        self._token_state()

    def usable(self):
        """'' or the reason why no training can start"""
        if self.kc is None:
            return self.why
        ok, why = self.kc.installed()
        if not ok:
            return why
        if not self.kc.has_token():
            return "Save your Kaggle token first."
        if not self.ed_user.text().strip():
            return "Type your Kaggle user name."
        return ""

    def values(self):
        if self.kc is None:
            return self.p.d["kaggle"], self.p.d["extra"]
        return ({"user": self.ed_user.text().strip(),
                 "machine": self.cmb.currentData(),
                 "relay": self.chk_relay.isChecked()},
                self.chk_extra.isChecked())

    def _show(self, t, color):
        self.lbl.setText(t)
        self.lbl.setStyleSheet(f"color: {color}; font-size: 9pt;")

    def _token_state(self):
        ok, why = self.kc.installed()
        if not ok:
            self._show(why, C_WARN)
        elif self.kc.has_token():
            self._show("A token is saved on this PC.", C_OK)
        else:
            self._show("No token yet - see the guide.", C_WARN)

    def _save(self):
        try:
            self.kc.save_token(self.ed_tok.text())
            if self.ed_user.text().strip():
                self.kc.save_settings(username=self.ed_user.text().strip())
        except (ValueError, OSError) as e:
            self._say(self, "warn", "Token not saved", str(e))
            return
        self.ed_tok.clear()
        self.check()

    def check(self):
        """in its own process: the Kaggle client may hang without internet"""
        if self._proc is not None:
            return
        self._show("Checking the connection...", "#9aa3d0")
        pr = self._proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env.insert("PYTHONPATH", here + os.pathsep + env.value("PYTHONPATH"))
        pr.setProcessEnvironment(env)

        def done(*_):
            self._proc = None
            res = {"ok": False, "text": "No answer from the Kaggle client"}
            for ln in bytes(pr.readAllStandardOutput()).decode(
                    "utf-8", "replace").splitlines():
                if ln.startswith("{"):
                    res = json.loads(ln)
            if res.get("user") and not self.ed_user.text().strip():
                self.ed_user.setText(res["user"])
            self._show(res["text"], C_OK if res["ok"] else C_NG)
            pr.deleteLater()
        pr.finished.connect(done)
        pr.start(sys.executable, [
            "-c", "import json; from part_train import kaggle_cloud as k; "
                  "print(json.dumps(k.check()))"])

    def _guide(self):
        d = QDialog(self)
        d.setWindowTitle("Kaggle account - 3 steps")
        d.setStyleSheet(self._style)
        v = QVBoxLayout(d)
        for t, url, b in (
                ("1. Make a free Kaggle account.", self.kc.URL_SIGNUP,
                 "Open the sign-up page"),
                ("2. Verify your phone number - without it there is no "
                 "NVIDIA card.", self.kc.URL_PHONE, "Open Settings"),
                ("3. Settings -> API -> Generate New Token. Copy it, paste "
                 "it into 'Token' and press Save token. Keep it secret like "
                 "a password.", self.kc.URL_API, "Open the API page")):
            v.addWidget(self._hint(t))
            v.addWidget(self._btn(b, lambda u=url: QDesktopServices.openUrl(
                QUrl(u))))
        v.addWidget(self._btn("Close", d.accept, "#44444e"))
        d.resize(520, 320)
        d.exec()
