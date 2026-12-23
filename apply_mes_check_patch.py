"""
apply_mes_check_patch.py  -  MES settings: "Check the previous station" on/off.

    python apply_mes_check_patch.py            (next to ui_pyqt6_improved.py)
    python apply_mes_check_patch.py --check    (only says what would change)

Changes only ui_pyqt6_improved.py.  If a place does not fit, nothing is
written.  Backup: ui_pyqt6_improved.py.bak_mes; running it again is safe.
"""
import os
import shutil
import sys

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "ui_pyqt6_improved.py")

EDITS = [
    ("default", '            "block_on_prev_fail": True,   # honoured in LOCKED (production) mode\n',
     '            "check_previous": True,       # ask MES about the station before\n'
     '            "block_on_prev_fail": True,   # honoured in LOCKED (production) mode\n'),
    ("checkbox", '        self.var_block = BVar(QCheckBox(\n',
     '        self.var_prev = BVar(QCheckBox(\n'
     '            "Check the previous station in MES after every barcode scan"))\n'
     '        self.var_prev.c.setToolTip(\n'
     '            "Off: every scanned part can be tested. MES is not asked if it "\n'
     '            "passed the station before,\\nor if it already passed this "\n'
     '            "station. The results are still sent to MES.")\n'
     '        self.var_prev.set(bool(cfg.get("check_previous", True)))\n'
     '        lay.addWidget(self.var_prev.c)\n'
     '\n'
     '        self.var_block = BVar(QCheckBox(\n'),
    ("link", '        lay.addWidget(self.var_block.c)\n',
     '        lay.addWidget(self.var_block.c)\n'
     '        self.var_block.c.setEnabled(self.var_prev.get())\n'
     '        self.var_prev.c.toggled.connect(self.var_block.c.setEnabled)\n'),
    ("collect", '        d["block_on_prev_fail"] = bool(self.var_block.get())\n',
     '        d["check_previous"] = bool(self.var_prev.get())\n'
     '        d["block_on_prev_fail"] = bool(self.var_block.get())\n'),
    ("save log", "                                     f\"(enabled={cfg['enabled']})\")\n",
     "                                     f\"(enabled={cfg['enabled']}, \"\n"
     "                                     f\"check_previous=\"\n"
     "                                     f\"{cfg['check_previous']})\")\n"),
    ("button", '            mcl.addWidget(styled_btn(mcard, "Check Again",\n'
     '                                     self.mes_recheck, color="#44444e"))\n',
     '            if self.mes_cfg.get("check_previous", True):\n'
     '                mcl.addWidget(styled_btn(mcard, "Check Again",\n'
     '                                         self.mes_recheck,\n'
     '                                         color="#44444e"))\n'),
    ("start log", '            self._set_mes_status("idle", "")\n'
     '        elif self.mes_cfg.get("enabled") and not self.finished:\n',
     '                if not self.mes_cfg.get("check_previous", True):\n'
     '                    self.log("[MES] previous station check is OFF")\n'
     '            self._set_mes_status("idle", "")\n'
     '        elif self.mes_cfg.get("enabled") and not self.finished:\n'),
    ("status", '            "pass":     ("Previous station passed", C_OK),\n',
     '            "pass":     ("Previous station passed", C_OK),\n'
     '            "skipped":  ("Previous station not checked", C_WARN),\n'),
    ("scan", '        if not self.mes or not self.mes_active:\n'
     '            return\n'
     '        self._set_mes_status("checking", f"serial \'{serial}\'...")\n',
     '        if not self.mes or not self.mes_active:\n'
     '            return\n'
     '        if not self.mes_cfg.get("check_previous", True):\n'
     '            # switched off in the MES settings: nothing is asked\n'
     '            self._mes_check_id += 1\n'
     '            # that question also renewed an old login: log in again\n'
     '            # before the result of this part is sent\n'
     '            self.mes.logged_in = False\n'
     '            self._set_mes_status("skipped", "switched off in the MES "\n'
     '                                            "settings")\n'
     '            self.log(f"[MES] previous station NOT checked for \'{serial}\' "\n'
     '                     "(switched off in the MES settings)")\n'
     '            self.app.comm_log.add("EVT", f"MES prev-stage SKIPPED "\n'
     '                                         f"\'{serial}\' (switched off)")\n'
     '            if self.scanner_cfg.get("send_to_client", True):\n'
     '                self._try_send_barcode()\n'
     '            self._update_scan_panel()\n'
     '            return\n'
     '        self._set_mes_status("checking", f"serial \'{serial}\'...")\n'),
    ("gate", '            return True, ""          # validation part: MES not involved\n',
     '            return True, ""          # validation part: MES not involved\n'
     '        if not self.mes_cfg.get("check_previous", True):\n'
     '            return True, ""          # switched off in the MES settings\n'),
]


def main(argv):
    with open(FILE, encoding="utf-8", newline="") as f:
        src = f.read()
    crlf = "\r\n" in src
    src = src.replace("\r\n", "\n")
    todo, bad = 0, []
    for name, old, new in EDITS:
        if new in src:
            continue
        n = src.count(old)
        if n != 1:
            bad.append(f"{name}: its place was found {n} times")
            continue
        src = src.replace(old, new, 1)
        todo += 1
    if not bad:
        try:
            compile(src, FILE, "exec")
        except SyntaxError as e:
            bad.append(f"the changed file would not run: {e}")
    if bad:
        print("DOES NOT FIT - nothing was changed:", *bad, sep="\n   ")
        return 2
    print(f"{todo} change(s)" if todo else "already done")
    if "--check" in argv or not todo:
        return 0
    if not os.path.exists(FILE + ".bak_mes"):
        shutil.copy2(FILE, FILE + ".bak_mes")
    with open(FILE + ".tmp", "w", encoding="utf-8", newline="") as f:
        f.write(src.replace("\n", "\r\n") if crlf else src)
    os.replace(FILE + ".tmp", FILE)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
