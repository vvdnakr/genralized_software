"""
apply_plc_patch.py  -  adds the separate PLC (snap7) communication.

    python apply_plc_patch.py            (next to ui_pyqt6_improved.py)
    python apply_plc_patch.py --check    (only says what would change)

Changes only ui_pyqt6_improved.py.  If a place does not fit, nothing is
written.  Backup: ui_pyqt6_improved.py.bak_plc; safe to run again.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "ui_pyqt6_improved.py")
NEED = ("plc_station.py", "plc_station_ui.py", "plc_sim.py", "plc_s7.py")

EDITS = [
    ("import", 'import plc_s7                   # Siemens S7 PLC link (python-snap7)\n',
     'import plc_s7                   # Siemens S7 PLC link (python-snap7)\n'
     'import plc_station              # PLC communication (own settings)\n'
     'import plc_station_ui\n'),
    ("engine", '        self.engine = CommRouter(self, self.comm_settings, self.comm_log)\n',
     '        self.engine = CommRouter(self, self.comm_settings, self.comm_log)\n'
     '        # PLC (snap7): separate from the socket communication above\n'
     '        self.plc = plc_station.PlcEngine(\n'
     '            self, MODELS_BASE, plc_station.PlcLog(COMM_LOG_DIR))\n'),
    ("start", '        QTimer.singleShot(1000, self.engine.start)  # start the comm engine after the UI is up\n',
     '        QTimer.singleShot(1000, self.engine.start)  # start the comm engine after the UI is up\n'
     '        QTimer.singleShot(1200, self.plc.autostart)   # PLC: if it was ON\n'),
    ("stop", '        self.engine.stop()\n        try:\n'
     '            self.kiosk.release(wait=True)\n',
     '        self.engine.stop()\n        self.plc.stop()\n        try:\n'
     '            self.kiosk.release(wait=True)\n'),
    ("screen", '    def _running_head(self):\n        scr = self.current_screen\n',
     '    def plc_screen(self):\n'
     '        """For the PLC: ("model", screen) | ("home", None) | ("other",\n'
     '        None) = a setup page that must not be closed by the PLC."""\n'
     '        scr = self.current_screen\n'
     '        if isinstance(scr, HeadScreen):\n'
     '            return "model", scr\n'
     '        return ("home" if isinstance(scr, HomeScreen) else "other"), None\n'
     '\n'
     '    def _running_head(self):\n        scr = self.current_screen\n'),
    ("opened", '        self._swap(HeadScreen, head_name)\n'
     '        if not announce:\n',
     '        self._swap(HeadScreen, head_name)\n'
     '        self.plc.model_opened(head_name)\n'
     '        if not announce:\n'),
    ("protocols", 'class CommConfig:\n    """models/heads/<model>/communication.yaml',
     'def comm_protocols(app):\n'
     '    """The PLC has its own window now; the old choice is shown only\n'
     '    while it is still in use."""\n'
     '    return [p for p in COMM_PROTOCOLS\n'
     '            if p[0] != "siemens_s7" or app.engine.protocol == p[0]]\n'
     '\n'
     '\n'
     'class CommConfig:\n    """models/heads/<model>/communication.yaml'),
    ("monitor", '        self.proto.setup(COMM_PROTOCOLS, app.engine.protocol)\n'
     '        self.proto.c.setMinimumWidth(260)\n',
     '        self.proto.setup(comm_protocols(app), app.engine.protocol)\n'
     '        self.proto.c.setMinimumWidth(260)\n'),
    ("old button", '        top.addWidget(styled_btn(self, "PLC Setup (Siemens)",\n'
     '                                 self.open_plc_setup, color="#2f9e44"))\n',
     '        if app.engine.protocol == "siemens_s7":      # old PLC mode\n'
     '            top.addWidget(styled_btn(self, "PLC Setup (Siemens)",\n'
     '                                     self.open_plc_setup,\n'
     '                                     color="#2f9e44"))\n'),
    ("button", '                        styled_btn(self, "Machine", self.open_comm,\n'
     '                                   color="#44444e")]))\n',
     '                        styled_btn(self, "Machine", self.open_comm,\n'
     '                                   color="#44444e"),\n'
     '                        styled_btn(self, "PLC", self.open_plc,\n'
     '                                   color="#44444e")]))\n'),
    ("chip", '                          ("mes", "MES"), ("machine", "Machine")):\n'
     '            if key == "mes" and not self.mes_active:\n'
     '                continue\n',
     '                          ("mes", "MES"), ("machine", "Machine"),\n'
     '                          ("plc", "PLC")):\n'
     '            if key == "mes" and not self.mes_active:\n'
     '                continue\n'),
    ("chip 2", '        if "mes" in c:\n            c["mes"].set(self._mes_online)\n',
     '        plc = self.app.plc\n'
     '        c["plc"].setVisible(bool(plc.enabled))   # only when it is used\n'
     '        c["plc"].set(plc.online() if plc.enabled else None,\n'
     '                     plc.status_text())\n'
     '        if "mes" in c:\n            c["mes"].set(self._mes_online)\n'),
    ("qr ready", '    def _qr_client_ready(self):\n'
     '        eng = self.app.engine\n'
     '        return bool(eng.enabled and eng.client_count() > 0)\n',
     '    def _qr_client_ready(self):\n'
     '        eng = self.app.engine\n'
     '        return bool(eng.enabled and eng.client_count() > 0) or \\\n'
     '            self.app.plc.online()\n'
     '\n'
     '    def open_plc(self):\n'
     '        plc_station_ui.PlcWindow(self, sys.modules[__name__], self.app,\n'
     '                                 self.head).show()\n'),
    ("qr ok", '            ok_sig = self._qr_sig("OK")\n',
     '            self.app.plc.qr_result(self.head, True)\n'
     '            ok_sig = self._qr_sig("OK")\n'),
    ("qr ng", '        ng_sig = self._qr_sig("NG")\n',
     '        self.app.plc.qr_result(self.head, False)\n'
     '        ng_sig = self._qr_sig("NG")\n'),
    ("barcode", '        if not self.scan_value:\n'
     '            return\n'
     '        if st is None:\n'
     '            signal = str(self.scanner_cfg.get("prefix", "")) + self.scan_value\n',
     '        if not self.scan_value:\n'
     '            return\n'
     '        if st is None:\n'
     '            self.app.plc.barcode(self.head, self.scan_value)\n'
     '            signal = str(self.scanner_cfg.get("prefix", "")) + self.scan_value\n'),
    ("results", '    def _send_results(self, scope, results, final=False):\n',
     '    def _plc_results(self, results, mes_failed=False):\n'
     '        try:\n'
     '            self.app.plc.results(self.head, results, mes_failed)\n'
     '        except Exception:                             # noqa: BLE001\n'
     '            self.log("PLC results ERROR:\\n" + traceback.format_exc())\n'
     '\n'
     '    def _send_results(self, scope, results, final=False, plc=True):\n'
     '        if plc:\n'
     '            self._plc_results(results)\n'),
    ("mes", '        scope, results = held\n        if outcome == "failed":\n',
     '        scope, results = held\n'
     '        self._plc_results(results, mes_failed=outcome == "failed")\n'
     '        if outcome == "failed":\n'),
    ("mes 2", '            self.log("[MES] not connected — the result is sent as usual")\n'
     '        self._send_results(scope, results, final=True)\n',
     '            self.log("[MES] not connected — the result is sent as usual")\n'
     '        self._send_results(scope, results, final=True, plc=False)\n'),
]
TWICE = [("monitor 2", 'self.proto.setup(COMM_PROTOCOLS, app.engine.protocol)',
          'self.proto.setup(comm_protocols(app), app.engine.protocol)')]


def main(argv):
    for n in NEED + (os.path.basename(FILE),):
        if not os.path.isfile(os.path.join(HERE, n)):
            print(f"MISSING {n} next to the program - nothing changed")
            return 1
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
    for name, old, new in TWICE:
        src = src.replace(old, new)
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
    if not os.path.exists(FILE + ".bak_plc"):
        shutil.copy2(FILE, FILE + ".bak_plc")
    with open(FILE + ".tmp", "w", encoding="utf-8", newline="") as f:
        f.write(src.replace("\n", "\r\n") if crlf else src)
    os.replace(FILE + ".tmp", FILE)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
