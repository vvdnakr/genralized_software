"""
apply_station_extras_patch.py

  - copy cameras / MES / machine communication from another model
  - the same signal may be used in several models (Select signal: unique)
  - validation parts: own results for 2 days, not in the OK / NG counter
  - Compare with Master: right picture, labels above the pictures

    python apply_station_extras_patch.py            (next to the program)
    python apply_station_extras_patch.py --check    (only says what changes)

Changes only ui_pyqt6_improved.py.  If a place does not fit, nothing is
written.  Backup: ui_pyqt6_improved.py.bak_station; safe to run again.
"""
import hashlib
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "ui_pyqt6_improved.py")
NEED = ("station_extras.py", "station_extras_ui.py")
MARK = "        # (station_extras)\n"

# whole methods that are replaced: (name, sha1 of the old text, new text)
METHODS = [
    ("build_trigger_map", "e2e4b8dca182",
     '    def build_trigger_map(self):\n'
     '        """{text: scope} of every model.  The same text in several models\n'
     '        is fine: the model that is open decides.  Only the Select signal\n'
     '        must be different for every model."""\n'
     + MARK +
     '        def report(text):\n'
     '            self.comm_log.add("ERR", text)\n'
     '        return station_extras.trigger_map(\n'
     '            [(h, CommConfig(self.heads, h).data,\n'
     '              self.heads.camera_qr_enabled(h))\n'
     '             for h in self.heads.list_heads()], report)\n'
     '\n'),
    ("_check_duplicate_triggers", "7dba6c13fae7",
     '    def _check_duplicate_triggers(self):\n'
     '        """Signals used twice in THIS model, and a Select signal that\n'
     '        another model uses already."""\n'
     + MARK +
     '        return station_extras.signal_problems(\n'
     '            self.cfg.data, self.app.heads.camera_qr_enabled(self.head),\n'
     '            other_signals(self.app, self.head),\n'
     '            self.app.engine.protocol == "siemens_s7")\n'
     '\n'),
    ("_tick_compare", "6d8dac968604",
     '    def _compare_ui(self, on):\n'
     '        """Compare view on / off (instead of the normal picture)."""\n'
     + MARK +
     '        cam = self.app.camera\n'
     '        if on and not self._compare_on and hasattr(cam, "active_key"):\n'
     '            self._compare_cam = cam.active_key()\n'
     '        elif not on and self._compare_on:\n'
     '            old, self._compare_cam = self._compare_cam, None\n'
     '            if old and old[0] and cam.active_key() != old:\n'
     '                cam.use(*old)            # the live camera as before\n'
     '        self._compare_on = on\n'
     '        self.compare_ctl.setVisible(on)\n'
     '        self.compare_view.setVisible(on)\n'
     '        self.canvas.setVisible(not on)\n'
     '        self.zoom_bar.setVisible(not on)\n'
     '\n'
     '    def _tick_compare(self):\n'
     '        idx = self.compare_sel.currentIndex()\n'
     '        if idx < 0 or idx >= len(self.compare_targets):\n'
     '            return\n'
     '        _label, p, c = self.compare_targets[idx]\n'
     '        cv = self.compare_view\n'
     '        # the scene may have its own camera / settings set\n'
     '        cam = self.app.camera\n'
     '        store = self.app.heads.camera_store(self.head)\n'
     '        if store.has_cameras() and hasattr(cam, "active_key"):\n'
     '            sc = store.scene(p)\n'
     '            key = (sc["cam_id"], sc["profile"])\n'
     '            if cam.active_key() != key and not cam.use(*key):\n'
     '                cv.message(f"{store.cam_name(key[0])} of scene \'{p}\' "\n'
     '                           "is not connected")\n'
     '                return\n'
     '        frame = cam.get_frame()\n'
     '        if frame is None:\n'
     '            if cam.error:\n'
     '                cv.message(cam.error)\n'
     '            return\n'
     '        loaded = dict(self._children_cache.get(p, []))\n'
     '        d = loaded.get(c) if c else next(\n'
     '            (x for x in loaded.values() if x.get("frame") is not None),\n'
     '            None)\n'
     '        if d is None or d.get("frame") is None:\n'
     '            return\n'
     '        # same size and same place as in a test\n'
     '        frame = scale_frame(frame, get_scene_scale(self.parent_store, p))\n'
     '        a, b, warn = station_extras.compare_pair(\n'
     '            d["frame"], frame, d["reg"] if c else None,\n'
     '            () if c else [x["reg"] for x in loaded.values()])\n'
     '        cv.show_pair(a, b, self.compare_mode == "overlay", warn)\n'
     '\n'),
]

EDITS = [
    ("import", 'import plc_s7                   # Siemens S7 PLC link (python-snap7)\n',
     'import plc_s7                   # Siemens S7 PLC link (python-snap7)\n'
     'import copy\n'
     'import station_extras           # copy settings, signals, validation\n'
     'import station_extras_ui\n'),
    ("purge", '            roots.append(os.path.join(heads, h, "mes_logs"))\n'
     '    removed = 0\n',
     '            roots.append(os.path.join(heads, h, "mes_logs"))\n'
     '            roots.append(os.path.join(heads, h, "validation_logs"))\n'
     '    removed = 0\n'
     '    if os.path.isdir(heads):                 # tests of validation parts\n'
     '        for h in os.listdir(heads):\n'
     '            try:\n'
     '                removed += station_extras.val_purge(\n'
     '                    os.path.join(heads, h), days)\n'
     '            except OSError:\n'
     '                pass\n'),
    ("helpers", '# ============================================================================\n'
     '# COMM LOG + ENGINE  (CLIENT wording)\n',
     'def other_signals(app, head):\n'
     '    """{model: (signals, camera QR used)} of every other model."""\n'
     '    return {h: (CommConfig(app.heads, h).data,\n'
     '                app.heads.camera_qr_enabled(h))\n'
     '            for h in app.heads.list_heads() if h != head}\n'
     '\n'
     '\n'
     'def copy_settings(parent, app, head, preset):\n'
     '    """Window: copy settings of another model -> set of what was copied\n'
     '    ("cameras", "mes", "comm")."""\n'
     '    if not [h for h in app.heads.list_heads() if h != head]:\n'
     '        Message.info(parent, "NO OTHER MODEL",\n'
     '                     "There is no other model to copy from.")\n'
     '        return set()\n'
     '    dlg = station_extras_ui.CopySettingsDialog(\n'
     '        parent, sys.modules[__name__], app, head, preset)\n'
     '    dlg.exec()\n'
     '    if "cameras" in dlg.done_parts:\n'
     '        app.camera.release()         # opened again with the new cameras\n'
     '    return dlg.done_parts\n'
     '\n'
     '\n'
     '# ============================================================================\n'
     '# COMM LOG + ENGINE  (CLIENT wording)\n'),
    ("s7 reset", '                head = head if head in scope[1] else None\n',
     '                head = head if scope[1].get(head, ("",))[0] == "run" \\\n'
     '                    else None\n'),
    ("dispatch", '            cur = self._running_head()\n'
     '            if cur not in scope[1]:\n'
     '                self.comm_log.add(\n'
     '                    "EVT", "run trigger IGNORED',
     '            cur = self._running_head()\n'
     '            mine = station_extras.pick_scope(scope[1], cur)\n'
     '            if mine is None:\n'
     '                self.comm_log.add(\n'
     '                    "EVT", "signal IGNORED'),
    ("dispatch 2", '            scope = ("run", cur, scope[1][cur])\n',
     '            scope = mine\n'),
    ("new model", '        self.app.heads.create(name)\n'
     '        # first step of a new model: which cameras it uses (previews, order,\n'
     '        # tuning); then the MES and barcode questions\n'
     '        app = self.app\n'
     '        app.show_cameras(name, on_done=lambda: app.finish_new_model(name),\n'
     '                         start="picker")\n',
     '        self.app.heads.create(name)\n'
     '        # first step of a new model: which cameras it uses (previews, order,\n'
     '        # tuning); then the MES and barcode questions\n'
     '        app = self.app\n'
     '        got = set()\n'
     '        if len(app.heads.list_heads()) > 1 and Message.confirm(\n'
     '                self, "Copy settings from another model?",\n'
     '                "The new model can start with the cameras and the MES "\n'
     '                "settings of a model you have already."):\n'
     '            got = copy_settings(self, app, name, ("cameras", "mes"))\n'
     '        app.show_cameras(\n'
     '            name, on_done=lambda: app.finish_new_model(\n'
     '                name, mes_copied="mes" in got),\n'
     '            start="auto" if "cameras" in got else "picker")\n'),
    ("new model 2", '    def finish_new_model(self, name):\n'
     '        """The rest of \'Add Model\' after the cameras are chosen."""\n'
     '        if Message.confirm(\n',
     '    def finish_new_model(self, name, mes_copied=False):\n'
     '        """The rest of \'Add Model\' after the cameras are chosen."""\n'
     '        if not mes_copied and Message.confirm(\n'),
    ("mes button", '        brow.addStretch()\n'
     '        brow.addWidget(styled_btn(self, "Test connection", self.test_login,\n',
     '        brow.addStretch()\n'
     '        brow.addWidget(styled_btn(self, "Copy from another model",\n'
     '                                  self._copy_other, color="#44444e"))\n'
     '        brow.addWidget(styled_btn(self, "Test connection", self.test_login,\n'),
    ("mes copy", '    def _val_refresh(self):\n        self.val_list.clear()\n',
     '    def _copy_other(self):\n'
     '        if "mes" not in copy_settings(self, self.app, self.head, ("mes",)):\n'
     '            return\n'
     '        cb, self.on_close = self.on_close, None      # show the new values\n'
     '        master = self.parent()\n'
     '        self.close()\n'
     '        MesDialog(master, self.app, self.head, on_close=cb).show()\n'
     '\n'
     '    def _val_refresh(self):\n        self.val_list.clear()\n'),
    ("model button", '                tools.append(styled_btn(self, "Cameras",\n'
     '                                        lambda: app.show_cameras(self.head),\n'
     '                                        color="#44444e"))\n',
     '                tools.append(styled_btn(self, "Cameras",\n'
     '                                        lambda: app.show_cameras(self.head),\n'
     '                                        color="#44444e"))\n'
     '                tools.append(styled_btn(self, "Copy Settings",\n'
     '                                        self.copy_from_model,\n'
     '                                        color="#44444e"))\n'),
    ("comm button", '        top.addWidget(styled_btn(self, "Connection Monitor",\n'
     '                                 lambda: CommMonitor(self, app).show(),\n'
     '                                 color="#845ef7"))\n'
     '        _mes_on',
     '        top.addWidget(styled_btn(self, "Copy from Model",\n'
     '                                 self.copy_from_model, color="#44444e"))\n'
     '        top.addWidget(styled_btn(self, "Connection Monitor",\n'
     '                                 lambda: CommMonitor(self, app).show(),\n'
     '                                 color="#845ef7"))\n'
     '        _mes_on'),
    ("comm copy", '    def open_plc_setup(self):\n',
     '    def copy_from_model(self):\n'
     '        if copy_settings(self, self.app, self.head, ("comm",)):\n'
     '            self.app.after(0, lambda: self.app.show_comm(self.head))\n'
     '\n'
     '    def open_plc_setup(self):\n'),
    ("save old", '        if sel[0] == "head":\n'
     '            d["head"].update({k: v.get(k, "")\n',
     '        old_dups = set(self._check_duplicate_triggers())\n'
     '        old_data = copy.deepcopy(d)\n'
     '        if sel[0] == "head":\n'
     '            d["head"].update({k: v.get(k, "")\n'),
    ("save dup", '        dups = self._check_duplicate_triggers()\n'
     '        if dups:\n'
     '            Message.warn(self, "Duplicate signal",\n'
     '                                "Warning — same signal string used more "\n'
     '                                "than once:\\n\\n" + "\\n".join(dups))\n',
     '        dups = [x for x in self._check_duplicate_triggers()\n'
     '                if x not in old_dups]\n'
     '        if dups:                     # not saved; the typed text stays\n'
     '            self.cfg.data = old_data\n'
     '            Message.error(self, "SIGNAL ALREADY USED",\n'
     '                          "Not saved: " + "\\n".join(dups))\n'
     '            return\n'),
    ("plc save", '            d["qr"]["OK"], d["qr"]["NG"] = res("qr_res")\n'
     '        self.cfg.save()\n',
     '            d["qr"]["OK"], d["qr"]["NG"] = res("qr_res")\n'
     '        bad = [b for b in station_extras.signal_problems(\n'
     '            d, self.app.heads.camera_qr_enabled(self.head),\n'
     '            other_signals(self.app, self.head), True)\n'
     '            if "Select signal" in b]\n'
     '        if bad:\n'
     '            Message.error(self, "MODEL NUMBER ALREADY USED",\n'
     '                          "Not saved: " + bad[0])\n'
     '            return\n'
     '        self.cfg.save()\n'),
    # ---- compare view
    ("zoom bar", '        clay.addWidget(zoom_controls(cam, self.canvas))\n'
     '\n        self.result_ctl = QWidget()\n',
     '        self.zoom_bar = zoom_controls(cam, self.canvas)\n'
     '        clay.addWidget(self.zoom_bar)\n'
     '        self.compare_view = station_extras_ui.make_compare_view(\n'
     '            sys.modules[__name__])\n'
     '        self.compare_view.setVisible(False)\n'
     '        self._compare_on, self._compare_cam = False, None\n'
     '        clay.addWidget(self.compare_view, stretch=1)\n'
     '\n        self.result_ctl = QWidget()\n'),
    ("targets", '        self._children_cache = {}\n'
     '        self.compare_targets = [("WHOLE VIEW (all ROIs)", None, None)]\n',
     '        self._children_cache = {}\n'
     '        self.compare_targets = []        # filled scene by scene\n'),
    ("targets 2", '                self._roi_cache[p] = regs\n'
     '                self._children_cache[p] = loaded\n',
     '                self._roi_cache[p] = regs\n'
     '                self._children_cache[p] = loaded\n'
     '                if loaded:               # the whole picture of the scene\n'
     '                    self.compare_targets.insert(\n'
     '                        len(self.compare_targets) - len(loaded),\n'
     '                        (f"{p}  /  WHOLE VIEW", p, None))\n'),
    ("enter", '        self.compare_ctl.setVisible(True)\n'
     '        self.canvas.fit()\n',
     '        self._compare_ui(True)\n'
     '        self.compare_view.fit()\n'),
    ("leave 1", '        self.result_ctl.setVisible(False)\n'
     '        self.compare_ctl.setVisible(False)\n'
     '        self.canvas.fit()\n',
     '        self.result_ctl.setVisible(False)\n'
     '        self._compare_ui(False)\n'
     '        self.canvas.fit()\n'),
    ("leave 2", '        self.btn_pinmap.setText("Map")\n'
     '        self.view = self.VIEW_RESULT\n'
     '        self.compare_ctl.setVisible(False)\n'
     '        self.result_ctl.setVisible(True)\n'
     '        self.canvas.fit()\n'
     '        self.canvas.show(img)\n',
     '        self.btn_pinmap.setText("Map")\n'
     '        self.view = self.VIEW_RESULT\n'
     '        self._compare_ui(False)\n'
     '        self.result_ctl.setVisible(True)\n'
     '        self.canvas.fit()\n'
     '        self.canvas.show(img)\n'),
    ("leave 3", '        self.btn_pinmap.setText("Map")\n'
     '        self.view = self.VIEW_RESULT\n'
     '        self.compare_ctl.setVisible(False)\n'
     '        self.result_ctl.setVisible(True)\n'
     '        self.canvas.fit()\n'
     '        self.canvas.show(views["result"])\n',
     '        self.btn_pinmap.setText("Map")\n'
     '        self.view = self.VIEW_RESULT\n'
     '        self._compare_ui(False)\n'
     '        self.result_ctl.setVisible(True)\n'
     '        self.canvas.fit()\n'
     '        self.canvas.show(views["result"])\n'),
    # ---- validation parts
    ("val card", '        lay = self._dcard("SCENES AND AREAS  (every run)")\n',
     '        self._validation_card()\n'
     '        lay = self._dcard("SCENES AND AREAS  (every run)")\n'),
    ("val methods", '    # -- cycle status (this / previous) --------------------------------------\n',
     '    # -- validation parts (own results, not in the counters) -----------------\n'
     '    def copy_from_model(self):\n'
     '        if copy_settings(self, self.app, self.head,\n'
     '                         ("cameras", "mes", "comm")):\n'
     '            self.app.after(0, lambda: self.app.show_head(\n'
     '                self.head, announce=False))\n'
     '\n'
     '    def keep_days(self):\n'
     '        return self.app.app_config.data.get("retention", {}).get("days", 2)\n'
     '\n'
     '    def _validation_card(self):\n'
     '        """Show Details: OK / NG of every validation part."""\n'
     '        rows = station_extras.val_summary(\n'
     '            station_extras.val_records(\n'
     '                self.app.heads._head_dir(self.head), self.keep_days()),\n'
     '            self.mes_cfg.get("validation_serials") or [])\n'
     '        if not rows:\n'
     '            return\n'
     '        lay = self._dcard("VALIDATION PARTS  (not in the counter)")\n'
     '        for serial, ok, ng in rows:\n'
     '            self._counter_row(lay, serial, ok, ng)\n'
     '        lay.addWidget(styled_btn(self.counter_detail, "All test results",\n'
     '                                 self.open_validation, color="#2563c9"))\n'
     '\n'
     '    def open_validation(self):\n'
     '        station_extras_ui.ValidationDialog(\n'
     '            self, sys.modules[__name__]).exec()\n'
     '\n'
     '    def _validation_store(self):\n'
     '        """The finished test of a validation part: result, report and\n'
     '        pictures on this PC (deleted with the other run data)."""\n'
     '        rec = dict(self.prev_cycle or {})\n'
     '        serial = rec.get("serial") or "no serial"\n'
     '        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]\n'
     '        self._mes_flatten()\n'
     '        images = [((label, f"{stamp}_{i:02d}_"\n'
     '                    f"{station_extras.safe_name(label)}.jpg"), img)\n'
     '                  for i, (label, img) in enumerate(self.cycle_images)]\n'
     '        rec.update(serial=serial, ts=time.time(),\n'
     '                   pictures=[list(k) for k, _ in images])\n'
     '        head_dir = self.app.heads._head_dir(self.head)\n'
     '        lines = ["VALIDATION PART (not sent to MES)",\n'
     '                 f"model  : {self.head}", f"serial : {serial}",\n'
     '                 f"time   : {rec.get(\'date\')} {rec.get(\'end\')}",\n'
     '                 f"result : {\'OK\' if rec.get(\'ok\') else \'NG\'}"\n'
     '                 ] + list(self.cycle_report_lines)\n'
     '        up = self.app.app_config.data.get("mes_upload", {})\n'
     '        try:\n'
     '            station_extras.val_add(head_dir, rec, self.keep_days())\n'
     '        except OSError as e:\n'
     '            self.log(f"[validation] result NOT stored: {e}")\n'
     '            return\n'
     '\n'
     '        def work():\n'
     '            try:\n'
     '                station_extras.val_save_files(\n'
     '                    head_dir, serial, stamp, images, lines,\n'
     '                    int(up.get("max_width", 1024)),\n'
     '                    int(up.get("jpeg_quality", 75)))\n'
     '            except Exception as e:                   # noqa: BLE001\n'
     '                self.after(0, lambda e=e: self.log(\n'
     '                    f"[validation] pictures NOT stored: {e}"))\n'
     '        threading.Thread(target=work, daemon=True).start()\n'
     '\n'
     '    # -- cycle status (this / previous) --------------------------------------\n'),
    ("val archive", '        self.app.heads.add_cycle_record(self.head, rec)\n',
     '        if not validation:           # validation parts: own list\n'
     '            self.app.heads.add_cycle_record(self.head, rec)\n'),
    ("val end", '                                         "sent to MES")\n'
     '            self._mes_finished("skipped")\n',
     '                                         "sent to MES")\n'
     '            self._validation_store()\n'
     '            self._mes_finished("skipped")\n'),
    ("val collect", '        if not self.mes_active or self.validation_mode:\n'
     '            return\n'
     '        stamp = datetime',
     '        if not self.mes_active:\n'
     '            return\n'
     '        stamp = datetime'),
    ("val images", '        if self.mes_cfg.get("upload_images", True):\n'
     '            for scene, sv in',
     '        if self.mes_cfg.get("upload_images", True) or \\\n'
     '                self.validation_mode:\n'
     '            for scene, sv in'),
    ("val count 1", '            self.app.heads.add_result_counts(self.head, scope, results)\n'
     '            self._track_areas(results)\n',
     '            if not self.validation_mode:\n'
     '                self.app.heads.add_result_counts(self.head, scope,\n'
     '                                                 results)\n'
     '            self._track_areas(results)\n'),
    ("val count 2", '                self.app.heads.add_extra_count(\n'
     '                    self.head, "recheck", "saved" if saved else "still_ng")\n',
     '                if not self.validation_mode:\n'
     '                    self.app.heads.add_extra_count(\n'
     '                        self.head, "recheck",\n'
     '                        "saved" if saved else "still_ng")\n'),
    ("val count 3", '                self.app.heads.add_cycle_count(self.head, cycle_ok)\n',
     '                if not self.validation_mode:\n'
     '                    self.app.heads.add_cycle_count(self.head, cycle_ok)\n'),
    ("dash list", '        for r in hist[-20:][::-1]:\n',
     '        for r in real[-20:][::-1]:\n'),
    ("dash none", '        if not hist:\n'
     '            lay.addWidget(self._line("no finished part yet", muted=True))\n',
     '        if not real:\n'
     '            lay.addWidget(self._line("no finished part yet", muted=True))\n'),
    ("dash sub", '        card, lay = self._card("Latest parts", "newest first (last 20)")\n',
     '        card, lay = self._card("Latest parts", "newest first (last 20); "\n'
     '                               "validation parts: Show Details > All test "\n'
     '                               "results")\n'),
]


def _method(src, name):
    m = re.findall(rf"(?ms)^    def {name}\(self.*?(?=^    def |^    # -|^class |^@|\Z)",
                   src)
    return m[0] if len(m) == 1 else None


def main(argv):
    base = os.path.dirname(FILE)
    for n in NEED + (os.path.basename(FILE),):
        if not os.path.isfile(os.path.join(base, n)):
            print(f"MISSING {n} next to the program - nothing changed")
            return 1
    with open(FILE, encoding="utf-8", newline="") as f:
        src = f.read()
    crlf = "\r\n" in src
    src = src.replace("\r\n", "\n")
    todo, bad = 0, []
    for name, sha, new in METHODS:
        if new in src:
            continue
        old = _method(src, name)
        if old is None:
            bad.append(f"{name}: not found")
        elif hashlib.sha1(old.encode()).hexdigest()[:12] != sha:
            bad.append(f"{name}: it was changed on this PC")
            if "--sha" in argv:
                print(name, hashlib.sha1(old.encode()).hexdigest()[:12])
        else:
            src = src.replace(old, new, 1)
            todo += 1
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
    if not os.path.exists(FILE + ".bak_station"):
        shutil.copy2(FILE, FILE + ".bak_station")
    with open(FILE + ".tmp", "w", encoding="utf-8", newline="") as f:
        f.write(src.replace("\n", "\r\n") if crlf else src)
    os.replace(FILE + ".tmp", FILE)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
