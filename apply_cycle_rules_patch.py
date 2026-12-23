"""
apply_cycle_rules_patch.py  -  adds BARCODE -> PART and PART RULES to
ui_pyqt6_improved.py (next to this file).  cycle_rules.py and
cycle_rules_ui.py must be next to the program too.

    python apply_cycle_rules_patch.py

* Safe to run twice: a change already made is skipped.
* A backup is written first (ui_pyqt6_improved.py.bak_cycle_rules).
* If an expected line is not found (the file was changed by hand), NOTHING is
  written and the line is reported.
* Old models are not touched: without scene_rules.json / barcode_map.json
  every scene runs exactly as before.

What it changes in ui_pyqt6_improved.py
  - imports cycle_rules (if the file is missing the program still runs,
    without part rules)
  - model screen: the CYCLE DATA of the current part (cleared with the
    cycle results: new serial, end of cycle, Stop)
  - RUN: a scene with a barcode source reads the barcode first (camera QR,
    handheld scanner with optional wait limit, or the part serial), maps it
    to a part name and shows it as result 'QR:barcode'
  - RUN: every area is judged with the part rules of its scene; the scene
    is OK only when all areas are OK (as before)
  - scene builder: box "BARCODE & PART RULES" with the two setup screens
  - a scene that only reads a barcode (no areas) is a normal scene: it can
    be finished, triggered, run and is part of the cycle
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BAK = ".bak_cycle_rules"

# ----------------------------------------------------------------- HeadScreen
HEAD_METHODS = '''    # ------------------------------------------------------------------
    # PART RULES  (cycle_rules.py): barcode -> part, data shared between the
    # scenes of one part, every area judged with the rules of its scene
    # ------------------------------------------------------------------
    def _cr_clear(self):
        """New part: forget the barcode / part / results of the last one."""
        if CR_AVAILABLE:
            if getattr(self, "cycle", None) is None:
                self.cycle = cycle_rules.CycleData()
            else:
                self.cycle.clear()
        self._cr_scans, self._cr_used_qr = {}, {}

    def _cr_scene_dir(self, scene):
        return self.parent_store._parent_dir(scene)

    def _cr_prepare(self, scope):
        """UI thread, before the picture is taken: a scene whose barcode
        comes from the HANDHELD scanner asks for the scan now.  No scan
        (Esc / wait limit) is not a stop: the scene runs and its barcode
        result is NG."""
        self._cr_scans = {}
        if not CR_AVAILABLE or scope[0] not in ("head", "parent"):
            return True                 # an area run reads no barcode
        scenes = (self.app.heads.list_parents(self.head)
                  if scope[0] == "head" else [scope[1]])
        for scene in scenes:
            bc = cycle_rules.load_rules(self._cr_scene_dir(scene))["barcode"]
            if bc["source"] != "scanner":
                continue
            limit = bc["wait_s"] if bc["wait_limit"] else 0
            self.busy = True            # no second trigger while scanning
            try:
                code = QuickScanInput.ask(
                    self, prompt=f"SCAN BARCODE  -  scene {scene}",
                    sub=("scan the part label"
                         + (f"  (wait limit {limit:g} s)" if limit else
                            "  (Esc = cancel)")),
                    timeout_s=limit)
            finally:
                self.busy = False
                self.setFocus(Qt.FocusReason.OtherFocusReason)
            code = str(code or "").strip() or None
            self._cr_scans[scene] = code
            if code is None:
                self.log(f"[barcode] {scene}: no barcode scanned"
                         + (" within the wait limit" if limit else ""))
        return True

    def _cr_barcode_step(self, scene, child_filter, results, logs):
        """Worker thread: read the barcode of a barcode scene, map it to a
        part name and keep it in the cycle data (result 'QR:barcode')."""
        cyc = getattr(self, "cycle", None)
        if cyc is None or child_filter is not None:
            return
        self._cr_used_qr.pop(scene, None)
        try:
            rules = cycle_rules.load_rules(self._cr_scene_dir(scene))
            src = rules["barcode"]["source"]
            if src == "none":
                return
            code, how = None, ""
            if src == "serial":
                code = self.scan_value or None
                how = "part serial" if code else "no part serial scanned"
            elif src == "scanner":
                code = self._cr_scans.get(scene)
                how = "handheld scanner" if code else "nothing scanned"
            else:                                    # camera
                qc = self.app.app_config.data["qr"]
                q = next((x for x in self.app.heads.qr_scanners_for_scene(
                    self.head, scene) if not x["master"]), None)
                if q is not None:          # its region; not read twice
                    self._cr_used_qr[scene] = q["id"]
                res = QrReader().read_stream(
                    self.app.camera.qr_source(),
                    QrRules.from_dict(q) if q else QrRules(),
                    q.get("roi_norm") if q else None,
                    timeout_s=float(qc.get("scene_timeout_s", 3.0)),
                    min_agree=int(qc.get("min_agree", 2)))
                code = res.value if res.ok else None
                how = "camera" if res.ok else f"camera: {res.reason}"
            table = cycle_rules.load_map(self.app.heads._head_dir(self.head))
            ok, part, text = cycle_rules.judge_barcode(code, table)
            if code is None:
                text = f"no barcode ({how})"
        except Exception as e:                       # noqa: BLE001
            code, part, ok = None, None, False
            text = f"barcode read error: {e}"
        cyc.set_barcode(scene, code, part, text)
        entry = {"detected": 1 if code else 0, "master": 1, "ok": bool(ok),
                 "pins": {}, "qr": code or "", "reason": text,
                 "part": part}
        results.setdefault(scene, {})["QR:barcode"] = entry
        cyc.set_scene(scene, {"QR:barcode": entry}, bool(ok))
        logs.append(f"[{scene}] barcode: {text}")
        logs.append(f" {'QR:barcode':<12} {'OK ' if ok else 'NG '} "
                    + (f"part {part}" if part else text))

    def _cr_barcode_box(self, scene, results, frame_w, child_boxes,
                        scene_parts):
        """The barcode result as a box on the result picture."""
        b = (results.get(scene) or {}).get("QR:barcode")
        if b is None:
            return False
        txt = (f"BARCODE {'OK' if b['ok'] else 'NG'}  "
               + (f"part {b['part']}" if b.get("part")
                  else str(b.get("reason", "")))[:60])
        box = (8, 8, max(80, min(frame_w - 16, 640)), 56, txt, bool(b["ok"]))
        child_boxes.append(box)
        scene_parts.setdefault(scene, {"pastes": [], "pins": [],
                                       "boxes": []})["boxes"].append(box)
        return True

    def _cr_judge(self, scene, found, logs):
        """Worker thread: {area: judgement} with the scene's part rules,
        {} when the scene has none (every area judged as before)."""
        cyc = getattr(self, "cycle", None)
        if cyc is None:
            return {}
        try:
            rules = cycle_rules.load_rules(self._cr_scene_dir(scene))
            if not cycle_rules.rules_active(rules):
                return {}
            logs.append(f"[{scene}] part rules: {cyc.describe()}")
            return cycle_rules.judge_areas(rules, scene, found, cyc)
        except Exception as e:                       # noqa: BLE001
            logs.append(f"[{scene}] part rules ERROR: {e} - every area NG")
            return {a: {"ok": False, "own_ok": False, "rule": True,
                        "why": [f"part rules error: {e}"]} for a in found}

    def _cr_store_scene(self, scene, found, results):
        """Worker thread: the judged results of this scene go into the cycle
        data, so a later scene can use them (scene.area.ok ...)."""
        cyc = getattr(self, "cycle", None)
        if cyc is None:
            return
        res = results.get(scene) or {}
        data = {}
        for a, r in res.items():
            base = found.get(a) if isinstance(found, dict) else None
            data[a] = dict(base, ok=r.get("ok")) if base else r
        cyc.set_scene(scene, data,
                      bool(res) and all(r.get("ok") for r in res.values()))

'''

# ----------------------------------------------------------- BuildParentScreen
BUILD_METHODS = '''    # -- barcode & part rules (cycle_rules.py) --------------------------------
    def _cr_section(self, lay):
        if not CR_AVAILABLE:
            return
        sec = QGroupBox(" BARCODE & PART RULES (OPTIONAL) ")
        sl = QVBoxLayout(sec)
        self.cr_lbl = QLabel("")
        self.cr_lbl.setWordWrap(True)
        self.cr_lbl.setStyleSheet("color: #c8c8d0; font-size: 8pt;")
        sl.addWidget(self.cr_lbl)
        b1 = styled_btn(sec, "Barcode / part list", self._cr_open_barcode,
                        color="#44444e")
        b1.setToolTip("Where this scene gets its barcode (camera, handheld "
                      "scanner, part serial) and which barcode is which part.")
        b2 = styled_btn(sec, "Part rules", self._cr_open_rules,
                        color="#44444e")
        b2.setToolTip("For each part: how each area of this scene is judged. "
                      "Every area is always checked; the scene is OK only "
                      "when all areas are OK.")
        sl.addWidget(btn_row([b1, b2]))
        lay.addWidget(sec)
        self._cr_refresh()

    def _cr_dirs(self):
        return (self.app.heads._head_dir(self.head),
                self.parent_store._parent_dir(self.parent_name))

    def _cr_refresh(self):
        if CR_AVAILABLE and hasattr(self, "cr_lbl"):
            try:
                self.cr_lbl.setText(cycle_rules_ui.summary(*self._cr_dirs()))
            except Exception as e:                   # noqa: BLE001
                self.cr_lbl.setText(f"(could not read the rules: {e})")

    def _cr_open_barcode(self):
        hd, sd = self._cr_dirs()
        os.makedirs(sd, exist_ok=True)
        dlg = cycle_rules_ui.BarcodeDialog(self, sys.modules[__name__], hd,
                                           sd, self.parent_name)
        if dlg.exec():
            self.log("Barcode / part list saved: "
                     + cycle_rules_ui.summary(hd, sd))
        self._cr_refresh()

    def _cr_open_rules(self):
        hd, sd = self._cr_dirs()
        try:
            areas = list(self.parent_store.list_children(self.parent_name))
        except Exception:                            # noqa: BLE001
            areas = []
        if not areas:
            Message.warn(self, "NO AREAS YET",
                         "Save at least one area of this scene first.")
            return
        earlier = {}
        for sc in self.app.heads.list_parents(self.head):
            if sc == self.parent_name:
                continue
            try:
                names = list(self.parent_store.list_children(sc))
            except Exception:                        # noqa: BLE001
                names = []
            if cycle_rules.has_barcode(cycle_rules.load_rules(
                    self.parent_store._parent_dir(sc))):
                names.append("QR:barcode")
            earlier[sc] = names
        os.makedirs(sd, exist_ok=True)
        dlg = cycle_rules_ui.RulesDialog(self, sys.modules[__name__], hd, sd,
                                         self.parent_name, areas, earlier,
                                         test_run=self._cr_test_run)
        if dlg.exec():
            self.log("Part rules saved: " + cycle_rules_ui.summary(hd, sd))
        self._cr_refresh()

    def _cr_test_run(self):
        """Every saved area of this scene on the picture of NOW."""
        frame = self._frame()
        if frame is None:
            return None, "No camera picture yet."
        try:
            loaded = self.parent_store.load_all_children(self.parent_name)
            if not loaded:
                return None, "This scene has no saved areas yet."
            return run_areas(frame, loaded, self._model_pin, analyze_pins,
                             key_prefix=f"{self.head}/{self.parent_name}",
                             area_dir=self._area_dir), ""
        except Exception as e:                       # noqa: BLE001
            return None, f"Test failed: {e}"

'''

PATCHES = {
    "ui_pyqt6_improved.py": [
        # 1 import (optional: the program runs without the files)
        ("import cycle_rules_ui",
         "                       available_backends)\nimport plc_s7",
         "                       available_backends)\n"
         "try:                            # barcode -> part, part rules\n"
         "    import cycle_rules\n"
         "    import cycle_rules_ui\n"
         "    CR_AVAILABLE = True\n"
         "except Exception as _cr_e:       # noqa: BLE001\n"
         "    cycle_rules = cycle_rules_ui = None\n"
         "    CR_AVAILABLE = False\n"
         "    print(f\"part rules not available: {_cr_e}\")\n"
         "\n"
         "\n"
         "def _cr_barcode_scene(store, scene):\n"
         "    \"\"\"True when the scene reads a barcode (part rules) - such a scene\n"
         "    counts as a scene even without areas.\"\"\"\n"
         "    if not CR_AVAILABLE:\n"
         "        return False\n"
         "    try:\n"
         "        return cycle_rules.has_barcode(\n"
         "            cycle_rules.load_rules(store._parent_dir(scene)))\n"
         "    except Exception:            # noqa: BLE001\n"
         "        return False\n"
         "\n"
         "\n"
         "import plc_s7"),
        # 2 cycle data cleared together with the cycle results (4 places)
        ("        self.cycle_scene_results = {}\n        self._cr_clear()  # init",
         "        self.cycle_scene_results = {}\n"
         "        # area-by-area result of the cycle that is running now, and the one\n",
         "        self.cycle_scene_results = {}\n"
         "        self._cr_clear()  # init: part rules cycle data\n"
         "        # area-by-area result of the cycle that is running now, and the one\n"),
        ("        self._cr_clear()  # stop",
         "        self.qr_state = \"idle\"\n        self.cycle_scene_results = {}\n",
         "        self.qr_state = \"idle\"\n        self.cycle_scene_results = {}\n"
         "        self._cr_clear()  # stop: forget the part\n"),
        ("        self._cr_clear()  # new serial",
         "        self._mes_reset_cycle_data()\n        self.cycle_scene_results = {}\n",
         "        self._mes_reset_cycle_data()\n        self.cycle_scene_results = {}\n"
         "        self._cr_clear()  # new serial = new part\n"),
        ("        self._cr_clear()  # end of cycle",
         "        scenes = dict(self.cycle_scene_results)\n"
         "        self.cycle_scene_results = {}\n",
         "        scenes = dict(self.cycle_scene_results)\n"
         "        self.cycle_scene_results = {}\n"
         "        self._cr_clear()  # end of cycle: next part\n"),
        # 3 handheld-scanner barcode asked before the picture is taken
        ("        if not self._cr_prepare(scope):",
         "        eth_ok, cam_ok = self.app.hardware_ok(self)   # popup if broken\n",
         "        if not self._cr_prepare(scope):\n"
         "            return\n"
         "        eth_ok, cam_ok = self.app.hardware_ok(self)   # popup if broken\n"),
        # 4 HeadScreen helper methods
        ("    def _cr_barcode_step(",
         "    def _run_group(self, plan, frame, dist_thr, logs, results, gen=None,",
         HEAD_METHODS
         + "    def _run_group(self, plan, frame, dist_thr, logs, results, gen=None,"),
        # 5 barcode first, then the areas
        ("            self._cr_barcode_step(parent_name",
         "            t_load = time.time()\n"
         "            children_data = cached_children(self.parent_store, parent_name)\n",
         "            self._cr_barcode_step(parent_name, child_filter, results, logs)\n"
         "            t_load = time.time()\n"
         "            children_data = cached_children(self.parent_store, parent_name)\n"),
        ("            results.setdefault(parent_name, {})   # keeps QR:barcode",
         "            results[parent_name] = {}\n"
         "            sp = scene_parts.setdefault(parent_name,\n",
         "            results.setdefault(parent_name, {})   # keeps QR:barcode\n"
         "            sp = scene_parts.setdefault(parent_name,\n"),
        # 6 judge every area with the part rules
        ("            judged = self._cr_judge(",
         "            t_det = time.time() - t_det\n",
         "            t_det = time.time() - t_det\n"
         "            judged = self._cr_judge(parent_name, found, logs)\n"),
        ("                jd = judged.get(child_name)",
         "                ok, pins, summ = r[\"ok\"], r[\"pins\"], r[\"summ\"]\n",
         "                ok, pins, summ = r[\"ok\"], r[\"pins\"], r[\"summ\"]\n"
         "                jd = judged.get(child_name)   # part rule of this area\n"
         "                if jd is not None and jd.get(\"rule\"):\n"
         "                    ok = bool(jd[\"ok\"])\n"
         "                    tag += (f\"  [part rule {'OK' if ok else 'NG'}\"\n"
         "                            + (\": \" + \"; \".join(jd[\"why\"])\n"
         "                               if jd[\"why\"] else \"\") + \"]\")\n"),
        ("                    results[parent_name][child_name][\"rule\"] = {",
         "                    \"image_scale\": sc, \"method\": r.get(\"method\", \"normal\")}\n",
         "                    \"image_scale\": sc, \"method\": r.get(\"method\", \"normal\")}\n"
         "                if jd is not None and jd.get(\"rule\"):\n"
         "                    results[parent_name][child_name][\"rule\"] = {\n"
         "                        \"ok\": ok, \"why\": jd[\"why\"],\n"
         "                        \"part\": self.cycle.part}\n"
         "                    if not ok:\n"
         "                        results[parent_name][child_name][\"reason\"] = \\\n"
         "                            \"; \".join(jd[\"why\"])\n"),
        # 7 judged results of the scene -> cycle data (after its QR checks)
        ("            self._cr_store_scene(parent_name",
         "                sp[\"boxes\"].extend(child_boxes[n0:])\n\n"
         "        return {\"frame\": frame, \"out_frame\": out_frame, \"proc\": proc,\n",
         "                sp[\"boxes\"].extend(child_boxes[n0:])\n"
         "            self._cr_store_scene(parent_name, found, results)\n\n"
         "        return {\"frame\": frame, \"out_frame\": out_frame, \"proc\": proc,\n"),
        # 8 a QR region used by the barcode step is not read a second time
        ("_cr_used_qr\", {}).get(scene)",
         "            if q[\"master\"]:        # the master is read by the button, never\n"
         "                continue           # as part of a scene run\n",
         "            if q[\"master\"]:        # the master is read by the button, never\n"
         "                continue           # as part of a scene run\n"
         "            if getattr(self, \"_cr_used_qr\", {}).get(scene) == q[\"id\"]:\n"
         "                continue           # read by the barcode step already\n"),
        # 9 scene builder: the box + its methods
        ("        self._cr_section(clay2)",
         "        self._box_actions = sec4\n",
         "        self._cr_section(clay2)       # barcode & part rules\n"
         "        self._box_actions = sec4\n"),
        # 10 a barcode scene without areas is still a scene
        ("or _cr_barcode_scene(store, p)]",
         "        return [p for p in raw if store.list_children(p)]\n",
         "        return [p for p in raw if store.list_children(p)\n"
         "                or _cr_barcode_scene(store, p)]\n"),
        ("        if _cr_barcode_scene(self.get_parent_store(head), scene):",
         "        if self.get_parent_store(head).list_children(scene):\n"
         "            return\n"
         "        if any(q[\"scene\"] == scene for q in self.get_qr_scanners(head)):\n",
         "        if self.get_parent_store(head).list_children(scene):\n"
         "            return\n"
         "        if _cr_barcode_scene(self.get_parent_store(head), scene):\n"
         "            return                   # barcode scene (part rules)\n"
         "        if any(q[\"scene\"] == scene for q in self.get_qr_scanners(head)):\n"),
        ("Barcode scene '{self.parent_name}' saved",
         "        if not children:\n"
         "            Message.warn(self, \"No areas\",\n",
         "        if not children and _cr_barcode_scene(self.parent_store,\n"
         "                                              self.parent_name):\n"
         "            self.app.heads.add_parent(self.head, self.parent_name)\n"
         "            self.log(f\"Barcode scene '{self.parent_name}' saved\")\n"
         "            Message.info(\n"
         "                self, \"Scene finished\",\n"
         "                f\"Barcode scene '{self.parent_name}' saved.\\n\\nIt has no \"\n"
         "                \"areas - it reads the barcode and finds the part name \"\n"
         "                \"for the next scenes.\")\n"
         "            self.app.show_head(self.head, announce=False)\n"
         "            return\n"
         "        if not children:\n"
         "            Message.warn(self, \"No areas\",\n"),
        # 11 result picture: the barcode as a box; no 'no areas' line for it
        ("            any_output = self._cr_barcode_box(",
         "            self._cr_barcode_step(parent_name, child_filter, results, logs)\n",
         "            self._cr_barcode_step(parent_name, child_filter, results, logs)\n"
         "            any_output = self._cr_barcode_box(\n"
         "                parent_name, results, frame_w, child_boxes,\n"
         "                scene_parts) or any_output\n"),
        ("                if \"QR:barcode\" not in results.get(parent_name, {}):",
         "                logs.append(f\"[{parent_name}] no loadable areas.\")\n"
         "                continue\n",
         "                if \"QR:barcode\" not in results.get(parent_name, {}):\n"
         "                    logs.append(f\"[{parent_name}] no loadable areas.\")\n"
         "                continue\n"),
        ("    def _cr_open_rules(self):",
         "    def _qr_refresh_list(self):",
         BUILD_METHODS + "    def _qr_refresh_list(self):"),
    ],
}


def patch_file(path, patches):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    new, done, missing = text, 0, []
    for marker, anchor, repl in patches:
        if marker in new:
            continue                       # already patched
        if new.count(anchor) != 1:
            missing.append(anchor.strip().splitlines()[0][:70])
            continue
        new = new.replace(anchor, repl, 1)
        done += 1
    name = os.path.basename(path)
    if missing:
        print(f"{name}: NOT changed - these lines were not found (or found "
              "more than once):")
        for m in missing:
            print("    " + m)
        return False
    if done == 0:
        print(f"{name}: already up to date")
        return True
    shutil.copy2(path, path + BAK)
    with open(path, "w", encoding="utf-8") as f:
        f.write(new)
    print(f"{name}: {done} change(s) made (backup: {name}{BAK})")
    return True


def main(folder=HERE):
    ok = True
    for need in ("cycle_rules.py", "cycle_rules_ui.py"):
        if not os.path.isfile(os.path.join(folder, need)):
            print(f"{need}: not found in {folder} - copy it next to the "
                  "program first.")
            ok = False
    if not ok:
        print("Nothing was changed.")
        return 1
    for fn, patches in PATCHES.items():
        p = os.path.join(folder, fn)
        if not os.path.isfile(p):
            print(f"{fn}: not found in {folder}")
            ok = False
            continue
        ok = patch_file(p, patches) and ok
    print("Done." if ok else "Some files were NOT changed - see above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else HERE))
