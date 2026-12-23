"""
apply_ocr_patch.py  -  adds TEXT READING (OCR) areas to Vision Suite.

    python apply_ocr_patch.py            (next to ui_pyqt6_improved.py)
    python apply_ocr_patch.py --check    (only says what would change)

Changes ui_pyqt6_improved.py and cycle_rules.py / cycle_rules_ui.py (if
present).  A backup  <file>.bak_ocr  is written once; running it again
changes nothing (every change is marked  # OCR).

Needs next to the program:  ocr_engine.py  ocr_rules.py  ocr_area.py
ocr_ui.py  and the folder  ocr_models/  (pip install onnxruntime  - or
onnxruntime-gpu for an NVIDIA GPU).
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MARK = "# OCR"

UI = [
    # 1 -------------------------------------------------------------- imports
    ("imports",
     "import ng_recovery as ngr       # NG recheck + Master/Template addition\n",
     "import ng_recovery as ngr       # NG recheck + Master/Template addition\n"
     "METHOD_OCR = \"ocr\"              # OCR: text reading areas\n"
     "try:                            # OCR (ocr_area.py, ocr_engine.py ...)\n"
     "    import ocr_area\n"
     "    import ocr_ui\n"
     "    OCR_AVAILABLE, OCR_WHY = ocr_area.oe.available()\n"
     "    # OCR areas are read here; every other area goes to vision_detect\n"
     "    run_areas = ocr_area.wrap_run_areas(run_areas, object_center)\n"
     "    detect_area = ocr_area.wrap_detect_area(detect_area)\n"
     "except Exception as _ocr_e:       # noqa: BLE001  # OCR\n"
     "    ocr_area = ocr_ui = None\n"
     "    OCR_AVAILABLE, OCR_WHY = False, f\"OCR not available: {_ocr_e}\"\n"),

    # 2 ------------------------------------------------- warm-up at model open
    ("warm list",
     "                if d[\"config\"].get(\"method\") in (METHOD_AI, METHOD_AIP,\n"
     "                                                 \"part_train\", \"color_blob\"):\n",
     "                if d[\"config\"].get(\"method\") in (METHOD_AI, METHOD_AIP,\n"
     "                                                 \"part_train\", \"color_blob\",\n"
     "                                                 METHOD_OCR):  # OCR\n"),
    ("warm work",
     "                    if d[\"config\"].get(\"method\") == \"part_train\":\n"
     "                        n += bool(warm_pt(d, adir))\n"
     "                        continue\n",
     "                    if d[\"config\"].get(\"method\") == METHOD_OCR:  # OCR\n"
     "                        n += bool(ocr_area and ocr_area.warm(d))\n"
     "                        continue\n"
     "                    if d[\"config\"].get(\"method\") == \"part_train\":\n"
     "                        n += bool(warm_pt(d, adir))\n"
     "                        continue\n"),

    # 3 ---------------------------------------- cycle values for {barcode} ...
    ("run context",
     "            found = run_areas(sframe, children_data, dist_thr, analyze_pins,\n",
     "            if ocr_area is not None:      # OCR: {barcode} {part} {serial}\n"
     "                ocr_area.context_from(getattr(self, \"cycle\", None),\n"
     "                                      self.scan_value)\n"
     "            found = run_areas(sframe, children_data, dist_thr, analyze_pins,\n"),

    # 4 ------------------------------------------ NG recovery: no pin advice
    ("geo diag",
     "                                 \"detected\": len(r.get(\"matches\") or [])}}\n",
     "                                 \"detected\": len(r.get(\"matches\") or [])}}\n"
     "                    if r.get(\"method\") == METHOD_OCR:   # OCR: no pins\n"
     "                        geo[(parent_name, child_name)][\"diag\"] = None\n"),

    # 5 ------------------------------------------------------------- run log
    ("log tag",
     "                tag = {METHOD_AI: \" [AI]\", METHOD_AIP: \" [AI trained]\"}.get(\n"
     "                    r.get(\"method\"), \"\")\n",
     "                tag = {METHOD_AI: \" [AI]\", METHOD_AIP: \" [AI trained]\"}.get(\n"
     "                    r.get(\"method\"), \"\")\n"
     "                if r.get(\"ocr\"):                  # OCR: text in the log\n"
     "                    tag += \"  \" + ocr_area.short_text(r[\"ocr\"])\n"
     "                    if r[\"ocr\"][\"why\"]:\n"
     "                        logs.append(f\" {child_name:<12} OCR NG: \"\n"
     "                                    + \"; \".join(r[\"ocr\"][\"why\"]))\n"),

    ("log line",
     "                    logs.append(f\" {child_name:<12} \"\n"
     "                                f\"{'OK ' if ok else 'NG '}\"\n"
     "                                f\" {len(matches)} found \"\n"
     "                                f\"(no master pins){tag}{where}\")\n",
     "                    logs.append(f\" {child_name:<12} \"\n"
     "                                f\"{'OK ' if ok else 'NG '}\"\n"
     "                                + (\"\" if r.get(\"ocr\") else  # OCR\n"
     "                                   f\" {len(matches)} found \"\n"
     "                                   \"(no master pins)\")\n"
     "                                + f\"{tag}{where}\")\n"),

    # 6 ------------------------------------------------- results entry + text
    ("result entry",
     "                    \"image_scale\": sc, \"method\": r.get(\"method\", \"normal\")}\n",
     "                    \"image_scale\": sc, \"method\": r.get(\"method\", \"normal\")}\n"
     "                if r.get(\"ocr\"):                  # OCR: text + client message\n"
     "                    results[parent_name][child_name][\"ocr\"] = dict(r[\"ocr\"])\n"
     "                    if not r[\"ocr\"][\"ok\"]:\n"
     "                        results[parent_name][child_name][\"reason\"] = \\\n"
     "                            \"; \".join(r[\"ocr\"][\"why\"])\n"),

    # 7 -------------------------------------------------- box on the picture
    ("box label",
     "                child_boxes.append(\n"
     "                    (X0, Y0, X1 - X0, Y1 - Y0,\n"
     "                     f\"{child_name} {'OK' if ok else 'NG'} \"\n"
     "                     f\"{count_txt}{shift_txt}\", ok))\n",
     "                child_boxes.append(\n"
     "                    (X0, Y0, X1 - X0, Y1 - Y0,\n"
     "                     ocr_area.box_label(child_name, dict(r[\"ocr\"], ok=ok))\n"
     "                     if r.get(\"ocr\") else              # OCR\n"
     "                     f\"{child_name} {'OK' if ok else 'NG'} \"\n"
     "                     f\"{count_txt}{shift_txt}\", ok))\n"),

    # 8 ------------------------------------------- OCR text to the client
    ("send results",
     "    def _send_results(self, scope, results, final=False):\n"
     "        try:\n"
     "            self.app.engine.send_results(self.comm_cfg, scope, results)\n"
     "        except Exception:\n"
     "            self.log(\"send_results ERROR:\\n\" + traceback.format_exc())\n",
     "    def _ocr_send(self, items):\n"
     "        \"\"\"OCR text to the client (prefix + text), like the master QR.\"\"\"\n"
     "        for scene, area, msg in items:                  # OCR\n"
     "            if self.app.engine.enabled:\n"
     "                n = self.app.engine.send(msg, why=f\"OCR {scene}/{area}\")\n"
     "                self.log(f\"[OCR] {scene}/{area} -> client: '{msg}'\"\n"
     "                         + (\"\" if n else \"  (no client connected)\"))\n"
     "            else:\n"
     "                self.app.comm_log.add(\"EVT\", f\"OCR '{msg}' NOT sent \"\n"
     "                                             \"(comm OFF)\")\n"
     "                self.log(f\"[OCR] comm OFF - '{msg}' not sent\")\n"
     "\n"
     "    def _send_results(self, scope, results, final=False):\n"
     "        msgs = {\"before\": [], \"after\": []}\n"
     "        if ocr_area is not None:                      # OCR\n"
     "            try:\n"
     "                msgs = ocr_area.client_messages(results)\n"
     "            except Exception:                         # noqa: BLE001\n"
     "                self.log(\"OCR message ERROR:\\n\" + traceback.format_exc())\n"
     "        self._ocr_send(msgs[\"before\"])\n"
     "        try:\n"
     "            self.app.engine.send_results(self.comm_cfg, scope, results)\n"
     "        except Exception:\n"
     "            self.log(\"send_results ERROR:\\n\" + traceback.format_exc())\n"
     "        self._ocr_send(msgs[\"after\"])\n"),

    # 9 ------------------------------------------- NG recovery: OCR rows
    ("ngr area",
     "        cfg = data[\"config\"]\n"
     "        method = cfg.get(\"method\", METHOD_NORMAL)\n"
     "        actions, why_not = ngr.recovery_actions(cfg, p[\"dir\"]), \"\"\n",
     "        cfg = data[\"config\"]\n"
     "        method = cfg.get(\"method\", METHOD_NORMAL)\n"
     "        if method == METHOD_OCR:          # OCR: no master / template\n"
     "            return None\n"
     "        actions, why_not = ngr.recovery_actions(cfg, p[\"dir\"]), \"\"\n"),
    ("ngr rows",
     "            if info is None:\n"
     "                info = {\"scene\": scene, \"area\": area, \"technique\":\n"
     "                        \"QR check\" if str(area).startswith(\"QR:\")\n"
     "                        else \"-\", \"actions\": [],\n"
     "                        \"why_not\": \"Not an area\"}\n",
     "            if info is None:\n"
     "                info = {\"scene\": scene, \"area\": area, \"technique\":\n"
     "                        \"Text (OCR)\" if res.get(\"ocr\") else  # OCR\n"
     "                        \"QR check\" if str(area).startswith(\"QR:\")\n"
     "                        else \"-\", \"actions\": [],\n"
     "                        \"why_not\": (\"Change the OCR settings of the \"\n"
     "                                    \"area in the scene\"\n"
     "                                    if res.get(\"ocr\") else\n"
     "                                    \"Not an area\")}\n"),

    # 10 ------------------------------------------------ builder: method list
    ("method item",
     "        self.cmb_method.addItem(\"Part train (deep learning)\", METHOD_PT)\n",
     "        self.cmb_method.addItem(\"Part train (deep learning)\", METHOD_PT)\n"
     "        self.cmb_method.addItem(\"Text reading (OCR)\", METHOD_OCR)  # OCR\n"),

    # 11 ----------------------------------------- builder: STEP 3 OCR rows
    ("step3 rows",
     "        self._pt_rule = None\n"
     "        clay2.addWidget(sec3)\n",
     "        self._pt_rule = None\n"
     "        # OCR: how to read, when OK, what goes to the client (ocr_ui.py)\n"
     "        self.btn_ocr = styled_btn(sec3, \"OCR settings (read, OK/NG, \"\n"
     "                                  \"client)\", self.open_ocr,\n"
     "                                  color=\"#8b5cf6\")\n"
     "        self.btn_ocr.setToolTip(\n"
     "            \"Level 1 (fast) to 4 (most accurate), text type, format, \"\n"
     "            \"OK/NG checks (text, date, barcode...) and the text sent \"\n"
     "            \"to the client.\")\n"
     "        self.lbl_ocr = QLabel(\"\")\n"
     "        self.lbl_ocr.setWordWrap(True)\n"
     "        self.lbl_ocr.setStyleSheet(\"color: #c8c8d0; font-size: 8pt;\")\n"
     "        s3.addWidget(self.btn_ocr, r0 + 15, 0, 1, 2)\n"
     "        s3.addWidget(self.lbl_ocr, r0 + 16, 0, 1, 2)\n"
     "        for wdg in (self.btn_ocr, self.lbl_ocr):\n"
     "            self._tune_rows.append((wdg, wdg, METHOD_OCR))\n"
     "        self._ocr_cfg = ocr_area.area_defaults() if ocr_area else {}\n"
     "        clay2.addWidget(sec3)\n"),

    # 12 ------------------------------------- builder: method changed
    ("method changed",
     "        for l, w, kind in self._tune_rows:\n"
     "            show = kind == \"both\" or m in kind.split()\n",
     "        if m == METHOD_OCR and not OCR_AVAILABLE:     # OCR\n"
     "            self.cmb_method.blockSignals(True)\n"
     "            self.cmb_method.setCurrentIndex(0)\n"
     "            self.cmb_method.blockSignals(False)\n"
     "            Message.warn(self, \"TEXT READING (OCR) NOT INSTALLED\",\n"
     "                         OCR_WHY)\n"
     "            m = METHOD_NORMAL\n"
     "        if m == METHOD_OCR and self.mode == self.MODE_TEMPLATE:\n"
     "            self.canvas.select_enabled = False      # no template\n"
     "            self.canvas.clear_rect()\n"
     "            self.region_snapshot = None\n"
     "            self.mode = self.MODE_LIVE\n"
     "            self.canvas.fit()\n"
     "        for l, w, kind in self._tune_rows:\n"
     "            show = (kind == \"both\" and m != METHOD_OCR) or \\\n"
     "                m in kind.split()                    # OCR\n"),

    # 13 ---------------------------------------- builder: form config
    ("form cfg",
     "                \"ai_params\": dict(self.ai_params), **self._aip_form()}\n",
     "                \"ai_params\": dict(self.ai_params), **self._aip_form(),\n"
     "                \"ocr\": dict(getattr(self, \"_ocr_cfg\", {}) or {})}  # OCR\n"),

    # 14 ------------------------------------------- builder: buttons
    ("buttons pt",
     "        pt = self._method() == METHOD_PT\n"
     "        self.btn_add_tmpl.setEnabled(\n",
     "        ocr = self._method() == METHOD_OCR            # OCR: no template\n"
     "        pt = self._method() == METHOD_PT or ocr\n"
     "        self.btn_add_tmpl.setEnabled(\n"),
    ("buttons can_test",
     "        can_test = self.reg is not None and (\n"
     "            len(self.template_list) > 0 if not pt else self._pt_trained())\n",
     "        can_test = self.reg is not None and (\n"
     "            True if ocr else                          # OCR\n"
     "            len(self.template_list) > 0 if not pt else self._pt_trained())\n"),
    ("buttons show",
     "        if hasattr(self, \"lbl_pt\"):\n"
     "            self._show_pt()\n",
     "        if hasattr(self, \"lbl_pt\"):\n"
     "            self._show_pt()\n"
     "        if hasattr(self, \"lbl_ocr\"):                 # OCR\n"
     "            self._show_ocr()\n"),

    # 15 ------------------------------------------- builder: Test Detect
    ("test gate",
     "        pt = self._method() == METHOD_PT\n"
     "        if self.busy or self.reg is None or (\n"
     "                not self.template_list if not pt else not self._pt_trained()):\n"
     "            return\n",
     "        pt = self._method() == METHOD_PT\n"
     "        ocr = self._method() == METHOD_OCR            # OCR\n"
     "        if self.busy or self.reg is None or (not ocr and (\n"
     "                not self.template_list if not pt else\n"
     "                not self._pt_trained())):\n"
     "            return\n"),
    ("test note",
     "            if aip:                         # it trained now if it had to\n",
     "            if getattr(matches, \"ocr\", None):    # OCR: text in the message\n"
     "                note += \"  \" + ocr_area.short_text(matches.ocr) + (\n"
     "                    \"  OK\" if matches.ocr[\"ok\"] else\n"
     "                    \"  NG: \" + \"; \".join(matches.ocr[\"why\"]))\n"
     "            if aip:                         # it trained now if it had to\n"),
    ("test name",
     "            mname = {METHOD_AI: \"AI\", METHOD_AIP: \"AI trained\",\n"
     "                     METHOD_PT: \"Part Train\"}.get(\n",
     "            mname = {METHOD_AI: \"AI\", METHOD_AIP: \"AI trained\",\n"
     "                     METHOD_PT: \"Part Train\", METHOD_OCR: \"OCR\"}.get(\n"),

    # 16 ------------------------------------------------ builder: Save Area
    ("save gate",
     "        pt = self._method() == METHOD_PT\n"
     "        if self.reg is None or self.matches is None or (\n"
     "                not self.template_list and not pt):\n",
     "        pt = self._method() in (METHOD_PT, METHOD_OCR)  # OCR: no template\n"
     "        if self.reg is None or self.matches is None or (\n"
     "                not self.template_list and not pt):\n"),
    ("save extra",
     "                 + [k for k, *_ in AIP_PARAMS]}\n",
     "                 + [k for k, *_ in AIP_PARAMS]}\n"
     "        extra[\"ocr\"] = (dict(self._ocr_cfg)          # OCR settings\n"
     "                        if extra[\"method\"] == METHOD_OCR else None)\n"),

    # 17 ------------------------------------------------ builder: open area
    ("open area",
     "        ins = inside_of(cfg)\n"
     "        self.inside = ({\"area\": ins[0], \"object\": ins[1],\n",
     "        if ocr_area is not None:                      # OCR settings\n"
     "            self._ocr_cfg = ocr_area.area_defaults(cfg.get(\"ocr\"))\n"
     "        ins = inside_of(cfg)\n"
     "        self.inside = ({\"area\": ins[0], \"object\": ins[1],\n"),

    # 18 ------------------------------------------------ builder: new area
    ("reset area",
     "        if hasattr(self, \"lbl_aip\"):\n"
     "            self._show_aip()\n"
     "        if hasattr(self, \"lbl_ai_shots\"):\n",
     "        if ocr_area is not None:                      # OCR: defaults\n"
     "            self._ocr_cfg = ocr_area.area_defaults()\n"
     "        if hasattr(self, \"lbl_aip\"):\n"
     "            self._show_aip()\n"
     "        if hasattr(self, \"lbl_ai_shots\"):\n"),

    # 19 ------------------------------------------ builder: OCR methods
    ("builder methods",
     "    # -- Part Train -----------------------------------------------------------\n"
     "    def _pt_dir(self):\n",
     "    # -- Text reading (OCR) ------------------------------------------- # OCR\n"
     "    def _show_ocr(self):\n"
     "        if not hasattr(self, \"lbl_ocr\"):\n"
     "            return\n"
     "        if ocr_area is None or not OCR_AVAILABLE:\n"
     "            self.lbl_ocr.setText(OCR_WHY)\n"
     "            self.btn_ocr.setEnabled(False)\n"
     "            return\n"
     "        txt = ocr_area.summary(self._ocr_cfg)\n"
     "        if self.reg is None:\n"
     "            txt = \"Draw and confirm the area first.\\n\" + txt\n"
     "        self.lbl_ocr.setText(txt)\n"
     "        self.btn_ocr.setEnabled(self.reg is not None and not self.busy)\n"
     "\n"
     "    def _ocr_region(self):\n"
     "        \"\"\"The area as it looks NOW (a nested area moved with its\n"
     "        object) - for the OCR settings window.\"\"\"\n"
     "        frame = self._frame()\n"
     "        if frame is None or self.reg is None:\n"
     "            return None\n"
     "        x, y, w, h = [int(v) for v in self.reg]\n"
     "        if self.inside and self.inside.get(\"anchor\"):\n"
     "            c = self._locate_inside(frame)\n"
     "            if c is None:\n"
     "                raise RuntimeError(f\"object {self.inside['object']} of \"\n"
     "                                   f\"'{self.inside['area']}' not found\")\n"
     "            x += int(round(c[0] - self.inside[\"anchor\"][0]))\n"
     "            y += int(round(c[1] - self.inside[\"anchor\"][1]))\n"
     "        fh, fw = frame.shape[:2]\n"
     "        return frame[max(0, y):min(fh, y + h),\n"
     "                     max(0, x):min(fw, x + w)].copy()\n"
     "\n"
     "    def open_ocr(self):\n"
     "        if ocr_ui is None or self.busy or self.reg is None:\n"
     "            return\n"
     "        dlg = ocr_ui.OcrDialog(\n"
     "            self, sys.modules[__name__], self._ocr_cfg,\n"
     "            grab=self._ocr_region,\n"
     "            title=f\"{self.parent_name} / \"\n"
     "                  f\"{self.current_child_name or self._free_area_name()}\")\n"
     "        dlg.head_dir = self.app.heads._head_dir(self.head)\n"
     "        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.result_cfg:\n"
     "            self._ocr_cfg = dlg.result_cfg\n"
     "            self.matches = None          # test again with the new settings\n"
     "            self.log(\"OCR settings changed - press Test Detect, then \"\n"
     "                     \"Save Area\")\n"
     "            self._set_status(\"OCR settings changed - Test Detect, then \"\n"
     "                             \"Save Area\")\n"
     "        self._show_ocr()\n"
     "        self._update_buttons()\n"
     "\n"
     "    # -- Part Train -----------------------------------------------------------\n"
     "    def _pt_dir(self):\n"),
]

CR = [   # cycle_rules.py: OCR values usable in part rules / own conditions
    ("fields",
     "AREA_FIELDS = (\"ok\", \"found\", \"dist\", \"score\", \"skipped\", \"parts\", \"blobs\",\n"
     "               \"qr\")\n",
     "AREA_FIELDS = (\"ok\", \"found\", \"dist\", \"score\", \"skipped\", \"parts\", \"blobs\",\n"
     "               \"qr\", \"text\", \"conf\", \"lines\", \"chars\", \"date\")  # OCR\n"),
    ("values",
     "    return {\"ok\": bool(res.get(\"ok\")) and not res.get(\"skipped\"),\n",
     "    oc = res.get(\"ocr\") if isinstance(res.get(\"ocr\"), dict) else {}  # OCR\n"
     "    otext = \" \".join(oc.get(\"lines\") or [])\n"
     "    return {\"text\": otext, \"conf\": float(oc.get(\"conf\") or 0.0),\n"
     "            \"lines\": len(oc.get(\"lines\") or []),\n"
     "            \"chars\": len(\"\".join(otext.split())),\n"
     "            \"date\": str(oc.get(\"date\") or \"\"),\n"
     "            \"ok\": bool(res.get(\"ok\")) and not res.get(\"skipped\"),\n"),
    ("doc",
     "    <area>.ok .found .dist .score .skipped .parts.<name> .blobs\n",
     "    <area>.ok .found .dist .score .skipped .parts.<name> .blobs\n"
     "    <area>.text .conf .lines .chars .date   (OCR areas)       # OCR\n"),
]

CRUI = [
    ("hint",
     "            \".parts.<name> .blobs, other areas, earlier scenes \"\n",
     "            \".parts.<name> .blobs .text (OCR), other areas, earlier \"\n"
     "            \"scenes \"  # OCR\n"),
]

FILES = [("ui_pyqt6_improved.py", UI, True), ("cycle_rules.py", CR, False),
         ("cycle_rules_ui.py", CRUI, False)]


def patch(path, edits, check=False):
    with open(path, encoding="utf-8") as f:
        src = f.read()
    todo, done, bad = [], [], []
    for name, old, new in edits:
        if new in src:
            done.append(name)
            continue
        n = src.count(old)
        if n != 1:
            bad.append(f"{name}: anchor found {n} times")
            continue
        todo.append((name, old, new))
    if bad:
        return False, done, bad
    if check or not todo:
        return True, done, [f"to do: {n}" for n, _, _ in todo]
    bak = path + ".bak_ocr"
    if not os.path.exists(bak):
        shutil.copy2(path, bak)
    for name, old, new in todo:
        src = src.replace(old, new, 1)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(src)
    compile(src, path, "exec")                   # never write broken code
    os.replace(tmp, path)
    return True, done, [f"changed: {n}" for n, _, _ in todo]


def main(argv):
    check = "--check" in argv
    base = next((a for a in argv[1:] if not a.startswith("--")), HERE)
    for need in ("ocr_engine.py", "ocr_rules.py", "ocr_area.py",
                 "ocr_ui.py"):
        if not os.path.isfile(os.path.join(base, need)):
            print(f"MISSING {need} next to the program")
            return 1
    if not os.path.isdir(os.path.join(base, "ocr_models")):
        print("WARNING: folder ocr_models/ is missing - OCR areas will say "
              "'not installed' until it is there")
    rc = 0
    for fname, edits, required in FILES:
        path = os.path.join(base, fname)
        if not os.path.isfile(path):
            if required:
                print(f"MISSING {fname}")
                return 1
            print(f"{fname}: not here - skipped")
            continue
        ok, done, msgs = patch(path, edits, check)
        state = "OK" if ok else "NOT PATCHED"
        print(f"{fname}: {state}  ({len(done)} already done)")
        for m in msgs:
            print("   ", m)
        rc = rc or (0 if ok else 2)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
