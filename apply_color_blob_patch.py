"""
apply_color_blob_patch.py  -  adds the "Colour blob" method to
vision_detect.py, ng_recovery.py and ui_pyqt6_improved.py (next to this
file).  The color_blob folder must be next to the program too.

    python apply_color_blob_patch.py

* Safe to run twice: a change already made is skipped.
* Works before or after apply_part_train_patch.py.
* A backup of every changed file is written first (<file>.bak_color_blob).
* If an expected line is not found (the file was changed by hand), NOTHING is
  written to that file and the line is reported.

What it changes
  vision_detect.py
    - METHOD_CB = "color_blob"
    - cb_available(), detect_cb(), cb_judge()  (uses color_blob/infer.py)
    - detect_area(): a "color_blob" area runs detect_cb()
    - run_areas(): a "color_blob" area gets its folder, and its OK also needs
      the blob rules (missing blob, area limits, extra blobs, unreliable
      picture, light, colour cast)
    - warm_area(): loads the trained colour model ahead of the first run
  ng_recovery.py
    - plain names for the technique
    - no "add master / template" for a Colour blob area (it is improved by
      marking a shot and training again)
    - the NG reason in plain words ("blob 2 too small: ...")
  ui_pyqt6_improved.py
    - "Colour blob (area)" in "How to find it"
    - "Open Colour Blob" button + state text in step 3 (no template needed,
      like Part Train)
    - Test Detect / Save Area work with the trained colour model
    - the run log shows the blob areas; each found object carries its area
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- vision_detect
VD_FUNCS = '''def cb_available():
    """(ok, reason).  Colour blob needs the color_blob folder."""
    try:
        from color_blob import infer as _cbi  # noqa: F401
        return True, ""
    except Exception as e:
        return False, ("Colour blob is not installed on this PC "
                       f"({type(e).__name__}: {e}).  Needed: the color_blob "
                       "folder next to the program.")


def detect_cb(image, cfg, area_dir=None):
    """Colour blob (colour model + blob area rules of the area).
    Same return shape as the other methods: (matches, output, mask)."""
    ok, why = cb_available()
    if not ok:
        raise RuntimeError(why)
    from color_blob import infer as _cbi
    return _cbi.detect(image, cfg, area_dir)


def cb_judge(ok, summ, area_dir=None):
    """The area's OK combined with its blob rules (last detect_cb in this
    thread).  summ gets "cb": {ok, text, short, total, ...}."""
    try:
        from color_blob import infer as _cbi
    except Exception:
        return ok, summ
    return _cbi.judge_into(ok, summ, area_dir)


'''

PATCHES = {
    "vision_detect.py": [
        # (marker that shows it is done, anchor text, replacement text)
        ('METHOD_CB = "color_blob"',
         'METHOD_AIP = "aip"            # AI image processing (ai_processing.py)\n',
         'METHOD_AIP = "aip"            # AI image processing (ai_processing.py)\n'
         'METHOD_CB = "color_blob"      # Colour blob (color_blob/, colour + area)\n'),
        ("def detect_cb(",
         "def detect_area(image, templates, cfg, config=None, name=None, key=None,\n",
         VD_FUNCS +
         "def detect_area(image, templates, cfg, config=None, name=None, key=None,\n"),
        ("== METHOD_CB:\n        return detect_cb(",
         '    """Run the method chosen for this area.  cfg = the area\'s settings."""\n',
         '    """Run the method chosen for this area.  cfg = the area\'s settings."""\n'
         '    if str(cfg.get("method", METHOD_NORMAL)) == METHOD_CB:\n'
         '        return detect_cb(image, cfg, area_dir)\n'),
        ("meth == METHOD_CB:\n                adir = area_dir(n)",
         "            if area_dir is not None and meth == METHOD_AIP:\n"
         "                adir = area_dir(n)\n"
         "                masters = _masters_for(adir)\n",
         "            if area_dir is not None and meth == METHOD_AIP:\n"
         "                adir = area_dir(n)\n"
         "                masters = _masters_for(adir)\n"
         "            if area_dir is not None and meth == METHOD_CB:\n"
         "                adir = area_dir(n)\n"),
        ("ok, summ = cb_judge(ok, summ, adir)",
         "        res.update(matches=matches, output=output, mask=mask, ok=ok,\n",
         "        if cfg.get(\"method\") == METHOD_CB:    # blob rules decide too\n"
         "            ok, summ = cb_judge(ok, summ, adir)\n"
         "        res.update(matches=matches, output=output, mask=mask, ok=ok,\n"),
        ("if meth == METHOD_CB:\n        try:\n            from color_blob",
         "    if meth != METHOD_AI or not ai_available()[0]:\n"
         "        return False\n",
         "    if meth == METHOD_CB:\n"
         "        try:\n"
         "            from color_blob import infer as _cbi\n"
         "            _cbi.get(area_dir)\n"
         "            return True\n"
         "        except Exception:\n"
         "            return False\n"
         "    if meth != METHOD_AI or not ai_available()[0]:\n"
         "        return False\n"),
    ],
    # ------------------------------------------------------------ ng_recovery
    "ng_recovery.py": [
        ('TECHNIQUE_LABEL.setdefault("color_blob"',
         "MIN_TEMPLATE_PX = 8\n",
         "MIN_TEMPLATE_PX = 8\n"
         "# Colour blob (apply_color_blob_patch.py): judged by colour + area\n"
         'TECHNIQUE_LABEL.setdefault("color_blob", "Colour blob (area)")\n'
         'SIMPLE_TECH.setdefault("color_blob", "Colour check (glue / paint '
         'area)")\n'),
        ('if method == "color_blob":',
         '    if method == METHOD_AI:\n'
         '        return ["shot"] if len(load_calib(area_dir)) >= 2 else ["template"]\n',
         '    if method == "color_blob":\n'
         '        return []        # improved by marking a shot + training again\n'
         '    if method == METHOD_AI:\n'
         '        return ["shot"] if len(load_calib(area_dir)) >= 2 else ["template"]\n'),
        ('kind="colour"',
         '    if d.get("scene_rel"):\n',
         '    cb = summ.get("cb") or {}\n'
         '    if cb.get("text") and not cb.get("ok", True):    # colour blob\n'
         '        out.update(kind="colour", text=(\n'
         '            "The colour check of this area said NG: "\n'
         '            + "; ".join(cb["text"]) + ".  If the part is good, add '
         'this "\n'
         '            "picture as a shot in Colour Blob, mark it and train '
         'again "\n'
         '            "(or widen the area limits in step 4)."))\n'
         '        return out\n'
         '    if d.get("scene_rel"):\n'),
    ],
    # ----------------------------------------------------- ui_pyqt6_improved
    "ui_pyqt6_improved.py": [
        ("from vision_detect import METHOD_CB, cb_available",
         "import ng_recovery as ngr       # NG recheck + Master/Template addition\n",
         "try:                    # Colour blob (color_blob/ + "
         "apply_color_blob_patch.py)\n"
         "    from vision_detect import METHOD_CB, cb_available\n"
         "except ImportError:     # vision_detect.py not patched yet\n"
         "    METHOD_CB = \"color_blob\"\n"
         "\n"
         "    def cb_available():\n"
         "        return False, (\"Colour blob is not set up: run  python \"\n"
         "                       \"apply_color_blob_patch.py  next to the "
         "program.\")\n"
         "import ng_recovery as ngr       # NG recheck + Master/Template addition\n"),
        ('addItem("Colour blob (area)", METHOD_CB)',
         '        self.cmb_method.addItem("Part train (deep learning)", METHOD_PT)\n',
         '        self.cmb_method.addItem("Part train (deep learning)", METHOD_PT)\n'
         '        self.cmb_method.addItem("Colour blob (area)", METHOD_CB)\n'),
        ("Colour blob: \"\n",
         '            "them and a detection / segmentation model is trained.")\n',
         '            "them and a detection / segmentation model is trained."\n'
         '            "\\nColour blob: \"\n'
         '            "glue / sealant / paint found by its colour, taught with "\n'
         '            "4-6 marked shots; the area of every blob is checked.")\n'),
        ("self.btn_cb_open = styled_btn(",
         "        for wdg in (self.btn_pt_open, self.lbl_pt):\n"
         "            self._tune_rows.append((wdg, wdg, METHOD_PT))\n",
         "        for wdg in (self.btn_pt_open, self.lbl_pt):\n"
         "            self._tune_rows.append((wdg, wdg, METHOD_PT))\n"
         "        # Colour blob: shots -> marks -> colour model -> area rules\n"
         "        self.btn_cb_open = styled_btn(sec3, \"Open Colour Blob\",\n"
         "                                      self.open_color_blob,\n"
         "                                      color=\"#0ea5a4\")\n"
         "        self.btn_cb_open.setToolTip(\n"
         "            \"Shots of the area, mark the blobs, train, area limits, \"\n"
         "            \"test - all in one window.\")\n"
         "        self.lbl_cb = QLabel(\"\")\n"
         "        self.lbl_cb.setWordWrap(True)\n"
         "        self.lbl_cb.setStyleSheet(\"color: #c8c8d0; font-size: 8pt;\")\n"
         "        s3.addWidget(self.btn_cb_open, r0 + 11, 0, 1, 2)\n"
         "        s3.addWidget(self.lbl_cb, r0 + 12, 0, 1, 2)\n"
         "        for wdg in (self.btn_cb_open, self.lbl_cb):\n"
         "            self._tune_rows.append((wdg, wdg, METHOD_CB))\n"),
        ("METHOD_PT, METHOD_CB):\n            ok, why",
         "        if m in (METHOD_AI, METHOD_AIP, METHOD_PT):\n"
         "            ok, why = (ai_available() if m == METHOD_AI else\n"
         "                       aip_available() if m == METHOD_AIP else\n"
         "                       pt_available())\n",
         "        if m in (METHOD_AI, METHOD_AIP, METHOD_PT, METHOD_CB):\n"
         "            ok, why = (ai_available() if m == METHOD_AI else\n"
         "                       aip_available() if m == METHOD_AIP else\n"
         "                       cb_available() if m == METHOD_CB else\n"
         "                       pt_available())\n"),
        ('"COLOUR BLOB NOT INSTALLED" if m == METHOD_CB',
         "                             if m == METHOD_AIP else\n"
         "                             \"PART TRAIN NOT INSTALLED\", why)\n",
         "                             if m == METHOD_AIP else\n"
         "                             \"COLOUR BLOB NOT INSTALLED\" if m == "
         "METHOD_CB else\n"
         "                             \"PART TRAIN NOT INSTALLED\", why)\n"),
        ("pt = self._method() in (METHOD_PT, METHOD_CB)\n        self.btn_add_tmpl",
         "        pt = self._method() == METHOD_PT\n"
         "        self.btn_add_tmpl.setEnabled(\n",
         "        pt = self._method() in (METHOD_PT, METHOD_CB)\n"
         "        self.btn_add_tmpl.setEnabled(\n"),
        ("len(self.template_list) > 0 if not pt else self._model_trained())",
         "            len(self.template_list) > 0 if not pt else self._pt_trained())\n",
         "            len(self.template_list) > 0 if not pt else self._model_trained())\n"),
        ('if hasattr(self, "lbl_cb"):',
         '        if hasattr(self, "lbl_pt"):\n'
         '            self._show_pt()\n',
         '        if hasattr(self, "lbl_pt"):\n'
         '            self._show_pt()\n'
         '        if hasattr(self, "lbl_cb"):\n'
         '            self._show_cb()\n'),
        ("not self.template_list if not pt else not self._model_trained()):",
         "        pt = self._method() == METHOD_PT\n"
         "        if self.busy or self.reg is None or (\n"
         "                not self.template_list if not pt else not self._pt_trained()):\n",
         "        pt = self._method() in (METHOD_PT, METHOD_CB)\n"
         "        if self.busy or self.reg is None or (\n"
         "                not self.template_list if not pt else not self._model_trained()):\n"),
        ('cfg["method"] in (METHOD_PT, METHOD_CB)',
         '                area_dir=(self._pt_dir() if cfg["method"] == METHOD_PT\n',
         '                area_dir=(self._pt_dir() if cfg["method"] in (METHOD_PT, METHOD_CB)\n'),
        ('METHOD_CB: "Colour blob"}.get(',
         '                     METHOD_PT: "Part Train"}.get(\n',
         '                     METHOD_PT: "Part Train", METHOD_CB: "Colour blob"}.get(\n'),
        ("Colour Blob is not trained yet",
         "        if self._method() == METHOD_PT and not self._pt_trained():\n",
         "        if self._method() == METHOD_CB and not self._cb_trained():\n"
         "            Message.warn(self, \"Colour Blob is not trained yet\",\n"
         "                         \"Open Colour Blob, mark the blobs in the \"\n"
         "                         \"shots and train, then Test Detect and \"\n"
         "                         \"Save Area.\")\n"
         "            return\n"
         "        if self._method() == METHOD_PT and not self._pt_trained():\n"),
        ("pt = self._method() in (METHOD_PT, METHOD_CB)\n        if self.reg is None or self.matches is None",
         "        pt = self._method() == METHOD_PT\n"
         "        if self.reg is None or self.matches is None or (\n",
         "        pt = self._method() in (METHOD_PT, METHOD_CB)\n"
         "        if self.reg is None or self.matches is None or (\n"),
        ("(vals if pt and self._method() == METHOD_PT",
         '        extra["obj_scores"] = (vals if pt and self.matches is not None\n',
         '        extra["obj_scores"] = (vals if pt and self._method() == METHOD_PT\n'
         '                               and self.matches is not None\n'),
        ("def open_color_blob(self):",
         "    # -- AI: all settings + calibration shots -------------------------------------\n",
         "    # -- Colour blob ----------------------------------------------------------\n"
         "    def _cb_trained(self):\n"
         "        d = self._pt_dir()\n"
         "        if not d:\n"
         "            return False\n"
         "        try:\n"
         "            from color_blob.infer import is_trained\n"
         "            return is_trained(d)\n"
         "        except Exception:\n"
         "            return False\n"
         "\n"
         "    def _model_trained(self):\n"
         "        \"\"\"Part Train / Colour blob: the area's own trained model.\"\"\"\n"
         "        return (self._cb_trained() if self._method() == METHOD_CB\n"
         "                else self._pt_trained())\n"
         "\n"
         "    def _show_cb(self):\n"
         "        d = self._pt_dir()\n"
         "        if self.reg is None:\n"
         "            txt = \"Draw and confirm the area first.\"\n"
         "        elif not d or not os.path.isdir(os.path.join(d, \"color_blob\")):\n"
         "            txt = (\"Not started. Open Colour Blob: take 4-6 shots, \"\n"
         "                   \"mark the blobs, train.\")\n"
         "        else:\n"
         "            try:\n"
         "                from color_blob.infer import summary_of\n"
         "                txt = summary_of(d)\n"
         "            except Exception as e:\n"
         "                txt = f\"Colour blob data cannot be read ({e})\"\n"
         "        self.lbl_cb.setText(txt)\n"
         "        self.btn_cb_open.setEnabled(self.reg is not None and not self.busy)\n"
         "\n"
         "    def open_color_blob(self):\n"
         "        if self.reg is None or self.busy:\n"
         "            return\n"
         "        try:\n"
         "            from color_blob.window import ColourBlobWindow\n"
         "        except Exception as e:\n"
         "            Message.error(self, \"COLOUR BLOB NOT INSTALLED\",\n"
         "                          f\"{type(e).__name__}: {e}\")\n"
         "            return\n"
         "        if self.current_child_name is None:\n"
         "            default = self._free_area_name()\n"
         "            name, ok = QInputDialog.getText(\n"
         "                self, \"Area name\", \"Colour Blob keeps its pictures \"\n"
         "                f\"with the area. Area name (default '{default}'):\")\n"
         "            if not ok:\n"
         "                return\n"
         "            self.current_child_name = (name.strip() if name and\n"
         "                                       name.strip() else default)\n"
         "        adir = self._pt_dir()\n"
         "        os.makedirs(adir, exist_ok=True)\n"
         "        self.log(f\"Colour Blob opened for '{self.current_child_name}'\")\n"
         "        dlg = ColourBlobWindow(self, adir, self._pt_region,\n"
         "                               self.current_child_name,\n"
         "                               grab_seq=lambda: cam_seq(self.app.camera))\n"
         "        dlg.exec()\n"
         "        self.log(\"Colour Blob: \" + dlg.summary())\n"
         "        self.matches = None\n"
         "        self._update_buttons()\n"
         "\n"
         "    # -- AI: all settings + calibration shots -------------------------------------\n"),
        ('METHOD_CB: " [colour blob]"}',
         '                tag = {METHOD_AI: " [AI]", METHOD_AIP: " [AI trained]"}.get(\n'
         '                    r.get("method"), "")\n',
         '                tag = {METHOD_AI: " [AI]", METHOD_AIP: " [AI trained]",\n'
         '                       METHOD_CB: " [colour blob]"}.get(\n'
         '                    r.get("method"), "")\n'
         '                if (r.get("summ") or {}).get("cb"):\n'
         '                    tag += "  " + r["summ"]["cb"].get("short", "")\n'),
        ('**({"area": m["area"]} if "area" in m else {})',
         '                        "angle": round(float(m.get("angle", 0.0)), 1)})\n',
         '                        "angle": round(float(m.get("angle", 0.0)), 1),\n'
         '                        **({"area": m["area"]} if "area" in m else {})})\n'),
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
    shutil.copy2(path, path + ".bak_color_blob")
    with open(path, "w", encoding="utf-8") as f:
        f.write(new)
    print(f"{name}: {done} change(s) made (backup: {name}.bak_color_blob)")
    return True


def main(folder=HERE):
    ok = True
    for fn, patches in PATCHES.items():
        p = os.path.join(folder, fn)
        if not os.path.isfile(p):
            print(f"{fn}: not found in {folder}")
            ok = False
            continue
        ok = patch_file(p, patches) and ok
    if not os.path.isdir(os.path.join(folder, "color_blob")):
        print("NOTE: the color_blob folder must be next to the program.")
    print("Done." if ok else "Some files were NOT changed - see above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else HERE))
