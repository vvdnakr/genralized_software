"""
apply_defect_patch.py  -  adds the area method "Defect detection" to Vision
Suite.

    python apply_defect_patch.py            (next to ui_pyqt6_improved.py)
    python apply_defect_patch.py --check    (only say what would change)

Changes ui_pyqt6_improved.py, ng_recovery.py and cycle_rules.py.  Each file is
changed completely or not at all, with a backup (*.bak_defect).  Safe to run
twice.  Needs the OCR and Classification patches (already in your program).
Works with and without the Colour blob patch.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NEED = ("defect_area.py", "defect_detection/__init__.py",
        "defect_detection/wizard.py", "defect_weights/teacher_small.pth")

# (marker: already there -> skip, old text, new text, how often it must occur)
UI = [
    ("import defect_area",
     '    CLS_WHY = f"Classification not available: {_cls_e}"\n',
     '''    CLS_WHY = f"Classification not available: {_cls_e}"
METHOD_DD = "defect_detection"  # DD: learns good parts, finds defects
try:                            # DD (defect_area.py, defect_detection/)
    import defect_area
    DD_AVAILABLE, DD_WHY = defect_area.available()
    run_areas = defect_area.wrap_run_areas(run_areas, object_center)
    detect_area = defect_area.wrap_detect_area(detect_area)
except Exception as _dd_e:       # noqa: BLE001  # DD
    defect_area = None
    DD_AVAILABLE, DD_WHY = False, f"Defect detection not available: {_dd_e}"
''', 1),
    ("(METHOD_OCR, METHOD_CLS, METHOD_DD)",
     "(METHOD_OCR, METHOD_CLS)", "(METHOD_OCR, METHOD_CLS, METHOD_DD)", 5),
    ('METHOD_CLS, METHOD_DD):  # CLS, DD',
     'METHOD_CLS):  # CLS\n                    jobs.append(',
     'METHOD_CLS, METHOD_DD):  # CLS, DD\n                    jobs.append(',
     1),
    ("defect_area.warm(d, adir)",
     '''                    if d["config"].get("method") == METHOD_OCR:  # OCR
''',
     '''                    if d["config"].get("method") == METHOD_DD:  # DD
                        n += bool(defect_area and defect_area.warm(d, adir))
                        continue
                    if d["config"].get("method") == METHOD_OCR:  # OCR
''', 1),
    ("DD: score in the log",
     '''                if r.get("ocr"):                  # OCR: text in the log
''',
     '''                if r.get("dd"):                   # DD: score in the log
                    tag += "  " + defect_area.short_text(r["dd"])
                    if r["dd"]["why"]:
                        logs.append(f" {child_name:<12} DEFECT NG: "
                                    + "; ".join(r["dd"]["why"]))
                if r.get("ocr"):                  # OCR: text in the log
''', 1),
    ('["dd"] = dict(r["dd"])',
     '''                if r.get("ocr"):                  # OCR: text + client message
''',
     '''                if r.get("dd"):                   # DD
                    results[parent_name][child_name]["dd"] = dict(r["dd"])
                    if not r["dd"]["ok"]:
                        results[parent_name][child_name]["reason"] = \\
                            "; ".join(r["dd"]["why"])
                if r.get("ocr"):                  # OCR: text + client message
''', 1),
    ('r.get("cls") or r.get("dd") else',
     '+ ("" if r.get("ocr") or r.get("cls") else',
     '+ ("" if r.get("ocr") or r.get("cls") or r.get("dd") else', 1),
    ("defect_area.box_label(",
     '''                     if r.get("cls") else              # CLS
''',
     '''                     if r.get("cls") else              # CLS
                     defect_area.box_label(child_name, dict(r["dd"], ok=ok))
                     if r.get("dd") else               # DD
''', 1),
    ('"Defect detection" if res.get("dd") else',
     '''                        "Classification" if res.get("cls") else  # CLS
''',
     '''                        "Defect detection" if res.get("dd") else  # DD
                        "Classification" if res.get("cls") else  # CLS
''', 1),
    ('Then open Defect "',
     '''                        "why_not": ("Add a master or change the threshold "
''',
     '''                        "why_not": ("Really a good part? Then open Defect "
                                    "detection of the area: Recent NG -> "
                                    "'This is OK', train again"
                                    if res.get("dd") else         # DD
                                    "Add a master or change the threshold "
''', 1),
    ("addItem(defect_area.LABEL",
     '''        self.cmb_method.addItem("Classification (compare with master)",
                                METHOD_CLS)                         # CLS
''',
     '''        self.cmb_method.addItem("Classification (compare with master)",
                                METHOD_CLS)                         # CLS
        self.cmb_method.addItem(defect_area.LABEL if defect_area else
                                "Defect detection", METHOD_DD)      # DD
        self.cmb_method.setItemData(
            self.cmb_method.count() - 1,
            "Learns the look of GOOD parts only and marks everything that "
            "looks different (FeatCAE, PatchCore, EfficientAD). For parts "
            "that are almost fixed under the camera.",
            Qt.ItemDataRole.ToolTipRole)
''', 1),
    ("self.btn_dd = styled_btn(",
     '''            self._tune_rows.append((wdg, wdg, METHOD_CLS))
''',
     '''            self._tune_rows.append((wdg, wdg, METHOD_CLS))
        # DD: pictures of good parts -> train -> limit -> test
        self.btn_dd = styled_btn(sec3, "Open Defect detection",
                                 self.open_defect, color="#e11d48")
        self.lbl_dd = QLabel("")
        self.lbl_dd.setWordWrap(True)
        self.lbl_dd.setStyleSheet("color: #c8c8d0; font-size: 8pt;")
        s3.addWidget(self.btn_dd, r0 + 19, 0, 1, 2)
        s3.addWidget(self.lbl_dd, r0 + 20, 0, 1, 2)
        for wdg in (self.btn_dd, self.lbl_dd):
            self._tune_rows.append((wdg, wdg, METHOD_DD))
''', 1),
    ('"DEFECT DETECTION NOT INSTALLED", DD_WHY)\n            m =',
     '''        if m == METHOD_CLS and not CLS_AVAILABLE:     # CLS
''',
     '''        if m == METHOD_DD and not DD_AVAILABLE:       # DD
            self.cmb_method.blockSignals(True)
            self.cmb_method.setCurrentIndex(0)
            self.cmb_method.blockSignals(False)
            Message.warn(self, "DEFECT DETECTION NOT INSTALLED", DD_WHY)
            m = METHOD_NORMAL
        if m == METHOD_CLS and not CLS_AVAILABLE:     # CLS
''', 1),
    ("    def open_defect(self):",
     '''    # -- Classification ----------------------------------------------- # CLS
''',
     '''    # -- Defect detection --------------------------------------------- # DD
    def _dd_trained(self):
        return defect_area is not None and DD_AVAILABLE and \\
            defect_area.is_trained(self._pt_dir())

    def _show_dd(self):
        self.lbl_dd.setText(
            DD_WHY if defect_area is None or not DD_AVAILABLE else
            "Draw and confirm the area first." if self.reg is None else
            defect_area.summary(self._pt_dir()))
        self.btn_dd.setEnabled(DD_AVAILABLE and self.reg is not None
                               and not self.busy)

    def _dd_region(self):
        """The whole area now (a nested area moved with its object)."""
        if not (self.inside and self.inside.get("anchor")):
            return self._pt_region()
        img = self._ocr_region()
        w, h = [int(v) for v in self.reg[2:4]]
        return img if img is not None and img.shape[:2] == (h, w) else None

    def open_defect(self):
        if self.reg is None or self.busy or not DD_AVAILABLE:
            return
        try:
            from defect_detection.wizard import DefectWizard
        except Exception as e:                       # noqa: BLE001
            Message.error(self, "DEFECT DETECTION NOT INSTALLED",
                          f"{type(e).__name__}: {e}")
            return
        if self.current_child_name is None:
            default = self._free_area_name()
            name, ok = QInputDialog.getText(
                self, "Area name", "Defect detection keeps its pictures "
                f"with the area. Area name (default '{default}'):")
            if not ok:
                return
            self.current_child_name = (name.strip() if name and name.strip()
                                       else default)
        adir = self._pt_dir()
        os.makedirs(adir, exist_ok=True)
        self.log(f"Defect detection opened for '{self.current_child_name}'")
        dlg = DefectWizard(self, adir, self._dd_region,
                           self.current_child_name,
                           grab_seq=lambda: cam_seq(self.app.camera))
        dlg.exec()
        self.log("Defect detection: " + dlg.summary())
        self.matches = None                 # test again
        self._update_buttons()

    # -- Classification ----------------------------------------------- # CLS
''', 1),
    ("pt = pt or dd",
     '''        self.btn_add_tmpl.setEnabled(
            self.reg is not None and not tmpl_mode and not pt)
''',
     '''        dd = self._method() == METHOD_DD              # DD: no template
        pt = pt or dd
        self.btn_add_tmpl.setEnabled(
            self.reg is not None and not tmpl_mode and not pt)
''', 1),
    ("self._dd_trained() if dd else",
     '''            True if ocr else                          # OCR
''',
     '''            True if ocr else                          # OCR
            self._dd_trained() if dd else             # DD
''', 1),
    ("            self._show_dd()",
     '''        if hasattr(self, "lbl_cls"):                 # CLS
''',
     '''        if hasattr(self, "lbl_dd"):                  # DD
            self._show_dd()
        if hasattr(self, "lbl_cls"):                 # CLS
''', 1),
    ("if dd and not self._dd_trained():",
     '''        if cls and self._cls_problem():
            return
''',
     '''        if cls and self._cls_problem():
            return
        dd = self._method() == METHOD_DD              # DD
        if dd and not self._dd_trained():
            return
''', 1),
    ("(not (ocr or cls or dd) and (", "(not (ocr or cls) and (",
     "(not (ocr or cls or dd) and (", 1),
    ('cfg["_dd_dir"] = self._pt_dir()',
     '''            matches, output, mask = detect_area(
                region, self.template_list, cfg, config=None,
''',
     '''            if cfg["method"] == METHOD_DD:              # DD
                cfg["_dd_dir"] = self._pt_dir()
            matches, output, mask = detect_area(
                region, self.template_list, cfg, config=None,
''', 1),
    ("defect_area.short_text(matches.dd)",
     '''            if getattr(matches, "ocr", None):    # OCR: text in the message
''',
     '''            if getattr(matches, "dd", None):     # DD: verdict
                note += "  " + defect_area.short_text(matches.dd) + (
                    "  OK" if matches.dd["ok"] else
                    "  NG: " + "; ".join(matches.dd["why"]))
            if getattr(matches, "ocr", None):    # OCR: text in the message
''', 1),
    ('METHOD_DD: "Defect detection",',
     'METHOD_PT: "Part Train", METHOD_OCR: "OCR",\n',
     'METHOD_PT: "Part Train", METHOD_OCR: "OCR",\n'
     '                     METHOD_DD: "Defect detection",\n', 1),
    ('msg = f"Checked:{note}"',
     '            msg = f"Detected: {len(matches)}{note}"\n',
     '            msg = f"Detected: {len(matches)}{note}"\n'
     '            ttl = f"TEST — {len(matches)} match(es)"\n'
     '            if getattr(matches, "dd", None):     # DD\n'
     '                msg = f"Checked:{note}"\n'
     '                ttl = "TEST — " + ("OK" if matches.dd["ok"] else "NG")\n',
     1),
    ("                                    ttl,\n",
     '                                    f"TEST — {len(matches)} match(es)",\n',
     "                                    ttl,\n", 1),
    ("pt = pt or self._method() == METHOD_DD",
     '''        if self.reg is None or self.matches is None or (
''',
     '''        pt = pt or self._method() == METHOD_DD       # DD: no template
        if self.reg is None or self.matches is None or (
''', 1),
]

NGR = [
    ('"defect_detection": "Defect detection"',
     "MIN_TEMPLATE_PX = 8\n",
     'TECHNIQUE_LABEL.update({"defect_detection": "Defect detection"})\n'
     'SIMPLE_TECH.update({"defect_detection": '
     '"Defect check (trained on good parts)"})\n'
     "MIN_TEMPLATE_PX = 8\n", 1),
    ('if method == "defect_detection":',
     '''    if method == METHOD_AIP:
        return ["master", "template"]          # master = recommended
''',
     '''    if method == "defect_detection":
        return []        # improved in its window (Recent NG -> train again)
    if method == METHOD_AIP:
        return ["master", "template"]          # master = recommended
''', 1),
]

CR = [
    ("_area_values_before_dd",
     "class _Parts(dict):\n",
     '''_area_values_before_dd = area_values


def area_values(res):                                              # DD
    """+ <area>.defect (score in % of the limit, 100 = at the limit) and
    <area>.defects (number of defect places)"""
    v = _area_values_before_dd(res)
    dd = (res or {}).get("dd")
    dd = dd if isinstance(dd, dict) else {}
    v["defect"] = float(dd.get("percent") or 0.0)
    v["defects"] = int(dd.get("defects") or 0)
    return v


class _Parts(dict):
''', 1),
    ('AREA_FIELDS += ("defect", "defects")',
     "class RuleError(Exception):\n",
     'AREA_FIELDS += ("defect", "defects")                         # DD\n\n\n'
     "class RuleError(Exception):\n", 1),
]


def patch(base, name, edits, check):
    path = os.path.join(base, name)
    if not os.path.isfile(path):
        print(f"{name}: not found - skipped")
        return False
    with open(path, encoding="utf-8", newline="") as f:
        raw = f.read()
    crlf = "\r\n" in raw
    src = raw.replace("\r\n", "\n")
    todo, n, bad = src, 0, []
    for marker, old, new, count in edits:
        if marker in todo:
            continue
        if todo.count(old) != count:
            bad.append(f"found {todo.count(old)}x instead of {count}x: "
                       + old.strip().splitlines()[0][:70])
            continue
        todo = todo.replace(old, new)
        n += 1
    if bad:
        print(f"{name}: NOT changed - these places are different in your "
              "file:")
        for b in bad:
            print("    " + b)
        return False
    try:
        compile(todo, path, "exec")
    except SyntaxError as e:
        print(f"{name}: NOT changed - the result would not run ({e})")
        return False
    if not n:
        print(f"{name}: already done")
    elif check:
        print(f"{name}: OK, {n} change(s) would be made")
    else:
        if not os.path.exists(path + ".bak_defect"):
            shutil.copy2(path, path + ".bak_defect")
        with open(path + ".tmp", "w", encoding="utf-8", newline="") as f:
            f.write(todo.replace("\n", "\r\n") if crlf else todo)
        os.replace(path + ".tmp", path)
        print(f"{name}: {n} change(s) made (backup {name}.bak_defect)")
    return True


def main(argv):
    base = next((a for a in argv[1:] if not a.startswith("--")), HERE)
    check = "--check" in argv
    miss = [f for f in NEED if not os.path.isfile(os.path.join(base, f))]
    if miss:
        print("Copy these next to ui_pyqt6_improved.py first: "
              + ", ".join(miss))
        return 1
    good = [patch(base, n, e, check) for n, e in (
        ("ui_pyqt6_improved.py", UI), ("ng_recovery.py", NGR),
        ("cycle_rules.py", CR))]
    if all(good):
        print("Would work - run again without --check." if check else
              'Done. Start the program again: "Defect detection" is in '
              '"How to find it".')
        return 0
    print("Something did not match. Send this text and the named file(s).")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
