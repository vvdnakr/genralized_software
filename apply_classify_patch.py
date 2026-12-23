"""
apply_classify_patch.py  -  adds CLASSIFICATION areas to Vision Suite.

    python apply_classify_patch.py            (next to ui_pyqt6_improved.py)
    python apply_classify_patch.py --check    (only says what would change)

Needs the OCR patch to be in already.  Changes ui_pyqt6_improved.py,
vision_detect.py, cycle_rules.py and cycle_rules_ui.py.  All files are
checked first: if one does not fit, nothing is written.  A backup
<file>.bak_cls is written once; running it again changes nothing.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

VD = [
    ("method", 'METHOD_PT = "part_train"      # Part Train (part_train/, deep learning)\n',
     'METHOD_PT = "part_train"      # Part Train (part_train/, deep learning)\n'
     'METHOD_CLS = "classify"       # Classification (classify_area.py)\n'),
    ("detect", '    """Run the method chosen for this area.  cfg = the area\'s settings."""\n',
     '    """Run the method chosen for this area.  cfg = the area\'s settings."""\n'
     '    if str(cfg.get("method", METHOD_NORMAL)) == METHOD_CLS:\n'
     '        try:\n'
     '            import classify_area\n'
     '        except ImportError as e:\n'
     '            raise RuntimeError(f"classification not installed: {e}") from e\n'
     '        return classify_area.detect(image, cfg, masters, area_dir)\n'),
    ("run", '            if area_dir is not None and meth == METHOD_CB:\n'
     '                adir = area_dir(n)\n',
     '            if meth == METHOD_CLS:        # its masters: <area>/cls\n'
     '                adir = area_dir(n) if area_dir is not None else None\n'
     '                cfg = dict(cfg, _cut=(None if (x0, y0, x1, y1) == (\n'
     '                    x, y, x + w, y + h) else (x0 - x, y0 - y, w, h)))\n'
     '            if area_dir is not None and meth == METHOD_CB:\n'
     '                adir = area_dir(n)\n'),
    ("judge", '        if cfg.get("method") == METHOD_CB:    # blob rules decide too\n',
     '        if meth == METHOD_CLS:         # the look decides, not the place\n'
     '            import classify_area\n'
     '            ok, pins, summ = classify_area.judge(matches)\n'
     '            res["cls"] = matches.cls\n'
     '            res["reason"] = "; ".join(matches.cls["why"])\n'
     '        if cfg.get("method") == METHOD_CB:    # blob rules decide too\n'),
    ("relation", '        if mode in (POS_RELATION, POS_BOTH) and cfg.get("matches"):\n',
     '        if mode in (POS_RELATION, POS_BOTH) and cfg.get("matches") and \\\n'
     '                meth != METHOD_CLS:\n'),
    ("warm", '    if meth != METHOD_AI or not ai_available()[0]:\n        return False\n    speed',
     '    if meth == METHOD_CLS:\n'
     '        import classify_area\n'
     '        return classify_area.warm(cfg, area_dir)\n'
     '    if meth != METHOD_AI or not ai_available()[0]:\n        return False\n    speed'),
]

UI = [
    ("imports", 'from two_point import (\n    ParentModelManager,\n',
     'METHOD_CLS = "classify"         # CLS: compare with master objects\n'
     'try:                            # CLS (classify_area.py ...)\n'
     '    import classify_area\n'
     '    import classify_ui\n'
     '    CLS_AVAILABLE, CLS_WHY = classify_area.ce.available()\n'
     'except Exception as _cls_e:       # noqa: BLE001\n'
     '    classify_area = classify_ui = None\n'
     '    CLS_AVAILABLE = False\n'
     '    CLS_WHY = f"Classification not available: {_cls_e}"\n'
     'from two_point import (\n    ParentModelManager,\n'),
    ("warm", '                                                 METHOD_OCR):  # OCR\n',
     '                                                 METHOD_OCR,  # OCR\n'
     '                                                 METHOD_CLS):  # CLS\n'),
    ("geo", '                    if r.get("method") == METHOD_OCR:   # OCR: no pins\n',
     '                    if r.get("method") in (METHOD_OCR, METHOD_CLS):  # no pins\n'),
    ("log", '                if r.get("ocr"):                  # OCR: text in the log\n',
     '                if r.get("cls"):                  # CLS: name + likeness\n'
     '                    tag += "  " + classify_area.short_text(r["cls"])\n'
     '                    if r["cls"]["why"]:\n'
     '                        logs.append(f" {child_name:<12} CLASS NG: "\n'
     '                                    + "; ".join(r["cls"]["why"]))\n'
     '                if r.get("ocr"):                  # OCR: text in the log\n'),
    ("log line", '                                + ("" if r.get("ocr") else  # OCR\n',
     '                                + ("" if r.get("ocr") or r.get("cls") else\n'),
    ("entry", '                if r.get("ocr"):                  # OCR: text + client message\n',
     '                if r.get("cls"):                  # CLS\n'
     '                    results[parent_name][child_name]["cls"] = dict(r["cls"])\n'
     '                    if not r["cls"]["ok"]:\n'
     '                        results[parent_name][child_name]["reason"] = \\\n'
     '                            "; ".join(r["cls"]["why"])\n'
     '                if r.get("ocr"):                  # OCR: text + client message\n'),
    ("label", '                     if r.get("ocr") else              # OCR\n',
     '                     if r.get("ocr") else              # OCR\n'
     '                     classify_area.box_label(child_name,\n'
     '                                             dict(r["cls"], ok=ok))\n'
     '                     if r.get("cls") else              # CLS\n'),
    ("ngr", '        if method == METHOD_OCR:          # OCR: no master / template\n',
     '        if method in (METHOD_OCR, METHOD_CLS):  # no master / template here\n'),
    ("ngr row", '                        "Text (OCR)" if res.get("ocr") else  # OCR\n',
     '                        "Classification" if res.get("cls") else  # CLS\n'
     '                        "Text (OCR)" if res.get("ocr") else  # OCR\n'),
    ("ngr why", '                        "why_not": ("Change the OCR settings of the "\n',
     '                        "why_not": ("Add a master or change the threshold "\n'
     '                                    "in the scene (Classification)"\n'
     '                                    if res.get("cls") else        # CLS\n'
     '                                    "Change the OCR settings of the "\n'),
    ("method item", '        self.cmb_method.addItem("Text reading (OCR)", METHOD_OCR)  # OCR\n',
     '        self.cmb_method.addItem("Text reading (OCR)", METHOD_OCR)  # OCR\n'
     '        self.cmb_method.addItem("Classification (compare with master)",\n'
     '                                METHOD_CLS)                         # CLS\n'),
    ("step3", '        self._ocr_cfg = ocr_area.area_defaults() if ocr_area else {}\n'
     '        clay2.addWidget(sec3)\n',
     '        self._ocr_cfg = ocr_area.area_defaults() if ocr_area else {}\n'
     '        # CLS: object, OK masters / NG objects, model, threshold\n'
     '        self.btn_cls = styled_btn(sec3, "Classification (object, masters, "\n'
     '                                  "model)", self.open_cls,\n'
     '                                  color="#8b5cf6")\n'
     '        self.btn_cls.setToolTip(\n'
     '            "Select the object and store it as an OK master (or as an NG "\n'
     '            "object), choose the model (ResNet, DINOv2 ...) and how "\n'
     '            "much alike the part must be.")\n'
     '        self.lbl_cls = QLabel("")\n'
     '        self.lbl_cls.setWordWrap(True)\n'
     '        self.lbl_cls.setStyleSheet("color: #c8c8d0; font-size: 8pt;")\n'
     '        s3.addWidget(self.btn_cls, r0 + 17, 0, 1, 2)\n'
     '        s3.addWidget(self.lbl_cls, r0 + 18, 0, 1, 2)\n'
     '        for wdg in (self.btn_cls, self.lbl_cls):\n'
     '            self._tune_rows.append((wdg, wdg, METHOD_CLS))\n'
     '        self._cls_cfg = classify_area.area_defaults() if classify_area \\\n'
     '            else {}\n'
     '        self._cls_masters = []\n'
     '        clay2.addWidget(sec3)\n'),
    ("method changed", '        if m == METHOD_OCR and self.mode == self.MODE_TEMPLATE:\n',
     '        if m == METHOD_CLS and not CLS_AVAILABLE:     # CLS\n'
     '            self.cmb_method.blockSignals(True)\n'
     '            self.cmb_method.setCurrentIndex(0)\n'
     '            self.cmb_method.blockSignals(False)\n'
     '            Message.warn(self, "CLASSIFICATION NOT INSTALLED", CLS_WHY)\n'
     '            m = METHOD_NORMAL\n'
     '        if m in (METHOD_OCR, METHOD_CLS) and \\\n'
     '                self.mode == self.MODE_TEMPLATE:\n'),
    ("rows", '            show = (kind == "both" and m != METHOD_OCR) or \\\n',
     '            show = (kind == "both" and\n'
     '                    m not in (METHOD_OCR, METHOD_CLS)) or \\\n'),
    ("form", '                "ocr": dict(getattr(self, "_ocr_cfg", {}) or {})}  # OCR\n',
     '                "ocr": dict(getattr(self, "_ocr_cfg", {}) or {}),  # OCR\n'
     '                "cls": dict(getattr(self, "_cls_cfg", {}) or {})}  # CLS\n'),
    ("nested start", '        self._fill_inside(self.inside)\n'
     '        self.log(f"--- Nested area inside \'{outer}\' object {obj} ---")\n',
     '        self._fill_inside(self.inside)\n'
     '        self.log(f"--- Nested area inside \'{outer}\' object {obj} ---")\n'
     '        if self._method() in (METHOD_OCR, METHOD_CLS):  # no template\n'
     '            self._set_status(f"Nested in \'{outer}\' object {obj}: choose "\n'
     '                             "how to find it, then open its settings in "\n'
     '                             "STEP 3")\n'
     '            self._update_buttons()\n'
     '            return\n'),
    ("buttons", '        pt = self._method() == METHOD_PT or ocr\n',
     '        cls = self._method() == METHOD_CLS            # CLS: no template\n'
     '        pt = self._method() == METHOD_PT or ocr or cls\n'),
    ("can test", '            True if ocr else                          # OCR\n',
     '            not self._cls_problem() if cls else       # CLS\n'
     '            True if ocr else                          # OCR\n'),
    ("nested button", '                not self.master_scene and not tmpl_mode and bool(\n'
     '                    self.template_list) and (self.matches is not None\n',
     '                not self.master_scene and not tmpl_mode and bool(\n'
     '                    self.template_list or cls) and (\n'
     '                                             self.matches is not None\n'),
    ("show", '        if hasattr(self, "lbl_ocr"):                 # OCR\n',
     '        if hasattr(self, "lbl_cls"):                 # CLS\n'
     '            self._show_cls()\n'
     '        if hasattr(self, "lbl_ocr"):                 # OCR\n'),
    ("test gate", '        if self.busy or self.reg is None or (not ocr and (\n',
     '        cls = self._method() == METHOD_CLS            # CLS\n'
     '        if cls and self._cls_problem():\n'
     '            return\n'
     '        if self.busy or self.reg is None or (not (ocr or cls) and (\n'),
    ("test masters", '            if aip and not masters:\n'
     '                raise RuntimeError("no master yet - add a template first")\n',
     '            if aip and not masters:\n'
     '                raise RuntimeError("no master yet - add a template first")\n'
     '            if cfg["method"] == METHOD_CLS:             # CLS\n'
     '                masters = list(self._cls_masters)\n'
     '                cfg["_cut"] = classify_area.cut_of(\n'
     '                    x, y, w, h, x0, y0, min(fw, x + w), min(fh, y + h))\n'),
    ("test note", '            if getattr(matches, "ocr", None):    # OCR: text in the message\n',
     '            if getattr(matches, "cls", None):    # CLS: verdict\n'
     '                output = classify_area.footer(output, matches.cls)\n'
     '                note += "  " + classify_area.short_text(matches.cls) + (\n'
     '                    "  OK" if matches.cls["ok"] else\n'
     '                    "  NG: " + "; ".join(matches.cls["why"]))\n'
     '            if getattr(matches, "ocr", None):    # OCR: text in the message\n'),
    ("test name", '                     METHOD_PT: "Part Train", METHOD_OCR: "OCR"}.get(\n',
     '                     METHOD_PT: "Part Train", METHOD_OCR: "OCR",\n'
     '                     METHOD_CLS: "Classification"}.get(\n'),
    ("save gate", '        pt = self._method() in (METHOD_PT, METHOD_OCR)  # OCR: no template\n',
     '        pt = self._method() in (METHOD_PT, METHOD_OCR,  # no template\n'
     '                                METHOD_CLS)\n'),
    ("save extra", '        extra["ocr"] = (dict(self._ocr_cfg)          # OCR settings\n',
     '        extra["cls"] = (dict(self._cls_cfg)          # CLS settings\n'
     '                        if extra["method"] == METHOD_CLS else None)\n'
     '        extra["ocr"] = (dict(self._ocr_cfg)          # OCR settings\n'),
    ("save masters", '        self._write_extra(self.current_child_name, extra)\n        try:\n',
     '        if classify_area is not None:                 # CLS: master objects\n'
     '            try:\n'
     '                classify_area.save_masters(\n'
     '                    self._area_dir(self.current_child_name),\n'
     '                    self._cls_masters if extra["method"] == METHOD_CLS\n'
     '                    else [])\n'
     '            except OSError as e:\n'
     '                Message.error(self, "Masters not saved", str(e))\n'
     '                return\n'
     '        self._write_extra(self.current_child_name, extra)\n        try:\n'),
    ("reset", '        if ocr_area is not None:                      # OCR: defaults\n',
     '        if classify_area is not None:                 # CLS: defaults\n'
     '            self._cls_cfg = classify_area.area_defaults()\n'
     '        self._cls_masters = []\n'
     '        if ocr_area is not None:                      # OCR: defaults\n'),
    ("open", '        if ocr_area is not None:                      # OCR settings\n',
     '        if classify_area is not None:                 # CLS settings\n'
     '            self._cls_cfg = classify_area.area_defaults(cfg.get("cls"))\n'
     '            try:\n'
     '                self._cls_masters = classify_area.load_masters(\n'
     '                    self._area_dir(name))\n'
     '            except RuntimeError as e:\n'
     '                self._cls_masters = []\n'
     '                Message.error(self, "Masters not loaded", str(e))\n'
     '        if ocr_area is not None:                      # OCR settings\n'),
    ("methods", '    # -- Text reading (OCR) ------------------------------------------- # OCR\n',
     '    # -- Classification ----------------------------------------------- # CLS\n'
     '    def _cls_problem(self):\n'
     '        """Why the area cannot be tested yet, or \'\'."""\n'
     '        if classify_area is None or not CLS_AVAILABLE:\n'
     '            return CLS_WHY\n'
     '        if self.reg is None:\n'
     '            return "Draw and confirm the area first."\n'
     '        return classify_area.problem(self._cls_cfg, self._cls_masters,\n'
     '                                     self.reg[2:4])\n'
     '\n'
     '    def _show_cls(self):\n'
     '        why = self._cls_problem()\n'
     '        self.lbl_cls.setText(\n'
     '            why or classify_area.summary(self._cls_cfg, self._cls_masters))\n'
     '        self.btn_cls.setEnabled(CLS_AVAILABLE and self.reg is not None\n'
     '                                and not self.busy)\n'
     '\n'
     '    def _cls_region(self):\n'
     '        """The area now, always at its full size (as a run sees it)."""\n'
     '        img = self._ocr_region()\n'
     '        w, h = [int(v) for v in self.reg[2:4]]\n'
     '        if img is not None and img.shape[:2] != (h, w):\n'
     '            raise RuntimeError("the area is partly outside the picture")\n'
     '        return img\n'
     '\n'
     '    def open_cls(self):\n'
     '        if classify_ui is None or self.busy or self.reg is None:\n'
     '            return\n'
     '        dlg = classify_ui.ClassifyDialog(\n'
     '            self, sys.modules[__name__], self._cls_cfg, self._cls_masters,\n'
     '            grab=self._cls_region,\n'
     '            title=f"{self.parent_name} / "\n'
     '                  f"{self.current_child_name or self._free_area_name()}")\n'
     '        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.result_cfg:\n'
     '            self._cls_cfg = dlg.result_cfg\n'
     '            self._cls_masters = dlg.result_masters\n'
     '            self.matches = None          # test again with the new settings\n'
     '            self._set_status("Classification changed - Test Detect, then "\n'
     '                             "Save Area")\n'
     '        self._update_buttons()\n'
     '\n'
     '    # -- Text reading (OCR) ------------------------------------------- # OCR\n'),
]

CR = [
    ("fields", '               "qr", "text", "conf", "lines", "chars", "date")  # OCR\n',
     '               "qr", "text", "conf", "lines", "chars", "date",  # OCR\n'
     '               "label", "sim", "ngsim")  # CLS\n'),
    ("values", '    return {"text": otext, "conf": float(oc.get("conf") or 0.0),\n',
     '    cl = res.get("cls") if isinstance(res.get("cls"), dict) else {}  # CLS\n'
     '    return {"label": str(cl.get("label") or ""),\n'
     '            "sim": float(cl.get("sim") or 0.0),\n'
     '            "ngsim": float(cl.get("ngsim") or 0.0),\n'
     '            "text": otext, "conf": float(oc.get("conf") or 0.0),\n'),
    ("doc", '    <area>.text .conf .lines .chars .date   (OCR areas)       # OCR\n',
     '    <area>.text .conf .lines .chars .date   (OCR areas)       # OCR\n'
     '    <area>.label .sim .ngsim   (classification: name, 0..1)   # CLS\n'),
]

CRUI = [
    ("hint", '            ".parts.<name> .blobs .text (OCR), other areas, earlier "\n',
     '            ".parts.<name> .blobs .text (OCR) .label .sim (class), "\n'
     '            "other areas, earlier "\n'),
]

FILES = [("ui_pyqt6_improved.py", UI), ("vision_detect.py", VD),
         ("cycle_rules.py", CR), ("cycle_rules_ui.py", CRUI)]
NEED = ("classify_engine.py", "classify_area.py", "classify_ui.py")


def plan(path, edits):
    """-> (new text, names to change, problems)"""
    with open(path, encoding="utf-8", newline="") as f:
        src = f.read()
    crlf = "\r\n" in src
    src = src.replace("\r\n", "\n")
    todo, bad = [], []
    for name, old, new in edits:
        if new in src:
            continue
        n = src.count(old)
        if n != 1:
            bad.append(f"{name}: its place was found {n} times")
            continue
        src = src.replace(old, new, 1)
        todo.append(name)
    if todo and not bad:
        try:
            compile(src, path, "exec")       # never write broken code
        except SyntaxError as e:
            bad.append(f"the changed file would not run: {e}")
    return src.replace("\n", "\r\n") if crlf else src, todo, bad


def main(argv):
    check = "--check" in argv
    base = next((a for a in argv[1:] if not a.startswith("--")), HERE)
    for need in NEED + tuple(f for f, _ in FILES):
        if not os.path.isfile(os.path.join(base, need)):
            print(f"MISSING {need} next to the program - nothing changed")
            return 1
    plans = [(f, *plan(os.path.join(base, f), e)) for f, e in FILES]
    for f, _s, todo, bad in plans:
        print(f"{f}: " + ("DOES NOT FIT" if bad else
                          f"{len(todo)} change(s)" if todo else
                          "already done"))
        for b in bad:
            print("   ", b)
    if any(p[3] for p in plans):
        print("Nothing was changed.")
        return 2
    if check:
        return 0
    for f, src, todo, _bad in plans:
        if not todo:
            continue
        path = os.path.join(base, f)
        if not os.path.exists(path + ".bak_cls"):
            shutil.copy2(path, path + ".bak_cls")
        with open(path + ".tmp", "w", encoding="utf-8", newline="") as fh:
            fh.write(src)
        os.replace(path + ".tmp", path)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
