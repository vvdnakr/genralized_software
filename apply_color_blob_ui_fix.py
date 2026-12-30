"""
apply_color_blob_ui_fix.py  -  finishes the Colour blob feature on this PC.

The colour-blob patch could change vision_detect.py and ng_recovery.py, but
NOT ui_pyqt6_improved.py, because that file is newer (OCR / classification /
station patches moved the lines it looked for). So "Colour blob (area)" did
not appear in the menu. This fix makes the same screen changes, matched to
your current ui_pyqt6_improved.py.

    python apply_color_blob_ui_fix.py            (next to the program)
    python apply_color_blob_ui_fix.py --check    (only say what would change)

* Only ui_pyqt6_improved.py is touched. Backup ui_pyqt6_improved.py.bak_cb_ui.
* All or nothing: if one place does not match, nothing is written.
* Safe to run twice. Needs the color_blob folder next to the program.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# (marker already-present -> skip, old text found once, new text)
EDITS = [
    ('from vision_detect import METHOD_CB',
     'import ng_recovery as ngr       # NG recheck + Master/Template addition\n',
     'try:                    # Colour blob (color_blob/ + '
     'apply_color_blob_patch.py)\n'
     '    from vision_detect import METHOD_CB, cb_available\n'
     'except ImportError:     # vision_detect.py not patched yet\n'
     '    METHOD_CB = "color_blob"\n'
     '\n'
     '    def cb_available():\n'
     '        return False, ("Colour blob is not set up: run  python "\n'
     '                       "apply_color_blob_patch.py  next to the '
     'program.")\n'
     'import ng_recovery as ngr       # NG recheck + Master/Template '
     'addition\n'),

    ('addItem("Colour blob (area)", METHOD_CB)',
     '        self.cmb_method.addItem("Part train (deep learning)", '
     'METHOD_PT)\n',
     '        self.cmb_method.addItem("Part train (deep learning)", '
     'METHOD_PT)\n'
     '        self.cmb_method.addItem("Colour blob (area)", METHOD_CB)\n'),

    ('Colour blob: glue / sealant',
     '            "them and a detection / segmentation model is trained.")\n',
     '            "them and a detection / segmentation model is trained."\n'
     '            "\\nColour blob: glue / sealant / paint found by its "\n'
     '            "colour, taught with 4-6 marked shots; the area of every "\n'
     '            "blob is checked.")\n'),

    ('self.btn_cb_open = styled_btn(',
     '        for wdg in (self.btn_pt_open, self.lbl_pt):\n'
     '            self._tune_rows.append((wdg, wdg, METHOD_PT))\n',
     '        for wdg in (self.btn_pt_open, self.lbl_pt):\n'
     '            self._tune_rows.append((wdg, wdg, METHOD_PT))\n'
     '        # Colour blob: shots -> marks -> colour model -> area rules\n'
     '        self.btn_cb_open = styled_btn(sec3, "Open Colour Blob",\n'
     '                                      self.open_color_blob,\n'
     '                                      color="#0ea5a4")\n'
     '        self.btn_cb_open.setToolTip(\n'
     '            "Shots of the area, mark the blobs, train, area limits, "\n'
     '            "test - all in one window.")\n'
     '        self.lbl_cb = QLabel("")\n'
     '        self.lbl_cb.setWordWrap(True)\n'
     '        self.lbl_cb.setStyleSheet("color: #c8c8d0; font-size: 8pt;")\n'
     '        s3.addWidget(self.btn_cb_open, r0 + 11, 0, 1, 2)\n'
     '        s3.addWidget(self.lbl_cb, r0 + 12, 0, 1, 2)\n'
     '        for wdg in (self.btn_cb_open, self.lbl_cb):\n'
     '            self._tune_rows.append((wdg, wdg, METHOD_CB))\n'),

    ('METHOD_AIP, METHOD_PT, METHOD_CB)',
     '        if m in (METHOD_AI, METHOD_AIP, METHOD_PT):\n'
     '            ok, why = (ai_available() if m == METHOD_AI else\n'
     '                       aip_available() if m == METHOD_AIP else\n'
     '                       pt_available())\n',
     '        if m in (METHOD_AI, METHOD_AIP, METHOD_PT, METHOD_CB):\n'
     '            ok, why = (ai_available() if m == METHOD_AI else\n'
     '                       aip_available() if m == METHOD_AIP else\n'
     '                       cb_available() if m == METHOD_CB else\n'
     '                       pt_available())\n'),

    ('"COLOUR BLOB NOT INSTALLED"\n'
     '                             if m == METHOD_CB else',
     '                             if m == METHOD_AIP else\n'
     '                             "PART TRAIN NOT INSTALLED", why)\n',
     '                             if m == METHOD_AIP else\n'
     '                             "COLOUR BLOB NOT INSTALLED"\n'
     '                             if m == METHOD_CB else\n'
     '                             "PART TRAIN NOT INSTALLED", why)\n'),

    ('pt = self._method() in (METHOD_PT, METHOD_CB) or ocr or cls',
     '        pt = self._method() == METHOD_PT or ocr or cls\n',
     '        pt = self._method() in (METHOD_PT, METHOD_CB) or ocr or cls\n'),

    ('if not pt else self._model_trained())',
     '            len(self.template_list) > 0 if not pt else '
     'self._pt_trained())\n',
     '            len(self.template_list) > 0 if not pt else '
     'self._model_trained())\n'),

    ('    def _cb_trained(self):',
     '    def _pt_trained(self):\n',
     '    def _cb_trained(self):\n'
     '        d = self._pt_dir()\n'
     '        if not d:\n'
     '            return False\n'
     '        try:\n'
     '            from color_blob.infer import is_trained\n'
     '            return is_trained(d)\n'
     '        except Exception:\n'
     '            return False\n'
     '\n'
     '    def _model_trained(self):\n'
     '        """Part Train / Colour blob: the area\'s own trained model."""\n'
     '        return (self._cb_trained() if self._method() == METHOD_CB\n'
     '                else self._pt_trained())\n'
     '\n'
     '    def _show_cb(self):\n'
     '        d = self._pt_dir()\n'
     '        if self.reg is None:\n'
     '            txt = "Draw and confirm the area first."\n'
     '        elif not d or not os.path.isdir(os.path.join(d, '
     '"color_blob")):\n'
     '            txt = ("Not started. Open Colour Blob: take 4-6 shots, "\n'
     '                   "mark the blobs, train.")\n'
     '        else:\n'
     '            try:\n'
     '                from color_blob.infer import summary_of\n'
     '                txt = summary_of(d)\n'
     '            except Exception as e:\n'
     '                txt = f"Colour blob data cannot be read ({e})"\n'
     '        self.lbl_cb.setText(txt)\n'
     '        self.btn_cb_open.setEnabled(self.reg is not None and '
     'not self.busy)\n'
     '\n'
     '    def open_color_blob(self):\n'
     '        if self.reg is None or self.busy:\n'
     '            return\n'
     '        try:\n'
     '            from color_blob.window import ColourBlobWindow\n'
     '        except Exception as e:\n'
     '            Message.error(self, "COLOUR BLOB NOT INSTALLED",\n'
     '                          f"{type(e).__name__}: {e}")\n'
     '            return\n'
     '        if self.current_child_name is None:\n'
     '            default = self._free_area_name()\n'
     '            name, ok = QInputDialog.getText(\n'
     '                self, "Area name", "Colour Blob keeps its pictures "\n'
     '                f"with the area. Area name (default \'{default}\'):")\n'
     '            if not ok:\n'
     '                return\n'
     '            self.current_child_name = (name.strip() if name and\n'
     '                                       name.strip() else default)\n'
     '        adir = self._pt_dir()\n'
     '        os.makedirs(adir, exist_ok=True)\n'
     '        self.log(f"Colour Blob opened for \'{self.current_child_name}'
     '\'")\n'
     '        dlg = ColourBlobWindow(self, adir, self._pt_region,\n'
     '                               self.current_child_name,\n'
     '                               grab_seq=lambda: '
     'cam_seq(self.app.camera))\n'
     '        dlg.exec()\n'
     '        self.log("Colour Blob: " + dlg.summary())\n'
     '        self.matches = None\n'
     '        self._update_buttons()\n'
     '\n'
     '    def _pt_trained(self):\n'),

    ('            self._show_cb()',
     '        if hasattr(self, "lbl_pt"):\n'
     '            self._show_pt()\n',
     '        if hasattr(self, "lbl_pt"):\n'
     '            self._show_pt()\n'
     '        if hasattr(self, "lbl_cb"):\n'
     '            self._show_cb()\n'),

    ('        pt = self._method() in (METHOD_PT, METHOD_CB)\n'
     '        ocr = self._method() == METHOD_OCR            # OCR\n',
     '        pt = self._method() == METHOD_PT\n'
     '        ocr = self._method() == METHOD_OCR            # OCR\n',
     '        pt = self._method() in (METHOD_PT, METHOD_CB)\n'
     '        ocr = self._method() == METHOD_OCR            # OCR\n'),

    ('                not self._model_trained())):',
     '                not self._pt_trained())):\n',
     '                not self._model_trained())):\n'),

    ('cfg["method"] in (METHOD_PT,',
     '                area_dir=(self._pt_dir() if cfg["method"] == '
     'METHOD_PT\n',
     '                area_dir=(self._pt_dir() if cfg["method"] in '
     '(METHOD_PT,\n'
     '                                                              '
     'METHOD_CB)\n'),

    ('METHOD_CB: "Colour blob"}.get(',
     '                     METHOD_CLS: "Classification"}.get(\n',
     '                     METHOD_CLS: "Classification",\n'
     '                     METHOD_CB: "Colour blob"}.get(\n'),

    ('Colour Blob is not trained yet',
     '        if self._method() == METHOD_PT and not self._pt_trained():\n'
     '            Message.warn(self, "Part Train is not trained yet",\n',
     '        if self._method() == METHOD_CB and not self._cb_trained():\n'
     '            Message.warn(self, "Colour Blob is not trained yet",\n'
     '                         "Open Colour Blob, mark the blobs in the "\n'
     '                         "shots and train, then Test Detect and Save "\n'
     '                         "Area.")\n'
     '            return\n'
     '        if self._method() == METHOD_PT and not self._pt_trained():\n'
     '            Message.warn(self, "Part Train is not trained yet",\n'),

    ('METHOD_PT, METHOD_CB, METHOD_OCR,',
     '        pt = self._method() in (METHOD_PT, METHOD_OCR,  # no template\n'
     '                                METHOD_CLS)\n',
     '        pt = self._method() in (METHOD_PT, METHOD_CB, METHOD_OCR,'
     '  # no templ.\n'
     '                                METHOD_CLS)\n'),
]


def main(argv):
    base = next((a for a in argv[1:] if not a.startswith("--")), HERE)
    path = os.path.join(base, "ui_pyqt6_improved.py")
    if not os.path.isfile(path):
        print("ui_pyqt6_improved.py not found next to this script.")
        return 1
    with open(path, encoding="utf-8") as f:
        src = f.read()
    todo, done, bad = src, 0, []
    for marker, old, new in EDITS:
        if marker in todo:
            continue                       # already done
        if todo.count(old) != 1:
            bad.append(f"{todo.count(old)}x: {old.strip().splitlines()[0][:66]}")
            continue
        todo = todo.replace(old, new, 1)
        done += 1
    if bad:
        print("NOT changed - these places did not match exactly:")
        for b in bad:
            print("   ", b)
        print("Nothing was written. Send this output and your "
              "ui_pyqt6_improved.py back.")
        return 2
    try:
        compile(todo, path, "exec")
    except SyntaxError as e:
        print(f"Stopped: the result would not compile ({e}). Nothing "
              "written.")
        return 2
    if done == 0:
        print("Already done - 'Colour blob (area)' is in the menu.")
    elif "--check" in argv:
        print(f"OK - {done} change(s) would be made.")
    else:
        shutil.copy2(path, path + ".bak_cb_ui")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            f.write(todo)
        os.replace(path + ".tmp", path)
        print(f"OK - {done} change(s) made (backup ui_pyqt6_improved.py"
              ".bak_cb_ui). Start the program again.")
    if not os.path.isdir(os.path.join(base, "color_blob")):
        print("NOTE: the color_blob folder must be next to the program.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
