"""
apply_part_train_patch.py  -  adds the "Part train" method to
vision_detect.py and ng_recovery.py (next to this file).

    python apply_part_train_patch.py

* Safe to run twice: a change already made is skipped.
* A backup of every changed file is written first (<file>.bak_part_train).
* If an expected line is not found (the file was changed by hand), NOTHING is
  written to that file and the line is reported.

What it changes
  vision_detect.py
    - METHOD_PT = "part_train"
    - pt_available(), detect_pt()  (uses part_train/infer.py)
    - detect_area(): a "part_train" area runs detect_pt()
    - run_areas(): a "part_train" area gets its folder (for its model), and
      its OK also needs its OK / NG rule (which parts must / must not be
      found - part_train/rules.py, set in scene step 3)
  ng_recovery.py
    - a plain name for the technique
    - no "add master / template" for a Part Train area (it is improved by
      training again, not by adding templates)
    - the NG reason of an area whose OK / NG rule failed, in plain words
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

PATCHES = {
    "vision_detect.py": [
        # (marker that shows it is done, anchor text, replacement text)
        ('METHOD_PT = "part_train"',
         'METHOD_AIP = "aip"            # AI image processing (ai_processing.py)\n',
         'METHOD_AIP = "aip"            # AI image processing (ai_processing.py)\n'
         'METHOD_PT = "part_train"      # Part Train (part_train/, deep learning)\n'),
        ("def detect_pt(",
         "def detect_area(image, templates, cfg, config=None, name=None, key=None,\n",
         "def pt_available():\n"
         "    \"\"\"(ok, reason).  Part Train needs the part_train folder.\"\"\"\n"
         "    try:\n"
         "        import part_train  # noqa: F401\n"
         "        return True, \"\"\n"
         "    except Exception as e:\n"
         "        return False, (\"Part Train is not installed on this PC \"\n"
         "                       f\"({type(e).__name__}: {e}).  Needed: the \"\n"
         "                       \"part_train folder next to the program.\")\n"
         "\n"
         "\n"
         "def detect_pt(image, cfg, area_dir=None):\n"
         "    \"\"\"Part Train (trained deep-learning model of the area).\n"
         "    Same return shape as the other methods: (matches, output, mask).\"\"\"\n"
         "    ok, why = pt_available()\n"
         "    if not ok:\n"
         "        raise RuntimeError(why)\n"
         "    from part_train import infer\n"
         "    return infer.detect(image, cfg, area_dir)\n"
         "\n"
         "\n"
         "def detect_area(image, templates, cfg, config=None, name=None, key=None,\n"),
        ("== METHOD_PT:\n        return detect_pt(",
         '    """Run the method chosen for this area.  cfg = the area\'s settings."""\n',
         '    """Run the method chosen for this area.  cfg = the area\'s settings."""\n'
         '    if str(cfg.get("method", METHOD_NORMAL)) == METHOD_PT:\n'
         '        return detect_pt(image, cfg, area_dir)\n'),
        ("meth == METHOD_PT:\n                adir = area_dir(n)",
         "            if area_dir is not None and meth == METHOD_AIP:\n"
         "                adir = area_dir(n)\n"
         "                masters = _masters_for(adir)\n",
         "            if area_dir is not None and meth == METHOD_AIP:\n"
         "                adir = area_dir(n)\n"
         "                masters = _masters_for(adir)\n"
         "            if area_dir is not None and meth == METHOD_PT:\n"
         "                adir = area_dir(n)\n"),
        # OK / NG rule of a Part Train area (which parts must / must not be
        # there - part_train/rules.py)
        ("def pt_judge(",
         "def detect_area(image, templates, cfg, config=None, name=None, key=None,\n",
         "def pt_judge(ok, summ, matches, cfg, area_dir=None):\n"
         "    \"\"\"Part Train: the area's OK combined with its OK / NG rule (which\n"
         "    parts must / must not be found).  summ gets \"pt_rule\".\"\"\"\n"
         "    try:\n"
         "        from part_train import rules as _ptr\n"
         "    except Exception:\n"
         "        return ok, summ\n"
         "    return _ptr.judge_into(ok, summ, matches, cfg, area_dir)\n"
         "\n"
         "\n"
         "def detect_area(image, templates, cfg, config=None, name=None, key=None,\n"),
        ("ok, summ = pt_judge(ok, summ, matches, cfg, adir)",
         "        res.update(matches=matches, output=output, mask=mask, ok=ok,\n",
         "        if cfg.get(\"method\") == METHOD_PT and cfg.get(\"pt_rule\"):\n"
         "            ok, summ = pt_judge(ok, summ, matches, cfg, adir)\n"
         "        res.update(matches=matches, output=output, mask=mask, ok=ok,\n"),
    ],
    "ng_recovery.py": [
        ('"part_train": "Part Train (deep learning)"',
         '                   METHOD_NORMAL: "Template matching"}\n',
         '                   METHOD_NORMAL: "Template matching",\n'
         '                   "part_train": "Part Train (deep learning)"}\n'),
        ('"part_train": "AI part finder (trained',
         '               METHOD_NORMAL: "Picture matching (template)"}\n',
         '               METHOD_NORMAL: "Picture matching (template)",\n'
         '               "part_train": "AI part finder (trained on your parts)"}\n'),
        ('if method == "part_train":',
         '    method = (cfg or {}).get("method", METHOD_NORMAL)\n'
         '    if method == METHOD_AIP:\n',
         '    method = (cfg or {}).get("method", METHOD_NORMAL)\n'
         '    if method == "part_train":\n'
         '        return []        # improved by training again, not templates\n'
         '    if method == METHOD_AIP:\n'),
        ('kind="parts"',
         '    if d.get("scene_rel"):\n',
         '    ptr = summ.get("pt_rule") or {}\n'
         '    if ptr.get("text") and not ptr.get("ok", True):    # Part Train\n'
         '        out.update(kind="parts", text=(\n'
         '            "The OK / NG rule of this area said NG: "\n'
         '            + "; ".join(ptr["text"]) + ".  If the part is good, check "\n'
         '            "the rule (scene step 3, \'OK / NG rule\') or train the "\n'
         '            "model with more pictures of these parts."))\n'
         '        return out\n'
         '    if d.get("scene_rel"):\n'),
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
    shutil.copy2(path, path + ".bak_part_train")
    with open(path, "w", encoding="utf-8") as f:
        f.write(new)
    print(f"{name}: {done} change(s) made (backup: {name}.bak_part_train)")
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
    if not os.path.isdir(os.path.join(folder, "part_train")):
        print("NOTE: the part_train folder must be next to the program.")
    print("Done." if ok else "Some files were NOT changed - see above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else HERE))