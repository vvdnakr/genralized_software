"""
apply_remote_patch.py  -  adds Remote access to Vision Suite.

    python apply_remote_patch.py            (next to ui_pyqt6_improved.py)
    python apply_remote_patch.py --check    (only says what would change)

One change in ui_pyqt6_improved.py: the main window starts the remote module
(it stays OFF until it is set up: Master -> Remote access).  A backup
ui_pyqt6_improved.py.bak_remote is written once.  Safe to run again.

Needs next to the program:  remote_access.py  remote_access_ui.py
"""
import ast
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LINES = """        try:                             # Remote access (remote_access_ui.py)
            import remote_access_ui
            remote_access_ui.install(self, MODELS_BASE)
        except Exception as _rem_e:      # noqa: BLE001
            print("Remote access is not available:", _rem_e)
"""


def main(argv):
    base = next((a for a in argv[1:] if not a.startswith("--")), HERE)
    for f in ("remote_access.py", "remote_access_ui.py"):
        if not os.path.isfile(os.path.join(base, f)):
            print(f"MISSING {f} - copy it next to the program first")
            return 1
    path = os.path.join(base, "ui_pyqt6_improved.py")
    with open(path, encoding="utf-8", newline="") as f:
        src = f.read()
    if "remote_access_ui.install(" in src:
        print("Already done - nothing to change.")
        return 0
    init = next((fn for c in ast.parse(src).body
                 if isinstance(c, ast.ClassDef) and c.name == "App"
                 for fn in c.body if isinstance(fn, ast.FunctionDef)
                 and fn.name == "__init__"), None)
    # after the last line of App.__init__ (the window is complete there)
    if init is None or "add_master_feature" not in src or \
            "MODELS_BASE" not in src or "self.engine" not in src:
        print("NOT PATCHED - the main window looks different. Nothing was "
              "changed. Send your ui_pyqt6_improved.py back.")
        return 2
    lines = src.splitlines(True)
    nl = "\r\n" if lines[0].endswith("\r\n") else "\n"
    if not lines[init.end_lineno - 1].endswith("\n"):
        lines[init.end_lineno - 1] += nl
    lines.insert(init.end_lineno, LINES.replace("\n", nl))
    new = "".join(lines)
    compile(new, path, "exec")                    # never write broken code
    if "--check" in argv:
        print(f"OK - would add 5 lines after line {init.end_lineno}")
        return 0
    if not os.path.exists(path + ".bak_remote"):
        shutil.copy2(path, path + ".bak_remote")
    with open(path + ".tmp", "w", encoding="utf-8", newline="") as f:
        f.write(new)
    os.replace(path + ".tmp", path)
    print("OK - changed. Start the program again.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
