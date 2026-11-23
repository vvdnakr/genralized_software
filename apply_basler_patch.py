# coding=utf-8
"""
Adds Basler cameras (basler_cam.py) to camera_calibration.py.

    python apply_basler_patch.py            (in the folder of the program)

* makes camera_calibration.py.bak first
* every change is checked: if a line is not found exactly, NOTHING is
  written and the script says which one
* running it again is safe: changes already there are skipped, new ones
  (e.g. the "Basler IP setup" buttons) are added
"""
import os
import shutil
import sys

PATH = sys.argv[1] if len(sys.argv) > 1 else "camera_calibration.py"

EDITS = [
    # 1. a helper that lists the Basler cameras
    ("def discover(include_usb=True, skip_usb=()):\n",
     "def _basler_discover():\n"
     "    \"\"\"Basler cameras (basler_cam.py + pypylon).  None when pypylon is\n"
     "    not installed.\"\"\"\n"
     "    try:\n"
     "        import basler_cam\n"
     "        return basler_cam.discover()\n"
     "    except Exception as e:\n"
     "        print(f\"[camera setup] Basler support not loaded: {e}\")\n"
     "        return []\n"
     "\n"
     "\n"
     "def discover(include_usb=True, skip_usb=()):\n",
     "def _basler_discover():"),
    # 2. discover(): Basler cameras after the MindVision ones
    ("    # A camera that is already open (kept in the pool) is NOT listed again by\n",
     "    found.extend(_basler_discover())\n"
     "    # A camera that is already open (kept in the pool) is NOT listed again by\n",
     "found.extend(_basler_discover())"),
    # 3. ... and an open Basler camera stays in the list
    ("        if cam.info.id not in ids and cam.info.kind == \"mv\":\n",
     "        if cam.info.id not in ids and cam.info.kind in (\"mv\", \"basler\"):\n",
     "cam.info.kind in (\"mv\", \"basler\")"),
    # 4. make_camera(): the Basler class
    ("    return {\"mv\": MVCam, \"usb\": UsbCam, \"demo\": DemoCam}[info.kind](info)\n",
     "    if info.kind == \"basler\":\n"
     "        from basler_cam import BaslerCam\n"
     "        return BaslerCam(info)\n"
     "    return {\"mv\": MVCam, \"usb\": UsbCam, \"demo\": DemoCam}[info.kind](info)\n",
     "from basler_cam import BaslerCam"),
    # 5. CameraHub._open_one(): white balance once when nothing is saved
    ("        if cam.kind == \"mv\" and not (\n",
     "        if cam.kind in (\"mv\", \"basler\") and not (\n",
     "if cam.kind in (\"mv\", \"basler\") and not ("),
    # 6. CameraHub.auto_balance(): white balance once (not continuous)
    ("            if cam.kind == \"mv\":\n"
     "                return bool(cam.action(\"wb_once\")[0])\n",
     "            if cam.kind in (\"mv\", \"basler\"):\n"
     "                return bool(cam.action(\"wb_once\")[0])\n",
     "if cam.kind in (\"mv\", \"basler\"):\n                return bool"),
    # 7. Camera Setup: grey out settings that make no sense (trigger, auto)
    ("        if cam is None or cam.kind != \"mv\":\n",
     "        if cam is None or cam.kind not in (\"mv\", \"basler\"):\n",
     "cam.kind not in (\"mv\", \"basler\")"),
    # 8. camera picker: live picture
    ("                if cam.kind == \"mv\":\n"
     "                    cam.set(\"trigger_mode\", 0)",
     "                if cam.kind in (\"mv\", \"basler\"):\n"
     "                    cam.set(\"trigger_mode\", 0)",
     "if cam.kind in (\"mv\", \"basler\"):\n                    cam.set"),
    # 9. "Basler IP setup": helper used by both buttons
    ("def discover(include_usb=True, skip_usb=()):\n",
     "def _basler_ip_setup(owner, after=None):\n"
     "    \"\"\"Close the program's Basler cameras, open the Basler IP setup\n"
     "    window (basler_cam.py), then scan again.\"\"\"\n"
     "    try:\n"
     "        import basler_cam\n"
     "    except Exception as e:\n"
     "        QMessageBox.warning(owner, \"Basler IP setup\",\n"
     "                            f\"Basler support not loaded: {e}\")\n"
     "        return\n"
     "    for cid in [c for c in list(getattr(owner, \"cams\", {}))\n"
     "                if str(c).startswith(\"basler:\")]:\n"
     "        row = getattr(owner, \"rows\", {}).get(cid)\n"
     "        if row is not None:\n"
     "            row.chk.setChecked(False)\n"
     "    if hasattr(owner, \"_close_cards\"):\n"
     "        owner._close_cards()\n"
     "    for cam in [c for c in list(_POOL.values())\n"
     "                if c.info.kind == \"basler\"]:\n"
     "        pool_close(cam)\n"
     "    basler_cam.ip_setup_dialog(owner)\n"
     "    if after is not None:\n"
     "        after()\n"
     "\n"
     "\n"
     "def discover(include_usb=True, skip_usb=()):\n",
     "def _basler_ip_setup("),
    # 10. button in Camera Setup
    ("        b = QPushButton(\"Refresh\" if self.model else \"Scan again\")\n"
     "        b.clicked.connect(self.rescan)\n"
     "        top.addWidget(b)\n",
     "        b = QPushButton(\"Refresh\" if self.model else \"Scan again\")\n"
     "        b.clicked.connect(self.rescan)\n"
     "        top.addWidget(b)\n"
     "        b = QPushButton(\"Basler IP setup\")\n"
     "        b.setToolTip(\"Find Basler GigE cameras - also the ones whose IP \"\n"
     "                     \"does not fit this PC - and set their IP address.\")\n"
     "        b.clicked.connect(lambda: _basler_ip_setup(self, self.rescan))\n"
     "        top.addWidget(b)\n",
     "_basler_ip_setup(self, self.rescan)"),
    # 11. button in the model's camera picker
    ("        b = QPushButton(\"Scan again\")\n"
     "        b.clicked.connect(lambda: self.rescan(True))\n"
     "        top.addWidget(b)\n",
     "        b = QPushButton(\"Scan again\")\n"
     "        b.clicked.connect(lambda: self.rescan(True))\n"
     "        top.addWidget(b)\n"
     "        b = QPushButton(\"Basler IP setup\")\n"
     "        b.clicked.connect(lambda: _basler_ip_setup(\n"
     "            self, lambda: self.rescan(True)))\n"
     "        top.addWidget(b)\n",
     "_basler_ip_setup(\n            self, lambda: self.rescan(True))"),
]
def main():
    if not os.path.isfile(PATH):
        print(f"{PATH} not found - run this in the program folder")
        return 1
    with open(PATH, encoding="utf-8", newline="") as f:
        text = f.read()
    nl = "\r\n" if "\r\n" in text else "\n"
    new, done, skipped = text, 0, 0
    for i, (old, rep, mark) in enumerate(EDITS, 1):
        old, rep, mark = (x.replace("\n", nl) for x in (old, rep, mark))
        if mark in new:
            skipped += 1
            continue
        n = new.count(old)
        if n != 1:
            print(f"edit {i}: expected the line once, found it {n} times:\n"
                  f"    {old.strip()}\nNothing was changed.")
            return 2
        new = new.replace(old, rep)
        done += 1
    if not done:
        print(f"{PATH} already has every Basler change - "
              "nothing to do.")
        return 0
    shutil.copy2(PATH, PATH + ".bak")
    with open(PATH, "w", encoding="utf-8", newline="") as f:
        f.write(new)
    print(f"{done} Basler change(s) added to {PATH}"
          + (f" ({skipped} were already there)" if skipped else "")
          + f"  - backup: {PATH}.bak")
    return 0


if __name__ == "__main__":
    sys.exit(main())