"""
project.py  -  everything of one area's Colour Blob, on disk.

    <area dir>/color_blob/setup.json          shots, settings, taught blobs,
                                              self-check result
    <area dir>/color_blob/shots/<id>.png      the area as the camera saw it
    <area dir>/color_blob/labels/<id>.png     its mark: 0 = background,
                                              255 = blob, 128 = ignore
    <area dir>/color_blob/model/              the trained model (model.json,
                                              model.npz, rf.xml)
"""
import hashlib
import json
import os
import time

import cv2
import numpy as np

from .model import DEFAULTS, TRAIN_KEYS, LAB_BLOB, params_of

CB_DIRNAME = "color_blob"
MIN_SHOTS = 2
GOOD_SHOTS = 4
MAX_SHOTS = 10


class CBProject:
    def __init__(self, area_dir):
        self.area_dir = area_dir
        self.dir = os.path.join(area_dir, CB_DIRNAME)
        self.file = os.path.join(self.dir, "setup.json")
        self.data = {"version": 1, "shots": [], "setup": dict(DEFAULTS),
                     "region_size": None, "selfcheck": None,
                     "auto_tier": None, "trained_sig": None,
                     "ref_shot": None}
        if os.path.isfile(self.file):
            try:
                with open(self.file) as f:
                    d = json.load(f)
                self.data.update(d)
                s = dict(DEFAULTS)
                s.update(d.get("setup") or {})
                self.data["setup"] = s
            except (OSError, json.JSONDecodeError):
                pass

    # ------------------------------------------------------------ basics
    def exists(self):
        return os.path.isfile(self.file)

    def path(self, *parts):
        return os.path.join(self.dir, *parts)

    @property
    def model_dir(self):
        return self.path("model")

    @property
    def setup(self):
        return self.data["setup"]

    @property
    def shots(self):
        return self.data["shots"]

    def save(self):
        os.makedirs(self.dir, exist_ok=True)
        tmp = self.file + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.data, f, indent=1, default=float)
        os.replace(tmp, self.file)

    # ------------------------------------------------------------- shots
    def add_shot(self, img):
        if img is None:
            raise ValueError("no picture")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img = img[..., :3]
        h, w = img.shape[:2]
        rs = self.data.get("region_size")
        if rs and (rs[0] != w or rs[1] != h):
            raise ValueError(f"The shot is {w}x{h} px but the area is "
                             f"{rs[0]}x{rs[1]} px.")
        if len(self.shots) >= MAX_SHOTS:
            raise ValueError(f"At most {MAX_SHOTS} shots - delete one first.")
        sid = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
        while any(s["id"] == sid for s in self.shots):
            sid += "b"
        os.makedirs(self.path("shots"), exist_ok=True)
        os.makedirs(self.path("labels"), exist_ok=True)
        cv2.imwrite(self.path("shots", sid + ".png"), img)
        self.shots.append({"id": sid, "file": f"shots/{sid}.png",
                           "label": f"labels/{sid}.png", "marked": False})
        self.data["region_size"] = [int(w), int(h)]
        self.save()
        return sid

    def shot(self, sid):
        for s in self.shots:
            if s["id"] == sid:
                return s
        raise KeyError(sid)

    def remove_shot(self, sid):
        s = self.shot(sid)
        for k in ("file", "label"):
            try:
                os.remove(self.path(s[k]))
            except OSError:
                pass
        self.data["shots"] = [x for x in self.shots if x["id"] != sid]
        if not self.shots:
            self.data["region_size"] = None
        if self.data.get("ref_shot") == sid:
            self.data["ref_shot"] = None
        self.save()

    def shot_image(self, sid):
        return cv2.imread(self.path(self.shot(sid)["file"]), cv2.IMREAD_COLOR)

    def label(self, sid):
        """uint8 mark (0 / 128 / 255) of a shot; zeros when not marked."""
        s = self.shot(sid)
        lab = cv2.imread(self.path(s["label"]), cv2.IMREAD_GRAYSCALE)
        if lab is None:
            img = self.shot_image(sid)
            h, w = img.shape[:2] if img is not None else (1, 1)
            return np.zeros((h, w), np.uint8)
        return lab

    def set_label(self, sid, lab):
        s = self.shot(sid)
        lab = np.where(lab >= 192, 255, np.where(lab >= 64, 128, 0)).astype(
            np.uint8)
        os.makedirs(self.path("labels"), exist_ok=True)
        cv2.imwrite(self.path(s["label"]), lab)
        s["marked"] = bool((lab == LAB_BLOB).any())
        self.save()

    def marked(self):
        return [s for s in self.shots if s.get("marked")]

    def training_data(self):
        """([pictures], [marks], [ids]) of the marked shots."""
        imgs, labs, ids = [], [], []
        for s in self.marked():
            im = self.shot_image(s["id"])
            lb = self.label(s["id"])
            if im is not None and lb is not None and \
                    lb.shape[:2] == im.shape[:2]:
                imgs.append(im)
                labs.append(lb)
                ids.append(s["id"])
        return imgs, labs, ids

    def ref_index(self, ids):
        r = self.data.get("ref_shot")
        return ids.index(r) if r in ids else 0

    # ------------------------------------------------------ training state
    def signature(self):
        """Changes whenever a new training is needed."""
        h = hashlib.sha1()
        for s in self.marked():
            for k in ("file", "label"):
                try:
                    st = os.stat(self.path(s[k]))
                    h.update(f"{s[k]}:{st.st_size}:{int(st.st_mtime)}".encode())
                except OSError:
                    h.update(s[k].encode())
        p = params_of(self.setup)
        h.update(json.dumps({k: p[k] for k in TRAIN_KEYS},
                            sort_keys=True).encode())
        return h.hexdigest()[:16]

    def is_trained(self):
        return os.path.isfile(os.path.join(self.model_dir, "model.json"))

    def is_current(self):
        return self.is_trained() and \
            self.data.get("trained_sig") == self.signature()

    def run_tier(self):
        t = self.setup.get("tier", "auto")
        if t == "auto":
            return self.data.get("auto_tier") or "standard"
        return t

    def summary(self):
        n, m = len(self.shots), len(self.marked())
        txt = f"{n} shot(s), {m} marked"
        if self.is_trained():
            txt += f", technique {self.run_tier()}"
            if not self.is_current():
                txt += " (changed since training - train again)"
        else:
            txt += ", not trained"
        slots = self.setup.get("slots") or []
        if slots:
            txt += f", {len(slots)} blob(s) taught"
        return txt
