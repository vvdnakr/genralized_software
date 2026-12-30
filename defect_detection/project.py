"""
project.py  -  everything the Defect detection window keeps for one area.
(no Qt, no PyTorch)

<area>/defect_detection/
    project.json         settings, which run is in use, the limit
    ok/  ng/             pictures of the area (png)
    recent_ng/           the last NG pictures of production (max 40)
    runs/<id>/           one training: engine files, reference.png,
                         result.json (scores of every picture, times ...)
"""
import json
import os
import re
import shutil
import threading
import time

import cv2

DIR = "defect_detection"
MIN_OK, GOOD_OK, MAX_RECENT = 5, 20, 40
DEFAULTS = {"kind": "featcae", "level": 0,           # 0 = recommended
            "device": "auto", "align": True, "max_shift": 10.0,
            "max_turn": 6.0, "variations": 8, "k": 3.0, "conv3": False,
            "steps": 0, "img": 0, "where": "local", "extra": False,
            "kaggle": {"machine": "t4", "relay": True},
            "aug": {"shift": 2.0, "turn": 2.0, "light": 10.0, "blur": 1.0,
                    "noise": 1.0},
            "params": {}, "params_for": None,
            "active": None, "limit": None, "keep_ng": True}
_lock = threading.Lock()


def write_json(path, d):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2, default=float)
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def read_image(path):
    """cv2.imread that also takes non-English folder names on Windows."""
    import numpy as np
    try:
        return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


def write_image(path, img):
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise OSError(f"cannot write {path}")
    buf.tofile(path)


class DDProject:
    def __init__(self, area_dir):
        self.area_dir = area_dir
        self.dir = os.path.join(area_dir, DIR)
        self.file = os.path.join(self.dir, "project.json")
        self.load()

    def load(self):
        d = read_json(self.file, {}) or {}
        self.d = dict(DEFAULTS, **{k: v for k, v in d.items()
                                   if k in DEFAULTS})
        self.d["kaggle"] = dict(DEFAULTS["kaggle"], **(self.d["kaggle"]
                                                       or {}))
        self.d["aug"] = dict(DEFAULTS["aug"], **(self.d["aug"] or {}))
        return self

    def exists(self):
        return os.path.isfile(self.file)

    def save(self):
        os.makedirs(self.dir, exist_ok=True)
        write_json(self.file, self.d)

    # -- pictures
    def folder(self, cls):
        return os.path.join(self.dir, cls)

    def shots(self, cls):
        try:
            return [os.path.join(self.folder(cls), f) for f in
                    sorted(os.listdir(self.folder(cls)))
                    if f.lower().endswith(".png")]
        except OSError:
            return []

    def size(self):
        """(w, h) of the first OK picture"""
        for p in self.shots("ok"):
            im = read_image(p)
            if im is not None:
                return im.shape[1], im.shape[0]
        return None

    def add(self, cls, img):
        os.makedirs(self.folder(cls), exist_ok=True)
        with _lock:
            n = time.strftime("%Y%m%d_%H%M%S")
            i, p = 0, None
            while p is None or os.path.exists(p):
                p = os.path.join(self.folder(cls), f"{n}_{i:03d}.png")
                i += 1
            write_image(p, img)
        return p

    def move(self, path, cls):
        os.makedirs(self.folder(cls), exist_ok=True)
        dst = os.path.join(self.folder(cls), os.path.basename(path))
        b, e = os.path.splitext(dst)
        i = 1
        while os.path.exists(dst):
            dst = f"{b}_{i}{e}"
            i += 1
        shutil.move(path, dst)
        return dst

    def add_recent_ng(self, img):
        self.add("recent_ng", img)
        for p in self.shots("recent_ng")[:-MAX_RECENT]:
            try:
                os.remove(p)
            except OSError:
                pass

    # -- trainings
    def runs(self):
        """[(id, result)] newest first"""
        base = os.path.join(self.dir, "runs")
        out = []
        for n in sorted(os.listdir(base) if os.path.isdir(base) else [],
                        reverse=True):
            r = read_json(os.path.join(base, n, "result.json"))
            if r:
                out.append((n, r))
        return out

    def run_dir(self, rid):
        return os.path.join(self.dir, "runs", re.sub(r"[^\w\-]", "_", rid))

    def new_run(self, kind, level):
        n = time.strftime("%Y%m%d_%H%M%S") + f"_{kind}_L{level}"
        os.makedirs(self.run_dir(n), exist_ok=True)
        return n

    def delete_run(self, rid):
        shutil.rmtree(self.run_dir(rid), ignore_errors=True)
        if self.d["active"] == rid:
            self.d.update(active=None, limit=None)
            self.save()

    def use(self, rid):
        r = read_json(os.path.join(self.run_dir(rid), "result.json")) or {}
        self.d.update(active=rid, limit=r.get("threshold"))
        self.save()

    def set_runtime(self, rid, name):
        f = os.path.join(self.run_dir(rid), "result.json")
        r = read_json(f)
        r["runtime"] = name
        r.pop("runtime_name", None)
        write_json(f, r)

    def active_result(self):
        a = self.d.get("active")
        return (read_json(os.path.join(self.run_dir(a), "result.json"))
                if a else None)
