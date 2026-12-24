"""
project.py  -  everything the Part Train wizard keeps for one area.

<area dir>/part_train/
    project.json                 classes, shots, backgrounds, settings
    shots/shot_0001.png          region pictures taken by the operator
    masks/shot_0001_o0.png       one 8-bit mask (0/255) per marked object
    backgrounds/bg_0001.png      empty-station pictures (optional)
    generated/images/g_00001.png generated training pictures
    generated/labels/g_00001.json  {"objects": [{"cls", "bbox", "polys"}]}
    generated/index.json         list of generated pictures + their hashes
    dataset/                     exported train/val/test in model formats

A shot has a role:
    "source" - its objects are cut out and pasted into generated pictures
    "test"   - never used for generation; only for an honest final test
"""
import json
import os
import shutil
import threading
import time

import cv2
import numpy as np

PT_DIRNAME = "part_train"
VERSION = 1
MIN_SOURCE_SHOTS = 10

# layout of the parts:
#   "fixed" - an assembled product (PCB, assembly): every part has its own
#             place; parts stay there (small jitter), variety comes from other
#             real copies of the part, pose jitter, light and noise
#   "loose" - parts lying freely (tray, conveyor, light table, bin): parts
#             anywhere, turned any way, the number per picture varies
LAYOUTS = ("fixed", "loose")
LAYOUT_DEFAULTS = {"fixed": {"rotate": 3.0, "scale": 0.03, "jitter": 0.01,
                             "overlap": 0.0, "view_angle": 0.0},
                   "loose": {"rotate": 180.0, "scale": 0.08, "jitter": 0.0,
                             "overlap": 0.15, "view_angle": 10.0}}
DEFAULT_GEN = {
    "count": 300,             # how many pictures to generate
    "layout": "fixed",
    "jitter": 0.01,           # fixed layout: place spread (part of diagonal)
    "seed": 0,
    "max_objects": 0,         # 0 = automatic (from the shots)
    "rotate": 3.0,            # +- degrees of turn added to each object
    "scale": 0.03,            # +- relative size change
    "flip_h": False,          # mirrored parts are often WRONG parts
    "flip_v": False,
    "overlap": 0.0,           # how much of an object may be covered (0-1)
    "negatives": 0.06,        # part of the pictures with no object at all
    "shadow": 0.5,            # probability of a soft contact shadow
    "light": 0.25,            # strength of light / colour changes (0-1)
    "keep_real": True,        # also put the real source shots in train
    # -- parts ---------------------------------------------------------------
    "count_min": 0,           # loose parts: parts per picture (0 / 0 = like
    "count_max": 0,           #   in the shots), e.g. 3 / 3 = always three
    "view_angle": 0.0,        # +- degrees the part is seen tilted (3-D look)
    "part_var": 0.25,         # how different one copy looks from the next
    "hue_shift": 0.0,         # +- degrees of colour change (0 = keep colour)
    "min_visible": 0.3,       # a part needs this much visible for a label
    "place_spread": 1.0,      # loose: spread around the REAL places, as a
                              #   factor of how much they spread in the shots
    "place_anywhere": 0.0,    # loose: chance a part goes anywhere instead
    "edge_cut": 0.0,          # loose: how much of a part may be outside
    # -- occlusion + other objects ---------------------------------------------
    "clutter": 0.0,           # chance of other objects in a picture
    "clutter_max": 3,         # at most this many other objects
    "clutter_size_min": 0.4,  # their size, relative to a part
    "clutter_size_max": 1.2,
    "occl_chance": 0.0,       # chance an other object covers part of a part
    "dust": 0.0,              # tiny specks (strength)
    "fibers": 0.0,            # hairs / threads (strength)
    # -- shadow ----------------------------------------------------------------
    "shadow_strength": 0.25,  # how dark (0-0.9)
    "shadow_soft": 0.04,      # how soft (blur, part of the part size)
    "shadow_dist": 0.03,      # how far from the part (part of its size)
    "shadow_dir": -1,         # light direction in degrees, -1 = random
    # -- background ----------------------------------------------------------
    "bg_var": 0.25,           # light / contrast / colour of the station
    "bg_move": 0.0,           # small move / turn (empty-station pictures)
    "bg_flip_h": False,       # mirror (empty-station pictures)
    "bg_flip_v": False,
    "scratches": 0.0,         # fine marks on the station surface
    "smudges": 0.0,           # soft blotches on the station surface
    # -- lighting --------------------------------------------------------------
    "light_grad": 0.2,        # light coming more from one side / uneven
    "spot": 0.0,              # chance of a light spot (shine)
    "spot_strength": 0.35,
    "spot_size": 0.15,        # part of the picture diagonal
    "glare": 0.0,             # chance of a glare streak
    "shade_band": 0.0,        # chance of a soft shadow band
}
DEFAULT_SPLIT = {"val": 0.15, "test_from_generated": 0.0}


def as_bgr(img):
    """Mono camera pictures (1 channel) -> 3 channels; BGRA -> BGR."""
    if img is None:
        return None
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def is_mono(img):
    """True when all three channels are the same (mono camera)."""
    if img is None or img.ndim == 2:
        return True
    s = img[::4, ::4].astype(np.int16)
    return bool(np.abs(s[..., 0] - s[..., 1]).max() <= 1
                and np.abs(s[..., 1] - s[..., 2]).max() <= 1)


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


class PartProject:
    """Files and settings of the Part Train data of one area."""

    def __init__(self, area_dir):
        self.root = os.path.join(area_dir, PT_DIRNAME)
        self._lock = threading.RLock()
        self.data = {"version": VERSION, "created": _now(), "classes": [],
                     "shots": [], "backgrounds": [], "use_backgrounds": False,
                     "gen": dict(DEFAULT_GEN), "split": dict(DEFAULT_SPLIT),
                     "region_size": None}
        self.load()

    # ---------------------------------------------------------------- files
    def path(self, *parts):
        return os.path.join(self.root, *parts)

    def _json(self):
        return self.path("project.json")

    def exists(self):
        return os.path.isfile(self._json())

    def load(self):
        try:
            with open(self._json()) as f:
                d = json.load(f)
        except (OSError, json.JSONDecodeError):
            return False
        self.data.update(d)
        g = dict(DEFAULT_GEN)
        g.update(self.data.get("gen") or {})
        self.data["gen"] = g
        s = dict(DEFAULT_SPLIT)
        s.update(self.data.get("split") or {})
        self.data["split"] = s
        return True

    def save(self):
        with self._lock:
            os.makedirs(self.root, exist_ok=True)
            tmp = self._json() + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.data, f, indent=2)
            os.replace(tmp, self._json())

    # -------------------------------------------------------------- classes
    @property
    def classes(self):
        return self.data["classes"]

    def add_class(self, name):
        name = str(name).strip()
        if not name:
            raise ValueError("empty class name")
        if name in self.classes:
            return self.classes.index(name)
        self.classes.append(name)
        self.save()
        return len(self.classes) - 1

    def rename_class(self, idx, name):
        name = str(name).strip()
        if not name or name in self.classes:
            raise ValueError("name empty or already used")
        self.classes[idx] = name
        self.save()

    def remove_class(self, idx):
        """Drop a class and every object marked with it."""
        for s in self.data["shots"]:
            keep = []
            for o in s["objects"]:
                if o["cls"] == idx:
                    self._rm(self.path(o["mask"]))
                    continue
                if o["cls"] > idx:
                    o["cls"] -= 1
                keep.append(o)
            s["objects"] = keep
            og = s.get("orig")            # marks kept for area changes
            if og:
                for o in og["objects"]:
                    if o["cls"] == idx:
                        self._rm(self.path(o["mask"]))
                og["objects"] = [
                    dict(o, cls=o["cls"] - (o["cls"] > idx))
                    for o in og["objects"] if o["cls"] != idx]
        del self.classes[idx]
        self.save()

    # ---------------------------------------------------------------- shots
    @property
    def shots(self):
        return self.data["shots"]

    def source_shots(self):
        return [s for s in self.shots if s.get("role", "source") == "source"]

    def test_shots(self):
        return [s for s in self.shots if s.get("role") == "test"]

    def _next_id(self, prefix, items):
        used = {it["id"] for it in items}
        i = len(items) + 1
        while f"{prefix}_{i:04d}" in used:
            i += 1
        return f"{prefix}_{i:04d}"

    def add_shot(self, img, role="source"):
        """Store one region picture.  Returns the shot dict."""
        img = as_bgr(img)
        if img is None or img.size == 0:
            raise ValueError("empty picture")
        h, w = img.shape[:2]
        rs = self.data.get("region_size")
        if rs and (rs[0], rs[1]) != (w, h):
            raise ValueError(f"picture is {w}x{h}, the area is "
                             f"{rs[0]}x{rs[1]} - the region was changed?")
        with self._lock:
            sid = self._next_id("shot", self.shots)
            os.makedirs(self.path("shots"), exist_ok=True)
            cv2.imwrite(self.path("shots", sid + ".png"), img)
            shot = {"id": sid, "file": f"shots/{sid}.png", "role": role,
                    "objects": [], "time": _now()}
            self.shots.append(shot)
            self.data["region_size"] = [w, h]
            self.save()
            return shot

    def shot(self, sid):
        for s in self.shots:
            if s["id"] == sid:
                return s
        raise KeyError(sid)

    def shot_image(self, sid):
        return cv2.imread(self.path(self.shot(sid)["file"]))

    def set_role(self, sid, role):
        self.shot(sid)["role"] = role
        self.save()

    def remove_shot(self, sid):
        s = self.shot(sid)
        for o in s["objects"]:
            self._rm(self.path(o["mask"]))
        self._rm(self.path(s["file"]))
        self._drop_original(s)
        self.shots.remove(s)
        if not self.shots and not self.data["backgrounds"]:
            self.data["region_size"] = None
            self.data["region_rect"] = None
        self.save()

    def set_objects(self, sid, objects):
        """objects = [(cls, mask uint8 0/255)] - replaces what was marked."""
        s = self.shot(sid)
        objects = [(int(c), (np.asarray(m) > 127).astype(np.uint8) * 255)
                   for c, m in objects]
        have = self.objects_of(sid)
        if len(have) == len(objects) == len(s["objects"]) and all(
                a[0] == b[0] and np.array_equal(a[1], b[1])
                for a, b in zip(have, objects)):
            return                         # only looked at, not changed
        if s.get("orig"):
            s["orig"]["edited"] = True
        for o in s["objects"]:
            self._rm(self.path(o["mask"]))
        os.makedirs(self.path("masks"), exist_ok=True)
        out = []
        for k, (cls, m) in enumerate(objects):
            m = (np.asarray(m) > 127).astype(np.uint8) * 255
            if cv2.countNonZero(m) < 16:
                continue
            fn = f"masks/{sid}_o{k}.png"
            cv2.imwrite(self.path(fn), m)
            x, y, w, h = cv2.boundingRect(m)
            out.append({"cls": int(cls), "mask": fn,
                        "bbox": [int(x), int(y), int(w), int(h)]})
        s["objects"] = out
        self.save()

    def objects_of(self, sid):
        """[(cls, mask)] of one shot."""
        out = []
        for o in self.shot(sid)["objects"]:
            m = cv2.imread(self.path(o["mask"]), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                out.append((o["cls"], m))
        return out

    # ----------------------------------------------------------- backgrounds
    @property
    def backgrounds(self):
        return self.data["backgrounds"]

    def add_background(self, img):
        img = as_bgr(img)
        if img is None or img.size == 0:
            raise ValueError("empty picture")
        with self._lock:
            bid = self._next_id("bg", self.backgrounds)
            os.makedirs(self.path("backgrounds"), exist_ok=True)
            cv2.imwrite(self.path("backgrounds", bid + ".png"), img)
            self.backgrounds.append({"id": bid,
                                     "file": f"backgrounds/{bid}.png"})
            self.save()

    def remove_background(self, bid):
        for b in list(self.backgrounds):
            if b["id"] == bid:
                self._rm(self.path(b["file"]))
                self._drop_original(b)
                self.backgrounds.remove(b)
        self.save()

    def background_images(self):
        out = []
        for b in self.backgrounds:
            im = cv2.imread(self.path(b["file"]))
            if im is not None:
                out.append(im)
        return out

    # ------------------------------------------------- other objects (clutter)
    @property
    def distractors(self):
        return self.data.setdefault("distractors", [])

    def add_distractor(self, img, alpha=None):
        """One 'other object' cut-out: BGR + alpha (0-255 or 0-1), or a
        BGRA picture (alpha in the 4th channel, e.g. a PNG with
        transparency).  Stored cropped to the object."""
        if img is None or img.size == 0:
            raise ValueError("empty picture")
        if alpha is None:
            if img.ndim == 3 and img.shape[2] == 4:
                alpha = img[..., 3]
            else:
                raise ValueError("no transparency - mark the object first")
        img = as_bgr(img[..., :3] if img.ndim == 3 else img)
        a = np.asarray(alpha, np.float32)
        if a.max() <= 1.5:
            a = a * 255
        a8 = np.clip(a, 0, 255).astype(np.uint8)
        x, y, w, h = cv2.boundingRect((a8 > 127).astype(np.uint8))
        if w < 4 or h < 4:
            raise ValueError("the object is too small")
        pad = 4
        H, W = a8.shape
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        bgra = np.dstack([img[y0:y1, x0:x1], a8[y0:y1, x0:x1]])
        with self._lock:
            did = self._next_id("obj", self.distractors)
            os.makedirs(self.path("other_objects"), exist_ok=True)
            cv2.imwrite(self.path("other_objects", did + ".png"), bgra)
            self.distractors.append({"id": did,
                                     "file": f"other_objects/{did}.png"})
            self.save()
        return did

    def remove_distractor(self, did):
        for d in list(self.distractors):
            if d["id"] == did:
                self._rm(self.path(d["file"]))
                self.distractors.remove(d)
        self.save()

    def distractor_images(self):
        """[(BGR, alpha 0..1)]"""
        out = []
        for d in self.distractors:
            im = cv2.imread(self.path(d["file"]), cv2.IMREAD_UNCHANGED)
            if im is not None and im.ndim == 3 and im.shape[2] == 4:
                out.append((im[..., :3].copy(),
                            im[..., 3].astype(np.float32) / 255.0))
        return out

    # ----------------------------------------------------------- checks
    def readiness(self):
        """(ok, [problems]) before generation may start."""
        probs = []
        src = self.source_shots()
        if not self.classes:
            probs.append("No class yet - add at least one part name.")
        if len(src) < MIN_SOURCE_SHOTS:
            probs.append(f"{len(src)} source shots - take at least "
                         f"{MIN_SOURCE_SHOTS} (turn the part, show every "
                         "side).")
        unmarked = [s["id"] for s in src if not s["objects"]]
        if unmarked:
            probs.append(f"{len(unmarked)} source shot(s) have no object "
                         "marked: " + ", ".join(unmarked[:6]))
        used = {o["cls"] for s in src for o in s["objects"]}
        missing = [c for i, c in enumerate(self.classes) if i not in used]
        if missing:
            probs.append("No object marked for class: " + ", ".join(missing))
        if self.data.get("use_backgrounds") and not self.backgrounds:
            probs.append("Backgrounds are switched on but none added.")
        return not probs, probs

    def new_shots(self):
        """Marked source shots taken after the last pictures were made."""
        try:
            t = os.path.getmtime(self.path("generated", "index.json"))
        except OSError:
            return []
        last = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))
        return [s["id"] for s in self.source_shots()
                if s["objects"] and str(s.get("time", "")) > last]

    # ----------------------------------------------------------- generated
    def gen_index(self):
        try:
            with open(self.path("generated", "index.json")) as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return {"items": []}

    def save_gen_index(self, idx):
        os.makedirs(self.path("generated"), exist_ok=True)
        tmp = self.path("generated", "index.json.tmp")
        with open(tmp, "w") as f:
            json.dump(idx, f)
        os.replace(tmp, self.path("generated", "index.json"))

    def generated(self):
        return self.gen_index()["items"]

    def gen_image(self, name):
        return cv2.imread(self.path("generated", "images", name + ".png"))

    def gen_label(self, name):
        try:
            with open(self.path("generated", "labels", name + ".json")) as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return {"objects": []}

    def delete_generated(self, names):
        names = set(names)
        idx = self.gen_index()
        keep = []
        for it in idx["items"]:
            if it["name"] in names:
                self._rm(self.path("generated", "images", it["name"] + ".png"))
                self._rm(self.path("generated", "labels",
                                   it["name"] + ".json"))
            else:
                keep.append(it)
        idx["items"] = keep
        self.save_gen_index(idx)
        return len(keep)

    def clear_generated(self):
        shutil.rmtree(self.path("generated"), ignore_errors=True)

    # ------------------------------------------------------------- helpers
    def _drop_original(self, item):
        """Forget the picture kept for area changes (region_fit.py)."""
        og = item.pop("orig", None)
        if og:
            for f in [og["file"]] + [o["mask"] for o in og["objects"]]:
                self._rm(self.path(f))

    @staticmethod
    def _rm(p):
        try:
            os.remove(p)
        except OSError:
            pass
