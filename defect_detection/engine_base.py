"""
engine_base.py  -  shared parts of the defect-detection engines (no Qt).

An engine learns the NORMAL look of one region from OK pictures only, then
gives a new picture a heat map; the hottest places make the score.  A score
above the limit is NG.  All engines have the same calls and 4 levels:

    eng = make_engine("featcae", level=2, device="auto")
    eng.fit(ok_images)                   # HxWx3 BGR uint8
    score, heat = eng.score(image)       # float, HxW float32 (picture size)
    eng.set_threshold(ok_images, ng_images)
    eng.save(folder);  Engine.load(folder)

The picture is widened by a mirrored rim before the network and the rim is
cut off the heat map again, so the edge of the area is checked too.
"""
import json
import os

import cv2
import numpy as np

from . import LEVELS, LEVEL_NAME                             # noqa: F401

RIM = 16                       # network pixels added on every side


# --------------------------------------------------------------- pictures
def as_bgr(img):
    return img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def prepare(images, size):
    """BGR pictures -> N x S x S x 3 RGB uint8 with the mirrored rim (the
    input of every network, PyTorch or ONNX)"""
    out = []
    for im in images:
        im = as_bgr(im)
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA
                        if max(im.shape[:2]) > size else cv2.INTER_LINEAR)
        im = cv2.copyMakeBorder(im, RIM, RIM, RIM, RIM,
                                cv2.BORDER_REFLECT_101)
        out.append(im[:, :, ::-1])
    return np.ascontiguousarray(np.stack(out))


AUG = {"shift": 2.0, "turn": 2.0, "light": 10.0, "blur": 1.0, "noise": 1.0}


def variation(img, rng, amount=None):
    """The part again as production may show it: a little moved, turned,
    brighter / darker, softer, noisier.  Never a fake defect.
    amount: shift %, turn degrees, light %, blur 0-3, noise 0-3."""
    a = dict(AUG, **(amount or {}))
    h, w = img.shape[:2]
    dx, dy = rng.uniform(-1, 1, 2) * a["shift"] / 100.0 * np.array([w, h])
    M = cv2.getRotationMatrix2D((w / 2, h / 2),
                                float(rng.uniform(-1, 1) * a["turn"]), 1.0)
    M[:, 2] += [dx, dy]
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT_101)
    li = a["light"] / 100.0
    if li > 0:
        x = np.arange(256) / 255.0
        lut = np.clip((x ** float(1 + rng.uniform(-li, li)))
                      * float(1 + rng.uniform(-li, li))
                      + rng.uniform(-li, li) * 0.4, 0, 1)
        out = cv2.LUT(out, (lut * 255).astype(np.uint8))
    if a["blur"] > 0 and rng.random() < 0.35:
        out = cv2.GaussianBlur(out, (0, 0),
                               float(rng.uniform(0.3, 0.3 + 0.5 * a["blur"])))
    if a["noise"] > 0 and rng.random() < 0.35:
        out = np.clip(out.astype(np.int16) + rng.normal(
            0, 2.0 * a["noise"], out.shape), 0, 255).astype(np.uint8)
    return out


def augment_ok(img, n, seed=0, amount=None):
    """[original, n-1 variations]"""
    rng = np.random.default_rng(seed)
    return [img] + [variation(img, rng, amount) for _ in range(max(0, n - 1))]


# ------------------------------------------------------------- threshold
def auto_threshold(ok_scores, k=3.0):
    """OK only: mean + k*std, and never closer than 10 % to the worst OK."""
    s = np.asarray(ok_scores, float)
    return float(max(s.mean() + k * s.std(), 1.10 * s.max())) if s.size \
        else 0.0


def split_threshold(ok_scores, ng_scores, k=3.0):
    """-> (limit, clean).  clean = every OK is under every NG picture.
    Then the limit is the OK-only limit when that already catches all NG
    (stricter, so defects milder than the samples are caught too), else the
    middle of the gap.  Not clean: the cut with the fewest mistakes; a missed
    NG counts double."""
    ok = np.sort(np.asarray(ok_scores, float))
    ng = np.sort(np.asarray(ng_scores, float))
    if not ok.size or not ng.size:
        return auto_threshold(ok_scores, k), False
    if ok.max() < ng.min():
        return float(min(auto_threshold(ok, k),
                         (ok.max() + ng.min()) / 2)), True
    v = np.unique(np.concatenate([ok, ng]))
    cuts = np.concatenate([[v[0] * 0.999], (v[:-1] + v[1:]) / 2])
    cost = [int((ok >= t).sum() + 2 * (ng < t).sum()) for t in cuts]
    return float(cuts[int(np.argmin(cost))]), False


class Watch:
    """Follows a training: pictures the model does not learn from are
    checked now and then -> points of the graphs, early stop."""

    def __init__(self, ok, ng, point, patience=0, save=None):
        self.ok, self.ng, self.point = ok, ng, point
        self.patience, self.best, self.bad = patience, None, 0
        self.save = save or (lambda: False)
        self.why = ""

    def every(self, steps):
        return max(1, steps // 40)

    @staticmethod
    def _top(m):
        f = np.asarray(m, np.float32).reshape(-1)
        k = max(3, int(round(0.002 * f.size)))
        return float(np.partition(f, -k)[-k:].mean())

    def look(self, step, loss, maps, loss_of):
        """maps(pictures) -> raw maps; loss_of(pictures) -> loss"""
        ok = [self._top(m) for m in maps(self.ok)] if self.ok else []
        ng = [self._top(m) for m in maps(self.ng)] if self.ng else []
        val = loss_of(self.ok) if self.ok else None
        self.point(step=step, train=loss, val=val,
                   ok=max(ok) if ok else None, ng=min(ng) if ng else None)
        if val is not None and self.patience:
            if self.best is None or val < 0.995 * self.best:
                self.best, self.bad = val, 0
            else:
                self.bad += 1

    def enough(self):
        if self.save():
            self.why = "Stopped by you - the model is finished and saved"
        elif self.patience and self.bad >= self.patience:
            self.why = (f"No gain for {self.patience} checks - finished "
                        "early")
        return bool(self.why)


# ------------------------------------------------------------- base class
class Engine:
    """Subclasses write fit(), graph(), modules(), _save_state(), _load_state()."""
    kind = "base"
    watch = None      # Watch: gets the points of the graphs, says "enough"

    def __init__(self, level=2, device="auto", params=None):
        self.level = int(level) if int(level) in LEVELS else 2
        self.p = dict(params or {})
        from .advice import PARAMS
        self.cfg = dict(PARAMS[self.kind][self.level])
        self.cfg.update({k: v for k, v in self.p.items()
                         if k in self.cfg and v is not None
                         and (v or k in ("patience", "amp"))})
        self.threshold = None
        self.meta = {}
        from .nets import pick_device
        self.device = pick_device(device)

    def fit(self, ok_images, log=print, progress=None, stop=None):
        raise NotImplementedError

    def graph(self, x):
        """normalised pictures (tensor) -> N x H x W heat maps.  Only plain
        tensor operations: this is also what goes into the ONNX file."""
        raise NotImplementedError

    def modules(self):
        """the networks used by graph()"""
        raise NotImplementedError

    def _maps(self, images):
        """list of pictures -> list of raw heat maps, rim already cut."""
        import torch
        from .nets import to_batch
        with torch.no_grad():
            return list(self.graph(to_batch(images, self.cfg["img"],
                                            self.device)).cpu().numpy())

    def _save_state(self, folder):
        pass

    def _load_state(self, folder):
        pass

    # -- shared
    def score(self, image, valid=None):
        """(number, heat map in picture size).  valid: uint8 mask of the
        places that count (0 = not part of the picture after aligning)."""
        m = self._maps([as_bgr(image)])[0].astype(np.float32)
        if valid is not None:
            v = cv2.resize(valid, (m.shape[1], m.shape[0]),
                           interpolation=cv2.INTER_AREA)
            m = np.where(v >= 250, m, 0).astype(np.float32)
        flat = m.reshape(-1)
        k = max(3, int(round(0.002 * flat.size)))
        s = float(np.partition(flat, -k)[-k:].mean())
        h, w = image.shape[:2]
        return s, cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)

    def scores_of(self, images):
        return [self.score(im)[0] for im in images]

    def set_threshold(self, ok_images, ng_images=None, k=3.0):
        ok = self.scores_of(ok_images)
        info = {"k": k, "ok_scores": ok, "mode": "ok",
                "auto": auto_threshold(ok, k)}
        self.threshold = info["auto"]
        if ng_images:
            ng = self.scores_of(ng_images)
            self.threshold, clean = split_threshold(ok, ng, k)
            info.update(ng_scores=ng, clean=clean, mode="ok+ng")
        return info

    def judge(self, image, valid=None):
        s, heat = self.score(image, valid)
        t = self.threshold or 0.0
        return {"score": s, "threshold": t, "ratio": s / t if t else 0.0,
                "ok": t > 0 and s < t, "heat": heat}

    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        self._save_state(folder)
        self.meta.update(kind=self.kind, level=self.level, cfg=self.cfg,
                         threshold=self.threshold, params=self.p)
        tmp = os.path.join(folder, "engine.json.tmp")
        with open(tmp, "w") as f:
            json.dump(self.meta, f, indent=2, default=float)
        os.replace(tmp, os.path.join(folder, "engine.json"))

    @staticmethod
    def load(folder, device="auto"):
        with open(os.path.join(folder, "engine.json")) as f:
            meta = json.load(f)
        eng = make_engine(meta["kind"], meta["level"], device,
                          meta.get("params"))
        eng.cfg = dict(meta["cfg"])
        eng.threshold, eng.meta = meta.get("threshold"), meta
        eng._load_state(folder)
        return eng


def make_engine(kind, level=2, device="auto", params=None):
    if kind == "featcae":
        from .featcae import FeatCAEEngine as E
    elif kind == "patchcore":
        from .patchcore import PatchCoreEngine as E
    elif kind == "efficientad":
        from .efficientad import EfficientADEngine as E
    else:
        raise ValueError(f"unknown engine '{kind}'")
    return E(level, device, params)
