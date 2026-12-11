"""
model.py  -  the Colour Blob model (no Qt, can be tested alone).

What it learns from 2-10 marked shots of the fixed area (ROI):
  * BLOB TUBES       the colour of the blob.  In RGB a shadow mostly SCALES a
                     pixel (R,G,B -> k*R, k*G, k*B), so one shade of the blob
                     is a "tube" through the origin:
                        brightness  a  = how much darker / brighter than the
                                         taught colour (allowed range from
                                         the shots, widened by "light
                                         variation")
                        chroma      cd = how far the pixel is OFF the colour
                                         direction (the true colour error)
                     Several shades -> several tubes (k-means, 1-4).  Each
                     tube may BEND (dark pixels of a real blob are a bit
                     greyer than bright ones): the direction is fitted as a
                     function of brightness.
  * BACKGROUND TUBES the same for the background of the area (left out when
                     "background may change" is on: then only the blob
                     colour decides - a new background is never learned
                     wrong).
  * LOOK-UP TABLES   the tube decision for EVERY colour, computed once:
                     6 bit (64^3) for the Fast technique, 7 bit (128^3) for
                     the others.  A run then costs one table look-up per
                     pixel.
  * RANDOM FOREST    (Accurate / Max) a pixel classifier on colour + local
                     context (blurred colour, texture, edges), trained on the
                     shots and on copies with other light, colour cast and
                     shadow (augmentation).  Used only where the tubes are
                     unsure (edges, shadows), so it stays fast.

Techniques (the same training serves all four):
    fast      ~20 ms   6-bit table, one threshold, pixel area
    standard  ~100 ms  7-bit table, light blur, two thresholds (hysteresis),
                       glare filling, soft area
    accurate  ~300 ms  standard + per-picture colour adaptation (the light
                       of THIS picture is measured on the sure blob pixels and
                       corrected) + random forest on the unsure pixels
    shape     ~100-200 ms  SHAPE FINDER - a different approach for blobs
                       with a typical shape among look-alike colours (lens,
                       tongue, hole, dot): candidate regions at many grey /
                       colour levels (bridges to neighbours cut), each
                       described by size, shape, contrast to its ring, edge
                       and colour, a classifier trained on the marked
                       regions keeps the blob-like ones, the outline is
                       then set at the half-way edge
    max       ~500 ms  accurate + GrabCut boundary refinement + edge-aware
                       smoothing + strict / loose area band

Labels of a shot: uint8 picture, 0 = background, 255 = blob, 128 = ignore.
"""
import json
import math
import os
import time

import cv2
import numpy as np

MODEL_VERSION = 1
TIERS = ["fast", "standard", "shape", "accurate", "max"]
TIER_LABEL = {"fast": "Fast (~20 ms)", "standard": "Standard (~100 ms)",
              "shape": "Shape finder (~100-200 ms)",
              "accurate": "Accurate (~300 ms)", "max": "Max (~500 ms)"}
TIER_HELP = {
    "fast": "High contrast and stable light.  One table look-up per pixel, "
            "pixel area.",
    "standard": "Normal production, small light changes.  Soft area, glare "
                "filling, two thresholds.",
    "shape": "Blobs with a typical SHAPE among look-alike colours (lens, "
             "hole, round dot, pad).  Finds candidate regions at many "
             "levels, then a classifier trained on your marks keeps the "
             "ones that look like them: shape, size, darker/brighter than "
             "the surroundings, edge, colour.",
    "accurate": "Light / shadow changes, slightly different backgrounds.  "
                "Measures the light of every picture and corrects it; a "
                "trained pixel classifier decides the unsure edges.",
    "max": "Hard cases: gloss, weak contrast, irregular edges.  Accurate + "
           "boundary refinement + strict/loose area band."}

LAB_BG, LAB_IGNORE, LAB_BLOB = 0, 128, 255
NOISE = 3.0                 # camera noise (grey levels) in the chroma test

DEFAULTS = {
    # learning
    "light_var": 0.30,      # +- brightness change allowed (0.3 = 30 %)
    "color_var": 1.0,       # colour tolerance factor (0.6 strict .. 2.5 loose)
    "glossy": False,        # glare pixels are 'unknown' and filled
    "bg_may_change": False,  # True: only the blob colour decides
    "edge_band": 3,         # px around the drawn edge not used to learn
    "max_shades": 4,        # most blob shades (tubes)
    "noise": -1.0,          # camera-noise smoothing (blur sigma px) before
                            # the colour test; -1 = auto (chosen in training)
    # technique
    "tier": "auto",         # auto | fast | standard | accurate | max
    "area_tol_pct": 10.0,   # auto: worst area error allowed (%)
    "time_limit_ms": 200,   # auto: slowest allowed
    # blobs
    "thr_hi": 0.60,         # sure blob
    "thr_lo": 0.35,         # blob if connected to a sure blob
    "smooth": 1,            # open / close radius (px)
    "near_px": 0,           # >0: look for blobs only within this many px
                            # of where blobs were marked (search area)
    "grow_px": 6,           # how far (px) a blob may grow from its sure
                            # part into unsure pixels (0 = no limit)
    "fill_holes": True,
    "min_blob_area": 30,    # px; smaller = noise
    "merge_dist": 0,        # px; pieces closer than this are one blob
    "blob_id": "position",  # position | size (anywhere in the area)
    "shape_filter": False,  # keep only blobs shaped like the marked ones
    "keep_largest": False,  # with "Most blobs" N: keep the N largest, the
                            # smaller look-alikes are ignored (not NG)
    "shape_tol": 1.0,       # 0.5 strict .. 2 loose
    "size_tol": 0.35,       # +- size range around the marked blob sizes
                            # (shape filter on; 0 = size not checked)
    "max_blobs": 0,         # 0 = as many as taught
    "extra_blob_ng": True,  # a blob that is not taught -> NG
    "slot_tol_pct": 25.0,   # default +- area limit of a taught blob (%)
    "total_min": 0.0,       # px (0 = off)
    "total_max": 0.0,
    "mm_per_px": 0.0,       # 0 = report pixels only
    # safety
    "max_uncertain": 0.25,  # share of the area that is unsure -> NG
    "light_alarm": True,
    "drift_alarm": True,
    "slots": [],            # [{"center": [x, y], "area": a, "min": .., "max": ..}]
}


def params_of(setup):
    p = dict(DEFAULTS)
    for k, v in (setup or {}).items():
        if k in DEFAULTS:
            p[k] = v
    for k, d in DEFAULTS.items():
        if isinstance(d, bool):
            p[k] = bool(p[k])
        elif isinstance(d, int) and not isinstance(d, bool):
            try:
                p[k] = int(round(float(p[k])))
            except (TypeError, ValueError):
                p[k] = d
        elif isinstance(d, float):
            try:
                p[k] = float(p[k])
            except (TypeError, ValueError):
                p[k] = d
    p["thr_lo"] = min(p["thr_lo"], p["thr_hi"] - 0.02)
    return p


# =========================================================================
# helpers
# =========================================================================
def _bgr(img):
    if img is None:
        raise ValueError("no picture")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return img[..., :3].copy()
    return img


def _kern(r):
    r = max(0, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def split_labels(lab, band):
    """(pos, neg, blob, ignore) bool masks.  pos/neg leave a band of
    `band` px around the drawn edge out (hand-drawn edges are never exact)."""
    blob = lab == LAB_BLOB
    ign = lab == LAB_IGNORE
    if band > 0:
        k = _kern(band)
        inner = cv2.erode(blob.astype(np.uint8), k).astype(bool)
        outer = ~cv2.dilate(blob.astype(np.uint8), k).astype(bool)
    else:
        inner, outer = blob, ~blob
    return inner & ~ign, outer & ~ign & ~blob, blob, ign


def pre_smooth(img, sigma, fast=False):
    """Camera-noise smoothing before the colour test.  sigma 0 = only the
    light 3x3 blur of the standard techniques (none for Fast)."""
    sigma = float(sigma or 0.0)
    if sigma <= 0:
        return img if fast else cv2.GaussianBlur(img, (3, 3), 0)
    if fast:                                       # box blur: cheapest
        k = max(3, int(round(2 * sigma)) | 1)
        return cv2.blur(img, (k, k))
    return cv2.GaussianBlur(img, (0, 0), sigma)


def glare_mask(img, bright_ref=230.0):
    """Shine / glare: clipped pixels, or very bright with almost no colour."""
    mx = img.max(axis=2)
    mn = img.min(axis=2)
    sat = (mx.astype(np.int16) - mn) / np.maximum(mx, 1).astype(np.float32)
    return (mx >= 250) | ((mn >= max(200.0, bright_ref)) & (sat < 0.12))


# =========================================================================
# colour tubes
# =========================================================================
def _unit(v):
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.maximum(n, 1e-6), n[:, 0]


def fit_tubes(pix, k_max=4, color_var=1.0, light_var=0.3, seed=0):
    """Colour tubes of a set of pixels (N x 3, BGR).  Returns a list of
    dicts (d0, s, ref, tau0, a_lo, a_hi, w)."""
    pix = np.asarray(pix, np.float32)
    if len(pix) < 40:
        return []
    rng = np.random.default_rng(seed)
    if len(pix) > 40000:
        pix = pix[rng.choice(len(pix), 40000, replace=False)]
    u, n = _unit(pix)
    ok = n >= 12                         # dark pixels: chroma is noise
    if ok.sum() < 30:
        ok = n >= 3
    U = u[ok].astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    best_lab, prev = np.zeros(len(U), np.int32), None
    k_use = 1
    for k in range(1, max(1, int(k_max)) + 1):
        if len(U) < 20 * k:
            break
        cv2.setRNGSeed(seed)
        comp, lab, _c = cv2.kmeans(U, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        lab = lab[:, 0]
        if k > 1:
            share = np.bincount(lab, minlength=k) / float(len(lab))
            if prev is not None and (comp > 0.55 * prev or share.min() < 0.04):
                break
        prev = max(comp, 1e-9)
        best_lab, k_use = lab, k
    # every pixel (dark ones too) goes to its nearest cluster
    cents = np.array([U[best_lab == j].mean(0) for j in range(k_use)],
                     np.float32)
    cents /= np.linalg.norm(cents, axis=1, keepdims=True)
    lab_all = np.argmax(u @ cents.T, axis=1)
    tubes = []
    for j in range(k_use):
        v = pix[lab_all == j]
        if len(v) < 20:
            continue
        uj, nj = _unit(v)
        d0 = cents[j].astype(np.float64)
        t = v @ d0
        ref = float(np.median(t[t > 0])) if (t > 0).any() else 1.0
        a = t / max(ref, 1e-3)
        # bend: direction as a function of brightness  u ~ d0 + (a-1) s
        s = np.zeros(3)
        da = a - 1.0
        bright_ok = nj >= 12
        if bright_ok.sum() > 50 and np.std(da[bright_ok]) > 0.08:
            dd = da[bright_ok]
            s = ((uj[bright_ok] - d0) * dd[:, None]).sum(0) / max(
                float((dd ** 2).sum()), 1e-6)
            s -= (s @ d0) * d0           # only the colour turns
            ns = np.linalg.norm(s)
            if ns > 0.6:
                s *= 0.6 / ns
        tube = {"d0": d0.tolist(), "s": s.tolist(), "ref": ref, "tau0": 0.05,
                "a_lo": 0.1, "a_hi": 2.0, "w": float(len(v)) / len(pix)}
        cd, aa = _tube_cd(v, tube)
        tt = np.maximum(aa * ref, 1.0)
        excess = np.maximum(cd - NOISE / tt, 0.0)
        tube["tau0"] = float(max(0.015, np.percentile(excess, 97))
                             * max(0.2, float(color_var)))
        lo, hi = np.percentile(aa, [0.5, 99.5])
        tube["a_lo"] = float(max(0.03, lo * (1.0 - float(light_var))))
        tube["a_hi"] = float(hi * (1.0 + float(light_var)))
        tubes.append(tube)
    return tubes


def _tube_cd(v, tube):
    """(relative chroma distance, brightness a) of pixels v (N x 3)."""
    d0 = np.asarray(tube["d0"], np.float32)
    s = np.asarray(tube["s"], np.float32)
    ref = float(tube["ref"])
    t0 = v @ d0
    if np.any(s):
        a0 = np.clip(t0 / ref, 0.3, 2.5)
        d = d0[None, :] + (a0 - 1.0)[:, None] * s[None, :]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        t = (v * d).sum(1)
    else:
        d = d0[None, :]
        t = t0
    perp = v - t[:, None] * d
    cd = np.linalg.norm(perp, axis=1) / np.maximum(t, 1.0)
    return cd, t / ref


def tube_distance(v, tube):
    """Normalised distance to a tube (1 = at the learned limit)."""
    cd, a = _tube_cd(v, tube)
    t = np.maximum(a * float(tube["ref"]), 1.0)
    tau = float(tube["tau0"]) + NOISE / t
    dc = cd / tau
    lo, hi = float(tube["a_lo"]), float(tube["a_hi"])
    db = np.where(a < lo, np.log(lo / np.maximum(a, 1e-3)) / 0.12,
                  np.where(a > hi, np.log(np.maximum(a, 1e-3) / hi) / 0.12,
                           0.0))
    return np.sqrt(dc * dc + db * db)


def tube_scores(v, tubes_b, tubes_g):
    """(p two-class, p one-class, index of nearest blob tube) for pixels."""
    n = len(v)
    if not tubes_b:
        z = np.zeros(n, np.float32)
        return z, z, np.zeros(n, np.uint8)
    D = np.stack([tube_distance(v, t) for t in tubes_b], 1)
    idx = np.argmin(D, 1).astype(np.uint8)
    db = D[np.arange(n), idx]
    p1 = np.exp(-0.5 * db * db)
    if tubes_g:
        dg = np.min(np.stack([tube_distance(v, t) for t in tubes_g], 1), 1)
        q = 1.0 / (1.0 + np.exp(np.clip(-2.0 * (dg - db), -30, 30)))
        p = np.exp(-0.5 * (db / 1.6) ** 2) * q
    else:
        p = p1
    return p.astype(np.float32), p1.astype(np.float32), idx


def build_lut(tubes_b, tubes_g, bits):
    """Tables for every colour: (p, p1, tube index), uint8, (2^bits)^3."""
    n = 1 << bits
    step = 256.0 / n
    c = (np.arange(n, dtype=np.float32) + 0.5) * step
    out_p = np.zeros(n ** 3, np.uint8)
    out_p1 = np.zeros(n ** 3, np.uint8)
    out_t = np.zeros(n ** 3, np.uint8)
    bb, gg = np.meshgrid(c, c, indexing="ij")
    plane = np.stack([bb.ravel(), gg.ravel()], 1)        # (n*n, 2)  b, g
    chunk = max(1, 262144 // (n * n))
    for r0 in range(0, n, chunk):
        rs = c[r0:r0 + chunk]
        v = np.concatenate([np.repeat(plane, len(rs), 0),
                            np.tile(rs, n * n)[:, None]], 1)
        # index layout: (b << 2bits) | (g << bits) | r
        p, p1, t = tube_scores(v, tubes_b, tubes_g)
        bi = np.repeat(np.arange(n * n), len(rs))
        ri = np.tile(np.arange(r0, r0 + len(rs)), n * n)
        ix = bi * n + ri
        out_p[ix] = np.clip(p * 255 + 0.5, 0, 255).astype(np.uint8)
        out_p1[ix] = np.clip(p1 * 255 + 0.5, 0, 255).astype(np.uint8)
        out_t[ix] = t
    return out_p, out_p1, out_t


def lut_index(img, bits):
    sh = 8 - bits
    b = (img[..., 0] >> sh).astype(np.uint32)
    g = (img[..., 1] >> sh).astype(np.uint32)
    r = (img[..., 2] >> sh).astype(np.uint32)
    return (b << (2 * bits)) | (g << bits) | r


# =========================================================================
# random forest features
# =========================================================================
N_FEAT = 11


def features(img, P, P1):
    """Per-pixel features (H*W x N_FEAT float32) of one picture at working
    size.  P / P1 = tube scores (0..1 float32)."""
    f = img.astype(np.float32)
    S = f.sum(2) + 3.0
    r = f[..., 2] / S
    g = f[..., 1] / S
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(cv2.GaussianBlur(gray, (0, 0), 1.0), cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(cv2.GaussianBlur(gray, (0, 0), 1.0), cv2.CV_32F, 0, 1)
    grad = np.sqrt(gx * gx + gy * gy) / (cv2.GaussianBlur(gray, (0, 0), 3)
                                          + 8.0)
    mu = cv2.blur(gray, (5, 5))
    sd = np.sqrt(np.maximum(cv2.blur(gray * gray, (5, 5)) - mu * mu, 0)) / (
        mu + 8.0)
    F = np.stack([r, g, np.log(S) * 0.25, P, P1,
                  cv2.GaussianBlur(P, (0, 0), 2), cv2.GaussianBlur(P, (0, 0), 5),
                  cv2.GaussianBlur(r, (0, 0), 3), cv2.GaussianBlur(g, (0, 0), 3),
                  grad, sd], 2)
    return F.reshape(-1, N_FEAT).astype(np.float32)


def augment(img, rng, light_var, color_var):
    """A copy with other light, colour cast, gamma and maybe a shadow."""
    f = img.astype(np.float32)
    gain = rng.uniform(1.0 - light_var, 1.0 + light_var)
    cast = np.clip(rng.normal(1.0, 0.03 * color_var, 3), 0.85, 1.15)
    f = f * gain * cast[None, None, :]
    gam = rng.uniform(0.85, 1.15)
    f = 255.0 * np.power(np.clip(f / 255.0, 0, 1), gam)
    if rng.random() < 0.5:                       # soft shadow ramp
        h, w = f.shape[:2]
        ang = rng.uniform(0, 2 * math.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ramp = (xx * math.cos(ang) + yy * math.sin(ang))
        ramp = (ramp - ramp.min()) / max(1e-6, float(np.ptp(ramp)))
        depth = rng.uniform(0.15, 0.5) * max(0.3, light_var / 0.3)
        f = f * (1.0 - min(0.7, depth) * ramp)[..., None]
    return np.clip(f + rng.normal(0, 1.5, f.shape), 0, 255).astype(np.uint8)


# =========================================================================
# pixel classifier: OpenCV forest -> scikit-learn forest -> numpy network
# (some OpenCV builds have no cv2.ml.RTrees; training must never fail
#  because of that)
# =========================================================================
class PixelClassifier:
    """predict(X) -> probability of 'blob' (float32).
    kind: cv_forest | sk_forest | mlp."""
    BASE = ("rf.xml", "rf_sk.pkl", "mlp.npz")
    FILES = BASE

    def __init__(self, prefix=""):
        self.kind = None
        self.m = None
        self.prefix = prefix
        self.FILES = tuple(prefix + f for f in self.BASE)

    def _f(self, folder, name):
        return os.path.join(folder, self.prefix + name)

    def fit(self, X, y):
        errs = []
        for kind, fn in (("cv_forest", self._fit_cv),
                         ("sk_forest", self._fit_sk),
                         ("mlp", self._fit_mlp)):
            try:
                fn(X, y)
                self.kind = kind
                return self
            except Exception as e:                       # noqa: BLE001
                errs.append(f"{kind}: {type(e).__name__}: {e}")
        raise RuntimeError("no pixel classifier could be trained ("
                           + "; ".join(errs) + ")")

    def _fit_cv(self, X, y):
        ml = getattr(cv2, "ml", None)
        make = getattr(ml, "RTrees_create", None) if ml is not None else None
        if make is None:
            raise RuntimeError("this OpenCV has no cv2.ml.RTrees")
        rf = make()
        rf.setMaxDepth(12)
        rf.setMinSampleCount(8)
        rf.setActiveVarCount(4)
        rf.setCalculateVarImportance(False)
        rf.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 40, 0))
        rf.train(X, cv2.ml.ROW_SAMPLE, y)
        self.m = rf

    def _fit_sk(self, X, y):
        from sklearn.ensemble import ExtraTreesClassifier
        m = ExtraTreesClassifier(n_estimators=40, max_depth=12,
                                 min_samples_leaf=4, n_jobs=-1,
                                 random_state=0)
        m.fit(X, y)
        self.m = m

    def _fit_mlp(self, X, y):
        """Small network (features-32-16-1), Adam, numpy only."""
        rng = np.random.default_rng(0)
        mu = X.mean(0)
        sd = X.std(0) + 1e-6
        Z = ((X - mu) / sd).astype(np.float32)
        t = y.astype(np.float32)[:, None]
        sizes = [Z.shape[1], 32, 16, 1]
        W = [rng.normal(0, np.sqrt(2.0 / a), (a, b)).astype(np.float32)
             for a, b in zip(sizes[:-1], sizes[1:])]
        B = [np.zeros(b, np.float32) for b in sizes[1:]]
        mW = [np.zeros_like(w) for w in W]
        vW = [np.zeros_like(w) for w in W]
        mB = [np.zeros_like(b) for b in B]
        vB = [np.zeros_like(b) for b in B]
        lr, b1, b2, step = 3e-3, 0.9, 0.999, 0
        n = len(Z)
        bs = min(2048, n)
        for _epoch in range(25):
            order = rng.permutation(n)
            for k in range(0, n, bs):
                idx = order[k:k + bs]
                a0 = Z[idx]
                h1 = np.maximum(a0 @ W[0] + B[0], 0)
                h2 = np.maximum(h1 @ W[1] + B[1], 0)
                o = 1.0 / (1.0 + np.exp(-np.clip(h2 @ W[2] + B[2], -30, 30)))
                g3 = (o - t[idx]) / len(idx)
                g2 = (g3 @ W[2].T) * (h2 > 0)
                g1 = (g2 @ W[1].T) * (h1 > 0)
                gW = [a0.T @ g1, h1.T @ g2, h2.T @ g3]
                gB = [g1.sum(0), g2.sum(0), g3.sum(0)]
                step += 1
                c1, c2 = 1 - b1 ** step, 1 - b2 ** step
                for i in range(3):
                    mW[i] = b1 * mW[i] + (1 - b1) * gW[i]
                    vW[i] = b2 * vW[i] + (1 - b2) * gW[i] ** 2
                    mB[i] = b1 * mB[i] + (1 - b1) * gB[i]
                    vB[i] = b2 * vB[i] + (1 - b2) * gB[i] ** 2
                    W[i] -= lr * (mW[i] / c1) / (np.sqrt(vW[i] / c2) + 1e-8)
                    B[i] -= lr * (mB[i] / c1) / (np.sqrt(vB[i] / c2) + 1e-8)
        self.m = {"mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
                  "W": W, "B": B}

    def predict(self, X):
        if self.kind == "cv_forest":
            votes = self.m.getVotes(X, 0)
            cls = list(votes[0])
            v = votes[1:].astype(np.float32)
            tot = np.maximum(v.sum(1), 1.0)
            return (v[:, cls.index(1)] / tot if 1 in cls
                    else np.zeros(len(X), np.float32))
        if self.kind == "sk_forest":
            pr = self.m.predict_proba(X)
            cls = list(self.m.classes_)
            return (pr[:, cls.index(1)].astype(np.float32) if 1 in cls
                    else np.zeros(len(X), np.float32))
        if self.kind == "mlp":
            d = self.m
            Z = (X - d["mu"]) / d["sd"]
            h = np.maximum(Z @ d["W"][0] + d["B"][0], 0)
            h = np.maximum(h @ d["W"][1] + d["B"][1], 0)
            o = (h @ d["W"][2] + d["B"][2])[:, 0]
            return (1.0 / (1.0 + np.exp(-np.clip(o, -30, 30)))).astype(
                np.float32)
        return np.zeros(len(X), np.float32)

    def save(self, folder):
        for f in self.FILES:                 # only the current one stays
            try:
                os.remove(os.path.join(folder, f))
            except OSError:
                pass
        if self.kind == "cv_forest":
            self.m.save(self._f(folder, "rf.xml"))
        elif self.kind == "sk_forest":
            import pickle
            with open(self._f(folder, "rf_sk.pkl"), "wb") as f:
                pickle.dump(self.m, f)
        elif self.kind == "mlp":
            d = self.m
            np.savez(self._f(folder, "mlp.npz"), mu=d["mu"], sd=d["sd"],
                     **{f"W{i}": w for i, w in enumerate(d["W"])},
                     **{f"B{i}": b for i, b in enumerate(d["B"])})

    @classmethod
    def load(cls, folder, kind, prefix=""):
        """None when the file is missing or this PC cannot read it (then
        Accurate / Max run without the classifier)."""
        c = cls(prefix)
        try:
            if kind == "cv_forest":
                c.m = cv2.ml.RTrees_load(c._f(folder, "rf.xml"))
            elif kind == "sk_forest":
                import pickle
                with open(c._f(folder, "rf_sk.pkl"), "rb") as f:
                    c.m = pickle.load(f)
            elif kind == "mlp":
                z = np.load(c._f(folder, "mlp.npz"))
                c.m = {"mu": z["mu"], "sd": z["sd"],
                       "W": [z[f"W{i}"] for i in range(3)],
                       "B": [z[f"B{i}"] for i in range(3)]}
            else:
                return None
        except Exception:                                # noqa: BLE001
            return None
        c.kind = kind
        return c


# =========================================================================
# shape finder: candidate regions + region classifier
# =========================================================================
N_REG_LEVELS = 24


def region_candidates(gray, P, a_lo, a_hi, a_ref):
    """Candidate regions [(mask crop uint8, x, y, area)] of one picture:
    connected regions of the picture thresholded at many grey levels (dark
    AND bright), of local dark / bright spots and of the colour score, each
    also with thin bridges cut (a lens touching dark hair separates at some
    level).  Only regions of a plausible size are kept."""
    g = cv2.GaussianBlur(gray, (0, 0), 1.0)
    cands, seen = [], set()
    q = max(1, int(a_ref / 40))

    def add(m):
        n, lab, st, _c = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            x, y, ww, hh, a = (int(v) for v in st[i])
            if a < a_lo or a > a_hi:
                continue
            key = (x // 2, y // 2, ww // 2, hh // 2, a // q)
            if key in seen:
                continue
            seen.add(key)
            cands.append(((lab[y:y + hh, x:x + ww] == i).astype(np.uint8),
                          x, y, a))

    rr = max(1, int(round(0.12 * math.sqrt(a_ref / math.pi))))
    k1, k2 = _kern(rr), _kern(2 * rr)
    levels = np.unique(np.percentile(
        g, np.linspace(2, 98, N_REG_LEVELS)).astype(int))
    for t in levels:
        for m in (g <= t, g >= t):
            m = m.astype(np.uint8)
            add(m)
            add(cv2.morphologyEx(m, cv2.MORPH_OPEN, k1))
            add(cv2.morphologyEx(m, cv2.MORPH_OPEN, k2))
    gf = g.astype(np.float32)
    for f in (2, 4):
        bs = max(3, int(math.sqrt(a_ref) * f) | 1)
        bg = cv2.blur(gf, (bs, bs))
        for d in (6, 12, 20):
            add((gf < bg - d).astype(np.uint8))
            add((gf > bg + d).astype(np.uint8))
    if P is not None:
        for t in (0.2, 0.35, 0.5, 0.65, 0.8):
            m = (P >= t).astype(np.uint8)
            add(m)
            add(cv2.morphologyEx(m, cv2.MORPH_OPEN, k1))
    return cands


def region_features(img, gray, grad, P, P1, mc, x, y, a, a_ref):
    """Numbers that describe one candidate region: size (to the marked
    size), shape, brightness and colour inside vs. a ring around it, edge
    strength on its outline, colour score."""
    h, w = gray.shape
    hh, ww = mc.shape
    cnts, _ = cv2.findContours(mc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    ha = max(cv2.contourArea(hull), 1.0)
    hp = cv2.arcLength(hull, True)
    circ = min(1.0, 4 * math.pi * ha / max(hp * hp, 1.0))
    solid = min(1.0, a / ha)
    if len(c) >= 5:
        (_q, (rw, rh), _an) = cv2.minAreaRect(c)
        asp = min(rw, rh) / max(rw, rh, 1e-6)
    else:
        asp = 1.0
    hu0 = -math.log10(max(float(cv2.HuMoments(
        cv2.moments(mc, True)).ravel()[0]), 1e-30))
    r = max(2, int(round(0.35 * math.sqrt(a / math.pi))))
    x0, y0 = max(0, x - r - 1), max(0, y - r - 1)
    x1, y1 = min(w, x + ww + r + 1), min(h, y + hh + r + 1)
    full = np.zeros((y1 - y0, x1 - x0), np.uint8)
    full[y - y0:y - y0 + hh, x - x0:x - x0 + ww] = mc
    inn = full > 0
    ring = (cv2.dilate(full, _kern(r)) > 0) & ~inn
    has_ring = bool(ring.any())
    G = gray[y0:y1, x0:x1].astype(np.float32)
    C = img[y0:y1, x0:x1].astype(np.float32)
    gi = float(G[inn].mean())
    go = float(G[ring].mean()) if has_ring else gi
    edge = cv2.morphologyEx(full, cv2.MORPH_GRADIENT, _kern(1)) > 0
    ge = float(grad[y0:y1, x0:x1][edge].mean()) if edge.any() else 0.0
    ci = C[inn].mean(0)
    co = C[ring].mean(0) if has_ring else ci
    s = float(ci.sum()) + 3.0
    mid = float((G[ring] < gi + 0.5 * (go - gi)).mean()) if has_ring else 0.0
    Pc, P1c = P[y0:y1, x0:x1], P1[y0:y1, x0:x1]
    return np.array([
        math.log(a / a_ref), circ, solid, asp, hu0,
        gi / 255.0, (gi - go) / 255.0, float(G[inn].std()) / (gi + 8.0),
        ge / (gi + go + 16.0), ci[2] / s, ci[1] / s,
        (ci[2] - co[2]) / 255.0, (ci[1] - co[1]) / 255.0,
        (ci[0] - co[0]) / 255.0, mid,
        float(Pc[inn].mean()), float(Pc[ring].mean()) if has_ring else 0.0,
        float(P1c[inn].mean()), float(P1c[ring].mean()) if has_ring else 0.0],
        np.float32)


# =========================================================================
# result of one picture
# =========================================================================
def _outer(m):
    """Largest outer contour of a 0/1 mask (or None)."""
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    return max(cnts, key=cv2.contourArea) if cnts else None


def shape_desc(cnt, area):
    """Shape of one blob, independent of position, size and rotation:
    roundness (on the convex outline, so a ragged pixel edge does not
    count), solidity (dents), aspect ratio, first Hu moment (spread)."""
    area = float(max(area, 1.0))
    hull = cv2.convexHull(cnt)
    h_area = max(cv2.contourArea(hull), 1.0)
    h_per = cv2.arcLength(hull, True)
    circ = float(min(1.0, 4 * math.pi * h_area / max(h_per * h_per, 1.0)))
    solid = float(min(1.0, area / h_area))
    if len(cnt) >= 5:
        (_c, (w, h), _a) = cv2.minAreaRect(cnt)
        aspect = float(min(w, h) / max(w, h, 1e-6))
    else:
        aspect = 1.0
    hu0 = float(cv2.HuMoments(cv2.moments(cnt)).ravel()[0])
    hu0 = -math.log10(hu0) if hu0 > 1e-30 else 0.0
    return {"area": area, "circ": round(circ, 4), "solid": round(solid, 4),
            "aspect": round(aspect, 4), "hu": [round(hu0, 4)]}


def shape_distance(d, ref):
    """0 = same shape, 1 = at the edge of 'similar' (tolerance 1)."""
    return max(abs(d["circ"] - ref["circ"]) / 0.12,
               abs(d["solid"] - ref["solid"]) / 0.10,
               abs(d["aspect"] - ref["aspect"]) / 0.20,
               abs(d["hu"][0] - ref["hu"][0]) / 0.08)


class Result:
    """What predict() found.  blobs: list of dicts
       {area (soft px), area_px (pixel count), strict, loose, centroid,
        bbox (x, y, w, h), contour (N x 2 int), score}"""

    def __init__(self):
        self.blobs = []
        self.mask = None
        self.prob = None
        self.ms = 0.0
        self.tier = ""
        self.uncertain = 0.0
        self.glare = 0.0
        self.gray = 0.0
        self.drift = 0.0
        self.drift_bad = False
        self.adapted = False
        self.rejected = []        # [{"contour", "why"}] not blob-shaped


# =========================================================================
# the model
# =========================================================================
class ColourBlobModel:
    def __init__(self, params=None):
        self.p = params_of(params)
        self.tubes_b, self.tubes_g = [], []
        self.lut6 = self.lut7 = self.lut7_p1 = self.lut7_t = None
        self.rf = None
        self.rf_trees = 0
        self.gray_range = (0.0, 255.0)
        self.bright_p99 = 230.0
        self.size = None                  # (w, h) of the area
        self.sigma = 0.0                  # noise smoothing used
        self.where = None                 # uint8: where blobs were marked
        self.shapes = []                  # shape_desc of every marked blob
        self.reg = None                   # shape finder classifier
        self.reg_info = {}                # a_ref, a_lo, a_hi, grow
        self.report = {}

    # ------------------------------------------------------------ train
    def train(self, shots, labels, rf=True, log=None):
        """shots: [BGR picture], labels: [uint8 0/128/255] (same sizes)."""
        t_start = time.time()
        p = self.p
        if not shots:
            raise ValueError("no shots")
        for img, lab in zip(shots, labels):
            if lab.shape[:2] != _bgr(img).shape[:2]:
                raise ValueError("a mark does not have the size of its shot")
        self.sigma = float(p["noise"])
        noise_scores = None
        if self.sigma < 0:                         # auto: best separation
            self.sigma, noise_scores = self._choose_noise(shots, labels)
        if log:
            log(f"camera-noise smoothing: {self.sigma:g} px"
                + (" (auto: " + ", ".join(f"{s:g}px {100 * v:.1f}%"
                                          for s, v in noise_scores) +
                   " colour errors)" if noise_scores else ""))
        pos_pix, neg_pix, grays, brights = [], [], [], []
        n_pos = n_neg = 0
        for img0, lab in zip(shots, labels):
            # colours are learned from the NOISIEST picture a technique sees
            # (Fast: raw or box blur), so no technique finds them too tight
            img = pre_smooth(_bgr(img0), self.sigma, fast=True)
            grays.append(float(cv2.cvtColor(_bgr(img0),
                                            cv2.COLOR_BGR2GRAY).mean()))
            band = p["edge_band"] + int(math.ceil(1.5 * self.sigma))
            n_blob = int((lab == LAB_BLOB).sum())
            while True:
                pos, neg, _b, _i = split_labels(lab, band)
                # small blobs: a wide band would leave almost nothing to
                # learn from - keep at least a third of the marked pixels
                if band <= 0 or pos.sum() >= 0.33 * n_blob:
                    break
                band -= 1
            if pos.sum() < 10:                    # tiny blob: use it all
                pos = (lab == LAB_BLOB)
            pos_pix.append(img[pos].reshape(-1, 3))
            neg_pix.append(img[neg].reshape(-1, 3))
            n_pos += int(pos.sum())
            n_neg += int(neg.sum())
            if pos.any():
                brights.append(float(np.percentile(img[pos].max(1), 99)))
        if n_pos < 40:
            raise ValueError("mark the blob in the shots first (too few "
                             "blob pixels)")
        self.size = (int(shots[0].shape[1]), int(shots[0].shape[0]))
        where = np.zeros(labels[0].shape[:2], np.uint8)
        for lab in labels:
            if lab.shape[:2] == where.shape:
                where |= (lab == LAB_BLOB).astype(np.uint8)
        self.where = where
        self.shapes = []
        for lab in labels:
            m = (lab == LAB_BLOB).astype(np.uint8)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
            for c in cnts:
                a = cv2.contourArea(c)
                if a >= max(1, int(p["min_blob_area"])):
                    self.shapes.append(shape_desc(c, float(
                        cv2.drawContours(np.zeros_like(m), [c], -1, 1,
                                         -1).sum())))
        if log and self.shapes:
            log(f"{len(self.shapes)} marked blob shape(s) learned: roundness "
                f"{min(s['circ'] for s in self.shapes):.2f}-"
                f"{max(s['circ'] for s in self.shapes):.2f}, size "
                f"{min(s['area'] for s in self.shapes):.0f}-"
                f"{max(s['area'] for s in self.shapes):.0f} px")
        P = np.concatenate(pos_pix).astype(np.float32)
        N = np.concatenate(neg_pix).astype(np.float32) if n_neg else \
            np.zeros((0, 3), np.float32)
        self.tubes_b = fit_tubes(P, p["max_shades"], p["color_var"],
                                 p["light_var"], seed=1)
        self.tubes_g = [] if (p["bg_may_change"] or len(N) < 40) else \
            fit_tubes(N, 6, 1.0, p["light_var"], seed=2)
        if log:
            log(f"blob colour: {len(self.tubes_b)} shade(s); background: "
                + (f"{len(self.tubes_g)} colour(s)" if self.tubes_g else
                   "not used (may change)" if p["bg_may_change"] else
                   "too little marked"))
        self.lut6 = build_lut(self.tubes_b, self.tubes_g, 6)[0]
        self.lut7, self.lut7_p1, self.lut7_t = build_lut(
            self.tubes_b, self.tubes_g, 7)
        self.gray_range = (min(grays), max(grays))
        self.bright_p99 = float(np.median(brights)) if brights else 230.0
        # how well the colours separate (on the training pixels)
        rng = np.random.default_rng(3)
        ps = P[rng.choice(len(P), min(len(P), 20000), replace=False)]
        pb = tube_scores(ps, self.tubes_b, self.tubes_g)[0]
        miss = float((pb < p["thr_lo"]).mean())
        false = 0.0
        if len(N):
            ns = N[rng.choice(len(N), min(len(N), 20000), replace=False)]
            false = float((tube_scores(ns, self.tubes_b,
                                       self.tubes_g)[0] >= p["thr_hi"]).mean())
        self.report = {"shades": len(self.tubes_b),
                       "bg_colours": len(self.tubes_g),
                       "blob_px": n_pos, "bg_px": n_neg,
                       "colour_miss_pct": round(100 * miss, 2),
                       "colour_false_pct": round(100 * false, 2),
                       "shots": len(shots), "noise_sigma": self.sigma}
        self.rf = None
        if rf and n_pos >= 150 and n_neg >= 150:
            try:
                self._train_rf(shots, labels, log)
            except Exception as e:                       # noqa: BLE001
                self.rf = None
                if log:
                    log(f"pixel classifier not used: {type(e).__name__}: {e}")
        self.report["rf"] = self.rf is not None
        self.report["rf_kind"] = self.rf.kind if self.rf is not None else None
        self.reg, self.reg_info = None, {}
        if rf:
            try:
                self._train_regions(shots, labels, log)
            except Exception as e:                       # noqa: BLE001
                self.reg = None
                if log:
                    log(f"shape finder not used: {type(e).__name__}: {e}")
        self.report["shape_finder"] = self.reg is not None
        self.report["seconds"] = round(time.time() - t_start, 1)
        return self.report

    def search_mask(self, shape):
        """1 where a blob may be (marked places + near_px), else 0; None =
        everywhere.  A picture of another size (area cut by the picture
        edge) is searched everywhere."""
        r = int(self.p.get("near_px", 0) or 0)
        if r <= 0 or self.where is None or self.where.shape != shape[:2] \
                or not self.where.any():
            return None
        key = (r, shape[:2])
        if getattr(self, "_near_key", None) != key:
            self._near = (cv2.dilate(self.where, _kern(r)) > 0).astype(
                np.float32)
            self._near_key = key
        return self._near

    def _choose_noise(self, shots, labels):
        """The smoothing that separates blob and background colours best on
        the marked pixels.  Never so strong that the smallest blob melts."""
        p = self.p
        areas = [a for lab in labels for _c, a, _b in
                 mask_blobs(lab, {"min_blob_area": 1, "merge_dist": 0})]
        s_max = max(1.0, math.sqrt(min(areas)) / 5.0) if areas else 1.0
        rng = np.random.default_rng(11)
        scores = []
        for sig in NOISE_STEPS:
            if sig > s_max:
                break
            P, N = [], []
            for img, lab in zip(shots, labels):
                im = pre_smooth(_bgr(img), sig, fast=True)
                pos, neg, _b, _i = split_labels(
                    lab, p["edge_band"] + int(math.ceil(1.5 * sig)))
                P.append(im[pos].reshape(-1, 3))
                N.append(im[neg].reshape(-1, 3))
            P = np.concatenate(P).astype(np.float32)
            N = np.concatenate(N).astype(np.float32)
            if len(P) < 40:
                continue
            P = P[rng.choice(len(P), min(len(P), 15000), replace=False)]
            if len(N):
                N = N[rng.choice(len(N), min(len(N), 15000), replace=False)]
            tb = fit_tubes(P, p["max_shades"], p["color_var"],
                           p["light_var"], seed=1)
            tg = [] if (p["bg_may_change"] or len(N) < 40) else \
                fit_tubes(N, 6, 1.0, p["light_var"], seed=2)
            miss = float((tube_scores(P, tb, tg)[0] < p["thr_lo"]).mean())
            false = float((tube_scores(N, tb, tg)[0] >= p["thr_hi"]).mean()) \
                if len(N) else 0.0
            scores.append((sig, miss + false))
        if not scores:
            return 0.0, None
        best = min(scores, key=lambda t: t[1] + 0.004 * t[0])
        return best[0], scores

    def _work_scale(self, h, w, budget=160000):
        return min(1.0, math.sqrt(budget / float(max(1, h * w))))

    def _lookup7(self, img):
        ix = lut_index(img, 7)
        return (self.lut7[ix].astype(np.float32) * (1 / 255.0),
                self.lut7_p1[ix].astype(np.float32) * (1 / 255.0),
                self.lut7_t[ix])

    def _train_rf(self, shots, labels, log=None):
        p = self.p
        rng = np.random.default_rng(7)
        Xs, ys = [], []
        per = 3500
        for img, lab in zip(shots, labels):
            img = _bgr(img)
            h, w = img.shape[:2]
            ws = self._work_scale(h, w)
            # the classifier must learn the edge itself: only a thin band
            # (a third of the colour band) is left out here
            pos, neg, _b, _i = split_labels(lab, max(1, p["edge_band"] // 3))
            ring = cv2.dilate((lab == LAB_BLOB).astype(np.uint8),
                              _kern(p["edge_band"] + 8)).astype(bool) & neg
            if ws < 1:
                sz = (max(8, int(round(w * ws))), max(8, int(round(h * ws))))
                ring = cv2.resize(ring.astype(np.uint8), sz,
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
                pos = cv2.resize(pos.astype(np.uint8), sz,
                                 interpolation=cv2.INTER_NEAREST).astype(bool)
                neg = cv2.resize(neg.astype(np.uint8), sz,
                                 interpolation=cv2.INTER_NEAREST).astype(bool)
            for k in range(4):
                src = img if k == 0 else augment(img, rng, p["light_var"],
                                                 p["color_var"])
                src = pre_smooth(src, self.sigma)
                if ws < 1:
                    src = cv2.resize(src, (pos.shape[1], pos.shape[0]),
                                     interpolation=cv2.INTER_AREA)
                P, P1, _t = self._lookup7(src)
                F = features(src, P, P1)
                pi = np.flatnonzero(pos.ravel())
                ni = np.flatnonzero(neg.ravel())
                if len(pi) == 0 or len(ni) == 0:
                    continue
                # hard background: looks a bit like blob, or lies right
                # next to it (its blurred context looks like blob)
                hard = ni[(P.ravel()[ni] >= 0.05) | ring.ravel()[ni]]
                take_p = rng.choice(pi, min(per, len(pi)), replace=False)
                nh = min(per // 2, len(hard))
                take_h = rng.choice(hard, nh, replace=False) if nh else \
                    np.zeros(0, int)
                take_n = rng.choice(ni, min(per - nh, len(ni)), replace=False)
                idx = np.concatenate([take_p, take_h, take_n])
                Xs.append(F[idx])
                ys.append(np.concatenate([np.ones(len(take_p), np.int32),
                                          np.zeros(nh + len(take_n),
                                                   np.int32)]))
        if not Xs:
            return
        X = np.concatenate(Xs).astype(np.float32)
        y = np.concatenate(ys).astype(np.int32)
        try:
            self.rf = PixelClassifier().fit(X, y)
        except Exception as e:                           # noqa: BLE001
            self.rf = None                   # Accurate / Max work without it
            if log:
                log(f"pixel classifier not used: {e}")
            return
        self.rf_trees = 40
        if log:
            log(f"pixel classifier ({self.rf.kind}) trained on {len(y)} "
                f"pixels ({int(y.sum())} blob)")

    def _rf_prob(self, X):
        return self.rf.predict(X)

    # ------------------------------------------------------ shape finder
    def _reg_scale(self, h, w):
        a_ref = float(self.reg_info.get("a_ref", 400.0))
        s = min(1.0, math.sqrt(160000.0 / float(max(1, h * w))))
        return min(1.0, max(s, math.sqrt(150.0 / max(a_ref, 1.0))))

    def _reg_inputs(self, img):
        """Working-size picture, grey, gradient and colour scores."""
        img = _bgr(img)
        h, w = img.shape[:2]
        s = self._reg_scale(h, w)
        src = pre_smooth(img, self.sigma)
        P, P1, _t = self._lookup7(src)
        if s < 1:
            sz = (max(8, int(round(w * s))), max(8, int(round(h * s))))
            img = cv2.resize(img, sz, interpolation=cv2.INTER_AREA)
            P = cv2.resize(P, sz, interpolation=cv2.INTER_AREA)
            P1 = cv2.resize(P1, sz, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gb = cv2.GaussianBlur(gray, (0, 0), 1.0)
        gx = cv2.Sobel(gb, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(gb, cv2.CV_32F, 0, 1)
        return img, gray, np.sqrt(gx * gx + gy * gy), P, P1, s

    def _reg_regions(self, img):
        wimg, gray, grad, P, P1, s = self._reg_inputs(img)
        ri = self.reg_info
        s2 = s * s
        a_ref = ri["a_ref"] * s2
        out = []
        for mc, x, y, a in region_candidates(gray, P, ri["a_lo"] * s2,
                                             ri["a_hi"] * s2, a_ref):
            out.append((region_features(wimg, gray, grad, P, P1, mc, x, y,
                                        a, a_ref), mc, x, y, a))
        self._last_gray = gray
        return out, s, P

    def _train_regions(self, shots, labels, log=None):
        areas = [a for lab in labels for _c, a, _b in
                 mask_blobs(lab, {"min_blob_area": 1, "merge_dist": 0})]
        areas = [a for a in areas if a >= max(4, int(self.p["min_blob_area"]))]
        if not areas:
            return
        self.reg_info = {"a_ref": float(np.median(areas)),
                         "a_lo": float(min(areas)) / 6.0,
                         "a_hi": float(max(areas)) * 6.0, "grow": 0}
        rng = np.random.default_rng(5)
        X, y = [], []
        for img0, lab0 in zip(shots, labels):
            # the shot as it is + two copies with other light, nearer and
            # farther (the part / camera distance changes a little)
            for k, zf in ((0, 1.0), (1, 0.8), (2, 1.25)):
                img, lab0z = _bgr(img0), lab0
                if k:
                    img = augment(img, rng, self.p["light_var"],
                                  self.p["color_var"])
                    sz = (max(8, int(round(img.shape[1] * zf))),
                          max(8, int(round(img.shape[0] * zf))))
                    img = cv2.resize(img, sz, interpolation=cv2.INTER_AREA
                                     if zf < 1 else cv2.INTER_LINEAR)
                    lab0z = cv2.resize(lab0, sz,
                                       interpolation=cv2.INTER_NEAREST)
                regs, s, _P = self._reg_regions(img)
                lab = lab0z
                if s < 1:
                    lab = cv2.resize(
                        lab0z, (max(8, int(round(lab0z.shape[1] * s))),
                                max(8, int(round(lab0z.shape[0] * s)))),
                        interpolation=cv2.INTER_NEAREST)
                n, cl = cv2.connectedComponents(
                    (lab == LAB_BLOB).astype(np.uint8), connectivity=8)
                sizes = np.bincount(cl.ravel(), minlength=n)
                ign = lab == LAB_IGNORE
                for f, mc, x, yy, a in regs:
                    hh, ww = mc.shape
                    if yy + hh > cl.shape[0] or x + ww > cl.shape[1]:
                        continue
                    inside = mc > 0
                    if ign[yy:yy + hh, x:x + ww][inside].mean() > 0.5:
                        continue
                    sub = cl[yy:yy + hh, x:x + ww][inside]
                    sub = sub[sub > 0]
                    iou, j = 0.0, 0
                    if len(sub):
                        ids, cnt = np.unique(sub, return_counts=True)
                        j = int(ids[np.argmax(cnt)])
                        inter = int(cnt.max())
                        iou = inter / float(a + sizes[j] - inter)
                    if iou >= 0.6:
                        X.append(f)
                        y.append(1)
                    elif iou <= 0.25:
                        X.append(f)
                        y.append(0)
        X = np.asarray(X, np.float32)
        y = np.asarray(y, np.int32)
        npos, nneg = int(y.sum()), int((y == 0).sum())
        if npos < 3 or nneg < 3:
            if log:
                log("shape finder not used: the marked blobs were not found "
                    "as regions (mark the whole blob)")
            return
        # balance: repeat the (few) blob examples
        rep = max(1, int(round(0.5 * nneg / npos)))
        pi = np.flatnonzero(y == 1)
        Xb = np.concatenate([X] + [X[pi]] * (rep - 1))
        yb = np.concatenate([y] + [y[pi]] * (rep - 1))
        self.reg = PixelClassifier("reg_").fit(Xb, yb)
        # outline correction: run the finder on the shots and grow / shrink
        # its regions so their area matches the marks best
        self.reg_info["grow"] = 0
        self.reg_info["grow"] = self._fit_grow(shots, labels)
        if log:
            log(f"shape finder ({self.reg.kind}) trained on {npos} blob and "
                f"{nneg} other regions; outline correction "
                f"{self.reg_info['grow']:+d} px")

    def _fit_grow(self, shots, labels):
        """Outline correction (px at full size) that makes the found areas
        match the marked ones best."""
        pairs = []                               # (found mask, x, y, mark)
        for img, lab in zip(shots, labels):
            _P, _m, blobs = self._predict_regions(img, None, raw=True)
            n, cl = cv2.connectedComponents((lab == LAB_BLOB).astype(
                np.uint8), connectivity=8)
            sizes = np.bincount(cl.ravel(), minlength=n)
            for b in blobs:
                mf, x, y = b["_m"]
                sub = cl[y:y + mf.shape[0], x:x + mf.shape[1]][mf > 0]
                sub = sub[sub > 0]
                if len(sub):
                    ids, cnt = np.unique(sub, return_counts=True)
                    j = int(ids[np.argmax(cnt)])
                    if cnt.max() > 0.5 * mf.sum():
                        pairs.append((mf, int(sizes[j]), lab.shape[:2]))
        if not pairs:
            return 0
        best = (1e9, 0)
        for g in range(-4, 13):
            e = [abs(float(self._grow_full(mf, 0, 0, (10 ** 6, 10 ** 6), g)[0]
                           .sum()) - a) / max(a, 1) for mf, a, _s in pairs]
            best = min(best, (float(np.median(e)) + 0.002 * abs(g), g))
        return int(best[1])

    @staticmethod
    def _grow_full(mf, x, y, hw, g):
        """Grow (g > 0) or shrink a region mask at (x, y) by g px, clipped
        to a picture of size hw = (H, W).  -> (mask, x, y)."""
        if g == 0:
            return mf, x, y
        H, W = hw
        pad = max(0, g)
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1 = min(W, x + mf.shape[1] + pad)
        y1 = min(H, y + mf.shape[0] + pad)
        big = np.zeros((y1 - y0, x1 - x0), np.uint8)
        big[y - y0:y - y0 + mf.shape[0], x - x0:x - x0 + mf.shape[1]] = mf
        k = _kern(abs(g))
        big = cv2.dilate(big, k) if g > 0 else cv2.erode(big, k)
        return big, x0, y0

    @staticmethod
    def _refine_region(gray, P, mc, x, y):
        """Outline of a found blob at its half-way edge: pixels nearer to
        the blob's own brightness than to its surroundings (or, without
        brightness contrast, to its colour score), connected to the found
        region.  The candidate level that found the blob is often a tight
        core or a loose halo; this edge is where a person draws it."""
        h, w = gray.shape
        hh, ww = mc.shape
        a = float(mc.sum())
        r = max(2, int(round(0.4 * math.sqrt(a / math.pi))))
        x0, y0 = max(0, x - r), max(0, y - r)
        x1, y1 = min(w, x + ww + r), min(h, y + hh + r)
        reg = np.zeros((y1 - y0, x1 - x0), np.uint8)
        reg[y - y0:y - y0 + hh, x - x0:x - x0 + ww] = mc
        core = cv2.erode(reg, _kern(max(1, r // 3)))
        if core.sum() < 0.2 * a:
            core = reg
        zone = cv2.dilate(reg, _kern(r)) > 0
        ring = zone & (cv2.dilate(reg, _kern(max(1, r // 2))) == 0)
        if not ring.any():
            return mc, x, y
        G = cv2.GaussianBlur(gray[y0:y1, x0:x1], (0, 0), 0.8).astype(
            np.float32)
        gi, go = float(np.median(G[core > 0])), float(np.median(G[ring]))
        if abs(gi - go) >= 10:
            t = 0.5 * (gi + go)
            m = (G <= t) if gi < go else (G >= t)
        else:
            Pc = P[y0:y1, x0:x1]
            pi, po = float(np.median(Pc[core > 0])), float(np.median(Pc[ring]))
            if pi - po < 0.25:
                return mc, x, y
            m = Pc >= 0.5 * (pi + po)
        m = (m & zone).astype(np.uint8)
        n, lab = cv2.connectedComponents(m, connectivity=8)
        keep = np.unique(lab[(core > 0) & (m > 0)])
        keep = keep[keep > 0]
        if not len(keep):
            return mc, x, y
        m = np.isin(lab, keep).astype(np.uint8)
        # fill holes (glare dot inside a lens)
        inv = (m == 0).astype(np.uint8)
        nn, hl = cv2.connectedComponents(inv, connectivity=4)
        border = np.unique(np.concatenate([hl[0], hl[-1], hl[:, 0],
                                           hl[:, -1]]))
        m[(hl > 0) & ~np.isin(hl, border)] = 1
        na = float(m.sum())
        if na < 0.5 * a or na > 2.0 * a:         # edge not clear: keep it
            return mc, x, y
        ys, xs = np.nonzero(m)
        bx0, by0 = int(xs.min()), int(ys.min())
        return (m[by0:int(ys.max()) + 1, bx0:int(xs.max()) + 1],
                x0 + bx0, y0 + by0)

    def _predict_regions(self, img, res, raw=False):
        """Shape finder run: (P map, mask, blobs) at full size."""
        p = self.p
        img = _bgr(img)
        H, W = img.shape[:2]
        regs, s, Pc = self._reg_regions(img)
        gray_w = self._last_gray
        hw = (max(8, int(round(W * s))), max(8, int(round(H * s))))
        Pw = np.zeros((hw[1], hw[0]), np.float32) if s < 1 else \
            np.zeros((H, W), np.float32)
        mask = np.zeros((H, W), np.uint8)
        blobs = []
        if not regs:
            return Pw if s >= 1 else cv2.resize(Pw, (W, H)), mask, blobs
        sc = self.reg.predict(np.stack([r[0] for r in regs]))
        thr = float(p["thr_hi"])
        mx = int(p.get("max_blobs") or 0) if p.get("keep_largest") else 0
        near = None if raw else self.search_mask((H, W))
        taken = np.zeros_like(Pw, np.uint8)
        g = int(self.reg_info.get("grow", 0))
        k2 = _kern(2)
        for i in np.argsort(-sc):
            f, mc, x, y, a = regs[i]
            hh, ww = mc.shape
            view = Pw[y:y + hh, x:x + ww]
            np.maximum(view, mc * float(sc[i]), out=view)
            if sc[i] < thr:
                continue
            if (taken[y:y + hh, x:x + ww] & mc).sum() > 0.2 * a:
                continue                      # same blob at another level
            if mx and len(blobs) >= mx:
                continue
            m = mc
            for _it in range(3):              # settle on the edge
                a0 = int(m.sum())
                m, x, y = self._refine_region(gray_w, Pc, m, x, y)
                if abs(int(m.sum()) - a0) <= 0.02 * a0:
                    break
            # to full size
            if s < 1:
                X0, Y0 = int(math.floor(x / s)), int(math.floor(y / s))
                fw = max(1, int(round(m.shape[1] / s)))
                fh = max(1, int(round(m.shape[0] / s)))
                mf = (cv2.resize(m.astype(np.float32), (fw, fh),
                                 interpolation=cv2.INTER_LINEAR) > 0.5)
            else:
                X0, Y0, mf = x, y, m > 0
            # clip to the picture
            cx0, cy0 = max(0, X0), max(0, Y0)
            cx1 = min(W, X0 + mf.shape[1])
            cy1 = min(H, Y0 + mf.shape[0])
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            mf = mf[cy0 - Y0:cy1 - Y0, cx0 - X0:cx1 - X0].astype(np.uint8)
            if g and not raw:
                mf, cx0, cy0 = self._grow_full(mf, cx0, cy0, (H, W), g)
                cy1, cx1 = cy0 + mf.shape[0], cx0 + mf.shape[1]
            if near is not None:
                ys, xs = np.nonzero(mf)
                if not len(ys) or near[int(ys.mean()) + cy0,
                                       int(xs.mean()) + cx0] <= 0:
                    continue
            mf = mf & (mask[cy0:cy1, cx0:cx1] == 0).astype(np.uint8)
            if mf.sum() < max(1, int(p["min_blob_area"])):
                continue
            taken[max(0, regs[i][3]):regs[i][3] + hh,
                  max(0, regs[i][2]):regs[i][2] + ww] |= mc
            mask[cy0:cy1, cx0:cx1] |= mf
            b = self._blob_info(mf, cx0, cy0, np.ones((H, W), np.float32),
                                None, thr, thr, k2)
            if b is not None:
                b["score"] = float(sc[i])
                if raw:
                    b["_m"] = (mf, cx0, cy0)
                blobs.append(b)
        Pf = Pw if s >= 1 else cv2.resize(Pw, (W, H),
                                          interpolation=cv2.INTER_LINEAR)
        return Pf, mask, blobs

    # ---------------------------------------------------------- predict
    def predict(self, img, tier="standard"):
        if self.lut7 is None:
            raise RuntimeError("Colour blob: not trained")
        tier = tier if tier in TIERS else "standard"
        if tier == "shape" and self.reg is None:
            tier = "accurate"                # not trained: closest technique
        t0 = time.perf_counter()
        img = _bgr(img)
        p = self.p
        res = Result()
        res.tier = tier
        if tier == "shape":
            P, mask, blobs = self._predict_regions(img, res)
            res.prob, res.mask, res.blobs = P, mask, blobs
            res.uncertain = 0.0              # each region is decided as a whole
            res.gray = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
            res.ms = (time.perf_counter() - t0) * 1000.0
            return res
        if tier == "fast":
            src = pre_smooth(img, self.sigma, fast=True)
            P = self.lut6[lut_index(src, 6)].astype(np.float32) * (1 / 255.0)
        else:
            src = pre_smooth(img, self.sigma)
            P, P1, T = self._lookup7(src)
            if tier in ("accurate", "max"):
                gain = self._adapt(src, P, T, res)
                if gain is not None:
                    src = np.clip(src.astype(np.float32) / gain[None, None, :],
                                  0, 255).astype(np.uint8)
                    P, P1, T = self._lookup7(src)
                if self.rf is not None:
                    P = self._rf_refine(src, P, P1)
            if tier == "max":
                P = self._refine_max(src, P)
        glare = glare_mask(img, self.bright_p99 * 1.05) if p["glossy"] \
            else None
        near = self.search_mask(P.shape)
        if near is not None:
            P = P * near
        self._blobs(P, glare, tier, res)
        res.prob = P
        unsure = (P > 0.25) & (P < 0.75)
        if glare is not None:
            unsure &= ~glare
            res.glare = float(glare.mean())
        res.uncertain = float(unsure.mean())
        res.gray = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        res.ms = (time.perf_counter() - t0) * 1000.0
        return res

    def _adapt(self, src, P, T, res):
        """Colour cast of THIS picture, measured on the sure blob pixels:
        per-channel gain (mean 1, brightness is the tubes' job)."""
        sure = P >= 0.9
        if int(sure.sum()) < 150:
            return None
        v = src[sure].astype(np.float32)
        t = T[sure]
        u, nn = _unit(v)
        keep = nn >= 20
        if keep.sum() < 100:
            return None
        u, t = u[keep], t[keep]
        D = np.array([tb["d0"] for tb in self.tubes_b], np.float32)[t]
        ratio = u / np.maximum(D, 0.05)
        g = np.median(ratio, axis=0)
        g = g / max(float(g.mean()), 1e-6)
        drift = float(np.abs(g - 1.0).max())
        res.drift = drift
        lim = 0.12 * max(0.5, float(self.p["color_var"]))
        if drift > lim:
            res.drift_bad = True
            g = 1.0 + np.clip(g - 1.0, -lim, lim)
        if drift < 0.01:
            return None
        res.adapted = True
        return g.astype(np.float32)

    def _rf_refine(self, src, P, P1):
        h, w = P.shape
        ws = self._work_scale(h, w)
        if ws < 1:
            sz = (max(8, int(round(w * ws))), max(8, int(round(h * ws))))
            s_img = cv2.resize(src, sz, interpolation=cv2.INTER_AREA)
            sP = cv2.resize(P, sz, interpolation=cv2.INTER_AREA)
            sP1 = cv2.resize(P1, sz, interpolation=cv2.INTER_AREA)
        else:
            s_img, sP, sP1 = src, P, P1
        F = features(s_img, sP, sP1)
        pr = F[:, 3]
        # only pixels whose own colour is unsure (shadow, mixed edge pixel);
        # a clear colour keeps its table answer
        cand = (pr > 0.05) & (pr < 0.95)
        out = sP.ravel().copy()
        ci = np.flatnonzero(cand)
        if len(ci):
            q = self._rf_prob(F[ci])
            if self.p["bg_may_change"]:          # unseen colours never blob
                q = np.minimum(q, np.clip(3.0 * F[ci, 4], 0, 1))
            out[ci] = 0.75 * q + 0.25 * pr[ci]
        out = out.reshape(sP.shape)
        if ws >= 1:
            return out
        cand_up = cv2.resize(cand.reshape(sP.shape).astype(np.uint8),
                             (w, h), interpolation=cv2.INTER_NEAREST) > 0
        up = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
        R = P.copy()
        R[cand_up] = up[cand_up]
        return R

    def _refine_max(self, src, P):
        """GrabCut on the sure / unsure regions + edge-aware smoothing."""
        h, w = P.shape
        k = min(1.0, 400.0 / max(h, w))
        sz = (max(16, int(round(w * k))), max(16, int(round(h * k))))
        s_img = cv2.resize(src, sz, interpolation=cv2.INTER_AREA) if k < 1 \
            else src
        sP = cv2.resize(P, sz, interpolation=cv2.INTER_AREA) if k < 1 else P
        gm = np.full(sP.shape, cv2.GC_BGD, np.uint8)
        gm[sP >= 0.15] = cv2.GC_PR_BGD
        gm[sP >= 0.5] = cv2.GC_PR_FGD
        gm[sP >= 0.85] = cv2.GC_FGD
        out = P
        if (gm == cv2.GC_FGD).any() and ((gm == cv2.GC_BGD) |
                                          (gm == cv2.GC_PR_BGD)).any():
            try:
                bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65),
                                                                 np.float64)
                cv2.grabCut(s_img, gm, None, bg, fg, 3, cv2.GC_INIT_WITH_MASK)
                gc = ((gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD)).astype(
                    np.float32)
                gc = cv2.GaussianBlur(gc, (0, 0), 0.8)
                if k < 1:
                    gc = cv2.resize(gc, (w, h), interpolation=cv2.INTER_LINEAR)
                out = 0.55 * P + 0.45 * gc
            except cv2.error:
                out = P
        try:
            gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY).astype(
                np.float32) / 255.0
            out = cv2.ximgproc.guidedFilter(gray, out.astype(np.float32), 3,
                                            1e-3)
        except (AttributeError, cv2.error):
            pass
        return np.clip(out, 0, 1).astype(np.float32)

    # ------------------------------------------------------------ blobs
    def _blobs(self, P, glare, tier, res):
        p = self.p
        hi, lo = float(p["thr_hi"]), float(p["thr_lo"])
        if glare is not None:
            P = P.copy()
            P[glare] = 0.0                       # unknown: not used to grow
        strong = (P >= hi).astype(np.uint8)
        if tier == "fast":
            mask = strong
        else:
            weak = (P >= lo).astype(np.uint8)
            g = int(p.get("grow_px", 0) or 0)
            if g > 0:
                # grow step by step, only through unsure pixels, at most g
                # px: a shadowed edge joins, a whole cheek / trace does not
                mask = strong.copy()
                k3 = np.ones((3, 3), np.uint8)
                for _ in range(g):
                    nxt = cv2.dilate(mask, k3) & weak
                    if np.array_equal(nxt, mask):
                        break
                    mask = nxt
            else:
                n, lab = cv2.connectedComponents(weak, connectivity=8)
                keep = np.zeros(n, bool)
                keep[np.unique(lab[strong > 0])] = True
                keep[0] = False
                mask = keep[lab].astype(np.uint8)
        r = int(p["smooth"])
        if r > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kern(r))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _kern(r))
        mask = self._fill(mask, glare)
        if int(p["merge_dist"]) > 0:
            grp = cv2.dilate(mask, _kern(max(1, int(p["merge_dist"]) // 2)))
            n, lab = cv2.connectedComponents(grp, connectivity=8)
            lab = lab * (mask > 0)
        else:
            n, lab = cv2.connectedComponents(mask, connectivity=8)
        res.mask = mask
        blobs = []
        if n <= 1:
            res.blobs = blobs
            return
        areas = np.bincount(lab.ravel(), minlength=n)
        soft = None
        if tier != "fast":
            # soft area: an edge pixel counts by how sure it is; a pixel
            # added by filling (hole, glare) counts fully
            soft = np.where(P >= lo, np.clip((P - lo) / max(1e-3, hi - lo),
                                             0, 1), 1.0).astype(np.float32)
        k2 = _kern(2)
        shape_on = bool(p.get("shape_filter")) and bool(self.shapes)
        for i in range(1, n):
            if areas[i] < max(1, int(p["min_blob_area"])):
                continue
            m = (lab == i).astype(np.uint8)
            x, y, w, h = cv2.boundingRect(m)
            x0, y0 = max(0, x - 3), max(0, y - 3)
            x1, y1 = min(m.shape[1], x + w + 3), min(m.shape[0], y + h + 3)
            mc = m[y0:y1, x0:x1]
            parts = [mc]
            if shape_on:
                cnt = _outer(mc)
                why = self._shape_reject(cnt, int(areas[i])) \
                    if cnt is not None else "no outline"
                if why:
                    # blob joined to a dark neighbour?  cut thin bridges
                    # and keep the parts that have the marked shape
                    parts = self._split(mc) if why != "too small" else []
                    res.rejected.append({"contour": (cnt.reshape(-1, 2) + [
                        x0, y0]).astype(np.int32) if cnt is not None else
                        np.zeros((0, 2), np.int32), "why": why})
                    sub = mask[y0:y1, x0:x1]
                    sub[mc > 0] = 0
                    for pm in parts:
                        sub[pm > 0] = 1
            for pm in parts:
                b = self._blob_info(pm, x0, y0, P, soft, hi, lo, k2)
                if b is not None:
                    blobs.append(b)
        mx = int(p.get("max_blobs") or 0)
        if p.get("keep_largest") and mx > 0 and len(blobs) > mx:
            blobs.sort(key=lambda b: -b["area_px"])
            for b in blobs[mx:]:
                res.rejected.append({"contour": b["contour"],
                                     "why": "smaller than the ones kept"})
                if len(b["contour"]) >= 3:
                    cv2.drawContours(mask, [b["contour"].reshape(-1, 1, 2)],
                                     -1, 0, -1)
            blobs = blobs[:mx]
        res.blobs = blobs

    def _blob_info(self, mc, x0, y0, P, soft, hi, lo, k2):
        """Numbers of one blob given as a mask crop at (x0, y0)."""
        mom = cv2.moments(mc, binaryImage=True)
        if mom["m00"] <= 0:
            return None
        cnt = _outer(mc)
        x, y, w, h = cv2.boundingRect(mc)
        px = int((mc > 0).sum())
        hh, ww = mc.shape
        Pc = P[y0:y0 + hh, x0:x0 + ww]
        score = float(Pc[mc > 0].mean())
        if soft is None:
            area, strict, loose = float(px), px, px
        else:
            band = cv2.dilate(mc, k2) > 0
            area = float(soft[y0:y0 + hh, x0:x0 + ww][mc > 0].sum())
            strict = int(((Pc >= hi) & (mc > 0)).sum())
            loose = int((band & ((Pc >= lo) | (mc > 0))).sum())
        return {"area": round(area, 1), "area_px": px, "strict": strict,
                "loose": loose,
                "centroid": (float(x0 + mom["m10"] / mom["m00"]),
                             float(y0 + mom["m01"] / mom["m00"])),
                "bbox": (int(x0 + x), int(y0 + y), int(w), int(h)),
                "score": score,
                "contour": (cnt.reshape(-1, 2) + [x0, y0]).astype(np.int32)
                if cnt is not None else np.zeros((0, 2), np.int32)}

    def _split(self, mc):
        """Parts of a region that have the marked shape once thin bridges
        to dark neighbours are cut (opening with growing discs)."""
        ref_a = float(np.median([s["area"] for s in self.shapes]))
        rr = math.sqrt(max(ref_a, 4.0) / math.pi)        # marked radius
        rest = (mc > 0).astype(np.uint8)
        found = []
        r_max = max(1, int(round(0.6 * rr)))
        for r in range(1, r_max + 1):
            if not rest.any():
                break
            k = _kern(r)
            op = cv2.morphologyEx(rest, cv2.MORPH_OPEN, k)
            n, lab = cv2.connectedComponents(op, connectivity=8)
            for j in range(1, n):
                part = cv2.dilate((lab == j).astype(np.uint8), k) & rest
                a = int(part.sum())
                if a < max(1, int(self.p["min_blob_area"])):
                    continue
                c = _outer(part)
                if c is not None and not self._shape_reject(c, a):
                    found.append(part)
                    rest = rest & (1 - cv2.dilate(part, _kern(1)))
            if len(found) > 50:
                break
        return found

    def _shape_reject(self, cnt, area):
        """'' when the blob looks like a marked one, else the reason."""
        p = self.p
        st = float(p.get("size_tol", 0.35))
        if st > 0:
            amin = min(s["area"] for s in self.shapes)
            amax = max(s["area"] for s in self.shapes)
            if area < amin / (1 + st):
                return "too small"
            if area > amax * (1 + st):
                return "too big"
        d = shape_desc(cnt, area)
        best = min(shape_distance(d, r) for r in self.shapes)
        if best > max(0.2, float(p.get("shape_tol", 1.0))):
            return f"other shape ({best:.1f})"
        return ""

    def _fill(self, mask, glare):
        """Fill holes (all, or only glare holes when fill_holes is off)."""
        if not self.p["fill_holes"] and glare is None:
            return mask
        n, lab = cv2.connectedComponents((mask == 0).astype(np.uint8), 4)
        if n <= 1:
            return mask
        hole = np.ones(n, bool)
        hole[0] = False                          # label 0 = the blob pixels
        hole[np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0],
                                       lab[:, -1]]))] = False
        if not self.p["fill_holes"]:             # glare holes only
            cnt = np.bincount(lab.ravel(), minlength=n)
            gl = np.bincount(lab.ravel(), weights=glare.ravel().astype(
                np.float64), minlength=n)
            hole &= gl >= 0.5 * np.maximum(cnt, 1)
        if not hole.any():
            return mask
        return (mask | hole[lab]).astype(np.uint8)

    # ------------------------------------------------------------ files
    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        meta = {"version": MODEL_VERSION, "params": self.p,
                "tubes_b": self.tubes_b, "tubes_g": self.tubes_g,
                "gray_range": list(self.gray_range),
                "bright_p99": self.bright_p99, "size": self.size,
                "report": self.report, "rf_trees": self.rf_trees,
                "sigma": self.sigma, "shapes": self.shapes,
                "rf_kind": self.rf.kind if self.rf is not None else None,
                "reg_kind": self.reg.kind if self.reg is not None else None,
                "reg_info": self.reg_info}
        np.savez_compressed(os.path.join(folder, "model.npz"),
                            where=self.where if self.where is not None
                            else np.zeros((1, 1), np.uint8),
                            lut6=self.lut6, lut7=self.lut7,
                            lut7_p1=self.lut7_p1, lut7_t=self.lut7_t)
        if self.rf is not None:
            self.rf.save(folder)
        else:
            for f in PixelClassifier.FILES:
                try:
                    os.remove(os.path.join(folder, f))
                except OSError:
                    pass
        if self.reg is not None:
            self.reg.save(folder)
        else:
            for f in PixelClassifier("reg_").FILES:
                try:
                    os.remove(os.path.join(folder, f))
                except OSError:
                    pass
        tmp = os.path.join(folder, "model.json.tmp")
        with open(tmp, "w") as f:
            json.dump(meta, f, indent=1, default=float)
        os.replace(tmp, os.path.join(folder, "model.json"))

    @classmethod
    def load(cls, folder):
        with open(os.path.join(folder, "model.json")) as f:
            meta = json.load(f)
        if int(meta.get("version", 0)) != MODEL_VERSION:
            raise RuntimeError("Colour blob: the model was made by another "
                               "version - open Colour Blob and train again")
        m = cls(meta.get("params"))
        m.tubes_b, m.tubes_g = meta["tubes_b"], meta["tubes_g"]
        m.gray_range = tuple(meta.get("gray_range", (0, 255)))
        m.bright_p99 = float(meta.get("bright_p99", 230))
        m.size = tuple(meta["size"]) if meta.get("size") else None
        m.report = meta.get("report") or {}
        m.rf_trees = int(meta.get("rf_trees", 0))
        m.sigma = float(meta.get("sigma", 0.0))
        m.shapes = meta.get("shapes") or []
        z = np.load(os.path.join(folder, "model.npz"))
        m.lut6, m.lut7 = z["lut6"], z["lut7"]
        m.lut7_p1, m.lut7_t = z["lut7_p1"], z["lut7_t"]
        m.where = z["where"] if "where" in z.files and z["where"].size > 1 \
            else None
        kind = meta.get("rf_kind")
        if kind is None and os.path.isfile(os.path.join(folder, "rf.xml")):
            kind = "cv_forest"                   # saved by the first version
        m.rf = PixelClassifier.load(folder, kind) if kind else None
        rk = meta.get("reg_kind")
        m.reg_info = meta.get("reg_info") or {}
        m.reg = PixelClassifier.load(folder, rk, "reg_") \
            if rk and m.reg_info else None
        return m

    def set_params(self, setup):
        """Run-time values (thresholds, blob rules) - no training needed.
        Values that change the learned colours need train() again."""
        keep = {k: self.p[k] for k in TRAIN_KEYS}
        self.p = params_of(setup)
        self.p.update(keep)


# what a training depends on (a change -> train again)
TRAIN_KEYS = ["light_var", "color_var", "bg_may_change", "edge_band",
              "max_shades", "noise"]
NOISE_STEPS = [0.0, 1.0, 2.0, 3.5]       # sigmas tried by "auto"


# =========================================================================
# taught blobs (slots) and the OK / NG rules
# =========================================================================
def mask_blobs(lab, p):
    """Blobs of a drawn mark, with the same merge / size rules as a run:
    [(centroid, area px, bbox)]."""
    m = (lab == LAB_BLOB).astype(np.uint8)
    if int(p.get("merge_dist", 0)) > 0:
        grp = cv2.dilate(m, _kern(max(1, int(p["merge_dist"]) // 2)))
        n, cl = cv2.connectedComponents(grp, connectivity=8)
        cl = cl * m
    else:
        n, cl = cv2.connectedComponents(m, connectivity=8)
    out = []
    for i in range(1, n):
        mi = (cl == i).astype(np.uint8)
        a = int(mi.sum())
        if a < max(1, int(p.get("min_blob_area", 1))):
            continue
        mom = cv2.moments(mi, binaryImage=True)
        out.append(((mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]), a,
                    cv2.boundingRect(mi)))
    return out


def pair_points(ref, cur, tol):
    """[index into cur or None] per ref point; nearest first, one common
    shift of the whole group is NOT assumed (the area is fixed)."""
    out = [None] * len(ref)
    if not ref or not cur:
        return out
    R = np.asarray(ref, float)
    C = np.asarray(cur, float)
    d = np.hypot(R[:, None, 0] - C[None, :, 0], R[:, None, 1] - C[None, :, 1])
    used = set()
    for flat in np.argsort(d, axis=None):
        i, j = divmod(int(flat), len(C))
        if d[i, j] > tol:
            break
        if out[i] is None and j not in used:
            out[i] = j
            used.add(j)
    return out


def slot_tolerance(slots):
    """How far (px) a blob may be from its taught place to still be it."""
    if not slots:
        return 0.0
    tol = max(25.0, max(math.sqrt(max(s["area"], 1.0)) for s in slots))
    if len(slots) > 1:
        c = np.array([s["center"] for s in slots], float)
        d = np.hypot(c[:, None, 0] - c[None, :, 0], c[:, None, 1] - c[None, :, 1])
        d[d == 0] = np.inf
        tol = min(tol, 0.5 * float(d.min()))
    return max(8.0, tol)


def make_slots(labels, p, ref_index=0, old=None):
    """Taught blobs from the marks: places from the reference shot, area
    range from all shots.  Limits the operator already set are kept when
    the number of blobs is the same."""
    if not labels:
        return []
    by_size = p.get("blob_id") == "size"
    ref = mask_blobs(labels[min(ref_index, len(labels) - 1)], p)
    if by_size:                                    # anywhere: largest first
        ref.sort(key=lambda b: -b[1])
    else:
        ref.sort(key=lambda b: (round(b[0][1] / 40.0), b[0][0]))  # rows
    slots = [{"center": [round(c[0], 1), round(c[1], 1)], "area": float(a),
              "seen": [float(a)]} for c, a, _bb in ref]
    tol = slot_tolerance(slots)
    for i, lab in enumerate(labels):
        if i == ref_index:
            continue
        bl = mask_blobs(lab, p)
        if by_size:                    # the k-th largest is blob k
            order = sorted(range(len(bl)), key=lambda j: -bl[j][1])
            pr = [order[k] if k < len(order) else None
                  for k in range(len(slots))]
        else:
            pr = pair_points([s["center"] for s in slots], [b[0] for b in bl],
                             tol)
        for s, j in zip(slots, pr):
            if j is not None:
                s["seen"].append(float(bl[j][1]))
    t = float(p.get("slot_tol_pct", 25.0)) / 100.0
    for s in slots:
        lo, hi = min(s["seen"]), max(s["seen"])
        s["area"] = round(float(np.median(s["seen"])), 1)
        s["min"] = round(lo * (1 - t), 1)
        s["max"] = round(hi * (1 + t), 1)
        s["seen"] = [round(x, 1) for x in s["seen"]]
    if old and len(old) == len(slots):
        for s, o in zip(slots, old):
            if o.get("user"):
                s["min"], s["max"], s["user"] = o["min"], o["max"], True
    return slots


def judge(res, p, model=None):
    """OK / NG of one picture by the taught blobs and the rules.
    Returns {"ok", "text" (lines), "short", "blobs": [per found blob:
    slot, ok, why], "slots": [per slot: blob index or None, ok, why],
    "total"}."""
    slots = p.get("slots") or []
    blobs = res.blobs
    why_all = []
    per_blob = [{"slot": None, "ok": True, "why": ""} for _ in blobs]
    per_slot = []
    mm2 = float(p.get("mm_per_px") or 0.0) ** 2

    def fmt(a):
        return f"{a * mm2:.2f} mm²" if mm2 > 0 else f"{a:.0f} px"

    if slots:
        if p.get("blob_id") == "size":
            order = sorted(range(len(blobs)), key=lambda i: -blobs[i]["area"])
            sl_order = sorted(range(len(slots)),
                              key=lambda i: -slots[i]["area"])
            pairs = [None] * len(slots)
            for k, si in enumerate(sl_order):
                if k < len(order):
                    pairs[si] = order[k]
        else:
            pairs = pair_points([s["center"] for s in slots],
                                [b["centroid"] for b in blobs],
                                slot_tolerance(slots))
        for si, (s, bi) in enumerate(zip(slots, pairs)):
            if bi is None:
                per_slot.append({"blob": None, "ok": False, "why": "missing"})
                why_all.append(f"blob {si + 1} missing")
                continue
            a = blobs[bi]["area"]
            ok = float(s["min"]) <= a <= float(s["max"])
            why = "" if ok else ("too small" if a < float(s["min"])
                                 else "too big")
            per_slot.append({"blob": bi, "ok": ok, "why": why})
            per_blob[bi].update(slot=si, ok=ok, why=why)
            if not ok:
                why_all.append(f"blob {si + 1} {why}: {fmt(a)} "
                               f"(allowed {fmt(float(s['min']))} - "
                               f"{fmt(float(s['max']))})")
        extra = [i for i, b in enumerate(per_blob) if b["slot"] is None]
        if extra and p.get("extra_blob_ng", True):
            for i in extra:
                per_blob[i].update(ok=False, why="not taught")
            why_all.append(f"{len(extra)} extra blob(s) (not taught)")
    mx = int(p.get("max_blobs") or 0)
    if mx > 0 and len(blobs) > mx:
        why_all.append(f"{len(blobs)} blobs found, at most {mx} allowed")
    if not slots and not blobs:
        why_all.append("no blob found")
    total = float(sum(b["area"] for b in blobs))
    tmin, tmax = float(p.get("total_min") or 0), float(p.get("total_max") or 0)
    if tmin > 0 and total < tmin:
        why_all.append(f"total area {fmt(total)} below {fmt(tmin)}")
    if tmax > 0 and total > tmax:
        why_all.append(f"total area {fmt(total)} above {fmt(tmax)}")
    if res.uncertain > float(p.get("max_uncertain", 0.25)):
        why_all.append(f"unreliable picture: {100 * res.uncertain:.0f}% of "
                       "the area is unsure")
    if model is not None and p.get("light_alarm", True):
        lv = float(model.p.get("light_var", 0.3))
        lo = model.gray_range[0] * (1 - lv) - 4
        hi = model.gray_range[1] * (1 + lv) + 4
        if not lo <= res.gray <= hi:
            why_all.append(f"light out of range (brightness {res.gray:.0f}, "
                           f"taught {model.gray_range[0]:.0f}-"
                           f"{model.gray_range[1]:.0f})")
    if res.drift_bad and p.get("drift_alarm", True):
        why_all.append(f"colour changed too much ({100 * res.drift:.0f}% cast)")
    ok = not why_all
    short = (f"{len(blobs)} blob(s), total {fmt(total)}"
             + ("" if ok else "  NG: " + why_all[0]))
    return {"ok": ok, "text": why_all, "short": short, "blobs": per_blob,
            "slots": per_slot, "total": total}


# =========================================================================
# drawing
# =========================================================================
def draw(img, res, jd, p, show_prob=False):
    """The area picture with every blob's outline, number and area, and the
    verdict on top."""
    out = _bgr(img).copy()
    if show_prob and res.prob is not None:
        heat = cv2.applyColorMap((res.prob * 255).astype(np.uint8),
                                 cv2.COLORMAP_JET)
        out = cv2.addWeighted(out, 0.45, heat, 0.55, 0)
    h, w = out.shape[:2]
    sc = max(0.4, min(1.2, w / 700.0))
    th = max(1, int(round(2 * sc)))
    mm2 = float(p.get("mm_per_px") or 0.0) ** 2
    slots = p.get("slots") or []
    for s_i, s in enumerate(slots):
        st = jd["slots"][s_i] if s_i < len(jd["slots"]) else None
        if st is not None and st["blob"] is None and \
                p.get("blob_id") != "size":       # a fixed place only
            c = (int(s["center"][0]), int(s["center"][1]))
            r = int(max(8, math.sqrt(max(1.0, s["area"]) / math.pi)))
            cv2.circle(out, c, r, (60, 60, 255), th, cv2.LINE_AA)
            cv2.putText(out, f"#{s_i + 1} MISSING", (c[0] - r, c[1] - r - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5 * sc, (60, 60, 255), th,
                        cv2.LINE_AA)
    for rj in getattr(res, "rejected", []):
        if len(rj["contour"]) >= 3:
            cv2.drawContours(out, [rj["contour"].reshape(-1, 1, 2)], -1,
                             (150, 150, 150), 1, cv2.LINE_AA)
    for i, b in enumerate(res.blobs):
        info = jd["blobs"][i] if i < len(jd["blobs"]) else {"ok": True,
                                                             "slot": None}
        col = (80, 220, 80) if info["ok"] else (60, 60, 255)
        if len(b["contour"]) >= 3:
            ov = out.copy()
            cv2.drawContours(ov, [b["contour"].reshape(-1, 1, 2)], -1, col,
                             cv2.FILLED)
            out = cv2.addWeighted(out, 0.75, ov, 0.25, 0)
            cv2.drawContours(out, [b["contour"].reshape(-1, 1, 2)], -1, col,
                             th, cv2.LINE_AA)
        num = (info["slot"] + 1) if info.get("slot") is not None else "?"
        a = b["area"]
        txt = f"#{num} " + (f"{a * mm2:.2f}mm2" if mm2 > 0 else f"{a:.0f}px")
        x, y = int(b["centroid"][0]), int(b["centroid"][1])
        (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX,
                                       0.5 * sc, th)
        x = max(2, min(w - tw - 2, x - tw // 2))
        y = max(tht + 4, min(h - 4, y))
        cv2.rectangle(out, (x - 2, y - tht - 3), (x + tw + 2, y + 3),
                      (20, 20, 20), -1)
        cv2.putText(out, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * sc, col,
                    th, cv2.LINE_AA)
    bar_h = max(20, int(26 * sc))
    bar = np.full((bar_h, w, 3), (40, 120, 40) if jd["ok"] else (40, 40, 170),
                  np.uint8)
    txt = ("OK  " if jd["ok"] else "NG  ") + jd["short"].replace("²", "2")
    cv2.putText(bar, txt[:200], (6, bar_h - 7), cv2.FONT_HERSHEY_SIMPLEX,
                0.5 * sc, (255, 255, 255), th, cv2.LINE_AA)
    out[:bar_h] = cv2.addWeighted(out[:bar_h], 0.3, bar, 0.7, 0)
    return out


# =========================================================================
# self-check: leave one shot out
# =========================================================================
def evaluate(model, img, lab, tier, repeat=1):
    """(IoU, area error %, ms) of one marked shot."""
    best = None
    for _ in range(max(1, repeat)):
        r = model.predict(img, tier)
        best = r if best is None or r.ms < best.ms else best
    r = best
    blob = lab == LAB_BLOB
    valid = lab != LAB_IGNORE
    pred = r.mask.astype(bool)
    inter = float((pred & blob & valid).sum())
    union = float(((pred | blob) & valid).sum())
    iou = inter / union if union > 0 else 1.0
    truth = float(blob.sum())
    area = float(sum(b["area"] for b in r.blobs))
    err = 100.0 * abs(area - truth) / truth if truth > 0 else (
        0.0 if area == 0 else 100.0)
    return iou, err, r.ms


def self_check(shots, labels, setup, progress=None, stop=None):
    """Leave-one-out over the shots for every technique.  Returns
    {tier: {"iou", "err_mean", "err_worst", "ms", "per_shot": [...]}} and
    the technique Auto chooses."""
    p = params_of(setup)
    n = len(shots)
    out = {t: {"iou": [], "err": [], "ms": []} for t in TIERS}
    if n < 2:
        return {}, None
    steps = n
    for i in range(n):
        if stop and stop():
            break
        tr_s = [s for j, s in enumerate(shots) if j != i]
        tr_l = [l for j, l in enumerate(labels) if j != i]
        m = ColourBlobModel(p)
        m.train(tr_s, tr_l)
        for t in TIERS:
            iou, err, ms = evaluate(m, shots[i], labels[i], t, repeat=2)
            out[t]["iou"].append(iou)
            out[t]["err"].append(err)
            out[t]["ms"].append(ms)
        if progress:
            progress(i + 1, steps)
    rep = {}
    for t in TIERS:
        if not out[t]["iou"]:
            continue
        rep[t] = {"iou": round(float(np.mean(out[t]["iou"])), 3),
                  "err_mean": round(float(np.mean(out[t]["err"])), 2),
                  "err_worst": round(float(np.max(out[t]["err"])), 2),
                  "ms": round(float(np.median(out[t]["ms"])), 1),
                  "per_shot": [round(e, 1) for e in out[t]["err"]]}
    return rep, choose_tier(rep, p)


def choose_tier(rep, p):
    """Fastest technique within the area tolerance and the time limit;
    else the most accurate one that is within the time limit; else max."""
    if not rep:
        return "standard"
    tol = float(p.get("area_tol_pct", 10.0))
    lim = float(p.get("time_limit_ms", 200))
    # the right total area from the WRONG blobs is no success: the found
    # blobs must also cover the marked ones (overlap)
    for t in TIERS:
        r = rep.get(t)
        if r and r["err_worst"] <= tol and r["ms"] <= lim and \
                r.get("iou", 1.0) >= 0.7:
            return t
    def bad(t):                        # lower is better
        return rep[t]["err_worst"] / 100.0 + (1.0 - rep[t].get("iou", 1.0))
    # nothing meets every limit: first the ones that find the RIGHT blobs
    # (overlap), then the time limit, then the smallest error
    for pool in ([t for t in TIERS if t in rep and rep[t]["ms"] <= lim
                  and rep[t].get("iou", 1.0) >= 0.7],
                 [t for t in TIERS if t in rep
                  and rep[t].get("iou", 1.0) >= 0.7],
                 [t for t in TIERS if t in rep and rep[t]["ms"] <= lim]):
        if pool:
            return min(pool, key=bad)
    return min(rep, key=bad)
