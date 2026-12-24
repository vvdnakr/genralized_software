"""
synth.py  -  realistic training pictures from a few real shots.

Why the pictures look real (and why a model cannot learn "paste marks"):

  * backgrounds are REAL pictures of the station: empty-station shots, or the
    source shots with their part painted out - and a new copy of the part is
    always put back over that spot, so the painted area is never visible
  * every pasted part is RE-LIT: its brightness and colour cast follow the
    light measured around the place it lands, compared with the light around
    the place it was cut from
  * its SHARPNESS follows the background there (blurred only if needed)
  * its NOISE is made equal to the camera noise of the background: resizing
    and turning smooth the noise of the part, so fresh noise is added until
    part and background have the same noise level - no "clean" pasted look
  * the edge is a soft alpha that follows the real edge (guided filter), and
    some pictures use Laplacian-pyramid blending for smooth transitions
  * soft contact shadows with ONE light direction per picture
  * light / white-balance / gain / focus changes are applied to the WHOLE
    picture, never only to the part, so nothing marks a pasted part
  * every picture has its own random draw (seeded per picture), parts are
    drawn evenly from all source shots, and near-identical pictures are
    rejected with a perceptual hash - no repeated pattern to memorise
  * parts are placed where parts really sit (positions seen in the shots,
    with a little spread) and partly anywhere, with limited overlap
  * a few pictures have no part at all (only with real empty-station
    pictures) so the model learns what "nothing" looks like

Labels come from the exact visible mask: box + polygon(s) per part.
"""
import json
import math
import os
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .segment import soft_alpha, remove_objects
from .project import is_mono
from . import effects as fx

# ---------------------------------------------------------------- measures
_NK = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def noise_sigma(img, mask=None):
    """Camera noise (grey levels) measured on the flattest pixels."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = g.astype(np.float32)
    r = np.abs(cv2.filter2D(g, -1, _NK))
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.abs(gx) + np.abs(gy)
    sel = np.ones(g.shape, bool)
    sel[:1, :] = sel[-1:, :] = sel[:, :1] = sel[:, -1:] = False
    if mask is not None:
        sel &= mask > 0
    if sel.sum() < 30:
        return 0.0
    gv = grad[sel]
    flat = sel & (grad <= np.percentile(gv, 40))
    if flat.sum() < 20:
        flat = sel
    return float(1.4826 * np.median(r[flat]) / 6.0)


def sharpness(img, mask=None):
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    v = lap[mask > 0] if mask is not None else lap.ravel()
    return float(v.var()) if v.size > 10 else 0.0


def focus_measure(img):
    """Sharpness of the picture's focus, independent of what it shows:
    steepness of the strongest edges divided by their contrast (a blurred
    picture has wider, less steep edges at the same contrast)."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = g.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    gm = cv2.magnitude(gx, gy)
    k = np.ones((7, 7), np.uint8)
    con = cv2.dilate(g, k) - cv2.erode(g, k)
    sel = con > 25
    # not enough strong edges (a plain surface): focus can't be judged
    if sel.sum() < max(300, 0.004 * g.size):
        return 0.0
    thr = np.percentile(gm[sel], 97)
    sel &= gm >= thr
    if sel.sum() < 20:
        return 0.0
    return float(np.median(gm[sel] / (con[sel] + 1e-3)))


def focus_table(img):
    """[(blur sigma, focus)] - how this picture's focus falls with blur."""
    return [(s, focus_measure(cv2.GaussianBlur(img, (0, 0), s))
             if s > 0 else focus_measure(img))
            for s in (0, 0.5, 0.8, 1.1, 1.5, 2.0)]


def blur_for(table, target):
    """Blur sigma that brings a picture with this table down to `target`
    focus (0 = none needed)."""
    if not table or target <= 0 or table[0][1] <= 0 \
            or target >= 0.7 * table[0][1]:
        return 0.0
    for (s0, f0), (s1, f1) in zip(table[:-1], table[1:]):
        if f1 <= target <= f0:
            return s0 + (s1 - s0) * (f0 - target) / max(1e-6, f0 - f1)
    return table[-1][0]


class IllumMap:
    """Large-scale light of a picture (LAB, very low frequency).  Brightness
    differences between materials average out at this scale, so the value
    says how much LIGHT falls on a place, not what colour the surface is."""

    def __init__(self, img):
        H, W = img.shape[:2]
        s = 64.0 / max(H, W)
        small = cv2.resize(img, (max(4, int(W * s)), max(4, int(H * s))),
                           interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        sig = 0.15 * max(small.shape[:2])
        self.map = cv2.GaussianBlur(lab, (0, 0), sig)
        self.sx = small.shape[1] / float(W)
        self.sy = small.shape[0] / float(H)

    def at(self, x, y):
        h, w = self.map.shape[:2]
        return self.map[int(np.clip(y * self.sy, 0, h - 1)),
                        int(np.clip(x * self.sx, 0, w - 1))]


def ring_mask(mask, inner, outer):
    k = np.ones((3, 3), np.uint8)
    a = cv2.dilate(mask, k, iterations=max(1, outer))
    b = cv2.dilate(mask, k, iterations=max(0, inner)) if inner > 0 else mask
    return cv2.subtract(a, b)


def lab_stats(img, mask):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    sel = mask > 0
    if sel.sum() < 10:
        return None
    px = lab[sel]
    return px.mean(0), px.std(0) + 1e-3


def dhash(img, size=16):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    return np.packbits((s[:, 1:] > s[:, :-1]).ravel())


DUP_LIMIT = 0.022      # pictures closer than this are duplicates (measured:
                       # same picture + camera noise <= 0.016, the closest
                       # real different pictures >= 0.035)


def look_sig(img, width=64):
    """Small normalised grey thumbnail: what a picture looks like overall.
    Mean absolute difference between two of these < DUP_LIMIT = duplicate
    (noise is averaged away, light and part changes are not)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = g.shape
    H = max(8, int(round(h * width / w)))
    sm = cv2.resize(g, (width, H), interpolation=cv2.INTER_AREA)
    sm = sm.astype(np.float32)
    return ((sm - sm.mean()) / (sm.std() + 1e-3)).ravel()


class _SigStore:
    """Look signatures of the generated pictures (generated/sigs.npz)."""

    def __init__(self, project, items):
        self.path = project.path("generated", "sigs.npz")
        self.names, rows = [], []
        have = {}
        try:
            d = np.load(self.path)
            have = dict(zip([str(n) for n in d["names"]], d["sigs"]))
        except Exception:                           # noqa: BLE001
            pass
        for it in items:                            # missing ones: compute
            sg = have.get(it["name"])
            if sg is None:
                im = project.gen_image(it["name"])
                if im is None:
                    continue
                sg = look_sig(im)
            self.names.append(it["name"])
            rows.append(np.asarray(sg, np.float32))
        self.buf = np.stack(rows) if rows else None
        self.n = len(rows)

    def is_dup(self, sg):
        if not self.n:
            return False
        if self.buf.shape[1] != sg.shape[0]:
            return False
        d = np.abs(self.buf[:self.n] - sg[None]).mean(axis=1)
        return float(d.min()) < DUP_LIMIT

    def add(self, name, sg):
        if self.buf is None:
            self.buf = np.zeros((64, sg.shape[0]), np.float32)
        if self.n >= len(self.buf):
            self.buf = np.vstack([self.buf, np.zeros_like(self.buf)])
        self.buf[self.n] = sg
        self.n += 1
        self.names.append(name)

    def save(self):
        if self.n:
            np.savez_compressed(self.path, names=np.array(self.names),
                                sigs=self.buf[:self.n].astype(np.float16))


def hamming(a, b):
    return int(np.unpackbits(np.bitwise_xor(a, b)).sum())


# ------------------------------------------------------------- data model
class Instance:
    """One marked part cut out of one source shot."""

    def __init__(self, shot_img, mask, cls, sid, idx):
        x, y, w, h = cv2.boundingRect(mask)
        pad = max(4, int(0.08 * max(w, h)))
        H, W = mask.shape
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        self.cls, self.sid, self.idx = int(cls), sid, idx
        self.img = shot_img[y0:y1, x0:x1].copy()
        self.mask = mask[y0:y1, x0:x1].copy()
        self.alpha = soft_alpha(self.img, self.mask)
        self.offset = (x0, y0)
        M = cv2.moments(mask, binaryImage=True)
        self.center = (M["m10"] / max(M["m00"], 1), M["m01"] / max(M["m00"],
                                                                     1))
        self.area = float(cv2.countNonZero(mask))
        self.size = math.sqrt(self.area)
        r = ring_mask(mask, 2, max(4, int(0.25 * self.size)))
        self.ring_stats = lab_stats(shot_img, r)
        self.ring_sharp = sharpness(shot_img, r)
        self.noise = noise_sigma(shot_img, cv2.bitwise_not(
            cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)))


class Distractor:
    """An 'other object' (clutter): a cut-out that is NOT a part.  It is
    pasted with the same light / noise / shadow handling as the parts, but
    never labelled."""
    cls = -1
    sid, idx = "clutter", 0

    def __init__(self, img, alpha):
        self.img = img
        self.alpha = alpha.astype(np.float32)
        if self.alpha.max() > 1.5:
            self.alpha /= 255.0
        m = (self.alpha > 0.5).astype(np.uint8)
        M = cv2.moments(m, binaryImage=True)
        h, w = m.shape
        self.center = (M["m10"] / M["m00"], M["m01"] / M["m00"]) \
            if M["m00"] > 0 else (w / 2.0, h / 2.0)
        self.offset = (0, 0)
        self.area = float(max(1, m.sum()))
        self.size = math.sqrt(self.area)
        self.light = None
        self.focus_tab = None


class Background:
    """A real background picture.  holes = places of parts that were painted
    out ([(cls, mask)]); a part must be put back over each of them."""

    def __init__(self, img, holes=(), real_empty=False, sid=None):
        self.img = img
        self.holes = list(holes)
        # pixels that are real camera pixels (not painted in): light, focus
        # and noise are only ever measured there
        valid = np.full(img.shape[:2], 255, np.uint8)
        for _c, m in self.holes:
            valid[cv2.dilate(m, np.ones((3, 3), np.uint8),
                             iterations=6) > 0] = 0
        self.valid = valid
        self.auto = False
        self.real_empty = real_empty
        self.sid = sid
        # pictures of the station from the same camera have the same focus:
        # only a separate empty-station picture can be softer
        self.focus = 0.0                # set in prepare() for imports only
        self.noise = noise_sigma(img)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.flat_hint = float(g.std())


def _fit(img, w, h, rng):
    """Background picture -> exactly the region size (crop or resize)."""
    ih, iw = img.shape[:2]
    if (iw, ih) == (w, h):
        return img
    if iw >= w and ih >= h:
        x = int(rng.integers(0, iw - w + 1))
        y = int(rng.integers(0, ih - h + 1))
        return img[y:y + h, x:x + w].copy()
    s = max(w / iw, h / ih)
    r = cv2.resize(img, (int(math.ceil(iw * s)), int(math.ceil(ih * s))),
                   interpolation=cv2.INTER_LINEAR)
    return _fit(r, w, h, rng)


def _clean_cached(project, sid, img, masks):
    """Shot with its parts painted out - made once, kept in the project."""
    import hashlib
    h = hashlib.md5(img[::3, ::3].tobytes())
    for mk in masks:
        h.update(np.packbits(mk > 0).tobytes())
    d = project.path("cache")
    fn = os.path.join(d, f"clean_{sid}_{h.hexdigest()[:12]}.png")
    im = cv2.imread(fn) if os.path.isfile(fn) else None
    if im is not None and im.shape == img.shape:
        return im
    im = remove_objects(img, masks, seed=int(h.hexdigest()[:6], 16))
    os.makedirs(d, exist_ok=True)
    for old in os.listdir(d):                   # older versions of this shot
        if old.startswith(f"clean_{sid}_"):
            try:
                os.remove(os.path.join(d, old))
            except OSError:
                pass
    cv2.imwrite(fn, im)
    return im


def auto_empty(raws, masks_all, min_free=3, min_cover=1.0):
    """Empty station rebuilt from REAL pixels: when the parts were moved
    between shots (camera and station fixed), every place of the station is
    free in some shots.  The per-pixel median over the shots where that
    pixel is free gives the station without parts - no painting at all.
    Returns a Background or None (parts never moved, camera moved, ...)."""
    if len(raws) < 4:
        return None
    H, W = raws[0].shape[:2]
    if any(r.shape != raws[0].shape for r in raws):
        return None
    # the camera / station must not have moved between the shots
    g0 = cv2.cvtColor(raws[0], cv2.COLOR_BGR2GRAY)
    free_all = np.ones((H, W), bool)
    for ms in masks_all:
        for m in ms:
            free_all &= m == 0
    for r in raws[1:]:
        d = cv2.absdiff(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), g0)
        if free_all.sum() > 500 and np.median(d[free_all]) > 12:
            return None
    covered = np.zeros((len(raws), H, W), bool)
    for i, ms in enumerate(masks_all):
        for m in ms:
            covered[i] |= cv2.dilate(m, np.ones((3, 3), np.uint8),
                                     iterations=3) > 0
    nfree = (~covered).sum(0)
    ok = nfree >= min_free
    # every pixel must have been free in some shots: a painted spot would be
    # in EVERY picture made on this background (a fixed pattern)
    if ok.mean() < min_cover:
        return None
    out = np.zeros_like(raws[0])
    stack_rows = max(1, int(4e7 // (len(raws) * W * 3 * 4)))
    for y0 in range(0, H, stack_rows):
        y1 = min(H, y0 + stack_rows)
        st = np.stack([r[y0:y1] for r in raws]).astype(np.float32)
        cv = covered[:, y0:y1]
        st[cv] = np.nan
        with warnings.catch_warnings():          # never-free pixels: NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(st, axis=0)
        out[y0:y1] = np.nan_to_num(med, nan=0).astype(np.uint8)
    if not ok.all():                 # the few never-free pixels: painted
        from .segment import remove_objects
        hole = (~ok).astype(np.uint8) * 255
        out = remove_objects(out, [hole])
    # a median of N shots is less noisy than one shot: give the camera
    # noise back, or the empty station would look "too clean"
    want = float(np.median([noise_sigma(r, (~covered[i] * 255).astype(
        np.uint8)) for i, r in enumerate(raws[:6])]))
    have = noise_sigma(out, (ok * 255).astype(np.uint8))
    add = math.sqrt(max(0.0, want * want - have * have))
    if add > 0.15:
        rng = np.random.default_rng(len(raws))
        mono = all(is_mono(r) for r in raws[:3])
        nz = rng.normal(0, add, (H, W) if mono else out.shape)
        if mono:
            nz = nz[..., None]
        out = np.clip(out.astype(np.float32) + nz, 0, 255).astype(np.uint8)
    bg = Background(out, real_empty=True)
    bg.valid = (ok * 255).astype(np.uint8)
    bg.auto = True
    return bg


def prepare(project, log=None):
    """Read the project into instances + backgrounds + statistics."""
    w, h = project.data["region_size"]
    shots = [s for s in project.source_shots() if s["objects"]]

    def one(s):
        img = project.shot_image(s["id"])
        objs = project.objects_of(s["id"])
        if img is None or not objs:
            return None
        its = [Instance(img, m, cls, s["id"], k)
               for k, (cls, m) in enumerate(objs)]
        tab = focus_table(img)
        lm = IllumMap(img)
        for it in its:
            it.focus_tab = tab
            it.light = lm.at(*it.center)
        clean = _clean_cached(project, s["id"], img, [m for _, m in objs])
        bgo = Background(clean, holes=objs, sid=s["id"])
        bgo.raw = img                      # the real shot (with its parts)
        return img, its, bgo

    with ThreadPoolExecutor(max(1, min(8, os.cpu_count() or 2))) as pool:
        res = [r for r in pool.map(one, shots) if r is not None]
    inst, bgs, seen_pos, counts, raws = [], [], {}, [], []
    layouts, masks_all = [], []
    for img, its, bg in res:
        raws.append(img)
        layouts.append([(it.cls, it.center) for it in its])
        masks_all.append([m for _c, m in bg.holes])
        cnt = {}
        for it in its:
            inst.append(it)
            seen_pos.setdefault(it.cls, []).append(it.center)
            cnt[it.cls] = cnt.get(it.cls, 0) + 1
        counts.append(cnt)
        bgs.append(bg)
    empties = []
    if project.data.get("use_backgrounds"):
        for b in project.background_images():
            bg = Background(b, real_empty=True)
            # captured from the camera region (same size) = same camera and
            # focus: never blurred.  Imported pictures may be softer.
            if (b.shape[1], b.shape[0]) != (w, h):
                bg.focus = focus_measure(cv2.resize(
                    b, (w, h), interpolation=cv2.INTER_AREA))
            empties.append(bg)
    dis = []
    for img, alpha in project.distractor_images():
        try:
            dis.append(Distractor(img, alpha))
        except Exception:                       # noqa: BLE001
            pass
    auto = auto_empty(raws, masks_all)
    if auto is not None:
        empties.append(auto)
    mono = bool(raws) and all(is_mono(r) for r in raws)
    if log:
        log(f"{len(inst)} part cut-outs from {len(bgs)} shots, "
            f"{len(empties) - (auto is not None)} empty-station pictures"
            + (" + 1 empty station rebuilt from the shots"
               if auto is not None else "")
            + (" (mono camera)" if mono else ""))
    return {"size": (w, h), "instances": inst, "shot_bgs": bgs,
            "empty_bgs": empties, "seen_pos": seen_pos, "counts": counts,
            "mono": mono, "layouts": layouts or [[]], "distractors": dis}


# --------------------------------------------------------- one part warp
def _warp_instance(it, rng, g, small=False, exact=False):
    """Turn / resize / flip / tilt the cut-out.  Returns (img, alpha) with
    the part centred in a canvas big enough to hold it.
    small = a part put back over a painted-out place (it must cover it, so
    only a tiny turn); exact = the cut-out as it is (always covers)."""
    rot = min(float(g["rotate"]), 3.0) if small else float(g["rotate"])
    sc = min(float(g["scale"]), 0.03) if small else float(g["scale"])
    if exact:
        rot = sc = 0.0
    ang = float(rng.uniform(-rot, rot)) if rot > 0 else 0.0
    s = float(1.0 + rng.uniform(-sc, sc)) if sc > 0 else 1.0
    if small:
        s = max(s, 1.0)
    img, a = it.img, it.alpha
    if not small and g.get("flip_h") and rng.random() < 0.5:
        img, a = img[:, ::-1], a[:, ::-1]
    if not small and g.get("flip_v") and rng.random() < 0.5:
        img, a = img[::-1], a[::-1]
    h, w = a.shape
    cx, cy = it.center[0] - it.offset[0], it.center[1] - it.offset[1]
    diag = int(math.ceil(math.hypot(w, h) * s)) + 6
    M = cv2.getRotationMatrix2D((cx, cy), ang, s)
    M[0, 2] += diag / 2 - cx
    M[1, 2] += diag / 2 - cy
    P = np.vstack([M, [0, 0, 1]]).astype(np.float64)
    view = float(g.get("view_angle", 0.0))
    if not small and not exact and view > 0:
        # seen from another angle: the plane of the part is tilted
        P = fx.view_homography(diag, diag, view, rng) @ P
    elif not small and not exact and rng.random() < 0.5:
        # a slight perspective tilt (camera never sees a part perfectly flat)
        k = 0.015 * float(rng.uniform(-1, 1))
        q = 0.015 * float(rng.uniform(-1, 1))
        src = np.float32([[0, 0], [diag, 0], [diag, diag], [0, diag]])
        dst = src + np.float32([[k * diag, q * diag], [-k * diag, -q * diag],
                                [k * diag, q * diag], [-k * diag, -q * diag]
                                ]) * 0.5
        P = cv2.getPerspectiveTransform(src, dst).astype(np.float64) @ P
    # random sub-pixel phase: no two copies share the same resampling
    if not exact:
        P[0, 2] += float(rng.uniform(-0.5, 0.5))
        P[1, 2] += float(rng.uniform(-0.5, 0.5))
    # Lanczos keeps the fine texture (bilinear would soften the part and
    # make it look smoother than the background - a paste mark)
    wi = cv2.warpPerspective(np.ascontiguousarray(img), P, (diag, diag),
                             flags=cv2.INTER_LANCZOS4,
                             borderMode=cv2.BORDER_REPLICATE)
    wa = cv2.warpPerspective(np.ascontiguousarray(a), P, (diag, diag),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ys, xs = np.nonzero(wa > 0.02)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    return wi[y0:y1, x0:x1], wa[y0:y1, x0:x1], (diag / 2 - x0, diag / 2 - y0)


# --------------------------------------------------------- compositing
def _relight(part, it, light_new, strength):
    """Brightness / colour cast of the part follow the LIGHT at its new place
    compared with the light where it was photographed (large-scale light
    field, so a white print next to a part does not make it brighter)."""
    light_src = getattr(it, "light", None)
    if light_src is None or light_new is None:
        return part
    gain = float(np.clip((light_new[0] + 8) / (light_src[0] + 8), 0.85,
                         1.18)) ** strength
    if abs(gain - 1) < 0.01 and strength <= 0:
        return part
    lab = cv2.cvtColor(part, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= gain
    lab[..., 1] += strength * 0.5 * (light_new[1] - light_src[1])
    lab[..., 2] += strength * 0.5 * (light_new[2] - light_src[2])
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8),
                        cv2.COLOR_LAB2BGR)


def _match_noise(part, alpha, target, rng, ref_level=None):
    """Add fresh noise until the part has the camera noise of the
    background.  Like a real sensor, the noise follows the brightness
    (shot noise ~ sqrt(level)) and saturated pixels (0 / 255) stay put."""
    have = noise_sigma(part, (alpha > 0.9).astype(np.uint8))
    add = math.sqrt(max(0.0, target * target - have * have))
    if add < 0.15:
        return part
    f = part.astype(np.float32)
    lum = f.mean(2) if f.ndim == 3 else f
    if ref_level is not None and ref_level > 0:
        scale = np.sqrt((lum + 6.0) / (float(ref_level) + 6.0))
        scale = np.clip(scale, 0.15, 2.0)
    else:
        scale = np.ones_like(lum)
    sat = (lum <= 2) | (lum >= 253)
    scale[sat] = 0.0
    n_lum = rng.normal(0, add * 0.8, lum.shape).astype(np.float32) * scale
    n_chr = rng.normal(0, add * 0.45, f.shape).astype(np.float32) \
        * scale[..., None]
    out = f + n_lum[..., None] + n_chr
    return np.clip(out, 0, 255).astype(np.uint8)


def _lap_blend(fg, bg, alpha, levels=3):
    """Laplacian pyramid blend of a small patch (fg over bg by alpha)."""
    h, w = alpha.shape
    if min(h, w) < 2 ** (levels + 2):
        levels = max(1, int(math.log2(max(2, min(h, w)))) - 2)
    a = alpha.astype(np.float32)
    f = fg.astype(np.float32)
    b = bg.astype(np.float32)
    gf, gb, ga = [f], [b], [a]
    for _ in range(levels):
        gf.append(cv2.pyrDown(gf[-1]))
        gb.append(cv2.pyrDown(gb[-1]))
        ga.append(cv2.pyrDown(ga[-1]))
    out = gf[-1] * ga[-1][..., None] + gb[-1] * (1 - ga[-1][..., None])
    for i in range(levels - 1, -1, -1):
        sz = (gf[i].shape[1], gf[i].shape[0])
        lf = gf[i] - cv2.pyrUp(gf[i + 1], dstsize=sz)
        lb = gb[i] - cv2.pyrUp(gb[i + 1], dstsize=sz)
        lap = lf * ga[i][..., None] + lb * (1 - ga[i][..., None])
        out = cv2.pyrUp(out, dstsize=sz) + lap
    # keep the part itself exactly (only the transition is blended)
    core = (a > 0.98)[..., None]
    out = np.where(core, f, out)
    # The pyramid spreads the part's colours over the whole patch; on a
    # small part that spread reaches the patch border and leaves a faint
    # RECTANGLE (a fixed pattern a model would learn).  So the blend may
    # only change a thin band at the edge of the part (<= 2 px outside it);
    # everything further out stays exactly the background.
    band = cv2.dilate((a > 0.02).astype(np.uint8), np.ones((3, 3), np.uint8),
                      iterations=1).astype(np.float32)
    w = cv2.GaussianBlur(band, (0, 0), 0.5) * band
    w = np.maximum(w, a)[..., None]
    out = b + (out - b) * w
    return np.clip(out, 0, 255).astype(np.uint8)


def _paste(canvas, part, alpha, x, y, rng, light_dir, g, it, bgref,
           valid=None, bg_focus=0.0, illum=None):
    """Paste part (top-left x, y) with relight, blur + noise match and shadow.
    Returns the full-size alpha of the pasted part (float32)."""
    H, W = canvas.shape[:2]
    ph, pw = alpha.shape
    X0, Y0 = max(0, x), max(0, y)
    X1, Y1 = min(W, x + pw), min(H, y + ph)
    if X1 <= X0 or Y1 <= Y0:
        return None
    sx, sy = X0 - x, Y0 - y
    part = part[sy:sy + Y1 - Y0, sx:sx + X1 - X0]
    alpha = alpha[sy:sy + Y1 - Y0, sx:sx + X1 - X0]
    full = np.zeros((H, W), np.float32)
    full[Y0:Y1, X0:X1] = alpha
    m8 = (full > 0.5).astype(np.uint8) * 255
    if cv2.countNonZero(m8) < 8:
        return None
    ring = ring_mask(m8, 2, max(4, int(0.25 * it.size)))
    if valid is not None:
        rv = cv2.bitwise_and(ring, valid)
        if cv2.countNonZero(rv) < 0.25 * max(1, cv2.countNonZero(ring)):
            rv = cv2.bitwise_and(ring_mask(m8, 2, max(10, int(
                0.6 * it.size))), valid)
        ring = rv if cv2.countNonZero(rv) >= 30 else valid
    # 0. this copy looks a little different (only real parts, not clutter)
    if getattr(it, "cls", -1) >= 0:
        part = fx.vary_part(part, alpha, rng, float(g.get("part_var", 0.0)),
                            float(g.get("hue_shift", 0.0)),
                            mono=bool(g.get("_mono")))
    # 1. light
    if illum is not None:
        part = _relight(part, it, illum.at((X0 + X1) / 2.0, (Y0 + Y1) / 2.0),
                        strength=float(rng.uniform(0.6, 1.0)))
    # 2. focus: blur the part only when the BACKGROUND PICTURE is softer
    #    than the picture the part came from (measured on whole pictures,
    #    so a plain surface next to a busy one is never taken for blur)
    nz_new = bgref_noise(bgref, ring)
    sig = blur_for(getattr(it, "focus_tab", None), bg_focus)
    if sig > 0.25:
        part = cv2.GaussianBlur(part, (0, 0), min(2.0, sig))
    # 3. noise equal to the background's camera noise
    ring_lvl = float(cv2.mean(cv2.cvtColor(bgref, cv2.COLOR_BGR2GRAY),
                              ring)[0])
    part = _match_noise(part, alpha, nz_new, rng, ref_level=ring_lvl)
    # 4. soft contact shadow (one light direction for the whole picture);
    #    strength, softness and distance from the settings, each +-40 %
    if rng.random() < float(g["shadow"]):
        dist = float(g.get("shadow_dist", 0.03)) * rng.uniform(0.6, 1.4)
        off = it.size * dist
        dx, dy = light_dir[0] * off, light_dir[1] * off
        sig = max(1.0, it.size * float(g.get("shadow_soft", 0.04))
                  * rng.uniform(0.6, 1.4))
        op = float(np.clip(float(g.get("shadow_strength", 0.25))
                           * rng.uniform(0.6, 1.4), 0, 0.9))
        # only around the part (fast on big pictures)
        m = int(abs(dx) + abs(dy) + 3 * sig) + 2
        sx0, sy0 = max(0, X0 - m), max(0, Y0 - m)
        sx1, sy1 = min(W, X1 + m), min(H, Y1 + m)
        loc = full[sy0:sy1, sx0:sx1]
        Ms = np.float32([[1, 0, dx], [0, 1, dy]])
        sh = cv2.warpAffine(loc, Ms, (loc.shape[1], loc.shape[0]))
        sh = cv2.GaussianBlur(sh, (0, 0), sig)
        reg = canvas[sy0:sy1, sx0:sx1].astype(np.float32)
        canvas[sy0:sy1, sx0:sx1] = np.clip(
            reg * (1 - op * sh)[..., None], 0, 255).astype(np.uint8)
    # 5. blend
    roi = canvas[Y0:Y1, X0:X1]
    # outside the part the cut-out holds stray pixels: replace them by the
    # background so no blend can carry them in
    part = np.where((alpha > 0.02)[..., None], part, roi)
    if rng.random() < 0.3:
        canvas[Y0:Y1, X0:X1] = _lap_blend(part, roi, alpha)
    else:
        a = alpha
        if rng.random() < 0.3:
            a = cv2.GaussianBlur(a, (0, 0), float(rng.uniform(0.3, 0.6)))
            a = np.maximum(a, (alpha > 0.98) * alpha)
        a3 = a[..., None]
        canvas[Y0:Y1, X0:X1] = np.clip(part.astype(np.float32) * a3
                                       + roi.astype(np.float32) * (1 - a3),
                                       0, 255).astype(np.uint8)
    return full


EDGE_D = 1          # px around an old part that come from the painted picture
EDGE_ALPHA = 0.02   # ... where the new copy does not touch them (alpha)


def _same_place(it, hole):
    M = cv2.moments(hole, binaryImage=True)
    hx, hy = M["m10"] / max(1, M["m00"]), M["m01"] / max(1, M["m00"])
    return math.hypot(it.center[0] - hx, it.center[1] - hy) < 0.25 * it.size


def bgref_noise(bg, ring):
    n = noise_sigma(bg, ring)
    return n if n > 0 else noise_sigma(bg)


def _global_look(img, rng, strength, mono=False):
    """Changes of the whole picture: light level, contrast, gamma, white
    balance, sensor gain noise, focus.  The same for part and background."""
    if strength <= 0:
        return (cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                             cv2.COLOR_GRAY2BGR) if mono else img)
    s = float(strength)
    f = img.astype(np.float32) / 255.0
    gain = 1 + rng.uniform(-0.35, 0.35) * s
    gamma = math.exp(rng.uniform(-0.25, 0.25) * s)
    contrast = 1 + rng.uniform(-0.25, 0.25) * s
    wb = 1 + rng.uniform(-0.06, 0.06, 3) * s
    f = np.power(np.clip(f * gain, 0, 1), gamma)
    mean = f.mean()
    f = (f - mean) * contrast + mean
    f = f * wb[None, None, :].astype(np.float32)
    # light falls off a bit differently (vignette / lamp position)
    if rng.random() < 0.4:
        h, w = f.shape[:2]
        cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.hypot((xx - cx) / w, (yy - cy) / h)
        f *= (1 - 0.18 * s * r ** 2)[..., None]
    out = np.clip(f * 255, 0, 255)
    if rng.random() < 0.35:                       # camera gain went up
        out += rng.normal(0, rng.uniform(0.5, 2.0) * s, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.12 * s:                   # slightly out of focus
        out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(0.4, 1.0)))
    if mono:                       # a mono camera never gives a colour tint
        out = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY),
                           cv2.COLOR_GRAY2BGR)
    return out


# ------------------------------------------------------------ one picture
class Generator:
    def __init__(self, project, log=None):
        self.p = project
        self.g = dict(project.data["gen"])
        self.data = prepare(project, log)
        self.W, self.H = self.data["size"]
        self.by_cls = {}
        for it in self.data["instances"]:
            self.by_cls.setdefault(it.cls, []).append(it)
        if self.g.get("layout") == "loose":
            # parts cut by the edge when the area was made smaller are not
            # pasted as whole parts (as long as there are whole ones)
            cut = {(s["id"], k) for s in project.shots
                   for k, o in enumerate(s["objects"]) if o.get("cut")}
            for c, its in self.by_cls.items():
                whole = [i for i in its if (i.sid, i.idx) not in cut]
                self.by_cls[c] = whole or its
        self.use = {id(it): 0 for it in self.data["instances"]}
        self._cls_use = {}
        self.g["_mono"] = self.data["mono"]
        self._lock = threading.Lock()
        self._cnt_hist = self.data["counts"] or [{}]

    # parts drawn evenly over all cut-outs: the least used first
    def _pick(self, cls, rng, near=None, area=None):
        """A cut-out of class `cls`, the least used first.
        near=(x, y): only copies photographed at that place (the same
        footprint of a fixed product); area: only copies of about that
        size.  Falls back step by step when nothing fits."""
        items = self.by_cls.get(cls)
        if not items:
            return None
        if near is not None:
            same = [i for i in items if math.hypot(
                i.center[0] - near[0], i.center[1] - near[1]) < 0.35 * i.size]
            if same:
                items = same
                area = None
        if area:
            sized = [i for i in items if 0.8 * area <= i.area <= 1.25 * area]
            if sized:
                items = sized
        with self._lock:
            u = np.array([self.use[id(i)] for i in items], np.float64)
            w = np.exp(-(u - u.min()) * 0.7)
            it = items[int(rng.choice(len(items), p=w / w.sum()))]
            self.use[id(it)] += 1
        return it

    def _plan(self, rng):
        """{cls: number} for one picture.
        Parts per picture set (count_min / count_max): that many parts,
        the part kinds taken in turn so every kind is used as often.
        Otherwise: like the source shots, +-1."""
        g = self.g
        cmin = int(g.get("count_min") or 0)
        cmax = int(g.get("count_max") or 0)
        if cmax > 0:
            n = int(rng.integers(max(0, min(cmin, cmax)), cmax + 1))
            base = {}
            kinds = sorted(self.by_cls)
            for _ in range(n):
                with self._lock:
                    use = np.array([self._cls_use.get(c, 0) for c in kinds],
                                   np.float64)
                    w = np.exp(-(use - use.min()) * 0.5)
                    c = kinds[int(rng.choice(len(kinds), p=w / w.sum()))]
                    self._cls_use[c] = self._cls_use.get(c, 0) + 1
                base[c] = base.get(c, 0) + 1
            return base
        base = dict(self._cnt_hist[int(rng.integers(len(self._cnt_hist)))])
        for c in list(base):
            if rng.random() < 0.25:
                base[c] = max(0, base[c] + int(rng.choice([-1, 1])))
        for c in self.by_cls:
            if c not in base and rng.random() < 0.15:
                base[c] = 1
        mx = int(g.get("max_objects") or 0)
        if mx > 0:
            while sum(base.values()) > mx:
                c = max(base, key=base.get)
                base[c] -= 1
        return base

    def _place(self, it, pw, ph, anchor, rng, near):
        """Where a loose part goes.  near: around a place where this part
        really was in the shots, spread as much as the real places spread
        (x "Place spread").  Otherwise: anywhere in the area."""
        if near:
            pts = self.data["seen_pos"].get(it.cls) or [(self.W / 2,
                                                          self.H / 2)]
            cx, cy = pts[int(rng.integers(len(pts)))]
            arr = np.asarray(pts, np.float64)
            sx, sy = (arr.std(0) if len(arr) > 1 else (0.0, 0.0))
            k = float(self.g.get("place_spread", 1.0))
            mn = 0.01 * math.hypot(self.W, self.H)
            cx += rng.normal(0, k * max(sx, mn))
            cy += rng.normal(0, k * max(sy, mn))
        else:
            cx = rng.uniform(0.1 * pw, self.W - 0.1 * pw)
            cy = rng.uniform(0.1 * ph, self.H - 0.1 * ph)
        return int(round(cx - anchor[0])), int(round(cy - anchor[1]))

    def make(self, seed):
        """One picture.  Returns (image, labels dict) or None."""
        rng = np.random.default_rng(seed)
        g = self.g
        mono = self.data["mono"]
        fixed = g.get("layout", "fixed") == "fixed"
        empties = self.data["empty_bgs"]
        shots = self.data["shot_bgs"]
        count_set = int(g.get("count_max") or 0) > 0 and not fixed
        negative = bool(empties) and rng.random() < float(g["negatives"])
        # loose parts look best on a truly empty station (and an exact
        # number of parts needs one); a fixed layout mostly keeps its shot
        p_empty = 1.0 if count_set else (0.8 if not fixed else 0.35)
        use_empty = bool(empties) and (negative or not shots
                                       or rng.random() < p_empty)
        bg = (empties[int(rng.integers(len(empties)))] if use_empty
              else shots[int(rng.integers(len(shots)))])
        if bg.real_empty:
            canvas = _fit(bg.img, self.W, self.H, rng).copy()
            valid = (bg.valid if bg.valid.shape == canvas.shape[:2]
                     else np.full((self.H, self.W), 255, np.uint8))
            # an empty station may move a little / be mirrored
            if valid.min() == 255:
                canvas = fx.move_background(
                    canvas, rng, float(g.get("bg_move", 0.0)),
                    bool(g.get("bg_flip_h")), bool(g.get("bg_flip_v")))
        else:
            canvas, valid = bg.img.copy(), bg.valid
        painted = valid == 0 if valid is not None else None   # not real px
        def full_alpha(a, x, y):
            full = np.zeros((self.H, self.W), np.float32)
            X0, Y0 = max(0, x), max(0, y)
            X1, Y1 = min(self.W, x + a.shape[1]), min(self.H, y + a.shape[0])
            if X1 <= X0 or Y1 <= Y0:
                return None, 0.0
            full[Y0:Y1, X0:X1] = a[Y0 - y:Y1 - y, X0 - x:X1 - x]
            return full, float(full.sum()) / max(1e-6, float(a.sum()))

        # 1. plan a part for every place of an old part (shot background).
        #    The picture starts from the ORIGINAL shot: real camera pixels
        #    everywhere; only the thin slivers of the old part that the new
        #    copy does not cover come from the painted-out picture.  (A
        #    painted ring around every part would be a fixed pattern.)
        fill_plan = []
        if not bg.real_empty:
            canvas = (bg.raw.copy() if getattr(bg, "raw", None) is not None
                      else canvas)
            need_px = np.zeros((self.H, self.W), bool)
            k3 = np.ones((3, 3), np.uint8)
            for cls, hole in bg.holes:
                core = cv2.erode(hole, k3, iterations=2)
                need = max(1, cv2.countNonZero(core))
                M = cv2.moments(hole, binaryImage=True)
                hx = M["m10"] / max(1, M["m00"])
                hy = M["m01"] / max(1, M["m00"])
                fixed_place = (hx, hy) if fixed else None
                done = False
                for t in range(14):
                    exact = t >= 10            # last tries: its own part
                    it = self._pick(cls, rng, near=fixed_place,
                                    area=float(cv2.countNonZero(hole)))
                    if it is None:
                        break
                    if exact:
                        it = next((i for i in self.by_cls[cls]
                                   if i.sid == bg.sid and _same_place(i, hole)),
                                  it)
                    w = _warp_instance(it, rng, g, small=True, exact=exact)
                    if w is None:
                        continue
                    part, a, anc = w
                    j = 0 if exact else 1
                    x = int(round(hx - anc[0] + j * rng.uniform(-1, 1)))
                    y = int(round(hy - anc[1] + j * rng.uniform(-1, 1)))
                    full, _ = full_alpha(a, x, y)
                    if full is None:
                        continue
                    cov = cv2.countNonZero(((full > 0.5) & (core > 0))
                                           .astype(np.uint8)) / need
                    if cov < (0.97 if not exact else 0.85):
                        continue
                    fill_plan.append((it, part, a, x, y))
                    # old part pixels (and 1 px of its soft edge) that the
                    # new copy does not touch at all; under the new copy's
                    # own soft edge the real pixels stay
                    need_px |= (cv2.dilate(hole, k3, iterations=EDGE_D) > 0) & \
                        ~(full > EDGE_ALPHA)
                    done = True
                    break
                if not done:
                    return None
            if need_px.any():
                wgt = cv2.GaussianBlur(need_px.astype(np.float32), (0, 0),
                                       0.8)
                wgt = np.maximum(wgt, need_px.astype(np.float32))[..., None]
                canvas = np.clip(canvas.astype(np.float32) * (1 - wgt)
                                 + bg.img.astype(np.float32) * wgt, 0, 255
                                 ).astype(np.uint8)
            painted = need_px
        # the station itself looks a bit different; marks on its surface
        canvas = fx.vary_background(canvas, rng, float(g.get("bg_var", 0.0)),
                                    mono)
        canvas = fx.scratches(canvas, rng, float(g.get("scratches", 0.0)))
        canvas = fx.smudges(canvas, rng, float(g.get("smudges", 0.0)))
        bgref = canvas.copy()             # light / focus / noise reference
        illum = IllumMap(canvas)
        sd = float(g.get("shadow_dir", -1))
        ang = math.radians(sd) if sd >= 0 else rng.uniform(0, 2 * math.pi)
        light_dir = (math.cos(ang), math.sin(ang))
        # placed: [cls, full alpha, it, hole?, px, visible mask]
        placed = []
        diag = math.hypot(self.W, self.H)
        limit = float(g["overlap"])         # how much may be covered at most

        def cover_ok(new_a, need_min=None):
            """Every part keeps at least (1 - limit) of itself visible.
            need_min=(index, share): that part must be covered at least
            this much (deliberate occlusion)."""
            nm = new_a > 0.5
            for k, p in enumerate(placed):
                if not p[4]:
                    continue
                left = int((p[5] & ~nm).sum())
                if left < (1 - limit) * p[4]:
                    return False
                if need_min and k == need_min[0] and \
                        (p[4] - left) < need_min[1] * p[4]:
                    return False
            return True

        def put(it, part, a, x, y, hole=False, clutter=False):
            fa = _paste(canvas, part, a, x, y, rng, light_dir, g, it, bgref,
                        valid, bg.focus, illum)
            if fa is None:
                return False
            nm = fa > 0.5
            for p in placed:                # what is covered is not visible
                p[5] &= ~nm
            if not clutter:
                placed.append([it.cls, fa, it, hole, int(nm.sum()),
                               nm.copy()])
            return True

        # 1. the planned parts go back over the places of the old parts
        for it_, part_, a_, x_, y_ in fill_plan:
            put(it_, part_, a_, x_, y_, hole=True)
        # 2. more parts
        if not negative:
            if fixed and bg.real_empty:
                # fixed layout on an empty station: the layout of one real
                # shot, every part at its place with a small spread
                lay = self.data["layouts"][int(rng.integers(
                    len(self.data["layouts"])))]
                for cls, (cx, cy) in lay:
                    it = self._pick(cls, rng, near=(cx, cy))
                    if it is None:
                        continue
                    for _t in range(8):
                        w = _warp_instance(it, rng, g)
                        if w is None:
                            break
                        part, a, anc = w
                        sp = float(g.get("jitter", 0.01)) * diag
                        x = int(round(cx + rng.normal(0, sp) - anc[0]))
                        y = int(round(cy + rng.normal(0, sp) - anc[1]))
                        full, inside = full_alpha(a, x, y)
                        if full is None or inside < 0.9 or \
                                not cover_ok(full):
                            continue
                        put(it, part, a, x, y)
                        break
            elif not fixed:
                plan = self._plan(rng)
                if not bg.real_empty:
                    for c in [h[0] for h in bg.holes]:
                        plan[c] = max(0, plan.get(c, 0) - 1)
                for cls, n in plan.items():
                    for _ in range(n):
                        it = self._pick(cls, rng)
                        if it is None:
                            continue
                        for _t in range(25):
                            w = _warp_instance(it, rng, g)
                            if w is None:
                                break
                            part, a, anc = w
                            x, y = self._place(
                                it, a.shape[1], a.shape[0], anc, rng,
                                rng.random() >= float(g.get("place_anywhere",
                                                            0.0)))
                            full, inside = full_alpha(a, x, y)
                            # a part cut by the area edge only when allowed
                            if full is None or inside < 1.0 - float(
                                    g.get("edge_cut", 0.0)) - 0.003:
                                continue
                            if not cover_ok(full):
                                continue
                            put(it, part, a, x, y)
                            break
        # 3. other objects (clutter): your own cut-outs and small loose
        #    bits; some are put over a part on purpose (occlusion)
        n_clut = 0
        if rng.random() < float(g.get("clutter", 0.0)):
            n_clut = int(rng.integers(1, max(1, int(g.get("clutter_max", 3)))
                                      + 1))
        sizes = [p[2].size for p in placed] or \
            [float(np.median([i.size for i in self.data["instances"]]))]
        psize = float(np.median(sizes))
        lo, hi = float(g.get("clutter_size_min", 0.4)), \
            float(g.get("clutter_size_max", 1.2))
        lib = self.data.get("distractors") or []
        for _k in range(n_clut):
            target = psize * rng.uniform(min(lo, hi), max(lo, hi))
            if lib and rng.random() < 0.7:
                d = lib[int(rng.integers(len(lib)))]
                gg = dict(g, rotate=180.0, scale=0.0, view_angle=min(
                    15.0, float(g.get("view_angle", 0.0))))
                w = _warp_instance(d, rng, gg)
                if w is None:
                    continue
                part, a, anc = w
                f = target / max(1.0, d.size)
                if abs(f - 1) > 0.03:
                    nw = max(4, int(a.shape[1] * f))
                    nh = max(4, int(a.shape[0] * f))
                    part = cv2.resize(part, (nw, nh),
                                      interpolation=cv2.INTER_AREA if f < 1
                                      else cv2.INTER_LANCZOS4)
                    a = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_LINEAR)
                    anc = (anc[0] * f, anc[1] * f)
                src = d
            else:
                cut = fx.debris_cutout(bgref, target * 0.6, rng)
                if cut is None:
                    continue
                part, a = cut
                src = Distractor(part, a)
                anc = (a.shape[1] / 2.0, a.shape[0] / 2.0)
            occlude = placed and rng.random() < float(g.get("occl_chance",
                                                            0.0))
            for _t in range(25):
                if occlude:
                    k = int(rng.integers(len(placed)))
                    ys, xs = np.nonzero(placed[k][5])
                    if len(xs) == 0:
                        break
                    q = int(rng.integers(len(xs)))
                    cx, cy = xs[q], ys[q]
                    need = (k, 0.05)
                else:
                    cx, cy = rng.uniform(0, self.W), rng.uniform(0, self.H)
                    need = None
                x = int(round(cx - anc[0]))
                y = int(round(cy - anc[1]))
                full, inside = full_alpha(a, x, y)
                if full is None or inside < 0.6:
                    continue
                if not cover_ok(full, need):
                    continue
                put(src, part, a, x, y, clutter=True)
                break
        n_painted = 0
        if painted is not None and painted.any():
            cover = np.zeros(painted.shape, bool)
            for p_ in placed:
                cover |= p_[1] > 0.5
            n_painted = int((painted & ~cover).sum())   # what really shows
        # 4. dust and hairs lie on top of everything
        canvas = fx.dust(canvas, rng, float(g.get("dust", 0.0)), mono)
        canvas = fx.fibers(canvas, rng, float(g.get("fibers", 0.0)))
        # 5. light over the picture, then camera: gain, colour, focus, noise
        canvas = fx.lighting(canvas, rng, g, mono)
        canvas = _global_look(canvas, rng, float(g["light"]), mono=mono)
        # 6. labels from what is still visible
        objs = []
        # a part may be covered up to `limit`, so it always keeps a label
        min_vis = min(float(g.get("min_visible", 0.3)),
                      max(0.05, 1 - limit - 0.02))
        for cls, fa, it, _hole, tot, vis in placed:
            m8 = vis.astype(np.uint8) * 255
            n = cv2.countNonZero(m8)
            if n < max(16, min_vis * tot):
                continue
            x, y, w, h = cv2.boundingRect(m8)
            cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
            polys = []
            for c in cnts:
                if cv2.contourArea(c) < 4:
                    continue
                eps = max(0.5, 0.003 * cv2.arcLength(c, True))
                ap = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
                if len(ap) >= 3:
                    polys.append(ap.astype(int).tolist())
            if polys:
                objs.append({"cls": int(cls), "bbox": [x, y, w, h],
                             "polys": polys,
                             "visible": round(n / max(1, tot), 3),
                             "src": f"{it.sid}/{it.idx}"})
        if not objs and not negative:
            return None
        return canvas, {"objects": objs, "seed": int(seed),
                        "background": ("empty" if bg.real_empty
                                       else f"shot:{bg.sid}"),
                        "negative": negative, "clutter": n_clut,
                        "painted_px": n_painted}


# ---------------------------------------------------------------- batch
def generate(project, count=None, progress=None, stop=None, log=None,
             append=False, workers=None, focus=None):
    """Generate pictures into <project>/generated.  append=True tops up to
    `count` (after deleting some) instead of starting again.
    focus: ids of new shots whose parts are used first.
    progress(done, total); stop() -> True to stop.  Returns the item list."""
    gen = Generator(project, log)
    if focus:
        for it in gen.data["instances"]:
            if it.sid not in focus:
                gen.use[id(it)] = 3
    if not gen.data["instances"]:
        raise RuntimeError("no marked part in the source shots")
    count = int(count or project.data["gen"]["count"])
    if not append:
        project.clear_generated()
    os.makedirs(project.path("generated", "images"), exist_ok=True)
    os.makedirs(project.path("generated", "labels"), exist_ok=True)
    idx = project.gen_index()
    items = idx["items"]
    sigs = _SigStore(project, items)
    used_seeds = {it["seed"] for it in items}
    base = int(project.data["gen"].get("seed", 0)) * 1_000_003
    next_seed = base + (max(used_seeds) - base + 1 if used_seeds else 0)
    names = {it["name"] for it in items}
    nxt = 1
    workers = workers or max(1, min(8, (os.cpu_count() or 2)))
    t0 = time.time()
    rejected = 0
    n_start = len(items)
    with ThreadPoolExecutor(workers) as pool:
        while len(items) < count:
            if stop and stop():
                break
            need = count - len(items)
            seeds = list(range(next_seed, next_seed + min(need + 2,
                                                          workers * 2)))
            next_seed = seeds[-1] + 1
            for res in pool.map(gen.make, seeds):
                if res is None:
                    rejected += 1
                    continue
                img, lab = res
                hsh = dhash(img)
                sg = look_sig(img)
                if sigs.is_dup(sg):
                    rejected += 1           # a duplicate of one we have
                    continue
                while f"g_{nxt:05d}" in names:
                    nxt += 1
                name = f"g_{nxt:05d}"
                names.add(name)
                cv2.imwrite(project.path("generated", "images",
                                         name + ".png"), img)
                with open(project.path("generated", "labels",
                                       name + ".json"), "w") as f:
                    json.dump(lab, f)
                sigs.add(name, sg)
                items.append({"name": name, "seed": lab["seed"],
                              "hash": hsh.tobytes().hex(),
                              "n": len(lab["objects"]),
                              "negative": lab["negative"]})
                if len(items) >= count:
                    break
            if len(items) % 20 < workers * 2 or len(items) >= count:
                project.save_gen_index({"items": items})
                sigs.save()
            if progress:
                progress(len(items), count)
            if len(items) == n_start and rejected >= 60:
                raise RuntimeError(
                    "No picture could be made from these shots (60 tries). "
                    "Most likely a part mask is wrong (much bigger than the "
                    "part) or the parts fill the whole area.")
            if rejected > 20 * count + 200:
                if log:
                    log("too many pictures rejected - the shots may be too "
                        "few or the parts too big for the area")
                break
    project.save_gen_index({"items": items})
    sigs.save()
    if log:
        log(f"{len(items)} pictures ready in {time.time() - t0:.0f} s "
            f"({rejected} rejected as failed or duplicates)")
    return items


def draw_labels(img, lab, classes, fill=True):
    """Picture with its labels drawn (for the gallery)."""
    out = img.copy()
    pal = [(0, 255, 0), (255, 128, 0), (0, 128, 255), (255, 0, 255),
           (0, 255, 255), (255, 255, 0), (128, 0, 255), (0, 0, 255)]
    over = out.copy()
    for o in lab.get("objects", []):
        col = pal[o["cls"] % len(pal)]
        pts = [np.int32(p).reshape(-1, 1, 2) for p in o["polys"]]
        if fill:
            cv2.fillPoly(over, pts, col)
        cv2.polylines(out, pts, True, col, 1, cv2.LINE_AA)
        x, y, w, h = o["bbox"]
        cv2.rectangle(out, (x, y), (x + w, y + h), col, 1)
        if min(out.shape[:2]) >= 60:          # small pictures: no text
            name = classes[o["cls"]] if o["cls"] < len(classes) \
                else str(o["cls"])
            cv2.putText(out, name, (x, max(10, y - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    if fill:
        out = cv2.addWeighted(over, 0.25, out, 0.75, 0)
    return out
