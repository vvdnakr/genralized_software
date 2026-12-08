"""
segment.py  -  cut the part out of a region picture.

Order of the automatic cut (best first, whatever is available):
  1. SAM / MobileSAM      when the 'ultralytics' package is installed
                          (weights download by themselves the first time,
                           or put mobile_sam.pt in models/part_train_weights)
  2. empty-station diff   when an empty background picture of the same
                          region exists: the part is what differs from it
  3. GrabCut              colour model inside the box, always available

The operator then corrects it with the brush (add / erase) and with
"part" / "not part" clicks, which re-run GrabCut with those hints.

soft_alpha() turns the hard 0/255 mask into a soft edge that follows the
real edge of the part (guided filter), which the generator uses for blending.
"""
import os
import threading

import cv2
import numpy as np

WEIGHTS_DIR = os.path.join("models", "part_train_weights")

_sam = None
_sam_err = None
_sam_lock = threading.Lock()


def _largest_parts(mask, keep_ratio=0.15, box=None):
    """Keep the biggest connected piece and pieces at least keep_ratio of it
    (a part may be in a few pieces, specks are dropped).  Holes are filled."""
    m = (mask > 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m * 255
    areas = st[1:, cv2.CC_STAT_AREA]
    big = areas.max()
    out = np.zeros_like(m)
    for i, a in enumerate(areas, 1):
        if a >= keep_ratio * big:
            out[lab == i] = 1
    # fill holes (a part is solid; real holes can be painted back by hand)
    cnts, _ = cv2.findContours(out, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(out)
    cv2.drawContours(filled, cnts, -1, 1, cv2.FILLED)
    if box is not None:
        x, y, w, h = box
        clip = np.zeros_like(filled)
        clip[max(0, y):y + h, max(0, x):x + w] = 1
        filled &= clip
    return filled * 255


# --------------------------------------------------------------------- SAM
def sam_available():
    """(ok, reason)."""
    try:
        import ultralytics  # noqa: F401
        return True, ""
    except Exception as e:
        return False, (f"SAM not available ({type(e).__name__}).  "
                       "pip install ultralytics   for the best automatic cut")


def _get_sam():
    global _sam, _sam_err
    with _sam_lock:
        if _sam is not None or _sam_err is not None:
            return _sam
        try:
            from ultralytics import SAM
            local = os.path.join(WEIGHTS_DIR, "mobile_sam.pt")
            _sam = SAM(local if os.path.isfile(local) else "mobile_sam.pt")
        except Exception as e:                    # no package / no download
            _sam_err = f"{type(e).__name__}: {e}"
            _sam = None
        return _sam


def _sam_mask(img, box=None, fg=(), bg=()):
    sam = _get_sam()
    if sam is None:
        return None
    kw = {"verbose": False}
    if box is not None:
        x, y, w, h = box
        kw["bboxes"] = [[x, y, x + w, y + h]]
    pts = [list(p) for p in fg] + [list(p) for p in bg]
    if pts:
        kw["points"] = [pts]
        kw["labels"] = [[1] * len(fg) + [0] * len(bg)]
    try:
        res = sam(img, **kw)
        ms = res[0].masks
        if ms is None or len(ms.data) == 0:
            return None
        m = ms.data[0].cpu().numpy().astype(np.uint8) * 255
        if m.shape[:2] != img.shape[:2]:
            m = cv2.resize(m, (img.shape[1], img.shape[0]),
                           interpolation=cv2.INTER_NEAREST)
        return m
    except Exception:
        return None


# ------------------------------------------------------- background diff
def diff_mask(img, background, box=None):
    """Part = where the picture differs from the empty station."""
    if background is None or background.shape != img.shape:
        return None
    a = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB)
    b = cv2.cvtColor(cv2.GaussianBlur(background, (5, 5), 0),
                     cv2.COLOR_BGR2LAB)
    d = np.linalg.norm(a.astype(np.float32) - b.astype(np.float32), axis=2)
    if box is not None:
        x, y, w, h = box
        roi = d[max(0, y):y + h, max(0, x):x + w]
    else:
        roi = d
    if roi.size == 0 or roi.max() < 6:
        return None
    d8 = np.clip(d * (255.0 / max(1.0, roi.max())), 0, 255).astype(np.uint8)
    r8 = d8[max(0, box[1]):box[1] + box[3], max(0, box[0]):box[0] + box[2]] \
        if box is not None else d8
    t, _ = cv2.threshold(r8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (d8 > max(t, 20)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = _largest_parts(m, box=box)
    return m if cv2.countNonZero(m) > 16 else None


def find_objects(img, background, min_area=64):
    """Every part on the empty station, without any box: [mask]."""
    if background is None or background.shape != img.shape:
        return []
    m = diff_mask(img, background)
    if m is None:
        return []
    n, lab, st, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8))
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            out.append(((lab == i).astype(np.uint8)) * 255)
    return out


# ------------------------------------------------------------- GrabCut
def grabcut(img, box=None, init=None, fg=(), bg=(), radius=6, iters=5):
    """GrabCut with a box and/or an initial mask and/or hint clicks."""
    h, w = img.shape[:2]
    gm = np.full((h, w), cv2.GC_BGD, np.uint8)
    if init is not None:
        gm[:] = cv2.GC_PR_BGD
        gm[init > 0] = cv2.GC_PR_FGD
        er = cv2.erode((init > 0).astype(np.uint8), np.ones((5, 5), np.uint8),
                       iterations=2)
        gm[er > 0] = cv2.GC_FGD
        far = cv2.dilate((init > 0).astype(np.uint8), np.ones((5, 5),
                                                                np.uint8),
                         iterations=6)
        gm[far == 0] = cv2.GC_BGD
        if box is not None:
            x, y, bw, bh = box
            inbox = np.zeros((h, w), np.uint8)
            inbox[max(0, y):y + bh, max(0, x):x + bw] = 1
            gm[(inbox == 0)] = cv2.GC_BGD
    elif box is not None:
        x, y, bw, bh = box
        gm[max(0, y):y + bh, max(0, x):x + bw] = cv2.GC_PR_FGD
        # centre third is very likely the part
        cx, cy = x + bw // 3, y + bh // 3
        gm[cy:cy + max(1, bh // 3), cx:cx + max(1, bw // 3)] = cv2.GC_FGD
    else:
        return None
    for p in fg:
        cv2.circle(gm, (int(p[0]), int(p[1])), radius, cv2.GC_FGD, -1)
    for p in bg:
        cv2.circle(gm, (int(p[0]), int(p[1])), radius, cv2.GC_BGD, -1)
    if not ((gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD)).any():
        return None
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img, gm, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    m = np.where((gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD), 255,
                 0).astype(np.uint8)
    return _largest_parts(m, box=box)


# ----------------------------------------------------------- one entry
def auto_mask(img, box=None, background=None, fg=(), bg=(), prev=None,
              prefer_sam=True):
    """Best automatic mask of ONE part.  Returns (mask, method name).
    box = (x, y, w, h) around the part; fg/bg = hint clicks; prev = the
    current mask (clicks then correct it instead of starting again)."""
    if prefer_sam and sam_available()[0]:
        m = _sam_mask(img, box, fg, bg)
        if m is not None and cv2.countNonZero(m) > 16:
            return _largest_parts(m, keep_ratio=0.05, box=box), "SAM"
    if prev is not None and cv2.countNonZero(prev) > 16 and (fg or bg):
        m = grabcut(img, box=box, init=prev, fg=fg, bg=bg)
        if m is not None:
            return m, "GrabCut (corrected)"
    d = diff_mask(img, background, box) if background is not None else None
    if d is not None:
        m = grabcut(img, box=box, init=d, fg=fg, bg=bg, iters=3)
        return (m if m is not None else d), "empty-station difference"
    m = grabcut(img, box=box, fg=fg, bg=bg)
    return m, "GrabCut"


# ------------------------------------------------------- soft edge
def soft_alpha(img, mask):
    """Hard mask -> alpha 0..1 (float32) whose edge follows the picture.
    Inside stays 1, far outside 0; only a thin band is filtered."""
    m = (mask > 0).astype(np.float32)
    h, w = m.shape
    size = max(8, int(np.sqrt(cv2.countNonZero(mask))))
    r = int(np.clip(size / 40.0, 1, 6))
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        a = cv2.ximgproc.guidedFilter(gray, m, r, 1e-3)
    except (AttributeError, cv2.error):
        a = cv2.GaussianBlur(m, (2 * r + 1, 2 * r + 1), 0)
    band_in = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=r)
    band_out = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=r)
    a = np.clip(a, 0, 1)
    a[band_in > 0] = 1.0
    a[band_out == 0] = 0.0
    return a.astype(np.float32)


def remove_objects(img, masks, seed=0):
    """The picture with the parts painted out (a background guess when no
    empty-station picture was taken).

    Big holes are where simple inpainting fails (smears, blocks), so:
      1. the smooth shading is filled from the edge of the hole (Telea on a
         blurred copy - only low frequencies, so no smear structure)
      2. the fine texture is copied from a nearby CLEAN patch of the same
         picture (its high-pass), so the filled place has the same grain,
         print and noise as the real surface around it
    Mono pictures stay exactly mono."""
    if not masks:
        return img.copy()
    from .project import is_mono
    mono = is_mono(img)
    work = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if mono else img.copy()
    m = np.zeros(img.shape[:2], np.uint8)
    for mk in masks:
        m |= (mk > 0).astype(np.uint8)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=3) * 255
    H, W = m.shape
    rng = np.random.default_rng(seed)
    f = work.astype(np.float32)
    sig = 1.2 + 0.004 * max(H, W)
    # smooth picture WITHOUT the parts (normalised blur over free pixels
    # only), so dark/bright parts do not bleed a "ghost" into the fill
    free = (cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=2) == 0
            ).astype(np.float32)
    fw = free[..., None] if f.ndim == 3 else free
    num = cv2.GaussianBlur(f * fw, (0, 0), sig)
    den = cv2.GaussianBlur(free, (0, 0), sig)
    den = den[..., None] if f.ndim == 3 else den
    low_src = np.where(den > 1e-3, num / np.maximum(den, 1e-3),
                       cv2.GaussianBlur(f, (0, 0), sig))
    high = f - cv2.GaussianBlur(f, (0, 0), sig)     # fine texture
    # 1. shading: Telea on the smooth part-free picture
    low8 = np.clip(low_src, 0, 255).astype(np.uint8)
    low = cv2.inpaint(low8, m, 9, cv2.INPAINT_TELEA).astype(np.float32)
    low = cv2.GaussianBlur(low, (0, 0), sig)        # no Telea streaks
    out = f.copy()
    busy = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=4)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    for i in range(1, n):
        x, y, w, h = [int(v) for v in st[i, :4]]
        hole = (lab[y:y + h, x:x + w] == i)
        # 2. texture: high-pass of a clean patch close by
        best = None
        for _t in range(60):
            r = rng.uniform(0.6, 2.2) * max(w, h)
            a = rng.uniform(0, 2 * np.pi)
            sx, sy = int(x + r * np.cos(a)), int(y + r * np.sin(a))
            if sx < 0 or sy < 0 or sx + w > W or sy + h > H:
                continue
            if busy[sy:sy + h, sx:sx + w][hole].any():
                continue
            d = abs(float(low_src[sy:sy + h, sx:sx + w].mean())
                    - float(low[y:y + h, x:x + w].mean()))
            if best is None or d < best[0]:
                best = (d, sx, sy)
        reg = out[y:y + h, x:x + w]
        fill = low[y:y + h, x:x + w].copy()
        if best is not None:
            _, sx, sy = best
            fill = fill + high[sy:sy + h, sx:sx + w]
        else:                                       # no clean patch: noise
            from .synth import noise_sigma
            nz = noise_sigma(img, cv2.bitwise_not(m))
            fill = fill + rng.normal(0, max(0.3, nz), fill.shape)
        reg[hole] = fill[hole]
    # soft seam between filled and real pixels
    a = cv2.GaussianBlur((m > 0).astype(np.float32), (0, 0), 1.0)
    if out.ndim == 3:
        a = a[..., None]
    filled = np.clip(out, 0, 255)
    res = filled * a + f * (1 - a)
    res = np.where((m > 0)[..., None] if res.ndim == 3 else (m > 0),
                   filled, res)
    res = np.clip(res, 0, 255).astype(np.uint8)
    if mono:
        res = cv2.cvtColor(res, cv2.COLOR_GRAY2BGR)
    return res
