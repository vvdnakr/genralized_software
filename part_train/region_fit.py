"""
region_fit.py  -  the area (region) was drawn again: bigger, smaller, moved.
The shots, their marks and the empty-station pictures are fitted to the new
area, so nothing has to be taken or marked again.   (no Qt in this file)

A shot is a cut-out of the camera picture.  A new area is another cut-out of
the same camera picture, so a point of an old shot is found again with

    new = scale * (old - offset)

    offset   top-left corner of the NEW area, in pixels of the old shot
    scale    1.0 when only the area was drawn again (parts keep their size
             in pixels); other values only when the camera zoom / resolution
             changed

Nothing is lost: the picture as it was taken and its marks are kept in
part_train/originals/.  Every later fit starts from there, so an area that is
made smaller and then bigger again gets its pixels and marks back.

What lies outside the old shot was never seen by the camera.  It is filled
with a soft continuation of the edge ("smooth") or with the camera picture of
now ("live" - only when no part lies in that border).
"""
import glob
import json
import math
import os
import shutil

import cv2
import numpy as np

SMOOTH, LIVE = "smooth", "live"


# ----------------------------------------------------------- what changed
def saved_area_rect(project):
    """The area as saved in the scene (config.json next to part_train)."""
    try:
        with open(os.path.join(os.path.dirname(project.root),
                               "config.json")) as f:
            r = json.load(f).get("reg")
        r = [int(v) for v in r]
        return r if len(r) == 4 and r[2] > 0 and r[3] > 0 else None
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def shots_rect(project):
    """[x, y, w, h] in the camera picture where the shots were taken, or
    None when it is not known (shots of an older program version)."""
    size = project.data.get("region_size")
    for r in (project.data.get("region_rect"), saved_area_rect(project)):
        if r and size and [int(r[2]), int(r[3])] == [int(v) for v in size]:
            return [int(v) for v in r]
    return None


def change(project, size, rect=None):
    """None = the shots fit this area.  "size" = the area has another size,
    "place" = same size, other place.  size = (w, h) of the area now, rect =
    its place in the camera picture (None: not known, e.g. nested areas)."""
    old = project.data.get("region_size")
    if not old or not (project.shots or project.backgrounds):
        return None
    if [int(v) for v in old] != [int(v) for v in size]:
        return "size"
    was = shots_rect(project)
    if rect and was and [int(v) for v in rect[:2]] != was[:2]:
        return "place"
    return None


# ------------------------------------------------- where is the new area?
def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def find_offset(shots, live):
    """Look for the old shots in the picture of the new area.
    -> (dx, dy, score 0..1).  Used when the old place is not known.  All
    shots vote together: parts that moved between shots do not disturb, and
    places where both pictures overlap more count more (rows of
    equal parts fit at several places)."""
    lh, lw = live.shape[:2]
    shots = [x for x in shots if x.shape == shots[0].shape]
    if not shots:
        return 0, 0, 0.0
    oh, ow = shots[0].shape[:2]
    k = min(1.0, 420.0 / max(lw, ow, lh, oh))

    def small(a):
        a = _gray(a)
        return cv2.resize(a, None, fx=k, fy=k,
                          interpolation=cv2.INTER_AREA) if k < 1 else a
    L = small(live).astype(np.float32)
    S = [small(x).astype(np.float32) for x in shots]
    H, W = L.shape
    h, w = S[0].shape
    # normalised comparison over the overlap only, for every offset (FFT)
    fh = cv2.getOptimalDFTSize(H + h)
    fw = cv2.getOptimalDFTSize(W + w)

    def F(a):
        return np.fft.rfft2(a, (fh, fw))

    def corr(fa, fb):                    # sum a(x + d) * b(x) for all d
        return np.fft.irfft2(fa * np.conj(fb), (fh, fw))
    one_o, one_l = F(np.ones((h, w))), F(np.ones((H, W)))
    n = np.maximum(corr(one_o, one_l), 0.0)
    L = L - L.mean()
    fl, fl2 = F(L), F(L * L)
    total = None
    big = np.maximum(n, 1.0)
    for o in S:
        o = o - o.mean()
        fo, fo2 = F(o), F(o * o)
        so, sl = corr(fo, one_l), corr(one_o, fl)
        cov = corr(fo, fl) - so * sl / big
        vo = corr(fo2, one_l) - so * so / big
        vl = corr(one_o, fl2) - sl * sl / big
        r = np.where((vo > 4 * big) & (vl > 4 * big),
                     cov / np.sqrt(np.maximum(vo * vl, 1e-6)), 0.0)
        total = r if total is None else total + r
    r = total / len(S)
    share = n / float(min(w, W) * min(h, H))
    r = np.where(share >= 0.35, r, 0.0)
    rank = r * (0.6 + 0.4 * np.minimum(1.0, share))
    py, px = np.unravel_index(int(np.argmax(rank)), rank.shape)
    score = float(r[py, px])
    dy, dx = (py if py < h else py - fh), (px if px < w else px - fw)
    if k >= 1:
        return int(dx), int(dy), score
    # exact place in full size, around the rough one
    best = (int(round(dx / k)), int(round(dy / k)), -1.0)
    m = int(math.ceil(1.5 / k)) + 1
    cx, cy = best[:2]
    g = _gray(live)                      # what stays the same in all shots
    a = np.median(np.stack([_gray(x) for x in shots]), axis=0).astype(
        np.uint8)
    x0, y0 = max(0, cx), max(0, cy)             # overlap in the old shot
    x1, y1 = min(ow, cx + lw), min(oh, cy + lh)
    t = a[y0 + m:y1 - m, x0 + m:x1 - m]
    f = g[y0 - cy:y1 - cy, x0 - cx:x1 - cx]
    if t.shape[0] < 8 or t.shape[1] < 8:
        return cx, cy, score
    rr = cv2.matchTemplate(f, t, cv2.TM_CCOEFF_NORMED)
    _a, _s, _b, (qx, qy) = cv2.minMaxLoc(rr)
    return cx - (qx - m), cy - (qy - m), score


# ------------------------------------------------------------- suggestion
def suggest(project, size, rect=None, live=None):
    """Offset for the fit: {"dx", "dy", "how": "known" | "found" | "centre",
    "score"}."""
    was = shots_rect(project)
    if was and rect:
        return {"dx": int(rect[0]) - was[0], "dy": int(rect[1]) - was[1],
                "how": "known", "score": 1.0}
    old = project.data["region_size"]
    if live is not None:
        pics = [project.shot_image(s["id"]) for s in project.shots[:4]]
        dx, dy, sc = find_offset([p for p in pics if p is not None], live)
        if sc >= 0.6:
            return {"dx": dx, "dy": dy, "how": "found", "score": sc}
    return {"dx": (old[0] - size[0]) // 2, "dy": (old[1] - size[1]) // 2,
            "how": "centre", "score": 0.0}


def seen_share(old, size, dx, dy, scale=1.0):
    """Part of the new area that the old shots show (0..1)."""
    w, h = size
    ix = min(w, scale * (old[0] - dx)) - max(0.0, -scale * dx)
    iy = min(h, scale * (old[1] - dy)) - max(0.0, -scale * dy)
    return max(0.0, ix) * max(0.0, iy) / float(w * h)


# -------------------------------------------------------------- the maths
def _mat(m):
    """[scale, dx, dy] -> matrix for warpAffine (pixel centres)."""
    s, dx, dy = m
    return np.float64([[s, 0, s * (0.5 - dx) - 0.5],
                       [0, s, s * (0.5 - dy) - 0.5]])


def _chain(a, b):
    """First a, then b."""
    return [a[0] * b[0], a[1] + b[1] / a[0], a[2] + b[2] / a[0]]


def _plain(m):
    return abs(m[0] - 1.0) < 1e-9


def warp_image(img, m, size, fill=SMOOTH, live=None):
    """Picture as seen by the new area.  Returns (picture, seen mask)."""
    w, h = size
    M = _mat(m)
    smooth = cv2.INTER_AREA if m[0] < 1 else cv2.INTER_LINEAR
    if m[0] < 1:        # warpAffine has no area averaging: blur first
        img = cv2.GaussianBlur(img, (0, 0), 0.5 / m[0] - 0.3) \
            if m[0] < 0.8 else img
        smooth = cv2.INTER_LINEAR
    if _plain(m):
        smooth = cv2.INTER_NEAREST
    out = cv2.warpAffine(img, M, (w, h), flags=smooth,
                         borderMode=cv2.BORDER_REPLICATE)
    seen = cv2.warpAffine(np.full(img.shape[:2], 255, np.uint8), M, (w, h),
                          flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if cv2.countNonZero(seen) == w * h:
        return out, seen
    hole = seen == 0
    if fill == LIVE and live is not None and live.shape[:2] == (h, w):
        out[hole] = (live if live.ndim == 3 else
                     cv2.cvtColor(live, cv2.COLOR_GRAY2BGR))[hole]
        return out, seen
    # smooth: the edge goes on, but blurred, so no part shape is repeated
    k = max(3.0, 0.03 * max(w, h))
    soft = cv2.GaussianBlur(out, (0, 0), k, borderType=cv2.BORDER_REPLICATE)
    rng = np.random.default_rng(1)
    grain = float(np.median(np.abs(
        img.astype(np.int16) - cv2.GaussianBlur(img, (3, 3), 0)))) * 1.5
    if grain > 0:
        n = rng.normal(0, grain, (h, w, 1)).astype(np.float32)
        soft = np.clip(soft.astype(np.float32) + n, 0, 255).astype(np.uint8)
    out[hole] = soft[hole]
    return out, seen


def warp_mask(mask, m, size):
    out = cv2.warpAffine(mask, _mat(m), tuple(size),
                         flags=cv2.INTER_NEAREST if _plain(m)
                         else cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return (out > 127).astype(np.uint8) * 255


def _unwarp_mask(mask, m, size):
    """Mask of the current area -> pixels of the original picture."""
    out = cv2.warpAffine(mask, _mat(m), tuple(size),
                         flags=(cv2.INTER_NEAREST if _plain(m) else
                                cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return (out > 127).astype(np.uint8) * 255


# ------------------------------------------------- originals of one shot
def _merge_edits(project, shot, cur, cur_size):
    """Marks changed after the last fit go into the original marks: the
    current marks count inside the area, the original ones outside it."""
    og = shot["orig"]
    H, W = cv2.imread(project.path(og["file"])).shape[:2]
    window = _unwarp_mask(np.full((cur_size[1], cur_size[0]), 255, np.uint8),
                          og["map"], (W, H))
    outside = cv2.bitwise_not(window)
    old = [(o, cv2.imread(project.path(o["mask"]), cv2.IMREAD_GRAYSCALE))
           for o in og["objects"]]
    out, used = [], set()
    for cls, m in cur:
        mo = _unwarp_mask(m, og["map"], (W, H))
        best, bi = 0.3, None                 # the original of this mark?
        for k, (o, om) in enumerate(old):
            if om is None or k in used or o.get("hidden"):
                continue
            a = cv2.bitwise_and(om, window)
            i = cv2.countNonZero(cv2.bitwise_and(a, mo))
            u = cv2.countNonZero(cv2.bitwise_or(a, mo))
            if u and i / u > best:
                best, bi = i / u, k
        if bi is not None:
            used.add(bi)
            mo = cv2.bitwise_or(mo, cv2.bitwise_and(old[bi][1], outside))
        out.append((cls, mo))
    out += [(o["cls"], om) for o, om in old
            if o.get("hidden") and om is not None]
    return out


def _original(project, item, cur, cur_size):
    """(picture, [(cls, mask)], map) in original pixels; makes the original
    of a picture that was never fitted before."""
    og = item.get("orig")
    if og and os.path.isfile(project.path(og["file"])):
        img = cv2.imread(project.path(og["file"]))
        if og.get("edited"):
            objs = _merge_edits(project, item, cur, cur_size)
        else:
            objs = []
            for o in og["objects"]:
                m = cv2.imread(project.path(o["mask"]), cv2.IMREAD_GRAYSCALE)
                if m is not None:
                    objs.append((o["cls"], m))
        return img, objs, list(og["map"])
    return cv2.imread(project.path(item["file"])), cur, [1.0, 0.0, 0.0]


# ------------------------------------------------------------ the fit
def fit(project, size, dx, dy, scale=1.0, rect=None, fill=SMOOTH, live=None,
        progress=None):
    """Fit everything to the new area.  Returns a report:
    {"shots", "backgrounds", "lost": [shot ids without any part now],
     "cut": parts cut by the edge, "hidden": parts outside, "seen": 0..1}

    Everything is first written to a new folder and only then put in place,
    so an error (disk full ...) leaves the project as it was."""
    p = project
    size = (int(size[0]), int(size[1]))
    old = [int(v) for v in p.data["region_size"]]
    step = [float(scale), float(dx), float(dy)]
    keep = min(0.9, max(0.05, float(p.data["gen"].get("min_visible", 0.3))))
    rep = {"shots": 0, "backgrounds": 0, "lost": [], "cut": 0, "hidden": 0,
           "seen": seen_share(old, size, dx, dy, scale)}
    if rep["seen"] <= 0.02:
        raise ValueError("the new area does not touch the old one - these "
                         "shots cannot be used for it")
    tmp = p.path("fit_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    for d in ("shots", "masks", "backgrounds", "originals", "other_objects"):
        os.makedirs(os.path.join(tmp, d))

    def write(rel, img):
        if not cv2.imwrite(os.path.join(tmp, *rel.split("/")), img):
            raise OSError(f"cannot write {rel}")

    data = json.loads(json.dumps(p.data))          # changed copy
    gone = []                                      # files not used any more
    total = len(data["shots"]) + len(data["backgrounds"])
    done = 0
    for kind in ("shots", "backgrounds"):
        for item in data[kind]:
            shot = kind == "shots"
            img0 = cv2.imread(p.path(item["file"]))
            done += 1
            if img0 is None:
                continue
            cur_size = (img0.shape[1], img0.shape[0])
            if not shot and list(cur_size) != old and not item.get("orig"):
                continue       # imported picture: cut / resized when used
            cur = p.objects_of(item["id"]) if shot else []
            img, objs, m0 = _original(p, item, cur, cur_size)
            m = _chain(m0, step)
            pic, _seen = warp_image(img, m, size, fill, live)
            name = item["id"]
            og = {"file": f"originals/{name}.png", "map": m, "objects": []}
            write(og["file"], img)
            write(item["file"], pic)
            gone += [o["mask"] for o in item.get("objects") or []]
            gone += [o["mask"] for o in
                     (item.get("orig") or {}).get("objects", [])]
            new = []
            for k, (cls, mk) in enumerate(objs):
                fo = f"originals/{name}_o{k}.png"
                write(fo, mk)
                mw = warp_mask(mk, m, size)
                n = cv2.countNonZero(mw)
                full = max(1.0, cv2.countNonZero(mk) * m[0] ** 2)
                ent = {"cls": int(cls), "mask": fo}
                og["objects"].append(ent)
                if n < 16 or n / full < keep:
                    ent["hidden"] = True
                    rep["hidden"] += 1
                    continue
                fn = f"masks/{name}_o{len(new)}.png"
                write(fn, mw)
                o = {"cls": int(cls), "mask": fn,
                     "bbox": [int(v) for v in cv2.boundingRect(mw)]}
                if n / full < 0.95:
                    o["cut"] = True
                    rep["cut"] += 1
                new.append(o)
            if shot:
                if item["objects"] and not new:
                    rep["lost"].append(name)
                item["objects"] = new
            item["orig"] = og
            rep[kind] += 1
            if progress:
                progress(done, total)
    if not _plain(step):                 # other objects: same new size
        for d in data.get("distractors") or []:
            im = cv2.imread(p.path(d["file"]), cv2.IMREAD_UNCHANGED)
            if im is not None:
                h, w = im.shape[:2]
                write(d["file"], cv2.resize(
                    im, (max(4, int(round(w * scale))),
                         max(4, int(round(h * scale)))),
                    interpolation=cv2.INTER_AREA if scale < 1
                    else cv2.INTER_LINEAR))
        data["part_scale"] = float(data.get("part_scale", 1.0)) * scale
    data["region_size"] = list(size)
    data["region_rect"] = [int(v) for v in rect] if rect else None
    # -- everything is written: put it in place
    if p.exists():
        shutil.copy2(p.path("project.json"),
                     p.path("project.json.before_fit"))
    new_files = set()
    for r, _d, fs in os.walk(tmp):
        for f in fs:
            rel = os.path.relpath(os.path.join(r, f), tmp)
            new_files.add(rel.replace(os.sep, "/"))
            os.makedirs(os.path.dirname(p.path(rel)), exist_ok=True)
            os.replace(os.path.join(r, f), p.path(rel))
    p.data.clear()
    p.data.update(data)
    p.save()
    for f in gone:
        if f not in new_files:
            p._rm(p.path(f))
    shutil.rmtree(tmp, ignore_errors=True)
    if not _plain(step):       # the trained model must know the new zoom
        mj = p.path("model", "model.json")
        try:
            with open(mj) as f:
                info = json.load(f)
            info["zoom"] = float(info.get("zoom", 1.0)) * float(scale)
            with open(mj + ".tmp", "w") as f:
                json.dump(info, f, indent=2)
            os.replace(mj + ".tmp", mj)
        except (OSError, ValueError):
            pass
    # earlier trainings: remember the area they were made with
    for rj in glob.glob(os.path.join(glob.escape(p.path("runs")), "*",
                                     "run.json")):
        try:
            with open(rj) as f:
                info = json.load(f)
            if info.get("region_size"):
                continue
            info.update(region_size=old, classes=list(p.classes),
                        part_scale=float(data.get("part_scale", 1.0))
                        / float(scale))
            with open(rj + ".tmp", "w") as f:
                json.dump(info, f, indent=1)
            os.replace(rj + ".tmp", rj)
        except (OSError, ValueError):
            pass
    # made from the old area: made again in step 5 / 6
    p.clear_generated()
    for d in ("dataset", "cache"):
        shutil.rmtree(p.path(d), ignore_errors=True)
    return rep


def report_text(rep, layout="fixed"):
    """Plain words for the operator."""
    t = [f"{rep['shots']} shot(s) and {rep['backgrounds']} empty-station "
         "picture(s) now have the new area size. Marks were kept."]
    if rep["hidden"]:
        t.append(f"{rep['hidden']} marked part(s) lie outside the new area "
                 "and are not used now (they come back if the area grows "
                 "again).")
    if rep["cut"]:
        t.append(f"{rep['cut']} part(s) are cut by the edge of the area.")
    if rep["lost"]:
        t.append(f"{len(rep['lost'])} shot(s) show no part any more - "
                 "delete them in step 2: " + ", ".join(rep["lost"][:8]))
    if rep["seen"] < 0.98:
        t.append(f"The old shots show {100 * rep['seen']:.0f} % of the new "
                 "area; the rest was filled in. Take a few new shots, and "
                 "new TEST shots, so the model also sees the real border.")
    t.append("Next: generate the pictures again (step 5), then train "
             "(step 7) - there you can start from your trained model.")
    return "\n\n".join(t)
