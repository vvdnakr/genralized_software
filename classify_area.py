"""
classify_area.py  -  CLASSIFICATION as the method of an area (no Qt; the
screen is classify_ui.py, the model part is classify_engine.py).

The object of the area is compared with stored MASTER objects by the feature
map of a deep-learning model.  No training.
    OK masters : the object must be at least `threshold` alike to one of them
    NG masters : (optional) known bad objects.  The part is NG when it is
                 more alike to one of them than to the OK masters (the OK
                 side must win by `margin`)

Area config.json:  "method": "classify",  "cls": {... see DEFAULTS}
Area folder:       cls/setup.json, cls/m_N.png   the masters (area pictures)
                   cls/features.npz              their stored feature maps

vision_detect.py calls detect() like any other method, so an area may sit
inside an object of a classification area and the other way round.
"""
import json
import os
import shutil
import time

import cv2
import numpy as np

import classify_engine as ce

METHOD_CLS = "classify"
LABEL = "Classification (compare with master)"

COMPARE = [("map", "Feature map (place by place)"),
           ("whole", "Whole object (one vector)"),
           ("both", "Both (the lower one counts)")]
METRICS = [("cosine", "Cosine"),
           ("correlation", "Correlation (centred cosine)"),
           ("euclidean", "Euclidean distance")]
FOCUS = [(100, "All places (average)"), (25, "The 25% least alike"),
         (10, "The 10% least alike (small defects)")]
SIZES = [(224, "224 (fast)"), (336, "336"), (448, "448 (small details)")]
TURNS = [("none", "No"), ("180", "0 / 180 deg"), ("90", "Every 90 deg"),
         ("30", "Any (every 30 deg)")]

DEFAULTS = {"model": ce.DEFAULT_MODEL, "size": 224, "compare": "map",
            "metric": "cosine", "focus": 25, "threshold": 0.85,
            "margin": 0.0, "search": 0, "turn": "none",
            "box": None,           # object in the area [x, y, w, h]; None=all
            "reg_size": None}      # area size the box was drawn on


def area_defaults(d=None):
    out = dict(DEFAULTS)
    out.update({k: v for k, v in (d or {}).items() if k in DEFAULTS})
    return out


def is_cls(cfg):
    return isinstance(cfg, dict) and cfg.get("method") == METHOD_CLS


# ============================================================ masters
# master = {"img": area picture, "kind": "ok"|"ng", "name": str,
#           "box": [x, y, w, h] of the object in that picture}
def crop(img, box):
    if not box:
        return img
    x, y, w, h = [int(v) for v in box]
    c = img[max(0, y):y + h, max(0, x):x + w]
    if not c.size:
        raise RuntimeError("the object box is outside the area")
    return c


def store_dir(area_dir):
    return os.path.join(area_dir, "cls")


def save_masters(area_dir, masters):
    """Write the masters (or remove them: empty list)."""
    d, tmp, old = (store_dir(area_dir), store_dir(area_dir) + "_new",
                   store_dir(area_dir) + "_old")
    for p in (tmp, old):
        shutil.rmtree(p, ignore_errors=True)
    if not masters:
        shutil.rmtree(d, ignore_errors=True)
        return
    os.makedirs(tmp)
    rows = []
    for i, m in enumerate(masters):
        fn = f"m_{i}.png"
        if not cv2.imwrite(os.path.join(tmp, fn), m["img"]):
            raise OSError(f"cannot write {fn}")
        rows.append({"file": fn, "kind": m["kind"], "name": m["name"],
                     "box": [int(v) for v in m["box"]] if m["box"]
                     else None})
    f = os.path.join(d, "features.npz")          # still right for the
    if os.path.isfile(f):                        # pictures that stay
        shutil.copy2(f, tmp)
    with open(os.path.join(tmp, "setup.json"), "w", encoding="utf-8") as fh:
        json.dump({"masters": rows}, fh, indent=2)
    if os.path.isdir(d):
        os.replace(d, old)
    os.replace(tmp, d)
    shutil.rmtree(old, ignore_errors=True)


def load_masters(area_dir):
    d = store_dir(area_dir)
    try:
        with open(os.path.join(d, "setup.json"), encoding="utf-8") as f:
            rows = json.load(f)["masters"]
    except (OSError, ValueError, KeyError):
        return []
    out = []
    for r in rows:
        img = cv2.imread(os.path.join(d, r["file"]))
        if img is None:           # never judge with fewer masters silently
            raise RuntimeError(f"master picture {r['file']} is missing or "
                               "damaged - open the area and save it again")
        out.append({"img": img, "kind": r["kind"], "name": r["name"],
                    "box": r["box"]})
    return out


_mcache = {}


def masters_of(area_dir):
    """load_masters(), read again only when the file changes."""
    try:
        mt = os.stat(os.path.join(store_dir(area_dir),
                                  "setup.json")).st_mtime_ns
    except OSError:
        return []
    hit = _mcache.get(area_dir)
    if not hit or hit[0] != mt:
        hit = _mcache[area_dir] = (mt, load_masters(area_dir))
    return hit[1]


def problem(ccfg, masters, reg_size=None):
    """Why this area cannot run yet, or ''."""
    if not any(m["kind"] == "ok" for m in masters or []):
        return "no OK master yet - open Classification and add one"
    rs = (ccfg or {}).get("reg_size")
    if (ccfg or {}).get("box") and rs and reg_size and \
            [int(v) for v in rs] != [int(v) for v in reg_size]:
        return ("the area was drawn again - open Classification and select "
                "the object again")
    return ""


def summary(ccfg, masters):
    c = area_defaults(ccfg)
    n_ok = sum(m["kind"] == "ok" for m in masters or [])
    n_ng = len(masters or []) - n_ok
    t = (f"{ce.model_label(c['model'])} · {n_ok} OK master(s), {n_ng} NG "
         f"object(s)\nOK when at least {100 * c['threshold']:g}% alike")
    if n_ng:
        t += " and more alike to OK than to NG"
        if c["margin"]:
            t += f" by {100 * c['margin']:g}%"
    return t


# ============================================================ find + compare
def _grey(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _ref_grey(m, w, h, sc):
    """The master object, grey, w x h pixels times sc (kept in the master:
    a run does not cut and resize it again)."""
    key = (tuple(m["box"]) if m["box"] else None, id(m["img"]), w, h, sc)
    kept = m.get("_grey") or {}
    if key not in kept:
        t = _grey(crop(m["img"], m["box"]))
        size = (max(1, int(round(w * sc))), max(1, int(round(h * sc))))
        if t.shape != size[::-1]:
            t = cv2.resize(t, size, interpolation=cv2.INTER_AREA)
        kept = {k: v for k, v in kept.items() if k[:4] == key[:4]}
        kept[key] = t
        m["_grey"] = kept
    return kept[key]


def _best_place(img, refs, x, y, search):
    """Best place within `search` px of x, y -> (score, x, y, ref index);
    score 0.3 = nothing alike."""
    best = (0.3, x, y, None)
    ih, iw = img.shape[:2]
    for i, t in enumerate(refs):
        h, w = t.shape
        x0, y0 = max(0, x - search), max(0, y - search)
        win = img[y0:min(ih, y + h + search), x0:min(iw, x + w + search)]
        if win.shape[0] < h or win.shape[1] < w or t.std() < 2:
            continue
        r = cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED)
        _a, v, _b, p = cv2.minMaxLoc(np.nan_to_num(r, posinf=0, neginf=0))
        if v > best[0]:
            best = (v, x0 + p[0], y0 + p[1], i)
    return best


SMALL = 48          # the first search works on an object of this many pixels


def places(region, box, masters, search, angles=(0,)):
    """Where the object is: [(angle, box, region turned by that angle)].
    The search runs on a small copy first and is then made exact.  Only the
    angles that fit best go on to the model (it is by far the slowest part):
    3 of 12, 2 of 4."""
    x, y, w, h = [int(v) for v in box]
    search = max(0, int(search))
    if len(angles) == 1 and not search:
        return [(angles[0], [x, y, w, h],
                 _turned(region, box, angles[0]))]
    masters = masters[:12]
    grey = _grey(region)
    sc = min(1.0, SMALL / float(min(w, h)))
    small = grey if sc == 1.0 else cv2.resize(
        grey, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    refs = [_ref_grey(m, w, h, sc) for m in masters]
    sbox = [v * sc for v in (x, y, w, h)]
    reach = int(np.ceil(search * sc)) + (0 if sc == 1.0 else 1)
    found = []
    for a in angles:
        img = _turned(small, sbox, a)
        found.append((a,) + _best_place(img, refs, int(round(sbox[0])),
                                        int(round(sbox[1])), reach))
    n = {12: 3, 4: 2}.get(len(angles), len(angles))
    if max(f[1] for f in found) > 0.3:       # else: no idea, try them all
        found = sorted(found, key=lambda f: -f[1])[:n]
    out = []
    for a, _v, sx, sy, i in found:
        turned = _turned(region, box, a)
        px, py = x, y
        if search and i is not None:
            # exact place at full size, close to the one just found
            near = int(np.ceil(1.0 / sc)) + 1
            cx = min(max(int(round(sx / sc)), x - search), x + search)
            cy = min(max(int(round(sy / sc)), y - search), y + search)
            cx = min(max(0, cx), region.shape[1] - w)
            cy = min(max(0, cy), region.shape[0] - h)
            px, py = (cx, cy) if sc == 1.0 else _best_place(
                _grey(turned), [_ref_grey(masters[i], w, h, 1.0)],
                cx, cy, near)[1:3]
            px = min(max(px, x - search), x + search)
            py = min(max(py, y - search), y + search)
        out.append((a, [int(px), int(py), w, h], turned))
    return out


def locate(region, box, masters, search):
    """The object may be up to `search` px away from its place: the best
    place by the look of the masters -> box (same size)."""
    return places(region, box, masters, search)[0][1]


def _turned(region, box, deg):
    if not deg:
        return region
    c = (box[0] + box[2] / 2.0, box[1] + box[3] / 2.0)
    return cv2.warpAffine(region, cv2.getRotationMatrix2D(c, deg, 1.0),
                          region.shape[1::-1], flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def _angles(turn):
    step = {"180": 180, "90": 90, "30": 30}.get(str(turn))
    return list(range(0, 360, step)) if step else [0]


def classify(region, ccfg, masters, store=None):
    """-> entry (dict, goes into the results as "cls"), box, cells (how
    alike each place is to the best OK master, or None)"""
    t0 = time.time()
    c = area_defaults(ccfg)
    why = problem(c, masters, region.shape[1::-1])
    if why:
        raise RuntimeError(why)
    rh, rw = region.shape[:2]
    home = c["box"] or [0, 0, rw, rh]
    refs = ce.master_features(
        c["model"], [crop(m["img"], m["box"]) for m in masters], c["size"],
        store)
    t1 = time.time()
    tries = [(a, b, crop(r, b)) for a, b, r in places(
        region, home, masters, c["search"], _angles(c["turn"]))]
    t2 = time.time()
    feats = ce.features(c["model"], [t[2] for t in tries], c["size"])
    t3 = time.time()
    best = None
    for (a, b, _i), f in zip(tries, feats):
        rows = [ce.similarity(f, r, c["compare"], c["metric"], c["focus"])
                for r in refs]
        top = max(s for s, _ in rows)
        if best is None or top > best[0]:
            best = (top, a, b, rows)
    _top, ang, box, rows = best
    sims = [s for s, _ in rows]
    i_ok = max((i for i, m in enumerate(masters) if m["kind"] == "ok"),
               key=lambda i: sims[i])
    ngs = [i for i, m in enumerate(masters) if m["kind"] != "ok"]
    i_ng = max(ngs, key=lambda i: sims[i]) if ngs else None
    s_ok, s_ng = sims[i_ok], sims[i_ng] if ngs else 0.0
    thr, mar = float(c["threshold"]), float(c["margin"])
    why = []
    if s_ok < thr:
        why.append(f"only {100 * s_ok:.1f}% like OK master "
                   f"'{masters[i_ok]['name']}' (needs {100 * thr:g}%)")
    if ngs and (s_ok <= s_ng or s_ok - s_ng < mar):
        why.append(f"{100 * s_ng:.1f}% like NG object "
                   f"'{masters[i_ng]['name']}', {100 * s_ok:.1f}% like OK"
                   + (f" (OK must win by {100 * mar:g}%)" if mar else ""))
    i_top = i_ng if ngs and s_ng >= s_ok else i_ok
    e = {"ok": not why, "why": why,
         "label": masters[i_top]["name"] if sims[i_top] >= thr
         else "unknown",
         "sim": round(s_ok, 4), "ngsim": round(s_ng, 4),
         "ok_name": masters[i_ok]["name"],
         "ng_name": masters[i_ng]["name"] if ngs else "",
         "threshold": thr, "angle": ang,
         "model": ce.model_label(c["model"]),
         "all": [round(s, 4) for s in sims],
         # where the time goes [ms]: masters, find, model, compare
         "ms": [round(1000 * v, 1) for v in (
             t1 - t0, t2 - t1, t3 - t2, time.time() - t3)],
         "tries": len(tries), "device": ce.device_short(),
         "time_ms": round(1000 * (time.time() - t0), 1)}
    return e, box, rows[i_ok][1]


# ============================================================ detect
class ClsMatches(list):
    """The matches list, carrying the classification result."""
    cls = None


def draw(region, box, e, cells=None):
    """The object's frame; places that differ are red when it is NG."""
    out = region.copy() if region.ndim == 3 else \
        cv2.cvtColor(region, cv2.COLOR_GRAY2BGR)
    x, y, w, h = box
    if cells is not None and not e["ok"] and not e["angle"]:
        lim = max(0.05, e["threshold"])
        bad = np.clip((lim - cells) / (0.5 * lim), 0, 1).astype(np.float32)
        bad = cv2.resize(bad, (w, h), interpolation=cv2.INTER_LINEAR)
        roi = out[y:y + h, x:x + w]
        k = 0.6 * bad[:roi.shape[0], :roi.shape[1], None]
        roi[:] = (roi * (1 - k) + np.float32((0, 0, 255)) * k).astype(
            np.uint8)
    cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1),
                  (80, 200, 80) if e["ok"] else (60, 60, 240), 2)
    return out


def detect(image, cfg, masters=None, area_dir=None):
    """vision_detect.detect_area() for this method -> matches (one: the
    object), picture, None.  Any problem = RuntimeError (the area is NG
    with that reason)."""
    try:
        if masters is None:
            masters = masters_of(area_dir) if area_dir else []
        region, cut = image, cfg.get("_cut")
        dx = dy = 0
        if cut:                          # area cut by the picture edge
            dx, dy, w, h = [int(v) for v in cut]
            ih, iw = image.shape[:2]
            region = cv2.copyMakeBorder(image, dy, h - ih - dy, dx,
                                        w - iw - dx, cv2.BORDER_REPLICATE)
        e, box, cells = classify(
            region, cfg.get("cls"), masters,
            os.path.join(store_dir(area_dir), "features.npz")
            if area_dir else None)
        out = draw(region, box, e, cells)
        if cut:
            out = out[dy:dy + ih, dx:dx + iw].copy()
        x, y, w, h = [int(v) for v in box]
        m = ClsMatches([{"top_left": (x - dx, y - dy),
                         "bottom_right": (x - dx + w, y - dy + h),
                         "score": e["sim"], "scale": 1.0,
                         "angle": float(e["angle"])}])
        m.cls = e
        return m, out, None
    except RuntimeError:
        raise
    except Exception as ex:                          # noqa: BLE001
        raise RuntimeError(f"classification error: {type(ex).__name__}: "
                           f"{ex}") from ex


def cut_of(x, y, w, h, x0, y0, x1, y1):
    """cfg['_cut'] of a region clipped to x0..x1, y0..y1, or None."""
    if (x0, y0, x1 - x0, y1 - y0) == (x, y, w, h):
        return None
    return (x0 - x, y0 - y, w, h)


def judge(matches):
    """-> ok, pins, summ for run_areas (no pins: the look decides)."""
    return bool(matches.cls["ok"]), [], {
        "total": 0, "in_range": 0, "mean_dx": 0.0, "mean_dy": 0.0,
        "max_dist": 0.0, "shift": (0, 0)}


def warm(cfg, area_dir):
    """Load the model + the stored feature maps, run once."""
    ms = masters_of(area_dir)
    if problem(cfg.get("cls"), ms):
        return False
    c = area_defaults(cfg.get("cls"))
    m = ms[0]
    ce.master_features(c["model"], [crop(k["img"], k["box"]) for k in ms],
                       c["size"], os.path.join(store_dir(area_dir),
                                               "features.npz"))
    ce.features(c["model"], [crop(m["img"], m["box"])], c["size"])
    return True


# ============================================================ texts
def short_text(e):
    t = f"[CLASS '{e['label']}' OK {100 * e['sim']:.1f}%"
    if e.get("ng_name"):
        t += f" NG {100 * e['ngsim']:.1f}%"
    return t + " " + time_text(e) + "]"


def time_text(e):
    t = f"{e['time_ms']:.0f}ms"
    if e.get("ms"):
        a, b, c, d = e["ms"]
        t += (f" {e['device']}: find {b:.0f} + model {c:.0f}"
              + (f" ({e['tries']} pictures)" if e["tries"] > 1 else "")
              + f" + compare {d:.0f}"
              + (f" + masters {a:.0f}" if a > 5 else ""))
    return t


def box_label(name, e):
    return (f"{name} {'OK' if e.get('ok') else 'NG'} '{e['label']}' "
            f"{100 * e['sim']:.0f}%")


def footer(img, e):
    """Test Detect view: the verdict under the picture."""
    lines = [f"{'OK' if e['ok'] else 'NG'}   {e['label']}   "
             f"like OK {100 * e['sim']:.1f}%"
             + (f", like NG {100 * e['ngsim']:.1f}%" if e["ng_name"]
                else "")] + e["why"]
    bar = np.full((26 * len(lines) + 10, max(img.shape[1], 620), 3), 30,
                  np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(bar, t.encode("ascii", "replace").decode(),
                    (8, 22 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    ((80, 200, 80) if e["ok"] else (90, 90, 250)) if i == 0
                    else (220, 220, 220), 1, cv2.LINE_AA)
    pad = bar.shape[1] - img.shape[1]
    if pad:
        img = cv2.copyMakeBorder(img, 0, 0, 0, pad, cv2.BORDER_CONSTANT,
                                 value=(30, 30, 30))
    return np.vstack([img, bar])


# ============================================================ threshold help
def suggest_threshold(ccfg, masters, store=None):
    """Each OK master against the OTHER OK masters, each NG object against
    the OK masters -> {"threshold" or None, "ok_low", "ng_high", "text"}"""
    c = area_defaults(ccfg)
    fs = ce.master_features(
        c["model"], [crop(m["img"], m["box"]) for m in masters], c["size"],
        store)
    ok = [f for f, m in zip(fs, masters) if m["kind"] == "ok"]
    ng = [f for f, m in zip(fs, masters) if m["kind"] != "ok"]

    def sim(a, b):
        return ce.similarity(a, b, c["compare"], c["metric"], c["focus"])[0]
    lo = min((max(sim(f, g) for j, g in enumerate(ok) if j != i)
              for i, f in enumerate(ok)), default=None) \
        if len(ok) > 1 else None
    hi = max((max(sim(f, g) for g in ok) for f in ng), default=None) \
        if ok else None
    r = {"threshold": None, "ok_low": lo, "ng_high": hi}
    if lo is None:
        r["text"] = "Add at least 2 OK masters (different good parts) first."
    elif hi is None:
        r["threshold"] = lo - 0.25 * (1.0 - lo)
        r["text"] = (f"Good parts are at least {100 * lo:.1f}% alike. No NG "
                     "object to compare: this value is a guess - add one.")
    elif hi >= lo:
        r["text"] = (f"Not separated: an NG object is {100 * hi:.1f}% like "
                     f"OK, a good part only {100 * lo:.1f}%. Try a tighter "
                     "object box, '10% least alike', a bigger picture or "
                     "another model.")
    else:
        r["threshold"] = (lo + hi) / 2.0
        r["text"] = (f"Good parts >= {100 * lo:.1f}%, NG objects <= "
                     f"{100 * hi:.1f}%: the middle is used.")
    if r["threshold"] is not None:
        r["threshold"] = round(max(0.0, r["threshold"]), 3)
    return r


def _main(argv):
    """python classify_area.py models/heads/M/parents/S/children/AREA
    -> where the time of this area goes, on this PC"""
    if not argv:
        print(_main.__doc__)
        return 1
    if ce._main([]):
        return 1
    os.environ["CLS_PROCESS"] = "1"      # like in the program
    for d in argv:
        with open(os.path.join(d, "config.json"), encoding="utf-8") as f:
            ccfg = area_defaults(json.load(f).get("cls"))
        ms = load_masters(d)
        print(f"\n{d}\n  {ccfg['model']}, picture {ccfg['size']}, "
              f"{len(ms)} masters, move {ccfg['search']} px, turned "
              f"{ccfg['turn']}")
        img = next(m["img"] for m in ms if m["kind"] == "ok")
        store = os.path.join(store_dir(d), "features.npz")
        t = time.time()
        classify(img, ccfg, ms, store)
        print(f"  first run (loads the model): {time.time() - t:.2f} s")
        for _ in range(5):
            print("  next run:", time_text(classify(img, ccfg, ms, store)[0]))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(_main(sys.argv[1:]))
