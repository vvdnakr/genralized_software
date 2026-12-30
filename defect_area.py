"""
defect_area.py  -  Defect detection as an AREA of a scene, like normal / AI /
Part Train / OCR.  (no Qt, no PyTorch; the window is defect_detection/wizard.py)

An area whose config has  "method": "defect_detection"  is checked by the
trained model in its folder; every other area goes on exactly as before.
The result has the shape of any other area result plus
    "dd": {ok, percent, defects, why, ms, kind, level, moved}
percent: 100 = exactly at the limit.  Everything that goes wrong (no model,
area cut by the picture edge, model error) is NG with the reason, never OK.

The one "object" of the area is the part itself (moved as the aligning found
it), so the check between areas also works with it.
"""
import os
import sys
import threading

import cv2
import numpy as np

from defect_detection import KIND_NAME, infer
from defect_detection.project import DDProject

METHOD_DD = "defect_detection"
LABEL = "Defect detection (learns good parts)"


def available():
    return infer.available()


def is_dd(cfg):
    return isinstance(cfg, dict) and cfg.get("method") == METHOD_DD


def entry(r):
    n = len(r["boxes"])
    al = r["align"]
    why = [] if r["ok"] else [
        f"{n} defect place(s), {r['percent']:.0f}% of the limit" if n else
        f"looks different, {r['percent']:.0f}% of the limit"]
    note = ""
    if al is not None and not al.get("ok"):
        note = f"part not aligned ({al.get('why', '?')})"
        if why:
            why.append(note)
    return {"ok": bool(r["ok"]), "percent": round(float(r["percent"]), 1),
            "defects": n, "why": why, "note": note,
            "ms": round(r["ms"], 1), "kind": r["kind"], "level": r["level"],
            "device": r["device"],
            "places": [[b[0], b[1], b[2], b[3], round(b[4])]
                       for b in r["boxes"]],
            "moved": [al["dx"], al["dy"], al["turn"]]
            if al is not None and al.get("ok") else None}


def short_text(e):
    return (f"[Defect {KIND_NAME.get(e['kind'], e['kind']).split(' ')[0]} "
            f"L{e['level']} {e['percent']:.0f}% of limit, "
            f"{e['defects']} place(s), {e['ms']:.0f}ms"
            + (", " + e["note"] if e.get("note") else "") + "]")


def box_label(name, e):
    return f"{name} {'OK' if e.get('ok') else 'NG'} {e['percent']:.0f}%"


def _match(e, w, h):
    dx, dy, turn = e["moved"] or (0.0, 0.0, 0.0)
    dx, dy = int(round(dx)), int(round(dy))
    return [{"top_left": (dx, dy), "bottom_right": (w + dx, h + dy),
             "score": 1.0, "angle": float(turn)}]


class DDMatches(list):
    """matches list carrying the verdict (for Test Detect)"""
    dd = None


def footer(img, e):
    """Verdict under the picture (Test Detect)."""
    lines = [f"{'OK' if e['ok'] else 'NG'}   {e['percent']:.0f}% of limit",
             f"{KIND_NAME[e['kind']]}  level {e['level']}  {e['ms']:.0f} ms "
             + ("NVIDIA" if e["device"] == "cuda" else "CPU")]
    lines += ["NG: " + w for w in e["why"][:3]] or (
        [e["note"]] if e["note"] else [])
    wide = max(img.shape[1], 380)
    if img.shape[1] < wide:
        img = cv2.copyMakeBorder(img, 0, 0, 0, wide - img.shape[1],
                                 cv2.BORDER_CONSTANT, value=(30, 30, 30))
    bar = np.full((26 * len(lines) + 10, wide, 3), 30, np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(bar, t, (8, 22 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    ((80, 200, 80) if e["ok"] else (80, 80, 245))
                    if i == 0 else (220, 220, 220), 1, cv2.LINE_AA)
    return np.vstack([img, bar])


# ============================================================ detect_area
def wrap_detect_area(orig):
    """Test Detect: detect_area(region, templates, cfg, ..., area_dir=)"""
    if getattr(orig, "_dd_wrapped", False):
        return orig

    def detect_area(region, templates, cfg, *a, **kw):
        if not is_dd(cfg):
            return orig(region, templates, cfg, *a, **kw)
        r = infer.check(region, cfg.get("_dd_dir") or kw.get("area_dir"))
        e = entry(r)
        m = DDMatches(_match(e, region.shape[1], region.shape[0]))
        m.dd = e
        return m, footer(infer.draw(region, r), e), None
    detect_area._dd_wrapped = True
    detect_area.__wrapped__ = orig
    return detect_area


# ============================================================ run_areas
def _inside(cfg):
    ins = cfg.get("inside") if isinstance(cfg, dict) else None
    if isinstance(ins, dict) and ins.get("area"):
        return (ins["area"], int(ins.get("object", 1) or 1),
                ins.get("anchor"))
    return None


def _save_ng(area_dir, region):
    """Keep the NG picture for the window ('Recent NG'), off the run."""
    def work(img=region.copy()):
        try:
            DDProject(area_dir).add_recent_ng(img)
        except OSError as e:
            print(f"defect detection: NG picture not kept: {e}",
                  file=sys.stderr)
    threading.Thread(target=work, daemon=True).start()


def run_one(frame, d, found, object_center, area_dir):
    cfg = d["config"]
    x, y, w, h = [int(round(float(v))) for v in d["reg"]]
    fh, fw = frame.shape[:2]
    ins = _inside(cfg)
    res = {"method": METHOD_DD, "master_n": 1, "skipped": None,
           "inside": ins, "shift": (0.0, 0.0), "matches": [], "pins": [],
           "ok": False,
           "position_check": cfg.get("position_check") or "fixed"}

    def clip():
        res["origin"] = (x, y)
        res["roi"] = (max(0, min(x, fw)), max(0, min(y, fh)),
                      max(0, min(x + w, fw)), max(0, min(y + h, fh)))
    if ins is not None:
        c = object_center(found.get(ins[0]), ins[1]) \
            if object_center and found.get(ins[0]) else None
        if c is None:
            res["skipped"] = f"object {ins[1]} of '{ins[0]}' was not found"
            return res
        if ins[2] is not None:
            res["shift"] = (c[0] - ins[2][0], c[1] - ins[2][1])
            x += int(round(res["shift"][0]))
            y += int(round(res["shift"][1]))
    clip()
    if x < 0 or y < 0 or x + w > fw or y + h > fh:
        res["skipped"] = "the area is partly outside the picture"
        return res
    region = frame[y:y + h, x:x + w]
    r = infer.check(region, area_dir)
    e = entry(r)
    if not e["ok"] and infer.info(area_dir)[3]:
        _save_ng(area_dir, region)
    res.update(matches=_match(e, w, h), output=infer.draw(region, r),
               mask=None, ok=e["ok"], dd=e, area_thr=float(
                   cfg.get("pin_limit") or 20),
               summ={"total": 0, "in_range": 0, "mean_dx": 0.0,
                     "mean_dy": 0.0, "max_dist": 0.0, "shift": (0, 0)},
               reason="; ".join(e["why"]))
    return res


def wrap_run_areas(orig, object_center=None):
    if getattr(orig, "_dd_wrapped", False):
        return orig

    def run_areas(frame, children, dist_thr, analyze, *a, only=None, **kw):
        children = list(children or [])
        mine = {n for n, d in children if d and is_dd(d.get("config"))}
        if not mine:
            return orig(frame, children, dist_thr, analyze, *a, only=only,
                        **kw)
        data = dict(children)
        rest = [(n, d) for n, d in children if n not in mine]

        def dd_above(n):
            """a Defect detection area that this one sits in, or None"""
            seen = set()
            while n in data and n not in seen:
                seen.add(n)
                i = _inside(data[n]["config"])
                if not i:
                    return None
                if i[0] in mine:
                    return i[0]
                n = i[0]
            return None
        found = {}
        # areas that sit in a Defect detection area cannot be located
        for n, _d in list(rest):
            o = dd_above(n)
            if o and (only is None or n in only):
                x, y, w, h = [int(v) for v in data[n]["reg"]]
                found[n] = {"skipped": f"an area inside the Defect detection "
                            f"area '{o}' is not possible", "ok": False,
                            "matches": [], "pins": [], "master_n": 1,
                            "method": data[n]["config"].get("method"),
                            "roi": (x, y, x + w, y + h), "origin": (x, y)}
        rest = [(n, d) for n, d in rest if not dd_above(n)]
        want = [n for n, _ in children
                if n in mine and (only is None or n in only)]
        need = None
        if only is not None:
            need = (set(only) - mine) | {
                i[0] for i in (_inside(data[n]["config"]) for n in want) if i}
        if rest and (need is None or need):
            found.update(orig(frame, rest, dist_thr, analyze, *a, only=need,
                              **kw) or {})
        stop, area_dir = kw.get("stop"), kw.get("area_dir")
        for n in want:
            if stop is not None and stop():
                break
            try:
                if area_dir is None:
                    raise RuntimeError("the folder of the area is not known")
                found[n] = run_one(frame, data[n], found, object_center,
                                   area_dir(n))
            except Exception as e:                       # noqa: BLE001
                x, y, w, h = [int(v) for v in data[n]["reg"]]
                found[n] = {"method": METHOD_DD, "master_n": 1, "ok": False,
                            "matches": [], "pins": [],
                            "skipped": str(e) if isinstance(e, RuntimeError)
                            else f"defect detection: {type(e).__name__}: {e}",
                            "roi": (x, y, x + w, y + h), "origin": (x, y)}
        return {n: found[n] for n, _ in children if n in found}
    run_areas._dd_wrapped = True
    run_areas.__wrapped__ = orig
    return run_areas


# ============================================================ scene builder
def is_trained(area_dir):
    return bool(area_dir) and infer.is_trained(area_dir)


def summary(area_dir):
    if not area_dir or not os.path.isdir(os.path.join(area_dir,
                                                      "defect_detection")):
        return ("Not started. Open Defect detection: take 20+ pictures of "
                "good parts, train, check the limit.")
    try:
        return infer.summary_of(area_dir)
    except Exception as e:                               # noqa: BLE001
        return f"Defect detection data cannot be read ({e})"


def warm(d, area_dir):
    """Load the model ahead of the first run."""
    if not is_trained(area_dir):
        return False
    w, h = infer.info(area_dir)[2]["size"]
    reg = d.get("region")
    if reg is None or reg.shape[:2] != (h, w):
        reg = np.zeros((h, w, 3), np.uint8)
    infer.check(reg, area_dir)
    return True
