"""
infer.py  -  run an area's trained Colour Blob model (called from
vision_detect.detect_cb and from the scene builder's Test Detect).

detect(image, cfg, area_dir) -> (matches, output, None), the same shape as
every other method.  One match per blob:
    top_left / bottom_right   box of the blob's size around its CENTRE OF
                              AREA (so pins and nested areas use the centroid)
    score                     how sure the blob pixels are (0-1)
    area, area_px             soft area / pixel count (px of the area picture)
    area_mm2                  when "mm per pixel" is set
    slot                      number of the taught blob (1..) or None
    area_ok                   this blob passes its own rules
The OK / NG of the whole area (missing blob, area limits, extra blobs,
unreliable picture, light, colour cast) is kept per thread and picked up by
judge_into() right after detect() in vision_detect.run_areas.
"""
import os
import threading

from .model import ColourBlobModel, judge, draw, params_of
from .project import CBProject

_cache = {}
_lock = threading.Lock()
_tls = threading.local()


def _sig(area_dir):
    p = CBProject(area_dir)
    out = []
    for f in (p.file, os.path.join(p.model_dir, "model.json"),
              os.path.join(p.model_dir, "model.npz")):
        try:
            out.append(os.path.getmtime(f))
        except OSError:
            out.append(0)
    return tuple(out)


def is_trained(area_dir):
    return bool(area_dir) and CBProject(area_dir).is_trained()


def summary_of(area_dir):
    p = CBProject(area_dir)
    return p.summary() if p.exists() else "Not started"


def get(area_dir):
    """(model with the area's run-time settings, project) - cached until a
    file changes."""
    if not area_dir:
        raise RuntimeError("Colour blob: the area has no folder yet - save "
                           "the area or open Colour Blob first")
    key = os.path.abspath(area_dir)
    sig = _sig(area_dir)
    with _lock:
        hit = _cache.get(key)
        if hit and hit[0] == sig:
            return hit[1], hit[2]
        proj = CBProject(area_dir)
        if not proj.is_trained():
            raise RuntimeError("Colour blob: this area is not trained yet - "
                               "open Colour Blob, mark the shots and train")
        m = ColourBlobModel.load(proj.model_dir)
        m.set_params(proj.setup)
        if len(_cache) > 50:
            _cache.clear()
        _cache[key] = (sig, m, proj)
        return m, proj


def forget(area_dir=None):
    with _lock:
        if area_dir is None:
            _cache.clear()
        else:
            _cache.pop(os.path.abspath(area_dir), None)


def run(image, area_dir, tier=None, show_prob=False):
    """(result, judgement, drawn picture, params) - for the window and
    for detect()."""
    m, proj = get(area_dir)
    p = m.p
    res = m.predict(image, tier or proj.run_tier())
    jd = judge(res, p, m)
    return res, jd, draw(image, res, jd, p, show_prob=show_prob), p


def detect(image, cfg, area_dir):
    """In the own process when it is free (vision_worker.py), else here."""
    if area_dir and is_trained(area_dir):
        import vision_worker
        try:
            matches, out, last = vision_worker.colour_blob(area_dir, image,
                                                           {})
            _tls.last = (os.path.abspath(area_dir), last)
            return matches, out, None
        except vision_worker.Failed:
            pass
    return _detect(image, cfg, area_dir)


def _detect(image, cfg, area_dir):
    res, jd, out, p = run(image, area_dir)
    mm = float(p.get("mm_per_px") or 0.0)
    order = []
    for si, st in enumerate(jd["slots"]):
        if st["blob"] is not None:
            order.append(st["blob"])
    order += [i for i in range(len(res.blobs)) if i not in order]
    matches = []
    for i in order:
        b = res.blobs[i]
        info = jd["blobs"][i]
        cx, cy = b["centroid"]
        _x, _y, w, h = b["bbox"]
        x1, y1 = int(round(cx - w / 2.0)), int(round(cy - h / 2.0))
        x2, y2 = x1 + int(w), y1 + int(h)
        m = {"score": round(float(b["score"]), 3), "scale": 1.0, "angle": 0.0,
             "top_left": (x1, y1), "bottom_right": (x2, y2),
             "poly": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
             "area": round(float(b["area"]), 1), "area_px": int(b["area_px"]),
             "slot": None if info["slot"] is None else info["slot"] + 1,
             "area_ok": bool(info["ok"])}
        if mm > 0:
            m["area_mm2"] = round(float(b["area"]) * mm * mm, 4)
        matches.append(m)
    _tls.last = (os.path.abspath(area_dir) if area_dir else None, {
        "ok": jd["ok"], "text": jd["text"], "short": jd["short"],
        "total": jd["total"], "blobs": len(res.blobs), "ms": round(res.ms, 1),
        "tier": res.tier, "uncertain": round(res.uncertain, 3),
        "glare": round(res.glare, 3), "drift": round(res.drift, 3)})
    return matches, out, None


def last_judgement(area_dir=None):
    last = getattr(_tls, "last", None)
    if not last:
        return None
    if area_dir and last[0] and last[0] != os.path.abspath(area_dir):
        return None
    return last[1]


def judge_into(ok, summ, area_dir=None):
    """The area's OK combined with the colour-blob rules of the last
    detect() in this thread.  summ gets a "cb" entry (NG recovery and the
    run log read it)."""
    jd = last_judgement(area_dir)
    summ = dict(summ or {})
    if jd is None:
        return ok, summ
    summ["cb"] = jd
    return bool(ok) and bool(jd["ok"]), summ


__all__ = ["detect", "run", "get", "forget", "is_trained", "summary_of",
           "judge_into", "last_judgement", "params_of"]
