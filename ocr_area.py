"""
ocr_area.py  -  OCR as an AREA of a scene, like normal / AI / Part Train.
(no Qt - the screens are in ocr_ui.py)

The main program keeps calling run_areas() and detect_area(); both are
wrapped here (see apply_ocr_patch.py):

    run_areas   = ocr_area.wrap_run_areas(run_areas, object_center)
    detect_area = ocr_area.wrap_detect_area(detect_area)

An area whose config has  "method": "ocr"  is then read by the OCR engine;
every other area goes to vision_detect exactly as before.  The result of an
OCR area has the same shape as any other area result (matches, output, ok,
roi, origin, summ ...) plus "ocr": {text, lines, conf, ok, why, ...}, so the
run log, result picture, counters, MES, part rules and NG recovery all work.

Area config (area .json, key "ocr"):
    {"read":   {level, text_type, rotation, polarity, charset, allowed,
                mask, multi_line, min_char_h, upscale},   # ocr_engine
     "rules":  {checks, min_conf, must_read, ignore_case, ignore_spaces},
     "output": {send, prefix, send_on_ng, noread, line_sep, order,
                add_result}}                              # ocr_rules
An OCR area may sit inside an object of another area (it then moves with
that object), like any nested area.
"""
import threading

import cv2
import numpy as np

import ocr_engine as oe
import ocr_rules as orl

METHOD_OCR = "ocr"
LABEL = "Text reading (OCR)"


# ============================================================ config
def area_defaults(d=None):
    d = dict(d or {})
    return {"read": oe.cfg_defaults(d.get("read")),
            "rules": orl.rules_defaults(d.get("rules")),
            "output": orl.output_defaults(d.get("output"))}


def is_ocr(cfg):
    return isinstance(cfg, dict) and cfg.get("method") == METHOD_OCR


def summary(ocfg):
    """One or two lines for the scene builder."""
    a = area_defaults(ocfg)
    rd, ru, out = a["read"], a["rules"], a["output"]
    lv = dict((k, t) for k, t, _ in oe.LEVELS)[rd["level"]]
    bits = [lv, dict(oe.TEXT_TYPES)[rd["text_type"]].lower()]
    if rd["mask"]:
        bits.append(f"format {rd['mask']}")
    txt = " · ".join(bits)
    checks = ", ".join(orl.describe(c) for c in ru["checks"]) or \
        "any text " + ("(must read something)" if ru["must_read"] else "")
    txt += f"\nOK when: {checks}; sure >= {100 * ru['min_conf']:.0f}%"
    if out["send"]:
        txt += f"\nTo client: '{out['prefix']}' + text"
    return txt


# ============================================================ cycle context
_ctx_lock = threading.Lock()
_ctx = {}


def set_context(barcode=None, part=None, serial=None):
    """Values for {barcode} {part} {serial} in the checks (call before a
    run; the screen thread sets it, the worker reads it)."""
    with _ctx_lock:
        _ctx.clear()
        _ctx.update({"barcode": barcode, "part": part, "serial": serial})


def get_context():
    with _ctx_lock:
        return dict(_ctx)


def context_from(cycle=None, serial=None):
    """set_context() from a cycle_rules.CycleData (or None)."""
    bc = part = None
    if cycle is not None:
        try:
            snap = cycle.snapshot()
            bc, part = snap.get("barcode"), snap.get("part")
        except Exception:               # noqa: BLE001
            pass
    set_context(bc, part, serial)


# ============================================================ reading
def read_region(region, ocfg, ctx=None):
    """-> (OcrResult, judged dict)"""
    a = area_defaults(ocfg)
    res = oe.get_engine().read(region, a["read"])
    jd = orl.judge(res, a["rules"], get_context() if ctx is None else ctx)
    return res, jd


def entry(res, jd, ocfg):
    """What goes into the run results / log for one OCR area."""
    a = area_defaults(ocfg)
    msg = orl.client_message(jd, a["output"])
    return {"text": jd["text"], "lines": jd["lines"],
            "conf": round(float(jd["conf"]), 4), "ok": bool(jd["ok"]),
            "why": list(jd["why"]), "date": jd.get("date"),
            "level": res.level, "device": res.device,
            "time_ms": round(float(res.time_ms), 1), "fixed": res.fixed,
            "send": msg, "order": a["output"]["order"]}


def short_text(e):
    """'OCR 'ABC123' 97% 12ms' for the run log."""
    t = " | ".join(e.get("lines") or []) or "nothing read"
    return (f"[OCR L{e.get('level', '?')} '{t}' {100 * e.get('conf', 0):.0f}%"
            f" {e.get('time_ms', 0):.0f}ms]")


def box_label(name, e):
    t = " | ".join(e.get("lines") or []) or "no text"
    if len(t) > 40:
        t = t[:38] + ".."
    return f"{name} {'OK' if e.get('ok') else 'NG'} '{t}'"


def _matches(res):
    """One object = the box around all text (region pixels)."""
    bb = res.bbox()
    if bb is None:
        return []
    x0, y0, x1, y1 = [int(round(v)) for v in bb]
    return [{"top_left": (x0, y0), "bottom_right": (x1, y1),
             "score": round(float(res.conf), 4), "angle": 0.0}]


def _draw_region(region, res, jd):
    return oe.draw(region, res, ok=jd["ok"])


def _footer(img, e):
    """Text + verdict under the picture (Test Detect view)."""
    w = img.shape[1]
    lines = [f"{'OK' if e['ok'] else 'NG'}   "
             + (" | ".join(e["lines"]) or "nothing read"),
             f"Level {e['level']}  {e['time_ms']:.0f} ms  {e['device']}  "
             f"sure {100 * e['conf']:.0f}%"
             + (f"  ({e['fixed']} fixed by format)" if e["fixed"] else "")]
    lines += [f"NG: {w_}" for w_ in e["why"][:3]]
    h = 26 * len(lines) + 10
    bar = np.full((h, w, 3), 30, np.uint8)
    col = (80, 200, 80) if e["ok"] else (60, 60, 240)
    for i, t in enumerate(lines):
        cv2.putText(bar, t[:120], (8, 22 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, col if i == 0 else (220, 220, 220), 1, cv2.LINE_AA)
    return np.vstack([img, bar])


class OcrMatches(list):
    """The matches list, carrying the OCR reading (for Test Detect)."""
    ocr = None


# ============================================================ detect_area
def wrap_detect_area(orig):
    """detect_area(region, templates, cfg, ...) -> (matches, output, mask).
    An OCR config is read here, everything else goes to `orig`."""
    if getattr(orig, "_ocr_wrapped", False):
        return orig

    def detect_area(region, templates, cfg, *a, **kw):
        if not is_ocr(cfg):
            return orig(region, templates, cfg, *a, **kw)
        ocfg = cfg.get("ocr") or {}
        res, jd = read_region(region, ocfg)
        e = entry(res, jd, ocfg)
        m = OcrMatches(_matches(res))
        m.ocr = e
        return m, _footer(_draw_region(region, res, jd), e), None
    detect_area._ocr_wrapped = True
    detect_area.__wrapped__ = orig
    return detect_area


# ============================================================ run_areas
def _inside(cfg):
    ins = cfg.get("inside") if isinstance(cfg, dict) else None
    if isinstance(ins, dict) and ins.get("area") and ins.get("anchor"):
        return ins["area"], int(ins.get("object", 1) or 1), ins["anchor"]
    return None


def run_one(frame, name, d, found=None, object_center=None, ctx=None):
    """One OCR area on the (scene-size) picture -> run_areas-style result."""
    cfg = d.get("config") or {}
    ocfg = cfg.get("ocr") or {}
    x, y, w, h = [int(round(float(v))) for v in d["reg"]]
    base = {"method": METHOD_OCR, "master_n": 1,
            "area_thr": float(cfg.get("pin_limit", 20) or 20),
            "position_check": cfg.get("position_check")}
    ins = _inside(cfg)
    if ins is not None:
        outer, obj, anchor = ins
        c = None
        if object_center is not None and found is not None:
            try:
                c = object_center(found.get(outer), obj)
            except Exception:           # noqa: BLE001
                c = None
        if c is None:
            fh, fw = frame.shape[:2]
            return dict(base, skipped=f"object {obj} of '{outer}' not found",
                        roi=(max(0, x), max(0, y), min(fw, x + w),
                             min(fh, y + h)))
        dx, dy = int(round(c[0] - anchor[0])), int(round(c[1] - anchor[1]))
        x, y = x + dx, y + dy
        base.update(inside=(outer, obj), shift=(dx, dy))
    fh, fw = frame.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(fw, x + w), min(fh, y + h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return dict(base, skipped="the area is outside the picture",
                    roi=(x0, y0, max(x0, x1), max(y0, y1)))
    region = frame[y0:y1, x0:x1]
    res, jd = read_region(region, ocfg, ctx)
    e = entry(res, jd, ocfg)
    return dict(base, matches=_matches(res),
                output=_draw_region(region, res, jd), mask=None,
                ok=bool(jd["ok"]), pins=[],
                summ={"total": 0, "in_range": 0, "mean_dx": 0.0,
                      "mean_dy": 0.0, "max_dist": 0.0, "shift": (0, 0)},
                roi=(x0, y0, x1, y1), origin=(x0, y0), ocr=e,
                reason="; ".join(jd["why"]))


def wrap_run_areas(orig, object_center=None):
    if getattr(orig, "_ocr_wrapped", False):
        return orig

    def run_areas(frame, children, dist_thr, analyze, *a, only=None, **kw):
        children = list(children or [])
        ocr = [(n, d) for n, d in children if d and is_ocr(d.get("config"))]
        if not ocr:
            return orig(frame, children, dist_thr, analyze, *a, only=only,
                        **kw)
        names = {n for n, _ in ocr}
        rest = [(n, d) for n, d in children if n not in names]
        want = [(n, d) for n, d in ocr if only is None or n in only]
        need = None if only is None else (
            set(only) - names) | {i[0] for i in
                                  (_inside(d["config"]) for _, d in want)
                                  if i}
        found = {}
        if rest and (need is None or need):
            found = orig(frame, rest, dist_thr, analyze, *a, only=need,
                         **kw) or {}
        stop = kw.get("stop")
        ctx = get_context()
        for n, d in want:
            if stop is not None and stop():
                break
            try:
                found[n] = run_one(frame, n, d, found, object_center, ctx)
            except Exception as e:      # noqa: BLE001
                found[n] = {"method": METHOD_OCR, "master_n": 1,
                            "skipped": f"OCR error: {e}",
                            "roi": tuple(int(v) for v in (
                                d["reg"][0], d["reg"][1],
                                d["reg"][0] + d["reg"][2],
                                d["reg"][1] + d["reg"][3]))}
        # keep the order of the scene
        order = [n for n, _ in children]
        return {n: found[n] for n in sorted(
            found, key=lambda k: order.index(k) if k in order else 1e9)}
    run_areas._ocr_wrapped = True
    run_areas.__wrapped__ = orig
    return run_areas


# ============================================================ client
def client_messages(results):
    """{"before": [(scene, area, text)], "after": [...]} of a run."""
    out = {"before": [], "after": []}
    for scene, areas in (results or {}).items():
        for area, r in (areas or {}).items():
            e = r.get("ocr") if isinstance(r, dict) else None
            if isinstance(e, dict) and e.get("send"):
                out["after" if e.get("order") == "after" else "before"] \
                    .append((scene, area, e["send"]))
    return out


# ============================================================ warm-up
def warm(d):
    """Load the models of one OCR area and read its master once."""
    cfg = (d or {}).get("config") or {}
    a = area_defaults(cfg.get("ocr"))
    eng = oe.get_engine()
    reg = (d or {}).get("region")
    if reg is not None and getattr(reg, "size", 0):
        eng.read(reg, a["read"])
    else:
        eng.warmup((a["read"]["level"],))
    return True


__all__ = ["METHOD_OCR", "LABEL", "area_defaults", "is_ocr", "summary",
           "set_context", "get_context", "context_from", "read_region",
           "entry", "short_text", "box_label", "wrap_detect_area",
           "wrap_run_areas", "run_one", "client_messages", "warm",
           "OcrMatches"]
