"""
vision_worker.py  -  the detections run in their own Python process (no Qt).

Why: a detection is hundreds of short calculations.  Inside the program each
one has to wait for its turn behind the camera / screen threads, so a 40 ms
detection could take 200 ms - 2 s.  In an own process nothing is in its way.

The process is started in the background by the program and ends with it.
While it starts, when it is busy, or if anything goes wrong with it, the
detection simply runs inside the program as before: same result, slower.

    VISION_PROCESS=0   (environment variable) = never use it

Used by vision_detect.py (AI, AI trained), two_point.py (Normal),
part_train/infer.py and color_blob/infer.py.  Classification has its own
process (classify_engine.py).  The parts both use are in worker_link.py.
"""
import os
import pickle
import threading
import types

import numpy as np

from worker_link import Link, serve

_FLAG = "VISION_IN_WORKER"           # set inside the own process
LIMIT_S = 60


class Failed(Exception):
    """Not done in the own process: do it here."""


def enabled():
    return os.environ.get("VISION_PROCESS", "1") != "0" and \
        not os.environ.get(_FLAG)


_link = Link([os.path.abspath(__file__)], {_FLAG: "1"})
_lock = threading.Lock()             # one question at a time
_starting = threading.Event()
_broken = 0


def start():
    """Start the process in the background (returns at once)."""
    if not enabled() or _link.alive() or _starting.is_set() or _broken > 3:
        return
    _starting.set()

    def work():
        global _broken
        try:
            with _lock:
                _link.start()
        except Exception as e:                       # noqa: BLE001
            _broken += 1
            print(f"[detection] own process not started: {e}")
        finally:
            _starting.clear()
    threading.Thread(target=work, daemon=True).start()


def _ask(msg, wait=False, limit=LIMIT_S):
    global _broken
    if not enabled() or _broken > 3:
        raise Failed
    if wait:                         # deep-learning model: worth waiting for
        _lock.acquire()
    elif not _link.alive() or not _lock.acquire(blocking=False):
        start()
        raise Failed
    try:
        return _link.ask(msg, limit)
    except (OSError, EOFError) as e:
        _broken += 1
        print(f"[detection] own process: {e}")
        raise Failed from e
    finally:
        _lock.release()


# ================================================================ callers
def template(gray, templates, scales, threshold):
    try:
        return _ask(("tmpl", gray, templates, scales, threshold))
    except RuntimeError as e:
        raise Failed from e


_stamps = {}                         # key -> (matcher, number)
_number = 0


def aip(key, matcher, image):
    """matcher.detect(image) of a trained matcher."""
    global _number
    hit = _stamps.get(key)
    if hit is None or hit[0] is not matcher:
        _number += 1
        if len(_stamps) > 100:
            _stamps.clear()
        hit = _stamps[key] = (matcher, _number)
    msg = ("aip", key, hit[1], None, float(matcher.min_score), image)
    try:
        r = _ask(msg)
        if r == "need":
            r = _ask(msg[:3] + (pickle.dumps(matcher, -1),) + msg[4:])
        return r
    except (RuntimeError, pickle.PicklingError, TypeError) as e:
        raise Failed from e


def ai(key, sig, recipe, image):
    """recipe = (templates, speed, over, shots) -> (objects found, note)"""
    try:
        r = _ask(("ai", key, sig, None, image))
        if r == "need":
            r = _ask(("ai", key, sig, recipe, image), limit=600)
        return [types.SimpleNamespace(**d) for d in r[0]], r[1]
    except RuntimeError as e:
        raise Failed from e


def part_train_load(area_dir):
    """-> (info, note).  RuntimeError = plain reason."""
    return _ask(("pt_load", os.path.abspath(area_dir)), wait=True,
                limit=600)


def part_train(area_dir, image, conf):
    return _ask(("pt", os.path.abspath(area_dir), image, conf), wait=True)


def colour_blob(area_dir, image, cfg):
    """-> (matches, picture, judgement)"""
    try:
        return _ask(("cb", os.path.abspath(area_dir), image, cfg))
    except RuntimeError as e:
        raise Failed from e


# ================================================= inside the own process
def build_ai(templates, speed, over, shots):
    """The detectors of one area: one calibrated detector (2+ shots) or one
    per 3 templates.  -> (detectors, calibration text)"""
    from fewshot_detector import Config, FewShotDetector
    dets, note = [], ""
    if len(shots) >= 2:
        d = FewShotDetector(Config.preset(speed, **over))
        d.calibrate([im for im, _ in shots], [r for _, r in shots],
                    verbose=False)
        # calibration learns its own accept limits; the user's score and
        # count still apply
        d.cfg.max_instances = over["max_instances"]
        try:
            note = d.calibration_summary()
        except Exception:               # template mode has its own report
            r = getattr(d, "calibration", None) or {}
            note = "calibrated from %d images" % len(shots) + "".join(
                f"\n  {k}: {v}" for k, v in r.items()
                if isinstance(v, (int, float, str, tuple, list)))
        dets.append(d)
    else:
        for i in range(0, len(templates), 3):
            d = FewShotDetector(Config.preset(speed, **over))
            for t in templates[i:i + 3]:
                d.add_reference(t)
            dets.append(d)
    return dets, note


_kept = {}


def _keep(kind, key, sig, make):
    hit = _kept.get((kind, key))
    if hit and hit[0] == sig:
        return hit[1]
    if make is None:
        return None
    obj = make()
    if len(_kept) > 200:
        _kept.clear()
    _kept[(kind, key)] = (sig, obj)
    return obj


def _answer(msg):
    op = msg[0]
    if op == "tmpl":
        from template_search import search
        return search(*msg[1:])
    if op == "aip":
        _o, key, num, blob, score, image = msg
        m = _keep(op, key, num, blob and (lambda: pickle.loads(blob)))
        if m is None:
            return "need"
        m.min_score = score
        return m.detect(image)
    if op == "ai":
        _o, key, sig, recipe, image = msg
        r = _keep(op, key, sig, recipe and (lambda: build_ai(*recipe)))
        if r is None:
            return "need"
        out = []
        for det in r[0]:
            for d in det.detect(image):
                out.append({
                    "score": float(d.score), "scale": float(d.scale),
                    "angle": float(d.angle),
                    "bbox": tuple(float(v) for v in d.bbox),
                    "box_points": [[float(p[0]), float(p[1])]
                                   for p in d.box_points]})
        return out, r[1]
    if op in ("pt", "pt_load"):
        from part_train import infer
        run = infer.get_runner(msg[1])
        if op == "pt_load":
            return run.info, run.note
        return [tuple(v.item() if isinstance(v, np.generic) else v
                      for v in f)
                for f in run.predict(msg[2], msg[3])]
    if op == "cb":
        from color_blob import infer
        matches, out, _m = infer.detect(msg[2], msg[3], msg[1])
        return matches, out, infer.last_judgement(msg[1])
    raise RuntimeError(f"unknown question {op}")


if __name__ == "__main__":
    serve(_answer)
