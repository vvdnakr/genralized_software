"""
train_worker.py  -  one training in its own process.

    python -m defect_detection.train_worker <area folder> <run id>

The settings are read from <run>/job.json; progress goes to stdout as lines
"@@DD {json}".  A file "stop" in the run folder ends it.  The run only counts
when result.json is written (last step), so a broken training is never used.
"""
import json
import os
import sys
import time
import traceback

import cv2
import numpy as np


def emit(ev, **kw):
    print("@@DD " + json.dumps(dict(kw, ev=ev), default=float), flush=True)


def split(n):
    """Which OK shots are kept back for the limit: about every 5th, at least
    2, spread over the whole series."""
    m = max(2, int(round(n / 5)))
    return sorted({int(round(v)) for v in np.linspace(0.5, n - 0.5, m + 2)[
        1:-1]} & set(range(n)))


def small_moves(job):
    """Variation of training and limit pictures.  Aligned parts move much
    less: only what the aligning leaves over."""
    aug = dict(job["aug"])
    if job["align"]:
        aug["shift"], aug["turn"] = min(aug["shift"], 0.7), \
            min(aug["turn"], 0.5)
    return aug


def calibrate(eng, val, ng, aug, k, stop=lambda: False):
    """The limit: shots the model never learned + 5 light variations of each
    (always the same ones), and the NG shots.
    val, ng: [(name, picture, valid mask)]"""
    from . import engine_base as eb
    from .nets import Stopped
    rng = np.random.default_rng(7)
    vs = []
    for n, im, v in val:
        s = [eng.score(im, v)[0]]
        s += [eng.score(eb.variation(im, rng, aug), v)[0] for _ in range(5)]
        vs.append((n, s))
        if stop():
            raise Stopped()
    ngs = [(n, eng.score(im, v)[0]) for n, im, v in ng]
    ok = [x for _n, s in vs for x in s]
    if ngs:
        thr, clean = eb.split_threshold(ok, [s for _n, s in ngs], k)
    else:
        thr, clean = eb.auto_threshold(ok, k), None
    if not (thr > 0 and np.isfinite(thr)):
        raise RuntimeError("no usable limit came out of the training")
    return vs, ngs, thr, clean


def result_pictures(rd, eng, val, ng):
    """pic_<ok/ng>_<nr>_<percent>.jpg with heat map, for the results"""
    from .infer import draw, find_boxes
    for cls, items in (("ng", ng[:8]), ("ok", val[:4])):
        for i, (_n, im, v) in enumerate(items):
            s, heat = eng.score(im, v)
            r = {"heat": heat, "limit": eng.threshold,
                 "boxes": [] if s < eng.threshold else
                 find_boxes(heat, eng.threshold)}
            cv2.imencode(".jpg", draw(im, r))[1].tofile(os.path.join(
                rd, f"pic_{cls}_{i:02d}_{100 * s / eng.threshold:.0f}.jpg"))


def run(area_dir, rid):
    from .project import DDProject, read_image, write_image, write_json, \
        read_json
    from . import engine_base as eb
    from .align import Aligner
    from .nets import Stopped
    p = DDProject(area_dir)
    rd = p.run_dir(rid)
    job = read_json(os.path.join(rd, "job.json"))
    stopf = os.path.join(rd, "stop")

    def word():
        try:
            with open(stopf) as f:
                return f.read().strip() or "kill"
        except OSError:
            return ""

    def stop():
        return word() == "kill"

    def log(*a):
        emit("log", text=" ".join(str(x) for x in a))
    last = [0.0]

    def prog(lo, hi):
        def f(q):
            if time.time() - last[0] > 0.2:
                last[0] = time.time()
                emit("progress", value=lo + (hi - lo) * q)
        return f
    t0 = time.time()

    def load(cls):
        out = []
        for f in p.shots(cls):
            im = read_image(f)
            if im is not None:
                out.append((os.path.basename(f), im))
        return out
    ok, ng = load("ok"), load("ng")
    if not ok:
        raise RuntimeError("There are no OK pictures.")
    ref = ok[0][1]
    size = ref.shape[:2]
    bad = [n for n, im in ok + ng if im.shape[:2] != size]
    if bad:
        log(f"{len(bad)} picture(s) have another size than the first one "
            "and are left out: " + ", ".join(bad[:5]))
        ok = [x for x in ok if x[1].shape[:2] == size]
        ng = [x for x in ng if x[1].shape[:2] == size]
    if len(ok) < 3:
        raise RuntimeError("At least 3 OK pictures of the same size are "
                           "needed.")
    al = Aligner(ref, job["max_shift"], job["max_turn"]) if job["align"] \
        else None
    notes = []

    def fix(pics):
        out = []
        for n, im in pics:
            if al is None:
                out.append((n, im, None))
                continue
            a, v, _M, i = al(im)
            if not i["ok"]:
                notes.append(f"{n}: {i.get('why')}")
            out.append((n, a, v))
        return out
    ok, ng = fix(ok), fix(ng)
    if notes:
        log("Could not be aligned (used as they are): "
            + ", ".join(notes[:6]))
    val_i = split(len(ok))
    val = [ok[i] for i in val_i]
    train = [o for i, o in enumerate(ok) if i not in val_i]
    # aligned parts move much less: only what the aligning leaves over
    aug = small_moves(job)
    n_var = max(1, int(job["variations"]))
    pics = [v for i, (_n, im, _v) in enumerate(train)
            for v in eb.augment_ok(im, n_var, i, aug)]
    params = {**(job.get("params") or {}),
              "place": bool(job["align"]), "conv3": bool(job["conv3"]),
              "max_hours": job.get("max_hours") or 0,
              "extra_dir": job.get("extra_dir") or ""}
    eng = eb.make_engine(job["kind"], job["level"], job["device"], params)
    log(f"{job['kind']} level {job['level']} on "
        f"{'the NVIDIA card' if eng.device == 'cuda' else 'the processor'}: "
        f"{len(train)} shots -> {len(pics)} pictures; {len(val)} shots kept "
        f"back to set the limit; {len(ng)} NG")
    hist = {"step": [], "train": [], "val": [], "ok": [], "ng": [],
            "cover": []}

    def point(**q):
        for k in hist:
            hist[k].append(q.get(k))
        emit("point", **q)
    eng.watch = eb.Watch([x[1] for x in val[:4]], [x[1] for x in ng[:4]],
                         point, int(eng.cfg.get("patience") or 0),
                         lambda: word() == "save")
    emit("settings", **{k: v for k, v in eng.cfg.items()})
    emit("phase", text="Training")
    eng.fit(pics, log=log, progress=prog(0.02, 0.85), stop=stop)
    emit("phase", text="Checking all pictures")
    emit("progress", value=0.86)
    write_json(os.path.join(rd, "history.json"), hist)
    vs, ngs, thr, clean = calibrate(eng, val, ng, aug, job["k"], stop)
    eng.threshold = thr
    result_pictures(rd, eng, val, ng)
    im, v = val[0][1], val[0][2]
    eng.score(im, v)
    t = time.time()
    for _ in range(3):
        if al is not None:
            al(im)
        eng.score(im, v)
    ms = 1000 * (time.time() - t) / 3
    eng.save(rd)
    write_image(os.path.join(rd, "reference.png"), ref)
    if stop():
        raise Stopped()
    res = {"kind": job["kind"], "level": job["level"], "threshold": thr,
           "clean": clean, "ok_val": [[n, s] for n, s in vs],
           "ng": [[n, s] for n, s in ngs], "n_ok": len(ok), "n_ng": len(ng),
           "n_train": len(pics), "seconds": round(time.time() - t0, 1),
           "ms": round(ms, 1), "device": eng.device,
           "network": eng.cfg.get("backbone") or eng.cfg.get("size"),
           "align": job["align"], "max_shift": job["max_shift"],
           "max_turn": job["max_turn"], "size": [size[1], size[0]],
           "img": eng.cfg["img"], "made": time.strftime("%Y-%m-%d %H:%M")}
    write_json(os.path.join(rd, "result.json"), res)
    emit("progress", value=0.9)
    emit("phase", text="Making the fast version (ONNX)")
    from .finish import finish
    try:
        finish(p, rid, log, job["device"])
    except Exception as e:                               # noqa: BLE001
        log(f"Fast version not made: {e}")      # the model itself is fine
    emit("done", run=rid)


def main():
    area, rid = sys.argv[1], sys.argv[2]
    try:
        from .nets import quick_cpu
        quick_cpu()
        cv2.setNumThreads(2)
        run(area, rid)
    except Exception as e:                               # noqa: BLE001
        if type(e).__name__ == "Stopped":
            emit("stopped")
            return
        txt = str(e) if isinstance(e, RuntimeError) else \
            f"{type(e).__name__}: {e}"
        if "out of memory" in txt.lower():
            txt = ("The NVIDIA card has not enough memory for this level. "
                   "Choose a lower level.")
        emit("failed", text=txt, trace=traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
