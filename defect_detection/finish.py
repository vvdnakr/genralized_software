"""
finish.py  -  the last step of every training, on the PC that will USE the
model:  make model.onnx, check that PyTorch and ONNX give the scores the
training gave, measure both and choose the faster one.

    python -m defect_detection.finish <area folder> <run id>

When the scores differ a little (other picture libraries on Kaggle), the
limit is set again with the scores of this PC.

result.json gets: runtime ("torch" / "onnx"), ms, device, runtimes {...}
"""
import importlib.util
import os
import time

from . import engine_base as eb
from .project import read_image, read_json, write_json

TOL = 0.02                  # scores may differ by 2 % of the limit
FAR = 0.35                  # more than this: something is really wrong
SECONDS = 240               # time for setting the limit again


def has(mod):
    return importlib.util.find_spec(mod) is not None


def pictures(p, run_dir, res):
    """({(cls, name): (picture, valid)}, average ms for aligning)"""
    from .align import Aligner
    al = None
    if res["align"]:
        al = Aligner(read_image(os.path.join(run_dir, "reference.png")),
                     res["max_shift"], res["max_turn"])
    out, t = {}, 0.0
    for cls, names in (("ok", [n for n, _s in res["ok_val"]]),
                       ("ng", [n for n, _s in res["ng"]])):
        for n in names:
            im = read_image(os.path.join(p.folder(cls), n))
            if im is None or [im.shape[1], im.shape[0]] != list(res["size"]):
                continue
            v, t0 = None, time.time()
            if al is not None:
                im, v, _M, _i = al(im)
            t += time.time() - t0
            out[(cls, n)] = (im, v)
    return out, 1000 * t / max(1, len(out))


def measure(eng, pics, want, limit, align_ms):
    """want {(cls, name): score of the training}, up to 4 of each kind
    -> {ms, diff (% of the limit), ratio}"""
    keys = [k for k in want if k in pics and k[0] == "ok"][:4] + [
        k for k in want if k in pics and k[0] == "ng"][:4]
    eng.score(*pics[keys[0]])
    now, t = [], time.time()
    for k in keys:
        now.append(eng.score(*pics[k])[0])
    ms = 1000 * (time.time() - t) / len(keys) + align_ms
    # over 150 % of the limit a picture is clearly NG, 200 or 900 % alike
    d = max(abs(min(a, 1.5 * limit) - min(want[k], 1.5 * limit))
            for a, k in zip(now, keys)) / limit
    r = sorted(a / want[k] for a, k in zip(now, keys) if want[k] > 0)
    return {"ms": round(ms, 1), "diff": round(100 * d, 2),
            "ratio": r[len(r) // 2] if r else 1.0, "device": eng.device}


def again(eng, p, rd, res, pics, ms, log):
    """Set the limit again with the scores of THIS PC.  Needed when the
    picture libraries here round differently than on Kaggle."""
    from .train_worker import calibrate, small_moves
    job = read_json(os.path.join(rd, "job.json")) or p.d
    val = [(n, *pics[("ok", n)]) for n, _s in res["ok_val"]
           if ("ok", n) in pics]
    ng = [(n, *pics[("ng", n)]) for n, _s in res["ng"] if ("ng", n) in pics]
    if len(val) == len(res["ok_val"]) and len(ng) == len(res["ng"]) and \
            (6 * len(val) + len(ng)) * ms / 1000 < SECONDS:
        vs, ngs, thr, clean = calibrate(eng, val, ng, small_moves(job),
                                        job["k"])
        res.update(ok_val=[[n, s] for n, s in vs],
                   ng=[[n, s] for n, s in ngs], threshold=thr, clean=clean)
        return
    # slow model or deleted pictures: shift all scores by the usual ratio
    q = res["_ratio"]
    res["ok_val"] = [[n, [x * q for x in s]] for n, s in res["ok_val"]]
    res["ng"] = [[n, s * q] for n, s in res["ng"]]
    res["threshold"] *= q
    log("(limit moved by the usual difference)")


def finish(p, rid, log=print, device="auto", renew=False, progress=None):
    from . import onnx_engine
    prog = progress or (lambda q: None)
    rd = p.run_dir(rid)
    f = os.path.join(rd, "result.json")
    res = read_json(f)
    onnx = os.path.join(rd, onnx_engine.FILE)
    pics, a_ms = pictures(p, rd, res)
    if not pics:
        raise RuntimeError("the pictures of the training are gone, so the "
                           "model cannot be checked")
    want = {("ok", n): s[0] for n, s in res["ok_val"]}
    want.update({("ng", n): s for n, s in res["ng"]})
    lim = res["threshold"]
    runs, engs = {}, {}
    if has("torch") and has("torchvision"):
        try:
            from .nets import quick_cpu
            quick_cpu()
            engs["torch"] = eb.Engine.load(rd, device)
            runs["torch"] = measure(engs["torch"], pics, want, lim, a_ms)
        except (RuntimeError, OSError) as e:
            log(f"PyTorch version not usable here: {e}")
    prog(0.4)
    if "torch" in runs and (renew or not os.path.isfile(onnx)):
        if has("onnx"):
            try:
                onnx_engine.export(engs["torch"], rd)
            except Exception as e:                       # noqa: BLE001
                log("ONNX file not made: "
                    + (str(e).splitlines() or [type(e).__name__])[0][:200])
        else:
            log("No ONNX file: python install_training.py --deploy "
                "installs what is needed")
    prog(0.6)
    if os.path.isfile(onnx) and has("onnxruntime"):
        try:
            engs["onnx"] = onnx_engine.OnnxEngine(rd)
            runs["onnx"] = measure(engs["onnx"], pics, want, lim, a_ms)
        except Exception as e:                           # noqa: BLE001
            log(f"ONNX version not usable here: {str(e)[:200]}")
    prog(0.8)
    for k, r in runs.items():
        log(f"{'PyTorch' if k == 'torch' else 'ONNX'}: {r['ms']:.0f} ms per "
            f"check, difference to the training {r['diff']:.1f} % of the "
            "limit")
    if not runs:
        raise RuntimeError("the model cannot run on this PC (neither PyTorch "
                           "nor onnxruntime is usable)")
    base = min(r["diff"] for r in runs.values())
    # both versions must agree with each other
    good = {k: r for k, r in runs.items() if r["diff"] <= base + 100 * TOL}
    best = min(good, key=lambda k: good[k]["ms"])
    if base > 100 * FAR:
        raise RuntimeError(
            f"the model gives very different scores on this PC ({base:.0f} % "
            "of the limit). Were pictures of this area changed or taken "
            "again during the training?")
    if base > 100 * TOL:
        log(f"Scores here differ by {base:.1f} % of the limit from the "
            "training computer: the limit is set again for this PC...")
        res["_ratio"] = good[best]["ratio"]
        again(engs[best], p, rd, res, pics, good[best]["ms"], log)
        res.pop("_ratio")
        res["recalibrated"] = base
        e = os.path.join(rd, "engine.json")
        m = read_json(e)
        m["threshold"] = res["threshold"]
        write_json(e, m)
    res.update(runtime=best, ms=good[best]["ms"],
               device=good[best]["device"], runtimes=runs)
    res.pop("runtime_name", None)
    write_json(f, res)
    # a limit that is already in use follows
    p.load()
    if p.d["active"] == rid and p.d["limit"] and res["threshold"] != lim:
        p.d["limit"] *= res["threshold"] / lim
        p.save()
    log(f"In use: {'PyTorch' if best == 'torch' else 'ONNX'}, "
        f"{good[best]['ms']:.0f} ms per check")
    prog(1.0)
    return res


def main():
    import sys
    from .project import DDProject
    from .train_worker import emit
    try:
        finish(DDProject(sys.argv[1]), sys.argv[2],
               lambda t: emit("log", text=t), renew=True,
               progress=lambda q: emit("progress", value=q))
        emit("done", run=sys.argv[2])
    except Exception as e:                               # noqa: BLE001
        import traceback
        emit("failed", text=str(e), trace=traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
