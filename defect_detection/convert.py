"""
convert.py  -  faster versions of a trained defect detection model, the same
list as in Part Train (step 8):  ONNX FP32 / FP16 / INT8, OpenVINO FP32 /
FP16 / INT8, TensorRT FP16.

    python -m defect_detection.convert env
    python -m defect_detection.convert <area folder> <run id> <job.json>

Every version is built on THIS PC and checked with the real OK and NG
pictures of the area.  INT8 rounds the numbers, so its scores can sit a
little higher or lower: one factor per version ("scale") puts them back on
the same limit; what still differs after that is shown.

Only the convolutions are made INT8 / FP16.  The comparison at the end
(squares and distances) stays exact, it does not take part in the time.
<run>/fast/report.json   results;   <run>/fast/<version>/   files
"""
import os
import shutil
import sys
import time
import traceback

import numpy as np

# OpenVINO / NNCF send usage statistics to Google by default: never from here
os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"
os.environ["NNCF_CI"] = "1"

from . import engine_base as eb                            # noqa: E402
from . import onnx_engine                                  # noqa: E402
from .project import (DDProject, read_image, read_json,    # noqa: E402
                      write_json)
from .train_worker import emit                             # noqa: E402

INFO = {"backend": "defect"}
MAX_PICS, CALIB = 60, 100


def dep():
    try:
        from part_train import deploy
        return deploy
    except ImportError as e:
        raise RuntimeError("'Make fast' uses the converter list of Part "
                           f"Train, which is not there ({e})") from None


def variants():
    return [v for v in dep().VARIANTS if v["id"] != "trt_int8"]


def size_mb(path):
    if os.path.isfile(path):
        fs = [path, os.path.splitext(path)[0] + ".bin"] \
            if path.endswith(".xml") else [path]
        return sum(os.path.getsize(f) for f in fs
                   if os.path.isfile(f)) / 1e6
    return 0.0


def calibration(p, res, rd):
    """Good pictures as the network sees them (with light variations)"""
    from .align import Aligner
    al = Aligner(read_image(os.path.join(rd, "reference.png")),
                 res["max_shift"], res["max_turn"]) if res["align"] else None
    ims = [im for im in (read_image(f) for f in p.shots("ok"))
           if im is not None and [im.shape[1], im.shape[0]] == res["size"]]
    if al is not None:
        ims = [al(im)[0] for im in ims]
    rng, out = np.random.default_rng(3), list(ims[:CALIB])
    while ims and len(out) < min(CALIB, max(30, len(ims))):
        out.append(eb.variation(ims[len(out) % len(ims)], rng,
                                {"shift": 0.7, "turn": 0.5}))
    return [eb.prepare([im], res["img"]).transpose(0, 3, 1, 2)
            .astype(np.float32) for im in out]


def build(vid, rd, data, kind=""):
    """-> spec for OnnxEngine"""
    base = os.path.join(rd, onnx_engine.FILE)
    d = os.path.join(rd, "fast", vid)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)

    def rel(f):
        return os.path.relpath(f, rd).replace("\\", "/")
    if vid == "onnx_fp16":
        import onnx
        from onnxconverter_common import float16
        f = os.path.join(d, "model.onnx")
        m = onnx.load(base)
        others = sorted({n.op_type for n in m.graph.node}
                        - {"Conv", "Relu", "BatchNormalization", "MaxPool",
                           "AveragePool"})
        onnx.save(float16.convert_float_to_float16(
            m, keep_io_types=True, op_block_list=others,
            disable_shape_infer=False), f)
        return {"path": rel(f), "engine": "ort", "prefer": "cuda"}
    if vid == "onnx_int8":
        import onnx
        from onnxruntime.quantization import (
            CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
            quantize_static)
        from onnxruntime.quantization.shape_inference import \
            quant_pre_process
        pre, f = os.path.join(d, "pre.onnx"), os.path.join(d, "model.onnx")
        quant_pre_process(base, pre, skip_symbolic_shape=True)

        class Reader(CalibrationDataReader):
            def __init__(self):
                self.it = iter(data)

            def get_next(self):
                x = next(self.it, None)
                return None if x is None else {"rgb": x}
        # FeatCAE: the small autoencoder and its error stay exact
        exact = [n.name for n in onnx.load(pre).graph.node
                 if n.op_type == "Conv" and "/parts.1/" in n.name] \
            if kind == "featcae" else []
        quantize_static(pre, f, Reader(), quant_format=QuantFormat.QDQ,
                        op_types_to_quantize=["Conv"], per_channel=True,
                        nodes_to_exclude=exact,
                        activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8, reduce_range=False,
                        calibrate_method=CalibrationMethod.MinMax)
        os.remove(pre)
        return {"path": rel(f), "engine": "ort", "prefer": "cpu"}
    if vid.startswith("ov"):
        import openvino as ov
        m = ov.convert_model(base)
        if vid == "ov_int8":
            import logging
            import nncf
            nncf.set_log_level(logging.ERROR)
            keep = sorted({o.get_type_name() for o in m.get_ops()} - {
                "Convolution", "Relu", "Parameter", "Constant", "Result",
                "AvgPool", "MaxPool"})
            m = nncf.quantize(m, nncf.Dataset(data), subset_size=len(data),
                              ignored_scope=nncf.IgnoredScope(
                                  types=keep, validate=False,
                                  patterns=[r".*parts\.1/.*"] if kind ==
                                  "featcae" else []))
        f = os.path.join(d, "model.xml")
        ov.save_model(m, f, compress_to_fp16=vid == "ov_fp16")
        return {"path": rel(f), "engine": "ov"}
    if vid == "trt_fp16":
        f = os.path.join(d, "model.onnx")
        shutil.copy2(base, f)
        return {"path": rel(f), "engine": "ort", "prefer": "tensorrt"}
    raise RuntimeError(f"unknown version {vid}")


def near_change(q, r):
    """Largest change where it matters: scores over 150 % of the limit are
    clearly NG, whether they are 200 or 900 %."""
    return float(np.abs(np.minimum(q, 1.5) - np.minimum(r, 1.5)).max())


def best_scale(ref, now, limit):
    """The factor that brings a rounded (INT8) version closest to the
    original scores"""
    r, q = np.asarray(ref) / limit, np.asarray(now) / limit
    rat = q[r > 0] / r[r > 0]
    rat = rat[(rat > 0.2) & (rat < 5)]
    if not rat.size:
        return 1.0
    c = np.geomspace(rat.min(), rat.max(), 200)
    return float(c[int(np.argmin([near_change(q / s, r) for s in c]))])


def compare(ref, now, truth, limit):
    """Scores of a version against the original -> dict for the table"""
    r = np.asarray(ref) / limit
    q = np.asarray(now) / limit
    near = near_change(q, r)
    ok = np.asarray([t == "ok" for t in truth])
    return {"change": round(100 * near, 1),
            "flips": int(((q >= 1) != (r >= 1)).sum()),
            "false_ng": int((q[ok] >= 1).sum()), "n_ok": int(ok.sum()),
            "missed": int((q[~ok] < 1).sum()), "n_ng": int((~ok).sum())}


def main_build(area, rid, jobf):
    deploy = dep()
    p = DDProject(area)
    rd = p.run_dir(rid)
    res = read_json(os.path.join(rd, "result.json"))
    job = read_json(jobf)
    stopf = os.path.join(rd, "fast", "stop")
    if os.path.exists(stopf):
        os.remove(stopf)
    allowed = float(job["allowed"])
    limit = float(p.d["limit"]) if p.d["active"] == rid and p.d["limit"] \
        else res["threshold"]
    env = deploy.environment()
    torch_ok = deploy._has("torch") and deploy._has("torchvision")
    eng = None
    if torch_ok:
        from .nets import quick_cpu
        quick_cpu()
        try:
            eng = eb.Engine.load(rd)
        except (RuntimeError, OSError) as e:
            emit("log", text=f"PyTorch version not usable: {e}")
    if eng is not None:
        # always new: older files may be from another computer
        emit("phase", text="Making the ONNX base...")
        try:
            onnx_engine.export(eng, rd)
        except Exception as e:                           # noqa: BLE001
            emit("log", text=f"ONNX base not made: {str(e)[:200]}")
    if eng is None and not os.path.isfile(os.path.join(rd,
                                                       onnx_engine.FILE)):
        raise RuntimeError("Neither PyTorch nor an ONNX file is usable for "
                           "this model on this PC.")
    from .align import Aligner
    al = Aligner(read_image(os.path.join(rd, "reference.png")),
                 res["max_shift"], res["max_turn"]) if res["align"] else None
    pics, truth = [], []
    for cls in ("ng", "ok"):
        fs = p.shots(cls)
        room = MAX_PICS // 2 if cls == "ng" else MAX_PICS - len(pics)
        for f in fs[:room]:
            im = read_image(f)
            if im is None or [im.shape[1], im.shape[0]] != res["size"]:
                continue
            pics.append(al(im)[:2] if al is not None else (im, None))
            truth.append(cls)
    if not pics:
        raise RuntimeError("There are no pictures to check with.")
    data = None
    want = [v for v in variants() if v["id"] in job["variants"]
            or v["id"] == "pt"]
    emit("plan", ids=[v["id"] for v in want], n=len(pics))
    ref, results = None, {}
    report = {"made": time.strftime("%Y-%m-%d %H:%M"), "allowed": allowed,
              "limit": limit, "env": deploy.describe_env(env),
              "results": results}
    base_ms = None
    for i, v in enumerate(want):
        vid = v["id"]
        r = {"id": vid, "name": v["name"], "prec": v["prec"]}
        if os.path.exists(stopf):
            break
        try:
            good, why = deploy.available(vid, INFO, env)
            if vid == "pt" and eng is None:
                good, why = False, "PyTorch is not usable here"
            if not good:
                raise LookupError(why)
            emit("phase", text=f"Building {v['name']}...")
            if vid == "pt":
                e = eng
                r["size_mb"] = sum(size_mb(os.path.join(rd, f)) for f in
                                   os.listdir(rd) if f.endswith(".pth"))
                from . import kaggle_job, weights
                r["size_mb"] += sum(size_mb(weights.path(n)) for n in
                                    kaggle_job.nets_of(
                                        {"kind": res["kind"], "level":
                                         res["level"], "params": eng.cfg}))
            else:
                if vid.endswith("int8") and data is None:
                    data = calibration(p, res, rd)
                spec = {"path": onnx_engine.FILE, "engine": "ort"} \
                    if vid == "onnx" else build(vid, rd, data, res["kind"])
                r["runtime"] = spec
                r["size_mb"] = size_mb(os.path.join(rd, spec["path"]))
                e = onnx_engine.OnnxEngine(rd, spec)
            emit("phase", text=f"Checking {v['name']}...")
            for _ in range(3):
                e.score(*pics[0])
            now, ts = [], []
            for j, (im, m) in enumerate(pics):
                t = time.perf_counter()
                now.append(e.score(im, m)[0])
                ts.append(time.perf_counter() - t)
                emit("progress", value=(i + (j + 1) / len(pics))
                     / len(want))
                if os.path.exists(stopf):
                    raise InterruptedError
            if not np.isfinite(now).all():
                raise RuntimeError("gives no usable numbers")
            if ref is None:
                ref = now
            if v["prec"] == "INT8":
                q = best_scale(ref, now, limit)
                r["runtime"]["scale"] = q
                now = [x / q for x in now]
            r.update(compare(ref, now, truth, limit), state="ok",
                     ms=round(1000 * float(np.median(ts)), 1),
                     device=e.device)
            base_ms = base_ms or r["ms"]
            r["speedup"] = round(base_ms / max(0.01, r["ms"]), 2)
            r["verdict"] = "ok" if r["change"] <= allowed else "loss"
            del e
        except LookupError as x:
            r.update(state="skipped", error=str(x.args[0]))
        except InterruptedError:
            break
        except Exception as x:                           # noqa: BLE001
            print(traceback.format_exc(), flush=True)
            r.update(state="failed", error=f"{type(x).__name__}: {x}"[:300])
        results[vid] = r
        emit("result", result=r)
        write_json(os.path.join(rd, "fast", "report.json"), report)
    good = [r for r in results.values() if r.get("state") == "ok"
            and r["verdict"] == "ok"]
    report["best"] = min(good, key=lambda r: r["ms"])["id"] if good else None
    write_json(os.path.join(rd, "fast", "report.json"), report)
    emit("done", best=report["best"])


def use(p, rid, vid):
    """The scene runs this version from now on."""
    rd = p.run_dir(rid)
    f = os.path.join(rd, "result.json")
    res = read_json(f)
    r = read_json(os.path.join(rd, "fast", "report.json"))["results"][vid]
    res.update(runtime={"pt": "torch"}.get(vid, vid), ms=r["ms"],
               device=r["device"], runtime_name=r["name"])
    write_json(f, res)


def main():
    try:
        if sys.argv[1] == "env":
            d = dep()
            e = d.environment()
            emit("env", env=e, text=d.describe_env(e))
            return
        os.makedirs(os.path.join(DDProject(sys.argv[1]).run_dir(sys.argv[2]),
                                 "fast"), exist_ok=True)
        main_build(*sys.argv[1:4])
    except Exception as e:                               # noqa: BLE001
        emit("failed", text=str(e) if isinstance(e, RuntimeError) else
             f"{type(e).__name__}: {e}", trace=traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
