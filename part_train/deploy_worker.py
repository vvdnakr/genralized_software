"""
deploy_worker.py  -  build faster versions of the area's model and check
each one against the original on the same pictures.

    python -m part_train.deploy_worker job.json

job.json: {"area_dir", "variants": [...], "max_drop50": 1.0,
           "max_drop5095": 2.0, "max_val": 80}

For every version: build it, run it on the check pictures (generated
validation pictures + your real TEST shots), measure accuracy, speed and
size, and find the best score cutoff.  Events go to stdout as
"@@PT {json}" lines (same as the training worker):
    start, stage, progress, result, log, done, failed
A STOP file next to job.json ends the run after the current picture.
"""
import glob
import json
import os
import shutil
import sys
import time
import traceback

import cv2
import numpy as np

from part_train.train_worker import emit, log

ULTRA_EXPORT = {
    "onnx": dict(format="onnx"),
    "onnx_fp16": dict(format="onnx", half=True, device=0),
    "ov": dict(format="openvino"),
    "ov_fp16": dict(format="openvino", half=True),
    "ov_int8": dict(format="openvino", int8=True),
    "trt_fp16": dict(format="engine", half=True, device=0),
    "trt_int8": dict(format="engine", int8=True, device=0),
}


class Stopped(Exception):
    pass


class Job:
    def __init__(self, path):
        with open(path) as f:
            self.d = json.load(f)
        self.area_dir = self.d["area_dir"]
        self.stop_file = os.path.join(os.path.dirname(os.path.abspath(path)),
                                      "STOP")
        from part_train.infer import model_dir, model_info
        self.mdir = model_dir(self.area_dir)
        self.info = model_info(self.area_dir)
        if self.info is None:
            raise RuntimeError("this area has no model in use - train it "
                               "and press 'Use this model' first")
        self.out = os.path.join(self.mdir, "deploy")
        os.makedirs(self.out, exist_ok=True)
        self.wpath = os.path.join(self.mdir, self.info.get("weights",
                                                           "best.pt"))

    def stop_wanted(self):
        return os.path.isfile(self.stop_file)


# ============================================================ data
def check_data(job):
    """(val pictures, test pictures, calibration pictures) with labels.
    Each: list of (name, bgr, gt) - gt boxes in pixels."""
    from part_train.project import PartProject
    from part_train.export import export, make_split
    p = PartProject(job.area_dir)
    root = p.path("dataset", "yolo")
    if not os.path.isdir(os.path.join(root, "images", "val")):
        sp_file = p.path("dataset", "split.json")
        split = None
        if os.path.isfile(sp_file):
            with open(sp_file) as f:
                split = json.load(f)
        export(p, "yolo", split or make_split(p))

    def load(part, limit=None):
        files = sorted(glob.glob(os.path.join(root, "images", part, "*")))
        if limit and len(files) > limit:
            step = len(files) / float(limit)
            files = [files[int(i * step)] for i in range(limit)]
        out = []
        for f in files:
            img = cv2.imread(f)
            if img is None:
                continue
            h, w = img.shape[:2]
            lab = os.path.join(root, "labels", part, os.path.splitext(
                os.path.basename(f))[0] + ".txt")
            boxes, cls = [], []
            if os.path.isfile(lab):
                for ln in open(lab).read().split("\n"):
                    v = ln.split()
                    if len(v) < 5:
                        continue
                    c = int(float(v[0]))
                    nums = [float(x) for x in v[1:]]
                    if len(nums) == 4:
                        cx, cy, bw, bh = nums
                        x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
                        x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
                    else:                               # polygon
                        xs, ys = np.array(nums[0::2]) * w, \
                            np.array(nums[1::2]) * h
                        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), \
                            ys.max()
                    boxes.append([x1, y1, x2, y2])
                    cls.append(c)
            out.append((os.path.basename(f), img, {
                "boxes": np.asarray(boxes, np.float32).reshape(-1, 4),
                "labels": np.asarray(cls, np.int64)}))
        return out
    val = load("val", int(job.d.get("max_val", 80)))
    test = load("test")
    calib = load("train", 120)
    # INT8 calibration of Ultralytics models reads a dataset of the
    # model's own task (segment needs outlines, obb tilted boxes)
    yamls = {"detect": os.path.join(root, "data.yaml")}
    task = job.info.get("task", "detect")
    fmt = {"segment": "yolo-seg", "obb": "yolo-obb"}.get(task)
    if fmt and job.info.get("backend") == "ultralytics":
        y = p.path("dataset", fmt, "data.yaml")
        if not os.path.isfile(y):
            try:
                with open(p.path("dataset", "split.json")) as f:
                    export(p, fmt, json.load(f))
            except Exception as e:                      # noqa: BLE001
                log(f"{fmt} labels for INT8 calibration: {e}", "warn")
        yamls[task] = y
    return val, test, calib, yamls


# ============================================================ building
def _size_mb(path):
    if os.path.isdir(path):
        return sum(os.path.getsize(os.path.join(r, f))
                   for r, _d, fs in os.walk(path) for f in fs) / 1e6
    return os.path.getsize(path) / 1e6 if os.path.isfile(path) else 0.0


def _rel(job, path):
    return os.path.relpath(os.path.abspath(path), job.mdir)


class Builder:
    def __init__(self, job, calib, data_yaml, env):
        self.job = job
        self.info = job.info
        self.be = job.info.get("backend", "ultralytics")
        self.calib = calib
        self.data_yaml = data_yaml
        self.env = env
        self.nv = env["nvidia"]
        self._onnx = None

    def vdir(self, vid, clean=True):
        d = os.path.join(self.job.out, vid)
        if clean and os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)
        return d

    def build(self, vid):
        if vid == "pt":
            return {"variant": "pt"}, self.job.wpath
        if self.be == "ultralytics":
            return self._ultra(vid)
        return self._generic(vid)

    # ------------------------------------------------- Ultralytics
    def _ultra_model(self, src):
        from ultralytics import YOLO, RTDETR
        if str(self.info.get("family", "")).startswith("RT-DETR"):
            return RTDETR(src)
        task = {"segment": "segment", "obb": "obb"}.get(
            self.info.get("task"), "detect")
        return YOLO(src, task=task)

    def export_shape(self):
        """[h, w] network input: the region's own shape scaled so the long
        side = training size, rounded up to the stride (32).  Same as what
        the original sees (Ultralytics 'rect'), and a thin region needs far
        fewer pixels than a square."""
        import math
        imgsz = int(self.info.get("imgsz", 640))
        if str(self.info.get("family", "")).startswith("RT-DETR"):
            return [imgsz, imgsz]
        rs = self.info.get("region_size")
        if not rs and self.calib:
            h, w = self.calib[0][1].shape[:2]
            rs = [w, h]
        if not rs:
            return [imgsz, imgsz]
        w, h = float(rs[0]), float(rs[1])
        s = imgsz / max(w, h)
        return [max(32, int(math.ceil(h * s / 32.0)) * 32),
                max(32, int(math.ceil(w * s / 32.0)) * 32)]

    def _ultra(self, vid):
        d = self.vdir(vid)
        src = os.path.join(d, "model.pt")
        shutil.copy2(self.job.wpath, src)
        imgsz = self.export_shape()
        if vid == "onnx_int8":
            fp32 = self._ultra_onnx32(d, src, imgsz)
            q = os.path.join(d, "model_int8.onnx")
            head = None
            try:
                head = len(self._ultra_model(src).model.model) - 1
            except Exception:                           # noqa: BLE001
                pass
            from part_train.runtimes import letterbox_input
            self._ort_int8(fp32, q, lambda im: letterbox_input(im, imgsz),
                           exclude=(f"/model.{head}/" if head else None))
            _copy_onnx_meta(fp32, q)
            os.remove(fp32)
            os.remove(src)
            return ({"variant": vid, "path": _rel(self.job, q),
                     "engine": "ultralytics", "device": "cpu",
                     "imgsz": imgsz}, q)
        kw = dict(ULTRA_EXPORT[vid])
        if kw.get("int8"):
            kw["data"] = self.data_yaml.get(self.info.get("task"),
                                            self.data_yaml["detect"])
        if kw["format"] == "onnx":
            kw["simplify"] = _has("onnxslim")
        if kw["format"] == "engine":
            kw["workspace"] = 4
        out = self._ultra_model(src).export(imgsz=imgsz, verbose=False, **kw)
        out = str(out).rstrip("/")
        os.remove(src)
        dev = ("cuda:0" if vid in ("onnx_fp16", "trt_fp16", "trt_int8")
               or (vid == "onnx" and self.nv) else "cpu")
        return ({"variant": vid, "path": _rel(self.job, out),
                 "engine": "ultralytics", "device": dev, "imgsz": imgsz},
                out)

    def _ultra_onnx32(self, d, src, imgsz):
        out = self._ultra_model(src).export(format="onnx", imgsz=imgsz,
                                            simplify=_has("onnxslim"),
                                            verbose=False)
        return str(out)

    # ------------------------------------------- torchvision / RF-DETR
    def _onnx32(self):
        """FP32 ONNX of a torchvision / RF-DETR model (made once)."""
        if self._onnx and os.path.isfile(self._onnx[0]):
            return self._onnx
        d = self.vdir("_onnx_base")
        if self.be == "torchvision":
            import torch
            from part_train.runtimes import tv_load, tv_input
            m = tv_load(self.job.wpath, self.info)
            img = self.calib[0][1] if self.calib else np.zeros(
                (320, 320, 3), np.uint8)
            x = torch.from_numpy(tv_input(img))
            names = ["boxes", "labels", "scores"] + (
                ["masks"] if "mrcnn" in self.info["model_id"] else [])
            path = os.path.join(d, "model.onnx")
            torch.onnx.export(m, ([x],), path, opset_version=17,
                              input_names=["image"], output_names=names,
                              dynamic_axes={"image": {1: "h", 2: "w"}},
                              dynamo=False)
            res = None
        else:
            import rfdetr
            from part_train import zoo
            cls = getattr(rfdetr, zoo.BY_ID[self.info["model_id"]]["weights"])
            m = cls(pretrain_weights=self.job.wpath,
                    num_classes=len(self.info.get("classes") or [1]))
            path = str(m.export(output_dir=d, verbose=False))
            import onnxruntime as ort
            res = int(ort.InferenceSession(
                path, providers=["CPUExecutionProvider"]).get_inputs()[0]
                .shape[-1])
        self._onnx = (path, res)
        return self._onnx

    def _prep(self, res):
        from part_train.runtimes import tv_input, rf_input
        if self.be == "torchvision":
            return tv_input
        return lambda im: rf_input(im, res)

    def _generic(self, vid):
        base, res = self._onnx32()
        d = self.vdir(vid)
        rt = {"variant": vid, "res": res}
        if vid == "onnx":
            p = os.path.join(d, "model.onnx")
            shutil.copy2(base, p)
            rt.update(path=_rel(self.job, p), engine="ort",
                      prefer="cuda" if self.nv else None)
        elif vid == "onnx_fp16":
            import onnx
            from onnxconverter_common import float16
            p = os.path.join(d, "model_fp16.onnx")
            onnx.save(float16.convert_float_to_float16(
                onnx.load(base), keep_io_types=True), p)
            rt.update(path=_rel(self.job, p), engine="ort", prefer="cuda")
        elif vid == "onnx_int8":
            p = os.path.join(d, "model_int8.onnx")
            self._ort_int8(base, p, self._prep(res))
            rt.update(path=_rel(self.job, p), engine="ort")
        elif vid in ("ov", "ov_fp16", "ov_int8"):
            import openvino as ov
            m = ov.convert_model(base)
            if vid == "ov_int8":
                import nncf
                prep = self._prep(res)
                data = [prep(c[1]) for c in self.calib]
                m = nncf.quantize(m, nncf.Dataset(data),
                                  subset_size=min(300, len(data)))
            p = os.path.join(d, "model.xml")
            ov.save_model(m, p, compress_to_fp16=(vid == "ov_fp16"))
            rt.update(path=_rel(self.job, p), engine="ov")
        elif vid == "trt_fp16":
            p = os.path.join(d, "model.onnx")
            shutil.copy2(base, p)
            os.makedirs(os.path.join(d, "cache"), exist_ok=True)
            rt.update(path=_rel(self.job, p), engine="ort", prefer="tensorrt",
                      fp16=True, cache=_rel(self.job, os.path.join(d,
                                                                   "cache")))
        else:
            raise RuntimeError(f"{vid} is not offered for this model kind")
        return rt, os.path.join(self.job.mdir, rt["path"])

    # ----------------------------------------------- ONNX INT8 (ort)
    def _ort_int8(self, src, dst, prep, exclude=None):
        import onnx
        from onnxruntime.quantization import (
            CalibrationDataReader, QuantFormat, QuantType, quantize_static,
            CalibrationMethod)
        pre = src
        try:
            from onnxruntime.quantization.shape_inference import \
                quant_pre_process
            pre = dst + ".pre.onnx"
            quant_pre_process(src, pre, skip_symbolic_shape=True)
        except Exception as e:                          # noqa: BLE001
            log(f"pre-process skipped ({type(e).__name__})")
            pre = src
        name = onnx.load(pre, load_external_data=False).graph.input[0].name
        imgs = [c[1] for c in self.calib[:100]]

        class Reader(CalibrationDataReader):
            def __init__(self):
                self.it = iter(imgs)

            def get_next(self):
                im = next(self.it, None)
                return None if im is None else {name: prep(im)}
        nodes_ex = []
        if exclude:
            nodes_ex = [n.name for n in onnx.load(
                pre, load_external_data=False).graph.node
                if exclude in n.name]
        quantize_static(pre, dst, Reader(), quant_format=QuantFormat.QDQ,
                        per_channel=True, weight_type=QuantType.QInt8,
                        activation_type=QuantType.QUInt8,
                        calibrate_method=CalibrationMethod.MinMax,
                        nodes_to_exclude=nodes_ex)
        if pre != src and os.path.isfile(pre):
            os.remove(pre)


def _copy_onnx_meta(src, dst):
    """Ultralytics reads names / imgsz / task from the ONNX metadata."""
    import onnx
    a = onnx.load(src, load_external_data=False)
    b = onnx.load(dst)
    have = {p.key for p in b.metadata_props}
    for p in a.metadata_props:
        if p.key not in have:
            q = b.metadata_props.add()
            q.key, q.value = p.key, p.value
    onnx.save(b, dst)


def _has(mod):
    import importlib.util
    return importlib.util.find_spec(mod) is not None


# ============================================================ checking
def run_check(job, vid, runner, sets):
    """Predictions on every check picture + time per picture."""
    preds = {k: [] for k in sets}
    times = []
    n = sum(len(v) for v in sets.values())
    i, tlast = 0, 0.0
    for k, items in sets.items():
        for _name, img, _gt in items:
            if job.stop_wanted():
                raise Stopped()
            t0 = time.perf_counter()
            found = runner.predict(img, 0.001)
            times.append(time.perf_counter() - t0)
            preds[k].append({
                "boxes": np.asarray([f[2:6] for f in found],
                                    np.float32).reshape(-1, 4),
                "scores": np.asarray([f[1] for f in found], np.float32),
                "labels": np.asarray([f[0] for f in found], np.int64)})
            i += 1
            if time.time() - tlast > 0.7:
                tlast = time.time()
                emit("progress", variant=vid, i=i, n=n)
    warm = times[3:] if len(times) > 6 else times
    return preds, float(np.median(warm) * 1000) if warm else None


def main(path):
    job = Job(path)
    if os.path.isfile(job.stop_file):
        os.remove(job.stop_file)
    from part_train import deploy, metrics
    from part_train.runtimes import make_runner
    env = deploy.environment()
    val, test, calib, data_yaml = check_data(job)
    n_cls = len(job.info.get("classes") or [1])
    variants = [v for v in job.d.get("variants", []) if v in deploy.BY_ID]
    if "pt" not in variants:
        variants.insert(0, "pt")
    variants.sort(key=lambda v: [x["id"] for x in deploy.VARIANTS].index(v))
    emit("start", variants=variants, n_val=len(val), n_test=len(test),
         env=deploy.describe_env(env), model=job.info.get("name"))
    sets = {"val": val, "test": test}
    gts = {k: [g for _n, _i, g in v] for k, v in sets.items()}
    gts["all"] = gts["val"] + gts["test"]
    b = Builder(job, calib, data_yaml, env)
    max50 = float(job.d.get("max_drop50", 1.0))
    max5095 = float(job.d.get("max_drop5095", 2.0))
    results, base = {}, None
    report = {"model": job.info.get("name"), "created": time.strftime(
        "%Y-%m-%d %H:%M:%S"), "env": deploy.describe_env(env),
        "max_drop50": max50, "max_drop5095": max5095, "n_val": len(val),
        "n_test": len(test), "results": results}
    stopped = False
    for vid in variants:
        v = deploy.BY_ID[vid]
        res = {"id": vid, "name": v["name"], "prec": v["prec"],
               "fmt": v["fmt"]}
        ok, why = deploy.available(vid, job.info, env)
        if not ok:
            res.update(state="skipped", error=why)
            results[vid] = res
            emit("result", **res)
            continue
        try:
            emit("stage", variant=vid, text=f"Building {v['name']}...")
            t0 = time.time()
            rt, art = b.build(vid)
            res["build_s"] = round(time.time() - t0, 1)
            res["size_mb"] = round(_size_mb(
                os.path.dirname(art) if art.endswith(".xml") else art), 2)
            res["runtime"] = rt
            emit("stage", variant=vid, text=f"Checking {v['name']} on "
                 f"{len(val) + len(test)} pictures...")
            runner = make_runner(job.info, job.mdir, rt)
            res["device"] = getattr(runner, "dev", "")
            preds, ms = run_check(job, vid, runner, sets)
            res["ms"] = round(ms, 2) if ms else None
            preds["all"] = preds["val"] + preds["test"]
            for k in ("val", "test", "all"):
                if gts[k]:
                    mm = metrics.evaluate(preds[k], gts[k], n_cls)
                    res[k] = {kk: mm[kk] for kk in ("mAP50", "mAP50-95")}
            src = "test" if sum(len(g["labels"]) for g in gts["test"]) \
                >= 5 else "all"
            res["cutoff"] = metrics.best_cutoff(preds[src], gts[src])
            res["cutoff"]["on"] = "the real test shots" if src == "test" \
                else "all check pictures"
            res["state"] = "ok"
            del runner
        except Stopped:
            res.update(state="stopped", error="stopped by you")
            results[vid] = res
            emit("result", **res)
            stopped = True
            break
        except Exception as e:                          # noqa: BLE001
            msg = f"{type(e).__name__}: {e}"
            log(traceback.format_exc(), "debug")
            if "out of memory" in msg.lower():
                msg = "not enough GPU memory to build it: " + msg[:200]
            elif v["prec"] == "INT8":
                msg = ("INT8 is not possible for this network here - use "
                       "FP16 / FP32.  (" + msg[:250] + ")")
            res.update(state="failed", error=msg[:400])
            results[vid] = res
            emit("result", **res)
            continue
        if vid == "pt":
            base = res
        if base and res.get("all") and base.get("all"):
            res["drop50"] = round(100 * (base["all"]["mAP50"]
                                         - res["all"]["mAP50"]), 2)
            res["drop5095"] = round(100 * (base["all"]["mAP50-95"]
                                           - res["all"]["mAP50-95"]), 2)
            res["speedup"] = (round(base["ms"] / res["ms"], 2)
                              if base.get("ms") and res.get("ms") else None)
            res["verdict"] = ("ok" if res["drop50"] <= max50 and
                              res["drop5095"] <= max5095 else "loss")
        results[vid] = res
        emit("result", **res)
        with open(os.path.join(job.out, "report.json"), "w") as f:
            json.dump(report, f, indent=2, default=float)
    good = [r for r in results.values() if r.get("state") == "ok"
            and r.get("verdict", "ok") == "ok" and r.get("ms")]
    best = min(good, key=lambda r: r["ms"])["id"] if good else None
    report["best"] = best
    report["stopped"] = stopped
    with open(os.path.join(job.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=float)
    shutil.rmtree(os.path.join(job.out, "_onnx_base"), ignore_errors=True)
    emit("done", best=best, stopped=stopped)


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception as e:                              # noqa: BLE001
        log(traceback.format_exc(), "debug")
        emit("failed", error=f"{type(e).__name__}: {e}")
        sys.exit(1)
