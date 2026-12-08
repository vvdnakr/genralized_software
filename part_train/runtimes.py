"""
runtimes.py  -  run a Part Train model in any of its forms.

    PyTorch weights        (Ultralytics .pt, torchvision .pt, RF-DETR .pth)
    Ultralytics exports    (.onnx, *_openvino_model/, .engine) - run by
                           Ultralytics itself, same pre/post-processing
    torchvision / RF-DETR  .onnx run by onnxruntime (CPU, CUDA, TensorRT)
                           or OpenVINO .xml

Every runner has predict(bgr, conf) -> list of
    (cls, score, x1, y1, x2, y2, poly or None, angle_ccw_deg)
in picture pixels, cls counted from 0 in the area's part names.
"""
import os

import cv2
import numpy as np

IMNET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], np.float32)


# ------------------------------------------------------------ devices
def torch_device():
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) and \
                torch.backends.mps.is_available():
            return "mps"
    except Exception:                                   # noqa: BLE001
        pass
    return "cpu"


def ort_providers(prefer=None, cache_dir=None, fp16=False):
    """onnxruntime providers: TensorRT / CUDA when there and wanted."""
    import onnxruntime as ort
    have = ort.get_available_providers()
    out = []
    if prefer == "tensorrt" and "TensorrtExecutionProvider" in have:
        opt = {"trt_fp16_enable": bool(fp16)}
        if cache_dir:
            opt.update(trt_engine_cache_enable=True,
                       trt_engine_cache_path=cache_dir)
        out.append(("TensorrtExecutionProvider", opt))
    if prefer in ("cuda", "tensorrt") and "CUDAExecutionProvider" in have:
        out.append("CUDAExecutionProvider")
    out.append("CPUExecutionProvider")
    return out


def ov_device():
    try:
        import openvino as ov
        devs = ov.Core().available_devices
        return "GPU" if any(d.startswith("GPU") for d in devs) else "CPU"
    except Exception:                                   # noqa: BLE001
        return "CPU"


class Exec:
    """One ONNX or OpenVINO network: run(array) -> list of outputs."""

    def __init__(self, path, engine="ort", prefer=None, cache_dir=None,
                 fp16=False, device=None):
        self.engine = engine
        if engine == "ov":
            import openvino as ov
            core = ov.Core()
            self.dev = device or ov_device()
            self.cm = core.compile_model(core.read_model(path), self.dev)
            self.req = self.cm.create_infer_request()
            self.outs = list(self.cm.outputs)
            shp = self.cm.inputs[0].get_partial_shape()
            self.in_shape = [d.get_length() if d.is_static else None
                             for d in shp]
        else:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.log_severity_level = 3
            self.s = ort.InferenceSession(
                path, so, providers=ort_providers(prefer, cache_dir, fp16))
            self.inp = self.s.get_inputs()[0]
            self.dev = self.s.get_providers()[0].replace(
                "ExecutionProvider", "")
            self.in_shape = [d if isinstance(d, int) else None
                             for d in self.inp.shape]
            self.half = "float16" in self.inp.type

    def run(self, x):
        if self.engine == "ov":
            r = self.req.infer({0: x})
            return [np.asarray(r[o]) for o in self.outs]
        if self.half:
            x = x.astype(np.float16)
        return [np.asarray(o) for o in self.s.run(None, {self.inp.name: x})]


def _poly_from_mask(m8):
    cs, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea).reshape(-1, 2)
    return c.astype(float).tolist() if len(c) >= 3 else None


# ------------------------------------------------------- preprocessing
def tv_input(img):
    """torchvision networks: RGB float 0..1, (3, H, W)."""
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1), np.float32) / 255.0


def rf_input(img, res):
    """RF-DETR: squashed to res x res, ImageNet-normalised, (1,3,res,res)."""
    rgb = cv2.cvtColor(cv2.resize(img, (res, res),
                                  interpolation=cv2.INTER_LINEAR),
                       cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (rgb - IMNET_MEAN) / IMNET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], np.float32)


def letterbox_input(img, size):
    """Ultralytics-style: keep aspect, pad grey to size (int = square, or
    [h, w]), RGB 0..1, (1,3,H,W).  Used for INT8 calibration."""
    th, tw = (size, size) if isinstance(size, int) else (int(size[0]),
                                                          int(size[1]))
    h, w = img.shape[:2]
    s = min(th / h, tw / w)
    nh, nw = int(round(h * s)), int(round(w * s))
    out = np.full((th, tw, 3), 114, np.uint8)
    top, left = (th - nh) // 2, (tw - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(
        img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


# ============================================================ runners
class UltraRunner:
    """Ultralytics .pt and every Ultralytics export."""

    def __init__(self, path, info, device=None, imgsz=None):
        from ultralytics import YOLO, RTDETR
        fam = str(info.get("family", ""))
        task = {"segment": "segment", "obb": "obb"}.get(
            info.get("task"), "detect")
        if fam.startswith("RT-DETR") and path.endswith(".pt"):
            self.m = RTDETR(path)
        else:
            self.m = YOLO(path, task=task)
        self.imgsz = (list(imgsz) if isinstance(imgsz, (list, tuple))
                      else int(imgsz or info.get("imgsz", 640)))
        self.dev = device or torch_device()
        if path.endswith(".engine"):
            self.dev = "cuda:0"
        elif not path.endswith(".pt") and self.dev == "mps":
            self.dev = "cpu"
        self.half = False

    def predict(self, img, conf):
        r = self.m.predict(img, conf=conf, imgsz=self.imgsz, device=self.dev,
                           verbose=False, max_det=300)[0]
        out = []
        if getattr(r, "obb", None) is not None and len(r.obb):
            for k in range(len(r.obb)):
                pts = r.obb.xyxyxyxy[k].cpu().numpy().reshape(4, 2)
                x1, y1 = pts.min(0)
                x2, y2 = pts.max(0)
                ang = float(np.degrees(r.obb.xywhr[k, 4].item()))
                out.append((int(r.obb.cls[k]), float(r.obb.conf[k]),
                            float(x1), float(y1), float(x2), float(y2),
                            pts.tolist(), -ang))
            return out
        if r.boxes is None:
            return out
        polys = r.masks.xy if getattr(r, "masks", None) is not None else None
        for k in range(len(r.boxes)):
            x1, y1, x2, y2 = r.boxes.xyxy[k].cpu().numpy().tolist()
            poly = (polys[k].tolist() if polys is not None
                    and len(polys[k]) >= 3 else None)
            out.append((int(r.boxes.cls[k]), float(r.boxes.conf[k]),
                        x1, y1, x2, y2, poly, 0.0))
        return out


def tv_load(path, info):
    """torchvision model from its training checkpoint."""
    import torch
    from .train_worker import _tv_build_plain
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck.get("meta", {})
    m = _tv_build_plain(info["model_id"],
                        len(meta.get("classes") or info["classes"]),
                        meta.get("min_size", 640), meta.get("max_size", 640))
    m.load_state_dict(ck["model"])
    return m.eval()


class TVTorchRunner:
    def __init__(self, path, info, device=None):
        import torch
        self.torch = torch
        dev = device or torch_device()
        self.dev = "cpu" if dev == "mps" else dev
        self.m = tv_load(path, info).to(self.dev)

    def predict(self, img, conf):
        t = self.torch
        x = t.from_numpy(tv_input(img)).to(self.dev)
        with t.no_grad():
            d = self.m([x])[0]
        return _tv_out([d[k].cpu().numpy() for k in
                        ("boxes", "labels", "scores")]
                       + ([d["masks"].cpu().numpy()] if "masks" in d else []),
                       conf)


def _tv_out(o, conf):
    boxes, labels, scores = o[0], o[1], o[2]
    masks = o[3] if len(o) > 3 else None
    out = []
    for k in range(len(boxes)):
        s = float(scores[k])
        if s < conf:
            continue
        x1, y1, x2, y2 = [float(v) for v in boxes[k]]
        poly = None
        if masks is not None:
            poly = _poly_from_mask((masks[k, 0] > 0.5).astype(np.uint8))
        out.append((int(labels[k]) - 1, s, x1, y1, x2, y2, poly, 0.0))
    return out


class TVExecRunner:
    """torchvision network exported to ONNX (input (3,H,W) 0..1)."""

    def __init__(self, ex):
        self.ex = ex
        self.dev = ex.dev

    def predict(self, img, conf):
        return _tv_out(self.ex.run(tv_input(img)), conf)


class RFTorchRunner:
    def __init__(self, path, info, device=None):
        import rfdetr
        from . import zoo
        cls = getattr(rfdetr, zoo.BY_ID[info["model_id"]]["weights"])
        self.m = cls(pretrain_weights=path,
                     num_classes=len(info.get("classes") or [1]))
        self.dev = torch_device()

    def predict(self, img, conf):
        from PIL import Image
        d = self.m.predict(Image.fromarray(cv2.cvtColor(img,
                                                        cv2.COLOR_BGR2RGB)),
                           threshold=conf)
        out = []
        mk = getattr(d, "mask", None)
        for k in range(len(d.xyxy)):
            if int(d.class_id[k]) < 1:          # slot 0 = not one of ours
                continue
            x1, y1, x2, y2 = [float(v) for v in d.xyxy[k]]
            poly = None
            if mk is not None:
                poly = _poly_from_mask(np.asarray(mk[k]).astype(np.uint8))
            out.append((int(d.class_id[k]) - 1, float(d.confidence[k]),
                        x1, y1, x2, y2, poly, 0.0))
        return out


class RFExecRunner:
    """RF-DETR exported to ONNX: dets (1,Q,4) cxcywh 0..1, labels (1,Q,C)
    logits (class 0 = not one of ours), optional masks (1,Q,h,w)."""

    def __init__(self, ex, res, top=300):
        self.ex = ex
        self.res = int(res)
        self.top = top
        self.dev = ex.dev

    def predict(self, img, conf):
        H, W = img.shape[:2]
        o = self.ex.run(rf_input(img, self.res))
        dets, logits = o[0][0], o[1][0]
        masks = o[2][0] if len(o) > 2 and o[2].ndim == 4 else None
        prob = 1.0 / (1.0 + np.exp(-logits.astype(np.float32)))
        prob[:, 0] = 0.0                       # slot 0 = not one of ours
        Q, C = prob.shape
        flat = prob.reshape(-1)
        k = min(self.top, flat.size)
        idx = np.argpartition(-flat, k - 1)[:k]
        idx = idx[np.argsort(-flat[idx])]
        out = []
        for i in idx:
            s = float(flat[i])
            if s < conf:
                break
            q, c = divmod(int(i), C)
            if c == 0:
                continue
            cx, cy, w, h = dets[q].astype(np.float64)
            x1, y1 = (cx - w / 2) * W, (cy - h / 2) * H
            x2, y2 = (cx + w / 2) * W, (cy + h / 2) * H
            poly = None
            if masks is not None:
                m = cv2.resize(masks[q].astype(np.float32), (W, H))
                poly = _poly_from_mask((m > 0).astype(np.uint8))
            out.append((c - 1, s, max(0.0, x1), max(0.0, y1),
                        min(float(W), x2), min(float(H), y2), poly, 0.0))
        return out


# ============================================================ factory
def make_runner(info, mdir, runtime=None):
    """Runner for model.json `info` in model folder `mdir`.
    runtime = {"variant", "path", "engine", "prefer", "fp16", "res"} or
    None for the original PyTorch weights."""
    backend = info.get("backend", "ultralytics")
    if not runtime or runtime.get("variant", "pt") == "pt":
        path = os.path.join(mdir, info.get("weights", "best.pt"))
        if backend == "ultralytics":
            return UltraRunner(path, info)
        if backend == "torchvision":
            return TVTorchRunner(path, info)
        if backend == "rfdetr":
            return RFTorchRunner(path, info)
        raise RuntimeError(f"unknown model kind {backend}")
    path = os.path.join(mdir, runtime["path"])
    if not os.path.exists(path):
        raise RuntimeError(f"file missing: {path}")
    if runtime.get("engine") == "ultralytics":
        return UltraRunner(path, info, device=runtime.get("device"),
                           imgsz=runtime.get("imgsz"))
    ex = Exec(path, runtime.get("engine", "ort"), runtime.get("prefer"),
              cache_dir=(os.path.join(mdir, runtime["cache"])
                         if runtime.get("cache") else None),
              fp16=bool(runtime.get("fp16")))
    if backend == "torchvision":
        return TVExecRunner(ex)
    if backend == "rfdetr":
        return RFExecRunner(ex, runtime.get("res") or info.get("imgsz"))
    raise RuntimeError(f"no runner for {backend} / {runtime}")
