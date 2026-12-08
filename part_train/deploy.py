"""
deploy.py  -  which faster versions of a trained model this PC can make.

A version ("variant") = file format + number precision:

    pt          original PyTorch weights            (always)
    onnx        ONNX FP32       onnxruntime, any PC
    onnx_fp16   ONNX FP16       NVIDIA GPU (CUDA)
    onnx_int8   ONNX INT8       CPU, calibrated on your pictures
    ov          OpenVINO FP32   Intel CPU / GPU / NPU
    ov_fp16     OpenVINO FP16   smaller file; fast on Intel GPU
    ov_int8     OpenVINO INT8   fastest on Intel CPU (NNCF calibration)
    trt_fp16    TensorRT FP16   NVIDIA - the fastest there
    trt_int8    TensorRT INT8   NVIDIA, calibrated (Ultralytics models)

TensorRT engines only run on the GPU type and TensorRT version they were
built with, so they are always built on the PC that uses them.
"""
import importlib.util
import json
import os

VARIANTS = [
    {"id": "pt", "name": "Original (PyTorch)", "fmt": "pt", "prec": "FP32"},
    {"id": "onnx", "name": "ONNX FP32", "fmt": "onnx", "prec": "FP32"},
    {"id": "onnx_fp16", "name": "ONNX FP16", "fmt": "onnx", "prec": "FP16"},
    {"id": "onnx_int8", "name": "ONNX INT8", "fmt": "onnx", "prec": "INT8"},
    {"id": "ov", "name": "OpenVINO FP32", "fmt": "openvino", "prec": "FP32"},
    {"id": "ov_fp16", "name": "OpenVINO FP16", "fmt": "openvino",
     "prec": "FP16"},
    {"id": "ov_int8", "name": "OpenVINO INT8", "fmt": "openvino",
     "prec": "INT8"},
    {"id": "trt_fp16", "name": "TensorRT FP16", "fmt": "tensorrt",
     "prec": "FP16"},
    {"id": "trt_int8", "name": "TensorRT INT8", "fmt": "tensorrt",
     "prec": "INT8"},
]
BY_ID = {v["id"]: v for v in VARIANTS}

HELP = {
    "pt": "The trained weights as they are. Reference for the accuracy "
          "check.",
    "onnx": "Runs on any PC with onnxruntime. Usually a bit faster than "
            "PyTorch on CPU; same accuracy.",
    "onnx_fp16": "Half-size numbers on an NVIDIA GPU: about 2x faster than "
                 "FP32, accuracy nearly the same.",
    "onnx_int8": "8-bit numbers on the CPU, calibrated with your pictures. "
                 "Faster and 4x smaller; the check shows whether it still "
                 "finds the parts as well.",
    "ov": "Intel's runtime: usually the fastest choice on an Intel CPU.",
    "ov_fp16": "Smaller file; fast on Intel integrated GPUs and NPUs.",
    "ov_int8": "8-bit OpenVINO calibrated with your pictures: the fastest "
               "on Intel CPUs. The check shows the accuracy loss.",
    "trt_fp16": "NVIDIA TensorRT, FP16: the fastest on NVIDIA GPUs with "
                "almost no accuracy loss. Built for THIS GPU.",
    "trt_int8": "TensorRT 8-bit, calibrated: even faster on NVIDIA, small "
                "accuracy loss possible. Built for THIS GPU.",
}

INSTALL = ("python install_training.py --deploy   (onnx, onnxruntime, "
           "openvino, nncf, onnxconverter-common; TensorRT on NVIDIA PCs)")


def _has(mod):
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def environment():
    """What this PC has for running models."""
    env = {"nvidia": False, "gpu": "", "ort": [], "ov": [], "trt": False,
           "onnx": _has("onnx"), "nncf": _has("nncf"),
           "fp16conv": _has("onnxconverter_common")}
    try:
        import torch
        if torch.cuda.is_available():
            env["nvidia"] = True
            env["gpu"] = torch.cuda.get_device_name(0)
    except Exception:                                   # noqa: BLE001
        pass
    try:
        import onnxruntime as ort
        env["ort"] = ort.get_available_providers()
    except Exception:                                   # noqa: BLE001
        pass
    try:
        import openvino as ov
        env["ov"] = list(ov.Core().available_devices)
    except Exception:                                   # noqa: BLE001
        pass
    env["trt"] = _has("tensorrt")
    return env


def available(vid, info, env):
    """(ok, reason) - can this PC build AND run the version?"""
    be = info.get("backend", "ultralytics")
    ultra = be == "ultralytics"
    if vid == "pt":
        return True, ""
    if not env["onnx"]:
        return False, "needs the onnx package - " + INSTALL
    if vid.startswith("onnx"):
        if not env["ort"]:
            return False, "needs onnxruntime - " + INSTALL
        if vid == "onnx_fp16":
            if not env["nvidia"] or "CUDAExecutionProvider" not in env["ort"]:
                return False, ("FP16 is only faster on an NVIDIA GPU "
                               "(with onnxruntime-gpu)")
            if not ultra and not env["fp16conv"]:
                return False, "needs onnxconverter-common - " + INSTALL
        if vid == "onnx_int8" and be == "torchvision":
            return False, ("torchvision networks do not quantize well in "
                           "ONNX - use OpenVINO INT8")
        return True, ""
    if vid.startswith("ov"):
        if not env["ov"]:
            return False, "needs openvino - " + INSTALL
        if vid == "ov_int8" and not env["nncf"]:
            return False, "needs nncf - " + INSTALL
        return True, ""
    if vid.startswith("trt"):
        if not env["nvidia"]:
            return False, "TensorRT needs an NVIDIA GPU"
        if ultra:
            if not env["trt"]:
                return False, "needs TensorRT - " + INSTALL
            return True, ""
        if "TensorrtExecutionProvider" not in env["ort"]:
            return False, ("needs onnxruntime-gpu with TensorRT for this "
                           "model kind")
        if vid == "trt_int8":
            return False, ("TensorRT INT8 is offered for Ultralytics models; "
                           "use TensorRT FP16")
        return True, ""
    return False, "unknown version"


def suggested(info, env):
    """Versions ticked by default for this PC."""
    out = ["pt"]
    if env["nvidia"]:
        out += ["trt_fp16", "trt_int8", "onnx_fp16"]
    else:
        out += ["onnx", "ov", "ov_int8"]
        if info.get("backend") == "ultralytics":
            out.append("onnx_int8")
    return [v for v in out if available(v, info, env)[0]]


def describe_env(env):
    parts = []
    parts.append(f"NVIDIA GPU: {env['gpu']}" if env["nvidia"] else
                 "No NVIDIA GPU")
    parts.append("onnxruntime: " + (", ".join(
        p.replace("ExecutionProvider", "") for p in env["ort"])
        if env["ort"] else "not installed"))
    parts.append("OpenVINO: " + (", ".join(env["ov"]) if env["ov"] else
                                 "not installed"))
    if env["nvidia"]:
        parts.append("TensorRT: " + ("yes" if env["trt"] else
                                     "not installed"))
    return "\n".join(parts)


def report_path(area_dir):
    from .infer import model_dir
    return os.path.join(model_dir(area_dir), "deploy", "report.json")


def load_report(area_dir):
    try:
        with open(report_path(area_dir)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def use_variant(area_dir, result, conf):
    """Make the scene use this version and score cutoff (model.json)."""
    from .infer import model_dir, forget
    p = os.path.join(model_dir(area_dir), "model.json")
    with open(p) as f:
        info = json.load(f)
    if result is None or result["id"] == "pt":
        info.pop("runtime", None)
    else:
        rt = dict(result["runtime"])
        rt["name"] = result["name"]
        info["runtime"] = rt
    info["conf"] = round(float(conf), 3)
    info["runtime_check"] = None if result is None else {
        k: result.get(k) for k in ("id", "name", "ms", "size_mb", "all",
                                   "test", "drop50", "drop5095")}
    with open(p, "w") as f:
        json.dump(info, f, indent=2, default=float)
    forget(area_dir)
    return info
