"""
onnx_engine.py  -  the trained model as ONE file (model.onnx), run by
onnxruntime.  No PyTorch and no defect_weights needed to use it.
"""
import json
import os

import numpy as np

from . import engine_base as eb

FILE = "model.onnx"


def providers():
    import onnxruntime as ort
    return [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
            if p in ort.get_available_providers()]


def export(eng, folder):
    """Engine -> <folder>/model.onnx  (checked by the caller)"""
    import warnings
    import torch
    from .nets import normalise

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.parts = torch.nn.ModuleList(eng.modules())

        def forward(self, rgb):
            return eng.graph(normalise(rgb))
    ae = getattr(eng, "ae", None)
    if getattr(ae, "smooth", False):
        raise RuntimeError("this model is from an older version - train it "
                           "again to get an ONNX file")
    s = eng.cfg["img"] + 2 * eb.RIM
    path = os.path.join(folder, FILE)
    kw = {"input_names": ["rgb"], "output_names": ["map"],
          "opset_version": 17}
    x = torch.zeros(1, 3, s, s, device=eng.device)
    x[:] = torch.rand(1, 3, s, s) * 255
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore")
        try:
            torch.onnx.export(Net().eval(), (x,), path + ".tmp",
                              dynamo=False, **kw)
        except TypeError:                     # PyTorch before 2.5
            torch.onnx.export(Net().eval(), (x,), path + ".tmp", **kw)
    os.replace(path + ".tmp", path)
    return path


class OnnxEngine(eb.Engine):
    """Same calls as every engine, only for checking."""

    def __init__(self, folder, spec=None):
        """spec: a version made in 'Make fast' (convert.py)"""
        import onnxruntime as ort
        spec = spec or {}
        with open(os.path.join(folder, "engine.json")) as f:
            self.meta = json.load(f)
        self.kind, self.level = self.meta["kind"], self.meta["level"]
        self.cfg, self.threshold = self.meta["cfg"], self.meta["threshold"]
        self.scale = float(spec.get("scale") or 1.0)
        path = os.path.join(folder, spec.get("path") or FILE)
        self.ov = None
        if spec.get("engine") == "ov":
            os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"
            import openvino as ov
            core = ov.Core()
            gpu = any(d.startswith("GPU") for d in core.available_devices)
            self.ov = core.compile_model(path, "GPU" if gpu else "CPU",
                                         {
                "PERFORMANCE_HINT": "LATENCY",
                # never the automatic low precision: distances need it exact
                "INFERENCE_PRECISION_HINT": "f32"})
            self.device = "intel gpu" if gpu else "cpu"
            return
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.add_session_config_entry("session.set_denormal_as_zero", "1")
        pr = providers()
        if spec.get("prefer") == "cpu":
            pr = ["CPUExecutionProvider"]
        elif spec.get("prefer") == "tensorrt":
            cache = os.path.join(os.path.dirname(path), "cache")
            os.makedirs(cache, exist_ok=True)
            pr = [("TensorrtExecutionProvider", {
                "trt_fp16_enable": True, "trt_engine_cache_enable": True,
                "trt_engine_cache_path": cache})] + pr
        self.s = ort.InferenceSession(path, so, providers=pr)
        self.device = "cpu" if self.s.get_providers()[0].startswith(
            "CPU") else "cuda"
        if spec.get("prefer") == "tensorrt" and not \
                self.s.get_providers()[0].startswith("Tensorrt"):
            raise RuntimeError("TensorRT did not start on this PC")

    def _maps(self, images):
        x = eb.prepare(images, self.cfg["img"]).transpose(0, 3, 1, 2)
        out = []
        for p in x:
            p = p[None].astype(np.float32)
            m = self.ov(p)[0] if self.ov is not None else \
                self.s.run(None, {"rgb": p})[0]
            out.append(np.asarray(m[0], np.float32) / self.scale)
        return out
