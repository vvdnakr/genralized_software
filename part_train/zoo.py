"""
zoo.py  -  the models Part Train can train, from lightest to heaviest.

Every entry: family, task (detect | segment | obb), size, parameters (M),
GFLOPs, published accuracy (COCO mAP50-95; OBB: DOTA mAP50), published speed
where known (CPU ONNX ms / T4 TensorRT ms at the model's standard size),
license, which trainer runs it (backend) and which label format it needs.

The published accuracy says how CAPABLE a model is on a big general data set,
not how well it will find YOUR part - for one part on a fixed station even
the smallest models usually reach very high scores.

Sources: Ultralytics docs (YOLO26, YOLO11, YOLO12, YOLOv8, RT-DETR),
RF-DETR README (roboflow/rf-detr), torchvision model metadata.
"""
import importlib.util
import os

WEIGHTS_DIR = os.path.join("models", "part_train_weights")

TASKS = {"detect": "Boxes (detection)",
         "segment": "Outlines (segmentation)",
         "obb": "Turned boxes (rotated detection)"}
FMT_OF_TASK = {"detect": "yolo", "segment": "yolo-seg", "obb": "yolo-obb"}
SIZES = "ntsmblcex"

_AGPL = "AGPL-3.0 (free; open your code or buy an Ultralytics licence " \
        "to sell it closed)"
_APACHE = "Apache-2.0 (free, also commercial)"
_BSD = "BSD-3 (free, also commercial)"
_PML = "PML-1.0 (Roboflow licence - check before commercial use)"


def _u(family, prefix, task, rows, note="", mem=1.0):
    """Ultralytics rows: (size, params, gflops, map, mask_map, cpu, gpu)."""
    suf = {"detect": "", "segment": "-seg", "obb": "-obb"}[task]
    out = []
    for size, par, gfl, mp, mmp, cpu, gpu in rows:
        out.append({
            "id": f"{prefix}{size}{suf}", "family": family, "task": task,
            "size": size, "name": f"{family} {size.upper()}" +
            {"detect": "", "segment": " seg", "obb": " obb"}[task],
            "params": par, "gflops": gfl, "map": mp, "mask_map": mmp,
            "cpu_ms": cpu, "gpu_ms": gpu, "license": _AGPL,
            "backend": "ultralytics",
            "weights": f"{prefix}{size}{'u' if prefix == 'yolov5' else ''}"
                       f"{suf}.pt",
            "fmt": FMT_OF_TASK[task], "stride": 32, "note": note,
            "mem_factor": mem, "package": "ultralytics",
            "imgsz_std": 1024 if task == "obb" else 640})
    return out


CATALOG = []
# ---------------------------------------------------------------- YOLO26
CATALOG += _u("YOLO26", "yolo26", "detect", [
    ("n", 2.4, 5.5, 40.9, None, 38.9, 1.7),
    ("s", 9.5, 20.9, 48.6, None, 87.2, 2.5),
    ("m", 20.4, 68.4, 53.1, None, 220.0, 4.7),
    ("l", 24.8, 86.8, 55.0, None, 286.2, 6.2),
    ("x", 55.7, 194.4, 57.5, None, 525.8, 11.8)],
    "Newest Ultralytics model; no NMS step needed - fast on CPU and edge.")
CATALOG += _u("YOLO26", "yolo26", "segment", [
    ("n", 2.7, 9.3, 39.6, 33.9, 53.3, 2.1),
    ("s", 10.4, 34.5, 47.3, 40.0, 118.4, 3.3),
    ("m", 23.6, 121.7, 52.5, 44.1, 328.2, 6.7),
    ("l", 28.0, 140.1, 54.4, 45.5, 387.0, 8.0),
    ("x", 62.8, 314.0, 56.5, 47.0, 787.0, 16.4)])
CATALOG += _u("YOLO26", "yolo26", "obb", [
    ("n", 2.4, 14.8, 78.9, None, 97.7, 2.8),
    ("s", 9.8, 56.7, 80.9, None, 218.0, 4.9),
    ("m", 21.2, 184.9, 81.0, None, 579.2, 10.2),
    ("l", 25.6, 232.4, 81.6, None, 735.6, 13.0),
    ("x", 57.6, 520.1, 81.7, None, 1485.7, 30.5)])
# ---------------------------------------------------------------- YOLO11
CATALOG += _u("YOLO11", "yolo11", "detect", [
    ("n", 2.6, 6.5, 39.5, None, 56.1, 1.5),
    ("s", 9.4, 21.5, 47.0, None, 90.0, 2.5),
    ("m", 20.1, 68.0, 51.5, None, 183.2, 4.7),
    ("l", 25.3, 86.9, 53.4, None, 238.6, 6.2),
    ("x", 56.9, 194.9, 54.7, None, 462.8, 11.3)],
    "Proven, widely used; very good speed / accuracy balance.")
CATALOG += _u("YOLO11", "yolo11", "segment", [
    ("n", 2.9, 10.4, 38.9, 32.0, 65.9, 1.8),
    ("s", 10.1, 35.5, 46.6, 37.8, 117.6, 2.9),
    ("m", 22.4, 123.3, 51.5, 41.5, 281.6, 6.3),
    ("l", 27.6, 142.2, 53.4, 42.9, 344.2, 7.8),
    ("x", 62.1, 319.0, 54.7, 43.8, 664.5, 15.8)])
CATALOG += _u("YOLO11", "yolo11", "obb", [
    ("n", 2.7, 17.2, 78.4, None, 117.6, 4.4),
    ("s", 9.7, 57.5, 79.5, None, 219.4, 5.1),
    ("m", 20.9, 183.5, 80.9, None, 562.8, 10.1),
    ("l", 26.2, 232.0, 81.0, None, 712.5, 13.5),
    ("x", 58.8, 520.2, 81.3, None, 1408.6, 28.6)])
# ---------------------------------------------------------------- YOLO12
CATALOG += _u("YOLO12", "yolo12", "detect", [
    ("n", 2.6, 6.5, 40.6, None, None, 1.6),
    ("s", 9.3, 21.4, 48.0, None, None, 2.6),
    ("m", 20.2, 67.5, 52.5, None, None, 4.9),
    ("l", 26.4, 88.9, 53.7, None, None, 6.8),
    ("x", 59.1, 199.0, 55.2, None, None, 11.8)],
    "Attention-based YOLO; needs more GPU memory, slower on CPU.", mem=1.3)
# ---------------------------------------------------------------- YOLOv10/9
CATALOG += _u("YOLOv10", "yolov10", "detect", [
    ("n", 2.3, 6.7, 38.5, None, None, 1.8),
    ("s", 7.2, 21.6, 46.3, None, None, 2.5),
    ("m", 15.4, 59.1, 51.1, None, None, 4.7),
    ("b", 19.1, 92.0, 52.5, None, None, 5.7),
    ("l", 24.4, 120.3, 53.2, None, None, 7.3),
    ("x", 29.5, 160.4, 54.4, None, None, 10.7)],
    "Tsinghua YOLO without the NMS step: small and fast.")
CATALOG += _u("YOLOv9", "yolov9", "detect", [
    ("t", 2.0, 7.7, 38.3, None, None, None),
    ("s", 7.1, 26.4, 46.8, None, None, None),
    ("m", 20.0, 76.3, 51.4, None, None, None),
    ("c", 25.3, 102.1, 53.0, None, None, None),
    ("e", 57.3, 189.0, 55.6, None, None, None)],
    "YOLOv9 (programmable gradient information): very few parameters "
    "for its accuracy.")
CATALOG += _u("YOLOv5u", "yolov5", "detect", [
    ("n", 2.6, 7.7, 34.3, None, 73.6, 1.1),
    ("s", 9.1, 24.0, 43.0, None, 120.7, 1.3),
    ("m", 25.1, 64.2, 49.0, None, 233.9, 2.0),
    ("l", 53.2, 135.0, 52.2, None, 408.4, 2.7),
    ("x", 97.2, 246.4, 53.2, None, 763.2, 3.8)],
    "The classic YOLOv5, updated by Ultralytics (anchor-free head).")
# ---------------------------------------------------------------- YOLOv8
CATALOG += _u("YOLOv8", "yolov8", "detect", [
    ("n", 3.2, 8.7, 37.3, None, 80.4, None),
    ("s", 11.2, 28.6, 44.9, None, 128.4, None),
    ("m", 25.9, 78.9, 50.2, None, 234.7, None),
    ("l", 43.7, 165.2, 52.9, None, 375.2, None),
    ("x", 68.2, 257.8, 53.9, None, 479.1, None)],
    "Older and very stable; most tutorials and tools support it.")
CATALOG += _u("YOLOv8", "yolov8", "segment", [
    ("n", 3.4, 12.6, 36.7, 30.5, 96.1, None),
    ("s", 11.8, 42.6, 44.6, 36.8, 155.7, None),
    ("m", 27.3, 110.2, 49.9, 40.8, 317.0, None),
    ("l", 46.0, 220.5, 52.3, 42.6, 572.4, None),
    ("x", 71.8, 344.1, 53.4, 43.4, 712.1, None)])
CATALOG += _u("YOLOv8", "yolov8", "obb", [
    ("n", 3.1, 23.3, 78.0, None, 204.8, None),
    ("s", 11.4, 76.3, 79.5, None, 424.9, None),
    ("m", 26.4, 208.6, 80.5, None, 763.5, None),
    ("l", 44.5, 433.8, 80.7, None, 1278.4, None),
    ("x", 69.5, 676.7, 81.4, None, 1759.1, None)])
# ---------------------------------------------------------------- RT-DETR
for size, par, gfl, mp, gpu in (("l", 32.0, 103.4, 53.0, 8.8),
                                ("x", 67.0, 222.5, 54.8, 13.5)):
    CATALOG.append({
        "id": f"rtdetr-{size}", "family": "RT-DETR", "task": "detect",
        "size": size, "name": f"RT-DETR {size.upper()}", "params": par,
        "gflops": gfl, "map": mp, "mask_map": None, "cpu_ms": None,
        "gpu_ms": gpu, "license": _AGPL, "backend": "ultralytics",
        "weights": f"rtdetr-{size}.pt", "fmt": "yolo", "stride": 32,
        "note": "Transformer detector (Baidu), trained by Ultralytics. "
                "Strong on cluttered scenes; heavy, GPU recommended.",
        "mem_factor": 1.6, "package": "ultralytics", "imgsz_std": 640})
# ---------------------------------------------------------------- RF-DETR
for size, cls, mp, gpu, par, res, lic in (
        ("n", "RFDETRNano", 48.4, 2.3, 30.5, 384, _APACHE),
        ("s", "RFDETRSmall", 53.0, 3.5, 32.1, 512, _APACHE),
        ("m", "RFDETRMedium", 54.7, 4.4, 33.7, 576, _APACHE),
        ("l", "RFDETRLarge", 56.5, 6.8, 33.9, 704, _APACHE)):
    CATALOG.append({
        "id": f"rfdetr-{size}", "family": "RF-DETR", "task": "detect",
        "size": size, "name": f"RF-DETR {cls[6:]}", "params": par,
        "gflops": None, "map": mp, "mask_map": None, "cpu_ms": None,
        "gpu_ms": gpu, "license": lic, "backend": "rfdetr", "weights": cls,
        "fmt": "coco-rf", "stride": 32, "fixed_imgsz": res,
        "note": "Transformer detector (Roboflow) with a DINOv2 backbone; "
                "very accurate, free for commercial use. GPU strongly "
                "recommended.", "mem_factor": 1.8, "package": "rfdetr",
        "imgsz_std": res})
for size, cls, mp, gpu, par, res in (
        ("n", "RFDETRSegNano", 40.3, 3.4, 33.6, 312),
        ("s", "RFDETRSegSmall", 43.1, 4.4, 33.7, 384),
        ("m", "RFDETRSegMedium", 45.3, 5.9, 35.7, 432),
        ("l", "RFDETRSegLarge", 47.1, 8.8, 36.2, 504)):
    CATALOG.append({
        "id": f"rfdetr-seg-{size}", "family": "RF-DETR", "task": "segment",
        "size": size, "name": f"RF-DETR {cls[6:]}", "params": par,
        "gflops": None, "map": None, "mask_map": mp, "cpu_ms": None,
        "gpu_ms": gpu, "license": _APACHE, "backend": "rfdetr",
        "weights": cls, "fmt": "coco-rf", "stride": 32, "fixed_imgsz": res,
        "note": "RF-DETR with outlines. GPU strongly recommended.",
        "mem_factor": 1.9, "package": "rfdetr", "imgsz_std": res})
# ---------------------------------------------------------------- torchvision
# (id, name, family, task, size, params M, GFLOPs at its standard size,
#  COCO box mAP, mask mAP, standard size, note)
#  "-" accuracy: backbone pretrained on ImageNet, detection head trained
#  only on your pictures (no COCO figure exists for that combination)
for (mid, name, fam, task, size, par, gfl, mp, mmp, std, note) in (
        ("tv-ssdlite", "SSDlite MobileNetV3", "MobileNet", "detect", "n",
         3.4, 0.58, 21.3, None, 320,
         "Tiny and very fast on CPU (fixed 320 px input); for clear parts "
         "that are not very small in the picture."),
        ("tv-frcnn-mbv3-320", "Faster R-CNN MobileNetV3 320", "MobileNet",
         "detect", "s", 19.4, 0.72, 22.8, None, 320,
         "Two-stage detector working at low resolution: very fast on CPU."),
        ("tv-retinanet-mbv3", "RetinaNet MobileNetV3", "MobileNet",
         "detect", "s", 9.3, 1.67, None, None, 320,
         "Light one-stage detector (MobileNetV3 backbone + RetinaNet "
         "head). Good speed on CPU."),
        ("tv-frcnn-mbv3", "Faster R-CNN MobileNetV3", "MobileNet", "detect",
         "s", 19.4, 4.49, 32.8, None, 800,
         "Light two-stage detector at full resolution."),
        ("tv-mrcnn-mbv3", "Mask R-CNN MobileNetV3", "MobileNet", "segment",
         "s", 21.6, 66.0, None, None, 320,
         "Light instance segmentation: boxes + pixel masks with a "
         "MobileNetV3 backbone - half the size of the ResNet50 version."),
        ("tv-fcos", "FCOS ResNet50", "ResNet (torchvision)", "detect", "m",
         32.3, 128.2, 39.2, None, 800, "Anchor-free one-stage detector."),
        ("tv-retinanet", "RetinaNet ResNet50 v2", "ResNet (torchvision)",
         "detect", "m", 38.2, 152.2, 41.5, None, 800,
         "Classic one-stage detector."),
        ("tv-frcnn-r50", "Faster R-CNN ResNet50 v2", "ResNet (torchvision)",
         "detect", "l", 43.7, 280.4, 46.7, None, 800,
         "Classic two-stage detector, accurate boxes, slow."),
        ("tv-mrcnn-r50", "Mask R-CNN ResNet50 v2", "ResNet (torchvision)",
         "segment", "l", 46.4, 333.6, 47.4, 41.8, 800,
         "The classic instance segmentation model: boxes + pixel masks.")):
    CATALOG.append({
        "id": mid, "family": fam, "task": task, "size": size,
        "name": name, "params": par, "gflops": gfl, "map": mp,
        "mask_map": mmp, "cpu_ms": None, "gpu_ms": None, "license": _BSD,
        "backend": "torchvision", "weights": mid, "fmt": "coco",
        "stride": 32, "note": note, "mem_factor": 1.4,
        "package": "torchvision", "imgsz_std": std})

BY_ID = {m["id"]: m for m in CATALOG}
FAMILIES = ["YOLO26", "YOLO11", "YOLO12", "YOLOv10", "YOLOv9", "YOLOv8",
            "YOLOv5u", "MobileNet", "RT-DETR", "RF-DETR",
            "ResNet (torchvision)"]


# what pip must install for training (the import names to check)
INSTALL = {"ultralytics": ("ultralytics", ["ultralytics"]),
           "rfdetr": ('"rfdetr[train]"', ["rfdetr", "pytorch_lightning"]),
           "torchvision": ("torch torchvision", ["torchvision"])}


def package_ok(entry):
    _pip, mods = INSTALL.get(entry["package"], (entry["package"],
                                                [entry["package"]]))
    return all(importlib.util.find_spec(m) is not None for m in mods)


def weights_path(entry):
    """Local file of the pretrained weights, or None (downloaded on first
    use).  Put files in models/part_train_weights for PCs without internet."""
    if entry["backend"] == "ultralytics":
        for d in (WEIGHTS_DIR, "."):
            p = os.path.join(d, entry["weights"])
            if os.path.isfile(p):
                return p
        try:
            from ultralytics.utils import SETTINGS
            p = os.path.join(SETTINGS.get("weights_dir", ""),
                             entry["weights"])
            if os.path.isfile(p):
                return p
        except Exception:                           # noqa: BLE001
            pass
    return None


def status(entry):
    """(ok, text) - can this model be trained on this PC now?"""
    if not package_ok(entry):
        return False, ("needs: pip install "
                       + INSTALL.get(entry["package"], (entry["package"],))[0])
    if entry["backend"] == "ultralytics":
        return True, ("ready" if weights_path(entry)
                      else "ready (weights download on first use)")
    return True, "ready (weights download on first use)"


def sort_key(entry, how):
    """how: 'light' | 'fast' | 'accurate'."""
    acc = entry["map"] if entry["map"] is not None else (
        entry["mask_map"] or 0)
    if how == "accurate":
        return (-acc, entry["params"])
    if how == "fast":
        sp = entry["gpu_ms"] or (entry["gflops"] or 999) / 15.0
        return (sp, entry["params"])
    return (entry["params"], entry["gflops"] or 0)


def recommend(task, hw):
    """A sensible first choice for this PC."""
    gpu = hw["gpus"][0] if hw.get("gpus") else None
    if gpu is None:
        size = "n"
    elif gpu["mem_gb"] < 6:
        size = "s"
    elif gpu["mem_gb"] < 12:
        size = "s"
    else:
        size = "m"
    fam = "yolo26"
    suf = {"detect": "", "segment": "-seg", "obb": "-obb"}[task]
    return BY_ID.get(f"{fam}{size}{suf}") or BY_ID[f"yolo11{size}{suf}"]
