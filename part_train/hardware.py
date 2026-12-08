"""
hardware.py  -  what this PC can train with, and good training settings.

detect()            CPU, RAM, disk, NVIDIA GPU(s) (name, memory, CUDA,
                    compute capability, driver), Apple MPS, Intel OpenVINO,
                    Jetson; never raises (missing parts are just missing)
auto_settings()     epochs, batch size, image size, workers, AMP, device...
                    from the hardware, the model and the data set
"""
import math
import os
import platform
import shutil
import subprocess


def _run(cmd, timeout=6):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=timeout)
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:                               # noqa: BLE001
        return ""


def _cpu_name():
    n = platform.processor() or ""
    if os.path.isfile("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    if platform.system() == "Windows":
        out = _run(["wmic", "cpu", "get", "name"])
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        if len(lines) > 1:
            return lines[1]
    return n or platform.machine()


def _ram_gb():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return vm.total / 1e9, vm.available / 1e9
    except Exception:                               # noqa: BLE001
        pass
    try:
        with open("/proc/meminfo") as f:
            info = {l.split(":")[0]: int(l.split()[1]) for l in f}
        return info["MemTotal"] / 1e6, info.get("MemAvailable", 0) / 1e6
    except Exception:                               # noqa: BLE001
        return 0.0, 0.0


def detect(path_for_disk="."):
    """Everything known about this PC (dict)."""
    hw = {"os": f"{platform.system()} {platform.release()}",
          "python": platform.python_version(),
          "cpu": _cpu_name(), "cores": os.cpu_count() or 1,
          "gpus": [], "cuda": None, "torch": None, "mps": False,
          "openvino": False, "jetson": os.path.isfile(
              "/etc/nv_tegra_release"), "problems": []}
    hw["ram_gb"], hw["ram_free_gb"] = _ram_gb()
    try:
        du = shutil.disk_usage(os.path.abspath(path_for_disk))
        hw["disk_free_gb"] = du.free / 1e9
    except OSError:
        hw["disk_free_gb"] = None
    try:
        import torch
        hw["torch"] = torch.__version__
        if torch.cuda.is_available():
            hw["cuda"] = torch.version.cuda
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                free = None
                try:
                    free = torch.cuda.mem_get_info(i)[0] / 1e9
                except Exception:                   # noqa: BLE001
                    pass
                hw["gpus"].append({
                    "index": i, "name": p.name,
                    "mem_gb": p.total_memory / 1e9, "free_gb": free,
                    "cc": f"{p.major}.{p.minor}",
                    "sms": getattr(p, "multi_processor_count", None)})
        elif getattr(torch.backends, "mps", None) is not None and \
                torch.backends.mps.is_available():
            hw["mps"] = True
    except Exception as e:                          # noqa: BLE001
        hw["problems"].append(f"PyTorch is not installed ({type(e).__name__}"
                              f"): training needs it - pip install torch")
    # an NVIDIA card that PyTorch cannot use (CPU-only PyTorch, old driver)
    smi = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits"])
    if smi:
        hw["driver"] = smi.splitlines()[0].split(",")[-1].strip()
        if not hw["gpus"]:
            names = [l.split(",")[0].strip() for l in smi.splitlines()]
            hw["problems"].append(
                "An NVIDIA GPU is in this PC (" + ", ".join(names) + ") but "
                "PyTorch cannot use it: install the CUDA build of PyTorch "
                "(pytorch.org -> Get started) or update the NVIDIA driver.")
    try:
        import openvino  # noqa: F401
        hw["openvino"] = True
    except Exception:                               # noqa: BLE001
        pass
    return hw


def device_of(hw):
    if hw["gpus"]:
        return "0"
    if hw["mps"]:
        return "mps"
    return "cpu"


def describe(hw):
    """Plain-text lines for the screen."""
    lines = [f"CPU: {hw['cpu']}  ({hw['cores']} threads)",
             f"RAM: {hw['ram_gb']:.0f} GB  ({hw['ram_free_gb']:.0f} GB free)"]
    if hw["gpus"]:
        for g in hw["gpus"]:
            lines.append(f"GPU {g['index']}: {g['name']}  {g['mem_gb']:.1f} GB"
                         f"  (CUDA {hw['cuda']}, compute {g['cc']})")
    elif hw["mps"]:
        lines.append("GPU: Apple (MPS)")
    else:
        lines.append("GPU: none that PyTorch can use - training runs on "
                     "the CPU (slow; small models recommended, or Kaggle)")
    if hw.get("disk_free_gb") is not None:
        lines.append(f"Disk free: {hw['disk_free_gb']:.0f} GB")
    if hw["torch"]:
        lines.append(f"PyTorch {hw['torch']}")
    if hw["openvino"]:
        lines.append("OpenVINO installed (fast CPU inference on Intel)")
    if hw["jetson"]:
        lines.append("NVIDIA Jetson")
    return lines + [f"NOTE: {p}" for p in hw["problems"]]


# relative GPU memory per image at 640 px, by model size (measured roughly
# with AMP on ultralytics models; transformer models need more)
_MEM_PER_IMG_640 = {"n": 0.30, "t": 0.30, "s": 0.45, "m": 0.75, "c": 0.8,
                    "b": 0.9, "l": 1.0, "e": 1.4, "x": 1.5}


def auto_settings(hw, model, n_train, region_size, small_parts=False):
    """Good starting values.  model = catalogue entry (zoo.py).
    Returns dict + 'why' (plain text per value)."""
    why = {}
    dev = device_of(hw)
    gpu = hw["gpus"][0] if hw["gpus"] else None
    # -- image size: the area's own size, rounded to the model stride
    w, h = region_size or (640, 640)
    long_side = max(w, h)
    stride = int(model.get("stride", 32))
    want = long_side
    if not small_parts and long_side > 1280:
        want = 1280
    lo, hi = int(model.get("min_imgsz", 320)), int(model.get("max_imgsz",
                                                             1536))
    imgsz = int(max(lo, min(hi, math.ceil(want / stride) * stride)))
    if model.get("fixed_imgsz"):
        imgsz = int(model["fixed_imgsz"])
    why["imgsz"] = (f"the area is {w}x{h} px; training at {imgsz} px keeps "
                    "its detail" + (" (capped)" if imgsz < long_side else ""))
    # -- batch size from memory
    size = model.get("size", "s")
    per = _MEM_PER_IMG_640.get(size, 0.8) * float(model.get("mem_factor", 1))
    per *= (imgsz / 640.0) ** 2
    if gpu:
        usable = 0.7 * (gpu.get("free_gb") or gpu["mem_gb"])
        batch = int(usable / max(0.05, per))
        why_b = f"{gpu['mem_gb']:.0f} GB GPU memory"
    else:
        ram = hw.get("ram_free_gb") or hw.get("ram_gb") or 8
        batch = int(0.25 * ram / max(0.05, per * 1.6))
        why_b = f"CPU training, {ram:.0f} GB free RAM"
    batch = max(1, batch)
    batch = min(batch, 64 if gpu else 16, max(2, n_train // 8))
    batch = 2 ** int(math.log2(max(1, batch)))       # 1, 2, 4, 8, 16 ...
    why["batch"] = (f"{why_b}, model '{model['name']}' at {imgsz} px, "
                    f"{n_train} training pictures")
    # -- epochs from the data set size (fewer pictures -> more epochs)
    if n_train <= 200:
        epochs = 150
    elif n_train <= 600:
        epochs = 100
    elif n_train <= 2000:
        epochs = 70
    else:
        epochs = 50
    if dev == "cpu":
        epochs = min(epochs, 60)
    patience = max(15, epochs // 4)
    why["epochs"] = (f"{n_train} training pictures; training stops earlier "
                     f"by itself when nothing improved for {patience} epochs")
    workers = max(0, min(8, (hw["cores"] or 2) - 2))
    if platform.system() == "Windows":
        workers = min(workers, 4)
    out = {"device": dev, "imgsz": imgsz, "batch": batch, "epochs": epochs,
           "patience": patience, "workers": workers,
           "amp": bool(gpu), "cache": "ram" if (hw.get("ram_free_gb") or 0)
           > 3 * n_train * (imgsz * imgsz * 3) / 1e9 + 4 else False}
    why["device"] = ("GPU " + gpu["name"]) if gpu else (
        "Apple GPU" if dev == "mps" else "no usable GPU: CPU")
    why["amp"] = ("mixed precision on the GPU: faster, less memory"
                  if gpu else "only on NVIDIA GPUs")
    why["workers"] = f"{hw['cores']} CPU threads"
    out["why"] = why
    # time guess: very rough, so the operator knows what to expect
    # GFLOPs not published (RF-DETR): about 3 per million parameters
    gfl = float(model.get("gflops") or 3.0 * float(model.get("params") or 10))
    gfl *= (imgsz / 640.0) ** 2
    speed = (3000.0 if gpu else 60.0) * (1.5 if hw["cores"] > 12 else 1.0)
    if gpu and gpu["mem_gb"] >= 20:
        speed *= 2.5
    sec_epoch = n_train * gfl * 3 / speed
    out["minutes_guess"] = round(sec_epoch * epochs / 60.0, 1)
    return out
