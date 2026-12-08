"""
install_training.py  -  installs what Part Train needs for TRAINING, without
breaking the OpenCV setup of Vision Suite.

    python install_training.py            Ultralytics models (YOLO, RT-DETR)
    python install_training.py --rfdetr   + RF-DETR
    python install_training.py --kaggle   + Kaggle client (train online)
    python install_training.py --deploy   + faster versions (step 8): ONNX,
                                          OpenVINO, NNCF INT8, TensorRT on
                                          NVIDIA PCs
    python install_training.py --check    only check, install nothing

Why this script: Ultralytics depends on the package "opencv-python".  A plain
"pip install ultralytics" therefore installs a SECOND OpenCV (and today
version 5) next to opencv-contrib-python.  Two OpenCV packages break cv2,
and OpenCV 5 has no HOGDescriptor / Caffe loading (AI detection and the
WeChat QR reader need them - see requirements.txt).
This script installs with OpenCV held below 5, then removes the extra plain
OpenCV packages and puts opencv-contrib-python back, and checks everything.

GPU: on Linux, "pip install torch" brings the CUDA build by itself.  On
Windows it brings a CPU-only build: for an NVIDIA GPU install PyTorch first
with the command from https://pytorch.org/get-started/locally/ and then run
this script (it keeps the PyTorch that is already there).
"""
import importlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile

PIP = [sys.executable, "-m", "pip"]
CONSTRAINTS = """opencv-python<5
opencv-python-headless<5
opencv-contrib-python<5
opencv-contrib-python-headless<5
"""


def run(cmd):
    print("  $ " + " ".join(cmd))
    return subprocess.call(cmd)


def has(mod):
    try:
        importlib.invalidate_caches()
        return importlib.util.find_spec(mod) is not None
    except Exception:                               # noqa: BLE001
        return False


def nvidia_gpu():
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name",
                              "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=8).stdout.strip()
        return out.splitlines()[0] if out else None
    except Exception:                               # noqa: BLE001
        return None


def check():
    """Print the state.  Returns True when training can run."""
    ok = True
    print("\nCheck:")
    code = ("import cv2, sys; print(cv2.__version__, "
            "hasattr(cv2, 'HOGDescriptor'), hasattr(cv2, 'wechat_qrcode_"
            "WeChatQRCode'))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True).stdout.split()
    if len(out) == 3:
        ver, hog, wq = out
        good = ver.split(".")[0] == "4" and hog == "True"
        print(f"  OpenCV {ver}: HOGDescriptor {hog}, WeChat QR {wq}  ->  "
              + ("OK" if good else "NOT OK (Vision Suite needs OpenCV 4 "
                 "contrib)"))
        ok &= good
    else:
        print("  OpenCV: cannot be imported - NOT OK")
        ok = False
    try:
        out = subprocess.run([sys.executable, "-m", "pip", "list",
                              "--format=freeze"], capture_output=True,
                             text=True).stdout
        cv = [l for l in out.splitlines() if l.lower().startswith("opencv")]
        print("  OpenCV packages: " + ", ".join(cv))
        if len(cv) > 1:
            print("  NOTE: more than one OpenCV package is installed")
    except Exception:                               # noqa: BLE001
        pass
    code = ("import torch; print(torch.__version__, torch.cuda.is_available()"
            ", torch.cuda.get_device_name(0) if torch.cuda.is_available() "
            "else '-')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True)
    if r.returncode == 0:
        ver, cuda, *name = r.stdout.split()
        print(f"  PyTorch {ver}: GPU {'YES - ' + ' '.join(name) if cuda == 'True' else 'no (CPU training)'}")
        gpu = nvidia_gpu()
        if gpu and cuda != "True":
            print(f"  NOTE: this PC has an NVIDIA GPU ({gpu}) but PyTorch "
                  "cannot use it - install the CUDA build of PyTorch "
                  "(pytorch.org) or update the NVIDIA driver")
    else:
        print("  PyTorch: not installed - NOT OK")
        ok = False
    for mod, name in (("ultralytics", "Ultralytics (YOLO, RT-DETR)"),
                      ("rfdetr", "RF-DETR"),
                      ("pytorch_lightning", "PyTorch Lightning (RF-DETR)"),
                      ("onnx", "ONNX export (step 8)"),
                      ("onnxruntime", "onnxruntime (step 8)"),
                      ("openvino", "OpenVINO (step 8)"),
                      ("nncf", "NNCF INT8 (step 8)"),
                      ("tensorrt", "TensorRT (step 8, NVIDIA)"),
                      ("kaggle", "Kaggle client (train online)")):
        print(f"  {name}: {'installed' if has(mod) else 'not installed'}")
    ok &= has("ultralytics") or has("torchvision")
    print("\nResult: " + ("READY for training" if ok else
                          "NOT ready - see the lines above"))
    return ok


def main():
    args = sys.argv[1:]
    if "--check" in args:
        sys.exit(0 if check() else 1)
    print("Installing Part Train training packages "
          f"(Python {platform.python_version()}, {platform.system()})")
    gpu = nvidia_gpu()
    if gpu and platform.system() == "Windows" and not has("torch"):
        print(f"\nThis PC has an NVIDIA GPU ({gpu}).  On Windows, pip gives "
              "a CPU-only PyTorch.\nInstall PyTorch with the CUDA command "
              "from https://pytorch.org/get-started/locally/ first,\nthen "
              "run this script again.  (Continue anyway with CPU only: "
              "add --cpu)")
        if "--cpu" not in args:
            sys.exit(2)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(CONSTRAINTS)
        cons = f.name
    pkgs = ["ultralytics"]
    if "--rfdetr" in args:
        pkgs.append("rfdetr[train]")
    if "--kaggle" in args:
        pkgs.append("kaggle>=2.2")
    if "--deploy" in args:
        pkgs += ["onnx", "onnxslim", "openvino", "nncf",
                 "onnxconverter-common"]
        if gpu and platform.system() in ("Linux", "Windows"):
            # GPU onnxruntime replaces the CPU one (they cannot coexist)
            run(PIP + ["uninstall", "-y", "onnxruntime"])
            pkgs += ["onnxruntime-gpu", "tensorrt"]
        else:
            pkgs.append("onnxruntime")
    if not has("torch"):
        pkgs = ["torch", "torchvision"] + pkgs
    print("\n1. Install (OpenCV held below version 5):")
    code = run(PIP + ["install", "-c", cons] + pkgs)
    os.unlink(cons)
    if code != 0:
        print("pip reported an error - see above.")
        sys.exit(code)
    print("\n2. Keep ONE OpenCV: remove the plain packages the libraries "
          "pulled in,\n   put opencv-contrib-python (Vision Suite) back:")
    run(PIP + ["uninstall", "-y", "opencv-python", "opencv-python-headless"])
    run(PIP + ["install", "--force-reinstall", "--no-deps",
               "opencv-contrib-python>=4.8,<5"])
    sys.exit(0 if check() else 1)


if __name__ == "__main__":
    main()
