"""
infer.py  -  checks pictures with the trained model of an area.

The model runs in its OWN process (this file with --worker): PyTorch next to
a busy camera / screen thread is many times slower, and the program itself
never has to load PyTorch.  The process starts with the first check, is
restarted when it dies or hangs, and ends with the program.

    r = check(region, area_dir)
    r = {ok, score, limit, percent, heat, boxes, align, ms, kind, level}
A problem raises RuntimeError with plain words (the area is then NG).
"""
import atexit
import importlib.util
import json
import os
import struct
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

from . import KIND_NAME
from .project import DDProject, DIR, read_json, read_image

TIMEOUT, TIMEOUT_START = 60, 240


def _has(m):
    return importlib.util.find_spec(m) is not None


def can_train():
    """Training on this PC needs PyTorch (on Kaggle it does not)"""
    for m, t in (("torch", "PyTorch"), ("torchvision", "torchvision")):
        if not _has(m):
            return False, (f"{t} is not installed (the same as for Part "
                           "Train): run  python install_training.py")
    return True, ""


def available():
    """Checking pictures needs PyTorch or onnxruntime"""
    if _has("onnxruntime"):
        return True, ""
    return can_train()


# ============================================================ the pipe
def _send(f, head, *arrays):
    h = json.dumps(dict(head, arrays=[[a.dtype.str, a.shape]
                                      for a in arrays])).encode()
    f.write(struct.pack("<I", len(h)) + h)
    for a in arrays:
        f.write(np.ascontiguousarray(a).tobytes())
    f.flush()


def _read(f, n):
    b = b""
    while len(b) < n:
        x = f.read(n - len(b))
        if not x:
            raise EOFError
        b += x
    return b


def _recv(f):
    h = json.loads(_read(f, struct.unpack("<I", _read(f, 4))[0]))
    out = []
    for dt, sh in h.pop("arrays"):
        dt = np.dtype(dt)
        out.append(np.frombuffer(_read(f, int(np.prod(sh)) * dt.itemsize),
                                 dt).reshape(sh))
    return h, out


class _Client:
    def __init__(self):
        self.lock = threading.Lock()
        self.p = None

    def _start(self):
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ)
        env["PYTHONPATH"] = here + os.pathsep + env.get("PYTHONPATH", "")
        kw = {}
        if os.name == "nt":
            kw["creationflags"] = 0x08000000           # no console window
        self.p = subprocess.Popen(
            [sys.executable, "-m", "defect_detection.infer", "--worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, **kw)

    def close(self):
        p, self.p = self.p, None
        if p is not None:
            try:
                p.kill()
                p.wait(5)
                p.stdin.close()
                p.stdout.close()
            except Exception:                            # noqa: BLE001
                pass

    def call(self, head, *arrays):
        with self.lock:
            for attempt in (1, 2):
                fresh = self.p is None or self.p.poll() is not None
                if fresh:
                    self.close()
                    self._start()
                p = self.p
                slow = threading.Timer(TIMEOUT_START if fresh or
                                       head["do"] == "probe" else TIMEOUT,
                                       p.kill)
                slow.daemon = True
                slow.start()
                try:
                    _send(p.stdin, head, *arrays)
                    r, arr = _recv(p.stdout)
                    break
                except (OSError, EOFError, ValueError):
                    self.close()
                    if attempt == 2:
                        raise RuntimeError(
                            "the defect detection process stopped twice - "
                            "see the console for the reason") from None
                finally:
                    slow.cancel()
        if r.get("error"):
            raise RuntimeError(r["error"])
        return r, arr


_client = _Client()
atexit.register(_client.close)


def close():
    """End the model process (frees the memory of the NVIDIA card)."""
    with _client.lock:
        _client.close()


_hw = None


def probe():
    """{"gpu": name or "", "torch": version, "why": ...}"""
    global _hw
    if _hw is None:
        _hw = _client.call({"do": "probe"})[0]
    return _hw


# ============================================================ the area
_info = {}


def info(area_dir):
    """(run folder, limit, result) of the model in use; RuntimeError when
    there is none.  Re-read when the project file changes."""
    f = os.path.join(area_dir, DIR, "project.json")
    try:
        sig = os.stat(f).st_mtime_ns
    except OSError:
        raise RuntimeError("defect detection is not trained yet") from None
    hit = _info.get(area_dir)
    if hit and hit[0] == sig:
        return hit[1]
    p = DDProject(area_dir)
    rid = p.d.get("active")
    r = p.active_result()
    if not rid or not r or not os.path.isfile(
            os.path.join(p.run_dir(rid), "engine.json")):
        raise RuntimeError("defect detection: no trained model is in use")
    lim = float(p.d.get("limit") or r["threshold"])
    out = (p.run_dir(rid), lim, r, bool(p.d.get("keep_ng")))
    _info[area_dir] = (sig, out)
    return out


def is_trained(area_dir):
    try:
        info(area_dir)
        return True
    except (RuntimeError, OSError, ValueError, TypeError):
        return False


def summary_of(area_dir):
    p = DDProject(area_dir)
    t = f"{len(p.shots('ok'))} OK / {len(p.shots('ng'))} NG shots"
    try:
        _d, _l, r, _k = info(area_dir)
    except RuntimeError:
        return t + "  -  no trained model in use yet"
    return (t + f"  -  {KIND_NAME[r['kind']]}, level {r['level']}, "
            f"trained {r['made']}, {r['ms']:.0f} ms")


def check(region, area_dir=None, run_dir=None, limit=None):
    """run_dir + limit: a given training (the window); else the area's."""
    if run_dir is None:
        run_dir, lim, res, _k = info(area_dir)
        limit = lim if limit is None else limit
    else:
        res = read_json(os.path.join(run_dir, "result.json"))
        limit = res["threshold"] if limit is None else limit
    if region is None or not region.size:
        raise RuntimeError("the area is empty")
    if region.ndim == 2:
        region = cv2.cvtColor(region, cv2.COLOR_GRAY2BGR)
    w, h = res["size"]
    if region.shape[:2] != (h, w):
        raise RuntimeError(
            f"the area is {region.shape[1]} x {region.shape[0]} pixels now "
            f"but the model was trained with {w} x {h} (is it cut by the "
            "picture edge? was it drawn again? then take new shots)")
    t = time.time()
    r, (heat,) = _client.call({"do": "check", "run": os.path.abspath(run_dir)},
                              region)
    score = float(r["score"])
    if not np.isfinite(score):
        raise RuntimeError("the model gave no usable score")
    pct = 100.0 * score / limit
    ok = score < limit
    return {"ok": ok, "score": score, "limit": float(limit),
            "percent": pct, "heat": heat,
            "boxes": [] if ok else find_boxes(heat, limit),
            "align": r["align"], "device": r["device"],
            "ms": 1000 * (time.time() - t),
            "kind": res["kind"], "level": res["level"]}


def find_boxes(heat, limit):
    """Places over the limit -> [(x, y, w, h, percent)], worst first."""
    n, _lab, st, _c = cv2.connectedComponentsWithStats(
        (heat >= limit).astype(np.uint8), connectivity=8)
    out = []
    for x, y, w, h, a in st[1:n]:
        out.append((int(x), int(y), int(w), int(h), 100.0 * float(
            heat[y:y + h, x:x + w].max()) / limit))
    out.sort(key=lambda b: -b[4])
    return out[:20]


def draw(img, r, heat=True):
    """Picture with the heat map (starts at 60 % of the limit, red at 1.5 x)
    and a box round every defect."""
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(
        img, cv2.COLOR_GRAY2BGR)
    if heat:
        q = np.clip((r["heat"] / r["limit"] - 0.6) / 0.9, 0, 1).astype(np.float32)
        col = cv2.applyColorMap((q * 255).astype(np.uint8), cv2.COLORMAP_JET)
        a = np.clip(q * 1.5, 0, 0.55)[..., None]
        out = (out * (1 - a) + col * a).astype(np.uint8)
    t = max(1, int(round(max(out.shape[:2]) / 400)))
    for x, y, w, h, _p in r["boxes"]:
        cv2.rectangle(out, (x - 2 * t, y - 2 * t),
                      (x + w + 2 * t, y + h + 2 * t), (60, 60, 245), t)
    return out


# ============================================================ the process
def load_engine(run, first):
    """The version chosen after the training; the other one when that
    cannot run here (no PyTorch / no onnxruntime / no network file)."""
    from .onnx_engine import OnnxEngine, FILE
    from .engine_base import Engine
    err = None
    fast = (read_json(os.path.join(run, "fast", "report.json")) or {}).get(
        "results", {}).get(first)
    if fast and fast.get("runtime"):               # made in "Make fast"
        try:
            return OnnxEngine(run, fast["runtime"])
        except Exception as e:                           # noqa: BLE001
            print(f"defect detection: {first} version not usable: {e}",
                  file=sys.stderr)
        first = "onnx"
    for k in (first, "onnx" if first == "torch" else "torch"):
        if k == "onnx" and not os.path.isfile(os.path.join(run, FILE)):
            continue
        try:
            if k == "torch":
                from .nets import quick_cpu
                quick_cpu()
            return OnnxEngine(run) if k == "onnx" else Engine.load(run)
        except Exception as e:                           # noqa: BLE001
            err = err or e
            print(f"defect detection: {k} version not usable: {e}",
                  file=sys.stderr)
    raise err


def _worker():
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                   # anything printed must not disturb
    inp = sys.stdin.buffer
    from collections import OrderedDict
    models = OrderedDict()

    def get(run):
        sig = tuple(os.stat(os.path.join(run, n)).st_mtime_ns
                    for n in ("engine.json", "result.json"))
        hit = models.get(run)
        if hit is None or hit[0] != sig:
            from .align import Aligner
            r = read_json(os.path.join(run, "result.json"))
            eng = load_engine(run, r.get("runtime") or "torch")
            al = None
            if r["align"]:
                al = Aligner(read_image(os.path.join(run, "reference.png")),
                             r["max_shift"], r["max_turn"])
            hit = models[run] = (sig, eng, al)
            while len(models) > 24:
                models.popitem(last=False)
        models.move_to_end(run)
        return hit[1], hit[2]
    while True:
        try:
            h, arr = _recv(inp)
        except EOFError:
            return
        try:
            if h["do"] == "probe" and not _has("torch"):
                _send(out, {"gpu": "", "torch": "",
                            "why": "PyTorch is not installed"})
                continue
            if h["do"] == "probe":
                import torch
                from .nets import pick_device
                gpu = pick_device() == "cuda"
                why = ("" if gpu else "this PyTorch is a CPU version"
                       if torch.version.cuda is None else
                       "PyTorch finds no usable NVIDIA card")
                _send(out, {"gpu": torch.cuda.get_device_name(0)
                            if gpu else "", "torch": torch.__version__,
                            "why": why})
                continue
            from .align import back
            eng, al = get(h["run"])
            img = arr[0]
            if al is None:
                s, heat = eng.score(img)
                inf = None
            else:
                a, v, M, inf = al(img)
                s, heat = eng.score(a, v)
                if inf["ok"]:
                    heat = back(heat, M)
            _send(out, {"score": s, "align": inf, "device": eng.device},
                  heat.astype(np.float32))
        except Exception as e:                           # noqa: BLE001
            import traceback
            traceback.print_exc()
            if isinstance(e, FileNotFoundError):
                e = RuntimeError("a file of the trained model is missing: "
                                 + os.path.basename(str(e.filename)))
            _send(out, {"error": f"defect detection: {e}" if isinstance(
                e, RuntimeError) else
                f"defect detection: {type(e).__name__}: {e}"})


if __name__ == "__main__" and "--worker" in sys.argv:
    _worker()
