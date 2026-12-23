"""
classify_engine.py  -  deep-learning features of an object (no Qt).

    ex = get_extractor("dinov2_s14")            # loads once, GPU if possible
    f  = features("dinov2_s14", [crop], 224)[0] # Feat(vec, fmap)
    s, cells = similarity(f, master, ccfg)      # 0..1

vec   one vector for the whole object
fmap  the feature map: one vector per place (rows, columns, channels)

Models:  ResNet = torchvision (comes with the Part Train install);
         DINOv2 / DINOv3 / others = timm  (pip install timm).
Weights: the first use downloads them once and keeps a copy in
         classify_weights/<model>.pth  -  copy that folder to a PC that has no
         internet.  Another place: environment variable CLS_WEIGHTS.
Device:  CLS_DEVICE = auto (default) | cpu | cuda
Process: the model runs in its own Python process (started by itself, ends
         with the program).  Inside the program the camera / screen threads
         make it wait after each of its hundreds of small steps: 60 ms become
         2 s.  CLS_PROCESS=0 = run it inside the program after all.

Check a PC:   python classify_engine.py                 (list, device)
              python classify_engine.py dinov2_s14 ...  (load + time them)
"""
import collections
import hashlib
import importlib.util
import os
import sys
import threading
import time

import cv2
import numpy as np

from worker_link import Link, serve

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.environ.get("CLS_WEIGHTS",
                             os.path.join(HERE, "classify_weights"))

# key, label, library, name there, smallest cell of the picture (pixels)
MODELS = [
    ("resnet18", "ResNet-18  (fastest)", "tv", "resnet18", 32),
    ("resnet50", "ResNet-50", "tv", "resnet50", 32),
    ("resnet101", "ResNet-101", "tv", "resnet101", 32),
    ("wide_resnet50", "Wide ResNet-50-2", "tv", "wide_resnet50_2", 32),
    ("dinov2_s14", "DINOv2 ViT-S/14  (recommended)", "timm",
     "vit_small_patch14_dinov2.lvd142m", 14),
    ("dinov2_b14", "DINOv2 ViT-B/14  (GPU advised)", "timm",
     "vit_base_patch14_dinov2.lvd142m", 14),
    ("dinov2_l14", "DINOv2 ViT-L/14  (GPU needed)", "timm",
     "vit_large_patch14_dinov2.lvd142m", 14),
    ("dinov3_s16", "DINOv3 ViT-S/16", "timm",
     "vit_small_patch16_dinov3.lvd1689m", 16),
    ("dinov3_b16", "DINOv3 ViT-B/16  (GPU advised)", "timm",
     "vit_base_patch16_dinov3.lvd1689m", 16),
    ("convnext_t", "ConvNeXt-Tiny", "timm", "convnext_tiny.fb_in22k", 32),
]
DEFAULT_MODEL = "dinov2_s14"
_BY_KEY = {m[0]: m for m in MODELS}
BATCH = 8

Feat = collections.namedtuple("Feat", "vec fmap")


def model_info(key):
    """The MODELS row; 'timm:<name>' = any other model of timm."""
    if key in _BY_KEY:
        return _BY_KEY[key]
    if str(key).startswith("timm:") and len(key) > 5:
        return (key, key[5:], "timm", key[5:], 224)   # fits every patch
    raise RuntimeError(f"unknown classification model '{key}'")


def model_label(key):
    try:
        return model_info(key)[1].split("  (")[0]
    except RuntimeError:
        return str(key)


def available():
    if importlib.util.find_spec("torch") is None:
        return False, ("Classification needs PyTorch:  pip install torch "
                       "torchvision timm   (NVIDIA PC: take the CUDA build "
                       "from https://pytorch.org/get-started)")
    return True, ""


def weights_file(key):
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in key)
    return os.path.join(WEIGHTS_DIR, safe + ".pth")


# ============================================================ device
_dev = None
_dev_why = ""
_threads = 0                     # CPU threads of the model (0 = not measured)


def device():
    """'cuda' only when a real calculation works on it."""
    global _dev, _dev_why
    if _dev is None:
        import torch
        want = os.environ.get("CLS_DEVICE", "auto").lower()
        _dev = "cpu"
        if want == "cpu":
            _dev_why = "CLS_DEVICE=cpu"
        elif not torch.cuda.is_available():
            _dev_why = (
                "this PyTorch is the CPU-only build: it can never use the "
                "GPU - install the CUDA build" if torch.version.cuda is None
                else "PyTorch finds no NVIDIA GPU - check the driver")
        else:
            try:
                x = torch.ones(1, 3, 16, 16, device="cuda")
                torch.nn.functional.conv2d(
                    x, torch.ones(1, 3, 3, 3, device="cuda")).sum().item()
                _dev, _dev_why = "cuda", torch.cuda.get_device_name(0)
            except Exception as e:                   # noqa: BLE001
                _dev_why = f"GPU test failed: {e}"
    return _dev


def device_short():
    """GPU / CPU, for the log (never starts anything)."""
    return "?" if _dev is None else "GPU" if _dev == "cuda" else "CPU"


def device_label():
    if _dev is None and use_process():
        return "starts with the first test"
    try:
        d = device()
    except ImportError:
        return "PyTorch is not installed"
    return ("GPU" if d == "cuda" else "CPU") + f" ({_dev_why})" + (
        f", {_threads} CPU thread(s)" if _threads else "")


# ============================================================ extractors
def _load_weights(model, key):
    import torch
    sd = torch.load(weights_file(key), map_location="cpu", weights_only=True)
    model.load_state_dict(sd)


def _keep_weights(model, key):
    import torch
    try:
        os.makedirs(WEIGHTS_DIR, exist_ok=True)
        tmp = weights_file(key) + ".tmp"
        torch.save(model.state_dict(), tmp)
        os.replace(tmp, weights_file(key))
    except OSError:
        pass                     # works now; downloads again next time


def _download_error(key, e):
    return RuntimeError(
        f"weights of {model_label(key)} are not on this PC and could not be "
        f"downloaded. Copy {os.path.basename(weights_file(key))} into "
        f"{WEIGHTS_DIR}  ({type(e).__name__}: {str(e)[:160]})")


class _Torch:
    """Common part: picture -> tensor, batches, GPU half precision."""
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    def _start(self, model):
        import torch
        self.torch = torch
        self.dev = device()
        self.model = model.eval().to(self.dev)
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _tensor(self, crops, size):
        a = np.stack([_square(c, size) for c in crops])
        t = self.torch.from_numpy(a).to(self.dev).permute(0, 3, 1, 2).float()
        m = self.torch.tensor(self.mean, device=self.dev).view(1, 3, 1, 1)
        s = self.torch.tensor(self.std, device=self.dev).view(1, 3, 1, 1)
        return (t / 255.0 - m) / s

    def __call__(self, crops, size):
        out = []
        for i in range(0, len(crops), BATCH):
            with self.torch.inference_mode(), self.torch.autocast(
                    "cuda", enabled=self.dev == "cuda"):
                vec, fmap = self._forward(self._tensor(crops[i:i + BATCH],
                                                       size))
            vec = vec.float().cpu().numpy()
            fmap = fmap.float().cpu().numpy()
            out += [Feat(v, m) for v, m in zip(vec, fmap)]
        return out

    def _join(self, a, b):
        """Two layers -> one map on the grid of the coarser one; each layer
        counts the same."""
        F = self.torch.nn.functional
        a = F.adaptive_avg_pool2d(a.float(), b.shape[-2:])
        return self.torch.cat([F.normalize(a, dim=1),
                               F.normalize(b.float(), dim=1)], 1)


class _ResNet(_Torch):
    def __init__(self, key, name):
        import torchvision
        if os.path.isfile(weights_file(key)):
            m = torchvision.models.get_model(name, weights=None)
            _load_weights(m, key)
        else:
            try:
                m = torchvision.models.get_model(name,
                                                 weights="IMAGENET1K_V1")
            except Exception as e:                   # noqa: BLE001
                raise _download_error(key, e) from e
            _keep_weights(m, key)
        self._start(m)

    def _forward(self, x):
        m = self.model
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        l2 = m.layer2(m.layer1(x))
        l3 = m.layer3(l2)
        l4 = m.layer4(l3)
        return l4.mean((2, 3)), self._join(l2, l3)


class _Timm(_Torch):
    def __init__(self, key, name):
        try:
            import timm
        except ImportError as e:
            raise RuntimeError(f"{model_label(key)} needs timm:  "
                               "pip install timm") from e
        local = os.path.isfile(weights_file(key))

        def make(**kw):
            return timm.create_model(name, pretrained=not local,
                                     num_classes=0, **kw)
        try:
            try:                       # transformers: any picture size
                m = make(dynamic_img_size=True)
            except TypeError:          # CNNs do not know this setting
                m = make()
        except Exception as e:                       # noqa: BLE001
            if local:
                raise RuntimeError(f"cannot build '{name}': {e}") from e
            raise _download_error(key, e) from e
        if local:
            _load_weights(m, key)
        else:
            _keep_weights(m, key)
        if not hasattr(m, "forward_intermediates"):
            raise RuntimeError(f"'{name}' gives no feature map - choose "
                               "another model or update timm")
        dc = timm.data.resolve_model_data_config(m)
        self.mean, self.std = dc["mean"], dc["std"]
        self.vit = hasattr(m, "blocks") and hasattr(m, "patch_embed")
        self._start(m)

    def _forward(self, x):
        if self.vit:                   # the last block, normalised
            last, maps = self.model.forward_intermediates(
                x, indices=1, norm=True, output_fmt="NCHW")
            fmap = maps[-1]
        else:                          # like ResNet: the 2 middle stages
            last, maps = self.model.forward_intermediates(
                x, output_fmt="NCHW")
            fmap = self._join(maps[-3], maps[-2])
        return self.model.forward_head(last, pre_logits=True), fmap


def _square(img, size):
    """BGR / grey crop -> RGB size x size."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    if (h, w) != (size, size):
        img = cv2.resize(img, (size, size), interpolation=(
            cv2.INTER_AREA if h * w > size * size else cv2.INTER_CUBIC))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


_lock = threading.RLock()        # one model run at a time (UI + run threads)
_extractors = {}
FACTORY = {"tv": _ResNet, "timm": _Timm}


def get_extractor(key):
    with _lock:
        ex = _extractors.get(key)
        if ex is None:
            ok, why = available()
            if not ok:
                raise RuntimeError(why)
            _k, _l, lib, name, _c = model_info(key)
            ex = None
            if use_process():
                try:
                    ex = _Remote(key)
                except _NoWorker as e:
                    print(f"[classification] no own process ({e}) - the "
                          "model runs inside the program, slower")
            ex = _extractors[key] = ex or FACTORY[lib](key, name)
        return ex


# ============================================================ own process
def use_process():
    return os.environ.get("CLS_PROCESS", "1") != "0"


RUN_LIMIT_S = 60                 # one run longer than this = it hangs
_worker = Link([os.path.abspath(__file__), "--worker"], {"CLS_PROCESS": "0"})


class _NoWorker(Exception):
    pass


class _Remote:
    """A model in the own process; used like the ones above."""
    remote = True

    def __init__(self, key):
        self.key = key
        self._load()

    def _load(self):
        global _dev, _dev_why, _threads
        try:
            _worker.start()
        except (OSError, EOFError) as e:
            raise _NoWorker(f"{type(e).__name__} {e}".strip()) from e
        try:
            _dev, _dev_why, _threads = _worker.ask(("load", self.key))
        except (OSError, EOFError) as e:
            raise RuntimeError(f"{e} while loading "
                               f"{model_label(self.key)}") from e

    def __call__(self, crops, size):
        msg = ("run", self.key, [_square(c, size) for c in crops], size)
        try:
            return _worker.ask(msg, RUN_LIMIT_S)
        except (OSError, EOFError):  # it was closed / crashed: once more
            try:
                self._load()
                return _worker.ask(msg, RUN_LIMIT_S)
            except (OSError, EOFError, _NoWorker) as e:
                raise RuntimeError(f"the model process stopped: {e}") from e


def _fastest_threads(ex, size=224):
    """CPU: more threads are often slower next to a busy program - measure."""
    torch = ex.torch
    top = torch.get_num_threads()
    img = np.zeros((size, size, 3), np.uint8)
    best = None
    for n in sorted({1, 2, 4, max(1, top // 2), top}):
        if n > top:
            continue
        torch.set_num_threads(n)
        ex([img], size)
        ts = []
        for _ in range(3):
            t = time.perf_counter()
            ex([img], size)
            ts.append(time.perf_counter() - t)
        t = sorted(ts)[1]
        if best is None or t < 0.95 * best[0]:
            best = (t, n)
        elif t > 1.5 * best[0]:
            break
    torch.set_num_threads(best[1])
    return best[1]


def _answer(msg):
    """Inside the own process."""
    global _threads
    if msg[0] == "load":
        new = msg[1] not in _extractors
        ex = get_extractor(msg[1])
        if new and device() == "cpu" and hasattr(ex, "torch"):
            _threads = _fastest_threads(ex)
        return device(), _dev_why, _threads
    _c, key, crops, size = msg
    # plain tuples: here this file is "__main__", so the program could not
    # read a Feat made here
    return [(v.astype(np.float16), m.astype(np.float16))
            for v, m in _finish(get_extractor(key)(
                [c[..., ::-1] for c in crops], size))]


def preload(key):
    """Load a model that is on this PC in the background (loading takes
    seconds), so the first test does not wait for it."""
    if key in _extractors or not os.path.isfile(weights_file(key)):
        return

    def work():
        try:
            get_extractor(key)
        except Exception:                            # noqa: BLE001
            pass                 # the test itself shows the reason
    threading.Thread(target=work, daemon=True).start()


def fit_size(key, size):
    """Nearest picture size the model can cut into whole cells."""
    c = model_info(key)[4]
    return max(c, int(round(int(size) / c)) * c)


def features(key, crops, size):
    """[Feat] - every vector has length 1."""
    with _lock:
        ex = get_extractor(key)
        raw = ex(list(crops), fit_size(key, size))
    if getattr(ex, "remote", False):         # finished in the own process
        return [Feat(_unit(v, -1), _unit(m, -1)) for v, m in raw]
    return _finish(raw)


def _finish(raw):
    out = []
    for v, m in raw:
        if not (np.isfinite(v).all() and np.isfinite(m).all()):
            raise RuntimeError("the model gave an invalid result")
        # stored as rows x columns x channels
        out.append(Feat(_unit(v, -1), np.ascontiguousarray(
            _unit(np.moveaxis(np.asarray(m), 0, -1), -1))))
    return out


def _unit(a, axis):
    a = np.asarray(a, np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=axis, keepdims=True), 1e-9)


# ============================================================ feature store
def picture_key(img):
    h = hashlib.sha1(str(img.shape).encode())
    h.update(np.ascontiguousarray(img).tobytes())
    return h.hexdigest()


_cache = collections.OrderedDict()     # (model, size, picture) -> Feat
CACHE_MAX = 400


def master_features(key, crops, size, store=None):
    """Features of master crops; calculated once, then from memory or from
    the file `store` (features.npz of the area)."""
    size = fit_size(key, size)
    ids = [picture_key(c) for c in crops]
    with _lock:
        if store and any((key, size, i) not in _cache for i in ids):
            _read_store(store, key, size)
        new = {i: c for i, c in zip(ids, crops)
               if (key, size, i) not in _cache}
        if new:
            for i, f in zip(new, features(key, list(new.values()), size)):
                _cache[(key, size, i)] = f
        out = [_cache[(key, size, i)] for i in ids]
        for i in ids:
            _cache.move_to_end((key, size, i))
        while len(_cache) > max(CACHE_MAX, len(ids)):
            _cache.popitem(last=False)
        if store and new:
            _write_store(store, key, size, ids, out)
    return out


def _read_store(path, key, size):
    try:
        with np.load(path, allow_pickle=False) as z:
            if "layout" not in z or str(z["model"]) != key or \
                    int(z["size"]) != size:      # other / older file
                return
            for i, v, m in zip(z["ids"], z["vec"], z["fmap"]):
                _cache[(key, size, str(i))] = Feat(_unit(v, -1),
                                                    _unit(m, -1))
    except Exception:                                # noqa: BLE001
        pass                     # missing / damaged: it is calculated again


def _write_store(path, key, size, ids, feats):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp.npz"
        np.savez(tmp, layout="hwc", model=key, size=size, ids=np.array(ids),
                 vec=np.stack([f.vec for f in feats]).astype(np.float16),
                 fmap=np.stack([f.fmap for f in feats]).astype(np.float16))
        os.replace(tmp, path)
    except OSError:
        pass


# ============================================================ similarity
def _metric(a, metric):
    if metric == "correlation":        # cosine after removing the average
        return _unit(a - a.mean(-1, keepdims=True), -1)
    return a


def _score(cos, metric):
    if metric == "euclidean":          # 1 = same, 0 = opposite
        return 1.0 - np.sqrt(np.maximum(0.0, 2.0 - 2.0 * cos)) / 2.0
    return np.clip(cos, 0.0, 1.0)


def map_similarity(a, b, metric="cosine"):
    """Every place of `a` against the same place of `b` and its 8
    neighbours (a small shift is no difference) -> rows x columns, 0..1
    Maps are rows x columns x channels: one place lies together in memory,
    which makes this several times faster."""
    a, b = _metric(a, metric), _metric(b, metric)
    h, w = a.shape[:2]
    best = np.full((h, w), -1.0, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            ya, yb = max(0, -dy), max(0, dy)
            xa, xb = max(0, -dx), max(0, dx)
            hh, ww = h - abs(dy), w - abs(dx)
            if hh < 1 or ww < 1:
                continue
            s = np.einsum("yxc,yxc->yx", a[ya:ya + hh, xa:xa + ww],
                          b[yb:yb + hh, xb:xb + ww])
            v = best[ya:ya + hh, xa:xa + ww]
            np.maximum(v, s, out=v)
    return _score(best, metric)


def similarity(f, master, compare="map", metric="cosine", focus=100):
    """-> (0..1, cells or None).
    compare: whole | map | both (the lower of the two)
    focus  : % of the places that count, the least alike ones first"""
    vals, cells = [], None
    if compare in ("whole", "both"):
        vals.append(float(_score(np.dot(_metric(f.vec, metric),
                                        _metric(master.vec, metric)),
                                 metric)))
    if compare in ("map", "both"):
        cells = map_similarity(f.fmap, master.fmap, metric)
        flat = np.sort(cells, axis=None)
        n = max(1, int(round(flat.size * min(100, max(1, focus)) / 100.0)))
        vals.append(float(flat[:n].mean()))
    return min(vals), cells


def _main(argv):
    os.environ["CLS_PROCESS"] = "0"      # here: the bare model
    ok, why = available()
    print("PyTorch:", "OK" if ok else why)
    if not ok:
        return 1
    print("Runs on:", device_label())
    import torch
    print(f"Version: Python {sys.executable}, PyTorch {torch.__version__}, "
          f"CUDA build {torch.version.cuda or 'NO'}, "
          f"{torch.get_num_threads()} CPU threads")
    print("Weights:", WEIGHTS_DIR)
    if not argv:
        for k, label, *_ in MODELS:
            print(f"  {k:<14} {label:<36}",
                  "on this PC" if os.path.isfile(weights_file(k))
                  else "downloads at first use")
        return 0
    rng = np.random.default_rng(0)
    a = cv2.GaussianBlur(rng.integers(0, 255, (200, 200, 3), np.uint8),
                         (0, 0), 5)
    b = np.zeros_like(a)
    cv2.circle(b, (100, 100), 60, (200, 200, 200), -1)
    rc = 0
    for k in argv:
        try:
            t = time.time()
            get_extractor(k)
            t_load = time.time() - t
            fa, fb = features(k, [a, b], 224)
            features(k, [a], 224)
            t = time.time()
            fa2 = features(k, [a], 224)[0]
            ms = 1000 * (time.time() - t)
            s1, s2 = similarity(fa, fa2)[0], similarity(fa, fb)[0]
            good = s1 > 0.98 and s2 < s1
            rc = rc or (0 if good else 2)
            print(f"{'OK  ' if good else 'BAD '}{k}: load {t_load:.1f} s, "
                  f"one picture {ms:.0f} ms, map {fa.fmap.shape}, same "
                  f"{s1:.3f}, different {s2:.3f}")
        except Exception as e:                       # noqa: BLE001
            rc = 2
            print(f"FAIL {k}: {e}")
    return rc


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        cv2.setNumThreads(1)
        serve(_answer)
        sys.exit(0)
    sys.exit(_main(sys.argv[1:]))
