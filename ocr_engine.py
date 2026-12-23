"""
ocr_engine.py  -  text reading (OCR) for Vision Suite.   (no Qt)

Four levels - pick the lowest one that reads your parts reliably:

  Level 1  FAST       no text search: the region is straightened, split into
                      lines and each line is read by the small reader.
                      Clean print, labels, ink-jet, text at a fixed place.
  Level 2  STANDARD   small text finder (any angle) + upside-down check +
                      small reader.  Text that moves / turns in the region.
  Level 3  ACCURATE   large finder + large reader + picture clean-up chosen
                      by the TEXT TYPE (laser, engraved, dot print, dirty..).
                      A weak line is read once more on a second clean-up.
  Level 4  MAXIMUM    several clean-ups x two readers x (0/90/180/270 when
                      weak), every reading votes per character.  Embossed,
                      cast aluminium, very dirty / low-contrast text.

Device: CUDA is used by itself when onnxruntime-gpu + a working NVIDIA
driver are present (checked with a real test run), else the CPU.
Set OCR_DEVICE=cpu|cuda|auto or call set_device().

Models (ONNX, PaddleOCR PP-OCRv6 / v5, Apache-2.0) live in ./ocr_models
next to this file (or OCR_MODEL_DIR).

    eng = get_engine()
    res = eng.read(roi_bgr, {"level": 2, "text_type": "laser"})
    res.text, res.lines, res.conf, res.time_ms
"""
import math
import os
import threading
import time
from collections import defaultdict

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:                     # pip install onnxruntime(-gpu)
    ort = None

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("OCR_MODEL_DIR", os.path.join(HERE, "ocr_models"))

LEVELS = [
    (1, "Level 1 - Fast",
     "Clean print at a fixed place and angle. Fastest (a few ms)."),
    (2, "Level 2 - Standard",
     "Text may move or turn in the region, several lines."),
    (3, "Level 3 - Accurate",
     "Laser marking, dot print, small misprints, dirty background."),
    (4, "Level 4 - Maximum",
     "Engraved, embossed, cast aluminium, very low contrast. Slowest."),
]

TEXT_TYPES = [
    ("auto", "Automatic"),
    ("printed", "Printed / label"),
    ("dot", "Ink-jet / dot matrix"),
    ("laser", "Laser marked"),
    ("engraved", "Engraved / scribed"),
    ("embossed", "Embossed / raised"),
    ("cast", "Cast (aluminium, plastic)"),
    ("dirty", "Dirty / uneven background"),
]

ROTATIONS = [
    ("auto", "Any angle (automatic)"),
    ("0", "Upright"),
    ("90", "Turned 90 deg (clockwise)"),
    ("180", "Upside down"),
    ("270", "Turned 270 deg (clockwise)"),
]

POLARITIES = [("auto", "Automatic"), ("dark", "Dark text on light"),
              ("light", "Light text on dark")]

DEFAULTS = {
    "level": 2,
    "text_type": "auto",
    "rotation": "auto",
    "polarity": "auto",
    "charset": "latin",     # latin = A-Z a-z 0-9 symbols | all = any language
    "allowed": "",          # only these characters ("" = the charset)
    "mask": "",             # format, e.g. AA-9999-99  (lines split by |)
    "multi_line": True,     # False: only the biggest line is read
    "min_char_h": 0,        # ignore text lines lower than this (px, 0 = off)
    "upscale": 0,           # 0 = automatic, else 1, 1.5, 2, 3
}

CONF_RETRY = 0.85           # level 3: a line below this is read again
CONF_ROTATE = 0.80          # level 4: whole region tried turned below this


def cfg_defaults(cfg=None):
    out = dict(DEFAULTS)
    for k, v in (cfg or {}).items():
        if k in DEFAULTS:
            out[k] = v
    try:
        out["level"] = min(4, max(1, int(out["level"])))
    except (TypeError, ValueError):
        out["level"] = 2
    if out["text_type"] not in dict(TEXT_TYPES):
        out["text_type"] = "auto"
    out["rotation"] = str(out["rotation"])
    if out["rotation"] not in dict(ROTATIONS):
        out["rotation"] = "auto"
    if out["polarity"] not in dict(POLARITIES):
        out["polarity"] = "auto"
    out["allowed"] = str(out["allowed"] or "")
    if out["charset"] not in ("latin", "all"):
        out["charset"] = "latin"
    out["mask"] = str(out["mask"] or "")
    out["multi_line"] = bool(out["multi_line"])
    for k in ("min_char_h", "upscale"):
        try:
            out[k] = max(0.0, float(out[k] or 0))
        except (TypeError, ValueError):
            out[k] = 0.0
    return out


# ============================================================== result
class OcrLine:
    __slots__ = ("text", "conf", "chars", "box", "raw", "_alts")

    def __init__(self, text, conf, chars, box, raw=None):
        self.text = text            # final text of the line
        self.conf = conf            # lowest character confidence 0..1
        self.chars = chars          # [(char, conf)]
        self.box = box              # 4x2 float32, region pixels
        self.raw = raw if raw is not None else text   # before mask fix
        self._alts = None

    def to_dict(self):
        return {"text": self.text, "conf": round(float(self.conf), 4),
                "box": [[round(float(x), 1), round(float(y), 1)]
                        for x, y in self.box],
                "raw": self.raw,
                "chars": [[c, round(float(p), 3)] for c, p in self.chars]}


class OcrResult:
    def __init__(self, lines=None, level=1, device="cpu", time_ms=0.0,
                 error=""):
        self.lines = lines or []
        self.level = level
        self.device = device
        self.time_ms = time_ms
        self.error = error
        self.fixed = 0              # characters changed by the format mask

    @property
    def text(self):
        return "\n".join(l.text for l in self.lines)

    @property
    def conf(self):
        return min((l.conf for l in self.lines), default=0.0)

    @property
    def read(self):
        return any(l.text for l in self.lines)

    def bbox(self):
        """(x0, y0, x1, y1) around all lines, None when nothing was read."""
        if not self.lines:
            return None
        pts = np.concatenate([l.box for l in self.lines])
        return (float(pts[:, 0].min()), float(pts[:, 1].min()),
                float(pts[:, 0].max()), float(pts[:, 1].max()))

    def to_dict(self):
        return {"text": self.text, "conf": round(float(self.conf), 4),
                "lines": [l.to_dict() for l in self.lines],
                "level": self.level, "device": self.device,
                "time_ms": round(float(self.time_ms), 1),
                "fixed": self.fixed, "error": self.error}


# ============================================================== device
_dev_lock = threading.Lock()
_device = None                  # (provider list, label)
_want = os.environ.get("OCR_DEVICE", "auto").lower()


def set_device(pref="auto"):
    """'auto' | 'cpu' | 'cuda'.  Takes effect for new sessions."""
    global _device, _want
    with _dev_lock:
        _want = str(pref or "auto").lower()
        _device = None
    _Models.reset()


def _probe_cuda():
    """True when CUDA really runs (a session is built and run once)."""
    if ort is None or "CUDAExecutionProvider" not in \
            ort.get_available_providers():
        return False, "onnxruntime-gpu not installed"
    try:
        if hasattr(ort, "preload_dlls"):       # cuDNN / CUDA from pip wheels
            try:
                ort.preload_dlls()
            except Exception:                  # noqa: BLE001
                pass
        f = os.path.join(MODEL_DIR, "cls_v5.onnx")
        so = ort.SessionOptions()
        so.log_severity_level = 3
        s = ort.InferenceSession(f, so, providers=[
            "CUDAExecutionProvider", "CPUExecutionProvider"])
        if s.get_providers()[0] != "CUDAExecutionProvider":
            return False, "CUDA driver / cuDNN not usable"
        s.run(None, {s.get_inputs()[0].name:
                     np.zeros((1, 3, 48, 192), np.float32)})
        return True, ""
    except Exception as e:                     # noqa: BLE001
        return False, f"CUDA test failed: {str(e).splitlines()[0][:120]}"


def device():
    """(providers, label) - decided once, then cached."""
    global _device
    with _dev_lock:
        if _device is not None:
            return _device
        if ort is None:
            _device = ([], "no onnxruntime")
            return _device
        why = ""
        if _want in ("auto", "cuda", "gpu"):
            ok, why = _probe_cuda()
            if ok:
                name = ""
                try:
                    import subprocess
                    name = subprocess.run(
                        ["nvidia-smi", "--query-gpu=name",
                         "--format=csv,noheader"], capture_output=True,
                        text=True, timeout=3).stdout.strip().splitlines()[0]
                except Exception:              # noqa: BLE001
                    pass
                _device = (["CUDAExecutionProvider", "CPUExecutionProvider"],
                           f"GPU (CUDA{' ' + name if name else ''})")
                return _device
        lbl = "CPU"
        if _want in ("cuda", "gpu") or (_want == "auto" and why and
                                        "not installed" not in why):
            lbl += f" ({why})"
        _device = (["CPUExecutionProvider"], lbl)
        return _device


def device_label():
    return device()[1]


def on_gpu():
    return "CUDAExecutionProvider" in device()[0]


# ============================================================== models
class _Models:
    _lock = threading.Lock()
    _sess = {}

    @classmethod
    def reset(cls):
        with cls._lock:
            cls._sess = {}

    @classmethod
    def get(cls, fname):
        with cls._lock:
            s = cls._sess.get(fname)
            if s is not None:
                return s
            path = os.path.join(MODEL_DIR, fname)
            if not os.path.isfile(path):
                raise RuntimeError(f"OCR model missing: {path}")
            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.graph_optimization_level = \
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            th = int(os.environ.get("OCR_THREADS", "0") or 0)
            if th:
                so.intra_op_num_threads = th
            s = ort.InferenceSession(path, so, providers=device()[0])
            cls._sess[fname] = s
            return s


_dicts = {}


def _charset(fname):
    if fname not in _dicts:
        with open(os.path.join(MODEL_DIR, fname), encoding="utf-8") as f:
            chars = [ln.rstrip("\n").rstrip("\r") for ln in f]
        _dicts[fname] = ["<blank>"] + chars + [" "]
    return _dicts[fname]


# which files each level uses
REC = {"tiny": ("rec_v6_tiny.onnx", "ppocrv6_tiny_dict.txt"),
       "small": ("rec_v6_small.onnx", "ppocrv6_dict.txt"),
       "v5": ("rec_v5_mobile.onnx", "ppocrv5_dict.txt")}
DET = {"tiny": "det_v6_tiny.onnx", "small": "det_v6_small.onnx"}
CLS = "cls_v5.onnx"

# letters that are mixed up most often (for the format mask)
TO_DIGIT = {"O": "0", "o": "0", "D": "0", "Q": "0", "U": "0", "I": "1",
            "l": "1", "i": "1", "L": "1", "|": "1", "!": "1", "J": "1",
            "Z": "2", "z": "2", "E": "3", "A": "4", "h": "4", "S": "5",
            "s": "5", "G": "6", "b": "6", "T": "7", "Y": "7", "B": "8",
            "&": "8", "g": "9", "q": "9", "P": "9"}
TO_ALPHA = {"0": "O", "1": "I", "2": "Z", "3": "B", "4": "A", "5": "S",
            "6": "G", "7": "T", "8": "B", "9": "g"}


# ============================================================== recognizer
class Recognizer:
    def __init__(self, kind="tiny"):
        self.model, self.dict = REC[kind]
        self.kind = kind

    def _allowed_idx(self, allowed):
        chars = _charset(self.dict)
        if not allowed:
            return None
        hit = getattr(self, "_aidx", {}).get(allowed)
        if hit is not None:
            return hit
        want = set(allowed)
        idx = [0] + [i for i, c in enumerate(chars) if i and c in want]
        arr = np.array(idx, dtype=np.int64)
        if not hasattr(self, "_aidx"):
            self._aidx = {}
        self._aidx[allowed] = arr
        return arr

    @staticmethod
    def _prep(img, width):
        h, w = img.shape[:2]
        nw = max(8, min(width, int(math.ceil(48.0 * w / max(1, h)))))
        r = cv2.resize(img, (nw, 48), interpolation=cv2.INTER_LINEAR)
        out = np.zeros((3, 48, width), np.float32)
        out[:, :, :nw] = (r.astype(np.float32).transpose(2, 0, 1)
                          / 127.5 - 1.0)
        return out

    def read(self, crops, allowed=""):
        """crops: list of BGR line pictures -> [(text, conf, chars, alts)]
        alts: per character [(char, prob)] top 3 (for the format mask)."""
        if not crops:
            return []
        sess = _Models.get(self.model)
        chars = _charset(self.dict)
        aidx = self._allowed_idx(allowed)
        ratios = [c.shape[1] / max(1, c.shape[0]) for c in crops]
        order = np.argsort(ratios)
        out = [None] * len(crops)
        B = 8
        for s in range(0, len(order), B):
            ids = order[s:s + B]
            width = int(math.ceil(max(48 * ratios[i] for i in ids) / 8) * 8)
            width = max(48, min(width, 2400))
            batch = np.stack([self._prep(crops[i], width) for i in ids])
            prob = sess.run(None, {sess.get_inputs()[0].name: batch})[0]
            for k, i in enumerate(ids):
                out[i] = self._decode(prob[k], chars, aidx)
        return out

    @staticmethod
    def _decode(p, chars, aidx):
        if aidx is not None:
            p = p[:, aidx]
            p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-9)
        best = p.argmax(axis=1)
        text, confs, alts = [], [], []
        prev = 0
        for t, b in enumerate(best):
            if b != 0 and b != prev:
                top = np.argsort(p[t])[::-1][:3]
                ci = int(aidx[b]) if aidx is not None else int(b)
                text.append(chars[ci])
                confs.append(float(p[t, b]))
                alts.append([(chars[int(aidx[j]) if aidx is not None
                                    else int(j)], float(p[t, j]))
                             for j in top if j != 0])
            elif b != 0 and b == prev:       # same character, later frame
                confs[-1] = max(confs[-1], float(p[t, b]))
            prev = b
        # leading / trailing spaces are not text
        while text and text[0] == " ":
            text.pop(0), confs.pop(0), alts.pop(0)
        while text and text[-1] == " ":
            text.pop(), confs.pop(), alts.pop()
        sure = [p for c, p in zip(text, confs) if c != " "]
        conf = min(sure) if sure else 0.0
        return ("".join(text), conf, list(zip(text, confs)), alts)


# ============================================================== detector
class Detector:
    def __init__(self, kind="tiny", limit=960, thresh=0.3, box_thresh=0.5,
                 unclip=1.6):
        self.model = DET[kind]
        self.limit, self.thresh = limit, thresh
        self.box_thresh, self.unclip = box_thresh, unclip

    def find(self, img):
        """-> list of 4x2 float32 boxes (clockwise from top-left)."""
        h, w = img.shape[:2]
        s = min(1.0, self.limit / max(h, w))
        nh = max(32, int(round(h * s / 32)) * 32)
        nw = max(32, int(round(w * s / 32)) * 32)
        r = cv2.resize(img, (nw, nh)).astype(np.float32) / 255.0
        r = (r - np.array([0.485, 0.456, 0.406], np.float32)) / \
            np.array([0.229, 0.224, 0.225], np.float32)
        sess = _Models.get(self.model)
        pred = sess.run(None, {sess.get_inputs()[0].name:
                               r.transpose(2, 0, 1)[None]})[0][0, 0]
        bitmap = (pred > self.thresh).astype(np.uint8)
        cnts, _ = cv2.findContours(bitmap, cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)
        fx, fy = w / float(nw), h / float(nh)
        boxes = []
        for c in cnts:
            if len(c) < 4:
                continue
            rect = cv2.minAreaRect(c)
            if min(rect[1]) < 3:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            m = np.zeros((bh, bw), np.uint8)
            cv2.fillPoly(m, [c - (x, y)], 1)
            score = float(cv2.mean(pred[y:y + bh, x:x + bw], m)[0])
            if score < self.box_thresh:
                continue
            area = rect[1][0] * rect[1][1]
            peri = 2 * (rect[1][0] + rect[1][1])
            d = area * self.unclip / max(peri, 1e-6)
            rect = (rect[0], (rect[1][0] + 2 * d, rect[1][1] + 2 * d),
                    rect[2])
            if min(rect[1]) < 5:
                continue
            box = cv2.boxPoints(rect)
            box[:, 0] = np.clip(box[:, 0] * fx, 0, w - 1)
            box[:, 1] = np.clip(box[:, 1] * fy, 0, h - 1)
            boxes.append(_order(box))
        return boxes


def _order(pts):
    pts = np.asarray(pts, np.float32)
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    tl, br = pts[np.argmin(s)], pts[np.argmax(s)]
    tr, bl = pts[np.argmin(d)], pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], np.float32)


def _crop(img, box):
    """Straightened picture of one text box (vertical text turned)."""
    box = _order(box)
    w = int(round(max(np.linalg.norm(box[0] - box[1]),
                      np.linalg.norm(box[2] - box[3]))))
    h = int(round(max(np.linalg.norm(box[0] - box[3]),
                      np.linalg.norm(box[1] - box[2]))))
    w, h = max(w, 2), max(h, 2)
    M = cv2.getPerspectiveTransform(
        box, np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32))
    c = cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE)
    if h > 1.5 * w:                       # vertical line of text
        c = cv2.rotate(c, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return c


class AngleCheck:
    """0 / 180 degree check of a text line."""

    def flipped(self, crops, min_p=0.9):
        if not crops:
            return []
        sess = _Models.get(CLS)
        batch = []
        for c in crops:
            h, w = c.shape[:2]
            nw = max(8, min(192, int(math.ceil(48.0 * w / max(1, h)))))
            r = cv2.resize(c, (nw, 48))
            pad = np.zeros((3, 48, 192), np.float32)
            pad[:, :, :nw] = r.astype(np.float32).transpose(2, 0, 1) \
                / 127.5 - 1.0
            batch.append(pad)
        p = sess.run(None, {sess.get_inputs()[0].name: np.stack(batch)})[0]
        return [bool(q[1] > q[0] and q[1] >= min_p) for q in p]


# ============================================================== clean-ups
def _odd(n):
    n = int(max(3, n))
    return n if n % 2 else n + 1


def _flatten(g, size=None):
    """Remove uneven light / dirt shading (divide by the background)."""
    h, w = g.shape[:2]
    k = size or max(15, min(h, w) // 3)
    small = cv2.resize(g, (max(8, w // 4), max(8, h // 4)),
                       interpolation=cv2.INTER_AREA)
    bg = cv2.medianBlur(small, _odd(k // 4) if k // 4 < 255 else 255)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(g, np.maximum(bg, 1), scale=200)


def _clahe(g, clip=2.5):
    return cv2.createCLAHE(clip, (8, 8)).apply(g)


def _dots(g, k=None, f=1.0):
    """Join the dots of ink-jet / dot-matrix print into strokes.  The
    kernel follows the picture size (a dot pitch is ~1/7 of a letter)."""
    if k is None:
        k = _odd(f * min(g.shape[:2]) / 16.0)
    dark = cv2.mean(g)[0] > 127                # usual: dark dots on light
    e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    op = cv2.MORPH_OPEN if dark else cv2.MORPH_CLOSE
    return cv2.GaussianBlur(cv2.morphologyEx(g, op, e), (3, 3), 0)


def _hat(g, light):
    """Top-hat (light strokes) / black-hat (dark strokes), stretched."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                  (_odd(min(g.shape[:2]) // 4),) * 2)
    t = cv2.morphologyEx(g, cv2.MORPH_TOPHAT if light else
                         cv2.MORPH_BLACKHAT, k)
    t = cv2.normalize(t, None, 0, 255, cv2.NORM_MINMAX)
    return 255 - t                                # dark text on white


def _relief(g):
    """Embossed / cast text under side light: edges of the relief."""
    b = cv2.GaussianBlur(g, (0, 0), 1.2)
    gx = cv2.Sobel(b, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(b, cv2.CV_16S, 0, 1, ksize=3)
    m = cv2.addWeighted(cv2.convertScaleAbs(gx), 0.5,
                        cv2.convertScaleAbs(gy), 0.5, 0)
    m = cv2.normalize(m, None, 0, 255, cv2.NORM_MINMAX)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (3, 3)))
    return 255 - m


def variants(gray, text_type, n):
    """The first n clean-ups for this text type (first = the main one)."""
    t = text_type
    F = lambda: _clahe(_flatten(gray))            # noqa: E731
    table = {
        "auto": [lambda: gray, F, lambda: _clahe(gray), lambda: _dots(gray),
                 lambda: _hat(gray, False), lambda: _relief(gray)],
        "printed": [lambda: gray, lambda: _clahe(gray), F],
        "dot": [lambda: _dots(gray), lambda: _dots(gray, f=1.3),
                lambda: _clahe(_dots(gray)), lambda: gray],
        "laser": [lambda: _clahe(gray), F, lambda: gray,
                  lambda: _hat(gray, True)],
        "engraved": [F, lambda: _clahe(gray), lambda: _hat(gray, False),
                     lambda: _hat(gray, True), lambda: gray],
        "embossed": [F, lambda: _relief(gray), lambda: _hat(gray, True),
                     lambda: _hat(gray, False), lambda: gray],
        "cast": [F, lambda: _relief(gray), lambda: _hat(gray, False),
                 lambda: _hat(gray, True), lambda: gray],
        "dirty": [lambda: _clahe(_flatten(cv2.medianBlur(gray, 3))),
                  F, lambda: gray, lambda: _hat(gray, False)],
    }[t]
    return [f() for f in table[:max(1, n)]]


def _bgr(g):
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) if g.ndim == 2 else g


# ============================================================== level 1
def _split_lines(gray, polarity, min_h):
    """Lines of an upright, clean region (projection of the ink)."""
    h, w = gray.shape[:2]
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if polarity == "dark" or (polarity == "auto" and
                              cv2.countNonZero(bw) > bw.size / 2):
        bw = 255 - bw                       # ink = white
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    prof = (bw > 0).sum(axis=1)
    on = prof > max(1, 0.01 * w)
    rows, start = [], None
    for y, v in enumerate(list(on) + [False]):
        if v and start is None:
            start = y
        elif not v and start is not None:
            if y - start >= max(4, min_h):
                rows.append((start, y))
            start = None
    if not rows:
        return [(0, h)], bw
    # join pieces split by a gap that is far smaller than a line
    hmed = float(np.median([b - a for a, b in rows]))
    merged = [list(rows[0])]
    for a, b in rows[1:]:
        if a - merged[-1][1] < 0.2 * hmed:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged
            if b - a >= max(0.35 * hmed, 4, min_h)], bw


def _deskew(gray, bw):
    """Small turn (|a| <= 30 deg) from the ink layout; -> (gray, angle)."""
    pts = cv2.findNonZero(bw)
    if pts is None or len(pts) < 20:
        return gray, 0.0
    (cx, cy), (rw, rh), a = cv2.minAreaRect(pts)
    if rw < rh:
        a -= 90
    if abs(a) < 0.7 or abs(a) > 30:
        return gray, 0.0
    h, w = gray.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE), a


# ============================================================== engine
_ROT = {"90": cv2.ROTATE_90_COUNTERCLOCKWISE, "180": cv2.ROTATE_180,
        "270": cv2.ROTATE_90_CLOCKWISE}


def _rot_box_back(box, rot, w, h):
    """Box found in a picture turned by `rot` -> original region pixels.
    w, h = size of the ORIGINAL region."""
    b = np.asarray(box, np.float32).copy()
    if rot == "90":            # turned counter-clockwise to make it upright
        x, y = b[:, 0].copy(), b[:, 1].copy()
        b[:, 0], b[:, 1] = w - 1 - y, x
    elif rot == "270":
        x, y = b[:, 0].copy(), b[:, 1].copy()
        b[:, 0], b[:, 1] = y, h - 1 - x
    elif rot == "180":
        b[:, 0], b[:, 1] = w - 1 - b[:, 0], h - 1 - b[:, 1]
    return b


LATIN = "".join(chr(c) for c in range(33, 127)) + " "


def allowed_chars(cfg):
    """The characters the reader may give for this config ('' = any)."""
    if cfg["allowed"]:
        return cfg["allowed"]
    return LATIN if cfg["charset"] == "latin" else ""


class OcrEngine:
    def __init__(self):
        self.rec = {k: Recognizer(k) for k in REC}
        self.det = {"tiny": Detector("tiny", limit=736, box_thresh=0.45),
                    "small": Detector("small", limit=1280, box_thresh=0.5)}
        self.cls = AngleCheck()

    # -- public -----------------------------------------------------------
    def read(self, roi, cfg=None):
        cfg = cfg_defaults(cfg)
        t0 = time.perf_counter()
        res = OcrResult(level=cfg["level"], device=device_label())
        if roi is None or roi.size == 0 or ort is None:
            res.error = ("no picture" if ort is not None else
                         "onnxruntime is not installed")
            return res
        try:
            img = roi if roi.ndim == 3 else _bgr(roi)
            H, W = img.shape[:2]
            fixed_rot = cfg["rotation"] if cfg["rotation"] != "auto" \
                else None
            if fixed_rot and fixed_rot != "0":
                img = cv2.rotate(img, _ROT[fixed_rot])
            lines = self._run_level(img, cfg)
            if fixed_rot and fixed_rot != "0":
                for l in lines:
                    l.box = _rot_box_back(l.box, fixed_rot, W, H)
            res.lines = self._finish(lines, cfg, res)
        except Exception as e:                 # noqa: BLE001
            res.error = f"{type(e).__name__}: {e}"
            res.lines = []
        res.time_ms = 1000 * (time.perf_counter() - t0)
        return res

    def warmup(self, levels=(1, 2, 3, 4)):
        dummy = np.full((64, 256, 3), 255, np.uint8)
        cv2.putText(dummy, "AB12", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    (0, 0, 0), 2)
        for lv in levels:
            self.read(dummy, {"level": lv, "rotation": "0"})

    # -- levels -----------------------------------------------------------
    def _scale(self, img, cfg, target_h=32):
        """Small text is enlarged so the finder sees it (factor, picture)."""
        f = cfg["upscale"]
        if not f:
            h = min(img.shape[:2])
            f = 1.0 if h >= 96 else min(3.0, 96.0 / max(h, 1))
        if f != 1.0:
            img = cv2.resize(img, None, fx=f, fy=f,
                             interpolation=cv2.INTER_CUBIC)
        return f, img

    def _run_level(self, img, cfg):
        lv = cfg["level"]
        if lv == 1:
            return self._level1(img, cfg)
        if lv == 2:
            return self._detect_read(img, cfg, "tiny", "tiny", 1)
        if lv == 3:
            return self._detect_read(img, cfg, "small", "small", 2)
        return self._level4(img, cfg)

    def _level1(self, img, cfg):
        H, W = img.shape[:2]
        if cfg["rotation"] == "auto" and H > 1.6 * W:   # vertical text
            lines = self._level1_upright(
                cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), cfg)
            for l in lines:
                l.box = _rot_box_back(l.box, "90", W, H)
            return lines
        return self._level1_upright(img, cfg)

    def _level1_upright(self, img, cfg):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g = variants(gray, cfg["text_type"], 1)[0]
        rows, bw = _split_lines(g, cfg["polarity"], cfg["min_char_h"])
        ang = 0.0
        if cfg["rotation"] == "auto":
            g2, ang = _deskew(g, bw)
            if ang:
                g = g2
                rows, bw = _split_lines(g, cfg["polarity"],
                                        cfg["min_char_h"])
        h, w = g.shape[:2]
        crops, boxes = [], []
        for a, b in rows:
            pad = max(2, int(0.15 * (b - a)))
            y0, y1 = max(0, a - pad), min(h, b + pad)
            cols = np.where(bw[a:b].any(axis=0))[0]
            x0 = max(0, int(cols[0]) - pad) if len(cols) else 0
            x1 = min(w, int(cols[-1]) + pad + 1) if len(cols) else w
            crops.append(_bgr(g[y0:y1, x0:x1]))
            boxes.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                                  np.float32))
        if cfg["rotation"] == "auto" and crops:
            flips = self.cls.flipped(crops)
            if sum(flips) > len(flips) / 2:          # region upside down
                crops = [cv2.rotate(c, cv2.ROTATE_180) for c in crops][::-1]
                boxes = boxes[::-1]
        if ang:                                       # boxes back to region
            M = cv2.invertAffineTransform(cv2.getRotationMatrix2D(
                (w / 2, h / 2), ang, 1.0))
            boxes = [cv2.transform(b[None], M)[0] for b in boxes]
        reads = self.rec["tiny"].read(crops, allowed_chars(cfg))
        return [self._line(r, b) for r, b in zip(reads, boxes)]

    def _detect_read(self, img, cfg, det, rec, n_var, extra_rot=True):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        var = variants(gray, cfg["text_type"], n_var)
        f, big = self._scale(_bgr(var[0]), cfg)
        boxes = self.det[det].find(big)
        boxes = [b / f for b in boxes]
        if cfg["min_char_h"]:
            boxes = [b for b in boxes if _box_h(b) >= cfg["min_char_h"]]
        if not boxes:
            return []
        crops = [_crop(_bgr(var[0]), b) for b in boxes]
        if cfg["rotation"] == "auto":
            flips = self.cls.flipped(crops)
            crops = [cv2.rotate(c, cv2.ROTATE_180) if fl else c
                     for c, fl in zip(crops, flips)]
        else:
            flips = [False] * len(crops)
        reads = self.rec[rec].read(crops, allowed_chars(cfg))
        lines = [self._line(r, b) for r, b in zip(reads, boxes)]
        if n_var > 1:                               # weak line: 2nd clean-up
            weak = [i for i, l in enumerate(lines) if l.conf < CONF_RETRY]
            if weak:
                c2 = []
                for i in weak:
                    c = _crop(_bgr(var[1]), boxes[i])
                    c2.append(cv2.rotate(c, cv2.ROTATE_180) if flips[i]
                              else c)
                r2 = self.rec[rec].read(c2, allowed_chars(cfg))
                for i, r in zip(weak, r2):
                    if r[1] > lines[i].conf and r[0]:
                        lines[i] = self._line(r, boxes[i])
        return lines

    def _level4(self, img, cfg):
        lines, best = self._vote_pass(img, cfg), None
        score = _score(lines)
        if cfg["rotation"] == "auto" and (not lines or score < CONF_ROTATE):
            H, W = img.shape[:2]
            best = (score, lines)
            for rot in ("90", "270"):
                alt = self._vote_pass(cv2.rotate(img, _ROT[rot]), cfg)
                s = _score(alt)
                if s > best[0] + 0.05:
                    for l in alt:
                        l.box = _rot_box_back(l.box, rot, W, H)
                    best = (s, alt)
            lines = best[1]
        return lines

    def _vote_pass(self, img, cfg):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        var = [_bgr(v) for v in variants(gray, cfg["text_type"], 5)]
        # boxes: union of the finder on the two main clean-ups
        boxes = []
        for v in var[:2]:
            f, big = self._scale(v, cfg)
            boxes += [b / f for b in self.det["small"].find(big)]
        boxes = _merge_boxes(boxes)
        if cfg["min_char_h"]:
            boxes = [b for b in boxes if _box_h(b) >= cfg["min_char_h"]]
        if not boxes:
            return []
        if cfg["rotation"] == "auto":
            flips = self.cls.flipped([_crop(var[0], b) for b in boxes],
                                     min_p=0.8)
        else:
            flips = [False] * len(boxes)
        lines = []
        for b, fl in zip(boxes, flips):
            crops = []
            for v in var:
                c = _crop(v, b)
                crops.append(cv2.rotate(c, cv2.ROTATE_180) if fl else c)
            cands = []
            for rk in ("small", "v5"):
                cands += self.rec[rk].read(crops, allowed_chars(cfg))
            lines.append(self._line(_vote(cands, cfg["mask"]), b))
        return lines

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _line(read, box):
        text, conf, chars, alts = read
        ln = OcrLine(text, conf, chars, np.asarray(box, np.float32))
        ln._alts = alts                      # noqa: SLF001 (mask fix)
        return ln

    def _finish(self, lines, cfg, res):
        lines = [l for l in lines if l.text.strip()]
        lines = _reading_order(lines)
        if not cfg["multi_line"] and lines:
            lines = [max(lines, key=lambda l: _box_h(l.box) *
                         _box_w(l.box))]
        masks = [m.strip() for m in cfg["mask"].split("|")] \
            if cfg["mask"].strip() else []
        if masks:
            for i, l in enumerate(lines):
                m = masks[i] if i < len(masks) else masks[-1]
                new, n = apply_mask(l.text, m, getattr(l, "_alts", None))
                if n:
                    l.raw, l.text = l.text, new
                    res.fixed += n
        return lines


def _box_h(b):
    b = _order(b)
    return float(max(np.linalg.norm(b[0] - b[3]), np.linalg.norm(b[1] - b[2])))


def _box_w(b):
    b = _order(b)
    return float(max(np.linalg.norm(b[0] - b[1]), np.linalg.norm(b[2] - b[3])))


def _score(lines):
    if not lines:
        return 0.0
    n = sum(len(l.text) for l in lines)
    return sum(l.conf * len(l.text) for l in lines) / max(n, 1)


def _merge_boxes(boxes, iou_min=0.3):
    """Boxes of the same line found twice -> one (their outer box)."""
    out = []
    for b in sorted(boxes, key=lambda b: -cv2.contourArea(b)):
        r = cv2.boundingRect(b.astype(np.int32))
        for i, (o, orr) in enumerate(out):
            ix = max(0, min(r[0] + r[2], orr[0] + orr[2]) - max(r[0], orr[0]))
            iy = max(0, min(r[1] + r[3], orr[1] + orr[3]) - max(r[1], orr[1]))
            inter = ix * iy
            small = min(r[2] * r[3], orr[2] * orr[3])
            if small and inter / small > iou_min:
                pts = np.concatenate([o, b])
                out[i] = (_order(cv2.boxPoints(cv2.minAreaRect(pts))), orr)
                break
        else:
            out.append((b, r))
    return [b for b, _ in out]


def _reading_order(lines):
    """Top to bottom along the main text direction, then left to right."""
    if len(lines) < 2:
        return lines
    angs = []
    for l in lines:
        b = _order(l.box)
        v = b[1] - b[0]
        angs.append(math.atan2(float(v[1]), float(v[0])))
    a = float(np.median(angs))
    ca, sa = math.cos(-a), math.sin(-a)
    keyed = []
    for l in lines:
        c = l.box.mean(axis=0)
        keyed.append((c[0] * ca - c[1] * sa, c[0] * sa + c[1] * ca,
                      _box_h(l.box), l))
    keyed.sort(key=lambda k: k[1])
    rows = []
    for k in keyed:
        if rows and abs(k[1] - rows[-1][-1][1]) < 0.5 * max(k[2], 1):
            rows[-1].append(k)
        else:
            rows.append([k])
    out = []
    for r in rows:
        out += [k[3] for k in sorted(r, key=lambda k: k[0])]
    return out


def _vote(cands, mask=""):
    """Many readings of one line -> one (text, conf, chars, alts).
    A reading votes with its confidence squared, so a few sure readings beat
    many unsure ones.  Spaces do not vote; they come from the surest
    reading of the winning text."""
    cands = [c for c in cands if c[0].strip()]
    if not cands:
        return ("", 0.0, [], [])
    masks = [m.replace(" ", "") for m in mask.split("|") if m.strip()]

    def strip(c):
        keep = [i for i, ch in enumerate(c[0]) if ch != " "]
        return ("".join(c[0][i] for i in keep), [c[2][i][1] for i in keep])
    groups = defaultdict(list)
    for c in cands:
        groups[strip(c)[0]].append(c)

    def gscore(k):
        s = sum(max(c[1], 0.05) ** 2 for c in groups[k])
        if masks and any(mask_ok(k, m) for m in masks):
            s *= 3.0
        return s
    key = max(groups, key=gscore)
    best = max(groups[key], key=lambda c: c[1])
    same = [strip(c) + (c[1],) for c in cands if len(strip(c)[0]) == len(key)]
    voted, vconf, valts = [], [], []
    for i in range(len(key)):
        w = defaultdict(float)
        top = defaultdict(float)
        for t, ps, cc in same:          # whole-reading sureness x char
            w[t[i]] += max(cc, 0.05) ** 2 * ps[i]
            top[t[i]] = max(top[t[i]], ps[i])
        ch = max(w, key=w.get)
        tot = sum(w.values())
        voted.append(ch)
        vconf.append(float(top[ch] * (0.6 + 0.4 * w[ch] / tot)))
        valts.append(sorted(((k, v / tot) for k, v in w.items()),
                            key=lambda t: -t[1])[:3])
    # put the spaces of the surest reading back
    text, chars, alts, j = [], [], [], 0
    for ch, (_c, p) in zip(best[0], best[2]):
        if ch == " ":
            text.append(" ")
            chars.append((" ", p))
            alts.append([(" ", 1.0)])
        elif j < len(voted):
            text.append(voted[j])
            chars.append((voted[j], vconf[j]))
            alts.append(valts[j])
            j += 1
    conf = min((p for c, p in chars if c != " "), default=0.0)
    return ("".join(text), conf, chars, alts)


# ============================================================== format mask
def _cls(ch):
    return "9" if ch.isdigit() else "A" if ch.isalpha() else "#"


def mask_ok(text, mask):
    """Format check.  A letter, 9 digit, X letter or digit, ? any,
    anything else must be that very character."""
    if len(text) != len(mask):
        return False
    for c, m in zip(text, mask):
        if m == "?" or (m == "9" and c.isdigit()) or \
                (m == "A" and c.isalpha()) or \
                (m == "X" and c.isalnum()) or c == m:
            continue
        return False
    return True


def apply_mask(text, mask, alts=None):
    """Fix characters that do not fit the format (O->0 where a digit must
    be, ...).  Spaces in the text are ignored when the mask has none.
    -> (text, number of changed characters)."""
    if not mask:
        return text, 0
    if alts and len(alts) != len(text):
        alts = None
    if " " not in mask:
        if alts:
            alts = [a for c, a in zip(text, alts) if c != " "]
        t = text.replace(" ", "")
    else:
        t = text
    if len(t) != len(mask):
        return text, 0
    out, n = [], 0
    for i, (c, m) in enumerate(zip(t, mask)):
        want = {"9": str.isdigit, "A": str.isalpha, "X": str.isalnum}.get(m)
        if m == "?" or (want and want(c)) or (want is None and c == m):
            out.append(c)
            continue
        new = None
        if want and alts:                        # the reader's 2nd choice
            for ch, _p in alts[i]:
                if want(ch):
                    new = ch
                    break
        if new is None and m == "9":
            new = TO_DIGIT.get(c)
        elif new is None and m == "A":
            new = TO_ALPHA.get(c)
        elif new is None and want is None:       # a fixed character
            new = m
        if new is None:
            out.append(c)
            continue
        out.append(new)
        n += 1
    return "".join(out), n


# ============================================================== shared engine
_engine = None
_eng_lock = threading.Lock()


def get_engine():
    global _engine
    with _eng_lock:
        if _engine is None:
            _engine = OcrEngine()
        return _engine


def available():
    """(True, '') or (False, why)."""
    if ort is None:
        return False, ("onnxruntime is not installed:  pip install "
                       "onnxruntime   (NVIDIA GPU: onnxruntime-gpu)")
    miss = [f for f in [*DET.values(), CLS] + [m for m, _ in REC.values()]
            + [d for _, d in REC.values()]
            if not os.path.isfile(os.path.join(MODEL_DIR, f))]
    if miss:
        return False, (f"OCR model files missing in {MODEL_DIR}: "
                       + ", ".join(miss))
    return True, ""


def draw(img, res, ok=None):
    """Lines with their text on a copy of the region."""
    out = img.copy() if img.ndim == 3 else _bgr(img)
    col = (0, 200, 0) if ok else (0, 0, 255) if ok is False \
        else (0, 200, 255)
    th = max(1, int(round(min(out.shape[:2]) / 160)))
    for l in res.lines:
        cv2.polylines(out, [l.box.astype(np.int32)], True, col, th + 1)
        x, y = l.box[:, 0].min(), l.box[:, 1].min()
        fs = max(0.35, min(0.8, _box_h(l.box) / 70))
        lab = f"{l.text}  {100 * l.conf:.0f}%"
        (tw, tht), _b = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        ty = int(y) - 4 if y - 4 - tht > 0 else int(l.box[:, 1].max()) + tht + 4
        cv2.rectangle(out, (int(x), ty - tht - 3), (int(x) + tw + 4, ty + 3),
                      (0, 0, 0), -1)
        cv2.putText(out, lab, (int(x) + 2, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    fs, col, 1, cv2.LINE_AA)
    return out


def suggest_level(images, cfg=None, expected=None, min_conf=0.0):
    """Run levels 1-4 on sample pictures.  expected: list of the right
    texts (None = level 4's reading is taken as right).
    -> [{level, correct, total, avg_ms, max_ms, min_conf}], best level."""
    eng = get_engine()
    base = cfg_defaults(cfg)
    imgs = [i for i in images if i is not None and i.size]
    if not imgs:
        return [], None
    eng.warmup()                     # first run of a model is slow
    runs = {lv: [eng.read(i, dict(base, level=lv)) for i in imgs]
            for lv in (4, 3, 2, 1)}
    truth = expected or [r.text for r in runs[4]]
    rows, best = [], None

    def norm(s):
        return "".join(str(s).split()).upper()
    for lv in (1, 2, 3, 4):
        rs = runs[lv]
        good = sum(1 for r, t in zip(rs, truth)
                   if norm(r.text) == norm(t) and r.read
                   and r.conf >= min_conf)
        ts = [r.time_ms for r in rs]
        rows.append({"level": lv, "correct": good, "total": len(rs),
                     "avg_ms": float(np.mean(ts)), "max_ms": float(max(ts)),
                     "min_conf": float(min(r.conf for r in rs))})
        if best is None and good == len(rs):
            best = lv
    return rows, best
