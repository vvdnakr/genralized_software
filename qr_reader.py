"""
qr_reader.py  -  accurate, repeatable QR-code reading from camera frames.

Why this is more reliable than a single ``decode(frame)`` call
--------------------------------------------------------------
1. Up to FOUR decoders, tried in order, so a code that one engine misses is
   usually caught by the next:
       pyzbar / ZBar         fast, very robust on clean industrial codes
       ZXing-C++             (only if zxing-cpp is installed) best on
                             de-blurred small codes
       OpenCV WeChat QR      (only if opencv-contrib is installed) best on
                             small / blurred / low-contrast codes
       OpenCV QR detector    always available (ArUco variant when present)
2. PRE-PROCESSING ladder per frame (cheapest first, stops at the first hit):
   quiet-zone padding, up-scaling of small codes, CLAHE, Otsu, adaptive
   threshold, unsharp mask, denoise + Otsu, inverted (light-on-dark).
   If that fails, a ZOOM stage locates the code (detection works on codes
   too blurred / small to decode), paints everything around it white (fixes
   arrows / text printed inside the quiet zone), enlarges it and runs a
   stronger sharpen + threshold ladder on all backends.  Before that, a
   DE-BLUR stage (Richardson-Lucy deconvolution) restores codes whose
   modules are only ~3 px wide and smeared together.  A last stage tries
   single colour channels (cheap cameras smear colour fringes into the code).
   Optional WeChat CNN QR models (folder ``wechat_models`` or
   ``wechat_models.zip`` next to this file) make WeChat better on small
   codes.  OpenCV 4.x uses the 4 Caffe files (detect/sr .prototxt +
   .caffemodel); OpenCV 5.x needs detect.onnx + sr.onnx.  Check
   ``wechat_status()`` / ``available_backends()`` ('wechat+cnn' = loaded).
3. MULTI-FRAME CONSENSUS (the part that gives repeatability): a value is
   only accepted when it has been decoded from ``min_agree`` DIFFERENT
   camera frames and no other value ties or beats it.  A single lucky /
   corrupted decode can therefore never be returned as the result.
4. FRESH FRAMES ONLY: frames are identified by a sequence number, frames
   that were captured before the scan started are ignored, and the same
   frame is never counted twice.
5. RULES (optional): exact length and/or starting characters.  A code that
   decodes but breaks the rules is reported as a failure with the value in
   the message, so the operator sees *why*.

Public API
----------
    QrRules(length=0, starts_with="")           0 / "" = not checked
    QrReader().read_stream(frame_source, rules, roi_norm, timeout_s, ...)
    QrReader().read_image(image, rules, roi_norm)
    norm_from_rect(rect, frame_w, frame_h) / rect_from_norm(norm, w, h)
    available_backends()
    wechat_status()          -> ('cnn' | 'plain' | None, explanation)

``frame_source()`` must return ``(seq, frame_bgr)``.  ``seq`` is an int that
increases with every NEW camera frame (or None if the source cannot tell).
"""
import logging
import os
import sys
import tempfile
import threading
import time
import zipfile
from collections import Counter

import cv2
import numpy as np

_log = logging.getLogger(__name__)

try:                                            # pip install pyzbar
    from pyzbar import pyzbar as _pyzbar        # + apt install libzbar0
    from pyzbar.pyzbar import ZBarSymbol as _ZBarSymbol
    HAVE_ZBAR = True
except Exception:                               # lib or wrapper missing
    _pyzbar = None
    _ZBarSymbol = None
    HAVE_ZBAR = False

HAVE_WECHAT = hasattr(cv2, "wechat_qrcode_WeChatQRCode")

try:                                            # pip install zxing-cpp
    import zxingcpp as _zx
    HAVE_ZXING = True
except Exception:
    _zx = None
    HAVE_ZXING = False


def available_backends(model_dir=None):
    """Names for the log.  'wechat+cnn' = WeChat with its CNN models loaded,
    'wechat' = WeChat without models (still works, weaker on small codes)."""
    names = []
    if HAVE_ZBAR:
        names.append("zbar")
    if HAVE_ZXING:
        names.append("zxing")
    if HAVE_WECHAT:
        names.append("wechat+cnn" if wechat_status(model_dir)[0] == "cnn"
                     else "wechat")
    names.append("opencv")
    return names


# ---------------------------------------------------------------------------
# rules
# ---------------------------------------------------------------------------
class QrRules:
    def __init__(self, length=0, starts_with=""):
        self.length = length            # 0  -> any length
        self.starts_with = starts_with  # "" -> any start

    def __repr__(self):
        return "QrRules(length=%r, starts_with=%r)" % (self.length,
                                                        self.starts_with)

    @classmethod
    def from_dict(cls, d):
        d = d or {}
        try:
            length = int(d.get("length") or 0)
        except (TypeError, ValueError):
            length = 0
        return cls(length=max(0, length),
                   starts_with=str(d.get("starts_with") or ""))

    def validate(self, value):
        """-> (ok, reason).  Empty rules always pass."""
        if self.length and len(value) != self.length:
            return False, (f"length is {len(value)}, "
                           f"expected {self.length}")
        if self.starts_with and not value.startswith(self.starts_with):
            return False, (f"does not start with '{self.starts_with}'")
        return True, ""

    def describe(self):
        parts = []
        if self.length:
            parts.append(f"length={self.length}")
        if self.starts_with:
            parts.append(f"starts='{self.starts_with}'")
        return ", ".join(parts) if parts else "no rules"


# ---------------------------------------------------------------------------
# result
# ---------------------------------------------------------------------------
class QrResult:
    def __init__(self, ok=False, value="", reason="", frames=0, elapsed=0.0,
                 backend="", polygon=None, votes=None, frame_size=(0, 0),
                 last_crop=None):
        self.ok = ok
        self.value = value
        self.reason = reason
        self.frames = frames                # distinct frames analysed
        self.elapsed = elapsed
        self.backend = backend
        self.polygon = polygon if polygon is not None else []  # full-frame px
        self.votes = votes if votes is not None else {}  # value -> frames
        self.frame_size = frame_size        # (w, h) of the source frame
        self.last_crop = last_crop          # last analysed ROI (debugging)

    def __repr__(self):
        return ("QrResult(ok=%r, value=%r, reason=%r, frames=%r, backend=%r)"
                % (self.ok, self.value, self.reason, self.frames, self.backend))

    def bbox(self):
        """(x, y, w, h) around the decoded code in full-frame pixels."""
        if not self.polygon:
            return None
        xs = [p[0] for p in self.polygon]
        ys = [p[1] for p in self.polygon]
        return (int(min(xs)), int(min(ys)),
                int(max(xs) - min(xs)), int(max(ys) - min(ys)))


# ---------------------------------------------------------------------------
# ROI helpers  (ROIs are stored as fractions so they survive a change of the
# display scale / camera resolution)
# ---------------------------------------------------------------------------
def norm_from_rect(rect, frame_w, frame_h):
    x, y, w, h = rect
    return [round(x / frame_w, 6), round(y / frame_h, 6),
            round(w / frame_w, 6), round(h / frame_h, 6)]


def rect_from_norm(norm, frame_w, frame_h):
    """-> (x0, y0, x1, y1) clamped to the frame, or the whole frame."""
    if not norm:
        return 0, 0, frame_w, frame_h
    x, y, w, h = norm
    x0 = int(max(0, min(frame_w - 1, round(x * frame_w))))
    y0 = int(max(0, min(frame_h - 1, round(y * frame_h))))
    x1 = int(max(x0 + 1, min(frame_w, round((x + w) * frame_w))))
    y1 = int(max(y0 + 1, min(frame_h, round((y + h) * frame_h))))
    return x0, y0, x1, y1


# ---------------------------------------------------------------------------
# reader
# ---------------------------------------------------------------------------
def _to_text(data):
    if isinstance(data, str):
        txt = data
    else:
        try:
            txt = data.decode("utf-8")
        except UnicodeDecodeError:
            txt = data.decode("latin-1", errors="replace")
    return txt.strip().strip("\x00").strip()


def _poly_area(poly):
    if not poly or len(poly) < 3:
        return 0.0
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return 0.5 * abs(sum(xs[i] * ys[(i + 1) % len(poly)]
                         - xs[(i + 1) % len(poly)] * ys[i]
                         for i in range(len(poly))))


# ---------------------------------------------------------------------------
# WeChat CNN QR models
# ---------------------------------------------------------------------------
# The model FORMAT depends on the OpenCV version:
#   OpenCV 4.x : 4 Caffe files  detect.prototxt detect.caffemodel
#                               sr.prototxt     sr.caffemodel
#   OpenCV 5.x : 2 ONNX files   detect.onnx     sr.onnx
#                (OpenCV 5 dropped Caffe; the 4 Caffe files cannot load there)
_CAFFE_FILES = ("detect.prototxt", "detect.caffemodel",
                "sr.prototxt", "sr.caffemodel")
_ONNX_FILES = ("detect.onnx", "sr.onnx")
_WECHAT_FILES = _CAFFE_FILES                    # backwards compatible name
MODEL_DIR_ENV = "QR_WECHAT_MODELS"              # optional override (folder/zip)
MODEL_FOLDER = "wechat_models"

try:
    _CV_MAJOR = int(cv2.__version__.split(".")[0])
except (ValueError, IndexError):
    _CV_MAJOR = 4


def _wanted_files():
    return _ONNX_FILES if _CV_MAJOR >= 5 else _CAFFE_FILES


def _search_dirs(model_dir=None):
    """Folders (or .zip files) searched for the models, in order."""
    here = os.path.dirname(os.path.abspath(__file__))
    cwd = os.getcwd()
    out = []
    if model_dir:
        out.append(model_dir)
    if os.environ.get(MODEL_DIR_ENV):
        out.append(os.environ[MODEL_DIR_ENV])
    out += [os.path.join(here, MODEL_FOLDER),           # next to qr_reader.py
            here,
            os.path.join(cwd, MODEL_FOLDER),
            os.path.join(cwd, "models", MODEL_FOLDER)]  # Vision Suite models/
    frozen = getattr(sys, "_MEIPASS", None)             # PyInstaller build
    if frozen:
        out.append(os.path.join(frozen, MODEL_FOLDER))
    if getattr(sys, "frozen", False):
        out.append(os.path.join(os.path.dirname(sys.executable),
                                MODEL_FOLDER))
    seen, uniq = set(), []
    for d in out:
        k = os.path.normcase(os.path.abspath(d))
        if k not in seen:
            seen.add(k)
            uniq.append(d)
    return uniq


def _files_in(folder, names):
    paths = [os.path.join(folder, n) for n in names]
    return paths if all(os.path.isfile(p) for p in paths) else []


def _extract_zip(zip_path, names, dest):
    """Copy the model files (matched by file name, any sub-folder) out of
    ``zip_path`` into ``dest``.  -> list of paths, or [] if incomplete."""
    try:
        with zipfile.ZipFile(zip_path) as z:
            members = {}
            for m in z.infolist():
                base = os.path.basename(m.filename.replace("\\", "/"))
                if base in names and not m.is_dir():
                    members.setdefault(base, m)
            if len(members) != len(names):
                return []
            os.makedirs(dest, exist_ok=True)
            for base, m in members.items():
                with z.open(m) as src, open(os.path.join(dest, base),
                                            "wb") as dst:
                    dst.write(src.read())
        return _files_in(dest, names)
    except (OSError, zipfile.BadZipFile):
        return []


def _find_in(loc, names):
    """``loc`` = folder or .zip (a ``wechat_models.zip`` next to a missing
    ``wechat_models`` folder is unpacked automatically, once)."""
    if os.path.isdir(loc):
        found = _files_in(loc, names)
        if found:
            return found
    zip_path = loc if loc.lower().endswith(".zip") else loc + ".zip"
    if not os.path.isfile(zip_path):
        return []
    dest = zip_path[:-4]
    found = _files_in(dest, names) or _extract_zip(zip_path, names, dest)
    if not found:       # install folder read-only -> unpack to temp instead
        dest = os.path.join(tempfile.gettempdir(), "qr_" + MODEL_FOLDER)
        found = _files_in(dest, names) or _extract_zip(zip_path, names, dest)
    return found


_MODEL_CACHE = {}               # model_dir -> (files, note)
_MODEL_LOCK = threading.Lock()


def _locate_models(model_dir=None):
    """-> (files, note).  files = model paths for THIS OpenCV ([] = none);
    note = human-readable explanation.  Searched once, then cached."""
    with _MODEL_LOCK:
        if model_dir in _MODEL_CACHE:
            return _MODEL_CACHE[model_dir]
        names = _wanted_files()
        other = _CAFFE_FILES if names is _ONNX_FILES else _ONNX_FILES
        files, note, wrong = [], "", None
        for loc in _search_dirs(model_dir):
            files = _find_in(loc, names)
            if files:
                note = os.path.dirname(files[0])
                break
            if wrong is None and _find_in(loc, other):
                wrong = loc
        if not files:
            if wrong is not None and _CV_MAJOR >= 5:
                note = (f"Caffe models found in {wrong} but OpenCV "
                        f"{cv2.__version__} needs detect.onnx + sr.onnx "
                        f"(or install opencv-contrib-python 4.x)")
            elif wrong is not None:
                note = (f"ONNX models found in {wrong} but OpenCV "
                        f"{cv2.__version__} needs the 4 Caffe files")
            else:
                note = (f"no model files ({', '.join(names)}) found - put "
                        f"them in a '{MODEL_FOLDER}' folder next to "
                        f"qr_reader.py")
        _MODEL_CACHE[model_dir] = (files, note)
        return files, note


def _wechat_model_files(model_dir=None):
    """-> list of the model paths for this OpenCV, or [] (kept for old code)."""
    return _locate_models(model_dir)[0]


_STATUS = {}                    # model_dir -> (mode, text) after first load
_WARNED = set()


def _new_wechat(model_dir=None):
    """-> (detector_with_models_or_None, plain_detector_or_None, mode, text)
    mode: 'cnn'  = CNN models loaded
          'plain'= WeChat without models (models missing / failed to load)
          None   = WeChat not available (no opencv-contrib)"""
    if not HAVE_WECHAT:
        return None, None, None, ("WeChat not available (install "
                                  "opencv-contrib-python)")
    files, note = _locate_models(model_dir)
    try:
        plain = cv2.wechat_qrcode_WeChatQRCode()
    except Exception:
        plain = None
    if files:
        try:
            cnn = cv2.wechat_qrcode_WeChatQRCode(*files)
            return cnn, plain, "cnn", (f"WeChat CNN models loaded from {note} "
                                       f"(OpenCV {cv2.__version__})")
        except Exception as e:      # corrupt file / wrong format
            cause = e.__cause__ or e
            note = (f"model files in {note} failed to load: "
                    f"{str(cause).strip().splitlines()[-1][:160]}")
    if note not in _WARNED:
        _WARNED.add(note)
        _log.warning("qr_reader: WeChat runs WITHOUT CNN models - %s", note)
    return plain, None, ("plain" if plain is not None else None), (
        "WeChat without CNN models - " + note)


def wechat_status(model_dir=None):
    """-> (mode, text)  mode = 'cnn' | 'plain' | None.  For the UI / log."""
    if model_dir not in _STATUS:
        _, _, mode, text = _new_wechat(model_dir)
        _STATUS[model_dir] = (mode, text)
    return _STATUS[model_dir]


class QrReader:
    """One instance per scan (decoder objects are not shared across threads).

    Creating one is cheap: the model files are searched only once per
    process, and building the WeChat CNN detector takes ~5 ms."""

    def __init__(self, model_dir=None):
        """model_dir: optional folder (or .zip) with the WeChat CNN QR models.
        If omitted, searched in this order:
            $QR_WECHAT_MODELS, <qr_reader.py dir>/wechat_models,
            <qr_reader.py dir>, ./wechat_models, ./models/wechat_models,
            the PyInstaller bundle / exe folder.
        A ``wechat_models.zip`` is unpacked automatically.
        OpenCV 4.x needs the 4 Caffe files, OpenCV 5.x detect.onnx + sr.onnx.

        After construction:
            self.wechat_mode   'cnn' | 'plain' | None
            self.wechat_info   one-line explanation (show it in the log)"""
        # _wechat       : main WeChat (with CNN models if they loaded)
        # _wechat_plain : model-less copy, only kept when the CNN one is
        #                 active - it catches some codes the CNN path misses
        (self._wechat, self._wechat_plain,
         self.wechat_mode, self.wechat_info) = _new_wechat(model_dir)
        _STATUS.setdefault(model_dir, (self.wechat_mode, self.wechat_info))
        try:
            self._cv = (cv2.QRCodeDetectorAruco()
                        if hasattr(cv2, "QRCodeDetectorAruco")
                        else cv2.QRCodeDetector())
        except Exception:
            self._cv = cv2.QRCodeDetector()

    # -- single decoders: return [(text, polygon_in_image_coords)] ------------
    @staticmethod
    def _dec_zbar(img):
        out = []
        for s in _pyzbar.decode(img, symbols=[_ZBarSymbol.QRCODE]):
            out.append((_to_text(s.data), [(p.x, p.y) for p in s.polygon]))
        return out

    @staticmethod
    def _dec_zxing(img):
        out, seen = [], set()
        fmt = _zx.BarcodeFormat.QRCode
        for b in (_zx.Binarizer.LocalAverage, _zx.Binarizer.GlobalHistogram):
            try:
                res = _zx.read_barcodes(img, formats=fmt, binarizer=b)
            except TypeError:                   # very old zxing-cpp
                res = _zx.read_barcodes(img)
            for r in res:
                if not getattr(r, "valid", True) or not r.text:
                    continue
                if r.text in seen:
                    continue
                seen.add(r.text)
                p = r.position
                poly = [(float(c.x), float(c.y)) for c in
                        (p.top_left, p.top_right, p.bottom_right,
                         p.bottom_left)]
                out.append((_to_text(r.text), poly))
            if out:
                break
        return out

    _WECHAT_MAX_SIDE = 800      # its run-time explodes on big inputs
                                # (~4 s at 1 MP, ~18 s at 2.5 MP)

    def _dec_wechat(self, img, det=None):
        h, w = img.shape[:2]
        k = 1.0
        if max(h, w) > self._WECHAT_MAX_SIDE:
            k = self._WECHAT_MAX_SIDE / float(max(h, w))
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        texts, pts = (det or self._wechat).detectAndDecode(img)
        out = []
        ih, iw = img.shape[:2]
        for t, p in zip(texts, pts):
            if t:
                xy = p.reshape(-1, 2)
                # without its CNN model (OpenCV 4.x) WeChat reports the whole
                # input as the "polygon" - that is not a real outline
                if (_poly_area([tuple(q) for q in xy])
                        > 0.9 * (iw - 1) * (ih - 1)):
                    poly = []
                else:
                    poly = [(float(a) / k, float(b) / k) for a, b in xy]
                out.append((_to_text(t), poly))
        return out

    def _dec_cv(self, img):
        text, pts, _ = self._cv.detectAndDecode(img)
        if text:
            poly = ([] if pts is None else
                    [(float(a), float(b)) for a, b in pts.reshape(-1, 2)])
            return [(_to_text(text), poly)]
        return []

    def _decoders(self):
        """[(name, fn, max_variants)] in priority order.

        ZBar is cheap (a few ms) so it gets the whole pre-processing ladder.
        WeChat / OpenCV can take 100-500 ms on a cluttered frame, so they only
        get the first few variants - they do their own internal scaling and
        are here as a safety net for what ZBar cannot read."""
        d = []
        if HAVE_ZBAR:
            d.append(("zbar", self._dec_zbar, 99))
        if HAVE_ZXING:
            d.append(("zxing", self._dec_zxing, 99))
        if self._wechat is not None:
            d.append(("wechat", self._dec_wechat, 3))
        d.append(("opencv", self._dec_cv, 99 if not d else 3))
        return d

    # -- pre-processing ladder ------------------------------------------------
    @staticmethod
    def _variants(gray):
        """Yield (img, scale, pad) - cheapest / most common first.
        scale & pad let us map a polygon back to the un-processed crop."""
        h, w = gray.shape[:2]
        longest = max(h, w)
        pad = max(16, int(0.08 * longest))
        bg = int(np.percentile(gray, 95))

        def padded(im, p):
            return cv2.copyMakeBorder(im, p, p, p, p,
                                      cv2.BORDER_CONSTANT, value=bg)

        # 1. plain, with a quiet zone (tight ROIs often cut it off)
        yield padded(gray, pad), 1.0, pad

        # small codes decode far better when enlarged
        scale = 1.0
        base = gray
        if longest < 500:
            scale = min(3.0, 800.0 / longest)
            base = cv2.resize(gray, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_CUBIC)
        bpad = max(16, int(0.08 * max(base.shape[:2])))
        if scale != 1.0:
            yield padded(base, bpad), scale, bpad

        # 2. local contrast
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(base)
        yield padded(clahe, bpad), scale, bpad

        # 3. global threshold
        _, otsu = cv2.threshold(base, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        yield padded(otsu, bpad), scale, bpad

        # 4. adaptive threshold (uneven lighting / glare gradients)
        blk = int(min(base.shape[:2]) / 8) | 1
        blk = max(11, min(51, blk))
        ada = cv2.adaptiveThreshold(base, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, blk, 5)
        yield padded(ada, bpad), scale, bpad

        # 5. unsharp mask (slightly out of focus)
        soft = cv2.GaussianBlur(base, (0, 0), 2.0)
        sharp = cv2.addWeighted(base, 1.8, soft, -0.8, 0)
        yield padded(sharp, bpad), scale, bpad

        # 6. denoise then Otsu (sensor noise / moire)
        den = cv2.GaussianBlur(base, (3, 3), 0)
        _, den_o = cv2.threshold(den, 0, 255,
                                 cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        yield padded(den_o, bpad), scale, bpad

        # 7. inverted (light code on dark background)
        yield padded(255 - base, bpad), scale, bpad

    # -- zoom stage: locate a small / damaged code, isolate it, enlarge it ----
    _ZOOM_TARGET = 420          # px the located code is enlarged to

    def _locate(self, gray):
        """-> 4x2 float array (corners in ``gray`` coords) or None.
        Detection works on codes far too blurred / small to decode."""
        h, w = gray.shape[:2]
        dets = [self._cv]
        if type(self._cv) is not cv2.QRCodeDetector:     # Aruco variant
            dets.append(cv2.QRCodeDetector())

        def looks(k):
            img = gray if k == 1.0 else cv2.resize(
                gray, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
            yield img
            soft = cv2.GaussianBlur(img, (0, 0), 1.2 * k)
            yield cv2.addWeighted(img, 2.5, soft, -1.5, 0)
            yield cv2.createCLAHE(clipLimit=3.0,
                                  tileGridSize=(8, 8)).apply(img)

        for k in (1.0, 2.0, 3.0):
            if k > 1.0 and max(h, w) * k > 2000:
                break
            for img in looks(k):
                for det in dets:
                    try:
                        ok, pts = det.detect(img)
                    except Exception:
                        continue
                    if ok and pts is not None and pts.size >= 8:
                        quad = pts.reshape(-1, 2)[:4].astype(np.float32) / k
                        if _poly_area([tuple(p) for p in quad]) > 64:
                            return quad
        return None

    def _zoom_variants(self, gray, quad):
        """Yield (img, scale, pad, ox, oy) built around the located code.

        Everything outside the code is painted white, which restores a quiet
        zone that labels / arrows / edges printed too close often destroy,
        then the code is enlarged and run through a stronger ladder."""
        if quad is None:
            return
        h, w = gray.shape[:2]
        c = quad.mean(axis=0)
        side = float(np.sqrt(_poly_area([tuple(p) for p in quad])))
        grow = (quad - c) * 1.06 + c            # keep the outer modules
        x0 = int(max(0, np.floor(grow[:, 0].min() - 0.25 * side)))
        y0 = int(max(0, np.floor(grow[:, 1].min() - 0.25 * side)))
        x1 = int(min(w, np.ceil(grow[:, 0].max() + 0.25 * side)))
        y1 = int(min(h, np.ceil(grow[:, 1].max() + 0.25 * side)))
        crop = gray[y0:y1, x0:x1].copy()
        if crop.size == 0:
            return
        mask = np.zeros(crop.shape[:2], np.uint8)
        poly = np.round(grow - (x0, y0)).astype(np.int32)
        cv2.fillConvexPoly(mask, poly, 255)
        inside = crop[mask > 0]
        bg = int(np.percentile(inside, 97)) if inside.size else 255
        crop[mask == 0] = bg

        s = max(1.0, min(8.0, self._ZOOM_TARGET / max(side, 1.0)))
        base = cv2.resize(crop, None, fx=s, fy=s,
                          interpolation=cv2.INTER_LANCZOS4)
        pad = max(24, int(0.12 * max(base.shape[:2])))

        def out(im):
            return (cv2.copyMakeBorder(im, pad, pad, pad, pad,
                                       cv2.BORDER_CONSTANT, value=bg),
                    s, pad, x0, y0)

        blk = max(11, int(max(base.shape[:2]) / 8) | 1)
        yield out(base)
        for amount in (2.0, 3.0, 1.0):
            soft = cv2.GaussianBlur(base, (0, 0), 0.6 * s)
            sharp = cv2.addWeighted(base, 1 + amount, soft, -amount, 0)
            yield out(cv2.adaptiveThreshold(
                sharp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, blk, 5))
            yield out(cv2.threshold(sharp, 0, 255,
                                    cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])
        yield out(cv2.createCLAHE(clipLimit=2.5,
                                  tileGridSize=(8, 8)).apply(base))
        den = cv2.GaussianBlur(base, (0, 0), 0.4 * s)
        yield out(cv2.threshold(den, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])

    # (zoom, channel, blur sigma in source px, iterations) - tuned on real
    # frames of 70-80 px codes; 'g' = grey, 0/1/2 = blue/green/red channel
    _DEBLUR = ((3, "g", 0.8, 5), (3, 0, 0.8, 5), (2, "g", 1.2, 10),
               (2, 0, 1.0, 10), (3, "g", 1.2, 10), (3, 0, 0.6, 10),
               (2, 2, 0.8, 10), (3, "g", 1.0, 30), (2, 1, 1.2, 20),
               (3, 0, 0.8, 20), (3, "g", 0.6, 5), (3, 1, 0.6, 5))

    @staticmethod
    def _richardson_lucy(gray, sigma, iters):
        """Deconvolve a Gaussian blur of ``sigma`` px (sharpens soft codes)."""
        k = int(sigma * 3) * 2 + 1
        g = cv2.getGaussianKernel(k, sigma)
        psf = (g @ g.T).astype(np.float32)
        obs = gray.astype(np.float32) / 255.0 + 1e-3
        est = obs.copy()
        for _ in range(iters):
            conv = cv2.filter2D(est, -1, psf,
                                borderType=cv2.BORDER_REFLECT) + 1e-6
            est *= cv2.filter2D(obs / conv, -1, psf,   # symmetric PSF
                                borderType=cv2.BORDER_REFLECT)
        return np.clip(est * 255.0, 0, 255).astype(np.uint8)

    @staticmethod
    def _crop_around(img, quad, margin=0.35):
        h, w = img.shape[:2]
        side = float(np.sqrt(_poly_area([tuple(p) for p in quad])))
        m = margin * side
        x0 = int(max(0, quad[:, 0].min() - m))
        y0 = int(max(0, quad[:, 1].min() - m))
        x1 = int(min(w, quad[:, 0].max() + m))
        y1 = int(min(h, quad[:, 1].max() + m))
        return img[y0:y1, x0:x1], x0, y0

    def _deblur_variants(self, bgr, quad):
        """Yield (img, scale, pad, ox, oy): the located code enlarged and
        de-blurred (Richardson-Lucy).  Recovers codes whose modules are only
        ~3 px and smeared together, which no threshold can separate."""
        if quad is None:
            return
        crop, x0, y0 = self._crop_around(bgr, quad)
        if crop.size == 0:
            return
        cache = {}
        for k, ch, sig, it in self._DEBLUR:
            k = max(1.0, min(float(k), 1200.0 / max(crop.shape[:2])))
            if k not in cache:
                cache[k] = cv2.resize(crop, None, fx=k, fy=k,
                                      interpolation=cv2.INTER_CUBIC)
            big = cache[k]
            if big.ndim == 2:
                g = big
            elif ch == "g":
                g = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
            else:
                g = np.ascontiguousarray(big[:, :, ch])
            yield self._richardson_lucy(g, sig * k, it), k, 0, x0, y0

    @staticmethod
    def _channel_variants(bgr, quad):
        """Yield (img, scale, pad, ox, oy): single colour channels of a crop
        around the located code, enlarged and strongly sharpened.

        Cheap colour cameras smear red / blue fringes along module edges; the
        grey conversion mixes them into the modules, while one channel on its
        own is often still readable."""
        if quad is None or bgr.ndim != 3:
            return
        h, w = bgr.shape[:2]
        side = float(np.sqrt(_poly_area([tuple(p) for p in quad])))
        m = 0.35 * side
        x0 = int(max(0, quad[:, 0].min() - m))
        y0 = int(max(0, quad[:, 1].min() - m))
        x1 = int(min(w, quad[:, 0].max() + m))
        y1 = int(min(h, quad[:, 1].max() + m))
        crop = bgr[y0:y1, x0:x1]
        if crop.size == 0:
            return
        for k in (3.0, 2.0, 4.0):
            k = min(k, 1200.0 / max(crop.shape[:2]))
            if k < 1.0:
                k = 1.0
            big = cv2.resize(crop, None, fx=k, fy=k,
                             interpolation=cv2.INTER_CUBIC)
            for amount in (2.0, 3.0, 1.0):
                soft = cv2.GaussianBlur(big, (0, 0), 0.6 * k)
                sharp = cv2.addWeighted(big, 1 + amount, soft, -amount, 0)
                for ch in (0, 1, 2):
                    yield np.ascontiguousarray(sharp[:, :, ch]), k, 0, x0, y0

    # -- one image -> best candidate -----------------------------------------
    def _run_ladder(self, variants, decoders, rules, deadline, abort,
                    fallback):
        """-> (hit_or_None, fallback, stopped)."""
        ladder = []                     # built lazily, shared by all backends

        def variant(i):
            while len(ladder) <= i:
                try:
                    ladder.append(next(variants))
                except StopIteration:
                    return None
            return ladder[i]

        for name, fn, max_variants in decoders:
            for i in range(max_variants):
                if time.time() > deadline or (abort is not None and abort()):
                    return None, fallback, True
                v = variant(i)
                if v is None:
                    break
                img, scale, pad, ox, oy = v
                try:
                    found = fn(img)
                except Exception:
                    break               # a broken backend must never kill a scan
                if not found:
                    continue
                cands = []
                for text, poly in found:
                    if not text:
                        continue
                    poly = [((x - pad) / scale + ox, (y - pad) / scale + oy)
                            for x, y in poly]
                    cands.append((text, poly, name))
                if not cands:
                    continue
                cands.sort(key=lambda c: _poly_area(c[1]), reverse=True)
                if rules is not None:
                    for c in cands:
                        if rules.validate(c[0])[0]:
                            return c, fallback, False
                    fallback = fallback or cands[0]
                    continue            # a later variant may decode a valid one
                return cands[0], fallback, False
        return None, fallback, False

    def decode_image(self, bgr, rules=None, budget_s=2.0, abort=None):
        """-> (text, polygon_in_bgr_coords, backend) or None.

        Stage 1: every backend on the normal pre-processing ladder.
        Stage 2: locate the code, enlarge it and de-blur it (Richardson-Lucy).
        Stage 3: isolate the code (fresh quiet zone), enlarge, threshold.
        Stage 4: single colour channels of the located code, enlarged and
                 sharpened (fixes colour fringing of cheap cameras).
        Later stages only run if nothing valid was read.

        Prefers a code that satisfies the rules, then the largest one.
        ``budget_s`` caps the time spent on ONE frame so a hard / cluttered
        frame can never block cancel or the overall timeout."""
        if bgr is None or bgr.size == 0:
            return None
        gray = (bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        t0 = time.time()
        decoders = self._decoders()

        def aborted():
            return abort is not None and abort()

        plain = ((img, sc, pad, 0, 0) for img, sc, pad in self._variants(gray))
        hit, fallback, _ = self._run_ladder(
            plain, decoders, rules, t0 + 0.35 * budget_s, abort, None)

        quad = None
        if hit is None and not aborted():
            quad = self._locate(gray)
        if quad is not None:
            strong = [(n, f, 99) for n, f, _ in decoders if n != "opencv"]
            if self._wechat_plain is not None:
                pw = self._wechat_plain
                strong.append(("wechat", lambda im, d=pw:
                               self._dec_wechat(im, d), 99))
            if not strong:
                strong = [(n, f, 99) for n, f, _ in decoders]
            # stage 2: de-blur the located code
            if hit is None and not aborted():
                hit, fallback, _ = self._run_ladder(
                    self._deblur_variants(bgr, quad), strong, rules,
                    t0 + 0.7 * budget_s, abort, fallback)
            # stage 3: isolate + enlarge + threshold
            if hit is None and not aborted():
                zoom_dec = [(n, f, 99) for n, f, _ in decoders]
                hit, fallback, _ = self._run_ladder(
                    self._zoom_variants(gray, quad), zoom_dec, rules,
                    t0 + 0.85 * budget_s, abort, fallback)
            # stage 4: single colour channels
            if hit is None and not aborted() and bgr.ndim == 3:
                hit, fallback, _ = self._run_ladder(
                    self._channel_variants(bgr, quad),
                    strong[::-1], rules, t0 + budget_s, abort, fallback)

        hit = hit if hit is not None else fallback
        if hit is not None and not hit[1]:      # backend gave no outline
            if quad is None:
                quad = self._locate(gray)
            if quad is not None:
                hit = (hit[0], [(float(x), float(y)) for x, y in quad], hit[2])
        return hit

    # -- single still image ---------------------------------------------------
    def read_image(self, image, rules=None, roi_norm=None):
        """One frame, no consensus (setup / testing)."""
        rules = rules or QrRules()
        t0 = time.time()
        h, w = image.shape[:2]
        x0, y0, x1, y1 = rect_from_norm(roi_norm, w, h)
        crop = image[y0:y1, x0:x1]
        res = QrResult(frames=1, frame_size=(w, h), last_crop=crop)
        hit = self.decode_image(crop, rules)
        res.elapsed = time.time() - t0
        if hit is None:
            res.reason = "no QR code found in the region"
            return res
        text, poly, backend = hit
        res.backend = backend
        res.polygon = [(px + x0, py + y0) for px, py in poly]
        ok, why = rules.validate(text)
        res.votes = {text: 1}
        if not ok:
            res.value = text
            res.reason = f"read '{text}' but {why}"
            return res
        res.ok, res.value = True, text
        return res

    # -- the accurate / repeatable path ----------------------------------------
    def read_stream(self, frame_source, rules=None, roi_norm=None,
                    timeout_s=6.0, min_agree=2, stop=None):
        """Read from live frames until ``min_agree`` different frames agree.

        frame_source() -> (seq, frame_bgr);  stop() -> True cancels.
        """
        rules = rules or QrRules()
        min_agree = max(1, int(min_agree))
        t0 = time.time()
        votes = Counter()           # valid values  -> frames that read it
        bad = Counter()             # rule-breaking -> frames that read it
        why_bad = {}
        polys = {}
        backends = {}
        res = QrResult()

        start_seq, _ = frame_source()
        last_seq = start_seq
        frames = 0

        while time.time() - t0 < timeout_s:
            if stop is not None and stop():
                res.reason = "cancelled"
                break
            seq, frame = frame_source()
            if frame is None:
                time.sleep(0.02)
                continue
            if seq is not None:
                if last_seq is not None and seq <= last_seq:
                    time.sleep(0.005)       # no new frame yet
                    continue
                last_seq = seq
            else:
                time.sleep(0.03)            # source can't tell: pace ourselves

            frames += 1
            h, w = frame.shape[:2]
            x0, y0, x1, y1 = rect_from_norm(roi_norm, w, h)
            crop = frame[y0:y1, x0:x1]
            res.frame_size = (w, h)
            res.last_crop = crop
            hit = self.decode_image(crop, rules, abort=stop)
            if hit is None:
                continue
            text, poly, backend = hit
            ok, why = rules.validate(text)
            if not ok:
                bad[text] += 1
                why_bad[text] = why
                if bad[text] >= max(2, min_agree) and not votes:
                    break               # consistent + rule-breaking: stop early
                continue
            votes[text] += 1
            polys[text] = [(px + x0, py + y0) for px, py in poly]
            backends[text] = backend
            top = votes.most_common(2)
            best, n = top[0]
            second = top[1][1] if len(top) > 1 else 0
            # the winner must be seen in >= min_agree frames AND lead every
            # other value by min_agree frames - a lone misread / a second code
            # drifting through the region can never win by a single frame
            if n >= min_agree and n - second >= min_agree:
                res.ok, res.value = True, best
                res.backend = backends[best]
                res.polygon = polys[best]
                res.votes = dict(votes)
                res.frames = frames
                res.elapsed = time.time() - t0
                return res

        res.frames = frames
        res.elapsed = time.time() - t0
        res.votes = dict(votes)
        if res.reason == "cancelled":
            return res
        if votes:
            listing = ", ".join(f"'{v}' x{n}" for v, n in votes.most_common())
            res.reason = (f"unstable read - frames disagree ({listing}); "
                          f"need {min_agree} matching frames and a clear lead")
        elif bad:
            v, n = bad.most_common(1)[0]
            res.value = v
            res.reason = f"read '{v}' but {why_bad[v]}"
        elif frames == 0:
            res.reason = ("no new camera frames arrived "
                          "(camera stalled or not started?)")
        else:
            res.reason = (f"no QR code found in the region "
                          f"({frames} frame(s) analysed)")
        return res


# ---------------------------------------------------------------------------
# simple one-call helper
# ---------------------------------------------------------------------------
_READERS = {}


def read_qr(image, length=0, starts_with="", roi_norm=None, model_dir=None):
    """Take an image and return the QR data as a string ('' if none found).

    image        file path (str) or an OpenCV / numpy image (BGR or gray)
    length       optional exact length rule        (0  = not checked)
    starts_with  optional required starting text   ("" = not checked)
    roi_norm     optional region [x, y, w, h] as fractions of the image
    model_dir    optional folder with the WeChat model files
                 (default: ``wechat_models`` next to this file, if present)

    Example:
        data = read_qr("label.png")
        if data:
            print("QR:", data)
    """
    if isinstance(image, str):
        path = image
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError("cannot open image: " + path)
    if image is None or getattr(image, "size", 0) == 0:
        return ""
    reader = _READERS.get(model_dir)
    if reader is None:                  # models are loaded only once
        reader = _READERS[model_dir] = QrReader(model_dir)
    rules = QrRules(length=length, starts_with=starts_with)
    res = reader.read_image(image, rules, roi_norm)
    return res.value if res.ok else ""