"""
infer.py  -  run a trained Part Train model on an area picture.

Runs the model picked with "Use this model" (Ultralytics YOLO / RT-DETR,
torchvision, RF-DETR) - the faster version chosen in step 8 (ONNX,
OpenVINO, TensorRT; FP32 / FP16 / INT8) when there is one, see
runtimes.py.  Without a trained model detect()
raises RuntimeError with a plain reason (the scene run shows "skipped").

Area settings it reads (all optional):
    pt_conf      lowest score kept, 0..1 (default: the cutoff chosen in
                 step 8 "Deploy", stored in model.json "conf", else 0.5)
    max_matches  most parts kept (default 20)

Model files (written by the training step):
    <area dir>/part_train/model/model.json   family, task, classes, input
                                             size, runtime, thresholds
    <area dir>/part_train/model/best.*       .engine / .onnx / .xml / .pt
"""
import json
import os
import threading

import cv2
import numpy as np

from .project import PT_DIRNAME


def model_dir(area_dir):
    return os.path.join(area_dir, PT_DIRNAME, "model")


def model_info(area_dir):
    """model.json of the area's trained model, or None."""
    try:
        with open(os.path.join(model_dir(area_dir), "model.json")) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError, TypeError):
        return None


def is_trained(area_dir):
    return bool(area_dir) and model_info(area_dir) is not None


_cache = {}
_lock = threading.Lock()


class _OwnProcess:
    """A runner that lives in vision_worker.py.  A network has hundreds of
    steps; inside the program each one waits for the camera / screen."""

    def __init__(self, area_dir):
        import vision_worker
        self._w, self._dir = vision_worker, area_dir
        self.info, self.note = vision_worker.part_train_load(area_dir)

    def predict(self, img, conf):
        try:
            return self._w.part_train(self._dir, img, conf)
        except self._w.Failed:       # it stopped: load again, once
            self._w.part_train_load(self._dir)
            return self._w.part_train(self._dir, img, conf)


def get_runner(area_dir):
    """Loaded runner of the area (cached until the model files change).
    Uses the faster version chosen in step 8 when there is one; if it
    cannot be loaded on this PC (TensorRT built on another GPU, library
    missing) the original weights are used and runner.note says why."""
    from .runtimes import make_runner
    info = model_info(area_dir)
    if info is None:
        raise RuntimeError("Part Train: this area has no trained model yet "
                           "- open Part Train in the scene and train it")
    mdir = model_dir(area_dir)
    wpath = os.path.join(mdir, info.get("weights", "best.pt"))
    if not os.path.isfile(wpath):
        raise RuntimeError(f"Part Train: model file missing ({wpath}) - "
                           "press 'Use this model' again")
    rt = info.get("runtime")
    key = os.path.abspath(area_dir)
    sig = (os.path.getmtime(os.path.join(mdir, "model.json")),
           os.path.getmtime(wpath))
    with _lock:
        hit = _cache.get(key)
        if hit and hit[0] == sig:
            return hit[1]
        r, note = None, ""
        try:
            import vision_worker
            if vision_worker.enabled():
                r = _OwnProcess(area_dir)
                _cache[key] = (sig, r)
                return r
        except Exception as e:                          # noqa: BLE001
            if isinstance(e, RuntimeError):
                raise                # plain reason (model file, library)
            r = None                 # inside the program, as before
        if rt and rt.get("variant", "pt") != "pt":
            try:
                r = make_runner(info, mdir, rt)
            except Exception as e:                      # noqa: BLE001
                note = (f"{rt.get('name', rt.get('variant'))} could not be "
                        f"loaded here ({type(e).__name__}: {e}); using the "
                        "original weights")
                print("Part Train:", note)
        if r is None:
            try:
                r = make_runner(info, mdir, None)
            except ImportError as e:
                raise RuntimeError(
                    f"Part Train: the training libraries are not installed "
                    f"({e.name}) - run: python install_training.py")
        r.info = info
        r.note = note
        _any_size(r, area_dir)       # predict() for any size of the area
        _cache[key] = (sig, r)
        return r


def forget(area_dir=None):
    """Drop loaded models (after a new training)."""
    with _lock:
        if area_dir is None:
            _cache.clear()
        else:
            _cache.pop(os.path.abspath(area_dir), None)


def _pair(master, cur, tol):
    """[index into cur or None] per master point (one common shift of the
    whole group allowed) - the same pairing the pin check uses."""
    try:
        from vision_detect import pair_shifted
        return pair_shifted(master, cur, tol)[0]
    except Exception:                                   # noqa: BLE001
        pass
    out, used = [None] * len(master), set()          # simple fallback
    cand = sorted((np.hypot(c[0] - m[0], c[1] - m[1]), i, j)
                  for i, m in enumerate(master) for j, c in enumerate(cur))
    for d, i, j in cand:
        if d > tol:
            break
        if out[i] is None and j not in used:
            out[i] = j
            used.add(j)
    return out


def _shift(found, ox, oy, W, H):
    """Finds on the padded picture -> pixels of the area."""
    out = []
    for c, s, x1, y1, x2, y2, poly, ang in found:
        x1, x2 = max(0.0, x1 - ox), min(float(W), x2 - ox)
        y1, y2 = max(0.0, y1 - oy), min(float(H), y2 - oy)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        if poly is not None:
            poly = [[min(float(W), max(0.0, px - ox)),
                     min(float(H), max(0.0, py - oy))] for px, py in poly]
        out.append((c, s, x1, y1, x2, y2, poly, ang))
    return out


def _padded(image, cw, ch):
    H, W = image.shape[:2]
    ox, oy = (cw - W) // 2, (ch - H) // 2
    return cv2.copyMakeBorder(image, oy, ch - H - oy, ox, cw - W - ox,
                              cv2.BORDER_CONSTANT,
                              value=(114, 114, 114)), ox, oy


def _any_size(run, area_dir):
    """From now on run.predict() takes an area of any size.  Done where the
    model is loaded, so it works wherever it is called from."""
    rt = (run.info or {}).get("runtime") or {}
    # original weights: the input size can follow the area size
    run.original = rt.get("variant", "pt") == "pt" or bool(run.note)
    run.mdir = model_dir(area_dir)
    run.net_predict = run.predict
    run.predict = lambda image, conf: predict_any_size(run, image, conf)
    return run


def predict_any_size(run, image, conf):
    """run.predict() for an area that may have another size than the one the
    model was trained with.  Every network scales the picture to its own
    input size, so without this the parts would look bigger or smaller to
    it than the parts it learned."""
    info = run.info
    H, W = image.shape[:2]
    rs = info.get("region_size")
    zoom = float(info.get("zoom") or 1.0)       # camera zoom changed since
    if not rs or (int(rs[0]) == W and int(rs[1]) == H and
                  abs(zoom - 1.0) < 0.01):
        return run.net_predict(image, conf)
    tw, th = float(rs[0]) * zoom, float(rs[1]) * zoom
    if abs(tw - W) < 1 and abs(th - H) < 1:
        return run.net_predict(image, conf)
    backend = info.get("backend", "ultralytics")
    S = float(info.get("imgsz") or 640)
    square = str(info.get("family", "")).startswith("RT-DETR")
    # 1. smaller area: grey border up to the size it was trained with
    if W <= tw and H <= th:
        im, ox, oy = _padded(image, int(round(tw)), int(round(th)))
        return _shift(run.net_predict(im, conf), ox, oy, W, H)
    # 2. bigger area: a bigger network input (original weights can do that)
    m, net = run, run.net_predict
    if backend in ("ultralytics", "torchvision") and not square and \
            not getattr(run, "original", True):
        m = getattr(run, "_orig", None)
        if m is None:
            from .runtimes import make_runner
            m = run._orig = make_runner(info, run.mdir, None)
            print("Part Train: the area is bigger than the one the faster "
                  "version was built for - using the original weights "
                  "(slower). Train again and build it again in step 8.")
        net = m.predict
    k = S / max(tw, th)                          # network px per area px
    if backend == "ultralytics" and not square:
        size = max(32, int(np.ceil(max(W, H) * k / 32.0 - 1e-6)) * 32)
        side = max(max(W, H), int(round(size / k)))
        im, ox, oy = _padded(image, side if W >= H else W,
                             side if H > W else H)
        was, m.imgsz = m.imgsz, size
        try:
            return _shift(net(im, conf), ox, oy, W, H)
        finally:
            m.imgsz = was
    tr = getattr(getattr(m, "m", None), "transform", None)
    if backend == "torchvision" and tr is not None and \
            getattr(tr, "fixed_size", None) is None:
        was = tr.min_size, tr.max_size
        tr.min_size = (max(16, int(round(min(W, H) * k))),)
        tr.max_size = max(16, int(np.ceil(max(W, H) * k)))
        try:
            return net(image, conf)
        finally:
            tr.min_size, tr.max_size = was
    # 3. networks with one fixed input (RF-DETR, RT-DETR, SSDlite): keep the
    #    trained shape at least; the parts look smaller until trained again
    f = max(W / tw, H / th)
    im, ox, oy = _padded(image, max(W, int(round(tw * f))),
                         max(H, int(round(th * f))))
    return _shift(net(im, conf), ox, oy, W, H)


def object_limits(cfg, default):
    """Lowest score per master object of the area (fine tuning step 3):
    cfg["obj_scores"][i] belongs to cfg["matches"][i].  None when the area
    has no per-object values."""
    masters = (cfg or {}).get("matches") or []
    thr = (cfg or {}).get("obj_scores") or []
    if not masters or len(thr) != len(masters):
        return None
    out = []
    for t in thr:
        try:
            out.append(min(0.99, max(0.01, float(t))))
        except (TypeError, ValueError):
            out.append(default)
    return out


def detect(image, cfg, area_dir):
    """Same return shape as the other methods: (matches, output, mask).

    With per-object scores (cfg "obj_scores", one per master object in
    cfg "matches"): every found part is paired with its master object and
    kept only if it scores at least that object's value - a weak find of
    object 3 then counts as MISSING (NG) even when object 1 at the same
    score would be fine.  Parts that pair with no master object use the
    area's cutoff."""
    if not is_trained(area_dir):
        raise RuntimeError("Part Train: this area has no trained model yet "
                           "- open Part Train in the scene and train it")
    run = get_runner(area_dir)
    cfg = cfg or {}
    conf = float(cfg.get("pt_conf", run.info.get("conf", 0.5)))
    limits = object_limits(cfg, conf)
    floor = min([conf] + (limits or []))
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    with _lock:
        try:
            found = run.predict(image, max(0.01, floor))
        except Exception as e:                          # noqa: BLE001
            if not isinstance(run, _OwnProcess):
                raise
            _cache.pop(os.path.abspath(area_dir), None)   # load it afresh
            raise RuntimeError(f"Part Train: {e or 'its process stopped'}"
                               ) from e
    found.sort(key=lambda f: f[1], reverse=True)
    found = found[:max(1, 3 * int(cfg.get("max_matches", 20)))]
    names = list(run.info.get("classes") or [])
    allm = []
    for c, s, x1, y1, x2, y2, poly, ang in found:
        if poly is None:
            poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        allm.append({
            "score": float(s), "scale": 1.0, "angle": round(float(ang), 2),
            "top_left": (int(round(x1)), int(round(y1))),
            "bottom_right": (int(round(x2)), int(round(y2))),
            "poly": [[float(p[0]), float(p[1])] for p in poly],
            "cls": int(c),
            "label": names[c] if 0 <= c < len(names) else str(c),
            "min_score": conf})
    keep = [m["score"] >= conf for m in allm]
    if limits:
        master = [tuple(float(v) for v in m["center"])
                  for m in cfg["matches"]]
        cur = [((m["top_left"][0] + m["bottom_right"][0]) / 2.0,
                (m["top_left"][1] + m["bottom_right"][1]) / 2.0)
               for m in allm]
        try:
            lim = float(cfg.get("pin_limit") or 20.0)
        except (TypeError, ValueError):
            lim = 20.0
        tol = max(3.0 * lim, 12.0)
        if len(master) > 1:
            M = np.asarray(master)
            d = np.hypot(M[:, None, 0] - M[None, :, 0],
                         M[:, None, 1] - M[None, :, 1])
            d[d == 0] = np.inf
            tol = max(1.5 * lim, min(tol, 0.5 * float(d.min())))
        for i, j in enumerate(_pair(master, cur, tol)):
            if j is not None:
                allm[j]["min_score"] = limits[i]
                allm[j]["object"] = i + 1
                keep[j] = allm[j]["score"] >= limits[i]
    matches = [m for m, k in zip(allm, keep) if k]
    weak = [m for m, k in zip(allm, keep) if not k
            and m["score"] >= floor]
    matches = matches[:max(1, int(cfg.get("max_matches", 20)))]
    h = [m["bottom_right"][1] - m["top_left"][1] for m in matches]
    row = max(1, int(np.median(h)) // 2) if h else 1
    matches.sort(key=lambda m: (round((m["top_left"][1]
                                       + m["bottom_right"][1]) / 2 / row),
                                m["top_left"][0]))
    output = image.copy()
    multi = len(names) > 1
    for m in weak:                       # found, but under its own score
        pts = np.int32(np.round(m["poly"])).reshape(-1, 1, 2)
        cv2.polylines(output, [pts], True, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(output, f"{m['score']:.2f}<{m['min_score']:.2f}",
                    (m["top_left"][0], min(output.shape[0] - 4,
                                           m["bottom_right"][1] + 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1,
                    cv2.LINE_AA)
    for i, m in enumerate(matches):
        pts = np.int32(np.round(m["poly"])).reshape(-1, 1, 2)
        cv2.polylines(output, [pts], True, (0, 255, 0), 2, cv2.LINE_AA)
        txt = f"{i + 1}" + (f" {m['label']}" if multi else "") + \
            f" {m['score']:.2f}"
        cv2.putText(output, txt, (m["top_left"][0],
                                  max(12, m["top_left"][1] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    return matches, output, None
