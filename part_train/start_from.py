"""
start_from.py  -  "Start from": which weights a training begins with.

    * the general pretrained weights (as before), or
    * a model that is already trained: the one in use in this area, an
      earlier training of this area, the model of another area, or a file.
      The new training goes on from what it already knows, so more pictures
      or a changed area need far fewer epochs.

A source is a dict: {"label", "path", "model_id", "classes", "imgsz",
"region_size", "part_scale"}.     (no Qt in this file)
"""
import glob
import hashlib
import json
import os
import shutil

from . import zoo

WEIGHT_NAMES = ("weights/best.pt", "weights/last.pt",
                "checkpoint_best_total.pth", "checkpoint_best_ema.pth",
                "checkpoint_best_regular.pth")


def _json(path):
    try:
        with open(path) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def _pct(v):
    return "-" if v is None else f"{100 * float(v):.0f} %"


def from_model_dir(area_dir, where):
    """Source of the model an area uses, or None."""
    d = os.path.join(area_dir, "part_train", "model")
    i = _json(os.path.join(d, "model.json"))
    if not i or i.get("model_id") not in zoo.BY_ID:
        return None
    path = os.path.join(d, i.get("weights", "best.pt"))
    if not os.path.isfile(path):
        return None
    real = (i.get("test") or {}).get("mAP50")
    return {"label": f"{where}: {zoo.BY_ID[i['model_id']]['name']}, "
                     f"{str(i.get('trained', ''))[:16].replace('T', ' ')}"
                     + (f", real {_pct(real)}" if real is not None else ""),
            "path": os.path.abspath(path), "model_id": i["model_id"],
            "classes": list(i.get("classes") or []),
            "imgsz": i.get("imgsz"), "region_size": i.get("region_size"),
            "part_scale": i.get("part_scale", 1.0)}


def run_weights(run_dir, info):
    done = info.get("done") or {}
    for q in ([done.get("best"), done.get("last")]
              + [os.path.join(run_dir, n) for n in WEIGHT_NAMES]):
        if q and os.path.isfile(q):
            return os.path.abspath(q)
    return None


def from_runs(project):
    out = []
    for r in sorted(glob.glob(project.path("runs", "*", "run.json")),
                    reverse=True):
        i, rd = _json(r), os.path.dirname(r)
        if not i or i.get("model_id") not in zoo.BY_ID:
            continue
        path = run_weights(rd, i)
        if path is None:
            continue
        real = (i.get("test") or {}).get("mAP50")
        out.append({
            "label": f"Training {os.path.basename(rd)[:15]}: "
                     f"{zoo.BY_ID[i['model_id']]['name']}"
                     + (f", real {_pct(real)}" if real is not None else ""),
            "path": path, "model_id": i["model_id"],
            "classes": list(i.get("classes") or []),
            "imgsz": (i.get("settings") or {}).get("imgsz"),
            "region_size": i.get("region_size"),
            "part_scale": i.get("part_scale", 1.0)})
    return out


def _heads_dir(area_dir):
    d = os.path.abspath(area_dir)
    while os.path.dirname(d) != d:
        if os.path.basename(d) == "heads":
            return d
        d = os.path.dirname(d)
    return None


def from_other_areas(area_dir):
    root, me = _heads_dir(area_dir), os.path.abspath(area_dir)
    out = []
    if root is None:
        return out
    for mj in sorted(glob.glob(os.path.join(
            glob.escape(root), "*", "parents", "*", "children", "*",
            "part_train", "model", "model.json"))):
        ad = os.path.dirname(os.path.dirname(os.path.dirname(mj)))
        if os.path.abspath(ad) == me:
            continue
        bits = os.path.relpath(ad, root).split(os.sep)
        s = from_model_dir(ad, f"{bits[0]} / {bits[2]} / {bits[4]}")
        if s:
            s["part_scale"] = None      # another camera / place: not known
            out.append(s)
    return out


def sources(project):
    """[(group title, [source])] - everything trained that is found."""
    area = os.path.dirname(project.root)
    used = from_model_dir(area, "In use in this area")
    return [("This area", ([used] if used else []) + from_runs(project)),
            ("Other areas", from_other_areas(area))]


def identify(path, chosen=None):
    """Source for a weights FILE.  Reads which model it is; `chosen` = the
    model picked in the list, used when the file does not say it.
    Raises ValueError with a plain reason."""
    if not os.path.isfile(path):
        raise ValueError("the file is not there")
    try:
        import torch
        try:
            import ultralytics  # noqa: F401   (needed to open its files)
        except ImportError:
            pass
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:                              # noqa: BLE001
        raise ValueError(f"this is not a trained PyTorch model "
                         f"({type(e).__name__}: {str(e)[:200]})") from None
    src = {"label": f"File: {os.path.basename(path)}",
           "path": os.path.abspath(path), "model_id": None, "classes": [],
           "imgsz": None, "region_size": None, "part_scale": None}
    if not isinstance(ck, dict):
        raise ValueError("this file holds no model that can be trained on")
    meta = ck.get("meta") if isinstance(ck.get("meta"), dict) else {}
    net = ck.get("ema") or ck.get("model")
    if meta.get("model_id") in zoo.BY_ID:               # torchvision, ours
        src.update(model_id=meta["model_id"], imgsz=meta.get("imgsz"),
                   classes=list(meta.get("classes") or []))
    elif hasattr(net, "yaml"):                          # Ultralytics
        y = net.yaml if isinstance(net.yaml, dict) else {}
        stem = os.path.splitext(os.path.basename(str(
            y.get("yaml_file") or "")))[0]
        names = getattr(net, "names", None) or {}
        src["classes"] = list(names.values() if isinstance(names, dict)
                              else names)
        src["imgsz"] = (ck.get("train_args") or {}).get("imgsz")
        for m in zoo.CATALOG:
            if m["backend"] == "ultralytics" and stem in (
                    os.path.splitext(m["weights"])[0], m["id"]):
                src["model_id"] = m["id"]
                break
        else:
            raise ValueError(f"the model kind '{stem or 'unknown'}' is not "
                             "in the list of Part Train")
    elif chosen is not None and chosen["backend"] == "rfdetr" and \
            "model" in ck:
        src["model_id"] = chosen["id"]     # RF-DETR files do not name it
    else:
        raise ValueError(
            "the file does not say which model it is. For an RF-DETR file, "
            "first click the same RF-DETR model in the list, then open the "
            "file again.")
    src["imgsz"] = src["imgsz"] if isinstance(src["imgsz"], int) else None
    return src


def same_parts(src, classes):
    return list(src.get("classes") or []) == list(classes)


def parts_note(src, classes):
    """Plain words: do the part names fit?"""
    old, new = list(src.get("classes") or []), list(classes)
    if not old:
        return ""
    if old == new:
        return "Same part names - it goes on from what it knows."
    return ("Its part names are different (" + ", ".join(
        str(c) for c in old[:6]) + (", …" if len(old) > 6 else "") + "): it "
        "keeps what it learned about seeing parts and learns the names "
        "again.")


def image_size(src, project, stride=32, lo=64, hi=1536):
    """Training size that shows the parts as big as the start model knows
    them, also when the area size changed.  None = not known."""
    rs, s0 = src.get("region_size"), src.get("imgsz")
    now = project.data.get("region_size")
    if not rs or not s0 or not now:
        return None
    zoom = 1.0
    if src.get("part_scale"):
        zoom = float(project.data.get("part_scale", 1.0)) / float(
            src["part_scale"])
    want = float(s0) * max(now) / (max(rs) * zoom)
    return int(max(lo, min(hi, round(want / stride) * stride)))


def take_copy(src, run_dir):
    """Own copy of the start weights in the run folder: 'Use this model'
    replaces the model folder it may come from."""
    ext = os.path.splitext(src["path"])[1]
    dst = os.path.join(run_dir, "start" + ext)
    shutil.copy2(src["path"], dst)
    return {"path": os.path.abspath(dst), "label": src["label"],
            "model_id": src["model_id"],
            "classes": list(src.get("classes") or [])}


def cloud_name(path):
    """File name on Kaggle; it changes when the content changes."""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return f"vs_start_{h.hexdigest()[:10]}{os.path.splitext(path)[1]}"


def verdict(base, new, n, real=True):
    """(level, title, text) for the results: better than before?"""
    key = "mAP50-95" if (base or {}).get("mAP50-95") is not None else "mAP50"
    a, b = (base or {}).get(key), (new or {}).get(key)
    if a is None or b is None:
        return None
    on = f"{n} real test shot(s)" if real else "the validation pictures"
    txt = (f"On {on}: box fit (mAP50-95) {_pct(a)} before, {_pct(b)} now; "
           f"found (mAP50) {_pct(base.get('mAP50'))} before, "
           f"{_pct(new.get('mAP50'))} now.")
    if b > a + 0.01:
        return "good", "Better than the model it started from", txt
    if b < a - 0.01:
        return ("warn", "Not better than the model it started from",
                txt + " Keep the old model, or add more pictures of the "
                "cases it gets wrong.")
    return "info", "About as good as the model it started from", txt
