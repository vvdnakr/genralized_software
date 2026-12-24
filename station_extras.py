"""
station_extras.py  -  logic (no Qt) for:
  1. copying the camera / MES / machine settings of another model
  2. signal rules: a signal may be used again in ANOTHER model (the open model
     decides), never twice in one model; the Select signal is unique
  3. results of VALIDATION parts: own file, kept as long as the other run data
     (app_config.yaml -> retention: days, 2)
  4. pictures of "Compare with Master" that lie exactly on each other
The windows are in station_extras_ui.py.
"""
import copy
import json
import os
import re
import shutil
import threading
import time

import cv2
import numpy as np


# ============================================================ 1. copy
def _keep_old(path):
    """One backup next to the file before it is replaced."""
    if os.path.isfile(path):
        shutil.copy2(path, path + ".before_copy")


def copy_cameras(heads, src, dst):
    """Cameras (order), their settings sets, the light limits and the
    camera of scenes with the same name.  The light reference is NOT copied:
    it belongs to the master pictures of the other model."""
    a, b = heads.camera_store(src), heads.camera_store(dst)
    if not a.has_cameras():
        raise ValueError(f"the model '{src}' has no cameras chosen")
    _keep_old(b.path)
    own = copy.deepcopy(b.d["scenes"])
    b.d["cameras"] = copy.deepcopy(a.d["cameras"])
    b.d["profiles"] = copy.deepcopy(a.d["profiles"])
    b.d["drift"] = copy.deepcopy(a.d["drift"])
    b.d["scenes"] = {}
    for sc in set(own) | set(heads.list_parents(dst)):
        s = a.scene(sc) if sc in a.d["scenes"] else b.scene(sc)
        b.d["scenes"][sc] = {"cam_id": s.get("cam_id", ""),
                             "profile": s.get("profile", "")}
    b.save()
    return [c.get("name", c["id"]) for c in b.d["cameras"]]


def copy_mes(heads, src, dst):
    """All MES settings except the validation barcodes (they belong to the
    parts of one model)."""
    cfg = heads.get_mes(src)
    if not os.path.isfile(heads.mes_path(src)):
        raise ValueError(f"the model '{src}' has no MES settings")
    cfg.pop("validation_serials", None)
    cfg.pop("results_dir", None)
    _keep_old(heads.mes_path(dst))
    heads.set_mes(dst, **cfg)


def _pairs(own, other):
    """{own name: other name}: the same name first, the rest by order."""
    out = {n: n for n in own if n in other}
    rest = [n for n in other if n not in out]
    for n in own:
        if n not in out and rest:
            out[n] = rest.pop(0)
    return out


def merge_comm(src, dst, select):
    """The signals of `src` put on the scenes / areas of `dst`.
    -> (new data, [text of what was put where], [own names left empty])"""
    new = copy.deepcopy(dst)
    for part in ("head", "qr", "events"):
        for k in new[part]:
            new[part][k] = src[part].get(k, "")
    new["head"]["SELECT"] = select
    lines, empty = [], []
    sp = _pairs(list(dst["parents"]), list(src["parents"]))
    for p, pc in new["parents"].items():
        if p not in sp:
            empty.append(p)
            continue
        a = src["parents"][sp[p]]
        for k in pc:
            if k != "children":
                pc[k] = a.get(k, pc[k])
        if sp[p] != p:
            lines.append(f"scene '{p}' got the signals of '{sp[p]}'")
        cp = _pairs(list(pc["children"]), list(a["children"]))
        for c, cc in pc["children"].items():
            if c not in cp:
                empty.append(f"{p}/{c}")
                continue
            cc.update({k: a["children"][cp[c]].get(k, "") for k in cc})
    return new, lines, empty


# ============================================================ 2. signals
def signal_key(text, s7=False):
    """What makes two signals the same.  PLC: address = value, the ACK
    behind '>' does not count."""
    t = str(text or "").strip()
    return re.sub(r"\s+", "", t.split(">")[0]).upper() if s7 else t


def in_signals(data, camera_qr=True):
    """[(where, text)] of every signal the machine sends to us."""
    out = [("model Select signal", data["head"].get("SELECT")),
           ("ask current model", data["events"].get("ASK_MODEL")),
           ("back to models", data["events"].get("BACK"))]
    if camera_qr:
        out.append(("QR trigger", data["qr"].get("TRIGGER")))
    for p, pc in data["parents"].items():
        out.append((f"scene {p}", pc.get("PLC")))
        for c, cc in pc["children"].items():
            out.append((f"area {p}/{c}", cc.get("PLC")))
    return [(w, str(t).strip()) for w, t in out if str(t or "").strip()]


def signal_problems(data, camera_qr, others, s7=False):
    """Plain texts, [] = fine.
    others = {model: (data, camera_qr)} of every other model."""
    bad, seen = [], {}
    own = in_signals(data, camera_qr)
    for where, t in own:
        k = signal_key(t, s7)
        if k in seen:
            bad.append(f"'{t}' is used twice in this model: {seen[k]} and "
                       f"{where}")
        else:
            seen[k] = where
    sel = signal_key(data["head"].get("SELECT"), s7)
    for m, (d, qr) in others.items():
        osel = signal_key(d["head"].get("SELECT"), s7)
        if osel and osel in seen:
            bad.append(f"'{d['head']['SELECT']}' ({seen[osel]}) is the "
                       f"Select signal of model '{m}'")
        for where, t in in_signals(d, qr):
            if sel and signal_key(t, s7) == sel and \
                    where != "model Select signal":
                bad.append(f"the Select signal '{t}' is already used in "
                           f"model '{m}': {where}")
    return bad


def trigger_map(models, report):
    """{text: scope} for every signal of every model.
    models = [(model, data, camera_qr)].  A text used by several models ->
    ("multi", {model: scope}).  report(text) for a signal that is ignored."""
    m = {}
    for h, d, _qr in models:                 # Select first: always wins
        t = str(d["head"].get("SELECT") or "").strip()
        if not t:
            continue
        if t in m:
            report(f"duplicate Select signal '{t}': models '{m[t][1]}' and "
                   f"'{h}' - '{h}' is ignored")
        else:
            m[t] = ("select", h)
    for h, d, qr in models:
        todo = [(d["events"].get("ASK_MODEL"), ("ask",), "ASK_MODEL"),
                (d["events"].get("BACK"), ("back",), "BACK")]
        if qr:
            todo.append((d["qr"].get("TRIGGER"), ("qr", h), "qr_trigger"))
        for p, pc in d["parents"].items():
            todo.append((pc.get("PLC"), ("run", h, ("parent", p)), p))
            for c, cc in pc["children"].items():
                todo.append((cc.get("PLC"), ("run", h, ("child", p, c)),
                             f"{p}/{c}"))
        mine = {}
        for text, scope, where in todo:
            t = str(text or "").strip()
            if not t:
                continue
            old = m.get(t)
            if (old and old[0] == "select") or t in mine:
                report(f"duplicate signal '{t}' ({h}/{where}) ignored - "
                       + (f"it is the Select signal of '{old[1]}'"
                          if old and old[0] == "select"
                          else "already used in this model"))
                continue
            mine[t] = scope
        for t, scope in mine.items():
            old = m.get(t)
            if old is None:
                m[t] = ("one", h, scope)
            else:
                d2 = old[1] if old[0] == "multi" else {old[1]: old[2]}
                m[t] = ("multi", dict(d2, **{h: scope}))
    out = {}
    for t, s in m.items():
        if s[0] == "one":
            out[t] = s[2]
        elif s[0] == "multi" and len(set(map(repr, s[1].values()))) == 1:
            out[t] = next(iter(s[1].values()))     # ask / back everywhere
        else:
            out[t] = s
    return out


def pick_scope(by_model, current):
    """The meaning of a shared signal for the model that is open (None =
    not for this model).  'ask' and 'back' of any model always work."""
    if current in by_model:
        return by_model[current]
    for s in by_model.values():
        if s[0] in ("ask", "back"):
            return s
    return None


# ============================================================ 3. validation
_vlock = threading.Lock()


def safe_name(s):
    return "".join(c if c.isalnum() or c in "-_." else "_"
                   for c in str(s))[:80] or "part"


def val_file(head_dir):
    return os.path.join(head_dir, "validation_history.json")


def val_dir(head_dir, serial=None):
    d = os.path.join(head_dir, "validation_logs")
    return os.path.join(d, safe_name(serial)) if serial else d


def _val_read(head_dir):
    try:
        with open(val_file(head_dir), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, list) else []
    except (OSError, ValueError):
        return []


def _val_write(head_dir, items):
    p = val_file(head_dir)
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(items, f)
    os.replace(p + ".tmp", p)


def _days(days):
    try:
        return float(days)
    except (TypeError, ValueError):
        return 2.0


def _young(items, days):
    d = _days(days)
    if d <= 0:                                # 0 = keep for ever
        return items
    lim = time.time() - d * 86400.0
    return [r for r in items if float(r.get("ts") or 0) >= lim]


def val_records(head_dir, days):
    """Tests of validation parts that are not too old, oldest first."""
    with _vlock:
        return _young(_val_read(head_dir), days)


def val_add(head_dir, rec, days):
    with _vlock:
        _val_write(head_dir, _young(_val_read(head_dir), days) + [rec])


def val_purge(head_dir, days):
    """Drop old tests from the file -> how many."""
    if not os.path.isfile(val_file(head_dir)):
        return 0
    with _vlock:
        a = _val_read(head_dir)
        b = _young(a, days)
        if len(b) != len(a):
            _val_write(head_dir, b)
        return len(a) - len(b)


def val_summary(records, serials=()):
    """[(serial, ok, ng)]: the parts of the MES list first (also the ones
    not tested yet), then others that were tested."""
    order = [str(s) for s in serials]
    for r in records:
        if r.get("serial") not in order:
            order.append(r.get("serial"))
    return [(s, sum(1 for r in records if r.get("serial") == s and r["ok"]),
             sum(1 for r in records if r.get("serial") == s and not r["ok"]))
            for s in order]


def val_save_files(head_dir, serial, stamp, images, lines, max_w=1024,
                   quality=75):
    """Pictures + report of one test (worker thread)."""
    d = val_dir(head_dir, serial)
    os.makedirs(d, exist_ok=True)
    for (_label, fn), img in images:
        if img.shape[1] > max_w:
            k = max_w / float(img.shape[1])
            img = cv2.resize(img, None, fx=k, fy=k,
                             interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(d, fn), img,
                    [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    with open(os.path.join(d, f"{stamp}_report.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ============================================================ 4. compare
def bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def crop_at(img, reg):
    """The region at its full size; what lies outside the picture is dark.
    So the same region of two pictures always lies on each other."""
    img = bgr(img)
    x, y, w, h = [int(v) for v in reg]
    out = np.full((max(1, h), max(1, w), 3), 25, np.uint8)
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 > x0 and y1 > y0:
        out[y0 - y:y1 - y, x0 - x:x1 - x] = img[y0:y1, x0:x1]
    return out


def compare_pair(master, current, reg=None, rects=()):
    """-> (master, current) of the same size, same place; and a warning when
    the camera picture has another size than the master."""
    mh, mw = master.shape[:2]
    ch, cw = current.shape[:2]
    warn = "" if (mh, mw) == (ch, cw) else (
        f"The camera picture is {cw} x {ch} now, the master was {mw} x {mh}: "
        "save the areas of this scene again.")
    if reg is None:
        reg = (0, 0, max(mw, cw), max(mh, ch))
    a, b = crop_at(master, reg), crop_at(current, reg)
    for r in rects:
        x, y, w, h = [int(v) for v in r]
        for im in (a, b):
            cv2.rectangle(im, (x, y), (x + w, y + h), (255, 120, 0), 2)
    return a, b, warn
