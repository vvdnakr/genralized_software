"""
plc_station.py  -  the PLC (Siemens S7, snap7) communication.  No Qt.

Completely separate from the socket communication: own settings, own
connection, own log, own window (plc_station_ui.py).  Both can run together.

The DB number is set ONCE.  A signal is only a word and a value:
    trigger   DBW [4] = [1]      PLC -> PC   starts scenes / reads the QR,
              ACK DBW [10] = [1] PC -> PLC   sent when the test really starts
    receiver  DBW [6]  OK [1]  NG [2]        PC -> PLC   a result or a text

models/plc_global.yaml            connection, DB, heartbeat, model select word
models/heads/<model>/plc.yaml     number of the model, its triggers, receivers
"""
import collections
import copy
import datetime
import os
import re
import shutil
import threading
import time

import yaml

import plc_s7

TYPES = [("W", "DBW"), ("X", "DBX (bit)"), ("B", "DBB"), ("D", "DBD")]
GLOBAL = {"enabled": False, "ip": "192.168.0.1", "port": 102, "rack": 0,
          "slot": 1, "db": 1, "poll_ms": 10, "model_word": "",
          "heartbeat": {"on": False, "word": "", "period_s": 0.5, "max": 100,
                        "only_camera_ok": True}}
MODEL = {"number": "", "clear": True, "triggers": [], "receivers": []}
TRIGGER = {"type": "W", "word": "", "value": "1", "do": "scenes",
           "scenes": [], "ack_type": "W", "ack_word": "", "ack_value": "1",
           "ack_off": False}
RECEIVER = {"type": "W", "word": "", "kind": "scene", "scene": "",
            "areas": [], "ok": "1", "ng": "2", "only_if": ""}
KEEP_S = 5.0          # a write waits this long for a lost connection


# ================================================================ settings
def _merge(base, d):
    out = copy.deepcopy(base)
    for k, v in (d or {}).items():
        if k in out:
            out[k] = _merge(out[k], v) if isinstance(out[k], dict) and out[k] \
                else v
    return out


def _load(path, base):
    try:
        with open(path, encoding="utf-8") as f:
            d = yaml.safe_load(f)
    except (OSError, yaml.YAMLError):
        d = None
    return _merge(base, d if isinstance(d, dict) else {})


def _save(path, d):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        yaml.safe_dump(d, f, sort_keys=False, allow_unicode=True)
    os.replace(path + ".tmp", path)


def global_file(models_dir):
    return os.path.join(models_dir, "plc_global.yaml")


def model_file(head_dir):
    return os.path.join(head_dir, "plc.yaml")


def load_global(models_dir):
    return _load(global_file(models_dir), GLOBAL)


def save_global(models_dir, d):
    _save(global_file(models_dir), d)


def load_model(head_dir):
    d = _load(model_file(head_dir), MODEL)
    d["triggers"] = [_merge(TRIGGER, t) for t in d["triggers"] or []]
    d["receivers"] = [_merge(RECEIVER, r) for r in d["receivers"] or []]
    return d


def save_model(head_dir, d):
    _save(model_file(head_dir), d)


# ================================================================ addresses
def address(db, typ, word):
    """DB number + type + what was typed -> plc_s7.Addr (ValueError)."""
    w = str(word).strip()
    if typ == "X":
        m = re.fullmatch(r"(\d+)\.([0-7])", w)
        if not m:
            raise ValueError(f"'{w}' is not a bit (example: 0.1)")
        return plc_s7.Addr(int(db), "X", int(m[1]), int(m[2]))
    length = 254
    if typ == "S" and re.fullmatch(r"\d+\.\d+", w):   # "46.50" = STRING[50]
        w, length = w.split(".")[0], int(w.split(".")[1])
        if not 1 <= length <= 254:
            raise ValueError("a text is 1 to 254 characters long")
    if not w.isdigit():
        raise ValueError(f"'{w}' is not a word number" if w
                         else "the word number is missing")
    if typ == "S":
        return plc_s7.Addr(int(db), "S", int(w), maxlen=length)
    return plc_s7.Addr(int(db), typ, int(w))


def number(addr, text):
    """Typed value, None = the box is empty (nothing is written)."""
    t = str("" if text is None else text).strip()
    if not t:
        return None
    try:
        v = addr.value_from_text(t)
    except ValueError as e:
        raise ValueError(f"'{t}' is not a value for {addr.text}") from e
    # words are read as signed numbers
    lim = {"W": 1 << 16, "D": 1 << 32}.get(addr.kind)
    return v - lim if lim and v >= lim // 2 else v


def is_text(r):
    return r["kind"] in ("text", "barcode")


def r_type(r):
    return "S" if is_text(r) else r["type"]


def label(r):
    k = r["kind"]
    return {"model": "model result", "scene": f"scene {r['scene']}",
            "areas": (f"area {r['areas'][0]}" if len(r["areas"]) == 1 else
                      "group " + " + ".join(r["areas"])),
            "text": f"text of {(r['areas'] or ['?'])[0]}",
            "barcode": "part barcode / QR text",
            "qr": "QR read result", "mes_fail": "MES upload failed",
            "model_no": "number of the open model"}.get(k, k)


def trigger_label(t):
    return ("read the QR" if t["do"] == "qr" else
            "all scenes" if t["do"] == "all" else
            "scene " + " + ".join(t["scenes"]))


def scenes_of(r):
    if r["kind"] == "scene":
        return {r["scene"]}
    if r["kind"] in ("areas", "text"):
        return {a.split("/", 1)[0] for a in r["areas"]}
    return set()


# ================================================================ checks
def problems(g, name, cfg, others, structure):
    """Plain texts, [] = fine.  others = {model: cfg};
    structure = {scene: [areas]} of this model."""
    bad, used = [], []
    db = g["db"]

    def put(what, typ, word, role):
        try:
            a = address(db, typ, word)
        except ValueError as e:
            bad.append(f"{what}: {e}")
            return None
        used.append((what, a, role))
        return a

    def val(what, a, text, need=True):
        if a is None:
            return None
        try:
            v = number(a, text)
        except ValueError as e:
            bad.append(f"{what}: {e}")
            return None
        if v is None and need:
            bad.append(f"{what}: the value is missing")
        return v
    if g["heartbeat"]["on"]:
        put("Heartbeat", "W", g["heartbeat"]["word"], "out")
    if str(g["model_word"]).strip():
        a = put("Model select", "W", g["model_word"], "in")
        v = val("Model number", a, cfg["number"])
        for m, o in others.items():
            try:
                if v is not None and a and number(a, o["number"]) == v:
                    bad.append(f"Model number {v} is already used by model "
                               f"'{m}'")
            except ValueError:
                pass
    seen = {}
    areas = {f"{s}/{a}" for s, ar in structure.items() for a in ar}
    for i, t in enumerate(cfg["triggers"], 1):
        what = f"Trigger {i} ({trigger_label(t)})"
        a = put(what, t["type"], t["word"], "in")
        v = val(what, a, t["value"])
        if a is not None and v is not None:
            if (a.key, v) in seen:
                bad.append(f"{what}: {a.text} = {t['value']} is already "
                           f"{seen[(a.key, v)]}")
            seen[(a.key, v)] = what
            if v == 0:
                bad.append(f"{what}: 0 cannot start a test")
        if t["do"] == "scenes":
            miss = [s for s in t["scenes"] if s not in structure]
            if miss or not t["scenes"]:
                bad.append(f"{what}: " + (f"scene '{miss[0]}' does not exist"
                                          if miss else "choose a scene"))
        if str(t["ack_word"]).strip():
            a = put(f"ACK of trigger {i}", t["ack_type"], t["ack_word"],
                    "ack")
            val(f"ACK of trigger {i}", a, t["ack_value"])
    for i, r in enumerate(cfg["receivers"], 1):
        what = f"Receiver {i} ({label(r)})"
        a = put(what, r_type(r), r["word"],
                "mes" if r["kind"] == "mes_fail" else "out")
        if r["kind"] == "scene" and r["scene"] not in structure:
            bad.append(f"{what}: this scene does not exist")
        if r["kind"] in ("areas", "text"):
            miss = [x for x in r["areas"] if x not in areas]
            if miss or not r["areas"]:
                bad.append(f"{what}: " + (f"area '{miss[0]}' does not exist"
                                          if miss else "choose an area"))
        if r["only_if"] and r["only_if"] not in areas:
            bad.append(f"{what}: area '{r['only_if']}' does not exist")
        if not is_text(r) and r["kind"] != "model_no":
            v1 = val(what, a, r["ok"], False)
            v2 = val(what, a, r["ng"], False)
            if v1 is None and v2 is None:
                bad.append(f"{what}: type a value")
            elif v1 == v2 and r["kind"] != "mes_fail":
                bad.append(f"{what}: OK and NG have the same value")
    for i, (w1, a, r1) in enumerate(used):
        for w2, b, r2 in used[i + 1:]:
            if a.start >= b.start + b.size or b.start >= a.start + a.size:
                continue
            if a.kind == b.kind == "X" and a.bit != b.bit:
                continue
            if a.key == b.key and r1 == r2 and r1 in ("in", "ack"):
                continue           # one word, several values / shared ACK
            if a.key == b.key and {r1, r2} == {"out", "mes"}:
                continue           # MES failed: sent INSTEAD of the result
            bad.append(f"{w1} and {w2} use the same bytes ({a.text})")
    return bad


def suggest(g, structure, cfg):
    """Rows for every scene / area that has none yet, on free words."""
    new = copy.deepcopy(cfg)
    ends = [0]
    for typ, w in [("W", g["model_word"]), ("W", g["heartbeat"]["word"])] + \
            [(t["type"], t["word"]) for t in new["triggers"]] + \
            [(t["ack_type"], t["ack_word"]) for t in new["triggers"]] + \
            [("W" if is_text(r) else r["type"], r["word"])
             for r in new["receivers"]]:
        try:
            a = address(1, typ, w)
            ends.append(a.start + a.size)
        except ValueError:
            pass
    texts = [int(str(r["word"]).split(".")[0]) for r in new["receivers"]
             if is_text(r) and str(r["word"]).split(".")[0].isdigit()]
    pos = [max(ends) + max(ends) % 2]

    def nxt():
        while any(t - 1 <= pos[0] < t + 256 for t in texts):
            pos[0] += 2
        pos[0] += 2
        return str(pos[0] - 2)
    for s, ar in structure.items():
        if not any(t["do"] == "all" or s in t["scenes"]
                   for t in new["triggers"]):
            new["triggers"].append(dict(TRIGGER, word=nxt(), scenes=[s],
                                        ack_word=nxt()))
        if not any(r["kind"] == "scene" and r["scene"] == s
                   for r in new["receivers"]):
            new["receivers"].append(dict(RECEIVER, word=nxt(), scene=s,
                                         areas=[]))
        for a in ar:
            if not any(r["kind"] == "areas" and r["areas"] == [f"{s}/{a}"]
                       for r in new["receivers"]):
                new["receivers"].append(dict(
                    RECEIVER, word=nxt(), kind="areas", areas=[f"{s}/{a}"]))
    return new


def copy_model(src, src_struct, dst_struct):
    """The rows of another model on the scenes / areas of this one (same
    name first, then by order).  The model number stays empty."""
    from station_extras import _pairs
    sp = {v: k for k, v in _pairs(list(dst_struct), list(src_struct)).items()}
    ap = {}
    for s, d in sp.items():
        for own, oth in _pairs(list(dst_struct[d]),
                               list(src_struct[s])).items():
            ap[f"{s}/{oth}"] = f"{d}/{own}"
    new, lost = copy.deepcopy(src), []
    new["number"] = ""
    trig, rec = [], []
    for t in new["triggers"]:
        if t["do"] == "scenes":
            if not t["scenes"] or any(s not in sp for s in t["scenes"]):
                lost.append(trigger_label(t))
                continue
            t["scenes"] = [sp[s] for s in t["scenes"]]
        trig.append(t)
    for r in new["receivers"]:
        name = label(r)
        if r["kind"] == "scene":
            if r["scene"] not in sp:
                lost.append(name)
                continue
            r["scene"] = sp[r["scene"]]
        if r["kind"] in ("areas", "text"):
            if any(a not in ap for a in r["areas"]):
                lost.append(name)
                continue
            r["areas"] = [ap[a] for a in r["areas"]]
        r["only_if"] = ap.get(r["only_if"], "")
        rec.append(r)
    new["triggers"], new["receivers"] = trig, rec
    return new, lost


# ================================================== take over old S7 signals
def from_old(comm):
    """communication.yaml with 'DB1.DBW4=1' texts -> (model cfg, db or None,
    model select word or None, [what could not be taken over])"""
    out, lost, dbs = copy.deepcopy(MODEL), [], []

    def w(a):
        dbs.append(a.db)
        return {"type": a.kind, "word": f"{a.start}.{a.bit}"
                if a.kind == "X" else str(a.start)}

    def n(v):
        return str(int(v)) if isinstance(v, bool) else str(v)
    sel = None
    try:
        c = plc_s7.parse_condition(comm["head"].get("SELECT") or "")
        sel, out["number"] = w(c.addr)["word"], n(c.value)
    except ValueError:
        pass

    def result(ok, ng, **kw):
        if not (ok or ng):
            return
        try:
            a = plc_s7.parse_writes(ok)
            b = plc_s7.parse_writes(ng)
            if len(a) != 1 or len(b) != 1 or a[0][0].key != b[0][0].key:
                raise ValueError
            out["receivers"].append(_merge(RECEIVER, dict(
                kw, ok=n(a[0][1]), ng=n(b[0][1]), **w(a[0][0]))))
        except ValueError:
            lost.append(f"{ok} / {ng}")
    for p, pc in comm["parents"].items():
        if pc.get("PLC"):
            try:
                c = plc_s7.parse_condition(pc["PLC"])
                t = dict(TRIGGER, scenes=[p], value=n(c.value), **w(c.addr))
                if c.ack:
                    k = w(c.ack[0][0])
                    t.update(ack_type=k["type"], ack_word=k["word"],
                             ack_value=n(c.ack[0][1]))
                out["triggers"].append(t)
            except ValueError:
                lost.append(pc["PLC"])
        if pc.get("area_wise", True):
            for a, cc in pc["children"].items():
                result(cc.get("OK"), cc.get("NG"), kind="areas",
                       areas=[f"{p}/{a}"])
        result(pc.get("OK"), pc.get("NG"), kind="scene", scene=p)
    result(comm["head"].get("OK"), comm["head"].get("NG"), kind="model")
    for k, v in (comm.get("events") or {}).items():
        if not re.match(r"(?i)\s*DB\d+\.", str(v or "")):
            continue
        try:
            a = plc_s7.parse_writes(v)
            if k != "MES_FAIL" or len(a) != 1:
                raise ValueError
            out["receivers"].append(_merge(RECEIVER, dict(
                kind="mes_fail", ok=n(a[0][1]), ng="", **w(a[0][0]))))
        except ValueError:
            lost.append(f"{k}: {v}")
    if len(set(dbs)) > 1:
        lost.append(f"several data blocks {sorted(set(dbs))}: only one DB "
                    "number is used now")
    return out, (dbs[0] if dbs else None), sel, lost


# ================================================================ log
class PlcLog:
    """Same calls as the socket log, own file plc_<date>.log."""

    def __init__(self, folder=None, maxlen=800):
        self.dir, self.seq = folder, 0
        self.entries = collections.deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def add(self, kind, text):
        now = datetime.datetime.now()
        line = f"{now:%H:%M:%S.%f}"[:-3] + f" | {kind:<3} | {text}"
        with self._lock:
            self.seq += 1
            self.entries.append((self.seq, line))
            if self.dir:
                try:
                    os.makedirs(self.dir, exist_ok=True)
                    with open(os.path.join(
                            self.dir, f"plc_{now:%Y-%m-%d}.log"), "a",
                            encoding="utf-8") as f:
                        f.write(f"{now:%Y-%m-%d} {line}\n")
                except OSError:
                    pass

    def since(self, seq):
        with self._lock:
            return [(s, t) for s, t in self.entries if s > seq]


# ================================================================ engine
class PlcEngine:
    """app.plc.  Poll thread (reads, heartbeat), write thread (in order);
    everything about models and tests happens on the screen thread.

    app needs: after(ms, fn), heads, engine, plc_screen(), show_head(),
    alert(), clear_alert(), process_running(), _health"""
    RETRY_S = 3

    def __init__(self, app, models_dir, log, client_factory=None):
        self.app, self.dir, self.log = app, models_dir, log
        self.link = plc_s7.S7Link(client_factory)
        self.g = load_global(models_dir)
        self.enabled = self.connected = False
        self.values = {}              # address key -> last value read
        self.watch = []               # more addresses for the open window
        self._gen, self._sig, self._sig_t = 0, None, 0.0
        self._models, self._pairs, self._seen = {}, {}, {}
        self._no, self._no_seen = None, False
        self._hb, self._hb_t = 0, 0.0
        self._out = collections.deque()
        self._cv = threading.Condition()
        self._told = False
        # screen thread
        self.want, self.jobs, self.seq = None, [], None
        self._known, self._waiting, self._inside = {}, False, False
        self._ack_off = []            # (trigger key, value, ack address)

    # ------------------------------------------------------------ on / off
    def start(self):
        if self.enabled:
            return True
        if self.app.engine.protocol == "siemens_s7":
            self.log.add("ERR", "the OLD PLC mode of the socket page is "
                                "still on - press 'Take over old PLC "
                                "settings' in the PLC window")
            return False
        self.g = load_global(self.dir)
        self.enabled, self._gen, self._sig = True, self._gen + 1, None
        self._told = False
        g = self._gen
        for fn in (self._poll_loop, self._write_loop):
            threading.Thread(target=fn, args=(g,), daemon=True).start()
        self.log.add("EVT", f"PLC communication ON  ({self.g['ip']}:"
                            f"{self.g['port']}, DB{self.g['db']})")
        return True

    def stop(self):
        if not self.enabled:
            return
        self.enabled = self.connected = False
        self._gen += 1
        with self._cv:
            self._out.clear()
            self._cv.notify_all()
        self.link.disconnect()
        self.values = {}
        self.want, self.jobs, self.seq, self._ack_off = None, [], None, []
        self.app.after(0, lambda: self.app.clear_alert("plc"))
        self.log.add("EVT", "PLC communication OFF")

    def autostart(self):
        if self.g.get("enabled"):
            self.start()

    def set_enabled(self, on):
        self.g["enabled"] = bool(on)
        save_global(self.dir, self.g)
        return self.start() if on else self.stop()

    def restart(self):
        """After the settings were saved."""
        on = self.enabled
        self.stop()
        self.g = load_global(self.dir)
        self._known = {}
        if on:
            self.start()

    def online(self):
        return self.enabled and self.connected

    def status_text(self):
        if not self.enabled:
            return "PLC communication is OFF"
        return (("PLC connected" if self.connected
                 else "connecting to the PLC...")
                + f"  ·  {self.g['ip']}:{self.g['port']}  DB{self.g['db']}")

    # ------------------------------------------------------------ models
    def model(self, head):
        return load_model(self.app.heads._head_dir(head))

    def _reload(self):
        """Poll thread: read the yaml files again when one changed."""
        if time.time() - self._sig_t < 1.0 and self._sig is not None:
            return
        self._sig_t = time.time()
        heads = self.app.heads
        sig = []
        for h in heads.list_heads():
            try:
                sig.append((h, os.stat(model_file(
                    heads._head_dir(h))).st_mtime_ns))
            except OSError:
                sig.append((h, 0))
        if sig == self._sig:
            return
        self._sig = sig
        models, pairs = {}, {}
        for h, there in sig:
            if not there:
                continue
            models[h] = cfg = self.model(h)
            for t in cfg["triggers"]:
                try:
                    a = address(self.g["db"], t["type"], t["word"])
                    v = number(a, t["value"])
                    if v:
                        pairs[(a.key, v)] = a
                except ValueError:
                    pass
        self._models, self._pairs = models, pairs
        self._no_seen = False
        self.log.add("EVT", f"{len(models)} model(s), watching "
                            f"{len(pairs)} trigger value(s)")

    def head_of(self, no):
        a = address(1, "W", "0")
        for h, cfg in self._models.items():
            try:
                if no is not None and number(a, cfg["number"]) == no:
                    return h
            except ValueError:
                pass
        return None

    # ------------------------------------------------------------ poll thread
    def _alive(self, g):
        return self.enabled and g == self._gen

    def _nap(self, s, g):
        end = time.time() + s
        while self._alive(g) and time.time() < end:
            time.sleep(min(0.1, max(0.0, end - time.time())))

    def _poll_loop(self, g):
        started = time.time()
        while self._alive(g):
            c = self.g
            if not self.connected:
                try:
                    self.link.connect(c["ip"], c["rack"], c["slot"],
                                      c["port"])
                except Exception as e:               # noqa: BLE001
                    if not self._told:
                        self._told = True
                        self.log.add("ERR", f"no connection to {c['ip']}:"
                                            f"{c['port']} ({e}) - trying "
                                            f"every {self.RETRY_S} s")
                    if self._told is True and time.time() - started > 8:
                        self._told = "shown"
                        self._alert("PLC NOT CONNECTED",
                                    "The PLC is off, its cable is out or the "
                                    f"IP address is wrong ({c['ip']}).")
                    self._nap(self.RETRY_S, g)
                    continue
                if not self._alive(g):
                    self.link.disconnect()
                    return
                self._told, self._seen, self._no_seen = False, {}, False
                self.connected = True
                self.app.after(0, lambda: self.app.clear_alert("plc"))
                self.log.add("EVT", f"connected to the PLC {c['ip']}:"
                                    f"{c['port']}")
                with self._cv:
                    self._cv.notify_all()
            try:
                self._reload()
                self._read()
                self._heartbeat()
            except Exception as e:                   # noqa: BLE001
                self._lost(e, g)
                continue
            self._nap(max(5, int(c["poll_ms"])) / 1000.0, g)

    def _alert(self, title, text):
        self.app.after(0, lambda: self.app.alert("plc", title, text))

    def _lost(self, err, g):
        if not self._alive(g) or not self.connected:
            return
        self.connected = False
        self.link.disconnect()
        self.log.add("ERR", f"PLC connection lost ({err}) - connecting again")

        def tell():
            if self.app.process_running():
                self.app.alert("plc", "PLC DISCONNECTED",
                               "The PLC is off or its cable is out.")
        self.app.after(0, tell)

    def _read(self):
        want = {a.key: a for a in self._pairs.values()}
        no = None
        if str(self.g["model_word"]).strip():
            no = address(self.g["db"], "W", self.g["model_word"])
            want[no.key] = no
        for a in list(self.watch):
            want[a.key] = a
        if not want:
            return
        vals = self.link.read_many(want.values())
        self.values = vals
        if no is not None:
            v = vals.get(no.key)
            if v != self._no or not self._no_seen:
                self._no, self._no_seen = v, True
                self.app.after(0, lambda v=v: self._on_model(v))
        for (key, val), a in self._pairs.items():
            now = vals.get(key) == val
            was = self._seen.get((key, val))
            self._seen[(key, val)] = now
            if now and was is None:
                self.log.add("EVT", f"{a.text} is already {val} - waiting "
                                    "for the next 0 -> 1")
            elif now and not was:
                self.log.add("IN", f"{a.text} = {val}")
                self.app.after(0, lambda k=key, v=val, a=a:
                               self._on_trigger(k, v, a))
        for x in list(self._ack_off):            # ACK back to 0
            if vals.get(x[0]) != x[1]:
                self._ack_off.remove(x)
                self._put(x[2], 0, "ACK off")

    def _heartbeat(self):
        h = self.g["heartbeat"]
        if not h["on"] or time.time() - self._hb_t < float(h["period_s"]):
            return
        self._hb_t = time.time()
        if h["only_camera_ok"] and not self.app._health.get("camera", True):
            return
        self._hb = self._hb % int(h["max"]) + 1
        self.link.write(address(self.g["db"], "W", h["word"]), self._hb)

    # ------------------------------------------------------------ write thread
    def _put(self, addr, value, why):
        with self._cv:
            self._out.append((addr, value, why, time.time()))
            self._cv.notify_all()

    def _write_loop(self, g):
        while self._alive(g):
            with self._cv:
                if not self._out or not self.connected:
                    self._cv.wait(0.2)
                if not self._alive(g) or not self._out:
                    continue
                item = self._out[0]
                if not self.connected:
                    if time.time() - item[3] > KEEP_S:
                        self._out.popleft()
                        self.log.add("ERR", f"NOT written: {item[0].text} = "
                                            f"{item[1]} ({item[2]}) - no PLC")
                    continue
            a, v, why, _t = item
            try:
                self.link.write(a, v)
            except Exception as e:                   # noqa: BLE001
                self._lost(e, g)                 # stays first in the queue
                self._nap(0.05, g)
                continue
            with self._cv:
                if self._out and self._out[0] is item:
                    self._out.popleft()
            self.log.add("OUT", f"{a.text} = {v!r}   {why}")

    def test_write(self, addr, value):
        if self.online():
            self._put(addr, value, "TEST")

    # ------------------------------------------------------------ screen thread
    def _on_model(self, no):
        if not self.enabled:
            return
        h = self.head_of(no)
        self.log.add("IN", f"model word = {no}  -> "
                           + (f"model '{h}'" if h else "no model has this "
                                                       "number"))
        self.want = h
        self._work()

    def _on_trigger(self, key, val, addr, sim=False):
        if not sim and not self.enabled:
            return
        self.jobs.append({"key": key, "val": val, "addr": addr, "sim": sim,
                          "told": ""})
        self._work()

    def simulate(self, trigger):
        """As if the PLC had set this trigger (also without a PLC)."""
        a = address(self.g["db"], trigger["type"], trigger["word"])
        v = number(a, trigger["value"])
        self.log.add("IN", f"[SIMULATED] {a.text} = {v}")
        self._on_trigger(a.key, v, a, sim=True)

    def _again(self):
        if not self._waiting:
            self._waiting = True

            def go():
                self._waiting = False
                self._work()
            self.app.after(30, go)

    def _busy(self, scr):
        return bool(scr.busy or scr._ngr is not None)

    def _work(self):
        """_step(), never inside itself (a popup may keep it waiting)."""
        if self._inside:
            return self._again()
        self._inside = True
        try:
            return self._step()
        finally:
            self._inside = False

    def _step(self):
        """One step: finish a list of scenes, change the model, start the
        next trigger.  Called again until nothing waits."""
        kind, scr = self.app.plc_screen()
        cur = scr.head if kind == "model" else None
        if self.seq:
            head, rest = self.seq
            if head != cur:
                self.log.add("ERR", f"scenes {', '.join(rest)} not tested - "
                                    f"model '{head}' was closed")
                self.seq = None
            elif self._busy(scr):
                return self._again()
            else:
                s = rest.pop(0)
                if not rest:
                    self.seq = None
                scr.execute(("parent", s), "PLC")
                if not scr.busy:
                    self.log.add("ERR", f"scene '{s}' was not started")
                return self._again() if self.seq or self.jobs else None
        if self.jobs and self.want is None and not self.jobs[0]["sim"]:
            # opened by hand: the PLC decides which model is tested
            h = self.head_of(self._no) if self._no_seen else None
            self.want = h if h and h != cur else None
        if self.want is not None and self.want == cur:
            self.want = None
        if self.want is not None:
            if kind == "other":
                if self.jobs:
                    self.log.add("ERR", "trigger ignored - a setup page is "
                                        "open")
                    self.jobs = []
                return None            # opened at the next trigger / change
            if scr is not None and self._busy(scr):
                return self._again()
            h, self.want = self.want, None
            self.log.add("EVT", f"PLC selects model '{h}'")
            self.app.show_head(h, announce=False)
            kind, scr = self.app.plc_screen()
            cur = scr.head if kind == "model" else None
        if not self.jobs:
            return None
        job = self.jobs[0]
        why = self._start(job, cur, scr)
        if why:                        # keep it, look again in a moment
            if job["told"] != why:
                job["told"] = why
                self.log.add("EVT", f"{job['addr'].text} = {job['val']} "
                                    f"waits: {why}")
            return self._again()
        self.jobs.pop(0)
        return self._again() if self.jobs or self.seq else None

    def _start(self, job, cur, scr):
        """'' = done with this trigger, text = it has to wait."""
        name = f"{job['addr'].text} = {job['val']}"
        if not job["sim"] and self.online() and \
                self.values.get(job["key"]) != job["val"]:
            self.log.add("ERR", f"{name} was taken back before the test "
                                "could start - nothing tested")
            return ""
        if scr is None or cur is None:
            self.log.add("ERR", f"{name} ignored - no model is open")
            return ""
        cfg = self.model(cur)
        for t in cfg["triggers"]:
            try:
                a = address(self.g["db"], t["type"], t["word"])
                if a.key == job["key"] and number(a, t["value"]) == \
                        job["val"]:
                    break
            except ValueError:
                continue
        else:
            self.log.add("EVT", f"{name} is not used by model '{cur}'")
            return ""
        if t["do"] == "qr":
            if not getattr(scr, "qr_scan_active", False) or not scr.qr_master:
                self.log.add("ERR", f"{name}: model '{cur}' reads no QR with "
                                    "the camera (Scanner settings)")
                return ""
            self._accept(cur, cfg, t, job, [], qr=True)
            scr.qr_client_trigger("PLC")
            return ""
        if scr._ngr is not None:
            return "the NG popup is open"
        if scr.busy:
            return "a test is running"
        ok, why = scr.scanner_gate()
        if not ok:
            if not job["told"] and not scr.mes_busy and \
                    scr.mes_prev_state != "checking":
                scr._blocked_popup(why)
            return why
        every = self.app.heads.list_parents(cur)
        scenes = list(every) if t["do"] == "all" else \
            [s for s in t["scenes"] if s in every]
        if not scenes:
            self.log.add("ERR", f"{name}: its scenes do not exist any more")
            return ""
        if t["do"] == "all" or len(scenes) == 1:
            scope = ("head",) if t["do"] == "all" else ("parent", scenes[0])
        else:
            scope = ("parent", scenes[0])
        scr.execute(scope, "PLC")
        if not scr.busy:
            self.log.add("ERR", f"{name}: the test was not started (see the "
                                "message on the screen) - no ACK")
            return ""
        if scope[0] == "parent" and len(scenes) > 1:
            self.seq = (cur, scenes[1:])
        self._accept(cur, cfg, t, job, scenes)
        return ""

    def _accept(self, head, cfg, t, job, scenes, qr=False):
        """The test runs: old results of these scenes to 0, then the ACK.
        (The new results are written later, so the order is always right.)"""
        known = self._known.setdefault(head, {})
        for s in scenes:
            known.pop(s, None)
        if cfg["clear"]:
            for r in cfg["receivers"]:
                k = r["kind"]
                if (k == "qr" and qr) or (scenes_of(r) & set(scenes)) or \
                        (k in ("model", "mes_fail") and scenes and not known):
                    self._value(r, "" if is_text(r) else 0, "old result off")
        if str(t["ack_word"]).strip():
            a = address(self.g["db"], t["ack_type"], t["ack_word"])
            v = number(a, t["ack_value"])
            if self.enabled and v is not None:
                self._put(a, v, "ACK")
                if t["ack_off"] and not job["sim"]:
                    self._ack_off.append((job["key"], job["val"], a))

    def _value(self, r, v, why):
        try:
            a = address(self.g["db"], r_type(r), r["word"])
        except ValueError as e:
            self.log.add("ERR", f"{label(r)}: {e}")
            return
        if self.enabled:
            self._put(a, v, f"{label(r)}  {why}")

    def _result(self, cfg, r, ok, why=None):
        """OK / NG value; an empty box = 0 when the PC clears, else
        nothing."""
        try:
            a = address(self.g["db"], r["type"], r["word"])
            v = number(a, r["ok"] if ok else r["ng"]) if ok is not None \
                else None
        except ValueError as e:
            self.log.add("ERR", f"{label(r)}: {e}")
            return
        if v is None and cfg["clear"]:
            v = 0
        if v is not None:
            self._value(r, v, why or ("OK" if ok else "NG"))

    # ------------------------------------------------- called by the program
    def results(self, head, results, mes_failed=False):
        """The results of a test: {scene: {area: {"ok": ..}}}."""
        if not self.enabled:
            return
        cfg = self.model(head)
        rows = cfg["receivers"]
        known = self._known.setdefault(head, {})
        for s, ar in results.items():
            known[s] = {a: bool(r.get("ok")) for a, r in ar.items()}
        all_known = all(s in known
                        for s in self.app.heads.list_parents(head))
        fail = [r for r in rows if r["kind"] == "mes_fail"]
        if mes_failed and fail:           # instead of the results
            for r in fail:
                self._result(cfg, r, True, "MES upload failed")
            if all_known:
                known.clear()
            return

        def state(path):
            s, a = path.split("/", 1)
            return known.get(s, {}).get(a)
        now = set(results)
        for r in [x for x in rows if x["kind"] in ("text", "barcode")]:
            if r["kind"] == "barcode":    # read by a scene of this test
                got = [ar["QR:barcode"] for ar in results.values()
                       if "QR:barcode" in ar]
            else:
                got = [results[s].get(a) for s, a in
                       (x.split("/", 1) for x in r["areas"]) if s in now]
            for x in got[:1]:
                self._value(r, area_text(x), "text")
        order = {"areas": 0, "scene": 1, "model": 2}
        for r in sorted((x for x in rows if x["kind"] in order),
                        key=lambda x: (order[x["kind"]],
                                       len(x["areas"]) > 1)):
            k = r["kind"]
            if k == "scene":
                if r["scene"] not in now:
                    continue
                v = known[r["scene"]]
                ok = bool(v) and all(v.values())
            elif k == "model":
                if not all_known:
                    continue
                ok = all(v and all(v.values()) for v in known.values())
            else:
                if not scenes_of(r) & now:
                    continue
                st = [state(a) for a in r["areas"]]
                if None in st:
                    a = r["areas"][st.index(None)]
                    if a.split("/", 1)[0] in known:
                        self.log.add("ERR", f"{label(r)}: area '{a}' gave no "
                                            "result - NG is sent")
                        self._result(cfg, r, False)
                    continue              # its scene comes later
                ok = all(st)
            if r["only_if"] and state(r["only_if"]) is False:
                self._result(cfg, r, None,
                             f"not sent, '{r['only_if']}' is NG")
                continue
            self._result(cfg, r, ok)
        if all_known:
            known.clear()                 # the next test is a new part

    def _simple(self, head, kind, ok=None, text=None, why=None):
        if not self.enabled or not head:
            return
        cfg = self.model(head)
        for r in cfg["receivers"]:
            if r["kind"] == kind:
                if text is not None:
                    self._value(r, text, why or "text")
                else:
                    self._result(cfg, r, ok, why)

    def barcode(self, head, text):
        self._simple(head, "barcode", text=str(text))

    def qr_result(self, head, ok):
        self._simple(head, "qr", ok=ok)

    def model_opened(self, head):
        if not self.enabled:
            return
        for r in self.model(head)["receivers"]:
            if r["kind"] == "model_no":
                try:
                    a = address(self.g["db"], r["type"], r["word"])
                    v = number(a, self.model(head)["number"])
                    if v is not None:
                        self._value(r, v, f"'{head}' is open")
                except ValueError as e:
                    self.log.add("ERR", f"{label(r)}: {e}")


def area_text(r):
    """The text an area has read (OCR, barcode, QR)."""
    if not isinstance(r, dict):
        return ""
    o = r.get("ocr")
    if isinstance(o, dict) and o.get("text"):
        return str(o["text"])
    for k in ("text", "barcode", "value", "qr"):
        if isinstance(r.get(k), str) and r[k]:
            return r[k]
    return ""


# ================================================================ take over
def take_over(app, comm_config):
    """Old 'Siemens S7' mode of the socket page -> this file's settings.
    comm_config = the program's CommConfig class.  -> text lines"""
    old = app.comm_settings.data.get("s7", {})
    g = load_global(app.plc.dir)
    g.update(ip=old.get("ip", g["ip"]), port=int(old.get("port", 102)),
             rack=int(old.get("rack", 0)), slot=int(old.get("slot", 1)),
             poll_ms=int(old.get("poll_ms", 10)))
    hb = str((old.get("heartbeat") or {}).get("address", "") or "")
    lines, db, sel = [], None, None
    todo = []
    for h in app.heads.list_heads():
        cc = comm_config(app.heads, h)
        cfg, d, s, lost = from_old(cc.data)
        if d is None:
            continue
        db, sel = db if db is not None else d, sel or s
        if d != db:
            lost.append(f"it used DB{d}, the others DB{db}")
        todo.append((h, cc, cfg, lost))
    for h, cc, cfg, lost in todo:
        hd = app.heads._head_dir(h)
        if os.path.isfile(model_file(hd)):
            lines.append(f"{h}: has PLC settings already - kept")
            continue
        save_model(hd, cfg)
        lines.append(f"{h}: {len(cfg['triggers'])} trigger(s), "
                     f"{len(cfg['receivers'])} receiver(s)"
                     + (f"  -  NOT taken over: {'; '.join(lost)}" if lost
                        else ""))
        shutil.copy2(cc.path, cc.path + ".before_plc")
        for part in [cc.data["head"], cc.data.get("events", {})] + [
                x for pc in cc.data["parents"].values()
                for x in [pc] + list(pc["children"].values())]:
            for k, v in part.items():        # no PLC text on the socket page
                if isinstance(v, str) and re.match(r"(?i)\s*DB\d+\.", v):
                    part[k] = ""
        cc.save()
    if db is not None:
        g["db"] = db
    g["model_word"] = sel or g["model_word"]
    try:
        g["heartbeat"]["word"] = str(plc_s7.parse_addr(hb).start)
        g["heartbeat"]["on"] = True
    except ValueError:
        g["heartbeat"]["on"] = False
    was_on = app.engine.enabled
    app.engine.stop()
    app.engine.set_protocol("tcp_server")
    save_global(app.plc.dir, g)
    app.plc.g = g
    if was_on:
        app.plc.set_enabled(True)
    return lines or ["No old PLC signals were found."]
