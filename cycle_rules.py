"""
cycle_rules.py  -  barcode -> part mapping, data shared between the scenes of
one cycle, and OK / NG rules for a scene.   (no Qt: testable without a screen)

Idea
----
Scene 1 reads a barcode (camera QR, handheld scanner, or the part serial that
was scanned at cycle start).  The barcode is turned into a PART NAME with the
model's part list (barcode_map.json):

    starts with "PA"   -> partA
    contains    "B7"   -> partB

Every scene that runs writes its results into the CYCLE DATA (cleared when the
next part starts).  A later scene can then judge its areas with RULES that use
the part name and the results of any area of any scene that already ran.

    * Every area always runs and is always judged.
    * An area with NO rule for this part is judged as before (its own OK).
    * An area WITH a rule for this part: its own OK and the rule must both
      pass ("Must be NG" turns it round: the feature must NOT be there).
    * The scene is OK only when ALL its areas are OK.

Files (both optional - without them everything works exactly as before)
-----
<model>/barcode_map.json
    {"rows": [{"match": "starts", "text": "PA", "part": "partA"},
              {"match": "position", "text": "A12", "from": 3, "part": "partX"}],
     "ignore_case": true,
     "default_part": ""}            # "" = barcode not in the list -> NG

<model>/parents/<scene>/scene_rules.json
    {"enabled": true,
     "barcode": {"source": "camera" | "scanner" | "serial" | "none",
                 "wait_limit": false, "wait_s": 10},
     "table": {"partA": {"pin_point": {"want": "normal",
                                       "cond": "pin_point.dist < 8"},
                         "screws":    {"want": "normal", "count": 3}},
               "partB": {"screws":    {"want": "normal", "count": 4},
                         "label":     {"want": "ng"}},
               "*":     {...}}}     # "*" = rule for every part

Per area (one cell of the table):
    want   "normal"  the area's own OK (default)
           "ng"      the area must NOT find its feature (part has none)
    count  how many must be found (empty = not checked)
    cond   own condition (empty = none)

No barcode read yet / barcode not in the part list: every area that has a
part rule in this scene is NG with that reason (so the scene is NG).

Own condition - names that can be used
    part, barcode                     from the barcode scene of this cycle
    <area>.ok .found .dist .score .skipped .parts.<name> .blobs
    <area>.text .conf .lines .chars .date   (OCR areas)       # OCR
    <area>.label .sim .ngsim   (classification: name, 0..1)   # CLS
                                      an area of THIS scene
    <scene>.<area>.ok ...             an area of an EARLIER scene
    <scene>.ok                        an earlier scene's final result
Allowed: numbers, 'text', names above, + -, == != < <= > >=, in, not in,
and or not, brackets.  Nothing else is ever executed.
"""
import ast
import json
import os
import re
import threading

MAP_FILE = "barcode_map.json"
RULES_FILE = "scene_rules.json"

MATCH_KINDS = [("exact", "Is exactly"), ("starts", "Starts with"),
               ("ends", "Ends with"), ("contains", "Contains"),
               ("position", "Characters at position"),
               ("regex", "Pattern (advanced)")]
MATCH_LABEL = dict(MATCH_KINDS)

SOURCES = [("none", "No barcode in this scene"),
           ("camera", "Camera reads the QR / barcode"),
           ("scanner", "Handheld scanner"),
           ("serial", "Use the part serial (scanned at cycle start)")]
SOURCE_LABEL = dict(SOURCES)

WANTS = [("normal", "Must be OK (as normal)"),
         ("ng", "Must be NG (feature not on this part)")]
WANT_LABEL = dict(WANTS)

ANY_PART = "*"


# =========================================================== small helpers
def ident(name):
    """A scene / area / part name as written in a condition
    ('pin point' -> pin_point, '2nd' -> p_2nd)."""
    s = re.sub(r"\W+", "_", str(name).strip()).strip("_") or "x"
    return ("p_" + s) if s[0].isdigit() else s


def _read_json(path):
    try:
        with open(path) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_json(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


# =========================================================== part list (map)
def map_defaults(d=None):
    d = dict(d or {})
    rows = []
    for r in d.get("rows") or []:
        if not isinstance(r, dict):
            continue
        kind = r.get("match", "exact")
        if kind not in MATCH_LABEL:
            kind = "exact"
        try:
            pos = int(r.get("from", 1) or 1)
        except (TypeError, ValueError):
            pos = 1
        rows.append({"match": kind, "text": str(r.get("text", "")),
                     "from": max(1, pos), "part": str(r.get("part", ""))})
    return {"rows": rows, "ignore_case": bool(d.get("ignore_case", True)),
            "default_part": str(d.get("default_part", "") or "")}


def load_map(head_dir):
    return map_defaults(_read_json(os.path.join(head_dir, MAP_FILE)))


def save_map(head_dir, table):
    _write_json(os.path.join(head_dir, MAP_FILE), map_defaults(table))


def check_row(row):
    """None when the row is fine, else the problem in plain words."""
    if not str(row.get("part", "")).strip():
        return "give the part a name"
    if not str(row.get("text", "")) and row.get("match") != "regex":
        return "type the text to look for"
    if row.get("match") == "regex":
        try:
            re.compile(str(row.get("text", "")))
        except re.error as e:
            return f"the pattern is not valid ({e})"
    return None


def match_row(code, row, ignore_case=True):
    code, text = str(code), str(row.get("text", ""))
    kind = row.get("match", "exact")
    if kind == "regex":
        try:
            return re.search(text, code,
                             re.IGNORECASE if ignore_case else 0) is not None
        except re.error:
            return False
    if ignore_case:
        code, text = code.lower(), text.lower()
    if kind == "exact":
        return code == text
    if kind == "starts":
        return code.startswith(text)
    if kind == "ends":
        return code.endswith(text)
    if kind == "contains":
        return text in code
    if kind == "position":            # 1-based: from=3 -> 3rd character on
        i = max(1, int(row.get("from", 1) or 1)) - 1
        return code[i:i + len(text)] == text
    return False


def map_barcode(code, table):
    """(part or None, plain-word text).  First matching row wins."""
    t = map_defaults(table)
    code = str(code or "").strip()
    if not code:
        return None, "no barcode"
    for r in t["rows"]:
        if check_row(r) is None and match_row(code, r, t["ignore_case"]):
            return r["part"], (f"'{code}' -> {r['part']} "
                               f"({MATCH_LABEL[r['match']].lower()} "
                               f"'{r['text']}')")
    if t["default_part"]:
        return t["default_part"], (f"'{code}' is not in the part list -> "
                                   f"default part {t['default_part']}")
    return None, f"barcode '{code}' is not in the part list"


def parts_of(table):
    """Every part name of the list (in order, no repeats)."""
    t = map_defaults(table)
    out = []
    for p in [r["part"] for r in t["rows"]] + [t["default_part"]]:
        if p and p not in out:
            out.append(p)
    return out


# =========================================================== scene rules file
def barcode_defaults(d=None):
    d = dict(d or {})
    src = d.get("source", "none")
    if src not in SOURCE_LABEL:
        src = "none"
    try:
        wait_s = float(d.get("wait_s", 10) or 10)
    except (TypeError, ValueError):
        wait_s = 10.0
    return {"source": src, "wait_limit": bool(d.get("wait_limit", False)),
            "wait_s": max(1.0, wait_s)}


def rules_defaults(d=None):
    d = dict(d or {})
    table = {}
    for part, cells in (d.get("table") or {}).items():
        if not isinstance(cells, dict):
            continue
        row = {}
        for area, c in cells.items():
            if isinstance(c, str):
                c = {"want": c}
            if not isinstance(c, dict):
                continue
            want = c.get("want", "normal")
            if want not in WANT_LABEL:
                want = "normal"
            cnt = c.get("count")
            try:
                cnt = None if cnt in (None, "") else max(0, int(cnt))
            except (TypeError, ValueError):
                cnt = None
            cond = str(c.get("cond", "") or "").strip()
            if want == "normal" and cnt is None and not cond:
                continue                       # nothing extra: no rule
            row[str(area)] = {"want": want, "count": cnt, "cond": cond}
        if row:
            table[str(part)] = row
    return {"enabled": bool(d.get("enabled", False)),
            "barcode": barcode_defaults(d.get("barcode")),
            "table": table}


def load_rules(scene_dir):
    return rules_defaults(_read_json(os.path.join(scene_dir, RULES_FILE)))


def save_rules(scene_dir, rules):
    _write_json(os.path.join(scene_dir, RULES_FILE), rules_defaults(rules))


def has_barcode(rules):
    return rules_defaults(rules)["barcode"]["source"] != "none"


def rules_active(rules):
    r = rules_defaults(rules)
    return r["enabled"] and bool(r["table"])


def needs_part(rules):
    """True when some rule depends on the part name."""
    r = rules_defaults(rules)
    return rules_active(r) and any(p != ANY_PART for p in r["table"])


def rule_for(rules, part, area):
    """The cells that apply to `area` for `part`: [cell, ...] ("*" row and
    the part's own row; both must pass)."""
    r = rules_defaults(rules)
    out = []
    for key in (ANY_PART, part):
        if key is None:
            continue
        c = r["table"].get(key, {}).get(area)
        if c:
            out.append(c)
    return out


# =========================================================== area values
def area_values(res):
    """The values a rule can use from ONE area result.  Works with a
    run_areas() result and with a run-log entry ({"ok", "detected", ...})."""
    res = res or {}
    matches = res.get("matches")
    if matches is None:
        found = int(res.get("detected", 0) or 0)
        matches = []
    else:
        found = len(matches)
    dists = [float(p["dist"]) for p in (res.get("pins") or [])
             if isinstance(p, dict) and p.get("dist") is not None]
    scores = [float(m.get("score", 0) or 0) for m in matches
              if isinstance(m, dict)]
    parts = {}
    for m in matches:
        if isinstance(m, dict) and m.get("label") is not None:
            k = ident(m["label"])
            parts[k] = parts.get(k, 0) + 1
    summ = res.get("summ") or {}
    pt = summ.get("pt_rule") if isinstance(summ, dict) else None
    if isinstance(pt, dict):
        for k, v in (pt.get("counts") or {}).items():
            parts[ident(k)] = int(v or 0)
    cb = summ.get("cb") if isinstance(summ, dict) else None
    blobs = len(cb.get("blobs") or []) if isinstance(cb, dict) else found
    oc = res.get("ocr") if isinstance(res.get("ocr"), dict) else {}  # OCR
    otext = " ".join(oc.get("lines") or [])
    cl = res.get("cls") if isinstance(res.get("cls"), dict) else {}  # CLS
    return {"label": str(cl.get("label") or ""),
            "sim": float(cl.get("sim") or 0.0),
            "ngsim": float(cl.get("ngsim") or 0.0),
            "text": otext, "conf": float(oc.get("conf") or 0.0),
            "lines": len(oc.get("lines") or []),
            "chars": len("".join(otext.split())),
            "date": str(oc.get("date") or ""),
            "ok": bool(res.get("ok")) and not res.get("skipped"),
            "found": found,
            "dist": max(dists) if dists else 0.0,
            "score": max(scores) if scores else 0.0,
            "skipped": bool(res.get("skipped")),
            "parts": _Parts(parts), "blobs": blobs,
            "qr": str(res.get("qr") or "")}


_area_values_before_dd = area_values


def area_values(res):                                              # DD
    """+ <area>.defect (score in % of the limit, 100 = at the limit) and
    <area>.defects (number of defect places)"""
    v = _area_values_before_dd(res)
    dd = (res or {}).get("dd")
    dd = dd if isinstance(dd, dict) else {}
    v["defect"] = float(dd.get("percent") or 0.0)
    v["defects"] = int(dd.get("defects") or 0)
    return v


class _Parts(dict):
    """parts.<name> -> count, 0 for a part that was not found."""
    def get_value(self, name):
        return self.get(name, 0)


# =========================================================== cycle data
class CycleData:
    """Everything known about the CURRENT part.  One per model screen;
    clear() when the next part starts.  Thread-safe (the run is on a worker
    thread, the screen reads it)."""

    def __init__(self):
        self._lock = threading.Lock()
        self.clear()

    def clear(self):
        with self._lock:
            self.barcode = None        # text read by the barcode scene
            self.part = None           # mapped part name (None = unknown)
            self.barcode_scene = None
            self.map_text = ""
            self.scenes = {}           # scene -> {"ok": bool, "areas": {..}}

    # -- writers (worker thread) --------------------------------------------
    def set_barcode(self, scene, code, part, text=""):
        with self._lock:
            self.barcode = None if code is None else str(code)
            self.part = part
            self.barcode_scene = scene
            self.map_text = text

    def set_scene(self, scene, area_results, ok=None):
        """area_results: {area: run_areas result or run-log entry}."""
        vals = {a: area_values(r) for a, r in (area_results or {}).items()}
        if ok is None:
            ok = bool(vals) and all(v["ok"] for v in vals.values())
        with self._lock:
            self.scenes[scene] = {"ok": bool(ok), "areas": vals}

    # -- readers ------------------------------------------------------------
    def has_barcode(self):
        with self._lock:
            return self.barcode is not None

    def snapshot(self):
        with self._lock:
            return {"barcode": self.barcode, "part": self.part,
                    "barcode_scene": self.barcode_scene,
                    "map_text": self.map_text,
                    "scenes": {s: {"ok": d["ok"], "areas": dict(d["areas"])}
                               for s, d in self.scenes.items()}}

    def describe(self):
        s = self.snapshot()
        if s["barcode"] is None:
            return "no barcode read yet"
        return (f"barcode '{s['barcode']}' -> "
                f"{s['part'] if s['part'] else 'NOT in the part list'}")


# =========================================================== safe condition
_OK_NODES = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp,
             ast.Not, ast.USub, ast.UAdd, ast.BinOp, ast.Add, ast.Sub,
             ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt,
             ast.GtE, ast.In, ast.NotIn, ast.Name, ast.Attribute, ast.Load,
             ast.Constant)

AREA_FIELDS = ("ok", "found", "dist", "score", "skipped", "parts", "blobs",
               "qr", "text", "conf", "lines", "chars", "date",  # OCR
               "label", "sim", "ngsim")  # CLS


AREA_FIELDS += ("defect", "defects")                         # DD


class RuleError(Exception):
    """A condition that cannot be checked (plain words)."""


def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        raise RuleError("only names like pin_point.ok can be written")
    parts.append(node.id)
    return list(reversed(parts))


def check_condition(expr, scene_areas=(), earlier=None):
    """None when the condition is fine, else the problem in plain words.
    scene_areas: area names of this scene.
    earlier: {scene: [area names]} of scenes that may run before."""
    expr = str(expr or "").strip()
    if not expr:
        return "the condition is empty"
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        return f"not understood near '{(e.text or '').strip()}'"
    for node in ast.walk(tree):
        if not isinstance(node, _OK_NODES):
            return (f"'{type(node).__name__}' is not allowed - use names, "
                    "numbers, 'text', == != < <= > >=, in, + -, and or not")
        if isinstance(node, ast.Constant) and not isinstance(
                node.value, (int, float, str, bool)):
            return "only numbers and 'text' can be written"
    areas = {ident(a) for a in scene_areas}
    scenes = {ident(s): {ident(a) for a in al}
              for s, al in (earlier or {}).items()}
    for node in ast.walk(tree):          # inner parts of a.b.c are visited
        if not isinstance(node, (ast.Name, ast.Attribute)):   # too: fine
            continue
        try:
            path = _dotted(node)
        except RuleError as e:
            return str(e)
        bad = _check_path(path, areas, scenes)
        if bad:
            return bad
    return None


def _check_path(path, areas, scenes):
    # only judge the LONGEST name (ast.walk also visits the inner parts)
    head = path[0]
    if head in ("part", "barcode", "True", "False"):
        return None if len(path) == 1 else f"'{'.'.join(path)}' is not known"
    if head in areas:
        return _check_area_path(path[1:], head)
    if head in scenes:
        if len(path) == 1:
            return None
        if path[1] == "ok" and len(path) == 2:
            return None
        if path[1] in scenes[head]:
            return _check_area_path(path[2:], f"{head}.{path[1]}")
        if path[1] in AREA_FIELDS or path[1] == "parts":
            return None            # inner node of a longer name
        return f"scene '{head}' has no area '{path[1]}'"
    known = sorted(areas) + sorted(scenes)
    return (f"'{head}' is not known (use part, barcode"
            + (", " + ", ".join(known) if known else "") + ")")


def _check_area_path(rest, who):
    if not rest:
        return None                # inner node; the full name is checked too
    if rest[0] not in AREA_FIELDS:
        return (f"'{who}.{rest[0]}' is not known (use "
                + ", ".join(AREA_FIELDS) + ")")
    if rest[0] == "parts" or len(rest) == 1:
        return None
    return f"'{who}.{'.'.join(rest)}' is not known"


def eval_condition(expr, values):
    """True / False.  values: from condition_values().  Raises RuleError."""
    tree = ast.parse(str(expr), mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _OK_NODES):
            raise RuleError(f"'{type(node).__name__}' is not allowed")
    return bool(_ev(tree.body, values))


def _lookup(path, values):
    cur = values
    for i, p in enumerate(path):
        if isinstance(cur, _Parts):
            cur = cur.get_value(p)
            continue
        if not isinstance(cur, dict) or p not in cur:
            name = ".".join(path[:i + 1])
            if i == 0:
                raise RuleError(f"'{name}' has no result yet - has that "
                                "scene run in this cycle?")
            raise RuleError(f"'{name}' has no value (did it run?)")
        cur = cur[p]
    return cur


def _ev(n, v):
    if isinstance(n, ast.Constant):
        return n.value
    if isinstance(n, (ast.Name, ast.Attribute)):
        val = _lookup(_dotted(n), v)
        if isinstance(val, dict) and not isinstance(val, _Parts):
            if "ok" in val:          # 'pin_point' alone = pin_point.ok
                return val["ok"]
        return val
    if isinstance(n, ast.BoolOp):
        if isinstance(n.op, ast.And):
            return all(_ev(x, v) for x in n.values)
        return any(_ev(x, v) for x in n.values)
    if isinstance(n, ast.UnaryOp):
        x = _ev(n.operand, v)
        if isinstance(n.op, ast.Not):
            return not x
        return -_num(x) if isinstance(n.op, ast.USub) else +_num(x)
    if isinstance(n, ast.BinOp):
        a, b = _ev(n.left, v), _ev(n.right, v)
        if isinstance(a, str) or isinstance(b, str):
            if isinstance(n.op, ast.Add):
                return str(a) + str(b)
            raise RuleError("text can not be subtracted")
        return _num(a) + _num(b) if isinstance(n.op, ast.Add) \
            else _num(a) - _num(b)
    if isinstance(n, ast.Compare):
        left = _ev(n.left, v)
        for op, rn in zip(n.ops, n.comparators):
            right = _ev(rn, v)
            if not _cmp(op, left, right):
                return False
            left = right
        return True
    raise RuleError(f"'{type(n).__name__}' is not allowed")


def _num(x):
    if isinstance(x, bool):
        return int(x)
    if isinstance(x, (int, float)):
        return x
    if x is None:
        raise RuleError("a value is missing (no barcode / did not run)")
    raise RuleError(f"'{x}' is text, a number is needed")


def _cmp(op, a, b):
    if isinstance(op, (ast.In, ast.NotIn)):
        if a is None or b is None:
            raise RuleError("a value is missing (no barcode read yet)")
        r = str(a) in str(b)
        return r if isinstance(op, ast.In) else not r
    if isinstance(op, ast.Eq):
        return _same(a, b)
    if isinstance(op, ast.NotEq):
        return not _same(a, b)
    a, b = _num(a), _num(b)
    return {ast.Lt: a < b, ast.LtE: a <= b, ast.Gt: a > b,
            ast.GtE: a >= b}[type(op)]


def _same(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return a is not None and b is not None and \
            str(a).lower() == str(b).lower()
    return a == b


def condition_values(cycle, scene, area_results):
    """Names for a condition: part, barcode, this scene's areas (by ident),
    earlier scenes (scene.area / scene.ok)."""
    snap = cycle.snapshot() if cycle is not None else {
        "barcode": None, "part": None, "scenes": {}}
    vals = {"part": snap["part"], "barcode": snap["barcode"],
            "True": True, "False": False}
    for s, d in snap["scenes"].items():
        if s == scene:
            continue
        sv = {"ok": d["ok"]}
        sv.update({ident(a): av for a, av in d["areas"].items()})
        vals[ident(s)] = sv
    for a, r in (area_results or {}).items():
        vals[ident(a)] = area_values(r)
    return vals


# =========================================================== judging
def judge_areas(rules, scene, area_results, cycle=None):
    """Judge EVERY area of one scene (all areas ran).
    rules        : scene_rules.json content (or None)
    area_results : {area: run_areas result} of THIS scene
    cycle        : CycleData of the current part (may be None)
    Returns {area: {"ok": final OK, "own_ok": the area's own OK,
                    "rule": True when a part rule was used,
                    "why": [plain-word NG reasons]}}
    """
    r = rules_defaults(rules)
    active = rules_active(r)
    part = cycle.part if cycle is not None else None
    have_code = cycle is not None and cycle.has_barcode()
    vals = None
    out = {}
    for area, res in (area_results or {}).items():
        v = area_values(res)
        own = v["ok"]
        item = {"ok": own, "own_ok": own, "rule": False,
                "why": ([] if own else
                        [str(res.get("skipped") or res.get("reason")
                             or f"{area} NG")])}
        out[area] = item
        if not active:
            continue
        part_rule = any(area in row for p, row in r["table"].items()
                        if p != ANY_PART)
        if part_rule and part is None:        # rule depends on the part
            item.update(ok=False, rule=True, why=[
                "barcode not read yet - run the barcode scene first"
                if not have_code else
                f"barcode '{cycle.barcode}' is not in the part list"])
            continue
        cells = rule_for(r, part, area)
        if not cells:
            continue                          # no rule: judged as before
        item["rule"] = True
        why = []
        for c in cells:
            if c["want"] == "ng":
                if v["skipped"]:
                    why.append(f"{area} could not be checked")
                elif own or v["found"] > 0:
                    why.append(f"{area} must NOT be on part {part} "
                               f"({v['found']} found)")
                continue
            if not own:
                why.extend(item["why"])
            if c["count"] is not None and v["found"] != c["count"]:
                why.append(f"{area}: {v['found']} found, "
                           f"part {part or 'any'} needs {c['count']}")
            if c["cond"]:
                if vals is None:
                    vals = condition_values(cycle, scene, area_results)
                try:
                    if not eval_condition(c["cond"], vals):
                        why.append(f"{area}: rule not met ({c['cond']})")
                except (RuleError, SyntaxError) as e:
                    why.append(f"{area}: rule could not be checked ({e})")
        seen = []
        for w in why:                          # no repeats
            if w not in seen:
                seen.append(w)
        item.update(ok=not seen, why=seen)
    return out


def judge_scene(rules, scene, area_results, cycle=None):
    """(scene ok, reasons, per-area judgement).  The scene is OK only when
    ALL its areas are OK."""
    areas = judge_areas(rules, scene, area_results, cycle)
    why = [w for a in areas.values() for w in a["why"]]
    ok = bool(areas) and all(a["ok"] for a in areas.values())
    return ok, (why if areas else ["no areas"]), areas


def judge_barcode(code, table, wanted=True):
    """Result of a barcode scene: (ok, part, text).
    wanted=False: no part list in use -> OK when anything was read."""
    if code is None or not str(code).strip():
        return False, None, "no barcode read"
    t = map_defaults(table)
    if not wanted or not t["rows"] and not t["default_part"]:
        return True, None, f"barcode '{code}' read (no part list)"
    part, text = map_barcode(code, t)
    return part is not None, part, text


__all__ = ["MATCH_KINDS", "SOURCES", "WANTS", "ANY_PART", "ident",
           "load_map", "save_map", "map_barcode", "match_row", "check_row",
           "parts_of", "load_rules", "save_rules", "rules_active",
           "needs_part", "has_barcode", "rule_for", "judge_areas", "area_values", "CycleData",
           "check_condition", "eval_condition", "condition_values",
           "judge_scene", "judge_barcode", "RuleError"]
