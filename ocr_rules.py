"""
ocr_rules.py  -  OK / NG checks and client message of an OCR area. (no Qt)

An OCR area is OK when
    * text was read (unless "nothing read = OK" is set),
    * every character is at least `min_conf` sure,
    * EVERY check of the list passes.

A check:  {"kind": ..., "value": ..., "line": 0, "pos": 1, "days": 0,
           "when": "..."}
    line 0 = the whole text (lines joined with a space), 1 = first line ...

    exact         is exactly                    value
    starts        starts with                   value
    ends          ends with                     value
    contains      contains                      value
    not_contains  does not contain              value
    position      characters at position `pos`  value   (1 = first)
    regex         pattern (advanced)            value
    mask          format  A=letter 9=digit X=letter/digit ?=any
    length        number of characters          value "8" or "8-12"
    lines         number of lines               value "2" or "1-3"
    date          a date in format `value` (e.g. DD/MM/YY, YYYY-MM-DD,
                  YYDDD julian, WWYY week) and `when`:
                      today        the date is today
                      within       today +/- `days`
                      not_future   not after today (+`days` allowed)
                      not_older    not older than `days`
                      not_expired  today + `days` or later (expiry date)
                      valid        just a real date

Placeholders in a value (filled at every run):
    {barcode} {barcode[3:10]} {part} {serial}  {today:DDMMYY}
"""
import datetime
import re

from ocr_engine import mask_ok

KINDS = [("exact", "Is exactly"), ("starts", "Starts with"),
         ("ends", "Ends with"), ("contains", "Contains"),
         ("not_contains", "Does not contain"),
         ("position", "Characters at position"),
         ("mask", "Format (A 9 X ?)"), ("date", "Date check"),
         ("length", "Number of characters"), ("lines", "Number of lines"),
         ("regex", "Pattern (advanced)")]
KIND_LABEL = dict(KINDS)

WHEN = [("today", "Is today"), ("within", "Today +/- N days"),
        ("not_future", "Not in the future (+N days allowed)"),
        ("not_older", "Not older than N days"),
        ("not_expired", "Not expired: today + N days or later"),
        ("valid", "Any real date")]
WHEN_LABEL = dict(WHEN)

ORDER = [("before", "Before the OK / NG result"),
         ("after", "After the OK / NG result")]

OUT_DEFAULTS = {"send": False, "prefix": "", "send_on_ng": True,
                "noread": "NOREAD", "line_sep": ";", "order": "before",
                "add_result": False}

RULE_DEFAULTS = {"checks": [], "min_conf": 0.5, "must_read": True,
                 "ignore_case": True, "ignore_spaces": True}


def rules_defaults(d=None):
    d = dict(d or {})
    out = dict(RULE_DEFAULTS)
    for k in RULE_DEFAULTS:
        if k in d:
            out[k] = d[k]
    try:
        out["min_conf"] = min(1.0, max(0.0, float(out["min_conf"])))
    except (TypeError, ValueError):
        out["min_conf"] = 0.5
    for k in ("must_read", "ignore_case", "ignore_spaces"):
        out[k] = bool(out[k])
    out["checks"] = [check_defaults(c) for c in (d.get("checks") or [])
                     if isinstance(c, dict)]
    return out


def check_defaults(c):
    c = dict(c or {})
    kind = c.get("kind", "exact")
    if kind not in KIND_LABEL:
        kind = "exact"
    when = c.get("when", "today")
    if when not in WHEN_LABEL:
        when = "today"

    def num(k, dflt, lo=0):
        try:
            return max(lo, int(c.get(k, dflt) or dflt))
        except (TypeError, ValueError):
            return dflt
    return {"kind": kind, "value": str(c.get("value", "") or ""),
            "line": num("line", 0), "pos": num("pos", 1, 1),
            "days": num("days", 0), "when": when}


def output_defaults(d=None):
    out = dict(OUT_DEFAULTS)
    out.update({k: v for k, v in (d or {}).items() if k in OUT_DEFAULTS})
    for k in ("send", "send_on_ng", "add_result"):
        out[k] = bool(out[k])
    for k in ("prefix", "noread", "line_sep"):
        out[k] = str(out[k] if out[k] is not None else "")
    if out["order"] not in dict(ORDER):
        out["order"] = "before"
    return out


# ============================================================ placeholders
_PH = re.compile(r"\{(barcode|part|serial|today)(?:\[(-?\d*):(-?\d*)\])?"
                 r"(?::([^}]*))?\}")


def fill(value, ctx=None, now=None):
    """Put the cycle values into a check value.  A missing value -> None
    (the check then fails with a clear reason)."""
    ctx = ctx or {}
    now = now or datetime.datetime.now()
    missing = []

    def rep(m):
        name, a, b, fmt = m.groups()
        if name == "today":
            return format_date(now.date(), fmt or "DDMMYY")
        v = ctx.get(name)
        if v in (None, ""):
            missing.append(name)
            return ""
        v = str(v)
        if a is not None or b is not None:
            # 1-based "from:to" like the part list ("3:10" = 3rd to 10th)
            i = int(a) - 1 if a not in (None, "") else 0
            j = int(b) if b not in (None, "") else len(v)
            v = v[max(0, i):j]
        return v
    out = _PH.sub(rep, str(value))
    return (None, missing) if missing else (out, [])


# ============================================================ dates
_TOK = [("YYYY", r"(?P<Y4>\d{4})"), ("MMM", r"(?P<Mon>[A-Za-z]{3})"),
        ("DDD", r"(?P<J>\d{3})"), ("YY", r"(?P<Y2>\d{2})"),
        ("MM", r"(?P<M>\d{1,2})"), ("DD", r"(?P<D>\d{1,2})"),
        ("WW", r"(?P<W>\d{1,2})"), ("Y", r"(?P<Y1>\d)")]
_MON = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP",
        "OCT", "NOV", "DEC"]


def _date_regex(fmt):
    parts, i = [], 0
    while i < len(fmt):
        for tok, _rx in _TOK:
            if fmt.startswith(tok, i):
                parts.append(("T", tok))
                i += len(tok)
                break
        else:
            parts.append(("L", fmt[i]))
            i += 1
    rx, toks = [r"(?<!\d)"], dict(_TOK)
    for j, (k, v) in enumerate(parts):
        if k == "L":
            rx.append(r"[\/\.\-]?" if v in "/.-" else
                      r"\s?" if v == " " else re.escape(v))
            continue
        pat = toks[v]
        glued = (j > 0 and parts[j - 1][0] == "T") or \
                (j + 1 < len(parts) and parts[j + 1][0] == "T")
        if glued:                      # 241226: every number fixed width
            pat = pat.replace(r"\d{1,2}", r"\d{2}")
        rx.append(pat)
    rx.append(r"(?!\d)")
    return re.compile("".join(rx))


def parse_date(text, fmt, now=None):
    """First date in `text` written as `fmt` -> (date or None, raw)."""
    now = now or datetime.datetime.now()
    try:
        rx = _date_regex(fmt.upper())
    except re.error:
        return None, ""
    for m in rx.finditer(text):
        g = m.groupdict()
        try:
            if g.get("Y4"):
                y = int(g["Y4"])
            elif g.get("Y2"):
                y = 2000 + int(g["Y2"])
                if y > now.year + 50:
                    y -= 100
            elif g.get("Y1"):                # one digit year: this decade
                y = now.year - now.year % 10 + int(g["Y1"])
                if y > now.year + 1:
                    y -= 10
            else:
                y = now.year
            if g.get("J"):
                d = datetime.date(y, 1, 1) + datetime.timedelta(
                    int(g["J"]) - 1)
                if d.year != y:
                    continue
            elif g.get("W"):
                d = datetime.date.fromisocalendar(y, int(g["W"]), 1)
            else:
                mon = (_MON.index(g["Mon"].upper()) + 1 if g.get("Mon")
                       else int(g["M"]))
                d = datetime.date(y, mon, int(g.get("D") or 1))
            return d, m.group(0)
        except (ValueError, TypeError):
            continue
    return None, ""


def format_date(d, fmt):
    f = fmt.upper()
    out, i = [], 0
    while i < len(f):
        if f.startswith("YYYY", i):
            out.append(f"{d.year:04d}"); i += 4
        elif f.startswith("MMM", i):
            out.append(_MON[d.month - 1]); i += 3
        elif f.startswith("DDD", i):
            out.append(f"{d.timetuple().tm_yday:03d}"); i += 3
        elif f.startswith("YY", i):
            out.append(f"{d.year % 100:02d}"); i += 2
        elif f.startswith("MM", i):
            out.append(f"{d.month:02d}"); i += 2
        elif f.startswith("DD", i):
            out.append(f"{d.day:02d}"); i += 2
        elif f.startswith("WW", i):
            out.append(f"{d.isocalendar()[1]:02d}"); i += 2
        else:
            out.append(fmt[i]); i += 1
    return "".join(out)


def _date_ok(d, when, days, today):
    if when == "valid":
        return True
    diff = (d - today).days
    if when == "today":
        return diff == 0
    if when == "within":
        return abs(diff) <= days
    if when == "not_future":
        return diff <= days
    if when == "not_older":
        return -days <= diff <= 0
    if when == "not_expired":
        return diff >= days
    return False


# ============================================================ judging
def _norm(s, r):
    s = str(s)
    if r["ignore_spaces"]:
        s = "".join(s.split())
    if r["ignore_case"]:
        s = s.upper()
    return s


def _span(v):
    v = str(v).replace(" ", "")
    if "-" in v:
        a, b = v.split("-", 1)
        return int(a or 0), int(b or 10 ** 6)
    return int(v), int(v)


def when_text(c):
    n = c["days"]
    return {"today": "is today",
            "within": f"is within {n} day(s) of today",
            "not_future": "is not in the future"
                          + (f" (+{n} day(s))" if n else ""),
            "not_older": f"is not older than {n} day(s)",
            "not_expired": "is not expired"
                           + (f" ({n} day(s) left at least)" if n else ""),
            "valid": "is a real date"}[c["when"]]


def describe(c):
    """One check in words."""
    k = c["kind"]
    where = "" if not c["line"] else f"line {c['line']} "
    if k == "date":
        return f"{where}date {c['value']} {when_text(c)}"
    if k == "position":
        return f"{where}from char {c['pos']} = '{c['value']}'"
    return f"{where}{KIND_LABEL[k].lower()} '{c['value']}'"


def run_check(c, lines, r, ctx=None, now=None):
    """(ok, why) for one check."""
    now = now or datetime.datetime.now()
    k = c["kind"]
    if k == "lines":
        try:
            lo, hi = _span(c["value"])
        except ValueError:
            return False, f"line count '{c['value']}' is not a number"
        return (lo <= len(lines) <= hi,
                f"{len(lines)} line(s), wanted {c['value']}")
    if c["line"]:
        if c["line"] > len(lines):
            return False, f"line {c['line']} is missing"
        text = lines[c["line"] - 1]
    else:
        text = " ".join(lines)
    value, miss = fill(c["value"], ctx, now)
    if value is None:
        return False, (f"{describe(c)}: no {', '.join(miss)} in this cycle")
    t, v = _norm(text, r), _norm(value, r)
    show = f"'{text}'"
    if k == "exact":
        return t == v, f"{show} is not '{value}'"
    if k == "starts":
        return t.startswith(v), f"{show} does not start with '{value}'"
    if k == "ends":
        return t.endswith(v), f"{show} does not end with '{value}'"
    if k == "contains":
        return v in t, f"{show} does not contain '{value}'"
    if k == "not_contains":
        return v not in t, f"{show} contains '{value}'"
    if k == "position":
        i = c["pos"] - 1
        return t[i:i + len(v)] == v, (f"{show}: from char {c['pos']} "
                                      f"is not '{value}'")
    if k == "mask":
        m, tt = value, text
        if r["ignore_spaces"]:
            m, tt = m.replace(" ", ""), "".join(tt.split())
        return mask_ok(tt, m), f"{show} does not fit the format '{value}'"
    if k == "length":
        try:
            lo, hi = _span(value)
        except ValueError:
            return False, f"length '{value}' is not a number"
        return lo <= len(t) <= hi, f"{show} has {len(t)} characters, " \
                                   f"wanted {value}"
    if k == "regex":
        try:
            ok = re.search(value, text if not r["ignore_spaces"] else
                           "".join(text.split()),
                           re.IGNORECASE if r["ignore_case"] else 0)
        except re.error as e:
            return False, f"pattern '{value}' is not valid ({e})"
        return ok is not None, f"{show} does not match '{value}'"
    if k == "date":
        src = "".join(text.split()) if r["ignore_spaces"] else text
        d, raw = parse_date(src, value, now)
        if d is None:
            return False, f"no date written as {value} in {show}"
        ok = _date_ok(d, c["when"], c["days"], now.date())
        return ok, f"date {raw} ({d:%d.%m.%Y}) {when_text(c)} - NO"
    return False, f"unknown check '{k}'"


def judge(res, rules, ctx=None, now=None):
    """res: OcrResult or its to_dict().  -> {ok, why, text, lines, conf,
    date}.  `why` lists every reason for NG (empty when OK)."""
    r = rules_defaults(rules)
    d = res.to_dict() if hasattr(res, "to_dict") else dict(res or {})
    lines = [l["text"] for l in d.get("lines") or []]
    conf = float(d.get("conf") or 0.0)
    why = []
    if d.get("error"):
        why.append(f"OCR error: {d['error']}")
    if not lines:
        if r["must_read"]:
            why.append("no text read")
        return {"ok": not why, "why": why, "text": "", "lines": [],
                "conf": 0.0, "date": None}
    if conf < r["min_conf"]:
        weak = [f"'{c}'" for l in d["lines"] for c, p in l.get("chars", [])
                if p < r["min_conf"] and c != " "]
        why.append(f"not sure enough: {100 * conf:.0f}% < "
                   f"{100 * r['min_conf']:.0f}%"
                   + (f" ({', '.join(weak[:6])})" if weak else ""))
    date = None
    for c in r["checks"]:
        ok, w = run_check(c, lines, r, ctx, now)
        if not ok:
            why.append(w)
        if c["kind"] == "date" and date is None and \
                c["line"] <= len(lines):
            src = lines[c["line"] - 1] if c["line"] else " ".join(lines)
            if r["ignore_spaces"]:
                src = "".join(src.split())
            dd, _ = parse_date(src, c["value"], now)
            date = dd.isoformat() if dd else None
    return {"ok": not why, "why": why, "text": "\n".join(lines),
            "lines": lines, "conf": conf, "date": date}


def client_message(entry, out):
    """Text for the client of one judged OCR area, or None (not sent).
    entry: {ok, lines, ...} from judge()."""
    o = output_defaults(out)
    if not o["send"]:
        return None
    if not entry.get("ok") and not o["send_on_ng"]:
        return None
    lines = entry.get("lines") or []
    body = o["line_sep"].join(lines) if lines else o["noread"]
    if not body:
        return None
    msg = o["prefix"] + body
    if o["add_result"]:
        msg += o["line_sep"] + ("OK" if entry.get("ok") else "NG")
    return msg


__all__ = ["KINDS", "WHEN", "ORDER", "rules_defaults", "check_defaults",
           "output_defaults", "fill", "parse_date", "format_date",
           "describe", "run_check", "judge", "client_message"]
