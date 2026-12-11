"""
rules.py  -  OK / NG of a Part Train area from WHICH parts were found.

Example: the model knows a, b, c, d.  The area is OK only when 'a' is there
and none of b, c, d - or only when a and c are there, and so on.

Area config.json key "pt_rule" (set in step 3 of the scene, button
"OK / NG rule"):
    {"parts": {"a": ["need", 1], "b": ["never", 0], "c": ["any", 0],
               "d": ["exact", 2]},
     "expr": "",              # own condition; when set it is used INSTEAD
     "only_rule": false}      # true: the places (pins) are not checked

Per part:
    any    don't care
    need   at least N (N >= 1)
    never  must not be there
    exact  exactly N
    max    at most N

Own condition: part names stand for HOW MANY of that part were found.
    a == 1 and c == 1 and b + d == 0
    (a or c) and not d
    a >= 2 and total <= 3          (total = all parts found)
Allowed: numbers, part names, total, + - , == != < <= > >=, and or not,
brackets.  Nothing else is ever executed.
"""
import ast
import re

KINDS = [("any", "Don't care"), ("need", "Must be there (at least)"),
         ("never", "Must NOT be there"), ("exact", "Exactly"),
         ("max", "At most")]
KIND_LABEL = dict(KINDS)


def ident(name):
    """A part name as it is written in an own condition (letters, digits,
    _ ; 'top cap' -> top_cap)."""
    s = re.sub(r"\W+", "_", str(name).strip()).strip("_") or "part"
    return ("p_" + s) if s[0].isdigit() else s


def counts_of(matches, classes):
    """{part name: how many found} (every part of the model, 0 if none)."""
    out = {str(c): 0 for c in classes}
    for m in matches or []:
        lab = m.get("label")
        if lab is None:
            c = m.get("cls", 0)
            lab = classes[c] if 0 <= c < len(classes) else str(c)
        out[str(lab)] = out.get(str(lab), 0) + 1
    return out


# ------------------------------------------------------------ own condition
_OK_NODES = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp,
             ast.Not, ast.USub, ast.UAdd, ast.BinOp, ast.Add, ast.Sub,
             ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt,
             ast.GtE, ast.Name, ast.Load, ast.Constant)


def check_expr(expr, classes):
    """None when the condition is fine, else the problem in plain words."""
    if not str(expr).strip():
        return "the condition is empty"
    try:
        tree = ast.parse(str(expr), mode="eval")
    except SyntaxError as e:
        return f"not understood near '{(e.text or '').strip()}'"
    names = {ident(c) for c in classes} | {"total"}
    for node in ast.walk(tree):
        if not isinstance(node, _OK_NODES):
            return (f"'{type(node).__name__}' is not allowed - use part "
                    "names, numbers, == != < <= > >=, + -, and or not")
        if isinstance(node, ast.Constant) and \
                not isinstance(node.value, (int, float)):
            return "only numbers can be written (no text)"
        if isinstance(node, ast.Name) and node.id not in names:
            return (f"'{node.id}' is not a part of this model (parts: "
                    + ", ".join(sorted(names - {'total'})) + ", total)")
    return None


def eval_expr(expr, values):
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            return values.get(n.id, 0)
        if isinstance(n, ast.BoolOp):
            vals = [ev(v) for v in n.values]
            return all(vals) if isinstance(n.op, ast.And) else any(vals)
        if isinstance(n, ast.UnaryOp):
            v = ev(n.operand)
            return (not v) if isinstance(n.op, ast.Not) else \
                (-v if isinstance(n.op, ast.USub) else v)
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            return a + b if isinstance(n.op, ast.Add) else a - b
        if isinstance(n, ast.Compare):
            left = ev(n.left)
            for op, right in zip(n.ops, n.comparators):
                r = ev(right)
                ok = {ast.Eq: left == r, ast.NotEq: left != r,
                      ast.Lt: left < r, ast.LtE: left <= r,
                      ast.Gt: left > r, ast.GtE: left >= r}[type(op)]
                if not ok:
                    return False
                left = r
            return True
        raise ValueError(type(n).__name__)
    return bool(ev(ast.parse(str(expr), mode="eval")))


# ------------------------------------------------------------------ judge
def active(rule):
    if not rule:
        return False
    if str(rule.get("expr") or "").strip():
        return True
    return any(k != "any" for k, _n in (rule.get("parts") or {}).values())


def describe(rule):
    """The rule in one short line."""
    if not active(rule):
        return "no rule"
    if str(rule.get("expr") or "").strip():
        return "OK when: " + rule["expr"].strip()
    bits = []
    for name, (kind, n) in (rule.get("parts") or {}).items():
        if kind == "need":
            bits.append(f"{name} >= {max(1, int(n))}")
        elif kind == "never":
            bits.append(f"no {name}")
        elif kind == "exact":
            bits.append(f"{name} = {int(n)}")
        elif kind == "max":
            bits.append(f"{name} <= {int(n)}")
    return "OK when: " + ", ".join(bits)


def judge(matches, classes, rule):
    """(ok, reasons, counts).  reasons = list of plain-word NG reasons."""
    counts = counts_of(matches, classes)
    if not active(rule):
        return True, [], counts
    expr = str(rule.get("expr") or "").strip()
    if expr:
        bad = check_expr(expr, list(counts))
        if bad:
            return False, [f"the OK / NG condition is wrong: {bad}"], counts
        vals = {ident(k): v for k, v in counts.items()}
        vals["total"] = sum(counts.values())
        ok = eval_expr(expr, vals)
        found = ", ".join(f"{k} {v}" for k, v in counts.items() if v) \
            or "nothing"
        return ok, ([] if ok else [f"condition '{expr}' not met (found: "
                                    f"{found})"]), counts
    why = []
    for name, (kind, n) in (rule.get("parts") or {}).items():
        c = counts.get(name, 0)
        n = int(n or 0)
        if kind == "need" and c < max(1, n):
            why.append(f"{name} missing" if c == 0 else
                       f"{name}: {c} found, need {max(1, n)}")
        elif kind == "never" and c > 0:
            why.append(f"{name} must not be there ({c} found)")
        elif kind == "exact" and c != n:
            why.append(f"{name}: {c} found, need exactly {n}")
        elif kind == "max" and c > n:
            why.append(f"{name}: {c} found, at most {n}")
    return not why, why, counts


def judge_into(ok, summ, matches, cfg, area_dir=None):
    """The area's OK combined with its part rule (run_areas).  summ gets
    "pt_rule": {ok, text, short, counts}."""
    rule = (cfg or {}).get("pt_rule")
    if not active(rule):
        return ok, summ
    classes = []
    if area_dir:
        try:
            from .infer import model_info
            classes = list((model_info(area_dir) or {}).get("classes") or [])
        except Exception:                               # noqa: BLE001
            classes = []
    if not classes:
        classes = sorted({str(m.get("label")) for m in matches or []
                          if m.get("label") is not None})
    classes += [k for k in (rule.get("parts") or {}) if k not in classes]
    rok, why, counts = judge(matches, classes, rule)
    summ = dict(summ or {})
    found = ", ".join(f"{k}:{v}" for k, v in counts.items() if v) or "none"
    summ["pt_rule"] = {"ok": rok, "text": why, "counts": counts,
                       "short": f"[{'OK' if rok else 'NG'} rule: {found}]"}
    if rule.get("only_rule"):
        return rok, summ
    return bool(ok) and rok, summ
