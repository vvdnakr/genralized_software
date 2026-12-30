"""
apply_pin_shift_patch.py  -  pin position: sideways shift, true px, relation

    python apply_pin_shift_patch.py            (in the program folder)

* All or nothing: if one expected place is not found, NO file is changed.
* Backups first (*.bak_pin_shift).  Safe to run twice.

vision_detect.py
  - relation check (inside an area and between areas) compares X AND Y of
    every pair, not only the distance, so a sideways shift is NG
  - a turned part is allowed up to 3 degrees when 3 or more objects are there
    (environment REL_MAX_ANGLE=5 / 0 changes it; with 2 objects no turn is
    taken out, because it cannot be told from a sideways shift)
  - an area without a (complete) reference is NG while "between areas" is on
  - Set Reference refuses a part with an area that is NG
ui_pyqt6_improved.py
  - px on the result picture and in the area label = CAMERA pixels
  - area label shows the WORST object, not the average
  - a between-areas NG can no longer be cancelled by a part rule
  - one object + "Against each other": judged by the Pin limit, unless the
    check between areas is on
ng_recovery.py
  - plain text for "no reference"
"""
import os
import shutil
import sys

BAK = ".bak_pin_shift"
MARK = "REL_MAX_ANGLE"

V_HELP = '''# How far a part may be turned (degrees) before the relation check calls it
# NG.  Only used with 3+ objects: with 2, a turn looks like a sideways shift.
try:
    REL_MAX_ANGLE = abs(float(os.environ.get("REL_MAX_ANGLE", "3")))
except ValueError:
    REL_MAX_ANGLE = 3.0


def _group_angle(P, Q):
    """Turn (radians) of the points Q against P, limited to REL_MAX_ANGLE.
    The angle that explains most pairs wins, so one shifted object does not
    turn the group."""
    n = len(P)
    lim = np.radians(REL_MAX_ANGLE)
    if n < 3 or lim <= 0:
        return 0.0
    i, j = np.triu_indices(n, 1)
    a, b = P[j] - P[i], Q[j] - Q[i]
    ln = np.hypot(a[:, 0], a[:, 1])
    ang = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0],
                     (a * b).sum(axis=1))
    far = np.argsort(-ln)[:200]              # long pairs tell it best
    cand = np.unique(np.concatenate([[0.0], np.clip(ang[far], -lim, lim)]))
    c, s = np.cos(cand)[:, None], np.sin(cand)[:, None]
    ex = c * a[:, 0] - s * a[:, 1] - b[:, 0]
    ey = s * a[:, 0] + c * a[:, 1] - b[:, 1]
    return float(cand[int(np.argmin(np.hypot(ex, ey).sum(axis=1)))])


def _blame(points_ref, points_cur, limit, skip=None):
    """Compare the place (X and Y) of every object to every other one with
    the reference.  A common shift and a small common turn are allowed.
    Returns (error per object against the good ones, set of objects that are
    out, pairs checked, worst error, [offset (dx, dy) per object],
    [expected place per object]).  skip(i, j) -> True: pair left out."""
    n = len(points_ref)
    if n == 0:
        return [], set(), 0, 0.0, [], []
    P = np.asarray(points_ref, float).reshape(-1, 2)
    Q = np.asarray(points_cur, float).reshape(-1, 2)
    t = _group_angle(P, Q)
    mid = P.mean(axis=0)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    T = (P - mid) @ R.T + mid                # reference, turned as the part
    off = Q - T
    err = np.hypot(off[:, None, 0] - off[None, :, 0],
                   off[:, None, 1] - off[None, :, 1])
    used = ~np.eye(n, dtype=bool)
    if skip is not None:
        for i in range(n):
            for j in range(i + 1, n):
                if skip(i, j):
                    used[i, j] = used[j, i] = False
    err = np.where(used, err, 0.0)
    bad = (err > float(limit)) & used
    out, alive = set(), set(range(n))
    while True:                              # the object in the most wrong
        cnt = {i: int(bad[i][list(alive)].sum()) for i in alive}   # pairs
        top = max(cnt.values()) if cnt else 0
        if top == 0:
            break
        tied = [i for i in alive if cnt[i] == top]
        if top == 1 and len(tied) == 2 and bad[tied[0], tied[1]]:
            # one wrong pair: the one further off to ALL others is wrong;
            # if that does not tell them apart, both are marked
            tot = [float(err[q][list(alive)].sum()) for q in tied]
            if max(tot) > 1.5 * min(tot) + 1e-6:
                i = tied[int(np.argmax(tot))]
                out.add(i)
                alive.discard(i)
            else:
                out.update(tied)
                alive.difference_update(tied)
            continue
        i = max(tied, key=lambda q: float(err[q][list(alive)].sum()))
        out.add(i)
        alive.discard(i)
    worst, offs, want = [], [], []
    for i in range(n):
        near = [j for j in range(n) if bad[i, j]] if i in out else \\
            [j for j in alive if used[i, j]] or \\
            [j for j in range(n) if used[i, j]]
        worst.append(float(err[i][near].max()) if near else 0.0)
        grp = sorted(alive) or [j for j in range(n) if j != i] or [i]
        sh = np.median(off[grp], axis=0)
        offs.append((float(off[i][0] - sh[0]), float(off[i][1] - sh[1])))
        want.append((float(T[i][0] + sh[0]), float(T[i][1] + sh[1])))
    return worst, out, int(used.sum() // 2), float(
        err[used].max() if used.any() else 0.0), offs, want


'''

VIS = [
 ("BLOCK", "def _blame(points_ref, points_cur, limit, skip=None):",
  "def analyze_relation(master_matches, matches, limit):", V_HELP),
 ('''    every distance between two objects must be within `limit` px of the
    master distance.  A common shift of all objects is allowed.
''', '''    the place (X and Y) of every object to every other one must be within
    `limit` px of the master.  A common shift (and small turn) is allowed.
'''),
 ('''    worst, out, npairs, max_err = _blame(
        [master[i] for i in idx], [cur[pairs[i]] for i in idx], limit)
''', '''    worst, out, npairs, max_err, offs, want = _blame(
        [master[i] for i in idx], [cur[pairs[i]] for i in idx], limit)
'''),
 ('''                     "dx": cc[0] - mc[0] - shift[0],
                     "dy": cc[1] - mc[1] - shift[1],
''', '''                     "dx": offs[k][0], "dy": offs[k][1],
                     "expect": want[k],
'''),
 ('''            raise RuntimeError(f"area '{name}': {r['skipped']}")
        pts = []
''', '''            raise RuntimeError(f"area '{name}': {r['skipped']}")
        if not r.get("ok", True):        # a bad part must not be the master
            raise RuntimeError(f"area '{name}' is NG - the reference needs "
                               "a good part")
        pts = []
'''),
 ('''        pts = ref.get(name)
        if not pts:
            no_ref.append(name)
            continue
''', '''        pts = ref.get(name)
        if not pts or len(pts) != max(1, len(r.get("pins") or [])):
            no_ref.append(name)
            if r.get("pins") or r.get("matches"):   # not checked = not OK
                r["ok"] = False
                r["scene_rel"] = " no reference"
                r["reason"] = ("no reference between areas - press Set "
                               "Reference")
            continue
'''),
 ('''    worst, out, npairs, max_err = _blame(
        [it[2] for it in items]''', '''    worst, out, npairs, max_err, _o, _w = _blame(
        [it[2] for it in items]'''),
 ('''        r["scene_rel"] = (r.get("scene_rel", "") + f" #{k}:{e:.0f}px").strip()
''', '''        r["scene_rel"] = (r.get("scene_rel", "") + f" #{k}:{e:.0f}px").strip()
        r["reason"] = "moved against the other areas: " + r["scene_rel"]
        r["scene_rel_px"] = max(e, r.get("scene_rel_px", 0.0))
'''),
 ('''            if mode == POS_RELATION:
                ok, pins, summ = rok, rpins, rsumm
''', '''            if mode == POS_RELATION:
                if len(cfg["matches"]) == 1:   # nothing to compare with
                    res["alone"] = (ok, pins, summ)
                ok, pins, summ = rok, rpins, rsumm
'''),
]

# second version: big shifts are measured (not "missing"), and a small shift
# is shown on the pin that moved only.  Also upgrades the first version.
MARK2 = "far = sorted("
VIS2 = [
 ('''    pairs, shift = pair_shifted(master, cur, tol)
''', '''    pairs, shift = pair_shifted(master, cur, tol)
    # objects further away than that: still pair them (nearest first), so a
    # big shift is shown with its px and not as "missing"
    left = [j for j in range(len(cur)) if j not in pairs]
    far = sorted((np.hypot(master[i][0] + shift[0] - cur[j][0],
                           master[i][1] + shift[1] - cur[j][1]), i, j)
                 for i, q in enumerate(pairs) if q is None for j in left)
    for _d, i, j in far:
        if pairs[i] is None and j not in pairs:
            pairs[i] = j
'''),
 ('''        pins.append({"master": mc, "current": cc, "dist": worst[k],
''', '''        own = float(np.hypot(*offs[k]))      # its own shift
        pins.append({"master": mc, "current": cc,
                     "dist": worst[k] if k in out else min(own, worst[k]),
'''),
]

UI = [
 # NG text for MES
 ('''                            f"{pins.get('max_dist', 0):.0f}px")
''', '''                            f"{pins.get('max_dist', 0) / (r.get('image_scale') or 1.0):.0f}px")
'''),
 # result picture
 ('''                cv2.putText(img, f"{p['dist']:.0f}px", (cx + 6, cy - 6),
''', '''                txt = f"{p['dist']:.0f}px"
                if not p["in_range"] and p.get("dx") is not None:
                    txt += f" (x{p['dx']:+.0f} y{p['dy']:+.0f})"
                cv2.putText(img, txt, (cx + 6, cy - 6),
'''),
 # part rules after the check between areas
 ('''            judged = self._cr_judge(parent_name, found, logs)
''', ''),
 ('''                           if sm["out"] else ""))
            for child_name, r in found.items():
''', '''                           if sm["out"] else ""))
            if not srel["enabled"]:
                # one object "against each other" and no check between
                # areas: nothing to compare with -> its master place counts
                for r in found.values():
                    if r.get("alone") and not r["alone"][0]:
                        r["ok"], r["pins"], r["summ"] = r["alone"]
            # after the check between areas, so a rule cannot cancel its NG
            judged = self._cr_judge(parent_name, found, logs)
            for child_name, r in found.items():
'''),
 ('''                if r.get("scene_rel"):
                    where = f"   NG between areas:{r['scene_rel']}"
''', '''                if sc != 1.0 and summ["total"]:
                    lim_txt += (f"; worst {summ['max_dist'] * k:.0f} "
                                "camera px")
                if r.get("scene_rel"):
                    where = f"   NG between areas:{r['scene_rel']}"
'''),
 ('''                    shift_txt = (f"  d({summ['mean_dx']:+.0f},"
                                 f"{summ['mean_dy']:+.0f})px")
''', '''                    # the worst object, in camera pixels
                    w_ = max([p["dist"] for p in pins
                              if p["dist"] is not None] or [0.0])
                    shift_txt = f"  max {w_ * k:.0f}px"
                    if r.get("scene_rel_px"):
                        shift_txt += (f"  to other areas "
                                      f"{r['scene_rel_px'] * k:.0f}px")
'''),
 ('''                    pins = [dict(p, master=(p["master"][0] + sx,
                                            p["master"][1] + sy))
                            for p in pins]
''', '''                    pins = [dict(p, master=p.get("expect") or
                                 (p["master"][0] + sx, p["master"][1] + sy))
                            for p in pins]
'''),
 ('''                                            p["master"][1] * k),
                                 current=(None if p["current"] is None else
''', '''                                            p["master"][1] * k),
                                 dist=(None if p["dist"] is None
                                       else p["dist"] * k),
                                 dx=(None if p.get("dx") is None
                                     else p["dx"] * k),
                                 dy=(None if p.get("dy") is None
                                     else p["dy"] * k),
                                 current=(None if p["current"] is None else
'''),
]

NG = [
 ('''    if d.get("scene_rel"):
''', '''    if "no reference" in str(d.get("scene_rel") or ""):
        out.update(kind="other", text=(
            "The check between the areas has no reference for this area.  "
            "Open the scene, put a good part in place and press Set "
            "Reference."))
        return out
    if d.get("scene_rel"):
'''),
]

FILES = {"vision_detect.py": (VIS, MARK),
         "ui_pyqt6_improved.py": (UI, 'if r.get("alone")'),
         "ng_recovery.py": (NG, '"no reference" in str(')}


def change(name, text, patches):
    """New text, [places not found]."""
    miss = []
    for p in patches:
        if p[0] == "BLOCK":
            a, b = text.find(p[1]), text.find(p[2])
            if text.count(p[1]) != 1 or text.count(p[2]) != 1 or a > b:
                miss.append(p[1])
            else:
                text = text[:a] + p[3] + text[b:]
            continue
        if text.count(p[0]) != 1:
            miss.append(p[0].strip().splitlines()[0][:70])
        else:
            text = text.replace(p[0], p[1], 1)
    return text, miss


def main(folder):
    todo, bad = {}, False
    for name, (patches, mark) in FILES.items():
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            print(f"{name}: not found in {folder}")
            bad = True
            continue
        with open(path, encoding="utf-8", newline="") as f:
            raw = f.read()
        crlf = "\r\n" in raw
        text = raw.replace("\r\n", "\n")
        bak = path + BAK
        if mark in text and (name != "vision_detect.py" or MARK2 in text):
            print(f"{name}: already up to date")
            continue
        if mark in text:                 # first version is in: upgrade
            new, miss = change(name, text, VIS2)
            bak += "2"
        else:
            new, miss = change(name, text, patches)
            if name == "vision_detect.py" and not miss:
                new, miss = change(name, new, VIS2)
        if miss:
            bad = True
            print(f"{name}: these places were not found:")
            for m in miss:
                print("    " + m)
            continue
        try:
            compile(new, name, "exec")
        except SyntaxError as e:
            bad = True
            print(f"{name}: would not compile ({e})")
            continue
        todo[path] = (new.replace("\n", "\r\n") if crlf else new, bak)
    if bad:
        print("NOTHING was changed.")
        return 1
    for path, (_new, bak) in todo.items():
        shutil.copy2(path, bak)
    for path, (new, bak) in todo.items():
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(new)
        print(f"{os.path.basename(path)}: changed (backup "
              f"{os.path.basename(bak)})")
    print("Done. Start the program again.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else
                  os.path.dirname(os.path.abspath(__file__))))
