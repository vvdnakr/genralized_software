"""
advice.py  -  the levels, their settings, and what the software recommends
(always only a suggestion).  No PyTorch: the hardware facts come from the
model process (infer.probe()).
"""
from . import LEVEL_NAME

R18, R50, W50 = "resnet18", "resnet50", "wide_resnet50_2"
# every setting of every level: "filled in for you" in the Train step
PARAMS = {
    "featcae": {
        1: {"backbone": R18, "img": 256, "latent": 64, "steps": 1500,
            "batch": 2048, "lr": 0.004, "patience": 0},
        2: {"backbone": R50, "img": 256, "latent": 100, "steps": 1500,
            "batch": 2048, "lr": 0.004, "patience": 0},
        3: {"backbone": W50, "img": 320, "latent": 150, "steps": 2000,
            "batch": 2048, "lr": 0.004, "patience": 0},
        4: {"backbone": W50, "img": 384, "latent": 200, "steps": 3000,
            "batch": 2048, "lr": 0.004, "patience": 0}},
    "patchcore": {
        1: {"backbone": R18, "img": 256, "memory": 2000, "pool": 60000},
        2: {"backbone": R50, "img": 256, "memory": 4000, "pool": 60000},
        3: {"backbone": W50, "img": 320, "memory": 8000, "pool": 60000},
        4: {"backbone": W50, "img": 384, "memory": 16000, "pool": 100000}},
    "efficientad": {
        1: {"size": "small", "img": 256, "steps": 3000, "batch": 1,
            "lr": 0.0001, "patience": 0, "amp": True},
        2: {"size": "small", "img": 256, "steps": 15000, "batch": 1,
            "lr": 0.0001, "patience": 0, "amp": True},
        3: {"size": "medium", "img": 256, "steps": 30000, "batch": 1,
            "lr": 0.0001, "patience": 0, "amp": True},
        4: {"size": "medium", "img": 384, "steps": 60000, "batch": 1,
            "lr": 0.0001, "patience": 0, "amp": True}}}
NET_NAME = {R18: "ResNet-18", R50: "ResNet-50", W50: "Wide ResNet-50",
            "small": "PDN small", "medium": "PDN medium"}
# one check in ms on a 2-core processor (measured with the test pictures)
CPU_MS = {"featcae": {1: 65, 2: 160, 3: 480, 4: 620},
          "patchcore": {1: 60, 2: 150, 3: 570, 4: 700},
          "efficientad": {1: None, 2: None, 3: None, 4: None}}
WHY = {
    "backbone": "The pretrained network that describes the picture. Bigger "
                "= finds finer differences, slower.",
    "size": "Size of the EfficientAD networks. Medium is more accurate and "
            "needs an NVIDIA card.",
    "img": "The area is scaled to this size. Bigger = smaller defects are "
           "visible, slower.",
    "latent": "How much the autoencoder may remember. Too big: it also "
              "learns to copy defects. Too small: more false NG.",
    "steps": "Training steps. Look at the graph: when the lines are flat, "
             "more steps do not help.",
    "batch": "FeatCAE: places of the pictures per step. EfficientAD: "
             "pictures per step (1 as in the paper; more needs more memory).",
    "lr": "Size of one learning step. Leave it unless the loss jumps "
          "(then smaller).",
    "patience": "Stop early when the loss of pictures the model does not "
                "learn from got no better for this many checks (one check = "
                "a point in the graph). off = always all steps.",
    "memory": "How many good places PatchCore keeps. More = more exact, "
              "slower check, bigger file.",
    "pool": "How many places the selection looks at. More = better choice, "
            "slower training.",
    "amp": "Half-size numbers in the training: faster on an NVIDIA card."}
LABEL = {"backbone": "Network", "size": "Network", "img": "Picture size (px)",
         "latent": "Bottleneck", "steps": "Training steps",
         "batch": "Batch size", "lr": "Learning rate",
         "patience": "Stop after no gain for", "memory": "Memory (places)",
         "pool": "Places looked at", "amp": "Mixed precision (AMP)"}
ABOUT = {
    "featcae": "Learns to rebuild the look of good parts. All-round: "
               "surface damage and missing things.",
    "patchcore": "Remembers good places and compares. No real training, so "
                 "it is ready fastest and works with few shots.",
    "efficientad": "Small networks that disagree on a defect. Very fast with "
                   "an NVIDIA card; the training needs one (here or on "
                   "Kaggle)."}


def recommend(hw, n_ok, kind=None):
    """-> {"kind", "level", "why"}"""
    gpu = bool((hw or {}).get("gpu"))
    k = kind or ("patchcore" if n_ok < 15 else "featcae")
    if k == "efficientad":
        lv = 2 if gpu else 1
        why = ("" if gpu else "This PC has no usable NVIDIA card: the "
               "training would take many hours here - train on Kaggle. The "
               "check is slower than with FeatCAE or PatchCore level 1.")
    else:
        lv = 3 if gpu else 1
        why = ("NVIDIA card found: level 3 is a good balance." if gpu else
               "No usable NVIDIA card: level 1 keeps the check fast on the "
               "processor.")
    if kind is None and k == "patchcore":
        why = "Few shots so far: PatchCore copes best with that. " + why
    return {"kind": k, "level": lv, "why": why}


def level_name(kind, level):
    return f"Level {level}  {LEVEL_NAME[level]}"


def smallest_defect(size, img):
    """Defects smaller than about this (area pixels) can be missed: the area
    is scaled to img x img and a defect should keep about 4 pixels."""
    if not size or not img:
        return None
    return max(2, int(round(4.0 * max(size) / img)))


def explain(res, hist):
    """What the result means -> [(good / info / warn / bad, text)]"""
    out = []
    t = res["threshold"]
    ok = [x for _n, s in res["ok_val"] for x in s]
    ng = [s for _n, s in res["ng"]]
    if res["n_ok"] < 20:
        out.append(("bad" if res["n_ok"] < 10 else "warn",
                    f"Only {res['n_ok']} OK pictures. The limit rests on "
                    f"{len(res['ok_val'])} pictures the model did not learn. "
                    "Take 20 or more of different good parts, otherwise "
                    "expect false NG in production."))
    if not ng:
        out.append(("warn", "No NG pictures: nobody knows yet whether "
                    "defects are found. Add 5 or more NG pictures and press "
                    "'Check all pictures now' in the Limit step."))
    else:
        hit, low = sum(s >= t for s in ng), 100 * min(ng) / t
        if hit < len(ng):
            out.append(("bad", f"{len(ng) - hit} of {len(ng)} NG pictures "
                        "are missed. Try a higher level, a bigger picture "
                        "size, a smaller area, or another algorithm."))
        elif low < 130:
            out.append(("warn", f"All NG caught, but the mildest is only at "
                        f"{low:.0f} % of the limit."))
        else:
            out.append(("good", f"All {len(ng)} NG pictures caught, the "
                        f"mildest at {low:.0f} % of the limit."))
    over = sum(max(s) >= t for _n, s in res["ok_val"])
    if over:
        out.append(("bad", f"{over} of {len(res['ok_val'])} good pictures "
                    "that were kept back are called NG: good and bad are not "
                    "separated yet."))
    if len(ok) > 1:
        sp = max(ok) / max(1e-9, sorted(ok)[len(ok) // 2])
        if sp > 2:
            out.append(("warn", "Good parts score very differently from each "
                        "other. More OK pictures or steadier light help."))
    h = [x for x in (hist or {}).get("train", []) if x is not None]
    if len(h) >= 8 and res["kind"] != "patchcore":
        k = max(2, len(h) // 5)
        a, b = sum(h[-2 * k:-k]) / k, sum(h[-k:]) / k
        if a > 0 and (a - b) / a > 0.12:
            out.append(("info", "The loss was still falling at the end: more "
                        "training steps can still help."))
        else:
            out.append(("good", "The loss is flat at the end: the training "
                        "was long enough."))
    v = [x for x in (hist or {}).get("val", []) if x is not None]
    if len(v) >= 8 and v[-1] > 1.3 * min(v):
        out.append(("warn", "The loss of pictures the model did not learn "
                    "went up again: fewer steps, more OK pictures, or switch "
                    "'Stop after no gain' on."))
    if res.get("network") == "pdn":
        out.append(("warn", "Trained with the small built-in network because "
                    "the ResNet could not be downloaded."))
    if res.get("recalibrated"):
        out.append(("info", "The limit was set again on this PC, because "
                    f"scores differ by {res['recalibrated']:.1f} % from the "
                    "training computer."))
    if res["ms"] > 1000:
        out.append(("warn", f"One check takes {res['ms'] / 1000:.1f} s here. "
                    "See 'Make fast' (step 5) or use FeatCAE / PatchCore "
                    "level 1."))
    return out
