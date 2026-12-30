"""
defect_cli.py  -  train and test defect detection without the GUI.

Replaces the keyboard-driven script: no windows, works on a server or in a
Kaggle notebook.  OK pictures only for training; NG optional, only to set the
threshold.

    # train one region
    python -m defect_detection.defect_cli train \
        --ok ok_folder --ng ng_folder --roi 120,80,300,260 \
        --engine featcae --level 1 --out my_model

    # test
    python -m defect_detection.defect_cli predict \
        --model my_model --images test_folder --roi 120,80,300,260 \
        --out results
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

from .engine_base import Engine, make_engine, LEVEL_NAME
from . import hardware


def _imgs(folder):
    ex = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    fs = [f for f in sorted(glob.glob(os.path.join(folder, "**", "*"),
                                      recursive=True))
          if f.lower().endswith(ex)]
    out = []
    for f in fs:
        im = cv2.imread(f)
        if im is not None:
            out.append((f, im))
    return out


def _roi(im, roi):
    if not roi:
        return im
    x, y, w, h = roi
    return im[y:y + h, x:x + w]


def _parse_roi(s):
    if not s:
        return None
    v = [int(float(x)) for x in s.replace(" ", "").split(",")]
    if len(v) != 4:
        raise SystemExit("--roi must be x,y,w,h")
    return v


def train(a):
    roi = _parse_roi(a.roi)
    ok = [_roi(im, roi) for _f, im in _imgs(a.ok)]
    if len(ok) < 3:
        raise SystemExit("need at least 3 OK pictures")
    ng = [_roi(im, roi) for _f, im in _imgs(a.ng)] if a.ng else []
    rec = hardware.recommend(a.engine)
    level = a.level or rec["level"]
    print(f"Engine {a.engine}, level {level} ({LEVEL_NAME[level]}).  "
          + rec["why"])
    params = {}
    if a.conv3:
        params["conv3"] = True
    if a.epochs:
        params["epochs"] = a.epochs
    eng = make_engine(a.engine, level=level, device=a.device, params=params)
    # last few OK kept back for the threshold, so it is not set on training data
    n_val = max(2, len(ok) // 5)
    eng.fit(ok[:-n_val] if len(ok) > n_val + 2 else ok)
    info = eng.set_threshold(ok[-n_val:], ng or None, k=a.k)
    os.makedirs(a.out, exist_ok=True)
    eng.save(a.out)
    with open(os.path.join(a.out, "calibration.json"), "w") as f:
        json.dump({k: v for k, v in info.items()}, f, indent=2, default=float)
    print(f"threshold {eng.threshold:.5f}  ({info['mode']}"
          + (f", clean={info.get('clean')}" if ng else "") + ")")
    print("OK scores :", np.round(info["ok_scores"], 4).tolist())
    if ng:
        print("NG scores :", np.round(info["ng_scores"], 4).tolist())
    print(f"saved to {a.out}")


def predict(a):
    roi = _parse_roi(a.roi)
    eng = Engine.load(a.model, device=a.device)
    os.makedirs(a.out, exist_ok=True)
    rows, bad = [], 0
    for f, im in _imgs(a.images):
        r = eng.judge(_roi(im, roi))
        verdict = "OK" if r["ok"] else "NG"
        bad += not r["ok"]
        rows.append((os.path.basename(f), verdict, round(r["score"], 5),
                     round(r["ratio"], 3)))
        if hasattr(eng, "overlay"):
            ov = eng.overlay(_roi(im, roi), r["heat"])
            cv2.imwrite(os.path.join(a.out, f"{verdict}_"
                                     + os.path.basename(f)), ov)
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump([dict(file=n, verdict=v, score=s, ratio=ra)
                   for n, v, s, ra in rows], f, indent=2)
    for n, v, s, ra in rows:
        print(f"  {v}  {n}  score {s}  ({ra}x limit)")
    print(f"{bad} NG of {len(rows)}; overlays and results.json in {a.out}")


def main():
    p = argparse.ArgumentParser(description="Defect detection (anomaly)")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("train", "predict"):
        q = sub.add_parser(name)
        q.add_argument("--roi", help="x,y,w,h in the picture (optional)")
        q.add_argument("--device", default="auto",
                       help="auto / cpu / cuda")
        q.add_argument("--out", required=True)
    t = sub.choices["train"]
    t.add_argument("--ok", required=True, help="folder of OK pictures")
    t.add_argument("--ng", help="folder of NG pictures (optional)")
    t.add_argument("--engine", default="featcae",
                   choices=["featcae", "patchcore", "efficientad"])
    t.add_argument("--level", type=int, choices=[1, 2, 3, 4])
    t.add_argument("--k", type=float, default=3.0,
                   help="OK-only threshold = mean + k*std")
    t.add_argument("--conv3", action="store_true")
    t.add_argument("--epochs", type=int)
    pr = sub.choices["predict"]
    pr.add_argument("--model", required=True, help="folder from train")
    pr.add_argument("--images", required=True)
    a = p.parse_args()
    {"train": train, "predict": predict}[a.cmd](a)


if __name__ == "__main__":
    main()
