"""
metrics.py  -  how good is a trained model: COCO-style mAP for boxes and
masks, plus precision / recall at a working confidence.

preds / gts: one dict per picture
    gts   : {"boxes": (N,4) xyxy, "labels": (N,), "masks": (N,H,W) bool?}
    preds : {"boxes": (M,4), "scores": (M,), "labels": (M,), "masks": ...}
"""
import numpy as np

IOU_THRS = np.round(np.arange(0.5, 0.96, 0.05), 2)


def box_iou(a, b):
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def mask_iou(a, b):
    if a is None or b is None or not len(a) or not len(b):
        return np.zeros((0 if a is None else len(a), 0 if b is None
                         else len(b)))
    A = np.asarray(a, bool).reshape(len(a), -1).astype(np.float32)
    B = np.asarray(b, bool).reshape(len(b), -1).astype(np.float32)
    inter = A @ B.T
    ua = A.sum(1)[:, None] + B.sum(1)[None, :] - inter
    return inter / np.maximum(ua, 1e-9)


def _ap(tp, conf, n_gt):
    """COCO 101-point interpolated AP."""
    if n_gt == 0:
        return None
    if not len(tp):
        return 0.0
    o = np.argsort(-conf, kind="stable")
    tp = tp[o]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    out = 0.0
    for r in np.linspace(0, 1, 101):
        k = np.searchsorted(rec, r, side="left")
        out += prec[k] if k < len(prec) else 0.0
    return out / 101.0


def evaluate(preds, gts, n_cls, masks=False, conf=0.25):
    """{'mAP50', 'mAP50-95', 'precision', 'recall', 'per_class'} for boxes,
    and the same with 'mask_' in front when masks=True."""
    out = {}
    kinds = ["box"] + (["mask"] if masks else [])
    for kind in kinds:
        aps = np.full((n_cls, len(IOU_THRS)), np.nan)
        tp_c = fp_c = fn_c = 0
        for c in range(n_cls):
            confs, tps = [], [[] for _ in IOU_THRS]
            n_gt = 0
            for p, g in zip(preds, gts):
                gm = np.asarray(g["labels"]) == c
                pm = np.asarray(p["labels"]) == c
                n_gt += int(gm.sum())
                if not pm.any():
                    fn_c += int(gm.sum())
                    continue
                sc = np.asarray(p["scores"])[pm]
                o = np.argsort(-sc)
                sc = sc[o]
                if kind == "box":
                    iou = box_iou(np.asarray(p["boxes"])[pm][o],
                                  np.asarray(g["boxes"])[gm])
                else:
                    pmk = p.get("masks")
                    gmk = g.get("masks")
                    iou = mask_iou(None if pmk is None else
                                   np.asarray(pmk)[pm][o],
                                   None if gmk is None else
                                   np.asarray(gmk)[gm])
                    if iou.shape != (len(sc), int(gm.sum())):
                        iou = np.zeros((len(sc), int(gm.sum())))
                confs.append(sc)
                for t, thr in enumerate(IOU_THRS):
                    used = np.zeros(iou.shape[1], bool)
                    row = np.zeros(len(sc))
                    for i in range(len(sc)):
                        if iou.shape[1] == 0:
                            break
                        cand = np.where(~used, iou[i], -1)
                        j = int(np.argmax(cand))
                        if cand[j] >= thr:
                            used[j] = True
                            row[i] = 1
                    tps[t].append(row)
                    if t == 0:                       # P/R at IoU 0.5, conf
                        keep = sc >= conf
                        tpk = int(row[keep].sum())
                        tp_c += tpk
                        fp_c += int(keep.sum()) - tpk
                        fn_c += int(gm.sum()) - tpk
            cf = np.concatenate(confs) if confs else np.zeros(0)
            for t in range(len(IOU_THRS)):
                tp = np.concatenate(tps[t]) if tps[t] else np.zeros(0)
                a = _ap(tp, cf, n_gt)
                if a is not None:
                    aps[c, t] = a
        pre = "" if kind == "box" else "mask_"
        valid = ~np.all(np.isnan(aps), axis=1)
        if valid.any():
            out[pre + "mAP50"] = float(np.nanmean(aps[valid, 0]))
            out[pre + "mAP50-95"] = float(np.nanmean(aps[valid]))
            out[pre + "per_class"] = [None if not v else
                                      float(np.nanmean(aps[c]))
                                      for c, v in enumerate(valid)]
        else:
            out[pre + "mAP50"] = out[pre + "mAP50-95"] = 0.0
        out[pre + "precision"] = tp_c / max(1, tp_c + fp_c)
        out[pre + "recall"] = tp_c / max(1, tp_c + fn_c)
    return out


def best_cutoff(preds, gts, iou=0.5, lo=0.01, hi=0.95):
    """The score cutoff that best separates real parts from false finds
    (highest F1 at IoU `iou`, middle of the best range for a safety margin).
    -> {'thr', 'precision', 'recall', 'f1', 'tp', 'fp', 'fn',
        'lowest_hit', 'highest_false'}"""
    sc, hit, n_gt = [], [], 0
    for p, g in zip(preds, gts):
        gl = np.asarray(g["labels"])
        n_gt += len(gl)
        ps = np.asarray(p["scores"], np.float64)
        if not len(ps):
            continue
        o = np.argsort(-ps)
        pl = np.asarray(p["labels"])[o]
        m = box_iou(np.asarray(p["boxes"])[o], g["boxes"])
        used = np.zeros(len(gl), bool)
        for i in range(len(o)):
            ok = False
            if m.shape[1]:
                cand = np.where((~used) & (gl == pl[i]), m[i], -1)
                j = int(np.argmax(cand))
                if cand[j] >= iou:
                    used[j] = True
                    ok = True
            sc.append(ps[o[i]])
            hit.append(ok)
    sc, hit = np.asarray(sc), np.asarray(hit, bool)
    ts = np.round(np.arange(lo, hi + 1e-9, 0.01), 2)
    rows = []
    for t in ts:
        k = sc >= t
        tp = int((hit & k).sum())
        fp = int((~hit & k).sum())
        fn = n_gt - tp
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        rows.append((t, f1, tp, fp, fn))
    best = max(r[1] for r in rows)
    good = [r for r in rows if r[1] >= best - 1e-9]
    t, f1, tp, fp, fn = good[len(good) // 2]
    return {"thr": float(t), "f1": float(f1), "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / max(1, tp + fp), "recall": tp / max(1, n_gt),
            "lowest_hit": float(sc[hit].min()) if hit.any() else None,
            "highest_false": float(sc[~hit].max()) if (~hit).any()
            else None, "n_gt": n_gt}
