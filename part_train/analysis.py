"""
analysis.py  -  what the training curves mean, in plain words.

feedback(history, test, final, stopped, planned, task) ->
    [(level, title, text)]   level: good | info | warn | bad

history: the "epoch" events of the training (see train_worker.py).
test   : metrics on the REAL test shots (or None).
final  : metrics of the best weights on the validation pictures (or None).

The most important check is generated -> real: a model can score 99 % on
generated pictures and still fail on the real station.  The real test shots
(never used for generation) show that.
"""
import math


def _series(history, key, sub="metrics"):
    out = []
    for e in history:
        v = (e.get(sub) or {}).get(key)
        out.append(None if v is None or (isinstance(v, float) and
                                         math.isnan(v)) else float(v))
    return out


def _total(d):
    vals = [float(v) for v in (d or {}).values()
            if v is not None and isinstance(v, (int, float))
            and not math.isnan(float(v))]
    return sum(vals) if vals else None


def _pct(v):
    return "-" if v is None else f"{100 * v:.0f} %"


def main_metric(task):
    return "mask_mAP50-95" if task == "segment" else "mAP50-95"


def feedback(history, test=None, final=None, stopped=False, planned=None,
             task="detect", n_test=0):
    fb = []
    if not history:
        return [("bad", "No epoch finished",
                 "The training stopped before the first epoch ended - look "
                 "at the log for the error.")]
    key = main_metric(task)
    m = [v for v in _series(history, key) if v is not None]
    if not m and key != "mAP50-95":
        key = "mAP50-95"
        m = [v for v in _series(history, key) if v is not None]
    m50 = [v for v in _series(history, "mAP50") if v is not None]
    best = max(m) if m else None
    best_ep = (_series(history, key).index(best) + 1) if m else None
    n = len(history)
    ref = final or {}
    val_score = ref.get(key, best)
    val50 = ref.get("mAP50", max(m50) if m50 else None)
    # 1. overall result on the (generated) validation pictures
    if val_score is not None:
        if val_score >= 0.85:
            fb.append(("good", f"Very good on the validation pictures "
                       f"({_pct(val_score)})",
                       "The model finds the parts and fits their outline / "
                       "box tightly."))
        elif val_score >= 0.65:
            fb.append(("good", f"Good on the validation pictures "
                       f"({_pct(val_score)})",
                       "Parts are found; the boxes / outlines are not yet "
                       "perfectly tight. More epochs or a larger model can "
                       "tighten them."))
        elif val_score >= 0.4:
            fb.append(("warn", f"Fair on the validation pictures "
                       f"({_pct(val_score)})",
                       "Parts are often found but not well located, or some "
                       "are missed. Train longer, use a larger model, or "
                       "check that the part masks are tight."))
        else:
            fb.append(("bad", f"Weak on the validation pictures "
                       f"({_pct(val_score)})",
                       "The model has not learned the part yet. Usual "
                       "causes: too few epochs (CPU training), wrong or "
                       "loose part masks, parts very small in the picture "
                       "(raise the image size)."))
    # 2. generated -> real: the honest check
    if test:
        t_score = test.get(key, test.get("mAP50-95"))
        t50 = test.get("mAP50")
        few = n_test and n_test < 5
        if t_score is not None and val_score is not None:
            gap = val_score - t_score
            if t50 is not None and val50 and t50 < 0.6 * val50:
                fb.append(("bad", f"Real shots: only {_pct(t50)} found "
                           f"(generated: {_pct(val50)})",
                           "The model works on generated pictures but much "
                           "worse on your REAL test shots: the generated "
                           "pictures differ from reality. Check the part "
                           "masks (whole part, shadow left out), take more "
                           "real shots with real variety (light, position, "
                           "other copies of the part), lower strong effects "
                           "(light spots, glare, view angle), and add empty-"
                           "station pictures."))
            elif gap > 0.15:
                fb.append(("warn", f"Real shots a bit weaker "
                           f"({_pct(t_score)} vs {_pct(val_score)})",
                           "Real parts are found but located less precisely "
                           "than generated ones. More real shots (different "
                           "copies, light) and gentler effects usually "
                           "close the gap."))
            else:
                fb.append(("good", f"Real shots found as well as generated "
                           f"ones ({_pct(t_score)})",
                           "The generated pictures teach what the real "
                           "station shows - the model should work in "
                           "production."))
        if few:
            fb.append(("info", f"Only {n_test} real test shot(s)",
                       "The real-shot score is rough with so few shots. "
                       "Take 5-20 test shots (step 2) for a reliable "
                       "number."))
        p, r = test.get("precision"), test.get("recall")
        if p is not None and r is not None:
            if r < 0.8 and p >= 0.8:
                fb.append(("warn", f"Real shots: parts missed (found "
                           f"{_pct(r)})",
                           "Some real parts are not found. Lower the "
                           "confidence threshold when testing, or add "
                           "pictures of the hard cases (covered, dark, "
                           "turned parts)."))
            elif p < 0.6 and r >= 0.8:
                fb.append(("warn", f"Real shots: false alarms (only "
                           f"{_pct(p)} of the finds are real parts)",
                           "The model also reports things that are not the "
                           "part. Add other objects (step 4) and pictures "
                           "with no part, or raise the confidence "
                           "threshold."))
    else:
        fb.append(("info", "No real test shots",
                   "Without real test shots the scores above are measured "
                   "on generated pictures only. Take 5-20 TEST shots in "
                   "step 2 to see how the model does on the real station."))
    # 3. overfitting: validation loss turns up while training loss falls
    vl = [_total(e.get("val_loss")) for e in history]
    tl = [_total(e.get("loss")) for e in history]
    vl_ok = [v for v in vl if v is not None]
    if len(vl_ok) >= 8:
        k_min = min(range(len(vl)), key=lambda i: vl[i] if vl[i] is not None
                    else 1e18)
        last = vl_ok[-1]
        tl_ok = [v for v in tl if v is not None]
        if last > 1.15 * vl[k_min] and k_min < n - 3 and tl_ok and \
                tl_ok[-1] < tl_ok[min(k_min, len(tl_ok) - 1)]:
            fb.append(("warn", f"Starts to memorise after epoch "
                       f"{k_min + 1}",
                       "The validation loss rises again while the training "
                       "loss keeps falling: the model learns the generated "
                       "pictures by heart. The BEST epoch is kept, so the "
                       "model is fine - but more and more varied pictures, "
                       "or a smaller model, would let it learn longer."))
    elif len(m) >= 10 and best is not None and best_ep < 0.7 * n and \
            m[-1] < best - 0.05:
        fb.append(("warn", f"Score fell after epoch {best_ep}",
                   "The best epoch is kept, but later epochs got worse - a "
                   "sign of memorising. More varied pictures help."))
    # 4. still improving / plateau
    if len(m) >= 5 and best is not None:
        tail = m[-max(3, n // 10):]
        rising = tail[-1] > tail[0] + 0.01 and best_ep >= n - max(2, n // 10)
        if rising and not stopped and (planned is None or n >= planned):
            fb.append(("info", "Still improving at the end",
                       f"The score was still rising in the last epochs. "
                       f"Training longer (e.g. {int(n * 1.5)} epochs) "
                       "should give a bit more."))
        elif best_ep and best_ep < 0.4 * n and n >= 15:
            fb.append(("info", f"Best already at epoch {best_ep} of {n}",
                       "Nothing improved afterwards - fewer epochs would "
                       "have given the same model faster (training stops "
                       "by itself after 'patience' epochs without "
                       "improvement)."))
    # 5. unstable training
    tlv = [v for v in tl if v is not None]
    if len(tlv) >= 4:
        jumps = sum(1 for a, b in zip(tlv, tlv[1:]) if b > 2.5 * a and a > 0)
        if jumps:
            fb.append(("warn", "Unstable training",
                       "The training loss jumped up during training. A "
                       "smaller learning rate (lr0) or a bigger batch makes "
                       "it steadier."))
    if stopped:
        fb.append(("info", f"Stopped by you after {n} epoch(s)",
                   "The best epoch so far was checked and saved."))
    return fb


def summary_rows(final, test, task):
    """[(name, generated value, real value)] for a small table."""
    rows = []
    names = [("mAP50", "Found (mAP50)"), ("mAP50-95", "Fit of boxes "
                                                      "(mAP50-95)"),
             ("precision", "Finds that are real (precision)"),
             ("recall", "Parts found (recall)")]
    if task == "segment":
        names.insert(2, ("mask_mAP50-95", "Fit of outlines (mask "
                                          "mAP50-95)"))
    for k, label in names:
        a = (final or {}).get(k)
        b = (test or {}).get(k)
        if a is None and b is None:
            continue
        rows.append((label, a, b))
    return rows
