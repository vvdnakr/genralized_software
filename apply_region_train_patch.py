"""
apply_region_train_patch.py  -  Part Train: changed areas + "Start from".

    python apply_region_train_patch.py            (next to ui_pyqt6_improved.py)
    python apply_region_train_patch.py --check    (only says what would change)

Changes 9 files in part_train/ (63 changes); the main program is not touched.
All or nothing: when one place does not fit, no file is changed.  A backup
<file>.bak_region is written once.  Running it again changes nothing.

Needs in part_train/:  region_fit.py  region_dialog.py  start_from.py
"""
import ast
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_FILES = ("region_fit.py", "region_dialog.py", "start_from.py")

FILES = [
    ('project.py', [
        ((
         '            s["objects"] = keep\n'),
         (
         '            s["objects"] = keep\n'
         '            og = s.get("orig")            # marks kept for area changes\n'
         '            if og:\n'
         '                for o in og["objects"]:\n'
         '                    if o["cls"] == idx:\n'
         '                        self._rm(self.path(o["mask"]))\n'
         '                og["objects"] = [\n'
         '                    dict(o, cls=o["cls"] - (o["cls"] > idx))\n'
         '                    for o in og["objects"] if o["cls"] != idx]\n')),
        ((
         '        self._rm(self.path(s["file"]))\n'),
         (
         '        self._rm(self.path(s["file"]))\n'
         '        self._drop_original(s)\n')),
        ((
         '            self.data["region_size"] = None\n'),
         (
         '            self.data["region_size"] = None\n'
         '            self.data["region_rect"] = None\n')),
        ((
         '        """objects = [(cls, mask uint8 0/255)] - replaces what was marked."""\n'
         '        s = self.shot(sid)\n'
         '        for o in s["objects"]:\n'),
         (
         '        """objects = [(cls, mask uint8 0/255)] - replaces what was marked."""\n'
         '        s = self.shot(sid)\n'
         '        objects = [(int(c), (np.asarray(m) > 127).astype(np.uint8) * 255)\n'
         '                   for c, m in objects]\n'
         '        have = self.objects_of(sid)\n'
         '        if len(have) == len(objects) == len(s["objects"]) and all(\n'
         '                a[0] == b[0] and np.array_equal(a[1], b[1])\n'
         '                for a, b in zip(have, objects)):\n'
         '            return                         # only looked at, not changed\n'
         '        if s.get("orig"):\n'
         '            s["orig"]["edited"] = True\n'
         '        for o in s["objects"]:\n')),
        ((
         '                self._rm(self.path(b["file"]))\n'),
         (
         '                self._rm(self.path(b["file"]))\n'
         '                self._drop_original(b)\n')),
        ((
         '        return not probs, probs\n'
         '\n'
         '    # ----------------------------------------------------------- generated\n'),
         (
         '        return not probs, probs\n'
         '\n'
         '    def new_shots(self):\n'
         '        """Marked source shots taken after the last pictures were made."""\n'
         '        try:\n'
         '            t = os.path.getmtime(self.path("generated", "index.json"))\n'
         '        except OSError:\n'
         '            return []\n'
         '        last = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))\n'
         '        return [s["id"] for s in self.source_shots()\n'
         '                if s["objects"] and str(s.get("time", "")) > last]\n'
         '\n'
         '    # ----------------------------------------------------------- generated\n')),
        ((
         '    # ------------------------------------------------------------- helpers\n'),
         (
         '    # ------------------------------------------------------------- helpers\n'
         '    def _drop_original(self, item):\n'
         '        """Forget the picture kept for area changes (region_fit.py)."""\n'
         '        og = item.pop("orig", None)\n'
         '        if og:\n'
         '            for f in [og["file"]] + [o["mask"] for o in og["objects"]]:\n'
         '                self._rm(self.path(f))\n'
         '\n'))]),
    ('export.py', [
        ((
         '    n_test = int(round(test_gen * len(gen)))\n'),
         (
         '    n_test = int(round(test_gen * len(gen)))\n'
         '    # pictures were added: the ones already used for checking keep checking,\n'
         '    # so a training that goes on from an earlier model is not checked on\n'
         '    # pictures that model has learned from\n'
         '    try:\n'
         '        with open(project.path("dataset", "split.json")) as f:\n'
         '            was = json.load(f)\n'
         '        old_val, old_tr = set(was.get("val", [])), set(was.get("train", []))\n'
         '        gen.sort(key=lambda k: 0 if k in old_val else 2 if k in old_tr\n'
         '                 else 1)\n'
         '    except (OSError, ValueError, AttributeError):\n'
         '        pass\n'))]),
    ('synth.py', [
        ((
         '            self.by_cls.setdefault(it.cls, []).append(it)\n'),
         (
         '            self.by_cls.setdefault(it.cls, []).append(it)\n'
         '        if self.g.get("layout") == "loose":\n'
         '            # parts cut by the edge when the area was made smaller are not\n'
         '            # pasted as whole parts (as long as there are whole ones)\n'
         '            cut = {(s["id"], k) for s in project.shots\n'
         '                   for k, o in enumerate(s["objects"]) if o.get("cut")}\n'
         '            for c, its in self.by_cls.items():\n'
         '                whole = [i for i in its if (i.sid, i.idx) not in cut]\n'
         '                self.by_cls[c] = whole or its\n')),
        ((
         'def generate(project, count=None, progress=None, stop=None, log=None,\n'
         '             append=False, workers=None):\n'),
         (
         'def generate(project, count=None, progress=None, stop=None, log=None,\n'
         '             append=False, workers=None, focus=None):\n')),
        ((
         '    `count` (after deleting some) instead of starting again.\n'),
         (
         '    `count` (after deleting some) instead of starting again.\n'
         '    focus: ids of new shots whose parts are used first.\n')),
        ((
         '    gen = Generator(project, log)\n'),
         (
         '    gen = Generator(project, log)\n'
         '    if focus:\n'
         '        for it in gen.data["instances"]:\n'
         '            if it.sid not in focus:\n'
         '                gen.use[id(it)] = 3\n'))]),
    ('infer.py', [
        ((
         '        r.note = note\n'),
         (
         '        r.note = note\n'
         '        _any_size(r, area_dir)       # predict() for any size of the area\n')),
        ((
         '            used.add(j)\n'
         '    return out\n'
         '\n'),
         (
         '            used.add(j)\n'
         '    return out\n'
         '\n'
         '\n'
         'def _shift(found, ox, oy, W, H):\n'
         '    """Finds on the padded picture -> pixels of the area."""\n'
         '    out = []\n'
         '    for c, s, x1, y1, x2, y2, poly, ang in found:\n'
         '        x1, x2 = max(0.0, x1 - ox), min(float(W), x2 - ox)\n'
         '        y1, y2 = max(0.0, y1 - oy), min(float(H), y2 - oy)\n'
         '        if x2 - x1 < 1 or y2 - y1 < 1:\n'
         '            continue\n'
         '        if poly is not None:\n'
         '            poly = [[min(float(W), max(0.0, px - ox)),\n'
         '                     min(float(H), max(0.0, py - oy))] for px, py in poly]\n'
         '        out.append((c, s, x1, y1, x2, y2, poly, ang))\n'
         '    return out\n'
         '\n'
         '\n'
         'def _padded(image, cw, ch):\n'
         '    H, W = image.shape[:2]\n'
         '    ox, oy = (cw - W) // 2, (ch - H) // 2\n'
         '    return cv2.copyMakeBorder(image, oy, ch - H - oy, ox, cw - W - ox,\n'
         '                              cv2.BORDER_CONSTANT,\n'
         '                              value=(114, 114, 114)), ox, oy\n'
         '\n'
         '\n'
         'def _any_size(run, area_dir):\n'
         '    """From now on run.predict() takes an area of any size.  Done where the\n'
         '    model is loaded, so it works wherever it is called from."""\n'
         '    rt = (run.info or {}).get("runtime") or {}\n'
         '    # original weights: the input size can follow the area size\n'
         '    run.original = rt.get("variant", "pt") == "pt" or bool(run.note)\n'
         '    run.mdir = model_dir(area_dir)\n'
         '    run.net_predict = run.predict\n'
         '    run.predict = lambda image, conf: predict_any_size(run, image, conf)\n'
         '    return run\n'
         '\n'
         '\n'
         'def predict_any_size(run, image, conf):\n'
         '    """run.predict() for an area that may have another size than the one the\n'
         '    model was trained with.  Every network scales the picture to its own\n'
         '    input size, so without this the parts would look bigger or smaller to\n'
         '    it than the parts it learned."""\n'
         '    info = run.info\n'
         '    H, W = image.shape[:2]\n'
         '    rs = info.get("region_size")\n'
         '    zoom = float(info.get("zoom") or 1.0)       # camera zoom changed since\n'
         '    if not rs or (int(rs[0]) == W and int(rs[1]) == H and\n'
         '                  abs(zoom - 1.0) < 0.01):\n'
         '        return run.net_predict(image, conf)\n'
         '    tw, th = float(rs[0]) * zoom, float(rs[1]) * zoom\n'
         '    if abs(tw - W) < 1 and abs(th - H) < 1:\n'
         '        return run.net_predict(image, conf)\n'
         '    backend = info.get("backend", "ultralytics")\n'
         '    S = float(info.get("imgsz") or 640)\n'
         '    square = str(info.get("family", "")).startswith("RT-DETR")\n'
         '    # 1. smaller area: grey border up to the size it was trained with\n'
         '    if W <= tw and H <= th:\n'
         '        im, ox, oy = _padded(image, int(round(tw)), int(round(th)))\n'
         '        return _shift(run.net_predict(im, conf), ox, oy, W, H)\n'
         '    # 2. bigger area: a bigger network input (original weights can do that)\n'
         '    m, net = run, run.net_predict\n'
         '    if backend in ("ultralytics", "torchvision") and not square and \\\n'
         '            not getattr(run, "original", True):\n'
         '        m = getattr(run, "_orig", None)\n'
         '        if m is None:\n'
         '            from .runtimes import make_runner\n'
         '            m = run._orig = make_runner(info, run.mdir, None)\n'
         '            print("Part Train: the area is bigger than the one the faster "\n'
         '                  "version was built for - using the original weights "\n'
         '                  "(slower). Train again and build it again in step 8.")\n'
         '        net = m.predict\n'
         '    k = S / max(tw, th)                          # network px per area px\n'
         '    if backend == "ultralytics" and not square:\n'
         '        size = max(32, int(np.ceil(max(W, H) * k / 32.0 - 1e-6)) * 32)\n'
         '        side = max(max(W, H), int(round(size / k)))\n'
         '        im, ox, oy = _padded(image, side if W >= H else W,\n'
         '                             side if H > W else H)\n'
         '        was, m.imgsz = m.imgsz, size\n'
         '        try:\n'
         '            return _shift(net(im, conf), ox, oy, W, H)\n'
         '        finally:\n'
         '            m.imgsz = was\n'
         '    tr = getattr(getattr(m, "m", None), "transform", None)\n'
         '    if backend == "torchvision" and tr is not None and \\\n'
         '            getattr(tr, "fixed_size", None) is None:\n'
         '        was = tr.min_size, tr.max_size\n'
         '        tr.min_size = (max(16, int(round(min(W, H) * k))),)\n'
         '        tr.max_size = max(16, int(np.ceil(max(W, H) * k)))\n'
         '        try:\n'
         '            return net(image, conf)\n'
         '        finally:\n'
         '            tr.min_size, tr.max_size = was\n'
         '    # 3. networks with one fixed input (RF-DETR, RT-DETR, SSDlite): keep the\n'
         '    #    trained shape at least; the parts look smaller until trained again\n'
         '    f = max(W / tw, H / th)\n'
         '    im, ox, oy = _padded(image, max(W, int(round(tw * f))),\n'
         '                         max(H, int(round(th * f))))\n'
         '    return _shift(net(im, conf), ox, oy, W, H)\n'
         '\n'))]),
    ('train_worker.py', [
        ((
         '        self.s = dict(self.d.get("settings") or {})\n'),
         (
         '        self.s = dict(self.d.get("settings") or {})\n'
         '        # "Start from" a trained model: {"path", "label", "classes", ...}\n'
         '        self.start = self.d.get("start") or None\n'
         '        if self.start and not os.path.isfile(self.start["path"]):\n'
         '            raise RuntimeError("the model to start from is missing: "\n'
         '                               + self.start["path"])\n'
         '        if self.start and self.start.get("model_id") != self.d["model_id"]:\n'
         '            raise RuntimeError("the model to start from is of another kind "\n'
         '                               f"than {self.model[\'name\']}")\n')),
        ((
         '            {s["id"] for s in p.shots}\n'
         '        if any(k not in names for v in split.values() for k in v):\n'
         '            split = None                       # pictures changed\n'),
         (
         '            {s["id"] for s in p.shots}\n'
         '        need = {it["name"] for it in p.generated()} | \\\n'
         '            {s["id"] for s in p.test_shots()}\n'
         '        if p.data["gen"].get("keep_real", True):\n'
         '            need |= {s["id"] for s in p.source_shots() if s["objects"]}\n'
         '        have = {k for v in split.values() for k in v}\n'
         '        if have - names or need - have:\n'
         '            split = None                       # pictures changed or added\n')),
        ((
         '\n'
         '\n'
         '# ========================================================== ultralytics\n'),
         (
         '\n'
         '\n'
         'def _same_parts(job, p):\n'
         '    return bool(job.start) and \\\n'
         '        list(job.start.get("classes") or []) == list(p.classes)\n'
         '\n'
         '\n'
         'def _base_score(job, p, split, run):\n'
         '    """How good is the model we start from on the pictures of now?\n'
         '    run(split name) -> metrics.  Only when its part names are the same."""\n'
         '    if not _same_parts(job, p):\n'
         '        return\n'
         '    part = "test" if split.get("test") else "val"\n'
         '    if not split.get(part):\n'
         '        return\n'
         '    try:\n'
         '        mt = run(part)\n'
         '        emit("base", part=part, n=len(split[part]), metrics={\n'
         '            k: mt.get(k) for k in ("precision", "recall", "mAP50",\n'
         '                                   "mAP50-95", "mask_mAP50",\n'
         '                                   "mask_mAP50-95")})\n'
         '    except Exception as e:                          # noqa: BLE001\n'
         '        log(f"The start model could not be checked first: {e}", "warn")\n'
         '\n'
         '\n'
         'def _ultra_metrics(rd):\n'
         '    return {"precision": rd.get("metrics/precision(B)"),\n'
         '            "recall": rd.get("metrics/recall(B)"),\n'
         '            "mAP50": rd.get("metrics/mAP50(B)"),\n'
         '            "mAP50-95": rd.get("metrics/mAP50-95(B)"),\n'
         '            "mask_mAP50": rd.get("metrics/mAP50(M)"),\n'
         '            "mask_mAP50-95": rd.get("metrics/mAP50-95(M)")}\n'
         '\n'
         '\n'
         '# ========================================================== ultralytics\n')),
        ((
         '    g = p.data["gen"]\n'
         '    w = m["weights"]\n'),
         (
         '    g = p.data["gen"]\n'
         '    w = job.start["path"] if job.start else m["weights"]\n')),
        ((
         '        args["optimizer"] = s["optimizer"]\n'),
         (
         '        args["optimizer"] = s["optimizer"]\n'
         '    if job.start:\n'
         '        # going on from a trained model: small steps, or it forgets what it\n'
         '        # knows ("auto" would choose big ones and ignore lr0)\n'
         '        args.setdefault("optimizer", "AdamW")\n'
         '        args.setdefault("lr0", 0.0005)\n'
         '        args.update(warmup_epochs=1.0, warmup_bias_lr=0.0)\n'
         '        log(f"Going on from: {job.start.get(\'label\', w)}")\n'
         '\n'
         '        def run_base(part):\n'
         '            r = (RTDETR if m["family"] == "RT-DETR" else YOLO)(w).val(\n'
         '                data=info["yaml"], split=part, imgsz=args["imgsz"], batch=1,\n'
         '                device=args["device"], plots=False, project=job.run_dir,\n'
         '                name="start_model", exist_ok=True, verbose=False)\n'
         '            return _ultra_metrics(r.results_dict)\n'
         '        _base_score(job, p, split, run_base)\n')),
        ((
         '\n'
         '\n'
         'class _CocoSet:\n'),
         (
         '\n'
         '\n'
         'def _tv_freeze_norm(module):\n'
         '    """BatchNorm -> frozen, as in torchvision\'s own pretrained models: with\n'
         '    2-4 pictures per batch the statistics would get worse."""\n'
         '    import torch\n'
         '    from torchvision.ops import FrozenBatchNorm2d\n'
         '    for name, ch in module.named_children():\n'
         '        if isinstance(ch, torch.nn.BatchNorm2d):\n'
         '            f = FrozenBatchNorm2d(ch.num_features, eps=ch.eps)\n'
         '            for k in ("weight", "bias", "running_mean", "running_var"):\n'
         '                getattr(f, k).copy_(getattr(ch, k).detach())\n'
         '            setattr(module, name, f)\n'
         '        else:\n'
         '            _tv_freeze_norm(ch)\n'
         '\n'
         '\n'
         'def _tv_start(job, n_cls, min_size, max_size):\n'
         '    """The network with the weights of the trained model we start from.\n'
         '    Layers that depend on the number of parts start new when it changed."""\n'
         '    import torch\n'
         '    mid = job.model["id"]\n'
         '    ck = torch.load(job.start["path"], map_location="cpu",\n'
         '                    weights_only=False)\n'
         '    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck\n'
         '    # no download needed: every weight comes from the start model\n'
         '    model = _tv_build_plain(mid, n_cls, min_size, max_size)\n'
         '    mine = model.state_dict()\n'
         '    same = {k: v for k, v in sd.items()\n'
         '            if k in mine and mine[k].shape == v.shape}\n'
         '    model.load_state_dict(same, strict=False)\n'
         '    if mid in ("tv-fcos", "tv-frcnn-mbv3", "tv-frcnn-mbv3-320"):\n'
         '        _tv_freeze_norm(model.backbone)\n'
         '    new = [k for k, v in mine.items() if k not in same\n'
         '           and not k.endswith("num_batches_tracked")]\n'
         '    log(f"Going on from: {job.start.get(\'label\', job.start[\'path\'])}"\n'
         '        + (f" ({len(new)} layer(s) for the part names start new)"\n'
         '           if new else ""))\n'
         '    return model\n'
         '\n'
         '\n'
         'class _CocoSet:\n')),
        ((
         '    min_size, max_size = max(32, int(min(W, H) * k)), imgsz\n'
         '    model = _tv_build(m["id"], n_cls, min_size, max_size).to(device)\n'),
         (
         '    min_size, max_size = max(32, int(min(W, H) * k)), imgsz\n'
         '    model = (_tv_start(job, n_cls, min_size, max_size) if job.start else\n'
         '             _tv_build(m["id"], n_cls, min_size, max_size)).to(device)\n')),
        ((
         '    params = [q for q in model.parameters() if q.requires_grad]\n'
         '    lr0 = float(s.get("lr0") or 0.01 * bs / 16)\n'),
         (
         '    params = [q for q in model.parameters() if q.requires_grad]\n'
         '    # going on from a trained model: smaller steps, so it does not forget\n'
         '    lr0 = float(s.get("lr0") or (0.003 if job.start else 0.01) * bs / 16)\n'
         '    if job.start:\n'
         '        _base_score(job, p, split, lambda part: _tv_eval(\n'
         '            model, te if part == "test" else va, device, masks))\n')),
        ((
         '                         f"{m[\'weights\']}.pth")\n'
         '    if os.environ.get("PT_NO_PRETRAIN") == "1":       # tests only\n'),
         (
         '                         f"{m[\'weights\']}.pth")\n'
         '    if job.start:                          # go on from a trained model\n'
         '        log(f"Going on from: {job.start.get(\'label\', job.start[\'path\'])}")\n'
         '        if split.get("test"):\n'
         '            _base_score(job, p, split, lambda part: _rfdetr_test(\n'
         '                job.start["path"], m, p, info))\n'
         '        model = cls(pretrain_weights=job.start["path"])\n'
         '    elif os.environ.get("PT_NO_PRETRAIN") == "1":       # tests only\n')),
        ((
         'def main(path):\n'
         '    job = Job(path)\n'
         '    try:\n'
         '        if os.path.isfile(job.stop_file):\n'),
         (
         'def main(path):\n'
         '    try:\n'
         '        job = Job(path)\n'
         '        if os.path.isfile(job.stop_file):\n'))]),
    ('kaggle_cloud.py', [
        ((
         '\n'
         'def build_tools(model, dest, log=print):\n'),
         (
         '\n'
         'def build_tools(model, dest, log=print, start=None):\n')),
        ((
         '        shutil.rmtree(os.path.join(dest, "_dl"), ignore_errors=True)\n'),
         (
         '        shutil.rmtree(os.path.join(dest, "_dl"), ignore_errors=True)\n'
         '    if start:                 # the trained model the training starts from\n'
         '        shutil.copy2(start["path"], os.path.join(dest, "weights",\n'
         '                                                 start["cloud"]))\n'
         '        got.append(f"start model: {start[\'cloud\']}")\n')),
        ((
         '    j = {k: job[k] for k in ("model_id", "settings")}\n'),
         (
         '    j = {k: job[k] for k in ("model_id", "settings")}\n'
         '    if job.get("start"):                 # brought along in the offline kit\n'
         '        j["start"] = dict(job["start"], path="models/part_train_weights/"\n'
         '                          + job["start"]["cloud"])\n'))]),
    ('kaggle_worker.py', [
        ((
         '             "pretrained weights)…")\n'
         '        got = kc.build_tools(job.model, build, log=lambda t: log(t, "warn"))\n'),
         (
         '             "pretrained weights)…")\n'
         '        got = kc.build_tools(job.model, build, log=lambda t: log(t, "warn"),\n'
         '                             start=job.start)\n')),
        ((
         '                             "tools_digest", "offline kit")\n'
         '    except Exception as e:                              # noqa: BLE001\n'
         '        log(f"Offline kit not uploaded ({kc.friendly(str(e))}) - the "\n'),
         (
         '                             "tools_digest", "offline kit")\n'
         '    except Exception as e:                              # noqa: BLE001\n'
         '        if job.start:          # without it there is nothing to go on from\n'
         '            raise RuntimeError("the model to start from could not be "\n'
         '                               "uploaded to Kaggle: "\n'
         '                               + kc.friendly(str(e))) from None\n'
         '        log(f"Offline kit not uploaded ({kc.friendly(str(e))}) - the "\n')),
        ((
         '             counts={}, hardware=["Kaggle"], settings=job.s, data_dir="")\n'
         '    else:\n'
         '        emit("stage", text="Preparing the data (labels for this model)…")\n'),
         (
         '             counts={}, hardware=["Kaggle"], settings=job.s, data_dir="")\n'
         '    else:\n'
         '        if job.start:\n'
         '            from part_train.start_from import cloud_name\n'
         '            job.start["cloud"] = cloud_name(job.start["path"])\n'
         '        emit("stage", text="Preparing the data (labels for this model)…")\n'))]),
    ('wizard.py', [
        ((
         'from .gen_panel import SettingsPanel\n'),
         (
         'from .gen_panel import SettingsPanel\n'
         'from . import region_fit\n')),
        ((
         '            QTimer.singleShot(0, self.fit_to_screen)\n'),
         (
         '            QTimer.singleShot(0, self.fit_to_screen)\n'
         '            QTimer.singleShot(300, self._area_check)\n'
         '\n'
         '    # ------------------------------------------- the area was drawn again\n'
         '    def _area_rect(self):\n'
         '        """[x, y, w, h] of the area in the camera picture (the scene\n'
         '        builder knows it); None for nested areas - they move with their\n'
         '        outer object, so their place says nothing."""\n'
         '        par = self.parentWidget()\n'
         '        reg = getattr(par, "reg", None)\n'
         '        if getattr(par, "inside", None) or not isinstance(\n'
         '                reg, (tuple, list)) or len(reg) != 4:\n'
         '            return None\n'
         '        return [int(v) for v in reg]\n'
         '\n'
         '    def _area_check(self, live=None):\n'
         '        """The area is not the one the shots were taken with -> offer to fit\n'
         '        them.  True = shots and area belong together now."""\n'
         '        rect = self._area_rect()\n'
         '        if live is None and self._region is not None:\n'
         '            live = self._region()\n'
         '        size = ((live.shape[1], live.shape[0]) if live is not None else\n'
         '                tuple(rect[2:]) if rect else None)\n'
         '        if size is None:\n'
         '            return True                           # nothing to compare with\n'
         '        if rect and tuple(rect[2:]) != tuple(size):\n'
         '            rect = None\n'
         '        why = region_fit.change(self.p, size, rect)\n'
         '        if why is None:\n'
         '            if rect and self.p.data.get("region_size") and \\\n'
         '                    not self.p.data.get("region_rect"):\n'
         '                self.p.data["region_rect"] = rect\n'
         '                self.p.save()\n'
         '            return True\n'
         '        if self._gen_running() or self.train_page.running() or \\\n'
         '                self.deploy_page.running():\n'
         '            return False\n'
         '        if self.stack.currentIndex() == 2:\n'
         '            self._save_marks()\n'
         '        from .region_dialog import RegionDialog, FIT, AGAIN\n'
         '        from .project import as_bgr\n'
         '        dlg = RegionDialog(self, self.p, size, rect, as_bgr(live), why, btn,\n'
         '                           hint, title, QSS)\n'
         '        dlg.exec()\n'
         '        if dlg.answer == FIT:\n'
         '            self._area_new()\n'
         '            say(self, "info", "Shots fitted to the new area",\n'
         '                region_fit.report_text(dlg.report))\n'
         '            return True\n'
         '        if dlg.answer == AGAIN and ask(\n'
         '                self, "Delete all shots?", f"{len(self.p.shots)} shot(s), "\n'
         '                f"{len(self.p.backgrounds)} empty-station picture(s) and the "\n'
         '                "generated pictures are deleted.", yes="Delete", no="Keep"):\n'
         '            for s in list(self.p.shots):\n'
         '                self.p.remove_shot(s["id"])\n'
         '            for b in list(self.p.backgrounds):\n'
         '                self.p.remove_background(b["id"])\n'
         '            self.p.data["region_size"] = None\n'
         '            self.p.data["region_rect"] = None\n'
         '            self.p.clear_generated()\n'
         '            self.p.save()\n'
         '            self._area_new()\n'
         '            return True\n'
         '        self._set_status("The shots do not belong to the area as it is now. "\n'
         '                         "\'Take shot\' asks again.", C_WARN)\n'
         '        return False\n'
         '\n'
         '    def _area_new(self):\n'
         '        """Shots changed on disk: forget what is shown, open a fitting\n'
         '        step."""\n'
         '        self._mark_sid = None\n'
         '        self._thumbs.clear()\n'
         '        k = self.stack.currentIndex()\n'
         '        self.go(min(k, max(1, self._first_open_step())))\n')),
        ((
         '                "picture right now.")\n'
         '            return\n'
         '        if self._too_similar(img) and not ask(\n'),
         (
         '                "picture right now.")\n'
         '            return\n'
         '        if not self._area_check(img):\n'
         '            return\n'
         '        if self._too_similar(img) and not ask(\n')),
        ((
         '        except ValueError as e:\n'
         '            if ask(self, "The area size changed",\n'
         '                   f"{e}\\n\\nDelete all shots and start again with the new "\n'
         '                   "area?", yes="Start again", no="Cancel"):\n'
         '                for s in list(self.p.shots):\n'
         '                    self.p.remove_shot(s["id"])\n'
         '                for b in list(self.p.backgrounds):\n'
         '                    self.p.remove_background(b["id"])\n'
         '                self.p.data["region_size"] = None\n'
         '                self.p.clear_generated()\n'
         '                self.p.add_shot(img, role)\n'
         '            else:\n'
         '                return\n'),
         (
         '        except ValueError as e:\n'
         '            say(self, "warn", "Shot not added", str(e))\n'
         '            return\n'
         '        if not self.p.data.get("region_rect") and self._area_rect():\n'
         '            self.p.data["region_rect"] = self._area_rect()\n'
         '            self.p.save()\n')),
        ((
         '            say(self, "error", "No camera picture")\n'
         '            return\n'
         '        self.p.add_background(img)\n'),
         (
         '            say(self, "error", "No camera picture")\n'
         '            return\n'
         '        if not self._area_check(img):\n'
         '            return\n'
         '        self.p.add_background(img)\n')),
        ((
         '                                "ones until the number is reached")\n'),
         (
         '                                "ones until the number is reached")\n'
         '        self.btn_gen_new = btn("Add pictures for the new shots",\n'
         '                               self._gen_new, C_ACCENT,\n'
         '                               "Keeps all pictures and makes more, using the "\n'
         '                               "parts of the new shots first")\n')),
        ((
         '        col.addLayout(self._row([self.btn_gen, self.btn_gen_more,\n'
         '                                 self.btn_gen_stop]))\n'),
         (
         '        col.addLayout(self._row([self.btn_gen, self.btn_gen_more,\n'
         '                                 self.btn_gen_new, self.btn_gen_stop]))\n')),
        ((
         '        self.btn_gen_more.setEnabled(not run and bool(self.p.generated()))\n'),
         (
         '        self.btn_gen_more.setEnabled(not run and bool(self.p.generated()))\n'
         '        new = [] if run else self.p.new_shots()\n'
         '        self.btn_gen_new.setVisible(bool(new))\n'
         '        self.btn_gen_new.setText(f"Add {self._n_for_new(new)} pictures for "\n'
         '                                 f"{len(new)} new shot(s)")\n')),
        ((
         '\n'
         '    def _gen_start(self, append=False):\n'),
         (
         '\n'
         '    def _n_for_new(self, new):\n'
         '        """As many pictures per new shot as the old shots have, 30 at\n'
         '        least."""\n'
         '        have = len(self.p.generated())\n'
         '        old = max(1, len(self.p.source_shots()) - len(new))\n'
         '        return int(max(30, min(have, round(have * len(new) / old))))\n'
         '\n'
         '    def _gen_new(self):\n'
         '        new = self.p.new_shots()\n'
         '        if new:\n'
         '            self.sp_count.setValue(len(self.p.generated())\n'
         '                                   + self._n_for_new(new))\n'
         '            self._gen_start(append=True, focus=new)\n'
         '\n'
         '    def _gen_start(self, append=False, focus=None):\n')),
        ((
         '                        d, t), stop=lambda: self._stop,\n'
         '                    log=self._bridge.log.emit, append=append)\n'),
         (
         '                        d, t), stop=lambda: self._stop,\n'
         '                    log=self._bridge.log.emit, append=append, focus=focus)\n')),
        ((
         '        return "Not started"\n'
         '    return (f"{len(p.classes)} part name(s), {len(p.source_shots())} shots, "\n'
         '            f"{len(p.test_shots())} test, {len(p.generated())} pictures")\n'),
         (
         '        return "Not started"\n'
         '    txt = (f"{len(p.classes)} part name(s), {len(p.source_shots())} shots, "\n'
         '           f"{len(p.test_shots())} test, {len(p.generated())} pictures")\n'
         '    from .infer import model_info\n'
         '    was = (model_info(area_dir) or {}).get("region_size")\n'
         '    now = p.data.get("region_size")\n'
         '    if was and now and list(was) != list(now):\n'
         '        txt += (f"  -  the model was trained with {was[0]}x{was[1]} px, the "\n'
         '                f"shots now have {now[0]}x{now[1]} px: train again")\n'
         '    return txt\n'))]),
    ('train_page.py', [
        ((
         '    QRadioButton, QButtonGroup, QTableWidget, QTableWidgetItem, QLineEdit,\n'
         '    QDialog)\n'),
         (
         '    QRadioButton, QButtonGroup, QTableWidget, QTableWidgetItem, QLineEdit,\n'
         '    QDialog, QFileDialog, QApplication)\n')),
        ((
         '\n'
         'from . import zoo, hardware, analysis\n'),
         (
         '\n'
         'from . import zoo, hardware, analysis, start_from\n')),
        ((
         '        self.model = None\n'),
         (
         '        self.model = None\n'
         '        self.src = None               # trained model to start from, or None\n'
         '        self.base = None              # its score before the training\n')),
        ((
         '        self.model = zoo.BY_ID[mid]\n'),
         (
         '        self.model = zoo.BY_ID[mid]\n'
         '        if self.src is not None and self.src["model_id"] != mid:\n'
         '            # another model kind cannot take these weights\n'
         '            self._set_src(None)\n')),
        ((
         '        w = QWidget()\n'
         '        v = QVBoxLayout(w)\n'
         '        gb = QGroupBox("This PC")\n'),
         (
         '        w = QWidget()\n'
         '        v = QVBoxLayout(w)\n'
         '        gb0 = QGroupBox("Start from")\n'
         '        g0 = QVBoxLayout(gb0)\n'
         '        self.cmb_src = QComboBox()\n'
         '        self.cmb_src.setSizeAdjustPolicy(\n'
         '            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)\n'
         '        self.cmb_src.setMinimumContentsLength(20)\n'
         '        self.cmb_src.setToolTip(\n'
         '            "General: learns your parts from the beginning.  A trained "\n'
         '            "model: goes on from what it already knows - for more pictures, "\n'
         '            "a changed area or a similar part. Much faster.")\n'
         '        self.cmb_src.activated.connect(self._src_picked)\n'
         '        g0.addWidget(self.cmb_src)\n'
         '        self.lbl_src = self._hint("")\n'
         '        g0.addWidget(self.lbl_src)\n'
         '        v.addWidget(gb0)\n'
         '        gb = QGroupBox("This PC")\n')),
        ((
         '        v.addStretch()\n'
         '        return w\n'
         '\n'),
         (
         '        v.addStretch()\n'
         '        return w\n'
         '\n'
         '    # -------------------------------------------------------- start from\n'
         '    def _fill_src(self):\n'
         '        """The list of trained models that can be gone on from."""\n'
         '        c = self.cmb_src\n'
         '        c.blockSignals(True)\n'
         '        c.clear()\n'
         '        c.addItem("General pretrained model (from the beginning)", None)\n'
         '        try:\n'
         '            groups = start_from.sources(self.p)\n'
         '        except OSError:\n'
         '            groups = []\n'
         '        n = 0\n'
         '        for _title, items in groups:\n'
         '            if items:\n'
         '                c.insertSeparator(c.count())\n'
         '            for s in items:\n'
         '                c.addItem(s["label"], s)\n'
         '                c.setItemData(c.count() - 1, s["label"],\n'
         '                              Qt.ItemDataRole.ToolTipRole)\n'
         '                n += 1\n'
         '        c.insertSeparator(c.count())\n'
         '        c.addItem("Open a model file…", "file")\n'
         '        c.setItemData(c.count() - 1, "A trained .pt / .pth file. Open only "\n'
         '                      "files you trust: model files can contain program "\n'
         '                      "code.", Qt.ItemDataRole.ToolTipRole)\n'
         '        i = 0\n'
         '        if self.src is not None:\n'
         '            i = next((k for k in range(c.count())\n'
         '                      if isinstance(c.itemData(k), dict) and\n'
         '                      c.itemData(k)["path"] == self.src["path"]), -1)\n'
         '            if i < 0:                             # an opened file\n'
         '                if os.path.isfile(self.src["path"]):\n'
         '                    c.insertItem(1, self.src["label"], self.src)\n'
         '                    i = 1\n'
         '                else:\n'
         '                    self.src, i = None, 0\n'
         "            else:                    # newest facts (after 'Use this model')\n"
         '                self.src = c.itemData(i)\n'
         '        c.setCurrentIndex(i)\n'
         '        c.blockSignals(False)\n'
         '        self._n_src = n\n'
         '        self._show_src()\n'
         '\n'
         '    def _show_src(self):\n'
         '        if self.src is None:\n'
         '            n = getattr(self, "_n_src", 0)\n'
         '            self.lbl_src.setText(\n'
         '                "Added pictures or changed the area? Choose your trained "\n'
         '                "model here and it goes on from there." if n else\n'
         '                "No trained model here yet. After the first training you can "\n'
         '                "go on from it.")\n'
         '            return\n'
         '        t = [f"Goes on from {zoo.BY_ID[self.src[\'model_id\']][\'name\']}.",\n'
         '             start_from.parts_note(self.src, self.p.classes)]\n'
         '        rs, now = self.src.get("region_size"), self.p.data.get("region_size")\n'
         '        if rs and now and list(rs) != list(now):\n'
         '            t.append(f"It was trained with an area of {rs[0]}x{rs[1]} px; "\n'
         '                     f"now {now[0]}x{now[1]} px - the image size is set so "\n'
         '                     "the parts look as big as before.")\n'
         '        self.lbl_src.setText("  ".join(x for x in t if x))\n'
         '\n'
         '    def _set_src(self, src):\n'
         '        self.src = src\n'
         '        self._fill_src()\n'
         '\n'
         '    def _src_picked(self, i):\n'
         '        d = self.cmb_src.itemData(i)\n'
         '        if d == "file":\n'
         '            d = self._src_file()\n'
         '            if d is None:\n'
         '                self._fill_src()\n'
         '                return\n'
         '        self.src = d\n'
         '        self._fill_src()\n'
         '        if self.src is None:\n'
         '            self.auto()\n'
         '            return\n'
         '        m = zoo.BY_ID[self.src["model_id"]]       # same kind of model\n'
         '        self.model = m\n'
         '        j = self.cmb_task.findData(m["task"])\n'
         '        if j != self.cmb_task.currentIndex():\n'
         '            self.cmb_task.setCurrentIndex(j)      # fills the list\n'
         '        else:\n'
         '            self._fill_tree()\n'
         '        self.auto()\n'
         '\n'
         '    def _src_file(self):\n'
         '        fn, _ = QFileDialog.getOpenFileName(\n'
         '            self, "Trained model to start from", "",\n'
         '            "Trained models (*.pt *.pth)")\n'
         '        if not fn:\n'
         '            return None\n'
         '        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)\n'
         '        try:\n'
         '            return start_from.identify(fn, self.model)\n'
         '        except ValueError as e:\n'
         '            err = str(e)\n'
         '        finally:\n'
         '            QApplication.restoreOverrideCursor()\n'
         '        self._say(self, "warn", "This file cannot be used", err)\n'
         '        return None\n'
         '\n')),
        ((
         '        why = st.pop("why")\n'),
         (
         '        why = st.pop("why")\n'
         '        if self.src is not None:          # it knows a lot already\n'
         '            ep = max(20, st["epochs"] // 2)\n'
         '            st["minutes_guess"] *= ep / max(1, st["epochs"])\n'
         '            st["epochs"], st["patience"] = ep, max(10, ep // 4)\n'
         '            why["epochs"] = ("going on from a trained model needs fewer "\n'
         '                             "epochs")\n'
         '            size = start_from.image_size(\n'
         '                self.src, self.p, int(self.model.get("stride", 32)))\n'
         '            if size and not self.model.get("fixed_imgsz"):\n'
         '                st["imgsz"] = size\n'
         '                why["imgsz"] = ("shows the parts as big as the start model "\n'
         '                                "knows them")\n')),
        ((
         '                    self.sp_batch, self.sp_imgsz, self.sp_pat,\n'
         '                    self.sp_workers, self.sp_lr, self.chk_amp):\n'),
         (
         '                    self.sp_batch, self.sp_imgsz, self.sp_pat,\n'
         '                    self.sp_workers, self.sp_lr, self.chk_amp,\n'
         '                    self.cmb_src):\n')),
        ((
         '    def start(self):\n'),
         (
         '    def start(self):\n'
         '        if self.src is not None:       # an old result may be shown now\n'
         '            self.model = zoo.BY_ID[self.src["model_id"]]\n')),
        ((
         '            job["kaggle"] = kg\n'),
         (
         '            job["kaggle"] = kg\n'
         '        if self.src is not None:\n'
         '            try:\n'
         '                job["start"] = start_from.take_copy(self.src, self.run_dir)\n'
         '            except OSError as e:\n'
         '                shutil.rmtree(self.run_dir, ignore_errors=True)\n'
         '                self._say(self, "error", "The model to start from cannot be "\n'
         '                          "read", str(e))\n'
         '                self._set_src(None)\n'
         '                return\n')),
        ((
         '        self.history, self.events, self.test, self.final = [], [], None, None\n'),
         (
         '        self.history, self.events, self.test, self.final = [], [], None, None\n'
         '        self.base, self._job = None, job\n'
         '        self._run_area = {\n'
         '            "region_size": self.p.data.get("region_size"),\n'
         '            "part_scale": self.p.data.get("part_scale", 1.0),\n'
         '            "classes": list(self.p.classes)}\n')),
        ((
         '                      f"{analysis._pct(self.test.get(\'mAP50\'))}")\n'),
         (
         '                      f"{analysis._pct(self.test.get(\'mAP50\'))}")\n'
         '        elif ev == "base":\n'
         '            self.base = {k: e.get(k) for k in ("part", "n", "metrics")}\n'
         '            self._log("The start model before this training, on "\n'
         '                      + (f"the {e.get(\'n\')} real test shots"\n'
         '                         if e.get("part") == "test" else\n'
         '                         "the validation pictures") + ": found "\n'
         '                      f"{analysis._pct(e[\'metrics\'].get(\'mAP50\'))}")\n')),
        ((
         '        info = {"model_id": self.model["id"], "settings": self.settings(),\n'),
         (
         '        info = {"model_id": self.model["id"], "settings": self.settings(),\n'
         '                **getattr(self, "_run_area", {}), "base": self.base,\n'
         '                "start": ((getattr(self, "_job", None) or {}).get("start")\n'
         '                          or {}).get("label"),\n')),
        ((
         '        self._fill_runs()\n'),
         (
         '        self._fill_runs()\n'
         '        self._fill_src()\n')),
        ((
         '                               n_test=getattr(self, "_n_test", 0))\n'),
         (
         '                               n_test=getattr(self, "_n_test", 0))\n'
         '        final = self.final or (self.history[-1].get("metrics")\n'
         '                               if self.history else None)\n'
         '        b = self.base or {}\n'
         '        real = b.get("part") == "test"\n'
         '        vd = start_from.verdict(b.get("metrics"),\n'
         '                                self.test if real else final, b.get("n"),\n'
         '                                real)\n'
         '        if vd:\n'
         '            fb.insert(0, vd)\n')),
        ((
         '        self.fb_box.addStretch()\n'
         '        final = self.final or (self.history[-1].get("metrics")\n'
         '                               if self.history else None)\n'),
         (
         '        self.fb_box.addStretch()\n')),
        ((
         '        return None\n'
         '\n'
         '    def _use(self):\n'),
         (
         '        return None\n'
         '\n'
         '    def _run_info(self):\n'
         '        """run.json of the training shown now (it may be an old one, made\n'
         '        with another area size, image size or other part names)."""\n'
         '        try:\n'
         '            with open(os.path.join(self.run_dir, "run.json")) as f:\n'
         '                return json.load(f)\n'
         '        except (OSError, ValueError, TypeError):\n'
         '            return {}\n'
         '\n'
         '    def _use(self):\n')),
        ((
         '                "task": self.model["task"], "backend": self.model["backend"],\n'
         '                "name": self.model["name"], "classes": list(self.p.classes),\n'
         '                "imgsz": self.settings()["imgsz"] if not self.model.get(\n'),
         (
         '                "task": self.model["task"], "backend": self.model["backend"],\n'
         '                "name": self.model["name"], "classes":\n'
         '                (list(self.p.classes) if len(self.p.classes) == len(\n'
         '                    self._run_info().get("classes") or self.p.classes)\n'
         '                 else self._run_info()["classes"]),\n'
         '                "imgsz": (self._run_info().get("settings")\n'
         '                          or self.settings())["imgsz"] if not self.model.get(\n')),
        ((
         '                "run_dir": self.run_dir, "region_size":\n'
         '                self.p.data.get("region_size"),\n'),
         (
         '                "run_dir": self.run_dir, "region_size":\n'
         '                self._run_info().get("region_size")\n'
         '                or self.p.data.get("region_size"),\n'
         '                "part_scale": self._run_info().get("part_scale", 1.0),\n'
         '                "zoom": float(self.p.data.get("part_scale", 1.0))\n'
         '                / float(self._run_info().get("part_scale") or 1.0),\n')),
        ((
         '                              f"{os.path.basename(self.run_dir)}")\n'),
         (
         '                              f"{os.path.basename(self.run_dir)}")\n'
         '        self._fill_src()\n')),
        ((
         '        self.test, self.final = d.get("test"), d.get("final")\n'),
         (
         '        self.test, self.final = d.get("test"), d.get("final")\n'
         '        self.base = d.get("base")\n')),
        ((
         '    def enter(self):\n'),
         (
         '    def enter(self):\n'
         '        self._fill_src()\n'))])]


def main(argv):
    check = "--check" in argv
    base = next((a for a in argv[1:] if not a.startswith("--")), HERE)
    root = os.path.join(base, "part_train")
    for f in NEW_FILES:
        if not os.path.isfile(os.path.join(root, f)):
            print(f"MISSING part_train/{f} - copy it there first")
            return 1
    ready, bad = [], []
    for fname, edits in FILES:
        path = os.path.join(root, fname)
        if not os.path.isfile(path):
            bad.append(f"{fname}: file is missing")
            continue
        with open(path, encoding="utf-8") as f:
            src = f.read()
        todo = 0
        for k, (old, new) in enumerate(edits, 1):
            if new in src and (old in new or old not in src):
                continue                           # made already
            if src.count(old) != 1:
                bad.append(f"{fname}: place {k} found {src.count(old)} times")
                continue
            src = src.replace(old, new, 1)
            todo += 1
        try:
            compile(src, path, "exec")             # never write broken code
        except SyntaxError as e:
            bad.append(f"{fname}: {e}")
        ready.append((fname, path, src, todo, len(edits)))
    for fname, _p, src, _t, _n in ready:           # the hook needs area_dir
        if fname == "infer.py":
            ok = any("_any_size(r, area_dir)" in (ast.get_source_segment(
                src, fn) or "") and "area_dir" in [
                a.arg for a in fn.args.args] for fn in ast.walk(
                    ast.parse(src)) if isinstance(fn, ast.FunctionDef))
            if not ok:
                bad.append("infer.py: get_runner looks different")
    if bad:
        print("NOT PATCHED - nothing was changed:")
        for b in bad:
            print("   ", b)
        print("Your part_train folder is different from the one this patch "
              "was made for. Send these lines (and the file) back.")
        return 2
    for fname, path, src, todo, n in ready:
        print(f"part_train/{fname}: " + (
            "already done" if not todo else
            f"{todo} of {n} changes " + ("to do" if check else "made")))
        if check or not todo:
            continue
        bak = path + ".bak_region"
        if not os.path.exists(bak):
            shutil.copy2(path, bak)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(path + ".tmp", path)
    print("OK" + ("" if check else " - start the program again"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
