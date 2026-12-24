"""
train_worker.py  -  trains one model in its OWN process (the window never
freezes and Stop always works).

    python -m part_train.train_worker <job.json>

job.json: {"area_dir", "model_id", "settings": {...}, "run_dir"}
Progress goes to stdout as lines starting with "@@PT " + JSON:
    {"ev": "start", ...}            hardware, data set sizes
    {"ev": "batch", "epoch", "i", "n"}            (about once a second)
    {"ev": "epoch", "epoch", "epochs", "loss": {}, "val_loss": {},
     "metrics": {"precision", "recall", "mAP50", "mAP50-95",
                 "mask_mAP50", "mask_mAP50-95"}, "sec", "gpu_mem"}
    {"ev": "log", "level": "info|warn|error", "text"}
    {"ev": "test", "metrics": {...}}  on the REAL test shots
    {"ev": "done", "best", "last", "run_dir", "stopped", "epochs_done"}
    {"ev": "failed", "text"}
Everything else on stdout / stderr is the libraries' own output.

Stop: the UI creates <run_dir>/STOP.  The trainer stops after the current
batch, checks the model on the validation pictures and SAVES (best + last).
A hard stop (process killed) keeps the weights of the last finished epoch.
"""
import csv
import json
import os
import sys
import time
import traceback

MARK = "@@PT "


def emit(ev, **kw):
    kw["ev"] = ev
    kw["t"] = round(time.time(), 2)
    # leading newline: a library progress bar may have left the line open
    sys.stdout.write("\n" + MARK + json.dumps(kw, default=float) + "\n")
    sys.stdout.flush()


def parse(line):
    """The event in one output line, or None (marker may be mid-line, and
    the line may be wrapped / escaped by a log service such as Kaggle's)."""
    k = line.find(MARK)
    if k < 0:
        return None
    rest = line[k + len(MARK):]
    dec = json.JSONDecoder()
    for txt in (rest, rest.replace('\\"', '"')):
        try:
            obj = dec.raw_decode(txt.lstrip())[0]
            if isinstance(obj, dict) and "ev" in obj:
                return obj
        except ValueError:
            continue
    return None


def log(text, level="info"):
    emit("log", level=level, text=str(text))


class Job:
    def __init__(self, path):
        with open(path) as f:
            self.d = json.load(f)
        self.area_dir = self.d["area_dir"]
        self.run_dir = self.d["run_dir"]
        os.makedirs(self.run_dir, exist_ok=True)
        self.stop_file = os.path.join(self.run_dir, "STOP")
        from part_train.zoo import BY_ID
        self.model = BY_ID[self.d["model_id"]]
        self.s = dict(self.d.get("settings") or {})
        # "Start from" a trained model: {"path", "label", "classes", ...}
        self.start = self.d.get("start") or None
        if self.start and not os.path.isfile(self.start["path"]):
            raise RuntimeError("the model to start from is missing: "
                               + self.start["path"])
        if self.start and self.start.get("model_id") != self.d["model_id"]:
            raise RuntimeError("the model to start from is of another kind "
                               f"than {self.model['name']}")

    def stop_wanted(self):
        return os.path.isfile(self.stop_file)


def _prepared(job):
    """Data exported elsewhere (Kaggle): job "prepared" = {"dir": folder of
    the exported format, "split": {...}}.  Paths inside are rewritten to the
    folder they are in now."""
    from part_train.project import PartProject
    pr = job.d["prepared"]
    p = PartProject(job.area_dir)
    new = pr["dir"]
    with open(os.path.join(new, "export_info.json")) as f:
        info = json.load(f)
    old = info["dir"]
    info["dir"] = new
    if info.get("json"):
        info["json"] = {k: os.path.join(new, os.path.relpath(v, old))
                        for k, v in info["json"].items()}
    if info.get("yaml"):
        # the data folder may be read-only: a fresh data.yaml next to the run
        with open(os.path.join(new, "data.yaml")) as f:
            lines = [ln for ln in f.read().splitlines()
                     if not ln.startswith("path:")]
        y = os.path.join(os.path.dirname(os.path.abspath(job.run_dir)),
                         f"data_{info['format']}.yaml")
        with open(y, "w") as f:
            f.write("\n".join([f"path: {new}"] + lines) + "\n")
        info["yaml"] = y
    return p, pr["split"], info


def prepare_data(job):
    """Split + labels in the format this model needs."""
    from part_train.project import PartProject
    from part_train.export import export, make_split
    if job.d.get("prepared"):
        return _prepared(job)
    p = PartProject(job.area_dir)
    sp_file = p.path("dataset", "split.json")
    split = None
    if os.path.isfile(sp_file):
        with open(sp_file) as f:
            split = json.load(f)
        names = {it["name"] for it in p.generated()} | \
            {s["id"] for s in p.shots}
        need = {it["name"] for it in p.generated()} | \
            {s["id"] for s in p.test_shots()}
        if p.data["gen"].get("keep_real", True):
            need |= {s["id"] for s in p.source_shots() if s["objects"]}
        have = {k for v in split.values() for k in v}
        if have - names or need - have:
            split = None                       # pictures changed or added
    if split is None:
        split = make_split(p)
    info = export(p, job.model["fmt"], split)
    return p, split, info


def gpu_mem():
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.memory_reserved() / 1e9, 2)
    except Exception:                               # noqa: BLE001
        pass
    return None


def _same_parts(job, p):
    return bool(job.start) and \
        list(job.start.get("classes") or []) == list(p.classes)


def _base_score(job, p, split, run):
    """How good is the model we start from on the pictures of now?
    run(split name) -> metrics.  Only when its part names are the same."""
    if not _same_parts(job, p):
        return
    part = "test" if split.get("test") else "val"
    if not split.get(part):
        return
    try:
        mt = run(part)
        emit("base", part=part, n=len(split[part]), metrics={
            k: mt.get(k) for k in ("precision", "recall", "mAP50",
                                   "mAP50-95", "mask_mAP50",
                                   "mask_mAP50-95")})
    except Exception as e:                          # noqa: BLE001
        log(f"The start model could not be checked first: {e}", "warn")


def _ultra_metrics(rd):
    return {"precision": rd.get("metrics/precision(B)"),
            "recall": rd.get("metrics/recall(B)"),
            "mAP50": rd.get("metrics/mAP50(B)"),
            "mAP50-95": rd.get("metrics/mAP50-95(B)"),
            "mask_mAP50": rd.get("metrics/mAP50(M)"),
            "mask_mAP50-95": rd.get("metrics/mAP50-95(M)")}


# ========================================================== ultralytics
def train_ultralytics(job, p, split, info):
    from ultralytics import YOLO, RTDETR
    m = job.model
    s = job.s
    g = p.data["gen"]
    w = job.start["path"] if job.start else m["weights"]
    model = (RTDETR if m["family"] == "RT-DETR" else YOLO)(w)
    state = {"t_epoch": time.time(), "t_batch": 0.0, "nb": 0, "i": 0}

    def on_train_epoch_start(tr):
        state["t_epoch"] = time.time()
        state["i"] = 0
        state["fresh"] = True              # a real training epoch began
        try:
            state["nb"] = len(tr.train_loader)
        except Exception:                           # noqa: BLE001
            state["nb"] = 0

    def on_train_batch_end(tr):
        state["i"] += 1
        now = time.time()
        if now - state["t_batch"] > 1.0:
            state["t_batch"] = now
            emit("batch", epoch=tr.epoch + 1, epochs=tr.epochs,
                 i=state["i"], n=state["nb"])
        if job.stop_wanted() and not tr.stop:
            log("Stop asked: finishing this batch, checking and saving...")
            tr.stop = True                 # ultralytics: stop between
                                           # batches, then validate + save

    def on_fit_epoch_end(tr):
        mt = dict(tr.metrics or {})
        loss = {}
        try:
            items = tr.label_loss_items(tr.tloss, prefix="train")
            loss = {k.split("/", 1)[1]: float(v) for k, v in items.items()}
        except Exception:                           # noqa: BLE001
            try:
                loss = {str(k): float(v) for k, v in dict(tr.tloss).items()}
            except Exception:                       # noqa: BLE001
                pass
        val_loss = {k.split("/", 1)[1]: float(v) for k, v in mt.items()
                    if k.startswith("val/")}

        def pick(key):
            v = mt.get(key)
            return None if v is None else float(v)
        metrics = {"precision": pick("metrics/precision(B)"),
                   "recall": pick("metrics/recall(B)"),
                   "mAP50": pick("metrics/mAP50(B)"),
                   "mAP50-95": pick("metrics/mAP50-95(B)"),
                   "mask_mAP50": pick("metrics/mAP50(M)"),
                   "mask_mAP50-95": pick("metrics/mAP50-95(M)")}
        lr = None
        try:
            lr = float(list(tr.lr.values())[0])
        except Exception:                           # noqa: BLE001
            pass
        ep = tr.epoch + 1
        if not state.get("fresh"):
            # after training ultralytics checks the BEST weights once more
            emit("final", metrics=metrics, val_loss=val_loss)
            return
        state["fresh"] = False
        emit("epoch", epoch=ep, epochs=tr.epochs, loss=loss,
             val_loss=val_loss, metrics=metrics, lr=lr,
             sec=round(time.time() - state["t_epoch"], 1), gpu_mem=gpu_mem())

    for name, fn in (("on_train_epoch_start", on_train_epoch_start),
                     ("on_train_batch_end", on_train_batch_end),
                     ("on_fit_epoch_end", on_fit_epoch_end)):
        model.add_callback(name, fn)
    epochs = int(s.get("epochs", 100))
    loose = g.get("layout") == "loose"
    args = dict(
        data=info["yaml"], epochs=epochs, imgsz=int(s.get("imgsz", 640)),
        batch=int(s.get("batch", 8)), device=s.get("device", "cpu"),
        workers=int(s.get("workers", 2)), patience=int(s.get("patience", 30)),
        amp=bool(s.get("amp", False)), cache=s.get("cache", False),
        project=os.path.dirname(job.run_dir), name=os.path.basename(
            job.run_dir), exist_ok=True, plots=True, verbose=False,
        seed=int(g.get("seed", 0)), deterministic=False,
        # the generator already varies light, place, size, turn, shadow...
        # so the trainer's own changes are kept small - and NO mirroring
        # unless a mirrored part is still a good part
        fliplr=0.5 if g.get("flip_h") else 0.0,
        flipud=0.5 if g.get("flip_v") else 0.0,
        degrees=0.0, hsv_h=0.015 if float(g.get("hue_shift", 0)) > 0
        else 0.005, hsv_s=0.4, hsv_v=0.3, scale=0.25, translate=0.05,
        mosaic=1.0 if loose else 0.5, close_mosaic=max(5, epochs // 10))
    if s.get("lr0"):
        args["lr0"] = float(s["lr0"])
    if s.get("optimizer"):
        args["optimizer"] = s["optimizer"]
    if job.start:
        # going on from a trained model: small steps, or it forgets what it
        # knows ("auto" would choose big ones and ignore lr0)
        args.setdefault("optimizer", "AdamW")
        args.setdefault("lr0", 0.0005)
        args.update(warmup_epochs=1.0, warmup_bias_lr=0.0)
        log(f"Going on from: {job.start.get('label', w)}")

        def run_base(part):
            r = (RTDETR if m["family"] == "RT-DETR" else YOLO)(w).val(
                data=info["yaml"], split=part, imgsz=args["imgsz"], batch=1,
                device=args["device"], plots=False, project=job.run_dir,
                name="start_model", exist_ok=True, verbose=False)
            return _ultra_metrics(r.results_dict)
        _base_score(job, p, split, run_base)
    log(f"Training {m['name']} on {args['device']}: {epochs} epochs, "
        f"batch {args['batch']}, {args['imgsz']} px")
    model.train(**args)
    tr = model.trainer
    best = str(tr.best) if os.path.isfile(str(tr.best)) else None
    last = str(tr.last) if os.path.isfile(str(tr.last)) else None
    # the honest test: the REAL test shots (never used for generation)
    if split.get("test") and (best or last):
        try:
            ev_model = (RTDETR if m["family"] == "RT-DETR" else YOLO)(
                best or last)
            r = ev_model.val(data=info["yaml"], split="test",
                             imgsz=args["imgsz"], batch=1,
                             device=args["device"], plots=True,
                             project=job.run_dir, name="test",
                             exist_ok=True, verbose=False)
            rd = r.results_dict
            emit("test", n=len(split["test"]), metrics={
                "precision": rd.get("metrics/precision(B)"),
                "recall": rd.get("metrics/recall(B)"),
                "mAP50": rd.get("metrics/mAP50(B)"),
                "mAP50-95": rd.get("metrics/mAP50-95(B)"),
                "mask_mAP50": rd.get("metrics/mAP50(M)"),
                "mask_mAP50-95": rd.get("metrics/mAP50-95(M)")})
        except Exception as e:                      # noqa: BLE001
            log(f"Test on the real shots failed: {e}", "warn")
    return best, last, tr.epoch + 1


# ========================================================== torchvision
def _tv_offline_weights():
    """Pretrained files copied into models/part_train_weights (PCs without
    internet) are put where torchvision looks for them."""
    import shutil
    import torch
    src = os.path.join("models", "part_train_weights")
    if not os.path.isdir(src):
        return
    dst = os.path.join(torch.hub.get_dir(), "checkpoints")
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        if f.endswith(".pth") and not os.path.isfile(os.path.join(dst, f)):
            shutil.copy2(os.path.join(src, f), os.path.join(dst, f))


def _tv_build(mid, n_cls, min_size, max_size):
    import torchvision.models.detection as D
    _tv_offline_weights()
    if os.environ.get("PT_NO_PRETRAIN") == "1":       # tests only
        return _tv_build_plain(mid, n_cls, min_size, max_size)
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
    nc = n_cls + 1                                  # + background
    if mid == "tv-ssdlite":
        from torchvision.models import MobileNet_V3_Large_Weights
        return D.ssdlite320_mobilenet_v3_large(
            weights=None, weights_backbone=MobileNet_V3_Large_Weights.DEFAULT,
            num_classes=nc)
    if mid in ("tv-retinanet-mbv3", "tv-mrcnn-mbv3"):
        return _tv_build_mobile(mid, nc, min_size, max_size, pretrained=True)
    if mid == "tv-frcnn-mbv3":
        m = D.fasterrcnn_mobilenet_v3_large_fpn(
            weights=D.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT)
    elif mid == "tv-frcnn-mbv3-320":
        m = D.fasterrcnn_mobilenet_v3_large_320_fpn(
            weights=D.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT)
    elif mid == "tv-frcnn-r50":
        m = D.fasterrcnn_resnet50_fpn_v2(
            weights=D.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
    elif mid == "tv-mrcnn-r50":
        m = D.maskrcnn_resnet50_fpn_v2(
            weights=D.MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
        m.roi_heads.mask_predictor = MaskRCNNPredictor(256, 256, nc)
    elif mid == "tv-retinanet":
        from torchvision.models.detection.retinanet import \
            RetinaNetClassificationHead
        m = D.retinanet_resnet50_fpn_v2(
            weights=D.RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT)
        na = m.head.classification_head.num_anchors
        m.head.classification_head = RetinaNetClassificationHead(256, na, nc)
    elif mid == "tv-fcos":
        from torchvision.models.detection.fcos import FCOSClassificationHead
        m = D.fcos_resnet50_fpn(weights=D.FCOS_ResNet50_FPN_Weights.DEFAULT)
        m.head.classification_head = FCOSClassificationHead(256, 1, nc)
    else:
        raise ValueError(mid)
    if hasattr(m, "roi_heads"):
        inf = m.roi_heads.box_predictor.cls_score.in_features
        m.roi_heads.box_predictor = FastRCNNPredictor(inf, nc)
    m.transform.min_size = (int(min_size),)
    m.transform.max_size = int(max_size)
    return m


def _tv_build_mobile(mid, nc, min_size, max_size, pretrained):
    """MobileNetV3-Large backbone (ImageNet) + RetinaNet or Mask R-CNN head
    (the heads learn only from your pictures)."""
    from torchvision.models import MobileNet_V3_Large_Weights
    from torchvision.models.detection import MaskRCNN, RetinaNet
    from torchvision.models.detection.anchor_utils import AnchorGenerator
    from torchvision.models.detection.backbone_utils import mobilenet_backbone
    w = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    if mid == "tv-retinanet-mbv3":
        bb = mobilenet_backbone(backbone_name="mobilenet_v3_large", weights=w,
                                fpn=True, trainable_layers=6,
                                returned_layers=[4, 5])
        sizes = tuple((x, int(x * 2 ** (1 / 3)), int(x * 2 ** (2 / 3)))
                      for x in (16, 32, 64))
        an = AnchorGenerator(sizes, ((0.5, 1.0, 2.0),) * len(sizes))
        return RetinaNet(bb, num_classes=nc, anchor_generator=an,
                         min_size=int(min_size), max_size=int(max_size))
    bb = mobilenet_backbone(backbone_name="mobilenet_v3_large", weights=w,
                            fpn=True, trainable_layers=6)
    an = AnchorGenerator(((16, 32, 64, 128, 256),) * 3,
                         ((0.5, 1.0, 2.0),) * 3)
    return MaskRCNN(bb, num_classes=nc, rpn_anchor_generator=an,
                    min_size=int(min_size), max_size=int(max_size))


def _tv_build_plain(mid, n_cls, min_size, max_size):
    """Same models without pretrained weights (only for tests without
    internet - real training always starts from pretrained weights)."""
    import torchvision.models.detection as D
    nc = n_cls + 1
    if mid in ("tv-retinanet-mbv3", "tv-mrcnn-mbv3"):
        return _tv_build_mobile(mid, nc, min_size, max_size,
                                pretrained=False)
    f = {"tv-ssdlite": D.ssdlite320_mobilenet_v3_large,
         "tv-frcnn-mbv3-320": D.fasterrcnn_mobilenet_v3_large_320_fpn,
         "tv-frcnn-mbv3": D.fasterrcnn_mobilenet_v3_large_fpn,
         "tv-frcnn-r50": D.fasterrcnn_resnet50_fpn_v2,
         "tv-mrcnn-r50": D.maskrcnn_resnet50_fpn_v2,
         "tv-retinanet": D.retinanet_resnet50_fpn_v2,
         "tv-fcos": D.fcos_resnet50_fpn}[mid]
    kw = {"weights": None, "weights_backbone": None, "num_classes": nc}
    m = f(**kw)
    if hasattr(m, "transform"):
        m.transform.min_size = (int(min_size),)
        m.transform.max_size = int(max_size)
    return m


def _tv_freeze_norm(module):
    """BatchNorm -> frozen, as in torchvision's own pretrained models: with
    2-4 pictures per batch the statistics would get worse."""
    import torch
    from torchvision.ops import FrozenBatchNorm2d
    for name, ch in module.named_children():
        if isinstance(ch, torch.nn.BatchNorm2d):
            f = FrozenBatchNorm2d(ch.num_features, eps=ch.eps)
            for k in ("weight", "bias", "running_mean", "running_var"):
                getattr(f, k).copy_(getattr(ch, k).detach())
            setattr(module, name, f)
        else:
            _tv_freeze_norm(ch)


def _tv_start(job, n_cls, min_size, max_size):
    """The network with the weights of the trained model we start from.
    Layers that depend on the number of parts start new when it changed."""
    import torch
    mid = job.model["id"]
    ck = torch.load(job.start["path"], map_location="cpu",
                    weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    # no download needed: every weight comes from the start model
    model = _tv_build_plain(mid, n_cls, min_size, max_size)
    mine = model.state_dict()
    same = {k: v for k, v in sd.items()
            if k in mine and mine[k].shape == v.shape}
    model.load_state_dict(same, strict=False)
    if mid in ("tv-fcos", "tv-frcnn-mbv3", "tv-frcnn-mbv3-320"):
        _tv_freeze_norm(model.backbone)
    new = [k for k, v in mine.items() if k not in same
           and not k.endswith("num_batches_tracked")]
    log(f"Going on from: {job.start.get('label', job.start['path'])}"
        + (f" ({len(new)} layer(s) for the part names start new)"
           if new else ""))
    return model


class _CocoSet:
    def __init__(self, root, split, masks, flip_h=False, flip_v=False,
                 train=False):
        import cv2
        import numpy as np
        self.cv2, self.np = cv2, np
        jf = os.path.join(root, "annotations", f"instances_{split}.json")
        with open(jf) as f:
            d = json.load(f)
        self.dir = os.path.join(root, "images", split)
        self.imgs = d["images"]
        self.anns = {}
        for a in d["annotations"]:
            self.anns.setdefault(a["image_id"], []).append(a)
        self.masks, self.train = masks, train
        self.flip_h, self.flip_v = flip_h, flip_v

    def __len__(self):
        return len(self.imgs)

    def target(self, i):
        np, cv2 = self.np, self.cv2
        im = self.imgs[i]
        H, W = im["height"], im["width"]
        boxes, labels, masks = [], [], []
        for a in self.anns.get(im["id"], []):
            x, y, w, h = a["bbox"]
            if w < 1 or h < 1:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(a["category_id"])
            if self.masks:
                mk = np.zeros((H, W), np.uint8)
                for poly in a["segmentation"]:
                    cv2.fillPoly(mk, [np.int32(np.reshape(poly, (-1, 2)))], 1)
                masks.append(mk)
        t = {"boxes": np.array(boxes, np.float32).reshape(-1, 4),
             "labels": np.array(labels, np.int64)}
        if self.masks:
            t["masks"] = (np.stack(masks) if masks
                          else np.zeros((0, H, W), np.uint8))
        return t

    def __getitem__(self, i):
        import torch
        np, cv2 = self.np, self.cv2
        im = self.imgs[i]
        img = cv2.imread(os.path.join(self.dir, im["file_name"]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        t = self.target(i)
        H, W = img.shape[:2]
        if self.train:
            if self.flip_h and np.random.rand() < 0.5:
                img = img[:, ::-1]
                b = t["boxes"].copy()
                t["boxes"][:, 0], t["boxes"][:, 2] = W - b[:, 2], W - b[:, 0]
                if self.masks:
                    t["masks"] = t["masks"][:, :, ::-1]
            if self.flip_v and np.random.rand() < 0.5:
                img = img[::-1]
                b = t["boxes"].copy()
                t["boxes"][:, 1], t["boxes"][:, 3] = H - b[:, 3], H - b[:, 1]
                if self.masks:
                    t["masks"] = t["masks"][:, ::-1]
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)
        x = x.float() / 255.0
        tt = {"boxes": torch.from_numpy(t["boxes"]),
              "labels": torch.from_numpy(t["labels"])}
        if self.masks:
            tt["masks"] = torch.from_numpy(np.ascontiguousarray(t["masks"]))
        return x, tt


def _tv_eval(model, ds, device, masks):
    import torch
    from part_train.metrics import evaluate
    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for i in range(len(ds)):
            x, _ = ds[i]
            out = model([x.to(device)])[0]
            p = {"boxes": out["boxes"].cpu().numpy(),
                 "scores": out["scores"].cpu().numpy(),
                 "labels": out["labels"].cpu().numpy() - 1}
            if masks and "masks" in out:
                p["masks"] = (out["masks"][:, 0] > 0.5).cpu().numpy()
            g = ds.target(i)
            g = dict(g, labels=g["labels"] - 1)
            preds.append(p)
            gts.append(g)
    n_cls = max(1, max([int(gg["labels"].max()) + 1 for gg in gts
                        if len(gg["labels"])] or [1]))
    return evaluate(preds, gts, n_cls, masks=masks)


def train_torchvision(job, p, split, info):
    import math
    import torch
    m = job.model
    s = job.s
    g = p.data["gen"]
    root = info["dir"]
    masks = m["task"] == "segment"
    dev = s.get("device", "cpu")
    device = torch.device("cuda:0" if dev not in ("cpu", "mps") and
                          torch.cuda.is_available() else
                          ("mps" if dev == "mps" else "cpu"))
    n_cls = len(p.classes)
    W, H = p.data["region_size"]
    imgsz = int(s.get("imgsz", 640))
    k = imgsz / max(W, H)
    min_size, max_size = max(32, int(min(W, H) * k)), imgsz
    model = (_tv_start(job, n_cls, min_size, max_size) if job.start else
             _tv_build(m["id"], n_cls, min_size, max_size)).to(device)
    tr = _CocoSet(root, "train", masks, g.get("flip_h"), g.get("flip_v"),
                  train=True)
    va = _CocoSet(root, "val", masks) if split.get("val") else None
    te = _CocoSet(root, "test", masks) if split.get("test") else None
    bs = int(s.get("batch", 4))
    dl = torch.utils.data.DataLoader(
        tr, batch_size=bs, shuffle=True, num_workers=int(s.get("workers",
                                                              2)),
        collate_fn=lambda b: tuple(zip(*b)), drop_last=len(tr) > bs)
    params = [q for q in model.parameters() if q.requires_grad]
    # going on from a trained model: smaller steps, so it does not forget
    lr0 = float(s.get("lr0") or (0.003 if job.start else 0.01) * bs / 16)
    if job.start:
        _base_score(job, p, split, lambda part: _tv_eval(
            model, te if part == "test" else va, device, masks))
    opt = torch.optim.SGD(params, lr=lr0, momentum=0.9, weight_decay=1e-4)
    epochs = int(s.get("epochs", 50))
    nb = max(1, len(dl))
    warm = min(nb * 2, 300)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: min(
        1.0, (it + 1) / warm) * (0.5 * (1 + math.cos(math.pi * it / (
            epochs * nb)))) + 0.01)
    use_amp = bool(s.get("amp")) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    patience = int(s.get("patience", 30))
    meta = {"model_id": m["id"], "classes": list(p.classes),
            "min_size": min_size, "max_size": max_size, "imgsz": imgsz}
    best_fit, best_ep, stopped, ep_done = -1.0, 0, False, 0
    weights_dir = os.path.join(job.run_dir, "weights")
    os.makedirs(weights_dir, exist_ok=True)
    best_p = os.path.join(weights_dir, "best.pt")
    last_p = os.path.join(weights_dir, "last.pt")
    csv_p = os.path.join(job.run_dir, "results.csv")
    rows = []
    log(f"Training {m['name']} on {device}: {epochs} epochs, batch {bs}, "
        f"{min_size}-{max_size} px")
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        sums, n, tb = {}, 0, 0.0
        for i, (xs, ts) in enumerate(dl):
            xs = [x.to(device) for x in xs]
            ts = [{kk: v.to(device) for kk, v in t.items()} for t in ts]
            with torch.autocast(device.type, enabled=use_amp):
                ld = model(xs, ts)
                loss = sum(ld.values())
            if not torch.isfinite(loss):
                log("A loss became infinite - the learning rate is too "
                    "high; lower it (lr0) or the batch size.", "error")
                raise RuntimeError("loss is not finite")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            for kk, v in ld.items():
                sums[kk] = sums.get(kk, 0.0) + float(v)
            n += 1
            if time.time() - tb > 1.0:
                tb = time.time()
                emit("batch", epoch=ep + 1, epochs=epochs, i=i + 1, n=nb)
            if job.stop_wanted():
                stopped = True
                log("Stop asked: checking and saving...")
                break
        loss_avg = {kk.replace("loss_", ""): v / max(1, n)
                    for kk, v in sums.items()}
        metrics = {}
        if va is not None:
            mt = _tv_eval(model, va, device, masks)
            metrics = {kk: mt.get(kk) for kk in (
                "precision", "recall", "mAP50", "mAP50-95", "mask_mAP50",
                "mask_mAP50-95")}
        fit = (metrics.get("mAP50-95") or 0) * 0.9 + \
            (metrics.get("mAP50") or 0) * 0.1
        ep_done = ep + 1
        torch.save({"model": model.state_dict(), "meta": meta,
                    "epoch": ep_done}, last_p)
        if fit > best_fit or va is None:
            best_fit, best_ep = fit, ep_done
            torch.save({"model": model.state_dict(), "meta": meta,
                        "epoch": ep_done}, best_p)
        emit("epoch", epoch=ep_done, epochs=epochs, loss=loss_avg,
             val_loss={}, metrics=metrics, lr=opt.param_groups[0]["lr"],
             sec=round(time.time() - t0, 1), gpu_mem=gpu_mem())
        rows.append({"epoch": ep_done, **{f"train/{kk}": v for kk, v in
                                          loss_avg.items()},
                     **{f"metrics/{kk}": v for kk, v in metrics.items()
                        if v is not None}})
        with open(csv_p, "w", newline="") as f:
            keys = sorted({kk for r in rows for kk in r}, key=lambda x:
                          (x != "epoch", x))
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)
        if stopped:
            break
        if ep_done - best_ep >= patience:
            log(f"No improvement for {patience} epochs - training stops "
                "early (best epoch kept).")
            break
    if te is not None and os.path.isfile(best_p):
        ck = torch.load(best_p, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        mt = _tv_eval(model, te, device, masks)
        emit("test", n=len(te), metrics={kk: mt.get(kk) for kk in (
            "precision", "recall", "mAP50", "mAP50-95", "mask_mAP50",
            "mask_mAP50-95")})
    return best_p, last_p, ep_done


# ========================================================== RF-DETR
def train_rfdetr(job, p, split, info):
    import rfdetr
    import rfdetr.training as rtr
    from pytorch_lightning import Callback
    m = job.model
    s = job.s
    epochs = int(s.get("epochs", 50))
    state = {"t": time.time(), "tb": 0.0}

    class Hook(Callback):
        def on_train_epoch_start(self, trainer, module):
            state["t"] = time.time()

        def on_train_batch_end(self, trainer, module, outputs, batch, i):
            if time.time() - state["tb"] > 1.0:
                state["tb"] = time.time()
                emit("batch", epoch=trainer.current_epoch + 1, epochs=epochs,
                     i=i + 1, n=int(trainer.num_training_batches or 0))
            if job.stop_wanted() and not trainer.should_stop:
                log("Stop asked: checking and saving...")
                trainer.should_stop = True

        def on_validation_end(self, trainer, module):
            if trainer.sanity_checking:
                return
            cm = {kk: float(v) for kk, v in trainer.callback_metrics.items()
                  if hasattr(v, "item") or isinstance(v, (int, float))}

            def pick(*keys):
                for kk in keys:
                    if kk in cm:
                        return cm[kk]
                return None
            loss = {kk.split("/", 1)[1]: v for kk, v in cm.items()
                    if kk.startswith("train/") and "loss" in kk}
            state["ep"] = trainer.current_epoch + 1
            emit("epoch", epoch=trainer.current_epoch + 1, epochs=epochs,
                 loss=loss, val_loss={"loss": pick("val/loss")} if
                 pick("val/loss") is not None else {},
                 metrics={"mAP50": pick("val/mAP_50"),
                          "mAP50-95": pick("val/mAP_50_95"),
                          "recall": pick("val/mAR"), "precision": None,
                          "mask_mAP50": pick("val/segm_mAP_50"),
                          "mask_mAP50-95": pick("val/segm_mAP_50_95")},
                 sec=round(time.time() - state["t"], 1), gpu_mem=gpu_mem())

    orig = rtr.build_trainer

    def build_trainer(*a, extra_callbacks=(), **k):
        return orig(*a, extra_callbacks=tuple(extra_callbacks) + (Hook(),),
                    **k)
    rtr.build_trainer = build_trainer
    cls = getattr(rfdetr, m["weights"])
    local = os.path.join("models", "part_train_weights",
                         f"{m['weights']}.pth")
    if job.start:                          # go on from a trained model
        log(f"Going on from: {job.start.get('label', job.start['path'])}")
        if split.get("test"):
            _base_score(job, p, split, lambda part: _rfdetr_test(
                job.start["path"], m, p, info))
        model = cls(pretrain_weights=job.start["path"])
    elif os.environ.get("PT_NO_PRETRAIN") == "1":       # tests only
        model = cls(pretrain_weights=None)
    elif os.path.isfile(local):                       # PCs without internet
        model = cls(pretrain_weights=local)
    else:
        model = cls()
    dev = s.get("device", "cpu")
    device = "cuda" if dev not in ("cpu", "mps") else dev
    bs = int(s.get("batch", 4))
    log(f"Training {m['name']} on {device}: {epochs} epochs, batch {bs}, "
        f"{m.get('fixed_imgsz')} px")
    model.train(dataset_dir=info["dir"], epochs=epochs, batch_size=bs,
                grad_accum_steps=max(1, 16 // max(1, bs)),
                output_dir=job.run_dir, device=device,
                num_workers=int(s.get("workers", 2)), early_stopping=True,
                early_stopping_patience=int(s.get("patience", 15)),
                progress_bar=False)
    best = None
    for name in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth",
                 "checkpoint_best_regular.pth", "checkpoint.pth"):
        q = os.path.join(job.run_dir, name)
        if os.path.isfile(q):
            best = q
            break
    last = os.path.join(job.run_dir, "last.ckpt")
    if split.get("test") and best:
        try:
            emit("test", n=len(split["test"]),
                 metrics=_rfdetr_test(best, m, p, info))
        except Exception as e:                      # noqa: BLE001
            log(f"Test on the real shots failed: {e}", "warn")
    return best, (last if os.path.isfile(last) else best), state.get("ep")


def _rfdetr_test(best, m, p, info):
    import numpy as np
    import rfdetr
    from part_train.metrics import evaluate
    cls = getattr(rfdetr, m["weights"])
    model = cls(pretrain_weights=best)
    root = os.path.join(info["dir"], "test")
    with open(os.path.join(root, "_annotations.coco.json")) as f:
        d = json.load(f)
    anns = {}
    for a in d["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    preds, gts = [], []
    for im in d["images"]:
        det = model.predict(os.path.join(root, im["file_name"]),
                            threshold=0.05)
        preds.append({"boxes": np.asarray(det.xyxy),
                      "scores": np.asarray(det.confidence),
                      "labels": np.asarray(det.class_id) - 1})
        gb = [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2],
               a["bbox"][1] + a["bbox"][3]] for a in anns.get(im["id"], [])]
        gts.append({"boxes": np.asarray(gb, np.float32).reshape(-1, 4),
                    "labels": np.asarray([a["category_id"] - 1 for a in
                                          anns.get(im["id"], [])])})
    return evaluate(preds, gts, len(p.classes))


# ========================================================== main
def main(path):
    try:
        job = Job(path)
        if os.path.isfile(job.stop_file):
            os.remove(job.stop_file)
        from part_train import hardware
        hw = hardware.detect(job.area_dir)
        p, split, info = prepare_data(job)
        emit("start", model=job.model["id"], name=job.model["name"],
             counts={k: len(v) for k, v in split.items()},
             hardware=hardware.describe(hw), settings=job.s,
             data_dir=info["dir"])
        if not split.get("train"):
            raise RuntimeError("no training pictures - generate them first")
        fn = {"ultralytics": train_ultralytics,
              "torchvision": train_torchvision,
              "rfdetr": train_rfdetr}[job.model["backend"]]
        best, last, ep = fn(job, p, split, info)
        emit("done", best=best, last=last, run_dir=job.run_dir,
             stopped=job.stop_wanted(), epochs_done=ep)
    except Exception as e:                          # noqa: BLE001
        tb = traceback.format_exc()
        txt = f"{type(e).__name__}: {e}"
        low = tb.lower()
        if "urlopen" in low or "urlerror" in low or "connection" in low and \
                "download" in low:
            txt = ("The pretrained weights could not be downloaded (no "
                   "internet?). Copy the weights file into "
                   "models/part_train_weights on this PC and start again. "
                   "(" + txt + ")")
        elif "out of memory" in low:
            txt = ("The GPU ran out of memory. Lower the batch size or the "
                   "image size, or pick a smaller model. (" + txt + ")")
        emit("failed", text=txt, trace=tb[-3000:])
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1])
