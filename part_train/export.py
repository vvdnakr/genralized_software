"""
export.py  -  split the data and write labels in the format a model needs.

Split (honest by design):
    train  generated pictures (+ the real source shots when "keep_real")
    val    a share of the generated pictures (default 15 %)
    test   the REAL "test" shots - never used to cut parts out, so the
           final score says how the model does on real pictures
           (optionally also a share of generated pictures)

Formats:
    "yolo"      images/<split>/*.png + labels/<split>/*.txt  (cls xc yc w h)
                + data.yaml           YOLOv5/8/11, RT-DETR (ultralytics)
    "yolo-seg"  the same with polygons (cls x1 y1 x2 y2 ...)   YOLO-seg
    "yolo-obb"  turned boxes (cls x1 y1 ... x4 y4)  YOLO-OBB: long or
                tilted parts get a tight box instead of a big upright one
    "coco"      images/<split>/ + annotations/instances_<split>.json with
                boxes AND polygons    DETR family, Mask R-CNN, RTMDet ...
    "coco-rf"   <split>/_annotations.coco.json next to the pictures
                (RF-DETR / Roboflow layout)
"""
import json
import os
import random
import shutil

import cv2
import numpy as np

FORMATS = ("yolo", "yolo-seg", "yolo-obb", "coco", "coco-rf")


def mask_to_label(mask, cls):
    """One real mask -> label dict like the generated ones (or None)."""
    m8 = (mask > 127).astype(np.uint8) * 255
    if cv2.countNonZero(m8) < 16:
        return None
    cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = []
    for c in cnts:
        if cv2.contourArea(c) < 4:
            continue
        eps = max(0.5, 0.003 * cv2.arcLength(c, True))
        ap = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(ap) >= 3:
            polys.append(ap.astype(int).tolist())
    if not polys:
        return None
    x, y, w, h = cv2.boundingRect(m8)
    return {"cls": int(cls), "bbox": [x, y, w, h], "polys": polys}


def merge_polys(polys):
    """Several pieces of one part -> ONE polygon (YOLO-seg allows one per
    line): pieces are joined at their nearest points by a zero-width bridge,
    so the drawn area does not change."""
    polys = [np.asarray(p, np.float64) for p in polys if len(p) >= 3]
    if len(polys) <= 1:
        return polys[0].tolist() if polys else []
    # nearest point pairs between neighbours
    links = []
    for a, b in zip(polys[:-1], polys[1:]):
        d = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        links.append((i, j))
    out = []
    # forward pass
    for k, p in enumerate(polys):
        start = links[k - 1][1] if k > 0 else 0
        p = np.roll(p, -start, axis=0)
        if k < len(polys) - 1:
            end = (links[k][0] - start) % len(p)
            out.extend(p[:end + 1].tolist())
        else:
            out.extend(p.tolist())
            out.append(p[0].tolist())
    # backward pass closes the bridges
    for k in range(len(polys) - 2, -1, -1):
        p = polys[k]
        start = links[k - 1][1] if k > 0 else 0
        p = np.roll(p, -start, axis=0)
        end = (links[k][0] - start) % len(p)
        out.extend(p[end:].tolist())
        if k > 0:
            out.append(p[0].tolist())
    return out


def items_of(project):
    """Every usable picture: [{"key", "kind", "img_path", "objects"}]."""
    out = []
    for it in project.generated():
        out.append({"key": it["name"], "kind": "gen",
                    "img": project.path("generated", "images",
                                        it["name"] + ".png"),
                    "objects": project.gen_label(it["name"])["objects"]})
    for s in project.shots:
        objs = []
        for cls, m in project.objects_of(s["id"]):
            lab = mask_to_label(m, cls)
            if lab:
                objs.append(lab)
        out.append({"key": s["id"], "kind": "real-" + s.get("role",
                                                            "source"),
                    "img": project.path(s["file"]), "objects": objs})
    return out


def make_split(project, val=None, test_gen=None, seed=0):
    """{"train": [...], "val": [...], "test": [...]} of picture keys.
    Stored in dataset/split.json."""
    sp = project.data["split"]
    val = float(sp["val"] if val is None else val)
    test_gen = float(sp.get("test_from_generated", 0.0)
                     if test_gen is None else test_gen)
    keep_real = bool(project.data["gen"].get("keep_real", True))
    items = items_of(project)
    gen = [i["key"] for i in items if i["kind"] == "gen"]
    rnd = random.Random(seed)
    rnd.shuffle(gen)
    n_val = int(round(val * len(gen)))
    n_test = int(round(test_gen * len(gen)))
    # pictures were added: the ones already used for checking keep checking,
    # so a training that goes on from an earlier model is not checked on
    # pictures that model has learned from
    try:
        with open(project.path("dataset", "split.json")) as f:
            was = json.load(f)
        old_val, old_tr = set(was.get("val", [])), set(was.get("train", []))
        gen.sort(key=lambda k: 0 if k in old_val else 2 if k in old_tr
                 else 1)
    except (OSError, ValueError, AttributeError):
        pass
    split = {"val": gen[:n_val], "test": gen[n_val:n_val + n_test],
             "train": gen[n_val + n_test:]}
    for i in items:
        if i["kind"] == "real-test":
            split["test"].append(i["key"])
        elif i["kind"] == "real-source" and keep_real and i["objects"]:
            split["train"].append(i["key"])
    os.makedirs(project.path("dataset"), exist_ok=True)
    with open(project.path("dataset", "split.json"), "w") as f:
        json.dump(split, f, indent=1)
    return split


def _link(src, dst):
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)             # no extra disk space
    except OSError:
        shutil.copy2(src, dst)


def export(project, fmt, split=None, out_dir=None, progress=None):
    """Write the data set in `fmt`.  Returns the folder (and for yolo the
    data.yaml path in info["yaml"]; for coco the json paths)."""
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt}")
    split = split or make_split(project)
    by_key = {i["key"]: i for i in items_of(project)}
    names = list(project.classes)
    root = out_dir or project.path("dataset", fmt)
    shutil.rmtree(root, ignore_errors=True)
    info = {"dir": root, "format": fmt, "classes": names,
            "counts": {k: len(v) for k, v in split.items()}}
    total = sum(len(v) for v in split.values())
    done = 0
    coco_files = {}
    for sname, keys in split.items():
        if not keys:
            continue
        if fmt == "coco-rf":
            img_dir = os.path.join(root, "valid" if sname == "val"
                                   else sname)
        else:
            img_dir = os.path.join(root, "images", sname)
        os.makedirs(img_dir, exist_ok=True)
        if fmt in ("yolo", "yolo-seg", "yolo-obb"):
            lab_dir = os.path.join(root, "labels", sname)
            os.makedirs(lab_dir, exist_ok=True)
        coco = {"images": [], "annotations": [],
                "categories": [{"id": k + 1, "name": n,
                                "supercategory": "part"}
                               for k, n in enumerate(names)]}
        aid = 1
        for k, key in enumerate(keys):
            it = by_key.get(key)
            if it is None:
                continue
            fn = key + ".png"
            _link(it["img"], os.path.join(img_dir, fn))
            im = cv2.imread(it["img"], cv2.IMREAD_UNCHANGED)
            H, W = im.shape[:2]
            if fmt in ("yolo", "yolo-seg", "yolo-obb"):
                lines = []
                for o in it["objects"]:
                    if fmt == "yolo":
                        x, y, w, h = o["bbox"]
                        lines.append(f"{o['cls']} {(x + w / 2) / W:.6f} "
                                     f"{(y + h / 2) / H:.6f} {w / W:.6f} "
                                     f"{h / H:.6f}")
                    elif fmt == "yolo-obb":
                        pts = np.float32([pt for p in o["polys"] for pt in p])
                        box = cv2.boxPoints(cv2.minAreaRect(pts))
                        lines.append(str(o["cls"]) + " " + " ".join(
                            f"{min(1, max(0, px / W)):.6f} "
                            f"{min(1, max(0, py / H)):.6f}"
                            for px, py in box))
                    else:
                        poly = merge_polys(o["polys"])
                        if len(poly) < 3:
                            continue
                        lines.append(str(o["cls"]) + " " + " ".join(
                            f"{min(1, max(0, px / W)):.6f} "
                            f"{min(1, max(0, py / H)):.6f}"
                            for px, py in poly))
                with open(os.path.join(lab_dir, key + ".txt"), "w") as f:
                    f.write("\n".join(lines) + ("\n" if lines else ""))
            else:
                iid = k + 1
                coco["images"].append({"id": iid, "file_name": fn,
                                       "width": W, "height": H})
                for o in it["objects"]:
                    m = np.zeros((H, W), np.uint8)
                    cv2.fillPoly(m, [np.int32(p) for p in o["polys"]], 1)
                    coco["annotations"].append({
                        "id": aid, "image_id": iid,
                        "category_id": int(o["cls"]) + 1,
                        "bbox": [float(v) for v in o["bbox"]],
                        "area": float(m.sum()), "iscrowd": 0,
                        "segmentation": [[float(v) for pt in p for v in pt]
                                         for p in o["polys"]]})
                    aid += 1
            done += 1
            if progress and done % 25 == 0:
                progress(done, total)
        if fmt == "coco":
            os.makedirs(os.path.join(root, "annotations"), exist_ok=True)
            jp = os.path.join(root, "annotations",
                              f"instances_{sname}.json")
        elif fmt == "coco-rf":
            jp = os.path.join(img_dir, "_annotations.coco.json")
        else:
            jp = None
        if jp:
            with open(jp, "w") as f:
                json.dump(coco, f)
            coco_files[sname] = jp
    if fmt in ("yolo", "yolo-seg", "yolo-obb"):
        yaml_path = os.path.join(root, "data.yaml")
        lines = [f"path: {os.path.abspath(root)}",
                 "train: images/train", "val: images/val"]
        if split.get("test"):
            lines.append("test: images/test")
        lines.append(f"nc: {len(names)}")
        lines.append("names:")
        lines += [f"  {k}: {json.dumps(n)}" for k, n in enumerate(names)]
        with open(yaml_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        info["yaml"] = yaml_path
    else:
        info["json"] = coco_files
    with open(os.path.join(root, "export_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    if progress:
        progress(total, total)
    return info
