import os
import sys

os.environ["QT_XCB_FORCE_SOFTWARE_OPENGL"] = "1"
os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
import html
import json
import math
import re
import shutil
import time
import socket
import threading
import traceback
import datetime
from collections import deque

import cv2
import numpy as np
import yaml

try:                      # optional: precise Ethernet link detection
    import psutil
except ImportError:       # pip install psutil
    psutil = None

from PyQt6.QtCore import (Qt, QTimer, QRectF, QPointF, pyqtSignal,
                          QObject, QEvent)
from PyQt6.QtGui import (QImage, QPixmap, QPainter, QColor, QPen, QFont,
                         QBrush, QCursor, QShortcut, QKeySequence,
                         QPainterPath, QLinearGradient)
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFrame, QDialog, QLabel, QPushButton,
    QLineEdit, QTextEdit, QCheckBox, QComboBox, QVBoxLayout, QHBoxLayout,
    QGridLayout, QGroupBox, QMessageBox, QInputDialog, QTreeWidget,
    QTreeWidgetItem, QScrollArea, QSizePolicy, QListWidget, QSlider,
    QSpinBox, QTableWidget, QTableWidgetItem, QHeaderView, QDoubleSpinBox,
    QRadioButton)

from vision_detect import (
    METHOD_NORMAL, METHOD_AI, SCALES, AI_SPEEDS, ai_available,
    get_scene_scale, set_scene_scale, scale_frame, detect_area, run_areas,
    inside_of, order_areas, descendants, object_center,
    AI_MODES, AI_CHOICES, AI_FORM_KEYS, MAX_SHOTS, ai_fields, ai_parse,
    save_calib, load_calib, ai_note, warm_area,
    METHOD_AIP, AIP_PARAMS, MAX_MASTERS, aip_available, aip_get,
    aip_report_text, aip_signature, save_masters, load_masters,
    aip_store_model, aip_load,
    POS_FIXED, POS_RELATION, POS_BOTH, get_scene_relation,
    set_scene_relation, relation_reference, scene_relation)
try:                    # Part Train (part_train/ + apply_part_train_patch.py)
    from vision_detect import METHOD_PT, pt_available
except ImportError:     # vision_detect.py not patched yet
    METHOD_PT = "part_train"

    def pt_available():
        return False, ("Part Train is not set up: run  python "
                       "apply_part_train_patch.py  next to the program.")
try:                    # Colour blob (color_blob/ + apply_color_blob_patch.py)
    from vision_detect import METHOD_CB, cb_available
except ImportError:     # vision_detect.py not patched yet
    METHOD_CB = "color_blob"

    def cb_available():
        return False, ("Colour blob is not set up: run  python "
                       "apply_color_blob_patch.py  next to the program.")
import ng_recovery as ngr       # NG recheck + Master/Template addition
METHOD_OCR = "ocr"              # OCR: text reading areas
try:                            # OCR (ocr_area.py, ocr_engine.py ...)
    import ocr_area
    import ocr_ui
    OCR_AVAILABLE, OCR_WHY = ocr_area.oe.available()
    # OCR areas are read here; every other area goes to vision_detect
    run_areas = ocr_area.wrap_run_areas(run_areas, object_center)
    detect_area = ocr_area.wrap_detect_area(detect_area)
except Exception as _ocr_e:       # noqa: BLE001  # OCR
    ocr_area = ocr_ui = None
    OCR_AVAILABLE, OCR_WHY = False, f"OCR not available: {_ocr_e}"
METHOD_CLS = "classify"         # CLS: compare with master objects
try:                            # CLS (classify_area.py ...)
    import classify_area
    import classify_ui
    CLS_AVAILABLE, CLS_WHY = classify_area.ce.available()
except Exception as _cls_e:       # noqa: BLE001
    classify_area = classify_ui = None
    CLS_AVAILABLE = False
    CLS_WHY = f"Classification not available: {_cls_e}"
METHOD_DD = "defect_detection"  # DD: learns good parts, finds defects
try:                            # DD (defect_area.py, defect_detection/)
    import defect_area
    DD_AVAILABLE, DD_WHY = defect_area.available()
    run_areas = defect_area.wrap_run_areas(run_areas, object_center)
    detect_area = defect_area.wrap_detect_area(detect_area)
except Exception as _dd_e:       # noqa: BLE001  # DD
    defect_area = None
    DD_AVAILABLE, DD_WHY = False, f"Defect detection not available: {_dd_e}"
from two_point import (
    ParentModelManager,
    detect_multi_scale_templates,
    _init_cameras,
)
from qr_reader import (QrReader, QrRules, QrResult, norm_from_rect,
                       available_backends)
try:                            # barcode -> part, part rules
    import cycle_rules
    import cycle_rules_ui
    CR_AVAILABLE = True
except Exception as _cr_e:       # noqa: BLE001
    cycle_rules = cycle_rules_ui = None
    CR_AVAILABLE = False
    print(f"part rules not available: {_cr_e}")


def _cr_barcode_scene(store, scene):
    """True when the scene reads a barcode (part rules) - such a scene
    counts as a scene even without areas."""
    if not CR_AVAILABLE:
        return False
    try:
        return cycle_rules.has_barcode(
            cycle_rules.load_rules(store._parent_dir(scene)))
    except Exception:            # noqa: BLE001
        return False


import plc_s7                   # Siemens S7 PLC link (python-snap7)
import copy
import station_extras           # copy settings, signals, validation
import station_extras_ui
import plc_station              # PLC communication (own settings)
import plc_station_ui
import copy
import station_extras           # copy settings, signals, validation
import station_extras_ui

MODELS_BASE = "models"
CANVAS_W, CANVAS_H = 940, 540
COMM_LOG_DIR = os.path.join(MODELS_BASE, "comm_logs")
GLOBAL_COMM_PATH = os.path.join(MODELS_BASE, "comm_global.yaml")
APP_CONFIG_PATH = os.path.join(MODELS_BASE, "app_config.yaml")


# ============================================================================
# APP CONFIG  (password, lock state, ui parameters)
# ============================================================================
from camera_calibration import (CameraHub, ModelCameraWizard,
                                image_stats, drift_check)
from kiosk_lock import InputLock, hash_password, MASTER_DEFAULT_HASH


class AppConfig:
    def __init__(self):
        self.data = {
            "password": "1234",          # change it here (models/app_config.yaml)
            # DIFFERENT password: needed to register a VALIDATION part
            # (a part that is run but NEVER reported to MES)
            "validation_password": "5678",
            "locked": False,
            "ui": {"frame_scale": 0.6,
                   "result_hold_s": 4,     # result picture, then live again
                   "nest_min_px": 24,      # smaller objects cannot be nested
                   "show_regions_live": False},  # same 0.6 resize as two_point.py
            "scanner": {"test_timeout_s": 10},
            # camera QR reading (only used when the part-scan source = camera)
            "qr": {"timeout_s": 6.0,         # one camera read: give up after
                   "scene_timeout_s": 3.0,   # scene QR check: give up after
                   "min_agree": 2,           # identical FRAMES needed to accept
                   "trigger_wait_s": 20,     # wait for the client's trigger
                   "max_tries": 10,          # master scan: attempts, then NG
                   "retry_delay_s": 1.5,     # pause between two attempts
                   "save_failed": True},     # keep the ROI image of failed reads
            # what is uploaded to MES: small images + the full camera view
            "mes_upload": {"max_width": 1024, "jpeg_quality": 75,
                           "include_camera_view": True},
            # saved data (MES logs/reports/images, comm logs, failed QR
            # images) is kept this many days, then deleted
            "retention": {"days": 2},
            # popups for lost Ethernet / lost camera, and the cycle-result popup
            "health": {"check_ethernet": True, "check_camera": True,
                       "interval_s": 2,
                       "comm_no_client_s": 10},   # popup if no client after
                                                  # Comm ON (0 = never)
            "cycle_popup": {"enabled": True,
                            "auto_close_s": 5},   # 0 = stay until OK pressed
            # while LOCKED: keyboard and mouse only work inside the program.
            # The MASTER password frees them (and opens the hidden features)
            # but does NOT unlock the program.  Only its hash is stored;
            # change it with:  python ui_pyqt6_improved.py --set-master 1234
            "security": {"kiosk_lock": True,
                         "grab_keyboard": True,
                         "gnome_shortcuts": True,
                         "master_password_sha256": MASTER_DEFAULT_HASH},
            # NG recovery: who may add a Master / Template from the NG popup
            # (scan the ID badge, then this password).  allowed_ids: empty =
            # any badge, otherwise only these IDs.  The popup itself is
            # switched on per model (NG Recovery button, MASTER mode).
            "ng_recovery": dict(ngr.DEFAULT_AUTH),
        }
        self.load()

    def load(self):
        if os.path.isfile(APP_CONFIG_PATH):
            try:
                with open(APP_CONFIG_PATH) as f:
                    saved = yaml.safe_load(f) or {}
                for k in ("password", "validation_password", "locked"):
                    if k in saved:
                        self.data[k] = saved[k]
                self.data["ui"].update(saved.get("ui") or {})
                self.data["scanner"].update(saved.get("scanner") or {})
                self.data["qr"].update(saved.get("qr") or {})
                self.data["mes_upload"].update(saved.get("mes_upload") or {})
                self.data["retention"].update(saved.get("retention") or {})
                self.data["health"].update(saved.get("health") or {})
                self.data["cycle_popup"].update(saved.get("cycle_popup") or {})
                self.data["security"].update(saved.get("security") or {})
                self.data["ng_recovery"].update(
                    saved.get("ng_recovery") or {})
            except yaml.YAMLError:
                pass
        self.save()   # make sure the file exists with all parameters

    def save(self):
        os.makedirs(os.path.dirname(APP_CONFIG_PATH), exist_ok=True)
        with open(APP_CONFIG_PATH, "w") as f:
            yaml.dump(self.data, f, default_flow_style=False, sort_keys=False)


# ============================================================================
# 2-DAY DATA BUFFER
# Deletes SAVED RUN DATA older than N days: MES logs / reports / uploaded
# images of every model, the daily communication logs and the failed-QR
# images.  Models, areas, templates, yaml configs and counters are NEVER
# touched.
# ============================================================================
def purge_old_data(days=2, base=MODELS_BASE):
    """-> number of files deleted."""
    try:
        days = float(days)
    except (TypeError, ValueError):
        days = 2.0
    if days <= 0:
        return 0
    cutoff = time.time() - days * 86400.0
    roots = [os.path.join(base, "comm_logs"), os.path.join(base, "qr_fail")]
    heads = os.path.join(base, "heads")
    if os.path.isdir(heads):
        for h in os.listdir(heads):
            roots.append(os.path.join(heads, h, "mes_logs"))
            roots.append(os.path.join(heads, h, "validation_logs"))
    removed = 0
    if os.path.isdir(heads):                 # tests of validation parts
        for h in os.listdir(heads):
            try:
                removed += station_extras.val_purge(
                    os.path.join(heads, h), days)
            except OSError:
                pass
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dp, _dn, files in os.walk(root, topdown=False):
            for f in files:
                fp = os.path.join(dp, f)
                try:
                    if os.path.getmtime(fp) < cutoff:
                        os.remove(fp)
                        removed += 1
                except OSError:
                    pass
            if dp != root:
                try:
                    if not os.listdir(dp):
                        os.rmdir(dp)
                except OSError:
                    pass
    return removed


# ============================================================================
# MODEL LEVEL  (folder names kept as heads/parents/children for compatibility)
# ============================================================================
class HeadManager:
    """UI names: model / scene / area. Disk names: head / parent / child."""

    def __init__(self, base_dir=MODELS_BASE):
        self.heads_dir = os.path.join(base_dir, "heads")
        self._cam_stores = {}

    def camera_store(self, head):
        """The cameras of a model: which ones, their settings sets, the
        camera of every scene and the light reference."""
        from camera_calibration import ModelCameras
        st = self._cam_stores.get(head)
        if st is None:
            st = ModelCameras(os.path.join(self._head_dir(head),
                                           "cameras.json"))
            self._cam_stores[head] = st
        return st

    def _head_dir(self, head):
        return os.path.join(self.heads_dir, head)

    def _head_config(self, head):
        return os.path.join(self._head_dir(head), "head_config.json")

    def _parents_dir(self, head):
        return os.path.join(self._head_dir(head), "parents")

    def comm_yaml_path(self, head):
        return os.path.join(self._head_dir(head), "communication.yaml")

    def exists(self, head):
        return os.path.isfile(self._head_config(head))

    def create(self, head):
        os.makedirs(self._parents_dir(head), exist_ok=True)
        if not self.exists(head):
            self._save(head, {"parents": [], "finished": False})

    def delete(self, head):
        self._cam_stores.pop(head, None)
        hdir = self._head_dir(head)
        if os.path.exists(hdir):
            shutil.rmtree(hdir, ignore_errors=True)

    def list_heads(self):
        if not os.path.isdir(self.heads_dir):
            return []
        return sorted(n for n in os.listdir(self.heads_dir)
                      if os.path.isfile(self._head_config(n)))

    def _save(self, head, cfg):
        os.makedirs(self._head_dir(head), exist_ok=True)
        with open(self._head_config(head), "w") as f:
            json.dump(cfg, f, indent=2)

    def _load(self, head):
        if not self.exists(head):
            return {"parents": [], "finished": False}
        with open(self._head_config(head)) as f:
            return json.load(f)

    def _raw_parents(self, head):
        return list(self._load(head).get("parents", []))

    def scene_exists(self, head, scene):
        """Any saved scene - including a master-QR scene that has no areas."""
        return scene in self._raw_parents(head)

    def list_parents(self, head):
        """DETECTION scenes = saved scenes that have at least one area.
        A master-QR scene holds only the QR (no areas), so it is not a
        detection scene: no run button, no OK/NG signals, not part of the
        cycle."""
        raw = self._raw_parents(head)
        if not raw:
            return []
        store = self.get_parent_store(head)
        return [p for p in raw if store.list_children(p)
                or _cr_barcode_scene(store, p)]

    def drop_scene_if_empty(self, head, scene):
        """Forget a saved scene that has neither areas nor QR scanners."""
        if self.get_parent_store(head).list_children(scene):
            return
        if _cr_barcode_scene(self.get_parent_store(head), scene):
            return                   # barcode scene (part rules)
        if any(q["scene"] == scene for q in self.get_qr_scanners(head)):
            return
        cfg = self._load(head)
        if scene in cfg.get("parents", []):
            cfg["parents"].remove(scene)
            self._save(head, cfg)

    def copy_scene(self, src_head, src_scene, head, scene):
        """Copy a whole scene (areas, templates, trained models, scene
        settings) from src_head/src_scene to head/scene.  Old Part Train
        runs, exported data and caches are left out (big, made again when
        needed).  Returns the number of areas."""
        src = self.get_parent_store(src_head)._parent_dir(src_scene)
        dst = self.get_parent_store(head)._parent_dir(scene)
        if not os.path.isdir(src):
            raise RuntimeError(f"scene '{src_scene}' of model '{src_head}' "
                               "has no folder")
        if os.path.exists(dst):
            raise RuntimeError(f"a folder for scene '{scene}' already "
                               "exists")
        skip_pt = {"runs", "dataset", "cache", "kaggle", "_kaggle_out"}

        def ignore(d, names):
            if os.path.basename(d) == "part_train":
                return [n for n in names if n in skip_pt]
            return [n for n in names if n.endswith((".bak_part_train",
                                                     ".tmp"))]
        shutil.copytree(src, dst, ignore=ignore)
        # Part Train / Kaggle state that points at the old folder
        for root, _dirs, files in os.walk(dst):
            if os.path.basename(root) == "model" and "model.json" in files:
                mj = os.path.join(root, "model.json")
                try:
                    with open(mj) as f:
                        info = json.load(f)
                    info.pop("run_dir", None)
                    with open(mj, "w") as f:
                        json.dump(info, f, indent=2)
                except (OSError, ValueError):
                    pass
        self.add_parent(head, scene)
        return len(self.get_parent_store(head).list_children(scene))

    def add_parent(self, head, parent):
        cfg = self._load(head)
        cfg.setdefault("parents", [])
        if parent not in cfg["parents"]:
            cfg["parents"].append(parent)
        self._save(head, cfg)

    def is_finished(self, head):
        return bool(self._load(head).get("finished", False))

    def set_finished(self, head, value=True):
        cfg = self._load(head)
        cfg["finished"] = bool(value)
        self._save(head, cfg)

    def get_parent_store(self, head):
        return ParentModelManager(base_dir=self._parents_dir(head))

    def structure(self, head):
        store = self.get_parent_store(head)
        return {p: list(store.list_children(p))
                for p in self.list_parents(head)}

    # -- detection settings --------------------------------------------------
    def _settings_path(self, head):
        return os.path.join(self._head_dir(head), "detection_settings.json")

    def get_settings(self, head):
        defaults = {"distance_threshold": 20}
        p = self._settings_path(head)
        if os.path.isfile(p):
            try:
                with open(p) as f:
                    defaults.update(json.load(f) or {})
            except (json.JSONDecodeError, OSError):
                pass
        return defaults

    def set_settings(self, head, **kw):
        s = self.get_settings(head)
        s.update(kw)
        os.makedirs(self._head_dir(head), exist_ok=True)
        with open(self._settings_path(head), "w") as f:
            json.dump(s, f, indent=2)

    # -- barcode scanner config (per model) ----------------------------------
    def scanner_path(self, head):
        return os.path.join(self._head_dir(head), "scanner.yaml")

    def get_scanner(self, head):
        d = {"enabled": False, "prefix": "", "send_to_client": True,
             "auto_popup": True, "require_operator": False,
             "source": "scanner"}       # part scan: "scanner" | "camera"
        p = self.scanner_path(head)
        if os.path.isfile(p):
            try:
                with open(p) as f:
                    d.update(yaml.safe_load(f) or {})
            except yaml.YAMLError:
                pass
        d.pop("device", None)      # legacy hidraw path — no longer used
        if d.get("source") not in ("scanner", "camera"):
            d["source"] = "scanner"
        return d

    def set_scanner(self, head, **kw):
        d = self.get_scanner(head)
        d.update(kw)
        os.makedirs(self._head_dir(head), exist_ok=True)
        with open(self.scanner_path(head), "w") as f:
            yaml.dump(d, f, default_flow_style=False, sort_keys=False)
        return d

    # -- camera QR scanners (per model) ---------------------------------------
    # Only active when the model's part-scan source is "camera".  Stored in
    # <model>/qr_scanners.yaml, keyed by scene.  Exactly ONE may be the master:
    # the one the camera reads at the start of every cycle.
    def qr_path(self, head):
        return os.path.join(self._head_dir(head), "qr_scanners.yaml")

    def camera_qr_enabled(self, head):
        sc = self.get_scanner(head)
        return bool(sc.get("enabled")) and sc.get("source") == "camera"

    def get_qr_scanners(self, head):
        items = []
        p = self.qr_path(head)
        if os.path.isfile(p):
            try:
                with open(p) as f:
                    items = (yaml.safe_load(f) or {}).get("scanners") or []
            except yaml.YAMLError:
                items = []
        out = []
        for it in items:
            if isinstance(it, dict) and it.get("id") and it.get("scene"):
                it.setdefault("name", str(it["id"]))
                it.setdefault("roi_norm", None)
                it.setdefault("length", 0)
                it.setdefault("starts_with", "")
                it["master"] = bool(it.get("master", False))
                out.append(it)
        return out

    def _save_qr(self, head, items):
        os.makedirs(self._head_dir(head), exist_ok=True)
        with open(self.qr_path(head), "w") as f:
            yaml.dump({"scanners": items}, f, default_flow_style=False,
                      sort_keys=False)

    def qr_scanners_for_scene(self, head, scene):
        return [q for q in self.get_qr_scanners(head) if q["scene"] == scene]

    def get_master_qr(self, head, include_scene=None):
        """The model's single master QR.  A scanner whose scene was never
        saved (scene build cancelled) does not count - except the scene that
        is being built right now (include_scene)."""
        live = set(self._raw_parents(head))
        if include_scene:
            live.add(include_scene)
        for q in self.get_qr_scanners(head):
            if q["master"] and q["scene"] in live:
                return q
        return None

    def add_qr_scanner(self, head, scene, name, roi_norm, length=0,
                       starts_with="", master=False):
        items = self.get_qr_scanners(head)
        nums = [int(str(q["id"]).split("_")[-1]) for q in items
                if str(q["id"]).split("_")[-1].isdigit()]
        lost = []
        if master:                      # only ONE master per model: the old
            lost = [q["scene"] for q in items if q["master"]]   # one goes
            items = [q for q in items if not q["master"]]
        item = {"id": f"qr_{max(nums or [0]) + 1}", "scene": scene,
                "name": str(name), "master": bool(master),
                "roi_norm": ([float(v) for v in roi_norm]
                             if roi_norm else None),
                "length": int(length or 0),
                "starts_with": str(starts_with or "")}
        items.append(item)
        self._save_qr(head, items)
        for sc in lost:                 # its scene held nothing else
            self.drop_scene_if_empty(head, sc)
        return item

    def remove_qr_scanner(self, head, qid):
        gone = [q for q in self.get_qr_scanners(head) if q["id"] == qid]
        self._save_qr(head, [q for q in self.get_qr_scanners(head)
                             if q["id"] != qid])
        for q in gone:
            self.drop_scene_if_empty(head, q["scene"])

    def remove_qr_for_scene(self, head, scene):
        self._save_qr(head, [q for q in self.get_qr_scanners(head)
                             if q["scene"] != scene])

    # -- MES integration config (per model) ----------------------------------
    def mes_path(self, head):
        return os.path.join(self._head_dir(head), "mes.yaml")

    def mes_log_dir(self, head):
        d = os.path.join(self._head_dir(head), "mes_logs")
        os.makedirs(d, exist_ok=True)
        return d

    def get_mes(self, head):
        d = {
            "enabled": False,
            "mes_ip": "", "username": "", "password": "",
            "login_stage_name": "", "stage_id": "", "stage_name": "",
            "product_id": "", "product_name": "",
            "operator_id": "", "created_by": "", "machine_no": "",
            "file_format": "txt",
            "check_previous": True,       # ask MES about the station before
            "block_on_prev_fail": True,   # honoured in LOCKED (production) mode
            "upload_images": True,
            "defect_type": "Pin Bend",
            "validation_serials": [],     # MES disabled for these serials
        }
        p = self.mes_path(head)
        if os.path.isfile(p):
            try:
                with open(p) as f:
                    d.update(yaml.safe_load(f) or {})
            except yaml.YAMLError:
                pass
        # log/results folder always lives with the model
        d["results_dir"] = self.mes_log_dir(head)
        return d

    def set_mes(self, head, **kw):
        d = self.get_mes(head)
        d.update(kw)
        d.pop("results_dir", None)      # derived, never stored
        os.makedirs(self._head_dir(head), exist_ok=True)
        with open(self.mes_path(head), "w") as f:
            yaml.dump(d, f, default_flow_style=False, sort_keys=False)
        return self.get_mes(head)

    # -- OK/NG counters (per model, persisted) -------------------------------
    def _counters_path(self, head):
        return os.path.join(self._head_dir(head), "counters.json")

    def get_counters(self, head):
        d = {"cycle": {"ok": 0, "ng": 0}, "scenes": {}, "areas": {}}
        p = self._counters_path(head)
        if os.path.isfile(p):
            try:
                with open(p) as f:
                    saved = json.load(f) or {}
                for k in d:
                    if k in saved:
                        d[k] = saved[k]
                for k, v in saved.items():      # dashboard extras (recheck,
                    d.setdefault(k, v)          # mes): keep them on save
            except (json.JSONDecodeError, OSError):
                pass
        return d

    def add_result_counts(self, head, scope, results):
        """results: {scene: {area: {'ok': bool, ...}}}.
        Scene + area counters count on every run. The complete-cycle counter
        is NOT incremented here — a cycle completes when ALL scenes of the
        model have been run (see add_cycle_count)."""
        c = self.get_counters(head)
        for scene, areas in results.items():
            if not areas:
                continue
            s = c["scenes"].setdefault(scene, {"ok": 0, "ng": 0})
            s["ok" if all(r["ok"] for r in areas.values()) else "ng"] += 1
            for area, r in areas.items():
                a = c["areas"].setdefault(f"{scene}/{area}", {"ok": 0, "ng": 0})
                a["ok" if r["ok"] else "ng"] += 1
        with open(self._counters_path(head), "w") as f:
            json.dump(c, f, indent=2)
        return c

    def add_cycle_count(self, head, ok):
        """One complete cycle = every scene of the model has been run once
        (in any order / any combination of runs)."""
        c = self.get_counters(head)
        c["cycle"]["ok" if ok else "ng"] += 1
        with open(self._counters_path(head), "w") as f:
            json.dump(c, f, indent=2)
        return c

    def reset_counters(self, head):
        with open(self._counters_path(head), "w") as f:
            json.dump({"cycle": {"ok": 0, "ng": 0},
                       "scenes": {}, "areas": {}}, f, indent=2)

    def add_extra_count(self, head, group, key):
        """Small extra counters for the dashboard, e.g. ('recheck', 'saved')
        or ('mes', 'failed').  Kept in counters.json next to the others."""
        p = self._counters_path(head)
        c = {}
        if os.path.isfile(p):
            try:
                with open(p) as f:
                    c = json.load(f) or {}
            except (json.JSONDecodeError, OSError):
                c = {}
        g = c.setdefault(group, {})
        g[key] = int(g.get(key, 0)) + 1
        with open(p, "w") as f:
            json.dump(c, f, indent=2)

    def get_extra_counts(self, head, group):
        try:
            with open(self._counters_path(head)) as f:
                return dict((json.load(f) or {}).get(group) or {})
        except (OSError, json.JSONDecodeError):
            return {}

    # -- finished cycles (for the dashboard), last 300 kept ------------------
    def _cycles_path(self, head):
        return os.path.join(self._head_dir(head), "cycle_history.json")

    def get_cycles(self, head):
        try:
            with open(self._cycles_path(head)) as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def add_cycle_record(self, head, rec, keep=300):
        items = self.get_cycles(head)
        items.append(rec)
        try:
            with open(self._cycles_path(head), "w") as f:
                json.dump(items[-keep:], f)
        except OSError:
            pass

    def update_cycle_record(self, head, rid, **fields):
        """Change a stored cycle (found by its id), e.g. the MES state that
        is known only after the upload."""
        items = self.get_cycles(head)
        for rec in reversed(items):
            if rec.get("id") == rid:
                rec.update(fields)
                try:
                    with open(self._cycles_path(head), "w") as f:
                        json.dump(items, f)
                except OSError:
                    pass
                return rec
        return None


# ============================================================================
# QUICK INPUT SCAN BOX  (global always-on-top grab — replaces the hidraw
# reader).  While this box is open it takes a GLOBAL keyboard grab: no other
# window or application on the desktop receives keystrokes, so a
# keyboard-wedge barcode scanner (which is what almost every USB/BT scanner
# is) types straight into it.  Enter completes the scan and returns the text,
# Escape cancels.  No /dev/hidraw path, no root permissions, no udev rules.
# ============================================================================
class QuickScanInput(QDialog):
    """Floating, frameless, always-on-top single-line input with a system-wide
    keyboard grab.

    Qt::Popup makes X11 grab the keyboard and pointer for the whole session,
    which is exactly the behaviour we want for a scan step: the cursor is
    always in this field and nothing else can be typed into until Enter.

    Note: under a native Wayland session compositors deliberately refuse
    system-wide grabs.  The box still floats on top and still keeps focus, it
    just cannot lock other apps out.  Under Xorg / XWayland the grab is real.
    """

    UNLOCK_CODE = "##**1"     # scan/type this to close the box, like Esc —
                              # for stations with a scanner but no keyboard
    last_unlocked = False     # set by ask() after the box closes
    kiosk_check = staticmethod(lambda: False)   # App sets: keyboard locked?

    def __init__(self, parent=None, prompt="SCAN BARCODE",
                 sub="", timeout_s=0, width=620, initial=""):
        super().__init__(parent)
        self.value = None
        self.unlocked = False
        self._deadline = (time.time() + timeout_s) if timeout_s else 0.0
        self._timeout_s = timeout_s
        self.user_closed = False     # Enter / Esc / timeout / unlock code
        # A Qt::Popup is dropped by many window managers the moment they
        # move the focus (the box then vanished at once -> 'No ID scanned').
        # So: always a normal modal, frameless, always-on-top dialog that
        # pulls itself to the front (see _tick).  While the keyboard lock is
        # on, the lock hands the keys to the box.
        self._kiosk = bool(self.kiosk_check())
        self.setWindowFlags(Qt.WindowType.Dialog
                            | Qt.WindowType.FramelessWindowHint
                            | Qt.WindowType.WindowStaysOnTopHint)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setStyleSheet("QDialog { background-color: #14141a;"
                           " border: 2px solid #3b6ef5; border-radius: 8px; }")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 12, 18, 12)
        lay.setSpacing(6)

        self.title_lbl = QLabel(prompt)
        self.title_lbl.setStyleSheet("color: #ffd43b; font-size: 13pt;"
                                     " font-weight: bold;")
        self.title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.title_lbl)

        if sub:
            s = QLabel(sub)
            s.setStyleSheet(f"color: {C_MUTED}; font-size: 9pt;")
            s.setAlignment(Qt.AlignmentFlag.AlignCenter)
            s.setWordWrap(True)
            lay.addWidget(s)

        self.entry = QLineEdit()
        self.entry.setPlaceholderText("scan now… (or type and press Enter)")
        self.entry.setStyleSheet(
            f"background: {C_FIELD}; color: white; padding: 10px;"
            " border-radius: 6px; font-size: 15pt; font-weight: bold;"
            " font-family: Consolas, monospace;")
        self.entry.returnPressed.connect(self._submit)
        if initial:
            self.entry.setText(initial)
        lay.addWidget(self.entry)

        self.hint = QLabel("Enter = accept        Esc = cancel")
        self.hint.setStyleSheet(f"color: {C_FAINT}; font-size: 8pt;")
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.hint)

        self.setFixedWidth(width)
        self.adjustSize()
        self._place_top_center()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(150)

    # -- geometry ------------------------------------------------------------
    def _place_top_center(self):
        scr = QApplication.primaryScreen()
        g = scr.availableGeometry() if scr else None
        if g is None:
            return
        x = g.x() + (g.width() - self.width()) // 2
        y = g.y() + 70
        self.move(x, y)

    # -- lifecycle -----------------------------------------------------------
    def showEvent(self, e):
        super().showEvent(e)
        self.raise_()
        self.activateWindow()
        self.entry.setFocus(Qt.FocusReason.OtherFocusReason)
        self.entry.setCursorPosition(len(self.entry.text()))
        # Qt::Popup already grabs globally on X11; this keeps the caret nailed
        # to the field even if the popup grab is refused (Wayland fallback).
        if not self._kiosk:
            try:
                self.entry.grabKeyboard()
            except Exception:
                pass

    def _release(self):
        try:
            self.entry.releaseKeyboard()
        except Exception:
            pass
        self._timer.stop()

    def _submit(self):
        txt = self.entry.text().strip()
        if not txt:
            return
        if txt == self.UNLOCK_CODE:
            self.unlocked = True
            self._cancel()
            return
        self.value = txt
        self.user_closed = True
        self._release()
        self.accept()

    def _cancel(self):
        self.user_closed = True
        self.value = None
        self._release()
        self.reject()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape:
            self._cancel()
            return
        super().keyPressEvent(e)

    def mousePressEvent(self, e):
        # a Qt::Popup normally closes on any outside click — swallow it so the
        # box only ever leaves on Enter / Esc / timeout
        e.accept()

    def _to_front(self):
        """Stay visible and keep the caret in the field."""
        if not self.isVisible():
            return
        if not self.isActiveWindow():
            self.raise_()
            self.activateWindow()
            h = self.windowHandle()
            if h is not None:
                h.requestActivate()
        if not self.entry.hasFocus():
            self.entry.setFocus(Qt.FocusReason.OtherFocusReason)

    def _tick(self):
        self._to_front()
        if not self._deadline:
            return
        left = self._deadline - time.time()
        if left <= 0:
            self.hint.setText("timed out")
            self._cancel()
            return
        self.hint.setText(f"Enter = accept        Esc = cancel"
                          f"        ({int(left) + 1}s)")

    # -- convenience ---------------------------------------------------------
    @staticmethod
    def ask(parent=None, prompt="SCAN BARCODE", sub="", timeout_s=0,
            initial=""):
        """Open the box modally and return the scanned/typed text, or None."""
        for _try in range(6):
            dlg = QuickScanInput(parent, prompt=prompt, sub=sub,
                                 timeout_s=timeout_s, initial=initial)
            t0 = time.time()
            dlg.exec()
            QuickScanInput.last_unlocked = dlg.unlocked
            # closed by the system, not by the user (lost focus, refused
            # grab): open it again instead of reporting 'nothing scanned'
            if dlg.user_closed or time.time() - t0 > 1.5:
                break
            t1 = time.time()
            while time.time() - t1 < 0.25:
                QApplication.processEvents()
                time.sleep(0.01)
        return dlg.value


# ============================================================================
# MES INTEGRATION  (mes_client.MesClient wrapper)
#
# Everything here runs OFF the UI thread — MES calls are HTTP and would
# otherwise freeze the live view.  Results come back through callbacks that
# are marshalled onto the UI thread with app.after(0, ...).
#
# Per unit (serial number) two files are produced in <model>/mes_logs/:
#   <serial>_mes_log.txt      every API hit: time, URL, payload, response
#                             (written by MesClient itself)
#   <serial>_report_<ts>.txt  the detection report: per-area results plus the
#                             MES download link of every uploaded image, and
#                             the final stage-report response.  This is the
#                             file that gets uploaded and referenced by
#                             create_stage_report().
# ============================================================================
try:
    from mes_client import MesClient
    MES_AVAILABLE = True
    MES_IMPORT_ERR = ""
except Exception as _e:                      # requests missing, file missing…
    MesClient = None
    MES_AVAILABLE = False
    MES_IMPORT_ERR = str(_e)


class MesSession:
    """One MES client bound to one model."""

    def __init__(self, app, head, cfg):
        self.app = app
        self.head = head
        self.cfg = dict(cfg)
        self.client = MesClient(dict(cfg)) if MES_AVAILABLE else None
        self._lock = threading.Lock()
        self.logged_in = False
        self.last_msg = ""

    # -- plumbing ------------------------------------------------------------
    def available(self):
        return self.client is not None

    def update_cfg(self, cfg):
        self.cfg = dict(cfg)
        if self.client:
            self.client.update_config(dict(cfg))

    def set_operator(self, operator_id):
        """Use the Operator ID scanned when the model was opened, instead of
        the fixed one from mes.yaml, for every subsequent MES call."""
        if not operator_id:
            return
        self.cfg["operator_id"] = operator_id
        if self.client:
            self.client.cfg["operator_id"] = operator_id

    def _async(self, fn, cb, on_error=None):
        """Run fn() on a worker thread, deliver its return value to cb() on
        the UI thread.  on_error(text) builds the value passed to cb when fn
        raises, so each caller keeps its own return shape."""
        def run():
            try:
                res = fn()
            except Exception:
                txt = "MES error:\n" + traceback.format_exc()
                res = on_error(txt) if on_error else (False, txt)
            self.app.after(0, lambda: cb(res))
        threading.Thread(target=run, daemon=True).start()

    # -- API -----------------------------------------------------------------
    def login_async(self, cb):
        if not self.available():
            cb((False, f"mes_client not available ({MES_IMPORT_ERR})"))
            return

        def do():
            with self._lock:
                ok, msg = self.client.login()
                self.logged_in = ok
                return ok, msg
        self._async(do, cb)

    def logout(self):
        if self.available() and self.logged_in:
            try:
                with self._lock:
                    self.client.logout()
            except Exception:
                pass
            self.logged_in = False

    def check_previous_async(self, serial, cb):
        """cb((state, msg)) with state in pass | all_passed | fail | error."""
        if not self.available():
            cb(("error", f"mes_client not available ({MES_IMPORT_ERR})"))
            return

        def do():
            with self._lock:
                self.client.set_serial_log(serial)
                if not self.logged_in:
                    ok, msg = self.client.login()
                    self.logged_in = ok
                    if not ok:
                        return "error", f"MES login failed: {msg}"
                res = self.client.previous_stage_check_ex(serial)
                if res[0] == "error":
                    # the login may be stale (server restarted, link was
                    # down): log in once more and ask again
                    self.logged_in = False
                    ok, msg = self.client.login()
                    self.logged_in = ok
                    if ok:
                        res = self.client.previous_stage_check_ex(serial)
                return res
        self._async(do, cb, on_error=lambda t: ("error", t))

    def _upload(self, path, serial, status_label, ext):
        """upload_file() with the extension forced for this one call."""
        old = self.client.cfg.get("file_format")
        self.client.cfg["file_format"] = ext
        try:
            return self.client.upload_file(path, serial, status_label)
        finally:
            self.client.cfg["file_format"] = old

    def submit_cycle_async(self, bundle, cb):
        """Full end-of-cycle submission.

        bundle = {serial, ok, images:[(label, path)], report_lines:[str],
                  defects:[dict], report_path}

        Order (per the MES integration doc):
            1. upload every result image      -> download links
            2. append those links to the detection report, save it
            3. upload the report              -> report download link
            4. create_stage_report(...)       -> final MES response
            5. append the MES response to the report
        cb((ok, msg, report_path))
        """
        if not self.available():
            cb((False, f"mes_client not available ({MES_IMPORT_ERR})", None))
            return

        def do():
            with self._lock:
                serial = bundle["serial"]
                status_label = "PASS" if bundle["ok"] else "FAIL"
                self.client.set_serial_log(serial)
                if not self.logged_in:
                    ok, msg = self.client.login()
                    self.logged_in = ok
                    if not ok:
                        return False, f"MES login failed: {msg}", None

                lines = list(bundle["report_lines"])
                img_links = []
                lines.append("")
                lines.append("-" * 66)
                lines.append("IMAGES UPLOADED TO MES")
                lines.append("-" * 66)
                if bundle["images"]:
                    for label, path in bundle["images"]:
                        ext = os.path.splitext(path)[1].lstrip(".") or "jpg"
                        ok_up, link = self._upload(path, serial,
                                                   status_label, ext)
                        if ok_up:
                            img_links.append((label, link))
                            lines.append(f"{label:<22} {os.path.basename(path)}")
                            lines.append(f"{'':<22} link: {link}")
                        else:
                            lines.append(f"{label:<22} "
                                         f"{os.path.basename(path)}")
                            lines.append(f"{'':<22} UPLOAD FAILED: {link}")
                else:
                    lines.append("(image upload disabled or no images)")

                # 2. write the report with the image links in it
                report_path = bundle["report_path"]
                with open(report_path, "w", encoding="utf-8") as fh:
                    fh.write("\n".join(lines) + "\n")

                # 3. upload the report itself
                ext = self.cfg.get("file_format") or "txt"
                ok_rep, report_link = self._upload(report_path, serial,
                                                   status_label, ext)
                if not ok_rep:
                    with open(report_path, "a", encoding="utf-8") as fh:
                        fh.write(f"\nREPORT UPLOAD FAILED: {report_link}\n")
                    return (False, f"report upload failed: {report_link}",
                            report_path)

                # 4. stage report
                ok_sr, msg = self.client.create_stage_report(
                    serial_no=serial,
                    status=bool(bundle["ok"]),
                    download_link=report_link,
                    defects=bundle.get("defects") or None)

                # 5. close the report off with the MES answer
                with open(report_path, "a", encoding="utf-8") as fh:
                    fh.write("\n" + "-" * 66 + "\n")
                    fh.write("MES STAGE REPORT\n")
                    fh.write("-" * 66 + "\n")
                    fh.write(f"report download link : {report_link}\n")
                    fh.write(f"status sent          : {status_label}\n")
                    fh.write(f"MES response         : "
                             f"{'OK' if ok_sr else 'ERROR'} — {msg}\n")
                    fh.write(f"time                 : "
                             f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")
                if not ok_sr:
                    self.logged_in = False     # log in again next time
                return ok_sr, msg, report_path

        def failed(t):
            self.logged_in = False
            return False, t, None
        self._async(do, cb, on_error=failed)


# ============================================================================
# GLOBAL COMM SETTINGS + PER-MODEL COMM CONFIG
# ============================================================================
COMM_PROTOCOLS = [("tcp_server", "TCP server  (text signals)"),
                  ("siemens_s7", "Siemens S7 PLC  (snap7, port 102)")]
PROTOCOL_NAME = dict(COMM_PROTOCOLS)


class GlobalCommSettings:
    """models/comm_global.yaml.  `protocol` chooses the engine; the settings
    of every protocol are kept, so switching back loses nothing."""

    def __init__(self):
        self.data = {
            "protocol": "tcp_server",
            # --- TCP server (text lines) ---
            "connection": {"ip": "192.168.0.50", "port": 2000},
            "handshake": {"enabled": True, "ping": "PING", "reply": "PONG"},
            # --- Siemens S7 PLC (we are the client, the PLC the server) ---
            "s7": {"ip": "192.168.0.1", "rack": 0, "slot": 1, "port": 102,
                   "poll_ms": 20,
                   # open the model whose Select signal is already TRUE in
                   # the PLC when we connect
                   "select_on_connect": True,
                   # write 0 into the model's result words when a scene
                   # trigger arrives (normally the PLC clears them itself)
                   "reset_outputs": False,
                   "heartbeat": {"address": "", "period_s": 0.5, "max": 100,
                                 "only_camera_ok": True}},
        }
        self.load()

    def load(self):
        if os.path.isfile(GLOBAL_COMM_PATH):
            try:
                with open(GLOBAL_COMM_PATH) as f:
                    saved = yaml.safe_load(f) or {}
                self.data["connection"].update(saved.get("connection") or {})
                self.data["handshake"].update(saved.get("handshake") or {})
                if saved.get("protocol") in PROTOCOL_NAME:
                    self.data["protocol"] = saved["protocol"]
                s7 = dict(saved.get("s7") or {})
                hb = s7.pop("heartbeat", None) or {}
                self.data["s7"].update(s7)
                self.data["s7"]["heartbeat"].update(hb)
            except yaml.YAMLError:
                pass

    def save(self):
        os.makedirs(os.path.dirname(GLOBAL_COMM_PATH), exist_ok=True)
        with open(GLOBAL_COMM_PATH, "w") as f:
            yaml.dump(self.data, f, default_flow_style=False, sort_keys=False)


def comm_protocols(app):
    """The PLC has its own window now; the old choice is shown only
    while it is still in use."""
    return [p for p in COMM_PROTOCOLS
            if p[0] != "siemens_s7" or app.engine.protocol == p[0]]


class CommConfig:
    """models/heads/<model>/communication.yaml — yaml keys keep the old names
    (head/parents/children/PLC) so existing files still load; only the UI
    wording is model/scene/area/client."""

    HEAD_FIELDS = ["SELECT", "OK", "NG"]
    PARENT_FIELDS = ["PLC", "OK", "NG"]
    CHILD_FIELDS = ["OK", "NG"]
    # camera-QR node (only when part-scan source = camera AND a master QR
    # exists):  REQ = we send it when the operator presses SCAN QR,
    #           TRIGGER = client sends it -> camera reads now,
    #           OK / NG = we send the read result
    QR_FIELDS = ["REQ", "TRIGGER", "OK", "NG"]
    # client messages that open a popup (all optional):
    #   BACK        = exact signal -> popup "go back to models / continue"
    #   ERROR_PREFIX / WARN_PREFIX = any message that STARTS with it is shown
    #   in a popup (with the text after the prefix) and asks the same
    #   MES_FAIL    = we send it instead of the last scene's result when
    #                 the MES upload of the part failed
    EVENT_FIELDS = ["ASK_MODEL", "BACK", "ERROR_PREFIX", "WARN_PREFIX",
                    "MES_FAIL"]

    def __init__(self, heads: HeadManager, head_name: str):
        self.heads = heads
        self.head = head_name
        self.path = heads.comm_yaml_path(head_name)
        self.data = self.load()

    def _defaults(self):
        structure = self.heads.structure(self.head)
        d = {"head": {"SELECT": "", "OK": "", "NG": ""},
             "qr": {"REQ": "", "TRIGGER": "", "OK": "", "NG": ""},
             "events": {"ASK_MODEL": "", "BACK": "", "ERROR_PREFIX": "",
                        "WARN_PREFIX": "", "MES_FAIL": ""},
             "parents": {}}
        for p, children in structure.items():
            d["parents"][p] = {
                "PLC": "", "OK": "", "NG": "",
                "area_wise": True, "combine": True,
                "children": {c: {"PLC": "", "OK": "", "NG": ""}
                             for c in children},
            }
        return d

    def load(self):
        base = self._defaults()
        if os.path.isfile(self.path):
            try:
                with open(self.path) as f:
                    saved = yaml.safe_load(f) or {}
            except yaml.YAMLError:
                saved = {}
            if "head" in saved:
                for k, v in (saved["head"] or {}).items():
                    if k in base["head"]:
                        base["head"][k] = v
            for k, v in (saved.get("qr") or {}).items():
                if k in base["qr"]:
                    base["qr"][k] = v
            for k, v in (saved.get("events") or {}).items():
                if k in base["events"]:
                    base["events"][k] = v
            for p, pconf in (saved.get("parents") or {}).items():
                if p not in base["parents"]:
                    continue
                children_saved = (pconf or {}).pop("children", {}) or {}
                base["parents"][p].update(pconf or {})
                for c, cconf in children_saved.items():
                    if c in base["parents"][p]["children"]:
                        base["parents"][p]["children"][c].update(cconf or {})
        return base

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w") as f:
            yaml.dump(self.data, f, default_flow_style=False, sort_keys=False)

    def qr_required(self):
        """Camera part-scan with a master QR -> the QR signals must be set."""
        return bool(self.heads.camera_qr_enabled(self.head)
                    and self.heads.get_master_qr(self.head))

    def missing_fields(self):
        miss = []
        for f in self.HEAD_FIELDS:
            if not str(self.data["head"].get(f, "")).strip():
                miss.append(f"model.{f}")
        if self.qr_required():
            for f in self.QR_FIELDS:
                if not str(self.data["qr"].get(f, "")).strip():
                    miss.append(f"qr.{f}")
        for p, pc in self.data["parents"].items():
            for f in self.PARENT_FIELDS:
                if not str(pc.get(f, "")).strip():
                    miss.append(f"{p}.{f}")
            if pc.get("area_wise", True):
                for c, cc in pc["children"].items():
                    for f in self.CHILD_FIELDS:
                        if not str(cc.get(f, "")).strip():
                            miss.append(f"{p}/{c}.{f}")
        # scanner (quick-input): nothing to configure — no device needed
        return miss

    def total_fields(self):
        n = len(self.HEAD_FIELDS)
        if self.qr_required():
            n += len(self.QR_FIELDS)
        for p, pc in self.data["parents"].items():
            n += len(self.PARENT_FIELDS)
            if pc.get("area_wise", True):
                n += len(self.CHILD_FIELDS) * len(pc["children"])
        return n

    def progress(self):
        miss = self.missing_fields()
        total = self.total_fields()
        return total - len(miss), total, miss


def other_signals(app, head):
    """{model: (signals, camera QR used)} of every other model."""
    return {h: (CommConfig(app.heads, h).data,
                app.heads.camera_qr_enabled(h))
            for h in app.heads.list_heads() if h != head}


def copy_settings(parent, app, head, preset):
    """Window: copy settings of another model -> set of what was copied
    ("cameras", "mes", "comm")."""
    if not [h for h in app.heads.list_heads() if h != head]:
        Message.info(parent, "NO OTHER MODEL",
                     "There is no other model to copy from.")
        return set()
    dlg = station_extras_ui.CopySettingsDialog(
        parent, sys.modules[__name__], app, head, preset)
    dlg.exec()
    if "cameras" in dlg.done_parts:
        app.camera.release()         # opened again with the new cameras
    return dlg.done_parts


# ============================================================================
# COMM LOG + ENGINE  (CLIENT wording)
# ============================================================================
class CommLog:
    def __init__(self, maxlen=800):
        self.entries = deque(maxlen=maxlen)
        self.seq = 0
        self._lock = threading.Lock()
        os.makedirs(COMM_LOG_DIR, exist_ok=True)

    def _file(self):
        day = datetime.date.today().isoformat()
        return os.path.join(COMM_LOG_DIR, f"comm_{day}.log")

    def add(self, kind, text):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"{ts} | {kind:<3} | {text}"
        with self._lock:
            self.seq += 1
            self.entries.append((self.seq, line))
            try:
                with open(self._file(), "a") as f:
                    f.write(datetime.date.today().isoformat() + " "
                            + line + "\n")
            except OSError:
                pass

    def since(self, last_seq):
        with self._lock:
            return [(s, t) for s, t in self.entries if s > last_seq]


class CommEngine:
    RETRY_S = 3

    def __init__(self, app, settings: GlobalCommSettings, log: CommLog):
        self.app = app
        self.settings = settings
        self.log = log
        self.enabled = False
        self._srv = None
        self._clients = []
        self._lock = threading.Lock()
        self._gen = 0
        self._listen_alerted = False

    # -- popups (thread-safe: always marshalled onto the UI thread) ---------
    def _popup(self, key, title, text):
        self.app.after(0, lambda: self.app.alert(key, title, text))

    def _popup_clear(self, *keys):
        def go():
            for k in keys:
                self.app.clear_alert(k)
        self.app.after(0, go)

    def _check_no_client(self, gen):
        if self.enabled and gen == self._gen and self.client_count() == 0 \
                and not self._listen_alerted:
            conn = self.settings.data["connection"]
            self.log.add("ERR", "no client connected")
            self._popup("comm_noclient", "MACHINE NOT CONNECTED",
                        "Reason: machine is off or its cable is out.")

    def client_count(self):
        with self._lock:
            return len(self._clients)

    def status_text(self):
        if not self.enabled:
            return "Machine connection is OFF"
        conn = self.settings.data["connection"]
        hs = self.settings.data["handshake"]
        n = self.client_count()
        cl = (f"{n} machine connected" if n
              else "waiting for the machine to connect")
        return (f"{cl}  ·  {conn.get('ip')}:{conn.get('port')}"
                f"  ·  handshake {'ON' if hs.get('enabled') else 'OFF'}")

    def start(self):
        if self.enabled:
            return
        self.enabled = True
        self._gen += 1
        threading.Thread(target=self._serve, args=(self._gen,),
                         daemon=True).start()
        self.log.add("EVT", "communication ENABLED")
        wait = float(self.app.app_config.data["health"]
                     .get("comm_no_client_s", 10))
        if wait > 0:
            g = self._gen
            self.app.after(int(wait * 1000), lambda: self._check_no_client(g))

    def stop(self):
        if not self.enabled:
            return
        self.enabled = False
        self._gen += 1
        try:
            if self._srv:
                self._srv.close()
        except OSError:
            pass
        with self._lock:
            for c in self._clients:
                try:
                    c.close()
                except OSError:
                    pass
            self._clients = []
        self._srv = None
        self._listen_alerted = False
        self._popup_clear("comm_listen", "comm_client", "comm_noclient")
        self.log.add("EVT", "communication DISABLED")

    def _serve(self, gen):
        while self.enabled and gen == self._gen:
            conn_cfg = self.settings.data["connection"]
            ip = str(conn_cfg.get("ip", "192.168.0.50")).strip() or "0.0.0.0"
            try:
                port = int(conn_cfg.get("port", 2000))
            except (TypeError, ValueError):
                self.log.add("ERR", "invalid port in settings — comm stopped")
                self.enabled = False
                return
            try:
                srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                srv.bind((ip, port))
                srv.listen(4)
                srv.settimeout(0.5)
            except OSError as e:
                self.log.add("ERR", f"cannot listen on {ip}:{port} ({e}) — "
                                    f"retrying in {self.RETRY_S}s")
                if not self._listen_alerted:
                    self._listen_alerted = True
                    self._popup("comm_listen", "CONNECTION FAILED",
                                "Reason: network cable is out or the IP "
                                f"address changed ({ip}).")
                for _ in range(self.RETRY_S * 2):
                    if not (self.enabled and gen == self._gen):
                        return
                    time.sleep(0.5)
                continue
            self._srv = srv
            self._listen_alerted = False
            self._popup_clear("comm_listen")
            self.log.add("EVT", f"listening on {ip}:{port}")
            try:
                while self.enabled and gen == self._gen:
                    try:
                        conn, addr = srv.accept()
                    except socket.timeout:
                        continue
                    except OSError:
                        break
                    with self._lock:
                        self._clients.append(conn)
                    self.log.add("EVT",
                                 f"client connected from {addr[0]}:{addr[1]}")
                    self._popup_clear("comm_client", "comm_noclient")
                    threading.Thread(target=self._client_loop,
                                     args=(conn, addr, gen),
                                     daemon=True).start()
            finally:
                try:
                    srv.close()
                except OSError:
                    pass
        self.log.add("EVT", "listener stopped")

    def _client_loop(self, conn, addr, gen):
        buf = b""
        conn.settimeout(0.5)
        while self.enabled and gen == self._gen:
            try:
                chunk = conn.recv(1024)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self.handle_incoming(line.decode(errors="ignore").strip(),
                                     source=f"CLIENT {addr[0]}")
            if buf and b"\n" not in buf and len(buf) < 512:
                self.handle_incoming(buf.decode(errors="ignore").strip(),
                                     source=f"CLIENT {addr[0]}")
                buf = b""
        with self._lock:
            if conn in self._clients:
                self._clients.remove(conn)
        try:
            conn.close()
        except OSError:
            pass
        self.log.add("EVT", f"client {addr[0]} disconnected "
                            "(will accept reconnection)")
        if self.enabled and gen == self._gen:
            def tell():
                # only while a part is being processed; between parts the
                # machine may go away quietly (it is logged and shown in
                # the status line)
                if self.app.process_running():
                    self.app.alert("comm_client", "MACHINE DISCONNECTED",
                                   "Reason: machine is off or its cable is "
                                   "out.")
                else:
                    self.log.add("EVT", "no popup - no part was being "
                                        "processed")
            self.app.after(0, tell)

    def handle_incoming(self, text, source="SIM"):
        if not text:
            return
        self.log.add("IN", f"[{source}] '{text}'")
        hs = self.settings.data["handshake"]
        if hs.get("enabled") and text == str(hs.get("ping", "")).strip() and text:
            self.send(hs.get("reply", ""), why="handshake reply")
            return
        scope = self.app.build_trigger_map().get(text)
        if scope is None:
            # not an exact signal: is it an ERROR... / WARNING... message?
            self.app.after(0, lambda: self.app.client_message(text, source))
            return
        self.app.after(0, lambda: self.app.dispatch_comm_trigger(scope, source))

    def simulate(self, text):
        self.handle_incoming(text, source="SIM")

    def send(self, signal, why=""):
        signal = str(signal or "").strip()
        if not signal:
            return 0
        data = (signal + "\n").encode()
        n = 0
        with self._lock:
            for c in list(self._clients):
                try:
                    c.sendall(data)
                    n += 1
                except OSError:
                    pass
        tgt = f"-> {n} client(s)" if n else "(no client connected, logged only)"
        self.log.add("OUT", f"'{signal}'  [{why}]  {tgt}")
        return n

    def send_results(self, cfg: CommConfig, scope, results):
        pdata = cfg.data["parents"]
        all_parent_ok = []
        for p, childres in results.items():
            pc = pdata.get(p, {})
            child_oks = []
            for c, r in childres.items():
                child_oks.append(r["ok"])
                if pc.get("area_wise", True):
                    cc = pc.get("children", {}).get(c, {})
                    self.send(cc.get("OK") if r["ok"] else cc.get("NG"),
                              why=f"{p}/{c} {'OK' if r['ok'] else 'NG'}")
            p_ok = bool(child_oks) and all(child_oks)
            all_parent_ok.append(p_ok)
            if pc.get("combine", True):
                self.send(pc.get("OK") if p_ok else pc.get("NG"),
                          why=f"{p} {'OK' if p_ok else 'NG'}")
        if scope and scope[0] == "head":
            h_ok = bool(all_parent_ok) and all(all_parent_ok)
            hc = cfg.data["head"]
            self.send(hc.get("OK") if h_ok else hc.get("NG"),
                      why=f"MODEL {'OK' if h_ok else 'NG'}")


# ============================================================================
# SIEMENS S7 ENGINE  -  same calls as CommEngine, but we are the CLIENT of a
# Siemens PLC (S7comm, port 102).  The signals in communication.yaml are PLC
# addresses instead of text lines (syntax: plc_s7.py):
#   IN   DB1.DBW4=1                 fires once when DBW4 becomes 1
#        DB1.DBW4=1 > DB1.DBW10=1   ... and writes the ACK straight away
#   OUT  DB1.DBW6=1   /   DB1.DBW6=2; DB1.DBW30=1   /   DB1.S46.254=<text>
# One thread polls every IN address (grouped into few block reads) and
# detects the rising edge; one thread does every write in order, so the UI
# never waits for the PLC.  An address used as an IN signal is never
# written by us (the model Select signal is read-only for the vision).
# ============================================================================
S7_SIGNAL_HINT = (
    "Siemens S7 signals:\n"
    "IN  (we watch):  DB1.DBW4=1   fires when DBW4 becomes 1\n"
    "     add an ACK:  DB1.DBW4=1 > DB1.DBW10=1\n"
    "OUT (we write):  DB1.DBW6=1    several:  DB1.DBW6=2; DB1.DBW30=1\n"
    "Types: DBX0.0 bool · DBB byte · DBW int · DBD dint · DBR real ·\n"
    "S46.254 = STRING[254] (as prefix:  DB1.S46.254=  + the text)")


class S7Engine(CommEngine):
    MAP_CHECK_S = 1.0          # look for changed communication.yaml files

    def __init__(self, app, settings, log, client_factory=None):
        super().__init__(app, settings, log)
        self.link = plc_s7.S7Link(client_factory)
        self._connected = False
        self._conds = []           # [(Condition, scope, text)]
        self._inputs = set()       # address keys we only read
        self._prev = {}            # text -> matched at the last read
        self._map_sig = None
        self._map_t = 0.0
        self._bad_seen = set()
        self._hb_n = 0
        self._hb_t = 0.0
        self._hb_bad = ""
        self._q = None
        self.last_values = {}

    def _cfg(self):
        return self.settings.data["s7"]

    # -- state ---------------------------------------------------------------
    def client_count(self):
        return 1 if (self.enabled and self._connected) else 0

    def status_text(self):
        c = self._cfg()
        if not self.enabled:
            return "PLC connection is OFF  ·  Siemens S7"
        st = ("PLC connected" if self._connected
              else "connecting to the PLC...")
        hb = str(c["heartbeat"].get("address", "")).strip()
        return (f"{st}  ·  S7 {c.get('ip')}  rack {c.get('rack')} / slot "
                f"{c.get('slot')}  ·  {len(self._conds)} input signal(s)"
                + (f"  ·  heartbeat {hb}" if hb else ""))

    def _check_no_client(self, gen):
        if self.enabled and gen == self._gen and not self._connected \
                and not self._listen_alerted:
            self.log.add("ERR", "PLC not connected")
            self._popup("comm_noclient", "PLC NOT CONNECTED",
                        "Reason: the PLC is off, its cable is out or its IP "
                        f"address is wrong ({self._cfg().get('ip')}).")

    # -- start / stop --------------------------------------------------------
    def start(self):
        if self.enabled:
            return
        import queue
        self.enabled = True
        self._gen += 1
        self._q = queue.Queue()
        self._map_sig = None
        g = self._gen
        threading.Thread(target=self._poll_loop, args=(g,),
                         daemon=True).start()
        threading.Thread(target=self._write_loop, args=(g, self._q),
                         daemon=True).start()
        self.log.add("EVT", "communication ENABLED (Siemens S7)")
        wait = float(self.app.app_config.data["health"]
                     .get("comm_no_client_s", 10))
        if wait > 0:
            self.app.after(int(wait * 1000), lambda: self._check_no_client(g))

    def stop(self):
        if not self.enabled:
            return
        self.enabled = False
        self._gen += 1
        if self._q is not None:
            self._q.put(None)
        self.link.disconnect()
        self._connected = False
        self._listen_alerted = False
        self._popup_clear("comm_listen", "comm_client", "comm_noclient")
        self.log.add("EVT", "communication DISABLED")

    def _alive(self, gen):
        return self.enabled and gen == self._gen

    def _sleep(self, s, gen):
        end = time.time() + s
        while self._alive(gen) and time.time() < end:
            time.sleep(min(0.1, max(0.0, end - time.time())))

    # -- which addresses to watch (rebuilt when a yaml file changes) --------
    def _map_signature(self):
        sig = []
        heads = self.app.heads
        for h in heads.list_heads():
            for fn in ("comm_yaml_path", "scanner_path", "qr_path"):
                try:
                    p = getattr(heads, fn)(h)
                    sig.append((p, os.path.getmtime(p)))
                except (OSError, AttributeError, TypeError):
                    sig.append((h, fn, None))
        return tuple(sig)

    def _rebuild_map(self, force=False):
        now = time.time()
        if not force and now - self._map_t < self.MAP_CHECK_S:
            return
        self._map_t = now
        sig = self._map_signature()
        if not force and sig == self._map_sig:
            return
        self._map_sig = sig
        conds, inputs = [], set()
        for text, scope in self.app.build_trigger_map().items():
            try:
                cond = plc_s7.parse_condition(text)
            except ValueError as e:
                if text not in self._bad_seen:
                    self._bad_seen.add(text)
                    self.log.add("ERR", f"'{text}' ignored - {e}")
                continue
            conds.append((cond, scope, text))
            inputs.add(cond.addr.key)
        self._conds, self._inputs = conds, inputs
        self._prev = {t: v for t, v in self._prev.items()
                      if any(t == c[2] for c in conds)}
        self.log.add("EVT", f"watching {len(conds)} PLC input signal(s)")

    # -- the poll thread -----------------------------------------------------
    def _poll_loop(self, gen):
        while self._alive(gen):
            c = self._cfg()
            if not self._connected:
                try:
                    self.link.connect(c.get("ip"), c.get("rack", 0),
                                      c.get("slot", 1), c.get("port", 102))
                except Exception as e:
                    if not self._listen_alerted:
                        self._listen_alerted = True
                        self.log.add("ERR", f"cannot connect to the PLC "
                                            f"{c.get('ip')} ({e}) - retrying "
                                            f"every {self.RETRY_S}s")
                        self._popup("comm_listen", "PLC NOT CONNECTED",
                                    "Reason: the PLC is off, its cable is "
                                    "out or its IP address changed "
                                    f"({c.get('ip')}).")
                    self._sleep(self.RETRY_S, gen)
                    continue
                if not self._alive(gen):
                    self.link.disconnect()
                    return
                self._connected = True
                self._listen_alerted = False
                self._prev = {}                 # first look after connect
                self._popup_clear("comm_listen", "comm_client",
                                  "comm_noclient")
                self.log.add("EVT", f"connected to PLC {self.link.target}")
            try:
                self._rebuild_map()
                addrs = [cond.addr for cond, _, _ in self._conds]
                vals = self.link.read_many(addrs) if addrs else {}
                self.last_values = vals
                self._edges(vals)
                self._heartbeat()
            except Exception as e:
                self._lost(e, gen)
                continue
            self._sleep(max(5, int(c.get("poll_ms", 20))) / 1000.0, gen)
        self.link.disconnect()

    def _lost(self, err, gen):
        if not self._connected:
            return
        self._connected = False
        self.log.add("ERR", f"PLC connection lost ({err}) - reconnecting")
        if not self._alive(gen):
            return

        def tell():
            if self.app.process_running():
                self.app.alert("comm_client", "PLC DISCONNECTED",
                               "Reason: the PLC is off or its cable is out.")
        self.app.after(0, tell)

    def _edges(self, vals):
        c = self._cfg()
        fire = []
        for cond, scope, text in self._conds:
            now = cond.matches(vals.get(cond.addr.key))
            was = self._prev.get(text)
            self._prev[text] = now
            if not now:
                continue
            if was is None:                    # first read after connecting
                if scope[0] == "select" and c.get("select_on_connect", True):
                    fire.append((cond, scope, text))
                continue
            if not was:                        # FALSE -> TRUE: rising edge
                fire.append((cond, scope, text))
        fire.sort(key=lambda f: 0 if f[1][0] == "select" else 1)
        for cond, scope, text in fire:
            self._fire(cond, scope, text, vals.get(cond.addr.key))

    def _fire(self, cond, scope, text, value):
        src = f"PLC {self._cfg().get('ip')}"
        self.log.add("IN", f"[{src}] {cond.addr.text} = {value}  -> '{text}'")
        for a, v in cond.ack:
            self._enqueue(a, v, "ACK")
        if self._cfg().get("reset_outputs"):
            head = scope[1] if scope[0] == "run" else None
            if scope[0] == "multi":
                head = self.app._running_head()
                head = head if scope[1].get(head, ("",))[0] == "run" \
                    else None
            if head:
                self._reset_outputs(head)
        self.app.after(0, lambda s=scope: self.app.dispatch_comm_trigger(
            s, src))

    def _reset_outputs(self, head):
        d = CommConfig(self.app.heads, head).data
        texts = [d["head"].get("OK"), d["head"].get("NG")]
        for pc in d["parents"].values():
            texts += [pc.get("OK"), pc.get("NG")]
            for cc in pc["children"].values():
                texts += [cc.get("OK"), cc.get("NG")]
        done = {}
        for t in texts:
            try:
                for a, _ in plc_s7.parse_writes(t or ""):
                    if a.kind != "S" and a.key not in self._inputs:
                        done[a.key] = a
            except ValueError:
                pass
        for a in done.values():
            self._enqueue(a, False if a.kind == "X" else 0, "reset")
        if done:
            self.log.add("OUT", f"reset {len(done)} result address(es) of "
                                f"'{head}' to 0")

    def _heartbeat(self):
        hb = self._cfg()["heartbeat"]
        txt = str(hb.get("address", "") or "").strip()
        if not txt:
            return
        now = time.time()
        if now - self._hb_t < max(0.1, float(hb.get("period_s", 0.5))):
            return
        self._hb_t = now
        if hb.get("only_camera_ok", True) and \
                not self.app._health.get("camera", True):
            return
        try:
            a = plc_s7.parse_addr(txt)
        except ValueError as e:
            if self._hb_bad != txt:
                self._hb_bad = txt
                self.log.add("ERR", f"heartbeat: {e}")
            return
        self._hb_n = 1 if self._hb_n >= int(hb.get("max", 100)) \
            else self._hb_n + 1
        self.link.write(a, bool(self._hb_n % 2) if a.kind == "X"
                        else self._hb_n)

    # -- writes: one thread, in order ----------------------------------------
    def _enqueue(self, addr, value, why):
        if self._q is not None:
            self._q.put((addr, value, why))

    def _write_loop(self, gen, q):
        import queue
        while self._alive(gen):
            try:
                item = q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None or not self._alive(gen):
                return
            addr, value, why = item
            if not self._connected:
                self.log.add("ERR", f"{addr.text} = {value!r} NOT written "
                                    f"[{why}] - PLC not connected")
                continue
            try:
                self.link.write(addr, value)
            except Exception as e:
                self.log.add("ERR", f"{addr.text} = {value!r} write FAILED "
                                    f"[{why}] ({e})")
                self._lost(e, gen)

    def send(self, signal, why=""):
        signal = str(signal or "").strip()
        if not signal:
            return 0
        try:
            writes = plc_s7.parse_writes(signal)
        except ValueError as e:
            self.log.add("ERR", f"'{signal}' [{why}] is not a PLC write - {e}")
            return 0
        if not (self.enabled and self._connected):
            self.log.add("OUT", f"'{signal}'  [{why}]  (PLC not connected, "
                                "logged only)")
            return 0
        n = 0
        for a, v in writes:
            if a.key in self._inputs:
                self.log.add("EVT", f"{a.text} not written [{why}] - it is "
                                    "an IN signal (read only)")
                continue
            self._enqueue(a, v, why)
            n += 1
        if n:
            self.log.add("OUT", f"'{signal}'  [{why}]  -> PLC")
        return 1 if n else 0

    # -- monitor helpers -----------------------------------------------------
    def simulate(self, text):
        """The trigger text itself, or 'DB1.DBW4=1' = pretend the PLC
        wrote that value."""
        text = str(text or "").strip()
        if not text:
            return
        self.log.add("IN", f"[SIM] '{text}'")
        scope = self.app.build_trigger_map().get(text)
        if scope is None:
            self._rebuild_map(force=True)
            try:
                for a, v in plc_s7.parse_writes(text):
                    for cond, sc, _ in self._conds:
                        if cond.addr.key == a.key and cond.matches(v):
                            scope = sc
                            break
            except ValueError:
                pass
        if scope is None:
            self.app.after(0, lambda: self.app.client_message(text, "SIM"))
            return
        self.app.after(0, lambda: self.app.dispatch_comm_trigger(scope,
                                                                 "SIM"))

    def read_now(self, text):
        """(ok, text) - read one address now (Monitor: Test read)."""
        if not self._connected:
            return False, "PLC not connected"
        try:
            return True, repr(self.link.read(plc_s7.parse_addr(text)))
        except Exception as e:
            return False, str(e)


class CommRouter:
    """app.engine.  Keeps one engine per protocol and passes every call to
    the one chosen in the Monitor (models/comm_global.yaml 'protocol'), so
    the rest of the program never needs to know which one runs."""

    def __init__(self, app, settings, log):
        self.settings = settings
        self.log = log
        self.engines = {"tcp_server": CommEngine(app, settings, log),
                        "siemens_s7": S7Engine(app, settings, log)}

    @property
    def protocol(self):
        p = self.settings.data.get("protocol", "tcp_server")
        return p if p in self.engines else "tcp_server"

    @property
    def active(self):
        return self.engines[self.protocol]

    def set_protocol(self, protocol):
        """Switch engines.  Communication stays ON if it was ON."""
        if protocol not in self.engines or protocol == self.protocol:
            return
        was_on = self.active.enabled
        self.active.stop()
        self.settings.data["protocol"] = protocol
        self.settings.save()
        self.log.add("EVT", f"protocol -> {PROTOCOL_NAME[protocol]}")
        if was_on:
            self.active.start()

    def __getattr__(self, name):
        if name in ("engines", "settings", "log"):
            raise AttributeError(name)
        return getattr(self.active, name)


def run_detection(res_call):
    if isinstance(res_call, tuple) and len(res_call) == 3:
        return res_call
    matches, output = res_call
    return matches, output, None


# ============================================================================
# Camera thread
# ============================================================================
class CameraFeed:
    def __init__(self, frame_scale=0.6):
        self.frame_scale = frame_scale
        self._cams = None
        self._latest = None
        self._lock = threading.Lock()
        self._running = False
        self._error = None
        # full-resolution frames for QR reading (the 0.6-scaled preview would
        # throw away exactly the detail a small QR needs).  Kept only while a
        # screen that needs them sets keep_raw, so nothing is copied otherwise.
        self.keep_raw = False
        self._latest_raw = None
        self._raw_seq = 0
        self._reset_cb = None
        self._reset_req = False
        self._thread = None

    def release(self):
        """Stop the grab thread and let go of the camera(s), so the Camera
        Setup screen can open them.  start() opens them again."""
        self._running = False
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=3.0)
        self._thread = None
        for c in (self._cams or []):
            try:
                c.close()
            except Exception:
                pass
        self._cams = None
        with self._lock:
            self._latest = None
            self._latest_raw = None

    def is_usb(self):
        return bool(self._cams) and getattr(self._cams[0], "camtype",
                                            "") == "usbcam"

    def reset_camera(self, cb=None):
        """Ask the grab thread to reset the camera to its default settings.
        cb(ok, message) is called from that thread when done."""
        if not self._running or not self._cams:
            if cb:
                cb(False, "camera is not running")
            return
        self._reset_cb = cb
        self._reset_req = True

    def _do_reset(self):
        cam = self._cams[0]
        try:
            if getattr(cam, "camtype", "") == "usbcam":
                ok, msg = cam.reset_settings()
            else:
                self._cams = self._open()          # MindVision: re-apply
                ok, msg = True, "camera settings re-applied"
        except Exception as e:
            ok, msg = False, f"reset failed: {e}"
        cb, self._reset_cb = self._reset_cb, None
        if cb:
            try:
                cb(ok, msg)
            except Exception:
                pass

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _open(self):
        """Open the camera and apply the fixed settings (raises if absent)."""
        cams = _init_cameras()
        if not cams:
            raise IndexError("no camera")
        try:                                   # camera chosen in Camera Setup
            import camera_calibration as _cc
            cams = _cc.pick_main_first(cams)
        except Exception:
            _cc = None
        cams[0].get_things(exposure=34005, work_mode="Exposure")
        cams[0].get_things(exposure=34005, work_mode="Exposure")
        cams[0].get_things(exposure=74005, work_mode="Exposure")
        cams[0].get_things(gain=4, work_mode="Gain")
        cams[0].get_things(rGain=187, gGain=100, bGain=169,
                           work_mode="ColorGain")
        cams[0].get_things(saturation=130, work_mode="Saturation")
        cams[0].get_things(sharpnes=30, work_mode="Sharpness")
        cams[0].get_things(work_mode="auto_balance")
        if _cc is not None:                    # settings saved in Camera Setup
            bad = _cc.apply_saved_profile(cams[0])
            if bad:
                print("[camera] saved settings not accepted:", bad)
        return cams

    def _loop(self):
        try:
            self._cams = self._open()
            self._error = None
        except Exception as e:
            if isinstance(e, IndexError):
                self._error = ("No camera found.\n"
                               "Please check the camera cable and power.")
            else:
                self._error = ("The camera could not be started.\n"
                               "Please check the camera cable and power.\n"
                               f"({e})")
            self._running = False
            return
        fails = 0
        last_reopen = 0.0
        while self._running:
            if self._reset_req:
                self._reset_req = False
                self._do_reset()
            try:
                frame = self._cams[0].grab()
                raw = frame.copy() if self.keep_raw else None
                frame = cv2.resize(frame, None, fx=self.frame_scale,
                                   fy=self.frame_scale)
                with self._lock:
                    self._latest = frame
                    if raw is not None:
                        self._latest_raw = raw
                        self._raw_seq += 1
                fails = 0
                self._error = None            # camera is (back) OK
            except Exception as e:
                fails += 1
                if fails >= 3:
                    # stop serving a stale picture as if it were live
                    self._error = ("No picture from the camera.\n"
                                   "Please check the camera cable and "
                                   "power.")
                    with self._lock:
                        self._latest = None
                    # try to re-open the camera every few seconds
                    if time.time() - last_reopen > 3.0:
                        last_reopen = time.time()
                        try:
                            self._cams = self._open()
                        except Exception:
                            pass
                time.sleep(0.2)

    def get_frame(self):
        with self._lock:
            return None if self._latest is None else self._latest.copy()

    def raw_seq(self):
        with self._lock:
            return self._raw_seq

    def get_raw(self):
        """(seq, full-resolution frame copy).  seq grows with every new frame."""
        with self._lock:
            if self._latest_raw is None:
                return self._raw_seq, None
            return self._raw_seq, self._latest_raw.copy()

    def qr_source(self):
        """Frame source for qr_reader.read_stream(): returns (seq, frame),
        and (seq, None) while nothing new has arrived - so an unchanged frame
        is never copied and never counted twice."""
        self.keep_raw = True
        last = {"seq": None}

        def source():
            seq = self.raw_seq()
            if last["seq"] is not None and seq == last["seq"]:
                return seq, None
            seq, frame = self.get_raw()
            last["seq"] = seq
            return seq, frame
        return source

    def auto_balance(self):
        if self._cams:
            try:
                self._cams[0].get_things(work_mode="auto_balance")
                return True
            except Exception:
                return False
        return False

    @property
    def error(self):
        return self._error


# ============================================================================
# Fast live picture for the SCREEN (CameraHub from camera_calibration.py)
#   get_frame() copies the FULL camera picture and resizes it on every call;
#   screens call it every 30 ms, so a big sensor kept the UI thread busy all
#   the time (and the copy held the camera lock, slowing the camera too).
#   cam_peek() reads the newest picture WITHOUT a copy (the camera callback
#   always stores a new array) and resizes it once per NEW picture.
#   Detection keeps using get_frame() - its pictures do not change.
# ============================================================================
# ============================================================================
# Scene areas kept in memory for the RUN
#   load_all_children() reads every area's master picture (a whole camera
#   picture) and its templates from disk.  The run screen did that for every
#   part, which made the run much slower than Test Detect in the scene
#   builder (that keeps the area in memory).  The run now reads an area
#   again only when one of its files changed (saved, template added by the
#   NG recovery, ...).
# ============================================================================
_children_mem = {}
_children_lock = threading.Lock()


def _area_files_sig(child_dir):
    """Name / time / size of the area's own files (config, master,
    templates).  Sub-folders (AI, Part Train, ...) have their own caches."""
    try:
        return tuple(sorted(
            (e.name, e.stat().st_mtime_ns, e.stat().st_size)
            for e in os.scandir(child_dir) if e.is_file()))
    except OSError:
        return None


def cached_children(parent_store, scene):
    """Same as parent_store.load_all_children(scene), from memory while
    nothing changed on disk.  The returned areas must not be changed."""
    cm = parent_store.get_child_manager(scene)
    try:
        names = list(parent_store.list_children(scene))
    except Exception:
        names = []
    sig = tuple((n, _area_files_sig(os.path.dirname(cm._paths(n)["config"])))
                for n in names)
    key = (os.path.abspath(parent_store.base_dir), scene)
    with _children_lock:
        hit = _children_mem.get(key)
        if hit is not None and hit[0] == sig:
            return hit[1]
    data = parent_store.load_all_children(scene)
    with _children_lock:
        if len(_children_mem) > 64:
            _children_mem.clear()
        _children_mem[key] = (sig, data)
    return data


def cam_seq(camera):
    """Number of the newest picture of the camera in use (changes with
    every new picture)."""
    try:
        cam = camera.cam()
        return (getattr(camera, "_active", None), cam.seq if cam else None)
    except Exception:                               # an older camera object
        try:
            return camera.raw_seq()
        except Exception:
            return None


def cam_peek(camera):
    """(key, picture) for DRAWING ONLY - the picture must not be changed
    (copy it before drawing on it).  key changes with every new picture."""
    try:
        cam = camera.cam()
    except Exception:
        cam = None
    if cam is None or not hasattr(cam, "_full"):
        f = camera.get_frame()                       # fallback: old way
        return (None if f is None else id(f)), f
    with cam._lock:                                  # no copy: just the ref
        full, seq = cam._full, cam.seq
    key = (getattr(camera, "_active", None), seq,
           getattr(camera, "frame_scale", 1.0))
    hit = getattr(camera, "_peek_cache", None)
    if hit is not None and hit[0] == key:
        return key, hit[1]
    img = None if full is None else camera._scaled(full)
    camera._peek_cache = (key, img)
    return key, img


# ============================================================================
# Image composition + pin analysis (pair first, measure after)
# ============================================================================
def banner(width, text, ok=None, height=52):
    color = (70, 60, 40) if ok is None else \
        ((60, 150, 40) if ok else (50, 40, 200))
    img = np.zeros((height, width, 3), np.uint8)
    img[:] = color
    # OpenCV draws only plain ASCII ("—" / "·" came out as "???")
    text = (str(text).replace("\u2014", "-").replace("\u2013", "-")
            .replace("\u00b7", "|").encode("ascii", "replace").decode())
    cv2.putText(img, text, (14, height - 17), cv2.FONT_HERSHEY_SIMPLEX,
                0.95, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def label_box(img, x, y, w, h, text, ok):
    color = (80, 220, 80) if ok else (60, 60, 255)
    cv2.rectangle(img, (x, y), (x + w, y + h), color, 3)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    ty = y - 8 if y - th - 12 > 0 else y + h + th + 8
    # cv2.rectangle(img, (x, ty - th - 6), (x + tw + 10, ty + 6), color, -1)
    print(text)
    # cv2.putText(img, text, (x + 5, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
    #             (0, 0, 0), 2, cv2.LINE_AA)


def side_by_side(master_img, current_img, left_label="MASTER",
                 right_label="CURRENT"):
    h = max(master_img.shape[0], current_img.shape[0])

    def prep(im, lbl):
        scale = h / im.shape[0]
        im = cv2.resize(im, (int(im.shape[1] * scale), h))
        cv2.rectangle(im, (0, 0), (im.shape[1] - 1, 34), (30, 30, 30), -1)
        cv2.putText(im, lbl, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (80, 220, 255), 2, cv2.LINE_AA)
        return im

    a = prep(master_img.copy(), left_label)
    b = prep(current_img.copy(), right_label)
    divider = np.full((h, 6, 3), 200, np.uint8)
    return np.hstack([a, divider, b])


def overlay_blend(master_img, current_img, alpha=0.5):
    cur = cv2.resize(current_img,
                     (master_img.shape[1], master_img.shape[0]))
    out = cv2.addWeighted(master_img, alpha, cur, 1 - alpha, 0)
    cv2.putText(out, "OVERLAY  master + current", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 220, 255), 2, cv2.LINE_AA)
    return out


def pair_to_master(master_centers, cur_centers):
    """Globally-nearest one-to-one pairing, NO distance cutoff."""
    if not master_centers or not cur_centers:
        return [None] * len(master_centers)
    m = np.array(master_centers, dtype=np.float32)
    c = np.array(cur_centers, dtype=np.float32)
    d = np.linalg.norm(m[:, None, :] - c[None, :, :], axis=2)
    order = np.dstack(np.unravel_index(np.argsort(d, axis=None), d.shape))[0]
    used_m, used_c = set(), set()
    out = [None] * len(master_centers)
    for mi, ci in order:
        mi, ci = int(mi), int(ci)
        if mi in used_m or ci in used_c:
            continue
        used_m.add(mi)
        used_c.add(ci)
        out[mi] = [int(c[ci][0]), int(c[ci][1])]
        if len(used_m) == len(master_centers) \
                or len(used_c) == len(cur_centers):
            break
    return out


def analyze_pins(master_matches, matches, dist_thr):
    """1) pair (no cutoff)  2) measure distance  3) judge with dist_thr."""
    master_centers = [list(m["center"]) for m in (master_matches or [])]
    cur_centers = []
    for m in matches:
        x1, y1 = m["top_left"]
        x2, y2 = m["bottom_right"]
        cur_centers.append([(x1 + x2) // 2, (y1 + y2) // 2])

    if not master_centers:
        return (len(matches) > 0, [], {"paired": len(matches), "in_range": 0,
                                       "total": 0, "max_dist": 0.0,
                                       "mean_dx": 0.0, "mean_dy": 0.0})
    paired = pair_to_master(master_centers, cur_centers)
    pins = []
    dists, dxs, dys = [], [], []
    for mc, cc in zip(master_centers, paired):
        if cc is None:
            pins.append({"master": tuple(mc), "current": None, "dist": None,
                         "dx": None, "dy": None, "paired": False,
                         "in_range": False})
            continue
        dx = float(cc[0] - mc[0])
        dy = float(cc[1] - mc[1])
        dd = float(np.hypot(dx, dy))
        pins.append({"master": tuple(mc), "current": tuple(cc), "dist": dd,
                     "dx": dx, "dy": dy, "paired": True,
                     "in_range": dd <= float(dist_thr)})
        dists.append(dd); dxs.append(dx); dys.append(dy)
    n_paired = sum(1 for p in pins if p["paired"])
    n_in = sum(1 for p in pins if p["in_range"])
    ok = n_in == len(pins)
    summary = {"paired": n_paired, "in_range": n_in, "total": len(pins),
               "max_dist": max(dists) if dists else 0.0,
               "mean_dx": float(np.mean(dxs)) if dxs else 0.0,
               "mean_dy": float(np.mean(dys)) if dys else 0.0}
    return ok, pins, summary


def draw_pin_overlay(img, pins, off_x, off_y, dist_thr):
    for i, p in enumerate(pins):
        mx, my = int(p["master"][0] + off_x), int(p["master"][1] + off_y)
        cv2.circle(img, (mx, my), 9, (80, 220, 80), 2)
        if p["paired"]:
            cx, cy = int(p["current"][0] + off_x), int(p["current"][1] + off_y)
            col = (80, 220, 80) if p["in_range"] else (60, 60, 255)
            cv2.circle(img, (cx, cy), 4, col, -1)
            if p["dist"] is not None and p["dist"] >= 1.0:
                cv2.line(img, (mx, my), (cx, cy), col, 2, cv2.LINE_AA)
                txt = f"{p['dist']:.0f}px"
                if not p["in_range"] and p.get("dx") is not None:
                    txt += f" (x{p['dx']:+.0f} y{p['dy']:+.0f})"
                cv2.putText(img, txt, (cx + 6, cy - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        else:
            cv2.circle(img, (mx, my), 12, (60, 60, 255), 2)
            cv2.putText(img, f"MISSING #{i + 1}", (mx + 10, my + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 255), 1,
                        cv2.LINE_AA)


# ============================================================================
# Qt STYLE HELPERS  (professional dark theme)
# ============================================================================
# -- palette: graphite + teal (industrial inspection look) -------------------
C_BG      = "#0a0c1a"      # window  (deep indigo-black)
C_PANEL   = "#121530"      # panels / group boxes
C_ELEV    = "#1a1e42"      # raised rows
C_LINE    = "#272c58"      # borders
C_FIELD   = "#080a17"      # inputs
C_TEXT    = "#eef0ff"
C_MUTED   = "#9aa3d0"
C_FAINT   = "#6a72a3"
C_ACCENT  = "#8b5cf6"      # primary action (violet -> pink gradient)
C_ACCENT2 = "#ec4899"      # second end of the brand gradient
C_BLUE    = "#4f7cff"
C_OK      = "#10b981"
C_NG      = "#f43f5e"
C_WARN    = "#f59e0b"
C_NEUTRAL = "#1b2048"

# THE WHOLE UI USES FOUR BUTTON COLOURS, NOTHING ELSE:
#   teal  = the main action of the screen
#   grey  = every ordinary action
#   amber = something that needs attention / a decision
#   red   = deletes and resets
# The call sites still pass the old colour names; they are mapped here, so
# the look of the whole program is decided in this one place.
# Only 3 button colours in the whole app: teal = the one main action in a
# panel, grey = an ordinary button, red = delete / reset. Nothing else.
_BTN_MAP = {
    "#2f9e44": C_ACCENT,      # save / confirm / add  -> main action
    "#e8590c": C_ACCENT,      # run
    "#0ca678": C_ACCENT,
    "#f59f00": C_ACCENT,      # finish / unlock -> same as main action
    "#e03131": C_NG,          # delete / reset
    "#c92a2a": C_NG,
    "#3b6ef5": C_NEUTRAL,     # everything else is grey
    "#44444e": C_NEUTRAL,
    "#845ef7": C_NEUTRAL,
    "#1971c2": C_NEUTRAL,
    "#74c0fc": C_NEUTRAL,
}

GLOBAL_QSS = f"""
* {{ font-family: 'Inter', 'Segoe UI', 'Noto Sans', sans-serif; }}
QMainWindow, QDialog {{ background: {C_BG}; }}
QWidget {{ color: {C_TEXT}; font-size: 10pt; }}
QLabel {{ background: transparent; border: none; }}
QFrame#card {{
    background: {C_PANEL}; border: 1px solid {C_LINE}; border-radius: 14px;
}}
QGroupBox {{
    background: {C_PANEL}; border: 1px solid {C_LINE}; border-radius: 14px;
    margin-top: 14px; padding: 10px 8px 8px 8px;
    font-weight: 700; color: {C_MUTED}; font-size: 8pt;
}}
QGroupBox::title {{
    subcontrol-origin: margin; left: 12px; padding: 0 6px;
    letter-spacing: 1px;
}}
QLineEdit, QComboBox {{
    background: {C_FIELD}; color: {C_TEXT}; border: 1px solid #323867;
    border-radius: 10px; padding: 8px 12px; font-size: 10pt;
    selection-background-color: {C_ACCENT};
}}
QLineEdit:focus, QComboBox:focus {{ border: 1px solid #a78bfa; }}
QLineEdit:disabled {{ background: #10151b; color: {C_FAINT}; }}
QComboBox QAbstractItemView {{
    background: {C_PANEL}; color: {C_TEXT}; border: 1px solid {C_LINE};
    selection-background-color: {C_ACCENT};
}}
QTextEdit {{
    background: {C_FIELD}; color: #b9c4cf; border: 1px solid #222a34;
    border-radius: 8px;
    font-family: 'Consolas', 'DejaVu Sans Mono', monospace; font-size: 9pt;
}}
QCheckBox {{ color: #c3ccd6; spacing: 9px; font-size: 10pt; }}
QCheckBox::indicator {{
    width: 17px; height: 17px; border-radius: 4px;
    border: 1px solid #39424e; background: {C_FIELD};
}}
QCheckBox::indicator:checked {{
    background: {C_ACCENT}; border-color: #a78bfa;
}}
QListWidget, QTreeWidget {{
    background: {C_FIELD}; border: 1px solid #222a34; border-radius: 8px;
    font-size: 10pt;
}}
QListWidget::item, QTreeWidget::item {{ height: 26px; padding-left: 4px; }}
QListWidget::item:selected, QTreeWidget::item:selected {{
    background: #2b2368; color: white;
}}
QScrollBar:vertical {{ background: transparent; width: 11px; margin: 2px; }}
QScrollBar::handle:vertical {{
    background: #3a3f78; border-radius: 5px; min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{ background: #5b61a8; }}
QScrollBar:horizontal {{ background: transparent; height: 11px; margin: 2px; }}
QScrollBar::handle:horizontal {{
    background: #3a3f78; border-radius: 5px; min-width: 28px;
}}
QScrollBar::handle:horizontal:hover {{ background: #5b61a8; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollArea {{ border: none; background: transparent; }}
QMessageBox, QInputDialog {{ background: {C_PANEL}; font-size: 11pt; }}
QMessageBox QLabel {{ font-size: 12pt; }}
QToolTip {{
    background: {C_ELEV}; color: {C_TEXT}; border: 1px solid {C_LINE};
    padding: 5px;
}}
"""


def _shade(hexcolor, f):
    h = hexcolor.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    r, g, b = (max(0, min(255, int(c * f))) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


def fit_size(want_w, want_h, min_w=420, min_h=320):
    """Shrink (w, h) so a window / dialog always fits on the screen it is
    opened on, however small that screen is.  Never used to grow a window
    bigger than what was asked for."""
    screen = QApplication.primaryScreen()
    if screen is None:
        return want_w, want_h
    geo = screen.availableGeometry()
    margin = 40
    w = min(want_w, max(min_w, geo.width() - margin))
    h = min(want_h, max(min_h, geo.height() - margin))
    return w, h


def _grad(c1, c2):
    return (f"qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {c1},"
            f" stop:1 {c2})")


def apply_btn_color(btn, color):
    color = _BTN_MAP.get(str(color).lower(), color)
    if color == C_ACCENT:                     # main action: brand gradient
        bg, hov, prs = (_grad(C_ACCENT, C_ACCENT2),
                        _grad(_shade(C_ACCENT, 1.18), _shade(C_ACCENT2, 1.12)),
                        _grad(_shade(C_ACCENT, 0.82), _shade(C_ACCENT2, 0.82)))
        border = "1px solid #a78bfa"
    elif color == C_NG:                       # delete / reset
        bg, hov, prs = (_grad("#e11d48", "#fb7185"),
                        _grad("#f43f5e", "#fda4af"),
                        _grad("#be123c", "#e11d48"))
        border = "1px solid #fb7185"
    elif color == C_NEUTRAL:                  # ordinary button
        bg, hov, prs = (C_NEUTRAL, "#272e63", "#151a3b")
        border = f"1px solid {C_LINE}"
    else:
        bg, hov, prs = (color, _shade(color, 1.16), _shade(color, 0.84))
        border = f"1px solid {_shade(color, 0.86)}"
    btn.setStyleSheet(
        f"QPushButton {{ background: {bg}; color: white;"
        f" border: {border};"
        f" border-radius: 10px; padding: 8px 14px; font-weight: 600;"
        f" font-size: 10pt; }}"
        f" QPushButton:hover {{ background: {hov};"
        f" border: 1px solid #c4b5fd; }}"
        f" QPushButton:pressed {{ background: {prs}; }}"
        f" QPushButton:disabled {{ background: #0f1230;"
        f" border: 1px solid #1a1e42; color: #4a5080; }}")


class FitButton(QPushButton):
    """A button that can never be squeezed narrower than its own text: the
    layout must give it at least the width of the words plus the padding,
    and it re-measures itself whenever its text changes."""
    PAD = 34

    def _text_w(self):
        lines = (self.text() or " ").split("\n")
        fm = self.fontMetrics()
        return max(fm.horizontalAdvance(t) for t in lines) + self.PAD

    def minimumSizeHint(self):
        h = super().minimumSizeHint()
        h.setWidth(max(h.width(), self._text_w()))
        return h

    def sizeHint(self):
        h = super().sizeHint()
        h.setWidth(max(h.width(), self._text_w()))
        return h

    def setText(self, text):
        super().setText(text)
        self.updateGeometry()


def styled_btn(master, text, cmd, color="#3b6ef5", **kw):
    """Same signature as the Tkinter version (master kept for call-site
    compatibility; Qt parenting is done by the layouts)."""
    b = FitButton(text)
    b.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
    b.clicked.connect(lambda *_: cmd())
    b.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
    # A barcode scanner ends every scan with Enter.  If a button ever holds
    # keyboard focus that Enter *activates the button* — which is how a second
    # scan used to press '<- Models' and throw you back to the model list.
    # Buttons here are mouse/touch driven, so they never need focus.
    b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    b.setAutoDefault(False)
    b.setDefault(False)
    b.setMinimumHeight(36)
    apply_btn_color(b, color)
    return b


def section_title(text, size=8):
    """Small upper-case caption used above a group of controls."""
    l = QLabel(text.upper())
    l.setStyleSheet(f"color: {C_FAINT}; font-size: {size}pt;"
                    " font-weight: 700; letter-spacing: 1px;")
    l.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return l


def screen_title(text):
    l = QLabel(text)
    l.setStyleSheet(f"color: {C_TEXT}; font-size: 15pt; font-weight: 700;"
                    " letter-spacing: 0.3px;")
    return l


def hint_label(text, color=None):
    l = QLabel(text)
    l.setWordWrap(True)
    l.setStyleSheet(f"color: {color or C_MUTED}; font-size: 9pt;")
    return l


def btn_group(buttons, spacing=6, pad=(6, 5, 6, 5)):
    """Several buttons shown as ONE block, so a toolbar never looks like
    loose buttons scattered over the screen."""
    f = QFrame()
    f.setStyleSheet(f"QFrame {{ background: {C_ELEV};"
                    f" border: 1px solid {C_LINE}; border-radius: 8px; }}")
    lay = QHBoxLayout(f)
    lay.setContentsMargins(*pad)
    lay.setSpacing(spacing)
    for b in buttons:
        lay.addWidget(b)
    return f


def caption(text):
    """Small grey upper-case caption above a group of controls."""
    l = QLabel(str(text).upper())
    l.setStyleSheet(f"color: {C_FAINT}; font-size: 8pt; font-weight: 700;"
                    " letter-spacing: 1px; background: transparent;"
                    " border: none;")
    return l


def card(title=None, name="card", bg=None):
    """Rounded panel with an optional caption.  The style is bound to the
    frame's object name, so it never leaks onto the widgets inside."""
    f = QFrame()
    f.setObjectName(name)
    f.setStyleSheet(f"QFrame#{name} {{ background: {bg or C_PANEL};"
                    f" border: 1px solid {C_LINE}; border-radius: 14px; }}"
                    " QLabel { background: transparent; border: none; }")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(12, 10, 12, 12)
    lay.setSpacing(8)
    if title:
        lay.addWidget(caption(title))
    return f, lay


def vline():
    l = QFrame()
    l.setFixedWidth(1)
    l.setStyleSheet(f"background: {C_LINE}; border: none;")
    return l


def simulate_group(app, master):
    """Compact 'send a test signal' box, for the main screen (the Monitor
    window has the same send box plus the full connect/handshake controls)."""
    w = QWidget()
    v = QVBoxLayout(w)
    v.setContentsMargins(0, 0, 0, 0)
    v.setSpacing(4)
    v.addWidget(caption("Simulate Machine Signal"))
    h = QHBoxLayout()
    h.setSpacing(6)
    e = QLineEdit()
    e.setPlaceholderText("signal text")
    e.setFixedWidth(150)

    def send():
        text = e.text().strip()
        if not text:
            return
        e.clear()
        app.engine.simulate(text)
    e.returnPressed.connect(send)
    h.addWidget(e)
    h.addWidget(styled_btn(master, "Send", send, color="#44444e"))
    v.addLayout(h)
    w.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    return w


def tool_group(title, buttons):
    """Caption + a row of buttons: one block of the toolbar."""
    w = QWidget()
    v = QVBoxLayout(w)
    v.setContentsMargins(0, 0, 0, 0)
    v.setSpacing(4)
    v.addWidget(caption(title))
    h = QHBoxLayout()
    h.setSpacing(6)
    for b in buttons:
        h.addWidget(b)
    v.addLayout(h)
    w.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    return w


class StatusChip(QFrame):
    """Pill with a coloured dot: green = working, red = problem,
    grey = off / not known yet."""

    def __init__(self, name):
        super().__init__()
        self.setObjectName("chip")
        self.setStyleSheet(f"QFrame#chip {{ background: {C_ELEV};"
                           f" border: 1px solid {C_LINE};"
                           " border-radius: 14px; }"
                           " QLabel { background: transparent; border: none; }")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 5, 12, 5)
        lay.setSpacing(7)
        self.dot = QLabel()
        self.dot.setFixedSize(10, 10)
        lay.addWidget(self.dot)
        self.lbl = QLabel(name)
        lay.addWidget(self.lbl)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.state = "init"
        self.set(None)

    def set(self, state, tip=""):
        if state == self.state:
            return
        self.state = state
        col = {True: C_OK, False: C_NG}.get(state, C_FAINT)
        self.dot.setStyleSheet(f"background: {col}; border-radius: 5px;")
        self.lbl.setStyleSheet(
            f"color: {C_TEXT if state is not None else C_MUTED};"
            " font-size: 9pt; font-weight: 600;")
        if tip:
            self.setToolTip(tip)


def btn_row(buttons, spacing=6):
    """One row of equally wide buttons."""
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(spacing)
    for b in buttons:
        lay.addWidget(b, stretch=1)
    return w


def step_bar(steps, current):
    """A '1 2 3' guide strip: the step the user is on is highlighted and
    carries the instruction.  steps = [(short name, what to do), ...]"""
    f = QFrame()
    f.setStyleSheet(f"QFrame {{ background: {C_PANEL};"
                    f" border: 1px solid {C_LINE}; border-radius: 14px; }}"
                    " QLabel { background: transparent; border: none; }")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(14, 10, 14, 10)
    lay.setSpacing(8)
    row = QHBoxLayout()
    row.setSpacing(8)
    for i, (name, _) in enumerate(steps):
        done = i < current
        here = i == current
        chip = QLabel(f"  {i + 1}.  {name}  ")
        chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if here:
            chip.setStyleSheet(f"background: {C_ACCENT}; color: white;"
                               " font-size: 10pt; font-weight: 700;"
                               " padding: 7px 10px; border-radius: 6px;")
        elif done:
            chip.setStyleSheet(f"background: #16323a; color: {C_ACCENT};"
                               " font-size: 10pt; font-weight: 600;"
                               " padding: 7px 10px; border-radius: 6px;")
        else:
            chip.setStyleSheet(f"background: {C_ELEV}; color: {C_FAINT};"
                               " font-size: 10pt; padding: 7px 10px;"
                               " border-radius: 6px;")
        row.addWidget(chip, stretch=1)
    lay.addLayout(row)
    if 0 <= current < len(steps):
        tip = QLabel(steps[current][1])
        tip.setWordWrap(True)
        tip.setStyleSheet(f"color: {C_TEXT}; font-size: 11pt;")
        lay.addWidget(tip)
    return f


def panel(bg=C_PANEL, radius=14):
    w = QFrame()
    w.setStyleSheet(f"QFrame {{ background: {bg};"
                    f" border: 1px solid {C_LINE};"
                    f" border-radius: {radius}px; }}"
                    " QLabel { background: transparent; border: none; }")
    return w


def clear_layout(lay):
    while lay.count():
        it = lay.takeAt(0)
        w = it.widget()
        if w is not None:
            w.hide()               # gone at once, deleted when idle
            w.deleteLater()
        elif it.layout() is not None:
            clear_layout(it.layout())


# -- tiny wrappers so the ported logic can keep tk-var style get()/set() -----
class SVar:
    def __init__(self, edit: QLineEdit):
        self.e = edit

    def get(self):
        return self.e.text()

    def set(self, v):
        self.e.setText(str(v))


class BVar:
    def __init__(self, chk: QCheckBox):
        self.c = chk

    def get(self):
        return self.c.isChecked()

    def set(self, v):
        self.c.setChecked(bool(v))


class FVar(SVar):
    def get(self):
        return float(self.e.text())


class CVar:
    """Combo box of (key, label) items with the same get()/set() style."""

    def __init__(self, combo: QComboBox):
        self.c = combo

    def setup(self, items, current):
        self.c.clear()
        for key, label in items:
            self.c.addItem(label, key)
        self.set(current)

    def get(self):
        return self.c.currentData()

    def set(self, v):
        i = self.c.findData(v)
        if i >= 0:
            self.c.setCurrentIndex(i)


PART_SOURCES = [("scanner", "Barcode scanner (keyboard wedge)"),
                ("camera", "Camera (QR code)")]


class IVar(SVar):
    def get(self):
        return int(float(self.e.text()))


# ============================================================================
# Zoom/pan canvas with drag-rectangle selection  (Qt port of VideoCanvas)
# ============================================================================
class VideoCanvas(QWidget):
    MAX_ZOOM = 12.0

    def __init__(self, master=None):
        super().__init__()
        self.setMinimumSize(600, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._last_bgr = None
        self._qimg = None
        self._draw_pos = (0.0, 0.0)
        self._S = 1.0
        self._off = (0.0, 0.0)
        self._src_size = (1, 1)
        self.zoom = 1.0
        self.pan = [0.0, 0.0]
        self.select_enabled = False
        self._drag_start = None
        self.pending_rect = None
        self.on_rect_drawn = None
        self._pan_start = None
        self._message = None

    def _canvas_size(self):
        cw = max(self.width(), 100)
        ch = max(self.height(), 100)
        return cw, ch

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.refresh()

    # -- display -------------------------------------------------------------
    def show(self, bgr):
        if bgr is None:
            return
        self._message = None
        self._last_bgr = bgr
        h, w = bgr.shape[:2]
        self._src_size = (w, h)
        cw, ch = self._canvas_size()
        s0 = min(cw / w, ch / h)
        S = s0 * self.zoom
        off_x = (cw - w * S) / 2 + self.pan[0]
        off_y = (ch - h * S) / 2 + self.pan[1]
        self._S = S
        self._off = (off_x, off_y)
        sx0 = max(0, int((0 - off_x) / S))
        sy0 = max(0, int((0 - off_y) / S))
        sx1 = min(w, int((cw - off_x) / S) + 2)
        sy1 = min(h, int((ch - off_y) / S) + 2)
        self._qimg = None
        if sx1 > sx0 and sy1 > sy0:
            crop = bgr[sy0:sy1, sx0:sx1]
            dw = max(1, int(round((sx1 - sx0) * S)))
            dh = max(1, int(round((sy1 - sy0) * S)))
            disp = cv2.resize(crop, (dw, dh),
                              interpolation=cv2.INTER_AREA if S < 1
                              else cv2.INTER_NEAREST if S > 3
                              else cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(np.ascontiguousarray(disp), cv2.COLOR_BGR2RGB)
            hh, ww = rgb.shape[:2]
            self._qimg = QImage(rgb.data, ww, hh, 3 * ww,
                                QImage.Format.Format_RGB888).copy()
            self._draw_pos = (off_x + sx0 * S, off_y + sy0 * S)
        self.update()

    def show_message(self, text):
        """Equivalent of the Tk canvas delete('all') + centered error text."""
        self._qimg = None
        self._message = text
        self.update()

    def refresh(self):
        if self._last_bgr is not None:
            self.show(self._last_bgr)

    def paintEvent(self, _e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#111111"))
        if self._qimg is not None:
            p.drawImage(int(self._draw_pos[0]), int(self._draw_pos[1]),
                        self._qimg)
        if self.pending_rect:
            x, y, w, h = self.pending_rect
            x0, y0 = self._to_canvas(x, y)
            x1, y1 = self._to_canvas(x + w, y + h)
            pen = QPen(QColor("#ffcc00"))
            pen.setWidth(2)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(x0, y0, x1 - x0, y1 - y0))
        if self.zoom > 1.001:
            cw, ch = self._canvas_size()
            p.setPen(QColor("#ffd43b"))
            f = QFont("Segoe UI", 9)
            f.setBold(True)
            p.setFont(f)
            p.drawText(8, ch - 10, f"zoom ×{self.zoom:.1f}")
        if self._message:
            p.setPen(QColor("#ff6b6b"))
            p.setFont(QFont("Segoe UI", 12))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       self._message)
        p.end()

    # -- zoom / pan ----------------------------------------------------------
    def _zoom_at(self, cx, cy, factor):
        old = self.zoom
        self.zoom = max(1.0, min(self.MAX_ZOOM, self.zoom * factor))
        if abs(self.zoom - old) < 1e-6:
            return
        sx, sy = self._to_src(cx, cy)
        w, h = self._src_size
        cw, ch = self._canvas_size()
        s0 = min(cw / w, ch / h)
        S = s0 * self.zoom
        self.pan[0] = cx - sx * S - (cw - w * S) / 2
        self.pan[1] = cy - sy * S - (ch - h * S) / 2
        if self.zoom <= 1.001:
            self.pan = [0.0, 0.0]
        self.refresh()

    def wheelEvent(self, e):
        pos = e.position()
        self._zoom_at(pos.x(), pos.y(),
                      1.15 if e.angleDelta().y() > 0 else 1 / 1.15)

    def zoom_in(self):
        cw, ch = self._canvas_size()
        self._zoom_at(cw // 2, ch // 2, 1.3)

    def zoom_out(self):
        cw, ch = self._canvas_size()
        self._zoom_at(cw // 2, ch // 2, 1 / 1.3)

    def fit(self):
        self.zoom = 1.0
        self.pan = [0.0, 0.0]
        self.refresh()

    # -- coordinate mapping --------------------------------------------------
    def _to_src(self, cx, cy):
        x = (cx - self._off[0]) / self._S
        y = (cy - self._off[1]) / self._S
        return (max(0, min(self._src_size[0] - 1, x)),
                max(0, min(self._src_size[1] - 1, y)))

    def _to_canvas(self, sx, sy):
        return sx * self._S + self._off[0], sy * self._S + self._off[1]

    # -- mouse: left = select, right/middle = pan ----------------------------
    def mousePressEvent(self, e):
        pos = e.position()
        if e.button() == Qt.MouseButton.LeftButton:
            if self.select_enabled:
                self._drag_start = self._to_src(pos.x(), pos.y())
                self.pending_rect = None
                self.update()
        elif e.button() in (Qt.MouseButton.RightButton,
                            Qt.MouseButton.MiddleButton):
            self._pan_start = (pos.x(), pos.y(), self.pan[0], self.pan[1])

    def mouseMoveEvent(self, e):
        pos = e.position()
        if (e.buttons() & Qt.MouseButton.LeftButton
                and self.select_enabled and self._drag_start is not None):
            x0, y0 = self._drag_start
            x1, y1 = self._to_src(pos.x(), pos.y())
            self.pending_rect = (int(min(x0, x1)), int(min(y0, y1)),
                                 int(abs(x1 - x0)), int(abs(y1 - y0)))
            self.update()
        elif (e.buttons() & (Qt.MouseButton.RightButton
                             | Qt.MouseButton.MiddleButton)
              and self._pan_start is not None):
            if self.zoom <= 1.001:
                return
            x0, y0, px, py = self._pan_start
            self.pan[0] = px + (pos.x() - x0)
            self.pan[1] = py + (pos.y() - y0)
            self.refresh()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            if not self.select_enabled or self._drag_start is None:
                return
            pos = e.position()
            x0, y0 = self._drag_start
            x1, y1 = self._to_src(pos.x(), pos.y())
            self.pending_rect = (int(min(x0, x1)), int(min(y0, y1)),
                                 int(abs(x1 - x0)), int(abs(y1 - y0)))
            self._drag_start = None
            if self.pending_rect and self.pending_rect[2] > 4 \
                    and self.pending_rect[3] > 4:
                if self.on_rect_drawn:
                    self.on_rect_drawn(self.pending_rect)
            else:
                self.pending_rect = None
            self.update()
        elif e.button() in (Qt.MouseButton.RightButton,
                            Qt.MouseButton.MiddleButton):
            self._pan_start = None

    def clear_rect(self):
        self.pending_rect = None
        self._drag_start = None
        self.update()


def zoom_controls(master, canvas):
    row = QWidget()
    lay = QHBoxLayout(row)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(4)
    lay.addStretch()
    zb = []
    for txt, cmd in (("-", canvas.zoom_out), ("Fit", canvas.fit),
                     ("+", canvas.zoom_in)):
        b = styled_btn(row, txt, cmd, color="#44444e")
        b.setFixedWidth(64 if txt == "Fit" else 44)
        zb.append(b)
    lay.addWidget(btn_group(zb, spacing=4))
    hint = QLabel("wheel = zoom · right-drag = pan")
    hint.setStyleSheet(f"color: {C_FAINT}; font-size: 8pt;"
                       " padding-left: 10px;")
    lay.addWidget(hint)
    lay.addStretch()
    return row


# ============================================================================
# MAIN APP  (global comm engine + lock management)
# ============================================================================
# ============================================================================
# HEALTH CHECKS + POPUPS
# ============================================================================
ETH_REASON = ("Ethernet cable disconnected, switch/router off, "
              "or IP address changed.")
CAM_REASON = ("camera cable or power disconnected, camera IP changed, "
              "or another program is using the camera.")
COMM_REASON = ("Ethernet cable disconnected, or the IP address changed.")
_NOT_ETHERNET = ("loopback", "wi-fi", "wifi", "wlan", "wireless", "bluetooth",
                 "vethernet", "vmware", "virtualbox", "vbox", "docker",
                 "veth", "tailscale", "zerotier", "tun", "tap", "br-")


def ethernet_connected():
    """True when at least one wired network adapter is up and has an IPv4
    address (the camera, the MES server and the client all sit on it).
    Needs psutil for a real link check (pip install psutil); without it
    only 'has a non-loopback IP' can be tested."""
    try:
        if psutil is not None:
            stats = psutil.net_if_stats()
            addrs = psutil.net_if_addrs()
            for name, st in stats.items():
                low = name.lower()
                if not st.isup or low == "lo" or any(
                        w in low for w in _NOT_ETHERNET):
                    continue
                for a in addrs.get(name, []):
                    if (a.family == socket.AF_INET
                            and not a.address.startswith(("127.", "169.254."))):
                        return True
            return False
        ips = socket.gethostbyname_ex(socket.gethostname())[2]
        return any(not ip.startswith(("127.", "169.254.")) for ip in ips)
    except Exception:
        return True       # cannot tell -> do not raise a false alarm


def _band(headline, color, pt=22):
    """Popup header: gradient band with a round icon and the headline."""
    icon = {C_NG: "\u2715", C_WARN: "!", C_OK: "\u2713"}.get(color, "i")
    f = QFrame()
    f.setStyleSheet(
        "QFrame { border: none; border-top-left-radius: 11px;"
        " border-top-right-radius: 11px; background: qlineargradient("
        f"x1:0,y1:0,x2:1,y2:1, stop:0 {color}, stop:1 {_shade(color, 1.35)}); }}"
        " QLabel { background: transparent; border: none; color: white; }")
    l = QVBoxLayout(f)
    l.setContentsMargins(20, 16, 20, 16)
    l.setSpacing(6)
    ic = QLabel(icon)
    ic.setAlignment(Qt.AlignmentFlag.AlignCenter)
    ic.setFixedSize(40, 40)
    ic.setStyleSheet("QLabel { background: rgba(255,255,255,0.25);"
                     " border-radius: 20px; font-size: 18pt;"
                     " font-weight: 800; color: white; }")
    row = QHBoxLayout()
    row.addStretch()
    row.addWidget(ic)
    row.addStretch()
    l.addLayout(row)
    t = QLabel(str(headline))
    t.setAlignment(Qt.AlignmentFlag.AlignCenter)
    t.setWordWrap(True)
    t.setStyleSheet(f"font-size: {pt}pt; font-weight: 800;"
                    " letter-spacing: 0.4px;")
    l.addWidget(t)
    return f


def _dlg_qss(color):
    return (f"QDialog {{ background: {C_PANEL}; border: 1px solid {color};"
            " border-radius: 12px; }")


def _premium_dialog(dlg, color):
    """Rounded, floating look (no OS title bar) for every popup."""
    dlg.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
    dlg.setStyleSheet(_dlg_qss(color))


def ask_text(parent, headline, body="", placeholder="", password=False):
    """Big, clear text box.  Returns the typed text, or None if cancelled."""
    dlg = QDialog(parent)
    dlg.setWindowTitle(headline)
    dlg.setModal(True)
    dlg.setMinimumWidth(560)
    accent = C_ACCENT
    _premium_dialog(dlg, accent)
    lay = QVBoxLayout(dlg)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)
    band = _band(headline, accent)
    lay.addWidget(band)
    inner = QVBoxLayout()
    inner.setContentsMargins(26, 22, 26, 22)
    inner.setSpacing(14)
    if body:
        t = QLabel(body)
        t.setWordWrap(True)
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        t.setStyleSheet(f"color: {C_MUTED}; font-size: 12pt;")
        inner.addWidget(t)
    edit = QLineEdit()
    edit.setPlaceholderText(placeholder)
    edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
    edit.setMinimumHeight(54)
    if password:
        edit.setEchoMode(QLineEdit.EchoMode.Password)
    edit.setStyleSheet(f"background: {C_FIELD}; color: white;"
                       f" border: 1px solid {C_LINE}; border-radius: 8px;"
                       " font-size: 18pt;"
                       + (" letter-spacing: 6px;" if password else ""))
    edit.returnPressed.connect(dlg.accept)
    inner.addWidget(edit)
    row = QHBoxLayout()
    row.setSpacing(10)
    bc = QPushButton("Cancel")
    bc.setMinimumHeight(50)
    bc.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    apply_btn_color(bc, C_NEUTRAL)
    bc.setStyleSheet(bc.styleSheet() + " QPushButton { font-size: 13pt; }")
    bc.clicked.connect(dlg.reject)
    row.addWidget(bc, stretch=1)
    bo = QPushButton("Continue")
    bo.setMinimumHeight(50)
    bo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    apply_btn_color(bo, C_ACCENT)
    bo.setStyleSheet(bo.styleSheet() + " QPushButton { font-size: 13pt; }")
    bo.clicked.connect(dlg.accept)
    row.addWidget(bo, stretch=1)
    inner.addLayout(row)
    lay.addLayout(inner)
    edit.setFocus()
    if dlg.exec() == QDialog.DialogCode.Accepted:
        return edit.text()
    return None


def ask_new_scene(parent, heads, head):
    """Add Scene: the name, and start EMPTY or COPY a scene of any model
    (this one or another).  Returns (name, None) or (name, (model, scene)),
    or None when cancelled.  A copied scene opens in the scene builder like
    any saved scene, so every area, region and setting can be changed."""
    dlg = QDialog(parent)
    dlg.setWindowTitle("Add scene")
    dlg.setModal(True)
    dlg.setMinimumWidth(640)
    _premium_dialog(dlg, C_ACCENT)
    lay = QVBoxLayout(dlg)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)
    lay.addWidget(_band("Add a scene", C_ACCENT))
    inner = QVBoxLayout()
    inner.setContentsMargins(26, 18, 26, 22)
    inner.setSpacing(12)
    big = "font-size: 13pt;"
    lab = QLabel("Name of the new scene")
    lab.setStyleSheet(f"color: {C_MUTED}; {big}")
    inner.addWidget(lab)
    edit = QLineEdit()
    edit.setPlaceholderText("for example:  top view")
    edit.setMinimumHeight(48)
    edit.setStyleSheet(f"background: {C_FIELD}; color: white; border: 1px "
                       f"solid {C_LINE}; border-radius: 8px; font-size: 16pt;")
    inner.addWidget(edit)
    rb_new = QRadioButton("Start empty (draw the areas new)")
    rb_copy = QRadioButton("Copy a scene - from this or another model - and "
                           "change it")
    for rb in (rb_new, rb_copy):
        rb.setStyleSheet(f"color: {C_TEXT}; {big}")
        inner.addWidget(rb)
    rb_new.setChecked(True)
    src_box = QWidget()
    g = QGridLayout(src_box)
    g.setContentsMargins(28, 0, 0, 0)
    cmb_model, cmb_scene = QComboBox(), QComboBox()
    for c in (cmb_model, cmb_scene):
        c.setMinimumHeight(40)
        c.setStyleSheet(f"background: {C_FIELD}; color: white; border: 1px "
                        f"solid {C_LINE}; border-radius: 6px; {big}")
    l1, l2 = QLabel("Model"), QLabel("Scene")
    for lab_ in (l1, l2):
        lab_.setStyleSheet(f"color: {C_MUTED}; {big}")
    g.addWidget(l1, 0, 0)
    g.addWidget(cmb_model, 0, 1)
    g.addWidget(l2, 1, 0)
    g.addWidget(cmb_scene, 1, 1)
    note = QLabel("Everything of the scene is copied: its areas, regions, "
                  "templates, trained models and settings (picture size, "
                  "relation between areas).  Old training runs are left "
                  "out.  Camera settings and the light reference of the "
                  "new scene start fresh.")
    note.setWordWrap(True)
    note.setStyleSheet(f"color: {C_MUTED}; font-size: 10pt;")
    g.addWidget(note, 2, 0, 1, 2)
    inner.addWidget(src_box)
    models = [h for h in heads.list_heads() if heads.list_parents(h)]
    if head in models:                 # this model first
        models.remove(head)
        models.insert(0, head)
    for h in models:
        cmb_model.addItem(h + ("   (this model)" if h == head else ""), h)

    def fill_scenes(*_):
        cmb_scene.clear()
        h = cmb_model.currentData()
        if h:
            for sc in heads.list_parents(h):
                n = len(heads.get_parent_store(h).list_children(sc))
                cmb_scene.addItem(f"{sc}   ({n} area{'s' if n != 1 else ''})",
                                  sc)
    cmb_model.currentIndexChanged.connect(fill_scenes)
    fill_scenes()
    if not models:
        rb_copy.setEnabled(False)
        rb_copy.setText("Copy a scene  (no saved scene in any model yet)")

    def sync(*_):
        src_box.setVisible(rb_copy.isChecked())
        if rb_copy.isChecked() and not edit.text().strip() and \
                cmb_scene.currentData():
            edit.setPlaceholderText(f"for example:  {cmb_scene.currentData()}"
                                    " copy")
        dlg.adjustSize()
    rb_copy.toggled.connect(sync)
    cmb_scene.currentIndexChanged.connect(sync)
    sync()
    row = QHBoxLayout()
    row.setSpacing(10)
    bc = QPushButton("Cancel")
    bo = QPushButton("Continue")
    for b_, col in ((bc, C_NEUTRAL), (bo, C_ACCENT)):
        b_.setMinimumHeight(50)
        b_.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        apply_btn_color(b_, col)
        b_.setStyleSheet(b_.styleSheet() + " QPushButton { font-size: 13pt; }")
        row.addWidget(b_, stretch=1)
    bc.clicked.connect(dlg.reject)
    bo.clicked.connect(dlg.accept)
    edit.returnPressed.connect(dlg.accept)
    inner.addLayout(row)
    lay.addLayout(inner)
    edit.setFocus()
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return None
    name = edit.text().strip()
    src = None
    if rb_copy.isChecked() and cmb_model.currentData() and \
            cmb_scene.currentData():
        src = (cmb_model.currentData(), cmb_scene.currentData())
        if not name:
            name = f"{src[1]} copy"
    return (name, src) if name else None


def ask_password(parent, headline, body=""):
    """Big, clear password box.  Returns the typed text, or None."""
    dlg = QDialog(parent)
    dlg.setWindowTitle("Password")
    dlg.setModal(True)
    dlg.setMinimumWidth(560)
    _premium_dialog(dlg, C_WARN)
    lay = QVBoxLayout(dlg)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)
    band = _band(headline, C_WARN)
    lay.addWidget(band)
    inner = QVBoxLayout()
    inner.setContentsMargins(26, 22, 26, 22)
    inner.setSpacing(14)
    if body:
        t = QLabel(body)
        t.setWordWrap(True)
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        t.setStyleSheet(f"color: {C_MUTED}; font-size: 12pt;")
        inner.addWidget(t)
    edit = QLineEdit()
    edit.setEchoMode(QLineEdit.EchoMode.Password)
    edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
    edit.setMinimumHeight(54)
    edit.setStyleSheet(f"background: {C_FIELD}; color: white;"
                       f" border: 1px solid {C_LINE}; border-radius: 8px;"
                       " font-size: 20pt; letter-spacing: 6px;")
    edit.returnPressed.connect(dlg.accept)
    inner.addWidget(edit)
    row = QHBoxLayout()
    row.setSpacing(10)
    bc = QPushButton("Cancel")
    bc.setMinimumHeight(50)
    bc.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    apply_btn_color(bc, C_NEUTRAL)
    bc.setStyleSheet(bc.styleSheet() + " QPushButton { font-size: 13pt; }")
    bc.clicked.connect(dlg.reject)
    row.addWidget(bc, stretch=1)
    bo = QPushButton("Continue")
    bo.setMinimumHeight(50)
    bo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    apply_btn_color(bo, C_ACCENT)
    bo.setStyleSheet(bo.styleSheet() + " QPushButton { font-size: 13pt; }")
    bo.clicked.connect(dlg.accept)
    row.addWidget(bo, stretch=1)
    inner.addLayout(row)
    lay.addLayout(inner)
    edit.setFocus()
    if dlg.exec() == QDialog.DialogCode.Accepted:
        return edit.text()
    return None


class Message(QDialog):
    """The ONE popup used everywhere: a big colour band with a short
    headline, then plain-English text in large print and one wide button.

    Non-modal and always on top, so a signal from the client is never
    blocked by a message left open on the screen.
    """

    KINDS = {
        "error": (C_NG,     "Problem"),
        "warn":  (C_WARN,   "Please check"),
        "ok":    (C_OK,     "Done"),
        "info":  ("#2563c9", "Information"),
    }

    AUTO_CLOSE_MS = 2000          # every popup closes itself after 2 s

    def __init__(self, parent, title, headline, lines=(), color=C_OK,
                 auto_ms=0, retry=None, retry_text="Try again"):
        super().__init__(parent)
        self.setWindowTitle(title or "Message")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setModal(False)
        self.setMinimumWidth(min(600, fit_size(600, 300)[0]))
        _premium_dialog(self, color)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        band = _band(str(headline), color)
        lay.addWidget(band)

        body = QVBoxLayout()
        body.setContentsMargins(26, 22, 26, 22)
        body.setSpacing(16)
        text = "\n".join(str(x) for x in lines) if not isinstance(lines, str) \
            else lines
        text = _short_text(text)
        if text.strip():
            t = QLabel(text)
            t.setWordWrap(True)
            t.setAlignment(Qt.AlignmentFlag.AlignCenter)
            t.setStyleSheet(f"color: {C_TEXT}; font-size: 16pt;"
                            " line-height: 150%;")
            body.addWidget(t)

        brow = QHBoxLayout()
        brow.setSpacing(10)
        if retry is not None:
            rb = QPushButton(retry_text)
            rb.setMinimumHeight(46)
            rb.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            apply_btn_color(rb, C_ACCENT)
            rb.setStyleSheet(rb.styleSheet()
                             + " QPushButton { font-size: 14pt; }")

            def _retry():
                self.close()
                try:
                    retry()
                except Exception:
                    pass
            rb.clicked.connect(_retry)
            brow.addWidget(rb, stretch=1)
        if brow.count():
            body.addLayout(brow)
        lay.addLayout(body)
        QTimer.singleShot(self.AUTO_CLOSE_MS, self.close)

    def mousePressEvent(self, e):          # a tap closes it early
        self.close()

    # -- the only entry points the screens use -----------------------------
    @classmethod
    def show_msg(cls, parent, kind, headline, body="", auto_ms=0, retry=None,
                 title=None):
        color, deftitle = cls.KINDS.get(kind, cls.KINDS["info"])
        dlg = cls(parent, title or deftitle, headline, body, color,
                  auto_ms, retry)
        dlg.show()
        dlg.raise_()
        return dlg

    @classmethod
    def error(cls, parent, headline, body="", auto_ms=0, retry=None,
              title=None):
        return cls.show_msg(parent, "error", headline, body, auto_ms, retry,
                            title)

    @classmethod
    def warn(cls, parent, headline, body="", auto_ms=0, retry=None,
             title=None):
        return cls.show_msg(parent, "warn", headline, body, auto_ms, retry,
                            title)

    @classmethod
    def ok(cls, parent, headline, body="", auto_ms=2600, retry=None,
           title=None):
        return cls.show_msg(parent, "ok", headline, body, auto_ms, retry,
                            title)

    @classmethod
    def info(cls, parent, headline, body="", auto_ms=0, retry=None,
             title=None):
        return cls.show_msg(parent, "info", headline, body, auto_ms, retry,
                            title)

    # -- yes / no question (this one DOES wait for the answer) -------------
    @staticmethod
    def confirm(parent, headline, body="", yes="Yes", no="No",
                color="#2563c9"):
        dlg = QDialog(parent)
        dlg.setWindowTitle("Please confirm")
        dlg.setModal(True)
        dlg.setMinimumWidth(640)
        _premium_dialog(dlg, color)
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        band = _band(str(headline), color)
        lay.addWidget(band)
        inner = QVBoxLayout()
        inner.setContentsMargins(26, 22, 26, 22)
        inner.setSpacing(16)
        if str(body).strip():
            t = QLabel(str(body))
            t.setWordWrap(True)
            t.setAlignment(Qt.AlignmentFlag.AlignCenter)
            t.setStyleSheet(f"color: {C_TEXT}; font-size: 14pt;")
            inner.addWidget(t)
        row = QHBoxLayout()
        row.setSpacing(10)
        bn = QPushButton(no)
        bn.setMinimumHeight(46)
        bn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        apply_btn_color(bn, C_NEUTRAL)
        bn.setStyleSheet(bn.styleSheet() + " QPushButton { font-size: 13pt; }")
        bn.clicked.connect(dlg.reject)
        row.addWidget(bn, stretch=1)
        by = QPushButton(yes)
        by.setMinimumHeight(46)
        by.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        apply_btn_color(by, C_ACCENT)
        by.setStyleSheet(by.styleSheet() + " QPushButton { font-size: 13pt; }")
        by.clicked.connect(dlg.accept)
        row.addWidget(by, stretch=1)
        inner.addLayout(row)
        lay.addLayout(inner)
        return dlg.exec() == QDialog.DialogCode.Accepted


ResultPopup = Message        # old name kept for existing call sites


def _first_line(text, n=70):
    t = str(text).strip().splitlines()
    t = t[-1] if t else ""
    return t if len(t) <= n else t[:n - 3] + "..."


def wrap_anywhere(text, n=18):
    """Let a long value with no spaces (an 80-character QR) break onto the
    next line instead of stretching the panel: a zero-width space is put
    every n characters.  Display only - the real value is not changed."""
    text = str(text)
    return "\u200b".join(text[i:i + n] for i in range(0, len(text), n)) \
        if len(text) > n else text


def _short_text(text):
    """Popups carry one or two short lines, never a paragraph of detail."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", str(text))
             if p.strip()]
    return "\n".join(paras[:2])


class App(QMainWindow):
    _invoke = pyqtSignal(int, object)     # cross-thread 'after' (ms, fn)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Inspection")
        self.setMinimumSize(1000, 620)
        self._fit_window_to_screen()
        self.app_config = AppConfig()
        self.heads = HeadManager()
        self.camera = CameraHub(
            frame_scale=float(self.app_config.data["ui"]
                              .get("frame_scale", 0.6)))
        self.camera.ui_call = self.after
        self.comm_settings = GlobalCommSettings()
        self.comm_log = CommLog()
        # TCP server or Siemens S7 - chosen in Monitor / Connection
        self.engine = CommRouter(self, self.comm_settings, self.comm_log)
        # PLC (snap7): separate from the socket communication above
        self.plc = plc_station.PlcEngine(
            self, MODELS_BASE, plc_station.PlcLog(COMM_LOG_DIR))

        self._invoke.connect(self._on_invoke)
        self.purge_now()                       # 2-day buffer: at start-up…
        self._purge_timer = QTimer(self)       # …and then every hour
        self._purge_timer.timeout.connect(self.purge_now)
        self._purge_timer.start(3600 * 1000)

        self.container = QWidget()
        self.container_lay = QVBoxLayout(self.container)
        self.container_lay.setContentsMargins(0, 0, 0, 0)
        self.container_lay.setSpacing(0)
        # brand strip on top: the page feels like a web app
        strip = QFrame()
        strip.setFixedHeight(4)
        strip.setStyleSheet(
            f"QFrame {{ border: none; background: {_grad('#6366f1', C_ACCENT2)}; }}")
        self.container_lay.addWidget(strip)
        self.setCentralWidget(self.container)
        self.current_screen = None
        self._nav = ("home",)
        self._operator_head = None
        self._operator_id = None
        self._alerts = {}                      # key -> open popup
        self._health = {"ethernet": True, "camera": True}
        self._health_timer = QTimer(self)      # Ethernet / camera watchdog
        self._health_timer.timeout.connect(self._health_tick)
        self._health_timer.start(max(500, int(float(
            self.app_config.data["health"].get("interval_s", 2)) * 1000)))
        QTimer.singleShot(800, self._health_tick)
        QTimer.singleShot(1000, self.engine.start)  # start the comm engine after the UI is up
        QTimer.singleShot(1200, self.plc.autostart)   # PLC: if it was ON

        # keyboard / mouse lock while LOCKED, master password, hidden features
        sec = self.app_config.data["security"]
        self.master_mode = False
        self.master_features = []        # [(label, fn)] - see add_master_feature
        self.kiosk = InputLock(
            self, os.path.join(MODELS_BASE, "kiosk_backup.json"),
            grab_keyboard=sec.get("grab_keyboard", True),
            gnome_shortcuts=sec.get("gnome_shortcuts", True),
            on_master_key=lambda: self.ask_master(self),
            log=lambda m: self.comm_log.add("EVT", m))
        QuickScanInput.kiosk_check = staticmethod(
            lambda: bool(self.kiosk.engaged))
        self.kiosk.recover(wait=True)      # shortcuts left off by a crash
        QShortcut(QKeySequence("Ctrl+Shift+F12"), self,
                  activated=lambda: self.ask_master(self))
        if self.is_locked():
            QTimer.singleShot(800, self._engage_kiosk)

        self.show_home()
        try:                             # Remote access (remote_access_ui.py)
            import remote_access_ui
            remote_access_ui.install(self, MODELS_BASE)
        except Exception as _rem_e:      # noqa: BLE001
            print("Remote access is not available:", _rem_e)

    # -- window always matches the screen it opens on ------------------------
    def _fit_window_to_screen(self):
        """Size and place the window from the real screen, instead of a
        fixed pixel size — so it never runs off a small monitor and never
        looks tiny and lost on a big one."""
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            self.resize(1420, 830)
            return
        geo = screen.availableGeometry()
        margin = 60
        w = min(1420, geo.width() - margin)
        h = min(830, geo.height() - margin)
        w = max(1000, w)
        h = max(620, h)
        self.resize(w, h)
        self.move(geo.x() + (geo.width() - w) // 2,
                  geo.y() + (geo.height() - h) // 2)
        # fill the whole display, whatever its size
        self.showMaximized()

    # -- popups: lost Ethernet / lost camera ----------------------------------
    def alert(self, key, headline, text, retry=None):
        """Big red popup (one per key: a second one replaces the first)."""
        old = self._alerts.pop(key, None)
        if old is not None:
            old.close()
        self._alerts[key] = Message.error(self, headline, text, retry=retry)

    def process_running(self):
        """True while a part is in the middle of its cycle: a check is
        running, a QR read is going on, the barcode was sent to the machine,
        or some scenes of the part are done but not all."""
        scr = getattr(self, "current_screen", None)
        if scr is None or not getattr(scr, "_alive", False) or \
                not hasattr(scr, "cycle_scene_results"):
            return False
        # the part's final result has gone to the machine: the machine may
        # now disconnect (it often does right away) - that is not an error
        if getattr(scr, "part_done", False) and not scr.busy:
            return False
        return bool(scr.busy
                    or scr.cycle_scene_results
                    or getattr(scr, "qr_state", "idle") in
                    ("waiting", "scanning", "retrying")
                    or (scr.scan_value and scr.scan_sent))

    def clear_alert(self, key):
        box = self._alerts.pop(key, None)
        if box is not None:
            box.close()

    def _health_tick(self):
        cfg = self.app_config.data["health"]
        if cfg.get("check_ethernet", True):
            ok = ethernet_connected()
            if ok != self._health["ethernet"]:
                self._health["ethernet"] = ok
                if ok:
                    self.clear_alert("ethernet")
                    self.comm_log.add("EVT", "Ethernet connection restored")
                else:
                    self.comm_log.add("ERR", "Ethernet NOT connected")
                    self.alert("ethernet", "NETWORK NOT CONNECTED",
                               "Reason: network cable is out or the switch is off.")
        if cfg.get("check_camera", True):
            err = self.camera.error      # only set once the camera was started
            ok = not err
            if ok != self._health["camera"]:
                self._health["camera"] = ok
                if ok:
                    self.clear_alert("camera")
                    self.comm_log.add("EVT", "Camera connection restored")
                else:
                    self.comm_log.add("ERR", f"Camera NOT connected: {err}")
                    self.alert("camera", "CAMERA NOT CONNECTED",
                               "Reason: camera cable is out or the camera has no power.",
                               retry=self.camera.start)

    def hardware_ok(self, parent=None):
        """Re-raise the popup for anything still broken (used before a run).
        Returns (ethernet_ok, camera_ok)."""
        eth = ethernet_connected() if self.app_config.data["health"].get(
            "check_ethernet", True) else True
        cam = not self.camera.error
        if not eth:
            self._health["ethernet"] = False
            self.alert("ethernet", "NETWORK NOT CONNECTED",
                       "Reason: network cable is out or the switch is off.")
        if not cam:
            self._health["camera"] = False
            self.alert("camera", "CAMERA NOT CONNECTED",
                       "Reason: camera cable is out or the camera has no power.",
                       retry=self.camera.start)
        return eth, cam

    def ask_validation_password(self, parent):
        pw = ask_password(parent, "Validation password needed",
                          "These parts are tested but never reported to "
                          "MES, so a separate password is needed.")
        if pw is None:
            return False
        if pw == str(self.app_config.data.get("validation_password", "5678")):
            return True
        Message.error(parent, "Wrong password",
                      "That validation password is not correct.")
        return False

    def purge_now(self):
        days = self.app_config.data.get("retention", {}).get("days", 2)

        def work():
            n = purge_old_data(days)
            if n:
                self.comm_log.add("EVT", f"data buffer: {n} file(s) older "
                                         f"than {days} day(s) deleted")
        threading.Thread(target=work, daemon=True).start()

    # tk-compatible after(): safe to call from ANY thread (engine/workers)
    def after(self, ms, fn):
        self._invoke.emit(int(ms), fn)

    def _on_invoke(self, ms, fn):
        if ms <= 0:
            fn()
        else:
            QTimer.singleShot(ms, fn)

    def closeEvent(self, e):
        if getattr(self, "kiosk", None) is not None and self.kiosk.engaged:
            e.ignore()                 # locked: the program cannot be closed
            return
        self.engine.stop()
        self.plc.stop()
        try:
            self.kiosk.release(wait=True)
            self.kiosk.recover(wait=True)
        except Exception:
            pass
        e.accept()

    # -- keyboard / mouse lock + master mode ------------------------------------
    def _kiosk_on(self):
        return bool(self.app_config.data["security"].get("kiosk_lock", True))

    def _engage_kiosk(self):
        if self.is_locked() and self._kiosk_on() and not self.master_mode:
            self.kiosk.engage()

    def setup_open(self):
        """Setup buttons visible (Add/Edit Scene, Scanner, MES, Machine,
        Cameras, Reset Camera...): MASTER mode only."""
        return bool(getattr(self, "master_mode", False))

    def controls_open(self):
        """Run bar, counters reset, logs: normal password or MASTER."""
        return (not self.is_locked()) or self.setup_open()

    def _enter_master(self):
        """Master password: everything opens - setup, keyboard + mouse."""
        self.master_mode = True
        self.app_config.data["locked"] = False
        self.app_config.save()
        self.kiosk.release()
        self.comm_log.add("EVT", "MASTER mode opened")
        self.refresh_screen()
        Message.ok(self, "MASTER MODE", "Everything is open.", auto_ms=2500)

    def is_master_password(self, pw):
        want = str(self.app_config.data["security"].get(
            "master_password_sha256", MASTER_DEFAULT_HASH))
        return bool(pw) and hash_password(pw) == want

    def ask_master(self, parent=None):
        """Master password only: frees keyboard + mouse, opens MASTER mode."""
        pw = ask_password(parent or self, "Master password",
                          "Only the master password frees the keyboard and "
                          "the mouse.")
        if pw is None:
            return
        if self.is_master_password(pw):
            self._enter_master()
        else:
            Message.error(parent or self, "Wrong password",
                          "That is not the master password.")

    def add_master_feature(self, label, fn):
        """Hidden features: shown only in MASTER mode (future use)."""
        self.master_features.append((label, fn))

    def leave_master(self):
        """Back to operator mode: program locked, keyboard + mouse locked."""
        self.master_mode = False
        self.app_config.data["locked"] = True
        self.app_config.save()
        self.comm_log.add("EVT", "MASTER mode closed - locked again")
        self.refresh_screen()
        QTimer.singleShot(300, self._engage_kiosk)

    def open_master_panel(self, parent=None):
        MasterPanel(parent or self, self).exec()

    # -- lock / controls -----------------------------------------------------
    def is_locked(self):
        return bool(self.app_config.data.get("locked", False))

    def lock(self):
        self.app_config.data["locked"] = True
        self.app_config.save()
        self.master_mode = False
        self.comm_log.add("EVT", "UI LOCKED (operator mode)")
        Message.ok(self, "LOCKED",
                  "Setup is now hidden. Operator mode."
                  + ("\nKeyboard and mouse work only in this program."
                     if self._kiosk_on() else ""))
        self.refresh_screen()
        QTimer.singleShot(300, self._engage_kiosk)

    def unlock_with_password(self, parent):
        pw = ask_password(parent, "Enter the password",
                          "The setup buttons stay hidden until the correct "
                          "password is entered.")
        if pw is None:
            return
        if pw == str(self.app_config.data.get("password", "1234")):
            # the program opens (run bar, logs), but no setup buttons and
            # keyboard + mouse stay locked: ONLY the master password
            # opens those
            self.app_config.data["locked"] = False
            self.app_config.save()
            self.comm_log.add("EVT", "UI UNLOCKED (controls open)")
            self.refresh_screen()
        elif self.is_master_password(pw):
            # MASTER: everything opens - setup, hidden features, keyboard
            self._enter_master()
        else:
            Message.error(parent, "Wrong password",
                          "That password is not correct. Please try again.")

    def lock_button(self, master):
        """Shared 'Controls'/'Lock' button for the top bars (plus the
        'Master' button while MASTER mode is open)."""
        if self.is_locked():
            b = styled_btn(master, "Unlock Setup",
                           lambda: self.unlock_with_password(master),
                           color="#f59f00")
        else:
            b = styled_btn(master, "Lock", self.lock, color="#44444e")
        extra = None
        if getattr(self, "master_mode", False):
            extra = styled_btn(master, "Master",
                               lambda: self.open_master_panel(master),
                               color="#845ef7")
        if extra is None:
            return b
        box = QWidget()
        box.setStyleSheet("background: transparent;")
        h = QHBoxLayout(box)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(8)
        h.addWidget(extra)
        h.addWidget(b)
        return box

    # -- operator session ----------------------------------------------------
    # The Operator ID is tied to *selecting* a model, not to building the
    # HeadScreen widget.  Going into scene creation / comm config / scanner
    # config and coming back rebuilds HeadScreen many times — those must NOT
    # re-ask.  Only leaving to the model list (or picking a different model)
    # ends the session.
    def get_operator(self, head_name):
        if self._operator_head == head_name:
            return self._operator_id
        return None

    def set_operator(self, head_name, operator_id):
        self._operator_head = head_name
        self._operator_id = operator_id

    def clear_operator(self):
        self._operator_head = None
        self._operator_id = None

    # -- navigation ----------------------------------------------------------
    def _swap(self, screen_cls, *args):
        if self.current_screen is not None:
            self.current_screen.destroy_screen()
        self.current_screen = screen_cls(self.container, self, *args)
        self.container_lay.addWidget(self.current_screen)

    def refresh_screen(self):
        if self._nav[0] == "home":
            self.show_home()
        elif self._nav[0] == "head":
            self.show_head(self._nav[1], announce=False)
        elif self._nav[0] == "comm":
            self.show_comm(self._nav[1])
        elif self._nav[0] == "camera":
            self.show_camera_setup()
        elif self._nav[0] == "cameras":
            self.show_cameras(self._nav[1])
        elif self._nav[0] == "build":
            self.show_build_parent(self._nav[1], self._nav[2])

    def show_home(self):
        self._nav = ("home",)
        self.clear_operator()          # back at the model list -> logged out
        self._swap(HomeScreen)

    def show_head(self, head_name, announce=True):
        if self._operator_head not in (None, head_name):
            self.clear_operator()      # a different model -> new operator
        self._nav = ("head", head_name)
        self.camera.set_model(self.heads.camera_store(head_name))
        self._swap(HeadScreen, head_name)
        self.plc.model_opened(head_name)
        if not announce:
            return
        sel = CommConfig(self.heads, head_name).data["head"].get("SELECT", "")
        if not str(sel).strip():
            self.comm_log.add("EVT", f"model '{head_name}' selected in UI "
                                     "(no Select-signal configured)")
        elif self.engine.enabled:
            self.engine.send(sel, why=f"model '{head_name}' selected in UI")
        else:
            self.comm_log.add("EVT", f"model '{head_name}' selected in UI "
                                     f"(comm OFF — '{sel}' not sent)")
       
    def show_build_parent(self, head_name, parent_name):
        self._nav = ("build", head_name, parent_name)
        self.camera.set_model(self.heads.camera_store(head_name))
        self._swap(BuildParentScreen, head_name, parent_name)

    def show_camera_setup(self):
        self._nav = ("camera",)
        self._swap(CameraSetupScreen)

    def show_cameras(self, head_name, on_done=None, start="auto"):
        """The model's cameras: choose them (with previews), then tune."""
        self._nav = ("cameras", head_name)
        self.camera.set_model(self.heads.camera_store(head_name))
        self._swap(ModelCamerasScreen, head_name, on_done, start)

    def finish_new_model(self, name, mes_copied=False):
        """The rest of 'Add Model' after the cameras are chosen."""
        if not mes_copied and Message.confirm(
                self, "Use MES for this model?",
                "Choose Yes if the results of this model must be sent to "
                "MES.\n\nYou can fill in the MES details later, with the "
                "MES button, after the model is finished."):
            self.heads.set_mes(name, enabled=True)
        if Message.confirm(
                self, "Use a barcode scanner?",
                "Choose Yes if the operator must scan a barcode before "
                "every test.\n\nYou can also set this up later, with the "
                "Scanner button."):
            ScannerDialog(self, self, name,
                          on_close=lambda: self.show_head(name)).show()
        else:
            self.show_head(name)

    def show_comm(self, head_name):
        self._nav = ("comm", head_name)
        self.camera.set_model(self.heads.camera_store(head_name))
        self._swap(CommScreen, head_name)

    # -- global trigger map --------------------------------------------------
    def build_trigger_map(self):
        """{text: scope} of every model.  The same text in several models
        is fine: the model that is open decides.  Only the Select signal
        must be different for every model."""
        # (station_extras)
        def report(text):
            self.comm_log.add("ERR", text)
        return station_extras.trigger_map(
            [(h, CommConfig(self.heads, h).data,
              self.heads.camera_qr_enabled(h))
             for h in self.heads.list_heads()], report)

    def dispatch_comm_trigger(self, scope, source):
        if scope[0] == "multi":
            # trigger shared by several models -> the one that is open
            cur = self._running_head()
            mine = station_extras.pick_scope(scope[1], cur)
            if mine is None:
                self.comm_log.add(
                    "EVT", "signal IGNORED — none of the models "
                           f"{', '.join(scope[1])} is open (client must send "
                           "the Select-signal first)")
                return
            scope = mine
        if scope[0] == "select":
            # SELECTION ONLY — never starts any detection run
            head = scope[1]
            already = (isinstance(self.current_screen, HeadScreen)
                       and self.current_screen.head == head)
            self.comm_log.add("EVT", f"client selected model '{head}'"
                                     + (" (already open)" if already else ""))
            if not already:
                self.show_head(head, announce=False)
            sel = CommConfig(self.heads, head).data["head"].get("SELECT", "")
            self.engine.send(sel, why=f"confirm model '{head}' selected")
            return
        if scope[0] == "run":
            head, run_scope = scope[1], scope[2]
            if not (isinstance(self.current_screen, HeadScreen)
                    and self.current_screen.head == head):
                self.comm_log.add(
                    "EVT", f"run trigger {run_scope} for model '{head}' "
                           "IGNORED — model not selected "
                           "(client must send the Select-signal first)")
                return
            self.current_screen.execute(run_scope, source)
            return
        if scope[0] == "ask":
            # the client asks "which model is running?" -> answer with the
            # Select-signal of the model that is open right now
            cur = self._running_head()
            if not cur:
                self.comm_log.add("EVT", "client asked for the current "
                                         "model - no model is open")
                return
            sel = CommConfig(self.heads, cur).data["head"].get("SELECT", "")
            self.comm_log.add("EVT", f"client asked current model -> '{cur}'")
            self.engine.send(sel, why=f"current model is '{cur}'")
            return
        if scope[0] == "back":
            head = self._running_head()
            if not head:
                self.comm_log.add("EVT", "back signal IGNORED — no model "
                                         "is open")
                return
            self.ask_client_notice(
                head, "back", "THE MACHINE ASKS TO GO BACK",
                "Go back to the model list, or continue with this model?")
            return
        if scope[0] == "qr":
            # the client says: part is in position -> read the QR by camera
            head = scope[1]
            if not (isinstance(self.current_screen, HeadScreen)
                    and self.current_screen.head == head):
                self.comm_log.add(
                    "EVT", f"QR trigger for model '{head}' IGNORED — model "
                           "not selected (client must send the "
                           "Select-signal first)")
                return
            self.current_screen.qr_client_trigger(source)


    def plc_screen(self):
        """For the PLC: ("model", screen) | ("home", None) | ("other",
        None) = a setup page that must not be closed by the PLC."""
        scr = self.current_screen
        if isinstance(scr, HeadScreen):
            return "model", scr
        return ("home" if isinstance(scr, HomeScreen) else "other"), None

    def _running_head(self):
        scr = self.current_screen
        if isinstance(scr, HeadScreen):
            return scr.head
        return None

    # -- client messages: ERROR... / WARNING... / back signal -----------------
    def client_message(self, text, source):
        """A line that is not a normal signal.  If it starts with the model's
        error / warning prefix, show it and ask: go back or continue."""
        scr = self.current_screen
        if not isinstance(scr, HeadScreen):
            self.comm_log.add("EVT", f"'{text}' matches no configured signal")
            return
        ev = CommConfig(self.heads, scr.head).data["events"]
        low = text.lower()
        for key, kind, head_txt in (("ERROR_PREFIX", "error", "ERROR FROM THE MACHINE"),
                                    ("WARN_PREFIX", "warn", "WARNING FROM THE MACHINE")):
            pre = str(ev.get(key, "") or "").strip()
            if pre and low.startswith(pre.lower()):
                msg = text[len(pre):].lstrip(" :-\t") or text
                self.comm_log.add("EVT", f"{kind} message from client: {msg}")
                self.ask_client_notice(scr.head, kind, head_txt, msg)
                return
        self.comm_log.add("EVT", f"'{text}' matches no configured signal")

    def ask_client_notice(self, head, kind, headline, text):
        old = self._alerts.pop("client_notice", None)
        if old is not None:
            old.close()
        dlg = ClientNotice(self, head, kind, headline, text)
        self._alerts["client_notice"] = dlg
        dlg.show()
        dlg.raise_()


class MasterPanel(QDialog):
    """MASTER mode: hidden features (registered with
    App.add_master_feature) and the keyboard / mouse lock."""

    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.setWindowTitle("Master")
        self.setModal(True)
        self.setMinimumWidth(560)
        _premium_dialog(self, "#845ef7")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(_band("MASTER", "#845ef7"))
        inner = QVBoxLayout()
        inner.setContentsMargins(26, 20, 26, 20)
        inner.setSpacing(10)
        st = QLabel("Program: " + ("LOCKED" if app.is_locked() else "open")
                    + "     Keyboard and mouse: "
                    + ("locked" if app.kiosk.engaged else "free"))
        st.setStyleSheet(f"color: {C_MUTED}; font-size: 11pt;")
        inner.addWidget(st)
        if app.master_features:
            for label, fn in app.master_features:
                inner.addWidget(styled_btn(
                    self, label, lambda f=fn: (self.accept(), f()),
                    color="#44444e"))
        else:
            n = QLabel("No hidden features yet.")
            n.setStyleSheet(f"color: {C_MUTED}; font-size: 11pt;")
            inner.addWidget(n)
        row = [styled_btn(self, "Close master mode",
                          lambda: (self.accept(), app.leave_master()),
                          color="#44444e")]
        row.append(styled_btn(self, "Close", self.accept, color=C_ACCENT))
        inner.addWidget(btn_row(row))
        lay.addLayout(inner)


class ClientNotice(QDialog):
    """Popup for an error / warning / back request sent by the client.
    Two buttons: go back to the model list, or continue.  Continue - or no
    answer for 10 s - sends the model's Select-signal back to the client."""
    WAIT_S = 10

    def __init__(self, app, head, kind, headline, text):
        super().__init__(app)
        self.app, self.head = app, head
        self._left = self.WAIT_S
        color = {"error": C_NG, "warn": C_WARN}.get(kind, "#2563c9")
        self.setWindowTitle("Message from the machine")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setModal(False)
        self.setMinimumWidth(min(620, fit_size(620, 300)[0]))
        _premium_dialog(self, color)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        band = _band(headline, color)
        lay.addWidget(band)
        body = QVBoxLayout()
        body.setContentsMargins(24, 18, 24, 18)
        body.setSpacing(14)
        t = QLabel(_short_text(text))
        t.setWordWrap(True)
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        t.setStyleSheet(f"color: {C_TEXT}; font-size: 15pt;")
        body.addWidget(t)
        self.cd = QLabel("")
        self.cd.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cd.setStyleSheet(f"color: {C_MUTED}; font-size: 10pt;")
        body.addWidget(self.cd)
        row = QHBoxLayout()
        row.setSpacing(10)
        for txt, col, fn in (("Go back to models", C_NEUTRAL, self._back),
                             ("Continue", C_OK, self._continue)):
            b = QPushButton(txt)
            b.setMinimumHeight(48)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            apply_btn_color(b, col)
            b.setStyleSheet(b.styleSheet() + " QPushButton { font-size: 13pt; }")
            b.clicked.connect(fn)
            row.addWidget(b, stretch=1)
        body.addLayout(row)
        lay.addLayout(body)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(1000)
        self._tick(first=True)

    def _tick(self, first=False):
        if not first:
            self._left -= 1
        if self._left <= 0:
            self._continue()          # no answer: send the model signal
            return
        self.cd.setText(f"Continues automatically in {self._left} s")

    def _done(self):
        self._timer.stop()
        if self.app._alerts.get("client_notice") is self:
            self.app._alerts.pop("client_notice", None)
        self.close()

    def _back(self):
        self._done()
        self.app.comm_log.add("EVT", "operator chose: go back to models")
        self.app.show_home()

    def _continue(self):
        self._done()
        sel = CommConfig(self.app.heads, self.head).data["head"].get("SELECT", "")
        self.app.comm_log.add("EVT", "operator chose / timed out: continue")
        self.app.engine.send(sel, why=f"continue - model '{self.head}' signal")


class BaseScreen(QWidget):
    def __init__(self, master, app):
        super().__init__()
        self.app = app
        self._alive = True

    def after(self, ms, fn):
        # tk-compatible; safe from worker threads (routes to the UI thread)
        self.app.after(ms, fn)

    def destroy_screen(self):
        self._alive = False
        self.setParent(None)
        self.deleteLater()


# ============================================================================
# COMM BAR + MONITOR
# ============================================================================
class CommBar(QFrame):
    """One line: machine connection lamp + status + the Monitor button.
    Connect / handshake / test signals all live in the Monitor window."""

    def __init__(self, master, app, mini_log_lines=0):
        super().__init__()
        self.app = app
        self._alive = True
        self.setStyleSheet(f"QFrame {{ background: {C_PANEL};"
                           f" border: 1px solid {C_LINE};"
                           f" border-radius: 10px; }}"
                           " QLabel { background: transparent;"
                           " border: none; }")
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 8, 8, 8)
        row.setSpacing(10)
        self.lamp = QLabel()
        self.lamp.setFixedSize(12, 12)
        row.addWidget(self.lamp)
        cap = QLabel("MACHINE")
        cap.setStyleSheet(f"color: {C_FAINT}; font-size: 8pt;"
                          " font-weight: 700; letter-spacing: 1px;")
        row.addWidget(cap)
        self.status_lbl = QLabel("")
        self.status_lbl.setStyleSheet(f"color: {C_MUTED}; font-size: 9pt;")
        row.addWidget(self.status_lbl, stretch=1)
        row.addWidget(styled_btn(self, "Monitor",
                                 lambda: CommMonitor(self, app).show(),
                                 color="#44444e"))
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll)
        self._timer.start(500)
        self._poll()

    def _poll(self):
        if not self._alive:
            return
        eng = self.app.engine
        on = eng.enabled and eng.client_count() > 0
        col = C_OK if on else (C_WARN if eng.enabled else C_FAINT)
        self.lamp.setStyleSheet(f"background: {col}; border-radius: 6px;")
        self.status_lbl.setText(eng.status_text())


class CommMonitor(QDialog):
    COLORS = {"IN": "#74c0fc", "OUT": "#69db7c",
              "ERR": "#ff8787", "EVT": "#9a9aa5"}

    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self._alive = True
        self._last_seq = 0
        self.setWindowTitle("Monitor - machine communication")
        self.resize(*fit_size(780, 660))
        lay = QVBoxLayout(self)

        # connection on/off + handshake: the only place these are switched
        ctl = QFrame()
        ctl.setStyleSheet(f"QFrame {{ background: {C_ELEV};"
                          f" border: 1px solid {C_LINE}; border-radius: 8px; }}"
                          " QLabel { background: transparent; border: none; }")
        cl = QHBoxLayout(ctl)
        cl.setContentsMargins(12, 8, 8, 8)
        cl.setSpacing(10)
        self.lamp = QLabel()
        self.lamp.setFixedSize(12, 12)
        cl.addWidget(self.lamp)
        self.status_lbl = QLabel("")
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setStyleSheet(f"color: {C_TEXT}; font-size: 10pt;")
        cl.addWidget(self.status_lbl, stretch=1)
        self.btn_toggle = styled_btn(self, "Connect", self.toggle_comm,
                                     color="#2f9e44")
        self.btn_hs = styled_btn(self, "Handshake ON", self.toggle_handshake,
                                 color="#44444e")
        cl.addWidget(self.btn_toggle)
        cl.addWidget(self.btn_hs)
        lay.addWidget(ctl)

        box = QGroupBox(" Connection (global) ")
        s = app.comm_settings.data
        self.vars = {}
        boxlay = QVBoxLayout(box)

        # which protocol talks to the machine
        prow = QHBoxLayout()
        pl_ = QLabel("Protocol")
        pl_.setStyleSheet("color: #c8c8d0; font-size: 9pt;")
        prow.addWidget(pl_)
        self.proto = CVar(QComboBox())
        self.proto.setup(comm_protocols(app), app.engine.protocol)
        self.proto.c.currentIndexChanged.connect(self._show_proto)
        prow.addWidget(self.proto.c, stretch=1)
        boxlay.addLayout(prow)

        def grid_of(fields, width=160):
            w = QWidget()
            w.setStyleSheet("background: transparent;")
            g = QGridLayout(w)
            g.setContentsMargins(0, 4, 0, 0)
            for i, (lbl, key, val) in enumerate(fields):
                l = QLabel(lbl)
                l.setStyleSheet("color: #c8c8d0; font-size: 9pt;")
                g.addWidget(l, i // 2, (i % 2) * 2)
                e = QLineEdit(str(val))
                e.setFixedWidth(width)
                self.vars[key] = SVar(e)
                g.addWidget(e, i // 2, (i % 2) * 2 + 1)
            return w, g

        # --- TCP server -----------------------------------------------------
        self.tcp_w, _ = grid_of(
            [("Listen IP", "ip", s["connection"].get("ip", "0.0.0.0")),
             ("TCP Port", "port", s["connection"].get("port", 5000)),
             ("Handshake ping (client->us)", "ping",
              s["handshake"].get("ping", "PING")),
             ("Handshake reply (us->client)", "reply",
              s["handshake"].get("reply", "PONG"))])
        boxlay.addWidget(self.tcp_w)

        # --- Siemens S7 -----------------------------------------------------
        s7 = s["s7"]
        hb = s7["heartbeat"]
        self.s7_w, g7 = grid_of(
            [("PLC IP", "s7_ip", s7.get("ip", "")),
             ("Port", "s7_port", s7.get("port", 102)),
             ("Rack", "s7_rack", s7.get("rack", 0)),
             ("Slot", "s7_slot", s7.get("slot", 1)),
             ("Read every (ms)", "s7_poll", s7.get("poll_ms", 20)),
             ("Heartbeat address", "s7_hb", hb.get("address", "")),
             ("Heartbeat every (s)", "s7_hb_s", hb.get("period_s", 0.5)),
             ("Heartbeat counts to", "s7_hb_max", hb.get("max", 100))],
            width=150)
        r0 = g7.rowCount()
        for i, (key, text, val) in enumerate((
                ("s7_sel", "Open the model the PLC has selected on connect",
                 s7.get("select_on_connect", True)),
                ("s7_hb_cam", "Heartbeat only while the camera is OK",
                 hb.get("only_camera_ok", True)),
                ("s7_reset", "Write 0 to the result words on each trigger",
                 s7.get("reset_outputs", False)))):
            c = QCheckBox(text)
            c.setChecked(bool(val))
            c.setStyleSheet("color: #c8c8d0; font-size: 9pt;")
            self.vars[key] = BVar(c)
            g7.addWidget(c, r0 + i, 0, 1, 4)
        trow = QHBoxLayout()
        tl = QLabel("Test read")
        tl.setStyleSheet("color: #c8c8d0; font-size: 9pt;")
        trow.addWidget(tl)
        self.read_entry = QLineEdit()
        self.read_entry.setPlaceholderText("DB1.DBW4")
        self.read_entry.returnPressed.connect(self.test_read)
        trow.addWidget(self.read_entry, stretch=1)
        trow.addWidget(styled_btn(self, "Read", self.test_read))
        self.read_lbl = QLabel("")
        self.read_lbl.setStyleSheet(f"color: {C_MUTED}; font-size: 9pt;")
        trow.addWidget(self.read_lbl, stretch=1)
        g7.addLayout(trow, r0 + 3, 0, 1, 4)
        hint = QLabel("PLC: PUT/GET access ON, data blocks with optimized "
                      "access OFF.  S7-1200/1500: rack 0, slot 1.  "
                      "S7-300: rack 0, slot 2.  Leave the heartbeat "
                      "address empty to switch it off.")
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {C_FAINT}; font-size: 8pt;")
        g7.addWidget(hint, r0 + 4, 0, 1, 4)
        boxlay.addWidget(self.s7_w)

        savew = QHBoxLayout()
        savew.addStretch()
        savew.addWidget(styled_btn(self, "Save settings",
                                   self.save_settings, color="#2f9e44"))
        savew.addStretch()
        boxlay.addLayout(savew)
        lay.addWidget(box)

        t = QLabel("ALL CLIENT TRAFFIC  (IN = client sent · OUT = we sent)")
        t.setStyleSheet(f"color: {C_MUTED}; font-weight: bold;")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(t)

        self.txt = QTextEdit()
        self.txt.setReadOnly(True)
        lay.addWidget(self.txt, stretch=1)

        sim = QHBoxLayout()
        sl = QLabel("Simulate machine:")
        sl.setStyleSheet("color: #c8c8d0; font-size: 9pt;")
        self.sim_lbl = sl
        sim.addWidget(sl)
        self.sim_entry = QLineEdit()
        self.sim_entry.returnPressed.connect(self.simulate)
        sim.addWidget(self.sim_entry, stretch=1)
        sim.addWidget(styled_btn(self, "Send", self.simulate))
        lay.addLayout(sim)

        pl = QLabel(f"Log files: {os.path.abspath(COMM_LOG_DIR)}"
                    "  (one file per day)")
        pl.setStyleSheet(f"color: {C_FAINT}; font-size: 8pt;")
        pl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(pl)

        self._append(self.app.comm_log.since(0))
        self._show_proto()
        self._refresh_ctl()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll)
        self._timer.start(300)

    def closeEvent(self, e):
        self._alive = False
        e.accept()

    def _show_proto(self, *_):
        """Show the settings of the protocol picked in the combo box."""
        s7 = self.proto.get() == "siemens_s7"
        self.tcp_w.setVisible(not s7)
        self.s7_w.setVisible(s7)
        self.btn_hs.setVisible(not s7)
        self.sim_lbl.setText("Simulate PLC  (signal or DB1.DBW4=1):" if s7
                             else "Simulate machine:")

    def test_read(self):
        eng = self.app.engine.engines["siemens_s7"]
        text = self.read_entry.text().strip()
        if not text:
            return
        ok, msg = eng.read_now(text)
        self.read_lbl.setText(("= " if ok else "") + msg)
        self.read_lbl.setStyleSheet(
            f"color: {C_OK if ok else C_NG}; font-size: 9pt;")

    def toggle_comm(self):
        if self.app.engine.enabled:
            self.app.engine.stop()
        else:
            self.app.engine.start()
        self._refresh_ctl()

    def toggle_handshake(self):
        hs = self.app.comm_settings.data["handshake"]
        hs["enabled"] = not hs.get("enabled", True)
        self.app.comm_settings.save()
        self.app.comm_log.add("EVT", "handshake "
                              + ("ENABLED" if hs["enabled"] else "DISABLED"))
        self._refresh_ctl()

    def _refresh_ctl(self):
        eng = self.app.engine
        on = eng.enabled and eng.client_count() > 0
        col = C_OK if on else (C_WARN if eng.enabled else C_FAINT)
        self.lamp.setStyleSheet(f"background: {col}; border-radius: 6px;")
        self.status_lbl.setText(eng.status_text())
        self.btn_toggle.setText("Disconnect" if eng.enabled else "Connect")
        apply_btn_color(self.btn_toggle,
                        "#44444e" if eng.enabled else "#2f9e44")
        hs_on = self.app.comm_settings.data["handshake"].get("enabled", True)
        self.btn_hs.setText(f"Handshake {'ON' if hs_on else 'OFF'}")

    def save_settings(self):
        proto = self.proto.get()
        s = self.app.comm_settings.data
        v = lambda k: self.vars[k].get().strip()          # noqa: E731
        if proto == "siemens_s7":
            try:
                port = int(v("s7_port"))
                rack, slot = int(v("s7_rack")), int(v("s7_slot"))
                poll = int(v("s7_poll"))
                hb_s, hb_max = float(v("s7_hb_s")), int(v("s7_hb_max"))
            except ValueError:
                Message.error(self, "Bad value",
                              "Port, rack, slot, read time and heartbeat "
                              "values must be numbers.")
                return
            hb_addr = v("s7_hb")
            if hb_addr:
                try:
                    plc_s7.parse_addr(hb_addr)
                except ValueError as e:
                    Message.error(self, "Bad heartbeat address", str(e))
                    return
            s7 = s["s7"]
            s7.update(ip=v("s7_ip"), port=port, rack=rack, slot=slot,
                      poll_ms=max(5, poll),
                      select_on_connect=bool(self.vars["s7_sel"].get()),
                      reset_outputs=bool(self.vars["s7_reset"].get()))
            s7["heartbeat"].update(
                address=hb_addr, period_s=max(0.1, hb_s),
                max=max(1, hb_max),
                only_camera_ok=bool(self.vars["s7_hb_cam"].get()))
            what = f"Siemens S7 {s7['ip']} rack {rack} slot {slot}"
        else:
            try:
                port = int(v("port"))
            except ValueError:
                Message.error(self, "Bad port",
                                     "TCP port must be a number.")
                return
            s["connection"]["ip"] = v("ip") or "0.0.0.0"
            s["connection"]["port"] = port
            s["handshake"]["ping"] = v("ping")
            s["handshake"]["reply"] = v("reply")
            what = f"TCP {s['connection']['ip']}:{port}"
        self.app.comm_settings.save()
        self.app.comm_log.add("EVT", f"settings saved ({what})")
        if proto != self.app.engine.protocol:
            self.app.engine.set_protocol(proto)     # restarts if it was ON
        elif self.app.engine.enabled:
            self.app.engine.stop()
            self.app.engine.start()
        self._refresh_ctl()

    def simulate(self):
        text = self.sim_entry.text().strip()
        if not text:
            return
        self.sim_entry.clear()
        self.app.engine.simulate(text)

    def _append(self, entries):
        if not entries:
            return
        self._last_seq = entries[-1][0]
        for _, line in entries:
            kind = line.split("|")[1].strip() if "|" in line else "EVT"
            col = self.COLORS.get(kind, "#c8c8d0")
            self.txt.append(f'<span style="color:{col}">'
                            f'{html.escape(line, quote=False)}</span>')
        self.txt.verticalScrollBar().setValue(
            self.txt.verticalScrollBar().maximum())

    def _poll(self):
        if not self._alive:
            return
        self._refresh_ctl()
        self._append(self.app.comm_log.since(self._last_seq))


class DetectionLogDialog(QDialog):
    """What-happened log for one model — opened on demand with a button,
    the same way the Monitor dialog opens for communication events."""

    def __init__(self, master, lines):
        super().__init__(master)
        self.setWindowTitle("Detection Logs")
        self.resize(*fit_size(640, 560))
        lay = QVBoxLayout(self)
        t = QLabel("WHAT THE MODEL HAS BEEN DOING")
        t.setStyleSheet(f"color: {C_MUTED}; font-weight: bold;")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(t)
        self.txt = QTextEdit()
        self.txt.setReadOnly(True)
        self.txt.setStyleSheet(
            f"QTextEdit {{ background: {C_FIELD}; color: #c8c8d0;"
            f" border: none; border-radius: 6px; font-size: 9pt; }}")
        for msg in lines:
            self.txt.append(html.escape(msg, quote=False))
        self.txt.verticalScrollBar().setValue(
            self.txt.verticalScrollBar().maximum())
        lay.addWidget(self.txt, stretch=1)
        close_row = QHBoxLayout()
        close_row.addStretch()
        close_row.addWidget(styled_btn(self, "Close", self.close,
                                       color="#44444e"))
        lay.addLayout(close_row)

    def append_line(self, msg):
        self.txt.append(html.escape(msg, quote=False))
        self.txt.verticalScrollBar().setValue(
            self.txt.verticalScrollBar().maximum())


# ============================================================================
# SCANNER CONFIG DIALOG  (quick-input scan box — no device to pick)
# ============================================================================
class ScannerDialog(QDialog):
    def __init__(self, master, app, head_name, on_close=None):
        super().__init__(master)
        self.app = app
        self.head = head_name
        self.on_close = on_close
        self._alive = True
        self.setWindowTitle(f"Barcode Scanner — {head_name}")
        self.resize(*fit_size(560, 520))

        cfg = app.heads.get_scanner(head_name)
        lay = QVBoxLayout(self)
        title = QLabel(f"BARCODE SCANNER  —  model '{head_name}'")
        title.setStyleSheet("color: white; font-size: 13pt;"
                            " font-weight: bold;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(title)
        sub = QLabel("The scanner step runs BEFORE the scenes: each cycle "
                     "first needs a scan\nbefore detection can run (sending "
                     "to the client is attempted on scan).")
        sub.setStyleSheet(f"color: {C_MUTED}; font-size: 9pt;")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(sub)

        box = panel()
        boxlay = QVBoxLayout(box)
        self.var_enabled = BVar(QCheckBox(
            "Enable barcode scanner for this model"))
        self.var_enabled.c.setStyleSheet("font-weight: bold;")
        self.var_enabled.set(bool(cfg.get("enabled")))
        boxlay.addWidget(self.var_enabled.c)

        how = QLabel("No device to configure.  A scan opens a floating "
                     "input box on top of\neverything that holds the "
                     "keyboard: the cursor stays in it and nothing\nelse "
                     "can be typed into until Enter.  Any keyboard-wedge "
                     "scanner works.")
        how.setStyleSheet(f"color: {C_FAINT}; font-size: 8pt;")
        boxlay.addWidget(how)

        srow = QHBoxLayout()
        sl = QLabel("Part scan source:")
        sl.setStyleSheet("color: #c8c8d0;")
        srow.addWidget(sl)
        self.var_source = CVar(QComboBox())
        self.var_source.setup(PART_SOURCES, cfg.get("source", "scanner"))
        srow.addWidget(self.var_source.c, stretch=1)
        boxlay.addLayout(srow)
        srcn = QLabel("Operator ID is ALWAYS scanned with the scanner.  With\n"
                      "'Camera' the PART is read by the camera: add QR scanners\n"
                      "while building a scene (5. QR Scanner) and mark ONE as\n"
                      "master.  After Finish Model, a SCAN QR CODE button starts\n"
                      "every cycle (set its client signals in Comm Config).")
        srcn.setStyleSheet(f"color: {C_FAINT}; font-size: 8pt;")
        boxlay.addWidget(srcn)

        row2 = QHBoxLayout()
        pl = QLabel("Prefix for client:")
        pl.setStyleSheet("color: #c8c8d0;")
        row2.addWidget(pl)
        pe = QLineEdit(cfg.get("prefix", ""))
        pe.setFixedWidth(180)
        self.var_prefix = SVar(pe)
        row2.addWidget(pe)
        row2.addStretch()
        boxlay.addLayout(row2)
        hint = QLabel("what we send = prefix + barcode "
                      "(e.g. 'BC:' -> 'BC:12345678')")
        hint.setStyleSheet(f"color: {C_FAINT}; font-size: 8pt;")
        boxlay.addWidget(hint)

        self.var_send = BVar(QCheckBox(
            "Send barcode to client (auto-sent on scan; "
            "runs continue even if no client yet)"))
        self.var_send.set(bool(cfg.get("send_to_client", True)))
        boxlay.addWidget(self.var_send.c)

        self.var_auto = BVar(QCheckBox(
            "Pop the scan box up automatically at the start of every cycle"))
        self.var_auto.set(bool(cfg.get("auto_popup", True)))
        boxlay.addWidget(self.var_auto.c)

        self.var_req_op = BVar(QCheckBox(
            "Require Operator ID scan when model is opened"))
        self.var_req_op.set(bool(cfg.get("require_operator", False)))
        boxlay.addWidget(self.var_req_op.c)

        trow = QHBoxLayout()
        self.btn_test = styled_btn(self, "Test scan", self.start_test,
                                   color="#f59f00")
        trow.addWidget(self.btn_test)
        self.test_lbl = QLabel("press Test — the scan box opens, then scan")
        self.test_lbl.setStyleSheet(f"color: {C_MUTED}; font-size: 9pt;")
        self.test_lbl.setWordWrap(True)
        trow.addWidget(self.test_lbl, stretch=1)
        boxlay.addLayout(trow)
        lay.addWidget(box, stretch=1)

        brow = QHBoxLayout()
        brow.addStretch()
        brow.addWidget(styled_btn(self, "Save", self.save,
                                  color="#2f9e44"))
        brow.addWidget(styled_btn(self, "Close", self._close,
                                  color="#44444e"))
        brow.addStretch()
        lay.addLayout(brow)

    # ------------------------------------------------------------------
    def start_test(self):
        timeout = int(self.app.app_config.data["scanner"]
                      .get("test_timeout_s", 10))
        code = QuickScanInput.ask(
            self, prompt="TEST SCAN",
            sub="scan a barcode now — the keyboard is locked to this box",
            timeout_s=timeout)
        if code:
            self.test_lbl.setText(f"Scanned:  '{code}'")
            self.test_lbl.setStyleSheet("color: #69db7c; font-size: 9pt;")
        else:
            self.test_lbl.setText("Nothing was scanned.")
            self.test_lbl.setStyleSheet("color: #ff8787; font-size: 9pt;")

    def save(self):
        self.app.heads.set_scanner(
            self.head,
            enabled=bool(self.var_enabled.get()),
            prefix=self.var_prefix.get(),
            send_to_client=bool(self.var_send.get()),
            auto_popup=bool(self.var_auto.get()),
            require_operator=bool(self.var_req_op.get()),
            source=self.var_source.get() or "scanner")
        self.app.comm_log.add("EVT",
                              f"scanner config saved for model '{self.head}' "
                              f"(enabled={self.var_enabled.get()}, "
                              f"source={self.var_source.get()}, "
                              f"auto_popup={self.var_auto.get()}, "
                              f"require_operator={self.var_req_op.get()})")

    def _close(self):
        self._alive = False
        cb, self.on_close = self.on_close, None
        self.close()
        if cb:
            cb()

    def closeEvent(self, e):
        self._alive = False
        cb, self.on_close = self.on_close, None
        e.accept()
        if cb:
            cb()


# ============================================================================
# MES CONFIG DIALOG  (available once the model is finished)
# ============================================================================
class MesDialog(QDialog):
    FIELDS = [
        ("mes_ip",           "MES IP / host:",      False),
        ("username",         "Username:",           False),
        ("password",         "Password:",           True),
        ("login_stage_name", "Login stage name:",   False),
        ("stage_id",         "Stage ID:",           False),
        ("stage_name",       "Stage name:",         False),
        ("product_id",       "Product ID:",         False),
        ("product_name",     "Product name:",       False),
        ("operator_id",      "Operator ID:",        False),
        ("created_by",       "Created by:",         False),
        ("machine_no",       "Machine no:",         False),
        ("defect_type",      "Defect type (NG):",   False),
        ("file_format",      "Report file format:", False),
    ]

    def __init__(self, master, app, head_name, on_close=None):
        super().__init__(master)
        self.app = app
        self.head = head_name
        self.on_close = on_close
        self.setWindowTitle(f"MES settings - {head_name}")
        self.resize(*fit_size(600, 700, min_h=480))

        cfg = app.heads.get_mes(head_name)
        lay = QVBoxLayout(self)

        title = QLabel(f"MES SETTINGS   -   model '{head_name}'")
        title.setStyleSheet("color: white; font-size: 13pt;"
                            " font-weight: bold;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(title)

        if not MES_AVAILABLE:
            warn = QLabel("MES cannot be used: mes_client is missing "
                          f"({MES_IMPORT_ERR}).\nPut mes_client.py next to "
                          "this file and install 'requests'.")
            warn.setStyleSheet("color: #ff8787; font-size: 9pt;")
            warn.setWordWrap(True)
            lay.addWidget(warn)

        self.var_enabled = BVar(QCheckBox(
            "Send the results of this model to MES"))
        self.var_enabled.c.setStyleSheet("font-weight: bold;")
        self.var_enabled.set(bool(cfg.get("enabled")))
        lay.addWidget(self.var_enabled.c)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = panel()
        form = QVBoxLayout(inner)
        self.vars = {}
        for key, label, is_pw in self.FIELDS:
            row = QHBoxLayout()
            l = QLabel(label)
            l.setStyleSheet("color: #c8c8d0;")
            l.setMinimumWidth(160)
            row.addWidget(l)
            e = QLineEdit(str(cfg.get(key, "")))
            if is_pw:
                e.setEchoMode(QLineEdit.EchoMode.Password)
            e.setStyleSheet(f"background: {C_FIELD}; color: white;"
                            " padding: 5px; border-radius: 4px;")
            self.vars[key] = SVar(e)
            row.addWidget(e, stretch=1)
            form.addLayout(row)
        scroll.setWidget(inner)
        lay.addWidget(scroll, stretch=1)

        # ---- validation serials: MES is DISABLED for these (password)
        self._val_serials = [str(x).strip() for x in
                             (cfg.get("validation_serials") or [])
                             if str(x).strip()]
        self._val_unlocked = False
        vbox = QGroupBox(" VALIDATION BARCODES (never sent to MES) ")
        vlay = QVBoxLayout(vbox)
        vlay.addWidget(hint_label(
            "A part whose barcode is in this list is tested as usual, but "
            "nothing about it is sent to MES. Every other barcode uses MES "
            "normally.", C_FAINT))
        self.val_list = QListWidget()
        self.val_list.setFixedHeight(90)
        vlay.addWidget(self.val_list)
        vrow = QHBoxLayout()
        self.val_edit = QLineEdit()
        self.val_edit.setPlaceholderText("type or scan a barcode, then "
                                         "press Enter")
        self.val_edit.setStyleSheet(f"background: {C_FIELD}; color: white;"
                                    " padding: 5px; border-radius: 4px;")
        self.val_edit.returnPressed.connect(self._val_add)
        vrow.addWidget(self.val_edit, stretch=1)
        self.val_add_btn = styled_btn(vbox, "+ Add", self._val_add,
                                      color="#2f9e44")
        vrow.addWidget(self.val_add_btn)
        self.val_del_btn = styled_btn(vbox, "Remove selected",
                                      self._val_remove, color="#c92a2a")
        vrow.addWidget(self.val_del_btn)
        vlay.addLayout(vrow)
        self.val_unlock_btn = styled_btn(
            vbox, "Unlock with the validation password", self._val_unlock,
            color="#f59f00")
        vlay.addWidget(self.val_unlock_btn)
        lay.addWidget(vbox)
        self._val_refresh()

        self.var_prev = BVar(QCheckBox(
            "Check the previous station in MES after every barcode scan"))
        self.var_prev.c.setToolTip(
            "Off: every scanned part can be tested. MES is not asked if it "
            "passed the station before,\nor if it already passed this "
            "station. The results are still sent to MES.")
        self.var_prev.set(bool(cfg.get("check_previous", True)))
        lay.addWidget(self.var_prev.c)

        self.var_block = BVar(QCheckBox(
            "Do not allow a part that failed the station before this one "
            "(applies once the screen is locked for production)"))
        self.var_block.set(bool(cfg.get("block_on_prev_fail", True)))
        lay.addWidget(self.var_block.c)
        self.var_block.c.setEnabled(self.var_prev.get())
        self.var_prev.c.toggled.connect(self.var_block.c.setEnabled)

        self.var_imgs = BVar(QCheckBox(
            "Send the result pictures to MES after every part"))
        self.var_imgs.set(bool(cfg.get("upload_images", True)))
        lay.addWidget(self.var_imgs.c)

        note = QLabel("Logs are written to:  "
                      + app.heads.mes_log_dir(head_name))
        note.setStyleSheet(f"color: {C_FAINT}; font-size: 8pt;")
        note.setWordWrap(True)
        lay.addWidget(note)

        self.test_lbl = QLabel("Press Test connection to check these "
                               "details.")
        self.test_lbl.setStyleSheet(f"color: {C_MUTED}; font-size: 9pt;")
        self.test_lbl.setWordWrap(True)
        lay.addWidget(self.test_lbl)

        brow = QHBoxLayout()
        brow.addStretch()
        brow.addWidget(styled_btn(self, "Copy from another model",
                                  self._copy_other, color="#44444e"))
        brow.addWidget(styled_btn(self, "Test connection", self.test_login,
                                  color="#f59f00"))
        brow.addWidget(styled_btn(self, "Save", self.save,
                                  color="#2f9e44"))
        brow.addWidget(styled_btn(self, "Close", self._close,
                                  color="#44444e"))
        brow.addStretch()
        lay.addLayout(brow)

    # ------------------------------------------------------------------
    def _copy_other(self):
        if "mes" not in copy_settings(self, self.app, self.head, ("mes",)):
            return
        cb, self.on_close = self.on_close, None      # show the new values
        master = self.parent()
        self.close()
        MesDialog(master, self.app, self.head, on_close=cb).show()

    def _val_refresh(self):
        self.val_list.clear()
        self.val_list.addItems(self._val_serials)
        for w in (self.val_edit, self.val_add_btn, self.val_del_btn):
            w.setEnabled(self._val_unlocked)
        self.val_unlock_btn.setVisible(not self._val_unlocked)

    def _val_unlock(self):
        if self.app.ask_validation_password(self):
            self._val_unlocked = True
            self._val_refresh()
            self.val_edit.setFocus()

    def _val_add(self):
        if not self._val_unlocked:
            return
        code = self.val_edit.text().strip()
        self.val_edit.clear()
        if not code:
            return
        if code in self._val_serials:
            Message.info(self, "ALREADY IN THE LIST",
                         f"The barcode '{code}' is already saved.",
                         auto_ms=3000)
        else:
            self._val_serials.append(code)
            self._val_refresh()
            self.val_list.scrollToBottom()
        self.val_edit.setFocus()

    def _val_remove(self):
        if not self._val_unlocked:
            return
        sel = [i.text() for i in self.val_list.selectedItems()]
        if sel:
            self._val_serials = [x for x in self._val_serials
                                 if x not in sel]
            self._val_refresh()

    def _collect(self):
        d = {k: self.vars[k].get().strip() for k, _, _ in self.FIELDS}
        d["validation_serials"] = list(self._val_serials)
        d["enabled"] = bool(self.var_enabled.get())
        d["check_previous"] = bool(self.var_prev.get())
        d["block_on_prev_fail"] = bool(self.var_block.get())
        d["upload_images"] = bool(self.var_imgs.get())
        return d

    def test_login(self):
        if not MES_AVAILABLE:
            self.test_lbl.setText(f"Not available: "
                                  f"({MES_IMPORT_ERR})")
            self.test_lbl.setStyleSheet("color: #ff8787; font-size: 9pt;")
            return
        cfg = self._collect()
        cfg["results_dir"] = self.app.heads.mes_log_dir(self.head)
        self.test_lbl.setText("connecting…")
        self.test_lbl.setStyleSheet("color: #ffd43b; font-size: 9pt;")
        sess = MesSession(self.app, self.head, cfg)

        def done(res):
            ok, msg = res
            self.test_lbl.setText(("Connected. " if ok else "Failed. ")
                                  + str(msg))
            self.test_lbl.setStyleSheet(
                f"color: {'#69db7c' if ok else '#ff8787'}; font-size: 9pt;")
            sess.logout()
        sess.login_async(done)

    def save(self):
        cfg = self._collect()
        if cfg["enabled"]:
            missing = [lbl for k, lbl, _ in self.FIELDS
                       if k in ("mes_ip", "username", "password", "stage_id",
                                "product_id") and not cfg.get(k)]
            if missing:
                Message.error(
                    self, "MES DETAILS MISSING",
                    "Fill in: " + ", ".join(missing))
                return
        self.app.heads.set_mes(self.head, **cfg)
        self.app.comm_log.add("EVT", f"MES config saved for model "
                                     f"'{self.head}' "
                                     f"(enabled={cfg['enabled']}, "
                                     f"check_previous="
                                     f"{cfg['check_previous']})")
        Message.ok(self, "SAVED",
                   f"The MES settings for '{self.head}' are saved.")

    def _close(self):
        cb, self.on_close = self.on_close, None
        self.close()
        if cb:
            cb()

    def closeEvent(self, e):
        cb, self.on_close = self.on_close, None
        e.accept()
        if cb:
            cb()


# ============================================================================
# OPERATOR ID SCAN DIALOG (runs once when opening model if required)
# ============================================================================
class OperatorScanDialog(QDialog):
    def __init__(self, master, app, head_name, mes=False):
        super().__init__(master)
        self.app = app
        self.head_name = head_name
        self.operator_id = None
        self._alive = True
        self.setWindowTitle(("MES Login" if mes else "Operator Login")
                            + f" — {head_name}")
        self.setFixedSize(480, 250)
        self.setStyleSheet("QDialog { background-color: #1c1c22; }")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(12)

        t = QLabel("MES LOGIN - SCAN YOUR USER ID" if mes
                   else "SCAN YOUR ID BADGE")
        t.setStyleSheet("color: #ffd43b; font-size: 15pt; font-weight: bold;")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(t)

        sub = QLabel((f"Model '{head_name}' sends its results to MES.\n"
                      "Scan or type your User ID, then press Enter."
                      if mes else
                      f"Model '{head_name}' requires Operator ID "
                      "authentication.\nPress Scan (or F2) — the scan box "
                      "takes the keyboard until you press Enter."))
        sub.setStyleSheet(f"color: {C_MUTED}; font-size: 9pt;")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(sub)

        self.status_lbl = QLabel("Waiting for scan…")
        self.status_lbl.setStyleSheet(f"color: {C_FAINT}; font-size: 10pt;")
        self.status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.status_lbl)

        brow = QHBoxLayout()
        brow.addStretch()
        brow.addWidget(styled_btn(self, "Scan  (F2)", self.open_scan,
                                  color="#3b6ef5"))
        brow.addWidget(styled_btn(self, "Cancel", self.reject,
                                  color="#44444e"))
        brow.addStretch()
        lay.addLayout(brow)

        QShortcut(QKeySequence("F2"), self, activated=self.open_scan)
        # open the scan box straight away
        QTimer.singleShot(250, self.open_scan)

    def open_scan(self):
        if not self._alive:
            return
        code = QuickScanInput.ask(
            self, prompt="SCAN OPERATOR ID",
            sub=f"model '{self.head_name}' — scan your ID badge, "
                "or type it and press Enter")
        if code:
            self.operator_id = code
            self.accept()
        else:
            self.status_lbl.setText("No ID scanned — press Scan (F2) "
                                    "to try again.")
            self.status_lbl.setStyleSheet("color: #ff8787; font-size: 10pt;")

    def reject(self):
        self._alive = False
        super().reject()

    def closeEvent(self, e):
        self._alive = False
        e.accept()


# ============================================================================
# SCREEN 1 — HOME (model selection + comm + lock)
# ============================================================================
class HomeScreen(BaseScreen):
    def __init__(self, master, app):
        super().__init__(master, app)
        self.setStyleSheet(f"background-color: {C_BG};")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(26, 16, 26, 16)
        lay.setSpacing(12)
        top = QHBoxLayout()
        head = QVBoxLayout()
        head.setSpacing(2)
        t = QLabel("Vision Inspection")
        t.setStyleSheet(f"color: {C_TEXT}; font-size: 22pt; font-weight: 800;"
                        " letter-spacing: 0.4px;")
        head.addWidget(t)
        sub = section_title("select a model to open")
        sub.setAlignment(Qt.AlignmentFlag.AlignLeft)
        head.addWidget(sub)
        top.addLayout(head)
        top.addStretch()
        if app.setup_open():
            top.addWidget(styled_btn(self, "Camera Setup",
                                     app.show_camera_setup,
                                     color="#44444e"))
        top.addWidget(app.lock_button(self))
        lay.addLayout(top)
        if app.setup_open():
            lay.addWidget(hint_label(
                "A model holds everything needed to check one part: what the "
                "camera looks at, the good/bad rule, the barcode scanner and "
                "the machine connection."))
            lay.addWidget(CommBar(self, app, mini_log_lines=4))
            addrow = QHBoxLayout()
            addrow.addStretch()
            addrow.addWidget(styled_btn(self, "Add Model", self.add_head,
                                        color="#2f9e44"))
            addrow.addStretch()
            lay.addLayout(addrow)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.list_frame = QWidget()
        self.list_lay = QVBoxLayout(self.list_frame)
        self.list_lay.setContentsMargins(40, 8, 40, 8)
        self.list_lay.setSpacing(8)
        self.list_lay.addStretch()
        scroll.setWidget(self.list_frame)
        lay.addWidget(scroll, stretch=1)
        self.refresh()

    def refresh(self):
        while self.list_lay.count() > 1:      # keep trailing stretch
            it = self.list_lay.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        heads = self.app.heads.list_heads()
        if not heads:
            empty = QLabel("No models yet.\nPress  Add Model  to make the "
                           "first one.")
            empty.setStyleSheet(f"color: {C_FAINT}; font-size: 13pt;")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.list_lay.insertWidget(0, empty)
            return
        for i, h in enumerate(heads):
            row = panel(C_ELEV)
            rlay = QHBoxLayout(row)
            rlay.setContentsMargins(16, 10, 16, 10)
            rlay.setSpacing(10)
            name = QLabel(h)
            name.setStyleSheet(f"color: {C_TEXT}; font-size: 13pt;"
                               " font-weight: 700;")
            rlay.addWidget(name)
            cnt = self.app.heads.get_counters(h)["cycle"]
            if not self.app.setup_open():
                status = (f"   cycles  OK {cnt['ok']} / NG {cnt['ng']}")
            else:
                cfg = CommConfig(self.app.heads, h)
                done, total, _ = cfg.progress()
                sc = self.app.heads.get_scanner(h)
                status = (f"  {len(self.app.heads.list_parents(h))} scene(s)"
                          "   ·   " + ("finished"
                                       if self.app.heads.is_finished(h)
                                       else "still being built")
                          + f"   ·   connection {done}/{total}"
                          + "   ·   scanner "
                          + ('on' if sc.get('enabled') else 'off')
                          + f"   ·   OK {cnt['ok']} / NG {cnt['ng']}")
            st = QLabel(status)
            st.setStyleSheet(f"color: {C_MUTED}; font-size: 9pt;")
            rlay.addWidget(st)
            rlay.addStretch()
            rowbtns = []
            if self.app.setup_open():
                rowbtns.append(styled_btn(
                    row, "Delete", lambda hh=h: self.delete_head(hh),
                    color="#c92a2a"))
            rowbtns.append(styled_btn(row, "Open",
                                      lambda hh=h: self.app.show_head(hh),
                                      color="#2f9e44"))
            for b in rowbtns:
                b.setFixedWidth(104)
            rlay.addWidget(btn_group(rowbtns))
            self.list_lay.insertWidget(i, row)

    def add_head(self):
        name = ask_text(self, "Name the new model",
                        "Use the name of the part this station checks.",
                        placeholder="for example:  bracket A12")
        if not name or not name.strip():
            return
        name = name.strip()
        if self.app.heads.exists(name):
            Message.info(self, "Model exists",
                                    f"Model '{name}' already exists — "
                                    "opening it.")
            self.app.show_head(name)
            return
        self.app.heads.create(name)
        # first step of a new model: which cameras it uses (previews, order,
        # tuning); then the MES and barcode questions
        app = self.app
        got = set()
        if len(app.heads.list_heads()) > 1 and Message.confirm(
                self, "Copy settings from another model?",
                "The new model can start with the cameras and the MES "
                "settings of a model you have already."):
            got = copy_settings(self, app, name, ("cameras", "mes"))
        app.show_cameras(
            name, on_done=lambda: app.finish_new_model(
                name, mes_copied="mes" in got),
            start="auto" if "cameras" in got else "picker")

    def delete_head(self, head_name):
        if Message.confirm(
                self, "Delete this model?",
                f"Everything saved for the model '{head_name}' will be "
                "deleted for good: its scenes, its master pictures and its "
                "settings.\n\nThis cannot be undone.",
                yes="Delete", no="Keep it"):
            self.app.heads.delete(head_name)
            self.refresh()


# ============================================================================
# SCREEN 2 — MODEL: scanner-first cycle, manual+client run, counters, lock
# ============================================================================
class HeadScreen(BaseScreen):
    VIEW_LIVE = "live"
    VIEW_RESULT = "result"
    VIEW_COMPARE = "compare"

    def __init__(self, master, app, head_name):
        super().__init__(master, app)
        self.head = head_name
        self.parent_store = app.heads.get_parent_store(head_name)
        self.busy = False
        self._run_gen = 0            # bumped to throw away a running check
        self._ngr = None             # open NG recovery (NgRecoveryFlow)
        self.view = self.VIEW_LIVE
        self._live_seq = None          # redraw the live picture now
        self.result_views = {}
        self.result_key = "result"
        self._roi_cache = {}
        self._children_cache = {}
        self.comm_cfg = CommConfig(app.heads, head_name)
        self.compare_targets = []
        self.compare_mode = "side"
        locked = not app.setup_open()          # MASTER mode = setup open

        # barcode scanner state (cycle gate — quick-input scan box)
        self.scanner_cfg = app.heads.get_scanner(head_name)
        self.scan_value = None
        self.scan_sent = False
        self.scan_time = ""
        self._scan_open = False
        # A half-built model must not demand scans: the scanner step (and MES
        # with it) only goes live once 'Finish Model' has been pressed, so you
        # can build and test scenes freely while the model is incomplete.
        self.finished = app.heads.is_finished(head_name)
        self.scan_active = bool(self.scanner_cfg.get("enabled")
                                and self.finished)
        # ---- camera QR: the PART is read by the camera instead of the wedge
        # scanner.  (The Operator ID is ALWAYS scanned with the scanner.)
        self.scan_source = self.scanner_cfg.get("source", "scanner")
        self.qr_camera = bool(self.scanner_cfg.get("enabled")
                              and self.scan_source == "camera")
        self.qr_scan_active = bool(self.scan_active and self.qr_camera)
        self.qr_master = (app.heads.get_master_qr(head_name)
                          if self.qr_camera else None)
        # idle | waiting (for the client's trigger) | scanning | retrying
        self.qr_state = "idle"
        self.qr_msg = ""             # last failure text, shown in the panel
        self.qr_attempt = 0          # current attempt of the master read
        self._qr_toast = None
        self._qr_gen = 0             # invalidates stale timers / threads
        self._qr_stop = threading.Event()
        self.scan_btn_qr = None
        self.btn_qr_now = None
        if self.qr_camera:
            app.camera.keep_raw = True   # full-res frames for QR reading
        # ---- MES integration state
        self.mes_cfg = app.heads.get_mes(head_name)
        self.mes_active = bool(self.mes_cfg.get("enabled") and self.finished)
        self.mes = (MesSession(app, head_name, self.mes_cfg)
                    if self.mes_active else None)
        self.mes_prev_state = "idle"   # idle | checking | pass | fail | error
        self.mes_prev_msg = ""
        self.mes_busy = False          # a cycle submission is in flight
        # the part already passed this station: locked until the master
        # password is typed (kept on the app, so rebuilding the screen
        # does not unlock it)
        self._passed_override = None   # passed serial allowed to run again
        self._mes_check_id = 0         # newest previous-station question
        # VALIDATION part: serial typed/scanned via the password-protected
        # button; run normally but NEVER sent to MES (no check, no report)
        self.validation_mode = False
        self._popups = {}              # key -> open ResultPopup
        self.cycle_images = []         # [(label, ndarray)] collected per cycle
        # MES gets ONLY the current unit: runs are kept per scope and a
        # re-run replaces the older run (see _mes_collect); a new serial
        # clears everything
        self.cycle_runs = []
        self.cycle_camera = None       # full camera view of the latest run
        self.cycle_report_lines = []   # detection lines for this cycle
        self.cycle_defects = []
        self.mes_status_lbl = None
        # operator session lives on the app: it survives the HeadScreen being
        # rebuilt (scene creation, comm config, lock/unlock, scanner config…)
        # and only ends when you go back to the model list.
        self.operator_id = app.get_operator(head_name)

        # prompt for Operator ID scan ONLY when there is no live session
        # MES in use: the MES login (User ID) is the first step of the model
        if (((self.scan_active and self.scanner_cfg.get("require_operator"))
             or self.mes_active)
                and not self.operator_id):
            dlg = OperatorScanDialog(self, app, head_name,
                                     mes=self.mes_active)
            if dlg.exec() == QDialog.DialogCode.Accepted and dlg.operator_id:
                self.operator_id = dlg.operator_id
                app.set_operator(head_name, self.operator_id)
                app.comm_log.add("EVT", f"Operator '{self.operator_id}' logged in for model '{head_name}'")
            else:
                QTimer.singleShot(0, self.app.show_home)
                return
        # the scanned Operator ID is what MES gets, not the fixed one in
        # mes.yaml
        if self.mes and self.operator_id:
            self.mes.set_operator(self.operator_id)

        self._mes_online = None        # None = not checked yet
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(10)
        # the screen itself holds keyboard focus so a scan that arrives while
        # the scan box is shut lands here (see keyPressEvent) instead of
        # leaking into whatever widget happened to be focused
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.n_scenes = len(app.heads.list_parents(head_name))
        # cycle tracking: a cycle completes when EVERY scene has been run
        # (in any order — scene1 then scene2, or one RUN MODEL)
        self.cycle_scene_results = {}
        self._cr_clear()  # init: part rules cycle data
        # area-by-area result of the cycle that is running now, and the one
        # that finished last (shown under Details and in the Dashboard)
        self.cycle_areas = {}          # {scene: {area: bool}}
        self.cycle_started = None      # "HH:MM:SS" of the first result
        self.cycle_t0 = None           # time.time() of the first result
        self.cycle_rechecks = [0, 0]   # second checks this part: [saved, still NG]
        self.part_done = False         # final result of the part sent
        self._pending_send = None      # last scene's result, held for MES
        self.prev_cycle = None
        recent = app.heads.get_cycles(head_name)
        if recent:
            self.prev_cycle = recent[-1]
        self._dash = None

        # ============================================================ HEADER
        #  [Back]  MODEL name   OPERATOR id [Change]     o Camera o Network
        #                                                o MES o Machine [Lock]
        hdr, _hl = card(None, "hdr")
        hl = QHBoxLayout()
        _hl.setContentsMargins(10, 8, 10, 8)
        _hl.addLayout(hl)
        hl.setSpacing(14)
        hl.addWidget(styled_btn(self, "Back to Models", self.app.show_home,
                                color="#44444e"))
        tcol = QVBoxLayout()
        tcol.setSpacing(0)
        tcol.addWidget(caption("Model"))
        tcol.addWidget(screen_title(head_name))
        hl.addLayout(tcol)
        if self.operator_id:
            hl.addWidget(vline())
            ocol = QVBoxLayout()
            ocol.setSpacing(0)
            ocol.addWidget(caption("Operator"))
            ol = QLabel(str(self.operator_id))
            ol.setStyleSheet(f"color: {C_TEXT}; font-size: 12pt;"
                             " font-weight: 600;")
            ocol.addWidget(ol)
            hl.addLayout(ocol)
            hl.addWidget(styled_btn(self, "Change", self.switch_operator,
                                    color="#44444e"))
        hl.addStretch()
        self.chips = {}
        for key, name in (("camera", "Camera"), ("network", "Network"),
                          ("mes", "MES"), ("machine", "Machine"),
                          ("plc", "PLC")):
            if key == "mes" and not self.mes_active:
                continue
            self.chips[key] = StatusChip(name)
            hl.addWidget(self.chips[key])
        hl.addSpacing(6)
        hl.addWidget(app.lock_button(self))
        root.addWidget(hdr)

        # =========================================================== TOOLBAR
        # setup only.  A new model shows Add Scene; the rest appears when
        # the step before it is done.
        ctl_open = app.controls_open()      # normal password or MASTER
        if ctl_open:
            tb, _tl = card(None, "tb")
            _tl.setContentsMargins(12, 8, 12, 10)
            tl_host = QWidget()
            tl_host.setStyleSheet("background: transparent;")
            tl = QHBoxLayout(tl_host)
            tl.setContentsMargins(0, 0, 0, 0)
            tl.setSpacing(18)
            tl_scroll = QScrollArea()
            tl_scroll.setWidget(tl_host)
            tl_scroll.setWidgetResizable(True)
            tl_scroll.setFrameShape(QFrame.Shape.NoFrame)
            tl_scroll.setVerticalScrollBarPolicy(
                Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            tl_scroll.setHorizontalScrollBarPolicy(
                Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            tl_scroll.setStyleSheet("QScrollArea { background: transparent; }")
            _tl.addWidget(tl_scroll)
            if not locked:          # MASTER only: scenes + station setup
                mb = [styled_btn(self, "Add Scene", self.add_parent,
                                 color="#2f9e44" if not self.n_scenes
                                 else "#44444e")]
                if self.n_scenes:
                    mb.append(styled_btn(self, "Edit Scene",
                                         self.edit_parent, color="#44444e"))
                if self.n_scenes and not self.finished:
                    mb.append(styled_btn(self, "Finish Model",
                                         self.finish_head, color="#f59f00"))
                if self.n_scenes:
                    mb.append(styled_btn(self, "NG Recovery",
                                         self.open_ng_recovery_cfg,
                                         color="#44444e"))
                tl.addWidget(tool_group("Model", mb))
                if self.finished:
                    tl.addWidget(vline())
                    tl.addWidget(tool_group("Station", [
                        styled_btn(self, "Scanner", self.open_scanner_cfg,
                                   color="#44444e"),
                        styled_btn(self, "MES", self.open_mes_cfg,
                                   color="#44444e"),
                        styled_btn(self, "Machine", self.open_comm,
                                   color="#44444e"),
                        styled_btn(self, "PLC", self.open_plc,
                                   color="#44444e")]))
            tl.addStretch()
            tools = []
            if not locked:
                tools.append(styled_btn(self, "Cameras",
                                        lambda: app.show_cameras(self.head),
                                        color="#44444e"))
                tools.append(styled_btn(self, "Copy Settings",
                                        self.copy_from_model,
                                        color="#44444e"))
                if self.n_scenes:
                    tools.append(styled_btn(self, "Reset Camera",
                                            self.reset_camera,
                                            color="#44444e"))
            tools.append(styled_btn(self, "Detection Logs",
                                    self.open_log_dialog, color="#44444e"))
            tools.append(styled_btn(self, "Monitor",
                                    lambda: CommMonitor(self, app).show(),
                                    color="#44444e"))
            tl.addWidget(tool_group("Tools", tools))
            tl.addWidget(vline())
            tl.addWidget(simulate_group(app, self))
            root.addWidget(tb)

        body = QHBoxLayout()
        body.setSpacing(10)
        root.addLayout(body, stretch=1)

        # ====================================================== CAMERA (left)
        leftcol = QVBoxLayout()
        leftcol.setSpacing(10)
        cam, clay = card(None, "cam")
        clay.setContentsMargins(10, 8, 10, 10)
        vrow = QHBoxLayout()
        vrow.setSpacing(8)
        vrow.addWidget(caption("Camera"))
        vrow.addStretch()
        vbtns = [styled_btn(cam, "Live", self.back_to_live, color="#44444e")]
        if self.n_scenes:
            vbtns.append(styled_btn(cam, "Last Result",
                                    self.show_last_result, color="#44444e"))
            vbtns.append(styled_btn(cam, "Compare with Master",
                                    self.enter_compare, color="#44444e"))
        vrow.addWidget(btn_group(vbtns, spacing=4, pad=(4, 4, 4, 4)))
        clay.addLayout(vrow)
        self.canvas = VideoCanvas(cam)
        self.canvas.setMinimumSize(420, 260)
        clay.addWidget(self.canvas, stretch=1)
        self.zoom_bar = zoom_controls(cam, self.canvas)
        clay.addWidget(self.zoom_bar)
        self.compare_view = station_extras_ui.make_compare_view(
            sys.modules[__name__])
        self.compare_view.setVisible(False)
        self._compare_on, self._compare_cam = False, None
        clay.addWidget(self.compare_view, stretch=1)

        self.result_ctl = QWidget()
        rc = QHBoxLayout(self.result_ctl)
        rc.setContentsMargins(0, 2, 0, 0)
        rc.addStretch()
        self.btn_pinmap = styled_btn(self.result_ctl, "Pin Map",
                                     self.toggle_pinmap, color="#44444e")
        rc.addWidget(btn_group([
            self.btn_pinmap,
            styled_btn(self.result_ctl, "Compare with Master",
                       self.enter_compare, color="#44444e"),
            styled_btn(self.result_ctl, "Back to Live",
                       self.back_to_live, color="#44444e")]))
        rc.addStretch()
        self.result_ctl.setVisible(False)
        clay.addWidget(self.result_ctl)

        self.compare_ctl = QWidget()
        cc = QHBoxLayout(self.compare_ctl)
        cc.setContentsMargins(0, 2, 0, 0)
        cc.addStretch()
        cl = QLabel("Compare:")
        cl.setStyleSheet(f"color: {C_MUTED}; font-size: 9pt;")
        cc.addWidget(cl)
        self.compare_sel = QComboBox()
        self.compare_sel.setMinimumWidth(220)
        cc.addWidget(self.compare_sel)
        self.btn_side = styled_btn(self.compare_ctl, "Side-by-Side",
                                   lambda: self.set_compare_mode("side"),
                                   color="#3b6ef5")
        self.btn_overlay = styled_btn(self.compare_ctl, "Overlay",
                                      lambda: self.set_compare_mode("overlay"),
                                      color="#44444e")
        cc.addWidget(btn_group([
            self.btn_side, self.btn_overlay,
            styled_btn(self.compare_ctl, "Back to Live",
                       self.back_to_live, color="#44444e")]))
        cc.addStretch()
        self.compare_ctl.setVisible(False)
        clay.addWidget(self.compare_ctl)
        leftcol.addWidget(cam, stretch=1)

        # ---- run bar under the camera (setup only)
        self.parent_btn_frame = None
        self.parent_btn_lay = None
        _thr_edit = QLineEdit(str(self.app.heads.get_settings(head_name)
                                  .get("distance_threshold", 20)))
        self.var_dist_thr = SVar(_thr_edit)
        if ctl_open:
            runbar, _rl = card(None, "run")
            _rl.setContentsMargins(12, 8, 12, 8)
            rl_host = QWidget()
            rl_host.setStyleSheet("background: transparent;")
            rl = QHBoxLayout(rl_host)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(12)
            rl_scroll = QScrollArea()
            rl_scroll.setWidget(rl_host)
            rl_scroll.setWidgetResizable(True)
            rl_scroll.setFrameShape(QFrame.Shape.NoFrame)
            rl_scroll.setVerticalScrollBarPolicy(
                Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            rl_scroll.setHorizontalScrollBarPolicy(
                Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            rl_scroll.setStyleSheet("QScrollArea { background: transparent; }")
            _rl.addWidget(rl_scroll)
            if self.n_scenes:
                rl.addWidget(styled_btn(
                    runbar, "Run All Scenes",
                    lambda: self.execute(("head",), "MANUAL"),
                    color="#e8590c"))
                rl.addWidget(vline())
                rl.addWidget(caption("One scene"))
                self.parent_btn_frame = QWidget()
                self.parent_btn_frame.setStyleSheet("background: transparent;")
                self.parent_btn_lay = QHBoxLayout(self.parent_btn_frame)
                self.parent_btn_lay.setContentsMargins(0, 0, 0, 0)
                self.parent_btn_lay.setSpacing(6)
                self.parent_btn_lay.setAlignment(Qt.AlignmentFlag.AlignLeft)
                sc = QScrollArea()
                sc.setWidget(self.parent_btn_frame)
                sc.setWidgetResizable(True)
                sc.setFrameShape(QFrame.Shape.NoFrame)
                sc.setVerticalScrollBarPolicy(
                    Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
                sc.setHorizontalScrollBarPolicy(
                    Qt.ScrollBarPolicy.ScrollBarAsNeeded)
                sc.setFixedHeight(54)
                sc.setStyleSheet("QScrollArea { background: transparent; }")
                rl.addWidget(sc, stretch=1)
                rl.addWidget(vline())
                tcap = QVBoxLayout()
                tcap.setSpacing(2)
                tcap.addWidget(caption("Default pin limit (px)"))
                _thr_edit.setFixedWidth(80)
                _thr_edit.setToolTip("A pin shifted more than this from the "
                                     "master (or missing) = NG.  Used by "
                                     "areas that have no pin limit of "
                                     "their own (set it per area with Edit "
                                     "Scene).")
                _thr_edit.returnPressed.connect(self._save_dist_thr)
                _thr_edit.editingFinished.connect(self._save_dist_thr)
                tcap.addWidget(_thr_edit)
                rl.addLayout(tcap)
            else:
                nl = QLabel("No scene yet.  Press  Add Scene  to start."
                            if not locked else
                            "No scene yet.  Ask the supervisor to set up "
                            "this model.")
                nl.setStyleSheet(f"color: {C_MUTED}; font-size: 10pt;")
                rl.addWidget(nl)
                rl.addStretch()
            leftcol.addWidget(runbar)
        body.addLayout(leftcol, stretch=1)

        # ===================================================== SIDEBAR (right)
        side = QWidget()
        side.setObjectName("side")
        side.setStyleSheet("QWidget#side { background: transparent; }")
        rlay = QVBoxLayout(side)
        rlay.setContentsMargins(0, 0, 2, 0)
        rlay.setSpacing(10)

        # -- RESULT
        rcard, rcl = card("Result", "res")
        self.status_big = QLabel("——")
        self.status_big.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_big.setWordWrap(True)
        self.status_big.setMinimumHeight(100)
        rcl.addWidget(self.status_big)
        self.status_sub = QLabel("Nothing tested yet")
        self.status_sub.setWordWrap(True)
        self.status_sub.setStyleSheet(f"color: {C_MUTED}; font-size: 9pt;")
        self.status_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        rcl.addWidget(self.status_sub)
        self.set_big_status(None)
        # overall CYCLE result (all scenes of the unit) - separate from the
        # big status above, which shows the LAST RUN only
        self.cycle_result_lbl = QLabel("WHOLE PART:  -")
        self.cycle_result_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cycle_result_lbl.setWordWrap(True)
        rcl.addWidget(self.cycle_result_lbl)
        self._set_cycle_result(None)
        self.val_banner = QLabel("VALIDATION PART\nnot sent to MES")
        self.val_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.val_banner.setStyleSheet(
            f"background: {C_ACCENT}; color: white; font-weight: bold;"
            " font-size: 12pt; padding: 6px; border-radius: 6px;")
        self.val_banner.setVisible(False)
        rcl.addWidget(self.val_banner)
        rlay.addWidget(rcard)

        # -- PART (barcode / QR) — only once the model is finished
        if self.scan_active:
            pcard, pcl = card("Part QR code" if self.qr_scan_active
                              else "Part barcode", "part")
            self.scan_value_lbl = QLabel("—")
            self.scan_value_lbl.setWordWrap(True)
            self.scan_value_lbl.setSizePolicy(QSizePolicy.Policy.Ignored,
                                              QSizePolicy.Policy.Preferred)
            self.scan_value_lbl.setStyleSheet(
                f"background: {C_FIELD}; color: {C_TEXT}; padding: 6px 10px;"
                " border-radius: 6px; font-family: Consolas, monospace;"
                " font-weight: bold; font-size: 13pt;")
            pcl.addWidget(self.scan_value_lbl)
            self.scan_status_lbl = QLabel("Waiting for the barcode")
            self.scan_status_lbl.setWordWrap(True)
            self.scan_status_lbl.setStyleSheet(f"color: {C_WARN};"
                                               " font-weight: bold;")
            pcl.addWidget(self.scan_status_lbl)
            if self.qr_scan_active:
                if not self.qr_master and not locked:
                    pcl.addWidget(hint_label(
                        "No main QR code yet. Add one while building a "
                        "scene.", C_FAINT))
                self.scan_btn_qr = styled_btn(pcard, "Scan QR Code  (F2)",
                                              self.qr_button_pressed,
                                              color="#2f9e44")
                if self._qr_sig("TRIGGER") and not locked:
                    self.btn_qr_now = styled_btn(pcard, "Scan Now",
                                                 self.qr_scan_now,
                                                 color="#44444e")
                    self.btn_qr_now.setToolTip("Read the QR now, without "
                                               "waiting for the machine")
                    pcl.addWidget(self.btn_qr_now)
                    self.btn_qr_now.setVisible(False)
                scan_b = self.scan_btn_qr
            else:
                scan_b = styled_btn(pcard, "Scan Barcode  (F2)",
                                    self.open_quick_scan, color="#2f9e44")
            # one compact row: the scan button is the wide one
            rowb = btn_row([scan_b,
                            styled_btn(pcard, "Clear", self.clear_barcode,
                                       color="#44444e"),
                            styled_btn(pcard, "Resend", self.resend_barcode,
                                       color="#44444e")])
            rowb.layout().setStretch(0, 3)
            rowb.layout().setStretch(1, 2)
            rowb.layout().setStretch(2, 2)
            pcl.addWidget(rowb)
            rlay.addWidget(pcard)
            QShortcut(QKeySequence("F2"), self,
                      activated=(self.qr_button_pressed
                                 if self.qr_scan_active
                                 else self.open_quick_scan))
        else:
            self.scan_status_lbl = None

        # -- MES part check
        if self.mes_active:
            mcard, mcl = card("MES part check", "mes")
            self.mes_status_lbl = QLabel("Waiting for the barcode")
            self.mes_status_lbl.setWordWrap(True)
            mcl.addWidget(self.mes_status_lbl)
            self.mes_msg_lbl = QLabel("—")
            self.mes_msg_lbl.setWordWrap(True)
            self.mes_msg_lbl.setStyleSheet(
                f"background: {C_FIELD}; color: {C_MUTED}; padding: 4px 8px;"
                " border-radius: 5px; font-size: 9pt;")
            self.mes_msg_lbl.setVisible(not locked)
            mcl.addWidget(self.mes_msg_lbl)
            if self.mes_cfg.get("check_previous", True):
                mcl.addWidget(styled_btn(mcard, "Check Again",
                                         self.mes_recheck,
                                         color="#44444e"))
            nv = len(self.mes_cfg.get("validation_serials") or [])
            if nv and not locked:
                mcl.addWidget(hint_label(
                    f"{nv} validation serial(s) - never sent to MES.",
                    C_FAINT))
            rlay.addWidget(mcard)
        else:
            self.mes_status_lbl = None
            self.mes_msg_lbl = None

        # -- COUNTER
        ccard, ccl = card("Counter", "cnt")
        crow = QHBoxLayout()
        crow.setSpacing(8)
        self.cnt_ok_lbl = QLabel("OK  0")
        self.cnt_ok_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cnt_ok_lbl.setStyleSheet(
            f"background: {C_OK}; color: white; font-weight: bold;"
            " font-size: 14pt; padding: 8px 10px; border-radius: 6px;")
        self.cnt_ng_lbl = QLabel("NG  0")
        self.cnt_ng_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cnt_ng_lbl.setStyleSheet(
            f"background: {C_NG}; color: white; font-weight: bold;"
            " font-size: 14pt; padding: 8px 10px; border-radius: 6px;")
        crow.addWidget(self.cnt_ok_lbl, stretch=1)
        crow.addWidget(self.cnt_ng_lbl, stretch=1)
        ccl.addLayout(crow)
        self.btn_expand = styled_btn(ccard, "Show Details",
                                     self.toggle_counters, color="#44444e")
        self.btn_dash = styled_btn(ccard, "Dashboard", self.open_dashboard,
                                   color="#3b6ef5")
        if not ctl_open:
            ccl.addWidget(btn_row([self.btn_expand, self.btn_dash]))
        else:
            ccl.addWidget(btn_row([self.btn_expand, self.btn_dash]))
            ccl.addWidget(styled_btn(ccard, "Reset", self.reset_counters,
                                     color="#e03131"))
        self.counter_detail = QWidget()
        self.counter_detail.setObjectName("cdet")
        self.counter_detail.setStyleSheet(
            "QWidget#cdet { background: transparent; }"
            " QLabel { background: transparent; }")
        self.counter_detail_lay = QVBoxLayout(self.counter_detail)
        self.counter_detail_lay.setContentsMargins(0, 4, 0, 0)
        self.counter_detail_lay.setSpacing(8)
        self.counter_detail.setVisible(False)
        ccl.addWidget(self.counter_detail)
        self.counters_expanded = False
        rlay.addWidget(ccard)
        rlay.addStretch()

        self._log_lines = deque(maxlen=400)
        self._log_dialog = None

        sscroll = QScrollArea()
        sscroll.setWidget(side)
        sscroll.setWidgetResizable(True)
        sscroll.setFrameShape(QFrame.Shape.NoFrame)
        sscroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sscroll.setStyleSheet("QScrollArea { background: transparent;"
                              " border: none; }")
        # sidebar width follows the screen, but never narrower than its
        # widest button / label needs
        sscroll.setFixedWidth(max(self._side_width(),
                                  side.minimumSizeHint().width() + 12))
        body.addWidget(sscroll)

        self.reload_models()
        self.refresh_counters()
        self._update_scan_panel()
        self.app.camera.start()
        # (no automatic white balance here: it changed the camera every time
        #  the screen was rebuilt, e.g. when locking.  Use the Auto White
        #  Balance button or Camera Setup.)
        if not locked:
            done, total, _ = self.comm_cfg.progress()
            self.log(f"Comm config: {done}/{total} "
                     f"({'complete OK' if done == total else 'incomplete'})")
        if self.qr_scan_active:
            self.log("Camera QR cycle: press SCAN QR CODE (F2) at the start of "
                     "every cycle (QR readers: "
                     + ", ".join(available_backends()) + ")")
            if not self.qr_master:
                self.log("Warning: camera QR is selected but the model has NO master "
                         "QR — build a scene and add one (5. QR Scanner)")
            elif self.comm_cfg.qr_required():
                _miss = [f for f in CommConfig.QR_FIELDS
                         if not self._qr_sig(f)]
                if _miss:
                    self.log("[QR] Comm Config -> CAMERA QR still empty: "
                             + ", ".join(_miss))
        elif self.scan_active:
            self.log("Scanner cycle: press SCAN (F2) and scan a barcode "
                     "to start")
            if self.scanner_cfg.get("auto_popup", True):
                QTimer.singleShot(500, self.open_quick_scan)
        elif self.scanner_cfg.get("enabled") and not self.finished:
            self.log("Scanner is configured but the model is not finished — "
                     "no scan is required yet. Press 'Finish Model' to "
                     "start the scan-first cycle.")
        if self.mes_active:
            if not MES_AVAILABLE:
                self.log(f"[MES] enabled but mes_client is unavailable "
                         f"({MES_IMPORT_ERR}) — no MES calls will be made")
            else:
                self.log(f"[MES] enabled — stage "
                         f"{self.mes_cfg.get('stage_id', '?')} "
                         f"'{self.mes_cfg.get('stage_name', '')}' @ "
                         f"{self.mes_cfg.get('mes_ip', '?')}")
                if not self.mes_cfg.get("check_previous", True):
                    self.log("[MES] previous station check is OFF")
            self._set_mes_status("idle", "")
        elif self.mes_cfg.get("enabled") and not self.finished:
            self.log("MES is enabled but the model is not finished — no MES "
                     "calls will be made until you press 'Finish Model'.")
        QTimer.singleShot(0, lambda: self.setFocus(
            Qt.FocusReason.OtherFocusReason))
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(30)
        # header lamps + MES reachability
        self._chip_timer = QTimer(self)
        self._chip_timer.timeout.connect(self._refresh_chips)
        self._chip_timer.timeout.connect(self._refresh_ready)
        self._chip_timer.start(1000)
        QTimer.singleShot(50, self._refresh_chips)
        if self.mes_active:
            self._mes_timer = QTimer(self)
            self._mes_timer.timeout.connect(self._mes_probe)
            self._mes_timer.start(10000)
            QTimer.singleShot(700, self._mes_probe)

    # ------------------------------------------------------------------
    # header lamps / MES reachability
    # ------------------------------------------------------------------
    @staticmethod
    def _side_width():
        scr = QApplication.primaryScreen()
        w = scr.availableGeometry().width() if scr else 1400
        return max(330, min(420, int(w * 0.24)))

    def _refresh_chips(self):
        if not self._alive:
            return
        h = self.app._health
        c = self.chips
        c["camera"].set(not getattr(self.app.camera, "error", None))
        c["network"].set(bool(h.get("ethernet", True)))
        eng = self.app.engine
        c["machine"].set(None if not eng.enabled
                         else eng.client_count() > 0, eng.status_text())
        plc = self.app.plc
        c["plc"].setVisible(bool(plc.enabled))   # only when it is used
        c["plc"].set(plc.online() if plc.enabled else None,
                     plc.status_text())
        if "mes" in c:
            c["mes"].set(self._mes_online)

    def _mes_hostport(self):
        txt = str(self.mes_cfg.get("mes_ip", "") or "").strip()
        txt = re.sub(r"^\w+://", "", txt).split("/", 1)[0]
        if not txt:
            return None
        host, port = txt, 80
        if ":" in txt:
            host, p = txt.rsplit(":", 1)
            try:
                port = int(p)
            except ValueError:
                port = 80
        return host, port

    def _mes_probe(self):
        """Can the MES server be reached?  (TCP connect, off the UI thread)"""
        if not self._alive or not self.mes_active:
            return
        hp = self._mes_hostport()

        def run():
            ok = False
            if hp:
                try:
                    with socket.create_connection(hp, timeout=2.5):
                        ok = True
                except OSError:
                    ok = False
            self.after(0, lambda: self._set_mes_link(ok))
        threading.Thread(target=run, daemon=True).start()

    def _set_mes_link(self, ok, announce=True):
        if not self._alive:
            return
        prev = self._mes_online
        self._mes_online = ok
        if "mes" in self.chips:
            self.chips["mes"].set(ok)
        if prev is ok:
            return
        if not ok:
            self.log("[MES] NOT connected")
            self.app.comm_log.add("ERR", "MES server not reachable")
            if announce:
                Message.error(self, "MES NOT CONNECTED",
                              "Reason: network cable is out or the MES "
                              "server is off." if self._mes_hostport() else
                              "Reason: MES address is empty.")
        elif prev is False:
            self.log("[MES] connected again")
            self.app.comm_log.add("EVT", "MES server reachable again")
            if announce:
                Message.ok(self, "MES CONNECTED")
            # the old login is no longer valid after a break: log in again,
            # and ask again about the part that is waiting
            if self.mes:
                self.mes.logged_in = False
            if self.scan_value and not self.validation_mode and \
                    self.mes_prev_state in ("error", "checking"):
                self.log("[MES] checking the waiting part again")
                self.mes_check_previous(self.scan_value)

    # ------------------------------------------------------------------
    def destroy_screen(self):
        if self._ngr is not None:          # leaving: the part is not reported
            self._ngr.abort("the model screen was closed")
        self._qr_stop.set()
        self._run_gen += 1                 # a running check is thrown away
        for pp in list(getattr(self, "_popups", {}).values()):
            try:
                pp.close()
            except Exception:
                pass
        if self.mes:
            m, self.mes = self.mes, None
            threading.Thread(target=m.logout, daemon=True).start()
        super().destroy_screen()

    def log(self, msg):
        if not self._alive:
            return
        self._log_lines.append(msg)
        if self._log_dialog is not None:
            self._log_dialog.append_line(msg)

    def open_log_dialog(self):
        if self._log_dialog is not None:
            self._log_dialog.raise_()
            self._log_dialog.activateWindow()
            return
        dlg = DetectionLogDialog(self, list(self._log_lines))
        self._log_dialog = dlg
        dlg.destroyed.connect(lambda *_: setattr(self, "_log_dialog", None))
        dlg.show()

    # ------------------------------------------------------------------
    # CYCLE RESULT (overall OK/NG of every scene) + popups
    # ------------------------------------------------------------------
    def _set_cycle_result(self, ok, sub=""):
        base = ("font-size: 16pt; font-weight: 700; border-radius: 8px;"
                " padding: 8px;")
        if ok is None:
            self.cycle_result_lbl.setText("WHOLE PART:  " + (sub or "-"))
            self.cycle_result_lbl.setStyleSheet(
                f"background: {C_ELEV}; color: {C_FAINT}; {base}")
        else:
            self.cycle_result_lbl.setText(
                f"WHOLE PART:  {'OK' if ok else 'NG'}"
                + (f"\n{sub}" if sub else ""))
            self.cycle_result_lbl.setStyleSheet(
                f"background: {C_OK if ok else C_NG};"
                f" color: white; {base}")

    def _show_popup(self, key, title, headline, lines, color, auto_ms=0):
        old = self._popups.pop(key, None)
        if old is not None:
            old.close()
        pp = ResultPopup(self, title, headline, lines, color, auto_ms)
        pp.show()
        pp.raise_()
        self._popups[key] = pp

    def _popup_cycle_result(self, cycle_ok, scene_results, serial,
                            validation):
        cp = self.app.app_config.data.get("cycle_popup", {})
        if not cp.get("enabled", True):
            return
        lines = [f"Serial: {serial}" if serial else "",
                 "Validation part - not sent to MES" if validation
                 else ("" if cycle_ok else "Put it in the reject bin.")]
        lines = [x for x in lines if x]
        auto = int(float(cp.get("auto_close_s", 5)) * 1000)
        self._show_popup("cycle", "Part finished",
                         f"PART {'OK' if cycle_ok else 'NG'}", lines,
                         C_OK if cycle_ok else C_NG, auto)

    # ------------------------------------------------------------------
    # VALIDATION PART  (MES disabled for this unit)
    # ------------------------------------------------------------------
    def _is_validation_serial(self, code):
        """MES in use and this serial is in the model's validation list."""
        if not self.mes_active:
            return False
        lst = [str(x).strip() for x in
               (self.mes_cfg.get("validation_serials") or [])]
        return str(code).strip() in lst

    def _validation_notice(self, why):
        self._show_popup(
            "validation", "Validation part",
            "VALIDATION PART",
            [f"Serial: {self.scan_value}", "Not sent to MES."],
            "#2563c9", 4500)

    def _not_ready_reason(self):
        """What is stopping the station being READY, or None.  READY only
        shows once camera, MES (when used) and the machine are all
        connected — otherwise this says which one is not."""
        if getattr(self.app.camera, "error", None):
            return "CAMERA NOT CONNECTED", "Check the camera cable"
        if not self.app._health.get("ethernet", True):
            return "NETWORK NOT CONNECTED", "Check the network cable"
        if self.mes_active and self._mes_online is not True:
            return "MES NOT CONNECTED", "Check the MES server"
        if self.app.engine.enabled and self.app.engine.client_count() == 0:
            return "MACHINE NOT CONNECTED", "Waiting for the machine"
        return None

    def set_big_status(self, ok=None, sub=""):
        short_base = ("font-size: 40pt; font-weight: 800;"
                      " border-radius: 10px; padding: 4px;"
                      " letter-spacing: 2px;")
        long_base = ("font-size: 17pt; font-weight: 800;"
                     " border-radius: 10px; padding: 10px 8px;"
                     " letter-spacing: 0.5px;")
        base = short_base
        self._last_ok = ok
        if ok is None:
            reason = self._not_ready_reason()
            if reason:
                base = long_base
                self.status_big.setText(reason[0])
                self.status_big.setStyleSheet(
                    f"background: {C_WARN}; color: white; {base}")
                sub = sub or reason[1]
            else:
                self.status_big.setText("READY")
                self.status_big.setStyleSheet(
                    f"background: {C_ELEV}; color: {C_FAINT}; {base}")
        elif ok:
            self.status_big.setText("OK")
            self.status_big.setStyleSheet(
                f"background: {C_OK}; color: white; {base}")
        else:
            self.status_big.setText("NG")
            self.status_big.setStyleSheet(
                f"background: {C_NG}; color: white; {base}")
        self.status_sub.setText(
            sub or ("Nothing tested yet" if ok is None else ""))

    def _refresh_ready(self):
        """Keep the idle READY / NOT-CONNECTED text live while nothing has
        been tested yet.  Never touches a real OK/NG result on screen."""
        if getattr(self, "_last_ok", None) is None and self._alive:
            self.set_big_status(None)

    def get_dist_thr(self):
        try:
            v = float(self.var_dist_thr.get())
            return v if v > 0 else 20.0
        except ValueError:
            return 20.0

    def _save_dist_thr(self):
        thr = self.get_dist_thr()
        self.var_dist_thr.set(f"{thr:g}")
        self.app.heads.set_settings(self.head, distance_threshold=thr)
        self.log(f"Pin distance threshold set to {thr:g} px (saved)")

    # ------------------------------------------------------------------
    # OK/NG COUNTERS
    # ------------------------------------------------------------------
    def _counter_row(self, lay, name, ok, ng, indent=0, bold=False):
        """name  [yield bar]  OK n  NG n  pct"""
        n = ok + ng
        pct = 100.0 * ok / n if n else 0.0
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(indent, 2, 0, 2)
        v.setSpacing(3)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        nm = QLabel(name)
        nm.setStyleSheet(f"color: {C_TEXT if bold else C_MUTED};"
                         f" font-size: {10 if bold else 9}pt;"
                         + (" font-weight: 700;" if bold else ""))
        top.addWidget(nm, stretch=1)
        top.addWidget(self._chip(f"OK {ok}", True if ok else None))
        top.addWidget(self._chip(f"NG {ng}", False if ng else None))
        pl = QLabel(f"{pct:.0f}%" if n else "-")
        pl.setMinimumWidth(34)
        pl.setAlignment(Qt.AlignmentFlag.AlignRight)
        pl.setStyleSheet(f"color: {C_MUTED}; font-size: 9pt;")
        top.addWidget(pl)
        v.addLayout(top)
        bar = QFrame()
        bar.setFixedHeight(6)
        stop = pct / 100
        bar.setStyleSheet(
            "QFrame { border: none; border-radius: 3px; background:"
            " qlineargradient(x1:0,y1:0,x2:1,y2:0,"
            f" stop:0 {C_ACCENT}, stop:{max(0.0, stop - 0.001):.3f} "
            f"{C_ACCENT2}, stop:{stop:.3f} #20254f, stop:1 #20254f); }}")
        v.addWidget(bar)
        lay.addWidget(box)

    def _counter_section(self, lay, title):
        s = QLabel(title)
        s.setStyleSheet(f"color: {C_FAINT}; font-size: 8pt;"
                        " font-weight: 700; letter-spacing: 1px;")
        lay.addWidget(s)

    def _dcard(self, title):
        f = QFrame()
        f.setObjectName("dsub")
        f.setStyleSheet(f"QFrame#dsub {{ background: {C_ELEV};"
                        f" border: 1px solid {C_LINE}; border-radius: 12px; }}"
                        " QLabel { background: transparent; border: none; }")
        l = QVBoxLayout(f)
        l.setContentsMargins(10, 8, 10, 10)
        l.setSpacing(4)
        self._counter_section(l, title)
        self.counter_detail_lay.addWidget(f)
        return l

    def refresh_counters(self):
        c = self.app.heads.get_counters(self.head)
        self.cnt_ok_lbl.setText(f"OK  {c['cycle']['ok']}")
        self.cnt_ng_lbl.setText(f"NG  {c['cycle']['ng']}")
        if not self.counters_expanded:
            return
        clear_layout(self.counter_detail_lay)
        tot = c["cycle"]["ok"] + c["cycle"]["ng"]
        yld = (f"{100.0 * c['cycle']['ok'] / tot:.1f}%" if tot else "-")
        lay = self._dcard("OVERALL")
        row = QHBoxLayout()
        for big, small in ((str(tot), "cycles"), (yld, "yield")):
            col = QVBoxLayout()
            col.setSpacing(0)
            b1 = QLabel(big)
            b1.setStyleSheet(f"color: {C_TEXT}; font-size: 18pt;"
                             " font-weight: 800;")
            b2 = QLabel(small)
            b2.setStyleSheet(f"color: {C_MUTED}; font-size: 8pt;")
            col.addWidget(b1)
            col.addWidget(b2)
            row.addLayout(col, stretch=1)
        lay.addLayout(row)
        lay = self._dcard("THIS CYCLE")
        self._cycle_block(lay, "", self._current_cycle_view())
        if self.prev_cycle:
            lay = self._dcard("PREVIOUS CYCLE")
            self._cycle_block(lay, "", self.prev_cycle)
        self._validation_card()
        lay = self._dcard("SCENES AND AREAS  (every run)")
        if not c["scenes"]:
            e = QLabel("no runs yet")
            e.setStyleSheet(f"color: {C_FAINT}; font-size: 9pt;")
            lay.addWidget(e)
        for sc, v in sorted(c["scenes"].items()):
            self._counter_row(lay, sc, v["ok"], v["ng"], bold=True)
            for a, av in sorted(c["areas"].items()):
                if a.startswith(sc + "/"):
                    self._counter_row(lay, a.split("/", 1)[1],
                                      av["ok"], av["ng"], indent=14)
        orphans = [(a, v) for a, v in sorted(c["areas"].items())
                   if a.split("/", 1)[0] not in c["scenes"]]
        if orphans:
            lay = self._dcard("OTHER AREAS")
            for a, v in orphans:
                self._counter_row(lay, a, v["ok"], v["ng"], indent=14)
        self.counter_detail_lay.addWidget(
            styled_btn(self.counter_detail, "Open full dashboard",
                       self.open_dashboard, color="#2f9e44"))

    # -- validation parts (own results, not in the counters) -----------------
    def copy_from_model(self):
        if copy_settings(self, self.app, self.head,
                         ("cameras", "mes", "comm")):
            self.app.after(0, lambda: self.app.show_head(
                self.head, announce=False))

    def keep_days(self):
        return self.app.app_config.data.get("retention", {}).get("days", 2)

    def _validation_card(self):
        """Show Details: OK / NG of every validation part."""
        rows = station_extras.val_summary(
            station_extras.val_records(
                self.app.heads._head_dir(self.head), self.keep_days()),
            self.mes_cfg.get("validation_serials") or [])
        if not rows:
            return
        lay = self._dcard("VALIDATION PARTS  (not in the counter)")
        for serial, ok, ng in rows:
            self._counter_row(lay, serial, ok, ng)
        lay.addWidget(styled_btn(self.counter_detail, "All test results",
                                 self.open_validation, color="#2563c9"))

    def open_validation(self):
        station_extras_ui.ValidationDialog(
            self, sys.modules[__name__]).exec()

    def _validation_store(self):
        """The finished test of a validation part: result, report and
        pictures on this PC (deleted with the other run data)."""
        rec = dict(self.prev_cycle or {})
        serial = rec.get("serial") or "no serial"
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        self._mes_flatten()
        images = [((label, f"{stamp}_{i:02d}_"
                    f"{station_extras.safe_name(label)}.jpg"), img)
                  for i, (label, img) in enumerate(self.cycle_images)]
        rec.update(serial=serial, ts=time.time(),
                   pictures=[list(k) for k, _ in images])
        head_dir = self.app.heads._head_dir(self.head)
        lines = ["VALIDATION PART (not sent to MES)",
                 f"model  : {self.head}", f"serial : {serial}",
                 f"time   : {rec.get('date')} {rec.get('end')}",
                 f"result : {'OK' if rec.get('ok') else 'NG'}"
                 ] + list(self.cycle_report_lines)
        up = self.app.app_config.data.get("mes_upload", {})
        try:
            station_extras.val_add(head_dir, rec, self.keep_days())
        except OSError as e:
            self.log(f"[validation] result NOT stored: {e}")
            return

        def work():
            try:
                station_extras.val_save_files(
                    head_dir, serial, stamp, images, lines,
                    int(up.get("max_width", 1024)),
                    int(up.get("jpeg_quality", 75)))
            except Exception as e:                   # noqa: BLE001
                self.after(0, lambda e=e: self.log(
                    f"[validation] pictures NOT stored: {e}"))
        threading.Thread(target=work, daemon=True).start()

    # -- cycle status (this / previous) --------------------------------------
    def _current_cycle_view(self):
        """The running cycle as a record; pending areas are None."""
        scenes = {}
        for sc in sorted(set(self.app.heads.list_parents(self.head))
                         | set(self.cycle_areas)):
            done = self.cycle_areas.get(sc, {})
            names = list(self.parent_store.list_children(sc)) \
                if hasattr(self, "parent_store") else []
            scenes[sc] = {a: done.get(a) for a in (names or done)}
            for a, v in done.items():
                scenes[sc][a] = v
        vals = [v for ar in scenes.values() for v in ar.values()]
        if not vals or all(v is None for v in vals):
            state = None
        elif any(v is False for v in vals):
            state = False
        else:
            state = True if all(v is True for v in vals) else None
        return {"serial": self.scan_value or "", "operator": self.operator_id
                or "", "time": self.cycle_started or "", "ok": state,
                "scenes": scenes, "running": True}

    def _chip(self, text, ok):
        l = QLabel(text)
        col = {True: C_OK, False: C_NG, None: "#2a3070"}[ok]
        l.setStyleSheet(f"background: {col}; color: white; font-size: 8pt;"
                        " font-weight: 700; padding: 2px 8px;"
                        " border-radius: 8px;")
        return l

    def _cycle_block(self, lay, title, rec):
        if title:
            self._counter_section(lay, title)
        ok = rec.get("ok")
        word = ("running..." if rec.get("running") and ok is None
                else "OK" if ok else "NG" if ok is False else "waiting")
        head = QWidget()
        hl = QHBoxLayout(head)
        hl.setContentsMargins(0, 0, 0, 0)
        who = (rec.get("serial") or "no serial")
        if rec.get("operator"):
            who += f"  ·  {rec['operator']}"
        if rec.get("time"):
            who += f"  ·  {rec['time']}"
        t = QLabel(who)
        t.setWordWrap(True)
        t.setStyleSheet(f"color: {C_TEXT}; font-size: 9pt;")
        t.setSizePolicy(QSizePolicy.Policy.Ignored,
                        QSizePolicy.Policy.Preferred)
        hl.addWidget(t, stretch=1)
        hl.addWidget(self._chip(word, ok))
        lay.addWidget(head)
        for sc, areas in sorted((rec.get("scenes") or {}).items()):
            vals = list(areas.values())
            sok = (None if not vals or any(v is None for v in vals)
                   and not any(v is False for v in vals)
                   else all(v is True for v in vals))
            row = QWidget()
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 0, 0, 0)
            nm = QLabel(sc)
            nm.setStyleSheet(f"color: {C_TEXT}; font-size: 9pt;"
                             " font-weight: bold;")
            rl.addWidget(nm, stretch=1)
            rl.addWidget(self._chip("OK" if sok else "NG" if sok is False
                                    else "-", sok))
            lay.addWidget(row)
            for a, v in sorted(areas.items()):
                r2 = QWidget()
                r2l = QHBoxLayout(r2)
                r2l.setContentsMargins(14, 0, 0, 0)
                al = QLabel(a)
                al.setStyleSheet(f"color: {C_MUTED}; font-size: 8pt;")
                r2l.addWidget(al, stretch=1)
                r2l.addWidget(self._chip("OK" if v else "NG" if v is False
                                         else "-", v))
                lay.addWidget(r2)

    def _track_areas(self, results):
        if self.cycle_started is None:
            self.cycle_started = datetime.datetime.now().strftime("%H:%M:%S")
            self.cycle_t0 = time.time()
        for sc, areas in results.items():
            for a, r in (areas or {}).items():
                self.cycle_areas.setdefault(sc, {})[a] = bool(r["ok"])

    def _archive_cycle(self, all_ok, serial, validation):
        rec = {"serial": serial or "", "operator": self.operator_id or "",
               "time": self.cycle_started
               or datetime.datetime.now().strftime("%H:%M:%S"),
               "date": datetime.date.today().isoformat(),
               "ok": bool(all_ok), "validation": bool(validation),
               "scenes": {sc: dict(ar) for sc, ar in self.cycle_areas.items()},
               "id": f"{time.time():.3f}",
               "end": datetime.datetime.now().strftime("%H:%M:%S"),
               "seconds": (round(time.time() - self.cycle_t0, 1)
                           if self.cycle_t0 else None),
               "rechecked_ok": self.cycle_rechecks[0],
               "rechecked_ng": self.cycle_rechecks[1],
               "mes": ("validation" if validation else
                       "sending" if self._mes_will_upload() else
                       "off" if not self.mes_active else "not sent")}
        self.prev_cycle = rec
        if not validation:           # validation parts: own list
            self.app.heads.add_cycle_record(self.head, rec)
        self.cycle_areas, self.cycle_started = {}, None
        self.cycle_t0, self.cycle_rechecks = None, [0, 0]
        if self._dash is not None:
            self._dash.refresh()

    def open_dashboard(self):
        if self._dash is not None and self._dash.isVisible():
            self._dash.raise_()
            self._dash.refresh()
            return
        self._dash = CycleDashboard(self)
        self._dash.show()

    def toggle_counters(self):
        self.counters_expanded = not self.counters_expanded
        if self.counters_expanded:
            self.counter_detail.setVisible(True)
            self.btn_expand.setText("Hide Details")
        else:
            self.counter_detail.setVisible(False)
            self.btn_expand.setText("Show Details")
        self.refresh_counters()

    def reset_counters(self):
        if Message.confirm(self, "Set all counters back to zero?",
                           "The OK and NG counts of this model will start "
                           "again from zero.",
                           yes="Reset", no="Cancel"):
            self.app.heads.reset_counters(self.head)
            self.refresh_counters()
            self.log("Counters reset")

    # ------------------------------------------------------------------
    # BARCODE SCANNER (cycle gate: scan + send BEFORE the scenes)
    # Scanning = the quick-input box: it floats over everything, holds the
    # keyboard so nothing else can be typed into, and returns on Enter.
    # ------------------------------------------------------------------
    def open_scanner_cfg(self):
        ScannerDialog(self, self.app, self.head,
                      on_close=lambda: self.app.show_head(
                          self.head, announce=False)).show()

    def reset_camera(self):
        """Reset the camera to its own default settings (USB camera: the raw
        feed, nothing applied; resizing is the only processing)."""
        if not self.app.camera._cams:
            self.app.alert("camera", "CAMERA NOT CONNECTED",
                           "Reason: camera cable is out or the camera has no power.",
                           retry=self.app.camera.start)
            return
        self.log("[camera] resetting camera settings…")

        def done(ok, msg):
            def ui():
                if not self._alive:
                    return
                self.log(f"[camera] {'OK' if ok else 'X'} {msg}")
                self.app.comm_log.add("EVT" if ok else "ERR",
                                      f"camera reset: {msg}")
                if ok:
                    Message.ok(self, "Camera settings reset",
                               "The camera is back to its own settings.")
                else:
                    Message.warn(self, "Camera not reset", str(msg))
            self.app.after(0, ui)
        self.app.camera.reset_camera(done)

    def switch_operator(self):
        """End the operator session and ask for a new ID, without having to
        go back to the model list."""
        self.app.clear_operator()
        self.app.comm_log.add("EVT", f"operator '{self.operator_id}' "
                                     f"logged out of model '{self.head}'")
        self.app.show_head(self.head, announce=False)

    def keyPressEvent(self, e):
        """Catch a scan that arrives while the scan box is closed.

        A wedge scanner just types.  Without this the characters (and the
        trailing Enter) go to whatever widget has focus — which is how a
        second scan used to trigger a button and bounce back to the model
        list.  Here they are swallowed and pushed into the scan box instead.
        """
        if (self.scan_active and not self.qr_scan_active
                and not self._scan_open):
            txt = e.text()
            if txt and txt.isprintable() and txt.strip():
                if self.scan_value:
                    self.log("[scanner] already scanned this cycle - press "
                             "Clear (or finish the cycle) to scan again")
                    Message.info(self, "ALREADY SCANNED",
                             f"Serial: {self.scan_value}")
                    e.accept()
                    return
                e.accept()
                self.open_quick_scan(seed=txt)
                return
            if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                e.accept()          # a bare Enter must never activate anything
                return
        super().keyPressEvent(e)

    def open_quick_scan(self, seed=""):
        """Pop the global scan box and take the barcode from it."""
        if not self._alive or self._scan_open:
            return
        if not self.scan_active or self.qr_scan_active:
            return
        if self.busy:
            self.log("[scanner] busy — scan box not opened")
            return
        self._scan_open = True
        try:
            op = f"   (Op: {self.operator_id})" if self.operator_id else ""
            code = QuickScanInput.ask(
                self, prompt="SCAN BARCODE",
                sub=f"model '{self.head}'{op} — the keyboard is locked to "
                    "this box until Enter",
                initial=seed)
        finally:
            self._scan_open = False
            self.setFocus(Qt.FocusReason.OtherFocusReason)
        if code:
            self._handle_barcode(code)
        elif QuickScanInput.last_unlocked:
            self.log("[scanner] unlock code used - screen is free to use")
        else:
            self.log("[scanner] scan cancelled - detection still blocked")
            Message.warn(self, "NO BARCODE SCANNED",
                     "Scan the part first.")

    # ------------------------------------------------------------------
    # MES  (previous stage check on scan, report + upload at cycle end)
    # ------------------------------------------------------------------
    def open_mes_cfg(self):
        if not self.app.heads.is_finished(self.head):
            Message.info(
                self, "Finish the model first",
                "MES details can be configured once the model is "
                "finalised.\n\nBuild the scenes, then press "
                "'Finish Model'.")
            return
        MesDialog(self, self.app, self.head,
                  on_close=lambda: self.app.show_head(
                      self.head, announce=False)).show()

    def _set_mes_status(self, state, msg):
        self.mes_prev_state = state
        self.mes_prev_msg = msg or ""
        if not self.mes_status_lbl:
            return
        text, color = {
            "idle":     ("Waiting for the barcode", C_MUTED),
            "checking": ("Checking this part...", C_WARN),
            "pass":     ("Previous station passed", C_OK),
            "skipped":  ("Previous station not checked", C_WARN),
            "all_passed": ("Already passed by this station", C_NG),
            "fail":     ("Previous station failed", C_NG),
            "error":    ("MES not connected", C_NG),
            "sending":  ("Sending the result to MES...", C_WARN),
            "sent":     ("Result sent to MES", C_OK),
            "senderr":  ("Result NOT sent to MES", C_NG),
            "validation": ("Validation part - not sent to MES", C_ACCENT),
        }.get(state, (state, C_MUTED))
        self.mes_status_lbl.setText(text)
        self.mes_status_lbl.setStyleSheet(f"color: {color};"
                                          " font-weight: bold;"
                                          " font-size: 11pt;")
        if self.mes_msg_lbl:
            self.mes_msg_lbl.setText(msg or "—")

    @staticmethod
    def _mes_link_problem(msg):
        """Does the MES error say the server could not be reached?"""
        m = str(msg).lower()
        return any(w in m for w in (
            "connection", "timed out", "timeout", "refused", "unreachable",
            "max retries", "login failed", "no route", "name or service",
            "not available", "failed to establish"))

    @staticmethod
    def _serial_problem(msg):
        """Does the MES answer say the barcode itself is wrong?"""
        m = str(msg).lower()
        return any(w in m for w in ("not found", "no record", "invalid",
                                    "does not exist", "doesn't exist",
                                    "not exist", "unknown serial",
                                    "wrong serial", "no data found"))

    def mes_check_previous(self, serial):
        """Scan -> ask MES whether this part passed the previous station."""
        if not self.mes or not self.mes_active:
            return
        if not self.mes_cfg.get("check_previous", True):
            # switched off in the MES settings: nothing is asked
            self._mes_check_id += 1
            # that question also renewed an old login: log in again
            # before the result of this part is sent
            self.mes.logged_in = False
            self._set_mes_status("skipped", "switched off in the MES "
                                            "settings")
            self.log(f"[MES] previous station NOT checked for '{serial}' "
                     "(switched off in the MES settings)")
            self.app.comm_log.add("EVT", f"MES prev-stage SKIPPED "
                                         f"'{serial}' (switched off)")
            if self.scanner_cfg.get("send_to_client", True):
                self._try_send_barcode()
            self._update_scan_panel()
            return
        self._set_mes_status("checking", f"serial '{serial}'...")
        self.log(f"[MES] previous stage check for '{serial}'...")
        self._mes_check_id += 1
        my_id = self._mes_check_id

        def late():
            # MES never answered: do not stay on "checking" for ever
            if self._alive and my_id == self._mes_check_id and \
                    self.mes_prev_state == "checking":
                done(("error", f"{serial}: Connection error - MES did not "
                               "answer in time"))
        QTimer.singleShot(45000, late)

        def done(res):
            if not self._alive:
                return
            if my_id != self._mes_check_id:
                return            # answer for an older scan: ignore it
            self._mes_check_id += 1            # this question is closed
            state, msg = res
            msg = str(msg)

            if state == "all_passed":
                self._set_mes_status(state, msg)
                self.log(f"[MES] already passed by this station - {msg}")
                self.app.comm_log.add("EVT", f"MES ALREADY-PASSED "
                                             f"'{serial}': {msg}")
                if self.app.is_locked():
                    # operator mode: no second test.  The machine is told
                    # with "pn" + serial, then the next part can be scanned
                    Message.warn(self, "ALREADY PASSED",
                                 f"Serial: {serial}\n"
                                 "This part already passed this station.")
                    if self.scanner_cfg.get("send_to_client", True):
                        self._try_send_barcode(st="pn")
                    self.log("[scanner] already passed - scan the next "
                             "barcode")
                    self._start_next_cycle()
                    return
                # program unlocked: the whole test runs again
                self._passed_override = serial
                self.log("[MES] program is unlocked - this part is tested "
                         "again")
                Message.ok(self, "PART OK TO TEST",
                           f"Serial: {serial}\nAlready passed - tested "
                           "again because the program is unlocked.")
                if self.scanner_cfg.get("send_to_client", True):
                    self._try_send_barcode()
                self._update_scan_panel()
                return
            if state == "pass":
                self._set_mes_status(state, msg)
                self.log(f"[MES] OK previous stage passed - {msg}")
                self.app.comm_log.add("EVT", f"MES prev-stage PASS "
                                             f"'{serial}': {msg}")
                Message.ok(self, "PART OK TO TEST",
                           f"Serial: {serial}")
                if self.scanner_cfg.get("send_to_client", True):
                    self._try_send_barcode()
                self._update_scan_panel()
                return

            # ---- not allowed / could not be checked
            bad_serial = (state in ("error", "fail")
                          and self._serial_problem(msg))
            no_link = (state == "error" and not bad_serial
                       and self._mes_link_problem(msg))
            if no_link:
                self._set_mes_link(False, announce=False)
            self._set_mes_status("error" if state == "error" else "fail", msg)
            self.log(f"[MES] FAILED {msg}")
            self.app.comm_log.add("EVT", f"MES prev-stage "
                                         f"{state.upper()} '{serial}': {msg}")

            if state == "fail" and self.scanner_cfg.get("send_to_client",
                                                        False):
                self._try_send_barcode(st="ng")

            blocked = (self.app.is_locked()
                       and self.mes_cfg.get("block_on_prev_fail", True))
            if bad_serial:
                Message.error(self, "INVALID SERIAL NUMBER",
                              f"Serial: {serial}\n"
                              "This serial number is not in MES.")
            elif state == "fail":
                Message.error(self, "PREVIOUS STATION FAILED",
                              f"Serial: {serial}\n"
                              "Take this part off the station.")
            elif no_link:
                Message.error(self, "MES NOT CONNECTED",
                              "Reason: network cable is out or the MES "
                              "server is off.")
            else:
                Message.warn(self, "MES CHECK FAILED",
                             f"Serial: {serial}\n"
                             "Reason: " + _first_line(msg))

            if blocked:
                self.log("[scanner] cycle aborted - scan the next barcode")
                self._start_next_cycle()
            else:
                self.log("[MES] controls open - run allowed, but this part "
                         "did NOT pass the previous station")
        self.mes.check_previous_async(serial, done)

    def _station_locked(self):
        return False            # (the master-password station lock is gone)

    def mes_recheck(self):
        if self.validation_mode:
            self.log("[MES] validation part — MES is disabled for it")
            return
        if not self.scan_value:
            self.log("[MES] nothing to check - scan a barcode first")
            Message.info(self, "NOTHING TO CHECK",
                         "Scan the barcode on the part first.")
            return
        self.mes_check_previous(self.scan_value)

    def mes_gate(self):
        """(allowed, reason) for the MES previous-stage result."""
        if not self.mes or not self.mes_active:
            return True, ""
        if self.mes_busy:
            return False, "MES is still submitting the previous cycle — wait"
        if self.validation_mode and self.scan_value:
            return True, ""          # validation part: MES not involved
        if not self.mes_cfg.get("check_previous", True):
            return True, ""          # switched off in the MES settings
        if self.mes_prev_state == "all_passed":
            # allowed again only for the serial the master unlocked
            if self.scan_value and self._passed_override == self.scan_value:
                return True, ""
            return False, "this part already passed this station"
        if self.mes_prev_state == "checking":
            return False, "previous-stage check still running — wait a moment"
        if not self.scan_active:
            # no scanner -> no serial number -> nothing MES can verify
            return True, ""
        if not self.app.is_locked() or not self.mes_cfg.get(
                "block_on_prev_fail", True):
            return True, ""          # engineering mode: warn only
        if self.mes_prev_state == "pass":
            return True, ""
        if self.mes_prev_state == "fail":
            return False, ("unit did NOT pass the previous station — "
                           f"{self.mes_prev_msg}")
        if self.mes_prev_state == "error":
            return False, ("previous stage could not be verified — "
                           f"{self.mes_prev_msg}")
        return False, "no previous-stage check done yet — scan the barcode"

    @staticmethod
    def _scope_covers(a, b):
        """Does a run of scope a make an older run of scope b obsolete?"""
        if a[0] == "head" or a == b:
            return True
        return a[0] == "parent" and b[0] == "child" and b[1] == a[1]

    def _mes_reset_cycle_data(self):
        self.cycle_runs = []
        self.cycle_camera = None
        self.cycle_images = []
        self.cycle_report_lines = []
        self.cycle_defects = []

    def _mes_collect(self, scope, logs, views, results):
        """Keep the lines / images / defects of this run for the MES report.
        ONLY CURRENT DATA: a run replaces every older run it covers (a
        re-run of a scene, or a whole-model run), so a failed first attempt
        never reaches MES once the part was re-run."""
        if not self.mes_active:
            return
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        name = ("MODEL (all scenes)" if scope[0] == "head"
                else "/".join(scope[1:]))
        lines = ["", f"[{stamp}]  RUN  {name}"]
        defects, images = [], []
        for line in logs:
            lines.append("    " + line.rstrip())
        for parent_name, children in results.items():
            for child_name, r in children.items():
                if r.get("ok"):
                    continue
                pins = r.get("pins") or {}
                desc = (f"{r.get('detected', 0)}/{r.get('master', 0)} "
                        f"detected")
                if pins.get("total"):
                    desc = (f"{pins.get('in_range', 0)}/{pins['total']} pins "
                            f"in range, max deviation "
                            f"{pins.get('max_dist', 0) / (r.get('image_scale') or 1.0):.0f}px")
                is_qr = str(child_name).startswith("QR:")
                if is_qr:
                    desc = f"QR read failed: {r.get('reason', '')}"
                defects.append({
                    "defectLocation": f"{parent_name}/{child_name}",
                    "defectType": ("QR Read" if is_qr else
                                   self.mes_cfg.get("defect_type",
                                                    "Pin Bend")),
                    "description": desc,
                })
        # pictures: per SCENE one raw camera picture + one result picture
        # with the boxes (no pin map, no combined picture)
        scene_imgs = {}
        if self.mes_cfg.get("upload_images", True) or \
                self.validation_mode:
            for scene, sv in (views.get("scenes") or {}).items():
                scene_imgs[scene] = (sv["raw"].copy(), sv["proc"].copy())
        self.cycle_runs = [r for r in self.cycle_runs
                           if not self._scope_covers(scope, r["scope"])]
        self.cycle_runs.append({"scope": scope, "lines": lines,
                                "defects": defects, "images": images,
                                "scene_images": scene_imgs})
        cam = views.get("camera")
        if cam is not None:
            self.cycle_camera = cam.copy()      # always the latest run

    def _mes_flatten(self):
        """cycle_runs -> the lists the submission uses."""
        lines, defects, images = [], [], []
        latest = {}                     # scene -> pictures of its LAST run
        for r in self.cycle_runs:
            lines += r["lines"]
            defects += r["defects"]
            images += r["images"]
            latest.update(r.get("scene_images") or {})
        order = self.app.heads.list_parents(self.head)
        for scene in sorted(latest, key=lambda sc: (
                order.index(sc) if sc in order else len(order), sc)):
            raw, proc = latest[scene]
            images.append((f"{scene} raw", raw))
            images.append((f"{scene} result", proc))
        self.cycle_report_lines, self.cycle_defects = lines, defects
        self.cycle_images = images

    def _mes_submit_cycle(self, serial, cycle_ok):
        """End of cycle: write the detection report, upload the images, put
        their MES links in the report, upload it and file the stage report."""
        if not self.mes or not self.mes_active:
            return False
        if not serial:
            self.log("[MES] no serial number for this cycle — nothing sent")
            return False

        out_dir = os.path.join(self.app.heads.mes_log_dir(self.head),
                               serial.replace("/", "_").replace("\\", "_"))
        os.makedirs(out_dir, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        # only the CURRENT unit's data goes up (latest run per scope)
        self._mes_flatten()
        up = self.app.app_config.data.get("mes_upload", {})
        max_w = max(200, int(up.get("max_width", 1024)))
        jpg_q = max(30, min(95, int(up.get("jpeg_quality", 75))))

        # The pictures are resized and written to disk in a helper thread,
        # so the screen and the next trigger never wait for the disk.
        images = list(self.cycle_images)
        report_lines = list(self.cycle_report_lines)
        defects = list(self.cycle_defects)
        rid = (self.prev_cycle or {}).get("id")     # record of this part
        self.mes_busy = True
        prev_state, prev_msg = self.mes_prev_state, self.mes_prev_msg
        self._set_mes_status("sending", f"report for '{serial}'…")
        mes = self.mes

        def write():
            problems = []
            image_paths = []
            for i, (label, img) in enumerate(images):
                safe = "".join(ch if ch.isalnum() or ch in "-_" else "_"
                               for ch in label)[:40]
                p = os.path.join(out_dir,
                                 f"{serial}_{stamp}_{i:02d}_{safe}.jpg")
                try:
                    if img.shape[1] > max_w:
                        k = max_w / float(img.shape[1])
                        img = cv2.resize(img, None, fx=k, fy=k,
                                         interpolation=cv2.INTER_AREA)
                    if not cv2.imwrite(p, img,
                                       [cv2.IMWRITE_JPEG_QUALITY, jpg_q]):
                        raise OSError("imwrite failed")
                    image_paths.append((label, p))
                except Exception as e:
                    problems.append(f"[MES] could not save image {label}: "
                                    f"{e}")
            self.after(0, lambda: send(image_paths, problems))

        def send(image_paths, problems):
            if not self._alive or mes is None:
                self.mes_busy = False
                return
            for m in problems:
                self.log(m)
            # 2. build the detection report header + body
            head_lines = [
                "=" * 66,
                "DETECTION REPORT",
                "=" * 66,
                f"model            : {self.head}",
                f"serial number    : {serial}",
                f"operator        : "
                f"{self.operator_id or self.mes_cfg.get('operator_id', '') or '—'}"
                + ("  (scanned)" if self.operator_id else "  (from mes.yaml)"),
                f"machine          : {self.mes_cfg.get('machine_no', '')}",
                f"stage            : {self.mes_cfg.get('stage_id', '')} "
                f"{self.mes_cfg.get('stage_name', '')}",
                f"product          : {self.mes_cfg.get('product_id', '')} "
                f"{self.mes_cfg.get('product_name', '')}",
                f"time             : "
                f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
                f"previous stage   : {prev_state.upper()} — "
                f"{prev_msg}",
                f"CYCLE RESULT     : {'PASS' if cycle_ok else 'FAIL'}",
                "",
                "-" * 66,
                "DETECTION LOG",
                "-" * 66,
            ]
            report_path = os.path.join(out_dir,
                                       f"{serial}_report_{stamp}.txt")
            bundle = {
                "serial": serial,
                "ok": bool(cycle_ok),
                "images": image_paths,
                "report_lines": head_lines + report_lines,
                "defects": [] if cycle_ok else defects,
                "report_path": report_path,
            }

            if self.operator_id:
                mes.set_operator(self.operator_id)
            self._set_mes_status("sending",
                                 f"{len(image_paths)} image(s) + report for "
                                 f"'{serial}'…")
            self.log(f"[MES] uploading {len(image_paths)} image(s) and the "
                     f"detection report for '{serial}'…")

            def done(res):
                ok, msg, path = res
                self.mes_busy = False
                if not self._alive:
                    return
                m = str(msg)
                offline = (not ok and (m.startswith("MES login failed")
                                       or m.startswith("mes_client not")))
                state = "sent" if ok else "offline" if offline else "failed"
                self.app.heads.add_extra_count(self.head, "mes", state)
                if rid:
                    self.app.heads.update_cycle_record(self.head, rid,
                                                       mes=state)
                    if self.prev_cycle and self.prev_cycle.get("id") == rid:
                        self.prev_cycle["mes"] = state
                # the last scene's result goes to the machine NOW
                self._mes_finished(state, m)
                if ok:
                    self._set_mes_status("sent", str(msg))
                    self.log(f"[MES] OK stage report accepted - {msg}")
                    self.app.comm_log.add("EVT", f"MES stage report '{serial}' "
                                                 f"OK: {msg}")
                    Message.ok(self, "SENT TO MES",
                               f"Serial: {serial}")
                else:
                    self._set_mes_status("senderr", str(msg))
                    self.log(f"[MES] FAILED stage report - {msg}")
                    self.app.comm_log.add("ERR", f"MES stage report '{serial}' "
                                                 f"FAILED: {msg}")
                    Message.error(self, "NOT SENT TO MES",
                                  f"Serial: {serial}\n"
                                  "Reason: MES did not answer. Saved on this PC.")
                if path:
                    self.log(f"[MES] report: {path}")
                # only now is the unit finished -> ready for the next one
                self._start_next_cycle()

            mes.submit_cycle_async(bundle, done)

        threading.Thread(target=write, daemon=True).start()
        return True

    # ------------------------------------------------------------------
    # CAMERA QR  (part read by camera; Operator ID still uses the scanner)
    #
    #   operator presses SCAN QR CODE
    #     -> REQ signal to the client ("present the part")
    #     -> client answers with TRIGGER  (part is in position)
    #     -> camera reads the master QR  (multi-frame consensus)
    #     -> OK / NG signal to the client, then the normal barcode flow
    #        (MES previous-stage check, prefix + value to the client)
    #   No TRIGGER configured / no client connected -> reads immediately.
    # ------------------------------------------------------------------
    def _qr_sig(self, key):
        return str(self.comm_cfg.data.get("qr", {}).get(key, "") or "").strip()

    def _qr_max_tries(self):
        return max(1, int(self.app.app_config.data["qr"].get("max_tries", 10)))

    def _qr_client_ready(self):
        eng = self.app.engine
        return bool(eng.enabled and eng.client_count() > 0) or \
            self.app.plc.online()

    def open_plc(self):
        plc_station_ui.PlcWindow(self, sys.modules[__name__], self.app,
                                 self.head).show()

    def _qr_close_toast(self):
        t, self._qr_toast = self._qr_toast, None
        if t is not None:
            try:
                t.close()
            except RuntimeError:
                pass

    def _qr_popup(self, title, text, auto_ms=0, critical=False):
        """Big popup. auto_ms > 0 closes itself (a retry notice must never
        stop the retry loop)."""
        if auto_ms:
            self._qr_close_toast()
        box = (Message.error if critical else Message.warn)(
            self, title, text, auto_ms=auto_ms)
        if auto_ms:
            self._qr_toast = box

        def close():
            try:
                box.close()
            except RuntimeError:
                pass
        QTimer.singleShot(auto_ms, close)

    def _qr_precheck(self, interactive):
        if not self._alive or not self.qr_scan_active:
            return False
        if not self.qr_master:
            self.log("[QR] no master QR configured — build a scene and add "
                     "one (5. QR Scanner)")
            if interactive:
                Message.warn(
                    self, "No master QR",
                    "Camera QR scanning is selected, but this model has no "
                    "master QR.\n\nBuild a scene and use  5. QR Scanner -> "
                    "Add QR  to create one (answer Yes to 'master').")
            return False
        if self.busy:
            self.log("[QR] busy — a detection run is in progress")
            return False
        return True

    def _qr_status(self):
        """(text, colour) for the panel while there is no scan yet."""
        n, mx = self.qr_attempt, self._qr_max_tries()
        if self.qr_state == "waiting":
            return (f"Attempt {n}/{mx}: waiting for client signal "
                    f"'{self._qr_sig('TRIGGER')}'…  (press again to cancel)",
                    "#74c0fc")
        if self.qr_state == "scanning":
            return f"Attempt {n}/{mx}: reading QR…", "#74c0fc"
        if self.qr_state == "retrying":
            return (f"Not read (attempt {n}/{mx}) — sending the signal "
                    "again…  (press to cancel)", "#ffa94d")
        if self.qr_msg:
            return str(self.qr_msg), "#ff8787"
        if not self.qr_master:
            return "No main QR code set up", "#ff8787"
        return ("Press SCAN QR CODE (F2) to start this part", "#ffd43b")

    def _qr_sync_buttons(self):
        b = self.scan_btn_qr
        if b is None:
            return
        if self.qr_state in ("waiting", "retrying"):
            b.setText("Cancel")
            apply_btn_color(b, "#e03131")
            b.setEnabled(True)
        elif self.qr_state == "scanning":
            b.setText("reading...")
            apply_btn_color(b, "#3b6ef5")
            b.setEnabled(False)
        else:
            b.setText("SCAN QR CODE  (F2)")
            apply_btn_color(b, "#3b6ef5")
            b.setEnabled(True)
        if self.btn_qr_now is not None:
            self.btn_qr_now.setEnabled(self.qr_state != "scanning")

    def _qr_reset_for_new_scan(self):
        self.scan_value = None
        self.scan_sent = False
        self.qr_msg = ""
        self.qr_attempt = 0
        self._qr_close_toast()
        self._set_mes_status("idle", "")
        self._mes_reset_cycle_data()

    def qr_button_pressed(self):
        """The master button — pressed once per cycle."""
        if not self._qr_precheck(interactive=True):
            return
        if self.qr_state in ("waiting", "retrying"):     # press = cancel
            self._qr_gen += 1
            self.qr_state = "idle"
            self.qr_msg = "cancelled"
            self._qr_close_toast()
            self.log("[QR] cancelled by the operator")
            self._update_scan_panel()
            return
        if self.qr_state == "scanning":
            self.log("[QR] already reading — please wait")
            return
        self._qr_reset_for_new_scan()
        self._qr_request()
    def _qr_send_model_signal(self, attempt):
        """First attempt of a scan: tell the client which model is running
        (the Select signal) BEFORE the QR request signal."""
        if attempt != 1:
            return
        sel = str(self.comm_cfg.data["head"].get("SELECT", "") or "").strip()
        if sel:
            self.app.engine.send(sel, why=f"model signal before QR scan "
                                          f"('{self.head}')")
    def _qr_request(self):
        """One attempt: send the request signal, then wait for the client's
        answer (trigger), then read.  Called for attempt 1 and for every
        retry (the signal is sent again each time)."""
        if not self._alive or not self.qr_scan_active:
            return
        self.qr_attempt += 1
        n, mx = self.qr_attempt, self._qr_max_tries()
        eng = self.app.engine
        req, trig = self._qr_sig("REQ"), self._qr_sig("TRIGGER")
        locked = self.app.is_locked()

        if not self._qr_client_ready():
            why = ("communication is OFF" if not eng.enabled
                   else "no client is connected")
            if locked:
                # operator mode: nothing may run without the client
                self.qr_state = "idle"
                self.qr_msg = f"{why} — QR scan not started"
                self.log(f"[QR] X {why} — scan NOT started (locked mode)")
                self.app.comm_log.add("EVT", f"QR scan blocked — {why} "
                                             "(locked)")
                self._update_scan_panel()
                self._qr_popup("Client not connected",
                               f"{why[0].upper() + why[1:]}.\n\nThe QR scan "
                               "cannot start in operator (locked) mode.\n"
                               "Check the connection, then press SCAN QR "
                               "again.", critical=True)
                return
            # engineering mode: warn, then read anyway
            self._qr_send_model_signal(n)
            if req:
                eng.send(req, why=f"QR scan request {n}/{mx}")
            self.log(f"[QR] Warning: {why} — reading the camera anyway "
                     "(unlocked mode)")
            if n == 1:
                self._qr_popup("Client not connected",
                               f"{why[0].upper() + why[1:]}.\n\nUnlocked "
                               "mode: the QR is read now without waiting for "
                               "the client.")
                if not self._alive:
                    return
            self._qr_begin("MANUAL")
            return
        self._qr_send_model_signal(n)
        if req:
            eng.send(req, why=f"QR scan request {n}/{mx}")
        else:
            self.log("[QR] no request signal set (Comm Config -> CAMERA QR)")
        if not trig:
            self.log("[QR] no trigger signal set — reading the camera now")
            self._qr_begin("MANUAL")
            return
        self._qr_gen += 1
        gen = self._qr_gen
        self.qr_state = "waiting"
        wait = float(self.app.app_config.data["qr"].get("trigger_wait_s", 20))
        self.log(f"[QR] attempt {n}/{mx}: request sent — waiting for the "
                 f"client's signal '{trig}' (max {wait:.0f}s)")
        self._update_scan_panel()
        QTimer.singleShot(int(wait * 1000),
                          lambda: self._qr_wait_expired(gen))

    def qr_scan_now(self):
        """Engineering override: read now, do not wait for the client."""
        if self.app.is_locked() or not self._qr_precheck(interactive=True):
            return
        if self.qr_state == "scanning":
            return
        if self.qr_state in ("idle", "retrying"):
            self._qr_reset_for_new_scan()
            self.qr_attempt = 1
        self.log("[QR] operator: reading the camera now (not waiting for "
                 "the client)")
        self._qr_begin("MANUAL")

    def _stop_current_work(self):
        """Throw away whatever is running: a detection run, a QR read, a
        QR wait / retry, and the half-finished part."""
        if self._ngr is not None:
            self._ngr.abort("stopped by the client")
        if self.busy:
            self._run_gen += 1             # its result will be dropped
            self.busy = False
            self.log("[QR] current run stopped by the client")
        self._qr_stop.set()                # end a running camera read
        self._qr_gen += 1                  # drop wait / retry timers
        self.result_views = {}             # no old result picture
        if self.view != self.VIEW_LIVE:
            self.back_to_live()
        self.qr_state = "idle"
        self.cycle_scene_results = {}
        self._cr_clear()  # stop: forget the part
        self.cycle_areas, self.cycle_started = {}, None
        self._set_validation(False)
        self._set_cycle_result(None)
        self._qr_reset_for_new_scan()

    def qr_client_trigger(self, source):
        """The client's QR signal.  It always wins: whatever is running is
        stopped and the QR is read now, with this model's QR settings.
        (While we were only waiting for this signal it just starts the
        read.)"""
        if not self._alive or not self.qr_scan_active:
            return
        if not self.qr_master:
            self.log("[QR] signal from the client, but this model has no "
                     "master QR - add one in a scene (5. QR Scanner)")
            return
        if self.qr_state == "waiting":
            self.log(f"[QR] client signal received from {source}")
            self._qr_begin(source)
            return
        was = ("a run" if self.busy else "a QR read"
               if self.qr_state == "scanning" else "a retry"
               if self.qr_state == "retrying" else "the last part"
               if self.scan_value else "")
        if was:
            self.app.comm_log.add("EVT", f"QR signal from {source}: "
                                         f"stopped {was}")
        self._stop_current_work()
        self.qr_attempt = 1
        self.log(f"[QR] client signal received from {source}"
                 + (f" - stopped {was}" if was else ""))
        self._update_scan_panel()
        self._qr_begin(source)

    def _qr_wait_expired(self, gen):
        if (not self._alive or gen != self._qr_gen
                or self.qr_state != "waiting"):
            return
        self._qr_attempt_failed("the client did not send its signal in time",
                                None)

    def _qr_begin(self, source):
        self._qr_gen += 1
        gen = self._qr_gen
        self.qr_state = "scanning"
        self.qr_msg = ""
        self._qr_stop = stop = threading.Event()
        qc = self.app.app_config.data["qr"]
        rules = QrRules.from_dict(self.qr_master)
        roi = self.qr_master.get("roi_norm")
        timeout = float(qc.get("timeout_s", 6.0))
        agree = int(qc.get("min_agree", 2))
        src = self.app.camera.qr_source()
        self.log(f"[QR] attempt {self.qr_attempt}/{self._qr_max_tries()}: "
                 f"reading '{self.qr_master['name']}' — {rules.describe()}, "
                 f"{agree} matching frames needed, max {timeout:g}s")
        self._update_scan_panel()

        def work():
            try:
                res = QrReader().read_stream(src, rules, roi,
                                             timeout_s=timeout,
                                             min_agree=agree,
                                             stop=stop.is_set)
            except Exception:
                res = QrResult(reason="QR reader error:\n"
                                      + traceback.format_exc())
            self.after(0, lambda: self._qr_done(res, source, gen))
        threading.Thread(target=work, daemon=True).start()

    def _qr_done(self, res, source, gen):
        if not self._alive or gen != self._qr_gen:
            return
        self.qr_state = "idle"
        if res.ok:
            self._qr_close_toast()
            self.log(f"[QR] OK '{res.value}'  (attempt {self.qr_attempt}, "
                     f"{res.frames} frames, {res.elapsed:.2f}s, "
                     f"{res.backend})")
            self.app.comm_log.add("EVT", f"QR read OK '{res.value}' "
                                         f"[{source}] attempt "
                                         f"{self.qr_attempt}")
            self.app.plc.qr_result(self.head, True)
            ok_sig = self._qr_sig("OK")
            if ok_sig:
                self.app.engine.send(ok_sig, why="QR read OK")
            # MES active  -> previous-stage check; the value (with prefix) is
            #                sent to the client only if MES says PASS.
            # MES not set -> nothing to check: send it right away.
            self._handle_barcode(res.value)
            if (not self.mes_active
                    and self.scanner_cfg.get("send_to_client", True)):
                self._try_send_barcode()
                self._update_scan_panel()
            return
        if res.reason == "cancelled":
            self.qr_msg = res.reason
            self.log("[QR] read cancelled")
            self._update_scan_panel()
            return
        self._qr_save_failed(res)
        self._qr_attempt_failed(res.reason, res, source)

    def _qr_attempt_failed(self, reason, res, source="MANUAL"):
        n, mx = self.qr_attempt, self._qr_max_tries()
        self.app.comm_log.add("EVT", f"QR attempt {n}/{mx} FAILED "
                                     f"[{source}]: {reason}")
        if n < mx:
            delay = float(self.app.app_config.data["qr"]
                          .get("retry_delay_s", 1.5))
            self._qr_gen += 1
            gen = self._qr_gen
            self.qr_state = "retrying"
            self.log(f"[QR] X attempt {n}/{mx}: {reason} — trying again, "
                     "sending the signal again…")
            self._update_scan_panel()
            self._qr_popup("QR not read",
                           f"Not able to read the QR code "
                           f"(attempt {n} of {mx}).\n\n{reason}\n\n"
                           "Trying again — the signal is sent again…",
                           auto_ms=int(max(delay, 0.5) * 1000))
            QTimer.singleShot(int(delay * 1000),
                              lambda: self._qr_retry(gen))
            return
        # out of attempts
        self.qr_state = "idle"
        self.qr_msg = f"QR not read after {mx} attempts — {reason}"
        self._qr_close_toast()
        self.log(f"[QR] XX not read after {mx} attempts — {reason}")
        self.app.comm_log.add("EVT", f"QR FAILED after {mx} attempts")
        self.app.plc.qr_result(self.head, False)
        ng_sig = self._qr_sig("NG")
        if ng_sig:
            self.app.engine.send(ng_sig, why=f"QR read NG after {mx} tries")
        self._update_scan_panel()
        self._qr_popup("QR not readable",
                       f"The QR code could not be read after {mx} "
                       f"attempts.\n\n{reason}\n\nCheck the part, the "
                       "lighting and the focus, then press SCAN QR again.",
                       critical=True)

    def _qr_retry(self, gen):
        if (not self._alive or gen != self._qr_gen
                or self.qr_state != "retrying"):
            return
        self._qr_close_toast()
        self._qr_request()

    def _qr_save_failed(self, res):
        """Keep the ROI image of a failed read so it can be diagnosed
        (focus, glare, wrong region…).  Only the newest 50 are kept."""
        if (not self.app.app_config.data["qr"].get("save_failed", True)
                or res.last_crop is None):
            return
        try:
            d = os.path.join(MODELS_BASE, "qr_fail")
            os.makedirs(d, exist_ok=True)
            fn = os.path.join(
                d, f"{self.head}_{datetime.datetime.now():%Y%m%d_%H%M%S}.png")
            cv2.imwrite(fn, res.last_crop)
            files = sorted((os.path.join(d, f) for f in os.listdir(d)),
                           key=os.path.getmtime)
            for old in files[:-50]:
                os.remove(old)
            self.log(f"[QR] failed region saved: {fn}")
        except Exception:
            pass

    # -- QR scanners that live inside scenes (read on every scene run) -------
    def _qr_box(self, q, res, fw, fh):
        """Rectangle for the result image (fw x fh = the preview frame)."""
        roi = q.get("roi_norm")
        if roi:
            x, y, w, h = roi
            return int(x * fw), int(y * fh), int(w * fw), int(h * fh)
        bb = res.bbox()
        rw, rh = res.frame_size
        if bb and rw and rh:
            return (int(bb[0] * fw / rw), int(bb[1] * fh / rh),
                    int(bb[2] * fw / rw), int(bb[3] * fh / rh))
        return None

    def _qr_scene_checks(self, scene, fw, fh, results, child_boxes, logs):
        """Worker thread.  Every camera QR scanner of the scene becomes a
        result entry 'QR:<name>' so it counts in the scene / cycle OK-NG."""
        qc = self.app.app_config.data["qr"]
        rules_txt = None
        added = False
        for q in self.app.heads.qr_scanners_for_scene(self.head, scene):
            if q["master"]:        # the master is read by the button, never
                continue           # as part of a scene run
            if getattr(self, "_cr_used_qr", {}).get(scene) == q["id"]:
                continue           # read by the barcode step already
            rules = QrRules.from_dict(q)
            try:
                res = QrReader().read_stream(
                    self.app.camera.qr_source(), rules, q.get("roi_norm"),
                    timeout_s=float(qc.get("scene_timeout_s", 3.0)),
                    min_agree=int(qc.get("min_agree", 2)))
            except Exception:
                res = QrResult(reason="QR reader error:\n"
                                      + traceback.format_exc())
            key = f"QR:{q['name']}"
            results.setdefault(scene, {})[key] = {
                "detected": 1 if res.ok else 0, "master": 1,
                "ok": bool(res.ok), "pins": {},
                "qr": res.value, "reason": res.reason}
            logs.append(f" {key:<12} {'OK ' if res.ok else 'NG '}"
                        + (f" '{res.value}'" if res.ok else f" {res.reason}"))
            box = self._qr_box(q, res, fw, fh)
            if box:
                child_boxes.append((*box, f"{key} {'OK' if res.ok else 'NG'}",
                                    bool(res.ok)))
            added = True
        return added

    def _start_next_cycle(self):
        """Reset the scan gate and (optionally) pop the scan box."""
        if not self._alive:
            return
        self.scan_value = None
        self.scan_sent = False
        self._passed_override = None
        self.qr_state = "idle"
        self.qr_msg = ""
        self.qr_attempt = 0
        self._qr_gen += 1              # drop any pending retry / wait timer
        self._qr_close_toast()
        self._update_scan_panel()
        self._set_validation(False)
        self._set_mes_status("idle", "")
        self._mes_reset_cycle_data()
        if self.qr_scan_active:
            self.log("[QR] ready — press SCAN QR CODE (F2) for the next part")
        elif self.scan_active:
            self.log("[scanner] ready — scan the next barcode")
            if self.scanner_cfg.get("auto_popup", True):
                QTimer.singleShot(300, self.open_quick_scan)

    def _set_validation(self, on):
        self.validation_mode = bool(on)
        self.val_banner.setVisible(self.validation_mode)

    def _handle_barcode(self, code, validation=False):
        code = str(code or "").strip()
        if len(code) < 2:
            self.log(f"[scanner] barcode '{code}' is not valid - ignored")
            Message.error(self, "INVALID SERIAL NUMBER",
                          "That barcode could not be read properly.\n\n"
                          "Please scan it again.")
            return
        # a new serial = a new unit: nothing of the previous one may reach MES
        if self._passed_override != code:
            self._passed_override = None
        self._mes_reset_cycle_data()
        self.cycle_scene_results = {}
        self._cr_clear()  # new serial = new part
        self.cycle_areas, self.cycle_started = {}, None
        validation = validation or self._is_validation_serial(code)
        self._set_validation(validation)
        self._set_cycle_result(None, "cycle in progress…")
        self.scan_value = code
        self.scan_time = datetime.datetime.now().strftime("%H:%M:%S")
        self.scan_sent = False
        op_info = f" (Op: {self.operator_id})" if self.operator_id else ""
        self.app.comm_log.add("EVT", f"barcode scanned: '{code}'{op_info}")
        self.log(f"[scanner] scanned '{code}'{op_info}")
        
        self._update_scan_panel()
        if validation:
            self.app.comm_log.add("EVT", f"VALIDATION part '{code}' — MES "
                                         "disabled, nothing will be sent")
            self.log(f"[validation] '{code}' is a VALIDATION part — MES check "
                     "skipped, nothing will be sent to MES")
            self._set_mes_status("validation", f"serial '{code}' — NOT sent "
                                               "to MES")
            self._validation_notice("Serial found in the validation list.\n"
                                    "Run it as usual.")
            if self.scanner_cfg.get("send_to_client", True):
                self._try_send_barcode()
                self._update_scan_panel()
            return
        self.mes_check_previous(code)
        # if self.scanner_cfg.get("send_to_client", True):
        #         if self.mes_prev_state in ("pass", "all_passed"):
        #             self._try_send_barcode()

    def _try_send_barcode(self,st=None):
        if not self.scan_value:
            return
        if st is None:
            self.app.plc.barcode(self.head, self.scan_value)
            signal = str(self.scanner_cfg.get("prefix", "")) + self.scan_value
        else:
            # "ng" = previous station failed, "pn" = already passed here
            signal = str(st) + self.scan_value


        if self.app.engine.enabled:
            n = self.app.engine.send(signal, why="scanner data")
            self.scan_sent = n > 0
            if not self.scan_sent:
                self.log("[scanner] no client connected — barcode NOT "
                         "delivered yet (Resend when connected)")
        else:
            self.scan_sent = False
            self.app.comm_log.add("EVT",
                                  f"barcode '{signal}' NOT sent (comm OFF)")
            self.log("[scanner] comm OFF — barcode not sent to client")

    def resend_barcode(self):
        if not self.scan_value:
            self.log("[scanner] nothing to resend — scan first")
            return
        self._try_send_barcode()
        self._update_scan_panel()

    def clear_barcode(self):
        self.scan_value = None
        self.scan_sent = False
        self._set_validation(False)
        self._set_mes_status("idle", "")
        self._mes_reset_cycle_data()
        self.log("[scanner] cleared — scan next barcode")
        self._update_scan_panel()

    def _update_scan_panel(self):
        if not self.scan_status_lbl:
            return
        if self.qr_scan_active:
            self._qr_sync_buttons()
            if not self.scan_value:
                txt, col = self._qr_status()
                self.scan_status_lbl.setText(txt)
                self.scan_status_lbl.setStyleSheet(
                    f"color: {col}; font-weight: bold;")
                self.scan_value_lbl.setText("—")
                return
        if not self.scan_value:
            self.scan_status_lbl.setText("Waiting for the barcode")
            self.scan_status_lbl.setStyleSheet(f"color: {C_WARN};"
                                               " font-weight: bold;")
            self.scan_value_lbl.setText("—")
            return
        self.scan_value_lbl.setText(
            wrap_anywhere(self.scan_value) + f"   ({self.scan_time})")
        if self.scanner_cfg.get("send_to_client", True):
            if self.scan_sent:
                self.scan_status_lbl.setText(
                    "Scanned")
                self.scan_status_lbl.setStyleSheet(f"color: {C_OK};"
                                                   " font-weight: bold;")
            else:
                self.scan_status_lbl.setText(
                    "Scanned - not sent to the machine")
                self.scan_status_lbl.setStyleSheet(f"color: {C_OK};"
                                                   " font-weight: bold;")
        else:
            self.scan_status_lbl.setText("Scanned - you can test the part")
            self.scan_status_lbl.setStyleSheet(f"color: {C_OK};"
                                               " font-weight: bold;")

    def scanner_gate(self):
        """(allowed, reason). Scanning is mandatory before detection, but a
        failed/pending SEND does not block — scenes can run even when no
        client is connected (barcode is kept and can be resent)."""
        sc = self.scanner_cfg
        if not sc.get("enabled"):
            return self.mes_gate()
        if not self.scan_value:
            if self.qr_scan_active:
                if not self.qr_master:
                    return False, ("camera QR scanning is selected but the "
                                   "model has no master QR — add one in a "
                                   "scene (5. QR Scanner)")
                return False, ("scan the QR first — press  SCAN QR (F2); "
                               "the scan step runs before the scenes")
            return False, ("scan the barcode first — press SCAN (F2); "
                           "the scanner step runs before the scenes")
        return self.mes_gate()

    def _end_cycle(self, all_ok):
        """Called when EVERY scene of the model has been run once."""
        scenes = dict(self.cycle_scene_results)
        self.cycle_scene_results = {}
        self._cr_clear()  # end of cycle: next part
        serial = self.scan_value
        validation = self.validation_mode
        self._archive_cycle(all_ok, serial, validation)
        # overall CYCLE result: on the UI and in a popup
        self._set_cycle_result(all_ok, ("validation part - not sent to MES"
                                        if validation else ""))
        self._popup_cycle_result(all_ok, scenes, serial, validation)
        if validation:
            self.log(f"[validation] cycle {'OK' if all_ok else 'NG'} for "
                     f"'{serial}' — NOT sent to MES")
            self.app.comm_log.add("EVT", f"VALIDATION cycle '{serial}' "
                                         f"{'OK' if all_ok else 'NG'} — not "
                                         "sent to MES")
            self._validation_store()
            self._mes_finished("skipped")
            self._start_next_cycle()
            return
        # MES first: the next unit may only be scanned once this one has been
        # reported.  _mes_submit_cycle() calls _start_next_cycle() when the
        # upload finishes (pass or fail).
        if self.mes_active and self._mes_submit_cycle(serial,
                                                                  all_ok):
            self.log("[scanner] cycle complete — waiting for MES…")
            return
        self._mes_finished("skipped")
        if self.scan_active:
            self.log("[scanner] cycle complete — scan next barcode")
        self._start_next_cycle()

    # ------------------------------------------------------------------
    def reload_models(self):
        if self.parent_btn_lay is not None:
            clear_layout(self.parent_btn_lay)
        self._roi_cache = {}
        self._children_cache = {}
        self.compare_targets = []        # filled scene by scene
        parents = self.app.heads.list_parents(self.head)
        if not parents and self.parent_btn_lay is not None:
            e = QLabel("No scenes yet.\nPress Add Scene")
            e.setStyleSheet("color: #666; font-size: 10pt;")
            e.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.parent_btn_lay.addWidget(e)
        for p in parents:
            if self.parent_btn_lay is not None:
                n = len(self.parent_store.list_children(p))
                self.parent_btn_lay.addWidget(styled_btn(
                    self.parent_btn_frame, f"{p}   ({n} area)",
                    lambda pp=p: self.execute(("parent", pp), "MANUAL")))
            try:
                cm = self.parent_store.get_child_manager(p)
                regs, loaded = [], []
                # regions are stored in scene-picture pixels; the live view
                # is the camera picture, so map them back (scene scale)
                k = 1.0 / get_scene_scale(self.parent_store, p)
                # read once here: the run then finds them in memory
                for cname, d in cached_children(self.parent_store, p):
                    if d:
                        regs.append((cname, tuple(v * k for v in d["reg"])))
                        loaded.append((cname, d))
                        self.compare_targets.append(
                            (f"{p}  /  {cname}", p, cname))
                self._roi_cache[p] = regs
                self._children_cache[p] = loaded
                if loaded:               # the whole picture of the scene
                    self.compare_targets.insert(
                        len(self.compare_targets) - len(loaded),
                        (f"{p}  /  WHOLE VIEW", p, None))
            except Exception:
                pass
        self.compare_sel.clear()
        self.compare_sel.addItems([t[0] for t in self.compare_targets])
        if self.compare_targets:
            self.compare_sel.setCurrentIndex(0)
        self._warm_ai()

    def _warm_ai(self):
        """Build the AI detectors in the background when the model opens, so
        the first part is not slowed by it (calibrated ones take seconds)."""
        jobs = []
        for p, loaded in self._children_cache.items():
            cm = self.parent_store.get_child_manager(p)
            for cname, d in loaded:
                if d["config"].get("method") in (METHOD_AI, METHOD_AIP,
                                                 "part_train", "color_blob",
                                                 METHOD_OCR,  # OCR
                                                 METHOD_CLS, METHOD_DD):  # CLS, DD
                    jobs.append((d, f"{self.head}/{p}/{cname}",
                                 os.path.dirname(cm._paths(cname)["config"])))
        if not jobs:
            return

        def warm_pt(d, adir):
            """Load the Part Train model and run it once (the first run of
            a deep-learning model is slow: loading, GPU / runtime set-up)."""
            from part_train import infer as _pti
            if not _pti.is_trained(adir):
                return False
            _pti.get_runner(adir)
            reg = d.get("region")
            if reg is not None and getattr(reg, "size", 0):
                _pti.detect(reg, d["config"], adir)
            return True

        def work():
            n, t0 = 0, time.time()
            for d, key, adir in jobs:
                if not self._alive:
                    return
                try:
                    if d["config"].get("method") == METHOD_DD:  # DD
                        n += bool(defect_area and defect_area.warm(d, adir))
                        continue
                    if d["config"].get("method") == METHOD_OCR:  # OCR
                        n += bool(ocr_area and ocr_area.warm(d))
                        continue
                    if d["config"].get("method") == "part_train":
                        n += bool(warm_pt(d, adir))
                        continue
                    n += bool(warm_area(d, key, adir))
                except Exception as e:
                    self.after(0, lambda e=e, key=key: self.log(
                        f"[AI] {key}: could not prepare - {e}"))
            if n:
                self.after(0, lambda: self.log(
                    f"[AI] {n} AI / trained area(s) ready "
                    f"({time.time() - t0:.1f} s)"))
        threading.Thread(target=work, daemon=True).start()

    def _master_whole(self):
        for p, loaded in self._children_cache.items():
            for cname, d in loaded:
                if d.get("frame") is not None:
                    img = scale_frame(d["frame"], 1.0 / get_scene_scale(
                        self.parent_store, p)).copy()
                    for pp, regs in self._roi_cache.items():
                        for cn, reg in regs:
                            x, y, w, h = [int(v) for v in reg]
                            cv2.rectangle(img, (x, y), (x + w, y + h),
                                          (255, 120, 0), 2)
                            cv2.putText(img, f"{pp}/{cn}",
                                        (x, max(14, y - 6)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                        (255, 120, 0), 1, cv2.LINE_AA)
                    return img
        return None

    # ------------------------------------------------------------------
    def _tick(self):
        if not self._alive:
            return
        # the live picture keeps running during a check (only the compare
        # view waits), so the screen never looks frozen
        if not self.busy or self.view == self.VIEW_LIVE:
            if self.view == self.VIEW_LIVE:
                seq, frame = cam_peek(self.app.camera)
                if frame is not None and seq == getattr(self, "_live_seq",
                                                        None):
                    return          # no new picture: nothing to redraw
                self._live_seq = seq
                if frame is not None:
                    disp = frame
                    # live view is clean: the saved regions are NOT drawn
                    # (set ui: show_regions_live: true in app_config.yaml
                    # to bring them back)
                    if self.app.app_config.data["ui"].get(
                            "show_regions_live", False):
                        disp = frame.copy()
                        for regs in self._roi_cache.values():
                            for _, reg in regs:
                                x, y, w, h = [int(v) for v in reg]
                                cv2.rectangle(disp, (x, y), (x + w, y + h),
                                              (255, 0, 0), 2)
                    self.canvas.show(disp)
                elif self.app.camera.error:
                    self._show_cam_error()
            elif self.view == self.VIEW_COMPARE:
                self._tick_compare()

    def _show_cam_error(self):
        self.canvas.show_message(self.app.camera.error)

    # ------------------------------------------------------------------
    def enter_compare(self):
        self._live_seq = None
        if not self.compare_targets or not self._children_cache:
            Message.info(self, "No master",
                                    "No saved areas yet — nothing to "
                                    "compare.")
            return
        self.view = self.VIEW_COMPARE
        self.result_ctl.setVisible(False)
        self._compare_ui(True)
        self.compare_view.fit()

    def set_compare_mode(self, mode):
        self.compare_mode = mode
        apply_btn_color(self.btn_side,
                        "#0ca678" if mode == "side" else "#44444e")
        apply_btn_color(self.btn_overlay,
                        "#0ca678" if mode == "overlay" else "#44444e")

    def _compare_ui(self, on):
        """Compare view on / off (instead of the normal picture)."""
        # (station_extras)
        cam = self.app.camera
        if on and not self._compare_on and hasattr(cam, "active_key"):
            self._compare_cam = cam.active_key()
        elif not on and self._compare_on:
            old, self._compare_cam = self._compare_cam, None
            if old and old[0] and cam.active_key() != old:
                cam.use(*old)            # the live camera as before
        self._compare_on = on
        self.compare_ctl.setVisible(on)
        self.compare_view.setVisible(on)
        self.canvas.setVisible(not on)
        self.zoom_bar.setVisible(not on)

    def _tick_compare(self):
        idx = self.compare_sel.currentIndex()
        if idx < 0 or idx >= len(self.compare_targets):
            return
        _label, p, c = self.compare_targets[idx]
        cv = self.compare_view
        # the scene may have its own camera / settings set
        cam = self.app.camera
        store = self.app.heads.camera_store(self.head)
        if store.has_cameras() and hasattr(cam, "active_key"):
            sc = store.scene(p)
            key = (sc["cam_id"], sc["profile"])
            if cam.active_key() != key and not cam.use(*key):
                cv.message(f"{store.cam_name(key[0])} of scene '{p}' "
                           "is not connected")
                return
        frame = cam.get_frame()
        if frame is None:
            if cam.error:
                cv.message(cam.error)
            return
        loaded = dict(self._children_cache.get(p, []))
        d = loaded.get(c) if c else next(
            (x for x in loaded.values() if x.get("frame") is not None),
            None)
        if d is None or d.get("frame") is None:
            return
        # same size and same place as in a test
        frame = scale_frame(frame, get_scene_scale(self.parent_store, p))
        a, b, warn = station_extras.compare_pair(
            d["frame"], frame, d["reg"] if c else None,
            () if c else [x["reg"] for x in loaded.values()])
        cv.show_pair(a, b, self.compare_mode == "overlay", warn)

    def _hold_result(self):
        """Show the result picture for a short time, then go back to the
        live camera by itself (ui: result_hold_s in app_config.yaml,
        0 = stay on the result until Live is pressed)."""
        self._view_gen = getattr(self, "_view_gen", 0) + 1
        gen = self._view_gen
        try:
            hold = float(self.app.app_config.data["ui"].get(
                "result_hold_s", 4))
        except (TypeError, ValueError):
            hold = 4.0
        if hold <= 0:
            return

        def back():
            if self._alive and gen == getattr(self, "_view_gen", 0) and \
                    self.view == self.VIEW_RESULT:
                self.back_to_live()
        QTimer.singleShot(int(hold * 1000), back)

    def back_to_live(self):
        self._view_gen = getattr(self, "_view_gen", 0) + 1
        self.view = self.VIEW_LIVE
        self._live_seq = None          # redraw the live picture now
        self.result_ctl.setVisible(False)
        self._compare_ui(False)
        self.canvas.fit()

    def show_last_result(self):
        """The picture of the last check again (stays until Live)."""
        img = self.result_views.get("result")
        if img is None:
            self.log("No result picture yet - test a part first")
            return
        self._view_gen = getattr(self, "_view_gen", 0) + 1
        self.result_key = "result"
        self.btn_pinmap.setText("Map")
        self.view = self.VIEW_RESULT
        self._compare_ui(False)
        self.result_ctl.setVisible(True)
        self.canvas.fit()
        self.canvas.show(img)

    def toggle_pinmap(self):
        self._view_gen = getattr(self, "_view_gen", 0) + 1   # stay here
        self.result_key = "pins" if self.result_key == "result" else "result"
        self.btn_pinmap.setText(
            "Result" if self.result_key == "pins" else "Map")
        img = self.result_views.get(self.result_key)
        if img is not None:
            self.canvas.show(img)

    def auto_balance(self):
        ok = self.app.camera.auto_balance()
        self.log("auto_balance " + ("done" if ok
                                    else "FAILED (camera not ready)"))

    def add_parent(self):
        got = ask_new_scene(self, self.app.heads, self.head)
        if not got:
            return
        name, src = got
        if self.app.heads.scene_exists(self.head, name):
            Message.info(self, "Exists",
                                    f"Scene '{name}' already exists.")
            return
        if src is not None:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                n = self.app.heads.copy_scene(src[0], src[1], self.head,
                                              name)
            except Exception as e:
                QApplication.restoreOverrideCursor()
                Message.error(self, "Scene not copied", str(e))
                return
            QApplication.restoreOverrideCursor()
            self.log(f"Scene '{name}' copied from {src[0]} / {src[1]} "
                     f"({n} area(s)) - change it as needed")
        self.app.show_build_parent(self.head, name)

    def edit_parent(self):
        """Open a saved scene: change its areas, templates, thresholds,
        regions, pin limits, or add / delete areas."""
        scenes = self.app.heads.list_parents(self.head)
        if not scenes:
            return
        if len(scenes) == 1:
            name = scenes[0]
        else:
            name, ok = QInputDialog.getItem(
                self, "Edit scene", "Which scene?", scenes, 0, False)
            if not ok or not name:
                return
        self.app.show_build_parent(self.head, name)

    def finish_head(self):
        structure = self.app.heads.structure(self.head)
        if not any(children for children in structure.values()):
            Message.warn(
                self, "Detection not finished",
                "The model needs at least one scene with at least one area "
                "before it can be finished.")
            return
        if Message.confirm(
                self, "Finish this model?",
                "The model is then ready for production.\n\nThe barcode "
                "scanner, MES and the machine communication can be set up "
                "after this step.",
                yes="Finish", no="Not yet"):
            self.app.heads.set_finished(self.head, True)
            self.app.show_head(self.head, announce=False)

    def open_comm(self):
        if not self.app.heads.is_finished(self.head):
            Message.info(
                self, "Finish detection first",
                "First finish the detection part completely and press "
                "'Finish Model'. Then the Communication builder unlocks.")
            return
        self.app.show_comm(self.head)

    # ------------------------------------------------------------------
    # EXECUTION (manual buttons AND client triggers land here)
    # ------------------------------------------------------------------
    def execute(self, scope, source):
        if self._ngr is not None:
            self.log(f"NG RECOVERY OPEN — ignored trigger {scope} from "
                     f"{source} (finish or skip the NG popup first)")
            self.app.comm_log.add("EVT", f"NG recovery open — trigger "
                                         f"{scope} ignored")
            self._ngr.raise_popup()
            return
        if self.busy:
            self.log(f"BUSY — ignored trigger {scope} from {source}")
            self.app.comm_log.add("EVT", f"BUSY — trigger {scope} ignored")
            return
        allowed, reason = self.scanner_gate()
        if not allowed:
            self.log(f"BLOCKED [{source}]: {reason}")
            self.app.comm_log.add("EVT", f"run {scope} BLOCKED - {reason}")
            if (source == "MANUAL" and not self.scan_value
                    and self.scan_active and not self.qr_scan_active):
                # only a missing scan - open the scan box and go again
                self.open_quick_scan()
                if self.scan_value and not self.mes_active:
                    self.execute(scope, source)
                return
            self._blocked_popup(reason)
            return
        if not self._cr_prepare(scope):
            return
        eth_ok, cam_ok = self.app.hardware_ok(self)   # popup if broken
        if not eth_ok:
            self.log("Warning: the network cable is not connected")
        frame = self.app.camera.get_frame()
        if frame is None:
            self.log(f"No camera frame — cannot run {scope} ({source})")
            if cam_ok:      # camera not reported broken, just no frame yet
                self.app.alert("camera", "CAMERA NOT CONNECTED",
                               "Reason: camera cable is out or the camera has no power.",
                               retry=self.app.camera.start)
            return
        if self.validation_mode:
            self._validation_notice("This run is NOT sent to MES.")
        if scope[0] == "head":
            plan = [(p, None) for p in self.app.heads.list_parents(self.head)]
        elif scope[0] == "parent":
            plan = [(scope[1], None)]
        else:
            plan = [(scope[1], {scope[2]})]
        if not plan:
            self.log("Nothing to run — model has no scenes.")
            return
        self.busy = True
        self.part_done = False
        dist_thr = self.get_dist_thr()
        name = "/".join(scope) if scope[0] != "head" else "MODEL (all scenes)"
        self.log(f"\n── RUN {name}  [{source}] · thr {dist_thr:g}px ──")
        threading.Thread(target=self._worker,
                         args=(scope, plan, frame, dist_thr, self._run_gen),
                         daemon=True).start()

    def _blocked_popup(self, reason):
        """Why nothing ran, in words an operator can act on."""
        if not self.scan_value and self.scan_active:
            if self.qr_scan_active:
                Message.warn(self, "READ THE QR CODE FIRST",
                             "Press SCAN QR CODE before testing the part.")
            else:
                Message.warn(self, "SCAN THE BARCODE FIRST",
                             "Scan the barcode on the part before testing "
                             "it.")
            return
        if self.mes_busy:
            Message.info(self, "PLEASE WAIT",
                         "The result of the last part is still being sent "
                         "to MES.", auto_ms=3000)
            return
        if self.mes_prev_state == "checking":
            Message.info(self, "PLEASE WAIT",
                         "This part is still being checked.", auto_ms=3000)
            return
        if self.mes_prev_state == "all_passed" and \
                self._passed_override != self.scan_value:
            Message.error(self, "ALREADY PASSED",
                          "This part already passed this station.")
            return
        if self.mes_prev_state == "fail":
            Message.error(self, "PREVIOUS STATION FAILED",
                          "Take this part off the station.")
            return
        if self.mes_prev_state == "error":
            Message.error(self, "MES NOT CONNECTED",
                          "Reason: network cable is out or the MES server "
                          "is off.")
            return
        Message.warn(self, "CANNOT TEST THIS PART", str(reason))

    # ------------------------------------------------------------------
    # PART RULES  (cycle_rules.py): barcode -> part, data shared between the
    # scenes of one part, every area judged with the rules of its scene
    # ------------------------------------------------------------------
    def _cr_clear(self):
        """New part: forget the barcode / part / results of the last one."""
        if CR_AVAILABLE:
            if getattr(self, "cycle", None) is None:
                self.cycle = cycle_rules.CycleData()
            else:
                self.cycle.clear()
        self._cr_scans, self._cr_used_qr = {}, {}

    def _cr_scene_dir(self, scene):
        return self.parent_store._parent_dir(scene)

    def _cr_prepare(self, scope):
        """UI thread, before the picture is taken: a scene whose barcode
        comes from the HANDHELD scanner asks for the scan now.  No scan
        (Esc / wait limit) is not a stop: the scene runs and its barcode
        result is NG."""
        self._cr_scans = {}
        if not CR_AVAILABLE or scope[0] not in ("head", "parent"):
            return True                 # an area run reads no barcode
        scenes = (self.app.heads.list_parents(self.head)
                  if scope[0] == "head" else [scope[1]])
        for scene in scenes:
            bc = cycle_rules.load_rules(self._cr_scene_dir(scene))["barcode"]
            if bc["source"] != "scanner":
                continue
            limit = bc["wait_s"] if bc["wait_limit"] else 0
            self.busy = True            # no second trigger while scanning
            try:
                code = QuickScanInput.ask(
                    self, prompt=f"SCAN BARCODE  -  scene {scene}",
                    sub=("scan the part label"
                         + (f"  (wait limit {limit:g} s)" if limit else
                            "  (Esc = cancel)")),
                    timeout_s=limit)
            finally:
                self.busy = False
                self.setFocus(Qt.FocusReason.OtherFocusReason)
            code = str(code or "").strip() or None
            self._cr_scans[scene] = code
            if code is None:
                self.log(f"[barcode] {scene}: no barcode scanned"
                         + (" within the wait limit" if limit else ""))
        return True

    def _cr_barcode_step(self, scene, child_filter, results, logs):
        """Worker thread: read the barcode of a barcode scene, map it to a
        part name and keep it in the cycle data (result 'QR:barcode')."""
        cyc = getattr(self, "cycle", None)
        if cyc is None or child_filter is not None:
            return
        self._cr_used_qr.pop(scene, None)
        try:
            rules = cycle_rules.load_rules(self._cr_scene_dir(scene))
            src = rules["barcode"]["source"]
            if src == "none":
                return
            code, how = None, ""
            if src == "serial":
                code = self.scan_value or None
                how = "part serial" if code else "no part serial scanned"
            elif src == "scanner":
                code = self._cr_scans.get(scene)
                how = "handheld scanner" if code else "nothing scanned"
            else:                                    # camera
                qc = self.app.app_config.data["qr"]
                q = next((x for x in self.app.heads.qr_scanners_for_scene(
                    self.head, scene) if not x["master"]), None)
                if q is not None:          # its region; not read twice
                    self._cr_used_qr[scene] = q["id"]
                res = QrReader().read_stream(
                    self.app.camera.qr_source(),
                    QrRules.from_dict(q) if q else QrRules(),
                    q.get("roi_norm") if q else None,
                    timeout_s=float(qc.get("scene_timeout_s", 3.0)),
                    min_agree=int(qc.get("min_agree", 2)))
                code = res.value if res.ok else None
                how = "camera" if res.ok else f"camera: {res.reason}"
            table = cycle_rules.load_map(self.app.heads._head_dir(self.head))
            ok, part, text = cycle_rules.judge_barcode(code, table)
            if code is None:
                text = f"no barcode ({how})"
        except Exception as e:                       # noqa: BLE001
            code, part, ok = None, None, False
            text = f"barcode read error: {e}"
        cyc.set_barcode(scene, code, part, text)
        entry = {"detected": 1 if code else 0, "master": 1, "ok": bool(ok),
                 "pins": {}, "qr": code or "", "reason": text,
                 "part": part}
        results.setdefault(scene, {})["QR:barcode"] = entry
        cyc.set_scene(scene, {"QR:barcode": entry}, bool(ok))
        logs.append(f"[{scene}] barcode: {text}")
        logs.append(f" {'QR:barcode':<12} {'OK ' if ok else 'NG '} "
                    + (f"part {part}" if part else text))

    def _cr_barcode_box(self, scene, results, frame_w, child_boxes,
                        scene_parts):
        """The barcode result as a box on the result picture."""
        b = (results.get(scene) or {}).get("QR:barcode")
        if b is None:
            return False
        txt = (f"BARCODE {'OK' if b['ok'] else 'NG'}  "
               + (f"part {b['part']}" if b.get("part")
                  else str(b.get("reason", "")))[:60])
        box = (8, 8, max(80, min(frame_w - 16, 640)), 56, txt, bool(b["ok"]))
        child_boxes.append(box)
        scene_parts.setdefault(scene, {"pastes": [], "pins": [],
                                       "boxes": []})["boxes"].append(box)
        return True

    def _cr_judge(self, scene, found, logs):
        """Worker thread: {area: judgement} with the scene's part rules,
        {} when the scene has none (every area judged as before)."""
        cyc = getattr(self, "cycle", None)
        if cyc is None:
            return {}
        try:
            rules = cycle_rules.load_rules(self._cr_scene_dir(scene))
            if not cycle_rules.rules_active(rules):
                return {}
            logs.append(f"[{scene}] part rules: {cyc.describe()}")
            return cycle_rules.judge_areas(rules, scene, found, cyc)
        except Exception as e:                       # noqa: BLE001
            logs.append(f"[{scene}] part rules ERROR: {e} - every area NG")
            return {a: {"ok": False, "own_ok": False, "rule": True,
                        "why": [f"part rules error: {e}"]} for a in found}

    def _cr_store_scene(self, scene, found, results):
        """Worker thread: the judged results of this scene go into the cycle
        data, so a later scene can use them (scene.area.ok ...)."""
        cyc = getattr(self, "cycle", None)
        if cyc is None:
            return
        res = results.get(scene) or {}
        data = {}
        for a, r in res.items():
            base = found.get(a) if isinstance(found, dict) else None
            data[a] = dict(base, ok=r.get("ok")) if base else r
        cyc.set_scene(scene, data,
                      bool(res) and all(r.get("ok") for r in res.values()))

    def _run_group(self, plan, frame, dist_thr, logs, results, gen=None,
                   geo=None):
        """Run the scenes of `plan` on one camera picture.

        Each scene works on its own resized copy of the picture (scene
        scale); every position is mapped back to the camera picture for the
        result view.  Areas may sit inside an object of another area.
        geo (dict, optional): filled with where each area was looked for -
        {(scene, area): {frame, scale, origin, roi, reg}} - so the NG
        recovery can cut the master / template from that same picture."""
        frame_h, frame_w = frame.shape[:2]
        out_frame = frame.copy()
        proc = np.ones_like(frame)
        child_boxes = []
        pin_overlays = []
        # the same drawing again, per scene: {scene: {pastes, pins, boxes}}
        # -> one result picture per scene (MES gets one raw + one result
        #    picture for every scene)
        scene_parts = {}
        any_output = False
        stop = (lambda: gen is not None and gen != self._run_gen)
        for parent_name, child_filter in plan:
            if stop():
                break
            self._cr_barcode_step(parent_name, child_filter, results, logs)
            any_output = self._cr_barcode_box(
                parent_name, results, frame_w, child_boxes,
                scene_parts) or any_output
            t_load = time.time()
            children_data = cached_children(self.parent_store, parent_name)
            t_load = time.time() - t_load
            if not children_data or (child_filter is not None and not any(
                    n in child_filter for n, _ in children_data)):
                if "QR:barcode" not in results.get(parent_name, {}):
                    logs.append(f"[{parent_name}] no loadable areas.")
                continue
            results.setdefault(parent_name, {})   # keeps QR:barcode
            sp = scene_parts.setdefault(parent_name,
                                        {"pastes": [], "pins": [],
                                         "boxes": []})
            sc = get_scene_scale(self.parent_store, parent_name)
            k = 1.0 / sc                      # scene px -> camera picture px
            sframe = scale_frame(frame, sc)
            if sc != 1.0:
                logs.append(f"[{parent_name}] picture size {sc:g}x")
            cmgr = self.parent_store.get_child_manager(parent_name)
            t_det = time.time()
            if ocr_area is not None:      # OCR: {barcode} {part} {serial}
                ocr_area.context_from(getattr(self, "cycle", None),
                                      self.scan_value)
            found = run_areas(sframe, children_data, dist_thr, analyze_pins,
                              only=child_filter,
                              key_prefix=f"{self.head}/{parent_name}",
                              stop=stop,
                              area_dir=lambda n, m=cmgr: os.path.dirname(
                                  m._paths(n)["config"]))
            t_det = time.time() - t_det
            logs.append(f"[{parent_name}] time: detection "
                        f"{1000 * t_det:.0f} ms"
                        + (f", reading the areas {1000 * t_load:.0f} ms"
                           if t_load > 0.02 else ""))
            # areas against each other (picture pixels) - whole scene only
            srel = get_scene_relation(self.parent_store, parent_name)
            if srel["enabled"] and child_filter is None and not stop():
                sm = scene_relation(found, srel["ref"], srel["limit"])
                if sm["no_ref"]:
                    logs.append(f"[{parent_name}] relation between areas: "
                                "no reference for "
                                + ", ".join(sm["no_ref"])
                                + " - open the scene and press Set "
                                "Reference")
                if sm["pairs"]:
                    logs.append(
                        f"[{parent_name}] relation between areas: "
                        f"{'OK' if not sm['out'] else 'NG'}  worst "
                        f"{sm['max_err']:.1f}px (limit {sm['limit']:g}px, "
                        f"{sm['objects']} objects)"
                        + ("   out: " + ", ".join(
                            f"{a}#{k} {e:.0f}px" for a, k, e in sm["out"])
                           if sm["out"] else ""))
            if not srel["enabled"]:
                # one object "against each other" and no check between
                # areas: nothing to compare with -> its master place counts
                for r in found.values():
                    if r.get("alone") and not r["alone"][0]:
                        r["ok"], r["pins"], r["summ"] = r["alone"]
            # after the check between areas, so a rule cannot cancel its NG
            judged = self._cr_judge(parent_name, found, logs)
            for child_name, r in found.items():
                if child_filter is not None and child_name not in child_filter:
                    continue                 # a parent run only to locate
                cfg = dict(children_data)[child_name]["config"]
                if geo is not None:
                    geo[(parent_name, child_name)] = {
                        "frame": frame, "scale": sc,
                        "origin": r.get("origin"), "roi": r.get("roi"),
                        "reg": dict(children_data)[child_name]["reg"],
                        # why it is OK / NG (NG recovery explains it)
                        "diag": {"skipped": r.get("skipped"),
                                 "inside": r.get("inside"),
                                 "summ": r.get("summ"),
                                 "area_thr": r.get("area_thr"),
                                 "position_check": r.get("position_check"),
                                 "scene_rel": r.get("scene_rel"),
                                 "master_n": r.get("master_n"),
                                 "detected": len(r.get("matches") or [])}}
                    if r.get("method") in (METHOD_OCR, METHOD_CLS, METHOD_DD):  # no pins
                        geo[(parent_name, child_name)]["diag"] = None
                tag = {METHOD_AI: " [AI]", METHOD_AIP: " [AI trained]"}.get(
                    r.get("method"), "")
                if r.get("cls"):                  # CLS: name + likeness
                    tag += "  " + classify_area.short_text(r["cls"])
                    if r["cls"]["why"]:
                        logs.append(f" {child_name:<12} CLASS NG: "
                                    + "; ".join(r["cls"]["why"]))
                if r.get("dd"):                   # DD: score in the log
                    tag += "  " + defect_area.short_text(r["dd"])
                    if r["dd"]["why"]:
                        logs.append(f" {child_name:<12} DEFECT NG: "
                                    + "; ".join(r["dd"]["why"]))
                if r.get("ocr"):                  # OCR: text in the log
                    tag += "  " + ocr_area.short_text(r["ocr"])
                    if r["ocr"]["why"]:
                        logs.append(f" {child_name:<12} OCR NG: "
                                    + "; ".join(r["ocr"]["why"]))
                if r.get("skipped"):
                    logs.append(f" {child_name:<12} NG  SKIPPED: "
                                f"{r['skipped']}")
                    results[parent_name][child_name] = {
                        "detected": 0, "master": r.get("master_n", 0),
                        "ok": False, "reason": r["skipped"]}
                    if r.get("roi"):
                        x0, y0, x1, y1 = [int(round(v * k))
                                          for v in r["roi"]]
                        child_boxes.append((x0, y0, x1 - x0, y1 - y0,
                                            f"{child_name} NG", False))
                        sp["boxes"].append(child_boxes[-1])
                        any_output = True
                    continue
                matches, output, mask = r["matches"], r["output"], r["mask"]
                ok, pins, summ = r["ok"], r["pins"], r["summ"]
                jd = judged.get(child_name)   # part rule of this area
                if jd is not None and jd.get("rule"):
                    ok = bool(jd["ok"])
                    tag += (f"  [part rule {'OK' if ok else 'NG'}"
                            + (": " + "; ".join(jd["why"])
                               if jd["why"] else "") + "]")
                if (summ or {}).get("pt_rule"):      # Part Train OK/NG rule
                    tag += "  " + summ["pt_rule"].get("short", "")
                    if not summ["pt_rule"].get("ok", True):
                        logs.append(f" {child_name:<12} rule NG: "
                                    + "; ".join(summ["pt_rule"]["text"]))
                area_thr = r["area_thr"]
                x0, y0, x1, y1 = r["roi"]
                ox, oy = r["origin"]
                master_n = summ["total"] if summ["total"] else \
                    len(cfg.get("matches", []))
                # where each object is, in camera-picture pixels
                objects = []
                for m in matches:
                    (ax, ay), (bx, by) = m["top_left"], m["bottom_right"]
                    objects.append({
                        "center": [round((ox + (ax + bx) / 2.0) * k, 1),
                                   round((oy + (ay + by) / 2.0) * k, 1)],
                        "score": round(float(m["score"]), 3),
                        "angle": round(float(m.get("angle", 0.0)), 1)})
                results[parent_name][child_name] = {
                    "detected": len(matches), "master": master_n,
                    "ok": ok, "pins": summ, "objects": objects,
                    "image_scale": sc, "method": r.get("method", "normal")}
                if r.get("cls"):                  # CLS
                    results[parent_name][child_name]["cls"] = dict(r["cls"])
                    if not r["cls"]["ok"]:
                        results[parent_name][child_name]["reason"] = \
                            "; ".join(r["cls"]["why"])
                if r.get("dd"):                   # DD
                    results[parent_name][child_name]["dd"] = dict(r["dd"])
                    if not r["dd"]["ok"]:
                        results[parent_name][child_name]["reason"] = \
                            "; ".join(r["dd"]["why"])
                if r.get("ocr"):                  # OCR: text + client message
                    results[parent_name][child_name]["ocr"] = dict(r["ocr"])
                    if not r["ocr"]["ok"]:
                        results[parent_name][child_name]["reason"] = \
                            "; ".join(r["ocr"]["why"])
                if jd is not None and jd.get("rule"):
                    results[parent_name][child_name]["rule"] = {
                        "ok": ok, "why": jd["why"],
                        "part": self.cycle.part}
                    if not ok:
                        results[parent_name][child_name]["reason"] = \
                            "; ".join(jd["why"])
                where = ""
                if r.get("inside"):
                    where = (f"   in {r['inside'][0]}#{r['inside'][1]} "
                             f"(moved {r['shift'][0]:+.0f},"
                             f"{r['shift'][1]:+.0f})")
                pmode = r.get("position_check", POS_FIXED)
                if summ.get("relation"):          # judged against each other
                    lim_txt = (f"relation limit {summ.get('limit', 0):g}px, "
                               f"worst {summ['max_dist']:.1f}px")
                elif summ.get("rel"):             # both checks
                    lim_txt = (f"limit {area_thr:g}px + relation "
                               f"{summ['rel'].get('limit', 0):g}px, worst "
                               f"{summ['rel']['max_dist']:.1f}px")
                else:
                    lim_txt = f"limit {area_thr:g}px"
                if sc != 1.0 and summ["total"]:
                    lim_txt += (f"; worst {summ['max_dist'] * k:.0f} "
                                "camera px")
                if r.get("scene_rel"):
                    where = f"   NG between areas:{r['scene_rel']}"
                if summ["total"]:
                    line = (f" {child_name:<12} "
                            f"{'OK ' if ok else 'NG '}"
                            f" {summ['in_range']}/{summ['total']} pins ok"
                            f" ({lim_txt}){tag}"
                            f"   shift {summ['mean_dx']:+.0f},"
                            f"{summ['mean_dy']:+.0f} px{where}")
                    n_shift = sum(1 for p in pins
                                  if p["paired"] and not p["in_range"])
                    n_miss = sum(1 for p in pins if not p["paired"])
                    if n_shift and summ.get("relation"):
                        line += (f"   {n_shift} out of place to the "
                                 "others")
                    elif n_shift:
                        line += (f"   {n_shift} too far "
                                 f"(max {summ['max_dist']:.0f} px)")
                    if n_miss:
                        miss_ids = ",".join(str(i + 1)
                                            for i, p in enumerate(pins)
                                            if not p["paired"])
                        line += f"   missing #{miss_ids}"
                    logs.append(line)
                else:
                    logs.append(f" {child_name:<12} "
                                f"{'OK ' if ok else 'NG '}"
                                + ("" if r.get("ocr") or r.get("cls") or r.get("dd") else
                                   f" {len(matches)} found "
                                   "(no master pins)")
                                + f"{tag}{where}")
                # paste the drawn region back at camera-picture size
                X0, Y0 = int(round(x0 * k)), int(round(y0 * k))
                X1 = min(frame_w, int(round(x1 * k)))
                Y1 = min(frame_h, int(round(y1 * k)))
                if X1 > X0 and Y1 > Y0:
                    if sc != 1.0:
                        output = cv2.resize(output, (X1 - X0, Y1 - Y0))
                    oh = min(output.shape[0], Y1 - Y0)
                    ow = min(output.shape[1], X1 - X0)
                    out_frame[Y0:Y0 + oh, X0:X0 + ow] = output[:oh, :ow]
                    sp["pastes"].append((X0, Y0, output[:oh, :ow]))
                    if mask is not None:
                        mh = min(mask.shape[0], y1 - y0)
                        mw = min(mask.shape[1], x1 - x0)
                        mk = mask[:mh, :mw]
                        if sc != 1.0 and mh > 0 and mw > 0:
                            mk = cv2.resize(mk, (max(1, int(round(mw * k))),
                                                 max(1, int(round(mh * k)))))
                        mh = min(mk.shape[0], frame_h - Y0)
                        mw = min(mk.shape[1], frame_w - X0)
                        proc[Y0:Y0 + mh, X0:X0 + mw] = mk[:mh, :mw]
                if summ["total"]:
                    # the worst object, in camera pixels
                    w_ = max([p["dist"] for p in pins
                              if p["dist"] is not None] or [0.0])
                    shift_txt = f"  max {w_ * k:.0f}px"
                    if r.get("scene_rel_px"):
                        shift_txt += (f"  to other areas "
                                      f"{r['scene_rel_px'] * k:.0f}px")
                    count_txt = f"{summ['in_range']}/{summ['total']}"
                else:
                    shift_txt = ""
                    count_txt = f"{len(matches)}/{master_n}"
                child_boxes.append(
                    (X0, Y0, X1 - X0, Y1 - Y0,
                     ocr_area.box_label(child_name, dict(r["ocr"], ok=ok))
                     if r.get("ocr") else              # OCR
                     classify_area.box_label(child_name,
                                             dict(r["cls"], ok=ok))
                     if r.get("cls") else              # CLS
                     defect_area.box_label(child_name, dict(r["dd"], ok=ok))
                     if r.get("dd") else               # DD
                     f"{child_name} {'OK' if ok else 'NG'} "
                     f"{count_txt}{shift_txt}", ok))
                sp["boxes"].append(child_boxes[-1])
                if summ.get("relation"):
                    # show where each object should be NOW: its master
                    # place moved by the shift of the whole group
                    sx, sy = summ["shift"]
                    pins = [dict(p, master=p.get("expect") or
                                 (p["master"][0] + sx, p["master"][1] + sy))
                            for p in pins]
                if sc != 1.0:               # pin positions -> camera picture
                    pins = [dict(p, master=(p["master"][0] * k,
                                            p["master"][1] * k),
                                 dist=(None if p["dist"] is None
                                       else p["dist"] * k),
                                 dx=(None if p.get("dx") is None
                                     else p["dx"] * k),
                                 dy=(None if p.get("dy") is None
                                     else p["dy"] * k),
                                 current=(None if p["current"] is None else
                                          (p["current"][0] * k,
                                           p["current"][1] * k)))
                            for p in pins]
                pin_overlays.append((pins, ox * k, oy * k, area_thr))
                sp["pins"].append(pin_overlays[-1])
                any_output = True

            # camera QR scanners of this scene (full-scene / model runs)
            if self.qr_camera and child_filter is None:
                n0 = len(child_boxes)
                if self._qr_scene_checks(parent_name, frame_w, frame_h,
                                         results, child_boxes, logs):
                    any_output = True
                sp["boxes"].extend(child_boxes[n0:])
            self._cr_store_scene(parent_name, found, results)

        return {"frame": frame, "out_frame": out_frame, "proc": proc,
                "child_boxes": child_boxes, "pin_overlays": pin_overlays,
                "scene_parts": scene_parts, "any_output": any_output}

    def _camera_groups(self, plan, frame, logs, drift_msgs):
        """Split the run by camera + settings set; one picture per group.
        Also compares the light with the reference of the first scene."""
        store = self.app.heads.camera_store(self.head)
        hub = self.app.camera
        groups, order = {}, []
        for item in plan:
            if store.has_cameras():
                sc = store.scene(item[0])
                key = (sc["cam_id"], sc["profile"])
            else:
                key = (None, "")
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(item)
        th = store.drift()
        out = []
        for key in order:
            if key[0] is None or key == hub.active_key():
                # a picture taken AFTER the trigger, never an older one
                f = hub.fresh() if hasattr(hub, "fresh") else None
                if f is None:
                    f = frame
            else:
                f = hub.capture(key[0], key[1])
                if f is None:
                    logs.append("[camera] no picture from "
                                f"{store.cam_name(key[0])} - using the "
                                "last one")
                    f = frame
            # one light reference per SCENE (the same for all its areas).
            # A scene without one gets it now, from this picture.
            if f is not None:
                now = None
                for scene in dict.fromkeys(pn for pn, _ in groups[key]):
                    ref = store.get_ref(scene)
                    if now is None:
                        now = image_stats(f)
                    if not ref:
                        self.after(0, lambda sc=scene, st=now:
                                   store.get_ref(sc) or store.set_ref(sc, st))
                        logs.append(f"[light] {scene}: no light reference "
                                    "yet - saved from this picture")
                        continue
                    if not th.get("enabled"):
                        continue
                    ch, bad = drift_check(ref, now, th)
                    logs.append(f"[light] {scene}: brightness "
                                f"{ch['brightness']:+.0f}%  contrast "
                                f"{ch['contrast']:+.0f}%  sharpness "
                                f"{ch['sharpness']:+.0f}%")
                    if bad:
                        drift_msgs.append((scene, bad))
            out.append((groups[key], f))
        return out

    def _show_drift(self, msgs):
        first, bad = msgs[0]
        text = "\n".join(bad[:3])
        if len(msgs) > 1:
            text += f"\n(and {len(msgs) - 1} more scene(s))"
        text += "\nCheck the lamp, the lens and the camera."
        self.app.comm_log.add("EVT", f"light changed in scene '{first}': "
                                     + " ".join(bad))
        Message.warn(self, "THE LIGHT HAS CHANGED", text)

    # ------------------------------------------------------------------
    # ONE inspection (worker thread) -> result record R
    # ------------------------------------------------------------------
    def _inspect(self, scope, plan, frame, dist_thr, gen=None):
        """Worker thread: run `plan` once on NEW camera pictures (taken after
        this call).  Returns R = {logs, results, views, run_summary,
        drift_msgs, geo, all_ok}.  Reports nothing - see _finish_run."""
        logs = []
        results = {}
        views = {}
        geo = {}
        run_summary = None
        drift_msgs = []
        try:
            t0 = time.time()
            groups = self._camera_groups(plan, frame, logs, drift_msgs)
            t_pic = time.time() - t0
            parts = [self._run_group(gp, gf, dist_thr, logs, results, gen,
                                     geo)
                     for gp, gf in groups]
            t_run = time.time() - t0 - t_pic
            for g in parts:
                if g["any_output"]:
                    for pins, ox, oy, athr in g["pin_overlays"]:
                        draw_pin_overlay(g["out_frame"], pins, ox, oy, athr)
                    for (bx, by, bw, bh, text, ok) in g["child_boxes"]:
                        label_box(g["out_frame"], bx, by, bw, bh, text, ok)
                        label_box(g["proc"], bx, by, bw, bh, text, ok)
                    g["ok"] = all(b[5] for b in g["child_boxes"])
            views["scenes"] = self._scene_views(parts, results)
            outs = [g for g in parts if g["any_output"]]
            if outs:
                # the picture shown: the first camera that failed, else
                # the first one
                g = next((x for x in outs if not x["ok"]), outs[0])
                out_frame, proc, frame = (g["out_frame"], g["proc"],
                                          g["frame"])
                all_ok = all(r["ok"] for pr in results.values()
                             for r in pr.values())
                n_ok = sum(1 for pr in results.values()
                           for r in pr.values() if r["ok"])
                n_all = sum(len(pr) for pr in results.values())
                title = ("MODEL" if scope[0] == "head"
                         else f"SCENE {scope[1]}" if scope[0] == "parent"
                         else f"AREA {scope[1]}/{scope[2]}")
                txt = (f"{title}  —  {'OK' if all_ok else 'NG'}   "
                       f"({n_ok}/{n_all} areas OK · pin thr {dist_thr:g}px)  "
                       + datetime.datetime.now().strftime("%H:%M:%S"))
                logs.append(f" RESULT       {'OK' if all_ok else 'NG'}"
                            f"   ({n_ok}/{n_all} areas ok)")
                logs.append(f" TIME         {1000 * (time.time() - t0):.0f}"
                            f" ms  (camera picture {1000 * t_pic:.0f} ms, "
                            f"scenes {1000 * t_run:.0f} ms)")
                views["result"] = np.vstack(
                    [banner(out_frame.shape[1], txt, all_ok), out_frame])
                views["pins"] = np.vstack(
                    [banner(proc.shape[1], txt + "   [PIN MAP]", all_ok),
                     proc])
                views["camera"] = frame.copy()      # full view, no overlays
                run_summary = (all_ok, f"{title}  ·  {n_ok}/{n_all} areas ok"
                                       f"  ·  thr {dist_thr:g}px")
        except Exception:
            logs.append("ERROR:\n" + traceback.format_exc())
        return {"logs": logs, "results": results, "views": views,
                "run_summary": run_summary, "drift_msgs": drift_msgs,
                "geo": geo, "all_ok": ngr.overall_ok(results)}

    @staticmethod
    def _scene_views(parts, results):
        """One RAW picture (the camera picture, nothing drawn) and one RESULT
        picture (only this scene's boxes / labels) per scene."""
        out = {}
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        for g in parts:
            for scene, sp in (g.get("scene_parts") or {}).items():
                if g["frame"] is None:
                    continue
                img = g["frame"].copy()
                H, W = img.shape[:2]
                for X0, Y0, crop in sp["pastes"]:
                    h = min(crop.shape[0], H - Y0)
                    w = min(crop.shape[1], W - X0)
                    if h > 0 and w > 0:
                        img[Y0:Y0 + h, X0:X0 + w] = crop[:h, :w]
                for pins, ox, oy, athr in sp["pins"]:
                    draw_pin_overlay(img, pins, ox, oy, athr)
                for (bx, by, bw, bh, text, ok) in sp["boxes"]:
                    label_box(img, bx, by, bw, bh, text, ok)
                areas = results.get(scene) or {}
                ok = bool(areas) and all(r.get("ok") for r in areas.values())
                n_ok = sum(1 for r in areas.values() if r.get("ok"))
                txt = (f"SCENE {scene}  —  {'OK' if ok else 'NG'}   "
                       f"({n_ok}/{len(areas)} areas OK)  {stamp}")
                out[scene] = {"raw": g["frame"],
                              "proc": np.vstack([banner(W, txt, ok), img]),
                              "ok": ok}
        return out

    def _ngr_settings(self):
        """NG recovery settings of this model (see ng_recovery.py)."""
        try:
            return ngr.get_settings(self.app.heads, self.head)
        except Exception:
            return dict(ngr.DEFAULT_SETTINGS)

    def _worker(self, scope, plan, frame, dist_thr, gen=None):
        R = self._inspect(scope, plan, frame, dist_thr, gen)
        stopped = gen is not None and gen != self._run_gen
        # AUTOMATIC NG RECHECK: an NG run is inspected once more, on a new
        # picture.  Only the second result counts (counters, PLC, MES).
        if (R["results"] and not R["all_ok"] and not stopped
                and self._ngr_settings()["auto_recheck"]):
            first = R
            n_ng = len(ngr.ng_areas(first["results"]))
            R2 = self._inspect(scope, plan, frame, dist_thr, gen)
            if R2["results"]:
                R2["logs"] = (first["logs"]
                              + [f" NG ({n_ng} area(s)) — automatic recheck "
                                 "on a new picture"]
                              + R2["logs"]
                              + [" RECHECK      "
                                 + ("OK — the first NG is not counted"
                                    if R2["all_ok"] else "NG again")])
                if not R2["drift_msgs"]:
                    R2["drift_msgs"] = first["drift_msgs"]
                R = R2
            else:
                first["logs"].append(" RECHECK      failed - the first "
                                     "result is used")
            R["rechecked"] = True
        self.after(0, lambda: self._apply_run(scope, plan, R, gen))

    def _apply_run(self, scope, plan, R, gen):
        """UI thread: a run is done.  NG (twice) with the model's NG popup
        switched on -> the NG recovery opens FIRST and the result is
        reported when it closes.  Otherwise it is reported now, exactly as
        before."""
        if not self._alive:
            return
        if gen is not None and gen != self._run_gen:
            self.log("[run] result dropped - the run was stopped")
            return
        if (R["results"] and not R["all_ok"] and self._ngr is None
                and self._ngr_settings()["popup_enabled"]):
            try:
                flow = NgRecoveryFlow(
                    self, scope, plan, R, gen,
                    on_done=lambda Rf: self._finish_run(scope, plan, Rf))
                if flow.fixable():
                    self._ngr = flow           # the part is not finished:
                    for m in R["logs"]:        # the station stays busy
                        self.log(m)
                    R["logs_shown"] = True
                    if R["run_summary"] is not None:
                        self.set_big_status(R["run_summary"][0],
                                            R["run_summary"][1])
                    self._show_result_views(R["views"], hold=False)
                    flow.start()
                    return
            except Exception:
                self._ngr = None
                self.log("NG recovery could not open:\n"
                         + traceback.format_exc())
        self._finish_run(scope, plan, R)

    def _show_result_views(self, views, hold=True):
        if not views:
            return
        self.result_views = views
        self.result_key = "result"
        self.btn_pinmap.setText("Map")
        self.view = self.VIEW_RESULT
        self._compare_ui(False)
        self.result_ctl.setVisible(True)
        self.canvas.fit()
        self.canvas.show(views["result"])
        if hold:
            self._hold_result()
        else:
            self._view_gen = getattr(self, "_view_gen", 0) + 1

    def _finish_run(self, scope, plan, R):
        """UI thread: report one finished run (the final result) - log,
        picture, counters, PLC / client, MES, cycle.  Unchanged behaviour;
        only reached later when the NG recovery was open."""
        self._ngr = None
        if not self._alive:
            return
        # free the station first: nothing below may leave it "busy"
        self.busy = False
        try:
            self._report_run(scope, plan, R)
        except Exception:
            self.log("ERROR after the run:\n" + traceback.format_exc())
            self.back_to_live()

    def _report_run(self, scope, plan, R):
        logs, results, views = R["logs"], R["results"], R["views"]
        run_summary, drift_msgs = R["run_summary"], R["drift_msgs"]
        full_scenes = [p for p, f in plan if f is None]
        if not R.get("logs_shown"):
            for m in logs:
                self.log(m)
        for m in R.get("extra_logs", []):
            self.log(m)
        if drift_msgs:
            QTimer.singleShot(0, lambda: self._alive
                              and self._show_drift(drift_msgs))
        if run_summary is not None:
            self.set_big_status(run_summary[0], run_summary[1])
        if views:
            self._show_result_views(views)
        if results:
            self._mes_collect(scope, logs, views, results)
            if not self.validation_mode:
                self.app.heads.add_result_counts(self.head, scope,
                                                 results)
            self._track_areas(results)
            if R.get("rechecked"):            # dashboard: second checks
                saved = bool(R.get("all_ok"))
                self.cycle_rechecks[0 if saved else 1] += 1
                if not self.validation_mode:
                    self.app.heads.add_extra_count(
                        self.head, "recheck",
                        "saved" if saved else "still_ng")
            # --- cycle tracking: mark each FULLY-run scene, and when
            #     every scene of the model has been run -> one cycle
            for scene in full_scenes:
                if scene in results and results[scene]:
                    self.cycle_scene_results[scene] = all(
                        r["ok"] for r in results[scene].values())
            all_scenes = set(self.app.heads.list_parents(self.head))
            cycle_done = bool(all_scenes) and all_scenes <= set(
                self.cycle_scene_results)
            # the LAST scene of the part: when the part goes to MES, its
            # result is sent to the machine only after the MES upload
            # (_mes_finished).  Otherwise it is sent now, as always.
            if cycle_done and self._mes_will_upload():
                self._pending_send = (scope, results)
                self.log("[MES] last scene done — its result goes to the "
                         "machine after the MES upload")
            else:
                self._send_results(scope, results, final=cycle_done)
            if cycle_done:
                cycle_ok = all(self.cycle_scene_results[s]
                               for s in all_scenes)
                if not self.validation_mode:
                    self.app.heads.add_cycle_count(self.head, cycle_ok)
                self.log(f" CYCLE COMPLETE — "
                         f"{'OK' if cycle_ok else 'NG'}  "
                         f"(all {len(all_scenes)} scene(s) run)")
                self.app.comm_log.add(
                    "EVT", f"cycle complete on model '{self.head}': "
                           f"{'OK' if cycle_ok else 'NG'}")
                self._end_cycle(cycle_ok)
                self.back_to_live()
            elif all_scenes:
                left = sorted(all_scenes
                              - set(self.cycle_scene_results))
                if left:
                    self.log(f" cycle progress: "
                             f"{len(self.cycle_scene_results)}"
                             f"/{len(all_scenes)} scenes — "
                             "left: " + ", ".join(left))
            self.refresh_counters()

    # ------------------------------------------------------------------
    # NG RECOVERY settings (MASTER mode only)
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # results to the machine (client)
    # ------------------------------------------------------------------
    def _ocr_send(self, items):
        """OCR text to the client (prefix + text), like the master QR."""
        for scene, area, msg in items:                  # OCR
            if self.app.engine.enabled:
                n = self.app.engine.send(msg, why=f"OCR {scene}/{area}")
                self.log(f"[OCR] {scene}/{area} -> client: '{msg}'"
                         + ("" if n else "  (no client connected)"))
            else:
                self.app.comm_log.add("EVT", f"OCR '{msg}' NOT sent "
                                             "(comm OFF)")
                self.log(f"[OCR] comm OFF - '{msg}' not sent")

    def _plc_results(self, results, mes_failed=False):
        try:
            self.app.plc.results(self.head, results, mes_failed)
        except Exception:                             # noqa: BLE001
            self.log("PLC results ERROR:\n" + traceback.format_exc())

    def _send_results(self, scope, results, final=False, plc=True):
        if plc:
            self._plc_results(results)
        msgs = {"before": [], "after": []}
        if ocr_area is not None:                      # OCR
            try:
                msgs = ocr_area.client_messages(results)
            except Exception:                         # noqa: BLE001
                self.log("OCR message ERROR:\n" + traceback.format_exc())
        self._ocr_send(msgs["before"])
        try:
            self.app.engine.send_results(self.comm_cfg, scope, results)
        except Exception:
            self.log("send_results ERROR:\n" + traceback.format_exc())
        self._ocr_send(msgs["after"])
        if final:
            # the part is finished for the machine: if it disconnects now,
            # that is normal (no 'machine disconnected' popup)
            self.part_done = True

    def _mes_will_upload(self):
        """True when the finished part will be uploaded to MES (then the
        last scene's result waits for the upload)."""
        return bool(self.mes_active and self.mes is not None
                    and not self.validation_mode and self.scan_value)

    def _mes_finished(self, outcome, msg=""):
        """The MES upload of the part is over: send the held result.
        outcome: 'sent' | 'failed' (MES answered, upload/report failed) |
        'offline' (MES not connected: send as if MES were not used) |
        'skipped' (nothing was uploaded)."""
        held, self._pending_send = self._pending_send, None
        if held is None:
            return
        scope, results = held
        self._plc_results(results, mes_failed=outcome == "failed")
        if outcome == "failed":
            sig = str(self.comm_cfg.data.get("events", {})
                      .get("MES_FAIL", "") or "").strip()
            if sig:
                self.app.engine.send(sig, why="MES upload failed")
                self.part_done = True
                self.log(f"[MES] upload failed — sent '{sig}' to the "
                         "machine instead of the result")
                self.app.comm_log.add("EVT", f"MES upload failed — sent "
                                             f"'{sig}' instead of the result")
                return
            self.log("[MES] upload failed and no 'MES upload failed' signal "
                     "is set (Communication > Machine messages) — the "
                     "result is sent as usual")
        elif outcome == "offline":
            self.log("[MES] not connected — the result is sent as usual")
        self._send_results(scope, results, final=True, plc=False)

    def open_ng_recovery_cfg(self):
        if not self.app.setup_open():
            pw = ask_password(self, "Master password",
                              "Only the master password changes the NG "
                              "recovery settings.")
            if pw is None:
                return
            if not self.app.is_master_password(pw):
                Message.error(self, "Wrong password",
                              "That is not the master password.")
                return
        NgRecoverySettingsDialog(self, self.app, self.head).exec()

# ============================================================================
# NG RECOVERY  (automatic recheck is in HeadScreen._worker; this is the popup)
#
#   NG twice + the model's popup switched on (NG Recovery button, MASTER
#   mode) -> NgRecoveryFlow.  The part is reported only when it closes:
#     * every NG area is listed with what its technique allows,
#     * each change: scan the ID badge -> password -> add -> (train) ->
#       the CURRENT part is inspected again on a new picture,
#     * AI Image Processing: Master first; Template only when the newly
#       trained master still cannot find the object,
#     * Report / Skip (or the first popup timing out) reports the latest
#       result through the normal path (counters, PLC, MES, cycle).
#   Every addition goes to models/heads/<model>/ng_recovery_log.csv and to
#   the detection log + communication log.
#   Training and every recheck run in a helper thread: the window, the live
#   view and the client link keep working.
# ============================================================================
class _NgWait(QDialog):
    """'Please wait' box shown while a helper thread trains / checks (it
    does not close by itself, unlike Message)."""

    def __init__(self, parent, headline, text):
        super().__init__(parent)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setModal(False)
        self.setMinimumWidth(520)
        _premium_dialog(self, C_BLUE)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(_band(headline, C_BLUE, pt=18))
        self.lbl = QLabel(text)
        self.lbl.setWordWrap(True)
        self.lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl.setStyleSheet(f"color: {C_TEXT}; font-size: 13pt;"
                               " padding: 18px;")
        lay.addWidget(self.lbl)
        self._t0 = time.time()
        self._text = text
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(500)

    def _tick(self):
        self.lbl.setText(f"{self._text}\n({int(time.time() - self._t0)} s)")

    def done_(self):
        self._timer.stop()
        self.close()

    def closeEvent(self, e):           # only the flow closes it
        if self._timer.isActive():
            e.ignore()
            return
        e.accept()

    def reject(self):                  # Esc does not close it either
        if not self._timer.isActive():
            super().reject()


class NgPictureDialog(QDialog):
    """Shows the area picture.  select=False: confirm it (a master).
    select=True: drag a box around one object (a template / shot).
    take_new(cb): optional - takes a new picture in the background and
    calls cb(picture or None)."""

    def __init__(self, parent, headline, hint, picture, ok_text,
                 select=False, take_new=None):
        super().__init__(parent)
        self.setWindowTitle(headline)
        self.setModal(True)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        scr = (parent.screen() if parent is not None else None) or \
            QApplication.primaryScreen()
        ag = scr.availableGeometry()
        self.resize(int(ag.width() * 0.9), int(ag.height() * 0.9))
        _premium_dialog(self, C_ACCENT)
        self.picture = picture
        self.rect = None
        self.accepted_ = False
        self._select = select
        self._take_new = take_new
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(_band(headline, C_ACCENT, pt=18))
        self.hint = QLabel(hint)
        self.hint.setWordWrap(True)
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint.setStyleSheet(f"color: {C_MUTED}; font-size: 11pt;"
                                " padding: 8px 18px;")
        lay.addWidget(self.hint)
        self.canvas = VideoCanvas(self)
        self.canvas.setMinimumSize(560, 340)
        self.canvas.select_enabled = select
        self.canvas.on_rect_drawn = self._drawn
        lay.addWidget(self.canvas, 1)
        lay.addWidget(zoom_controls(self, self.canvas))
        row = QHBoxLayout()
        row.setContentsMargins(18, 10, 18, 14)
        row.setSpacing(10)
        self.b_cancel = QPushButton("Cancel")
        apply_btn_color(self.b_cancel, C_NEUTRAL)
        self.b_cancel.clicked.connect(self.reject)
        row.addWidget(self.b_cancel, 1)
        self.b_new = None
        if take_new is not None:
            self.b_new = QPushButton("Take New Picture")
            apply_btn_color(self.b_new, "#44444e")
            self.b_new.clicked.connect(self._new_picture)
            row.addWidget(self.b_new, 1)
        self.b_ok = QPushButton(ok_text)
        apply_btn_color(self.b_ok, C_ACCENT)
        self.b_ok.clicked.connect(self._ok)
        row.addWidget(self.b_ok, 1)
        for b in (self.b_cancel, self.b_new, self.b_ok):
            if b is not None:
                b.setMinimumHeight(48)
                b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                b.setStyleSheet(b.styleSheet()
                                + " QPushButton { font-size: 13pt; }")
        lay.addLayout(row)
        self._refresh()

    def _refresh(self):
        self.rect = None
        self.canvas.clear_rect()
        if self.picture is None:
            self.canvas.show_message("No picture of this area - press "
                                     "Take New Picture")
        else:
            self.canvas.fit()
            self.canvas.show(self.picture)
        self.b_ok.setEnabled(self.picture is not None and not self._select)

    def showEvent(self, e):
        super().showEvent(e)
        QTimer.singleShot(0, self._refresh)      # canvas has its size now

    def _drawn(self, rect):
        self.rect = rect
        self.b_ok.setEnabled(self.picture is not None)

    def _new_picture(self):
        for b in (self.b_new, self.b_ok, self.b_cancel):
            b.setEnabled(False)
        self.hint.setText("Taking a new picture…")

        def got(pic):
            if not self.isVisible():
                return
            self.b_new.setEnabled(True)
            self.b_cancel.setEnabled(True)
            if pic is None:
                self.hint.setText("No new picture - check the camera and "
                                  "that the part is in place.")
            else:
                self.picture = pic
                self.hint.setText("New picture taken.")
            self._refresh()
        self._take_new(got)

    def _ok(self):
        if self.picture is None or (self._select and self.rect is None):
            return
        self.accepted_ = True
        self.accept()


def place_clear_of(dlg, target, margin=8):
    """Move a popup so it does NOT cover `target` (the camera view): into
    the widest free strip of the screen beside / below it, narrowing the
    popup to that strip when it can.  No free room: bottom-right corner."""
    try:
        if target is None or not target.isVisible():
            return
        g = target.mapToGlobal(target.rect().topLeft())
        tx, ty, tw, th = g.x(), g.y(), target.width(), target.height()
        scr = (target.screen() or QApplication.primaryScreen())
        a = scr.availableGeometry()
    except RuntimeError:
        return
    ax, ay, aw, ah = a.x(), a.y(), a.width(), a.height()
    strips = [(tx + tw, ay, ax + aw - (tx + tw), ah),        # right
              (ax, ay, tx - ax, ah),                         # left
              (ax, ty + th, aw, ay + ah - (ty + th)),        # below
              (ax, ay, aw, ty - ay)]                         # above
    dw, dh = dlg.width(), dlg.height()

    def score(st):
        x, y, w, h = st
        fits = w >= dw + 2 * margin and h >= dh + 2 * margin
        return (fits, min(w, dw) * min(h, dh))
    x, y, w, h = max(strips, key=score)
    if w < 260 or h < 140:
        dlg.move(ax + aw - dw - margin, ay + ah - dh - margin)
        return
    if dw > w - 2 * margin:                  # narrow it to the strip
        dlg.setMinimumWidth(0)
        nw = max(dlg.minimumSizeHint().width(), w - 2 * margin)
        dlg.resize(nw, dlg.heightForWidth(nw) if dlg.hasHeightForWidth()
                   else dlg.sizeHint().height())
        dw, dh = dlg.width(), dlg.height()
    dh = min(dh, h - 2 * margin) if h > dh else dh
    dlg.move(x + max(margin, (w - dw) // 2),
             y + max(margin, (h - dh) // 2))


class _NgPlacer(QObject):
    """While an NG recovery is open: every popup it opens (scan box,
    password, questions, 'please wait', the NG list) is placed beside the
    camera view, never over it.  The picture dialog (master / template) is
    the exception - it shows the part itself."""

    def __init__(self, target):
        super().__init__()
        self.target = target

    def eventFilter(self, obj, ev):
        if (ev.type() == QEvent.Type.Show and isinstance(obj, QDialog)
                and obj.isWindow()
                and not isinstance(obj, (NgPictureDialog, NgRecoveryDialog))):
            QTimer.singleShot(0, lambda o=obj: self._place(o))
        return False

    def _place(self, dlg):
        try:
            if dlg.isVisible():
                place_clear_of(dlg, self.target)
        except RuntimeError:                 # closed already
            pass


def _small_pixmap(img, max_w, max_h):
    k = min(max_w / float(img.shape[1]), max_h / float(img.shape[0]), 1.0)
    small = cv2.resize(img, (max(8, int(img.shape[1] * k)),
                             max(8, int(img.shape[0] * k))),
                       interpolation=cv2.INTER_AREA)
    rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    qi = QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1],
                QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qi.copy())


class NgRecoveryDialog(QDialog):
    """The NG window, made for an operator who only reads:
      left : the picture, big and zoomable - RESULT (boxes), RAW (as the
             camera took it) or WHAT WE LOOK FOR (the master picture with
             the objects and the template marked).  The checked area is a
             thick yellow box.
      right: every NG area in plain words, what went wrong, what the program
             looks for, the allowed distance (when that is the problem) and
             the buttons - the recommended one first.
    choice = ("fix", scene, area, action) | ("limit", scene, area, key,
    value) | ("finish",).  timed_out: the countdown reported NG by itself."""

    VIEWS = (("proc", "Result (with boxes)"), ("raw", "Raw picture"),
             ("ref", "What we look for"))

    def __init__(self, parent, flow, rows, part_ok, n_ops, timeout_s=0,
                 selected=None):
        super().__init__(parent)
        self.flow = flow
        self.rows = rows
        self.setWindowTitle("NG - check the part")
        self.setModal(True)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        scr = (parent.screen() if parent is not None else None) or \
            QApplication.primaryScreen()
        ag = scr.availableGeometry()
        self.resize(int(ag.width() * 0.94), int(ag.height() * 0.92))
        self.move(ag.x() + int(ag.width() * 0.03),
                  ag.y() + int(ag.height() * 0.04))
        _premium_dialog(self, C_NG)
        self.choice = ("finish",)
        self.timed_out = False
        self.view_key = "proc"
        self.sel = None
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(_band("PART NG - PLEASE CHECK" if not n_ops else
                             f"STILL NG AFTER {n_ops} CHANGE(S)", C_NG, pt=18))
        body = QHBoxLayout()
        body.setContentsMargins(14, 10, 14, 6)
        body.setSpacing(14)

        # ---- left: the picture
        left = QVBoxLayout()
        left.setSpacing(6)
        tabs = QHBoxLayout()
        tabs.setSpacing(6)
        self.view_btns = {}
        for key, txt in self.VIEWS:
            b = QPushButton(txt)
            b.setCheckable(True)
            b.setMinimumHeight(40)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(lambda _=False, k=key: self._set_view(k))
            tabs.addWidget(b, 1)
            self.view_btns[key] = b
        left.addLayout(tabs)
        self.view_note = QLabel("")
        self.view_note.setWordWrap(True)
        self.view_note.setStyleSheet(f"color: {C_MUTED}; font-size: 10pt;")
        left.addWidget(self.view_note)
        self.canvas = VideoCanvas(self)
        self.canvas.setMinimumSize(480, 320)
        self.canvas.installEventFilter(self)
        left.addWidget(self.canvas, 1)
        left.addWidget(zoom_controls(self, self.canvas))
        body.addLayout(left, 3)

        # ---- right: what is wrong + what to do
        right_w = QWidget()
        right_w.setObjectName("ngright")
        right_w.setStyleSheet(f"QWidget#ngright {{ background: {C_PANEL}; }}")
        right = QVBoxLayout(right_w)
        right.setContentsMargins(12, 10, 12, 10)
        right.setSpacing(8)
        intro = QLabel("The part was NG two times.  Look at the picture.  If "
                       "the part is GOOD, an allowed person can teach the "
                       "program (ID badge + password).  If the part is really "
                       "bad, press the grey button at the bottom.")
        intro.setWordWrap(True)
        intro.setStyleSheet(f"color: {C_TEXT}; font-size: 11pt;")
        right.addWidget(intro)
        lt = QLabel("NG AREAS  (press one to see it)")
        lt.setStyleSheet(f"color: {C_MUTED}; font-size: 9pt;"
                         " font-weight: 700;")
        right.addWidget(lt)
        self.area_btns = []
        for i, r in enumerate(rows):
            b = QPushButton(f"{r['scene']} / {r['area']}")
            b.setCheckable(True)
            b.setMinimumHeight(38)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(lambda _=False, j=i: self._select(j))
            right.addWidget(b)
            self.area_btns.append(b)
        self.detail = QVBoxLayout()
        self.detail.setSpacing(8)
        holder = QWidget()
        holder.setLayout(self.detail)
        right.addWidget(holder)
        right.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(right_w)
        scroll.viewport().setStyleSheet(f"background: {C_PANEL};")
        scroll.setStyleSheet(f"QScrollArea {{ background: {C_PANEL};"
                             f" border: 1px solid {C_LINE};"
                             " border-radius: 10px; }")
        scroll.setMinimumWidth(420)
        body.addWidget(scroll, 2)
        root.addLayout(body, 1)

        # ---- bottom
        bot = QHBoxLayout()
        bot.setContentsMargins(14, 4, 14, 12)
        self.count_lbl = QLabel("")
        self.count_lbl.setWordWrap(True)
        self.count_lbl.setStyleSheet(f"color: {C_WARN}; font-size: 11pt;")
        bot.addWidget(self.count_lbl, 1)
        bf = QPushButton("The part is really bad - report NG and continue"
                         if not part_ok else "Report the result and continue")
        bf.setMinimumHeight(50)
        bf.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        apply_btn_color(bf, C_NEUTRAL)
        bf.setStyleSheet(bf.styleSheet() + " QPushButton { font-size: 12pt;"
                         " padding: 0 22px; }")
        bf.clicked.connect(lambda: self._pick(("finish",)))
        bot.addWidget(bf)
        root.addLayout(bot)

        self._left = int(timeout_s or 0)
        self._timer = QTimer(self)
        if self._left > 0:
            self._timer.timeout.connect(self._tick)
            self._timer.start(1000)
            self._tick(first=True)
        start = 0
        for i, r in enumerate(rows):
            if (r["scene"], r["area"]) == selected:
                start = i
                break
        else:                                  # first one that can be fixed
            for i, r in enumerate(rows):
                if r.get("actions") or (r.get("diag") or {}).get("limit"):
                    start = i
                    break
        self._select(start, user=False)

    # -- countdown: any use of the window stops it ---------------------------------
    def _touch(self):
        if self._timer.isActive():
            self._timer.stop()
            self.count_lbl.setText("")

    def eventFilter(self, obj, ev):
        if obj is self.canvas and ev.type() in (QEvent.Type.Wheel,
                                                QEvent.Type.MouseButtonPress):
            self._touch()
        return False

    def _tick(self, first=False):
        if not first:
            self._left -= 1
        if self._left <= 0:
            self._timer.stop()
            self.timed_out = True
            self._pick(("finish",))
            return
        self.count_lbl.setText(f"Nobody answers: NG is reported by itself in "
                               f"{self._left} s")

    # -- picture -------------------------------------------------------------------
    def _set_view(self, key, user=True):
        if user:
            self._touch()
        r = self.rows[self.sel] if self.sel is not None else None
        pics = self.flow.pictures(r) if r else {}
        if pics.get(key) is None:
            key = next((k for k, _ in self.VIEWS if pics.get(k) is not None),
                       key)
        self.view_key = key
        for k, b in self.view_btns.items():
            b.setChecked(k == key)
            apply_btn_color(b, C_ACCENT if k == key else "#44444e")
            b.setEnabled(pics.get(k) is not None)
        notes = {"proc": "What the program found.  Yellow box = the area that "
                         "is NG.  Green = OK, red = NG.",
                 "raw": "The picture as the camera took it (nothing drawn). "
                        "Yellow box = the area that is NG.",
                 "ref": "The GOOD part the program learned: green boxes = "
                        "the objects it must find, orange box = the "
                        "template (what one object looks like)."}
        self.view_note.setText(notes.get(key, ""))
        img = pics.get(key)
        self.canvas.fit()
        if img is None:
            self.canvas.show_message("No picture")
        else:
            self.canvas.show(img)

    # -- one area ------------------------------------------------------------------
    def _select(self, i, user=True):
        if user:
            self._touch()
        self.sel = i
        for j, b in enumerate(self.area_btns):
            b.setChecked(j == i)
            apply_btn_color(b, C_NG if j == i else "#44444e")
        while self.detail.count():
            it = self.detail.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()                      # gone now, not only later
                w.setParent(None)
                w.deleteLater()
        r = self.rows[i]
        d = r.get("diag") or {}
        self._head(f"{r['scene']} / {r['area']}",
                   ngr.SIMPLE_TECH.get(r.get("method"), r["technique"]))
        self._box("WHAT WENT WRONG", d.get("text") or r.get("reason") or
                  "The check said NG.", C_NG)
        n = r.get("n_objects", 0)
        look = (f"Inside the YELLOW box the program looks for {n} object(s) "
                "like the ORANGE box in 'What we look for'."
                if n else "Inside the YELLOW box the program looks for the "
                          "object of 'What we look for'.")
        if r.get("inside"):
            look += (f"  This area moves with object {r['inside'][1]} of "
                     f"area '{r['inside'][0]}'.")
        if r.get("inner"):
            look += ("  Areas inside this one (checked again after a fix): "
                     + ", ".join(r["inner"]) + ".")
        self._box("WHAT THE PROGRAM LOOKS FOR", look, C_BLUE)
        if r.get("templates"):
            row = QHBoxLayout()
            for t in r["templates"][:1]:
                q = QLabel()
                q.setPixmap(_small_pixmap(t, 110, 90))
                q.setStyleSheet(f"border: 2px solid #ff8c00;")
                row.addWidget(q)
            row.addStretch()
            w = QWidget()
            w.setLayout(row)
            self.detail.addWidget(w)
        if d.get("kind") == "nested" and d.get("outer"):
            j = next((k for k, x in enumerate(self.rows)
                      if x["scene"] == r["scene"] and
                      x["area"] == d["outer"]), None)
            if j is not None:
                b = QPushButton(f"Show area '{d['outer']}' (fix it first)")
                apply_btn_color(b, C_WARN)
                b.setMinimumHeight(44)
                b.clicked.connect(lambda _=False, k=j: self._select(k))
                self.detail.addWidget(b)
        if d.get("limit") is not None:
            self._limit_editor(r, d)
        acts = list(r.get("actions") or [])
        if acts:
            t = QLabel("TEACH THE PROGRAM  (only if the part is GOOD)")
            t.setStyleSheet(f"color: {C_MUTED}; font-size: 9pt;"
                            " font-weight: 700; padding-top: 6px;")
            self.detail.addWidget(t)
        for k, act in enumerate(acts):
            rec = k == 0 and len(acts) > 1
            b = QPushButton(ngr.ACTION_LABEL[act]
                            + ("   (recommended)" if rec else ""))
            apply_btn_color(b, C_ACCENT if k == 0 else "#5c5f6e")
            b.setMinimumHeight(48)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setStyleSheet(b.styleSheet() + " QPushButton { font-size: 12pt; }")
            b.clicked.connect(lambda _=False, a=act: self._pick(
                ("fix", r["scene"], r["area"], a)))
            self.detail.addWidget(b)
            h = QLabel(ngr.ACTION_HELP.get(act, ""))
            h.setWordWrap(True)
            h.setStyleSheet(f"color: {C_MUTED}; font-size: 9pt;"
                            " padding: 0 4px 4px 4px;")
            self.detail.addWidget(h)
        if not acts and d.get("limit") is None and d.get("kind") != "nested":
            self._box("NOTHING TO CHANGE HERE", r.get("why_not") or
                      "This NG cannot be fixed from here.", "#5c5f6e")
        self._set_view(self.view_key if self.view_key else "proc", user=False)

    def _head(self, title, sub):
        t = QLabel(title)
        t.setWordWrap(True)
        t.setStyleSheet(f"color: {C_TEXT}; font-size: 15pt; font-weight: 800;")
        self.detail.addWidget(t)
        s = QLabel(sub)
        s.setWordWrap(True)
        s.setStyleSheet(f"color: {C_MUTED}; font-size: 10pt;")
        self.detail.addWidget(s)

    def _box(self, title, text, color):
        f = QFrame()
        f.setStyleSheet(f"QFrame {{ border: 2px solid {color};"
                        " border-radius: 8px; } QLabel { border: none; }")
        l = QVBoxLayout(f)
        l.setContentsMargins(10, 6, 10, 8)
        a = QLabel(title)
        a.setStyleSheet(f"color: {color}; font-size: 9pt; font-weight: 800;")
        b = QLabel(text)
        b.setWordWrap(True)
        b.setStyleSheet(f"color: {C_TEXT}; font-size: 11pt;")
        l.addWidget(a)
        l.addWidget(b)
        self.detail.addWidget(f)

    def _limit_editor(self, r, d):
        f = QFrame()
        f.setStyleSheet(f"QFrame {{ border: 2px solid {C_WARN};"
                        " border-radius: 8px; } QLabel { border: none; }")
        l = QVBoxLayout(f)
        l.setContentsMargins(10, 6, 10, 10)
        l.setSpacing(6)
        what = {"pin_limit": "how far each object may be from its place",
                "relation_limit": "how much the distance between objects may "
                                  "change",
                "scene_relation": "how much this area may move compared with "
                                  "the other areas"}.get(d["limit_key"], "")
        a = QLabel("ALLOWED DISTANCE  (pixels)")
        a.setStyleSheet(f"color: {C_WARN}; font-size: 9pt; font-weight: 800;")
        l.addWidget(a)
        info = QLabel(f"Means: {what}.\nNow allowed: {d['limit']:g} px.   "
                      f"This part is off by: {d['worst']:.0f} px.\nTo let "
                      f"this part pass: at least {d['suggest']} px "
                      f"(suggested).   You can choose {d['lo']} - {d['hi']} px.")
        info.setWordWrap(True)
        info.setStyleSheet(f"color: {C_TEXT}; font-size: 10pt;")
        l.addWidget(info)
        row = QHBoxLayout()
        sl = QSlider(Qt.Orientation.Horizontal)
        sl.setRange(int(d["lo"]), int(d["hi"]))
        sp = QSpinBox()
        sp.setRange(int(d["lo"]), int(d["hi"]))
        sp.setSuffix(" px")
        sp.setMinimumWidth(110)
        sp.setStyleSheet(f"background: {C_FIELD}; color: white;"
                         " font-size: 13pt; padding: 4px;")
        sl.valueChanged.connect(sp.setValue)
        sp.valueChanged.connect(sl.setValue)
        sl.valueChanged.connect(lambda _v: self._touch())
        sp.setValue(int(d["suggest"]))
        row.addWidget(sl, 1)
        row.addWidget(sp)
        l.addLayout(row)
        warn = QLabel("A bigger number lets parts pass that are more out of "
                      "place.  Only change it if this part is really GOOD.")
        warn.setWordWrap(True)
        warn.setStyleSheet(f"color: {C_MUTED}; font-size: 9pt;")
        l.addWidget(warn)
        b = QPushButton("Save new allowed distance")
        apply_btn_color(b, C_WARN)
        b.setMinimumHeight(44)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        b.clicked.connect(lambda: self._pick(
            ("limit", r["scene"], r["area"], d["limit_key"], int(sp.value()))))
        l.addWidget(b)
        self.detail.addWidget(f)

    def _pick(self, choice):
        self._timer.stop()
        self.choice = choice
        self.accept()

    def reject(self):                    # Esc = report as it is
        self._pick(("finish",))


class NgRecoverySettingsDialog(QDialog):
    """Model-level NG recovery settings (MASTER mode only)."""

    def __init__(self, parent, app, head):
        super().__init__(parent)
        self.app, self.head = app, head
        self.setWindowTitle("NG recovery")
        self.setModal(True)
        self.setMinimumWidth(min(680, fit_size(680, 420)[0]))
        _premium_dialog(self, "#845ef7")
        s = ngr.get_settings(app.heads, head)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(_band(f"NG RECOVERY — {head}", "#845ef7", pt=18))
        inner = QVBoxLayout()
        inner.setContentsMargins(24, 16, 24, 16)
        inner.setSpacing(10)
        cs = f"color: {C_TEXT}; font-size: 12pt;"
        self.chk_recheck = QCheckBox("Check an NG part once more, "
                                     "automatically, on a new picture")
        self.chk_recheck.setChecked(s["auto_recheck"])
        self.chk_popup = QCheckBox("Enable NG Master/Template Addition Popup"
                                   " (NG twice)")
        self.chk_popup.setChecked(s["popup_enabled"])
        for c in (self.chk_recheck, self.chk_popup):
            c.setStyleSheet(cs)
            inner.addWidget(c)
        row = QHBoxLayout()
        lt = QLabel("Popup reports NG by itself after (s, 0 = wait):")
        lt.setStyleSheet(cs)
        self.ed_timeout = QLineEdit(str(s["popup_timeout_s"]))
        self.ed_timeout.setMaximumWidth(110)
        self.ed_timeout.setStyleSheet(f"background: {C_FIELD}; color: white;"
                                      " padding: 6px; font-size: 12pt;")
        row.addWidget(lt)
        row.addWidget(self.ed_timeout)
        row.addStretch()
        inner.addLayout(row)
        auth = ngr.auth_config(app.app_config.data)
        info = QLabel(
            "Adding a master / template needs the operator's ID badge "
            "(barcode scanner) and the authorization password "
            f"({'any badge' if not auth['allowed_ids'] else str(len(auth['allowed_ids'])) + ' allowed IDs'}"
            "; set in models/app_config.yaml, section ng_recovery).\n"
            "While the popup is open the part is not reported yet.\n"
            "Log: " + ngr.AuditLog(app.heads._head_dir(head)).path)
        info.setWordWrap(True)
        info.setStyleSheet(f"color: {C_MUTED}; font-size: 10pt;")
        inner.addWidget(info)
        btns = [styled_btn(self, "Show Log", self._show_log, color="#44444e"),
                styled_btn(self, "Cancel", self.reject, color="#44444e"),
                styled_btn(self, "Save", self._save, color=C_ACCENT)]
        inner.addWidget(btn_row(btns))
        lay.addLayout(inner)

    def _save(self):
        try:
            t = int(float(self.ed_timeout.text()))
            if t < 0:
                raise ValueError
        except (TypeError, ValueError):
            Message.warn(self, "Check the value",
                         "The popup time must be 0 or more seconds.")
            return
        new = ngr.set_settings(self.app.heads, self.head,
                               auto_recheck=self.chk_recheck.isChecked(),
                               popup_enabled=self.chk_popup.isChecked(),
                               popup_timeout_s=t)
        self.app.comm_log.add(
            "EVT", f"NG recovery settings of '{self.head}' changed "
                   f"(MASTER): recheck {'on' if new['auto_recheck'] else 'off'}"
                   f", popup {'on' if new['popup_enabled'] else 'off'}, "
                   f"timeout {new['popup_timeout_s']} s")
        Message.ok(self.parent(), "SAVED", "NG recovery settings saved.")
        self.accept()

    def _show_log(self):
        rows = ngr.AuditLog(self.app.heads._head_dir(self.head)).read(300)
        dlg = QDialog(self)
        dlg.setWindowTitle("NG recovery log")
        dlg.resize(*fit_size(1100, 600))
        l = QVBoxLayout(dlg)
        txt = QTextEdit()
        txt.setReadOnly(True)
        txt.setStyleSheet(f"background: {C_FIELD}; color: {C_TEXT};"
                          " font-family: Consolas, monospace; font-size: 9pt;")
        if rows:
            txt.setPlainText("\n".join(
                f"{r['date_time']}  {r['operator_id'] or '-':<12} "
                f"{r['scene']}/{r['area']:<10} {r['technique']:<22} "
                f"{r['operation']:<22} before {r['previous_result']:<3} "
                f"training {r['training_status']:<14} after "
                f"{r['final_result']:<16} {r['status']}"
                + (f"  ({r['details']})" if r['details'] else "")
                for r in reversed(rows)))
        else:
            txt.setPlainText("Nothing logged yet.")
        l.addWidget(txt)
        l.addWidget(styled_btn(dlg, "Close", dlg.accept, color=C_ACCENT))
        dlg.exec()


class NgRecoveryFlow:
    """One NG recovery for one run (see the block comment above).
    on_done(R) reports R - the latest inspection of this part."""

    def __init__(self, screen, scope, plan, R, gen, on_done):
        self.s = screen
        self.app = screen.app
        self.scope, self.plan, self.gen = scope, plan, gen
        self.R = R
        self.on_done = on_done
        self.auth = ngr.auth_config(self.app.app_config.data)
        self.settings = screen._ngr_settings()
        self.audit = ngr.AuditLog(self.app.heads._head_dir(screen.head))
        self.ops = 0
        self.last_operator = ""
        self.closed = False
        self._placer = None             # keeps popups off the camera view
        self._pics = {}                 # pictures shown in the NG window
        self._selected = None           # area last looked at
        self._dlg = None
        self._wait = None
        self._touched = False

    # -- areas --------------------------------------------------------------
    def _area(self, scene, area):
        """Everything about one area, or None (QR check, deleted area)."""
        try:
            cm = self.s.parent_store.get_child_manager(scene)
            p = cm._paths(area)
            if not os.path.isfile(p["config"]):
                return None
            data = cm.load(area)
        except Exception:
            return None
        if data is None:
            return None
        cfg = data["config"]
        method = cfg.get("method", METHOD_NORMAL)
        if method in (METHOD_OCR, METHOD_CLS, METHOD_DD):  # no master / template here
            return None
        actions, why_not = ngr.recovery_actions(cfg, p["dir"]), ""
        if method == METHOD_AIP and not aip_available()[0]:
            actions, why_not = [], "AI Image Processing not installed"
        elif method == METHOD_AI and not ai_available()[0]:
            actions, why_not = [], "AI detection not installed"
        try:
            loaded = self.s.parent_store.load_all_children(scene)
            inner = sorted(descendants(loaded, area))
        except Exception:
            inner = []
        return {"scene": scene, "area": area, "cfg": cfg, "dir": p["dir"],
                "config_path": p["config"], "method": method,
                "technique": ngr.technique_label(method),
                "actions": actions, "why_not": why_not,
                "key": f"{self.s.head}/{scene}/{area}",
                "inside": inside_of(cfg), "inner": inner,
                # only the main template is shown to the operator
                "templates": [t for t in data["templates"][:1]
                              if t is not None],
                "n_objects": len(cfg.get("matches") or [])}

    def rows(self):
        out = []
        for scene, area, res in ngr.ng_areas(self.R["results"]):
            info = self._area(scene, area)
            if info is None:
                info = {"scene": scene, "area": area, "technique":
                        "Defect detection" if res.get("dd") else  # DD
                        "Classification" if res.get("cls") else  # CLS
                        "Text (OCR)" if res.get("ocr") else  # OCR
                        "QR check" if str(area).startswith("QR:")
                        else "-", "actions": [],
                        "why_not": ("Really a good part? Then open Defect "
                                    "detection of the area: Recent NG -> "
                                    "'This is OK', train again"
                                    if res.get("dd") else         # DD
                                    "Add a master or change the threshold "
                                    "in the scene (Classification)"
                                    if res.get("cls") else        # CLS
                                    "Change the OCR settings of the "
                                    "area in the scene"
                                    if res.get("ocr") else
                                    "Not an area")}
            info["reason"] = res.get("reason", "")
            g = self.R.get("geo", {}).get((scene, area)) or {}
            try:
                slim = get_scene_relation(self.s.parent_store,
                                          scene)["limit"]
            except Exception:
                slim = None
            info["diag"] = ngr.diagnose(g.get("diag"), slim)
            out.append(info)
        return out

    def fixable(self):
        return any(r["actions"] or r["diag"].get("limit") is not None
                   for r in self.rows())

    # -- pictures for the NG window ---------------------------------------------
    def pictures(self, row):
        """{'proc', 'raw', 'ref'} for one NG area: the scene's result and
        raw picture with the area in a yellow box, and the reference."""
        key = (id(self.R), row["scene"], row["area"])
        hit = self._pics.get(key)
        if hit is not None:
            return hit
        views = self.R.get("views") or {}
        sv = (views.get("scenes") or {}).get(row["scene"]) or {}
        g = self.R.get("geo", {}).get((row["scene"], row["area"]))
        label = f"NG: {row['scene']} / {row['area']}"
        out = {"proc": None, "raw": None, "ref": None}
        proc = sv.get("proc") if sv else views.get("result")
        raw = sv.get("raw") if sv else views.get("camera")
        if raw is not None:
            out["raw"] = ngr.highlight_area(raw, g, label)
        if proc is not None:
            top = proc.shape[0] - raw.shape[0] if raw is not None else 0
            out["proc"] = ngr.highlight_area(proc, g, label, top=max(0, top))
        try:
            cm = self.s.parent_store.get_child_manager(row["scene"])
            out["ref"] = ngr.reference_picture(cm, row["area"])[0]
        except Exception:
            out["ref"] = None
        if len(self._pics) > 40:
            self._pics.clear()
        self._pics[key] = out
        return out

    # -- life cycle -----------------------------------------------------------
    def start(self):
        n = len(ngr.ng_areas(self.R["results"]))
        self.s.log(f"[NG recovery] NG twice ({n} area(s)) — popup open; the "
                   "part is reported when it closes")
        self.app.comm_log.add("EVT", f"NG recovery popup opened on model "
                                     f"'{self.s.head}' ({n} NG area(s))")
        self._placer = _NgPlacer(self.s.canvas)
        QApplication.instance().installEventFilter(self._placer)
        QTimer.singleShot(0, self._menu)

    def raise_popup(self):
        for d in (self._dlg, self._wait):
            if d is not None and d.isVisible():
                d.raise_()
                d.activateWindow()

    def abort(self, why):
        """Leave without reporting (screen closed, client stopped the part)."""
        if self.closed:
            return
        self.closed = True
        self._close_dialogs()
        if self.s._ngr is self:
            self.s._ngr = None
        self.s.log(f"[NG recovery] closed: {why} — the part is not reported")
        self.app.comm_log.add("EVT", f"NG recovery closed on '{self.s.head}':"
                                     f" {why}")

    def _close_dialogs(self):
        if self._placer is not None:
            QApplication.instance().removeEventFilter(self._placer)
            self._placer = None
        if self._dlg is not None:
            try:
                self._dlg.reject()
            except Exception:
                pass
        if self._wait is not None:
            self._wait.done_()
            self._wait = None

    def _finish(self, reason):
        if self.closed:
            return
        self.closed = True
        self._close_dialogs()
        R = self.R
        R["logs_shown"] = True
        res = ngr.result_text(R["all_ok"])
        self.s.log(f"[NG recovery] finished ({reason}) — {self.ops} "
                   f"change(s); result reported: {res}")
        self.app.comm_log.add("EVT", f"NG recovery finished on "
                                     f"'{self.s.head}' ({reason}), "
                                     f"{self.ops} change(s), reported {res}")
        if self.ops:
            self._log_row(operator_id=self.last_operator, scene="", area="",
                          technique="", operation="Recovery finished",
                          previous_result="NG", training_status="",
                          final_result=f"part {res}", status="Success",
                          details=reason)
        elif reason.startswith("no answer") or reason.startswith("skipped"):
            self._log_row(operator_id="", scene="", area="", technique="",
                          operation="Popup " + ("timed out"
                                                if reason.startswith("no")
                                                else "skipped"),
                          previous_result="NG", training_status="",
                          final_result=f"part {res}", status="Skipped",
                          details="")
        self.on_done(R)

    def _log_row(self, **row):
        row.setdefault("model", self.s.head)
        try:
            r = self.audit.write(**row)
            line = ngr.AuditLog.line(r)
        except Exception:
            line = f"[NG recovery] log NOT written: {row}"
        self.s.log(line)
        self.app.comm_log.add("EVT", line)

    # -- the popup ------------------------------------------------------------
    def _menu(self):
        if self.closed:
            return
        if self.R["all_ok"]:
            return self._finish("all areas OK")
        rows = self.rows()
        if not any(r["actions"] or r["diag"].get("limit") is not None
                   for r in rows):
            return self._finish("nothing more can be added")
        timeout = (self.settings["popup_timeout_s"]
                   if not self._touched else 0)
        dlg = NgRecoveryDialog(self.s, self, rows, self.R["all_ok"],
                               self.ops, timeout, selected=self._selected)
        self._dlg = dlg
        dlg.exec()
        self._dlg = None
        if self.closed:
            return
        ch = dlg.choice
        if ch[0] not in ("fix", "limit"):
            return self._finish("no answer in time" if dlg.timed_out else
                                ("skipped by the operator" if not self.ops
                                 else "operator finished"))
        self._touched = True
        self._selected = (ch[1], ch[2])
        info = self._area(ch[1], ch[2])
        if info is None:
            Message.warn(self.s, "CANNOT CHANGE THIS AREA",
                         "Nothing can be changed in this area.")
            return self._menu()
        if ch[0] == "limit":
            return self._change_limit(info, ch[3], ch[4])
        act = ch[3] if len(ch) > 3 else (info["actions"] or [None])[0]
        if act not in info["actions"]:
            Message.warn(self.s, "CANNOT CHANGE THIS AREA",
                         "This cannot be added to this area.")
            return self._menu()
        if act == "master":
            self._add_master(info)
        else:
            self._add_box(info, act)

    # -- authorisation --------------------------------------------------------
    def _authorize(self, info, op):
        """Scan the ID badge, then the password.  Returns the operator ID or
        None (cancelled).  Wrong ID / password: message + try again."""
        label = ngr.ACTION_LABEL[op]
        where = f"{info['scene']} / {info['area']}"
        code = None
        while code is None:
            if self.closed:
                return None
            got = QuickScanInput.ask(
                self.s, prompt="SCAN YOUR ID BADGE",
                sub=f"{label} — area {where}.  Scan your operator ID with "
                    "the barcode scanner (Esc = cancel).",
                timeout_s=int(self.auth["scan_timeout_s"]))
            if self.closed:
                return None
            if not got:
                if QuickScanInput.last_unlocked:
                    return None
                if Message.confirm(
                        self.s, "NO ID SCANNED",
                        "Nothing came from the barcode scanner.\nCheck that "
                        "the scanner is connected, then scan your ID badge "
                        "again.", yes="Scan again", no="Cancel",
                        color=C_WARN):
                    continue
                return None
            ok, why = ngr.validate_operator_id(self.auth, got)
            if not ok:
                self._auth_failed(info, op, got.strip(), "ID refused: " + why)
                if Message.confirm(self.s, "ID NOT ACCEPTED", why,
                                   yes="Scan again", no="Cancel",
                                   color=C_NG):
                    continue
                return None
            code = got.strip()
        while True:
            if self.closed:
                return None
            pw = ask_password(self.s, "Authorization password",
                              f"Operator {code}: enter the password to "
                              f"{label.lower()} ({where}).")
            if self.closed or pw is None:
                return None
            if ngr.check_password(self.auth, pw):
                self.s.log(f"[NG recovery] operator {code} authorised: "
                           f"{label} ({where})")
                self.last_operator = code
                return code
            self._auth_failed(info, op, code, "wrong password")
            if not Message.confirm(self.s, "WRONG PASSWORD",
                                   "That password is not correct.",
                                   yes="Try again", no="Cancel", color=C_NG):
                return None

    def _auth_failed(self, info, op, code, why):
        self._log_row(operator_id=code, scene=info["scene"], area=info["area"],
                      technique=info["technique"],
                      operation=f"Authorization failed ({ngr.ACTION_LABEL[op]})",
                      previous_result=ngr.result_text(ngr.area_ok(
                          self.R["results"], info["scene"], info["area"])),
                      training_status="", final_result="",
                      status="Failed", details=why)

    # -- pictures ---------------------------------------------------------------
    def _geo(self, info):
        return self.R.get("geo", {}).get((info["scene"], info["area"]))

    def _take_new(self, info, full, cb):
        """Inspect the part again on a new picture (helper thread); hand the
        area picture to cb.  The new inspection becomes the current one."""
        def done(R2, _err):
            if R2 is not None and R2["results"]:
                self._use_inspection(R2, "new picture")
            cb(ngr.area_picture(self._geo(info), full=full)
               if R2 is not None else None)
        self._run_bg(None, None, self._inspect_job(), done)

    # -- background work --------------------------------------------------------
    def _inspect_job(self):
        """A job that inspects the current part on new pictures."""
        frame0 = self.app.camera.get_frame()        # fallback picture
        dist_thr = self.s.get_dist_thr()
        gen = self.s._run_gen
        return lambda: self.s._inspect(self.scope, self.plan, frame0,
                                       dist_thr, gen)

    def _run_bg(self, headline, text, job, done):
        """job() in a helper thread; done(result, error_text) on the UI
        thread.  A 'please wait' box while it runs (headline=None: none)."""
        if headline:
            self._wait = _NgWait(self.s, headline, text)
            self._wait.show()
            self._wait.raise_()

        def work():
            res = err = None
            try:
                res = job()
            except RuntimeError as e:
                err = str(e)
            except Exception:
                err = "ERROR:\n" + traceback.format_exc()

            def back():
                if self._wait is not None:
                    self._wait.done_()
                    self._wait = None
                if self.closed or not self.s._alive:
                    return
                done(res, err)
            self.s.after(0, back)
        threading.Thread(target=work, daemon=True).start()

    def _use_inspection(self, R2, why):
        """A new inspection of the current part: it is now the result."""
        self.R = R2
        self.s.log(f"── NG recovery: part checked again ({why}) ──")
        for m in R2["logs"]:
            self.s.log(m)
        if R2["run_summary"] is not None:
            self.s.set_big_status(R2["run_summary"][0], R2["run_summary"][1])
        self.s._show_result_views(R2["views"], hold=False)

    # -- one change, done in a helper thread ---------------------------------
    def _change_job(self, info, apply_change, train):
        """Build the helper-thread job of one change:
          1. how the area does on its own master picture NOW,
          2. back up the area, make the change, train (AI Image Processing),
          3. the area on its master picture again - if it passed before and
             fails now, the change is taken back completely,
          4. inspect the current part on a new picture.
        Any error: the area is restored.  Returns a dict for _after_change."""
        cm = self.s.parent_store.get_child_manager(info["scene"])
        inspect = self._inspect_job()
        lim = self.s.get_dist_thr()

        def check():
            return ngr.master_check(cm, info["area"], info["key"],
                                    analyze_pins, lim)

        def job():
            base_ok, _ = check()
            bk = ngr.AreaBackup(info["dir"], info["config_path"], info["key"],
                                info["method"])
            out = {"rep": None, "stored": None, "regression": None,
                   "check": "", "R2": None}
            try:
                out["details"] = apply_change()
                if train:
                    out["rep"], out["stored"] = ngr.train_aip(
                        info["key"], info["dir"],
                        ngr.area_masters(info["dir"]),
                        ngr.load_templates(info["dir"]), info["cfg"])
                after_ok, out["check"] = check()
            except Exception:
                bk.restore()                # nothing of it is kept
                raise
            if base_ok and not after_ok:
                bk.restore()
                out["regression"] = out["check"]
                return out
            out["R2"] = inspect()
            return out
        return job

    # -- AI Image Processing: master ---------------------------------------
    def _add_master(self, info):
        where = f"{info['scene']} / {info['area']}"
        op_id = self._authorize(info, "master")
        if op_id is None:
            return self._cancelled(info, "master")
        dlg = NgPictureDialog(
            self.s, f"ADD MASTER — {where}",
            "This is the area as it was inspected. Use it as a new master "
            "(the model is trained with it), or take a new picture first.",
            ngr.area_picture(self._geo(info), full=True),
            "Use as Master and Train",
            take_new=lambda cb: self._take_new(info, True, cb))
        self._dlg = dlg
        dlg.exec()
        self._dlg = None
        if self.closed:
            return
        if not dlg.accepted_:
            return self._cancelled(info, "master")
        before = ngr.area_ok(self.R["results"], info["scene"], info["area"])
        try:
            masters, dropped = ngr.merge_masters(ngr.area_masters(info["dir"]),
                                                 dlg.picture)
        except ValueError as e:
            self._op_row(info, "master", op_id, before, "not started", None,
                         "Failed", str(e))
            Message.warn(self.s, "MASTER NOT ADDED", str(e))
            return self._menu()

        def apply_change():
            save_masters(info["dir"], masters)     # trained right after
            return (f"master {len(masters)} of {len(masters)}"
                    + (f", master {dropped + 1} replaced (at most "
                       f"{MAX_MASTERS})" if dropped is not None else ""))

        self._run_bg("TRAINING", f"Training {where} with {len(masters)} "
                     "master(s), then checking the part again…",
                     self._change_job(info, apply_change, train=True),
                     lambda res, err: self._after_change(
                         info, "master", op_id, before, res, err))

    # -- template / AI calibration shot -----------------------------------------
    def _add_box(self, info, op, op_id=None):
        where = f"{info['scene']} / {info['area']}"
        if op_id is None:                 # every addition is authorised
            op_id = self._authorize(info, op)
        if op_id is None:
            return self._cancelled(info, op)
        what = "template" if op == "template" else "calibration shot"
        dlg = NgPictureDialog(
            self.s, f"{ngr.ACTION_LABEL[op].upper()} — {where}",
            "Drag a box around ONE whole object, then press "
            f"{ngr.ACTION_LABEL[op]}.  (Right mouse button + wheel: zoom)",
            ngr.area_picture(self._geo(info)), ngr.ACTION_LABEL[op],
            select=True, take_new=lambda cb: self._take_new(info, False, cb))
        self._dlg = dlg
        dlg.exec()
        self._dlg = None
        if self.closed:
            return
        if not dlg.accepted_:
            return self._cancelled(info, op)
        before = ngr.area_ok(self.R["results"], info["scene"], info["area"])
        try:
            crop, rect = ngr.crop_template(dlg.picture, dlg.rect)
        except ValueError as e:
            Message.warn(self.s, "BOX NOT USABLE", str(e))
            return self._add_box(info, op, op_id) if Message.confirm(
                self.s, "DRAW AGAIN?", f"Draw the {what} box again?",
                yes="Draw again", no="Cancel") else self._menu()
        picture = dlg.picture

        def apply_change():
            if op == "template":
                n = ngr.add_template(info["dir"], info["config_path"], crop,
                                     rect)
                return f"template {n + 1}"
            n = ngr.add_calib_shot(info["dir"], picture, rect)
            return f"calibration shot ({n} in total)"

        aip = info["method"] == METHOD_AIP
        self._run_bg(
            "TRAINING" if aip else "CHECKING",
            (f"Training {where} with the new template, then checking the "
             "part again…" if aip else
             f"Checking the part again with the new {what}"
             + (" (the AI detector is rebuilt first)"
                if info["method"] == METHOD_AI else "") + "…"),
            self._change_job(info, apply_change, train=aip),
            lambda res, err: self._after_change(info, op, op_id, before,
                                                res, err))

    # -- after a change -------------------------------------------------------------
    def _after_change(self, info, op, op_id, before, res, err):
        where = f"{info['scene']} / {info['area']}"
        trained = info["method"] == METHOD_AIP
        if err:
            self._op_row(info, op, op_id, before,
                         "FAILED" if trained else "-", None, "Failed",
                         err.splitlines()[0][:200] + "; nothing changed")
            Message.error(self.s, "TRAINING FAILED" if trained
                          else f"{ngr.ACTION_LABEL[op].upper()} FAILED",
                          err.splitlines()[0][:300]
                          + "\nNothing was changed.")
            return self._menu()
        details = res.get("details") or ""
        if res["regression"]:
            self._op_row(info, op, op_id, before,
                         "OK" if trained else "-", None, "Failed",
                         f"{details}; taken back - the master part would "
                         f"fail ({res['regression']})")
            Message.error(
                self.s, "CHANGE NOT KEPT",
                f"{where}: with this change ({ngr.ACTION_LABEL[op].lower()})"
                " the area no longer passes its own GOOD master part "
                f"({res['regression']}).\nThe change was taken back - "
                "nothing was changed.")
            return self._menu()
        rep, stored, R2 = res["rep"], res["stored"], res["R2"]
        trained = trained and op != "limit"
        train_status = ("OK" + ("" if stored else " (file not stored)")
                        if trained else "not needed" if op == "limit" else
                        "rebuilt at recheck" if info["method"] == METHOD_AI
                        else "not needed")
        if R2 is not None and R2["results"]:
            self._use_inspection(R2, f"after {ngr.ACTION_LABEL[op].lower()}")
            now = ngr.area_ok(self.R["results"], info["scene"], info["area"])
            final = (f"area {ngr.result_text(now)}, part "
                     f"{ngr.result_text(self.R['all_ok'])}")
        else:
            now, final = None, "recheck failed"
        self.ops += 1
        if trained and rep:
            details += (f"; objects found in the masters: "
                        f"{rep.get('instances_per_master')}")
        if res.get("check"):
            details += f"; master part still OK ({res['check']})"
        self._op_row(info, op, op_id, before, train_status, final, "Success",
                     details)
        # master trained but the area is still NG: offer the template
        if op == "master" and now is False and "template" in info["actions"]:
            if Message.confirm(
                    self.s, "STILL NG AFTER THE NEW MASTER",
                    f"{where}: the new master was trained, but the object is "
                    "still not found.\nAdd a template of the object? (ID "
                    "badge and password again)", yes="Add Template",
                    no="Not now", color=C_WARN):
                return self._add_box(info, "template")
        if self.R["all_ok"]:
            Message.ok(self.s, "PART OK NOW",
                       "After the change the part is OK.", auto_ms=2500)
            return self._finish("part OK after the change")
        if now:
            Message.ok(self.s, "AREA OK NOW", f"{where} is OK now.",
                       auto_ms=2500)
        return self._menu()

    # -- allowed distance (pixel limit) -----------------------------------------
    def _change_limit(self, info, key, value):
        where = f"{info['scene']} / {info['area']}"
        op_id = self._authorize(info, "limit")
        if op_id is None:
            return self._cancelled(info, "limit")
        before = ngr.area_ok(self.R["results"], info["scene"], info["area"])
        if key == "scene_relation":            # between areas: scene setting
            old = get_scene_relation(self.s.parent_store,
                                     info["scene"])["limit"]
            try:
                set_scene_relation(self.s.parent_store, info["scene"],
                                   limit=float(value))
            except OSError as e:
                self._op_row(info, "limit", op_id, before, "-", None,
                             "Failed", f"not saved: {e}")
                Message.error(self.s, "NOT SAVED", str(e))
                return self._menu()
            details = (f"scene '{info['scene']}' distance between areas "
                       f"{old:g} -> {value} px")
            inspect = self._inspect_job()

            def job():
                return {"rep": None, "stored": None, "regression": None,
                        "check": "", "R2": inspect(), "details": details}
        else:
            name = {"pin_limit": "allowed distance from the place",
                    "relation_limit": "allowed change of distance between "
                                      "objects"}.get(key, key)
            box = {}

            def apply_change():
                old = ngr.set_area_value(info["config_path"], key,
                                         float(value))
                box["old"] = old
                return (f"{name}: {old if old is not None else 'model value'}"
                        f" -> {value} px")
            job = self._change_job(info, apply_change, train=False)
        self._run_bg("CHECKING", f"Saving the new allowed distance for {where}"
                     " and checking the part again…", job,
                     lambda res, err: self._after_change(
                         info, "limit", op_id, before, res, err))

    def _op_row(self, info, op, op_id, before, training, final, status,
                details):
        self._log_row(operator_id=op_id, scene=info["scene"],
                      area=info["area"], technique=info["technique"],
                      operation=ngr.OPERATION_NAME[op],
                      previous_result=ngr.result_text(before),
                      training_status=training,
                      final_result=final or "-", status=status,
                      details=details)

    def _cancelled(self, info, op):
        self.s.log(f"[NG recovery] {ngr.ACTION_LABEL[op]} for "
                   f"{info['scene']} / {info['area']} cancelled")
        return self._menu()


class _Donut(QWidget):
    """Ring chart: parts = [(value, color), ...]; centre text."""
    def __init__(self, parts, centre, sub=""):
        super().__init__()
        self.parts, self.centre, self.sub = parts, centre, sub
        self.setMinimumSize(170, 170)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        side = min(self.width(), self.height()) - 16
        r = QRectF((self.width() - side) / 2, (self.height() - side) / 2,
                   side, side)
        pen_w = max(14, side * 0.16)
        total = sum(v for v, _ in self.parts)
        a0 = 90 * 16
        if total <= 0:
            pen = QPen(QColor("#e6e2ee"), pen_w)
            p.setPen(pen)
            p.drawArc(r.adjusted(pen_w / 2, pen_w / 2, -pen_w / 2, -pen_w / 2),
                      0, 360 * 16)
        else:
            for v, col in self.parts:
                if v <= 0:
                    continue
                span = -int(360 * 16 * v / total)
                pen = QPen(QColor(col), pen_w)
                pen.setCapStyle(Qt.PenCapStyle.FlatCap)
                p.setPen(pen)
                p.drawArc(r.adjusted(pen_w / 2, pen_w / 2, -pen_w / 2,
                                     -pen_w / 2), a0, span)
                a0 += span
        p.setPen(QColor("#2b2f3a"))
        f = p.font()
        f.setPointSize(18)
        f.setBold(True)
        p.setFont(f)
        p.drawText(r.adjusted(0, -10, 0, -10), Qt.AlignmentFlag.AlignCenter,
                   self.centre)
        f.setPointSize(9)
        f.setBold(False)
        p.setFont(f)
        p.setPen(QColor("#8a90a0"))
        p.drawText(r.adjusted(0, 34, 0, 34), Qt.AlignmentFlag.AlignCenter,
                   self.sub)


class _Trend(QWidget):
    """Yield line: rolling OK-% over the last cycles, OK/NG dots below."""
    def __init__(self, flags):
        super().__init__()
        self.flags = list(flags)
        self.setMinimumHeight(170)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        L, R, T, B = 34, 10, 10, 34
        pw, ph = W - L - R, H - T - B
        p.setPen(QPen(QColor("#ece9f2"), 1))
        f = p.font()
        f.setPointSize(8)
        p.setFont(f)
        for pct in (0, 25, 50, 75, 100):
            y = T + ph * (1 - pct / 100)
            p.setPen(QPen(QColor("#ece9f2"), 1))
            p.drawLine(int(L), int(y), int(W - R), int(y))
            p.setPen(QColor("#9aa0ad"))
            p.drawText(0, int(y) - 7, L - 6, 14,
                       Qt.AlignmentFlag.AlignRight
                       | Qt.AlignmentFlag.AlignVCenter, f"{pct}")
        n = len(self.flags)
        if n == 0:
            p.setPen(QColor("#9aa0ad"))
            p.drawText(QRectF(L, T, pw, ph), Qt.AlignmentFlag.AlignCenter,
                       "no finished cycle yet")
            return
        pts, ok = [], 0
        for i, fl in enumerate(self.flags):
            ok += 1 if fl else 0
            x = L + (pw * (i / (n - 1)) if n > 1 else pw / 2)
            y = T + ph * (1 - (100.0 * ok / (i + 1)) / 100)
            pts.append(QPointF(x, y))
        path = QPainterPath(pts[0])
        for q in pts[1:]:
            path.lineTo(q)
        fill = QPainterPath(path)
        fill.lineTo(pts[-1].x(), T + ph)
        fill.lineTo(pts[0].x(), T + ph)
        fill.closeSubpath()
        g = QLinearGradient(0, T, 0, T + ph)
        g.setColorAt(0, QColor(236, 72, 153, 90))
        g.setColorAt(1, QColor(124, 58, 237, 10))
        p.fillPath(fill, QBrush(g))
        p.setPen(QPen(QColor("#ec4899"), 2.4))
        p.drawPath(path)
        for i, q in enumerate(pts):
            p.setBrush(QColor("#2f9e44" if self.flags[i] else "#e03131"))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(q.x(), T + ph + 9), 3.5, 3.5)
        p.setPen(QColor("#9aa0ad"))
        p.drawText(L, H - 4, "oldest")
        p.drawText(int(W - R - 60), H - 16, 60, 14,
                   Qt.AlignmentFlag.AlignRight, "latest")


class _HourBars(QWidget):
    """Parts per hour (today): green = good, red = bad, stacked."""
    def __init__(self, per_hour):
        super().__init__()
        self.per_hour = per_hour          # {hour: [ok, ng]}
        self.setMinimumHeight(170)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        L, R, T, B = 30, 8, 10, 26
        pw, ph = W - L - R, H - T - B
        f = p.font()
        f.setPointSize(8)
        p.setFont(f)
        if not self.per_hour:
            p.setPen(QColor("#9aa0ad"))
            p.drawText(QRectF(L, T, pw, ph), Qt.AlignmentFlag.AlignCenter,
                       "no part finished today yet")
            return
        h0 = min(self.per_hour)
        h1 = max(max(self.per_hour), h0 + 5)
        hours = list(range(h0, h1 + 1))
        top = max(sum(v) for v in self.per_hour.values()) or 1
        step = max(1, int(math.ceil(top / 4.0)))
        top = step * 4
        for i in range(5):
            y = T + ph * (1 - i / 4.0)
            p.setPen(QPen(QColor("#ece9f2"), 1))
            p.drawLine(int(L), int(y), int(W - R), int(y))
            p.setPen(QColor("#9aa0ad"))
            p.drawText(0, int(y) - 7, L - 6, 14, Qt.AlignmentFlag.AlignRight
                       | Qt.AlignmentFlag.AlignVCenter, str(step * i))
        bw = pw / float(len(hours))
        for i, h in enumerate(hours):
            ok, ng = self.per_hour.get(h, [0, 0])
            x = L + i * bw + bw * 0.18
            w = bw * 0.64
            y_ok = T + ph * (1 - ok / float(top))
            y_ng = T + ph * (1 - (ok + ng) / float(top))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#2f9e44"))
            p.drawRect(QRectF(x, y_ok, w, T + ph - y_ok))
            p.setBrush(QColor("#e03131"))
            p.drawRect(QRectF(x, y_ng, w, y_ok - y_ng))
            p.setPen(QColor("#6b7280"))
            p.drawText(QRectF(x - 6, T + ph + 4, w + 12, 16),
                       Qt.AlignmentFlag.AlignCenter, f"{h:02d}")


_DASH_QSS = """
QDialog { background: #f4f1f8; }
QWidget { color: #2b2f3a; }
QLabel { background: transparent; border: none; }
QFrame#dcard { background: white; border: 1px solid #ebe7f2;
               border-radius: 10px; }
QScrollArea { background: transparent; border: none; }
QScrollBar:vertical { background: transparent; width: 10px; }
QScrollBar::handle:vertical { background: #d6d0e2; border-radius: 5px; }
"""

_MES_WORD = {"sent": ("Sent", True), "failed": ("Failed", False),
             "offline": ("No MES", None), "sending": ("Sending", None),
             "off": ("MES off", None), "validation": ("Test part", None),
             "not sent": ("Not sent", None)}


def _secs_text(s):
    if s is None:
        return "-"
    s = float(s)
    return f"{s:.0f} s" if s < 90 else f"{int(s // 60)} min {int(s % 60)} s"


class CycleDashboard(QDialog):
    """Everything about this model on one page, in plain words: how many
    parts, how many good / bad, today, speed, the most common problems, the
    second check, MES, every scene and area, and the latest parts."""
    N_TREND = 40

    def __init__(self, hs):
        super().__init__(hs)
        self.hs = hs
        self.setWindowTitle(f"Dashboard - {hs.head}")
        w, h = fit_size(1180, 780)
        self.resize(w, h)
        self.setStyleSheet(_DASH_QSS)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)
        top = QHBoxLayout()
        tc = QVBoxLayout()
        tc.setSpacing(0)
        self.title = QLabel(f"Dashboard  -  {hs.head}")
        self.title.setStyleSheet("font-size: 16pt; font-weight: 800;")
        tc.addWidget(self.title)
        hint = QLabel("How this model is doing. Good = OK part, bad = NG "
                      "part. It updates by itself every 2 seconds.")
        hint.setStyleSheet("color: #8a90a0; font-size: 9pt;")
        tc.addWidget(hint)
        top.addLayout(tc, stretch=1)
        self.stamp = QLabel("")
        self.stamp.setStyleSheet("color: #8a90a0; font-size: 9pt;")
        top.addWidget(self.stamp)
        b = styled_btn(self, "Refresh", self.refresh, color="#ec4899")
        top.addWidget(b)
        root.addLayout(top)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        body.setObjectName("dbody")
        body.setStyleSheet("QWidget#dbody { background: #f4f1f8; }")
        self.body = QVBoxLayout(body)
        self.body.setContentsMargins(0, 0, 6, 0)
        self.body.setSpacing(12)
        scroll.setWidget(body)
        scroll.viewport().setStyleSheet("background: #f4f1f8;")
        root.addWidget(scroll, stretch=1)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh)
        self._timer.start(2000)
        self.refresh()

    def closeEvent(self, e):
        self._timer.stop()
        e.accept()

    # -- small builders ------------------------------------------------------
    def _card(self, title, sub=""):
        f = QFrame()
        f.setObjectName("dcard")
        lay = QVBoxLayout(f)
        lay.setContentsMargins(16, 12, 16, 14)
        lay.setSpacing(6)
        t = QLabel(title)
        t.setStyleSheet("font-size: 11pt; font-weight: 700;")
        lay.addWidget(t)
        if sub:
            s = QLabel(sub)
            s.setWordWrap(True)
            s.setStyleSheet("color: #9aa0ad; font-size: 8pt;")
            lay.addWidget(s)
        return f, lay

    def _tile(self, label, value, note, c1, c2):
        f = QFrame()
        f.setObjectName("tile")
        f.setMinimumHeight(92)
        f.setStyleSheet(
            "QFrame#tile { border-radius: 10px; background: qlineargradient("
            f"x1:0,y1:0,x2:1,y2:1, stop:0 {c1}, stop:1 {c2}); }}"
            " QLabel { color: white; background: transparent; }")
        l = QVBoxLayout(f)
        l.setContentsMargins(16, 10, 16, 10)
        l.setSpacing(0)
        k = QLabel(label)
        k.setStyleSheet("font-size: 9pt; font-weight: 700;")
        v = QLabel(str(value))
        v.setStyleSheet("font-size: 22pt; font-weight: 800;")
        n = QLabel(note)
        n.setWordWrap(True)
        n.setStyleSheet("font-size: 8pt;")
        l.addWidget(k)
        l.addWidget(v)
        l.addWidget(n)
        return f

    @staticmethod
    def _pill(text, ok, width=70):
        col = {True: "#2f9e44", False: "#e03131", None: "#b8bcc8"}[ok]
        l = QLabel(text)
        l.setAlignment(Qt.AlignmentFlag.AlignCenter)
        l.setFixedWidth(width)
        l.setStyleSheet(f"background: {col}; color: white; font-size: 8pt;"
                        " font-weight: 700; padding: 2px 0; border-radius: 4px;")
        return l

    def _row_widget(self, *items):
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        for it, st in items:
            lay.addWidget(it, stretch=st)
        return w

    @staticmethod
    def _line(text, bold=False, muted=False, size=10):
        q = QLabel(text)
        q.setWordWrap(True)
        q.setStyleSheet(f"font-size: {size}pt;"
                        + (" font-weight: 700;" if bold else "")
                        + (" color: #6b7280;" if muted else ""))
        return q

    def _clear(self):
        while self.body.count():
            it = self.body.takeAt(0)
            if it.widget():
                it.widget().deleteLater()

    # -- content -------------------------------------------------------------
    def refresh(self):
        hs = self.hs
        if not hs._alive:
            self.close()
            return
        heads = hs.app.heads
        c = heads.get_counters(hs.head)
        ok, ng = c["cycle"]["ok"], c["cycle"]["ng"]
        tot = ok + ng
        yld = f"{100.0 * ok / tot:.1f}%" if tot else "-"
        hist = heads.get_cycles(hs.head)
        real = [r for r in hist if not r.get("validation")]
        today = datetime.date.today().isoformat()
        tod = [r for r in real if r.get("date") == today]
        t_ok = sum(1 for r in tod if r.get("ok"))
        t_ng = len(tod) - t_ok
        secs = [float(r["seconds"]) for r in real[-50:]
                if r.get("seconds") is not None]
        avg = sum(secs) / len(secs) if secs else None
        per_hour = {}
        for r in tod:
            try:
                h = int(str(r.get("end") or r.get("time"))[:2])
            except ValueError:
                continue
            per_hour.setdefault(h, [0, 0])[0 if r.get("ok") else 1] += 1
        rech = heads.get_extra_counts(hs.head, "recheck")
        mes = heads.get_extra_counts(hs.head, "mes")
        self.stamp.setText("updated " + datetime.datetime.now()
                           .strftime("%H:%M:%S"))
        self._clear()

        # 1) all time
        self.body.addWidget(self._line("ALL PARTS (since the counters were "
                                       "last reset)", bold=True, size=9))
        self.body.addWidget(self._row_widget(*[(self._tile(*a), 1) for a in (
            ("PARTS CHECKED", tot, "every finished part", "#ec4899", "#f472b6"),
            ("GOOD (OK)", ok, "parts that passed", "#2f9e44", "#51cf66"),
            ("BAD (NG)", ng, "parts that failed", "#e03131", "#ff6b6b"),
            ("GOOD RATE", yld, "good parts out of all parts", "#0ea5e9",
             "#38bdf8"))]))

        # 2) today
        t_y = f"{100.0 * t_ok / len(tod):.0f}%" if tod else "-"
        self.body.addWidget(self._line("TODAY", bold=True, size=9))
        self.body.addWidget(self._row_widget(*[(self._tile(*a), 1) for a in (
            ("CHECKED TODAY", len(tod), f"good rate today {t_y}",
             "#7c3aed", "#6366f1"),
            ("GOOD TODAY", t_ok, "passed today", "#2f9e44", "#51cf66"),
            ("BAD TODAY", t_ng, "failed today", "#e03131", "#ff6b6b"),
            ("TIME PER PART", _secs_text(avg),
             "average of the last 50 parts (first to last scene)",
             "#f59e0b", "#fb923c"))]))

        # 3) trend + share + per hour
        card1, lay = self._card("Good rate over the last parts",
                                f"line = share of good parts over the last "
                                f"{self.N_TREND} parts; dots: green good, "
                                "red bad")
        lay.addWidget(_Trend([bool(r.get("ok")) for r in
                              real[-self.N_TREND:]]), stretch=1)
        card2, lay = self._card("Good and bad", "all finished parts")
        lay.addWidget(_Donut([(ok, "#2f9e44"), (ng, "#e03131")],
                             yld, "good"), stretch=1)
        leg = QHBoxLayout()
        for txt, col, val in (("good", "#2f9e44", ok), ("bad", "#e03131", ng)):
            leg.addWidget(QLabel(f"<span style='color:{col}; font-size:14pt;'>"
                                 f"&#9679;</span> <b>{val}</b> {txt}"))
        lay.addLayout(leg)
        card3, lay = self._card("Parts per hour (today)",
                                "green = good, red = bad")
        lay.addWidget(_HourBars(per_hour), stretch=1)
        self.body.addWidget(self._row_widget((card1, 3), (card2, 2),
                                             (card3, 3)))

        # 4) problems + second check / MES
        card1, lay = self._card("Most common problems",
                                "areas that failed most often (every check "
                                "counts)")
        bad = sorted(((v["ng"], v["ok"] + v["ng"], a)
                      for a, v in c["areas"].items() if v.get("ng")),
                     reverse=True)[:8]
        if not bad:
            lay.addWidget(self._line("No problems so far.", muted=True))
        for n_ng, n_all, a in bad:
            self._problem_row(lay, a, n_ng, n_all, bad[0][0])
        lay.addStretch()
        card2, lay = self._card("Second check and MES",
                                "what happened after a first NG, and the "
                                "uploads to MES")
        saved, still = int(rech.get("saved", 0)), int(rech.get("still_ng", 0))
        for txt in (
                f"Second check made a part good:  <b>{saved}</b>  "
                "(NG on the first picture, OK on the second)",
                f"Still bad after the second check:  <b>{still}</b>",
                f"Sent to MES:  <b>{int(mes.get('sent', 0))}</b>",
                f"MES upload failed:  <b>{int(mes.get('failed', 0))}</b>",
                f"MES not connected:  <b>{int(mes.get('offline', 0))}</b>"):
            lay.addWidget(self._line(txt))
        lay.addStretch()
        self.body.addWidget(self._row_widget((card1, 3), (card2, 2)))

        # 5) this / last part
        cards = []
        for title, rec in (("This part (now)", hs._current_cycle_view()),
                           ("Last finished part", hs.prev_cycle)):
            card, lay = self._card(title)
            if rec:
                self._cycle_rows(lay, rec)
            else:
                lay.addWidget(self._line("no part yet", muted=True))
            lay.addStretch()
            cards.append((card, 1))
        self.body.addWidget(self._row_widget(*cards))

        # 6) scenes / areas
        card, lay = self._card("Every scene and area",
                               "how often each one passed (every check "
                               "counts, also re-runs)")
        if not c["scenes"]:
            lay.addWidget(self._line("no checks yet", muted=True))
        order = heads.list_parents(hs.head)
        for sc, v in sorted(c["scenes"].items(), key=lambda kv: (
                order.index(kv[0]) if kv[0] in order else 999, kv[0])):
            self._perf_row(lay, sc, v, bold=True)
            for a, av in sorted(c["areas"].items()):
                if a.startswith(sc + "/"):
                    self._perf_row(lay, a.split("/", 1)[1], av, indent=22)
        self.body.addWidget(card)

        # 7) latest parts table
        card, lay = self._card("Latest parts", "newest first (last 20); "
                               "validation parts: Show Details > All test "
                               "results")
        head = QFrame()
        head.setStyleSheet("QFrame { background: #2f3a4c; border-radius: 4px; }"
                           " QLabel { color: white; font-size: 8pt;"
                           " font-weight: 700; }")
        hl = QHBoxLayout(head)
        hl.setContentsMargins(8, 4, 8, 4)
        cols = (("DATE / TIME", 2), ("SERIAL", 3), ("OPERATOR", 2),
                ("TIME TAKEN", 1), ("SECOND CHECK", 1), ("FAILED AREAS", 3),
                ("MES", 1), ("RESULT", 1))
        for txt, st in cols:
            hl.addWidget(QLabel(txt), stretch=st)
        lay.addWidget(head)
        if not real:
            lay.addWidget(self._line("no finished part yet", muted=True))
        for r in real[-20:][::-1]:
            failed = [f"{sc}/{a}" for sc, ar in (r.get("scenes") or {}).items()
                      for a, v in ar.items() if v is False]
            rc = []
            if r.get("rechecked_ok"):
                rc.append(f"{r['rechecked_ok']} saved")
            if r.get("rechecked_ng"):
                rc.append(f"{r['rechecked_ng']} still NG")
            line = QWidget()
            ll = QHBoxLayout(line)
            ll.setContentsMargins(8, 2, 8, 2)
            cells = (f"{r.get('date', '')[5:]} {r.get('time', '')}",
                     (r.get("serial") or "-")
                     + ("  (test)" if r.get("validation") else ""),
                     r.get("operator") or "-",
                     _secs_text(r.get("seconds")),
                     ", ".join(rc) or "-",
                     ", ".join(failed) or "-")
            for txt, (_, st) in zip(cells, cols[:6]):
                q = QLabel(txt)
                q.setWordWrap(True)
                q.setStyleSheet("font-size: 9pt;")
                q.setSizePolicy(QSizePolicy.Policy.Ignored,
                                QSizePolicy.Policy.Preferred)
                ll.addWidget(q, stretch=st)
            mw, mok = _MES_WORD.get(r.get("mes"), ("-", None))
            ll.addWidget(self._pill(mw, mok, 64), stretch=1)
            ll.addWidget(self._pill("OK" if r.get("ok") else "NG",
                                    bool(r.get("ok")), 50), stretch=1)
            line.setStyleSheet("QWidget { border-bottom: 1px solid #f0edf5; }")
            lay.addWidget(line)
        self.body.addWidget(card)
        self.body.addStretch()

    def _problem_row(self, lay, name, n_ng, n_all, most):
        row = QHBoxLayout()
        nm = QLabel(name)
        nm.setMinimumWidth(150)
        nm.setStyleSheet("font-size: 10pt; font-weight: 700;")
        row.addWidget(nm)
        bar = QFrame()
        bar.setFixedHeight(10)
        stop = n_ng / float(most or 1)
        bar.setStyleSheet(
            "QFrame { border-radius: 5px; background: qlineargradient("
            "x1:0,y1:0,x2:1,y2:0, "
            f"stop:0 #e03131, stop:{max(0.0, stop - 0.001):.3f} #ff6b6b, "
            f"stop:{min(1.0, stop):.3f} #f1ecf7, stop:1 #f1ecf7); }}")
        row.addWidget(bar, stretch=1)
        t = QLabel(f"failed {n_ng} of {n_all} checks "
                   f"({100.0 * n_ng / n_all:.0f}%)")
        t.setMinimumWidth(190)
        t.setStyleSheet("color: #6b7280; font-size: 9pt;")
        row.addWidget(t)
        lay.addLayout(row)

    def _cycle_rows(self, lay, rec):
        ok = rec.get("ok")
        word = ("running" if rec.get("running") and ok is None
                else "OK" if ok else "NG" if ok is False else "waiting")
        head = QHBoxLayout()
        t = QLabel(rec.get("serial") or "no serial")
        t.setWordWrap(True)
        t.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        t.setStyleSheet("font-weight: 700; font-size: 10pt;")
        head.addWidget(t, stretch=1)
        head.addWidget(self._pill(word.upper(), ok))
        lay.addLayout(head)
        bits = [x for x in (rec.get("operator") and
                            f"operator {rec['operator']}",
                            rec.get("time") and f"started {rec['time']}",
                            rec.get("seconds") is not None and
                            f"took {_secs_text(rec['seconds'])}",
                            rec.get("mes") and
                            f"MES: {_MES_WORD.get(rec['mes'], (rec['mes'],))[0]}")
                if x]
        if bits:
            s = QLabel("   ·   ".join(bits))
            s.setWordWrap(True)
            s.setStyleSheet("color: #9aa0ad; font-size: 8pt;")
            lay.addWidget(s)
        for sc, areas in sorted((rec.get("scenes") or {}).items()):
            vals = list(areas.values())
            sok = (False if any(v is False for v in vals)
                   else True if vals and all(v is True for v in vals)
                   else None)
            r1 = QHBoxLayout()
            n1 = QLabel(sc)
            n1.setStyleSheet("font-weight: 700; font-size: 9pt;")
            r1.addWidget(n1, stretch=1)
            r1.addWidget(self._pill("OK" if sok else "NG" if sok is False
                                    else "not yet", sok))
            lay.addLayout(r1)
            for a, v in sorted(areas.items()):
                r2 = QHBoxLayout()
                r2.setContentsMargins(18, 0, 0, 0)
                n2 = QLabel(a)
                n2.setStyleSheet("color: #6b7280; font-size: 8pt;")
                r2.addWidget(n2, stretch=1)
                r2.addWidget(self._pill("OK" if v else "NG" if v is False
                                        else "not yet", v))
                lay.addLayout(r2)

    def _perf_row(self, lay, name, v, indent=0, bold=False):
        n = v["ok"] + v["ng"]
        pct = 100.0 * v["ok"] / n if n else 0.0
        row = QHBoxLayout()
        row.setContentsMargins(indent, 0, 0, 0)
        nm = QLabel(name)
        nm.setMinimumWidth(140)
        nm.setStyleSheet("font-size: 10pt;"
                         + (" font-weight: 700;" if bold else
                            " color: #6b7280;"))
        row.addWidget(nm)
        bar = QFrame()
        bar.setFixedHeight(10)
        stop = pct / 100
        bar.setStyleSheet(
            "QFrame { border-radius: 5px; background: qlineargradient("
            "x1:0,y1:0,x2:1,y2:0, "
            f"stop:0 #2f9e44, stop:{max(0.0, stop - 0.001):.3f} #51cf66, "
            f"stop:{stop:.3f} #f1ecf7, stop:1 #f1ecf7); }}")
        row.addWidget(bar, stretch=1)
        t = QLabel(f"good {v['ok']}   bad {v['ng']}   {pct:.0f}% good"
                   if n else "-")
        t.setMinimumWidth(170)
        t.setStyleSheet("color: #6b7280; font-size: 9pt;")
        row.addWidget(t)
        lay.addLayout(row)


# ============================================================================
# SCREEN 3 — COMMUNICATION BUILDER (scanner node FIRST, then model/scenes)
# ============================================================================
class ModelCamerasScreen(BaseScreen):
    """The cameras of one model: choose them (live previews, order), then
    tune each one.  The inspection cameras are released while it is open."""

    def __init__(self, master, app, head, on_done=None, start="auto"):
        super().__init__(master, app)
        self.head = head
        self._was_running = app.camera._running
        self._on_done = on_done
        app.camera.release()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.wizard = ModelCameraWizard(app.heads.camera_store(head),
                                        start=start)
        self.wizard.done.connect(self._finish)
        lay.addWidget(self.wizard)

    def _finish(self):
        cb = self._on_done or (lambda: self.app.show_head(
            self.head, announce=False))
        cb()

    def destroy_screen(self):
        try:
            self.wizard.shutdown()
        except Exception:
            pass
        if self._was_running:
            self.app.camera.start()
        super().destroy_screen()


class CameraSetupScreen(BaseScreen):
    """Camera Setup (camera_calibration.CalibrationPanel) inside the app.
    The inspection camera is released while this screen is open."""

    def __init__(self, master, app):
        super().__init__(master, app)
        self._was_running = app.camera._running
        app.camera.release()
        from camera_calibration import CalibrationPanel
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.panel = CalibrationPanel(embedded=True)
        self.panel.back.connect(app.show_home)
        lay.addWidget(self.panel)

    def destroy_screen(self):
        try:
            self.panel.shutdown()
        except Exception:
            pass
        if self._was_running:
            self.app.camera.start()       # inspection camera comes back
        super().destroy_screen()


# ============================================================================
# PLC SETUP  -  the easy way to connect a Siemens S7 PLC to ONE model.
#   1. PLC type + IP  ->  Test connection (says what to fix in TIA Portal)
#   2. a table of every signal the model needs, already numbered
#      (byte 0, 2, 4 ...), with the live PLC value and a Test button
#   3. Save  ->  protocol, connection, heartbeat and every signal field of
#      the model are written for you (same communication.yaml as by hand)
#   "Copy DB layout" gives the PLC programmer the matching data block.
# ============================================================================
PLC_TYPES = [("S7-1200 / S7-1500 / ET 200SP CPU", 0, 1),
             ("S7-300", 0, 2),
             ("S7-400", 0, 3),
             ("Other (enter rack and slot)", None, None)]
PLC_DTYPES = ["INT", "BOOL", "BYTE", "DINT"]
_DT_CODE = {"INT": "W", "BOOL": "X", "BYTE": "B", "DINT": "D", "STRING": "S"}
_DT_SIZE = {"INT": 2, "BOOL": 1, "BYTE": 1, "DINT": 4, "STRING": 256}
_CODE_DT = {v: k for k, v in _DT_CODE.items()}


def plc_error_hint(err, db=1):
    """Plain-English fix for a snap7 error text."""
    e = str(err)
    low = e.lower()
    if any(k in low for k in ("unreachable", "timed out", "timeout",
                              "no route", "connection refused by peer",
                              "no answer")):
        return ("The PLC does not answer.  Check: the PLC is on, the cable "
                "is in, the IP address is right, and this PC is in the same "
                f"network as the PLC.\n({e})")
    if "refused" in low or "function not available" in low or \
            "not available" in low and "item" not in low:
        return ("The PLC refused the access.  In TIA Portal: CPU properties "
                "-> Protection & Security -> Connection mechanisms -> tick "
                "'Permit access with PUT/GET communication', then download "
                f"the hardware configuration.  Also check rack / slot.\n({e})")
    if "out of range" in low or "item not available" in low:
        return (f"DB{db} does not exist, is too short or uses optimized "
                f"access.  In TIA Portal: DB{db} -> Properties -> Attributes "
                "-> untick 'Optimized block access', make it as long as the "
                f"layout (Copy DB layout), download.\n({e})")
    if "snap7" in low and "install" in low:
        return e
    return e


class PlcSetupDialog(QDialog):
    COLS = ["Use", "Signal", "Direction", "Type", "Byte", "Bit",
            "Value / OK", "NG", "PLC now", "Test"]

    def __init__(self, master, app, head):
        super().__init__(master)
        self.app, self.head = app, head
        self.cfg = CommConfig(app.heads, head)
        self.s7 = app.comm_settings.data["s7"]
        self.link = None
        self.rows = []
        self.setWindowTitle(f"PLC Setup  -  {head}")
        self.resize(1180, 760)
        self.setStyleSheet(
            f"QDialog {{ background: {C_BG}; }} QLabel {{ color: #e8eaf6; }}"
            "QTableWidget { background: #0f1228; color: #e8eaf6;"
            " gridline-color: #2a2f55; }"
            "QHeaderView::section { background: #1b1f40; color: #c8c8d0;"
            " padding: 4px; border: none; }"
            "QSpinBox, QComboBox, QLineEdit { background: #1b1f40;"
            " color: white; border: 1px solid #2f3566; border-radius: 4px;"
            " padding: 2px 4px; }"
            "QCheckBox { color: #e8eaf6; }")
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 10)

        # ---- 1. connection ---------------------------------------------------
        t1 = QLabel("1.  Connect to the PLC")
        t1.setStyleSheet("font-size: 13pt; font-weight: bold;")
        root.addWidget(t1)
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("PLC type"))
        self.ptype = QComboBox()
        for name, _, _ in PLC_TYPES:
            self.ptype.addItem(name)
        r1.addWidget(self.ptype)
        r1.addWidget(QLabel("IP address"))
        self.ip = QLineEdit(str(self.s7.get("ip", "")))
        self.ip.setFixedWidth(140)
        self.ip.setPlaceholderText("172.17.21.10")
        r1.addWidget(self.ip)
        r1.addWidget(QLabel("Rack"))
        self.rack = QSpinBox()
        self.rack.setRange(0, 7)
        self.rack.setValue(int(self.s7.get("rack", 0)))
        r1.addWidget(self.rack)
        r1.addWidget(QLabel("Slot"))
        self.slot = QSpinBox()
        self.slot.setRange(0, 31)
        self.slot.setValue(int(self.s7.get("slot", 1)))
        r1.addWidget(self.slot)
        r1.addWidget(QLabel("Data block  DB"))
        self.db = QSpinBox()
        self.db.setRange(1, 65535)
        r1.addWidget(self.db)
        r1.addWidget(styled_btn(self, "Test connection", self.test_connection,
                                color="#3b6ef5"))
        r1.addStretch()
        root.addLayout(r1)
        self.conn_lbl = QLabel("Not tested yet.")
        self.conn_lbl.setWordWrap(True)
        self.conn_lbl.setStyleSheet(f"color: {C_MUTED};")
        root.addWidget(self.conn_lbl)
        self.ptype.currentIndexChanged.connect(self._ptype_changed)
        self._ptype_from_rack_slot()

        # ---- 2. signals ------------------------------------------------------
        t2r = QHBoxLayout()
        t2 = QLabel(f"2.  Signals of model '{head}'")
        t2.setStyleSheet("font-size: 13pt; font-weight: bold;")
        t2r.addWidget(t2)
        t2r.addStretch()
        t2r.addWidget(styled_btn(self, "Number automatically", self.auto_number,
                                 color="#845ef7"))
        t2r.addWidget(styled_btn(self, "Copy DB layout for the PLC programmer",
                                 self.copy_layout, color="#44444e"))
        root.addLayout(t2r)
        info = QLabel("All signals are words in ONE data block.  'Direction' "
                      "says who writes it.  Inputs start the action when the "
                      "PLC writes the value shown; outputs are written by "
                      "this PC.  Untick a signal you do not need (only where "
                      "a tick box is shown).  Other models can use the same "
                      "layout: only 'Model number' must differ.")
        info.setWordWrap(True)
        info.setStyleSheet(f"color: {C_MUTED}; font-size: 9pt;")
        root.addWidget(info)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        hh = self.table.horizontalHeader()
        for i in range(len(self.COLS)):
            hh.setSectionResizeMode(i, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        root.addWidget(self.table, stretch=1)

        # ---- 3. save ---------------------------------------------------------
        r3 = QHBoxLayout()
        self.chk_on = QCheckBox("Switch the PLC connection ON after saving")
        self.chk_on.setChecked(True)
        r3.addWidget(self.chk_on)
        self.msg = QLabel("")
        self.msg.setWordWrap(True)
        r3.addWidget(self.msg, stretch=1)
        r3.addWidget(styled_btn(self, "Cancel", self.reject, color="#44444e"))
        r3.addWidget(styled_btn(self, "Save", self.save, color="#2f9e44"))
        root.addLayout(r3)

        self._from_model = None
        self._build_rows()
        if self._from_model:
            self.msg.setText(f"New model: the layout of model "
                             f"'{self._from_model}' was copied (same PLC "
                             "words).  Check the model number, then Save.")
            self.msg.setStyleSheet("color: #ffd43b;")
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._live)
        self._timer.start(400)

    # -- connection -------------------------------------------------------------
    def _ptype_changed(self, i):
        _, rack, slot = PLC_TYPES[i]
        other = rack is None
        self.rack.setEnabled(other)
        self.slot.setEnabled(other)
        if not other:
            self.rack.setValue(rack)
            self.slot.setValue(slot)

    def _ptype_from_rack_slot(self):
        rs = (self.rack.value(), self.slot.value())
        for i, (_, r, s) in enumerate(PLC_TYPES):
            if (r, s) == rs:
                self.ptype.setCurrentIndex(i)
                self._ptype_changed(i)
                return
        self.ptype.setCurrentIndex(len(PLC_TYPES) - 1)
        self._ptype_changed(len(PLC_TYPES) - 1)

    def _say_conn(self, text, ok):
        self.conn_lbl.setText(text)
        self.conn_lbl.setStyleSheet(f"color: {C_OK if ok else C_NG};")

    def test_connection(self):
        ip = self.ip.text().strip()
        if not ip:
            self._say_conn("Enter the IP address of the PLC first.", False)
            return
        self._close_link()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            link = plc_s7.S7Link()
            try:
                link.connect(ip, self.rack.value(), self.slot.value())
            except Exception as e:
                self._say_conn(plc_error_hint(e, self.db.value()), False)
                return
            need = max(2, self._layout_end())
            try:
                link.read_many([plc_s7.Addr(self.db.value(), "B", need - 1)])
            except Exception as e:
                self._say_conn("Connected to the PLC, but reading "
                               f"DB{self.db.value()} failed:\n"
                               + plc_error_hint(e, self.db.value()), False)
                link.disconnect()
                return
            self.link = link
            self._say_conn(f"Connected to {ip}.  DB{self.db.value()} can be "
                           f"read ({need} bytes).  The 'PLC now' column "
                           "shows the live values.", True)
        finally:
            QApplication.restoreOverrideCursor()

    def _close_link(self):
        if self.link is not None:
            self.link.disconnect()
            self.link = None

    def done(self, r):
        self._timer.stop()
        self._close_link()
        super().done(r)

    # -- the signal list ----------------------------------------------------------
    def _specs(self):
        """Every signal this model needs: (key, label, dir, kind, optional)."""
        d = self.cfg.data
        out = [("hb", "Heartbeat  (PC counts 1..100, PLC sees the PC is alive)",
                "out", "counter", True),
               ("sel", "Model number  (PLC selects this model)", "in",
                "select", False),
               ("model", "Model result  (all scenes)", "out", "result",
                False)]
        for p, pc in d["parents"].items():
            out += [(f"trig/{p}", f"Scene '{p}'  -  start inspection",
                     "in", "trigger", False),
                    (f"ack/{p}", f"Scene '{p}'  -  picture taken (ACK)",
                     "out", "single", True),
                    (f"res/{p}", f"Scene '{p}'  -  result", "out", "result",
                     False)]
            for c in pc["children"]:
                out.append((f"area/{p}/{c}", f"      area '{c}'  -  result",
                            "out", "result", True))
        if self.cfg.qr_required():
            out += [("qr_req", "QR  -  read request to PLC (REQ)", "out",
                     "single", False),
                    ("qr_trig", "QR  -  PLC says: read now (TRIGGER)", "in",
                     "trigger", False),
                    ("qr_res", "QR  -  read result", "out", "result", False)]
        out.append(("text", "Part barcode / QR text  (STRING[254])", "out",
                    "text", True))
        return out

    def _existing(self):
        """What the model already has, as {key: (Addr, v1, v2, used)}."""
        d, ex = self.cfg.data, {}

        def cond(key, text, ack_key=None):
            try:
                c = plc_s7.parse_condition(text)
            except ValueError:
                return
            ex[key] = (c.addr, c.value, None, True)
            if ack_key:
                ex[ack_key] = ((c.ack[0][0], c.ack[0][1], None, True)
                               if c.ack else (None, 1, None, False))

        def res(key, ok, ng):
            try:
                a, v1 = plc_s7.parse_writes(ok)[0]
                b, v2 = plc_s7.parse_writes(ng)[0]
            except (ValueError, IndexError):
                return
            if a.key == b.key:
                ex[key] = (a, v1, v2, True)

        def single(key, text):
            try:
                a, v = plc_s7.parse_writes(text)[0]
                ex[key] = (a, v, None, True)
            except (ValueError, IndexError):
                pass
        cond("sel", d["head"].get("SELECT"))
        res("model", d["head"].get("OK"), d["head"].get("NG"))
        for p, pc in d["parents"].items():
            cond(f"trig/{p}", pc.get("PLC"), f"ack/{p}")
            res(f"res/{p}", pc.get("OK"), pc.get("NG"))
            for c, cc in pc["children"].items():
                if not pc.get("area_wise", True):
                    ex[f"area/{p}/{c}"] = (None, 1, 2, False)
                else:
                    res(f"area/{p}/{c}", cc.get("OK"), cc.get("NG"))
        single("qr_req", d["qr"].get("REQ"))
        cond("qr_trig", d["qr"].get("TRIGGER"))
        res("qr_res", d["qr"].get("OK"), d["qr"].get("NG"))
        hb = str(self.s7["heartbeat"].get("address", "") or "")
        try:
            if hb:
                ex["hb"] = (plc_s7.parse_addr(hb), 0, None, True)
            elif self.app.engine.protocol == "siemens_s7":
                ex["hb"] = (None, 0, None, False)   # switched off on purpose
        except ValueError:
            pass
        pre = str(self.app.heads.get_scanner(self.head).get("prefix", ""))
        try:
            ex["text"] = (plc_s7.parse_addr(pre.rstrip("=")), 0, None, True) \
                if pre.endswith("=") else (None, 0, None, False)
        except ValueError:
            ex["text"] = (None, 0, None, False)
        return ex

    def _build_rows(self):
        specs = self._specs()
        ex = self._existing()
        dbs = [v[0].db for v in ex.values() if v[0] is not None]
        self.db.setValue(dbs[0] if dbs else 1)
        heads = self.app.heads.list_heads()
        job = (heads.index(self.head) + 1) if self.head in heads else 1
        self.table.setRowCount(len(specs))
        for i, (key, label, dirn, kind, optional) in enumerate(specs):
            r = {"key": key, "dir": dirn, "kind": kind, "label": label,
                 "optional": optional}
            use = QCheckBox()
            use.setChecked(True)
            if not optional:
                use.setEnabled(False)
            r["use"] = use
            box = QWidget()
            bl = QHBoxLayout(box)
            bl.setContentsMargins(6, 0, 0, 0)
            bl.addWidget(use)
            self.table.setCellWidget(i, 0, box)
            it = QTableWidgetItem(label)
            it.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.table.setItem(i, 1, it)
            dt = QTableWidgetItem("PLC  ->  PC" if dirn == "in"
                                  else "PC  ->  PLC")
            dt.setFlags(Qt.ItemFlag.ItemIsEnabled)
            dt.setForeground(QColor("#74c0fc" if dirn == "in" else "#ffd43b"))
            self.table.setItem(i, 2, dt)
            if kind == "text":
                typ = QComboBox()
                typ.addItem("STRING")
                typ.setEnabled(False)
            else:
                typ = QComboBox()
                typ.addItems(PLC_DTYPES)
            r["type"] = typ
            self.table.setCellWidget(i, 3, typ)
            byte, bit = QSpinBox(), QSpinBox()
            byte.setRange(0, 65534)
            bit.setRange(0, 7)
            r["byte"], r["bit"] = byte, bit
            self.table.setCellWidget(i, 4, byte)
            self.table.setCellWidget(i, 5, bit)
            v1 = QSpinBox()
            v1.setRange(-32768, 65535)
            r["v1"] = v1
            v2 = None
            if kind == "result":
                v2 = QSpinBox()
                v2.setRange(-32768, 65535)
                self.table.setCellWidget(i, 7, v2)
            r["v2"] = v2
            if kind in ("counter", "text"):
                v1.setEnabled(False)
                v1.setSpecialValueText(" ")
                v1.setMinimum(-32768)
                v1.setValue(-32768)
            self.table.setCellWidget(i, 6, v1)
            live = QLabel("")
            live.setAlignment(Qt.AlignmentFlag.AlignCenter)
            r["live"] = live
            self.table.setCellWidget(i, 8, live)
            if dirn == "out" and kind not in ("counter", "text"):
                tb = QWidget()
                tl = QHBoxLayout(tb)
                tl.setContentsMargins(2, 0, 2, 0)
                if kind == "result":
                    for name, w in (("OK", v1), ("NG", v2)):
                        b = QPushButton(name)
                        b.setFixedWidth(40)
                        b.clicked.connect(lambda _=False, rr=r, ww=w:
                                          self.test_write(rr, ww.value()))
                        tl.addWidget(b)
                else:
                    b = QPushButton("Write")
                    b.clicked.connect(lambda _=False, rr=r:
                                      self.test_write(rr, rr["v1"].value()))
                    tl.addWidget(b)
                b0 = QPushButton("0")
                b0.setFixedWidth(30)
                b0.setToolTip("Write 0 (clear)")
                b0.clicked.connect(lambda _=False, rr=r: self.test_write(rr, 0))
                tl.addWidget(b0)
                self.table.setCellWidget(i, 9, tb)
            # defaults ...
            if kind == "select":
                v1.setValue(job)
            elif kind == "trigger":
                v1.setValue(1)
            elif kind == "single":
                v1.setValue(1)
            elif kind == "result":
                v1.setValue(1)
                v2.setValue(2)
            if key == "text":
                use.setChecked(False)
            # ... or what is saved
            if key in ex:
                a, e1, e2, used = ex[key]
                use.setChecked(bool(used))
                if a is not None:
                    typ.setCurrentText(_CODE_DT.get(a.kind, "INT"))
                    byte.setValue(a.start)
                    bit.setValue(a.bit)
                    if kind not in ("counter", "text"):
                        v1.setValue(int(e1))
                        if v2 is not None and e2 is not None:
                            v2.setValue(int(e2))
            r["has_addr"] = key in ex and ex[key][0] is not None
            typ.currentTextChanged.connect(lambda _t, rr=r: self._row_state(rr))
            use.toggled.connect(lambda on, rr=r: self._use_toggled(rr, on))
            self.rows.append(r)
            self._row_state(r)
        own = [k for k, v in ex.items() if k != "hb" and v[0] is not None]
        if not own:
            self._copy_layout_of_other_model()
        missing = [r for r in self._used() if not r["has_addr"]]
        if missing:
            if len(missing) == len(self._used()):
                self.auto_number()         # nothing anywhere: a clean layout
            else:
                self._number_after(missing)
        self._check()

    def _copy_layout_of_other_model(self):
        """A new model takes the addresses of a model that is already set
        up: same scene = same bytes (one PLC program for every model).
        Only the model number is this model's own."""
        for h in self.app.heads.list_heads():
            if h == self.head:
                continue
            other = PlcSetupDialog.__new__(PlcSetupDialog)
            other.app, other.head, other.s7 = self.app, h, self.s7
            other.cfg = CommConfig(self.app.heads, h)
            ex = other._existing()
            if not any(k != "hb" and v[0] is not None for k, v in ex.items()):
                continue
            for r in self.rows:
                v = ex.get(r["key"])
                if v is None or r["key"] == "hb":
                    continue
                if v[0] is None:                  # switched off there too
                    if not v[3] and r["optional"]:
                        r["use"].setChecked(False)
                    continue
                a, e1, e2, used = v
                self.db.setValue(a.db)
                r["use"].setChecked(bool(used))
                r["type"].setCurrentText(_CODE_DT.get(a.kind, "INT"))
                r["byte"].setValue(a.start)
                r["bit"].setValue(a.bit)
                if r["kind"] not in ("counter", "text", "select"):
                    r["v1"].setValue(int(e1))
                    if r["v2"] is not None and e2 is not None:
                        r["v2"].setValue(int(e2))
                r["has_addr"] = True
            self._from_model = h
            return

    def _number_after(self, rows):
        """Give `rows` free bytes after everything already placed."""
        placed = [r for r in self._used() if r["has_addr"]]
        pos = max([self._addr(r).start + self._addr(r).size for r in placed]
                  or [0])
        pos += pos % 2
        for r in rows:
            r["byte"].setValue(pos)
            r["bit"].setValue(0)
            r["has_addr"] = True
            pos += max(2, _DT_SIZE[r["type"].currentText()])

    def _row_state(self, r):
        on = r["use"].isChecked()
        is_bool = r["type"].currentText() == "BOOL"
        r["bit"].setEnabled(on and is_bool)
        for w in ("type", "byte"):
            r[w].setEnabled(on and not (w == "type" and r["kind"] == "text"))
        if r["kind"] not in ("counter", "text"):
            r["v1"].setEnabled(on)
            r["v1"].setRange(0 if is_bool else -32768, 1 if is_bool else 65535)
        if r["v2"] is not None:
            r["v2"].setEnabled(on)
            r["v2"].setRange(0 if is_bool else -32768, 1 if is_bool else 65535)
        self._check()

    def _use_toggled(self, r, on):
        # the areas of one scene go together (all sent, or none)
        if r["key"].startswith("area/"):
            scene = r["key"].split("/")[1]
            for o in self.rows:
                if o is not r and o["key"].startswith(f"area/{scene}/") \
                        and o["use"].isChecked() != on:
                    o["use"].setChecked(on)
        self._row_state(r)

    # -- addresses ------------------------------------------------------------------
    def _addr(self, r):
        t = r["type"].currentText()
        if t == "STRING":
            return plc_s7.Addr(self.db.value(), "S", r["byte"].value(),
                               maxlen=254)
        return plc_s7.Addr(self.db.value(), _DT_CODE[t], r["byte"].value(),
                           r["bit"].value() if t == "BOOL" else 0)

    def _used(self):
        return [r for r in self.rows if r["use"].isChecked()]

    def _layout_end(self):
        ends = [self._addr(r).start + self._addr(r).size for r in self._used()]
        return max(ends) if ends else 2

    def auto_number(self):
        """Bytes 0, 2, 4 ... in the order of the list; the text last."""
        pos = 0
        texts = []
        for r in self._used():
            if r["kind"] == "text":
                texts.append(r)
                continue
            t = r["type"].currentText()
            r["byte"].setValue(pos)
            r["bit"].setValue(0)
            r["has_addr"] = True
            pos += max(2, _DT_SIZE[t])
        for r in texts:
            r["byte"].setValue(pos)
            r["has_addr"] = True
            pos += _DT_SIZE["STRING"]
        self._check()

    def _check(self):
        """Mark overlapping addresses red.  Returns the problems."""
        if not self.rows:
            return []
        bad = []
        used = self._used()
        spans = []
        for r in used:
            a = self._addr(r)
            spans.append((r, a.start, a.start + a.size,
                          a.bit if a.kind == "X" else None))
        clash = set()
        for i in range(len(spans)):
            for j in range(i + 1, len(spans)):
                ri, s1, e1, b1 = spans[i]
                rj, s2, e2, b2 = spans[j]
                if s1 < e2 and s2 < e1 and not (
                        b1 is not None and b2 is not None and b1 != b2):
                    clash |= {id(ri), id(rj)}
                    bad.append(f"'{ri['label'].strip()}' and "
                               f"'{rj['label'].strip()}' use the same bytes")
        for r in self.rows:
            r["byte"].setStyleSheet(
                "background: #5c1d2a;" if id(r) in clash else "")
        if bad:
            self.msg.setText("Overlap: " + bad[0] +
                             "  -  change a byte or press 'Number "
                             "automatically'.")
            self.msg.setStyleSheet(f"color: {C_NG};")
        else:
            self.msg.setText(f"DB{self.db.value()} needs "
                             f"{self._layout_end()} bytes.")
            self.msg.setStyleSheet(f"color: {C_MUTED};")
        return bad

    # -- live values / test ---------------------------------------------------------
    def _live(self):
        self._check()
        if self.link is None:
            return
        rows = self._used()
        try:
            vals = self.link.read_many([self._addr(r) for r in rows])
        except Exception as e:
            self.link = None
            self._say_conn("Connection lost: " + plc_error_hint(
                e, self.db.value()), False)
            return
        for r in rows:
            v = vals.get(self._addr(r).key)
            txt = (repr(v) if r["kind"] == "text" else
                   str(int(v)) if isinstance(v, bool) else str(v))
            r["live"].setText(txt)
            hit = r["dir"] == "in" and v is not None and \
                r["kind"] in ("select", "trigger") and \
                int(v) == r["v1"].value()
            r["live"].setStyleSheet(
                f"color: {C_OK}; font-weight: bold;" if hit else "")
        for r in self.rows:
            if not r["use"].isChecked():
                r["live"].setText("")

    def test_write(self, r, value):
        if self.link is None:
            self._say_conn("Press 'Test connection' first.", False)
            return
        try:
            a = self._addr(r)
            self.link.write(a, bool(value) if a.kind == "X" else int(value))
        except Exception as e:
            self._say_conn("Write failed: " + plc_error_hint(
                e, self.db.value()), False)

    # -- DB layout for the PLC programmer ------------------------------------------
    def copy_layout(self):
        tia = {"INT": "Int", "BOOL": "Bool", "BYTE": "Byte", "DINT": "DInt",
               "STRING": "String[254]"}
        lines = [f"Data block DB{self.db.value()}   (model '{self.head}')",
                 "Properties -> Attributes: 'Optimized block access' OFF.",
                 "CPU: 'Permit access with PUT/GET communication' ON.", "",
                 f"{'Offset':<8}{'Name':<34}{'Type':<13}Written by   Values"]
        for r in sorted(self._used(), key=lambda r: (self._addr(r).start,
                                                      self._addr(r).bit)):
            a = self._addr(r)
            t = r["type"].currentText()
            name = re.sub(r"[^A-Za-z0-9]+", "_", r["label"].split("(")[0]
                          .strip().replace("-", " ")).strip("_")[:32]
            k = r["kind"]
            vals = ("counts 1..100" if k == "counter" else
                    "text" if k == "text" else
                    f"model {self.head} = {r['v1'].value()}" if k == "select"
                    else f"{r['v1'].value()} = start" if k == "trigger" else
                    f"OK = {r['v1'].value()}, NG = {r['v2'].value()}"
                    if k == "result" else f"{r['v1'].value()}")
            off = f"{a.start}.{a.bit if a.kind == 'X' else 0}"
            lines.append(f"{off:<8}"
                         f"{name:<34}{tia[t]:<13}"
                         f"{'PLC' if r['dir'] == 'in' else 'PC':<13}{vals}")
        lines += ["", "The PLC must set the result / ACK words back to 0 "
                      "itself (e.g. when it drops the start signal)."]
        text = "\n".join(lines)
        QApplication.clipboard().setText(text)
        Message.info(self, "DB layout copied",
                     "The layout is on the clipboard - paste it into an "
                     "e-mail or a note for the PLC programmer.\n\n" + text)

    # -- save -----------------------------------------------------------------------------
    def save(self):
        ip = self.ip.text().strip()
        if not ip:
            self._say_conn("Enter the IP address of the PLC.", False)
            return
        if self._check():
            return
        R = {r["key"]: r for r in self.rows}
        on = lambda k: k in R and R[k]["use"].isChecked()     # noqa: E731

        def a(k):
            return self._addr(R[k]).text

        def val(k, w="v1"):
            return int(R[k][w].value())

        def res(k):
            return f"{a(k)}={val(k)}", f"{a(k)}={val(k, 'v2')}"
        d = self.cfg.data
        d["head"]["SELECT"] = f"{a('sel')}={val('sel')}"
        d["head"]["OK"], d["head"]["NG"] = res("model")
        for p, pc in d["parents"].items():
            trig = f"{a(f'trig/{p}')}={val(f'trig/{p}')}"
            if on(f"ack/{p}"):
                trig += f" > {a(f'ack/{p}')}={val(f'ack/{p}')}"
            pc["PLC"] = trig
            pc["OK"], pc["NG"] = res(f"res/{p}")
            areas = [c for c in pc["children"] if on(f"area/{p}/{c}")]
            pc["area_wise"] = bool(areas)
            for c, cc in pc["children"].items():
                if c in areas:
                    cc["OK"], cc["NG"] = res(f"area/{p}/{c}")
        if "qr_req" in R:
            d["qr"]["REQ"] = f"{a('qr_req')}={val('qr_req')}"
            d["qr"]["TRIGGER"] = f"{a('qr_trig')}={val('qr_trig')}"
            d["qr"]["OK"], d["qr"]["NG"] = res("qr_res")
        bad = [b for b in station_extras.signal_problems(
            d, self.app.heads.camera_qr_enabled(self.head),
            other_signals(self.app, self.head), True)
            if "Select signal" in b]
        if bad:
            Message.error(self, "MODEL NUMBER ALREADY USED",
                          "Not saved: " + bad[0])
            return
        self.cfg.save()
        sc = self.app.heads.get_scanner(self.head)
        if on("text"):
            self.app.heads.set_scanner(self.head, prefix=f"{a('text')}=",
                                       send_to_client=True)
        elif str(sc.get("prefix", "")).upper().startswith("DB"):
            self.app.heads.set_scanner(self.head, prefix="")
        s7 = self.s7
        s7.update(ip=ip, rack=self.rack.value(), slot=self.slot.value())
        s7["heartbeat"]["address"] = a("hb") if on("hb") else ""
        self.app.comm_settings.save()
        self._close_link()
        eng = self.app.engine
        if eng.protocol != "siemens_s7":
            eng.set_protocol("siemens_s7")
        elif eng.enabled:
            eng.stop()
            eng.start()
        if self.chk_on.isChecked() and not eng.enabled:
            eng.start()
        self.app.comm_log.add("EVT", f"PLC Setup saved for '{self.head}' "
                                     f"(S7 {ip}, DB{self.db.value()})")
        self.accept()
        Message.info(self.parentWidget(), "PLC Setup saved",
                     f"Model '{self.head}' now talks to the PLC {ip}.\n"
                     + ("The PLC connection is ON." if eng.enabled else
                        "Switch the connection ON in the Connection Monitor."))


class CommScreen(BaseScreen):
    def __init__(self, master, app, head_name):
        super().__init__(master, app)
        self.head = head_name
        self.cfg = CommConfig(app.heads, head_name)
        self.current_sel = None
        self.form_vars = {}
        self._suppress_sel = False

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        top = QHBoxLayout()
        top.addWidget(styled_btn(self, "Back to Model",
                                 lambda: app.show_head(head_name,
                                                       announce=False),
                                 color="#44444e"))
        t = QLabel(f"COMMUNICATION —  {head_name}")
        t.setStyleSheet("color: white; font-size: 14pt; font-weight: bold;")
        top.addWidget(t)
        top.addStretch()
        # which protocol talks to the machine (global for every model)
        pl_ = QLabel("Protocol:")
        pl_.setStyleSheet("color: #c8c8d0; font-size: 10pt;")
        top.addWidget(pl_)
        self.proto = CVar(QComboBox())
        self.proto.setup(comm_protocols(app), app.engine.protocol)
        self.proto.c.setMinimumWidth(260)
        self.proto.c.setToolTip(
            "TCP server: the machine sends / receives text lines.\n"
            "Siemens S7 PLC: we read / write data-block addresses "
            "(DB1.DBW4 ...).\nPLC IP, rack, slot and heartbeat: "
            "Connection Monitor.")
        self.proto.c.currentIndexChanged.connect(self._proto_changed)
        top.addWidget(self.proto.c)
        if app.engine.protocol == "siemens_s7":      # old PLC mode
            top.addWidget(styled_btn(self, "PLC Setup (Siemens)",
                                     self.open_plc_setup,
                                     color="#2f9e44"))
        top.addWidget(styled_btn(self, "Copy from Model",
                                 self.copy_from_model, color="#44444e"))
        top.addWidget(styled_btn(self, "Connection Monitor",
                                 lambda: CommMonitor(self, app).show(),
                                 color="#845ef7"))
        _mes_on = app.heads.get_mes(head_name).get("enabled")
        top.addWidget(styled_btn(
            self, "MES Config", self.open_mes_cfg,
            color="#0ca678" if _mes_on else "#44444e"))
        top.addWidget(styled_btn(self, "Show YAML", self.show_yaml,
                                 color="#3b6ef5"))
        root.addLayout(top)

        self.progress_lbl = QLabel("")
        self.progress_lbl.setStyleSheet("color: #ffd43b; font-size: 11pt;"
                                        " font-weight: bold;")
        root.addWidget(self.progress_lbl)
        self.remaining_lbl = QLabel("")
        self.remaining_lbl.setStyleSheet(f"color: {C_MUTED};"
                                         " font-size: 9pt;")
        self.remaining_lbl.setWordWrap(True)
        root.addWidget(self.remaining_lbl)

        body = QHBoxLayout()
        root.addLayout(body, stretch=1)
        left = panel()
        llay = QVBoxLayout(left)
        llay.setContentsMargins(8, 6, 8, 8)
        lt = QLabel("STRUCTURE - done / missing / optional")
        lt.setStyleSheet(f"color: {C_MUTED}; font-weight: bold;")
        lt.setAlignment(Qt.AlignmentFlag.AlignCenter)
        llay.addWidget(lt)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.itemSelectionChanged.connect(self._on_tree_select)
        llay.addWidget(self.tree, stretch=1)
        body.addWidget(left, stretch=1)

        self.form_holder = panel()
        self.form_holder.setFixedWidth(520)
        self.form_lay = QVBoxLayout(self.form_holder)
        self.form_lay.setContentsMargins(0, 0, 0, 0)
        body.addWidget(self.form_holder)
        self.refresh_tree(select=("scanner",))

    def copy_from_model(self):
        if copy_settings(self, self.app, self.head, ("comm",)):
            self.app.after(0, lambda: self.app.show_comm(self.head))

    def open_plc_setup(self):
        if PlcSetupDialog(self, self.app, self.head).exec():
            self.app.after(0, lambda: self.app.show_comm(self.head))

    def _proto_changed(self, *_):
        proto = self.proto.get()
        if proto == self.app.engine.protocol:
            return
        self.app.engine.set_protocol(proto)       # saved; restarts if ON
        if proto == "siemens_s7":
            Message.info(self, "Siemens S7 PLC",
                         "Protocol set to Siemens S7.\n\n"
                         "1. Connection Monitor: enter the PLC IP, rack and "
                         "slot, press Save, then switch the connection ON.\n"
                         "2. On this page write PLC addresses in the "
                         "signal fields, for example\n"
                         "   IN:   DB1.DBW4=1 > DB1.DBW10=1\n"
                         "   OUT:  DB1.DBW6=1")
        # rebuild the page so the hints of the new protocol are shown
        self.app.after(0, lambda: self.app.show_comm(self.head))

    # ------------------------------------------------------------------
    def _node_status(self, kind, p=None, c=None):
        d = self.cfg.data
        if kind == "scanner":
            # quick-input scanning has nothing that can be left blank
            return (True, [])
        if kind == "events":
            return (True, [])        # all optional
        if kind == "qr":
            miss = [f for f in CommConfig.QR_FIELDS
                    if not str(d["qr"].get(f, "")).strip()]
            return (len(miss) == 0, miss)
        if kind == "head":
            miss = [f for f in CommConfig.HEAD_FIELDS
                    if not str(d["head"].get(f, "")).strip()]
        elif kind == "parent":
            miss = [f for f in CommConfig.PARENT_FIELDS
                    if not str(d["parents"][p].get(f, "")).strip()]
        else:
            cc = d["parents"][p]["children"][c]
            miss = [f for f in CommConfig.CHILD_FIELDS
                    if not str(cc.get(f, "")).strip()]
        return (len(miss) == 0, miss)

    def _mk_item(self, parent, iid, text, tag, sel_tuple):
        it = QTreeWidgetItem([text])
        colors = {"done": "#69db7c", "todo": "#ff8787",
                  "optional": "#6b6b75"}
        it.setForeground(0, QBrush(QColor(colors[tag])))
        it.setData(0, Qt.ItemDataRole.UserRole, sel_tuple)
        it.setData(0, Qt.ItemDataRole.UserRole + 1, iid)
        if parent is None:
            self.tree.addTopLevelItem(it)
        else:
            parent.addChild(it)
        self._items[iid] = it
        return it

    def refresh_tree(self, select=None):
        sel = select or self.current_sel
        self._suppress_sel = True
        self.tree.clear()
        self._items = {}

        def label(name, done, miss):
            return f"{'OK' if done else 'X'}  {name}" + \
                   ("" if done else f"   (left: {', '.join(miss)})")

        # scanner node FIRST — it runs before the scenes
        sc = self.app.heads.get_scanner(self.head)
        done, miss = self._node_status("scanner")
        sc_name = ("BARCODE SCANNER (step 1 — before scenes)"
                   if sc.get("enabled") else
                   "BARCODE SCANNER (disabled)")
        self._mk_item(None, "scanner",
                      (label(sc_name, done, miss) if sc.get("enabled")
                       else f"–  {sc_name}"),
                      (("done" if done else "todo")
                       if sc.get("enabled") else "optional"),
                      ("scanner",))

        if self.app.heads.camera_qr_enabled(self.head):
            master = self.app.heads.get_master_qr(self.head)
            if master:
                done, miss = self._node_status("qr")
                self._mk_item(
                    None, "qr",
                    label(f"CAMERA QR  (master '{master['name']}' — "
                          "request / trigger / result)", done, miss),
                    "done" if done else "todo", ("qr",))
            else:
                self._mk_item(None, "qr",
                              "–  CAMERA QR (no master QR yet — add one "
                              "in a scene)", "optional", ("qr",))

        ev = self.cfg.data["events"]
        n_ev = sum(1 for k in CommConfig.EVENT_FIELDS
                   if str(ev.get(k, "")).strip())
        self._mk_item(None, "events",
                      ("OK  MACHINE MESSAGES"
                       if n_ev else
                       "–  MACHINE MESSAGES  (optional)"),
                      "done" if n_ev else "optional", ("events",))

        done, miss = self._node_status("head")
        head_item = self._mk_item(
            None, "head",
            label(f"MODEL  '{self.head}'  (Select-signal + run trigger)",
                  done, miss),
            "done" if done else "todo", ("head",))
        head_item.setExpanded(True)
        for p in self.cfg.data["parents"]:
            done, miss = self._node_status("parent", p)
            pid = f"parent::{p}"
            area_wise = bool(self.cfg.data["parents"][p]
                             .get("area_wise", True))
            ptxt = label(f"scene: {p}", done, miss)
            _st = self.app.heads.camera_store(self.head)
            if _st.has_cameras():
                _sc = _st.scene(p)
                ptxt += (f"   [{_st.cam_name(_sc['cam_id'])}"
                         + (f" - {_sc['profile']}" if _sc["profile"] else "")
                         + "]")
            if not area_wise:
                ptxt += "   [scene-only: trigger runs all areas]"
            p_item = self._mk_item(head_item, pid, ptxt,
                                   "done" if done else "todo",
                                   ("parent", p))
            p_item.setExpanded(True)
            for c in self.cfg.data["parents"][p]["children"]:
                cid = f"child::{p}::{c}"
                if not area_wise:
                    self._mk_item(p_item, cid,
                                  f"–  area: {c}   "
                                  "(optional — area-wise results off)",
                                  "optional", ("child", p, c))
                else:
                    done, miss = self._node_status("child", p, c)
                    self._mk_item(p_item, cid, label(f"area: {c}",
                                                     done, miss),
                                  "done" if done else "todo",
                                  ("child", p, c))
        self.tree.expandAll()

        dn, total, missing = self.cfg.progress()
        self.progress_lbl.setText(
            f"Progress: {dn} / {total} fields configured"
            + ("   —  COMPLETE OK" if dn == total else ""))
        self.remaining_lbl.setText(
            "" if not missing else "Still left:  " + ",  ".join(missing))
        if sel:
            iid = {"scanner": "scanner", "qr": "qr", "head": "head",
                   "events": "events",
                   "parent": f"parent::{sel[1]}" if len(sel) > 1 else None,
                   "child": (f"child::{sel[1]}::{sel[2]}"
                             if len(sel) > 2 else None)}[sel[0]]
            if iid and iid in self._items:
                self.tree.setCurrentItem(self._items[iid])
                self.tree.scrollToItem(self._items[iid])
        self._suppress_sel = False
        self._build_form(sel or ("scanner",))

    def _on_tree_select(self):
        if self._suppress_sel:
            return
        items = self.tree.selectedItems()
        if not items:
            return
        sel = items[0].data(0, Qt.ItemDataRole.UserRole)
        if sel:
            self._build_form(tuple(sel))

    # ------------------------------------------------------------------
    def _clear_form(self):
        clear_layout(self.form_lay)
        self.form_vars = {}

    def _add_field(self, lay, label, initial, hint=""):
        row = QHBoxLayout()
        row.setContentsMargins(12, 4, 12, 0)
        l = QLabel(label)
        l.setStyleSheet("color: #c8c8d0;")
        l.setMinimumWidth(160)
        row.addWidget(l)
        e = QLineEdit(str(initial))
        row.addWidget(e, stretch=1)
        lay.addLayout(row)
        if hint:
            h = QLabel(hint)
            h.setStyleSheet(f"color: {C_FAINT}; font-size: 8pt;")
            h.setContentsMargins(12, 0, 12, 0)
            lay.addWidget(h)
        return SVar(e)

    def _chk(self, lay, text, value):
        c = QCheckBox(text)
        c.setChecked(bool(value))
        w = QWidget()
        wl = QHBoxLayout(w)
        wl.setContentsMargins(12, 2, 12, 2)
        wl.addWidget(c)
        wl.addStretch()
        lay.addWidget(w)
        return BVar(c)

    def _build_form(self, sel):
        self.current_sel = sel
        self._clear_form()
        f = self.form_lay
        kind = sel[0]
        d = self.cfg.data

        def title(text):
            t = QLabel(text)
            t.setStyleSheet("color: white; font-size: 12pt;"
                            " font-weight: bold;")
            t.setAlignment(Qt.AlignmentFlag.AlignCenter)
            t.setContentsMargins(0, 14, 0, 8)
            f.addWidget(t)

        def note(text, color=C_FAINT, size=8):
            n = QLabel(text)
            n.setStyleSheet(f"color: {color}; font-size: {size}pt;")
            n.setWordWrap(True)
            n.setContentsMargins(12, 4, 12, 0)
            f.addWidget(n)

        if kind == "scanner":
            sc = self.app.heads.get_scanner(self.head)
            title("BARCODE SCANNER  (step 1 — before scenes)")
            self.form_vars["enabled"] = self._chk(
                f, "Enable barcode scanner for this model",
                sc.get("enabled"))
            srow = QHBoxLayout()
            srow.setContentsMargins(12, 4, 12, 0)
            sl = QLabel("Part scan source:")
            sl.setStyleSheet("color: #c8c8d0;")
            sl.setMinimumWidth(160)
            srow.addWidget(sl)
            cv = CVar(QComboBox())
            cv.setup(PART_SOURCES, sc.get("source", "scanner"))
            srow.addWidget(cv.c, stretch=1)
            f.addLayout(srow)
            self.form_vars["source"] = cv
            note("Operator ID is ALWAYS scanned with the scanner.  With\n"
                 "'Camera' the PART is read by the camera: add QR scanners\n"
                 "while building a scene and mark ONE as master; a CAMERA QR\n"
                 "node then appears here for the client signals.",
                 color="#f59f00")
            note("No device to pick.  A scan opens a floating input box\n"
                 "on top of everything that holds the keyboard — the\n"
                 "cursor stays in it and nothing else can be typed into\n"
                 "until Enter.  Any keyboard-wedge scanner works.")
            self.form_vars["prefix"] = self._add_field(
                f, "Prefix for client:", sc.get("prefix", ""),
                "what we send = prefix + barcode")
            self.form_vars["send_to_client"] = self._chk(
                f, "Send barcode to client (auto-sent on scan)",
                sc.get("send_to_client", True))
            self.form_vars["auto_popup"] = self._chk(
                f, "Pop the scan box up automatically each cycle",
                sc.get("auto_popup", True))
            note("If enabled: every cycle needs a SCAN before any\n"
                 "scene can run (sending is attempted on scan,\n"
                 "but a missing client does not block runs). Press\n"
                 "SCAN / F2 on the model page, or use  Scanner  there\n"
                 "for the live scan test.")

        elif kind == "events":
            title("MACHINE MESSAGES  (optional)")
            self.form_vars["ASK_MODEL"] = self._add_field(
                f, "Ask current model:", d["events"].get("ASK_MODEL", ""),
                "client sends this -> we answer with the Select signal\n"
                "of the model that is running now (e.g. md)")
            self.form_vars["BACK"] = self._add_field(
                f, "Back-to-models signal:", d["events"].get("BACK", ""),
                "client sends this exact text -> a popup asks:\n"
                "go back to the model list, or continue")
            self.form_vars["ERROR_PREFIX"] = self._add_field(
                f, "Error message starts with:", d["events"].get("ERROR_PREFIX", ""),
                "e.g. error  -> a client message that starts with it\n"
                "shows an ERROR popup with the text after it")
            self.form_vars["WARN_PREFIX"] = self._add_field(
                f, "Warning message starts with:", d["events"].get("WARN_PREFIX", ""),
                "e.g. warning  -> shows a WARNING popup with the text")
            self.form_vars["MES_FAIL"] = self._add_field(
                f, "MES upload failed signal:", d["events"].get("MES_FAIL", ""),
                "we SEND this instead of the last scene's result when the\n"
                "part could not be uploaded to MES (MES on and connected).\n"
                "Empty: the result is sent as usual.")
            note("In every popup the operator can press  Go back to models  or\n"
                 "Continue.  Continue - or no answer for 10 seconds - sends\n"
                 "this model's Select signal back to the client.\n"
                 "Leave a box empty to switch that message off.")

        elif kind == "qr":
            master = self.app.heads.get_master_qr(self.head)
            title("CAMERA QR  (master scan)")
            if master:
                note(f"Master QR:  '{master['name']}'  (scene "
                     f"'{master['scene']}')  ·  "
                     f"{'region set' if master.get('roi_norm') else 'full frame'}"
                     f"  ·  {QrRules.from_dict(master).describe()}",
                     color="#74c0fc", size=9)
            self.form_vars["REQ"] = self._add_field(
                f, "Out to client / request:", d["qr"].get("REQ", ""),
                "sent when the operator presses SCAN QR CODE -\n"
                "tells the client to present the part")
            self.form_vars["TRIGGER"] = self._add_field(
                f, "In from client / trigger:", d["qr"].get("TRIGGER", ""),
                "client sends it when the part is in position -> the\n"
                "camera reads the QR now (also works without the button)")
            self.form_vars["OK"] = self._add_field(
                f, "Out to client / read OK:", d["qr"].get("OK", ""),
                "sent when the QR was read (and matched length/start)")
            self.form_vars["NG"] = self._add_field(
                f, "Out to client / read NG:", d["qr"].get("NG", ""),
                "sent when the QR could not be read reliably")
            note("Each cycle the operator presses SCAN QR CODE on the model\n"
                 "page.  If no trigger is set (or no client is connected)\n"
                 "the camera is read immediately.  After a good read the\n"
                 "normal flow continues: MES check, then the barcode\n"
                 "(prefix + value) goes to the client.")

        elif kind == "head":
            title(f"MODEL LEVEL  —  '{self.head}'")
            self.form_vars["SELECT"] = self._add_field(
                f, "Select signal:", d["head"].get("SELECT", ""),
                "two directions: client sends it -> this model opens;\n"
                "you open this model in the UI -> we send it to the client")
            self.form_vars["OK"] = self._add_field(
                f, "Out to client / OK:", d["head"].get("OK", ""),
                "sent when EVERY scene result is OK")
            self.form_vars["NG"] = self._add_field(
                f, "Out to client / NG:", d["head"].get("NG", ""),
                "sent when any scene result is NG")
            note("Connection (IP/port) and handshake are GLOBAL "
                 "— edit them in   Monitor / Connection.")

        elif kind == "parent":
            p = sel[1]
            pc = d["parents"][p]
            title(f"SCENE  —  '{p}'")
            self.form_vars["PLC"] = self._add_field(
                f, "In from client:", pc.get("PLC", ""),
                "when received -> only this scene runs (with ALL areas)")
            self.form_vars["OK"] = self._add_field(
                f, "Out to client / OK:", pc.get("OK", ""),
                "sent when all areas of this scene are OK")
            self.form_vars["NG"] = self._add_field(
                f, "Out to client / NG:", pc.get("NG", ""))
            self.form_vars["area_wise"] = self._chk(
                f, "Send area wise results", pc.get("area_wise", True))
            note("Turn OFF for scene-only communication: the scene\n"
                 "trigger still runs ALL areas, but area OK/NG\n"
                 "fields become optional and are not sent.")
            self.form_vars["combine"] = self._chk(
                f, "Send combined scene result", pc.get("combine", True))

        elif kind == "child":
            p, c = sel[1], sel[2]
            cc = d["parents"][p]["children"][c]
            title(f"AREA  —  '{p} / {c}'")
            if not bool(d["parents"][p].get("area_wise", True)):
                note("Scene-only mode: area-wise results are "
                     f"OFF for '{p}'.\nThese fields are OPTIONAL "
                     "— the scene trigger already runs this "
                     "area.\nFill them only if you also want "
                     "per-area signals.", color="#f59f00", size=9)
            self.form_vars["PLC"] = self._add_field(
                f, "In from client (optional):", cc.get("PLC", ""),
                "optional — when received, ONLY this area runs")
            self.form_vars["OK"] = self._add_field(
                f, "Out to client / OK:", cc.get("OK", ""),
                "sent when all pins of this area are found in range")
            self.form_vars["NG"] = self._add_field(
                f, "Out to client / NG:", cc.get("NG", ""),
                "sent when pins are missing or shifted too far")

        if self.app.engine.protocol == "siemens_s7":
            if kind in ("head", "parent", "child", "qr"):
                note(S7_SIGNAL_HINT, color="#74c0fc")
            elif kind == "events":
                note("Siemens S7: 'Ask current model' and 'Back' are PLC\n"
                     "inputs like any other (e.g. DB1.DBX1.0).  The PLC sends\n"
                     "no text, so the error / warning prefixes only work with\n"
                     "the TCP protocol.  'MES upload failed' is an OUT write.",
                     color="#74c0fc")
            elif kind == "scanner":
                note("Siemens S7: to write the barcode into a PLC STRING,\n"
                     "set the prefix to the string address, e.g.\n"
                     "DB1.S46.254=", color="#74c0fc")

        btnrow = QHBoxLayout()
        btnrow.setContentsMargins(0, 16, 0, 8)
        btnrow.addStretch()
        btnrow.addWidget(styled_btn(self.form_holder, "Save",
                                    self.save_current, color="#2f9e44"))
        btnrow.addWidget(styled_btn(self.form_holder, "Clear fields",
                                    self.clear_current, color="#e03131"))
        btnrow.addStretch()
        f.addLayout(btnrow)
        f.addStretch()

    # ------------------------------------------------------------------
    def _check_duplicate_triggers(self):
        """Signals used twice in THIS model, and a Select signal that
        another model uses already."""
        # (station_extras)
        return station_extras.signal_problems(
            self.cfg.data, self.app.heads.camera_qr_enabled(self.head),
            other_signals(self.app, self.head),
            self.app.engine.protocol == "siemens_s7")

    def save_current(self):
        sel = self.current_sel
        d = self.cfg.data
        v = {k: (var.get() if isinstance(var, BVar)
                 else var.get().strip())
             for k, var in self.form_vars.items()}
        if sel[0] == "scanner":
            self.app.heads.set_scanner(
                self.head, enabled=bool(v.get("enabled")),
                prefix=v.get("prefix", ""),
                send_to_client=bool(v.get("send_to_client", True)),
                auto_popup=bool(v.get("auto_popup", True)),
                source=v.get("source") or "scanner")
            self.refresh_tree(select=sel)
            return
        old_dups = set(self._check_duplicate_triggers())
        old_data = copy.deepcopy(d)
        if sel[0] == "head":
            d["head"].update({k: v.get(k, "")
                              for k in ("SELECT", "OK", "NG")})
        elif sel[0] == "qr":
            d["qr"].update({k: v.get(k, "") for k in CommConfig.QR_FIELDS})
        elif sel[0] == "events":
            d["events"].update({k: v.get(k, "") for k in CommConfig.EVENT_FIELDS})
        elif sel[0] == "parent":
            pc = d["parents"][sel[1]]
            pc.update({k: v.get(k, "") for k in ("PLC", "OK", "NG")})
            pc["area_wise"] = bool(v.get("area_wise", True))
            pc["combine"] = bool(v.get("combine", True))
        elif sel[0] == "child":
            cc = d["parents"][sel[1]]["children"][sel[2]]
            cc.update({k: v.get(k, "") for k in ("PLC", "OK", "NG")})
        dups = [x for x in self._check_duplicate_triggers()
                if x not in old_dups]
        if dups:                     # not saved; the typed text stays
            self.cfg.data = old_data
            Message.error(self, "SIGNAL ALREADY USED",
                          "Not saved: " + "\n".join(dups))
            return
        self.cfg.save()
        self.refresh_tree(select=sel)

    def clear_current(self):
        for var in self.form_vars.values():
            if isinstance(var, BVar):
                var.set(True)
            else:
                var.set("")

    def open_mes_cfg(self):
        MesDialog(self, self.app, self.head).show()

    def show_yaml(self):
        self.cfg.save()
        win = QDialog(self)
        win.setWindowTitle(f"communication.yaml — {self.head}")
        win.resize(620, 600)
        lay = QVBoxLayout(win)
        txt = QTextEdit()
        txt.setReadOnly(True)
        parts = []
        with open(self.cfg.path) as fh:
            parts.append("# communication.yaml\n" + fh.read())
        sp = self.app.heads.scanner_path(self.head)
        if os.path.isfile(sp):
            with open(sp) as fh:
                parts.append("\n# scanner.yaml\n" + fh.read())
        qp = self.app.heads.qr_path(self.head)
        if os.path.isfile(qp):
            with open(qp) as fh:
                parts.append("\n# qr_scanners.yaml\n" + fh.read())
        mp = self.app.heads.mes_path(self.head)
        if os.path.isfile(mp):
            with open(mp) as fh:
                mes_txt = fh.read()
            mes_txt = re.sub(r"(?m)^(password:).*$", r"\1 '****'", mes_txt)
            parts.append("\n# mes.yaml\n" + mes_txt)
        txt.setPlainText("\n".join(parts))
        lay.addWidget(txt, stretch=1)
        pl = QLabel(self.cfg.path)
        pl.setStyleSheet(f"color: {C_FAINT}; font-size: 8pt;")
        pl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(pl)
        win.show()


# ============================================================================
# QR SCANNER SETTINGS  (step 1 of adding a camera QR scanner to a scene)
# ============================================================================
class QrConfigDialog(QDialog):
    """Name + the two OPTIONAL rules.  Leave a rule empty and it is not
    checked; fill it and a code that breaks it is rejected."""

    def __init__(self, master, default_name, taken_names):
        super().__init__(master)
        self.setWindowTitle("Add QR scanner")
        self.setMinimumWidth(440)
        self.taken = {n.lower() for n in taken_names}
        self.result_cfg = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 14)
        lay.setSpacing(8)
        t = QLabel("QR CODE SETTINGS")
        t.setStyleSheet("color: #ffd43b; font-size: 13pt; font-weight: bold;")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(t)

        grid = QGridLayout()
        self.e_name = QLineEdit(default_name)
        self.e_len = QLineEdit()
        self.e_len.setPlaceholderText("empty = any length")
        self.e_start = QLineEdit()
        self.e_start.setPlaceholderText("empty = any start")
        for i, (label, w) in enumerate([("Name", self.e_name),
                                        ("Length (chars)", self.e_len),
                                        ("Starts with", self.e_start)]):
            l = QLabel(label)
            l.setStyleSheet("color: #c8c8d0;")
            grid.addWidget(l, i, 0)
            grid.addWidget(w, i, 1)
        lay.addLayout(grid)

        n = QLabel("Both rules are optional.  Empty = not checked, the QR is\n"
                   "accepted as read.  Filled = a code that does not match is\n"
                   "rejected (the value it read is shown in the log).\n\n"
                   "Next: mark the region where the QR sits on the live\n"
                   "image (or use the full frame).")
        n.setStyleSheet(f"color: {C_FAINT}; font-size: 8pt;")
        lay.addWidget(n)

        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(styled_btn(self, "Next: select the region", self._ok,
                                 color="#2f9e44"))
        row.addWidget(styled_btn(self, "Cancel", self.reject,
                                 color="#44444e"))
        row.addStretch()
        lay.addLayout(row)

    def _ok(self):
        name = self.e_name.text().strip()
        if not name or "/" in name or "\\" in name:
            Message.warn(self, "Name", "Enter a name (no / or \\).")
            return
        if name.lower() in self.taken:
            Message.warn(self, "Name",
                                f"'{name}' is already used in this scene.")
            return
        ltxt = self.e_len.text().strip()
        if ltxt and (not ltxt.isdigit() or int(ltxt) <= 0):
            Message.warn(self, "Length",
                                "Length must be a positive whole number "
                                "— or empty for 'any'.")
            return
        self.result_cfg = {"name": name,
                           "length": int(ltxt) if ltxt else 0,
                           "starts_with": self.e_start.text().strip()}
        self.accept()


# ============================================================================
# SCREEN 4 — BUILD SCENE (areas with ROI confirm/reset)
# ============================================================================
class RemovePicturesDialog(QDialog):
    """Shows the templates (or masters) as small pictures; the user ticks
    the ones to remove.  self.remove = list of ticked positions, or None."""

    def __init__(self, master, title, what, images):
        super().__init__(master)
        self.setWindowTitle(title)
        self.setModal(True)
        self.resize(640, 520)
        _premium_dialog(self, C_ACCENT)
        self.remove = None
        self._boxes = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(_band(title.upper(), C_ACCENT))
        hint = QLabel(f"Tick each {what} you want to remove, then press "
                      "Remove.")
        hint.setStyleSheet(f"color: {C_MUTED}; font-size: 10pt;"
                           " padding: 8px 18px;")
        lay.addWidget(hint)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        body.setObjectName("rmbody")
        body.setStyleSheet(f"#rmbody {{ background: {C_PANEL}; }}")
        scroll.viewport().setStyleSheet(f"background: {C_PANEL};")
        grid = QGridLayout(body)
        grid.setContentsMargins(18, 8, 18, 8)
        grid.setVerticalSpacing(10)
        for i, img in enumerate(images):
            cb = QCheckBox(f"{what.capitalize()} {i + 1}   "
                           f"({img.shape[1]} x {img.shape[0]} px)")
            cb.setStyleSheet(f"color: {C_TEXT}; font-size: 10pt;")
            pic = QLabel()
            k = min(260.0 / img.shape[1], 130.0 / img.shape[0], 6.0)
            small = cv2.resize(img, (max(8, int(img.shape[1] * k)),
                                     max(8, int(img.shape[0] * k))),
                               interpolation=cv2.INTER_AREA if k < 1
                               else cv2.INTER_NEAREST)
            rgb = np.ascontiguousarray(cv2.cvtColor(small,
                                                    cv2.COLOR_BGR2RGB))
            qi = QImage(rgb.data, rgb.shape[1], rgb.shape[0],
                        3 * rgb.shape[1], QImage.Format.Format_RGB888)
            pic.setPixmap(QPixmap.fromImage(qi.copy()))
            pic.setStyleSheet(f"border: 1px solid {C_LINE};")
            grid.addWidget(cb, i, 0)
            grid.addWidget(pic, i, 1, Qt.AlignmentFlag.AlignLeft)
            self._boxes.append(cb)
        grid.setColumnStretch(1, 1)
        grid.setRowStretch(len(images), 1)
        scroll.setWidget(body)
        lay.addWidget(scroll, 1)
        bb = QHBoxLayout()
        bb.setContentsMargins(18, 10, 18, 14)
        b1 = QPushButton("Cancel")
        apply_btn_color(b1, "#44444e")
        b1.clicked.connect(self.reject)
        b2 = QPushButton("Remove")
        apply_btn_color(b2, C_NG)
        b2.clicked.connect(self._ok)
        for b in (b1, b2):
            b.setMinimumHeight(44)
            bb.addWidget(b)
        lay.addLayout(bb)

    def _ok(self):
        self.remove = [i for i, cb in enumerate(self._boxes)
                       if cb.isChecked()]
        self.accept()


class AiSettingsDialog(QDialog):
    """Every setting of the AI detector for one area.  Only the values the
    user changed are kept (self.result_params); the rest follow the
    detector's own defaults."""

    def __init__(self, master, params):
        super().__init__(master)
        self.setWindowTitle("All AI settings")
        self.setModal(True)
        self.resize(760, 640)
        _premium_dialog(self, C_ACCENT)
        self.result_params = None
        self._rows = []                    # (name, default, widget)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(_band("ALL AI SETTINGS", C_ACCENT))
        hint = QLabel("Change a value only when you know what it does. "
                      "Changed values are shown in green. Score, mode, "
                      "scale, turn and max matches are set on the main "
                      "screen.")
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {C_MUTED}; font-size: 9pt;"
                           " padding: 8px 18px;")
        lay.addWidget(hint)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        body.setObjectName("aibody")
        body.setStyleSheet(f"#aibody {{ background: {C_PANEL}; }}")
        scroll.viewport().setStyleSheet(f"background: {C_PANEL};")
        grid = QGridLayout(body)
        grid.setContentsMargins(18, 6, 18, 6)
        grid.setVerticalSpacing(6)
        params = dict(params or {})
        r = 0
        for name, default, note in ai_fields():
            if name in AI_FORM_KEYS:
                continue
            cur = params.get(name, default)
            l = QLabel(name)
            l.setStyleSheet(f"color: {C_TEXT}; font-size: 9pt;")
            if isinstance(default, bool):
                w = QCheckBox()
                w.setChecked(ai_parse(name, cur, default)
                             if not isinstance(cur, bool) else cur)
                w.toggled.connect(self._mark)
            elif name in AI_CHOICES:
                w = QComboBox()
                w.addItems(AI_CHOICES[name])
                w.setCurrentText(str(cur))
                w.currentIndexChanged.connect(self._mark)
            else:
                w = QLineEdit(self._txt(cur))
                w.setFixedWidth(150)
                w.textChanged.connect(self._mark)
            n = QLabel(note)
            n.setWordWrap(True)
            n.setStyleSheet(f"color: {C_MUTED}; font-size: 8pt;")
            grid.addWidget(l, r, 0)
            grid.addWidget(w, r, 1)
            grid.addWidget(n, r, 2)
            self._rows.append((name, default, w, l))
            r += 1
        grid.setColumnStretch(2, 1)
        scroll.setWidget(body)
        lay.addWidget(scroll, 1)
        bb = QHBoxLayout()
        bb.setContentsMargins(18, 10, 18, 14)
        b1 = QPushButton("Back to defaults")
        apply_btn_color(b1, "#44444e")
        b1.clicked.connect(self._defaults)
        b2 = QPushButton("Cancel")
        apply_btn_color(b2, "#44444e")
        b2.clicked.connect(self.reject)
        b3 = QPushButton("Save")
        apply_btn_color(b3, C_ACCENT)
        b3.clicked.connect(self._save)
        for b in (b1, b2, b3):
            b.setMinimumHeight(44)
            bb.addWidget(b)
        lay.addLayout(bb)
        self._mark()

    @staticmethod
    def _txt(v):
        if isinstance(v, (tuple, list)):
            return ", ".join(f"{x:g}" if isinstance(x, float) else str(x)
                             for x in v)
        return f"{v:g}" if isinstance(v, float) else str(v)

    def _value(self, name, default, w):
        if isinstance(w, QCheckBox):
            return w.isChecked()
        if isinstance(w, QComboBox):
            return w.currentText()
        return ai_parse(name, w.text(), default)

    def _mark(self, *_):
        for name, default, w, l in self._rows:
            try:
                changed = self._value(name, default, w) != default
                bad = False
            except (TypeError, ValueError):
                changed, bad = True, True
            l.setStyleSheet(f"color: {C_NG if bad else C_OK if changed else C_TEXT};"
                            " font-size: 9pt;"
                            + (" font-weight: 700;" if changed else ""))

    def _defaults(self):
        for name, default, w, _l in self._rows:
            if isinstance(w, QCheckBox):
                w.setChecked(default)
            elif isinstance(w, QComboBox):
                w.setCurrentText(str(default))
            else:
                w.setText(self._txt(default))

    def _save(self):
        out = {}
        for name, default, w, _l in self._rows:
            try:
                v = self._value(name, default, w)
            except (TypeError, ValueError):
                Message.warn(self, "Check the value",
                             f"'{name}' is not a valid value.")
                return
            if v != default:
                out[name] = list(v) if isinstance(v, tuple) else v
        self.result_params = out
        self.accept()


class BuildParentScreen(BaseScreen):
    MODE_LIVE = "live"
    MODE_ROI = "roi"
    MODE_TEMPLATE = "template"
    MODE_RESULT = "result"
    MODE_QR = "qr"

    def __init__(self, master, app, head_name, parent_name):
        super().__init__(master, app)
        self.head = head_name
        self.parent_name = parent_name
        self.parent_store = app.heads.get_parent_store(head_name)
        self.child_manager = self.parent_store.get_child_manager(parent_name)
        self.reg = None
        self.template_list = []
        self.temp_reg_list = []
        self.matches = None
        self.child_index = 1
        self.current_child_name = None
        self.current_child_saved = False
        self._editing = None          # name of the saved area being changed
        # picture size of this scene (regions, templates and detection all
        # work on the resized picture)
        self.scene_scale = get_scene_scale(self.parent_store, parent_name)
        # area inside an object of another area:
        #   {"area": name, "object": n, "anchor": [x, y]}  or None
        self.inside = None
        self._teach_frame = None      # picture the region was drawn on
        self._model_pin = float(app.heads.get_settings(head_name)
                                .get("distance_threshold", 20))
        self.region_snapshot = None
        self.mode = self.MODE_LIVE
        self.result_img = None
        self.busy = False
        # camera QR scanners (only when the model's part-scan source = camera)
        self.qr_camera = app.heads.camera_qr_enabled(head_name)
        self.qr_pending = None       # rules typed in, region still to draw
        self._qr_items = app.heads.qr_scanners_for_scene(head_name,
                                                         parent_name)
        self._live_wh = None         # size of the preview frame on the canvas
        self._qr_testing = False
        self.btn_qr_add = self.btn_qr_test = self.btn_qr_del = None
        self.btn_qr_region = self.btn_qr_full = self.btn_qr_cancel = None
        self.qr_list_lbl = None
        # a scene that holds the master QR holds ONLY that QR - no areas
        self.master_scene = any(q["master"] for q in self._qr_items)
        self._area_boxes = []
        if self.qr_camera:
            app.camera.keep_raw = True

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        top = QHBoxLayout()
        top.setSpacing(10)
        top.addWidget(btn_group([styled_btn(self, "Cancel", self.cancel,
                                            color="#44444e")]))
        top.addWidget(screen_title(f"{head_name}  /  {parent_name}"))
        top.addStretch()
        root.addLayout(top)

        # what to do next, always on the same line under the title
        self.status_lbl = QLabel("")
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setStyleSheet(
            f"background: {C_PANEL}; border: 1px solid {C_LINE};"
            " border-radius: 8px; padding: 10px 14px;"
            f" color: {C_TEXT}; font-size: 11pt; font-weight: 600;")
        root.addWidget(self.status_lbl)

        body = QHBoxLayout()
        root.addLayout(body, stretch=1)
        centre = QWidget()
        clay = QVBoxLayout(centre)
        clay.setContentsMargins(0, 0, 4, 0)
        self.canvas = VideoCanvas(centre)
        clay.addWidget(self.canvas, stretch=1)
        clay.addWidget(zoom_controls(centre, self.canvas))
        clay.addStretch()
        body.addWidget(centre, stretch=1)
        self.canvas.on_rect_drawn = lambda r: self._update_buttons()

        right = panel()
        right.setFixedWidth(372)
        rlay = QVBoxLayout(right)
        rlay.setContentsMargins(6, 8, 6, 8)
        rlay.setSpacing(6)
        # all the steps live in a scroll area: on a small screen the boxes
        # keep their own height and you scroll, instead of being squashed
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        ctrl = QWidget()
        ctrl.setStyleSheet("QWidget#ctrl { background: transparent; }")
        ctrl.setObjectName("ctrl")
        clay2 = QVBoxLayout(ctrl)
        clay2.setContentsMargins(0, 0, 4, 0)
        clay2.setSpacing(6)
        scroll.setWidget(ctrl)
        scroll.viewport().setStyleSheet("background: transparent;")
        rlay.addWidget(scroll, stretch=1)

        self._cam_store = app.heads.camera_store(head_name)
        self.cmb_cam = self.cmb_prof = None
        if self._cam_store.has_cameras():
            sec0 = QGroupBox(" CAMERA FOR THIS SCENE ")
            s0 = QVBoxLayout(sec0)
            self.cmb_cam = QComboBox()
            self.cmb_prof = QComboBox()
            for cb in (self.cmb_cam, self.cmb_prof):
                cb.setStyleSheet(
                    f"QComboBox {{ color: {C_TEXT}; background: {C_FIELD};"
                    f" border: 1px solid {C_LINE}; border-radius: 6px;"
                    " padding: 5px 8px; }"
                    f"QComboBox QAbstractItemView {{ color: {C_TEXT};"
                    f" background: {C_PANEL}; }}")
            for sl in self._cam_store.slots():
                self.cmb_cam.addItem(f"Camera {sl['slot']}  -  {sl['name']}",
                                     sl["id"])
            cur = self._cam_store.scene(parent_name)
            self.cmb_cam.setCurrentIndex(max(0, self.cmb_cam.findData(
                cur["cam_id"])))
            self._fill_prof(cur["profile"])
            l1 = QLabel("Camera")
            l2 = QLabel("Settings set (light and picture)")
            for l in (l1, l2):
                l.setStyleSheet("color: #c8c8d0; font-size: 9pt;")
            s0.addWidget(l1)
            s0.addWidget(self.cmb_cam)
            s0.addWidget(l2)
            s0.addWidget(self.cmb_prof)
            self.cmb_cam.currentIndexChanged.connect(self._cam_changed)
            self.cmb_prof.currentIndexChanged.connect(self._prof_changed)
            s0.addWidget(btn_row([
                styled_btn(sec0, "Tune camera", self.tune_camera,
                           color="#44444e"),
                styled_btn(sec0, "Set light reference", self.set_light_ref,
                           color="#44444e")]))
            self.lbl_ref = QLabel("")
            self.lbl_ref.setWordWrap(True)
            self.lbl_ref.setStyleSheet("color: #c8c8d0; font-size: 8pt;")
            s0.addWidget(self.lbl_ref)
            self._show_ref()
            clay2.addWidget(sec0)

        combo_qss = (
            f"QComboBox {{ color: {C_TEXT}; background: {C_FIELD};"
            f" border: 1px solid {C_LINE}; border-radius: 6px;"
            " padding: 5px 8px; }"
            f"QComboBox QAbstractItemView {{ color: {C_TEXT};"
            f" background: {C_PANEL}; }}")
        self._combo_qss = combo_qss
        sec_sz = QGroupBox(" PICTURE SIZE FOR THIS SCENE ")
        ssz = QVBoxLayout(sec_sz)
        self.cmb_scale = QComboBox()
        self.cmb_scale.setStyleSheet(combo_qss)
        for v in SCALES:
            self.cmb_scale.addItem(f"{v:g}x" + ("  (normal)" if v == 1 else ""),
                                   v)
        i = self.cmb_scale.findData(self.scene_scale)
        if i < 0:
            self.cmb_scale.addItem(f"{self.scene_scale:g}x", self.scene_scale)
            i = self.cmb_scale.count() - 1
        self.cmb_scale.setCurrentIndex(i)
        self.cmb_scale.currentIndexChanged.connect(self._scale_changed)
        ssz.addWidget(self.cmb_scale)
        self.scale_hint = QLabel("")
        self.scale_hint.setWordWrap(True)
        self.scale_hint.setStyleSheet("color: #c8c8d0; font-size: 8pt;")
        ssz.addWidget(self.scale_hint)
        clay2.addWidget(sec_sz)

        # the areas of this scene judged against each other
        self.sec_rel = QGroupBox(" AREAS AGAINST EACH OTHER ")
        srl = QVBoxLayout(self.sec_rel)
        self.chk_rel = QCheckBox("Check the distance between the areas")
        self.chk_rel.setStyleSheet(f"color: {C_TEXT}; font-size: 9pt;")
        self.chk_rel.setToolTip(
            "The objects of one area are compared with the objects of the "
            "other areas, in picture pixels.  The whole part may move, but "
            "the areas must stay in place to each other.")
        srl.addWidget(self.chk_rel)
        rl = QHBoxLayout()
        lrl = QLabel("Limit between areas (px)")
        lrl.setStyleSheet("color: #c8c8d0; font-size: 9pt;")
        self.var_srel = FVar(QLineEdit("8"))
        self.var_srel.e.setFixedWidth(72)
        rl.addWidget(lrl)
        rl.addStretch()
        rl.addWidget(self.var_srel.e)
        srl.addLayout(rl)
        self.btn_rel_ref = styled_btn(self.sec_rel, "Set Reference",
                                      self.set_relation_ref, color="#44444e")
        self.btn_rel_ref.setToolTip(
            "Put a GOOD part under the camera and press this.  The places "
            "of all objects of all areas are saved as the reference.")
        srl.addWidget(self.btn_rel_ref)
        self.lbl_rel = QLabel("")
        self.lbl_rel.setWordWrap(True)
        self.lbl_rel.setStyleSheet("color: #c8c8d0; font-size: 8pt;")
        srl.addWidget(self.lbl_rel)
        clay2.addWidget(self.sec_rel)
        _r = get_scene_relation(self.parent_store, parent_name)
        self.chk_rel.setChecked(_r["enabled"])
        self.var_srel.set(f"{_r['limit']:g}")
        self.chk_rel.toggled.connect(lambda _v: self._rel_save())
        self.var_srel.e.editingFinished.connect(self._rel_save)

        # saved areas of this scene: open one to change it, or delete it
        self.sec_areas = QGroupBox(" AREAS IN THIS SCENE ")
        sa = QVBoxLayout(self.sec_areas)
        self.cmb_area = QComboBox()
        self.cmb_area.setStyleSheet(
            f"QComboBox {{ color: {C_TEXT}; background: {C_FIELD};"
            f" border: 1px solid {C_LINE}; border-radius: 6px;"
            " padding: 5px 8px; }"
            f"QComboBox QAbstractItemView {{ color: {C_TEXT};"
            f" background: {C_PANEL}; }}")
        sa.addWidget(self.cmb_area)
        self.btn_area_open = styled_btn(self.sec_areas, "Open Area",
                                        self.open_area, color="#44444e")
        self.btn_area_del = styled_btn(self.sec_areas, "Delete Area",
                                       self.delete_area, color="#e03131")
        sa.addWidget(btn_row([self.btn_area_open, self.btn_area_del]))
        self.area_hint = QLabel("Open a saved area to change its region, "
                                "templates, thresholds or pin limit.")
        self.area_hint.setWordWrap(True)
        self.area_hint.setStyleSheet("color: #c8c8d0; font-size: 8pt;")
        sa.addWidget(self.area_hint)
        clay2.addWidget(self.sec_areas)

        sec = QGroupBox(" STEP 1   AREA TO LOOK AT ")
        s1 = QVBoxLayout(sec)
        # optional: this area sits inside an object found by another area
        self.lbl_inside = QLabel("")
        self.lbl_inside.setWordWrap(True)
        self.lbl_inside.setStyleSheet(f"color: {C_OK}; font-size: 9pt;"
                                      " font-weight: 600;")
        self.cmb_inside = QComboBox()
        self.cmb_inside.setStyleSheet(combo_qss)
        self.cmb_inside.setToolTip(
            "Choose an object here and this area moves together with that "
            "object.  The inner object is then measured from the outer "
            "object, not from the picture.")
        self.cmb_inside.currentIndexChanged.connect(self._inside_changed)
        s1.addWidget(self.lbl_inside)
        s1.addWidget(self.cmb_inside)
        self._fill_areas()
        self.btn_sel_roi = styled_btn(sec, "Select ROI (drag on video)",
                                      self.start_roi)
        s1.addWidget(self.btn_sel_roi)
        self.btn_confirm_roi = styled_btn(sec, "Confirm Area",
                                          self.confirm_roi, color="#2f9e44")
        self.btn_reset_roi = styled_btn(sec, "Clear Area", self.reset_roi,
                                        color="#e03131")
        s1.addWidget(btn_row([self.btn_confirm_roi, self.btn_reset_roi]))
        clay2.addWidget(sec)

        sec2 = QGroupBox(" STEP 2   WHAT TO FIND ")
        s2 = QVBoxLayout(sec2)
        self.btn_add_tmpl = styled_btn(sec2, "Select Template (drag)",
                                       self.start_template)
        s2.addWidget(self.btn_add_tmpl)
        self.btn_confirm_tmpl = styled_btn(sec2, "Confirm",
                                           self.confirm_template,
                                           color="#2f9e44")
        self.btn_reset_tmpl = styled_btn(sec2, "Clear",
                                         self.reset_template,
                                         color="#e03131")
        s2.addWidget(btn_row([self.btn_confirm_tmpl, self.btn_reset_tmpl]))
        self.btn_clear_tmpls = styled_btn(sec2, "Remove All Templates",
                                          self.clear_templates,
                                          color="#44444e")
        self.btn_pick_tmpl = styled_btn(sec2, "Remove Template",
                                        self.remove_templates,
                                        color="#44444e")
        self.btn_pick_tmpl.setToolTip("Choose which template(s) to remove.")
        s2.addWidget(btn_row([self.btn_pick_tmpl, self.btn_clear_tmpls]))
        self.tmpl_count_lbl = QLabel("Templates: 0")
        self.tmpl_count_lbl.setStyleSheet("color: #c8c8d0; font-size: 9pt;")
        self.tmpl_count_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        s2.addWidget(self.tmpl_count_lbl)
        lm = QLabel("How to find it")
        lm.setStyleSheet("color: #c8c8d0; font-size: 9pt;")
        s2.addWidget(lm)
        self.cmb_method = QComboBox()
        self.cmb_method.setStyleSheet(combo_qss)
        self.cmb_method.addItem("Normal detection", METHOD_NORMAL)
        self.cmb_method.addItem("AI detection", METHOD_AI)
        self.cmb_method.addItem("AI image processing (trained)", METHOD_AIP)
        self.cmb_method.addItem("Part train (deep learning)", METHOD_PT)
        self.cmb_method.addItem("Colour blob (area)", METHOD_CB)
        self.cmb_method.addItem("Text reading (OCR)", METHOD_OCR)  # OCR
        self.cmb_method.addItem("Classification (compare with master)",
                                METHOD_CLS)                         # CLS
        self.cmb_method.addItem(defect_area.LABEL if defect_area else
                                "Defect detection", METHOD_DD)      # DD
        self.cmb_method.setItemData(
            self.cmb_method.count() - 1,
            "Learns the look of GOOD parts only and marks everything that "
            "looks different (FeatCAE, PatchCore, EfficientAD). For parts "
            "that are almost fixed under the camera.",
            Qt.ItemDataRole.ToolTipRole)
        self.cmb_method.setToolTip(
            "Normal: fast, the object must look like the template and not "
            "be turned.\nAI: also finds the object when it is turned, "
            "bigger or smaller, or partly covered.\nAI image processing: "
            "for a fixed scene with small or shiny parts.  The area is the "
            "MASTER, the template is the object; it trains by itself each "
            "time a master or a template is added.\nPart train: teach the "
            "part with 10+ shots; realistic training pictures are made from "
            "them and a detection / segmentation model is trained."
            "\nColour blob: glue / sealant / paint found by its "
            "colour, taught with 4-6 marked shots; the area of every "
            "blob is checked.")
        self.cmb_method.currentIndexChanged.connect(self._method_changed)
        s2.addWidget(self.cmb_method)
        clay2.addWidget(sec2)

        sec3 = QGroupBox(" STEP 3   FINE TUNING ")
        s3 = QGridLayout(sec3)
        self.var_thresh = FVar(QLineEdit("0.8"))
        self.var_smin = FVar(QLineEdit("0.8"))
        self.var_smax = FVar(QLineEdit("1.5"))
        self.var_steps = IVar(QLineEdit("20"))
        self.var_maxm = IVar(QLineEdit("20"))
        self.var_pin = FVar(QLineEdit(f"{self._model_pin:g}"))
        self.var_pin.e.setToolTip("A pin shifted more than this many pixels "
                                  "from the master (or missing) = NG.  Each "
                                  "area has its own limit.")
        self.ai_params = {}           # changed detector settings (All AI…)
        self.ai_shots = []            # calibration shots [(picture, box)]
        self._shot_mode = False
        self.cmb_ai_mode = QComboBox()
        self.cmb_ai_mode.setStyleSheet(self._combo_qss)
        for mkey, mtxt in AI_MODES:
            self.cmb_ai_mode.addItem(mtxt, mkey)
        self.cmb_ai_mode.setToolTip(
            "Automatic chooses by itself.  Keypoints: parts with print or "
            "texture.  Outline + colour: plain parts.  Advanced template: "
            "fixed background, object fully visible.")
        self.cmb_ai_mode.currentIndexChanged.connect(
            lambda _i: setattr(self, "matches", None))
        self.var_ai_score = FVar(QLineEdit("0.5"))
        self.var_ai_angle = FVar(QLineEdit("180"))
        self.var_ai_score.e.setToolTip("How sure the AI must be, from 0 to "
                                       "1.  Higher = fewer, surer finds.")
        self.var_ai_angle.e.setToolTip("The most the object may be turned, "
                                       "in degrees.  180 = any direction.")
        self.cmb_ai_speed = QComboBox()
        self.cmb_ai_speed.setStyleSheet(self._combo_qss)
        for sp, txt in (("accurate", "Accurate"), ("balanced", "Balanced"),
                        ("fast", "Fast")):
            self.cmb_ai_speed.addItem(txt, sp)
        self.cmb_ai_speed.setCurrentIndex(1)
        # (label, widget, shown for: "normal" | "ai" | "both")
        rows = [("Threshold", self.var_thresh.e, "normal"),
                ("AI mode", self.cmb_ai_mode, "ai"),
                ("AI score (0-1)", self.var_ai_score.e, "ai"),
                ("Scale min", self.var_smin.e, "normal ai"),
                ("Scale max", self.var_smax.e, "normal ai"),
                ("Scale steps", self.var_steps.e, "normal"),
                ("Max turn (deg)", self.var_ai_angle.e, "ai"),
                ("AI speed", self.cmb_ai_speed, "ai"),
                ("Max matches", self.var_maxm.e, "both"),
                ("Pin limit (px)", self.var_pin.e, "both")]
        # how the place of the objects is judged
        self.cmb_pos = QComboBox()
        self.cmb_pos.setStyleSheet(self._combo_qss)
        self.cmb_pos.addItem("Fixed place", POS_FIXED)
        self.cmb_pos.addItem("Against each other", POS_RELATION)
        self.cmb_pos.addItem("Both", POS_BOTH)
        self.cmb_pos.setToolTip(
            "Fixed place: every object must be where it was in the master "
            "(Pin limit).\nAgainst each other: only the distances between "
            "the objects are checked (Relation limit), so the whole group "
            "may move together.\nBoth: both checks must pass.")
        self.var_rel = FVar(QLineEdit("8"))
        self.var_rel.e.setToolTip(
            "How much a distance between two objects may differ from the "
            "master, in pixels.")
        rows += [("Place check", self.cmb_pos, "both"),
                 ("Relation limit (px)", self.var_rel.e, "both")]
        self.cmb_pos.currentIndexChanged.connect(self._pos_changed)
        # AI image processing: every setting of the trained matcher
        self.aip_masters = []         # master pictures (the area's region)
        self.aip_report = None        # what the last training learned
        self.aip_w = {}               # key -> editor
        for akey, adef, albl, ahelp in AIP_PARAMS:
            if isinstance(adef, bool):
                w_ = QCheckBox()
                w_.setChecked(adef)
                w_.toggled.connect(lambda _v: self._aip_changed())
            else:
                w_ = QLineEdit(f"{adef:g}")
                w_.editingFinished.connect(self._aip_changed)
            w_.setToolTip(ahelp)
            self.aip_w[akey] = w_
            rows.insert(len(rows) - 2, (albl, w_, "aip"))
        self._tune_rows = []
        for i, (label, wdg, kind) in enumerate(rows):
            l = QLabel(label)
            l.setStyleSheet("color: #c8c8d0; font-size: 9pt;")
            s3.addWidget(l, i, 0)
            if isinstance(wdg, QLineEdit):
                wdg.setFixedWidth(72)
            s3.addWidget(wdg, i, 1)
            self._tune_rows.append((l, wdg, kind))
        # AI only: every other setting, and calibration from 2-5 shots
        r0 = len(rows)
        self.btn_ai_all = styled_btn(sec3, "All AI Settings",
                                     self.open_ai_settings, color="#44444e")
        self.btn_ai_shot = styled_btn(sec3, "Add AI Shot",
                                      self.add_ai_shot, color="#44444e")
        self.btn_ai_shot.setToolTip(
            "AI calibration: take 2 to 5 shots of the same object (moved, "
            "turned or in other light) and mark it in each one.  The AI "
            "then sets itself up for this object.")
        self.btn_ai_clear = styled_btn(sec3, "Clear AI Shots",
                                       self.clear_ai_shots, color="#44444e")
        self.lbl_ai_shots = QLabel("")
        self.lbl_ai_shots.setWordWrap(True)
        self.lbl_ai_shots.setStyleSheet("color: #c8c8d0; font-size: 8pt;")
        s3.addWidget(self.btn_ai_all, r0, 0, 1, 2)
        ai_row = btn_row([self.btn_ai_shot, self.btn_ai_clear])
        s3.addWidget(ai_row, r0 + 1, 0, 1, 2)
        s3.addWidget(self.lbl_ai_shots, r0 + 2, 0, 1, 2)
        for wdg in (self.btn_ai_all, ai_row, self.lbl_ai_shots):
            self._tune_rows.append((wdg, wdg, "ai"))
        self._show_ai_shots()
        # AI image processing: masters + training
        self.btn_aip_master = styled_btn(sec3, "Add Master",
                                         self.aip_add_master, color="#44444e")
        self.btn_aip_master.setToolTip(
            "Add the area as it looks NOW as one more master (another "
            "part, other light).  It trains again by itself.")
        self.btn_aip_clear = styled_btn(sec3, "Clear Masters",
                                        self.aip_clear_masters,
                                        color="#44444e")
        self.btn_aip_pick = styled_btn(sec3, "Remove Master",
                                       self.aip_remove_masters,
                                       color="#44444e")
        self.btn_aip_pick.setToolTip("Choose which master(s) to remove.  "
                                     "It trains again by itself.")
        self.btn_aip_train = styled_btn(sec3, "Train Again",
                                        lambda: self._aip_train("manual"),
                                        color="#44444e")
        self.lbl_aip = QLabel("")
        self.lbl_aip.setWordWrap(True)
        self.lbl_aip.setStyleSheet("color: #c8c8d0; font-size: 8pt;")
        aip_row = btn_row([self.btn_aip_master, self.btn_aip_train])
        aip_row2 = btn_row([self.btn_aip_pick, self.btn_aip_clear])
        s3.addWidget(aip_row, r0 + 3, 0, 1, 2)
        s3.addWidget(aip_row2, r0 + 4, 0, 1, 2)
        s3.addWidget(self.lbl_aip, r0 + 5, 0, 1, 2)
        for wdg in (aip_row, aip_row2, self.lbl_aip):
            self._tune_rows.append((wdg, wdg, "aip"))
        self._show_aip()
        # Part Train: shots -> realistic pictures -> trained model
        self.btn_pt_open = styled_btn(sec3, "Open Part Train",
                                      self.open_part_train, color="#8b5cf6")
        self.btn_pt_open.setToolTip(
            "Shots of the part, cut-out, background, realistic training "
            "pictures, review - all in one window.")
        self.lbl_pt = QLabel("")
        self.lbl_pt.setWordWrap(True)
        self.lbl_pt.setStyleSheet("color: #c8c8d0; font-size: 8pt;")
        s3.addWidget(self.btn_pt_open, r0 + 6, 0, 1, 2)
        s3.addWidget(self.lbl_pt, r0 + 7, 0, 1, 2)
        for wdg in (self.btn_pt_open, self.lbl_pt):
            self._tune_rows.append((wdg, wdg, METHOD_PT))
        # Colour blob: shots -> marks -> colour model -> area rules
        self.btn_cb_open = styled_btn(sec3, "Open Colour Blob",
                                      self.open_color_blob,
                                      color="#0ea5a4")
        self.btn_cb_open.setToolTip(
            "Shots of the area, mark the blobs, train, area limits, "
            "test - all in one window.")
        self.lbl_cb = QLabel("")
        self.lbl_cb.setWordWrap(True)
        self.lbl_cb.setStyleSheet("color: #c8c8d0; font-size: 8pt;")
        s3.addWidget(self.btn_cb_open, r0 + 11, 0, 1, 2)
        s3.addWidget(self.lbl_cb, r0 + 12, 0, 1, 2)
        for wdg in (self.btn_cb_open, self.lbl_cb):
            self._tune_rows.append((wdg, wdg, METHOD_CB))
        # Part Train: lowest score per object (each object its own value)
        l_ps = QLabel("Score, all objects")
        l_ps.setStyleSheet("color: #c8c8d0; font-size: 9pt;")
        self.sp_pt_all = QDoubleSpinBox()
        self.sp_pt_all.setRange(0.01, 0.99)
        self.sp_pt_all.setSingleStep(0.05)
        self.sp_pt_all.setDecimals(2)
        self.sp_pt_all.setValue(0.5)
        self.sp_pt_all.setFixedWidth(72)
        self.sp_pt_all.setToolTip("Sets the lowest score of EVERY object "
                                  "below at once.")
        self.sp_pt_all.valueChanged.connect(self._pt_set_all)
        s3.addWidget(l_ps, r0 + 8, 0)
        s3.addWidget(self.sp_pt_all, r0 + 8, 1)
        self.tbl_pt = QTableWidget(0, 3)
        self.tbl_pt.setHorizontalHeaderLabels(["Object", "Found", "Lowest"])
        self.tbl_pt.verticalHeader().setVisible(False)
        self.tbl_pt.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_pt.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.tbl_pt.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self.tbl_pt.setStyleSheet(
            f"QTableWidget {{ background: {C_FIELD}; color: {C_TEXT};"
            f" border: 1px solid {C_LINE}; font-size: 9pt; }}"
            f"QHeaderView::section {{ background: {C_PANEL};"
            f" color: #c8c8d0; border: none; padding: 3px; }}")
        self.tbl_pt.setToolTip(
            "Each object of this area has its own lowest score.  At a run "
            "an object found with a lower score counts as MISSING (NG).  "
            "The numbers are the ones on the Test Detect picture.")
        self.tbl_pt.setFixedHeight(60)
        s3.addWidget(self.tbl_pt, r0 + 9, 0, 1, 2)
        self.lbl_pt_sc = QLabel("Test Detect, then set the lowest score of "
                                "each object.")
        self.lbl_pt_sc.setWordWrap(True)
        self.lbl_pt_sc.setStyleSheet("color: #c8c8d0; font-size: 8pt;")
        s3.addWidget(self.lbl_pt_sc, r0 + 10, 0, 1, 2)
        self._tune_rows.append((l_ps, self.sp_pt_all, METHOD_PT))
        for wdg in (self.tbl_pt, self.lbl_pt_sc):
            self._tune_rows.append((wdg, wdg, METHOD_PT))
        self._pt_spins = []
        # Part Train: OK / NG from WHICH parts are found (part_train/rules.py)
        self.btn_pt_rule = styled_btn(sec3, "OK / NG rule (which parts)",
                                      self.open_pt_rule, color="#44444e")
        self.btn_pt_rule.setToolTip(
            "For a model that knows several parts: say which parts must be "
            "there and which must not (for example: only 'a' = OK, 'a' with "
            "'b' = NG), or write your own condition.")
        self.lbl_pt_rule = QLabel("No OK / NG rule: the places of the "
                                  "objects decide.")
        self.lbl_pt_rule.setWordWrap(True)
        self.lbl_pt_rule.setStyleSheet("color: #c8c8d0; font-size: 8pt;")
        s3.addWidget(self.btn_pt_rule, r0 + 13, 0, 1, 2)
        s3.addWidget(self.lbl_pt_rule, r0 + 14, 0, 1, 2)
        for wdg in (self.btn_pt_rule, self.lbl_pt_rule):
            self._tune_rows.append((wdg, wdg, METHOD_PT))
        self._pt_rule = None
        # OCR: how to read, when OK, what goes to the client (ocr_ui.py)
        self.btn_ocr = styled_btn(sec3, "OCR settings (read, OK/NG, "
                                  "client)", self.open_ocr,
                                  color="#8b5cf6")
        self.btn_ocr.setToolTip(
            "Level 1 (fast) to 4 (most accurate), text type, format, "
            "OK/NG checks (text, date, barcode...) and the text sent "
            "to the client.")
        self.lbl_ocr = QLabel("")
        self.lbl_ocr.setWordWrap(True)
        self.lbl_ocr.setStyleSheet("color: #c8c8d0; font-size: 8pt;")
        s3.addWidget(self.btn_ocr, r0 + 15, 0, 1, 2)
        s3.addWidget(self.lbl_ocr, r0 + 16, 0, 1, 2)
        for wdg in (self.btn_ocr, self.lbl_ocr):
            self._tune_rows.append((wdg, wdg, METHOD_OCR))
        self._ocr_cfg = ocr_area.area_defaults() if ocr_area else {}
        # CLS: object, OK masters / NG objects, model, threshold
        self.btn_cls = styled_btn(sec3, "Classification (object, masters, "
                                  "model)", self.open_cls,
                                  color="#8b5cf6")
        self.btn_cls.setToolTip(
            "Select the object and store it as an OK master (or as an NG "
            "object), choose the model (ResNet, DINOv2 ...) and how "
            "much alike the part must be.")
        self.lbl_cls = QLabel("")
        self.lbl_cls.setWordWrap(True)
        self.lbl_cls.setStyleSheet("color: #c8c8d0; font-size: 8pt;")
        s3.addWidget(self.btn_cls, r0 + 17, 0, 1, 2)
        s3.addWidget(self.lbl_cls, r0 + 18, 0, 1, 2)
        for wdg in (self.btn_cls, self.lbl_cls):
            self._tune_rows.append((wdg, wdg, METHOD_CLS))
        # DD: pictures of good parts -> train -> limit -> test
        self.btn_dd = styled_btn(sec3, "Open Defect detection",
                                 self.open_defect, color="#e11d48")
        self.lbl_dd = QLabel("")
        self.lbl_dd.setWordWrap(True)
        self.lbl_dd.setStyleSheet("color: #c8c8d0; font-size: 8pt;")
        s3.addWidget(self.btn_dd, r0 + 19, 0, 1, 2)
        s3.addWidget(self.lbl_dd, r0 + 20, 0, 1, 2)
        for wdg in (self.btn_dd, self.lbl_dd):
            self._tune_rows.append((wdg, wdg, METHOD_DD))
        self._cls_cfg = classify_area.area_defaults() if classify_area \
            else {}
        self._cls_masters = []
        clay2.addWidget(sec3)
        self._area_boxes = [sec, sec2, sec3]
        self._box_roi, self._box_tmpl, self._box_tune = sec, sec2, sec3

        sec4 = QGroupBox(" STEP 4   CHECK AND SAVE ")
        s4 = QVBoxLayout(sec4)
        self.btn_test = styled_btn(sec4, "Test Detect", self.test_detect,
                                   color="#f59f00")
        self.btn_back_live = styled_btn(sec4, "Back to Live",
                                        self.back_to_live, color="#44444e")
        self.btn_save = styled_btn(sec4, "Save Area", self.save_child,
                                   color="#2f9e44")
        self.btn_next = styled_btn(sec4, "Next Area", self.next_child,
                                   color="#44444e")
        self.btn_finish = styled_btn(sec4, "Finish Scene",
                                     self.finish_parent, color="#f59f00")
        self.btn_balance = styled_btn(sec4, "Auto Balance", self.auto_balance,
                                      color="#44444e")
        # two buttons per row: short, side by side, never stretched tall
        s4.addWidget(btn_row([self.btn_test, self.btn_back_live]))
        s4.addWidget(btn_row([self.btn_save, self.btn_next]))
        s4.addWidget(btn_row([self.btn_finish, self.btn_balance]))
        # the object just found becomes the region of a new, inner template
        self.btn_nested = styled_btn(sec4, "Add Nested Detection",
                                     self.add_nested, color="#44444e")
        self.btn_nested.setToolTip(
            "Look for a smaller object INSIDE the object you just found.  "
            "The found object becomes the new region.")
        s4.addWidget(self.btn_nested)
        clay2.addWidget(sec4)

        if self.qr_camera:
            sec5 = QGroupBox(" STEP 5   QR CODE (OPTIONAL) ")
            s5 = QVBoxLayout(sec5)
            self.qr_list_lbl = QLabel("")
            self.qr_list_lbl.setWordWrap(True)
            self.qr_list_lbl.setStyleSheet("color: #c8c8d0; font-size: 8pt;")
            s5.addWidget(self.qr_list_lbl)
            self.btn_qr_add = styled_btn(sec5, "Add QR Code",
                                         self.qr_add_start, color="#44444e")
            self.btn_qr_test = styled_btn(sec5, "Test", self.qr_test_read,
                                          color="#44444e")
            self.btn_qr_del = styled_btn(sec5, "Remove", self.qr_remove,
                                         color="#e03131")
            s5.addWidget(btn_row([self.btn_qr_add, self.btn_qr_test,
                                  self.btn_qr_del]))
            self.btn_qr_region = styled_btn(sec5, "Use this region",
                                            self.qr_confirm_region,
                                            color="#2f9e44")
            self.btn_qr_full = styled_btn(sec5, "Use whole picture",
                                          self.qr_use_full_frame,
                                          color="#44444e")
            self.btn_qr_cancel = styled_btn(sec5, "Cancel", self.qr_cancel,
                                            color="#44444e")
            # "Use this region" / "Use whole picture" are long labels — give
            # them their own row (2-wide) instead of squeezing 3 buttons
            # into one row, which truncated the text.
            s5.addWidget(btn_row([self.btn_qr_region, self.btn_qr_full]))
            s5.addWidget(self.btn_qr_cancel)
            clay2.addWidget(sec5)
            self._qr_refresh_list()
        self._cr_section(clay2)       # barcode & part rules
        self._box_actions = sec4

        rlay.addWidget(section_title("Messages"))
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setStyleSheet(
            f"QTextEdit {{ background: {C_FIELD}; color: #c8c8d0;"
            f" border: none; border-radius: 6px; font-size: 8pt; }}")
        self.log_box.setFixedHeight(84)
        rlay.addWidget(self.log_box)
        body.addWidget(right)

        self.app.camera.start()
        self._apply_camera_choice()
        self._update_buttons()
     
        self._set_status(f"Area: {self._free_area_name()} — select ROI first")
        self._apply_master_lock()
        self._method_changed()
        self._scale_lock()
        self._pos_changed()
        self._rel_show()
        QTimer.singleShot(2000, self._auto_light_ref)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(30)

    def log(self, msg):
        if not self._alive:
            return
        self.log_box.append(html.escape(msg, quote=False))
        self.log_box.verticalScrollBar().setValue(
            self.log_box.verticalScrollBar().maximum())

    def _set_status(self, txt):
        self.status_lbl.setText(txt)

    # -- picture size / method / inside ------------------------------------------
    def _frame(self):
        """The camera picture at this scene's size."""
        return scale_frame(self.app.camera.get_frame(), self.scene_scale)

    def _scale_lock(self):
        has = bool(self.parent_store.list_children(self.parent_name))
        self.cmb_scale.setEnabled(not has)
        self.scale_hint.setText(
            "Saved areas use this size. Delete the areas to change it."
            if has else
            "Smaller = faster. Bigger = small details are easier to find. "
            "Choose it before the first area.")

    def _scale_changed(self):
        v = self.cmb_scale.currentData()
        if v is None or self.parent_store.list_children(self.parent_name):
            return
        self.scene_scale = float(v)
        try:
            set_scene_scale(self.parent_store, self.parent_name, v)
        except OSError:
            self.log("picture size not saved")
        # everything drawn so far was on the old size
        if self.reg is not None or self.template_list:
            self._reset_area()
            self.log("Picture size changed - draw the area again")
        self.canvas.fit()
        self._set_status(f"Picture size {float(v):g}x — select ROI")
        self._update_buttons()

    def _method(self):
        return self.cmb_method.currentData() or METHOD_NORMAL

    def _method_changed(self):
        m = self._method()
        if m in (METHOD_AI, METHOD_AIP, METHOD_PT, METHOD_CB):
            ok, why = (ai_available() if m == METHOD_AI else
                       aip_available() if m == METHOD_AIP else
                       cb_available() if m == METHOD_CB else
                       pt_available())
            if not ok:
                self.cmb_method.blockSignals(True)
                self.cmb_method.setCurrentIndex(0)
                self.cmb_method.blockSignals(False)
                Message.warn(self, "AI DETECTION NOT INSTALLED"
                             if m == METHOD_AI else
                             "AI IMAGE PROCESSING NOT INSTALLED"
                             if m == METHOD_AIP else
                             "COLOUR BLOB NOT INSTALLED"
                             if m == METHOD_CB else
                             "PART TRAIN NOT INSTALLED", why)
                m = METHOD_NORMAL
        if m == METHOD_OCR and not OCR_AVAILABLE:     # OCR
            self.cmb_method.blockSignals(True)
            self.cmb_method.setCurrentIndex(0)
            self.cmb_method.blockSignals(False)
            Message.warn(self, "TEXT READING (OCR) NOT INSTALLED",
                         OCR_WHY)
            m = METHOD_NORMAL
        if m == METHOD_DD and not DD_AVAILABLE:       # DD
            self.cmb_method.blockSignals(True)
            self.cmb_method.setCurrentIndex(0)
            self.cmb_method.blockSignals(False)
            Message.warn(self, "DEFECT DETECTION NOT INSTALLED", DD_WHY)
            m = METHOD_NORMAL
        if m == METHOD_CLS and not CLS_AVAILABLE:     # CLS
            self.cmb_method.blockSignals(True)
            self.cmb_method.setCurrentIndex(0)
            self.cmb_method.blockSignals(False)
            Message.warn(self, "CLASSIFICATION NOT INSTALLED", CLS_WHY)
            m = METHOD_NORMAL
        if m in (METHOD_OCR, METHOD_CLS, METHOD_DD) and \
                self.mode == self.MODE_TEMPLATE:
            self.canvas.select_enabled = False      # no template
            self.canvas.clear_rect()
            self.region_snapshot = None
            self.mode = self.MODE_LIVE
            self.canvas.fit()
        for l, w, kind in self._tune_rows:
            show = (kind == "both" and
                    m not in (METHOD_OCR, METHOD_CLS, METHOD_DD)) or \
                m in kind.split()                    # OCR
            l.setVisible(show)
            w.setVisible(show)
        self.matches = None            # test again with the new method
        if hasattr(self, "btn_save"):
            self._update_buttons()
            if m == METHOD_AIP and self.template_list and \
                    not getattr(self, "_loading", False) and \
                    not self._aip_is_trained():
                # templates are already there: learn them now
                self._aip_train("method")

    def _form_cfg(self):
        """The settings typed in the form, as an area config."""
        return {"method": self._method(),
                "threshold": float(self.var_thresh.get()),
                "scale_range": [float(self.var_smin.get()),
                                float(self.var_smax.get())],
                "scale_steps": int(self.var_steps.get()),
                "max_matches": int(self.var_maxm.get()),
                "ai_mode": self.cmb_ai_mode.currentData() or "auto",
                "ai_score": float(self.var_ai_score.get()),
                "ai_max_angle": float(self.var_ai_angle.get()),
                "ai_speed": self.cmb_ai_speed.currentData() or "balanced",
                "ai_params": dict(self.ai_params), **self._aip_form(),
                "ocr": dict(getattr(self, "_ocr_cfg", {}) or {}),  # OCR
                "cls": dict(getattr(self, "_cls_cfg", {}) or {})}  # CLS

    # -- place check: fixed / against each other ----------------------------------
    def _pos_changed(self):
        rel = self.cmb_pos.currentData() in (POS_RELATION, POS_BOTH)
        self.var_rel.e.setEnabled(rel)
        self.var_pin.e.setEnabled(self.cmb_pos.currentData() != POS_RELATION)

    def _rel_missing(self):
        """Areas whose saved objects are not (all) in the reference."""
        ref = get_scene_relation(self.parent_store, self.parent_name)["ref"]
        miss = []
        for n in self.parent_store.list_children(self.parent_name):
            d = self.child_manager.load(n)
            want = max(1, len((d or {}).get("config", {}).get("matches",
                                                              [])))
            if len(ref.get(n) or []) != want:
                miss.append(n)
        return miss

    def _rel_show(self):
        names = self.parent_store.list_children(self.parent_name)
        self.sec_rel.setVisible(len(names) >= 2 and not self.master_scene)
        if len(names) < 2:
            return
        ref = get_scene_relation(self.parent_store, self.parent_name)["ref"]
        miss = self._rel_missing()
        n_obj = sum(len(ref.get(n) or []) for n in names)
        if not self.chk_rel.isChecked():
            txt = "Off. Each area is judged by itself."
        elif miss:
            txt = ("Reference missing for: " + ", ".join(miss) + ". Put a "
                   "good part under the camera and press Set Reference "
                   "(it is also set when you finish the scene).")
        else:
            txt = (f"Reference set: {len(names)} areas, {n_obj} objects. "
                   "Runs of the whole scene check it.")
        self.lbl_rel.setText(txt)
        self.btn_rel_ref.setEnabled(not self.busy)

    def _rel_save(self):
        try:
            lim = float(self.var_srel.get())
            if lim <= 0:
                raise ValueError
        except (TypeError, ValueError):
            Message.warn(self, "Check the value",
                         "The limit between areas must be a number above 0.")
            return
        try:
            set_scene_relation(self.parent_store, self.parent_name,
                               enabled=self.chk_rel.isChecked(), limit=lim)
        except OSError:
            self.log("relation setting not saved")
        self._rel_show()

    def _rel_drop(self, name):
        """An area changed or was deleted: its reference is no longer true."""
        ref = get_scene_relation(self.parent_store, self.parent_name)["ref"]
        if name in ref:
            ref.pop(name)
            try:
                set_scene_relation(self.parent_store, self.parent_name,
                                   ref=ref)
            except OSError:
                pass

    def set_relation_ref(self, then=None):
        """Run every area on the picture of NOW and save where all objects
        are - the reference for the check between areas."""
        if self.busy:
            return
        frame = self._frame()
        if frame is None:
            Message.error(self, "No camera", "No camera picture yet.")
            return
        self.busy = True
        self._set_status("Setting the reference between the areas…")
        self._update_buttons()

        def work():
            ref = err = None
            try:
                loaded = self.parent_store.load_all_children(
                    self.parent_name)
                found = run_areas(
                    frame, loaded, self._model_pin, analyze_pins,
                    key_prefix=f"{self.head}/{self.parent_name}",
                    area_dir=self._area_dir)
                ref = relation_reference(found)
            except RuntimeError as e:
                err = str(e)
            except Exception:
                err = "ERROR:\n" + traceback.format_exc()

            def done():
                if not self._alive:
                    return
                self.busy = False
                if err:
                    self.log("Reference between areas not set: " + err)
                    Message.warn(self, "REFERENCE NOT SET",
                                 "Every object of every area must be found. "
                                 "Put a good part in place and try again.\n"
                                 + err.splitlines()[0][:200])
                    self._set_status("Reference not set — see the messages")
                else:
                    set_scene_relation(self.parent_store, self.parent_name,
                                       ref=ref)
                    n = sum(len(v) for v in ref.values())
                    self.log(f"Reference between areas saved: {len(ref)} "
                             f"areas, {n} objects")
                    self._set_status("Reference between areas saved")
                self._rel_show()
                self._update_buttons()
                if then is not None and not err:
                    then()
            self.after(0, done)
        threading.Thread(target=work, daemon=True).start()

    # -- AI image processing: master + template -> training -----------------------
    def _aip_form(self):
        """The trained-matcher settings typed in the form (ValueError when
        one is not a number)."""
        out = {}
        for akey, adef, _l, _h in AIP_PARAMS:
            w_ = self.aip_w[akey]
            if isinstance(adef, bool):
                out[akey] = w_.isChecked()
            elif isinstance(adef, int):
                out[akey] = int(float(w_.text()))
            else:
                out[akey] = float(w_.text())
        if not 0.0 <= out["aip_score"] <= 1.0:
            raise ValueError("score")
        if out["aip_expect"] < 0 or out["aip_max_templates"] < 1 or \
                out["aip_augment"] < 4 or out["aip_variation"] < 0:
            raise ValueError("range")
        return out

    def _aip_key(self):
        return f"test/{self.head}/{self.parent_name}"

    def _aip_is_trained(self):
        try:
            cfg = self._form_cfg()
        except (TypeError, ValueError):
            return False
        return bool(self.aip_masters and self.template_list
                    and getattr(self, "_aip_sig", None) == aip_signature(
                        self.aip_masters, self.template_list, cfg))

    def _show_aip(self):
        nm, nt = len(self.aip_masters), len(self.template_list)
        if not nt:
            txt = ("Training: add a template. The area becomes the master "
                   "and it trains by itself.")
        elif not nm:
            txt = f"Training: {nt} template(s), no master yet."
        elif self._aip_is_trained():
            rep = self.aip_report or {}
            txt = (f"Trained: {nm} master(s), {nt} template(s). Objects "
                   f"found in the master(s): "
                   f"{rep.get('instances_per_master', '?')}")
        else:
            txt = (f"{nm} master(s), {nt} template(s) - NOT trained with "
                   "these yet. It trains at Test Detect, or press Train "
                   "Again.")
        self.lbl_aip.setText(txt)
        self.btn_aip_master.setEnabled(self.reg is not None
                                       and nm < MAX_MASTERS and not self.busy)
        self.btn_aip_clear.setEnabled(nm > 0 and not self.busy)
        self.btn_aip_pick.setEnabled(nm > 0 and not self.busy)
        self.btn_aip_train.setEnabled(bool(nm and nt) and not self.busy)

    def _aip_changed(self):
        """A training setting was edited: the old training no longer fits."""
        if self._method() == METHOD_AIP:
            self.matches = None
            self._show_aip()
            self._update_buttons()

    def _aip_train(self, why=""):
        """Train from the masters + templates in a helper thread (3-20 s).
        Called by itself whenever a master or a template is added."""
        if self._method() != METHOD_AIP or self.busy:
            return
        if not self.template_list:
            self._show_aip()
            return
        if not self.aip_masters:
            # no master yet: the area as it looks now is the master
            self._aip_grab_master(lambda snap: (self.aip_masters.append(snap),
                                                self._aip_train(why)))
            return
        try:
            cfg = self._form_cfg()
        except (TypeError, ValueError):
            Message.warn(self, "Check the values",
                         "One of the training values is not valid.")
            return
        masters, temps = list(self.aip_masters), list(self.template_list)
        sig = aip_signature(masters, temps, cfg)
        self.busy = True
        self.matches = None
        self._set_status(f"Training… {len(masters)} master(s), "
                         f"{len(temps)} template(s). Please wait (3-20 s)")
        self._show_aip()
        self._update_buttons()

        def work():
            img = err = rep = None
            try:
                m, rep = aip_get(self._aip_key(), masters, temps, cfg)
                # what it learned, drawn on the first master: check it
                ms, img, _ = detect_area(masters[0], temps, cfg,
                                         key=self._aip_key(),
                                         masters=masters)
                img = np.vstack([banner(
                    img.shape[1], f"LEARNED - {len(ms)} object(s) in the "
                    "master", None, height=40), img])
            except RuntimeError as e:
                err = str(e)
            except Exception:
                err = "ERROR:\n" + traceback.format_exc()

            def done():
                if not self._alive:
                    return
                self.busy = False
                if err:
                    self._aip_sig = None
                    self.aip_report = None
                    self.log("Training failed: " + err)
                    self._set_status("Training failed — see the messages")
                    Message.warn(self, "TRAINING FAILED",
                                 err.splitlines()[0][:300])
                else:
                    self._aip_sig = sig
                    self.aip_report = rep
                    self.log("AI training:\n" + aip_report_text(rep))
                    if img is not None:
                        self.result_img = img
                        self.mode = self.MODE_RESULT
                        self.canvas.fit()
                    self._set_status("Trained OK — check the picture, then "
                                     "Back to Live and Test Detect")
                self._show_aip()
                self._update_buttons()
            self.after(0, done)
        threading.Thread(target=work, daemon=True).start()

    def _aip_grab_master(self, use):
        """Cut the area out of the picture as it is NOW and hand it to
        use(picture).  A nested area is first moved with its outer object."""
        if self.reg is None:
            return
        frame = self._frame()
        if frame is None:
            Message.error(self, "No camera", "No camera picture yet.")
            return

        def cut(dx, dy):
            x, y, w, h = [int(v) for v in self.reg]
            x, y = x + dx, y + dy
            snap = frame[max(0, y):y + h, max(0, x):x + w].copy()
            if snap.size == 0:
                Message.warn(self, "Area not in the picture",
                             "The area is outside the picture now.")
                return
            use(snap)

        if not (self.inside and self.inside.get("anchor")):
            cut(0, 0)
            return
        self.busy = True
        self._set_status("Looking for the outer object…")

        def work():
            try:
                c = self._locate_inside(frame)
            except Exception:
                c = None

            def done():
                if not self._alive:
                    return
                self.busy = False
                if c is None:
                    Message.warn(self, "OUTER OBJECT NOT FOUND",
                                 "Put the part in place and try again.")
                    self._update_buttons()
                    return
                cut(int(round(c[0] - self.inside["anchor"][0])),
                    int(round(c[1] - self.inside["anchor"][1])))
            self.after(0, done)
        threading.Thread(target=work, daemon=True).start()

    def aip_add_master(self):
        """One more master = the area as it looks now.  Trains again."""
        if self.busy or self.reg is None or self.mode == self.MODE_TEMPLATE:
            return
        if len(self.aip_masters) >= MAX_MASTERS:
            Message.info(self, "Enough masters",
                         f"At most {MAX_MASTERS} masters are used.")
            return

        def use(snap):
            if self.aip_masters and snap.shape != self.aip_masters[0].shape:
                Message.warn(self, "Area cut by the picture edge",
                             "The whole area must be inside the picture.")
                return
            self.aip_masters.append(snap)
            self.log(f"Master {len(self.aip_masters)} added")
            self._show_aip()
            self._aip_train("master")
        self._aip_grab_master(use)

    def aip_remove_masters(self):
        """Remove the masters the user ticks, then train again."""
        if self.busy or not self.aip_masters:
            return
        dlg = RemovePicturesDialog(self, "Remove master", "master",
                                   self.aip_masters)
        dlg.exec()
        if not dlg.remove:
            return
        self.aip_masters = [m for i, m in enumerate(self.aip_masters)
                            if i not in dlg.remove]
        self._aip_sig = None
        self.aip_report = None
        self.matches = None
        self.log("Removed master(s): "
                 + ", ".join(str(i + 1) for i in dlg.remove)
                 + f" - {len(self.aip_masters)} left")
        self._show_aip()
        self._update_buttons()
        if self.aip_masters and self.template_list:
            self._aip_train("master removed")
        elif not self.aip_masters:
            self._set_status("No master left — Add Master, or add a "
                             "template")

    def remove_templates(self):
        """Remove the templates the user ticks (AI image processing then
        trains again)."""
        if self.busy or not self.template_list or \
                self.mode == self.MODE_TEMPLATE:
            return
        dlg = RemovePicturesDialog(self, "Remove template", "template",
                                   self.template_list)
        dlg.exec()
        if not dlg.remove:
            return
        keep = [i for i in range(len(self.template_list))
                if i not in dlg.remove]
        regs = list(self.temp_reg_list)
        self.template_list = [self.template_list[i] for i in keep]
        self.temp_reg_list = [regs[i] for i in keep if i < len(regs)]
        self.matches = None
        self._aip_sig = None
        self.aip_report = None
        self.log("Removed template(s): "
                 + ", ".join(str(i + 1) for i in dlg.remove)
                 + f" - {len(self.template_list)} left")
        self._set_status("Template(s) removed — add more, or Test Detect"
                         if self.template_list else
                         "No template left — select a template")
        self._update_buttons()
        if self._method() == METHOD_AIP and self.template_list and \
                self.aip_masters:
            self._aip_train("template removed")

    def aip_clear_masters(self):
        self.aip_masters = []
        self._aip_sig = None
        self.aip_report = None
        self.matches = None
        self.log("Masters removed - the next template (or Train Again) "
                 "takes the area as the master again")
        self._show_aip()
        self._update_buttons()

    def _area_dir(self, name):
        return os.path.dirname(self.child_manager._paths(name)["config"])

    # -- Defect detection --------------------------------------------- # DD
    def _dd_trained(self):
        return defect_area is not None and DD_AVAILABLE and \
            defect_area.is_trained(self._pt_dir())

    def _show_dd(self):
        self.lbl_dd.setText(
            DD_WHY if defect_area is None or not DD_AVAILABLE else
            "Draw and confirm the area first." if self.reg is None else
            defect_area.summary(self._pt_dir()))
        self.btn_dd.setEnabled(DD_AVAILABLE and self.reg is not None
                               and not self.busy)

    def _dd_region(self):
        """The whole area now (a nested area moved with its object)."""
        if not (self.inside and self.inside.get("anchor")):
            return self._pt_region()
        img = self._ocr_region()
        w, h = [int(v) for v in self.reg[2:4]]
        return img if img is not None and img.shape[:2] == (h, w) else None

    def open_defect(self):
        if self.reg is None or self.busy or not DD_AVAILABLE:
            return
        try:
            from defect_detection.wizard import DefectWizard
        except Exception as e:                       # noqa: BLE001
            Message.error(self, "DEFECT DETECTION NOT INSTALLED",
                          f"{type(e).__name__}: {e}")
            return
        if self.current_child_name is None:
            default = self._free_area_name()
            name, ok = QInputDialog.getText(
                self, "Area name", "Defect detection keeps its pictures "
                f"with the area. Area name (default '{default}'):")
            if not ok:
                return
            self.current_child_name = (name.strip() if name and name.strip()
                                       else default)
        adir = self._pt_dir()
        os.makedirs(adir, exist_ok=True)
        self.log(f"Defect detection opened for '{self.current_child_name}'")
        dlg = DefectWizard(self, adir, self._dd_region,
                           self.current_child_name,
                           grab_seq=lambda: cam_seq(self.app.camera))
        dlg.exec()
        self.log("Defect detection: " + dlg.summary())
        self.matches = None                 # test again
        self._update_buttons()

    # -- Classification ----------------------------------------------- # CLS
    def _cls_problem(self):
        """Why the area cannot be tested yet, or ''."""
        if classify_area is None or not CLS_AVAILABLE:
            return CLS_WHY
        if self.reg is None:
            return "Draw and confirm the area first."
        return classify_area.problem(self._cls_cfg, self._cls_masters,
                                     self.reg[2:4])

    def _show_cls(self):
        why = self._cls_problem()
        self.lbl_cls.setText(
            why or classify_area.summary(self._cls_cfg, self._cls_masters))
        self.btn_cls.setEnabled(CLS_AVAILABLE and self.reg is not None
                                and not self.busy)

    def _cls_region(self):
        """The area now, always at its full size (as a run sees it)."""
        img = self._ocr_region()
        w, h = [int(v) for v in self.reg[2:4]]
        if img is not None and img.shape[:2] != (h, w):
            raise RuntimeError("the area is partly outside the picture")
        return img

    def open_cls(self):
        if classify_ui is None or self.busy or self.reg is None:
            return
        dlg = classify_ui.ClassifyDialog(
            self, sys.modules[__name__], self._cls_cfg, self._cls_masters,
            grab=self._cls_region,
            title=f"{self.parent_name} / "
                  f"{self.current_child_name or self._free_area_name()}")
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.result_cfg:
            self._cls_cfg = dlg.result_cfg
            self._cls_masters = dlg.result_masters
            self.matches = None          # test again with the new settings
            self._set_status("Classification changed - Test Detect, then "
                             "Save Area")
        self._update_buttons()

    # -- Text reading (OCR) ------------------------------------------- # OCR
    def _show_ocr(self):
        if not hasattr(self, "lbl_ocr"):
            return
        if ocr_area is None or not OCR_AVAILABLE:
            self.lbl_ocr.setText(OCR_WHY)
            self.btn_ocr.setEnabled(False)
            return
        txt = ocr_area.summary(self._ocr_cfg)
        if self.reg is None:
            txt = "Draw and confirm the area first.\n" + txt
        self.lbl_ocr.setText(txt)
        self.btn_ocr.setEnabled(self.reg is not None and not self.busy)

    def _ocr_region(self):
        """The area as it looks NOW (a nested area moved with its
        object) - for the OCR settings window."""
        frame = self._frame()
        if frame is None or self.reg is None:
            return None
        x, y, w, h = [int(v) for v in self.reg]
        if self.inside and self.inside.get("anchor"):
            c = self._locate_inside(frame)
            if c is None:
                raise RuntimeError(f"object {self.inside['object']} of "
                                   f"'{self.inside['area']}' not found")
            x += int(round(c[0] - self.inside["anchor"][0]))
            y += int(round(c[1] - self.inside["anchor"][1]))
        fh, fw = frame.shape[:2]
        return frame[max(0, y):min(fh, y + h),
                     max(0, x):min(fw, x + w)].copy()

    def open_ocr(self):
        if ocr_ui is None or self.busy or self.reg is None:
            return
        dlg = ocr_ui.OcrDialog(
            self, sys.modules[__name__], self._ocr_cfg,
            grab=self._ocr_region,
            title=f"{self.parent_name} / "
                  f"{self.current_child_name or self._free_area_name()}")
        dlg.head_dir = self.app.heads._head_dir(self.head)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.result_cfg:
            self._ocr_cfg = dlg.result_cfg
            self.matches = None          # test again with the new settings
            self.log("OCR settings changed - press Test Detect, then "
                     "Save Area")
            self._set_status("OCR settings changed - Test Detect, then "
                             "Save Area")
        self._show_ocr()
        self._update_buttons()

    # -- Part Train -----------------------------------------------------------
    def _pt_dir(self):
        if not self.current_child_name:
            return None
        return self.child_manager._paths(self.current_child_name)["dir"]

    def _cb_trained(self):
        d = self._pt_dir()
        if not d:
            return False
        try:
            from color_blob.infer import is_trained
            return is_trained(d)
        except Exception:
            return False

    def _model_trained(self):
        """Part Train / Colour blob: the area's own trained model."""
        return (self._cb_trained() if self._method() == METHOD_CB
                else self._pt_trained())

    def _show_cb(self):
        d = self._pt_dir()
        if self.reg is None:
            txt = "Draw and confirm the area first."
        elif not d or not os.path.isdir(os.path.join(d, "color_blob")):
            txt = ("Not started. Open Colour Blob: take 4-6 shots, "
                   "mark the blobs, train.")
        else:
            try:
                from color_blob.infer import summary_of
                txt = summary_of(d)
            except Exception as e:
                txt = f"Colour blob data cannot be read ({e})"
        self.lbl_cb.setText(txt)
        self.btn_cb_open.setEnabled(self.reg is not None and not self.busy)

    def open_color_blob(self):
        if self.reg is None or self.busy:
            return
        try:
            from color_blob.window import ColourBlobWindow
        except Exception as e:
            Message.error(self, "COLOUR BLOB NOT INSTALLED",
                          f"{type(e).__name__}: {e}")
            return
        if self.current_child_name is None:
            default = self._free_area_name()
            name, ok = QInputDialog.getText(
                self, "Area name", "Colour Blob keeps its pictures "
                f"with the area. Area name (default '{default}'):")
            if not ok:
                return
            self.current_child_name = (name.strip() if name and
                                       name.strip() else default)
        adir = self._pt_dir()
        os.makedirs(adir, exist_ok=True)
        self.log(f"Colour Blob opened for '{self.current_child_name}'")
        dlg = ColourBlobWindow(self, adir, self._pt_region,
                               self.current_child_name,
                               grab_seq=lambda: cam_seq(self.app.camera))
        dlg.exec()
        self.log("Colour Blob: " + dlg.summary())
        self.matches = None
        self._update_buttons()

    def _pt_trained(self):
        d = self._pt_dir()
        if not d:
            return False
        try:
            from part_train.infer import is_trained
            return is_trained(d)
        except Exception:
            return False

    def _show_pt(self):
        d = self._pt_dir()
        if self.reg is None:
            txt = "Draw and confirm the area first."
        elif not d or not os.path.isdir(os.path.join(d, "part_train")):
            txt = ("Not started. Open Part Train: take 10+ shots of the "
                   "part, mark it, and make the training pictures.")
        else:
            try:
                from part_train.wizard import summary_of
                txt = summary_of(d)
            except Exception as e:
                txt = f"Part Train data cannot be read ({e})"
            txt += ("  -  model trained" if self._pt_trained() else
                    "  -  model not trained yet")
        self.lbl_pt.setText(txt)
        self.btn_pt_open.setEnabled(self.reg is not None and not self.busy)

    def _pt_default_score(self):
        """The model's score cutoff (set in Part Train step 8), else 0.5."""
        try:
            from part_train.infer import model_info
            info = model_info(self._pt_dir()) if self._pt_dir() else None
            return float((info or {}).get("conf", 0.5))
        except Exception:
            return 0.5

    def _pt_values(self):
        return [round(float(s.value()), 3) for s in self._pt_spins]

    def _pt_fill_scores(self, found, values=None):
        """One row per object: number (as on the picture), score found,
        lowest score allowed (editable)."""
        old = self._pt_values()
        dflt = self._pt_default_score()
        self.tbl_pt.setRowCount(len(found))
        self._pt_spins = []
        for i, sc in enumerate(found):
            if values is not None and i < len(values) and \
                    values[i] is not None:
                v = float(values[i])
            elif i < len(old):
                v = old[i]
            else:
                v = dflt
            it = QTableWidgetItem(f"#{i + 1}")
            it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.tbl_pt.setItem(i, 0, it)
            it = QTableWidgetItem("-" if sc is None else f"{float(sc):.2f}")
            it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            it.setData(Qt.ItemDataRole.UserRole, sc)
            self.tbl_pt.setItem(i, 1, it)
            sp = QDoubleSpinBox()
            sp.setRange(0.01, 0.99)
            sp.setSingleStep(0.05)
            sp.setDecimals(2)
            sp.setValue(min(0.99, max(0.01, v)))
            sp.valueChanged.connect(lambda _v: self._pt_color_scores())
            self.tbl_pt.setCellWidget(i, 2, sp)
            self._pt_spins.append(sp)
        self.tbl_pt.setFixedHeight(min(240, 30 + 28 * max(1, len(found))))
        self._pt_color_scores()

    def _pt_color_scores(self):
        low = []
        for i, sp in enumerate(self._pt_spins):
            it = self.tbl_pt.item(i, 1)
            sc = it.data(Qt.ItemDataRole.UserRole) if it else None
            if sc is None:
                continue
            bad = float(sc) < sp.value()
            it.setForeground(QBrush(QColor("#f43f5e" if bad
                                           else "#10b981")))
            if bad:
                low.append(i + 1)
        if not self._pt_spins:
            txt = "Test Detect, then set the lowest score of each object."
        elif low:
            txt = ("Under its lowest score now (would be NG): object "
                   + ", ".join(f"#{k}" for k in low) + ".")
        else:
            txt = (f"{len(self._pt_spins)} object(s) - each is checked "
                   "against its own lowest score.  Saved with Save Area.")
        self.lbl_pt_sc.setText(txt)

    # -- Part Train: OK / NG rule (which parts must / must not be there) ------
    def _pt_classes(self):
        try:
            from part_train.infer import model_info
            info = model_info(self._pt_dir()) if self._pt_dir() else None
            return list((info or {}).get("classes") or [])
        except Exception:
            return []

    def _pt_show_rule(self):
        try:
            from part_train import rules as _ptr
            txt = (_ptr.describe(self._pt_rule) if _ptr.active(self._pt_rule)
                   else "No OK / NG rule: the places of the objects decide.")
            if _ptr.active(self._pt_rule) and self._pt_rule.get("only_rule"):
                txt += "  (places not checked)"
            if _ptr.active(self._pt_rule) and self.matches is not None:
                ok, why, cnt = _ptr.judge(self.matches, self._pt_classes(),
                                          self._pt_rule)
                found = ", ".join(f"{k} {v}" for k, v in cnt.items() if v) \
                    or "nothing"
                txt += (f"\nLast Test Detect: {'OK' if ok else 'NG'} "
                        f"(found {found})" + ("" if ok else
                                              " - " + "; ".join(why)))
        except Exception as e:
            txt = f"OK / NG rule cannot be read ({e})"
        self.lbl_pt_rule.setText(txt)

    def open_pt_rule(self):
        classes = self._pt_classes()
        if not classes:
            Message.warn(self, "No trained model yet",
                         "Train the Part Train model and press 'Use this "
                         "model' first - the rule is made from its part "
                         "names.")
            return
        from part_train import rules as _ptr
        rule = dict(self._pt_rule or {})
        parts = dict(rule.get("parts") or {})
        dlg = QDialog(self)
        dlg.setWindowTitle("OK / NG rule of this area")
        dlg.setStyleSheet(f"QDialog {{ background: {C_PANEL}; color: "
                          f"{C_TEXT}; }} QLabel {{ color: {C_TEXT}; }}"
                          f"QComboBox, QSpinBox, QLineEdit {{ background: "
                          f"{C_FIELD}; color: white; border: 1px solid "
                          f"{C_LINE}; border-radius: 6px; padding: 4px; }}"
                          f"QCheckBox, QRadioButton {{ color: {C_TEXT}; }}")
        v = QVBoxLayout(dlg)
        hint = QLabel("Which parts make this area OK?  Every rule must be "
                      "met.  (The model knows: " + ", ".join(classes) + ")")
        hint.setWordWrap(True)
        v.addWidget(hint)
        rb_tab = QRadioButton("Per part")
        rb_expr = QRadioButton("Own condition")
        v.addWidget(rb_tab)
        grid_w = QWidget()
        grid = QGridLayout(grid_w)
        grid.setContentsMargins(20, 0, 0, 0)
        rows = {}
        for i, c in enumerate(classes):
            kind, n = parts.get(c, ["any", 1])
            lab = QLabel(c)
            lab.setStyleSheet("font-weight: 700;")
            cmb = QComboBox()
            for k, t in _ptr.KINDS:
                cmb.addItem(t, k)
            cmb.setCurrentIndex(max(0, cmb.findData(kind)))
            sp = QSpinBox()
            sp.setRange(0, 999)
            sp.setValue(int(n if n is not None else 1))
            sp.setPrefix("count ")

            def upd(_i=0, cmb=cmb, sp=sp):
                k = cmb.currentData()
                sp.setEnabled(k in ("need", "exact", "max"))
                if k == "need" and sp.value() < 1:
                    sp.setValue(1)
            cmb.currentIndexChanged.connect(upd)
            upd()
            grid.addWidget(lab, i, 0)
            grid.addWidget(cmb, i, 1)
            grid.addWidget(sp, i, 2)
            rows[c] = (cmb, sp)
        v.addWidget(grid_w)
        v.addWidget(rb_expr)
        ed = QLineEdit(str(rule.get("expr") or ""))
        ex = " and ".join(f"{_ptr.ident(c)} >= 1" for c in classes[:2])
        ed.setPlaceholderText(f"for example:  {ex}" + (
            f" and {_ptr.ident(classes[2])} == 0" if len(classes) > 2 else ""))
        v.addWidget(ed)
        names = ", ".join(_ptr.ident(c) for c in classes)
        exh = QLabel(f"Part names stand for HOW MANY were found ({names}, "
                     "total = all).  Use == != < <= > >=, + -, and or not, "
                     "brackets.  Examples:  a == 1 and b + c + d == 0   ·   "
                     "(a or c) and not d   ·   total <= 3")
        exh.setWordWrap(True)
        exh.setStyleSheet(f"color: {C_MUTED}; font-size: 9pt;")
        v.addWidget(exh)
        chk_only = QCheckBox("Only this rule decides (the places of the "
                             "objects are not checked)")
        chk_only.setChecked(bool(rule.get("only_rule")))
        chk_only.setToolTip("On: parts may lie anywhere in the area - only "
                            "WHICH parts are there counts.  Off: the places "
                            "(pins) are checked too.")
        v.addWidget(chk_only)
        msg = QLabel("")
        msg.setWordWrap(True)
        v.addWidget(msg)
        (rb_expr if str(rule.get("expr") or "").strip() else rb_tab
         ).setChecked(True)

        def current():
            r = {"parts": {c: [rows[c][0].currentData(), rows[c][1].value()]
                           for c in classes},
                 "expr": ed.text().strip() if rb_expr.isChecked() else "",
                 "only_rule": chk_only.isChecked()}
            return r

        def check(*_):
            grid_w.setEnabled(rb_tab.isChecked())
            ed.setEnabled(rb_expr.isChecked())
            exh.setEnabled(rb_expr.isChecked())
            r = current()
            if rb_expr.isChecked():
                bad = _ptr.check_expr(r["expr"], classes) if r["expr"] \
                    else "write a condition, or choose 'Per part'"
                if bad:
                    msg.setText("⚠ " + bad)
                    msg.setStyleSheet("color: #f59e0b;")
                    return False
            txt, ok = _ptr.describe(r), True
            if self.matches is not None and _ptr.active(r):
                ok, why, _c = _ptr.judge(self.matches, classes, r)
                txt += (f"\nWith the last Test Detect: {'OK' if ok else 'NG'}"
                        + ("" if ok else " - " + "; ".join(why)))
            msg.setText(txt)
            msg.setStyleSheet(f"color: {'#10b981' if ok else '#f59e0b'};")
            return True
        for c in classes:
            rows[c][0].currentIndexChanged.connect(check)
            rows[c][1].valueChanged.connect(check)
        rb_tab.toggled.connect(check)
        ed.textChanged.connect(check)
        check()
        br = QHBoxLayout()
        b_off = styled_btn(dlg, "No rule", lambda: dlg.done(2),
                           color="#44444e")
        b_cancel = styled_btn(dlg, "Cancel", dlg.reject, color="#44444e")
        b_ok = styled_btn(dlg, "Use this rule",
                          lambda: check() and dlg.accept(), color="#2f9e44")
        for b_ in (b_off, b_cancel, b_ok):
            br.addWidget(b_)
        v.addLayout(br)
        dlg.resize(620, 300 + 34 * len(classes))
        res = dlg.exec()
        if res == 2:
            self._pt_rule = None
        elif res == QDialog.DialogCode.Accepted:
            r = current()
            self._pt_rule = r if _ptr.active(r) else None
        else:
            return
        self._pt_show_rule()
        self.log("Part Train OK / NG rule: " + (
            _ptr.describe(self._pt_rule) if self._pt_rule else "none")
            + "  (saved with Save Area)")

    def _pt_set_all(self, v):
        for sp in self._pt_spins:
            sp.blockSignals(True)
            sp.setValue(v)
            sp.blockSignals(False)
        self._pt_color_scores()

    def _pt_region(self):
        """The area as the camera sees it NOW (for the Part Train shots)."""
        if self.reg is None:
            return None
        _seq, frame = self._frame_fast()      # no full-picture copy
        if frame is None:
            return None
        x, y, w, h = [int(v) for v in self.reg]
        fh, fw = frame.shape[:2]
        if x < 0 or y < 0 or x + w > fw or y + h > fh:
            return None                 # the area must be fully visible
        return frame[y:y + h, x:x + w].copy()

    def open_part_train(self):
        if self.reg is None or self.busy:
            return
        try:
            from part_train.wizard import PartTrainWizard
        except Exception as e:
            Message.error(self, "PART TRAIN NOT INSTALLED",
                          f"{type(e).__name__}: {e}")
            return
        if self.current_child_name is None:
            default = self._free_area_name()
            name, ok = QInputDialog.getText(
                self, "Area name", "Part Train keeps its pictures with the "
                f"area. Area name (default '{default}'):")
            if not ok:
                return
            self.current_child_name = (name.strip() if name and name.strip()
                                       else default)
        adir = self._pt_dir()
        os.makedirs(adir, exist_ok=True)
        self.log(f"Part Train opened for '{self.current_child_name}'")
        dlg = PartTrainWizard(self, adir, self._pt_region,
                              self.current_child_name,
                              grab_seq=lambda: cam_seq(self.app.camera))
        dlg.exec()
        self.log("Part Train: " + dlg.summary())
        self.matches = None
        self._update_buttons()

    # -- AI: all settings + calibration shots -------------------------------------
    def open_ai_settings(self):
        dlg = AiSettingsDialog(self, self.ai_params)
        dlg.exec()
        if dlg.result_params is not None:
            self.ai_params = dlg.result_params
            self.matches = None
            self.log(f"AI settings changed: {len(self.ai_params)} value(s) "
                     "differ from the defaults - press Test Detect")
            self._show_ai_shots()
            self._update_buttons()

    def _show_ai_shots(self):
        n = len(self.ai_shots)
        txt = ("AI calibration: no shots. Optional - add 2 to 5 shots of "
               "the same object." if n == 0 else
               "AI calibration: 1 shot - add at least one more." if n == 1
               else f"AI calibration: {n} shots - used at Test Detect.")
        if self.ai_params:
            txt += f"\n{len(self.ai_params)} AI setting(s) changed."
        self.lbl_ai_shots.setText(txt)
        self.btn_ai_clear.setEnabled(n > 0)
        self.btn_ai_shot.setEnabled(n < MAX_SHOTS)

    def clear_ai_shots(self):
        self.ai_shots = []
        self.matches = None
        self._show_ai_shots()
        self.log("AI calibration shots cleared")
        self._update_buttons()

    def add_ai_shot(self):
        """Freeze the area as it is now; the user marks the object in it."""
        if self.busy or self.reg is None or self.mode == self.MODE_TEMPLATE:
            return
        if len(self.ai_shots) >= MAX_SHOTS:
            return
        frame = self._frame()
        if frame is None:
            Message.error(self, "No camera", "No camera picture yet.")
            return
        self._qr_cancel_quiet()

        def begin(dx, dy):
            x, y, w, h = [int(v) for v in self.reg]
            x, y = x + dx, y + dy
            snap = frame[max(0, y):y + h, max(0, x):x + w].copy()
            if snap.size == 0:
                Message.warn(self, "Area not in the picture",
                             "The area is outside the picture now.")
                return
            self.region_snapshot = snap
            self._shot_mode = True
            self.mode = self.MODE_TEMPLATE
            self.canvas.select_enabled = True
            self.canvas.clear_rect()
            self.canvas.fit()
            self.canvas.show(snap)
            self._set_status(f"AI shot {len(self.ai_shots) + 1}: drag a box "
                             "around the object, then press Confirm")
            self._update_buttons()

        if not (self.inside and self.inside.get("anchor")):
            begin(0, 0)
            return
        self.busy = True                 # nested: the area moves with the
        self._set_status("Looking for the outer object…")   # outer object

        def work():
            try:
                c = self._locate_inside(frame)
            except Exception:
                c = None

            def done():
                if not self._alive:
                    return
                self.busy = False
                if c is None:
                    Message.warn(self, "OUTER OBJECT NOT FOUND",
                                 "Put the part in place and try again.")
                    self._update_buttons()
                    return
                begin(int(round(c[0] - self.inside["anchor"][0])),
                      int(round(c[1] - self.inside["anchor"][1])))
            self.after(0, done)
        threading.Thread(target=work, daemon=True).start()

    def _fill_inside(self, keep=None):
        """Objects of the saved areas this area may sit in."""
        self.cmb_inside.blockSignals(True)
        self.cmb_inside.clear()
        self.cmb_inside.addItem("No - look at a fixed place")
        self._inside_items = [None]          # same order as the list
        try:
            loaded = self.parent_store.load_all_children(self.parent_name)
        except Exception:
            loaded = []
        skip = set()
        if self._editing:
            skip = descendants(loaded, self._editing) | {self._editing}
        for n, d in loaded:
            if n in skip:
                continue
            for i in range(1, len(d["config"].get("matches", [])) + 1):
                self.cmb_inside.addItem(f"{n}  -  object {i}")
                self._inside_items.append((n, i))
        if keep and (keep["area"], keep["object"]) in self._inside_items:
            self.cmb_inside.setCurrentIndex(self._inside_items.index(
                (keep["area"], keep["object"])))
        self.cmb_inside.blockSignals(False)
        # nesting is started with the "Add Nested Detection" button; the
        # list stays hidden and only the line below tells where the area is
        self.cmb_inside.setVisible(False)
        ins = keep or None
        if ins:
            self.lbl_inside.setText(
                f"Nested: inside object {ins['object']} of '{ins['area']}'"
                f"  (level {self._nest_level(ins['area'], loaded) + 1})")
        self.lbl_inside.setVisible(bool(ins))

    @staticmethod
    def _nest_level(area, loaded):
        """1 = a normal area, 2 = inside an object, 3 = inside that ..."""
        cfgs = {n: d["config"] for n, d in loaded}
        lvl, seen = 1, set()
        while area in cfgs and area not in seen:
            seen.add(area)
            ins = inside_of(cfgs[area])
            if not ins:
                break
            lvl += 1
            area = ins[0]
        return lvl

    def _nest_min_px(self):
        """An object smaller than this (pixels) cannot hold a nested
        detection (ui: nest_min_px in app_config.yaml)."""
        try:
            return max(8, int(self.app.app_config.data["ui"].get(
                "nest_min_px", 24)))
        except (TypeError, ValueError):
            return 24

    def add_nested(self):
        """The object of this area becomes the region of a new inner area:
        the user then drags the inner template inside it."""
        if self.busy or self.master_scene:
            return
        if self.mode == self.MODE_TEMPLATE:
            Message.info(self, "Finish this step first",
                         "Confirm or clear the template first.")
            return
        # the outer area must be tested and saved: its found object is the
        # new region
        if self.matches is not None:
            if not self.matches:
                Message.warn(self, "NOTHING FOUND",
                             "Test Detect found no object. Nothing to look "
                             "inside.")
                return
            self.current_child_saved = False
            self.save_child()
            if not self.current_child_saved:
                return
        elif not (self.current_child_saved or self._editing):
            Message.info(self, "TEST FIRST",
                         "Press Test Detect first. The object it finds "
                         "becomes the new region.")
            return
        outer = self.current_child_name
        data = self.child_manager.load(outer)
        mm = (data or {}).get("config", {}).get("matches", [])
        if not mm:
            Message.warn(self, "NOTHING FOUND",
                         f"Area '{outer}' has no found object to look "
                         "inside.")
            return
        obj = 1
        if len(mm) > 1:
            items = [f"object {i}" for i in range(1, len(mm) + 1)]
            pick, ok = QInputDialog.getItem(
                self, "Add nested detection",
                f"'{outer}' found {len(mm)} objects. Look inside which one?",
                items, 0, False)
            if not ok:
                return
            obj = items.index(pick) + 1
        m = mm[obj - 1]
        rx, ry = [int(v) for v in data["reg"][:2]]
        (ax, ay), (bx, by) = m["top_left"], m["bottom_right"]
        w, h = int(bx - ax), int(by - ay)
        lim = self._nest_min_px()
        if min(w, h) < lim:
            Message.warn(self, "OBJECT TOO SMALL",
                         f"This object is {w} x {h} pixels. It must be at "
                         f"least {lim} pixels wide and high to look inside "
                         "it.")
            return
        frame = data.get("frame")
        if frame is None:
            Message.error(self, "Cannot open", f"The master picture of "
                          f"'{outer}' is missing.")
            return
        # a small margin, so the inner object is not cut at the edge
        mg = max(4, int(0.05 * min(w, h)))
        fh, fw = frame.shape[:2]
        x0, y0 = max(0, rx + ax - mg), max(0, ry + ay - mg)
        x1, y1 = min(fw, rx + bx + mg), min(fh, ry + by + mg)
        self._reset_area()
        self.inside = {"area": outer, "object": obj,
                       "anchor": [rx + (ax + bx) / 2.0, ry + (ay + by) / 2.0]}
        self._teach_frame = frame
        self.reg = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))
        self._fill_inside(self.inside)
        self.log(f"--- Nested area inside '{outer}' object {obj} ---")
        if self._method() in (METHOD_OCR, METHOD_CLS, METHOD_DD):  # no template
            self._set_status(f"Nested in '{outer}' object {obj}: choose "
                             "how to find it, then open its settings in "
                             "STEP 3")
            self._update_buttons()
            return
        self.start_template()
        self._set_status(f"Nested: drag over the smaller object inside "
                         f"'{outer}' object {obj}, then press Confirm")

    def _inside_changed(self):
        j = self.cmb_inside.currentIndex()
        sel = (self._inside_items[j]
               if 0 <= j < len(self._inside_items) else None)
        self.inside = ({"area": sel[0], "object": sel[1], "anchor": None}
                       if sel else None)
        self._teach_frame = None
        if self.reg is not None:
            # the region belongs to the old choice - it must be drawn again
            self.reg = None
            self.matches = None
            self.log("Draw the area again for this choice")
        if sel:
            self._set_status(f"This area will move with object {sel[1]} of "
                             f"'{sel[0]}' — now select the ROI inside it")
        self._update_buttons()

    def _locate_inside(self, frame):
        """Worker-thread: centre of the chosen outer object in `frame`."""
        loaded = self.parent_store.load_all_children(self.parent_name)
        found = run_areas(frame, loaded, self._model_pin, analyze_pins,
                          only={self.inside["area"]},
                          key_prefix=f"{self.head}/{self.parent_name}",
                          area_dir=self._area_dir)
        return object_center(found.get(self.inside["area"]),
                             self.inside["object"])

    def _update_buttons(self):
        pend = self.canvas.pending_rect is not None
        roi_mode = self.mode == self.MODE_ROI
        tmpl_mode = self.mode == self.MODE_TEMPLATE
        self.btn_confirm_roi.setEnabled(roi_mode and pend)
        self.btn_reset_roi.setEnabled(
            (roi_mode and pend) or self.reg is not None)
        ocr = self._method() == METHOD_OCR            # OCR: no template
        cls = self._method() == METHOD_CLS            # CLS: no template
        pt = self._method() in (METHOD_PT, METHOD_CB) or ocr or cls
        dd = self._method() == METHOD_DD              # DD: no template
        pt = pt or dd
        self.btn_add_tmpl.setEnabled(
            self.reg is not None and not tmpl_mode and not pt)
        self.btn_confirm_tmpl.setEnabled(tmpl_mode and pend)
        self.btn_reset_tmpl.setEnabled(tmpl_mode)
        # Part Train finds the part with its trained model, no template
        for w_ in (self.btn_add_tmpl, self.btn_pick_tmpl,
                   self.tmpl_count_lbl):
            w_.setVisible(not pt)
        can_test = self.reg is not None and (
            not self._cls_problem() if cls else       # CLS
            True if ocr else                          # OCR
            self._dd_trained() if dd else             # DD
            len(self.template_list) > 0 if not pt else self._model_trained())
        self.btn_test.setEnabled(can_test and not self.busy)
        if hasattr(self, "lbl_aip"):
            self._show_aip()
        if hasattr(self, "btn_nested"):
            self.btn_nested.setVisible(
                not self.master_scene and not tmpl_mode and bool(
                    self.template_list or cls) and (
                                             self.matches is not None
                                             or self.current_child_saved
                                             or bool(self._editing)))
        self.btn_save.setEnabled(can_test and self.matches is not None)
        self.btn_back_live.setEnabled(self.mode == self.MODE_RESULT)
        self.tmpl_count_lbl.setText(
            f"Templates: {len(self.template_list)}")
        self.btn_clear_tmpls.setVisible(bool(self.template_list)
                                        and not tmpl_mode and not pt)
        if hasattr(self, "lbl_pt"):
            self._show_pt()
        if hasattr(self, "lbl_cb"):
            self._show_cb()
        if hasattr(self, "lbl_dd"):                  # DD
            self._show_dd()
        if hasattr(self, "lbl_cls"):                 # CLS
            self._show_cls()
        if hasattr(self, "lbl_ocr"):                 # OCR
            self._show_ocr()
        # a button that cannot be used yet is hidden, so the operator always
        # sees exactly one next step
        for b in (self.btn_confirm_roi, self.btn_reset_roi,
                  self.btn_confirm_tmpl, self.btn_reset_tmpl,
                  self.btn_test, self.btn_save, self.btn_back_live):
            b.setVisible(b.isEnabled())
        # a whole step only appears once the step before it is done
        if not self.master_scene:
            has_roi = self.reg is not None
            has_tmpl = has_roi and (bool(self.template_list) or pt)
            self._box_tmpl.setVisible(has_roi)
            self._box_tune.setVisible(has_tmpl)
            self._box_actions.setVisible(has_tmpl)
        else:
            # a MASTER QR scene has no area steps at all, so STEP 4 (which
            # holds Finish Scene) must stay visible on its own — otherwise
            # it stays hidden forever (it starts hidden, before any QR is
            # added, and only the branch above ever shows it again).
            self._box_actions.setVisible(True)
        if self.qr_camera:
            qr_mode = self.mode == self.MODE_QR and self.qr_pending is not None
            self.btn_qr_add.setEnabled(not qr_mode and not self.busy)
            self.btn_qr_region.setEnabled(qr_mode and pend)
            self.btn_qr_full.setEnabled(qr_mode)
            self.btn_qr_cancel.setEnabled(qr_mode)
            self.btn_qr_test.setEnabled(
                (qr_mode or bool(self._qr_items)) and not self._qr_testing)
            self.btn_qr_del.setEnabled(bool(self._qr_items) and not qr_mode)
            for b in (self.btn_qr_region, self.btn_qr_full,
                      self.btn_qr_cancel, self.btn_qr_test,
                      self.btn_qr_del):
                b.setVisible(b.isEnabled())
            if self.master_scene:          # the master QR is all this scene has
                self.btn_qr_add.setEnabled(False)
        if self.master_scene:
            for b in (self.btn_test, self.btn_save, self.btn_next):
                b.setEnabled(False)

    def _frame_fast(self):
        """(seq, scene-scaled picture) without extra copies; the scaled
        picture is made once per new camera picture."""
        seq, raw = cam_peek(self.app.camera)
        key = (seq, self.scene_scale)
        if raw is None:
            return seq, None
        if getattr(self, "_fast_key", None) != key:
            self._fast_key = key
            self._fast_img = scale_frame(raw, self.scene_scale)
        return seq, self._fast_img

    def _tick(self):
        if not self._alive:
            return
        if self.mode in (self.MODE_LIVE, self.MODE_ROI, self.MODE_QR):
            seq, frame = self._frame_fast()
            # redraw only when the picture or what is drawn on it changed
            sig = (seq, self.mode, tuple(self.reg) if self.reg else None,
                   repr([(q.get("roi_norm"), q.get("name"), q.get("master"))
                         for q in self._qr_items]))
            if frame is not None and sig == getattr(self, "_tick_sig", None):
                return
            self._tick_sig = sig if frame is not None else None
            self._tick_still = None
            if frame is not None:
                disp = frame.copy()
                self._live_wh = (disp.shape[1], disp.shape[0])
                if self.reg is not None:
                    x, y, w, h = [int(v) for v in self.reg]
                    cv2.rectangle(disp, (x, y), (x + w, y + h),
                                  (0, 255, 0), 2)
                    cv2.putText(disp, "ROI confirmed", (x, max(15, y - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (0, 255, 0), 2)
                fh, fw = disp.shape[:2]
                for q in self._qr_items:
                    roi = q.get("roi_norm")
                    if not roi:
                        continue
                    x, y = int(roi[0] * fw), int(roi[1] * fh)
                    w, h = int(roi[2] * fw), int(roi[3] * fh)
                    col = (0, 215, 255) if q["master"] else (255, 0, 255)
                    cv2.rectangle(disp, (x, y), (x + w, y + h), col, 2)
                    cv2.putText(disp, f"QR {q['name']}"
                                + (" (MASTER)" if q["master"] else ""),
                                (x, max(15, y - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
                self.canvas.show(disp)
            elif self.app.camera.error:
                self.canvas.show_message(self.app.camera.error)
        elif self.mode == self.MODE_TEMPLATE \
                and self.region_snapshot is not None:
            self._show_still(self.region_snapshot)
        elif self.mode == self.MODE_RESULT and self.result_img is not None:
            self._show_still(self.result_img)

    def _show_still(self, img):
        """A still picture is sent to the canvas once (zoom / resize redraw
        it by themselves), not 33 times a second."""
        self._tick_sig = None
        if img is getattr(self, "_tick_still", None):
            return
        self._tick_still = img
        self.canvas.show(img)

    def start_roi(self):
        self._qr_cancel_quiet()
        self.mode = self.MODE_ROI
        self.canvas.select_enabled = True
        self.canvas.clear_rect()
        self._set_status("Drag a rectangle over the region, then press "
                         "Confirm ROI (zoom in for precision)")
        self._update_buttons()

    def confirm_roi(self):
        if self.canvas.pending_rect is None:
            return
        rect = tuple(self.canvas.pending_rect)
        if self.inside:
            # the region is tied to an object: find that object now, in the
            # same picture the region was drawn on
            frame = self._frame()
            if frame is None or self.busy:
                return
            self.busy = True
            self._set_status("Looking for the outer object…")

            def work():
                try:
                    c, err = self._locate_inside(frame), None
                except Exception:
                    c, err = None, traceback.format_exc()

                def done():
                    if not self._alive:
                        return
                    self.busy = False
                    if err:
                        self.log("ERROR:\n" + err)
                    if c is None or not self.inside:
                        Message.warn(
                            self, "OUTER OBJECT NOT FOUND",
                            "Put the part in place so the outer object is "
                            "found, then confirm the area again.")
                        self._update_buttons()
                        return
                    self.inside["anchor"] = [float(c[0]), float(c[1])]
                    self._teach_frame = frame
                    self._roi_confirmed(rect)
                self.after(0, done)
            threading.Thread(target=work, daemon=True).start()
            return
        self._roi_confirmed(rect)

    def _roi_confirmed(self, rect):
        self.reg = tuple(rect)
        self.matches = None
        self.canvas.select_enabled = False
        self.canvas.clear_rect()
        self.mode = self.MODE_LIVE
        self.log(f"ROI confirmed: {self.reg}"
                 + (f"  (inside {self.inside['area']} object "
                    f"{self.inside['object']})" if self.inside else ""))
        self._set_status("ROI confirmed OK — now add template(s)")
        self._update_buttons()

    def reset_roi(self):
        self.reg = None
        self.matches = None
        self.canvas.clear_rect()
        self.mode = self.MODE_ROI
        self.canvas.select_enabled = True
        self.log("ROI reset — draw it again")
        self._set_status("ROI reset — drag a new rectangle, then Confirm ROI")
        self._update_buttons()

    def start_template(self):
        if self.reg is None:
            return
        self._qr_cancel_quiet()
        # an area inside an object: use the picture the region was drawn
        # on, so the template and the object position belong together
        frame = (self._teach_frame if self.inside
                 and self._teach_frame is not None else self._frame())
        if frame is None:
            Message.error(self, "No camera",
                                 "No camera frame available yet.")
            return
        x, y, w, h = [int(v) for v in self.reg]
        self.region_snapshot = frame[max(0, y):y + h, max(0, x):x + w].copy()
        self.mode = self.MODE_TEMPLATE
        self.canvas.select_enabled = True
        self.canvas.clear_rect()
        self.canvas.fit()
        self._set_status("Drag over ONE pin/feature inside the region, "
                         "then Confirm (wheel to zoom)")
        self._update_buttons()

    def confirm_template(self):
        if self.canvas.pending_rect is None or self.region_snapshot is None:
            return
        tx, ty, tw, th = self.canvas.pending_rect
        if self._shot_mode:               # an AI calibration shot
            if min(tw, th) < 8:
                Message.warn(self, "BOX TOO SMALL",
                             "Draw the box around the whole object.")
                return
            self.ai_shots.append((self.region_snapshot.copy(),
                                  (int(tx), int(ty), int(tw), int(th))))
            self._shot_mode = False
            self.matches = None
            self.canvas.select_enabled = False
            self.canvas.clear_rect()
            self.region_snapshot = None
            self.mode = self.MODE_LIVE
            self.canvas.fit()
            self._show_ai_shots()
            self.log(f"AI shot {len(self.ai_shots)} added")
            self._set_status(
                "AI shot added — move or turn the object and add another"
                if len(self.ai_shots) < 2 else
                "AI shot added — press Test Detect (calibration runs first)")
            self._update_buttons()
            return
        template = self.region_snapshot[ty:ty + th, tx:tx + tw].copy()
        if template.size == 0:
            Message.error(self, "Bad template",
                                 "Template area is empty, redraw it.")
            return
        if self.inside and min(template.shape[:2]) < 8:
            Message.warn(self, "TEMPLATE TOO SMALL",
                         "The inner template must be at least 8 pixels wide "
                         "and high. Draw it again.")
            return
        self.template_list.append(template)
        self.temp_reg_list.append((tx, ty, tw, th))
        self.log(f"Template {len(self.template_list)} added "
                 f"({self.current_child_name or f'area_{self.child_index}'})")
        # AI image processing: the area this template was cut from is the
        # MASTER (the first one, or one more when it is a different picture)
        snap = self.region_snapshot
        aip = self._method() == METHOD_AIP
        if aip and snap is not None and len(self.aip_masters) < MAX_MASTERS \
                and (not self.aip_masters
                     or (snap.shape == self.aip_masters[0].shape
                         and not any(np.array_equal(snap, m)
                                     for m in self.aip_masters))):
            self.aip_masters.append(snap.copy())
            self.log(f"Master {len(self.aip_masters)} taken from this "
                     "picture")
        self.canvas.select_enabled = False
        self.canvas.clear_rect()
        self.region_snapshot = None
        self.mode = self.MODE_LIVE
        self.canvas.fit()
        self._set_status("Template added OK — add more, or Test Detect")
        self._update_buttons()
        if aip:
            self._aip_train("template")       # learn the new template now

    def reset_template(self):
        self.canvas.clear_rect()
        self._set_status("Template cleared — drag again")
        self._update_buttons()

    def test_detect(self):
        pt = self._method() in (METHOD_PT, METHOD_CB)
        ocr = self._method() == METHOD_OCR            # OCR
        cls = self._method() == METHOD_CLS            # CLS
        if cls and self._cls_problem():
            return
        dd = self._method() == METHOD_DD              # DD
        if dd and not self._dd_trained():
            return
        if self.busy or self.reg is None or (not (ocr or cls or dd) and (
                not self.template_list if not pt else
                not self._model_trained())):
            return
        frame = self._frame()
        if frame is None:
            return
        try:
            cfg = self._form_cfg()
        except (TypeError, ValueError):
            Message.warn(self, "Check the values",
                         "One of the fine-tuning values is not a number.")
            return
        if pt and self._pt_spins:
            # show also the objects allowed a lower score than the model's
            # cutoff, so every object's score can be seen and set
            cfg["pt_conf"] = min(self._pt_values()
                                 + [self._pt_default_score()])
        self.busy = True
        self._set_status("Detecting…")
        self._update_buttons()
        threading.Thread(target=self._test_worker, args=(frame, cfg),
                         daemon=True).start()

    def _test_worker(self, frame, cfg):
        try:
            x, y, w, h = [int(v) for v in self.reg]
            note = ""
            if self.inside and self.inside.get("anchor"):
                c = self._locate_inside(frame)
                if c is None:
                    raise RuntimeError(
                        f"object {self.inside['object']} of "
                        f"'{self.inside['area']}' was not found in the "
                        "picture")
                dx = int(round(c[0] - self.inside["anchor"][0]))
                dy = int(round(c[1] - self.inside["anchor"][1]))
                x, y = x + dx, y + dy
                note = f"  (area moved {dx:+d},{dy:+d} with the object)"
                # what Save will store: region + object position of THIS
                # picture (it becomes the master picture)
                self._test_teach = ((x, y, w, h), [float(c[0]), float(c[1])])
            else:
                self._test_teach = None
            fh, fw = frame.shape[:2]
            x0, y0 = max(0, x), max(0, y)
            region = frame[y0:min(fh, y + h), x0:min(fw, x + w)]
            if region.size == 0:
                raise RuntimeError("the area is outside the picture")
            t0 = time.time()
            shots = (list(self.ai_shots)
                     if cfg["method"] == METHOD_AI else None)
            tkey = f"test/{self.head}/{self.parent_name}"
            aip = cfg["method"] == METHOD_AIP
            masters = list(self.aip_masters) if aip else None
            if aip and not masters:
                raise RuntimeError("no master yet - add a template first")
            if cfg["method"] == METHOD_CLS:             # CLS
                masters = list(self._cls_masters)
                cfg["_cut"] = classify_area.cut_of(
                    x, y, w, h, x0, y0, min(fw, x + w), min(fh, y + h))
            if cfg["method"] == METHOD_DD:              # DD
                cfg["_dd_dir"] = self._pt_dir()
            matches, output, mask = detect_area(
                region, self.template_list, cfg, config=None,
                key=tkey, shots=shots, masters=masters,
                area_dir=(self._pt_dir() if cfg["method"] in (METHOD_PT,
                                                              METHOD_CB)
                          else None))
            if getattr(matches, "cls", None):    # CLS: verdict
                output = classify_area.footer(output, matches.cls)
                note += "  " + classify_area.short_text(matches.cls) + (
                    "  OK" if matches.cls["ok"] else
                    "  NG: " + "; ".join(matches.cls["why"]))
            if getattr(matches, "dd", None):     # DD: verdict
                note += "  " + defect_area.short_text(matches.dd) + (
                    "  OK" if matches.dd["ok"] else
                    "  NG: " + "; ".join(matches.dd["why"]))
            if getattr(matches, "ocr", None):    # OCR: text in the message
                note += "  " + ocr_area.short_text(matches.ocr) + (
                    "  OK" if matches.ocr["ok"] else
                    "  NG: " + "; ".join(matches.ocr["why"]))
            if aip:                         # it trained now if it had to
                self._aip_sig = aip_signature(masters, self.template_list,
                                              cfg)
                self.aip_report = aip_get(tkey, masters, self.template_list,
                                          cfg)[1]
            if shots and len(shots) >= 2:
                cal = ai_note(tkey)
                if cal:
                    self.after(0, lambda: self._alive and self.log(
                        "AI calibration:\n" + cal))
            for m in matches:                  # region cut by the edge
                m["top_left"] = (m["top_left"][0] + x0 - x,
                                 m["top_left"][1] + y0 - y)
                m["bottom_right"] = (m["bottom_right"][0] + x0 - x,
                                     m["bottom_right"][1] + y0 - y)
            mname = {METHOD_AI: "AI", METHOD_AIP: "AI trained",
                     METHOD_PT: "Part Train", METHOD_OCR: "OCR",
                     METHOD_DD: "Defect detection",
                     METHOD_CLS: "Classification",
                     METHOD_CB: "Colour blob"}.get(
                cfg["method"], "Normal")
            note += f"  [{mname} {1000 * (time.time() - t0):.0f} ms]"
            self._last_frame_for_save = frame
            msg = f"Detected: {len(matches)}{note}"
            ttl = f"TEST — {len(matches)} match(es)"
            if getattr(matches, "dd", None):     # DD
                msg = f"Checked:{note}"
                ttl = "TEST — " + ("OK" if matches.dd["ok"] else "NG")
            res = np.vstack([banner(output.shape[1],
                                    ttl,
                                    None, height=40), output])
        except RuntimeError as e:
            matches, res, msg = None, None, f"Not tested: {e}"
        except Exception:
            matches, res, msg = None, None, \
                "ERROR:\n" + traceback.format_exc()

        def apply():
            if not self._alive:
                return
            self.matches = matches
            if matches is not None and self._method() == METHOD_PT:
                # one row per found object, numbered as on the picture
                self._pt_fill_scores([m.get("score") for m in matches])
                self._pt_show_rule()
                if self._pt_rule:
                    self.log("OK / NG rule: " + self.lbl_pt_rule.text()
                             .split("\n")[-1])
            if res is None:
                self._set_status(msg.splitlines()[0])
            self.log(msg)
            if res is not None:
                self.result_img = res
                self.mode = self.MODE_RESULT
                self.canvas.fit()
                self._set_status(f"{msg} — Save Area if OK, or Back to Live")
            self.busy = False
            self._show_aip()
            self._update_buttons()
        self.after(0, apply)

    def back_to_live(self):
        self._shot_mode = False
        self.mode = self.MODE_LIVE
        self.result_img = None
        self.canvas.fit()
        self._update_buttons()

    def save_child(self):
        if self._method() == METHOD_CB and not self._cb_trained():
            Message.warn(self, "Colour Blob is not trained yet",
                         "Open Colour Blob, mark the blobs in the "
                         "shots and train, then Test Detect and Save "
                         "Area.")
            return
        if self._method() == METHOD_PT and not self._pt_trained():
            Message.warn(self, "Part Train is not trained yet",
                         "Open Part Train, make the training pictures and "
                         "train the model, then Test Detect and Save Area.")
            return
        pt = self._method() in (METHOD_PT, METHOD_CB, METHOD_OCR,  # no templ.
                                METHOD_CLS)
        pt = pt or self._method() == METHOD_DD       # DD: no template
        if self.reg is None or self.matches is None or (
                not self.template_list and not pt):
            Message.warn(self, "Not ready",
                         "Need a confirmed ROI, a successful Test Detect "
                         "and " + ("a trained Part Train model" if pt else
                                   "at least 1 template") + " before saving.")
            return
        if self.current_child_name is None:
            default = self._free_area_name()
            name, ok = QInputDialog.getText(
                self, "Area name", f"Area name (default '{default}'):")
            if not ok:
                name = None
            self.current_child_name = (name.strip()
                                       if name and name.strip() else default)
        try:
            pin = float(self.var_pin.get())
            if pin <= 0:
                raise ValueError
        except (TypeError, ValueError):
            Message.warn(self, "Pin limit", "Type a pin limit in pixels, "
                         "for example 20.")
            return
        frame = getattr(self, "_last_frame_for_save", None)
        if frame is None:
            frame = self._frame()
        try:
            extra = self._form_cfg()
        except (TypeError, ValueError):
            Message.warn(self, "Check the values",
                         "One of the fine-tuning values is not a number.")
            return
        extra = {k: extra[k] for k in ["method", "ai_mode", "ai_score",
                                       "ai_max_angle", "ai_speed",
                                       "ai_params"]
                 + [k for k, *_ in AIP_PARAMS]}
        extra["cls"] = (dict(self._cls_cfg)          # CLS settings
                        if extra["method"] == METHOD_CLS else None)
        extra["ocr"] = (dict(self._ocr_cfg)          # OCR settings
                        if extra["method"] == METHOD_OCR else None)
        if extra["method"] == METHOD_AIP and not self._aip_is_trained():
            Message.warn(self, "Not trained",
                         "A master, a template or a training value changed "
                         "after the last test. Press Test Detect again.")
            return
        if self.inside and self.inside.get("anchor"):
            tt = getattr(self, "_test_teach", None)
            if tt:                       # the tested picture is the master
                self.reg = tuple(tt[0])
                self.inside["anchor"] = list(tt[1])
                self._teach_frame = frame
            extra["inside"] = dict(self.inside)
        else:
            extra["inside"] = None
        # changing a saved area: drop its old templates first, otherwise a
        # removed template would still be loaded from disk
        adir = self.child_manager._paths(self.current_child_name)["dir"]
        if os.path.isdir(adir):
            for fn in os.listdir(adir):
                if re.match(r"template_\d+\.png$", fn):
                    try:
                        os.remove(os.path.join(adir, fn))
                    except OSError:
                        pass
        self.child_manager.save(self.current_child_name, frame, self.reg,
                                self.temp_reg_list, self.template_list,
                                float(self.var_thresh.get()),
                                (self.var_smin.get(), self.var_smax.get()),
                                int(self.var_steps.get()),
                                int(self.var_maxm.get()),
                                self.matches)
        try:                         # camera of the scene + light reference
            cid, prof = self._cam_choice()
            if cid:
                self._cam_store.set_scene(self.parent_name, cid, prof)
            if not self._cam_store.get_ref(self.parent_name):
                ref_img = self.app.camera.get_frame()   # camera-size picture
                self._cam_store.set_ref(self.parent_name, image_stats(
                    ref_img if ref_img is not None else frame))
                self._show_ref()
        except Exception:
            self.log("light reference not saved:\n" + traceback.format_exc())
        extra["pin_limit"] = float(pin)
        # Part Train: lowest score of each object, same order as the saved
        # objects ("matches") - checked by part_train/infer.py at every run
        vals = self._pt_values()
        extra["obj_scores"] = (vals if pt and self.matches is not None
                               and len(vals) == len(self.matches) else None)
        extra["pt_rule"] = (self._pt_rule if self._method() == METHOD_PT
                            else None)
        extra["position_check"] = self.cmb_pos.currentData() or POS_FIXED
        try:
            extra["relation_limit"] = float(self.var_rel.get())
            if extra["relation_limit"] <= 0:
                raise ValueError
        except (TypeError, ValueError):
            Message.warn(self, "Check the values",
                         "Relation limit must be a number above 0.")
            return
        if classify_area is not None:                 # CLS: master objects
            try:
                classify_area.save_masters(
                    self._area_dir(self.current_child_name),
                    self._cls_masters if extra["method"] == METHOD_CLS
                    else [])
            except OSError as e:
                Message.error(self, "Masters not saved", str(e))
                return
        self._write_extra(self.current_child_name, extra)
        try:
            save_calib(self._area_dir(self.current_child_name),
                       self.ai_shots if extra["method"] == METHOD_AI else [])
        except OSError:
            self.log("AI calibration shots not saved")
        try:
            adir = self._area_dir(self.current_child_name)
            if extra["method"] == METHOD_AIP:
                save_masters(adir, self.aip_masters)
                # keep the training, so no run has to train again
                if not aip_store_model(adir, self._aip_key()):
                    self.log("trained file not written - it will train "
                             "again when the model opens")
            else:
                save_masters(adir, [])
        except OSError:
            self.log("AI masters not saved")
        self.parent_store.add_child(self.parent_name,
                                    self.current_child_name)
        self.app.heads.add_parent(self.head, self.parent_name)
        self.current_child_saved = True
        self._editing = self.current_child_name
        self._fill_areas(self.current_child_name)
        self._scale_lock()
        self._rel_drop(self.current_child_name)   # its objects changed
        self._rel_show()
        self.log(f"Saved area '{self.current_child_name}' under "
                 f"'{self.head}/{self.parent_name}'")
        self._set_status(f"Area '{self.current_child_name}' saved OK — "
                         "Next Area or Finish Scene")

    def next_child(self):
        if not self.current_child_saved and (self.reg is not None
                                             or self.template_list):
            if not Message.confirm(
                    self, "This area is not saved",
                    "Start a new area and throw away what you just did?",
                    yes="Throw away", no="Go back"):
                return
        self._reset_area()
        self.log(f"--- New area: {self._free_area_name()} ---")
        self._set_status(f"Area: {self._free_area_name()} — select ROI first")
        self._update_buttons()

    def _reset_area(self):
        """Empty working area (a new one)."""
        self._editing = None
        self.current_child_name = None
        self.current_child_saved = False
        self.reg = None
        self.template_list = []
        self.temp_reg_list = []
        self.matches = None
        self.region_snapshot = None
        self.result_img = None
        self.mode = self.MODE_LIVE
        self.canvas.select_enabled = False
        self.canvas.clear_rect()
        self.var_pin.set(f"{self._model_pin:g}")
        self.inside = None
        self._teach_frame = None
        self._test_teach = None
        self.ai_shots = []
        self.ai_params = {}
        self._shot_mode = False
        self.aip_masters = []
        self._aip_sig = None
        self.aip_report = None
        if hasattr(self, "tbl_pt"):
            self._pt_spins = []
            self._pt_fill_scores([])
        if hasattr(self, "lbl_pt_rule"):
            self._pt_rule = None
            self._pt_show_rule()
        if classify_area is not None:                 # CLS: defaults
            self._cls_cfg = classify_area.area_defaults()
        self._cls_masters = []
        if ocr_area is not None:                      # OCR: defaults
            self._ocr_cfg = ocr_area.area_defaults()
        if hasattr(self, "lbl_aip"):
            self._show_aip()
        if hasattr(self, "lbl_ai_shots"):
            self._show_ai_shots()
        if hasattr(self, "cmb_area"):
            self.cmb_area.setCurrentIndex(0)
        if hasattr(self, "cmb_inside"):
            self._fill_inside()

    # -- saved areas: open / change / delete ------------------------------------
    def _free_area_name(self):
        used = set(self.parent_store.list_children(self.parent_name))
        i = max(1, len(used) + 1)
        while f"area_{i}" in used:
            i += 1
        return f"area_{i}"

    def _fill_areas(self, current=None):
        names = self.parent_store.list_children(self.parent_name)
        self.cmb_area.blockSignals(True)
        self.cmb_area.clear()
        self.cmb_area.addItem("New area", None)
        for n in names:
            self.cmb_area.addItem(n, n)
        i = self.cmb_area.findData(current) if current else 0
        self.cmb_area.setCurrentIndex(max(0, i))
        self.cmb_area.blockSignals(False)
        self.sec_areas.setVisible(bool(names))
        if hasattr(self, "cmb_inside"):
            self._fill_inside(self.inside)

    def _write_extra(self, name, extra):
        """Add the keys ModelManager.save does not know to the area file."""
        path = self.child_manager._paths(name)["config"]
        try:
            with open(path) as f:
                cfg = json.load(f)
            cfg.update(extra)
            if not cfg.get("inside"):
                cfg.pop("inside", None)
            with open(path, "w") as f:
                json.dump(cfg, f, indent=2)
        except (OSError, json.JSONDecodeError):
            self.log(f"extra settings not saved for '{name}'")

    def open_area(self):
        name = self.cmb_area.currentData()
        if name is None:
            if self._editing or self.reg is not None:
                self.next_child()
            return
        if self.reg is not None and not self.current_child_saved and \
                self._editing != name:
            if not Message.confirm(
                    self, "This area is not saved",
                    f"Open '{name}' and throw away what you just did?",
                    yes="Throw away", no="Go back"):
                return
        data = self.child_manager.load(name)
        if data is None:
            Message.error(self, "Cannot open", f"Area '{name}' could not be "
                          "loaded.")
            return
        cfg = data["config"]
        self._reset_area()
        self.cmb_area.setCurrentIndex(max(0, self.cmb_area.findData(name)))
        self._editing = name
        self.current_child_name = name
        self.reg = tuple(int(v) for v in cfg["reg"])
        self.template_list = [t for t in data["templates"] if t is not None]
        self.temp_reg_list = [tuple(t) for t in cfg.get("temp_reg", [])]
        self.var_thresh.set(cfg.get("threshold", 0.8))
        sr = cfg.get("scale_range", [0.8, 1.5])
        self.var_smin.set(sr[0])
        self.var_smax.set(sr[1])
        self.var_steps.set(cfg.get("scale_steps", 20))
        self.var_maxm.set(cfg.get("max_matches", 20))
        self.var_pin.set(f"{float(cfg.get('pin_limit', self._model_pin)):g}")
        self.cmb_pos.setCurrentIndex(max(0, self.cmb_pos.findData(
            cfg.get("position_check", POS_FIXED))))
        self.var_rel.set(f"{float(cfg.get('relation_limit', 8)):g}")
        self.var_ai_score.set(cfg.get("ai_score", 0.5))
        self.cmb_ai_mode.setCurrentIndex(max(0, self.cmb_ai_mode.findData(
            cfg.get("ai_mode", "auto"))))
        self.ai_params = dict(cfg.get("ai_params") or {})
        self.ai_shots = load_calib(self._area_dir(name))
        self._show_ai_shots()
        for akey, adef, _l, _h in AIP_PARAMS:
            v_ = cfg.get(akey, adef)
            if isinstance(adef, bool):
                self.aip_w[akey].setChecked(bool(v_))
            else:
                self.aip_w[akey].setText(f"{float(v_):g}")
        self.aip_masters = load_masters(self._area_dir(name))
        self._aip_sig = None
        self.aip_report = None
        self.var_ai_angle.set(cfg.get("ai_max_angle", 180))
        self.cmb_ai_speed.setCurrentIndex(max(0, self.cmb_ai_speed.findData(
            cfg.get("ai_speed", "balanced"))))
        self._loading = True               # no training while the form fills
        try:
            self.cmb_method.setCurrentIndex(max(0, self.cmb_method.findData(
                cfg.get("method", METHOD_NORMAL))))
        finally:
            self._loading = False
        if cfg.get("method") == METHOD_AIP and self.aip_masters:
            try:                           # the saved training, if it fits
                fc = self._form_cfg()
                rep_ = aip_load(self._aip_key(), self._area_dir(name),
                                self.aip_masters, self.template_list, fc)
                if rep_ is not None:
                    self._aip_sig = aip_signature(self.aip_masters,
                                                  self.template_list, fc)
                    self.aip_report = rep_
            except (TypeError, ValueError):
                pass
        if cfg.get("method") == METHOD_PT:     # lowest score per object
            self._pt_fill_scores([m.get("score") for m in
                                  cfg.get("matches") or []],
                                 cfg.get("obj_scores"))
            self._pt_rule = cfg.get("pt_rule") or None
            self._pt_show_rule()
        if classify_area is not None:                 # CLS settings
            self._cls_cfg = classify_area.area_defaults(cfg.get("cls"))
            try:
                self._cls_masters = classify_area.load_masters(
                    self._area_dir(name))
            except RuntimeError as e:
                self._cls_masters = []
                Message.error(self, "Masters not loaded", str(e))
        if ocr_area is not None:                      # OCR settings
            self._ocr_cfg = ocr_area.area_defaults(cfg.get("ocr"))
        ins = inside_of(cfg)
        self.inside = ({"area": ins[0], "object": ins[1],
                        "anchor": list(ins[2]) if ins[2] else None}
                       if ins else None)
        self._teach_frame = data.get("frame") if ins else None
        self._fill_inside(self.inside)
        self.matches = None
        self.mode = self.MODE_LIVE
        self.canvas.fit()
        self.log(f"--- Editing area '{name}' ---")
        self._set_status(f"Editing '{name}': change the region, templates or "
                         "values, press Test Detect, then Save Area")
        self._update_buttons()

    def delete_area(self):
        name = self.cmb_area.currentData()
        if name is None:
            return
        if not Message.confirm(
                self, f"Delete area '{name}'?",
                "Its region, templates and master picture are deleted for "
                "good.", yes="Delete", no="Keep it"):
            return
        try:
            inner = sorted(descendants(
                self.parent_store.load_all_children(self.parent_name), name))
        except Exception:
            inner = []
        if inner:
            Message.warn(self, "DELETE THE INNER AREAS FIRST",
                         f"These areas sit inside '{name}': "
                         + ", ".join(inner))
            return
        names = [n for n in self.parent_store.list_children(self.parent_name)
                 if n != name]
        self.parent_store.save_parent_config(self.parent_name, names)
        shutil.rmtree(self.child_manager._paths(name)["dir"],
                      ignore_errors=True)
        self.log(f"Area '{name}' deleted")
        if self._editing == name:
            self._reset_area()
            self._update_buttons()
        if not names:
            self.app.heads.drop_scene_if_empty(self.head, self.parent_name)
        self._fill_areas()
        self._scale_lock()
        self._rel_drop(name)
        self._rel_show()
        self._set_status(f"Area '{name}' deleted")

    def clear_templates(self):
        self.template_list = []
        self.temp_reg_list = []
        self.matches = None
        self.aip_masters = []
        self._aip_sig = None
        self.aip_report = None
        self._show_aip()
        self.log("All templates removed - add new ones")
        self._set_status("Templates removed — select new template(s)")
        self._update_buttons()

    def finish_parent(self):
        children = self.parent_store.list_children(self.parent_name)
        if not children and self.master_scene:
            self.app.heads.add_parent(self.head, self.parent_name)
            self.log(f"Master QR scene '{self.parent_name}' saved")
            Message.info(
                self, "Scene finished",
                f"Master QR scene '{self.parent_name}' saved.\n\nIt has no "
                "areas — the camera reads its QR when the operator presses "
                "SCAN QR.")
            self.app.show_head(self.head, announce=False)
            return
        if not children and _cr_barcode_scene(self.parent_store,
                                              self.parent_name):
            self.app.heads.add_parent(self.head, self.parent_name)
            self.log(f"Barcode scene '{self.parent_name}' saved")
            Message.info(
                self, "Scene finished",
                f"Barcode scene '{self.parent_name}' saved.\n\nIt has no "
                "areas - it reads the barcode and finds the part name "
                "for the next scenes.")
            self.app.show_head(self.head, announce=False)
            return
        if not children:
            Message.warn(self, "No areas",
                                "No areas saved yet — save at least one "
                                "first.")
            return
        # areas against each other: the reference must cover every area
        if self.chk_rel.isChecked() and len(children) >= 2 and \
                self._rel_missing() and not getattr(self, "_rel_tried",
                                                    False):
            self._rel_tried = True       # one automatic try per Finish
            self.log("Setting the reference between the areas…")
            self.set_relation_ref(then=self.finish_parent)
            return
        self._rel_tried = False
        self.app.heads.add_parent(self.head, self.parent_name)
        self.log(f"Scene '{self.parent_name}' finished with areas: "
                 f"{children}")
        Message.info(self, "Scene finished",
                                f"Scene '{self.parent_name}' saved with "
                                f"{len(children)} area(s).")
        self.app.show_head(self.head, announce=False)

    def cancel(self):
        # a scene that never got an area does not exist: forget its QR
        # scanners too (otherwise a "master" could point at a ghost scene)
        if not self.app.heads.scene_exists(self.head, self.parent_name):
            self.app.heads.remove_qr_for_scene(self.head, self.parent_name)
        self.app.show_head(self.head, announce=False)

    # ------------------------------------------------------------------
    # 5. QR SCANNER (camera)
    #   Add QR -> rules -> draw the region -> "is it the master?" -> saved.
    #   Exactly one master per model; it is read at the start of each cycle.
    #   Every other QR scanner is read whenever its scene runs.
    # ------------------------------------------------------------------
    def _apply_master_lock(self):
        """Master QR scene: area building (ROI, templates, detection, save,
        next area) is switched off - the scene is only the QR."""
        for b in self._area_boxes:
            b.setEnabled(not self.master_scene)
        self._update_buttons()
        if self.master_scene:
            self._set_status("MASTER QR scene — only the QR lives here, no "
                             "areas.  Press Finish Scene to save it.")

    # -- barcode & part rules (cycle_rules.py) --------------------------------
    def _cr_section(self, lay):
        if not CR_AVAILABLE:
            return
        sec = QGroupBox(" BARCODE & PART RULES (OPTIONAL) ")
        sl = QVBoxLayout(sec)
        self.cr_lbl = QLabel("")
        self.cr_lbl.setWordWrap(True)
        self.cr_lbl.setStyleSheet("color: #c8c8d0; font-size: 8pt;")
        sl.addWidget(self.cr_lbl)
        b1 = styled_btn(sec, "Barcode / part list", self._cr_open_barcode,
                        color="#44444e")
        b1.setToolTip("Where this scene gets its barcode (camera, handheld "
                      "scanner, part serial) and which barcode is which part.")
        b2 = styled_btn(sec, "Part rules", self._cr_open_rules,
                        color="#44444e")
        b2.setToolTip("For each part: how each area of this scene is judged. "
                      "Every area is always checked; the scene is OK only "
                      "when all areas are OK.")
        sl.addWidget(btn_row([b1, b2]))
        lay.addWidget(sec)
        self._cr_refresh()

    def _cr_dirs(self):
        return (self.app.heads._head_dir(self.head),
                self.parent_store._parent_dir(self.parent_name))

    def _cr_refresh(self):
        if CR_AVAILABLE and hasattr(self, "cr_lbl"):
            try:
                self.cr_lbl.setText(cycle_rules_ui.summary(*self._cr_dirs()))
            except Exception as e:                   # noqa: BLE001
                self.cr_lbl.setText(f"(could not read the rules: {e})")

    def _cr_open_barcode(self):
        hd, sd = self._cr_dirs()
        os.makedirs(sd, exist_ok=True)
        dlg = cycle_rules_ui.BarcodeDialog(self, sys.modules[__name__], hd,
                                           sd, self.parent_name)
        if dlg.exec():
            self.log("Barcode / part list saved: "
                     + cycle_rules_ui.summary(hd, sd))
        self._cr_refresh()

    def _cr_open_rules(self):
        hd, sd = self._cr_dirs()
        try:
            areas = list(self.parent_store.list_children(self.parent_name))
        except Exception:                            # noqa: BLE001
            areas = []
        if not areas:
            Message.warn(self, "NO AREAS YET",
                         "Save at least one area of this scene first.")
            return
        earlier = {}
        for sc in self.app.heads.list_parents(self.head):
            if sc == self.parent_name:
                continue
            try:
                names = list(self.parent_store.list_children(sc))
            except Exception:                        # noqa: BLE001
                names = []
            if cycle_rules.has_barcode(cycle_rules.load_rules(
                    self.parent_store._parent_dir(sc))):
                names.append("QR:barcode")
            earlier[sc] = names
        os.makedirs(sd, exist_ok=True)
        dlg = cycle_rules_ui.RulesDialog(self, sys.modules[__name__], hd, sd,
                                         self.parent_name, areas, earlier,
                                         test_run=self._cr_test_run)
        if dlg.exec():
            self.log("Part rules saved: " + cycle_rules_ui.summary(hd, sd))
        self._cr_refresh()

    def _cr_test_run(self):
        """Every saved area of this scene on the picture of NOW."""
        frame = self._frame()
        if frame is None:
            return None, "No camera picture yet."
        try:
            loaded = self.parent_store.load_all_children(self.parent_name)
            if not loaded:
                return None, "This scene has no saved areas yet."
            return run_areas(frame, loaded, self._model_pin, analyze_pins,
                             key_prefix=f"{self.head}/{self.parent_name}",
                             area_dir=self._area_dir), ""
        except Exception as e:                       # noqa: BLE001
            return None, f"Test failed: {e}"

    def _qr_refresh_list(self):
        self._qr_items = self.app.heads.qr_scanners_for_scene(
            self.head, self.parent_name)
        self.master_scene = any(q["master"] for q in self._qr_items)
        if self.qr_list_lbl is None:
            return
        if self._qr_items:
            lines = [f"{'*' if q['master'] else '-'} {q['name']}"
                     f"{' (MASTER)' if q['master'] else ''} — "
                     f"{'region' if q.get('roi_norm') else 'full frame'}, "
                     f"{QrRules.from_dict(q).describe()}"
                     for q in self._qr_items]
        else:
            lines = ["no QR scanner in this scene yet"]
        m = self.app.heads.get_master_qr(self.head,
                                         include_scene=self.parent_name)
        lines.append(f"master: '{m['name']}' (scene {m['scene']})" if m
                     else "This model has no main QR code yet")
        self.qr_list_lbl.setText("\n".join(lines))

    def qr_add_start(self):
        if self.master_scene:
            Message.info(
                self, "Master QR scene",
                "This scene holds the master QR — a master scene contains "
                "only that QR (no areas, no other QR).\n\nRemove it first "
                "(Remove) to change it, or create another scene.")
            return
        if self.mode not in (self.MODE_LIVE, self.MODE_RESULT):
            Message.info(
                self, "Finish this step first",
                "Finish or reset the ROI / template selection first, "
                "then add the QR scanner.")
            return
        if self.mode == self.MODE_RESULT:
            self.result_img = None
            self.canvas.fit()
        taken = [q["name"] for q in self._qr_items]
        n = 1
        while f"QR_{n}" in taken:
            n += 1
        dlg = QrConfigDialog(self, f"QR_{n}", taken)
        if dlg.exec() != QDialog.DialogCode.Accepted or not dlg.result_cfg:
            return
        self.qr_pending = dlg.result_cfg
        self.mode = self.MODE_QR
        self.canvas.select_enabled = True
        self.canvas.clear_rect()
        self._set_status("Drag a rectangle around the QR code, then press Use this region "
                         "(or Use whole picture to search everywhere)")
        self._update_buttons()

    def qr_confirm_region(self):
        if (self.mode != self.MODE_QR or not self.qr_pending
                or self.canvas.pending_rect is None):
            return
        if not self._live_wh:
            Message.error(self, "No camera",
                                 "No camera frame available yet.")
            return
        w, h = self._live_wh
        self._qr_save_pending(norm_from_rect(self.canvas.pending_rect, w, h))

    def qr_use_full_frame(self):
        if self.mode != self.MODE_QR or not self.qr_pending:
            return
        self._qr_save_pending(None)

    def _qr_save_pending(self, norm):
        cfg = self.qr_pending
        existing = self.app.heads.get_master_qr(self.head,
                                                include_scene=self.parent_name)
        # a master scene holds ONLY the master QR: it must be alone in a
        # scene that has no areas (saved, or being drawn) and no other QR
        has_areas = bool(
            self.parent_store.list_children(self.parent_name)
            or self.current_child_saved or self.reg is not None
            or self.template_list)
        alone = not self._qr_items and not has_areas
        master = False
        if not alone:
            Message.info(
                self, "Not a master scene",
                f"'{cfg['name']}' is saved as a normal QR of this scene.\n\n"
                "A MASTER QR needs a scene of its own: no areas and no other "
                "QR.  To make a master, press Add Scene on the model page "
                "and add the QR there.")
        elif existing is None:
            master = Message.confirm(
                self, "Is this the main QR code?",
                f"The main QR code is the one the camera reads at the start "
                f"of every part.\n\nA model can have only one main QR code, "
                f"and its scene then holds nothing else.\n\nChoose No to "
                f"use '{cfg['name']}' as an ordinary QR check in this scene.",
                yes="Yes, main QR", no="No, ordinary QR")
        else:
            master = Message.confirm(
                self, "This model already has a main QR code",
                f"The main QR code is now '{existing['name']}', in the scene "
                f"'{existing['scene']}'. Only one is allowed.\n\nUse "
                f"'{cfg['name']}' as the main QR code instead? The old one "
                f"is removed.",
                yes="Use the new one", no="Keep the old one")
        item = self.app.heads.add_qr_scanner(
            self.head, self.parent_name, cfg["name"], norm,
            cfg["length"], cfg["starts_with"], master)
        self.log(f"QR scanner '{item['name']}' saved"
                 f"{' as MASTER' if master else ''} — "
                 f"{'region' if norm else 'full frame'}, "
                 f"{QrRules.from_dict(item).describe()}")
        self.qr_pending = None
        self.mode = self.MODE_LIVE
        self.canvas.select_enabled = False
        self.canvas.clear_rect()
        self._qr_refresh_list()
        self._set_status(f"QR scanner '{item['name']}' saved OK — use Test "
                         "to check the reading")
        self._apply_master_lock()

    def _qr_cancel_quiet(self):
        if self.qr_pending is None and self.mode != self.MODE_QR:
            return
        self.qr_pending = None
        if self.mode == self.MODE_QR:
            self.mode = self.MODE_LIVE
            self.canvas.select_enabled = False
            self.canvas.clear_rect()

    def qr_cancel(self):
        self._qr_cancel_quiet()
        self._set_status("QR setup cancelled")
        self._update_buttons()

    def qr_remove(self):
        if not self._qr_items:
            return
        names = [f"{q['name']}{' (MASTER)' if q['master'] else ''}"
                 for q in self._qr_items]
        choice, ok = QInputDialog.getItem(self, "Remove QR scanner",
                                          "Remove:", names, 0, False)
        if not ok:
            return
        q = self._qr_items[names.index(choice)]
        self.app.heads.remove_qr_scanner(self.head, q["id"])
        self.log(f"QR scanner '{q['name']}' removed")
        self._qr_refresh_list()
        self._apply_master_lock()
        if q["master"]:
            Message.warn(
                self, "Master removed",
                "That was the master QR — the model has no master now.  "
                "Add another QR scanner and mark it as master.")

    def qr_test_read(self):
        """Read now with the real reader (same code path as production):
        the QR being set up (its region so far), else every QR of the scene."""
        if self._qr_testing:
            return
        targets = []
        if self.mode == self.MODE_QR and self.qr_pending:
            roi = None
            if self.canvas.pending_rect is not None and self._live_wh:
                roi = norm_from_rect(self.canvas.pending_rect,
                                     *self._live_wh)
            targets.append((f"{self.qr_pending['name']} (setup)", roi,
                            QrRules.from_dict(self.qr_pending)))
        else:
            for q in self._qr_items:
                targets.append((q["name"], q.get("roi_norm"),
                                QrRules.from_dict(q)))
        if not targets:
            self.log("Nothing to test — add a QR scanner first")
            return
        qc = self.app.app_config.data["qr"]
        timeout = float(qc.get("scene_timeout_s", 3.0))
        agree = int(qc.get("min_agree", 2))
        src = self.app.camera.qr_source()
        self._qr_testing = True
        self._update_buttons()
        self.log(f"Testing {len(targets)} QR scanner(s) — readers: "
                 + ", ".join(available_backends()))

        def work():
            out = []
            for label, roi, rules in targets:
                try:
                    res = QrReader().read_stream(src, rules, roi,
                                                 timeout_s=timeout,
                                                 min_agree=agree)
                except Exception:
                    res = QrResult(reason="ERROR:\n"
                                          + traceback.format_exc())
                out.append((label, res))

            def apply():
                if not self._alive:
                    return
                for label, res in out:
                    if res.ok:
                        self.log(f"QR '{label}': OK '{res.value}'  "
                                 f"({res.frames} frames · {res.elapsed:.2f}s "
                                 f"· {res.backend})")
                    else:
                        self.log(f"QR '{label}': X {res.reason}")
                self._qr_testing = False
                self._update_buttons()
            self.after(0, apply)
        threading.Thread(target=work, daemon=True).start()

    # -- camera of this scene ----------------------------------------------
    def _fill_prof(self, current=""):
        self.cmb_prof.blockSignals(True)
        self.cmb_prof.clear()
        cid = self.cmb_cam.currentData()
        for n in self._cam_store.profiles_for(cid):
            self.cmb_prof.addItem(n, n)
        if self.cmb_prof.count() == 0:
            self.cmb_prof.addItem("(none saved - use Tune camera)", "")
        self.cmb_prof.setCurrentIndex(max(0, self.cmb_prof.findData(current)))
        self.cmb_prof.blockSignals(False)

    def _cam_choice(self):
        if self.cmb_cam is None:
            return None, ""
        return self.cmb_cam.currentData(), self.cmb_prof.currentData() or ""

    def _apply_camera_choice(self):
        cid, prof = self._cam_choice()
        if cid:
            self.app.camera.use(cid, prof)

    def _cam_changed(self, _i=None):
        self._fill_prof("")
        self._prof_changed()

    def _prof_changed(self, _i=None):
        cid, prof = self._cam_choice()
        self._cam_store.set_scene(self.parent_name, cid, prof)
        self._apply_camera_choice()
        self._show_ref()

    def _show_ref(self):
        if self.cmb_cam is None:
            return
        ref = self._cam_store.get_ref(self.parent_name)
        self.lbl_ref.setText(
            f"Light reference: brightness {ref['mean']:.0f}, sharpness "
            f"{ref['sharp']:.0f}  ({ref['when'][:16].replace('T', ' ')})"
            if ref else
            "Light reference: not set yet. It is set by itself for this "
            "scene (one for all its areas).")

    def _auto_light_ref(self, tries=5):
        """The scene has no light reference: take it now, by itself.  One
        reference serves every area of the scene."""
        if not self._alive or self.master_scene:
            return
        try:
            if self._cam_store.get_ref(self.parent_name):
                return
        except Exception:
            return
        frame = self.app.camera.get_frame()
        if frame is None:
            if tries > 0:
                QTimer.singleShot(1500,
                                  lambda: self._auto_light_ref(tries - 1))
            return
        self._cam_store.set_ref(self.parent_name, image_stats(frame))
        self._show_ref()
        self.log("Light reference saved for this scene (automatic)")

    def set_light_ref(self):
        frame = self.app.camera.get_frame()
        if frame is None:
            Message.error(self, "No camera",
                          "No camera picture available yet.")
            return
        self._cam_store.set_ref(self.parent_name, image_stats(frame))
        self._show_ref()
        Message.ok(self, "Light reference saved",
                   "The operator is warned when the light changes too "
                   "much from this picture.")

    def tune_camera(self):
        """Full-screen camera tuning (same as the model's Cameras screen)."""
        app = self.app
        app.camera.release()
        dlg = QDialog(self)
        dlg.setWindowTitle("Tune the cameras")
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(0, 0, 0, 0)
        wz = ModelCameraWizard(self._cam_store, start="panel")
        wz.done.connect(dlg.accept)
        lay.addWidget(wz)
        dlg.showMaximized()
        dlg.exec()
        wz.shutdown()
        cur = self._cam_choice()
        self._fill_prof(cur[1])
        app.camera.start()
        self._prof_changed()

    def auto_balance(self):
        ok = self.app.camera.auto_balance()
        self.log("auto_balance " + ("done" if ok else "FAILED"))


# ============================================================================
# AUTO SCALE  -  one factor from the real screen, applied to EVERYTHING
# (fonts, buttons, panels, popups, spacing) so the same program looks right
# on a 1280x720 panel PC, a 1080p monitor or a 4K screen.
#   design size = 1600 x 900  ->  factor 1.0
#   1366x768 -> 0.85      1920x1080 -> 1.2      3840x2160 (100%) -> 2.0 (max)
# Override: set  ui: scale: 1.3  in models/app_config.yaml,
#           or the environment variable VISION_UI_SCALE=1.3
# ============================================================================
DESIGN_W, DESIGN_H = 1600.0, 900.0
SCALE_MIN, SCALE_MAX = 0.8, 2.0


def auto_ui_scale(screen_w, screen_h):
    f = min(screen_w / DESIGN_W, screen_h / DESIGN_H)
    return max(SCALE_MIN, min(SCALE_MAX, f))


def _forced_scale():
    """A scale the user fixed by hand (env var or app_config.yaml), or None."""
    val = os.environ.get("VISION_UI_SCALE")
    if not val:
        try:
            with open(APP_CONFIG_PATH) as f:
                val = ((yaml.safe_load(f) or {}).get("ui") or {}).get("scale")
        except (OSError, yaml.YAMLError, AttributeError):
            val = None
    try:
        v = float(val)
        return max(0.5, min(3.0, v)) if v > 0 else None
    except (TypeError, ValueError):
        return None


def _prepare_scale():
    """Must run BEFORE the QApplication exists: reads the screen with a
    throw-away QGuiApplication, then sets QT_SCALE_FACTOR."""
    if os.environ.get("QT_SCALE_FACTOR"):
        return
    from PyQt6.QtGui import QGuiApplication
    from PyQt6 import sip
    f = _forced_scale()
    if f is None:
        tmp = QGuiApplication(sys.argv)
        scr = tmp.primaryScreen()
        geo = scr.size() if scr is not None else None
        f = auto_ui_scale(geo.width(), geo.height()) if geo else 1.0
        sip.delete(tmp)
    os.environ["QT_SCALE_FACTOR"] = f"{f:.2f}"


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3 and sys.argv[1] == "--set-master":
        _cfg = AppConfig()
        _cfg.data["security"]["master_password_sha256"] = \
            hash_password(sys.argv[2])
        _cfg.save()
        print("Master password changed.")
        sys.exit(0)
    _prepare_scale()
    qt_app = QApplication(sys.argv)
    qt_app.setStyleSheet(GLOBAL_QSS)
    app = App()
    app.show()
    sys.exit(qt_app.exec())