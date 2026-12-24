"""
kaggle_cloud.py  -  train a Part Train model on Kaggle (free cloud GPU).

How it works (kaggle_worker.py does the steps, the wizard shows them):
  1. the data set (already exported for the chosen model) is uploaded as a
     PRIVATE Kaggle dataset - only again when the pictures changed
  2. a PRIVATE Kaggle notebook (script) is pushed: it carries the Part Train
     code inside itself, installs the training library, trains with the same
     train_worker.py as on this PC and writes the result to /kaggle/working
  3. live progress comes from Kaggle's own log stream (the notebook prints
     the same "@@PT" lines as a local training)
  4. "Stop and save" / "Stop now" reach the notebook through a relay
     (ntfy.sh, a free public message service; a random channel per run,
     only the words "stop" / "kill" are sent).  Without the relay the run
     can only be cancelled on the Kaggle website.
  5. at the end the weights, curves and result pictures are downloaded into
     the run folder, exactly where a local training puts them

Credentials: the API token from kaggle.com/settings/api is kept in
~/.kaggle/access_token (only readable by this user, where the Kaggle client
reads it by itself).  The user name is kept in ~/.kaggle/vision_suite.json.
Nothing of it is ever written into the project.
"""
import base64
import hashlib
import io
import json
import os
import re
import stat
import urllib.request
import uuid
import zipfile

KAGGLE_DIR = os.path.join(os.path.expanduser("~"), ".kaggle")
TOKEN_FILE = os.path.join(KAGGLE_DIR, "access_token")
LEGACY_FILE = os.path.join(KAGGLE_DIR, "kaggle.json")
SETTINGS_FILE = os.path.join(KAGGLE_DIR, "vision_suite.json")
RELAY = "https://ntfy.sh"

URL_SIGNUP = "https://www.kaggle.com/account/login?phase=startRegisterTab"
URL_PHONE = "https://www.kaggle.com/settings"
URL_API = "https://www.kaggle.com/settings/api"

# (key, label, accelerator for "kernels push", GPU description for the
#  automatic settings or None for CPU)
MACHINES = [
    ("t4", "GPU T4 (16 GB) - recommended", "NvidiaTeslaT4",
     {"name": "Tesla T4 (Kaggle)", "mem_gb": 15.0, "cc": "7.5", "sms": 40}),
    ("p100", "GPU P100 (Kaggle may run a newer GPU instead)",
     "NvidiaTeslaP100",
     {"name": "Tesla P100 (Kaggle)", "mem_gb": 16.0, "cc": "6.0",
      "sms": 56}),
    ("cpu", "CPU only (no GPU hours used, slow)", None, None),
]
MACHINE = {m[0]: m for m in MACHINES}


# ----------------------------------------------------------- credentials
def installed():
    """(ok, text) - is the Kaggle client (pip package 'kaggle' >= 2) here?
    Only looks for the package: importing it already talks to kaggle.com."""
    import importlib.util
    try:
        spec = importlib.util.find_spec("kaggle")
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        return False, ("the Kaggle client is not installed - run: python "
                       "install_training.py --kaggle")
    try:
        from importlib.metadata import version
        major = int(version("kaggle").split(".")[0])
    except Exception:                                   # noqa: BLE001
        major = 2
    if major < 2:
        return False, ("the Kaggle client is too old for API tokens - run: "
                       "python install_training.py --kaggle")
    return True, ""


def settings():
    try:
        with open(SETTINGS_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_settings(**kw):
    os.makedirs(KAGGLE_DIR, exist_ok=True)
    d = settings()
    d.update(kw)
    with open(SETTINGS_FILE, "w") as f:
        json.dump(d, f, indent=2)


def has_token():
    return bool(os.environ.get("KAGGLE_API_TOKEN")) or \
        os.path.isfile(TOKEN_FILE) or os.path.isfile(LEGACY_FILE)


def save_token(token):
    """Store the API token where the Kaggle client reads it, readable only
    by this user.  Accepts the new token (KGAT_...) or the content of an old
    kaggle.json ({"username", "key"})."""
    token = (token or "").strip()
    if not token:
        raise ValueError("the token is empty")
    os.makedirs(KAGGLE_DIR, exist_ok=True)
    if token.startswith("{"):
        d = json.loads(token)
        if not d.get("username") or not d.get("key"):
            raise ValueError("kaggle.json needs 'username' and 'key'")
        path, text = LEGACY_FILE, json.dumps({"username": d["username"],
                                              "key": d["key"]})
        save_settings(username=d["username"])
    else:
        if not re.fullmatch(r"[A-Za-z0-9_\-]{20,200}", token):
            raise ValueError("this does not look like a Kaggle API token "
                             "(copy it from kaggle.com/settings/api)")
        path, text = TOKEN_FILE, token
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    return path


def forget_token():
    for p in (TOKEN_FILE,):
        try:
            os.remove(p)
        except OSError:
            pass


def api():
    """Authenticated KaggleApi (raises RuntimeError with plain words)."""
    ok, why = installed()
    if not ok:
        raise RuntimeError(why)
    if not has_token():
        raise RuntimeError("no Kaggle API token yet - paste it in the Kaggle "
                           "box (Create it at kaggle.com/settings/api)")
    from kaggle.api.kaggle_api_extended import KaggleApi
    a = KaggleApi()
    try:
        a.authenticate()
    except (Exception, SystemExit) as e:                # noqa: BLE001
        raise RuntimeError(f"Kaggle did not accept the token ({e}). Make a "
                           "new token at kaggle.com/settings/api") from None
    return a


def check():
    """Connection test -> {"ok", "user", "text"}."""
    try:
        a = api()
        a.kernels_list(mine=True, page_size=1)
        user = None
        for k in ("config_values", "_config_values"):
            user = (getattr(a, k, None) or {}).get("username") or user
        return {"ok": True, "user": user, "text": "Connected to Kaggle" + (
            f" as {user}" if user else "")}
    except Exception as e:                              # noqa: BLE001
        return {"ok": False, "user": None, "text": friendly(str(e))}


def friendly(msg):
    low = msg.lower()
    if any(w in low for w in ("connectionpool", "max retries", "resolve",
                              "connection", "timed out", "proxy", "ssl")):
        return ("No connection to kaggle.com - is this PC on the internet "
                f"(firewall / proxy)? ({msg[:200]})")
    if "phone" in low or "verif" in low:
        return ("Kaggle needs a phone-verified account for GPU and internet "
                "in notebooks: kaggle.com/settings -> Phone verification. "
                f"({msg[:200]})")
    if "401" in low or "unauthor" in low or "403" in low:
        return ("Kaggle refused the token (wrong, expired or revoked). Make "
                f"a new one at kaggle.com/settings/api. ({msg[:200]})")
    if "quota" in low or "limit" in low:
        return f"Kaggle limit reached: {msg[:300]}"
    return msg[:500]


# ----------------------------------------------------------------- names
def area_key(area_dir):
    return hashlib.sha1(os.path.abspath(area_dir).encode()).hexdigest()[:8]


def dataset_slug(area_dir):
    return f"vs-pt-data-{area_key(area_dir)}"


def kernel_slug(area_dir):
    return f"vs-pt-train-{area_key(area_dir)}"


def kernel_url(user, slug):
    return f"https://www.kaggle.com/code/{user}/{slug}"


def kaggle_hw(machine):
    """The hardware dict the automatic settings expect, for a Kaggle box."""
    gpu = MACHINE.get(machine, MACHINES[0])[3]
    return {"os": "Kaggle", "python": "3", "cpu": "Kaggle CPU", "cores": 4,
            "gpus": [dict(index=0, free_gb=gpu["mem_gb"], **gpu)]
            if gpu else [], "cuda": "12" if gpu else None, "torch": "2",
            "mps": False, "openvino": False, "jetson": False,
            "problems": [], "ram_gb": 29.0, "ram_free_gb": 26.0,
            "disk_free_gb": 19.0}


# ----------------------------------------------------------------- relay
def new_topic():
    return "vs-pt-" + uuid.uuid4().hex[:24]


def relay_send(topic, word, timeout=10):
    req = urllib.request.Request(f"{RELAY}/{topic}", data=word.encode(),
                                 method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status == 200


# ------------------------------------------------------------ the bundle
def data_digest(info, split, classes):
    h = hashlib.sha1()
    h.update(json.dumps([split, classes], sort_keys=True).encode())
    root = info["dir"]
    for r, _d, fs in sorted(os.walk(root)):
        for f in sorted(fs):
            p = os.path.join(r, f)
            h.update(os.path.relpath(p, root).encode())
            h.update(str(os.path.getsize(p)).encode())
    return h.hexdigest()


def write_bundle(zip_path, project_json, info, split):
    """bundle.zip:  vs_bundle.json, area/part_train/project.json,
    data/<format>/...   (the exported pictures + labels)."""
    fmt = info["format"]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
        z.writestr("vs_bundle.json", json.dumps({"format": fmt,
                                                 "split": split}))
        z.write(project_json, "area/part_train/project.json")
        root = info["dir"]
        for r, _d, fs in os.walk(root):
            for f in fs:
                p = os.path.join(r, f)
                z.write(p, os.path.join("data", fmt,
                                        os.path.relpath(p, root)))


def code_blob():
    """The Part Train package (.py files) as base64 zip, put INTO the
    notebook so the code always matches this PC."""
    here = os.path.dirname(os.path.abspath(__file__))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(here)):
            if f.endswith(".py"):
                z.write(os.path.join(here, f), os.path.join("part_train", f))
    return base64.b64encode(buf.getvalue()).decode()


def pip_spec(backend):
    """What the notebook installs: the same versions as on this PC."""
    def ver(mod):
        try:
            from importlib.metadata import version
            return version(mod)
        except Exception:                               # noqa: BLE001
            return None
    if backend == "ultralytics":
        v = ver("ultralytics")
        return [f"ultralytics=={v}" if v else "ultralytics"]
    if backend == "rfdetr":
        v = ver("rfdetr")
        return [f"rfdetr[train]=={v}" if v else "rfdetr[train]"]
    return []                        # torchvision is on Kaggle already


def tools_slug(area_dir):
    return f"vs-pt-tools-{area_key(area_dir)}"


def build_tools(model, dest, log=print, start=None):
    """Offline kit for a Kaggle machine WITHOUT internet:
        dest/wheels/   the training library (pure Python wheels, no deps -
                       everything else is on Kaggle's image already)
        dest/weights/  the pretrained weights of the chosen model
    Returns a short list of what is in it."""
    import shutil
    import subprocess
    import sys
    os.makedirs(os.path.join(dest, "wheels"), exist_ok=True)
    os.makedirs(os.path.join(dest, "weights"), exist_ok=True)
    got = []
    be = model["backend"]
    if be == "ultralytics":
        specs = pip_spec(be) + ["ultralytics-thop"]
        r = subprocess.run([sys.executable, "-m", "pip", "download",
                            "--no-deps", "-q", "-d",
                            os.path.join(dest, "wheels")] + specs,
                           capture_output=True, text=True)
        if r.returncode == 0:
            got.append("wheels: " + ", ".join(specs))
        else:
            log("offline kit: the wheels could not be downloaded "
                f"({r.stderr.strip()[-200:]})")
        name = model["weights"]
        src = name if os.path.isfile(name) else None
        if src is None:
            try:
                from ultralytics.utils.downloads import attempt_download_asset
                cwd = os.getcwd()
                tmp = os.path.join(dest, "_dl")
                os.makedirs(tmp, exist_ok=True)
                os.chdir(tmp)
                try:
                    src = os.path.abspath(str(attempt_download_asset(name)))
                finally:
                    os.chdir(cwd)
            except Exception as e:                      # noqa: BLE001
                log(f"offline kit: weights {name} not found ({e})")
        if src and os.path.isfile(src):
            shutil.copy2(src, os.path.join(dest, "weights", name))
            got.append(f"weights: {name}")
        shutil.rmtree(os.path.join(dest, "_dl"), ignore_errors=True)
    if start:                 # the trained model the training starts from
        shutil.copy2(start["path"], os.path.join(dest, "weights",
                                                 start["cloud"]))
        got.append(f"start model: {start['cloud']}")
    # files kept for PCs without internet (torchvision, RF-DETR)
    local = os.path.join("models", "part_train_weights")
    if os.path.isdir(local):
        for f in os.listdir(local):
            shutil.copy2(os.path.join(local, f),
                         os.path.join(dest, "weights", f))
            got.append(f"weights: {f}")
    if be == "torchvision":
        try:
            import torch
            hub = os.path.join(torch.hub.get_dir(), "checkpoints")
            total = 0
            for f in sorted(os.listdir(hub)) if os.path.isdir(hub) else []:
                q = os.path.join(hub, f)
                total += os.path.getsize(q)
                if f.endswith(".pth") and total < 600e6:
                    shutil.copy2(q, os.path.join(dest, "weights", f))
                    got.append(f"weights: {f}")
        except Exception:                               # noqa: BLE001
            pass
    with open(os.path.join(dest, "vs_tools.json"), "w") as f:
        json.dump({"model": model["id"], "files": got}, f)
    return got


def tools_digest(dest):
    h = hashlib.sha1()
    for r, _d, fs in sorted(os.walk(dest)):
        for f in sorted(fs):
            p = os.path.join(r, f)
            h.update(os.path.relpath(p, dest).encode())
            h.update(str(os.path.getsize(p)).encode())
    return h.hexdigest()


KERNEL_TEMPLATE = r'''# Vision Suite - Part Train training run (made by the program; private)
import base64, glob, io, json, os, shutil, subprocess, sys, threading, time
import urllib.request, zipfile

JOB = __JOB__
PIP = __PIP__
TOPIC = __TOPIC__
GPU_WANTED = __GPU__
RELAY = __RELAY__
CODE = "__CODE__"
W = "/kaggle/working"
RUN = os.path.join(W, "run")
EVENTS = os.path.join(RUN, "events.jsonl")
os.makedirs(RUN, exist_ok=True)


def emit(ev, **kw):
    kw["ev"] = ev
    kw["t"] = round(time.time(), 2)
    line = "@@PT " + json.dumps(kw, default=float)
    print("\n" + line, flush=True)
    with open(EVENTS, "a") as f:
        f.write(line + "\n")


def log(text, level="info"):
    emit("log", level=level, text=text)


# 1. the code
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall(
    os.path.join(W, "code"))
sys.path.insert(0, os.path.join(W, "code"))

# 2. the data set (Kaggle may or may not have unpacked bundle.zip)
def find_bundle():
    for p in glob.glob("/kaggle/input/**/vs_bundle.json", recursive=True):
        return os.path.dirname(p)
    for z in glob.glob("/kaggle/input/**/bundle.zip", recursive=True):
        out = os.path.join(W, "bundle")
        zipfile.ZipFile(z).extractall(out)
        return out
    return None

src = find_bundle()
if src is None:
    emit("failed", text="the data set was not found in the notebook "
         "(/kaggle/input). Start again - the upload may not have finished.")
    sys.exit(1)
meta = json.load(open(os.path.join(src, "vs_bundle.json")))
area = os.path.join(W, "area")
os.makedirs(os.path.join(area, "part_train"), exist_ok=True)
shutil.copy(os.path.join(src, "area", "part_train", "project.json"),
            os.path.join(area, "part_train", "project.json"))
log(f"Kaggle: data found ({sum(len(v) for v in meta['split'].values())} "
    "pictures)")

# 3. what this Kaggle machine has: GPU? internet?
def gpu_name():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name",
                            "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=20)
        return r.stdout.strip().splitlines()[0] if r.returncode == 0 \
            and r.stdout.strip() else None
    except Exception:
        return None

def online():
    import socket
    try:
        socket.create_connection(("pypi.org", 443), timeout=6).close()
        return True
    except Exception:
        return False

GPU = gpu_name()
NET = online()
log(f"Kaggle machine: GPU {GPU or 'none'}, internet "
    f"{'yes' if NET else 'NO'}")
if GPU_WANTED and not GPU:
    emit("failed", text="Kaggle gave this notebook NO GPU" + (
        " and NO internet" if not NET else "") + ". This happens when the "
        "Kaggle account is not phone-verified (kaggle.com -> Settings -> "
        "Phone verification), or when the weekly GPU hours are used up. "
        "Verify the phone and start again, or choose 'CPU only'.")
    sys.exit(1)

def find_tools():
    for p in glob.glob("/kaggle/input/**/vs_tools.json", recursive=True):
        return os.path.dirname(p)
    for z in glob.glob("/kaggle/input/**/tools.zip", recursive=True):
        out = os.path.join(W, "tools")
        zipfile.ZipFile(z).extractall(out)
        return out
    return None

TOOLS = find_tools()
if TOOLS:                       # pretrained weights brought along
    wd = os.path.join(W, "models", "part_train_weights")
    os.makedirs(wd, exist_ok=True)
    for f in glob.glob(os.path.join(TOOLS, "weights", "*")):
        shutil.copy(f, wd)
        if f.endswith(".pt"):
            shutil.copy(f, W)   # Ultralytics looks in the work folder

# 4. the training library
def pip(args):
    return subprocess.run([sys.executable, "-m", "pip", "install", "-q"]
                          + args, capture_output=True, text=True)

if PIP:
    r = None
    if NET:
        log("Kaggle: installing " + ", ".join(PIP) + " ...")
        r = pip(PIP)
        if r.returncode != 0:
            r = pip([p.split("==")[0] for p in PIP])
    if (r is None or r.returncode != 0) and TOOLS:
        whl = glob.glob(os.path.join(TOOLS, "wheels", "*.whl"))
        if whl:
            log("Kaggle: installing the library brought along (no "
                "internet)")
            r = pip(["--no-deps", "--no-index"] + whl)
    if r is None or r.returncode != 0:
        emit("failed", text="the training library could not be installed "
             "on Kaggle: the notebook has no internet" + (
                 "" if NET else " (phone-verify the Kaggle account: "
                 "kaggle.com -> Settings -> Phone verification)") +
             " and no offline kit was usable. " +
             ((r.stderr[-400:]) if r is not None else ""))
        sys.exit(1)

# 5. stop / kill through the relay
child = {"p": None, "killed": False}

def relay():
    since = str(int(time.time()) - 5)
    while True:
        try:
            u = f"{RELAY}/{TOPIC}/json?poll=1&since={since}"
            with urllib.request.urlopen(u, timeout=20) as r:
                for ln in r.read().decode().splitlines():
                    m = json.loads(ln)
                    if m.get("event") != "message":
                        continue
                    since = m.get("id", since)
                    word = (m.get("message") or "").strip().lower()
                    if word == "stop":
                        open(os.path.join(RUN, "STOP"), "w").close()
                        log("Stop asked from the PC: checking and saving...")
                    elif word == "kill" and child["p"] is not None:
                        child["killed"] = True
                        log("Stop now asked from the PC", "warn")
                        child["p"].kill()
        except Exception:
            pass
        time.sleep(8)

if TOPIC and NET:
    threading.Thread(target=relay, daemon=True).start()
elif TOPIC:
    log("No internet on Kaggle: the Stop buttons cannot reach this run - "
        "cancel it on the Kaggle page if needed", "warn")

# 6. train - the same worker as on the PC
job = dict(JOB)
job.update(area_dir=area, run_dir=RUN,
           prepared={"dir": os.path.join(src, "data", meta["format"]),
                     "split": meta["split"]})
jp = os.path.join(W, "job.json")
json.dump(job, open(jp, "w"))
env = dict(os.environ, PYTHONPATH=os.path.join(W, "code"),
           PYTHONUNBUFFERED="1")
p = subprocess.Popen([sys.executable, "-m", "part_train.train_worker", jp],
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                     text=True, env=env, cwd=W, bufsize=1)
child["p"] = p
ev = open(EVENTS, "a")
for line in p.stdout:
    sys.stdout.write(line)
    sys.stdout.flush()
    k = line.find("@@PT ")
    if k >= 0:
        ev.write(line[k:].rstrip("\n") + "\n")
        ev.flush()
code = p.wait()
if child["killed"]:
    best = None
    for n in ("weights/best.pt", "weights/last.pt",
              "checkpoint_best_total.pth", "checkpoint.pth"):
        if os.path.isfile(os.path.join(RUN, n)):
            best = os.path.join(RUN, n)
            break
    emit("done", best=best, last=best, run_dir=RUN, stopped=True,
         killed=True)
    code = 0
# keep the output small: only the run folder matters
for d in ("code", "area", "bundle", "tools", "models"):
    shutil.rmtree(os.path.join(W, d), ignore_errors=True)
sys.exit(code)
'''


def kernel_script(job, backend, topic, gpu=True):
    """The notebook source for one run."""
    j = {k: job[k] for k in ("model_id", "settings")}
    if job.get("start"):                 # brought along in the offline kit
        j["start"] = dict(job["start"], path="models/part_train_weights/"
                          + job["start"]["cloud"])
    return (KERNEL_TEMPLATE
            .replace("__JOB__", repr(j))
            .replace("__GPU__", repr(bool(gpu)))
            .replace("__PIP__", repr(pip_spec(backend)))
            .replace("__TOPIC__", repr(topic))
            .replace("__RELAY__", repr(RELAY))
            .replace("__CODE__", code_blob()))


def kernel_metadata(user, slug, ds_ids, gpu):
    return {"id": f"{user}/{slug}", "title": slug, "code_file": "run.py",
            "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": bool(gpu),
            "enable_internet": True, "dataset_sources": list(ds_ids),
            "competition_sources": [], "kernel_sources": []}


def dataset_metadata(user, slug):
    return {"title": slug, "id": f"{user}/{slug}",
            "licenses": [{"name": "CC0-1.0"}]}


def status_word(st):
    """Kaggle status enum / text -> queued | running | complete | error |
    cancelled | unknown."""
    s = str(st).lower()
    for w in ("queued", "running", "complete", "error", "cancel"):
        if w in s:
            return "cancelled" if w == "cancel" else w
    return "unknown"


def state_path(project):
    return project.path("kaggle", "state.json")


def load_state(project):
    try:
        with open(state_path(project)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_state(project, **kw):
    os.makedirs(project.path("kaggle"), exist_ok=True)
    d = load_state(project)
    d.update(kw)
    with open(state_path(project), "w") as f:
        json.dump(d, f, indent=2)