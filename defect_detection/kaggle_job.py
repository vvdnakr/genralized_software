"""
kaggle_job.py  -  one training on Kaggle (free online NVIDIA card), started
and followed from this PC.

    python -m defect_detection.kaggle_job <area folder> <run id> [--follow]

  1. pictures (+ the pretrained network, so that Kaggle needs no internet)
     go into two PRIVATE Kaggle data sets - only again when they changed
  2. a PRIVATE notebook is started; it carries the program code in itself and
     runs the same train_worker.py as this PC
  3. its log is followed; the word "save" or "kill" can be sent through ntfy.sh (random
     channel, no pictures) when that is switched on
  4. the model is downloaded into the run folder, checked and measured HERE

Account, token and names come from Part Train (part_train/kaggle_cloud.py),
so the token has to be entered only once.  Talks with the window through the
same "@@DD" lines as a local training.
"""
import base64
import hashlib
import io
import json
import os
import shutil
import sys
import threading
import time
import traceback
import zipfile

from . import weights
from .project import DDProject, read_json, write_json
from .train_worker import emit

EXTRA_SET = "ifigotin/imagenetmini-1000"        # everyday pictures, option
MAX_HOURS = 10.5                                # Kaggle ends a run at 12 h
POLL = float(os.environ.get("DEFECT_POLL", 15))


def kc():
    try:
        from part_train import kaggle_cloud
        return kaggle_cloud
    except ImportError as e:
        raise RuntimeError("Training on Kaggle uses the Kaggle part of Part "
                           f"Train, which is not there ({e})") from None


def slugs(area_dir):
    k = kc().area_key(area_dir)
    return f"vs-dd-data-{k}", f"vs-dd-nets-{k}", f"vs-dd-train-{k}"


def state(p):
    return read_json(os.path.join(p.dir, "kaggle.json"), {}) or {}


def save_state(p, **kw):
    write_json(os.path.join(p.dir, "kaggle.json"), dict(state(p), **kw))


def nets_of(job):
    """Pretrained networks a training needs"""
    from .advice import PARAMS
    c = dict(PARAMS[job["kind"]][job["level"]], **(job.get("params") or {}))
    return ["teacher_" + c["size"] if job["kind"] == "efficientad" else
            c["backbone"]]


def zip_files(items):
    """items [(path, name in zip)] -> (function that writes it, digest)"""
    h = hashlib.sha1()
    for f, n in items:
        st = os.stat(f)
        h.update(f"{n}|{st.st_size}|{st.st_mtime_ns}\n".encode())

    def write(zp):
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
            for f, n in items:
                z.write(f, n)
    return write, h.hexdigest()


def send(api, p, user, slug, items, label):
    """One private data set holding one zip; no upload when unchanged."""
    k = kc()
    ds = f"{user}/{slug}"
    write, digest = zip_files(items)
    sent = state(p).get("sent") or {}
    try:
        api.dataset_status(ds)
        there = True
    except Exception:                                    # noqa: BLE001
        there = False
    if there and sent.get(slug) == digest:
        emit("log", text=f"Kaggle already has the {label}")
        return ds
    folder = os.path.join(p.dir, "_upload")
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    try:
        with open(os.path.join(folder, "dataset-metadata.json"), "w") as f:
            json.dump(k.dataset_metadata(user, slug), f)
        zp = os.path.join(folder, slug.rsplit("-", 1)[0] + ".zip")
        write(zp)
        emit("phase", text=f"Uploading the {label} "
             f"({os.path.getsize(zp) / 1e6:.0f} MB, private)...")
        r = api.dataset_create_version(
            folder, "Vision Suite", quiet=True, delete_old_versions=True) \
            if there else api.dataset_create_new(folder, public=False,
                                                 quiet=True)
        if getattr(r, "error", None):
            raise RuntimeError(f"Kaggle refused the upload: {r.error}")
        time.sleep(min(5, POLL))            # the new version must show up
        t0 = time.time()
        while True:
            try:
                s = str(api.dataset_status(ds)).lower()
            except Exception:                            # noqa: BLE001
                s = ""
            if "ready" in s:
                break
            if "error" in s or "fail" in s:
                raise RuntimeError(f"Kaggle could not use the {label} ({s})")
            if time.time() - t0 > 1800:
                raise RuntimeError(f"Kaggle did not finish the {label} in "
                                   "30 minutes")
            time.sleep(min(10, POLL))
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    save_state(p, sent=dict(sent, **{slug: digest}))
    return ds


def code_blob():
    here = os.path.dirname(os.path.abspath(__file__))
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(here)):
            if f.endswith(".py") and f not in ("wizard.py", "views.py",
                                               "kaggle_box.py", "curves.py",
                                               "train_page.py",
                                               "convert_page.py"):
                z.write(os.path.join(here, f), "defect_detection/" + f)
    return base64.b64encode(b.getvalue()).decode()


NOTEBOOK = r'''# Vision Suite - defect detection training (made by the program; private)
import base64, glob, io, json, os, shutil, socket, subprocess, sys
import threading, time, urllib.request, zipfile

JOB = __JOB__
RID = __RID__
MARK = __MARK__
TOPIC = __TOPIC__
RELAY = __RELAY__
GPU = __GPU__
RETURN_NETS = __NETS__
CODE = "__CODE__"
IN, W = "/kaggle/input", "/kaggle/working"
TMP = "/tmp/vs"
OUT = os.path.join(W, "run")
os.makedirs(OUT, exist_ok=True)
os.makedirs(TMP, exist_ok=True)


def emit(ev, **kw):
    line = "@@DD " + json.dumps(dict(kw, ev=ev, run_mark=MARK))
    print("\n" + line, flush=True)
    with open(os.path.join(OUT, "events.jsonl"), "a") as f:
        f.write(line + "\n")


def fail(text):
    emit("failed", text=text)
    sys.exit(1)


def bring(name, first, dst):
    """a data set: still a zip, or already unpacked by Kaggle"""
    for z in glob.glob(IN + "/**/" + name + ".zip", recursive=True):
        zipfile.ZipFile(z).extractall(dst)
        return True
    for f in glob.glob(IN + "/**/" + first, recursive=True):
        shutil.copytree(os.path.dirname(f), dst, dirs_exist_ok=True)
        return True
    return False


zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall(TMP + "/code")
area = TMP + "/area"
dd = area + "/defect_detection"
if not bring("vs-dd-data", "vs_dd_data.txt", dd):
    fail("The pictures did not arrive in the notebook. Start again.")
nets = TMP + "/nets"
os.makedirs(nets, exist_ok=True)
bring("vs-dd-nets", "vs_dd_nets.txt", nets)
rd = dd + "/runs/" + RID
os.makedirs(rd)
extra = ""
if JOB.get("extra"):
    for d in sorted(glob.glob(IN + "/**/imagenet*", recursive=True)):
        if os.path.isdir(d):
            extra = d
            break
json.dump(dict(JOB, extra_dir=extra), open(rd + "/job.json", "w"))

try:
    socket.create_connection(("pypi.org", 443), timeout=6).close()
    net = True
except OSError:
    net = False
code = "import torch; torch.zeros(9, device='cuda').add_(1).sum().item()"
gpu = subprocess.run([sys.executable, "-c", code],
                     capture_output=True).returncode == 0
emit("log", text="Kaggle: NVIDIA card " + ("ready" if gpu else "NOT usable")
     + ", internet " + ("yes" if net else "no"))
if GPU and not gpu:
    fail("Kaggle gave no usable NVIDIA card. Usual reasons: the phone number "
         "of the Kaggle account is not verified, the weekly hours are used "
         "up, or the machine 'P100' was chosen (take T4).")
if net:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx",
                    "onnxruntime"], capture_output=True)


def relay():
    since = str(int(time.time()) - 5)
    while True:
        try:
            u = RELAY + "/" + TOPIC + "/json?poll=1&since=" + since
            with urllib.request.urlopen(u, timeout=20) as r:
                for ln in r.read().decode().splitlines():
                    m = json.loads(ln)
                    if m.get("event") == "message":
                        since = m.get("id", since)
                        w = m.get("message", "").strip()
                        if w in ("save", "kill"):
                            with open(rd + "/stop", "w") as f:
                                f.write(w)
        except Exception:
            pass
        time.sleep(8)


if TOPIC and net:
    threading.Thread(target=relay, daemon=True).start()
elif TOPIC:
    emit("log", text="The notebook has no internet: Stop cannot reach it, "
         "cancel it on the Kaggle page if needed")
env = dict(os.environ, PYTHONPATH=TMP + "/code", PYTHONUNBUFFERED="1",
           DEFECT_WEIGHTS=nets)
p = subprocess.Popen([sys.executable, "-m", "defect_detection.train_worker",
                      area, RID], stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True, env=env)
last = None
for line in p.stdout:
    if not line.startswith("@@DD "):
        sys.stdout.write(line)
        sys.stdout.flush()
        continue
    m = json.loads(line[5:])
    last = m["ev"]
    if last != "done":                  # "done" only after the files are out
        emit(m.pop("ev"), **m)
p.wait()
if last == "done":
    for f in os.listdir(rd):
        if f not in ("job.json", "stop"):
            shutil.copy(os.path.join(rd, f), OUT)
    for n in RETURN_NETS:
        f = os.path.join(nets, n + ".pth")
        if os.path.isfile(f):
            shutil.copy(f, os.path.join(OUT, "net_" + n + ".pth"))
    emit("done", run=RID)
elif last not in ("failed", "stopped"):
    fail("The training on Kaggle ended without a result.")
sys.exit(0 if last in ("done", "stopped") else 1)
'''


def notebook(job, rid, mark, topic, gpu, back):
    j = {k: v for k, v in job.items() if k not in ("active", "limit")}
    j.update(device="auto", max_hours=MAX_HOURS)
    s = NOTEBOOK
    for k, v in (("JOB", repr(j)), ("RID", repr(rid)), ("MARK", repr(mark)),
                 ("TOPIC", repr(topic)), ("RELAY", repr(kc().RELAY)),
                 ("GPU", repr(bool(gpu))), ("NETS", repr(back)),
                 ("CODE", code_blob())):
        s = s.replace(f"__{k}__", v)
    return s


def start(api, p, rid, job, user):
    k = kc()
    data, nets, train = slugs(p.area_dir)
    mark = os.path.join(p.dir, "vs_dd_data.txt")
    with open(mark, "w") as f:
        f.write("Vision Suite defect detection pictures")
    os.utime(mark, (1e9, 1e9))
    items = [(mark, "vs_dd_data.txt")] + [
        (f, f"{c}/{os.path.basename(f)}") for c in ("ok", "ng")
        for f in p.shots(c)]
    ds = [send(api, p, user, data, items, "pictures")]
    os.remove(mark)
    back, have = [], []
    for n in nets_of(job) + ["teacher_small"]:
        if n in have:
            continue
        try:
            weights.get(n, lambda t: emit("log", text=t))
            have.append(n)
        except RuntimeError:
            back.append(n)         # Kaggle loads it and gives it back to us
            emit("log", text=f"{n} is not on this PC: Kaggle downloads it "
                 "and sends it back with the model")
    if have:
        m2 = os.path.join(p.dir, "vs_dd_nets.txt")
        with open(m2, "w") as f:
            f.write("pretrained networks")
        os.utime(m2, (1e9, 1e9))
        # every network this area ever needed stays in, so changing the
        # level back does not upload again
        old = [n for n in state(p).get("nets", []) if weights.have(n)]
        have = sorted(set(have) | set(old))
        ds.append(send(api, p, user, nets, [(m2, "vs_dd_nets.txt")] + [
            (weights.path(n), n + ".pth") for n in have],
            "pretrained network"))
        os.remove(m2)
        save_state(p, nets=have)
    kg = job["kaggle"]
    if job.get("extra") and job["kind"] == "efficientad":
        ds.append(EXTRA_SET)
    gpu = k.MACHINE[kg.get("machine", "t4")][2]
    topic = k.new_topic() if kg.get("relay") else None
    mk = hashlib.sha1(f"{rid}{time.time()}".encode()).hexdigest()[:12]
    folder = os.path.join(p.dir, "_kernel")
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    try:
        with open(os.path.join(folder, "run.py"), "w",
                  encoding="utf-8") as f:
            f.write(notebook(job, rid, mk, topic, gpu, back))
        with open(os.path.join(folder, "kernel-metadata.json"), "w") as f:
            json.dump(k.kernel_metadata(user, train, ds, gpu), f)
        emit("phase", text="Starting the notebook on Kaggle...")
        r = api.kernels_push(folder, acc=gpu)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if getattr(r, "error", None):
        raise RuntimeError(f"Kaggle refused the notebook: {r.error}")
    bad = getattr(r, "invalid_dataset_sources", None) or \
        getattr(r, "invalidDatasetSources", None)
    if bad:
        emit("log", text=f"Kaggle did not attach: {', '.join(bad)}")
    save_state(p, kernel=f"{user}/{train}", run=rid, mark=mk, topic=topic,
               started=time.time())


class Follow:
    """The log of the notebook -> events (only those of OUR run: the same
    notebook may still show the log of an older one)."""

    def __init__(self, api, kid, mark):
        self.api, self.kid, self.mark = api, kid, mark
        self.end = threading.Event()
        self.seen, self.lock = set(), threading.Lock()
        self.final = None

    def line(self, ln):
        i = ln.find("@@DD ")
        if i < 0:
            return
        try:
            m = json.loads(ln[i + 5:])
        except ValueError:
            return
        if m.pop("run_mark", None) != self.mark:
            return
        key = json.dumps(m, sort_keys=True)
        with self.lock:
            if key in self.seen:
                return
            self.seen.add(key)
        if m["ev"] in ("done", "failed", "stopped"):
            self.final = m
        else:
            emit(m.pop("ev"), **m)

    def run(self):
        while not self.end.is_set():
            buf = ""
            try:
                for it in self.api.kernels_logs_stream(self.kid):
                    if self.end.is_set():
                        return
                    buf += it.get("data", "") if isinstance(it, dict) \
                        else str(it)
                    *ls, buf = buf.replace("\r", "\n").split("\n")
                    for ln in ls:
                        self.line(ln)
            except Exception:                            # noqa: BLE001
                pass                       # not started yet / connection
            self.line(buf)
            self.end.wait(min(10, POLL))


def download(api, kid, tmp):
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    token = None
    while True:
        _f, token = api.kernels_output(kid, tmp, file_pattern=r"^run/.*",
                                       force=True, quiet=True,
                                       page_token=token, page_size=50)
        if not token:
            break
    d = os.path.join(tmp, "run")
    return d if os.path.isdir(d) else tmp


def follow(api, p, rid):
    k = kc()
    st = state(p)
    kid, topic, rd = st["kernel"], st.get("topic"), p.run_dir(rid)
    url = k.kernel_url(*kid.split("/"))
    emit("cloud", url=url, relay=bool(topic))
    fo = Follow(api, kid, st["mark"])
    threading.Thread(target=fo.run, daemon=True).start()
    word = last = sent = None
    t0, told, errors = time.time(), False, 0
    while True:
        want = None
        if os.path.exists(os.path.join(rd, "stop")):
            with open(os.path.join(rd, "stop")) as f:
                want = f.read().strip() or "kill"
        if want and want != sent:
            sent = want
            try:
                if not topic:
                    raise RuntimeError("remote stop was switched off")
                k.relay_send(topic, want)
                emit("log", text="Stop was sent to Kaggle")
            except Exception as e:                       # noqa: BLE001
                emit("log", text=f"Stop could not be sent ({e}). Press "
                     f"'Cancel run' on the Kaggle page: {url}")
        msg = ""
        try:
            r = api.kernels_status(kid)
            word = k.status_word(getattr(r, "status", r))
            msg = getattr(r, "failure_message", None) or ""
            errors = 0
        except Exception as e:                           # noqa: BLE001
            errors += 1
            if errors == 4:
                emit("log", text="No connection to Kaggle, trying again... "
                     + k.friendly(str(e)))
        if word != last:
            last = word
            emit("phase", text={
                "queued": "Waiting for a Kaggle machine...",
                "running": "Training on Kaggle...",
                "complete": "Finished on Kaggle",
                "error": "The run on Kaggle ended with an error",
                "cancelled": "The run was cancelled on Kaggle"}.get(
                    word, f"Kaggle: {word}"))
        if word == "queued" and not told and time.time() - t0 > 360:
            told = True
            emit("log", text="Still waiting. Usual reasons: the weekly GPU "
                 "hours are used up, another notebook of yours is running, "
                 "or Kaggle is busy. It starts by itself.")
        if errors == 0 and word in ("complete", "error", "cancelled"):
            break
        time.sleep(POLL)
    fo.end.set()
    tmp = os.path.join(rd, "_out")
    try:
        emit("phase", text="Downloading the model...")
        emit("progress", value=0.94)
        for a in (1, 2, 3):
            try:
                d = download(api, kid, tmp)
                break
            except Exception as e:                       # noqa: BLE001
                if a == 3:
                    raise RuntimeError(
                        "the model could not be downloaded: "
                        + k.friendly(str(e)) + " - it stays on Kaggle; "
                        "press 'Follow the last Kaggle run' later") from None
                time.sleep(POLL)
        ev = os.path.join(d, "events.jsonl")
        if os.path.isfile(ev):
            with open(ev, encoding="utf-8") as f:
                for ln in f:
                    fo.line(ln)
        m = fo.final
        if m is None or m["ev"] == "failed":
            save_state(p, run=None)            # nothing left to wait for
        if m is None:
            raise RuntimeError(k.friendly(
                f"The Kaggle run ended ({word}) without a result. {msg}")
                + f"  See {url}")
        if m["ev"] == "stopped":
            return "stopped"
        if m["ev"] == "failed":
            raise RuntimeError(m["text"])
        for f in sorted(os.listdir(d), key=lambda n: n == "result.json"):
            src = os.path.join(d, f)
            if f == "events.jsonl":
                continue
            if f.startswith("net_"):
                n = f[4:-4]
                if n in weights.FILES and not weights.have(n) and \
                        weights._sha(src).startswith(weights.FILES[n][1]):
                    os.makedirs(weights.folder(), exist_ok=True)
                    shutil.move(src, weights.path(n))
                continue
            # result.json last and under another name: the run only counts
            # after the check on this PC
            shutil.move(src, os.path.join(
                rd, "result.part" if f == "result.json" else f))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return "done"


def main():
    area, rid = sys.argv[1], sys.argv[2]
    p = DDProject(area)
    rd = p.run_dir(rid)
    try:
        k = kc()
        api = k.api()
        job = read_json(os.path.join(rd, "job.json"))
        if "--follow" not in sys.argv:
            user = job["kaggle"].get("user") or k.settings().get("username")
            if not user:
                raise RuntimeError("Type your Kaggle user name")
            start(api, p, rid, job, user)
        if follow(api, p, rid) == "stopped":
            save_state(p, run=None)
            emit("stopped")
            return
        emit("phase", text="Checking the model on this PC...")
        part = os.path.join(rd, "result.part")
        r = read_json(part)
        r["trained_on"] = "Kaggle"
        os.remove(part)
        write_json(os.path.join(rd, "result.json"), r)
        try:
            from .finish import finish
            finish(p, rid, lambda t: emit("log", text=t), renew=True,
                   progress=lambda q: emit("progress",
                                           value=0.96 + 0.04 * q))
        except Exception:
            os.remove(os.path.join(rd, "result.json"))
            raise
        save_state(p, run=None)
        emit("done", run=rid)
    except Exception as e:                               # noqa: BLE001
        t = str(e) if isinstance(e, RuntimeError) else \
            f"{type(e).__name__}: {e}"
        try:
            t = kc().friendly(t) if not isinstance(e, RuntimeError) else t
        except RuntimeError:
            pass
        emit("failed", text=t, trace=traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
