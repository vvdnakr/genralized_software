"""
kaggle_worker.py  -  run one training on Kaggle and report it like a local
training (same "@@PT" events, same run folder at the end).

    python -m part_train.kaggle_worker job.json

job.json = the local training job + "kaggle": {"user", "machine",
"relay": bool, "resume": bool}.  With "resume" nothing is uploaded or
started: the last run of the area's notebook is followed / downloaded.

Files the wizard drops into the run folder:
    STOP   -> "stop" through the relay (stop after the batch, check, save)
    KILL   -> "kill" through the relay (stop at once, keep last epoch)
"""
import json
import os
import shutil
import sys
import threading
import time
import traceback

from part_train.train_worker import Job, emit, log, parse, prepare_data
from part_train import kaggle_cloud as kc

K_RUN = "/kaggle/working/run"
OUT_PATTERN = (r"^run/(weights/(best|last)\.pt|results\.csv|events\.jsonl|"
               r"[^/]+\.(png|jpg|csv|yaml)|test/[^/]+\.(png|jpg)|"
               r"checkpoint_best_total\.pth|last\.ckpt|log\.txt)$")


class Seen:
    """Events already passed on (the log stream replays after a drop)."""

    def __init__(self):
        self.keys = set()
        self.lock = threading.Lock()
        self.done = None
        self.failed = None

    def key(self, e):
        return (e.get("ev"), e.get("t"), e.get("epoch"), e.get("i"))

    def take(self, e, run_dir):
        with self.lock:
            k = self.key(e)
            if k in self.keys:
                return
            self.keys.add(k)
        e = remap(e, run_dir)
        ev = e.pop("ev")
        e.pop("t", None)
        if ev == "done":
            self.done = e                # passed on after the download
            return
        if ev == "failed":
            self.failed = e
            return
        emit(ev, **e)


def remap(e, run_dir):
    """Kaggle paths -> the local run folder."""
    out = {}
    for k, v in e.items():
        if isinstance(v, str) and v.startswith(K_RUN):
            v = run_dir + v[len(K_RUN):]
        out[k] = v
    return out


def stream_logs(api, kid, run_dir, seen, stop_flag):
    """Kaggle's live log stream -> events (reconnects; stops at the end)."""
    buf = ""
    fails = 0
    while not stop_flag.is_set() and fails < 30:
        try:
            for item in api.kernels_logs_stream(kid):
                if stop_flag.is_set():
                    return
                txt = item.get("data", "") if isinstance(item, dict) \
                    else str(item)
                buf += txt.replace("\r", "\n")
                lines = buf.split("\n")
                buf = lines.pop()
                for ln in lines:
                    e = parse(ln)
                    if e is not None:
                        seen.take(e, run_dir)
                    elif ln.strip():
                        sys.stdout.write(ln.rstrip() + "\n")   # raw log
                        sys.stdout.flush()
            fails += 1                     # stream ended (maybe queued)
        except Exception:                               # noqa: BLE001
            fails += 1
        stop_flag.wait(10)


def _send_dataset(api, p, user, slug, make_zip, zip_name, digest, key,
                  label):
    """Create / update one private Kaggle dataset holding one zip, only when
    its content changed (digest kept in kaggle/state.json under `key`)."""
    ds_id = f"{user}/{slug}"
    st = kc.load_state(p)
    exists = True
    try:
        api.dataset_status(ds_id)
    except Exception:                                   # noqa: BLE001
        exists = False
    if exists and st.get(key) == digest:
        log(f"Kaggle: the {label} there is up to date - no upload")
        return ds_id
    folder = p.path("kaggle", "upload")
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    with open(os.path.join(folder, "dataset-metadata.json"), "w") as f:
        json.dump(kc.dataset_metadata(user, slug), f)
    zp = os.path.join(folder, zip_name)
    emit("stage", text=f"Packing the {label}…")
    make_zip(zp)
    mb = os.path.getsize(zp) / 1e6
    emit("stage", text=f"Uploading the {label} to Kaggle ({mb:.0f} MB, "
         "private)… this can take a while on a slow line")
    if exists:
        r = api.dataset_create_version(folder, "Vision Suite update",
                                       quiet=True, delete_old_versions=True)
    else:
        r = api.dataset_create_new(folder, public=False, quiet=True)
    err = getattr(r, "error", None)
    if err:
        raise RuntimeError(f"upload refused: {err}")
    emit("stage", text=f"Kaggle is preparing the {label}…")
    t0 = time.time()
    while time.time() - t0 < 1800:
        try:
            s_ = str(api.dataset_status(ds_id)).lower()
        except Exception:                               # noqa: BLE001
            s_ = ""
        if "ready" in s_:
            break
        if "error" in s_ or "fail" in s_:
            raise RuntimeError(f"Kaggle could not process the {label} "
                               f"({s_})")
        time.sleep(10)
    else:
        raise RuntimeError(f"Kaggle did not finish the {label} in 30 min")
    kc.save_state(p, **{key: digest})
    shutil.rmtree(folder, ignore_errors=True)
    log(f"Kaggle: {label} ready ({mb:.0f} MB)")
    return ds_id


def upload(api, job, p, split, info, user):
    """The training pictures (only when they changed) -> dataset id."""
    digest = kc.data_digest(info, split, list(p.classes))
    return _send_dataset(
        api, p, user, kc.dataset_slug(job.area_dir),
        lambda zp: kc.write_bundle(zp, p.path("project.json"), info, split),
        "bundle.zip", digest, "digest", "training pictures")


def upload_tools(api, job, p, user):
    """Offline kit (library wheels + pretrained weights) so the notebook
    also trains when Kaggle gives it no internet.  None if it failed."""
    import zipfile
    build = p.path("kaggle", "tools_build")
    shutil.rmtree(build, ignore_errors=True)
    try:
        emit("stage", text="Preparing the offline kit (library + "
             "pretrained weights)…")
        got = kc.build_tools(job.model, build, log=lambda t: log(t, "warn"),
                             start=job.start)
        if not got:
            return None

        def make_zip(zp):
            with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
                for r, _d, fs in os.walk(build):
                    for f in fs:
                        q = os.path.join(r, f)
                        z.write(q, os.path.relpath(q, build))
        return _send_dataset(api, p, user, kc.tools_slug(job.area_dir),
                             make_zip, "tools.zip", kc.tools_digest(build),
                             "tools_digest", "offline kit")
    except Exception as e:                              # noqa: BLE001
        if job.start:          # without it there is nothing to go on from
            raise RuntimeError("the model to start from could not be "
                               "uploaded to Kaggle: "
                               + kc.friendly(str(e))) from None
        log(f"Offline kit not uploaded ({kc.friendly(str(e))}) - the "
            "notebook then needs internet", "warn")
        return None
    finally:
        shutil.rmtree(build, ignore_errors=True)


def push(api, job, p, ds_ids, user, machine, topic):
    slug = kc.kernel_slug(job.area_dir)
    folder = p.path("kaggle", "kernel")
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    acc = kc.MACHINE[machine][2]
    with open(os.path.join(folder, "run.py"), "w", encoding="utf-8") as f:
        f.write(kc.kernel_script(job.d, job.model["backend"], topic,
                                 gpu=bool(acc)))
    with open(os.path.join(folder, "kernel-metadata.json"), "w") as f:
        json.dump(kc.kernel_metadata(user, slug, ds_ids, acc), f, indent=2)
    emit("stage", text="Starting the notebook on Kaggle…")
    r = api.kernels_push(folder, acc=acc)
    err = getattr(r, "error", None)
    if err:
        raise RuntimeError(kc.friendly(f"Kaggle refused the notebook: {err}"))
    ver = getattr(r, "version_number", None) or getattr(r, "versionNumber",
                                                        None)
    return f"{user}/{slug}", ver


def download(api, kid, run_dir, tmp):
    """The useful output files -> run folder (all pages)."""
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    token, n = None, 0
    while True:
        files, token = api.kernels_output(kid, tmp, file_pattern=OUT_PATTERN,
                                          force=True, quiet=True,
                                          page_token=token, page_size=50)
        n += len(files or [])
        if not token:
            break
    src = os.path.join(tmp, "run")
    if not os.path.isdir(src):
        src = tmp
    for r, _d, fs in os.walk(src):
        for f in fs:
            a = os.path.join(r, f)
            b = os.path.join(run_dir, os.path.relpath(a, src))
            os.makedirs(os.path.dirname(b), exist_ok=True)
            shutil.move(a, b)
    shutil.rmtree(tmp, ignore_errors=True)
    return n


def main(path):
    job = Job(path)
    kg = job.d["kaggle"]
    run_dir = job.run_dir
    for f in ("STOP", "KILL"):
        if os.path.isfile(os.path.join(run_dir, f)):
            os.remove(os.path.join(run_dir, f))
    api = kc.api()
    user = kg.get("user") or kc.settings().get("username")
    if not user:
        raise RuntimeError("the Kaggle user name is missing")
    from part_train.project import PartProject
    p = PartProject(job.area_dir)
    if kg.get("resume"):
        st = kc.load_state(p)
        kid, ver, topic = st.get("kernel"), None, st.get("topic")
        if not kid:
            raise RuntimeError("no Kaggle run to follow for this area")
        emit("start", model=job.model["id"], name=job.model["name"],
             counts={}, hardware=["Kaggle"], settings=job.s, data_dir="")
    else:
        if job.start:
            from part_train.start_from import cloud_name
            job.start["cloud"] = cloud_name(job.start["path"])
        emit("stage", text="Preparing the data (labels for this model)…")
        p, split, info = prepare_data(job)
        if not split.get("train"):
            raise RuntimeError("no training pictures - generate them first")
        ds_ids = [upload(api, job, p, split, info, user)]
        tools = upload_tools(api, job, p, user)
        if tools:
            ds_ids.append(tools)
        topic = kc.new_topic() if kg.get("relay", True) else None
        kid, ver = push(api, job, p, ds_ids, user, kg.get("machine", "t4"),
                        topic)
        kc.save_state(p, kernel=kid, topic=topic, run_dir=run_dir,
                      model_id=job.model["id"], settings=job.s,
                      started=time.time())
    url = kc.kernel_url(*kid.split("/")[:2])
    emit("cloud", url=url, kernel=kid, relay=bool(topic))
    seen = Seen()
    stop_flag = threading.Event()
    lid = f"{kid}/{ver}" if ver else kid
    th = threading.Thread(target=stream_logs, args=(api, lid, run_dir, seen,
                                                    stop_flag), daemon=True)
    th.start()
    sent = set()
    last, word, t0 = None, "queued", time.time()
    raw_last, hinted, last_tick = None, False, 0.0
    while True:
        for f, w in (("STOP", "stop"), ("KILL", "kill")):
            if w not in sent and os.path.isfile(os.path.join(run_dir, f)):
                sent.add(w)
                if topic:
                    try:
                        kc.relay_send(topic, w)
                        log(f"Sent '{w}' to the Kaggle notebook")
                    except Exception as e:              # noqa: BLE001
                        log(f"Could not reach the relay ({e}) - stop it on "
                            f"the Kaggle page: {url}", "warn")
                else:
                    log("No relay for this run: stop it on the Kaggle page "
                        f"({url}) - 'Cancel run'", "warn")
        try:
            r = api.kernels_status(kid)
            raw = getattr(r, "status", r)
            word = kc.status_word(raw)
            msg = getattr(r, "failure_message", None) or ""
        except Exception as e:                          # noqa: BLE001
            raw, word, msg = None, "unknown", kc.friendly(str(e))
        if str(raw) != raw_last:            # what Kaggle really says
            raw_last = str(raw)
            log(f"Kaggle status: {str(raw).split('.')[-1]}"
                + (f" - {msg}" if msg else ""))
        if word in ("queued", "unknown") and seen.keys:
            word = "running"           # the notebook already prints its log
        waited = (time.time() - t0) / 60.0
        if word == "queued" and time.time() - last_tick > 60:
            last_tick = time.time()
            if last == "queued":
                emit("stage", text=f"Waiting for a Kaggle machine… "
                     f"{waited:.0f} min")
        if word == "queued" and waited > 6 and not hinted:
            hinted = True
            log("Still waiting for Kaggle after 6 min. Usual reasons: "
                "(1) the weekly GPU hours are used up (kaggle.com -> "
                "Settings, 'Quotas'); (2) another notebook of yours is "
                "already running on a GPU - an interactive notebook left "
                "open in the browser counts too: stop it; (3) Kaggle is "
                "busy - it starts by itself. Press 'Open on Kaggle' to see "
                "what the notebook page says.", "warn")
        if word != last:
            emit("stage", text={"queued": "Waiting for a Kaggle machine…",
                                "running": "Training on Kaggle…",
                                "complete": "Kaggle run finished - "
                                            "downloading the results…",
                                "error": "The Kaggle run failed",
                                "cancelled": "The Kaggle run was cancelled",
                                }.get(word, f"Kaggle status: {word}"))
            last = word
        if word in ("complete", "error", "cancelled"):
            break
        if word == "queued" and time.time() - t0 > 3 * 3600:
            raise RuntimeError("no Kaggle machine after 3 hours (GPU quota "
                               "used up this week?)")
        time.sleep(15)
    time.sleep(5)
    stop_flag.set()
    try:
        n = download(api, kid, run_dir, os.path.join(run_dir, "_kaggle_out"))
        log(f"Downloaded {n} result file(s) from Kaggle")
    except Exception as e:                              # noqa: BLE001
        log(f"Downloading the results failed: {kc.friendly(str(e))} - they "
            f"stay on the Kaggle page: {url}", "warn")
    ev_file = os.path.join(run_dir, "events.jsonl")     # missed events
    if os.path.isfile(ev_file):
        with open(ev_file) as f:
            for ln in f:
                e = parse(ln)
                if e is not None:
                    seen.take(e, run_dir)
    if seen.done is not None:
        d = seen.done
        for k in ("best", "last"):
            if d.get(k) and not os.path.isfile(d[k]):
                d[k] = None
        if not d.get("best"):
            for n_ in ("weights/best.pt", "weights/last.pt",
                       "checkpoint_best_total.pth"):
                if os.path.isfile(os.path.join(run_dir, n_)):
                    d["best"] = os.path.join(run_dir, n_)
                    break
        d["run_dir"] = run_dir
        emit("done", **d)
        return
    if seen.failed is not None:
        emit("failed", **seen.failed)
        sys.exit(1)
    tail = ""
    try:
        tail = (api.kernels_logs(kid) or "")[-1500:]
    except Exception:                                   # noqa: BLE001
        pass
    emit("failed", text=kc.friendly(f"The Kaggle run ended ({word}) without "
                                    f"a result. {msg}") +
         f"  See {url}", trace=tail)
    sys.exit(1)


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception as e:                              # noqa: BLE001
        emit("failed", text=kc.friendly(f"{e}"),
             trace=traceback.format_exc()[-3000:])
        sys.exit(1)