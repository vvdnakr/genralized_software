"""
weights.py  -  the pretrained networks, kept in one folder next to the
program:  defect_weights/     (copy that folder to a PC without internet)

teacher_small.pth comes with the program.  Everything else is downloaded once,
when a training needs it.  A download is checked before it is used.
"""
import hashlib
import os
import shutil
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
_EAD = "https://raw.githubusercontent.com/nelson1425/EfficientAD/main/models/"
FILES = {     # name -> (address, start of the sha256, MB)
    "teacher_small": (_EAD + "teacher_small.pth", "b98a6a139087a0d7", 11),
    "teacher_medium": (_EAD + "teacher_medium.pth", "a66e1513cbc252e7", 32),
    "resnet18": ("https://download.pytorch.org/models/"
                 "resnet18-f37072fd.pth", "f37072fd", 45),
    "resnet50": ("https://download.pytorch.org/models/"
                 "resnet50-11ad3fa6.pth", "11ad3fa6", 98),
    "wide_resnet50_2": ("https://download.pytorch.org/models/"
                        "wide_resnet50_2-9ba9bcbe.pth", "9ba9bcbe", 263),
}


def folder():
    return os.environ.get("DEFECT_WEIGHTS") or os.path.join(
        os.path.dirname(HERE), "defect_weights")


def path(name):
    return os.path.join(folder(), name + ".pth")


def have(name):
    return os.path.isfile(path(name))


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def get(name, log=print):
    """Path of the file; downloads it when it is not there.
    RuntimeError with plain words when that is not possible."""
    p = path(name)
    if os.path.isfile(p):
        return p
    url, sha, mb = FILES[name]
    os.makedirs(folder(), exist_ok=True)
    tmp = p + ".part"
    log(f"Downloading {name} ({mb} MB, only once)...")
    try:
        with urllib.request.urlopen(url, timeout=30) as r, \
                open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        if not _sha(tmp).startswith(sha):
            raise RuntimeError("the downloaded file is damaged")
        os.replace(tmp, p)
    except Exception as e:                               # noqa: BLE001
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise RuntimeError(
            f"The pretrained network '{name}' is not on this PC and could "
            f"not be downloaded ({e}). Connect the internet once, or "
            f"put {os.path.basename(url)} into {folder()} as {name}.pth"
        ) from None
    return p
