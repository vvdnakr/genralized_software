"""
hardware.py  -  what this PC can do, and what the software recommends.

The user may always choose; these are only suggestions shown in the wizard.
"""
import torch


def has_gpu():
    try:
        return torch.cuda.is_available()
    except Exception:                                    # noqa: BLE001
        return False


def gpu_name():
    try:
        return torch.cuda.get_device_name(0) if has_gpu() else ""
    except Exception:                                    # noqa: BLE001
        return ""


def recommend(engine="featcae"):
    """-> dict: level, where ('local'/'kaggle'), why (plain words)."""
    gpu = has_gpu()
    if engine == "patchcore":
        # no training, only a memory bank: fine on a CPU
        return {"level": 3 if gpu else 2, "where": "local",
                "why": ("PatchCore needs no training, only good pictures, so "
                        "it runs here" + (" on the GPU." if gpu else
                                          " on the CPU."))}
    if gpu:
        return {"level": 3, "where": "local",
                "why": f"GPU found ({gpu_name() or 'CUDA'}): train here, "
                       "level 3 is a good balance."}
    return {"level": 1, "where": "kaggle",
            "why": "No GPU here: level 1 keeps the check fast on the CPU; "
                   "train the heavier levels on Kaggle (free GPU)."}


def level_help(engine="featcae"):
    base = {1: "Fast - light, runs on a CPU",
            2: "Standard - the usual choice",
            3: "Accurate - a GPU helps",
            4: "Maximum - most accurate, needs a GPU"}
    return base
