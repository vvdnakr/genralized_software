"""
nets.py  -  the pretrained networks (feature extractors) and small helpers.

A model remembers which network it was trained with and only ever runs with
the same one.  There is no silent replacement by an untrained network.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import weights
from .engine_base import RIM, prepare

OUT = 384                                       # channels of a PDN


class Stopped(Exception):
    pass


def quick_cpu():
    """Tiny numbers count as 0 - call first in every process, before the
    first calculation, so that all threads have it."""
    torch.set_flush_denormal(True)


def pick_device(pref="auto"):
    if pref == "cpu" or not torch.cuda.is_available():
        return "cpu"
    try:                              # a real test: old GPUs pass the check
        torch.zeros(8, device="cuda").add_(1).sum().item()
        return "cuda"
    except Exception:                                    # noqa: BLE001
        return "cpu"


def normalise(t):
    """0..255 RGB, N x 3 x H x W -> what the networks expect"""
    m = torch.tensor([0.485, 0.456, 0.406], device=t.device).view(1, 3, 1, 1)
    s = torch.tensor([0.229, 0.224, 0.225], device=t.device).view(1, 3, 1, 1)
    return (t / 255.0 - m) / s


def to_batch(images, size, device):
    t = torch.from_numpy(prepare(images, size)).to(device)
    return normalise(t.permute(0, 3, 1, 2).float())


def pdn(size="small", out=OUT):
    """Patch description network (EfficientAD paper), no padding:
    one output value per 4 network pixels."""
    R = nn.ReLU
    if size == "small":
        return nn.Sequential(
            nn.Conv2d(3, 128, 4), R(), nn.AvgPool2d(2, 2),
            nn.Conv2d(128, 256, 4), R(), nn.AvgPool2d(2, 2),
            nn.Conv2d(256, 256, 3), R(), nn.Conv2d(256, out, 4))
    return nn.Sequential(
        nn.Conv2d(3, 256, 4), R(), nn.AvgPool2d(2, 2),
        nn.Conv2d(256, 512, 4), R(), nn.AvgPool2d(2, 2),
        nn.Conv2d(512, 512, 1), R(), nn.Conv2d(512, 512, 3), R(),
        nn.Conv2d(512, out, 4), R(), nn.Conv2d(out, out, 1))


def teacher(size, log=print):
    net = pdn(size)
    net.load_state_dict(torch.load(weights.get("teacher_" + size, log),
                                   map_location="cpu", weights_only=True))
    return freeze(net)


def clean(net):
    """Weights of 1e-38 change no result but make a processor many times
    slower ("denormal numbers"): set them to 0."""
    with torch.no_grad():
        for p in net.parameters():
            p[p.abs() < 1e-12] = 0
    return net


def freeze(net):
    clean(net)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False
    return net


class Backbone(nn.Module):
    """Pretrained network -> feature map without the rim, one place per 8
    network pixels.  name: resnet18 / resnet50 / wide_resnet50_2 (layer 2 +
    3) or pdn (the small network that comes with the program)."""

    def __init__(self, name, log=print):
        super().__init__()
        self.name = name
        if name == "pdn":
            self.net = teacher("small", log)
            return
        import torchvision.models as tvm
        net = getattr(tvm, name)(weights=None)
        net.load_state_dict(torch.load(weights.get(name, log),
                                       map_location="cpu", weights_only=True))
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                                  net.layer1)
        self.layer2, self.layer3 = net.layer2, net.layer3
        freeze(self)

    def forward(self, x):
        if self.name == "pdn":
            return F.avg_pool2d(self.net(x), 2, 2)
        f2 = self.layer2(self.stem(x))
        f3 = self.layer3(f2)
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.interpolate(F.avg_pool2d(f3, 3, 1, 1),
                           size=[int(v) for v in f2.shape[-2:]],
                           mode="bilinear", align_corners=False)
        c, n = RIM // 8, int(f2.shape[-1])
        return torch.cat([f2, f3], 1)[:, :, c:n - c, c:n - c]


def make_backbone(name, device, log=print, allow_other=False):
    """allow_other (training only): when the ResNet cannot be downloaded, use
    the network that came with the program and say so."""
    try:
        return Backbone(name, log).to(device)
    except RuntimeError as e:
        if not allow_other or name == "pdn":
            raise
        log(f"NOTE: {e}\nUsing the small built-in network instead. The "
            "result may be less accurate than with the ResNet.")
        return Backbone("pdn", log).to(device)


@torch.no_grad()
def features(bb, images, size, device, batch=8, progress=None, stop=None):
    """-> tensor N x C x H x W on the CPU (half precision, saves memory)"""
    out = []
    for i in range(0, len(images), batch):
        if stop and stop():
            raise Stopped()
        out.append(bb(to_batch(images[i:i + batch], size, device))
                   .half().cpu())
        if progress:
            progress(min(len(images), i + batch), len(images))
    return torch.cat(out)
