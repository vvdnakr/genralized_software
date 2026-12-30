"""
patchcore.py  -  PatchCore: a memory of good places.

Every small place of the GOOD pictures is stored as a feature vector; a
greedy selection keeps the most different ones (the "core").  On a new part
each place is compared with its nearest stored place; far away = defect.
With params place=True (used when the part is aligned) the position on the
part belongs to the vector, so plain metal where a screw should be is far away
from everything stored there.
No training, only collecting - works well from few shots and on a CPU.

Levels: 1 ResNet-18 256 px, 2 ResNet-50 256, 3 Wide ResNet-50 320,
        4 Wide ResNet-50 384 - with a bigger memory each time.
"""
import os

import torch

from . import engine_base as eb
from . import nets

PLACE = 15.0                  # weight of the position (tested 5, 10, 20)


def greedy_core(x, m, stop=None, progress=None, watch=None):
    """Indices of m rows of x: each next one is the row farthest from all
    chosen ones (on a random projection, as in the paper)."""
    g = torch.Generator().manual_seed(0)
    if x.shape[1] > 128:
        r = torch.randn(x.shape[1], 128, generator=g) / 128 ** 0.5
        x = x @ r.to(x.device)
    sq = (x * x).sum(1)
    far = sq + sq.mean() - 2 * (x @ x.mean(0))
    pick, best = [], None
    i = int(far.argmax())
    for k in range(m):
        pick.append(i)
        d = sq + sq[i] - 2 * (x @ x[i])
        best = d if best is None else torch.minimum(best, d)
        i = int(best.argmax())
        if k % 100 == 0:
            if stop and stop():
                raise nets.Stopped()
            if progress:
                progress(k / m)
        if watch is not None and k and k % watch.every(m) == 0:
            watch.point(step=k, cover=float(best.max().clamp_min(0).sqrt()))
            if watch.enough():
                break
    return torch.tensor(pick)


class PatchCoreEngine(eb.Engine):
    kind = "patchcore"
    bb = bank = None

    def fit(self, ok_images, log=print, progress=None, stop=None):
        dev = self.device
        self.bb = nets.make_backbone(self.cfg["backbone"], dev, log, True)
        self.cfg["backbone"] = self.bb.name
        f = nets.features(self.bb, ok_images, self.cfg["img"], dev,
                          progress=progress and (
                              lambda a, b: progress(a / b * 0.4)), stop=stop)
        self.w = 0.0
        if self.p.get("place", True):
            some = f[:32].float()
            spread = (some - some.mean((0, 2, 3), keepdim=True)).pow(2) \
                .sum(1).mean().sqrt()
            self.w = PLACE * float(spread)
        f = self._rows(f)
        n = len(f)
        pool = int(self.cfg["pool"])
        if n > pool:
            f = f[torch.randperm(
                n, generator=torch.Generator().manual_seed(0))[:pool]]
        f = f.float()
        m = min(len(f), int(self.cfg["memory"]))
        log(f"{n} places seen, keeping the {m} most different ones")
        idx = greedy_core(f.to(dev), m, stop, progress and (
            lambda q: progress(0.4 + 0.6 * q)), self.watch)
        if self.watch is not None and self.watch.why:
            log(f"{self.watch.why} ({len(idx)} places kept)")
        self._set(f[idx])
        return self

    def _rows(self, f):
        """N x C x H x W -> one row per place, with its position."""
        n, c, h, w = [int(v) for v in f.shape]
        r = f.permute(0, 2, 3, 1).reshape(-1, c)
        if not self.w:
            return r
        y, x = torch.meshgrid(torch.arange(h) / h, torch.arange(w) / w,
                              indexing="ij")
        pos = (torch.stack([y, x], -1).view(1, h, w, 2) * self.w).expand(
            n, h, w, 2).reshape(-1, 2).to(r.device, r.dtype)
        return torch.cat([r, pos], 1)

    def _set(self, bank):
        self.bank = bank.float().to(self.device)
        self._sq = (self.bank ** 2).sum(1)

    def modules(self):
        return [self.bb]

    def graph(self, x):
        f = self.bb(x)
        n, _c, h, w = [int(v) for v in f.shape]
        q = self._rows(f)
        d = (q ** 2).sum(1, keepdim=True) + self._sq - 2 * q @ self.bank.T
        return d.amin(1).clamp_min(0).sqrt().view(n, h, w)

    def _save_state(self, folder):
        torch.save({"bank": self.bank.half().cpu(),
                    "w": torch.tensor(self.w)},
                   os.path.join(folder, "memory.pth"))

    def _load_state(self, folder):
        d = torch.load(os.path.join(folder, "memory.pth"),
                       map_location="cpu", weights_only=True)
        self.w = float(d["w"])
        self._set(d["bank"])
        self.bb = nets.make_backbone(self.cfg["backbone"], self.device)
