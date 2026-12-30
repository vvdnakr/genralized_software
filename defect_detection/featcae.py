"""
featcae.py  -  FeatCAE: the user's own method.

A pretrained ResNet turns the region into features (layer 2 + 3); a small
autoencoder learns to rebuild the features of GOOD parts.  Places it cannot
rebuild are the defect.

Place check (params place=True, used when the part is aligned): the
autoencoder judges every place by its look only - a missing screw shows plain
metal, which is "normal" elsewhere.  So the usual look AT EACH PLACE is kept
too (mean + spread of the features); the higher of the two maps counts.

Levels: 1 ResNet-18 256 px, 2 ResNet-50 256, 3 Wide ResNet-50 320,
        4 Wide ResNet-50 384 with a wider bottleneck.
params: img, latent, backbone, conv3 (3x3 instead of 1x1), steps, augment.

The autoencoder learns from random places of all pictures (small batches), so
the memory does not grow with the number of shots.
"""
import os

import numpy as np
import torch
import torch.nn as nn

from . import engine_base as eb
from . import nets


class FeatCAE(nn.Module):
    def __init__(self, ch, latent, conv3=False):
        super().__init__()
        mid = (ch + 2 * latent) // 2
        k, pad = (3, 1) if conv3 else (1, 0)

        def block(a, b):
            return [nn.Conv2d(a, b, k, 1, pad), nn.BatchNorm2d(b), nn.ReLU()]
        self.net = nn.Sequential(
            *block(ch, mid), *block(mid, 2 * latent),
            nn.Conv2d(2 * latent, latent, 1),
            *block(latent, 2 * latent), *block(2 * latent, mid),
            nn.Conv2d(mid, ch, 1))
        self.register_buffer("mean", torch.zeros(1, ch, 1, 1))
        self.register_buffer("std", torch.ones(1, ch, 1, 1))

    def norm(self, f):
        return (f - self.mean) / self.std

    def error(self, f):
        f = self.norm(f)
        return ((f - self.net(f)) ** 2).mean(1)


class FeatCAEEngine(eb.Engine):
    kind = "featcae"
    bb = ae = place = None

    def fit(self, ok_images, log=print, progress=None, stop=None):
        dev = self.device
        self.bb = nets.make_backbone(self.cfg["backbone"], dev, log, True)
        self.cfg["backbone"] = self.bb.name
        f = nets.features(self.bb, ok_images, self.cfg["img"], dev,
                          progress=progress and (
                              lambda a, b: progress(a / b * 0.3)), stop=stop)
        n, ch, h, w = f.shape
        conv3 = bool(self.p.get("conv3"))
        torch.manual_seed(0)
        self.ae = FeatCAE(ch, self.cfg["latent"], conv3).to(dev)
        self._learn_places(f)
        some = f[torch.randperm(n)[:64]].float()
        self.ae.mean.copy_(some.mean((0, 2, 3)).view(1, -1, 1, 1))
        self.ae.std.copy_(some.std((0, 2, 3)).clamp_min(1e-4)
                          .view(1, -1, 1, 1))
        f0 = f
        if not conv3:                  # every place of every picture by itself
            f = f.permute(0, 2, 3, 1).reshape(-1, ch)
        steps, lr = int(self.cfg["steps"]), float(self.cfg["lr"])
        bs = min(len(f), int(self.cfg["batch"]))
        if conv3:                            # whole pictures instead
            bs = min(len(f), 8)
        opt = torch.optim.Adam(self.ae.net.parameters(), lr=lr / 2)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
        w = self.watch
        if w is not None:            # their features once; only the AE changes
            fo, fn = [nets.features(self.bb, x, self.cfg["img"], dev).to(
                dev).float() if x else None for x in (w.ok, w.ng)]
            look = {id(w.ok): fo, id(w.ng): fn}

            def maps(x):
                """the real judgement: look AND place"""
                if x is w.ok:
                    self._scale(f0, 16)
                with torch.no_grad():
                    if self.place is None:
                        m = self.ae.error(look[id(x)])
                    else:
                        a, b = self._two(look[id(x)])
                        m = torch.maximum(a / self.q[0], b / self.q[1])
                    return list(m.cpu().numpy())

            def loss_of(x):
                with torch.no_grad():
                    return float(self.ae.error(look[id(x)]).mean())
        self.ae.train()
        mean = []
        for i in range(steps):
            if stop and stop():
                raise nets.Stopped()
            x = f[torch.randint(0, len(f), (bs,))].to(dev).float()
            loss = self.ae.error(x if conv3 else x[:, :, None, None]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
            mean.append(loss.detach())
            if progress and i % 10 == 0:
                progress(0.3 + 0.7 * i / steps)
            last = i == steps - 1
            if w is not None and ((i + 1) % w.every(steps) == 0 or last):
                self.ae.eval()
                w.look(i + 1, float(torch.stack(mean).mean()), maps, loss_of)
                self.ae.train()
                mean = []
            if i % 250 == 0 or last:
                log(f"step {i + 1}/{steps}   loss {loss.item():.4f}")
            if w is not None and w.enough():
                log(f"{w.why} (step {i + 1})")
                break
        nets.clean(self.ae.eval())
        self.meta.update(ch=ch, conv3=conv3)
        self._scale(f0)
        return self

    # -- place check
    def _learn_places(self, f):
        self.place = None
        if not self.p.get("place", True):
            return
        m, sq, n = 0, 0, len(f)
        for part in f.split(16):
            part = part.float()
            m, sq = m + part.sum(0), sq + (part ** 2).sum(0)
        m = m / n
        var = (sq / n - m ** 2).clamp_min(0)
        # a floor, so a place that never changed is not over-sensitive
        var = var + 0.1 * var.mean((1, 2), keepdim=True) + 1e-6
        self.place = (m.to(self.device), var.to(self.device))

    def _scale(self, f, n=64):
        """Both maps in the same unit: 1.0 = the highest usual OK value."""
        self.q = [1.0, 1.0]
        if self.place is None:
            return
        a, b = [], []
        with torch.no_grad():
            for part in f[::max(1, len(f) // n)][:n].split(8):
                x, y = self._two(part.to(self.device).float())
                a.append(x.flatten().cpu())
                b.append(y.flatten().cpu())
        self.q = [max(1e-6, float(np.quantile(torch.cat(v).numpy(), 0.999)))
                  for v in (a, b)]

    def _two(self, f):
        m, var = self.place
        return self.ae.error(f), ((f - m) ** 2 / var).mean(1)

    def modules(self):
        return [self.bb, self.ae]

    def graph(self, x):
        f = self.bb(x)
        if self.place is None:
            return self.ae.error(f)
        a, b = self._two(f)
        return torch.maximum(a / self.q[0], b / self.q[1])

    def _save_state(self, folder):
        torch.save(self.ae.state_dict(), os.path.join(folder, "ae.pth"))
        if self.place is not None:
            torch.save({"mean": self.place[0].cpu(),
                        "var": self.place[1].cpu(),
                        "q": torch.tensor(self.q)},
                       os.path.join(folder, "places.pth"))

    def _load_state(self, folder):
        self.ae = FeatCAE(self.meta["ch"], self.cfg["latent"],
                          self.meta["conv3"])
        self.ae.load_state_dict(torch.load(
            os.path.join(folder, "ae.pth"), map_location="cpu",
            weights_only=True))
        nets.clean(self.ae.to(self.device).eval())
        self.place, pl = None, os.path.join(folder, "places.pth")
        if os.path.isfile(pl):
            d = torch.load(pl, map_location="cpu", weights_only=True)
            self.place = (d["mean"].to(self.device),
                          d["var"].to(self.device))
            self.q = [float(v) for v in d["q"]]
        self.bb = nets.make_backbone(self.cfg["backbone"], self.device)
