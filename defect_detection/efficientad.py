"""
efficientad.py  -  EfficientAD (Batzner et al., WACV 2024): very fast at the
station, long training.

A small pretrained "teacher" describes every place.  A "student" learns to
copy it, and an autoencoder learns the whole arrangement - both on GOOD parts
only.  Where they disagree with the teacher there is a defect (small damage:
student; wrong / missing / moved things: autoencoder).

Teacher weights and reference code: github.com/nelson1425/EfficientAD
(Apache 2.0).  The paper also shows the student everyday pictures (ImageNet)
so that it does not learn to copy the teacher everywhere; here that is optional
(params extra_dir = a folder with such pictures, or DEFECT_EXTRA).

Levels: 1 small network 256 px, short training; 2 small, 256;
        3 medium, 256; 4 medium, 384, long training.
"""
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import engine_base as eb
from . import nets

OUT = nets.OUT


def autoencoder():
    enc = []
    for a, b in ((3, 32), (32, 32), (32, 64), (64, 64), (64, 64)):
        enc += [nn.Conv2d(a, b, 4, 2, 1), nn.ReLU()]
    dec = []
    for s in (3, 8, 15, 32, 63, 127):
        dec += [nn.Upsample(size=s, mode="bilinear"),
                nn.Conv2d(64, 64, 4, 1, 2), nn.ReLU(), nn.Dropout(0.2)]
    return nn.Sequential(*enc, nn.Conv2d(64, 64, 8), *dec)


class AE(nn.Module):
    """Always looks at the whole picture in 256 px; output in map size."""

    smooth = False        # True only for models of the first version

    def __init__(self):
        super().__init__()
        self.body = autoencoder()
        self.head = nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU(),
                                  nn.Conv2d(64, OUT, 3, 1, 1))

    def forward(self, x, size):
        x = F.interpolate(x, size=(256, 256), mode="bilinear",
                          align_corners=False, antialias=self.smooth)
        return self.head(F.interpolate(self.body(x), size=size,
                                       mode="bilinear"))


class EfficientADEngine(eb.Engine):
    kind = "efficientad"
    def _nets(self, log=print):
        self.teacher = nets.teacher(self.cfg["size"], log).to(self.device)
        self.student = nets.pdn(self.cfg["size"], 2 * OUT).to(self.device)
        self.ae = AE().to(self.device)
        self.tm = torch.zeros(1, OUT, 1, 1, device=self.device)
        self.ts = torch.ones(1, OUT, 1, 1, device=self.device)
        self.q = [0.0, 1.0, 0.0, 1.0]

    def _t(self, x):
        with torch.no_grad():
            return (self.teacher(x) - self.tm) / self.ts

    def fit(self, ok_images, log=print, progress=None, stop=None):
        dev, img = self.device, self.cfg["img"]
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        self._nets(log)
        # keep some pictures back for scaling the two maps
        n_cal = max(1, len(ok_images) // 10)
        cal, train = ok_images[:n_cal], ok_images[n_cal:] or ok_images
        with torch.no_grad():
            outs = [self.teacher(nets.to_batch([train[int(i)]], img, dev))
                    for i in rng.permutation(len(train))[:64]]
            self.tm = torch.stack([o.mean((0, 2, 3)) for o in outs]) \
                .mean(0).view(1, -1, 1, 1)
            self.ts = torch.stack([((o - self.tm) ** 2).mean((0, 2, 3))
                                   for o in outs]).mean(0).sqrt() \
                .clamp_min(1e-4).view(1, -1, 1, 1)
        params = list(self.student.parameters()) + list(self.ae.parameters())
        steps = int(self.cfg["steps"])
        opt = torch.optim.Adam(params, lr=float(self.cfg["lr"]),
                               weight_decay=1e-5)
        sch = torch.optim.lr_scheduler.StepLR(opt, max(1, int(0.95 * steps)),
                                              0.1)
        extra = self._extra_files(log)
        t_end = time.time() + 3600 * float(self.p.get("max_hours") or 1e6)
        self.student.train()
        self.ae.train()
        amp = dev == "cuda" and bool(self.cfg["amp"])
        bs, w, mean = max(1, int(self.cfg["batch"])), self.watch, []
        scaler = torch.amp.GradScaler(dev, enabled=amp)
        for i in range(steps):
            if stop and stop():
                raise nets.Stopped()
            if time.time() > t_end:
                log(f"Time limit reached after {i} of {steps} steps; the "
                    "model is finished with these")
                break
            x = nets.to_batch([train[int(j)] for j in rng.integers(
                len(train), size=bs)], img, dev)
            xa = x * float(rng.uniform(0.85, 1.15))   # light change for AE
            with torch.autocast(dev, enabled=amp):
                t = self._t(x)
                d = ((t - self.student(x)[:, :OUT]) ** 2).float()
                flat = d.reshape(-1)
                k = max(1, flat.numel() // 1000)      # hardest 0.1 %
                loss_st = flat.topk(k).values.mean()
                ta = self._t(xa)
                a = self.ae(xa, ta.shape[-2:])
                sa = self.student(xa)[:, OUT:]
                loss = loss_st + ((ta - a) ** 2).float().mean() + \
                    ((a - sa) ** 2).float().mean()
                if extra:
                    pic = self._extra_picture(extra, rng)
                    if pic is not None:
                        e = nets.to_batch([pic], img, dev)
                        loss = loss + (self.student(e)[:, :OUT] ** 2) \
                            .float().mean()
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()
            if progress and i % 5 == 0:
                progress(i / steps)
            mean.append(loss.detach())
            last = i == steps - 1
            if w is not None and ((i + 1) % w.every(steps) == 0 or last):
                self.student.eval()
                self.ae.eval()
                w.look(i + 1, float(torch.stack(mean).mean()), self._sum_maps,
                       self._loss_of)
                self.student.train()
                self.ae.train()
                mean = []
            if i % max(1, steps // 20) == 0 or last:
                log(f"step {i + 1}/{steps}   loss {loss.item():.3f}")
            if w is not None and w.enough():
                log(f"{w.why} (step {i + 1})")
                break
        nets.clean(self.student.eval())
        nets.clean(self.ae.eval())
        st, ae = zip(*[self._raw([c]) for c in cal])
        st, ae = torch.cat(st).cpu().numpy(), torch.cat(ae).cpu().numpy()
        self.q = [float(np.quantile(m, q)) for m in (st, ae)
                  for q in (0.9, 0.995)]
        return self

    # -- for the graphs
    def _sum_maps(self, images):
        out = []
        for im in images:
            st, ae = self._raw([im])
            out.append(((st + ae) / 2)[0].float().cpu().numpy())
        return out

    @torch.no_grad()
    def _loss_of(self, images):
        """the training loss (without the light change)"""
        out = []
        for im in images:
            x = nets.to_batch([im], self.cfg["img"], self.device)
            t, s = self._t(x), self.student(x)
            a = self.ae(x, t.shape[-2:])
            d = ((t - s[:, :OUT]) ** 2).reshape(-1)
            out.append(float(d.topk(max(1, d.numel() // 1000)).values.mean()
                             + ((t - a) ** 2).mean()
                             + ((a - s[:, OUT:]) ** 2).mean()))
        return sum(out) / len(out)

    # -- everyday pictures (optional)
    def _extra_files(self, log):
        d = self.p.get("extra_dir") or os.environ.get("DEFECT_EXTRA")
        out = []
        for r, _d, fs in os.walk(d) if d else ():
            out += [os.path.join(r, f) for f in fs
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            if len(out) >= 40000:
                break
        if d:
            log(f"{len(out)} everyday pictures are used as well" if out else
                "No everyday pictures found - training without them")
        return out

    @staticmethod
    def _extra_picture(files, rng):
        """middle of a picture, sometimes grey (as in the paper)"""
        im = cv2.imread(files[int(rng.integers(len(files)))])
        if im is None:
            return None
        h, w = im.shape[:2]
        im = im[h // 4:h // 4 + max(8, h // 2), w // 4:w // 4
                + max(8, w // 2)]
        if rng.random() < 0.3:
            im = cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
                              cv2.COLOR_GRAY2BGR)
        return im

    def modules(self):
        return [self.teacher, self.student, self.ae]

    def _two(self, x):
        t = (self.teacher(x) - self.tm) / self.ts
        s = self.student(x)
        a = self.ae(x, [int(v) for v in t.shape[-2:]])
        return ((t - s[:, :OUT]) ** 2).mean(1), ((a - s[:, OUT:]) ** 2).mean(1)

    @torch.no_grad()
    def _raw(self, images):
        return self._two(nets.to_batch(images, self.cfg["img"], self.device))

    def graph(self, x):
        st, ae = self._two(x)
        q = self.q
        st = (st - q[0]) / max(1e-9, q[1] - q[0])
        ae = (ae - q[2]) / max(1e-9, q[3] - q[2])
        return (0.5 * st + 0.5 * ae).clamp_min(0)

    def _save_state(self, folder):
        torch.save({"student": self.student.state_dict(),
                    "ae": self.ae.state_dict(), "mean": self.tm.cpu(),
                    "std": self.ts.cpu(), "q": torch.tensor(self.q),
                    "smooth": torch.tensor(self.ae.smooth)},
                   os.path.join(folder, "student.pth"))

    def _load_state(self, folder):
        self._nets()
        d = torch.load(os.path.join(folder, "student.pth"),
                       map_location="cpu", weights_only=True)
        self.student.load_state_dict(d["student"])
        self.ae.load_state_dict(d["ae"])
        self.ae.smooth = bool(d.get("smooth", True))
        self.tm, self.ts = d["mean"].to(self.device), d["std"].to(self.device)
        self.q = [float(v) for v in d["q"]]
        nets.clean(self.student.eval())
        nets.clean(self.ae.eval())
