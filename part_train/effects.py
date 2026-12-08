"""
effects.py  -  the tunable changes of the Part Train picture generator.

Each effect takes a numpy random generator `rng` and a strength / chance from
the generation settings, so every picture gets its own draw.

  view_homography   the part seen from another angle (tilted plane, real
                    perspective: the far side gets smaller)
  vary_part         one part looks a bit different from the next: brightness,
                    contrast, gamma, saturation, colour (hue), sharpness
  vary_background   the station looks a bit different: light level, contrast,
                    white balance, small move / scale, mirror, softness
  lighting          light that differs over the picture: light spot (shine),
                    glare streak, light coming from one side, shadow band
  clutter_debris    small real-looking loose bits (chips, crumbs) cut from the
                    station's own texture, with a shading and a contact shadow
  dust / fibers     tiny specks and hairs on top of everything
  scratches/smudges marks on the station surface (under the parts)

Only the part variation touches a single part; everything that is light is
applied to the WHOLE picture, so it never marks a pasted part.
"""
import math

import cv2
import numpy as np


# ------------------------------------------------------------- geometry
def view_homography(w, h, max_deg, rng):
    """3x3 homography of a w x h picture plane turned by up to max_deg
    around its x and y axes (seen by a camera at about 2.5 picture sizes)."""
    if max_deg <= 0:
        return np.eye(3)
    ax = math.radians(float(rng.uniform(-max_deg, max_deg)))
    ay = math.radians(float(rng.uniform(-max_deg, max_deg)))
    f = 2.5 * max(w, h)
    cx, cy = w / 2.0, h / 2.0
    Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)],
                   [0, math.sin(ax), math.cos(ax)]])
    Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0],
                   [-math.sin(ay), 0, math.cos(ay)]])
    R = Ry @ Rx
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = []
    for x, y in src:
        X, Y, Z = R @ np.array([x - cx, y - cy, 0.0])
        k = f / (f + Z)
        dst.append([cx + X * k, cy + Y * k])
    return cv2.getPerspectiveTransform(src, np.float32(dst)).astype(np.float64)


# ------------------------------------------------------------- one part
def vary_part(part, alpha, rng, strength, hue_deg=0.0, mono=False):
    """Small look changes of ONE part (another copy from the same batch)."""
    s = float(strength)
    if s <= 0 and hue_deg <= 0:
        return part
    f = part.astype(np.float32) / 255.0
    gain = math.exp(rng.normal(0, 0.10 * s))
    gamma = math.exp(rng.normal(0, 0.10 * s))
    contrast = 1 + rng.normal(0, 0.12 * s)
    m = float(f[alpha > 0.5].mean()) if (alpha > 0.5).any() else 0.5
    f = np.clip((f - m) * contrast + m, 0, 1)
    f = np.power(np.clip(f * gain, 0, 1), gamma)
    out = (f * 255).astype(np.uint8)
    if not mono:
        sat = 1 + rng.normal(0, 0.20 * s)
        hue = float(rng.uniform(-hue_deg, hue_deg)) if hue_deg > 0 else 0.0
        if abs(sat - 1) > 0.01 or abs(hue) > 0.2:
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 0] = (hsv[..., 0] + hue / 2.0) % 180
            hsv[..., 1] = np.clip(hsv[..., 1] * sat, 0, 255)
            out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.35 * s:                    # sharper or softer copy
        if rng.random() < 0.5:
            out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(0.3, 0.7)))
        else:
            bl = cv2.GaussianBlur(out, (0, 0), 1.0)
            out = cv2.addWeighted(out, 1.4, bl, -0.4, 0)
    return out


# ------------------------------------------------------------- background
def vary_background(img, rng, strength, mono=False):
    """Light level / contrast / white balance of the station itself."""
    s = float(strength)
    if s <= 0:
        return img
    f = img.astype(np.float32) / 255.0
    gain = math.exp(rng.normal(0, 0.12 * s))
    contrast = 1 + rng.normal(0, 0.12 * s)
    gamma = math.exp(rng.normal(0, 0.10 * s))
    m = float(f.mean())
    f = np.clip((f - m) * contrast + m, 0, 1)
    f = np.power(np.clip(f * gain, 0, 1), gamma)
    if not mono:
        f *= (1 + rng.normal(0, 0.04 * s, 3)).astype(np.float32)[None, None]
    return np.clip(f * 255, 0, 255).astype(np.uint8)


def move_background(img, rng, amount, flip_h=False, flip_v=False):
    """Small move / scale / turn of an EMPTY station picture (+ mirror)."""
    h, w = img.shape[:2]
    out = img
    if flip_h and rng.random() < 0.5:
        out = out[:, ::-1]
    if flip_v and rng.random() < 0.5:
        out = out[::-1]
    a = float(amount)
    if a > 0:
        ang = rng.uniform(-8, 8) * a
        sc = 1 + abs(rng.normal(0, 0.08 * a)) + 0.02 * a   # >= 1: no border
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
        M[:, 2] += rng.uniform(-0.05, 0.05, 2) * a * np.array([w, h])
        out = cv2.warpAffine(np.ascontiguousarray(out), M, (w, h),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT)
    return np.ascontiguousarray(out)


# ------------------------------------------------------------- lighting
def _smooth_noise(h, w, rng, scale):
    """Low-frequency random field 0..1 (for uneven light)."""
    sh, sw = max(2, int(h / scale)), max(2, int(w / scale))
    n = rng.random((sh, sw)).astype(np.float32)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    n = cv2.GaussianBlur(n, (0, 0), max(1.0, scale / 3))
    n -= n.min()
    return n / max(1e-6, n.max())


def lighting(img, rng, g, mono=False):
    """Light that differs over the picture (whole picture, before camera
    gain and noise).  g = generation settings."""
    H, W = img.shape[:2]
    diag = math.hypot(W, H)
    f = img.astype(np.float32)
    mul = np.ones((H, W), np.float32)
    add = np.zeros((H, W), np.float32)
    tint = np.ones(3, np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # 1. light from one side (gradient)
    gs = float(g.get("light_grad", 0.0))
    if gs > 0 and rng.random() < 0.7:
        a = rng.uniform(0, 2 * math.pi)
        d = ((xx - W / 2) * math.cos(a) + (yy - H / 2) * math.sin(a)) / diag
        mul *= 1 + 0.6 * gs * rng.uniform(0.3, 1.0) * d
    # 2. uneven light (soft patches)
    if gs > 0 and rng.random() < 0.4:
        mul *= 1 + 0.25 * gs * (_smooth_noise(H, W, rng, diag / 4) - 0.5)
    # 3. light spot / shine (hot spot, may saturate like a real reflection)
    if rng.random() < float(g.get("spot", 0.0)):
        st = float(g.get("spot_strength", 0.35))
        r = max(4.0, float(g.get("spot_size", 0.15)) * diag
                * rng.uniform(0.5, 1.5))
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        sx = r * rng.uniform(0.7, 1.4)
        sy = r * rng.uniform(0.7, 1.4)
        th = rng.uniform(0, math.pi)
        dx, dy = xx - cx, yy - cy
        u = (dx * math.cos(th) + dy * math.sin(th)) / sx
        v = (-dx * math.sin(th) + dy * math.cos(th)) / sy
        gsp = np.exp(-0.5 * (u * u + v * v)).astype(np.float32)
        mul *= 1 + st * gsp
        add += 255 * st * 0.6 * gsp ** 3            # bright core
        if not mono:
            tint = (1 + rng.normal(0, 0.03, 3)).astype(np.float32)
    # 4. glare streak (long thin shine, e.g. from a lamp tube)
    if rng.random() < float(g.get("glare", 0.0)):
        st = float(g.get("spot_strength", 0.35)) * rng.uniform(0.5, 1.0)
        a = rng.uniform(0, math.pi)
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        d = ((xx - cx) * -math.sin(a) + (yy - cy) * math.cos(a))
        along = ((xx - cx) * math.cos(a) + (yy - cy) * math.sin(a))
        wid = max(2.0, diag * rng.uniform(0.01, 0.04))
        length = diag * rng.uniform(0.2, 0.6)
        gl = (np.exp(-0.5 * (d / wid) ** 2)
              * np.exp(-0.5 * (along / length) ** 2)).astype(np.float32)
        add += 255 * st * gl
    # 5. shadow band (something between lamp and station)
    if rng.random() < float(g.get("shade_band", 0.0)):
        a = rng.uniform(0, math.pi)
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        d = ((xx - cx) * -math.sin(a) + (yy - cy) * math.cos(a))
        half = diag * rng.uniform(0.04, 0.15)
        soft = max(2.0, half * rng.uniform(0.3, 1.0))
        band = 1 / (1 + np.exp((np.abs(d) - half) / soft))
        mul *= 1 - rng.uniform(0.15, 0.4) * band.astype(np.float32)
    if np.all(mul == 1) and not add.any():
        return img
    out = f * mul[..., None] * tint[None, None] + add[..., None]
    out = np.clip(out, 0, 255).astype(np.uint8)
    if mono:
        out = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY),
                           cv2.COLOR_GRAY2BGR)
    return out


# ------------------------------------------------------------- clutter
def debris_cutout(bg, size, rng):
    """A small loose bit (chip, crumb, flake): an irregular shape whose
    surface is a piece of the station's own texture, darker or lighter,
    with a soft 3-D shading.  Returns (img, alpha) or None."""
    s = int(max(6, size))
    n = int(rng.integers(5, 11))
    ang = np.sort(rng.uniform(0, 2 * math.pi, n))
    rad = rng.uniform(0.45, 1.0, n) * s / 2
    stretch = rng.uniform(0.4, 1.0)
    pts = np.stack([s / 2 + rad * np.cos(ang),
                    s / 2 + rad * np.sin(ang) * stretch], 1)
    pad = int(0.3 * s) + 2
    m = np.zeros((s + 2 * pad, s + 2 * pad), np.uint8)
    cv2.fillPoly(m, [np.int32(pts + pad)], 255)
    m = cv2.GaussianBlur(m, (0, 0), max(0.8, s / 18))
    m = (m > 110).astype(np.uint8) * 255
    if cv2.countNonZero(m) < 12:
        return None
    H, W = bg.shape[:2]
    hh, ww = m.shape
    if H <= hh or W <= ww:
        return None
    y = int(rng.integers(0, H - hh))
    x = int(rng.integers(0, W - ww))
    tex = bg[y:y + hh, x:x + ww].astype(np.float32)
    tone = rng.choice([0.45, 0.6, 1.35, 1.6]) * rng.uniform(0.9, 1.1)
    tex = tex * tone
    # shading: light from top-left, darker to bottom-right (gives volume)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    dist /= max(1e-6, dist.max())
    gy, gx = np.gradient(cv2.GaussianBlur(dist, (0, 0), 1.5))
    shade = 1 + 2.5 * (-gx - gy)
    tex *= np.clip(shade, 0.6, 1.5)[..., None]
    img = np.clip(tex, 0, 255).astype(np.uint8)
    alpha = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 0.7)
    return img, alpha


def dust(img, rng, strength, mono=False):
    """Tiny specks on top of everything (count and look by strength)."""
    s = float(strength)
    if s <= 0:
        return img
    H, W = img.shape[:2]
    n = int(rng.poisson(s * 60 * (H * W) / 1e6 + s * 8))
    if n <= 0:
        return img
    layer = np.zeros((H, W), np.float32)
    sign = np.zeros((H, W), np.float32)
    for _ in range(n):
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        r = max(1, int(abs(rng.normal(0, 1.2)) + 0.5))
        v = rng.uniform(0.25, 0.8)
        cv2.circle(layer, (x, y), r, v, -1)
        cv2.circle(sign, (x, y), r, 1.0 if rng.random() < 0.6 else -1.0, -1)
    layer = cv2.GaussianBlur(layer, (0, 0), 0.6)
    f = img.astype(np.float32)
    dark = f * (1 - 0.6 * layer[..., None])
    light = f + (255 - f) * 0.6 * layer[..., None]
    out = np.where((sign < 0)[..., None], light, dark)
    return np.clip(out, 0, 255).astype(np.uint8)


def fibers(img, rng, strength):
    """Thin hairs / threads lying on the station (and on parts)."""
    s = float(strength)
    if s <= 0:
        return img
    H, W = img.shape[:2]
    diag = math.hypot(W, H)
    n = int(rng.poisson(s * 3))
    if n <= 0:
        return img
    layer = np.zeros((H, W), np.float32)
    for _ in range(n):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        a = rng.uniform(0, 2 * math.pi)
        length = diag * rng.uniform(0.03, 0.15)
        steps = 24
        pts = []
        for _k in range(steps):
            pts.append((x, y))
            a += rng.normal(0, 0.15)
            x += math.cos(a) * length / steps
            y += math.sin(a) * length / steps
        cv2.polylines(layer, [np.int32(pts)], False,
                      float(rng.uniform(0.35, 0.8)), 1, cv2.LINE_AA)
    layer = cv2.GaussianBlur(layer, (0, 0), 0.5)
    f = img.astype(np.float32)
    dark = rng.random() < 0.6
    out = f * (1 - 0.7 * layer[..., None]) if dark else \
        f + (255 - f) * 0.6 * layer[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def scratches(img, rng, strength):
    """Fine marks on the station surface (drawn BEFORE the parts)."""
    s = float(strength)
    if s <= 0:
        return img
    H, W = img.shape[:2]
    diag = math.hypot(W, H)
    n = int(rng.poisson(s * 4))
    if n <= 0:
        return img
    layer = np.zeros((H, W), np.float32)
    for _ in range(n):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        a = rng.uniform(0, math.pi)
        length = diag * rng.uniform(0.03, 0.2)
        x2, y2 = x + math.cos(a) * length, y + math.sin(a) * length
        cv2.line(layer, (int(x), int(y)), (int(x2), int(y2)),
                 float(rng.uniform(0.15, 0.45)), 1, cv2.LINE_AA)
    layer = cv2.GaussianBlur(layer, (0, 0), 0.4)
    f = img.astype(np.float32)
    out = f + (255 - f) * layer[..., None]          # scratches catch light
    return np.clip(out, 0, 255).astype(np.uint8)


def smudges(img, rng, strength):
    """Soft blotches (fingerprints, oil, wear) on the station surface."""
    s = float(strength)
    if s <= 0 or rng.random() > min(1.0, s * 1.5):
        return img
    H, W = img.shape[:2]
    diag = math.hypot(W, H)
    field = _smooth_noise(H, W, rng, diag / rng.uniform(6, 14))
    blob = np.clip((field - 0.6) / 0.4, 0, 1)
    blob = cv2.GaussianBlur(blob, (0, 0), diag * 0.01)
    k = rng.uniform(-0.25, 0.2) * s
    f = img.astype(np.float32)
    mean = cv2.GaussianBlur(f, (0, 0), diag * 0.01)
    out = f + (mean - f) * (0.5 * s * blob[..., None]) + 255 * k * \
        blob[..., None] * 0.2
    return np.clip(out, 0, 255).astype(np.uint8)
