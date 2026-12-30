"""
align.py  -  puts the part of a new picture exactly onto the reference
picture (small shift + small turn), so "almost fixed" becomes "fixed" before
the model looks at it.  No Qt, no PyTorch.

Not a search: only small movement is corrected (limits below).  When no
trustworthy fit is found the picture is used as it is - then the model sees
the part out of place and the score goes up (NG), never a silent OK.
"""
import cv2
import numpy as np

WORK = 320                     # longer side while looking for the shift


def _gray(img, s):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(g, (0, 0), 1.2).astype(np.float32)


class Aligner:
    def __init__(self, reference, max_shift=10.0, max_turn=6.0):
        """max_shift in % of the area size, max_turn in degrees"""
        self.shape = reference.shape[:2]
        self.s = min(1.0, WORK / max(self.shape))
        self.ref = _gray(reference, self.s)
        self.win = cv2.createHanningWindow(self.ref.shape[::-1], cv2.CV_32F)
        self.max_shift, self.max_turn = max_shift, max_turn

    @staticmethod
    def _cc(a, b, mask):
        a, b = a[mask], b[mask]
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum())
                                      + 1e-9))

    def find(self, img):
        """-> (2x3 matrix reference->picture, info)"""
        same = np.float32([[1, 0, 0], [0, 1, 0]])
        info = {"ok": False, "dx": 0.0, "dy": 0.0, "turn": 0.0}
        if img.shape[:2] != self.shape:
            return same, dict(info, why="other size")
        g = _gray(img, self.s)
        if g.std() < 1 or self.ref.std() < 1:
            return same, dict(info, why="no structure")
        h, w = self.ref.shape
        full = np.ones((h, w), bool)
        base = self._cc(self.ref, g, full)
        (px, py), _ = cv2.phaseCorrelate(self.ref, g, self.win)
        best = None
        starts = [(0.0, 0.0)]
        if abs(px) < w * self.max_shift / 100 and \
                abs(py) < h * self.max_shift / 100:
            starts.insert(0, (px, py))
        for sx, sy in starts:
            M = np.float32([[1, 0, sx], [0, 1, sy]])
            try:
                _, M = cv2.findTransformECC(
                    self.ref, g, M, cv2.MOTION_EUCLIDEAN,
                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60,
                     1e-5), None, 3)
            except cv2.error:
                continue
            wp = cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR
                                | cv2.WARP_INVERSE_MAP)
            mk = cv2.warpAffine(np.ones_like(g), M, (w, h),
                                flags=cv2.INTER_LINEAR
                                | cv2.WARP_INVERSE_MAP) > 0.99
            if mk.mean() < 0.6:
                continue
            cc = self._cc(self.ref, wp, mk)
            if best is None or cc > best[0]:
                best = (cc, M)
            if cc > 0.9:
                break
        if best is None:
            return same, dict(info, why="no fit")
        cc, M = best
        turn = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
        c = M @ np.float32([w / 2, h / 2, 1]) - np.float32([w / 2, h / 2])
        dx, dy = float(c[0] / self.s), float(c[1] / self.s)
        info.update(dx=round(dx, 1), dy=round(dy, 1), turn=round(turn, 2),
                    cc=round(cc, 3))
        H, W = self.shape
        if abs(dx) > W * self.max_shift / 100 or \
                abs(dy) > H * self.max_shift / 100 or \
                abs(turn) > self.max_turn:
            return same, dict(info, why="moved too far")
        if cc < 0.3 or cc < base - 0.01:
            return same, dict(info, why="no good fit")
        M = M.astype(np.float32).copy()
        M[:, 2] /= self.s
        return M, dict(info, ok=True)

    def __call__(self, img):
        """-> (aligned picture, valid mask, matrix, info)"""
        M, info = self.find(img)
        if not info["ok"]:
            return img, np.full(img.shape[:2], 255, np.uint8), M, info
        h, w = self.shape
        fl = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        out = cv2.warpAffine(img, M, (w, h), flags=fl,
                             borderMode=cv2.BORDER_REFLECT_101)
        valid = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (w, h),
                               flags=fl)
        return out, valid, M, info


def back(heat, M):
    """Heat map of the aligned picture -> onto the picture as taken."""
    h, w = heat.shape[:2]
    return cv2.warpAffine(heat, M, (w, h), flags=cv2.INTER_LINEAR)
