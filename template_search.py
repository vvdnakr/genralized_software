"""
template_search.py  -  the search of the "Normal" (template) method.
Used by two_point.py, inside the program or in vision_worker.py.
"""
import os

import cv2
import numpy as np


# ---------------------------------------------------------------- fast search
# Looking for the template in all sizes at full resolution is slow.  First all
# sizes are tried on a small copy of the picture; the exact search then runs
# only for the sizes, and only around the places, that could reach the
# threshold.  VISION_FAST_TEMPLATE=0 = the old full search.
FAST_TEMPLATE = os.environ.get("VISION_FAST_TEMPLATE", "1") != "0"
FAST_SIDE = 16            # shortest side of the template on the small copy
FAST_MARGIN = 0.25        # the small copy may score this much lower


class _Rough:
    """The small copies of one picture."""

    def __init__(self, img):
        self.img, self.small = img, {}

    def factor(self, side):
        """How many times smaller (1 = no small copy) for a template whose
        shortest side is `side`."""
        return max(1, min(8, int(side // FAST_SIDE))) if FAST_TEMPLATE else 1

    def window(self, tmpl, new_w, new_h, f, threshold):
        """(x0, y0, x1, y1) of the picture that must be searched exactly,
        None = this size cannot match, False = search everything."""
        if f < 2:
            return False
        if f not in self.small:
            h, w = self.img.shape[:2]
            self.small[f] = cv2.resize(
                self.img, (max(1, int(round(w / f))), max(1, int(round(h / f)))),
                interpolation=cv2.INTER_AREA)
        img = self.small[f]
        t = cv2.resize(tmpl, (max(1, int(round(new_w / f))),
                              max(1, int(round(new_h / f)))),
                       interpolation=cv2.INTER_AREA)
        if t.shape[0] > img.shape[0] or t.shape[1] > img.shape[1]:
            return False
        # only fine texture: it is gone on the small copy - do not trust it
        dev = float(cv2.meanStdDev(t)[1][0, 0])
        if dev < 0.5 * float(cv2.meanStdDev(tmpl)[1][0, 0]) or dev < 4:
            return False
        r = cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED)
        x, y, w, h = cv2.boundingRect(
            (r >= threshold - FAST_MARGIN).astype(np.uint8))
        if w == 0:
            return None
        pad = 2 * f + 2
        H, W = self.img.shape[:2]
        return (max(0, x * f - pad), max(0, y * f - pad),
                min(W, (x + w) * f + pad + new_w),
                min(H, (y + h) * f + pad + new_h))


def search(img_gray, templates_gray, scales, threshold):
    """-> [{score, scale, top_left, bottom_right}], before the overlap
    filter."""
    candidates = []
    rough = _Rough(img_gray)

    for tmpl_gray in templates_gray:

        t_h, t_w = tmpl_gray.shape

        for scale in scales:

            new_w = int(t_w * scale)
            new_h = int(t_h * scale)

            if new_w < 5 or new_h < 5:
                continue

            if new_w > img_gray.shape[1] or new_h > img_gray.shape[0]:
                continue

            win = rough.window(tmpl_gray, new_w, new_h,
                               rough.factor(min(new_w, new_h)),
                               threshold)
            if win is None:
                continue
            ox, oy, ex, ey = win or (0, 0, img_gray.shape[1],
                                     img_gray.shape[0])

            resized_template = cv2.resize(
                tmpl_gray,
                (new_w, new_h),
                interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
            )

            result = cv2.matchTemplate(
                img_gray[oy:ey, ox:ex],
                resized_template,
                cv2.TM_CCOEFF_NORMED
            )

            result_copy = result.copy()

            while True:

                _, max_val, _, max_loc = cv2.minMaxLoc(result_copy)

                if max_val < threshold:
                    break

                x, y = max_loc

                candidates.append({
                    "score": float(max_val),
                    "scale": float(scale),
                    "top_left": (x + ox, y + oy),
                    "bottom_right": (x + ox + new_w, y + oy + new_h)
                })

                # Suppress neighborhood (same scale)
                x1 = max(0, x - new_w // 2)
                y1 = max(0, y - new_h // 2)
                x2 = min(result.shape[1], x + new_w // 2)
                y2 = min(result.shape[0], y + new_h // 2)

                result_copy[y1:y2, x1:x2] = -1

    return candidates
