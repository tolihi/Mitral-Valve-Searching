"""Reject detections that cannot be anatomy.

Two cheap, independent tests, both computed from the frame itself:

1. **black test** - a mask sitting on (almost) black pixels is not tissue. The ultrasound fan does not
   extend there, and every real structure is echogenic or a blood pool inside the fan.
2. **fan test** - the fan is the convex hull of the bright region; a mask that lives mostly outside it
   is on the black border, ECG strip or a burned-in annotation.

Used by the prelabel exporters so obviously wrong polygons never reach review.
"""

from __future__ import annotations

import cv2
import numpy as np

CACHE: dict[str, np.ndarray] = {}


def fan_mask(gray: np.ndarray) -> np.ndarray:
    """Fan region from local speckle variance.

    Thresholding brightness does NOT work: the brightest connected component is usually a tissue mass
    inside the fan, not the fan itself (an earlier version of this function made exactly that mistake
    and deleted valid valve masks). Speckle, however, only exists inside the fan - outside is uniformly
    black - so local variance is the reliable signal.
    """
    g = gray.astype(np.float32)
    m1 = cv2.blur(g, (15, 15))
    m2 = cv2.blur(g * g, (15, 15))
    var = m2 - m1 * m1
    m = (var > 4).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.ones_like(gray, dtype=bool)
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = (lab == idx).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.ones_like(gray, dtype=bool)
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    out = np.zeros_like(comp)
    cv2.drawContours(out, [hull], -1, 1, -1)
    return out.astype(bool)


def keep_component(comp: np.ndarray, gray: np.ndarray, fan: np.ndarray,
                   min_mean: float = 10.0, min_inside: float = 0.55) -> bool:
    """True if this single connected component looks like it could be anatomy."""
    area = int(comp.sum())
    if area < 12:
        return False
    if float(gray[comp].mean()) < min_mean:
        return False
    if fan.any():
        inside = float((comp & fan).sum()) / area
        if inside < min_inside:
            return False
    return True
