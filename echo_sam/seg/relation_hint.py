"""When one structure is found and the other is not, point at where the missing one should be.

This is the "one structure predicts the other" feature, kept from the earlier project but now driven
by the relative geometry measured on this dataset (tools/relation_geometry.py):

    fossa ovalis - mitral valve = (-0.170, -0.029) +- (0.071, 0.053)   (normalised coordinates)
    mitral valve - fossa ovalis = (+0.170, +0.029)

Conventions written down explicitly, because silently mixing them is how such features break:
* image coordinates: x to the right, y downwards;
* angle_deg = atan2(dy, dx), so 0 = right, 90 = down, 180 = left, -90 = up;
* compass labels use the image frame (not the anatomical frame), and say so in the output.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ID_MV, ID_FO, ID_REFL, ID_TV = 1, 2, 3, 4
NAMES = {ID_MV: "mitral_valve", ID_FO: "fossa_ovalis", ID_REFL: "mitral_reflection", ID_TV: "tricuspid_valve"}

DEFAULT_OFFSETS = {
    "mv_to_fo": (-0.170, -0.029),
    "fo_to_mv": (0.170, 0.029),
}


def load_offsets(path: str | Path | None) -> dict:
    """Read runs/v2_relgeom.json written by tools/relation_geometry.py, if present."""
    out = dict(DEFAULT_OFFSETS)
    if not path:
        return out
    p = Path(path)
    if not p.exists():
        return out
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        block = data.get("train", data)
        fo = block.get("mitral valve->fossa ovalis")
        if fo:
            out["mv_to_fo"] = (float(fo["dx_mean"]), float(fo["dy_mean"]))
            out["fo_to_mv"] = (-float(fo["dx_mean"]), -float(fo["dy_mean"]))
            out["mv_to_fo_sd"] = (float(fo["dx_std"]), float(fo["dy_std"]))
    except Exception:
        pass
    return out


DIR_EN = {"右": "right", "右下": "down-right", "下": "down", "左下": "down-left",
          "左": "left", "左上": "up-left", "上": "up", "右上": "up-right"}


def compass(dx: float, dy: float) -> str:
    """8-way label in the image frame (y grows downwards)."""
    ang = math.degrees(math.atan2(dy, dx))
    sectors = [(-22.5, 22.5, "右"), (22.5, 67.5, "右下"), (67.5, 112.5, "下"), (112.5, 157.5, "左下"),
               (157.5, 180.0, "左"), (-180.0, -157.5, "左"), (-157.5, -112.5, "左上"),
               (-112.5, -67.5, "上"), (-67.5, -22.5, "右上")]
    for lo, hi, label in sectors:
        if lo <= ang < hi:
            return label
    return "右"


def hint(dets: list[dict], w: int, h: int, offsets: dict) -> dict | None:
    """Return a hint when exactly one of MV / FO is present.

    dets: [{"cls":1..4, "cx":px, "cy":px, "conf":..}]
    Returns {"from","to","dx_px","dy_px","angle_deg","direction","expected_center","distance_px"} or None.
    """
    has = {d["cls"]: d for d in dets}
    mv, fo = has.get(ID_MV), has.get(ID_FO)
    if mv and fo:
        return None                      # both found: nothing to predict
    if mv and not fo:
        src, dst, key = mv, ID_FO, "mv_to_fo"
    elif fo and not mv:
        src, dst, key = fo, ID_MV, "fo_to_mv"
    else:
        return None                      # neither: no anchor
    nx, ny = offsets[key]
    dx, dy = nx * w, ny * h
    conf = float(src.get("conf", 0.5))
    sd = offsets.get("mv_to_fo_sd") or (0.07, 0.05)
    d = compass(dx, dy)
    return {
        "from": NAMES[src["cls"]],
        "to": NAMES[dst],
        "anchor_center": [round(float(src["cx"]), 1), round(float(src["cy"]), 1)],
        "dx_px": round(dx, 1),
        "dy_px": round(dy, 1),
        "angle_deg": round(math.degrees(math.atan2(dy, dx)), 1),
        "direction": d,
        "direction_en": DIR_EN.get(d, d),
        "distance_range_px": [round(math.hypot(dx - sd[0] * w, dy - sd[1] * h), 1),
                              round(math.hypot(dx + sd[0] * w, dy + sd[1] * h), 1)],
        "distance_px": round(math.hypot(dx, dy), 1),
        "expected_center": [round(float(src["cx"]) + dx, 1), round(float(src["cy"]) + dy, 1)],
        "confidence": round(conf, 3),
        "convention": "image frame: x right, y down, 0deg = right",
    }


def draw_hint(img, h: dict) -> None:
    """Arrow from the anchor to the expected location, plus a dashed circle."""
    import cv2
    import numpy as np

    ax, ay = (int(v) for v in h["anchor_center"])
    ex, ey = (int(v) for v in h["expected_center"])
    col = (0, 215, 255)
    cv2.arrowedLine(img, (ax, ay), (ex, ey), col, 2, cv2.LINE_AA, tipLength=0.18)
    r = max(10, int(0.035 * max(img.shape[:2])))
    for a in range(0, 360, 30):          # dashed circle
        cv2.ellipse(img, (ex, ey), (r, r), 0, a, a + 18, col, 2, cv2.LINE_AA)
    txt = f"{h['to']}? {h.get('direction_en', '')} {h['distance_px']:.0f}px"
    cv2.putText(img, txt, (ex - 40, ey - r - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, txt, (ex - 40, ey - r - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)


def suppress_duplicates(dets: list[dict], iou_thr: float = 0.55, contain_thr: float = 0.80) -> list[dict]:
    """Keep the best box of each structure; drop near-identical repeats and nested duplicates.

    A detector on thin structures often fires twice on the same leaflet (one tight, one loose).
    They are indistinguishable by class, so the duplicate has to be removed geometrically.
    """
    import numpy as np

    keep: list[dict] = []
    for d in sorted(dets, key=lambda x: -x["conf"]):
        dup = False
        for k in keep:
            if k["cls"] != d["cls"]:
                continue
            inter = np.logical_and(d["mask"], k["mask"]).sum()
            if inter == 0:
                continue
            union = np.logical_or(d["mask"], k["mask"]).sum()
            iou = inter / max(union, 1)
            contain = inter / max(d["mask"].sum(), 1)
            if iou > iou_thr or contain > contain_thr:
                dup = True
                break
        if not dup:
            keep.append(d)
    return keep
