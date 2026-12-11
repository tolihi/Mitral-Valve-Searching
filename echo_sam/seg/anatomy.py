"""Anatomy-driven labelling of mitral valve (MV) and fossa ovalis (FO).

The point of this module: produce masks that carry an actual anatomical name, not just
"candidate #2". It works on four-chamber-like TEE frames, where the dark blood pools give the
reference geometry:

    LA  RA          <- two atria on top
     |  |           <- interatrial septum between them  == fossa ovalis lives here
    LV  RV          <- two ventricles below
     LA-LV          <- mitral valve plane between left atrium and left ventricle

So: find the dark chambers, pair them (same column -> MV plane, same row -> atrial septum),
build a thin box across each interface, and let SAM 2.1 delineate the tissue inside that box.

This is a geometric prior, not a learned detector: it will be wrong whenever the view is not
four-chamber, when a chamber is missing/cropped, or when the blood pool does not show up as one
dark blob. Every output records the evidence (chamber boxes, interface box, SAM score) so a human
can accept or reject it quickly.
"""

from __future__ import annotations

import cv2
import numpy as np

from proposals import propose_boxes


def _refine(sp, img, gray, boxes, lo=0.1, hi=8.0) -> list[dict]:
    """SAM2 box-prompt each box; return masks with scores and areas."""
    if not boxes:
        return []
    sp.set_image(img)
    res = sp(bboxes=np.array([b for b, _ in boxes], dtype=np.float32), verbose=False)[0]
    sp.reset_image()
    out = []
    if res.masks is None or not len(res.masks):
        return out
    h, w = gray.shape[:2]
    for m, s, (b, tag) in zip(res.masks.data.cpu().numpy(), res.boxes.conf.cpu().numpy(), boxes):
        m = m > 0.5
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        area = float(m.mean())
        bw = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]) / float(h * w))
        if area < 0.002 or area > 0.45:
            continue
        if not (lo <= area / bw <= hi):
            continue
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            continue
        out.append(
            {
                "mask": m,
                "tag": tag,
                "score": float(s),
                "area_pct": round(100 * area, 2),
                "cx": float(xs.mean()),
                "cy": float(ys.mean()),
                "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                "mean_i": float(gray[m].mean()),
            }
        )
    return out


def _band_box(a: dict, b: dict, horizontal_gap: bool, pad_frac: float = 0.25) -> list[int] | None:
    """Box covering the tissue interface between two chamber masks.

    horizontal_gap=True  -> a is left of b, box is the vertical stripe between them
    horizontal_gap=False -> a is above b, box is the horizontal stripe between them
    """
    ax0, ay0, ax1, ay1 = a["bbox"]
    bx0, by0, bx1, by1 = b["bbox"]
    if horizontal_gap:
        x0, x1 = ax1, bx0
        if x1 - x0 < 2:
            return None
        y0 = max(ay0, by0)
        y1 = min(ay1, by1)
        if y1 - y0 < 6:
            return None
        pad = int(pad_frac * (x1 - x0)) + 3
        ypad = int(0.15 * (y1 - y0)) + 3
        return [x0 - pad, y0 - ypad, x1 + pad, y1 + ypad]
    y0, y1 = ay1, by0
    if y1 - y0 < 2:
        return None
    x0 = max(ax0, bx0)
    x1 = min(ax1, bx1)
    if x1 - x0 < 6:
        return None
    pad = int(pad_frac * (y1 - y0)) + 3
    xpad = int(0.15 * (x1 - x0)) + 3
    return [x0 - xpad, y0 - pad, x1 + xpad, y1 + pad]


def label_frame(sp, img: np.ndarray, gray: np.ndarray, sector: np.ndarray, min_cavity: int = 3) -> dict:
    """Return {label, mv, fo, chambers, notes}.

    label: uint8 map 0=bg 1=mitral_valve 2=fossa_ovalis
    """
    h, w = gray.shape[:2]
    label = np.zeros((h, w), np.uint8)
    notes: list[str] = []

    props = propose_boxes(gray, sector, max_tissue=0, max_cavity=6, min_cavity_frac=0.02, max_cavity_frac=0.40)
    cav_boxes = [([p["box"][0], p["box"][1], p["box"][2], p["box"][3]], "cavity") for p in props if p["kind"] == "C"]
    chambers = _refine(sp, img, gray, cav_boxes, lo=0.3, hi=3.0)

    # a chamber is a dark, compact region
    chambers = [c for c in chambers if c["mean_i"] < float(np.median(gray[sector]))]
    chambers.sort(key=lambda c: -c["area_pct"])
    chambers = chambers[:4]
    if len(chambers) < min_cavity:
        notes.append(f"only {len(chambers)} chambers found (need >= {min_cavity})")
        return {"label": label, "mv": None, "fo": None, "chambers": chambers, "notes": notes}

    # split into upper (atria) / lower (ventricles) rows
    ys = sorted(c["cy"] for c in chambers)
    split = ys[len(ys) // 2] if len(ys) % 2 == 0 else (ys[0] + ys[-1]) / 2
    upper = sorted([c for c in chambers if c["cy"] <= split], key=lambda c: c["cx"])
    lower = sorted([c for c in chambers if c["cy"] > split], key=lambda c: c["cx"])

    mv_box = fo_box = None
    if upper and lower:
        # MV: the left-most upper chamber (LA) above the left-most lower chamber (LV)
        la = upper[0]
        lv = min(lower, key=lambda c: abs(c["cx"] - la["cx"]))
        mv_box = _band_box(la, lv, horizontal_gap=False)
        if mv_box:
            notes.append(f"MV plane: LA({la['cx']:.0f},{la['cy']:.0f}) -> LV({lv['cx']:.0f},{lv['cy']:.0f})")
    if len(upper) >= 2:
        # FO: interatrial septum between the two upper chambers
        fo_box = _band_box(upper[0], upper[1], horizontal_gap=True)
        if fo_box:
            notes.append(f"FO septum: LA(upper[0]) <-> RA(upper[1])")

    boxes = []
    if mv_box:
        boxes.append((mv_box, "mv"))
    if fo_box:
        boxes.append((fo_box, "fo"))
    refined = _refine(sp, img, gray, boxes, lo=0.05, hi=12.0)

    mv = fo = None
    for r in refined:
        if r["tag"] == "mv" and 0.2 <= r["area_pct"] <= 12:
            mv = r
            label[r["mask"]] = 1
        elif r["tag"] == "fo" and 0.05 <= r["area_pct"] <= 8:
            fo = r
            label[r["mask"]] = 2
    if mv is None and mv_box:
        notes.append("MV box produced no usable mask")
    if fo is None and fo_box:
        notes.append("FO box produced no usable mask")
    return {"label": label, "mv": mv, "fo": fo, "chambers": chambers, "notes": notes,
            "mv_box": mv_box, "fo_box": fo_box}


def render(img: np.ndarray, out: dict) -> np.ndarray:
    vis = img.copy()
    colors = {1: (60, 60, 255), 2: (60, 220, 60)}   # BGR: MV red, FO green
    names = {1: "mitral_valve", 2: "fossa_ovalis"}
    for k in (1, 2):
        m = out["label"] == k
        if not m.any():
            continue
        vis[m] = (0.55 * vis[m] + 0.45 * np.array(colors[k], np.uint8)).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, colors[k], 2, cv2.LINE_AA)
        ys, xs = np.nonzero(m)
        cx, cy = int(xs.mean()), int(ys.mean())
        cv2.putText(vis, names[k], (max(4, cx - 30), cy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, names[k], (max(4, cx - 30), cy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    for i, c in enumerate(out["chambers"]):
        x0, y0, x1, y1 = c["bbox"]
        cv2.rectangle(vis, (x0, y0), (x1, y1), (200, 200, 60), 1)
        cv2.putText(vis, f"ch{i}", (x0 + 2, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 60), 1, cv2.LINE_AA)
    y = 16
    for line in out["notes"][:4]:
        cv2.putText(vis, line, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, line, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        y += 14
    return vis
