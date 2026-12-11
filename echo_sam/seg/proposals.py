"""Classical box proposals for echo frames, used as SAM 2 prompts.

Why this exists: SAM 2 with *point* prompts on echo collapses onto the largest region it can name --
the ultrasound fan itself (see README, "为什么不用点提示"). A *box* prompt carries the spatial extent
of the thing you want, and SAM 2 then delineates it fine. So proposals come from cheap image
statistics and SAM 2 does the pixel-accurate part.

Two proposal families, matching the two intensity populations of echo:

  T (tissue)  : bright, elongated components  -> valve leaflets, septum, fossa ovalis
  C (cavity)  : dark, compact components      -> atrial / ventricular blood pools
"""

from __future__ import annotations

import cv2
import numpy as np


def _components(mask: np.ndarray) -> list[dict]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        a = int(stats[i, cv2.CC_STAT_AREA])
        comp = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        per = cv2.arcLength(c, True)
        hull_a = cv2.contourArea(cv2.convexHull(c))
        comp_area = float(a)
        out.append(
            {
                "box": [x, y, x + w, y + h],
                "area": comp_area,
                "perimeter": per,
                "solidity": float(comp_area / hull_a) if hull_a > 0 else 0.0,
                "comp": comp,
            }
        )
    return out


def propose_boxes(
    gray: np.ndarray,
    sector: np.ndarray,
    max_tissue: int = 4,
    max_cavity: int = 3,
    min_tissue_frac: float = 0.0015,
    max_tissue_frac: float = 0.12,
    min_cavity_frac: float = 0.02,
    max_cavity_frac: float = 0.45,
) -> list[dict]:
    """Return a short list of ``{box, kind, prior}`` proposals, tissue first."""
    h, w = gray.shape[:2]
    total = float(h * w)
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    vals = g[sector] if sector.any() else g.ravel()
    if vals.size < 100:
        return []
    p50, p90, p10 = (float(x) for x in np.percentile(vals, [50, 90, 10]))
    span = max(p90 - p50, 1.0)
    # Otsu on the fan interior separates "wall/leaflet" from "blood pool" far more reliably than
    # fixed percentiles, because the fan contains a lot of near-black pixels that skew p50.
    otsu, _ = cv2.threshold(vals.reshape(-1, 1).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    p99 = float(np.percentile(vals, 99))

    # ---- tissue: bright, thin -------------------------------------------------
    thr_t = max(otsu + 0.25 * (p99 - otsu), p50 + 0.35 * span)
    mt = ((g > thr_t) & sector).astype(np.uint8)
    mt = cv2.morphologyEx(mt, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mt = cv2.morphologyEx(mt, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    tissue_all = []
    for c in _components(mt):
        frac = c["area"] / total
        if frac < min_tissue_frac or frac > max_tissue_frac:
            continue
        elong = c["perimeter"] / max(2.0 * np.sqrt(np.pi * c["area"]), 1.0)
        c["elong"] = elong
        c["frac"] = frac
        c["score"] = elong * min(frac, 0.05) * 100
        tissue_all.append(c)
    # prefer elongated (leaflet-like) components, fall back to the brightest blobs
    tissue = [c for c in tissue_all if c["elong"] >= 1.6 and c["solidity"] <= 0.95]
    tissue.sort(key=lambda c: -c["score"])
    if not tissue:
        tissue = sorted(tissue_all, key=lambda c: -c["area"])

    # ---- cavity: dark, compact ------------------------------------------------
    thr_c = 0.6 * otsu
    mc = ((g < thr_c) & sector).astype(np.uint8)
    mc = cv2.morphologyEx(mc, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mc = cv2.morphologyEx(mc, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    cavity = []
    for c in _components(mc):
        frac = c["area"] / total
        if frac < min_cavity_frac or frac > max_cavity_frac:
            continue
        if c["solidity"] < 0.80:
            continue
        c["score"] = float(np.mean(g[c["comp"] > 0])) * -1 + frac * 100
        cavity.append(c)
    cavity.sort(key=lambda c: -c["area"])

    out = [{"box": c["box"], "kind": "T", "prior": round(float(c.get("score", 0)), 2)} for c in tissue[:max_tissue]]
    out += [{"box": c["box"], "kind": "C", "prior": round(float(c.get("score", 0)), 2)} for c in cavity[:max_cavity]]
    return out
