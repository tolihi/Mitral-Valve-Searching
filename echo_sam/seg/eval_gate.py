"""Evaluate a detector on the val split, with and without the relative-position gate.

The gate encodes the one thing these look-alike structures cannot fake: where they sit relative to
each other. Measured on the training labels (tools/relation_geometry.py):

    fossa ovalis  - mitral valve  = (-0.17, -0.03) +- (0.07, 0.05)   (normalised by image size)
    tricuspid     - mitral valve  = (-0.22, +0.07) +- (0.07, 0.06)

So an "fossa ovalis" detected on the wrong side of the mitral valve, or twice as far away as any
real one in the training set, is almost certainly the left atrial appendage or a reflection.

    python eval_gate.py --weights ..\\runs\\v2_layout\\weights\\best.pt --data ..\\dataset_v2 --imgsz 1024
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

import relation_hint

NAMES = ["mitral valve", "fossa ovalis", "mitral reflection", "tricuspid valve"]


def raster(poly: np.ndarray, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(poly * np.array([w, h], np.float32)).astype(np.int32)], 1)
    return m.astype(bool)


def load_gt(label_path: Path, h: int, w: int):
    gts = {}
    if not label_path.exists():
        return gts
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        cls = int(float(parts[0]))
        poly = np.array([float(v) for v in parts[1:]], np.float32).reshape(-1, 2)
        gts.setdefault(cls, []).append(raster(poly, h, w))
    return gts


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def centroid(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def gate(dets: list[dict], rel: dict, k: float = 3.0, verbose: bool = False) -> list[dict]:
    """Drop detections whose position relative to the mitral valve is implausible."""
    mv = next((d for d in dets if d["cls"] == 0), None)
    if mv is None:
        return dets
    keep = []
    for d in dets:
        if d["cls"] in (1, 3):
            key = f"mitral valve->{'fossa ovalis' if d['cls'] == 1 else 'tricuspid valve'}"
            g = rel.get(key)
            if g:
                dx = (d["cx"] - mv["cx"]) / d["w"]
                dy = (d["cy"] - mv["cy"]) / d["h"]
                z = ((dx - g["dx_mean"]) / max(g["dx_std"], 1e-3)) ** 2 + \
                    ((dy - g["dy_mean"]) / max(g["dy_std"], 1e-3)) ** 2
                if z > k * k:
                    if verbose:
                        print(f"    gated out cls={d['cls']} dx={dx:+.2f} dy={dy:+.2f} z={z ** 0.5:.1f}")
                    continue
        keep.append(d)
    return keep


def evaluate(weights: Path, data: Path, imgsz: int, conf: float, rel: dict, device: str, k: float = 3.0,
             dedup: bool = False):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    val_img = data / "images" / "val"
    val_lab = data / "labels" / "val"
    stats = {k: {"tp": 0, "fp": 0, "fn": 0} for k in ("raw", "gated")}
    per_class = {k: {n: {"tp": 0, "fp": 0, "fn": 0} for n in range(len(NAMES))} for k in ("raw", "gated")}

    for ip in sorted(val_img.glob("*.jpg")):
        img = cv2.imread(str(ip))
        h, w = img.shape[:2]
        gts = load_gt(val_lab / f"{ip.stem}.txt", h, w)
        r = model.predict(img, imgsz=imgsz, conf=conf, verbose=False, device=device, retina_masks=True)[0]
        dets = []
        if r.masks is not None and len(r.masks):
            for m, c, k in zip(r.masks.data.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                               r.boxes.cls.cpu().numpy().astype(int)):
                mm = m > 0.5
                if mm.shape != (h, w):
                    mm = cv2.resize(mm.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                cen = centroid(mm)
                if cen is None:
                    continue
                dets.append({"cls": int(k), "conf": float(c), "mask": mm, "cx": cen[0], "cy": cen[1],
                             "w": w, "h": h})
        if dedup:                                  # same duplicate suppression as inference
            dets = relation_hint.suppress_duplicates(dets, 0.55, 0.80)
        for mode, use in (("raw", dets), ("gated", gate(dets, rel, k=k, verbose=False))):
            used = set()
            for d in sorted(use, key=lambda x: -x["conf"]):
                best, bi = 0.0, -1
                for i, g in enumerate(gts.get(d["cls"], [])):
                    if i in used:
                        continue
                    v = iou(d["mask"], g)
                    if v > best:
                        best, bi = v, i
                if best >= 0.5 and bi >= 0:
                    used.add(bi)
                    stats[mode]["tp"] += 1
                    per_class[mode][d["cls"]]["tp"] += 1
                else:
                    stats[mode]["fp"] += 1
                    per_class[mode][d["cls"]]["fp"] += 1
            # missed GT: one-to-one, so FN = #GT - #matched (not #GT - #detections)
            for cls, gl in gts.items():
                fn = len(gl) - per_class[mode][cls]["tp"]
                if fn > 0:
                    stats[mode]["fn"] += fn
                    per_class[mode][cls]["fn"] += fn

    def prf(s):
        p = s["tp"] / max(s["tp"] + s["fp"], 1)
        r = s["tp"] / max(s["tp"] + s["fn"], 1)
        f = 2 * p * r / max(p + r, 1e-9)
        return p, r, f

    out = {}
    for mode in ("raw", "gated"):
        p, r_, f = prf(stats[mode])
        out[mode] = {"P": round(p, 4), "R": round(r_, 4), "F1": round(f, 4),
                     "tp": stats[mode]["tp"], "fp": stats[mode]["fp"], "fn": stats[mode]["fn"],
                     "per_class": {NAMES[c]: prf(per_class[mode][c]) for c in range(len(NAMES))}}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--rel", default=str(Path(r"D:\APP\CLAW\echo-sam") / "runs" / "v2_relgeom.json"))
    ap.add_argument("--k", type=float, default=3.0, help="gate radius in sigma")
    ap.add_argument("--dedup", action="store_true", help="suppress duplicate masks before scoring")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rel = json.loads(Path(args.rel).read_text(encoding="utf-8")).get("train", {})
    res = evaluate(Path(args.weights), Path(args.data), args.imgsz, args.conf, rel, args.device, k=args.k,
                   dedup=args.dedup)
    for mode in ("raw", "gated"):
        s = res[mode]
        print(f"{mode:6s} P={s['P']:.3f} R={s['R']:.3f} F1={s['F1']:.3f}  "
              f"(tp={s['tp']} fp={s['fp']} fn={s['fn']})")
        for n, v in s["per_class"].items():
            print(f"        {n:18s} P={v[0]:.3f} R={v[1]:.3f} F1={v[2]:.3f}")
    if args.out:
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print("saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
