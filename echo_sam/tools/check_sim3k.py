"""Check which model produced the bulk of an annotation xml (to locate the manually edited prefix).

For a sample of frames, rasterises the xml polygons and compares them with a model's predicted masks
(class-wise union IoU). If the xml = model output with only the first N frames edited, the IoU is
high for frames after N and lower for frames before N.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np

E = Path(r"D:\APP\CLAW\echo-sam")


def read_xml(path: Path):
    """-> ordered list of (name, {label: [points...]}), preserving file order."""
    text = path.read_text(encoding="utf-8")
    out = []
    for m in re.finditer(r'<image [^>]*name="([^"]+)"[^>]*width="(\d+)" height="(\d+)"[^>]*>(.*?)</image>',
                         text, flags=re.S):
        name, w, h, body = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
        shapes = {}
        for pm in re.finditer(r'<polygon label="([^"]+)" points="([^"]+)"', body):
            pts = np.array([[float(v) for v in p.split(",")] for p in pm.group(2).split(";")], np.float32)
            shapes.setdefault(pm.group(1), []).append(pts)
        out.append((name, w, h, shapes))
    return out


def raster(pts_list, w, h):
    m = np.zeros((h, w), np.uint8)
    for pts in pts_list:
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="inference dirs to compare against")
    ap.add_argument("--n", type=int, default=150, help="sample size per side")
    args = ap.parse_args()

    frames = read_xml(Path(args.xml))
    print("xml frames:", len(frames))
    n = len(frames)
    halves = {"first": frames[: min(3000, n)][:: max(1, 3000 // args.n)][: args.n],
              "rest": frames[min(3000, n):][:: max(1, (n - 3000) // args.n)][: args.n]}

    for run in args.runs:
        run = Path(run)
        print("=== vs", run.name)
        for tag, chunk in halves.items():
            scores = []
            for name, w, h, shapes in chunk:
                stem = Path(name).name.replace(".jpg", "")
                mp = run / "masks" / "srtee" / f"sim__{stem}.png"
                if not mp.exists():
                    continue
                pred = cv2.imdecode(np.fromfile(str(mp), np.uint8), cv2.IMREAD_UNCHANGED)
                if pred is None:
                    continue
                xmlm = {lab: raster(pts, w, h) for lab, pts in shapes.items()}
                per = []
                for val, lab in ((1, "mitral valve"), (2, "fossa ovalis"), (4, "tricuspid valve")):
                    a = xmlm.get(lab, np.zeros((h, w), bool))
                    b = pred == val
                    if a.any() or b.any():
                        per.append(iou(a, b))
                scores.append(np.mean(per) if per else 1.0)
            print(f"  {tag:6s}: n={len(scores)} mean IoU {np.mean(scores):.3f}" if scores else f"  {tag}: no frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
