"""Pre-rasterise YOLO-seg polygons into PNG class masks so the U-Net can read them without re-drawing.

    python precompute_masks.py --data ..\\dataset_v11 --out ..\\dataset_v11\\masks512 --size 512
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def rasterize(label_path: Path, w: int, h: int, size: int) -> np.ndarray:
    mask = np.zeros((h, w), np.uint8)
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) < 7:
                continue
            cls = int(float(p[0])) + 1
            pts = np.array([float(v) for v in p[1:]], np.float32).reshape(-1, 2) * np.array([w, h], np.float32)
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], cls)
    return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="", help="default: <data>/masks<size>")
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()

    root = Path(args.data)
    out = Path(args.out) if args.out else root / f"masks{args.size}"
    for split in ("train", "val"):
        (out / split).mkdir(parents=True, exist_ok=True)
        n = 0
        for p in sorted((root / "images" / split).glob("*.jpg")):
            img = cv2.imread(str(p))
            if img is None:
                continue
            h, w = img.shape[:2]
            m = rasterize(root / "labels" / split / f"{p.stem}.txt", w, h, args.size)
            cv2.imwrite(str(out / split / f"{p.stem}.png"), m)
            n += 1
        print(split, n, "masks ->", out / split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
