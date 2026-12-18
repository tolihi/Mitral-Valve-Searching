"""Convert a YOLO-seg dataset into nnU-Net v2 raw format (2D, png).

nnU-Net expects one file per channel: <case>_0000.png (grayscale) + labelsTr/<case>.png.
For 2D data the dataset.json uses channel_names {"0": "no_channel"} and file_ending ".png".

    python build_nnunet_dataset.py --data dataset_v10 --out _nnunet_raw/Dataset501_Echo \
        --split train
    # evaluation images (no labels) in a separate folder:
    python build_nnunet_dataset.py --data dataset_v10 --out _nnunet_eval_in --split val --images-only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

NAMES = ["background", "mitral valve", "fossa ovalis", "tricuspid valve"]


def rasterize(label_path: Path, w: int, h: int) -> np.ndarray:
    mask = np.zeros((h, w), np.uint8)
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) < 7:
                continue
            cls = int(float(p[0])) + 1
            pts = np.array([float(v) for v in p[1:]], np.float32).reshape(-1, 2) * np.array([w, h], np.float32)
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], cls)
    return mask


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--images-only", action="store_true")
    args = ap.parse_args()

    root = Path(args.data)
    out = Path(args.out)
    imgs_dir = out / "imagesTr"
    lbl_dir = out / "labelsTr"
    imgs_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    files = sorted((root / "images" / args.split).glob("*.jpg"))
    n = 0
    for p in files:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape[:2]
        cv2.imwrite(str(imgs_dir / f"{p.stem}_0000.png"), img)
        if not args.images_only:
            mask = rasterize(root / "labels" / args.split / f"{p.stem}.txt", w, h)
            cv2.imwrite(str(lbl_dir / f"{p.stem}.png"), mask)
        n += 1
        if n % 5000 == 0:
            print("  ", n, flush=True)

    if not args.images_only:
        dataset = {
            "channel_names": {"0": "no_channel"},
            "labels": {name: i for i, name in enumerate(NAMES)},
            "numTraining": n,
            "file_ending": ".png",
            "name": "Echo",
            "description": "TEE mitral valve / fossa ovalis / tricuspid valve (2D png)",
        }
        (out / "dataset.json").write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    print(f"{n} images -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
