"""Prepare nnU-Net prediction inputs and score the outputs with the same pixel metrics as eval_routes.

1) inputs: copy the clean-frame images as `<stem>_0000.png` (grayscale PNG) into a folder
2) after `nnUNetv2_predict`, score `<out>/<stem>.png` against dataset_v10's val labels

    python eval_nnunet.py --data ..\\dataset_v10 --frames-file ..\\runs\\route_eval\\clean_sim.txt \
        --out-in ..\\_nnunet_eval_in\\sim --tag sim --mode prepare
    python eval_nnunet.py --data ..\\dataset_v10 --frames-file ..\\runs\\route_eval\\clean_sim.txt \
        --pred-dir ..\\_nnunet_eval_out --tag sim --mode score
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

NAMES = ["background", "mitral valve", "fossa ovalis", "tricuspid valve"]


def gt_mask(label_path: Path, w: int, h: int) -> np.ndarray:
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


def metrics(conf: np.ndarray) -> dict:
    out = {}
    for c in range(1, conf.shape[0]):
        tp = conf[c, c]
        fp = conf[c].sum() - tp
        fn = conf[:, c].sum() - tp
        out[NAMES[c]] = {"precision": round(float(tp / max(tp + fp, 1)), 4),
                         "recall": round(float(tp / max(tp + fn, 1)), 4),
                         "iou": round(float(tp / max(tp + fp + fn, 1)), 4),
                         "dice": round(float(2 * tp / max(2 * tp + fp + fn, 1)), 4)}
    out["mIoU"] = round(float(np.mean([v["iou"] for k, v in out.items() if k != "mIoU"])), 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--frames-file", required=True)
    ap.add_argument("--tag", default="subset")
    ap.add_argument("--mode", choices=["prepare", "score"], required=True)
    ap.add_argument("--out-in", default="")
    ap.add_argument("--pred-dir", default="")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()

    data = Path(args.data)
    names = set(Path(args.frames_file).read_text(encoding="utf-8").split())
    imgs = [p for p in sorted((data / "images" / "val").glob("*.jpg")) if p.name in names]
    print("frames:", len(imgs))

    if args.mode == "prepare":
        out = Path(args.out_in)
        out.mkdir(parents=True, exist_ok=True)
        for p in imgs:
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                cv2.imwrite(str(out / f"{p.stem}_0000.png"), img)
        print("->", out)
        return 0

    conf = np.zeros((4, 4), np.int64)
    missing = 0
    for p in imgs:
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        tgt = gt_mask(data / "labels" / "val" / f"{p.stem}.txt", w, h)
        pp = Path(args.pred_dir) / f"{p.stem}.png"
        if not pp.exists():
            missing += 1
            continue
        pred = cv2.imread(str(pp), cv2.IMREAD_UNCHANGED)
        if pred is None:
            missing += 1
            continue
        if pred.shape[:2] != (h, w):
            pred = cv2.resize(pred.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        pred = np.clip(pred.astype(np.uint8), 0, 3)
        for i in range(4):
            pi = pred == i
            if not pi.any():
                continue
            for j in range(4):
                conf[i, j] += int((pi & (tgt == j)).sum())

    m = metrics(conf)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"nnunet_{args.tag}.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(json.dumps(m))
    if missing:
        print("missing predictions:", missing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
