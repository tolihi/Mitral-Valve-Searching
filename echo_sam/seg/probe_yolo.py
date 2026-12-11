"""Probe: does the project's TEE YOLO11-seg fire on the new datasets?

Runs the YOLO weights over a random sample of SR-TEE (real/sim) and EchoNet frames and
reports per-class detection rates, so we know whether box prompts will exist at all.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\APP\CLAW\echo-sam")
DATA = ROOT / "data"
IDX = ROOT / "index"


def imread(path: Path):
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", default=str(ROOT.parent / "echo-relation-seg" / "runs" / "segment" / "tee_ft1024" / "weights" / "best.pt"))
    ap.add_argument("--per-group", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    from ultralytics import YOLO

    yolo = YOLO(args.yolo)
    names = yolo.names if isinstance(yolo.names, dict) else dict(enumerate(yolo.names))
    print("classes:", names)

    rng = random.Random(0)

    # --- SR-TEE images -----------------------------------------------------
    rows = list(csv.DictReader(open(IDX / "srtee_frames.csv", encoding="utf-8")))
    groups = {}
    for r in rows:
        groups.setdefault(r["subset"], []).append(r)

    for subset, items in groups.items():
        pick = rng.sample(items, min(args.per_group, len(items)))
        hit = {k: 0 for k in names}
        n_det = 0
        for r in pick:
            img = imread(DATA / r["rel_path"])
            if img is None:
                continue
            res = yolo.predict(img, imgsz=args.imgsz, conf=args.conf, verbose=False, device=args.device)[0]
            if res.boxes is not None and len(res.boxes):
                n_det += 1
                for c in res.boxes.cls.cpu().numpy().astype(int):
                    hit[int(c)] = hit.get(int(c), 0) + 1
        print(f"SR-TEE {subset}: {len(pick)} frames, frames with any det {n_det} "
              f"({100 * n_det / len(pick):.1f}%), per-class {({names[k]: v for k, v in hit.items()})}")

    # --- EchoNet frames ----------------------------------------------------
    vids = list(csv.DictReader(open(IDX / "echonet_videos.csv", encoding="utf-8")))
    pick = rng.sample(vids, min(args.per_group, len(vids)))
    n_det = 0
    hit = {k: 0 for k in names}
    for v in pick:
        cap = cv2.VideoCapture(str(DATA / v["rel_path"]))
        n = int(v["n_frames"] or 0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n // 2))
        ok, img = cap.read()
        cap.release()
        if not ok:
            continue
        res = yolo.predict(img, imgsz=args.imgsz, conf=args.conf, verbose=False, device=args.device)[0]
        if res.boxes is not None and len(res.boxes):
            n_det += 1
            for c in res.boxes.cls.cpu().numpy().astype(int):
                hit[int(c)] = hit.get(int(c), 0) + 1
    print(f"EchoNet: {len(pick)} videos, with any det {n_det} ({100 * n_det / len(pick):.1f}%), "
          f"per-class {({names[k]: v for k, v in hit.items()})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
