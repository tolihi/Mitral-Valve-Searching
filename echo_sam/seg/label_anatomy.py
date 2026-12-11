"""Run the anatomy-driven MV / fossa ovalis labelling over a set of frames.

    python label_anatomy.py --dataset srtee --subset srtee/sim/ --limit 12 --out out_anat

Writes masks_anat/<key>.png (0 bg, 1 mitral_valve, 2 fossa_ovalis), overlays_anat/<key>.jpg,
and records_anat.jsonl with the chamber pairing evidence so each result is auditable.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import anatomy
import run_seg as R

ROOT = Path(r"D:\APP\CLAW\echo-sam")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="srtee", choices=["echonet", "srtee", "both"])
    ap.add_argument("--subset", default="")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--per-video", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "out_anat"))
    ap.add_argument("--sam", default=str(ROOT / "weights" / "sam2.1_b.pt"))
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    import torch
    from ultralytics.models.sam import SAM2Predictor

    sp = SAM2Predictor(
        overrides=dict(model=args.sam, task="segment", mode="predict", imgsz=args.imgsz,
                       conf=0.0, device=args.device, verbose=False, retina_masks=True, save=False)
    )
    sp.setup_model()
    torch.set_grad_enabled(False)

    frames = R.build_frames(args.dataset, args.per_video, 0)
    if args.subset:
        frames = [f for f in frames if args.subset in f["key"]]
    if args.limit:
        frames = frames[: args.limit]

    out = Path(args.out)
    for sub in ("masks_anat", "overlays_anat"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rec = open(out / "records_anat.jsonl", "a", encoding="utf-8")
    t0 = time.time()
    n_mv = n_fo = 0
    for fr in frames:
        img = R.read_frame(fr)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        sector = R.sector_mask(gray)
        res = anatomy.label_frame(sp, img, gray, sector)
        stem = fr["key"].split("/", 1)[1].replace("/", "__")
        cv2.imencode(".png", res["label"])[1].tofile(str(out / "masks_anat" / f"{stem}.png"))
        vis = anatomy.render(img, res)
        if max(vis.shape[:2]) > 960:
            s = 960 / max(vis.shape[:2])
            vis = cv2.resize(vis, (int(vis.shape[1] * s), int(vis.shape[0] * s)), interpolation=cv2.INTER_AREA)
        cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 85])[1].tofile(str(out / "overlays_anat" / f"{stem}.jpg"))
        n_mv += int(res["mv"] is not None)
        n_fo += int(res["fo"] is not None)
        rec.write(json.dumps({
            "key": fr["key"],
            "n_chambers": len(res["chambers"]),
            "mv": None if res["mv"] is None else {"score": round(res["mv"]["score"], 3), "area_pct": res["mv"]["area_pct"]},
            "fo": None if res["fo"] is None else {"score": round(res["fo"]["score"], 3), "area_pct": res["fo"]["area_pct"]},
            "mv_box": res.get("mv_box"),
            "fo_box": res.get("fo_box"),
            "notes": res["notes"],
        }) + "\n")
    rec.close()
    n = len(frames)
    print(f"{n} frames in {time.time()-t0:.1f}s | MV labelled {n_mv} ({100*n_mv/max(n,1):.0f}%) | "
          f"FO labelled {n_fo} ({100*n_fo/max(n,1):.0f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
