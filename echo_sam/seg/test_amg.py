"""Test SAM 2.1's own automatic mask generation (no prompts) on echo frames.

Checks the user-facing expectation "SAM is pre-trained, it should segment by itself":
AMG runs a 32x32 (or NxN) prompt grid with multimask output, predicted-IoU filtering, stability
scoring and NMS. Reports how many masks it returns, their score/area distribution, and renders the
result so the granularity can be judged.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\APP\CLAW\echo-sam")
PALETTE = [(66, 66, 255), (66, 220, 66), (255, 160, 40), (60, 230, 240), (230, 80, 220),
           (40, 200, 255), (255, 120, 180), (120, 240, 160), (200, 200, 60), (140, 100, 255)]


def imread(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sam", default=str(ROOT / "weights" / "sam2.1_b.pt"))
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=32, help="points_per_side for AMG")
    ap.add_argument("--conf", type=float, default=0.80)
    ap.add_argument("--stability", type=float, default=0.90)
    ap.add_argument("--out", default=str(ROOT / "out_amg"))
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

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for p in args.images:
        img = imread(p)
        if img is None:
            print("cannot read", p)
            continue
        h, w = img.shape[:2]
        sp.setup_source(img)
        batch = next(iter(sp.dataset))
        sp.batch = batch                      # generate() reads src_shape from self.batch
        im = sp.preprocess(batch[1])
        t = time.time()
        masks, scores, boxes = sp.generate(
            im, crop_n_layers=0, points_stride=args.stride, points_batch_size=64,
            conf_thres=args.conf, stability_score_thresh=args.stability,
        )
        dt = time.time() - t
        sp.reset_image()
        if masks is None or not len(masks):
            print(f"{Path(p).name}: AMG returned 0 masks ({dt:.1f}s)")
            continue
        m = masks.cpu().numpy() if hasattr(masks, "cpu") else np.asarray(masks)
        m = (m > 0.5)
        # AMG masks come back in letterbox space (top-left, no centring): crop the valid area
        mh, mw = m.shape[-2:]
        gain = min(mh / h, mw / w)
        vh, vw = int(round(h * gain)), int(round(w * gain))
        m = m[:, :vh, :vw]
        m = np.stack([cv2.resize(x.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) for x in m]) > 0
        s = scores.cpu().numpy() if hasattr(scores, "cpu") else np.asarray(scores)
        areas = m.reshape(len(m), -1).mean(1) * 100
        order = np.argsort(-s)[:10]
        print(f"{Path(p).name}: AMG -> {len(m)} masks in {dt:.1f}s | "
              f"score med {np.median(s):.2f} | area% med {np.median(areas):.1f} | "
              f"areas of top10: {[round(float(areas[i]),1) for i in order]}")

        vis = img.copy()
        rng = np.random.default_rng(0)
        for rank, i in enumerate(order):
            mm = (m[i] > 0.5)
            col = PALETTE[rank % len(PALETTE)]
            vis[mm] = (0.6 * vis[mm] + 0.4 * np.array(col, np.uint8)).astype(np.uint8)
            cnts, _ = cv2.findContours(mm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, col, 1, cv2.LINE_AA)
        if max(vis.shape[:2]) > 960:
            k = 960 / max(vis.shape[:2])
            vis = cv2.resize(vis, (int(vis.shape[1] * k), int(vis.shape[0] * k)), interpolation=cv2.INTER_AREA)
        cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(
            str(out / f"{Path(p).stem}_amg.jpg"))
        # also dump the raw mask count / areas for the report
        np.savez_compressed(out / f"{Path(p).stem}_amg.npz", masks=(m > 0.5).astype(np.uint8), scores=s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
