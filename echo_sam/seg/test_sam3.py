"""SAM 3 text-prompted segmentation test on echo frames.

SAM 3 is the open-vocabulary version: instead of a point or a box you give it words
("mitral valve"), and it returns boxes+masks for that concept. This script measures whether that
works on TEE, and renders every prompt it tries so the answer is visual, not just numbers.

    python test_sam3.py --images a.jpg b.jpg --texts "mitral valve" "heart valve" "left atrium"
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\APP\CLAW\echo-sam")
PALETTE = [(66, 66, 255), (66, 220, 66), (255, 160, 40), (60, 230, 240), (230, 80, 220), (40, 200, 255)]

DEFAULT_TEXTS = ["mitral valve", "heart valve", "left atrium", "left ventricle",
                 "fossa ovalis", "ultrasound image"]


def imread(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sam", default=str(ROOT / "weights" / "sam3.pt"))
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--texts", nargs="+", default=DEFAULT_TEXTS)
    ap.add_argument("--imgsz", type=int, default=1008)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "out_sam3"))
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    import torch
    from ultralytics.models.sam import SAM3SemanticPredictor

    import sam3_patch

    sam3_patch.install()  # clip's tokenizer is not callable; SAM 3 calls it as a function
    sp = SAM3SemanticPredictor(
        overrides=dict(model=args.sam, task="segment", mode="predict", imgsz=args.imgsz,
                       conf=args.conf, device=args.device, verbose=False, save=False,
                       quantize=16 if args.fp16 else None)
    )
    print("building SAM3 ...", flush=True)
    t = time.time()
    sp.setup_model()
    print(f"model ready in {time.time() - t:.1f}s", flush=True)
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
        sp.batch = batch
        im = sp.preprocess(batch[1])
        feats = sp.get_im_features(im)

        for text in args.texts:
            t = time.time()
            try:
                masks, boxes = sp.inference_features(feats, (h, w), text=[text])
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"  {Path(p).name} | '{text}' -> OOM")
                continue
            dt = time.time() - t
            if masks is None or len(masks) == 0:
                print(f"  {Path(p).name} | '{text}' -> 0 detections ({dt:.1f}s)")
                continue
            m = masks.cpu().numpy() if hasattr(masks, "cpu") else np.asarray(masks)
            b = boxes.cpu().numpy() if hasattr(boxes, "cpu") else np.asarray(boxes)
            areas = m.reshape(len(m), -1).mean(1) * 100
            top = int(np.argsort(-b[:, 4])[0])
            print(f"  {Path(p).name} | '{text}' -> {len(m)} det, best score {b[top, 4]:.2f}, "
                  f"area {areas[top]:.1f}%, box {[int(v) for v in b[top, :4]]} ({dt:.1f}s)")

            vis = img.copy()
            for k, i in enumerate(np.argsort(-b[:, 4])[:3]):
                mm = m[i]
                col = PALETTE[k % len(PALETTE)]
                vis[mm] = (0.55 * vis[mm] + 0.45 * np.array(col, np.uint8)).astype(np.uint8)
                cnts, _ = cv2.findContours(mm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, cnts, -1, col, 2, cv2.LINE_AA)
            tag = text.replace(" ", "_")
            cv2.putText(vis, f"{text}  n={len(m)}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, f"{text}  n={len(m)}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 1, cv2.LINE_AA)
            if max(vis.shape[:2]) > 900:
                s = 900 / max(vis.shape[:2])
                vis = cv2.resize(vis, (int(vis.shape[1] * s), int(vis.shape[0] * s)), interpolation=cv2.INTER_AREA)
            cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(
                str(out / f"{Path(p).stem}__{tag}.jpg"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
