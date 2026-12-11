"""Benchmark SAM2 prompt grids on this GPU (8 GB RTX 4060 Laptop).

Finds the (model, grid, batch) combo that keeps VRAM under the cap while giving enough
candidates per frame.
"""

from __future__ import annotations

import argparse
import glob
import time

import cv2
import numpy as np
import torch


def load(model_path: str, imgsz: int):
    from ultralytics.models.sam import SAM2Predictor

    sp = SAM2Predictor(
        overrides=dict(
            model=model_path, task="segment", mode="predict", imgsz=imgsz,
            conf=0.0, device="0", verbose=False, retina_masks=True, save=False,
        )
    )
    sp.setup_model()
    return sp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=r"D:\APP\CLAW\echo-sam\weights\sam2.1_b.pt")
    ap.add_argument("--frames", default=r"D:\APP\CLAW\echo-sam\data\SR-TEE\TEE\real_cases_data_frames")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--imgsz", type=int, nargs="+", default=[1024])
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    files = sorted(glob.glob(args.frames + r"\*.jpg"))[: args.n]
    imgs = [cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR) for f in files]

    for model in args.models.split(","):
      for imgsz in args.imgsz:
        sp = load(model, imgsz)
        for stride, batch in ((12, 24), (16, 24), (20, 24)):
            tot_enc = tot_dec = 0.0
            npts = 0
            ok = True
            for img in imgs:
                w, h = img.shape[1], img.shape[0]
                ys = np.linspace(0.5 / stride, 1 - 0.5 / stride, stride)
                gx, gy = np.meshgrid(ys, ys)
                pts = np.stack([gx.ravel() * w, gy.ravel() * h], 1).astype(np.float32)
                t = time.time()
                try:
                    sp.set_image(img)
                    t_enc = time.time() - t
                    t = time.time()
                    for s in range(0, len(pts), batch):
                        chunk = pts[s : s + batch]
                        sp(points=chunk, labels=np.ones(len(chunk), dtype=np.int32), verbose=False)
                    t_dec = time.time() - t
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    ok = False
                    break
                finally:
                    sp.reset_image()
                tot_enc += t_enc
                tot_dec += t_dec
                npts += len(pts)
            torch.cuda.empty_cache()
            if not ok:
                print(f"{model.split(chr(92))[-1]:14s} sz={imgsz} stride={stride:2d} batch={batch:2d}  OOM", flush=True)
                continue
            peak = torch.cuda.max_memory_allocated() / 2**30
            torch.cuda.reset_peak_memory_stats()
            print(
                f"{model.split(chr(92))[-1]:14s} sz={imgsz} stride={stride:2d} batch={batch:3d} pts={npts // len(imgs):4d} "
                f"enc={tot_enc / len(imgs) * 1000:6.0f}ms dec={tot_dec / len(imgs) * 1000:6.0f}ms "
                f"per_frame={(tot_enc + tot_dec) / len(imgs):.2f}s peak={peak:.2f}GB",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
