"""Find which frame a screenshot came from (by normalised cross-correlation on small greyscale)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

SHOT = Path(sys.argv[1]) if len(sys.argv) > 1 else None
DIRS = [Path(r"D:\APP\CLAW\echo-sam\data\SR-TEE\TEE\real_cases_data_frames"),
        Path(r"D:\APP\CLAW\echo-sam\data\SR-TEE\TEE\simulated_data_frames")]

shot = cv2.imdecode(np.fromfile(str(SHOT), np.uint8), cv2.IMREAD_GRAYSCALE)
# strip any uniform border the screenshot may have
ys, xs = np.nonzero(shot > 6)
shot = shot[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
ref = cv2.resize(shot, (96, 72), interpolation=cv2.INTER_AREA).astype(np.float32)
ref = (ref - ref.mean()) / (ref.std() + 1e-6)

best = []
for d in DIRS:
    for p in d.glob("*.jpg"):
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        small = cv2.resize(img, (96, 72), interpolation=cv2.INTER_AREA).astype(np.float32)
        small = (small - small.mean()) / (small.std() + 1e-6)
        score = float((small * ref).mean())
        best.append((score, p.name))
        if len(best) % 4000 == 0:
            print("  scanned", len(best), flush=True)

best.sort(reverse=True)
print("top matches:")
for s, n in best[:8]:
    print(f"  {s:.4f}  {n}")
