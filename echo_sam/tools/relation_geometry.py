"""Learn the relative geometry between structures from the training labels.

The idea the user raised: these structures look alike, and what tells them apart is the global
arrangement (fossa ovalis sits between the atria, above the mitral annulus, on the septal side).
A detector does see the whole frame, but nothing forces it to respect that arrangement. So:
measure the distribution of (FO - MV) and (TV - MV) offsets on the training split, then use it as a
soft gate at inference time to suppress "looks like FO but in an impossible place" detections.

    python relation_geometry.py --data ..\\dataset_v2 --out ..\\runs\\v2_relgeom.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_instances(label_dir: Path, n_img: int = 0):
    """-> list of {cls: [(cx, cy, area)]}, coordinates normalised to [0,1]."""
    out = []
    for p in sorted(label_dir.glob("*.txt")):
        per = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 7:
                continue
            cls = int(float(parts[0]))
            xy = np.array([float(v) for v in parts[1:]], np.float32).reshape(-1, 2)
            if len(xy) < 3:
                continue
            # polygon centroid (area weighted) is more stable than the mean of vertices
            x, y = xy[:, 0], xy[:, 1]
            a = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
            if abs(a) < 1e-9:
                cx, cy = x.mean(), y.mean()
            else:
                cx = float(np.sum((x + np.roll(x, -1)) * (x * np.roll(y, -1) - np.roll(x, -1) * y)) / (6 * a))
                cy = float(np.sum((y + np.roll(y, -1)) * (x * np.roll(y, -1) - np.roll(x, -1) * y)) / (6 * a))
            per.setdefault(cls, []).append((cx, cy, float(abs(a))))
        out.append(per)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    d = Path(args.data)
    names = ["mitral valve", "fossa ovalis", "mitral reflection", "tricuspid valve"]

    result = {}
    for split in ("train", "val"):
        inst = load_instances(d / "labels" / split)
        pair = {}
        for a, b in ((0, 1), (0, 3)):          # MV->FO, MV->TV
            deltas, dists = [], []
            for per in inst:
                if a in per and b in per:
                    ax, ay, _ = max(per[a], key=lambda t: t[2])   # largest instance as anchor
                    bx, by, _ = max(per[b], key=lambda t: t[2])
                    deltas.append((bx - ax, by - ay))
                    dists.append(float(np.hypot(bx - ax, by - ay)))
            if not deltas:
                continue
            arr = np.array(deltas)
            pair[f"{names[a]}->{names[b]}"] = {
                "n": len(deltas),
                "dx_mean": round(float(arr[:, 0].mean()), 4), "dy_mean": round(float(arr[:, 1].mean()), 4),
                "dx_std": round(float(arr[:, 0].std()), 4), "dy_std": round(float(arr[:, 1].std()), 4),
                "dist_median": round(float(np.median(dists)), 4),
                "dist_p90": round(float(np.percentile(dists, 90)), 4),
                "dist_p95": round(float(np.percentile(dists, 95)), 4),
            }
        result[split] = pair
        print(f"[{split}]")
        for k, v in pair.items():
            print(f"  {k:34s} n={v['n']:4d}  offset=({v['dx_mean']:+.3f},{v['dy_mean']:+.3f}) "
                  f"sd=({v['dx_std']:.3f},{v['dy_std']:.3f})  dist p50/p90/p95="
                  f"{v['dist_median']}/{v['dist_p90']}/{v['dist_p95']}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
