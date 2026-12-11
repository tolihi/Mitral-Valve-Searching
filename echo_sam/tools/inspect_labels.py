"""Inspect a YOLO-seg label export: class distribution, empties, label style."""

from __future__ import annotations

import collections
import sys
from pathlib import Path

NAMES = {0: "mitral valve", 1: "fossa ovalis", 2: "mitral reflection", 3: "tricuspid valve"}

d = Path(sys.argv[1] if len(sys.argv) > 1 else r"D:\APP\CLAW\echo-sam\_annot_in\labels\train")
inst = collections.Counter()
frames = collections.Counter()
empty = 0
bbox = 0
polys = 0
pts = []
for p in sorted(d.glob("*.txt")):
    lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not lines:
        empty += 1
        continue
    for l in lines:
        parts = l.split()
        c = int(float(parts[0]))
        inst[c] += 1
        frames[c] += 1
        if len(parts) == 5:
            bbox += 1
        else:
            polys += 1
            pts.append((len(parts) - 1) // 2)

print(f"files={len(list(d.glob('*.txt')))} empty={empty} polygon_lines={polys} bbox_lines={bbox}")
if pts:
    pts.sort()
    print(f"vertices per polygon: min={pts[0]} median={pts[len(pts)//2]} max={pts[-1]}")
for c in sorted(inst):
    print(f"  {c} {NAMES.get(c, '?'):18s} instances={inst[c]:4d} frames={frames[c]:4d}")
