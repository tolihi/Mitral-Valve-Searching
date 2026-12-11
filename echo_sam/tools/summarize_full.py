"""Summarise a full-dataset inference run: detections per class, relation hints, direction stats."""

from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

NAMES = {1: "mitral_valve", 2: "fossa_ovalis", 3: "mitral_reflection", 4: "tricuspid_valve"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="inference output dir (with records/)")
    ap.add_argument("--csv", default="", help="per-frame hints csv path")
    args = ap.parse_args()

    out = Path(args.out)
    recs = []
    for p in sorted((out / "records").glob("*.jsonl")):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                recs.append(json.loads(line))
    print(f"frames: {len(recs)}")

    per_cls = collections.Counter()
    frames_with = collections.Counter()
    hints = collections.Counter()
    hint_dirs = collections.Counter()
    per_subset = collections.Counter()

    rows = []
    for r in recs:
        subset = "real" if "/real/" in r["key"] else "sim"
        per_subset[subset] += 1
        cls_present = {d["cls"] for d in r["dets"]}
        for c in cls_present:
            frames_with[c] += 1
        for d in r["dets"]:
            per_cls[d["cls"]] += 1
        h = r.get("relation_hint")
        if h:
            hints[h["to"]] += 1
            hint_dirs[(h["to"], h.get("direction", "?"))] += 1
            rows.append({"key": r["key"], "anchor": h["from"], "target": h["to"],
                         "direction": h.get("direction", ""), "direction_en": h.get("direction_en", ""),
                         "angle_deg": h["angle_deg"], "distance_px": h["distance_px"],
                         "expected_x": h["expected_center"][0], "expected_y": h["expected_center"][1],
                         "anchor_conf": h.get("confidence", "")})

    print("subsets:", dict(per_subset))
    for c in sorted(per_cls):
        print(f"  {NAMES.get(c, c):18s} instances={per_cls[c]:6d} frames={frames_with[c]:6d} "
              f"({100 * frames_with[c] / max(len(recs), 1):.1f}%)")
    print("relation hints:", dict(hints))
    for (to, d), n in hint_dirs.most_common(8):
        print(f"  {to:16s} {d:4s} {n}")

    if args.csv:
        p = Path(args.csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["key"])
            w.writeheader()
            w.writerows(rows)
        print("hints csv ->", p, f"({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
