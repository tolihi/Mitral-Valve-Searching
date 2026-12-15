"""Compare two inference runs on the simulated frames (no GT available).

Proxy quality signals:
  * detection coverage per class (frames with >=1 detection)
  * confidence distribution
  * mask area distribution (should look like a leaflet, not a speck)
  * temporal consistency: centroid step between consecutive frames of the same sequence
"""

from __future__ import annotations

import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

E = Path(r"D:\APP\CLAW\echo-sam")
RUNS = {
    "v4_n (old annotations)": E / "out_v4_full",
    "v5b_n (new annotations)": E / "out_v5_sim",
}
NAMES = {1: "mitral_valve", 2: "fossa_ovalis", 3: "mitral_reflection", 4: "tricuspid_valve"}


def load_sim(run: Path):
    recs = []
    for line in open(run / "records" / "srtee.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if "/sim/" in r["key"]:
            recs.append(r)
    return recs


def seq_of(key: str) -> str:
    # srtee/sim/aa10_3 -> aa10
    stem = Path(key).stem
    return stem.rsplit("_", 1)[0]


for label, run in RUNS.items():
    recs = load_sim(run)
    n = len(recs)
    print(f"\n=== {label} ===  frames {n}")
    conf_all, area_all = [], []
    for cls in sorted(NAMES):
        frames = [r for r in recs if any(d["cls"] == cls for d in r["dets"])]
        confs = [d["conf"] for r in recs for d in r["dets"] if d["cls"] == cls]
        areas = [d["area_pct"] for r in recs for d in r["dets"] if d["cls"] == cls]
        med_conf = round(st.median(confs), 3) if confs else 0
        med_area = round(st.median(areas), 2) if areas else 0
        conf_all += confs
        area_all += areas
        print(f"  {NAMES[cls]:16s} frames {len(frames):5d} ({100*len(frames)/n:4.1f}%) "
              f"instances {len(confs):5d}  median_conf {med_conf}  median_area% {med_area}")
    multi = sum(1 for r in recs if sum(1 for d in r["dets"] if d["cls"] == 1) > 1)
    print(f"  frames with >1 mitral detection: {multi} ({100*multi/n:.1f}%)")

    # temporal consistency of the largest mitral mask per sequence
    seqs = defaultdict(list)
    for r in recs:
        mvs = [d for d in r["dets"] if d["cls"] == 1]
        if not mvs:
            continue
        best = max(mvs, key=lambda d: d["conf"])
        seqs[seq_of(r["key"])].append((int(Path(r["key"]).stem.rsplit("_", 1)[1]), best))
    steps = []
    for seq, items in seqs.items():
        items.sort()
        for (f0, a), (f1, b) in zip(items, items[1:]):
            if f1 != f0 + 1:
                continue
            steps.append(((a["cx"] - b["cx"]) ** 2 + (a["cy"] - b["cy"]) ** 2) ** 0.5)
    if steps:
        steps.sort()
        print(f"  centroid step between consecutive frames: median {st.median(steps):.1f}px  p90 {steps[int(0.9*len(steps))]:.1f}px")
