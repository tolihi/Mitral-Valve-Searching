"""One-off statistics for the report (not part of the pipeline)."""

import collections
import json
import statistics as st
from pathlib import Path

E = Path(r"D:\APP\CLAW\echo-sam\out")

rs = []
for p in [E / "records" / "srtee.jsonl", E / "records" / "echonet.jsonl"]:
    if p.exists():
        rs += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

print("frames", len(rs))
by = collections.defaultdict(list)
for r in rs:
    by[r["dataset"]].append(r)

for ds, items in by.items():
    n = len(items)
    t_masks = sum(1 for r in items for c in r["cands"] if c["kind"] == "T")
    c_masks = sum(1 for r in items for c in r["cands"] if c["kind"] == "C")
    with_t = sum(1 for r in items if any(c["kind"] == "T" for c in r["cands"]))
    with_c = sum(1 for r in items if any(c["kind"] == "C" for c in r["cands"]))
    areas = [c["area_pct"] for r in items for c in r["cands"]]
    t = [r["t_frame"] for r in items]
    print(
        f"{ds}: frames={n} T={t_masks} C={c_masks} "
        f"withT={with_t} ({100 * with_t / n:.0f}%) withC={with_c} ({100 * with_c / n:.0f}%) "
        f"median_area={st.median(areas):.2f}% mean_t={st.mean(t):.3f}s"
    )

# how often the best candidate is a tissue mask
for ds, items in by.items():
    best_t = 0
    for r in items:
        if r["cands"] and r["cands"][0]["kind"] == "T":
            best_t += 1
    print(f"{ds}: best-candidate-is-tissue in {100 * best_t / len(items):.0f}% of frames")
