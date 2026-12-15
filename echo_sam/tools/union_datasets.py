"""Merge several annotated YOLO datasets into one, with a class-stratified group split.

Groups: SR-TEE frames (a1_05) group by case prefix; the older dataset (00001) groups by blocks of 30
frames, because those frames are sequential from the same sweeps. A group never spans train/val.

    python union_datasets.py --sets dataset_v4 dataset_v5b --out dataset_v6 --per-class 0.18
"""

from __future__ import annotations

import argparse
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml


def group_of(stem: str) -> str:
    m = re.match(r"^(\d+)$", stem)
    if m:
        return f"t{int(m.group(1)) // 30:04d}"
    m = re.match(r"^([a-z]+)(\d+)_", stem)
    if m:
        return f"{m.group(1)}{m.group(2)}"
    return stem.split("_")[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-frac", type=float, default=0.25)
    ap.add_argument("--per-class", type=float, default=0.18)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    items = []
    names_ref = None
    for s in args.sets:
        root = Path(s)
        spec = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
        nm = spec["names"]
        nm = [nm[k] for k in sorted(nm, key=lambda x: int(x))]
        if names_ref is None:
            names_ref = nm
        elif nm != names_ref:
            raise SystemExit(f"class mismatch in {root}: {nm} vs {names_ref}")
        for split in ("train", "val"):
            for p in (root / "images" / split).glob("*.jpg"):
                items.append({"stem": p.stem, "image": p,
                              "label": root / "labels" / split / f"{p.stem}.txt"})
    print("frames:", len(items), "classes:", names_ref)

    stems = Counter(it["stem"] for it in items)
    dup = [s for s, n in stems.items() if n > 1]
    if dup:
        raise SystemExit(f"duplicate stems across datasets: {dup[:5]}")

    per_group = defaultdict(Counter)
    groups = defaultdict(list)
    for it in items:
        g = group_of(it["stem"])
        it["group"] = g
        groups[g].append(it["stem"])
        if it["label"].exists():
            for line in it["label"].read_text(encoding="utf-8").splitlines():
                if line.strip():
                    per_group[g][int(float(line.split()[0]))] += 1
    totals = Counter()
    for c in per_group.values():
        totals.update(c)
    print("groups:", len(groups), "instances:", dict(totals))

    rng = random.Random(args.seed)
    gs = list(groups)
    rng.shuffle(gs)
    gs.sort(key=lambda g: sum(per_group[g].values()))

    need = {c: args.per_class * totals[c] for c in totals if totals[c]}
    val_groups, got = [], Counter()
    for g in gs:
        if val_groups and all(got[c] >= need[c] for c in need):
            break
        if val_groups and all(per_group[g][c] == 0 for c in need if got[c] < need[c]):
            continue
        val_groups.append(g)
        got.update(per_group[g])
    n_total = len(items)
    n_val = sum(len(groups[g]) for g in val_groups)
    rest = [g for g in gs if g not in set(val_groups)]
    rng.shuffle(rest)
    for g in rest:
        if n_val / n_total >= args.val_frac:
            break
        val_groups.append(g)
        n_val += len(groups[g])
    val_set = set(val_groups)
    print("val groups:", len(val_set), "| val frames:", n_val)

    out = Path(args.out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    inst = {"train": Counter(), "val": Counter()}
    cnt = Counter()
    for it in items:
        split = "val" if it["group"] in val_set else "train"
        shutil.copy2(it["image"], out / "images" / split / f"{it['stem']}.jpg")
        if it["label"].exists():
            text = it["label"].read_text(encoding="utf-8")
            (out / "labels" / split / f"{it['stem']}.txt").write_text(text, encoding="utf-8")
        else:
            (out / "labels" / split / f"{it['stem']}.txt").write_text("", encoding="utf-8")
        cnt[split] += 1
        for line in (it["label"].read_text(encoding="utf-8").splitlines() if it["label"].exists() else []):
            if line.strip():
                inst[split][int(float(line.split()[0]))] += 1

    (out / "data.yaml").write_text(
        yaml.safe_dump({"path": str(out.resolve()), "train": "images/train", "val": "images/val",
                        "names": {i: n for i, n in enumerate(names_ref)}}, allow_unicode=True, sort_keys=False),
        encoding="utf-8")
    for split in ("train", "val"):
        print(split, cnt[split], "frames, instances",
              {names_ref[c]: inst[split][c] for c in sorted(inst[split])})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
