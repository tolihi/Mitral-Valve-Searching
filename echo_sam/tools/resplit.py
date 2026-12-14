"""Re-split an existing YOLO dataset with class-stratified group splitting.

Why: the default group split put all nine fossa-ovalis cases into train, so val had zero FO instances
and its class mAP was undefined - the averaged mAP looked terrible for no real reason.

Rules: groups (a case / sequence) never span train and val; val gets a target share of every class,
and then additional groups are added until the frame share is reached.

    python resplit.py --data ..\\dataset_v5 --val-frac 0.25 --per-class 0.30 --seed 0
"""

from __future__ import annotations

import argparse
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml


def group_of(stem: str) -> str:
    return stem.split("_")[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--val-frac", type=float, default=0.25)
    ap.add_argument("--per-class", type=float, default=0.30, help="target share of each class in val")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="", help="default: in place")
    args = ap.parse_args()

    src = Path(args.data)
    out = Path(args.out) if args.out else src
    spec = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))
    names = spec["names"]
    names = [names[k] for k in sorted(names, key=lambda x: int(x))]

    imgs = {}
    for split in ("train", "val"):
        for p in (src / "images" / split).glob("*.jpg"):
            imgs[p.stem] = p
    labels = {}
    for split in ("train", "val"):
        for p in (src / "labels" / split).glob("*.txt"):
            labels[p.stem] = p

    groups: dict[str, list[str]] = defaultdict(list)
    for stem in imgs:
        groups[group_of(stem)].append(stem)

    per_group = {g: Counter() for g in groups}
    for g, stems in groups.items():
        for s in stems:
            for line in labels[s].read_text(encoding="utf-8").splitlines():
                if line.strip():
                    per_group[g][int(float(line.split()[0]))] += 1
    totals = Counter()
    for c in per_group.values():
        totals.update(c)
    print("groups:", len(groups), "instances:", dict(totals))

    rng = random.Random(args.seed)
    gs = list(groups)
    rng.shuffle(gs)
    # smallest groups first, so the rare class costs the training set as little as possible
    gs.sort(key=lambda g: sum(per_group[g].values()))

    need = {c: args.per_class * totals[c] for c in totals if totals[c] > 0}
    val_groups, got = [], Counter()
    for g in gs:
        if all(got[c] >= need[c] for c in need) and val_groups:
            break
        if any(got[c] >= need[c] for c in need) and all(per_group[g][c] == 0 for c in need if got[c] < need[c]):
            continue
        # skip groups that would only add classes already satisfied
        if val_groups and all(per_group[g][c] == 0 for c in need if got[c] < need[c]):
            continue
        val_groups.append(g)
        got.update(per_group[g])
    print("val shares after class pass:", {names[c]: round(got[c] / max(totals[c], 1), 2) for c in sorted(totals)})

    # top up frames to the target fraction
    n_total = len(imgs)
    n_val = sum(len(groups[g]) for g in val_groups)
    rest = [g for g in gs if g not in set(val_groups)]
    rng.shuffle(rest)
    for g in rest:
        if n_val / n_total >= args.val_frac:
            break
        val_groups.append(g)
        n_val += len(groups[g])

    val_set = set(val_groups)
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            (out / sub / split).mkdir(parents=True, exist_ok=True)
    for stem, p in imgs.items():
        target = "val" if group_of(stem) in val_set else "train"
        dst = out / "images" / target / p.name
        if dst.resolve() != p.resolve():
            shutil.copy2(p, dst)
            if p.resolve().parent.name != target:
                pass
    for stem, p in labels.items():
        target = "val" if group_of(stem) in val_set else "train"
        dst = out / "labels" / target / p.name
        if dst.resolve() != p.resolve():
            shutil.copy2(p, dst)

    # remove stale copies in the other split when in place
    for split in ("train", "val"):
        for p in list((out / "images" / split).glob("*.jpg")):
            if group_of(p.stem) in val_set and split == "train":
                p.unlink()
        for p in list((out / "labels" / split).glob("*.txt")):
            if group_of(p.stem) in val_set and split == "train":
                p.unlink()
        for p in list((out / "images" / split).glob("*.jpg")):
            if group_of(p.stem) not in val_set and split == "val":
                p.unlink()
        for p in list((out / "labels" / split).glob("*.txt")):
            if group_of(p.stem) not in val_set and split == "val":
                p.unlink()

    # final stats
    for split in ("train", "val"):
        inst = Counter()
        n = 0
        for p in (out / "labels" / split).glob("*.txt"):
            n += 1
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    inst[int(float(line.split()[0]))] += 1
        print(f"{split}: {n} frames, instances " + str({names[c]: inst[c] for c in sorted(inst)}))

    (out / "data.yaml").write_text(
        yaml.safe_dump({"path": str(out.resolve()), "train": "images/train", "val": "images/val",
                        "names": {i: n for i, n in enumerate(names)}}, allow_unicode=True, sort_keys=False),
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
