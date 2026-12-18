"""Build a domain-balanced training set: all real frames + an equal number of simulated frames.

dataset_v10 was 74% simulated, which dragged the real-frame accuracy down. Here train = 4,917 real +
4,917 sampled simulated (same count), val stays dataset_v10's (1,669 real + 1,936 sim).

    python build_balanced_dataset.py --v10 ..\\dataset_v10 --images ..\\data\\SR-TEE\\TEE\\simulated_data_frames \
        --out ..\\dataset_v11 --seed 0
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import yaml

NAMES = ["mitral valve", "fossa ovalis", "tricuspid valve"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v10", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    v10 = Path(args.v10)
    out = Path(args.out)
    sim_dir = Path(args.images)
    sim_names = {p.name for p in sim_dir.glob("*.jpg")}

    train = sorted(p.name for p in (v10 / "images" / "train").glob("*.jpg"))
    sim_train = [n for n in train if n in sim_names]
    real_train = [n for n in train if n not in sim_names]

    rng = random.Random(args.seed)
    # sample whole sequences so the simulated part stays coherent
    by_seq = {}
    for n in sim_train:
        seq = n.rsplit(".", 1)[0].rsplit("_", 1)[0]
        by_seq.setdefault(seq, []).append(n)
    seqs = sorted(by_seq)
    rng.shuffle(seqs)
    picked = []
    for s in seqs:
        picked.extend(by_seq[s])
        if len(picked) >= len(real_train):
            break
    picked = picked[: len(real_train)]

    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    n_real = 0
    for p in (v10 / "images" / "train").glob("*.jpg"):
        if p.name in sim_names:
            continue
        shutil.copy2(p, out / "images" / "train" / p.name)
        lp = v10 / "labels" / "train" / f"{p.stem}.txt"
        shutil.copy2(lp, out / "labels" / "train" / lp.name)
        n_real += 1
    for n in picked:
        shutil.copy2(v10 / "images" / "train" / n, out / "images" / "train" / n)
        lp = v10 / "labels" / "train" / f"{Path(n).stem}.txt"
        shutil.copy2(lp, out / "labels" / "train" / lp.name)
    n_val = 0
    for p in (v10 / "images" / "val").glob("*.jpg"):
        shutil.copy2(p, out / "images" / "val" / p.name)
        lp = v10 / "labels" / "val" / f"{p.stem}.txt"
        shutil.copy2(lp, out / "labels" / "val" / lp.name)
        n_val += 1

    (out / "data.yaml").write_text(
        yaml.safe_dump({"path": str(out.resolve()), "train": "images/train", "val": "images/val",
                        "names": {i: n for i, n in enumerate(NAMES)}}, allow_unicode=True, sort_keys=False),
        encoding="utf-8")
    sv = v10 / "sim_val_sequences.json"
    if sv.exists():
        shutil.copy2(sv, out / "sim_val_sequences.json")
    (out / "split_info.json").write_text(json.dumps(
        {"train_real": n_real, "train_sim": len(picked), "val": n_val, "seed": args.seed,
         "sim_sequences_used": len({n.rsplit("_", 1)[0] for n in picked})}, indent=2), encoding="utf-8")
    print(f"train real {n_real} + sim {len(picked)} = {n_real + len(picked)}; val {n_val}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
