"""Build dataset_v10 = dataset_v6 (real) + ALL simulated frames (simulateFull.xml).

The simulated sequences (368 sweeps of 44 frames) are group-split: ~12% of the sequences go to val
(and are never used for training), the rest is appended to train. Real split stays dataset_v6's.

    python build_simfull_dataset.py --xml ..\\_annot_simfull\\annotations.xml --base ..\\dataset_v6 \
        --images ..\\data\\SR-TEE\\TEE\\simulated_data_frames --out ..\\dataset_v10
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

NAMES = ["mitral valve", "fossa ovalis", "tricuspid valve"]


def map_class(name: str) -> int | None:
    n = re.sub(r"[^a-z]", "", name.lower())
    if "reflection" in n or "mirror" in n:
        return 0
    if "tricuspid" in n:
        return 2
    if "mitral" in n:
        return 0
    if "fossa" in n:
        return 1
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-frac", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    text = Path(args.xml).read_text(encoding="utf-8")
    blocks = re.findall(r'<image [^>]*name="([^"]+)"[^>]*width="(\d+)" height="(\d+)"[^>]*>(.*?)</image>',
                        text, flags=re.S)
    print("xml frames:", len(blocks))

    base, out, imgdir = Path(args.base), Path(args.out), Path(args.images)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    n_base = Counter()
    for split in ("train", "val"):
        for p in (base / "images" / split).glob("*.jpg"):
            shutil.copy2(p, out / "images" / split / p.name)
            n_base[split] += 1
        for p in (base / "labels" / split).glob("*.txt"):
            shutil.copy2(p, out / "labels" / split / p.name)

    def seq(name: str) -> str:
        return Path(name).stem.rsplit("_", 1)[0]

    seqs = sorted({seq(n) for n, _, _, _ in blocks})
    rng = random.Random(args.seed)
    rng.shuffle(seqs)
    n_val = max(1, int(round(len(seqs) * args.val_frac)))
    val_seqs = set(seqs[:n_val])
    print(f"sim sequences: {len(seqs)}, val {n_val}: {sorted(val_seqs)[:6]}...")

    inst = {"train": Counter(), "val": Counter()}
    cnt = {"train": 0, "val": 0}
    empty = {"train": 0, "val": 0}
    for name, w, h, body in blocks:
        base_name = Path(name).name
        src = imgdir / base_name
        if not src.exists():
            continue
        split = "val" if seq(name) in val_seqs else "train"
        shutil.copy2(src, out / "images" / split / base_name)
        lines = []
        for lm in re.finditer(r'<polygon\b[^>]*label="([^"]+)"[^>]*points="([^"]+)"', body):
            cls = map_class(lm.group(1))
            if cls is None:
                continue
            pts = np.array([[float(v) for v in p.split(",")] for p in lm.group(2).split(";")], np.float32)
            if len(pts) < 3:
                continue
            norm = np.clip(pts / np.array([w, h], np.float32), 0, 1)
            lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in norm.reshape(-1)))
            inst[split][NAMES[cls]] += 1
        if not lines:
            empty[split] += 1
        (out / "labels" / split / f"{Path(base_name).stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        cnt[split] += 1

    (out / "data.yaml").write_text(
        yaml.safe_dump({"path": str(out.resolve()), "train": "images/train", "val": "images/val",
                        "names": {i: n for i, n in enumerate(NAMES)}}, allow_unicode=True, sort_keys=False),
        encoding="utf-8")
    (out / "sim_val_sequences.json").write_text(json.dumps(sorted(val_seqs)), encoding="utf-8")
    print(f"base train {n_base['train']} / val {n_base['val']}; sim train {cnt['train']} / val {cnt['val']}")
    print("sim train instances:", dict(inst["train"]), "empty", empty["train"])
    print("sim val instances:", dict(inst["val"]), "empty", empty["val"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
