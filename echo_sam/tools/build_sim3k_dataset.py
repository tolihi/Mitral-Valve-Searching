"""Build dataset_v7 = dataset_v6 (old + new real annotations) + the first 3000 simulated frames.

Source of sim annotations: a CVAT xml exported from the simulation task after the user corrected the
first 3000 frames. We use ONLY those first 3000 as training labels; everything after is untouched
(it will be the model's output, to be reviewed later).

The val split stays dataset_v6's (real frames): all 3000 corrected sim frames are used for training,
so there is no independent sim validation set.

    python build_sim3k_dataset.py --xml ..\\_annot_sim3k\\annotations.xml --base ..\\dataset_v6 \
        --images ..\\data\\SR-TEE\\TEE\\simulated_data_frames --out ..\\dataset_v7 --n 3000
"""

from __future__ import annotations

import argparse
import re
import shutil
from collections import Counter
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
    ap.add_argument("--n", type=int, default=3000)
    args = ap.parse_args()

    text = Path(args.xml).read_text(encoding="utf-8")
    blocks = re.findall(r'<image [^>]*name="([^"]+)"[^>]*width="(\d+)" height="(\d+)"[^>]*>(.*?)</image>',
                        text, flags=re.S)
    print("xml frames:", len(blocks))
    use = blocks[: args.n]
    print("using first", len(use), "-> last", use[-1][0])

    base, out, imgdir = Path(args.base), Path(args.out), Path(args.images)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    # copy the base dataset as-is
    n_base = Counter()
    for split in ("train", "val"):
        for p in (base / "images" / split).glob("*.jpg"):
            shutil.copy2(p, out / "images" / split / p.name)
            n_base[split] += 1
        for p in (base / "labels" / split).glob("*.txt"):
            shutil.copy2(p, out / "labels" / split / p.name)

    # add the sim frames to train
    inst = Counter()
    n_sim = 0
    for name, w, h, body in use:
        base_name = Path(name).name
        src = imgdir / base_name
        if not src.exists():
            continue
        shutil.copy2(src, out / "images" / "train" / base_name)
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
            inst[NAMES[cls]] += 1
        (out / "labels" / "train" / f"{Path(base_name).stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        n_sim += 1

    (out / "data.yaml").write_text(
        yaml.safe_dump({"path": str(out.resolve()), "train": "images/train", "val": "images/val",
                        "names": {i: n for i, n in enumerate(NAMES)}}, allow_unicode=True, sort_keys=False),
        encoding="utf-8")
    print(f"base train {n_base['train']} / val {n_base['val']}; added sim {n_sim} to train")
    print("sim instances:", dict(inst))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
