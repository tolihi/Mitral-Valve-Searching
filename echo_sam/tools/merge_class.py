"""Rebuild a dataset with some classes merged (e.g. mitral_reflection -> mitral_valve).

Reflection instances are visually identical to the mitral valve, so keeping them as their own class
only splits the classifier's evidence across two labels; with 28 instances it cannot be learned and
it drags the mean mAP down. Merging them into mitral_valve matches the original lab convention
("reflections count as mitral_valve").

    python merge_class.py --src ..\\dataset_v3 --dst ..\\dataset_v4 --merge 2:0 --drop 0
    --merge OLD:NEW   remap a class index (repeatable)
    --drop            drop classes this file lists (comma separated, applied after merging)
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path

import yaml


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--merge", action="append", default=[], help="OLD:NEW, repeatable")
    ap.add_argument("--drop", default="", help="comma separated class ids to drop after merging")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    spec = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))
    names = spec["names"]
    names = [names[k] for k in sorted(names, key=lambda x: int(x))]

    remap = {}
    for m in args.merge:
        old, new = (int(v) for v in m.split(":"))
        remap[old] = new
    drop = {int(v) for v in args.drop.split(",") if v.strip()}
    drop |= set(remap.keys())      # the source class of a merge disappears

    # recompute the surviving class list and compact the indices
    keep = [i for i in range(len(names)) if i not in drop]
    final_names = []
    compact = {}
    for i in keep:
        compact[i] = len(final_names)
        final_names.append(names[i])

    if dst.exists():
        shutil.rmtree(dst)
    stats = Counter()
    for split in ("train", "val"):
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img in (src / "images" / split).glob("*.jpg"):
            shutil.copy2(img, dst / "images" / split / img.name)
        for lab in (src / "labels" / split).glob("*.txt"):
            out_lines = []
            for line in lab.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                cls = int(float(parts[0]))
                cls = remap.get(cls, cls)
                if cls in drop or cls not in compact:
                    stats[f"dropped_cls{cls}"] += 1
                    continue
                out_lines.append(f"{compact[cls]} " + " ".join(parts[1:]))
                stats[f"kept_{final_names[compact[cls]]}"] += 1
            (dst / "labels" / split / lab.name).write_text(
                "\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")

    (dst / "data.yaml").write_text(
        yaml.safe_dump({"path": str(dst.resolve()), "train": "images/train", "val": "images/val",
                        "names": {i: n for i, n in enumerate(final_names)}}, allow_unicode=True, sort_keys=False),
        encoding="utf-8")
    print("classes ->", final_names)
    print("instances:", dict(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
