"""Build a training set from a YOLO-seg export (labels only) + an image folder.

The export may ship without images (as annotation.zip does): labels/train/*.txt + train.txt.
This resolves each label to its image by filename, keeps ONLY annotated images, and writes a
group-aware split (frames are sequential from the same sweeps, so blocks of frames form groups).

    python build_from_export.py --labels ..\_annot_in\labels\train \
        --images ..\..\echo-relation-seg\dataset_tee\images\train ..\..\echo-relation-seg\dataset_tee\images\val \
        --out ..\dataset_ann4 --names "mitral valve,fossa ovalis,mitral reflection,tricuspid valve"

Output: images/{train,val}, labels/{train,val}, data.yaml, summary.md
"""

from __future__ import annotations

import argparse
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import yaml


def group_of(stem: str, block: int) -> str:
    m = re.match(r"^(\d+)$", stem)
    if m:
        return f"b{int(m.group(1)) // block:03d}"
    m = re.match(r"^([a-z]+)(\d+)_", stem)
    if m:
        return f"{m.group(1)}{m.group(2)}"
    return stem.split("_")[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True,
                    help="一个或多个 labels 目录；同名标签以后面的为准（便于分批合并）")
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--export-yaml", default="", help="导出包里的 data.yaml，用它的类别名")
    ap.add_argument("--names", default="mitral valve,fossa ovalis,mitral reflection,tricuspid valve")
    ap.add_argument("--val-frac", type=float, default=0.25)
    ap.add_argument("--group-block", type=int, default=30, help="连续多少帧算一个扫查段（仅对纯数字文件名）")
    ap.add_argument("--include-unlabeled", action="store_true",
                    help="图片池里没有标签文件的帧，当作空帧（背景）加入训练")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.export_yaml and Path(args.export_yaml).exists():
        spec = yaml.safe_load(Path(args.export_yaml).read_text(encoding="utf-8")) or {}
        ns = spec.get("names") or {}
        names = [ns[k] for k in sorted(ns, key=lambda x: int(x))] if isinstance(ns, dict) else list(ns)
    else:
        names = [n.strip() for n in args.names.split(",") if n.strip()]
    print("类别：", names)

    img_index = {}
    for root in args.images:
        for p in Path(root).rglob("*.jpg"):
            img_index.setdefault(p.stem, p)

    items = []
    missing = 0
    seen = {}
    for lab_dir in args.labels:                      # later dirs override earlier ones
        for lp in sorted(Path(lab_dir).glob("*.txt")):
            seen[lp.stem] = lp
    for stem, lp in sorted(seen.items()):
        img = img_index.get(stem)
        if img is None:
            missing += 1
            continue
        lines = [l for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()]
        items.append({"stem": stem, "image": img, "label": lp, "lines": lines,
                      "group": group_of(stem, args.group_block)})
    if not items:
        raise SystemExit("没有匹配到任何图片，检查 --labels / --images")
    print(f"标注 {len(items)} 帧，缺图 {missing}")

    n_bg = 0
    if args.include_unlabeled:
        labeled = {it["stem"] for it in items}
        for stem, img in sorted(img_index.items()):
            if stem in labeled:
                continue
            items.append({"stem": stem, "image": img, "label": None, "lines": [],
                          "group": group_of(stem, args.group_block)})
            n_bg += 1
        print(f"未标注帧当作空帧（背景）：{n_bg} 帧；合计 {len(items)} 帧")

    groups = sorted({it["group"] for it in items})
    rng = random.Random(args.seed)
    rng.shuffle(groups)
    n_val = max(1, int(round(len(groups) * args.val_frac)))
    val_groups = set(groups[:n_val])

    out = Path(args.out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    per_class = Counter()
    split_count = Counter()
    for it in items:
        split = "val" if it["group"] in val_groups else "train"
        split_count[split] += 1
        shutil.copy2(it["image"], out / "images" / split / f"{it['stem']}.jpg")
        (out / "labels" / split / f"{it['stem']}.txt").write_text(
            "\n".join(it["lines"]) + ("\n" if it["lines"] else ""), encoding="utf-8")
        for l in it["lines"]:
            per_class[int(float(l.split()[0]))] += 1

    (out / "data.yaml").write_text(
        yaml.safe_dump({"path": str(out.resolve()), "train": "images/train", "val": "images/val",
                        "names": {i: n for i, n in enumerate(names)}}, allow_unicode=True, sort_keys=False),
        encoding="utf-8")
    print(f"train {split_count['train']} / val {split_count['val']}（{len(groups)} 组，val 组 "
          f"{sorted(val_groups)[:6]}{'...' if len(val_groups) > 6 else ''}）")
    print("实例：" + ", ".join(f"{names[c] if c < len(names) else c}={n}" for c, n in sorted(per_class.items())))
    (out / "summary.md").write_text(
        f"# 标注数据集\n\n- 帧数：{len(items)}（train {split_count['train']} / val {split_count['val']}）\n"
        f"- 分组：按连续 {args.group_block} 帧切段，共 {len(groups)} 组\n"
        f"- 类别：{names}\n- 实例：{dict(per_class)}\n",
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
