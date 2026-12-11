"""Turn out_annot (label maps + records.csv) into a YOLO-seg dataset.

Input : out_annot/masks/<stem>.png   label maps, 0=bg 1=mitral_valve 2=fossa_ovalis 3=other
        out_annot/records.csv        image path, classes, detail
Output: <out>/images/{train,val}, <out>/labels/{train,val}, <out>/data.yaml, <out>/summary.md

Details that matter:
* instances come from connected components of each class mask, polygonised with approxPolyDP;
* class 3 ("other") is counted but NOT written, since the detector has only two classes;
* the split is GROUP-aware (by case / sequence / video), because frames of one sweep are highly
  correlated and a random split would report optimistic numbers (same lesson as dataset_tee_group);
* frames annotated as "no target" become background images with empty label files.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(r"D:\APP\CLAW\echo-sam")
CLASS_NAMES = ["mitral_valve", "fossa_ovalis"]


def group_of(stem: str) -> str:
    """Case / sequence / video id, used to keep one sweep inside one split."""
    m = re.match(r"^([a-z]+)(\d+)_", stem)          # a1_05 -> a1 ; aa10_3 -> aa10
    if m:
        return f"{m.group(1)}{m.group(2)}"
    m = re.match(r"^([a-z]+)_", stem)
    if m:
        return m.group(1)
    return stem.split("_")[0]


def polygons_from_mask(mask: np.ndarray, min_frac: float = 0.0005, max_polys: int = 8) -> list[np.ndarray]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    total = mask.size
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] / total < min_frac:
            continue
        comp = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        eps = 0.01 * cv2.arcLength(c, True)
        poly = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(poly) >= 3:
            out.append(poly)
    out.sort(key=lambda p: -cv2.contourArea(p.astype(np.float32)))
    return out[:max_polys]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annot", default=str(ROOT / "out_annot"))
    ap.add_argument("--out", default=str(ROOT / "dataset_ft"))
    ap.add_argument("--val-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-area-frac", type=float, default=0.0005)
    ap.add_argument("--copy-mode", choices=["copy", "hardlink"], default="copy")
    args = ap.parse_args()

    annot = Path(args.annot)
    out = Path(args.out)
    rec = annot / "records.csv"
    if not rec.exists():
        raise SystemExit(f"没有 {rec}，先标注几张")

    rows = {}
    with open(rec, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows[r["image"]] = r            # later rows win

    items = []
    skipped = Counter()
    for img_path, r in rows.items():
        p = Path(img_path)
        if not p.exists():
            skipped["missing_image"] += 1
            continue
        mask_path = annot / "masks" / f"{p.stem}.png"
        if not mask_path.exists():
            skipped["missing_mask"] += 1
            continue
        mask = cv2.imdecode(np.fromfile(str(mask_path), np.uint8), cv2.IMREAD_UNCHANGED)
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        if mask is None or img is None:
            skipped["unreadable"] += 1
            continue
        if mask.shape[:2] != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        items.append({"image": p, "mask": mask, "stem": p.stem, "group": group_of(p.stem)})

    if not items:
        raise SystemExit("一条有效标注都没有")

    # group-aware split
    groups = sorted({it["group"] for it in items})
    rng = random.Random(args.seed)
    rng.shuffle(groups)
    n_val = max(1, int(round(len(groups) * args.val_frac))) if len(groups) > 1 else 0
    val_groups = set(groups[:n_val])
    for it in items:
        it["split"] = "val" if it["group"] in val_groups else "train"

    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = defaultdict(int)
    per_class = Counter()
    for it in items:
        h, w = it["mask"].shape[:2]
        lines = []
        for cls_id in (1, 2):
            for poly in polygons_from_mask(it["mask"] == cls_id, args.min_area_frac):
                norm = poly.astype(np.float32) / np.array([w, h], np.float32)
                norm = np.clip(norm, 0.0, 1.0)
                coords = " ".join(f"{x:.6f}" for x in norm.reshape(-1))
                lines.append(f"{cls_id - 1} {coords}")
                per_class[CLASS_NAMES[cls_id - 1]] += 1
        other = int((it["mask"] == 3).sum())
        if other:
            stats["frames_with_other"] += 1
        if not lines:
            stats["negatives"] += 1

        name = it["stem"]
        dst_img = out / "images" / it["split"] / f"{name}.jpg"
        if args.copy_mode == "hardlink":
            try:
                if dst_img.exists():
                    dst_img.unlink()
                dst_img.hardlink_to(it["image"])
            except Exception:
                shutil.copy2(it["image"], dst_img)
        else:
            shutil.copy2(it["image"], dst_img)
        (out / "labels" / it["split"] / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        stats[f"{it['split']}_images"] += 1

    (out / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(out.resolve()),
                "train": "images/train",
                "val": "images/val",
                "names": {i: n for i, n in enumerate(CLASS_NAMES)},
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    lines = [
        "# 微调数据集",
        "",
        f"- 有效帧：{len(items)}（train {stats['train_images']} / val {stats['val_images']}）",
        f"- 分组划分：{len(groups)} 组，val 组 {sorted(val_groups) if val_groups else '（组太少，未留验证集）'}",
        f"- 负样本（无目标帧）：{stats['negatives']}",
        f"- 含 other 类的帧：{stats['frames_with_other']}（不计入训练标签）",
        f"- 实例数：mitral_valve {per_class['mitral_valve']}，fossa_ovalis {per_class['fossa_ovalis']}",
        f"- 跳过：{dict(skipped) if skipped else '无'}",
        "",
        f"训练：`python D:\\APP\\CLAW\\echo-relation-seg\\train_seg.py --data \"{out}\" --imgsz 1024 --batch 8 --epochs 60 --device 0`",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
