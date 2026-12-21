"""Build the ew1218 dataset from CVAT mask annotations.

Input:
  ew1218/tee_dedup/images/*.jpg          2,102 TEE frames (mixed resolution)
  ew1218/tee_dedup/groups.csv            frame -> group (Sxxx)
  ew1218/2k.zip                          CVAT for images 1.1, <mask> RLE shapes (1,630 frames, 1,922 masks)
Output:
  dataset_ew/
    images/{train,val}/*.jpg             (copy)
    labels/{train,val}/*.txt             YOLO-seg polygons (3 classes)
    masks_sem/{train,val}/*.png          semantic label map (0 bg, 1 mitral, 2 fossa, 3 tricuspid)
    data.yaml, split.json, sim_val_sequences.json (compat name for eval scripts)

Classes: mitral valve (reflection merged) / fossa ovalis / tricuspid valve.
Frames not present in the xml are used as negative (empty) frames, as before.
Split: group (from groups.csv) stratified so val gets ~20% frames and ~20% of every class.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

NAMES = ["mitral valve", "fossa ovalis", "tricuspid valve"]
RLE_RE = re.compile(
    r'<mask\s+label="([^"]+)"[^>]*?rle="([^"]+)"[^>]*?left="(\d+)" top="(\d+)" width="(\d+)" height="(\d+)"')
IMG_RE = re.compile(r'<image [^>]*name="([^"]+)"[^>]*width="(\d+)" height="(\d+)"[^>]*>(.*?)</image>', re.S)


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


def decode_mask(rle: str, w: int, h: int):
    counts = [int(x) for x in rle.split(",")]
    arr = np.zeros(w * h, bool)
    pos = 0
    val = False
    for c in counts:
        if val:
            arr[pos:pos + c] = True
        pos += c
        val = not val
    return arr.reshape(h, w)


def mask_to_yolo(mask: np.ndarray, w: int, h: int, min_area: float = 4.0):
    """-> list of polygons (each Nx2 float array, normalized)."""
    polys = []
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            continue
        eps = 0.002 * cv2.arcLength(c, True)
        ap = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(ap) < 3:
            continue
        polys.append(ap / np.array([w, h], np.float32))
    return polys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="ew1218 directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--per-class", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    tex = root / "tee_dedup"
    img_dir = tex / "images"
    groups = {}
    with open(tex / "groups.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            groups[row["name"]] = row["group"]

    # annotations
    with zipfile.ZipFile(root / "2k.zip") as z:
        xml_name = [n for n in z.namelist() if n.endswith(".xml")][0]
        text = z.read(xml_name).decode("utf-8")
    ann = {}
    for m in IMG_RE.finditer(text):
        name, w, h, body = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
        per = {}
        for rm in RLE_RE.finditer(body):
            cls = map_class(rm.group(1))
            if cls is None:
                continue
            l, t, mw, mh = int(rm.group(3)), int(rm.group(4)), int(rm.group(5)), int(rm.group(6))
            crop = decode_mask(rm.group(2), mw, mh)
            full = per.setdefault(cls, np.zeros((h, w), bool))
            full[t:t + mh, l:l + mw] |= crop
        ann[name] = per
    print("annotated frames:", len(ann), "| tee images:", len(list(img_dir.glob("*.jpg"))))

    # per-group class counts (instances)
    group_inst = defaultdict(Counter)
    group_frames = Counter()
    for p in img_dir.glob("*.jpg"):
        g = groups.get(p.name, "NA")
        group_frames[g] += 1
        for cls, mask in ann.get(p.name, {}).items():
            n, _ = cv2.connectedComponents(mask.astype(np.uint8))
            group_inst[g][cls] += max(n - 1, 0)

    totals = Counter()
    for c in group_inst.values():
        totals.update(c)
    print("instances:", {NAMES[c]: totals[c] for c in totals})

    rng = random.Random(args.seed)
    # split by group, stratified over (resolution, class): every source-resolution must appear in val
    from collections import defaultdict as _dd
    import cv2 as _cv2
    group_res = {}
    res_frames = Counter()
    for pth in img_dir.glob("*.jpg"):
        g = groups.get(pth.name, "NA")
        im = _cv2.imread(str(pth))
        if im is None:
            continue
        r = im.shape[1::-1]
        group_res[g] = r
        res_frames[r] += 1
    target_res = {r: args.val_frac * n for r, n in res_frames.items()}
    gs = [g for g in group_frames if g != "NA"]
    rng.shuffle(gs)
    val_groups, val_res = [], Counter()
    for g in gs:
        r = group_res.get(g)
        if r is None:
            continue
        if val_res[r] + group_frames[g] <= target_res[r] * 1.15 and \
                sum(val_res.values()) + group_frames[g] <= args.val_frac * sum(res_frames.values()) * 1.1:
            val_groups.append(g)
            val_res[r] += group_frames[g]
    if not val_groups:
        val_groups = [gs[0]]
    val_set = set(val_groups)
    print("resolution frames:", dict(res_frames))
    print("resolution val:", dict(val_res))
    n_total = sum(group_frames.values())
    n_val = sum(group_frames[g] for g in val_groups)
    rest = [g for g in gs if g not in set(val_groups)]
    rng.shuffle(rest)
    for g in rest:
        if n_val / n_total >= args.val_frac:
            break
        val_groups.append(g)
        n_val += group_frames[g]
    val_set = set(val_groups)
    print("groups:", len(gs), "val groups:", len(val_set), "val frames:", n_val)

    for split in ("train", "val"):
        for sub in ("images", "labels", "masks_sem"):
            (out / sub / split).mkdir(parents=True, exist_ok=True)

    inst = {"train": Counter(), "val": Counter()}
    cnt = Counter()
    for p in sorted(img_dir.glob("*.jpg")):
        split = "val" if groups.get(p.name, "NA") in val_set else "train"
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        shutil.copy2(p, out / "images" / split / p.name)
        per = ann.get(p.name, {})
        sem = np.zeros((h, w), np.uint8)
        lines = []
        for cls in range(3):
            if cls not in per:
                continue
            m = per[cls]
            sem[m] = cls + 1
            for poly in mask_to_yolo(m, w, h):
                lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in poly.reshape(-1)))
                inst[split][NAMES[cls]] += 1
        (out / "labels" / split / f"{p.stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        cv2.imwrite(str(out / "masks_sem" / split / f"{p.stem}.png"), sem)
        cnt[split] += 1

    (out / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(out.resolve()), "train": "images/train", "val": "images/val",
         "names": {i: n for i, n in enumerate(NAMES)}}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    split_info = {"train_frames": cnt["train"], "val_frames": cnt["val"],
                  "val_groups": sorted(val_set), "val_names": sorted(
                      p.name for p in (out / "images" / "val").glob("*.jpg")),
                  "instances": {k: dict(v) for k, v in inst.items()}}
    (out / "split.json").write_text(json.dumps(split_info, ensure_ascii=False, indent=1), encoding="utf-8")
    # eval scripts read `<dataset>/sim_val_sequences.json` to split val into "sim" and "real";
    # this dataset is single-domain, so the list is empty and all val frames count as real
    (out / "sim_val_sequences.json").write_text("[]", encoding="utf-8")
    print("train", cnt["train"], "val", cnt["val"])
    print("train instances:", dict(inst["train"]))
    print("val instances:", dict(inst["val"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
