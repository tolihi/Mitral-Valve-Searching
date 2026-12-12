"""Convert a CVAT export into the YOLO-seg dataset that train_seg.py expects.

Supported inputs (auto-detected):
  * CVAT for images 1.1  (*.xml)          -> <polygon>/<mask> per <image>
  * YOLO 1.1 / Ultralytics export (*.zip) -> labels/**.txt (cls x1 y1 ...) + images
  * COCO 1.0 (annotations/instances_*.json + images)
  * CVAT "Segmentation mask 1.1" (zip of PNG masks) -> converted through polygons

Class names must map onto mitral_valve / fossa_ovalis (case-insensitive, 'mitral valve',
'fossa ovalis', 'MV', 'FO' are all accepted; anything else is counted and dropped).

Group-aware split by case id (a1_05 -> a1, aa10_3 -> aa10) so one sweep stays in one split.

    python from_cvat.py --annot annotations.xml --images D:\\...\\real_cases_data_frames D:\\...\\simulated_data_frames --out ..\\dataset_ft
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np

ROOT = Path(r"D:\APP\CLAW\echo-sam")
# order matters: it becomes the YOLO class index order
CLASS_NAMES = ["mitral valve", "fossa ovalis", "tricuspid valve"]


def map_class(name: str) -> int | None:
    """Label name -> class id (1-based). Reflections count as mitral valve (they are the same structure)."""
    n = re.sub(r"[^a-z]", "", (name or "").lower())
    if "reflection" in n or "mirror" in n:
        return 1
    if "tricuspid" in n:
        return 3
    if "mitral" in n or n in ("mv", "mitralvalve"):
        return 1
    if "fossa" in n or n in ("fo", "fossaovalis", "ovalisfossa"):
        return 2
    return None


def group_of(stem: str) -> str:
    m = re.match(r"^([a-z]+)(\d+)_", stem)
    if m:
        return f"{m.group(1)}{m.group(2)}"
    m = re.match(r"^([a-z]+)_", stem)
    return f"{m.group(1)}" if m else stem.split("_")[0]


def build_index(image_roots: list[Path]) -> dict[str, Path]:
    idx = {}
    for root in image_roots:
        for p in root.rglob("*"):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                idx.setdefault(p.name, p)
    return idx


def poly_areas(points: np.ndarray) -> float:
    return float(cv2.contourArea(points.astype(np.float32)))


# ---------------------------------------------------------------- CVAT XML
def read_cvat_xml(path: Path, images: dict[str, Path]) -> dict[str, list[tuple[int, np.ndarray]]]:
    tree = ET.parse(path)
    root = tree.getroot()
    out: dict[str, list[tuple[int, np.ndarray]]] = defaultdict(list)
    dropped = Counter()
    for im in root.iter("image"):
        name = im.get("name") or ""
        base = Path(name).name
        if base not in images:
            dropped["image_not_found"] += 1
            continue
        # CVAT exports every image of the task; a frame without shapes is a negative sample
        out.setdefault(base, [])
        for shape in im:
            tag = shape.tag.lower()
            label = shape.get("label") or ""
            cid = map_class(label)
            if cid is None:
                dropped[f"class:{label}"] += 1
                continue
            if tag == "polygon":
                pts = np.array([[float(a) for a in p.split(",")] for p in shape.get("points", "").split(";") if p],
                               dtype=np.float32)
                if len(pts) >= 3:
                    out[base].append((cid, pts))
            elif tag == "mask":
                dropped["mask_shape(use polygons)"] += 1
    if dropped:
        print("  跳过：", dict(dropped))
    return out


# ------------------------------------------------ CVAT "Segmentation mask 1.1" (brush)
def _labelmap(z: zipfile.ZipFile) -> dict[tuple[int, int, int], str]:
    """labelmap.txt: '# label:color_rgb:parts:actions' then 'name:R,G,B::'."""
    cand = [n for n in z.namelist() if Path(n).name.lower() == "labelmap.txt"]
    if not cand:
        return {}
    mapping = {}
    for line in z.read(cand[0]).decode("utf-8", "replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(":")
        if len(parts) < 2:
            continue
        name = parts[0].strip()
        try:
            r, g, b = (int(v) for v in parts[1].split(",")[:3])
        except Exception:
            continue
        mapping[(r, g, b)] = name
    return mapping


def read_cvat_mask_zip(path: Path, images: dict[str, Path]) -> dict[str, list[tuple[int, np.ndarray]]]:
    """Brush/painted masks: colour-coded PNGs (SegmentationClass) -> polygons per class."""
    out: dict[str, list[tuple[int, np.ndarray]]] = defaultdict(list)
    with zipfile.ZipFile(path) as z:
        lmap = _labelmap(z)
        entries = [n for n in z.namelist()
                   if n.lower().endswith(".png") and ("segmentationclass" in n.lower()
                                                      or "segmentationobject" in n.lower())]
        for n in entries:
            stem = Path(n).stem
            match = next((v for k, v in images.items() if Path(k).stem == stem), None)
            if match is None:
                continue
            buf = np.frombuffer(z.read(n), np.uint8)
            m = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
            if m is None:
                continue
            if m.ndim == 3:
                rgb = m[:, :, 2::-1]                      # BGRA(BGR) -> RGB
                codes, counts = np.unique(rgb.reshape(-1, 3), axis=0, return_counts=True)
                for code, _ in zip(codes, counts):
                    name = lmap.get(tuple(int(v) for v in code))
                    if name is None:
                        continue
                    cid = map_class(name)
                    if cid is None:
                        continue
                    sel = np.all(rgb == code, axis=2).astype(np.uint8)
                    cnts, _ = cv2.findContours(sel, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    for c in cnts:
                        if cv2.contourArea(c) < 20:
                            continue
                        poly = cv2.approxPolyDP(c, 0.01 * cv2.arcLength(c, True), True).reshape(-1, 2)
                        if len(poly) >= 3:
                            out[match.name].append((cid, poly.astype(np.float32)))
            else:
                # index-encoded mask: value i -> labelmap line i (1-based)
                for val in [v for v in np.unique(m) if v != 0]:
                    name = None
                    idx = int(val)
                    keys = list(lmap.keys())
                    if 0 < idx <= len(keys):
                        name = lmap[keys[idx - 1]]
                    cid = map_class(name) if name else None
                    if cid is None:
                        continue
                    sel = (m == val).astype(np.uint8)
                    cnts, _ = cv2.findContours(sel, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    for c in cnts:
                        if cv2.contourArea(c) < 20:
                            continue
                        poly = cv2.approxPolyDP(c, 0.01 * cv2.arcLength(c, True), True).reshape(-1, 2)
                        if len(poly) >= 3:
                            out[match.name].append((cid, poly.astype(np.float32)))
        if not out:
            print("  注意：这是掩膜导出，如果没解析到，请确认 export 里含 SegmentationClass/ 和 labelmap.txt")
    return out


# ---------------------------------------------------------------- YOLO txt
def read_yolo_zip(path: Path, images: dict[str, Path]) -> dict[str, list[tuple[int, np.ndarray]]]:
    out: dict[str, list[tuple[int, np.ndarray]]] = defaultdict(list)
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        txts = [n for n in names if n.lower().endswith(".txt") and "classes" not in n.lower()]
        for n in txts:
            stem = Path(n).stem
            # find the image by stem
            match = next((v for k, v in images.items() if Path(k).stem == stem), None)
            if match is None:
                continue
            yaml_txt = z.read(n).decode("utf-8", "replace")
            for line in yaml_txt.splitlines():
                parts = line.split()
                if len(parts) < 7:
                    continue
                cls = int(float(parts[0]))
                if cls not in (0, 1):
                    continue
                xy = np.array([float(x) for x in parts[1:]], np.float32).reshape(-1, 2)
                w, h = cv2.imread(str(match)).shape[1::-1] if cv2.imread(str(match)) is not None else (0, 0)
                if w == 0:
                    continue
                out[match.name].append((cls + 1, xy * np.array([w, h], np.float32)))
    return out


# ---------------------------------------------------------------- COCO json
def read_coco(path: Path, images: dict[str, Path]) -> dict[str, list[tuple[int, np.ndarray]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    id2name = {c["id"]: c["name"] for c in data.get("categories", [])}
    id2file = {i["id"]: Path(i["file_name"]).name for i in data.get("images", [])}
    out: dict[str, list[tuple[int, np.ndarray]]] = defaultdict(list)
    dropped = Counter()
    for a in data.get("annotations", []):
        fname = id2file.get(a.get("image_id"))
        if not fname or fname not in images:
            continue
        cid = map_class(id2name.get(a.get("category_id"), ""))
        if cid is None:
            dropped[id2name.get(a.get("category_id"), "?")] += 1
            continue
        segs = a.get("segmentation") or []
        if isinstance(segs, dict):
            continue
        for seg in segs:
            pts = np.array(seg, np.float32).reshape(-1, 2)
            if len(pts) >= 3:
                out[fname].append((cid, pts))
    if dropped:
        print("  跳过类别：", dict(dropped))
    return out


def auto_read(annot: Path, images: dict[str, Path]):
    if annot.is_dir():
        xmls = list(annot.glob("*.xml"))
        jsons = list(annot.glob("**/instances_*.json")) + list(annot.glob("*.json"))
        zips = list(annot.glob("*.zip"))
        if xmls:
            return read_cvat_xml(xmls[0], images)
        if jsons:
            return read_coco(jsons[0], images)
        if zips:
            return read_zip_auto(zips[0], images)
        raise SystemExit(f"{annot} 里没找到 xml/json/zip")
    if annot.suffix.lower() == ".xml":
        return read_cvat_xml(annot, images)
    if annot.suffix.lower() == ".zip":
        return read_zip_auto(annot, images)
    if annot.suffix.lower() == ".json":
        return read_coco(annot, images)
    raise SystemExit(f"不认识的标注格式：{annot}")


def read_zip_auto(path: Path, images: dict[str, Path]):
    """Decide between a YOLO-txt zip and a CVAT mask zip by looking at the archive."""
    with zipfile.ZipFile(path) as z:
        names = [n.lower() for n in z.namelist()]
    if any("labelmap.txt" in n for n in names) or any("segmentationclass" in n for n in names):
        print("  识别为 CVAT 掩膜导出（brush/mask）")
        return read_cvat_mask_zip(path, images)
    print("  识别为 YOLO txt 导出")
    return read_yolo_zip(path, images)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annot", required=True, help="CVAT 导出：xml / zip(YOLO) / json(COCO) / 目录")
    ap.add_argument("--images", nargs="+", required=True, help="一个或多个图片根目录（按文件名匹配）")
    ap.add_argument("--out", default=str(ROOT / "dataset_ft"))
    ap.add_argument("--val-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--empty-frames", nargs="*", default=[], help="显式指定哪些图片是空帧（无目标）")
    args = ap.parse_args()

    image_roots = [Path(p) for p in args.images]
    index = build_index(image_roots)
    print(f"图片池 {len(index)} 张")
    data = auto_read(Path(args.annot), index)

    items = []
    for fname, shapes in data.items():
        items.append({"image": index[fname], "shapes": shapes, "stem": Path(fname).stem,
                      "group": group_of(Path(fname).stem)})
    for e in args.empty_frames:
        p = Path(e)
        if p.name in index:
            items.append({"image": index[p.name], "shapes": [], "stem": p.stem, "group": group_of(p.stem)})
    if not items:
        raise SystemExit("没有解析到任何标注，检查类别名是否包含 mitral/fossa")

    groups = sorted({it["group"] for it in items})
    rng = random.Random(args.seed)
    rng.shuffle(groups)
    n_val = max(1, int(round(len(groups) * args.val_frac))) if len(groups) > 1 else 0
    val_groups = set(groups[:n_val])

    out = Path(args.out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    per_class = Counter()
    n_neg = 0
    for it in items:
        split = "val" if it["group"] in val_groups else "train"
        img = cv2.imread(str(it["image"]))
        h, w = img.shape[:2]
        lines = []
        for cid, pts in it["shapes"]:
            if poly_areas(pts) < 0.0002 * w * h:
                continue
            norm = np.clip(pts / np.array([w, h], np.float32), 0, 1)
            lines.append(f"{cid - 1} " + " ".join(f"{v:.6f}" for v in norm.reshape(-1)))
            per_class[CLASS_NAMES[cid - 1]] += 1
        if not lines:
            n_neg += 1
        shutil.copy2(it["image"], out / "images" / split / f"{it['stem']}.jpg")
        (out / "labels" / split / f"{it['stem']}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    names_block = "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASS_NAMES))
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names_block}", encoding="utf-8")
    print(f"帧 {len(items)}（train {len(items)-sum(1 for i in items if i['group'] in val_groups)} / "
          f"val {sum(1 for i in items if i['group'] in val_groups)}）| 负样本 {n_neg} | 实例 {dict(per_class)}")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
