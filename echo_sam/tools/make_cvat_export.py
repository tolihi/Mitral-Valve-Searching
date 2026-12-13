"""Export a prelabel run as CVAT "for images 1.1" XML, which CVAT imports as annotations directly.

Why XML rather than YOLO-zip: CVAT's YOLO importer expects images and labels together, while the
annotation upload only needs names, sizes and shapes. XML also carries the image width/height, so
CVAT does not have to guess.

    python make_cvat_export.py --run ..\\out_v4_full --out-dir ..\\prelabel_srtee\\cvat --chunk 4000

Writes cvat/<subset>_partNN.xml (each referencing a list of images by file name). Upload them with
CVAT: Task -> Upload annotations -> "CVAT for images 1.1".
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

import cv2
import numpy as np

from fanfilter import fan_mask, keep_component

NAMES = {1: "mitral valve", 2: "fossa ovalis", 3: "mitral reflection", 4: "tricuspid valve"}
# the trained model has 3 classes; reflections were merged into mitral valve
OUT_NAME = {1: "mitral valve", 2: "fossa ovalis", 3: "mitral valve", 4: "tricuspid valve"}


IMG_DIRS = [Path(r"D:\APP\CLAW\echo-sam\data\SR-TEE\TEE\real_cases_data_frames"),
            Path(r"D:\APP\CLAW\echo-sam\data\SR-TEE\TEE\simulated_data_frames")]


def resolve_image(name: str) -> Path | None:
    for d in IMG_DIRS:
        p = d / name
        if p.exists():
            return p
    return None


def frame_context(name: str):
    """(gray, fan) for a frame, or (None, None) if it cannot be loaded."""
    p = resolve_image(name)
    if p is None:
        return None, None
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None, None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray, fan_mask(gray)


def polygon_lines(mask: np.ndarray, min_frac: float = 4e-4, gray=None, fan=None, stats_drop=None):
    """[(class_name, [(x,y), ...])] from a label map, optionally dropping implausible components."""
    out = []
    for val in np.unique(mask):
        if val == 0:
            continue
        name = OUT_NAME.get(int(val))
        if not name:
            continue
        n, lab, stats, _ = cv2.connectedComponentsWithStats((mask == val).astype(np.uint8), 8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] / mask.size < min_frac:
                continue
            comp = (lab == i).astype(np.uint8)
            if gray is not None and fan is not None:
                if not keep_component(comp.astype(bool), gray, fan):
                    if stats_drop is not None:
                        stats_drop["rejected"] = stats_drop.get("rejected", 0) + 1
                    continue
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            c = max(cnts, key=cv2.contourArea)
            poly = cv2.approxPolyDP(c, 0.01 * cv2.arcLength(c, True), True).reshape(-1, 2)
            if len(poly) >= 3:
                out.append((name, poly))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--chunk", type=int, default=4000, help="images per xml file")
    ap.add_argument("--min-conf", type=float, default=0.0, help="skip frames whose best score is below this")
    ap.add_argument("--no-fan-filter", action="store_true", help="keep polygons even outside the fan / on black")
    ap.add_argument("--single", action="store_true",
                    help="one xml for everything (use when all images sit in a single folder)")
    args = ap.parse_args()

    run = Path(args.run)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    recs = []
    for p in sorted((run / "records").glob("*.jsonl")):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                recs.append(json.loads(line))
    print("records:", len(recs))
    args.fan_filter = not args.no_fan_filter
    drop_stats = {}

    by_subset: dict[str, list] = defaultdict(list)
    for r in recs:
        subset = "all" if args.single else ("real" if "/real/" in r["key"] else "sim")
        best = max((d["conf"] for d in r["dets"]), default=0.0)
        if best < args.min_conf:
            continue
        by_subset[subset].append(r)

    label_names = ["mitral valve", "fossa ovalis", "tricuspid valve"]
    total_files = 0
    for subset, items in by_subset.items():
        items.sort(key=lambda r: r["key"])
        for part in range(0, len(items), args.chunk):
            chunk = items[part:part + args.chunk]
            lines = ['<annotations>', '  <version>1.1</version>', '  <meta>', '    <task>',
                     f'      <name>srtee_{subset}_{part // args.chunk + 1:02d}</name>',
                     f'      <size>{len(chunk)}</size>', '      <mode>annotation</mode>',
                     '      <labels>']
            for n in label_names:
                lines += [f'        <label>', f'          <name>{escape(n)}</name>',
                          '          <attributes/>', '        </label>']
            lines += ['      </labels>', '    </task>', '  </meta>']

            shapes = 0
            for idx, r in enumerate(chunk):
                stem = Path(r["key"].split("/", 1)[1].replace("/", "__")).stem
                img_name = Path(r["key"]).name + ".jpg"   # CVAT matches by the real file name
                mpath = run / "masks" / ("srtee" if "srtee" in r["key"] else "echonet") / f"{stem}.png"
                mask = cv2.imdecode(np.fromfile(str(mpath), np.uint8), cv2.IMREAD_UNCHANGED) if mpath.exists() else None
                if mask is None:
                    continue
                h, w = mask.shape[:2]
                gray, fan = frame_context(img_name) if args.fan_filter else (None, None)
                lines.append(f'    <image id="{idx}" name="{escape(img_name)}" width="{w}" height="{h}">')
                for name, poly in polygon_lines(mask, gray=gray, fan=fan, stats_drop=drop_stats):
                    pts = ";".join(f"{int(x)},{int(y)}" for x, y in poly)
                    lines.append(f'      <polygon label="{escape(name)}" points="{pts}" occluded="0"/>')
                    shapes += 1
                lines.append('    </image>')
            lines.append('</annotations>')

            p = out / f"{subset}_part{part // args.chunk + 1:02d}.xml"
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            total_files += 1
            print(f"{p.name}: {len(chunk)} images, {shapes} polygons, {p.stat().st_size / 1048576:.1f} MB")

    print("rejected components (black/outside fan):", drop_stats.get("rejected", 0))
    print(f"done: {total_files} xml files -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
