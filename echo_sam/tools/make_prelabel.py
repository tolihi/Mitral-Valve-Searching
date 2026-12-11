"""Turn a full inference run into a review package (auto-annotation to be checked by a human).

Outputs, under --out-dir:
  labels/<subset>/*.txt   YOLO-seg labels (class + normalised polygon), empty file = nothing found
  review.csv              one row per frame, sorted by lowest confidence first (triage order)
  summary.md              how many frames/instances, per class, and how many need a look
  cvat_labels.zip         labels + obj.names + train.txt, for CVAT "upload annotations (YOLO)"
  sheets/*.jpg            contact sheets of the least confident frames

Class mapping (mask value -> YOLO index): 1 mitral_valve -> 0, 2 fossa_ovalis -> 1,
3 mitral_reflection -> 0 (merged), 4 tricuspid_valve -> 2.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

NAMES = ["mitral valve", "fossa ovalis", "tricuspid valve"]
VAL2IDX = {1: 0, 2: 1, 3: 0, 4: 2}
OUT_NAMES = {1: "mitral valve", 2: "fossa ovalis", 3: "mitral reflection", 4: "tricuspid valve"}


def polygons(mask: np.ndarray, min_frac: float = 4e-4, max_polys: int = 8):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] / mask.size < min_frac:
            continue
        comp = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        poly = cv2.approxPolyDP(c, 0.01 * cv2.arcLength(c, True), True).reshape(-1, 2)
        if len(poly) >= 3:
            out.append(poly)
    out.sort(key=lambda p: -cv2.contourArea(p.astype(np.float32)))
    return out[:max_polys]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="inference output dir (records/, masks/)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--low-conf", type=float, default=0.45, help="frames whose best score is below this need review")
    ap.add_argument("--sheets", type=int, default=4, help="how many contact sheets to build")
    ap.add_argument("--per-sheet", type=int, default=25)
    args = ap.parse_args()

    run = Path(args.run)
    out = Path(args.out_dir)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    (out / "sheets").mkdir(parents=True, exist_ok=True)

    recs = []
    for p in sorted((run / "records").glob("*.jsonl")):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                recs.append(json.loads(line))
    print("frames:", len(recs))

    rows = []
    per_class = Counter()
    frames_with = Counter()
    n_empty = 0
    for r in recs:
        key = r["key"]
        subset = "real" if "/real/" in key else "sim"
        stem = key.split("/", 1)[1].replace("/", "__")
        mask_path = run / "masks" / ("srtee" if "srtee" in key else "echonet") / f"{stem}.png"
        mask = cv2.imdecode(np.fromfile(str(mask_path), np.uint8), cv2.IMREAD_UNCHANGED) if mask_path.exists() else None
        lines = []
        if mask is not None and mask.any():
            h, w = mask.shape[:2]
            for val in np.unique(mask):
                if val == 0:
                    continue
                idx = VAL2IDX.get(int(val))
                if idx is None:
                    continue
                for poly in polygons(mask == val):
                    norm = np.clip(poly.astype(np.float32) / np.array([w, h], np.float32), 0, 1)
                    lines.append(f"{idx} " + " ".join(f"{v:.6f}" for v in norm.reshape(-1)))
                    per_class[NAMES[idx]] += 1
        if not lines:
            n_empty += 1
        else:
            for c in {int(l.split()[0]) for l in lines}:
                frames_with[NAMES[c]] += 1

        (out / "labels" / subset).mkdir(parents=True, exist_ok=True)
        (out / "labels" / subset / f"{Path(stem).stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        best = max((d["conf"] for d in r["dets"]), default=0.0)
        rows.append({
            "frame": key, "subset": subset, "n_det": r["n_det"],
            "classes": "|".join(OUT_NAMES.get(d["cls"], "?") for d in r["dets"]),
            "best_conf": round(best, 3),
            "hint": (r.get("relation_hint") or {}).get("to", ""),
            "needs_review": int(best < args.low_conf or r["n_det"] == 0),
        })

    rows.sort(key=lambda x: (x["best_conf"], x["frame"]))
    with open(out / "review.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    review_n = sum(r["needs_review"] for r in rows)
    summary = [
        "# 自动预标注（待人工检查）", "",
        f"- 帧数：{len(rows)}（real {sum(1 for r in rows if r['subset']=='real')} / "
        f"sim {sum(1 for r in rows if r['subset']=='sim')}）",
        f"- 有检出：{len(rows) - n_empty}，无检出：{n_empty}",
        f"- 需要重点看（最优置信度 < {args.low_conf} 或空帧）：**{review_n}**",
        f"- 实例数：{dict(per_class)}",
        f"- 出现该类别的帧数：{dict(frames_with)}", "",
        "检查顺序建议：`review.csv` 已按 `best_conf` 升序排列，从最不确定的帧开始看；",
        "`sheets/` 里放了最低置信度的前几张拼图，可以快速扫一眼。",
    ]
    (out / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary[:6]))

    # CVAT / Ultralytics-YOLO style label archive (labels only; images stay with the user)
    zpath = out / "cvat_labels.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("obj.names", "\n".join(NAMES) + "\n")
        z.writestr("classes.txt", "\n".join(NAMES) + "\n")
        z.writestr("data.yaml", yaml.safe_dump({"names": {i: n for i, n in enumerate(NAMES)}}, allow_unicode=True))
        train_list = []
        for r in rows:
            subset = r["subset"]
            stem = Path(r["frame"].split("/", 1)[1].replace("/", "__")).stem
            src = out / "labels" / subset / f"{stem}.txt"
            if src.exists():
                z.write(src, f"obj_train_data/{stem}.txt")
                train_list.append(f"{stem}.jpg")
        z.writestr("train.txt", "\n".join(train_list) + "\n")
    print("labels zip ->", zpath, f"({zpath.stat().st_size / 1048576:.1f} MB)")

    # contact sheets of the least confident frames
    if args.sheets:
        overlay_dir = run / "overlays" / ("srtee" if (run / "overlays" / "srtee").exists() else "echonet")
        picks = [r for r in rows if r["n_det"] > 0][: args.sheets * args.per_sheet]
        for si in range(args.sheets):
            chunk = picks[si * args.per_sheet:(si + 1) * args.per_sheet]
            if not chunk:
                break
            tiles = []
            for r in chunk:
                stem = Path(r["frame"].split("/", 1)[1].replace("/", "__")).stem
                p = overlay_dir / f"{stem}.jpg"
                im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR) if p.exists() else None
                if im is None:
                    continue
                im = cv2.resize(im, (340, int(im.shape[0] * 340 / im.shape[1])), interpolation=cv2.INTER_AREA)
                tiles.append(im)
            if not tiles:
                continue
            th, tw = tiles[0].shape[:2]
            tiles = [cv2.resize(t, (tw, th)) for t in tiles]
            cols = 5
            rows_n = math.ceil(len(tiles) / cols)
            canvas = np.zeros((rows_n * th, cols * tw, 3), np.uint8)
            for i, t in enumerate(tiles):
                r_, c_ = divmod(i, cols)
                canvas[r_ * th:r_ * th + th, c_ * tw:c_ * tw + tw] = t
            cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 82])[1].tofile(
                str(out / "sheets" / f"lowconf_{si+1:02d}.jpg"))
        print("sheets ->", out / "sheets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
