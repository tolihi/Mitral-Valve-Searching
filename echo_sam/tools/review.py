"""Build review contact sheets and a summary table from run_seg.py output.

    python review.py sheets  --out D:\APP\CLAW\echo-sam\out --sheet-dir ... --per-sheet 25
    python review.py summary --out ... --csv ... --md ...

Contact sheets are grouped so a human can judge quickly:
  srtee/real  , srtee/sim  (by case id),  echonet (by view label).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


def imread(path: Path):
    try:
        return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


def load_records(out: Path) -> list[dict]:
    recs = []
    for p in sorted((out / "records").glob("*.jsonl")):
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def records_from_overlays(out: Path) -> list[dict]:
    """Fallback index built from overlay filenames, so sheets can be made while the run is going.

    Overlay stems look like ``0__000_f0177`` (echonet class 0, video 000, frame 177) or
    ``real__a1_05`` / ``sim__aa10_3`` (srtee). Records only carry the view labels; without them
    EchoNet is grouped by class folder instead.
    """
    recs = []
    for ds, sub in (("echonet", "echonet"), ("srtee", "srtee")):
        d = out / "overlays" / sub
        if not d.exists():
            continue
        for p in d.glob("*.jpg"):
            stem = p.stem
            if ds == "echonet":
                cls, rest = stem.split("__", 1)
                recs.append({"key": f"echonet/{cls}/{rest}", "dataset": ds, "view": f"class {cls}",
                             "n_cand": -1, "cands": []})
            else:
                subset = stem.split("__", 1)[0]
                recs.append({"key": f"srtee/{subset}/{stem}", "dataset": ds, "view": subset,
                             "n_cand": -1, "cands": []})
    return recs


def group_key(rec: dict) -> str:
    key = rec["key"]
    parts = key.split("/")
    if parts[0] == "echonet":
        view = (rec.get("view") or "unlabelled").strip() or "unlabelled"
        return f"echonet :: {view}"
    return f"srtee :: {parts[1]}"


def tile(img: np.ndarray, w: int = 340) -> np.ndarray:
    h = int(img.shape[0] * w / img.shape[1])
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def make_sheets(args) -> None:
    out = Path(args.out)
    recs = load_records(out)
    if not recs:
        print("no records yet - grouping by overlay filename")
        recs = records_from_overlays(out)
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        groups[group_key(r)].append(r)

    sheet_dir = Path(args.sheet_dir)
    sheet_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for gname, items in sorted(groups.items()):
        ds = "echonet" if gname.startswith("echonet") else "srtee"
        items = sorted(items, key=lambda r: r["key"])
        n = min(args.max_per_group, len(items))
        sel = [items[int(round(x))] for x in np.linspace(0, len(items) - 1, n)] if n else []
        per_sheet = args.per_sheet
        cols = args.cols
        for si in range(math.ceil(len(sel) / per_sheet)):
            chunk = sel[si * per_sheet : (si + 1) * per_sheet]
            imgs = []
            for r in chunk:
                stem = r["key"].split("/", 1)[1].replace("/", "__")
                p = out / "overlays" / ds / f"{stem}.jpg"
                im = imread(p)
                imgs.append(tile(im) if im is not None else np.zeros((220, 340, 3), np.uint8))
            if not imgs:
                continue
            th, tw = imgs[0].shape[:2]
            imgs = [cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA) for im in imgs]
            rows = math.ceil(len(imgs) / cols)
            canvas = np.zeros((rows * th, cols * tw, 3), np.uint8)
            for i, im in enumerate(imgs):
                r_, c_ = divmod(i, cols)
                canvas[r_ * th : r_ * th + th, c_ * tw : c_ * tw + tw] = im
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in gname)
            name = f"{safe}__{si + 1:03d}.jpg"
            ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok:
                buf.tofile(str(sheet_dir / name))
                manifest.append({"sheet": name, "group": gname, "n": len(imgs)})
        print(f"{gname}: {len(items)} frames -> {math.ceil(len(sel) / per_sheet)} sheet(s)")
    with open(sheet_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def make_summary(args) -> None:
    out = Path(args.out)
    recs = load_records(out)
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        groups[group_key(r)].append(r)

    rows = []
    for gname, items in sorted(groups.items()):
        n = len(items)
        ncand = [r["n_cand"] for r in items]
        empty = sum(1 for c in ncand if c == 0)
        scores, areas = [], []
        for r in items:
            for c in r["cands"]:
                scores.append(c["score"])
                areas.append(c["area_pct"])
        t = [r.get("t_frame", 0) for r in items]
        rows.append(
            {
                "group": gname,
                "frames": n,
                "no_candidate_pct": round(100 * empty / n, 1) if n else 0,
                "mean_cands": round(float(np.mean(ncand)), 2) if n else 0,
                "median_best_score": round(float(np.median([max([c["score"] for c in r["cands"]], default=0) for r in items])), 3) if n else 0,
                "median_area_pct": round(float(np.median(areas)), 2) if areas else 0,
                "sec_per_frame": round(float(np.mean(t)), 2) if t else 0,
            }
        )
    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        import csv as _csv

        w = _csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    if args.md:
        lines = ["| group | frames | no-candidate % | mean #cands | median best score | median area % | s/frame |",
                 "| --- | --- | --- | --- | --- | --- | --- |"]
        for r in rows:
            lines.append(
                f"| {r['group']} | {r['frames']} | {r['no_candidate_pct']} | {r['mean_cands']} | "
                f"{r['median_best_score']} | {r['median_area_pct']} | {r['sec_per_frame']} |"
            )
        Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sheets")
    s.add_argument("--out", required=True)
    s.add_argument("--sheet-dir", required=True)
    s.add_argument("--per-sheet", type=int, default=25)
    s.add_argument("--cols", type=int, default=5)
    s.add_argument("--max-per-group", type=int, default=50)

    m = sub.add_parser("summary")
    m.add_argument("--out", required=True)
    m.add_argument("--csv", required=True)
    m.add_argument("--md", default="")

    args = ap.parse_args()
    if args.cmd == "sheets":
        make_sheets(args)
    else:
        make_summary(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
