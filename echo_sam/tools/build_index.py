"""Build a unified frame index for the two new datasets.

Outputs (under echo-sam/index/):
  echonet_videos.csv   video_id, class_folder, rel_path, n_frames, fps, width, height, view, cfd, type
  echonet_frames.csv   frame_id, video_id, class_folder, rel_path, frame_idx, n_frames, view
  srtee_frames.csv     frame_id, subset(real|sim), case_id, seq_id, rel_path, frame_idx, col2, col3, col4
"""

from __future__ import annotations

import csv
import glob
import json
import os
import sys
from pathlib import Path

import cv2
import openpyxl

ROOT = Path(r"D:\APP\CLAW\echo-sam")
DATA = ROOT / "data"
OUT = ROOT / "index"


def read_manifest(path: Path) -> dict[str, dict]:
    """folder manifest.xlsx -> {filename: {view, cfd, type}}"""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb["Sheet1"]
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return {}
    header = [str(c).strip() if c is not None else "" for c in rows[0]]
    out = {}
    for r in rows[1:]:
        if not r or not r[0]:
            continue
        rec = dict(zip([h.lower() for h in header], r))
        out[str(r[0]).strip()] = {
            "view": rec.get("standard imaging plane"),
            "cfd": rec.get("color flow doppler"),
            "type": rec.get("type"),
        }
    return out


def echonet() -> None:
    base = DATA / "EchoNet-TEEView"
    videos, frames = [], []
    for cls_dir in sorted(base.iterdir(), key=lambda p: int(p.name)):
        if not cls_dir.is_dir():
            continue
        manifest = read_manifest(cls_dir / "manifest.xlsx")
        for avi in sorted(cls_dir.glob("*.avi")):
            cap = cv2.VideoCapture(str(avi))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            meta = manifest.get(avi.name, {})
            vid = f"{cls_dir.name}/{avi.stem}"
            videos.append(
                {
                    "video_id": vid,
                    "class_folder": cls_dir.name,
                    "rel_path": str(avi.relative_to(DATA)).replace("\\", "/"),
                    "n_frames": n,
                    "fps": round(float(fps), 2) if fps else "",
                    "width": w,
                    "height": h,
                    "view": meta.get("view") or "",
                    "cfd": meta.get("cfd") or "",
                    "type": meta.get("type") or "",
                }
            )
            frames.append(
                {
                    "video_id": vid,
                    "class_folder": cls_dir.name,
                    "rel_path": videos[-1]["rel_path"],
                    "n_frames": n,
                    "view": meta.get("view") or "",
                }
            )
    with open(OUT / "echonet_videos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(videos[0].keys()))
        w.writeheader()
        w.writerows(videos)
    print(f"echonet: {len(videos)} videos, {sum(v['n_frames'] for v in videos)} frames")


def srtee() -> None:
    base = DATA / "SR-TEE" / "TEE"
    rows = []
    for subset in ("real_cases", "simulated"):
        img_dir = base / f"{subset}_data_frames"
        csv_path = base / f"{subset}_data_frames.csv"
        meta = {}
        with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
            for rec in csv.reader(f):
                if len(rec) >= 2:
                    meta[rec[0].strip()] = rec[1:]
        for p in sorted(img_dir.glob("*.jpg")):
            m = meta.get(p.name, ["", "", ""])
            stem = p.stem
            seq = stem.split("_")[0]
            case = "".join(ch for ch in seq if not ch.isdigit())
            rows.append(
                {
                    "frame_id": f"{subset}/{stem}",
                    "subset": "real" if subset == "real_cases" else "sim",
                    "case_id": case,
                    "seq_id": seq,
                    "frame_idx": stem.split("_")[-1],
                    "rel_path": str(p.relative_to(DATA)).replace("\\", "/"),
                    "col1": m[0] if len(m) > 0 else "",
                    "col2": m[1] if len(m) > 1 else "",
                    "col3": m[2] if len(m) > 2 else "",
                }
            )
    with open(OUT / "srtee_frames.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    from collections import Counter

    c = Counter(r["subset"] for r in rows)
    seqs = Counter((r["subset"], r["seq_id"]) for r in rows)
    print(f"srtee: {dict(c)}; sequences={len(seqs)}")
    print(f"  real seqs={len([1 for k in seqs if k[0]=='real'])} sim seqs={len([1 for k in seqs if k[0]=='sim'])}")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    echonet()
    srtee()
    return 0


if __name__ == "__main__":
    sys.exit(main())
