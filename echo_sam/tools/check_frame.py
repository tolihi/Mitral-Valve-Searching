"""Check one frame from three angles: image size, our mask bbox, and the polygon in the CVAT xml.

Use it when a polygon looks misplaced in CVAT - it tells you whether the export is wrong or the import
mismatched the image.

    python check_frame.py a1_05
    python check_frame.py --all --limit 20        # list the 20 largest masks with their bboxes
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

E = Path(r"D:\APP\CLAW\echo-sam")
RUN = E / "out_v4_full"
XML = E / "prelabel_srtee" / "cvat_all" / "all_part01.xml"
DIRS = [E / "data" / "SR-TEE" / "TEE" / "real_cases_data_frames",
        E / "data" / "SR-TEE" / "TEE" / "simulated_data_frames"]


def find_image(name: str) -> Path | None:
    for d in DIRS:
        p = d / name
        if p.exists():
            return p
    return None


def xml_polys(name: str):
    text = XML.read_text(encoding="utf-8")
    m = re.search(r'<image [^>]*name="' + re.escape(name) + r'" width="(\d+)" height="(\d+)">(.*?)</image>',
                  text, flags=re.S)
    if not m:
        return None
    w, h, body = int(m.group(1)), int(m.group(2)), m.group(3)
    out = []
    for pm in re.finditer(r'<polygon label="([^"]+)" points="([^"]+)"', body):
        pts = np.array([[float(v) for v in p.split(",")] for p in pm.group(2).split(";")], np.float32)
        out.append((pm.group(1), pts))
    return w, h, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", help="image name, e.g. a1_05.jpg or a1_05")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()

    if args.name:
        name = args.name if args.name.endswith(".jpg") else args.name + ".jpg"
        img_path = find_image(name)
        print("image on disk:", img_path, "size:", end=" ")
        if img_path:
            im = cv2.imread(str(img_path))
            print(im.shape[1::-1])
        else:
            print("NOT FOUND")
        stem = None
        for line in open(RUN / "records" / "srtee.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if Path(r["key"]).name + ".jpg" == name:
                stem = Path(r["key"].split("/", 1)[1].replace("/", "__")).stem
                print("record:", r["key"], "dets:", [(d["cls"], d["conf"], d["area_pct"]) for d in r["dets"]])
                break
        if stem:
            m = cv2.imdecode(np.fromfile(str(RUN / "masks" / "srtee" / f"{stem}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
            if m is not None and m.any():
                ys, xs = np.nonzero(m)
                print("mask bbox:", [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], "of", m.shape[1::-1])
        xp = xml_polys(name)
        if xp:
            w, h, polys = xp
            print(f"xml says {w}x{h}, {len(polys)} polygons")
            for label, pts in polys[:4]:
                print(f"   {label:16s} bbox {pts[:,0].min():.0f},{pts[:,1].min():.0f} - "
                      f"{pts[:,0].max():.0f},{pts[:,1].max():.0f}")
        else:
            print("not present in xml")
        return 0

    # --all: biggest masks, to eyeball whether sizes look sane
    rows = []
    for line in open(RUN / "records" / "srtee.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if not r["dets"]:
            continue
        stem = Path(r["key"].split("/", 1)[1].replace("/", "__")).stem
        m = cv2.imdecode(np.fromfile(str(RUN / "masks" / "srtee" / f"{stem}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        if m is None or not m.any():
            continue
        ys, xs = np.nonzero(m)
        rows.append((float(m.mean()), Path(r["key"]).name + ".jpg", m.shape[1::-1],
                     [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                     r["dets"][0]["conf"]))
    rows.sort(reverse=True)
    for a, n, sz, bb, c in rows[: args.limit]:
        print(f"{n:16s} size={sz} area={100*a:5.1f}% bbox={bb} conf={c}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
