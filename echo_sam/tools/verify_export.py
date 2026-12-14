"""Check whether a CVAT xml can actually be imported into a task built from a folder.

Reports, for every <image> in the xml:
  * missing  - the file name is not in the folder  (CVAT will skip or misplace it)
  * mismatched - the file exists but its size differs from what the xml declares
                 (this is what makes polygons land in the wrong place: coordinates are absolute pixels)

    python verify_export.py --xml prelabel_srtee\\cvat_all\\all_part01.xml --images "D:\\merged_frames"
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import cv2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True)
    ap.add_argument("--images", required=True, help="the folder you uploaded to CVAT")
    ap.add_argument("--show", type=int, default=8, help="how many examples to print")
    args = ap.parse_args()

    text = Path(args.xml).read_text(encoding="utf-8")
    entries = re.findall(r'<image [^>]*name="([^"]+)" width="(\d+)" height="(\d+)"', text)
    print(f"xml images: {len(entries)}")

    folder = Path(args.images)
    have = {p.name: p for p in folder.rglob("*.jpg")}
    print(f"folder images: {len(have)}")

    missing, ok, mismatch = 0, 0, 0
    bad = []
    sizes = Counter()
    for name, w, h in entries:
        p = have.get(name)
        if p is None:
            missing += 1
            if len(bad) < args.show:
                bad.append(("missing", name, f"{w}x{h}"))
            continue
        im = cv2.imread(str(p))
        if im is None:
            missing += 1
            continue
        hh, ww = im.shape[:2]
        sizes[f"{ww}x{hh}"] += 1
        if (ww, hh) != (int(w), int(h)):
            mismatch += 1
            if len(bad) < args.show:
                bad.append(("size", name, f"xml {w}x{h} vs file {ww}x{hh}"))
        else:
            ok += 1

    print(f"  matched+same size : {ok}")
    print(f"  missing in folder : {missing}")
    print(f"  size mismatch     : {mismatch}")
    print("  file sizes seen   :", dict(sizes.most_common(5)))
    for tag, name, info in bad:
        print(f"  [{tag}] {name}  {info}")

    if mismatch:
        print("\n=> 尺寸不一致是致命的：XML 用的是绝对像素坐标，尺寸不同就会整体错位。")
        print("   解决：用与 XML 相同尺寸的那批图片建 task，或按子集分别建 task。")
    elif missing:
        print("\n=> 有文件名对不上：CVAT 可能跳过或按顺序错配。检查上传时是否改名/加前缀。")
    else:
        print("\n=> 全部匹配，导入应能正确落位。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
