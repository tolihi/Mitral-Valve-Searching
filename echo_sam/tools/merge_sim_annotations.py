"""Merge the model's new annotations for the frames after the user-corrected prefix.

User file: CVAT for images 1.1 XML containing all 16,193 simulated frames, where the first N frames
(the ones the user fixed by hand) must stay EXACTLY as they are.

Output: one XML where
  * frames 0..N-1  are copied verbatim from the user's file (byte-for-byte the same <image> blocks)
  * frames N..end  are replaced by the new model's polygons (`--run`), filtered by the fan/black test
The image `<name>` keeps the user's prefix style ("simulated_data_frames/...").

    python merge_sim_annotations.py --user-xml ..\\_annot_sim3k\\annotations.xml \\
        --run ..\\out_v7_sim --n 3000 --out ..\\prelabel_sim_v7
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from make_cvat_export import frame_context, polygon_lines  # noqa: E402

import cv2  # noqa: E402

E = Path(r"D:\APP\CLAW\echo-sam")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user-xml", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--out", required=True, help="output directory")
    args = ap.parse_args()

    text = Path(args.user_xml).read_text(encoding="utf-8")
    head_end = text.index("<image ")
    header = text[:head_end]
    body = text[head_end:]
    end = body.rindex("</annotations>")
    blocks = re.findall(r"  <image .*?</image>\n?|<image .*?</image>\n?", body[:end], flags=re.S)
    print("user xml frames:", len(blocks), "| keep first", args.n)

    run = Path(args.run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    drop = {"rejected": 0}

    new_blocks = []
    replaced = 0
    for blk in blocks[args.n:]:
        m = re.search(r'name="([^"]+)"', blk)
        if not m:
            new_blocks.append(blk)
            continue
        name = m.group(1)
        prev = re.search(r'<image [^>]*>', blk).group(0)
        stem = Path(name).stem
        mp = run / "masks" / "srtee" / f"sim__{stem}.png"
        gray, fan = frame_context(Path(name).name)
        if not mp.exists() or gray is None:
            new_blocks.append(prev + "\n  </image>\n")
            continue
        mask = cv2.imdecode(np.fromfile(str(mp), np.uint8), cv2.IMREAD_UNCHANGED)
        if mask is None:
            new_blocks.append(prev + "\n  </image>\n")
            continue
        lines = [prev]
        for label, poly in polygon_lines(mask, gray=gray, fan=fan, stats_drop=drop):
            pts = ";".join(f"{int(x)},{int(y)}" for x, y in poly)
            lines.append(f'    <polygon label="{label}" points="{pts}" occluded="0"></polygon>')
        lines.append("  </image>")
        new_blocks.append("\n".join(lines) + "\n")
        replaced += 1

    merged = header + "".join(blocks[: args.n]) + "".join(new_blocks) + "</annotations>\n"
    (out / "all_part01.xml").write_text(merged, encoding="utf-8")

    # also an xml with only the replaced (post-prefix) frames, ids preserved
    rest_blocks = []
    for blk in blocks[args.n:]:
        rest_blocks.append(blk)
    # rebuild rest-only from new_blocks (ids stay as they were in the user's file)
    (out / "rest_only.xml").write_text(header + "".join(new_blocks) + "</annotations>\n", encoding="utf-8")

    print(f"replaced frames: {replaced} | rejected components: {drop['rejected']}")
    print("->", out / "all_part01.xml", f"{(out/'all_part01.xml').stat().st_size/1e6:.1f} MB")
    print("->", out / "rest_only.xml", f"{(out/'rest_only.xml').stat().st_size/1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
