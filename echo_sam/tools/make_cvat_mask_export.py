"""Export the prelabel run as CVAT "Segmentation mask 1.1" (PNG masks), for brush-style editing.

CVAT's polygon objects can be edited vertex by vertex, but if you want to *paint* the boundary instead,
CVAT needs mask objects. This produces exactly the archive CVAT expects:

    cvat_masks.zip
    ├── labelmap.txt                 # label:color_rgb:parts:actions
    └── SegmentationClass/*.png      colour-coded mask per frame (RGB, 0 = background)

    python make_cvat_mask_export.py --run ..\\out_v4_full --out ..\\prelabel_srtee\\cvat_masks.zip

The same PNGs are plain label maps, so they can also be edited in GIMP/Photoshop and converted back
with tools/from_cvat.py (it reads this exact format).
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

# mask value (our label map) -> (name, RGB)
CLASSES = {
    1: ("mitral valve", (0, 0, 255)),        # red
    2: ("fossa ovalis", (0, 255, 0)),        # green
    3: ("mitral reflection", (0, 128, 255)),  # merged into mitral valve when training
    4: ("tricuspid valve", (255, 0, 0)),     # blue
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True, help="output .zip path")
    ap.add_argument("--merge-reflection", action="store_true", default=True,
                    help="write reflections as mitral valve (matches the 3-class model)")
    args = ap.parse_args()

    run = Path(args.run)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    recs = []
    for p in sorted((run / "records").glob("*.jsonl")):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                recs.append(json.loads(line))
    print("records:", len(recs))

    lines = ["# label:color_rgb:parts:actions"]
    for val, (name, rgb) in CLASSES.items():
        if args.merge_reflection and val == 3:
            continue
        lines.append(f"{name}:{rgb[0]},{rgb[1]},{rgb[2]}::")

    written = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("labelmap.txt", "\n".join(lines) + "\n")
        for r in recs:
            stem = Path(r["key"].split("/", 1)[1].replace("/", "__")).stem
            mpath = run / "masks" / ("srtee" if "srtee" in r["key"] else "echonet") / f"{stem}.png"
            if not mpath.exists():
                continue
            mask = cv2.imdecode(np.fromfile(str(mpath), np.uint8), cv2.IMREAD_UNCHANGED)
            if mask is None:
                continue
            rgb = np.zeros((*mask.shape[:2], 3), np.uint8)
            for val, (name, colour) in CLASSES.items():
                sel = mask == val
                if not sel.any():
                    continue
                if args.merge_reflection and val == 3:
                    colour = CLASSES[1][1]
                rgb[sel] = colour[::-1]          # store BGR, cv2.imencode writes RGB order
            ok, buf = cv2.imencode(".png", rgb, [int(cv2.IMWRITE_PNG_COMPRESSION), 6])
            if ok:
                name = Path(r["key"]).name + ".png"
                z.writestr(f"SegmentationClass/{name}", buf.tobytes())
                written += 1
            if written % 5000 == 0:
                print("  ", written, flush=True)

    print(f"{written} masks -> {out} ({out.stat().st_size / 1048576:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
