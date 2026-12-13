"""Diagnose suspicious detections: are they real false positives, or a coordinate mismatch?

Looks for detections whose mask sits in the top-left corner (outside the ultrasound fan), then compares
1) the mask PNG bounding box, 2) the polygon stored in the CVAT xml, 3) the actual image size on disk.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np

E = Path(r"D:\APP\CLAW\echo-sam")
RUN = E / "out_v4_full"
XML = E / "prelabel_srtee" / "cvat_all" / "all_part01.xml"
IMG_DIRS = [E / "data" / "SR-TEE" / "TEE" / "real_cases_data_frames",
            E / "data" / "SR-TEE" / "TEE" / "simulated_data_frames"]

# 1) parse xml image blocks -> {name: [(label, [(x,y),...])]}
xml_polys: dict[str, list] = {}
xml_sizes: dict[str, tuple[int, int]] = {}
text = XML.read_text(encoding="utf-8")
for m in re.finditer(r'<image id="\d+" name="([^"]+)" width="(\d+)" height="(\d+)">(.*?)</image>', text, flags=re.S):
    name, w, h, body = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
    polys = []
    for pm in re.finditer(r'<polygon label="([^"]+)" points="([^"]+)"', body):
        pts = [tuple(float(v) for v in p.split(",")) for p in pm.group(2).split(";")]
        polys.append((pm.group(1), pts))
    xml_polys[name] = polys
    xml_sizes[name] = (w, h)

print("xml images:", len(xml_polys))

# 2) scan records for corner detections
suspects = []
for line in open(RUN / "records" / "srtee.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if not r["dets"]:
        continue
    key = r["key"]
    stem = Path(key.split("/", 1)[1].replace("/", "__")).stem
    img_name = Path(key).name + ".jpg"
    mask_path = RUN / "masks" / "srtee" / f"{stem}.png"
    if not mask_path.exists():
        continue
    mask = cv2.imdecode(np.fromfile(str(mask_path), np.uint8), cv2.IMREAD_UNCHANGED)
    if mask is None or not mask.any():
        continue
    h, w = mask.shape[:2]
    ys, xs = np.nonzero(mask)
    bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max(), ys.max()
    # corner test: mask centre in the top-left 35% of the frame
    if xs.mean() < 0.35 * w and ys.mean() < 0.35 * h:
        suspects.append({"name": img_name, "stem": stem, "mask_bbox": (int(bx0), int(by0), int(bx1), int(by1)),
                         "mask_size": (w, h), "n_dets": r["n_det"],
                         "conf": [d["conf"] for d in r["dets"]][:3]})
    if len(suspects) >= 8:
        break

print("corner detections found:", len(suspects))
for s in suspects[:8]:
    polys = xml_polys.get(s["name"], [])
    xml_bbox = None
    if polys:
        pts = np.array(polys[0][1], np.float32)
        xml_bbox = (int(pts[:, 0].min()), int(pts[:, 1].min()), int(pts[:, 0].max()), int(pts[:, 1].max()))
    real = None
    for d in IMG_DIRS:
        p = d / s["name"]
        if p.exists():
            im = cv2.imread(str(p))
            real = im.shape[1::-1] if im is not None else None
            break
    print(f"  {s['name']:18s} mask{ s['mask_size']} bbox={s['mask_bbox']} | xml_sz={xml_sizes.get(s['name'])} "
          f"xml_bbox={xml_bbox} | file={real} | conf={s['conf']} n={s['n_dets']}")
