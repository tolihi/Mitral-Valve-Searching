"""Interactive SAM 2.1 prompting: give a box (or point) on a structure, get the mask.

This is the practical counterpart to the automatic pipeline: SAM 2.1 delineates echogenic
structures well *when told where they are*, and poorly when asked to name them itself.

Single image
    python prompt_tool.py --image D:\\...\\a1_05.jpg --box 300,150,520,260 --out out/a1_05.png

Several prompts on one image (a valve + a chamber, say)
    python prompt_tool.py --image X.jpg --box 300,150,520,260 --point 400,420 --out out/X.png

Batch from JSON (list of {image, boxes: [[x1,y1,x2,y2],...], points: [[x,y],...]})
    python prompt_tool.py --batch prompts.json --out-dir out/masks

Outputs: <name>.png label map (1..N = prompt k) and <name>_ov.jpg overlay; prints score/area per prompt.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\APP\CLAW\echo-sam")
PALETTE = [(66, 66, 255), (66, 220, 66), (255, 160, 40), (60, 230, 240), (230, 80, 220), (40, 200, 255)]


def imread(p: Path):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite(p: Path, img: np.ndarray, quality: int = 88) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower()
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if ok:
        buf.tofile(str(p))


def render(img: np.ndarray, label: np.ndarray) -> np.ndarray:
    out = img.copy()
    for k in range(1, label.max() + 1 if label.size else 1):
        m = label == k
        if not m.any():
            continue
        c = np.array(PALETTE[(k - 1) % len(PALETTE)], np.uint8)
        out[m] = (0.55 * out[m] + 0.45 * c).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, PALETTE[(k - 1) % len(PALETTE)], 2, cv2.LINE_AA)
    return out


def parse_floats(s: str) -> list[float]:
    return [float(x) for x in s.replace(";", ",").split(",") if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="")
    ap.add_argument("--box", action="append", default=[], help="x1,y1,x2,y2 (repeatable)")
    ap.add_argument("--point", action="append", default=[], help="x,y (repeatable)")
    ap.add_argument("--batch", default="", help="JSON file with a list of prompt dicts")
    ap.add_argument("--out", default="", help="output mask path for single image mode")
    ap.add_argument("--out-dir", default=str(ROOT / "out" / "prompted"))
    ap.add_argument("--sam", default=str(ROOT / "weights" / "sam2.1_b.pt"))
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    import torch
    from ultralytics.models.sam import SAM2Predictor

    sp = SAM2Predictor(
        overrides=dict(model=args.sam, task="segment", mode="predict", imgsz=args.imgsz,
                       conf=0.0, device=args.device, verbose=False, retina_masks=True, save=False)
    )
    sp.setup_model()
    torch.set_grad_enabled(False)

    if args.batch:
        jobs = json.loads(Path(args.batch).read_text(encoding="utf-8"))
    elif args.image:
        jobs = [{"image": args.image, "boxes": args.box, "points": args.point, "out": args.out}]
    else:
        print("give --image or --batch", file=sys.stderr)
        return 2

    for job in jobs:
        img_path = Path(job["image"])
        img = imread(img_path)
        if img is None:
            print(f"cannot read {img_path}")
            continue
        h, w = img.shape[:2]
        boxes = [parse_floats(b) for b in job.get("boxes", [])]
        points = [parse_floats(p) for p in job.get("points", [])]

        label = np.zeros((h, w), np.uint8)
        info = []
        k = 0
        sp.set_image(img)
        for b in boxes:
            k += 1
            r = sp(bboxes=np.array([b], np.float32), verbose=False)[0]
            if r.masks is not None and len(r.masks):
                m = r.masks.data.cpu().numpy()[0] > 0.5
                label[m] = k
                info.append((k, "box", float(r.boxes.conf[0]), round(100 * float(m.mean()), 2), [int(v) for v in b]))
            else:
                info.append((k, "box", 0.0, 0.0, [int(v) for v in b]))
        for p in points:
            k += 1
            r = sp(points=np.array([p], np.float32), labels=np.array([1], np.int32), verbose=False)[0]
            if r.masks is not None and len(r.masks):
                m = r.masks.data.cpu().numpy()[0] > 0.5
                label[m] = k
                info.append((k, "point", float(r.boxes.conf[0]), round(100 * float(m.mean()), 2), [int(v) for v in p]))
            else:
                info.append((k, "point", 0.0, 0.0, [int(v) for v in p]))
        sp.reset_image()

        out_mask = Path(job.get("out") or (Path(args.out_dir) / (img_path.stem + ".png")))
        out_ov = out_mask.with_name(out_mask.stem + "_ov.jpg")
        imwrite(out_mask, label)
        imwrite(out_ov, render(img, label))
        for i in info:
            print(f"  {img_path.name} #{i[0]} {i[1]} {i[4]} score={i[2]:.3f} area={i[3]}%")
        print(f"  -> {out_mask}  {out_ov}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
