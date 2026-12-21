"""Mitral-valve-only pixel metrics for a model (U-Net/SegFormer 2-class or YOLO single-class).

    python eval_mv.py --kind unet --weights runs\\ew_mv_unet384\\best.pt --data dataset_ew \\
        --frames-file runs\\route_eval\\ew_val.txt --imgsz 384 --tag ew_mv_unet384
    python eval_mv.py --kind yolo --weights runs\\ew_mv_yolo11n\\weights\\best.pt --data dataset_ew \\
        --frames-file runs\\route_eval\\ew_val.txt --imgsz 1024 --tag ew_mv_yolo11n
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

NAMES = ['background', 'mitral valve']


def gt_mv(label_path: Path, w: int, h: int):
    mask = np.zeros((h, w), np.uint8)
    if label_path.exists():
        for line in label_path.read_text(encoding='utf-8').splitlines():
            p = line.split()
            if len(p) < 7 or int(float(p[0])) != 0:
                continue
            pts = np.array([float(v) for v in p[1:]], np.float32).reshape(-1, 2) * np.array([w, h], np.float32)
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    return mask.astype(bool)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', choices=['unet', 'yolo'], required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--frames-file', required=True)
    ap.add_argument('--imgsz', type=int, default=384)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--tag', default='mv')
    ap.add_argument('--out', default='runs/route_eval')
    args = ap.parse_args()

    data = Path(args.data)
    names = set(Path(args.frames_file).read_text(encoding='utf-8').split())
    imgs = [p for p in sorted((data / 'images' / 'val').glob('*.jpg')) if p.name in names]

    tp = fp = fn = 0
    if args.kind == 'unet':
        import torch
        import segmentation_models_pytorch as smp
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        ckpt = torch.load(args.weights, map_location='cpu')
        a = ckpt.get('args', {})
        ncls = a.get('classes', 4)
        if a.get('arch') == 'segformer':
            model = smp.Segformer(encoder_name=a.get('encoder', 'mit_b0'), encoder_weights=None, in_channels=3, classes=ncls)
        else:
            model = smp.Unet(encoder_name=a.get('encoder', 'resnet34'), encoder_weights=None, in_channels=3, classes=ncls)
        model.load_state_dict(ckpt['state_dict'])
        model.to(device).eval()
        for p in imgs:
            im = cv2.imread(str(p))
            h, w = im.shape[:2]
            x = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            x = cv2.resize(x, (args.imgsz, args.imgsz)).astype(np.float32) / 255.0
            x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
            t = torch.from_numpy(x.transpose(2, 0, 1))[None].to(device)
            with torch.no_grad():
                pr = model(t).argmax(1)[0].cpu().numpy().astype(np.uint8)
            if ncls == 2:
                pr = (pr == 1).astype(np.uint8)
            else:
                pr = (pr == 1).astype(np.uint8)
            pred = cv2.resize(pr, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            gt = gt_mv(data / 'labels' / 'val' / f'{p.stem}.txt', w, h)
            tp += int((pred & gt).sum()); fp += int((pred & ~gt).sum()); fn += int((~pred & gt).sum())
    else:
        from ultralytics import YOLO
        model = YOLO(args.weights)
        chunk = 32
        for i in range(0, len(imgs), chunk):
            part = imgs[i:i + chunk]
            rs = list(model.predict([str(p) for p in part], imgsz=args.imgsz, conf=args.conf, device=0,
                                   verbose=False, stream=True, batch=8))
            for p, r in zip(part, rs):
                im = cv2.imread(str(p)); h, w = im.shape[:2]
                pred = np.zeros((h, w), bool)
                if r.masks is not None and len(r.masks):
                    mm = r.masks.data.cpu().numpy()
                    cls = r.boxes.cls.cpu().numpy().astype(int)
                    for m, c in zip(mm, cls):
                        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
                        pred |= m
                gt = gt_mv(data / 'labels' / 'val' / f'{p.stem}.txt', w, h)
                tp += int((pred & gt).sum()); fp += int((pred & ~gt).sum()); fn += int((~pred & gt).sum())

    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    iou = tp / max(tp + fp + fn, 1); dice = 2 * tp / max(2 * tp + fp + fn, 1)
    res = {'precision': round(float(P), 4), 'recall': round(float(R), 4), 'iou': round(float(iou), 4),
           'dice': round(float(dice), 4), 'frames': len(imgs)}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / f'mv_{args.tag}.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
    print(json.dumps(res))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
