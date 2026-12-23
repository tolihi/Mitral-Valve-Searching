"""Binary MV fusion evaluation: YOLO (single-class) + U-Net/SegFormer (2-class).

    python eval_fusion_mv.py --yolo runs\\ew1218_yolo11n_long\\weights\\best.pt \
        --unet runs\\ew1218_unet384\\best.pt --data dataset_ew1218 --imgsz-unet 384 --tag ew1218
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

NAMES = ['background', 'mitral valve']


def gt_mv(label_path: Path, w: int, h: int):
    mask = np.zeros((h, w), np.uint8)
    if label_path.exists():
        for line in label_path.read_text(encoding='utf-8').splitlines():
            p = line.split()
            if len(p) < 7:
                continue
            pts = np.array([float(v) for v in p[1:]], np.float32).reshape(-1, 2) * np.array([w, h], np.float32)
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    return mask.astype(bool)


def score(tp, fp, fn):
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    iou = tp / max(tp + fp + fn, 1); dice = 2 * tp / max(2 * tp + fp + fn, 1)
    return {'precision': round(float(P), 4), 'recall': round(float(R), 4),
            'iou': round(float(iou), 4), 'dice': round(float(dice), 4)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--yolo', required=True)
    ap.add_argument('--unet', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--imgsz-yolo', type=int, default=1024)
    ap.add_argument('--imgsz-unet', type=int, default=384)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--tag', default='ew1218')
    ap.add_argument('--out', default='runs/route_eval')
    args = ap.parse_args()

    import segmentation_models_pytorch as smp
    from ultralytics import YOLO

    data = Path(args.data)
    imgs = sorted((data / 'images' / 'val').glob('*.jpg'))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    ck = torch.load(args.unet, map_location='cpu')
    a = ck.get('args', {})
    ncls = a.get('classes', 4)
    if a.get('arch') == 'segformer':
        model = smp.Segformer(encoder_name=a.get('encoder', 'mit_b0'), encoder_weights=None, in_channels=3, classes=ncls)
    else:
        model = smp.Unet(encoder_name=a.get('encoder', 'resnet34'), encoder_weights=None, in_channels=3, classes=ncls)
    model.load_state_dict(ck['state_dict']); model.to(device).eval()
    yolo = YOLO(args.yolo)

    strategies = ['yolo', 'unet', 'avg', 'geo', 'intersect', 'union', 'domain']
    cf = {s: [0, 0, 0] for s in strategies}

    chunk = 32
    for i in range(0, len(imgs), chunk):
        part = imgs[i:i + chunk]
        results = list(yolo.predict([str(p) for p in part], imgsz=args.imgsz_yolo, conf=args.conf, device=0,
                                    verbose=False, stream=True, batch=8))
        for p, r in zip(part, results):
            im = cv2.imread(str(p)); h, w = im.shape[:2]
            py = np.zeros((h, w), np.float32)
            if r.masks is not None and len(r.masks):
                mm = r.masks.data.cpu().numpy(); cc = r.boxes.conf.cpu().numpy()
                for m, c in zip(mm, cc):
                    m2 = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
                    py = np.maximum(py, np.clip(m2 * c, 0, 1))
            x = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            x = cv2.resize(x, (args.imgsz_unet, args.imgsz_unet)).astype(np.float32) / 255.0
            x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
            with torch.no_grad():
                pr = torch.softmax(model(torch.from_numpy(x.transpose(2, 0, 1))[None].to(device)), 1)[0].cpu().numpy()
            pu = cv2.resize(pr[1], (w, h), interpolation=cv2.INTER_LINEAR)
            gt = gt_mv(data / 'labels' / 'val' / f'{p.stem}.txt', w, h)
            preds = {
                'yolo': py > 0.5,
                'unet': pu > 0.5,
                'avg': (py + pu) / 2 > 0.5,
                'geo': np.sqrt(py * pu) > 0.5,
                'intersect': (py > 0.5) & (pu > 0.5),
                'union': (py > 0.5) | (pu > 0.5),
                'domain': py > 0.5,
            }
            for s, prd in preds.items():
                cf[s][0] += int((prd & gt).sum()); cf[s][1] += int((prd & ~gt).sum()); cf[s][2] += int((~prd & gt).sum())

    out = {s: score(*cf[s]) for s in strategies}
    out = {s: {**v, 'frames': len(imgs)} for s, v in out.items()}
    o = Path(args.out); o.mkdir(parents=True, exist_ok=True)
    (o / f'fusion_mv_{args.tag}.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    for s in strategies:
        print(f'{s:10s} IoU {out[s]["iou"]:.4f}')
    print('->', o / f'fusion_mv_{args.tag}.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
