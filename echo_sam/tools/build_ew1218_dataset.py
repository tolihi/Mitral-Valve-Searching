"""Build dataset_ew1218 from ew1218/1218 images + ew.zip (CVAT polygon XML, mitral valve only).

Chronological split (frames are one continuous acquisition, names sort by timestamp):
  first 337 frames -> train, last 84 -> val   (no random split: neighbouring frames are nearly identical)

Output:
  dataset_ew1218/{images,labels,masks_sem,masks384,masks512}/{train,val}
  labels: YOLO-seg with 1 class `0 = mitral valve`
  masks_sem: 0 background / 1 mitral valve
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml

NAMES = ['mitral valve']


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='ew1218 directory')
    ap.add_argument('--out', required=True)
    ap.add_argument('--val-frac', type=float, default=0.2)
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    img_dir = root / '1218'

    with zipfile.ZipFile(root / 'ew.zip') as z:
        xml_name = [n for n in z.namelist() if n.endswith('.xml')][0]
        text = z.read(xml_name).decode('utf-8')
    blocks = {}
    for m in re.finditer(r'<image [^>]*name="([^"]+)"[^>]*width="(\d+)" height="(\d+)"[^>]*>(.*?)</image>', text, re.S):
        name, w, h, body = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
        polys = []
        for pm in re.finditer(r'<polygon\b[^>]*label="([^"]+)"[^>]*points="([^"]+)"', body):
            if 'mitral' not in pm.group(1).lower():
                continue
            pts = np.array([[float(v) for v in p.split(',')] for p in pm.group(2).split(';')], np.float32)
            polys.append(pts)
        blocks[name] = (w, h, polys)

    names = sorted(p.name for p in img_dir.glob('*.jpg'))
    n_val = int(round(len(names) * args.val_frac))
    val_set = set(names[-n_val:])
    print('frames', len(names), 'train', len(names) - n_val, 'val', n_val)

    for split in ('train', 'val'):
        for sub in ('images', 'labels', 'masks_sem'):
            (out / sub / split).mkdir(parents=True, exist_ok=True)

    inst = {'train': 0, 'val': 0}
    for name in names:
        split = 'val' if name in val_set else 'train'
        im = cv2.imread(str(img_dir / name))
        if im is None:
            continue
        h, w = im.shape[:2]
        shutil.copy2(img_dir / name, out / 'images' / split / name)
        sem = np.zeros((h, w), np.uint8)
        lines = []
        # prefer the annotation block's own size if it matches the image (it does: all 1920x1080)
        bw, bh, polys = blocks.get(name, (w, h, []))
        for pts in polys:
            pts = pts.astype(np.float32)
            cv2.fillPoly(sem, [np.round(pts).astype(np.int32)], 1)
            norm = np.clip(pts / np.array([w, h], np.float32), 0, 1)
            lines.append('0 ' + ' '.join(f'{v:.6f}' for v in norm.reshape(-1)))
            inst[split] += 1
        (out / 'labels' / split / f'{Path(name).stem}.txt').write_text(
            '\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
        cv2.imwrite(str(out / 'masks_sem' / split / f'{Path(name).stem}.png'), sem)

    for size in (384, 512):
        for split in ('train', 'val'):
            d = out / f'masks{size}' / split
            d.mkdir(parents=True, exist_ok=True)
            for p in (out / 'masks_sem' / split).glob('*.png'):
                m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                cv2.imwrite(str(d / p.name), cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST))

    (out / 'data.yaml').write_text(yaml.safe_dump(
        {'path': str(out.resolve()), 'train': 'images/train', 'val': 'images/val',
         'names': {i: n for i, n in enumerate(NAMES)}}, allow_unicode=True, sort_keys=False), encoding='utf-8')
    (out / 'sim_val_sequences.json').write_text('[]', encoding='utf-8')
    (out / 'split.json').write_text(json.dumps(
        {'train_frames': len(names) - n_val, 'val_frames': n_val, 'val_names': sorted(val_set),
         'instances': inst}, ensure_ascii=False, indent=1), encoding='utf-8')
    print('instances', inst)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
