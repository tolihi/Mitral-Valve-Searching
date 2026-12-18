"""Fuse the YOLO11-seg route and the U-Net route and measure the result.

Both models are turned into a per-pixel 4-class probability map (background / mitral / fossa /
tricuspid); several fusion rules are compared on the same frames:

  yolo       - only YOLO
  unet       - only U-Net
  avg        - mean of the two probability maps
  geo        - geometric mean (both must agree)
  intersect  - class only where both agree on the same non-background class
  union      - class where either one predicts it (conflict resolved by the larger prob)
  domain     - YOLO on simulated frames, U-Net on real frames (our earlier observation)

    python eval_fusion.py --yolo ..\\runs\\expA_yolo11n_balanced\\weights\\best.pt \\
        --unet ..\\runs\\unet_v10_512\\best.pt --data ..\\dataset_v11 \\
        --frames-file ..\\runs\\route_eval\\clean_sim.txt --tag sim --out ..\\runs\\route_eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

NAMES = ["background", "mitral valve", "fossa ovalis", "tricuspid valve"]


def gt_mask(label_path: Path, w: int, h: int) -> np.ndarray:
    mask = np.zeros((h, w), np.uint8)
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) < 7:
                continue
            cls = int(float(p[0])) + 1
            pts = np.array([float(v) for v in p[1:]], np.float32).reshape(-1, 2) * np.array([w, h], np.float32)
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], cls)
    return mask


def yolo_prob(res, h: int, w: int) -> np.ndarray:
    """(4, h, w) probability map with class 0 = background."""
    prob = np.zeros((4, h, w), np.float32)
    if res.masks is not None and len(res.masks):
        mm = res.masks.data.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy().astype(int)
        conf = res.boxes.conf.cpu().numpy()
        for m, c, cf in zip(mm, cls, conf):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            p = np.clip(m * cf, 0, 1)
            prob[c + 1] = np.maximum(prob[c + 1], p)
    fg = prob[1:].max(0)
    prob[0] = np.clip(1.0 - fg, 0, 1)
    return prob


def unet_prob(unet, img_path: Path, size: int, device: str) -> np.ndarray:
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    x = cv2.resize(img, (size, size)).astype(np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    t = torch.from_numpy(x.transpose(2, 0, 1))[None].to(device)
    with torch.no_grad():
        p = torch.softmax(unet(t), dim=1)[0].cpu().numpy()
    return np.stack([cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR) for c in p]).astype(np.float32)


def metrics(conf: np.ndarray) -> dict:
    out = {}
    for c in range(1, conf.shape[0]):
        tp = conf[c, c]
        fp = conf[c].sum() - tp
        fn = conf[:, c].sum() - tp
        out[NAMES[c]] = {"precision": round(float(tp / max(tp + fp, 1)), 4),
                         "recall": round(float(tp / max(tp + fn, 1)), 4),
                         "iou": round(float(tp / max(tp + fp + fn, 1)), 4),
                         "dice": round(float(2 * tp / max(2 * tp + fp + fn, 1)), 4)}
    out["mIoU"] = round(float(np.mean([v["iou"] for k, v in out.items() if k != "mIoU"])), 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", required=True)
    ap.add_argument("--unet", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--frames-file", required=True)
    ap.add_argument("--tag", default="subset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz-yolo", type=int, default=1024)
    ap.add_argument("--imgsz-unet", type=int, default=512)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--sim-dir", default=r"D:\APP\CLAW\echo-sam\data\SR-TEE\TEE\simulated_data_frames")
    args = ap.parse_args()

    import segmentation_models_pytorch as smp
    from ultralytics import YOLO

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.unet, map_location="cpu")
    unet = smp.Unet(encoder_name=ckpt["args"]["encoder"], encoder_weights=None, in_channels=3, classes=4)
    unet.load_state_dict(ckpt["state_dict"])
    unet.to(device).eval()
    yolo = YOLO(args.yolo)

    data = Path(args.data)
    sim_names = {q.name for q in Path(args.sim_dir).glob("*.jpg")}
    wanted = set(Path(args.frames_file).read_text(encoding="utf-8").split())
    val_dir = data / "images" / "val"
    imgs = [p for p in sorted(val_dir.glob("*.jpg")) if p.name in wanted]
    print("frames:", len(imgs))

    strategies = ["yolo", "unet", "avg", "geo", "intersect", "union", "domain"]
    confs = {s: np.zeros((4, 4), np.int64) for s in strategies}

    def accumulate(name, tgt, pred):
        c = confs[name]
        for i in range(4):
            pi = pred == i
            if not pi.any():
                continue
            for j in range(4):
                c[i, j] += int((pi & (tgt == j)).sum())

    chunk = 32
    for start in range(0, len(imgs), chunk):
        part = imgs[start:start + chunk]
        results = list(yolo.predict([str(p) for p in part], imgsz=args.imgsz_yolo, conf=args.conf,
                                    device=0, verbose=False, stream=True, batch=8))
        for p, res in zip(part, results):
            im = cv2.imread(str(p))
            h, w = im.shape[:2]
            tgt = gt_mask(data / "labels" / "val" / f"{p.stem}.txt", w, h)
            py = yolo_prob(res, h, w)
            pu = unet_prob(unet, p, args.imgsz_unet, device)
            preds = {
                "yolo": py.argmax(0),
                "unet": pu.argmax(0),
                "avg": ((py + pu) / 2).argmax(0),
                "geo": np.sqrt(py * pu + 1e-9).argmax(0),
            }
            # agreement-based rules
            a_y = py.argmax(0)
            a_u = pu.argmax(0)
            agree = a_y == a_u
            inter = np.where(agree, a_y, 0)
            union = np.where(agree, a_y, np.where(py.max(0) >= pu.max(0), a_y, a_u))
            preds["intersect"] = inter
            preds["union"] = union
            preds["domain"] = a_y if p.name in sim_names else a_u
            for name in strategies:
                accumulate(name, tgt, preds[name])
        print("  ", min(start + chunk, len(imgs)), "/", len(imgs), flush=True)

    out = {s: metrics(confs[s]) for s in strategies}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"fusion_{args.tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for s in strategies:
        m = out[s]
        print(f"{s:10s} mIoU {m['mIoU']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
