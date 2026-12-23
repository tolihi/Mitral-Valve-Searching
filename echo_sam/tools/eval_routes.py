"""Compare the YOLO11-seg route and the U-Net route on the same validation split.

Pixel-level metrics (per class precision / recall / IoU / Dice) are computed identically for both:
GT is the polygon rasterisation; predictions are the merged class masks (YOLO: instance masks at conf
threshold; U-Net: argmax of the 4-class output).

    python eval_routes.py --yolo ..\\runs\\v10_n\\weights\\best.pt --unet ..\\runs\\unet_v10\\best.pt \
        --data ..\\dataset_v10 --out ..\\runs\\route_eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

NAMES = ["background", "mitral valve", "fossa ovalis", "tricuspid valve"]


def gt_mask(label_path: Path, w: int, h: int):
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


def metrics(conf):
    out = {}
    for c in range(1, conf.shape[0]):
        tp = conf[c, c]
        fp = conf[c].sum() - tp
        fn = conf[:, c].sum() - tp
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        iou = tp / max(tp + fp + fn, 1)
        dice = 2 * tp / max(2 * tp + fp + fn, 1)
        out[NAMES[c]] = {"precision": round(float(p), 4), "recall": round(float(r), 4),
                         "iou": round(float(iou), 4), "dice": round(float(dice), 4)}
    out["mIoU"] = round(float(np.mean([v["iou"] for k, v in out.items() if k != "mIoU"])), 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", required=True)
    ap.add_argument("--unet", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz-yolo", type=int, default=1024)
    ap.add_argument("--imgsz-unet", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-frames", default="", help="file with image names; evaluate only these")
    ap.add_argument("--tag", default="subset")
    args = ap.parse_args()

    import segmentation_models_pytorch as smp
    from ultralytics import YOLO

    root = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sim_val_seqs = set()
    sv = root / "sim_val_sequences.json"
    if sv.exists():
        sim_val_seqs = set(json.loads(sv.read_text(encoding="utf-8")))
    val_imgs = sorted((root / "images" / "val").glob("*.jpg"))
    sim_imgs = [p for p in val_imgs if p.stem.rsplit("_", 1)[0] in sim_val_seqs]
    real_imgs = [p for p in val_imgs if p.stem.rsplit("_", 1)[0] not in sim_val_seqs]
    if args.limit:
        sim_imgs = sim_imgs[: args.limit]
        real_imgs = real_imgs[: args.limit]
    print(f"val: sim {len(sim_imgs)} + real {len(real_imgs)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # UNet model
    ckpt = torch.load(args.unet, map_location="cpu")
    a = ckpt.get("args", {})
    if a.get("arch") == "segformer":
        unet = smp.Segformer(encoder_name=a.get("encoder", "mit_b0"), encoder_weights=None, in_channels=3, classes=4)
    else:
        unet = smp.Unet(encoder_name=a.get("encoder", "resnet34"), encoder_weights=None, in_channels=3, classes=4)
    unet.load_state_dict(ckpt["state_dict"])
    unet.to(device).eval()

    yolo = YOLO(args.yolo)

    def yolo_masks(img_paths):
        # chunked so a large list does not make ultralytics build one giant batch (OOM at 1024px)
        chunk = 32
        for i in range(0, len(img_paths), chunk):
            part = img_paths[i:i + chunk]
            yield from yolo.predict([str(p) for p in part], imgsz=args.imgsz_yolo, conf=args.conf,
                                    device=0, verbose=False, stream=True, batch=8)

    def unet_masks(img_paths):
        for p in img_paths:
            img = cv2.imread(str(p))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            s = args.imgsz_unet
            x = cv2.resize(img, (s, s)).astype(np.float32) / 255.0
            x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
            t = torch.from_numpy(x.transpose(2, 0, 1))[None].to(device)
            with torch.no_grad():
                pred = unet(t).argmax(1)[0].cpu().numpy().astype(np.uint8)
            yield cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)

    results = {}
    if args.only_frames:
        wanted = set(Path(args.only_frames).read_text(encoding="utf-8").split())
        chosen = [p for p in val_imgs if p.name in wanted]
        splits = [(args.tag, chosen)]
        print("only-frames:", len(chosen))
    else:
        splits = [("sim_val", sim_imgs), ("real_val", real_imgs)]
    for name, imgs in splits:
        print("===", name)
        cy = np.zeros((4, 4), np.int64)
        cu = np.zeros((4, 4), np.int64)

        def accumulate(conf_mat, tgt, pred):
            for i in range(4):
                pi = pred == i
                if not pi.any():
                    continue
                for j in range(4):
                    conf_mat[i, j] += int((pi & (tgt == j)).sum())

        for r in yolo_masks(imgs):
            img_path = Path(r.path)
            im = cv2.imread(str(img_path))
            h, w = im.shape[:2]
            tgt = gt_mask(root / "labels" / "val" / f"{img_path.stem}.txt", w, h)
            pm = np.zeros((h, w), np.uint8)
            if r.masks is not None and len(r.masks):
                mm = r.masks.data.cpu().numpy()
                cls = r.boxes.cls.cpu().numpy().astype(int)
                for m, c in zip(mm, cls):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
                    pc = c + 1
                    pm[m & (pm == 0)] = pc
            accumulate(cy, tgt, pm)

        for p, pred in zip(imgs, unet_masks(imgs)):
            im = cv2.imread(str(p))
            h, w = im.shape[:2]
            tgt = gt_mask(root / "labels" / "val" / f"{p.stem}.txt", w, h)
            accumulate(cu, tgt, pred)

        results[name] = {"yolo": metrics(cy), "unet": metrics(cu)}
        print("yolo", json.dumps(results[name]["yolo"]))
        print("unet", json.dumps(results[name]["unet"]))

    fname = "eval.json" if not args.only_frames else f"eval_{args.tag}.json"
    (out / fname).write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out / "confusion.npz").write_bytes(b"")
    print("->", out / fname)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
