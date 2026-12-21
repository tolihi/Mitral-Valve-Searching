"""U-Net semantic-segmentation route for the same dataset (comparison with YOLO11-seg).

Reads the same YOLO-seg dataset (data.yaml + images/train|val + labels/train|val), rasterises the
polygons into a 4-class mask (0 bg, 1 mitral, 2 fossa, 3 tricuspid), trains a U-Net (smp, resnet34
encoder) and writes per-class pixel metrics on a validation split.

    python train_unet.py --data ..\\dataset_v10 --out ..\\runs\\unet_v10 --imgsz 512 --batch 16 \
        --epochs 30 --eval-sim
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

NAMES = ["background", "mitral valve", "fossa ovalis", "tricuspid valve"]


def rasterize(label_path: Path, w: int, h: int, size: int):
    mask = np.zeros((h, w), np.uint8)
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) < 7:
                continue
            cls = int(float(p[0])) + 1
            pts = np.array([float(v) for v in p[1:]], np.float32).reshape(-1, 2) * np.array([w, h], np.float32)
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], cls)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    return mask


class SegDataset(Dataset):
    def __init__(self, root: Path, split: str, size: int, frames=None, mask_cache: Path | None = None):
        self.root = root
        self.split = split
        self.size = size
        imgs = sorted((root / "images" / split).glob("*.jpg"))
        if frames is not None:
            imgs = [p for p in imgs if p.name in frames]
        self.imgs = imgs
        self.labels = root / "labels" / split
        self.mask_cache = mask_cache / split if mask_cache is not None else None

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        p = self.imgs[i]
        img = cv2.imread(str(p))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        img = (img - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        if self.mask_cache is not None and (self.mask_cache / f"{p.stem}.png").exists():
            mask = cv2.imread(str(self.mask_cache / f"{p.stem}.png"), cv2.IMREAD_UNCHANGED)
            mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        else:
            mask = rasterize(self.labels / f"{p.stem}.txt", w, h, self.size)
        return torch.from_numpy(img.transpose(2, 0, 1)), torch.from_numpy(mask.astype(np.int64))


def dice_loss(logits, target, n_classes=4, eps=1.0):
    probs = F.softmax(logits, dim=1)
    onehot = F.one_hot(target, n_classes).permute(0, 3, 1, 2).float()
    num = 2 * (probs * onehot).sum((0, 2, 3)) + eps
    den = probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3)) + eps
    return (1 - num / den).mean()


@torch.no_grad()
def evaluate(model, loader, device, n_classes=4):
    conf = np.zeros((n_classes, n_classes), np.int64)
    for imgs, masks in loader:
        imgs = imgs.to(device)
        pred = model(imgs).argmax(1).cpu().numpy()
        tgt = masks.numpy()
        for c in range(n_classes):
            pc = pred == c
            tc = tgt == c
            conf[c, c] += int((pc & tc).sum())
            for k in range(n_classes):
                if k != c:
                    conf[c, k] += int((pc & (tgt == k)).sum())
    return conf


def metrics(conf):
    n = conf.shape[0]
    out = {}
    for c in range(1, n):
        tp = conf[c, c]
        fp = conf[c].sum() - tp
        fn = conf[:, c].sum() - tp
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        iou = tp / max(tp + fp + fn, 1)
        out[NAMES[c]] = {"precision": round(float(p), 4), "recall": round(float(r), 4), "iou": round(float(iou), 4)}
    out["mIoU"] = round(float(np.mean([v["iou"] for k, v in out.items() if k != "mIoU"])), 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--arch", default="unet", choices=["unet", "segformer"])
    ap.add_argument("--classes", type=int, default=4)
    ap.add_argument("--encoder-weights", default="imagenet")
    ap.add_argument("--val-sim-only", action="store_true", help="validate only on the sim subset (names from sim_val_sequences.json)")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--mask-cache", default="", help="directory of precomputed PNG masks (<dir>/<split>/<stem>.png)")
    args = ap.parse_args()

    import segmentation_models_pytorch as smp  # noqa: E402

    root = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    sim_val_seqs = set()
    sv = root / "sim_val_sequences.json"
    if sv.exists():
        sim_val_seqs = set(json.loads(sv.read_text(encoding="utf-8")))

    val_imgs = sorted((root / "images" / "val").glob("*.jpg"))
    if args.val_sim_only and sim_val_seqs:
        val_imgs = [p for p in val_imgs if p.stem.rsplit("_", 1)[0] in sim_val_seqs]
    val_frames = {p.name for p in val_imgs}

    cache = Path(args.mask_cache) if args.mask_cache else None
    train_ds = SegDataset(root, "train", args.imgsz, mask_cache=cache)
    if args.max_train:
        train_ds.imgs = train_ds.imgs[: args.max_train]
    val_ds = SegDataset(root, "val", args.imgsz, frames=val_frames, mask_cache=cache)
    print(f"train {len(train_ds)} | val {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                              pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)

    def build(weights):
        if args.arch == "segformer":
            return smp.Segformer(encoder_name=args.encoder, encoder_weights=weights, in_channels=3, classes=args.classes)
        return smp.Unet(encoder_name=args.encoder, encoder_weights=weights, in_channels=3, classes=args.classes)

    try:
        model = build(args.encoder_weights)
    except Exception as e:  # weights download failed -> no pretrained
        print("pretrained weights unavailable:", e)
        model = build(None)
    model = model.to(device)
    global NAMES
    if args.classes == 2:
        NAMES = ["background", "mitral valve"]
    nparam = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"model params {nparam:.1f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    ce = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    best = -1.0
    t0 = time.time()
    log = []
    for ep in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        nb = 0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                logits = model(imgs)
                loss = ce(logits, masks) + dice_loss(logits, masks, n_classes=args.classes)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += float(loss.item())
            nb += 1
        sched.step()
        model.eval()
        conf = evaluate(model, val_loader, device, n_classes=args.classes)
        m = metrics(conf)
        rec = {"epoch": ep, "loss": round(running / max(nb, 1), 4), **m}
        log.append(rec)
        if args.classes == 2:
            print(f"[{ep}/{args.epochs}] loss {rec['loss']:.4f} MV iou {m['mitral valve']['iou']:.4f}", flush=True)
        else:
            print(f"[{ep}/{args.epochs}] loss {rec['loss']:.4f} mIoU {m['mIoU']:.4f} "
                  f"MV iou {m['mitral valve']['iou']:.3f} FO {m['fossa ovalis']['iou']:.3f} TV {m['tricuspid valve']['iou']:.3f}",
                  flush=True)
        if m["mIoU"] > best:
            best = m["mIoU"]
            torch.save({"state_dict": model.state_dict(), "args": vars(args)}, out / "best.pt")
            (out / "best_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        (out / "log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"done in {(time.time()-t0)/60:.1f} min, best mIoU {best:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
