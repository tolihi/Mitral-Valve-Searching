"""Run the external MVSeg2023 inference kit (2D U-Net, 3 classes) through our pipeline.

The kit (E:\\MVSeg2023_inference_kit) predicts *leaflets*: 0 background, 1 posterior, 2 anterior.
Our pipeline uses 1 = mitral valve (whole). This runner writes BOTH:

    <out>/masks/srtee/<subset>__<stem>.png          merged MV mask (0/1)  -> make_cvat_export / summarize
    <out>/masks_leaflets/srtee/<subset>__<stem>.png raw leaflet mask (0/1/2)
    <out>/overlays/srtee/<subset>__<stem>.jpg       red posterior / green anterior
    <out>/records/srtee.jsonl                       same record format as run_yolo_full
    <out>/summary.csv                               per-frame pixel stats

So the result can be fed straight into tools/make_cvat_export.py (CVAT for images 1.1) or compared numerics-wise.

    python run_mvseg_kit.py --input ..\\data\\SR-TEE\\TEE\\real_cases_data_frames --out ..\\out_mvseg_real
    python run_mvseg_kit.py --input ..\\data\\SR-TEE\\TEE\\real_cases_data_frames --out ..\\out_mvseg_real \\
        --preset tee_2d --limit 200
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

E = Path(r"D:\APP\CLAW\echo-sam")
DEFAULT_KIT = Path(r"E:\MVSeg2023_inference_kit")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

PRESETS = {
    "full": {"roi": None, "hflip": False, "gamma": 1.0},
    "tee_2d": {"roi": (0.1620, 0.6250, 0.3066, 0.7154), "hflip": True, "gamma": 0.78},
}


def resolve_roi(roi, H, W):
    if roi is None:
        return 0, H, 0, W
    y0, y1, x0, x1 = roi
    if max(y0, y1, x0, x1) <= 1.0:
        iy0, iy1, ix0, ix1 = int(round(y0 * H)), int(round(y1 * H)), int(round(x0 * W)), int(round(x1 * W))
    else:
        iy0, iy1, ix0, ix1 = int(round(y0)), int(round(y1)), int(round(x0)), int(round(x1))
    return max(0, iy0), min(H, iy1), max(0, ix0), min(W, ix1)


@torch.no_grad()
def infer_probs(model, gray_u8: np.ndarray, device, img_size: int, roi, hflip: bool, gamma: float):
    """-> (probs[3,H,W], roi(y0,y1,x0,x1))  (same maths as the kit's predict.py)"""
    H, W = gray_u8.shape
    y0, y1, x0, x1 = resolve_roi(roi, H, W)
    sub = gray_u8[y0:y1, x0:x1].astype(np.float32) / 255.0
    if gamma != 1.0:
        sub = np.power(np.clip(sub, 0.0, 1.0), gamma)
    if hflip:
        sub = sub[:, ::-1].copy()
    sh, sw = sub.shape
    t = torch.from_numpy(sub)[None, None].to(device)
    t_res = F.interpolate(t, size=(img_size, img_size), mode="bilinear", align_corners=False)
    probs = torch.softmax(model(t_res).float(), dim=1)
    probs_back = F.interpolate(probs, size=(sh, sw), mode="bilinear", align_corners=False)[0].cpu().numpy()
    if hflip:
        probs_back = probs_back[:, :, ::-1].copy()
    full = np.zeros((3, H, W), np.float32)
    full[0] = 1.0
    full[:, y0:y1, x0:x1] = probs_back
    return full, (y0, y1, x0, x1)


def overlay(gray: np.ndarray, leaflet: np.ndarray) -> np.ndarray:
    rgb = np.stack([gray] * 3, -1).astype(np.float32) / 255.0
    m1, m2 = leaflet == 1, leaflet == 2
    rgb[m1] = rgb[m1] * 0.52 + np.array([0.88, 0.22, 0.31]) * 0.48
    rgb[m2] = rgb[m2] * 0.52 + np.array([0.04, 0.74, 0.50]) * 0.48
    return np.clip(rgb * 255, 0, 255).astype(np.uint8)


def load_kit(kit: Path, weights: Path, device):
    sys.path.insert(0, str(kit))
    from model import load_unet2d  # noqa: E402
    return load_unet2d(str(weights), device)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="image file or folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kit", default=str(DEFAULT_KIT))
    ap.add_argument("--weights", default="", help="default: <kit>/weights/best_unet2d_3class.pt")
    ap.add_argument("--preset", choices=("full", "tee_2d"), default="tee_2d")
    ap.add_argument("--roi", default=None, help="y0,y1,x0,x1 (pixels or 0..1 fractions); default from preset")
    ap.add_argument("--hflip", dest="hflip", action="store_true", default=None)
    ap.add_argument("--no-hflip", dest="hflip", action="store_false")
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--checkpoint-every", type=int, default=500)
    args = ap.parse_args()

    kit = Path(args.kit)
    weights = Path(args.weights) if args.weights else kit / "weights" / "best_unet2d_3class.pt"
    if not weights.exists():
        raise SystemExit(f"weights not found: {weights}")
    if not (kit / "model.py").exists():
        raise SystemExit(f"kit not found (missing model.py): {kit}")

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    model, ckpt = load_kit(kit, weights, device)
    img_size = int(ckpt.get("cfg", {}).get("img_size", 256))

    cfg = PRESETS[args.preset]
    roi = cfg["roi"] if args.roi is None else tuple(float(v) for v in args.roi.split(","))
    hflip = cfg["hflip"] if args.hflip is None else args.hflip
    gamma = cfg["gamma"] if args.gamma is None else args.gamma
    print(f"kit loaded on {device}, img_size={img_size}, preset={args.preset}, roi={roi}, hflip={hflip}, gamma={gamma}")

    inp = Path(args.input)
    imgs = [inp] if inp.is_file() else sorted(
        p for p in inp.rglob("*") if p.suffix.lower() in EXTS and "__MACOSX" not in str(p))
    if args.limit:
        imgs = imgs[: args.limit]
    if not imgs:
        raise SystemExit(f"no images in {inp}")
    name_l = str(inp).lower()
    subset = "real" if "real" in name_l else ("sim" if "sim" in name_l else "all")
    print(f"images: {len(imgs)} (subset={subset})")

    out = Path(args.out)
    for d in ("masks/srtee", "masks_leaflets/srtee", "overlays/srtee", "records"):
        (out / d).mkdir(parents=True, exist_ok=True)
    rec_path = out / "records" / "srtee.jsonl"
    if args.resume and rec_path.exists():
        done = {json.loads(l)["key"] for l in rec_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    else:
        done = set()
        if rec_path.exists():
            rec_path.unlink()

    rows = []
    t0 = time.time()
    for i, p in enumerate(imgs, 1):
        key = f"srtee/{subset}/{p.stem}"
        if key in done:
            continue
        gray = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print("skip unreadable", p)
            continue
        probs, _ = infer_probs(model, gray, device, img_size, roi, hflip, gamma)
        leaf = probs.argmax(0).astype(np.uint8)          # 0/1/2
        H, W = gray.shape
        mv = (leaf > 0).astype(np.uint8)                  # merged mitral valve

        stem = f"{subset}__{p.stem}"
        cv2.imencode(".png", mv)[1].tofile(str(out / "masks" / "srtee" / f"{stem}.png"))
        cv2.imencode(".png", leaf)[1].tofile(str(out / "masks_leaflets" / "srtee" / f"{stem}.png"))
        cv2.imencode(".jpg", cv2.cvtColor(overlay(gray, leaf), cv2.COLOR_RGB2BGR))[1].tofile(
            str(out / "overlays" / "srtee" / f"{stem}.jpg"))

        # per-component detections (cls 1 = mitral valve) in our record format
        dets = []
        n, lab, stats, cents = cv2.connectedComponentsWithStats(mv, 8)
        for c in range(1, n):
            area = int(stats[c, cv2.CC_STAT_AREA])
            if area < 8:
                continue
            comp = lab == c
            conf = float(max(probs[1][comp].mean(), probs[2][comp].mean()))
            dets.append({"cls": 1, "conf": round(conf, 4), "cx": round(float(cents[c][0]), 1),
                         "cy": round(float(cents[c][1]), 1), "area_pct": round(100 * area / (H * W), 2)})
        with open(rec_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "n_det": len(dets), "dets": dets}, ensure_ascii=False) + "\n")
        rows.append({"filename": p.name, "posterior_px": int((leaf == 1).sum()), "anterior_px": int((leaf == 2).sum())})
        if i % args.checkpoint_every == 0:
            print(f"  {i}/{len(imgs)}  {i/(time.time()-t0):.1f} img/s", flush=True)

    print(f"done {len(imgs)} (elapsed {(time.time()-t0)/60:.1f} min)")
    print("->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
