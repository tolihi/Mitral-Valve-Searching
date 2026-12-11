"""SAM 2.1 segmentation of echo frames via automatic point prompts.

Why automatic prompts: the project's TEE YOLO11n-seg detector (trained on one probe / one patient
cohort) fires on only ~2% of SR-TEE frames and ~12% of EchoNet clips, so it cannot supply boxes for
these two datasets. Instead each frame is probed with a regular grid of point prompts, SAM 2.1 turns
every point into a mask, and the masks are de-duplicated into a handful of disjoint candidates that a
human can inspect and name.

Outputs per frame
  masks/<dataset>/<frame>.png    uint8 label map, value k = candidate k (1..K), 0 = background
  overlays/<dataset>/<frame>.jpg review image: coloured candidates + "#k score area%" labels
  records/<dataset>.jsonl        candidate table (score, area, bbox, centroid, intensity, timings)

Resumable: a frame whose mask PNG already exists is skipped unless --overwrite.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from proposals import propose_boxes

ROOT = Path(r"D:\APP\CLAW\echo-sam")
DATA = ROOT / "data"
IDX = ROOT / "index"

PALETTE = [
    (66, 66, 255),    # red
    (66, 220, 66),    # green
    (255, 160, 40),   # blue
    (60, 230, 240),   # yellow
    (230, 80, 220),   # magenta
    (40, 200, 255),   # amber
    (255, 120, 180),  # violet
    (120, 240, 160),  # mint
]


def imread(path: Path) -> np.ndarray | None:
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite(path: Path, img: np.ndarray, quality: int = 85) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def to_rgb_label(label: np.ndarray) -> np.ndarray:
    out = np.zeros(label.shape + (3,), dtype=np.uint8)
    for k in range(1, len(PALETTE) + 1):
        out[label == k] = PALETTE[k - 1]
    return out


def render(img: np.ndarray, label: np.ndarray, cands: list[dict], caption: list[str], alpha: float = 0.35) -> np.ndarray:
    out = img.copy()
    color = to_rgb_label(label)
    for k in range(1, len(cands) + 1):
        m = label == k
        if not m.any():
            continue
        out[m] = (1 - alpha) * out[m] + alpha * color[m]
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, PALETTE[(k - 1) % len(PALETTE)], 2, cv2.LINE_AA)
        ys, xs = np.nonzero(m)
        cx, cy = int(xs.mean()), int(ys.mean())
        tag = f"#{k}"
        cv2.putText(out, tag, (cx - 8, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, tag, (cx - 8, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # top caption
    for i, line in enumerate(caption):
        y = 16 + 15 * i
        cv2.putText(out, line, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, line, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # bottom legend strip: colour swatch + "#k score area%"
    if cands:
        lh = 16
        bar_h = lh * len(cands) + 4
        h, w = out.shape[:2]
        strip = out[h - bar_h : h].copy()
        out[h - bar_h : h] = (strip * 0.25).astype(np.uint8)
        for k, c in enumerate(cands, start=1):
            y = h - bar_h + 13 + lh * (k - 1)
            cv2.rectangle(out, (6, y - 10), (18, y + 2), PALETTE[(k - 1) % len(PALETTE)], -1)
            txt = f"#{k}[{c.get('kind', '?')}]  s={c['score']:.2f}  area={c['area_pct']:.1f}%  I={c.get('mean_intensity', 0):.0f}"
            cv2.putText(out, txt, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    if inter == 0:
        return 0.0
    return float(inter / (np.logical_or(a, b).sum() + 1e-9))


def sector_mask(gray: np.ndarray) -> np.ndarray:
    """Convex hull of the ultrasound fan.

    Everything outside it (probe dead zone, ECG strip, calipers, vendor text) is not anatomy,
    so candidates that live mostly outside the sector are discarded.
    """
    g = cv2.GaussianBlur(gray, (9, 9), 0)
    m = (g > 12).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.ones_like(gray, dtype=bool)
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m2 = (lab == idx).astype(np.uint8)
    cnts, _ = cv2.findContours(m2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.ones_like(gray, dtype=bool)
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    out = np.zeros_like(m2)
    cv2.drawContours(out, [hull], -1, 1, -1)
    return out.astype(bool)


def build_frames(dataset: str, per_video: int, limit: int) -> list[dict]:
    frames: list[dict] = []
    if dataset in ("echonet", "both"):
        for row in csv.DictReader(open(IDX / "echonet_videos.csv", encoding="utf-8")):
            n = int(row["n_frames"] or 0)
            if n <= 0:
                continue
            k = n if per_video <= 0 else min(per_video, n)
            idxs = sorted({int(round(x)) for x in np.linspace(0, n - 1, k)})
            for f in idxs:
                frames.append(
                    {
                        "dataset": "echonet",
                        "key": f"echonet/{row['class_folder']}/{Path(row['rel_path']).stem}_f{f:04d}",
                        "video": row["rel_path"],
                        "frame": f,
                        "view": row.get("view", ""),
                    }
                )
    if dataset in ("srtee", "both"):
        for row in csv.DictReader(open(IDX / "srtee_frames.csv", encoding="utf-8")):
            frames.append(
                {
                    "dataset": "srtee",
                    "key": f"srtee/{row['subset']}/{Path(row['rel_path']).stem}",
                    "video": row["rel_path"],
                    "frame": 0,
                    "view": row["subset"],
                }
            )
    if limit:
        frames = frames[:limit]
    return frames


def read_frame(frame: dict) -> np.ndarray | None:
    if frame["dataset"] == "srtee":
        return imread(DATA / frame["video"])
    cap = cv2.VideoCapture(str(DATA / frame["video"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame["frame"])
    ok, img = cap.read()
    cap.release()
    return img if ok else None


def point_grid(h: int, w: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Interior grid of point prompts, returned as (N,2) float array and labels vector."""
    ys = np.linspace(0.5 / stride, 1 - 0.5 / stride, stride)
    xs = np.linspace(0.5 / stride, 1 - 0.5 / stride, stride)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel() * w, gy.ravel() * h], axis=1).astype(np.float32)
    return pts, np.ones(len(pts), dtype=np.int32)


def select_candidates(
    masks: np.ndarray,
    scores: np.ndarray,
    max_keep: int,
    min_area: float,
    max_area: float,
    dup_iou: float,
    sector: np.ndarray | None = None,
    gray: np.ndarray | None = None,
    n_bright: int = 3,
    n_dark: int = 2,
) -> list[dict]:
    """Keep the most plausible *tissue* masks and the most plausible *cavity* masks.

    Echo anatomy splits into two intensity populations: echogenic structures (leaflets, septum,
    fossa) that are brighter than the frame median, and blood pools that are darker. Ranking purely
    by SAM's own score collapses onto whichever region is largest, so the two populations are ranked
    separately and labelled 'T' (tissue) / 'C' (cavity).
    """
    n = len(masks)
    flat = masks.reshape(n, -1)
    areas = flat.mean(axis=1)
    if sector is not None:
        sec = sector.ravel()
        inside = (flat & sec).sum(axis=1) / np.maximum(flat.sum(axis=1), 1)
        p50 = float(np.median(gray[sector])) if gray is not None else 60.0
        p90 = float(np.percentile(gray[sector], 90)) if gray is not None else 160.0
    else:
        inside = np.ones(n)
        p50 = float(np.median(gray)) if gray is not None else 60.0
        p90 = float(np.percentile(gray, 90)) if gray is not None else 160.0
    if gray is not None:
        g = gray.ravel()
        mean_i = (flat * g).mean(axis=1)
    else:
        mean_i = np.full(n, 128.0)
    span = max(p90 - p50, 1.0)

    order = np.argsort(-scores)
    pool: list[dict] = []
    for i in order:
        a = float(areas[i])
        if a < min_area or a > max_area:
            continue
        if inside[i] < 0.75:      # mask spills outside the ultrasound fan
            continue
        if mean_i[i] < 8:          # essentially black
            continue
        m = masks[i]
        if sector is not None and iou(m, sector) > 0.80:  # the fan itself is not anatomy
            continue
        if any(iou(m, p["mask"]) > dup_iou for p in pool):
            continue
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull_area = cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea))) if cnts else 0.0
        solidity = float(m.sum() / hull_area) if hull_area > 0 else 0.0
        bright_z = (float(mean_i[i]) - p50) / span
        # tissue: bright + thin/irregular; cavity: dark + compact
        t_score = 0.55 * float(scores[i]) + 0.9 * max(0.0, min(1.5, bright_z)) + 0.25 * (1 - min(1.0, solidity))
        c_score = 0.7 * float(scores[i]) + 0.6 * max(0.0, min(1.5, -bright_z)) + 0.15 * min(1.0, solidity)
        pool.append(
            {
                "mask": m,
                "score": float(scores[i]),
                "area_pct": round(100 * a, 2),
                "mean_intensity": round(float(mean_i[i]), 1),
                "bright_z": round(bright_z, 2),
                "solidity": round(solidity, 2),
                "t_score": round(t_score, 3),
                "c_score": round(c_score, 3),
            }
        )
        if len(pool) >= max_keep * 4:
            break

    bright = [p for p in pool if p["bright_z"] > 0.15]
    dark = [p for p in pool if p["bright_z"] <= 0.15]
    bright.sort(key=lambda p: -p["t_score"])
    dark.sort(key=lambda p: -p["c_score"])
    chosen = bright[:n_bright] + dark[:n_dark]
    # label ids: tissue first (stable, bright->dim), then cavity
    chosen.sort(key=lambda p: (p["bright_z"] <= 0.15, -p["t_score"] if p["bright_z"] > 0.15 else -p["c_score"]))
    for k, p in enumerate(chosen, start=1):
        p["id"] = k
        p["kind"] = "T" if p["bright_z"] > 0.15 else "C"
    return chosen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="both", choices=["echonet", "srtee", "both"])
    ap.add_argument("--out", default=str(ROOT / "out"))
    ap.add_argument("--sam", default=str(ROOT / "weights" / "sam2.1_b.pt"))
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=16, help="point grid is stride x stride (point mode)")
    ap.add_argument("--prompts", default="box", choices=["box", "point", "both"],
                    help="box = classical proposals refined by SAM (recommended); point = dense grid")
    ap.add_argument("--batch", type=int, default=24, help="points per decoder batch (VRAM guard)")
    ap.add_argument("--keep", type=int, default=5, help="max candidates per frame")
    ap.add_argument("--min-area", type=float, default=0.004)
    ap.add_argument("--max-area", type=float, default=0.45)
    ap.add_argument("--dup-iou", type=float, default=0.55)
    ap.add_argument("--min-score", type=float, default=0.20)
    ap.add_argument("--per-video", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--subset", default="", help="keep only frames whose key contains this string (e.g. /sim/)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max-overlay", type=int, default=960)
    ap.add_argument("--dry-run", action="store_true", help="only list frames")
    args = ap.parse_args()

    frames = build_frames(args.dataset, args.per_video, 0)
    if args.subset:
        frames = [f for f in frames if args.subset in f["key"]]
    if args.limit:
        frames = frames[: args.limit]
    print(f"frames: {len(frames)}", flush=True)
    if args.dry_run:
        for f in frames[:10]:
            print(" ", f)
        return 0

    out = Path(args.out)
    for sub in ("masks", "overlays", "records"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    import torch
    from ultralytics.models.sam import SAM2Predictor

    sp = SAM2Predictor(
        overrides=dict(
            model=args.sam, task="segment", mode="predict", imgsz=args.imgsz,
            conf=0.0, device=args.device, verbose=False, retina_masks=True, save=False,
        )
    )
    sp.setup_model()
    torch.set_grad_enabled(False)

    by_ds: dict[str, list] = {}
    for f in frames:
        by_ds.setdefault(f["dataset"], []).append(f)

    t_start = time.time()
    total_ok = 0
    for ds, items in by_ds.items():
        rec_path = out / "records" / f"{ds}.jsonl"
        done = set()
        if rec_path.exists() and not args.overwrite:
            for line in open(rec_path, encoding="utf-8"):
                try:
                    done.add(json.loads(line)["key"])
                except Exception:
                    pass
        todo = [f for f in items if f["key"] not in done]
        print(f"[{ds}] total={len(items)} done={len(done)} todo={len(todo)}", flush=True)
        t0 = time.time()
        n_ok = n_bad = 0
        with open(rec_path, "a", encoding="utf-8") as rec_f:
            for i, fr in enumerate(todo):
                img = read_frame(fr)
                if img is None:
                    n_bad += 1
                    continue
                h, w = img.shape[:2]
                t_frame = time.time()
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
                sector = sector_mask(gray)

                t_enc = time.time()
                cands: list[dict] = []
                label = np.zeros((h, w), np.uint8)
                proposals = propose_boxes(gray, sector) if args.prompts in ("box", "both") else []

                if proposals:
                    boxes = np.array([p["box"] for p in proposals], dtype=np.float32)
                    sp.set_image(img)
                    res = sp(bboxes=boxes, verbose=False)[0]
                    sp.reset_image()
                    if res.masks is not None and len(res.masks):
                        mdata = res.masks.data.cpu().numpy() > 0.5
                        scores = res.boxes.conf.cpu().numpy().astype(float)
                        for m, sc, p in zip(mdata, scores, proposals):
                            if m.shape != (h, w):
                                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                            area = float(m.mean())
                            bw = (p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1]) / float(h * w)
                            if area < args.min_area or area > args.max_area:
                                continue
                            if bw > 0 and not (0.15 <= area / bw <= 6.0):
                                continue           # SAM ran away from its prompt box
                            if iou(m, sector) > 0.80:
                                continue
                            if any(iou(m, c["mask"]) > 0.80 for c in cands):
                                continue
                            cands.append(
                                {
                                    "mask": m,
                                    "score": float(sc),
                                    "kind": p["kind"],
                                    "area_pct": round(100 * area, 2),
                                    "mean_intensity": round(float(gray[m].mean()), 1),
                                }
                            )
                elif args.prompts in ("point", "both"):
                    sp.set_image(img)
                    pts, lab = point_grid(h, w, args.stride)
                    m_list, s_list = [], []
                    for s0 in range(0, len(pts), args.batch):
                        cb = pts[s0 : s0 + args.batch]
                        cl = lab[s0 : s0 + args.batch]
                        rb = sp(points=cb, labels=cl, verbose=False)[0]
                        if rb.masks is not None and len(rb.masks):
                            m_list.append(rb.masks.data.cpu().numpy() > 0.5)
                            s_list.append(rb.boxes.conf.cpu().numpy().astype(float))
                    sp.reset_image()
                    if m_list:
                        mdata = np.concatenate(m_list, axis=0)
                        scores = np.concatenate(s_list, axis=0)
                        cands = select_candidates(
                            mdata, scores, args.keep, args.min_area, args.max_area, args.dup_iou,
                            sector=sector, gray=gray,
                        )
                t_enc = time.time() - t_enc

                cands = [c for c in cands if c["score"] >= args.min_score][: args.keep]
                for k, c in enumerate(cands, start=1):
                    label[c["mask"]] = k
                t_sel = 0.0

                stats = []
                for k, c in enumerate(cands, start=1):
                    m = label == k
                    ys, xs = np.nonzero(m)
                    if len(xs) == 0:
                        continue
                    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
                    stats.append(
                        {
                            "id": k,
                            "kind": c.get("kind", "?"),
                            "score": round(c["score"], 4),
                            "area_pct": c["area_pct"],
                            "bbox": [x0, y0, x1, y1],
                            "centroid": [int(xs.mean()), int(ys.mean())],
                            "mean_intensity": round(float(gray[m].mean()), 1),
                            "contrast": round(float(gray[m].mean() - gray[~m].mean()), 1),
                        }
                    )

                mask_path = out / "masks" / ds / (fr["key"].split("/", 1)[1].replace("/", "__") + ".png")
                mask_path.parent.mkdir(parents=True, exist_ok=True)
                ok, buf = cv2.imencode(".png", label)
                if ok:
                    buf.tofile(str(mask_path))

                caption = [fr["key"].split("/", 1)[1]]
                if fr["dataset"] == "echonet" and fr.get("view"):
                    caption.append(f"view {fr['view'][:28]}")
                caption.append(" ".join(f"#{s['id']}s{s['score']:.2f}a{s['area_pct']:.1f}" for s in stats) or "no candidate")
                ov = render(img, label, cands, caption)
                if args.max_overlay and max(ov.shape[:2]) > args.max_overlay:
                    sc = args.max_overlay / max(ov.shape[:2])
                    ov = cv2.resize(ov, (int(ov.shape[1] * sc), int(ov.shape[0] * sc)), interpolation=cv2.INTER_AREA)
                imwrite(out / "overlays" / ds / (mask_path.stem + ".jpg"), ov)

                rec_f.write(
                    json.dumps(
                        {
                            "key": fr["key"],
                            "dataset": ds,
                            "view": fr.get("view", ""),
                            "w": w,
                            "h": h,
                            "n_cand": len(stats),
                            "cands": stats,
                            "t_encode_prompt": round(t_enc, 4),
                            "t_select": round(t_sel, 4),
                            "t_frame": round(time.time() - t_frame, 4),
                        }
                    )
                    + "\n"
                )
                n_ok += 1
                total_ok += 1
                if (i + 1) % 20 == 0:
                    el = time.time() - t0
                    rate = (i + 1) / el
                    print(
                        f"[{ds}] {i + 1}/{len(todo)} {rate:.2f} fps eta {(len(todo) - i - 1) / max(rate, 1e-9) / 60:.1f} min "
                        f"cands={len(stats)} frame={time.time() - t_frame:.2f}s",
                        flush=True,
                    )
        print(f"[{ds}] done ok={n_ok} unreadable={n_bad} in {(time.time() - t0) / 60:.1f} min", flush=True)

    print(f"all done: {total_ok} frames in {(time.time() - t_start) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
