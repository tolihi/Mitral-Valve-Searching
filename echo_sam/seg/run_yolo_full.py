"""Full-dataset inference with the fine-tuned detector: class-named masks + relation hints.

    python run_yolo_full.py --weights <best.pt> --dataset srtee --out out_ft
    python run_yolo_full.py --weights <best.pt> --dataset echonet --per-video 8 --out out_ft --imgsz 768

Per frame it writes
  masks/<ds>/<frame>.png    1 mitral_valve, 2 fossa_ovalis, 3 reflection, 4 tricuspid
  overlays/<ds>/<frame>.jpg contours and, when one structure is missing, an arrow to where the
                            other one is expected (relative geometry from the training labels)
  records/<ds>.jsonl        detections + relation_hint

Duplicate suppression: a thin leaflet often fires twice (one tight mask, one loose). Detections of
the same class whose masks overlap heavily, or where one is almost contained in the other, are
collapsed to the higher-confidence one.

Resumable: frames already in the jsonl are skipped unless --overwrite.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import relation_hint
import run_seg as R

ROOT = Path(r"D:\APP\CLAW\echo-sam")
COLORS = {1: (60, 60, 255), 2: (60, 220, 60), 3: (255, 120, 60), 4: (230, 80, 220)}
NAMES = {1: "mitral_valve", 2: "fossa_ovalis", 3: "mitral_reflection", 4: "tricuspid_valve"}


def canon(name: str) -> int:
    """Map a dataset class name onto the output label id (0 = drop).

    Order matters: 'mitral reflection' must be tested before the generic 'mitral' case, otherwise
    reflections get written as mitral valve (they look alike, which is the whole problem).
    """
    n = (name or "").lower()
    if "reflection" in n or "mirror" in n:
        return 3
    if "tricuspid" in n:
        return 4
    if "mitral" in n:
        return 1
    if "fossa" in n:
        return 2
    return 0


def render(img, label, dets) -> np.ndarray:
    vis = img.copy()
    for k, col in COLORS.items():
        m = label == k
        if not m.any():
            continue
        vis[m] = (0.55 * vis[m] + 0.45 * np.array(col, np.uint8)).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, col, 2, cv2.LINE_AA)
    y = 16
    for d in dets[:6]:
        line = f"{NAMES[d['cls']]} {d['conf']:.2f} area={d['area_pct']:.1f}%"
        cv2.putText(vis, line, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, line, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS[d["cls"]], 1, cv2.LINE_AA)
        y += 15
    return vis


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--dataset", default="srtee", choices=["echonet", "srtee", "both"])
    ap.add_argument("--input-dir", default="", help="run on an arbitrary folder of images instead of the indexed datasets")
    ap.add_argument("--subset", default="")
    ap.add_argument("--per-video", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--dup-iou", type=float, default=0.55, help="duplicate mask IoU threshold")
    ap.add_argument("--dup-contain", type=float, default=0.80, help="containment ratio treated as duplicate")
    ap.add_argument("--no-relation", action="store_true", help="disable the missing-structure direction hint")
    ap.add_argument("--relgeom", default=str(ROOT / "runs" / "v2_relgeom.json"))
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=str(ROOT / "out_ft"))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max-overlay", type=int, default=960)
    args = ap.parse_args()

    offsets = relation_hint.load_offsets(args.relgeom)
    print("relation offsets:", {k: v for k, v in offsets.items() if isinstance(v, tuple)}, flush=True)

    from ultralytics import YOLO

    model = YOLO(args.weights)
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    print("classes:", names, flush=True)

    if args.input_dir:
        indir = Path(args.input_dir)
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        imgs = sorted(p for p in indir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
        frames = [{"dataset": "srtee", "key": f"srtee/folder/{p.stem}", "video": str(p),
                   "frame": 0, "view": "folder"} for p in imgs]
        print(f"input-dir: {indir} -> {len(frames)} images", flush=True)
    else:
        frames = R.build_frames(args.dataset, args.per_video, 0)
        if args.subset:
            frames = [f for f in frames if args.subset in f["key"]]
    if args.limit:
        frames = frames[: args.limit]
    print(f"frames: {len(frames)}", flush=True)

    out = Path(args.out)
    by_ds: dict[str, list] = {}
    for f in frames:
        by_ds.setdefault(f["dataset"], []).append(f)

    for ds, items in by_ds.items():
        rec_path = out / "records" / f"{ds}.jsonl"
        rec_path.parent.mkdir(parents=True, exist_ok=True)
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
        with open(rec_path, "a", encoding="utf-8") as rf:
            for i, fr in enumerate(todo):
                img = R.read_frame(fr)
                if img is None:
                    continue
                h, w = img.shape[:2]
                t = time.time()
                res = model.predict(img, imgsz=args.imgsz, conf=args.conf, verbose=False,
                                    device=args.device, retina_masks=True)[0]
                label = np.zeros((h, w), np.uint8)
                dets: list[dict] = []
                if res.masks is not None and len(res.masks):
                    md = res.masks.data.cpu().numpy()
                    cf = res.boxes.conf.cpu().numpy()
                    cl = res.boxes.cls.cpu().numpy().astype(int)
                    for m, c, k in zip(md, cf, cl):
                        cid = canon(names.get(int(k), ""))
                        if cid == 0:
                            continue
                        m = m > 0.5
                        if m.shape != (h, w):
                            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                        ys, xs = np.nonzero(m)
                        dets.append({"cls": cid, "conf": float(c), "mask": m,
                                     "cx": float(xs.mean()) if len(xs) else 0.0,
                                     "cy": float(ys.mean()) if len(ys) else 0.0,
                                     "area_pct": round(100 * float(m.mean()), 2)})
                    dets = relation_hint.suppress_duplicates(dets, args.dup_iou, args.dup_contain)
                    for d in dets:
                        label[d["mask"]] = d["cls"]

                rhint = None if args.no_relation else relation_hint.hint(dets, w, h, offsets)
                plain = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items() if k != "mask"}
                         for d in dets]

                stem = fr["key"].split("/", 1)[1].replace("/", "__")
                (out / "masks" / ds).mkdir(parents=True, exist_ok=True)
                cv2.imencode(".png", label)[1].tofile(str(out / "masks" / ds / f"{stem}.png"))
                vis = render(img, label, plain)
                if rhint:
                    relation_hint.draw_hint(vis, rhint)
                if args.max_overlay and max(vis.shape[:2]) > args.max_overlay:
                    s = args.max_overlay / max(vis.shape[:2])
                    vis = cv2.resize(vis, (int(vis.shape[1] * s), int(vis.shape[0] * s)), interpolation=cv2.INTER_AREA)
                (out / "overlays" / ds).mkdir(parents=True, exist_ok=True)
                cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 85])[1].tofile(
                    str(out / "overlays" / ds / f"{stem}.jpg"))

                rec = {"key": fr["key"], "n_det": len(plain), "dets": plain, "t": round(time.time() - t, 3)}
                if rhint:
                    rec["relation_hint"] = rhint
                rf.write(json.dumps(rec) + "\n")

                if (i + 1) % 50 == 0:
                    el = time.time() - t0
                    rate = (i + 1) / el
                    print(f"[{ds}] {i+1}/{len(todo)} {rate:.1f} fps eta {(len(todo)-i-1)/max(rate,1e-6)/60:.1f} min",
                          flush=True)
        print(f"[{ds}] done in {(time.time()-t0)/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
