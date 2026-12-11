"""Fine-tune YOLO11-seg on our own annotation export (any number of classes).

The project's train_seg.py hard-codes exactly two classes (mitral_valve, fossa_ovalis); our export
has four (adds mitral_reflection and tricuspid_valve), so this thin wrapper trains from data.yaml
as-is and writes a per-class validation report.

    python train_seg_ft.py --data ..\\dataset_v3 --model <warm start .pt> --imgsz 1024 --epochs 120

Augmentation policy (learned the hard way):
  * flips OFF (fliplr=0, flipud=0) - a mirrored TEE view is anatomically wrong, the model then
    learns the wrong side;
  * everything else (mosaic, copy_paste, shear, erasing, scale, rotate) is kept at a moderate
    level: it does not destroy the global arrangement enough to hurt, and it helps generalisation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(r"D:\APP\CLAW\echo-sam")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo11n-seg.pt", help="warm start weights")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--freeze", type=int, default=0, help="freeze the first N layers")
    ap.add_argument("--lr0", type=float, default=0.0002)
    ap.add_argument("--mosaic", type=float, default=0.3)
    ap.add_argument("--fliplr", type=float, default=0.0)
    ap.add_argument("--flipud", type=float, default=0.0)
    ap.add_argument("--copy-paste", type=float, default=0.1)
    ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--erasing", type=float, default=0.2)
    ap.add_argument("--scale", type=float, default=0.4)
    ap.add_argument("--degrees", type=float, default=5.0)
    ap.add_argument("--translate", type=float, default=0.1)
    ap.add_argument("--shear", type=float, default=2.0)
    ap.add_argument("--project", default=str(ROOT / "runs"))
    ap.add_argument("--name", default="ft_v1")
    ap.add_argument("--exist-ok", action="store_true")
    ap.add_argument("--no-val", action="store_true")
    args = ap.parse_args()

    spec = yaml.safe_load(Path(args.data, "data.yaml").read_text(encoding="utf-8"))
    names = spec.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    print(f"classes ({len(names)}): {names}", flush=True)

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(Path(args.data, "data.yaml").resolve()),
        epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
        workers=args.workers, patience=args.patience, optimizer="AdamW", lr0=args.lr0, lrf=0.01,
        freeze=args.freeze or None,
        cos_lr=True, warmup_epochs=3.0, weight_decay=0.0005, seed=0, deterministic=True,
        rect=False, cache=False,
        mosaic=args.mosaic, close_mosaic=10, copy_paste=args.copy_paste, degrees=args.degrees,
        translate=args.translate, scale=args.scale, shear=args.shear,
        fliplr=args.fliplr, flipud=args.flipud, mixup=args.mixup,
        hsv_h=0.015, hsv_s=0.3, hsv_v=0.3, erasing=args.erasing,
        overlap_mask=True, mask_ratio=4,
        plots=True, val=True, save=True,
        project=str(Path(args.project).resolve()), name=args.name, exist_ok=args.exist_ok,
        verbose=True,
    )

    save_dir = Path(args.project) / args.name
    best = save_dir / "weights" / "best.pt"
    report = {"classes": names, "best": str(best), "data": str(args.data), "imgsz": args.imgsz,
              "freeze": args.freeze, "lr0": args.lr0,
              "aug": {"mosaic": args.mosaic, "copy_paste": args.copy_paste, "mixup": args.mixup,
                      "erasing": args.erasing, "shear": args.shear, "scale": args.scale,
                      "degrees": args.degrees, "translate": args.translate,
                      "fliplr": args.fliplr, "flipud": args.flipud}}
    if not args.no_val and best.exists():
        metrics = YOLO(str(best)).val(data=str(Path(args.data, "data.yaml").resolve()),
                                      imgsz=args.imgsz, device=args.device, verbose=False, plots=False)
        box, seg = metrics.box, metrics.seg
        per_class = {}
        for i, n in enumerate(names):
            per_class[n] = {
                "box_P": round(float(box.p[i]), 4), "box_R": round(float(box.r[i]), 4),
                "box_mAP50": round(float(box.ap50[i]), 4), "box_mAP50_95": round(float(box.ap[i]), 4),
                "mask_P": round(float(seg.p[i]), 4), "mask_R": round(float(seg.r[i]), 4),
                "mask_mAP50": round(float(seg.ap50[i]), 4), "mask_mAP50_95": round(float(seg.ap[i]), 4),
            }
        report["overall"] = {"box_mAP50": round(float(box.map50), 4), "box_mAP50_95": round(float(box.map), 4),
                             "mask_mAP50": round(float(seg.map50), 4), "mask_mAP50_95": round(float(seg.map), 4)}
        report["per_class"] = per_class
        (save_dir / "val_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        lines = ["# validation", "", f"- weights: `{best}`", f"- data: `{args.data}` imgsz={args.imgsz}",
                 f"- freeze={args.freeze}, lr0={args.lr0}", "",
                 "| class | mask P | mask R | mask mAP50 | mask mAP50-95 |",
                 "| --- | --- | --- | --- | --- |"]
        for n, m in per_class.items():
            lines.append(f"| {n} | {m['mask_P']} | {m['mask_R']} | {m['mask_mAP50']} | {m['mask_mAP50_95']} |")
        lines += ["", f"overall mask mAP50 **{report['overall']['mask_mAP50']}**, "
                      f"mAP50-95 **{report['overall']['mask_mAP50_95']}**"]
        (save_dir / "val_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines[-2:]), flush=True)
    print(f"done -> {save_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
