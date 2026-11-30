"""prelabel.py —— 用现有权重给新数据做「预标注」，人工只做修改。

为什么要它：手画多边形是最贵的环节。先让模型把大致轮廓画出来，你在 CVAT 里只拖动
几个点，比从零画快得多；模型不确定的帧还可以单独挑出来重点看。

产物是一个 CVAT 能直接导入的包（Ultralytics YOLO Segmentation 1.0 格式）：
    out/
    ├── data.yaml            # nc / names
    ├── train.txt            # 每行一张图的相对路径
    ├── images/train/*.jpg   # 原图（从目录复制或从视频抽帧）
    ├── labels/train/*.txt   # 归一化多边形，class x1 y1 x2 y2 ...
    ├── preview/*.jpg        # 叠加预览，方便先在本地扫一眼
    ├── review.csv           # 需要重点复核的帧（低置信/可疑）
    └── prelabel_report.json # 统计

用法：
    # 1) 给一批新图出预标注
    python prelabel.py --weights best.pt --source D:\\data\\new_frames --out prelabel_new

    # 2) 从视频抽帧并预标注
    python prelabel.py --weights best.pt --source case.avi --out prelabel_video --frame-stride 10

    # 3) 只挑"模型半信半疑"的帧：最适合做硬负样本（三尖瓣、瓣环、导管…）
    python prelabel.py --weights best.pt --source D:\\data\\mixed --out mining --review-band 0.25,0.60

    # 4) 打包给 CVAT 上传
    python prelabel.py ... --zip            # 生成 prelabel_new_cvat.zip（只含标签，不含图片）

导入 CVAT：Tasks -> 你的任务 -> Upload annotations -> 选 "Ultralytics YOLO Segmentation 1.0" -> 上传 zip。
**图片必须先在 CVAT 任务里，标注按文件名匹配。** 修正完照常导出，再走 prepare_dataset.py。

注意：
    * 预标注只是初稿。多边形边界大多需要微调，尤其是低对比度的卵圆孔。
    * 模型会继承训练时的错误（比如把相邻结构画成二尖瓣），所以**必须逐帧过一遍**，
      不要直接拿来训练——否则等于把错误放大。
    * 空帧也很有价值：`--keep-empty`（默认开）会保留没有检测的帧当负样本，
      正是压制误检需要的素材。
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml

from common import CLASS_NAMES, image_files, imread_unicode, imwrite_unicode, save_json
from inference import EchoSegmenter, FrameResult, InferenceConfig
from predict import open_video
from visualize import render_result

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".m4v", ".mpg", ".mpeg"}


# ---------------------------------------------------------------------------
# 多边形写盘
# ---------------------------------------------------------------------------
def polygon_line(cls: int, points_px: np.ndarray, width: int, height: int) -> str | None:
    """把像素多边形转成 YOLO-seg 的一行：class x1 y1 x2 y2 ...（归一化 0-1）。"""
    if points_px is None or len(points_px) < 3:
        return None
    pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    pts[:, 0] = np.clip(pts[:, 0] / max(1, width), 0.0, 1.0)
    pts[:, 1] = np.clip(pts[:, 1] / max(1, height), 0.0, 1.0)
    # 去掉连续重复点，CVAT 对退化多边形不友好
    keep = [pts[0]]
    for point in pts[1:]:
        if np.abs(point - keep[-1]).sum() > 1e-6:
            keep.append(point)
    if len(keep) < 3:
        return None
    body = " ".join(f"{value:.6f}" for value in np.asarray(keep).ravel())
    return f"{cls} {body}"


def labels_from_frame(frame: FrameResult, width: int, height: int) -> list[str]:
    lines: list[str] = []
    for detection in frame.detections:
        line = polygon_line(detection.cls, detection.structure.points_px, width, height)
        if line is not None:
            lines.append(line)
    return lines


# ---------------------------------------------------------------------------
# 输入
# ---------------------------------------------------------------------------
def collect_sources(source: Path, args: argparse.Namespace) -> tuple[list[tuple[str, np.ndarray]], str]:
    """返回 [(名字, BGR 图像)], 说明。目录读图，视频抽帧。"""
    if source.is_dir():
        files = image_files(source)
        if args.limit:
            files = files[: args.limit]
        items = []
        for path in files:
            image = imread_unicode(path)
            if image is not None:
                items.append((path.stem, image))
        return items, f"目录 {source}"

    if source.suffix.lower() in VIDEO_SUFFIXES:
        cap, temp_dir = open_video(source)
        if not cap.isOpened():
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)
            raise SystemExit(f"[error] 打不开视频：{source}")
        items = []
        index = 0
        try:
            while True:
                ok, image = cap.read()
                if not ok or image is None:
                    break
                index += 1
                if args.frame_stride > 1 and (index - 1) % args.frame_stride != 0:
                    continue
                items.append((f"{source.stem}_f{index:06d}", image))
                if args.max_frames and len(items) >= args.max_frames:
                    break
        finally:
            cap.release()
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)
        return items, f"视频 {source}（抽帧间隔 {args.frame_stride}）"

    image = imread_unicode(source)
    if image is None:
        raise SystemExit(f"[error] 读不到输入：{source}")
    return [(source.stem, image)], f"单图 {source}"


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def parse_band(text: str) -> tuple[float, float] | None:
    if not text:
        return None
    parts = [p.strip() for p in text.replace("-", ",").split(",") if p.strip()]
    if len(parts) != 2:
        raise SystemExit("[error] --review-band 写成 0.25,0.60")
    low, high = float(parts[0]), float(parts[1])
    if not (0.0 <= low < high <= 1.0):
        raise SystemExit("[error] --review-band 需要 0 <= low < high <= 1")
    return low, high


def build_zip(out: Path, include_images: bool) -> Path:
    """打成 CVAT 可导入的 zip（默认只含标签，图片留在 CVAT 任务里）。"""
    zip_path = out.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(out / "data.yaml", "data.yaml")
        for name in ("train.txt", "val.txt"):
            if (out / name).is_file():
                archive.write(out / name, name)
        for label in sorted((out / "labels").rglob("*.txt")):
            archive.write(label, label.relative_to(out).as_posix())
        if include_images:
            for image in sorted((out / "images").rglob("*.jpg")):
                archive.write(image, image.relative_to(out).as_posix())
    return zip_path


def run(args: argparse.Namespace) -> int:
    weights = Path(args.weights)
    if not weights.is_file():
        print(f"[error] 找不到权重：{weights}", file=sys.stderr)
        return 1
    band = parse_band(args.review_band)

    source = Path(args.source)
    items, description = collect_sources(source, args)
    if not items:
        print(f"[error] 没有可用图像：{source}", file=sys.stderr)
        return 1

    out = Path(args.out)
    images_dir = out / "images" / "train"
    labels_dir = out / "labels" / "train"
    preview_dir = out / "preview"
    for directory in (images_dir, labels_dir):
        directory.mkdir(parents=True, exist_ok=True)
    if args.preview:
        preview_dir.mkdir(parents=True, exist_ok=True)

    segmenter = EchoSegmenter(weights, imgsz=args.imgsz, device=args.device)
    cfg = InferenceConfig(
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        imgsz=args.imgsz,
        guided=False,
        min_area_px=args.min_area,
    )

    rows: list[dict] = []
    review: list[dict] = []
    written = 0
    skipped = 0
    print(f"输入: {description}（{len(items)} 帧）")
    for index, (stem, image) in enumerate(items, start=1):
        height, width = image.shape[:2]
        detections = segmenter.detect(image, cfg)
        frame = FrameResult(width=width, height=height)
        frame.detections = detections
        lines = labels_from_frame(frame, width, height)

        confs = [float(d.conf) for d in detections]
        top_conf = max(confs) if confs else 0.0
        # --review-band：只留下"模型半信半疑"的帧，用来做硬负样本挖掘
        if band is not None and not (band[0] <= top_conf < band[1]):
            skipped += 1
            continue
        if not lines and not args.keep_empty:
            skipped += 1
            continue

        imwrite_unicode(images_dir / f"{stem}.jpg", image)
        (labels_dir / f"{stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        written += 1

        if args.preview:
            canvas = render_result(image, frame)
            imwrite_unicode(preview_dir / f"{stem}.jpg", canvas)

        counts = {
            name: sum(1 for d in detections if d.cls == cls)
            for cls, name in enumerate(CLASS_NAMES)
        }
        row = {
            "stem": stem,
            "n_mitral": counts["mitral_valve"],
            "n_fossa": counts["fossa_ovalis"],
            "top_conf": round(top_conf, 4),
            "mean_conf": round(float(np.mean(confs)), 4) if confs else 0.0,
            "needs_review": bool(confs and top_conf < args.review_below),
        }
        rows.append(row)
        if row["needs_review"]:
            review.append(row)

        if index % 25 == 0 or index == len(items):
            print(f"  [{index}/{len(items)}] 已写 {written} 帧")

    # 汇总
    (out / "train.txt").write_text(
        "\n".join(f"images/train/{row['stem']}.jpg" for row in rows) + "\n", encoding="utf-8"
    )
    (out / "val.txt").write_text("", encoding="utf-8")
    with (out / "data.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(
            {
                "path": str(out.resolve()).replace("\\", "/"),
                "train": "images/train",
                "val": "images/train",
                "nc": len(CLASS_NAMES),
                "names": {index: name for index, name in enumerate(CLASS_NAMES)},
            },
            handle,
            allow_unicode=True,
            sort_keys=False,
        )

    with (out / "review.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["stem", "n_mitral", "n_fossa", "top_conf", "mean_conf", "needs_review"]
        )
        writer.writeheader()
        writer.writerows(rows)

    total_mitral = sum(row["n_mitral"] for row in rows)
    total_fossa = sum(row["n_fossa"] for row in rows)
    empty = sum(1 for row in rows if row["n_mitral"] == 0 and row["n_fossa"] == 0)
    report = {
        "weights": str(weights),
        "source": str(source),
        "config": {
            "conf": args.conf, "iou": args.iou, "imgsz": args.imgsz,
            "max_det": args.max_det, "min_area_px": args.min_area,
            "review_band": band, "review_below": args.review_below,
        },
        "frames_seen": len(items),
        "frames_written": written,
        "frames_skipped": skipped,
        "frames_empty": empty,
        "instances_mitral": total_mitral,
        "instances_fossa": total_fossa,
        "frames_needs_review": len(review),
        "review_top": review[:20],
    }
    save_json(out / "prelabel_report.json", report)

    if args.zip:
        zip_path = build_zip(out, args.zip_images)
        print(f"CVAT 包: {zip_path}")

    print(f"\n预标注完成 -> {out}")
    print(f"  帧：写入 {written}，跳过 {skipped}（共 {len(items)}）")
    print(f"  实例：mitral {total_mitral}，fossa {total_fossa}，空帧 {empty}")
    if empty and not args.keep_empty:
        print("  提示：空帧被丢掉了，但它们对压制误检很有用，考虑加 --keep-empty")
    print(f"  需重点复核（top_conf < {args.review_below}）：{len(review)} 帧 -> review.csv")
    print("  下一步：CVAT 里 Upload annotations 选 'Ultralytics YOLO Segmentation 1.0'，")
    print("          上传 zip（图片需已在任务里），逐帧修正后照常导出。")
    return 0


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="用现有 YOLO-seg 权重给新数据做预标注（产物可直接导入 CVAT）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--weights", required=True, help="YOLO-seg 权重，如 best.pt")
    parser.add_argument("--source", required=True, help="图像目录 / 视频文件 / 单张图像")
    parser.add_argument("--out", default="runs/prelabel", help="输出目录")
    parser.add_argument("--imgsz", type=int, default=1024, help="预标注建议用大尺寸，边界更准")
    parser.add_argument("--conf", type=float, default=0.25, help="写盘阈值；预标注可以调低到 0.15 多给候选")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--max-det", type=int, default=30)
    parser.add_argument("--min-area", type=float, default=150.0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--frame-stride", type=int, default=1, help="视频抽帧间隔")
    parser.add_argument("--max-frames", type=int, default=0, help="视频最多抽多少帧（0=全部）")
    parser.add_argument("--limit", type=int, default=0, help="目录模式只取前 N 张")
    parser.add_argument("--keep-empty", dest="keep_empty", action="store_true", default=True,
                        help="保留没有检测结果的帧（负样本，建议保留）")
    parser.add_argument("--drop-empty", dest="keep_empty", action="store_false")
    parser.add_argument("--review-band", default="",
                        help="只输出 top 置信度落在该区间的帧，如 0.25,0.60（硬负样本挖掘）")
    parser.add_argument("--review-below", type=float, default=0.45,
                        help="top 置信度低于该值的帧记入 review.csv")
    parser.add_argument("--preview", dest="preview", action="store_true", default=True,
                        help="保存叠加预览图")
    parser.add_argument("--no-preview", dest="preview", action="store_false")
    parser.add_argument("--zip", dest="zip", action="store_true", default=False,
                        help="额外生成 CVAT 可导入的 zip")
    parser.add_argument("--zip-images", dest="zip_images", action="store_true", default=False,
                        help="zip 里连图片一起打包（体积大，CVAT 一般不需要）")
    return parser


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
