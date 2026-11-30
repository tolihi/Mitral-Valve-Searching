"""dedupe_frames.py —— 删重复帧：原图不动，只按内容相似度去重。

为什么不用"每 N 帧取 1"：扫查时探头可能停住、也可能缓慢移动，固定步长要么删多了
（把不同切面删掉）要么删少了（同一画面留着几十份）。这里改成内容判定：

    每帧缩成 64x64 灰度缩略图，和**上一张保留帧**比平均绝对差（MAD）。
    差值 < 阈值 -> 判为重复，跳过；否则保留并成为新的参照。

这样"停住不动"的一段只保留第一帧，"连续变化"的一段全部保留，自动适应扫查节奏。

产物（原图逐字节复制，不做任何像素修改）：
    out/images/*.jpg        去重后的帧
    out/duplicates.csv      被删掉的帧清单：文件名、参照帧、MAD 值
    out/report.json         统计（保留/删除数、MAD 分布、阈值）

用法：
    :: 默认阈值 5.0（灰度级，64x64 缩略图上的平均绝对差）
    python dedupe_frames.py --source "D:\\data\\tee_dataset" --out "D:\\data\\tee_dedup"

    :: 想保留更多细节（删得更少）就把阈值调小
    python dedupe_frames.py ... --threshold 2.5

    :: 只想看统计、不落盘
    python dedupe_frames.py ... --report-only

    :: 还要额外抽稀（去重后再每 N 帧取 1）
    python dedupe_frames.py ... --every 2
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from common import IMAGE_SUFFIXES, image_files, save_json


def load_thumb(path: Path, size: int) -> np.ndarray | None:
    """快速读取 64x64 灰度缩略图（JPEG 用 draft 降低解码分辨率，快很多）。"""
    try:
        with Image.open(path) as image:
            image.draft("L", (size * 4, size * 4))
            gray = image.convert("L")
            if gray.size != (size, size):
                gray = gray.resize((size, size), Image.BILINEAR)
            return np.asarray(gray, dtype=np.float32)
    except Exception:
        return None


def mad(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean())


def percentile(values: list[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    index = min(len(ordered) - 1, max(0, int(round(ratio * (len(ordered) - 1)))))
    return float(ordered[index])


def run(args: argparse.Namespace) -> int:
    source = Path(args.source)
    if not source.is_dir():
        print(f"[error] 找不到目录：{source}", file=sys.stderr)
        return 1
    files = (
        sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if args.recursive
        else image_files(source)
    )
    if not files:
        print(f"[error] 目录里没有图像：{source}", file=sys.stderr)
        return 1

    print(f"输入: {source}（{len(files)} 帧）")
    out = Path(args.out)
    images_dir = out / "images"
    if not args.report_only:
        images_dir.mkdir(parents=True, exist_ok=True)

    kept: list[Path] = []
    duplicates: list[dict] = []
    kept_thumb: np.ndarray | None = None
    kept_name = ""
    diffs: list[float] = []
    unreadable: list[str] = []
    written = 0

    for index, path in enumerate(files, start=1):
        thumb = load_thumb(path, args.size)
        if thumb is None:
            unreadable.append(path.name)
            continue

        if kept_thumb is None:
            diff = float("nan")
            duplicate = False
        else:
            diff = mad(thumb, kept_thumb)
            diffs.append(diff)
            duplicate = diff < args.threshold

        if duplicate:
            duplicates.append({
                "name": path.name,
                "reference": kept_name,
                "mad": round(diff, 3),
            })
        else:
            if args.every > 1 and len(kept) % args.every != 0:
                # 先按内容去重，再按步长抽稀（可选）
                duplicates.append({
                    "name": path.name,
                    "reference": kept_name,
                    "mad": round(diff, 3) if diff == diff else 0.0,
                })
            else:
                kept.append(path)
                kept_thumb = thumb
                kept_name = path.name
                if not args.report_only:
                    shutil.copy2(path, images_dir / path.name)
                    written += 1

        if index % 2000 == 0 or index == len(files):
            print(f"  [{index}/{len(files)}] 保留 {len(kept)}，删除 {len(duplicates)}")

    if not args.report_only:
        with (out / "duplicates.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["name", "reference", "mad"])
            writer.writeheader()
            writer.writerows(duplicates)

    report = {
        "source": str(source),
        "frames_total": len(files),
        "frames_kept": len(kept),
        "frames_removed": len(duplicates),
        "frames_unreadable": len(unreadable),
        "remove_ratio": round(len(duplicates) / max(1, len(kept) + len(duplicates)), 4),
        "threshold": args.threshold,
        "thumb_size": args.size,
        "every": args.every,
        "report_only": bool(args.report_only),
        "mad_stats": {
            "p10": round(percentile(diffs, 0.10), 2),
            "p50": round(percentile(diffs, 0.50), 2),
            "p90": round(percentile(diffs, 0.90), 2),
            "max": round(max(diffs), 2) if diffs else 0.0,
        },
    }
    save_json(out / "report.json", report)

    print(f"\n去重完成：保留 {len(kept)} / {len(files)}，删除 {len(duplicates)}"
          f"（{report['remove_ratio'] * 100:.1f}%）")
    if diffs:
        print(f"  MAD 分布：p10 {report['mad_stats']['p10']}，p50 {report['mad_stats']['p50']}，"
              f"p90 {report['mad_stats']['p90']}，max {report['mad_stats']['max']}"
              f"（阈值 {args.threshold}）")
    print(f"  对照方法：把相邻帧 MAD 和经验阈值比，阈值越小保留越多")
    if unreadable:
        print(f"  读不了的帧：{len(unreadable)}", file=sys.stderr)
    if args.report_only:
        print("  --report-only：未写文件，只出报告")
    else:
        print(f"  输出 {images_dir}（{written} 帧，原图逐字节复制）")
        print(f"  清单 {out / 'duplicates.csv'}")
        print(f"  报告 {out / 'report.json'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="按内容相似度删重复帧（原图不做任何修改）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", required=True, help="原始帧目录")
    parser.add_argument("--out", required=True, help="输出目录")
    parser.add_argument("--threshold", type=float, default=5.0,
                        help="MAD 阈值（64x64 灰度缩略图）；调小删得少，调大删得多")
    parser.add_argument("--size", type=int, default=64, help="缩略图边长")
    parser.add_argument("--every", type=int, default=1, help="去重后再每 N 帧取 1（1=不抽稀）")
    parser.add_argument("--recursive", action="store_true", help="递归子目录")
    parser.add_argument("--report-only", dest="report_only", action="store_true",
                        help="只统计不落盘")
    return parser


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
