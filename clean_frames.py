"""clean_frames.py —— 批量清洗超声帧：抽帧、去界面文字、统一分辨率。

针对"从超声机屏幕采集"的帧：画面上往往有机器型号、增益/深度参数、心电条、
深度标尺等白色文字压在黑底上。这些对检测模型是纯干扰，而且不同机器位置还不一样，
所以不能靠固定裁剪框，而是**先找出真正的扇形回声区，把它以外全部置黑**。

处理流程：
    1. 按文件名排序，每 N 帧取 1 帧（默认 8）；
    2. 亮度阈值 -> 形态学闭运算 -> 取最大连通域 -> 凸包 -> 膨胀，得到"扇形区掩膜"；
    3. 掩膜外全部置黑（机器文字、心电条、标尺、彩色刻度条都会被去掉）；
    4. 等比缩放到目标分辨率，居中黑边填充（不拉伸、不变形）。

用法：
    :: 默认：每 8 帧取 1，目标分辨率自动取全量最小（本例 636x432）
    python clean_frames.py --source "D:\\data\\tee_dataset" --out "D:\\data\\tee_clean"

    :: 指定分辨率与抽帧间隔
    python clean_frames.py --source ... --out ... --every 8 --target 1024x768

    :: 不处理界面（只抽帧+缩放），或先看 10 张预览效果
    python clean_frames.py --source ... --out ... --no-mask-ui --preview 10

产物：
    out/images/*.jpg         清洗后的帧（文件名沿用原名）
    out/manifest.csv         逐帧记录：原尺寸、缩放比、置黑像素比例
    out/report.json          汇总统计（分辨率分布、抽帧数、置黑比例）
    out/preview/*.jpg        可选，处理前后对比图

注意：
    * 掩膜只去掉"扇形区以外"的内容；扇形内部如果压着测量卡尺/箭头，会保留。
    * 阈值（--threshold）对暗增益画面敏感：画面很暗时调小（如 25），噪声多时调大（如 45）。
    * 处理前建议先跑 --preview 10 目检，确认没有把解剖结构切掉。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from common import IMAGE_SUFFIXES, image_files, imread_unicode, imwrite_unicode, save_json


# ---------------------------------------------------------------------------
# 扇形区掩膜
# ---------------------------------------------------------------------------
def ui_mask(shape: tuple[int, int], gray: np.ndarray, border: float = 0.15, white: int = 200,
            max_area_frac: float = 0.02, expand: int = 3,
            image: np.ndarray | None = None, drop_color: bool = True) -> np.ndarray:
    """保守的界面去除：只删"贴着画面边缘 + 近白色/彩色 + 面积小"的连通块。

    超声机叠加的文字（型号、增益、心电条、标尺）几乎都满足这三个条件，而扇形回声区
    要么在画面中间、要么面积很大，不会被误删。回声是灰阶，所以**边缘带里的彩色像素**
    （角度弧、彩色刻度条）也能安全去掉。返回 255=保留 的掩膜。
    """
    height, width = shape
    keep = np.full((height, width), 255, np.uint8)
    band_x = max(2, int(width * border))
    band_y = max(2, int(height * border))

    # 边缘带掩膜
    band = np.zeros((height, width), np.uint8)
    band[:band_y, :] = 255
    band[height - band_y:, :] = 255
    band[:, :band_x] = 255
    band[:, width - band_x:] = 255

    remove = np.zeros((height, width), np.uint8)

    # 1) 近白色文字/标尺：灰阶 >= white，且平均亮度也很高（排除回声亮斑）
    bright = ((gray > white) & (band > 0)).astype(np.uint8) * 255
    if bright.any():
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
        limit_area = max_area_frac * width * height
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if area > limit_area:
                continue
            mean_gray = float(gray[labels == i].mean())
            if mean_gray < 180:
                continue                    # 灰扑扑的亮斑是解剖/伪影，不删
            remove[labels == i] = 255

    # 2) 边缘带里的彩色像素（回声是灰阶，彩色基本是界面元素）
    if drop_color and image is not None and image.ndim == 3:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        colored = ((hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 80) & (band > 0)).astype(np.uint8) * 255
        if colored.any():
            ck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            remove = cv2.bitwise_or(remove, cv2.morphologyEx(colored, cv2.MORPH_CLOSE, ck))

    if remove.any() and expand > 0:
        ek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (expand * 2 + 1, expand * 2 + 1))
        remove = cv2.dilate(remove, ek, iterations=1)
    keep[remove > 0] = 0
    return keep


def sector_mask(gray: np.ndarray, threshold: int, close_ksize: int = 25, dilate: int = 9) -> np.ndarray:
    """激进策略：取最大连通域求凸包，凸包外全部置黑。

    对"扇形整块都较亮"的界面截图效果好，但对扇形下部很暗的画面会切掉解剖结构，
    所以默认不用，只在 --mask-mode sector 时启用。
    """
    bright = (gray > threshold).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    closed = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if count <= 1:
        return np.full_like(gray, 255)
    areas = stats[1:, cv2.CC_STAT_AREA]
    biggest = 1 + int(np.argmax(areas))

    component = (labels == biggest).astype(np.uint8) * 255
    points = cv2.findNonZero(component)
    if points is None or len(points) < 10:
        return np.full_like(gray, 255)

    hull = cv2.convexHull(points)
    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask, hull, 255)
    if dilate > 0:
        dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate))
        mask = cv2.dilate(mask, dk, iterations=1)
    return mask


def build_mask(args: argparse.Namespace, image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    if args.mask_mode == "ui":
        return ui_mask((height, width), gray, args.border, args.white,
                       image=image, drop_color=args.drop_color)
    if args.mask_mode == "sector":
        return sector_mask(gray, args.threshold, args.close, args.dilate)
    # both：先保守去界面，再用扇形掩膜兜底
    first = ui_mask((height, width), gray, args.border, args.white,
                    image=image, drop_color=args.drop_color)
    cleaned = cv2.bitwise_and(image, image, mask=first)
    gray2 = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY)
    second = sector_mask(gray2, args.threshold, args.close, args.dilate)
    return cv2.bitwise_and(first, second)


def resize_letterbox(image: np.ndarray, target_w: int, target_h: int) -> tuple[np.ndarray, float]:
    """等比缩放到目标尺寸，居中黑边填充。返回 (图, 缩放比)。"""
    height, width = image.shape[:2]
    scale = min(target_w / width, target_h / height)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas, scale


# ---------------------------------------------------------------------------
# 分辨率统计
# ---------------------------------------------------------------------------
def size_census(files: list[Path]) -> Counter:
    from PIL import Image

    counter: Counter = Counter()
    for path in files:
        try:
            with Image.open(path) as handle:
                counter[handle.size] += 1        # (width, height)
        except Exception:
            counter[(0, 0)] += 1
    return counter


def resolve_target(target: str, census: Counter) -> tuple[int, int]:
    if target.lower() == "min":
        valid = [size for size in census if size[0] > 0 and size[1] > 0]
        if not valid:
            raise SystemExit("[error] 读不到任何分辨率为 0 的图像")
        width = min(size[0] for size in valid)
        height = min(size[1] for size in valid)
        return width, height
    text = target.lower().replace("*", "x").replace(" ", "")
    if "x" not in text:
        raise SystemExit("[error] --target 写成 min 或 宽x高（如 640x480）")
    width, height = text.split("x", 1)
    return int(width), int(height)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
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
    files.sort()

    selected = files[:: max(1, args.every)]
    if args.limit:
        selected = selected[: args.limit]

    print(f"输入: {source}（{len(files)} 帧）")
    print(f"抽帧: 每 {args.every} 帧取 1 -> {len(selected)} 帧")

    census = size_census(files)
    target_w, target_h = resolve_target(args.target, census)
    print(f"分辨率分布（原始）：{dict(census.most_common(6))}")
    print(f"目标分辨率：{target_w}x{target_h}" + ("（全量最小）" if args.target.lower() == "min" else ""))

    out = Path(args.out)
    images_dir = out / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out / "preview"
    if args.preview:
        preview_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    masked_ratio: list[float] = []
    failed = 0
    for index, path in enumerate(selected, start=1):
        image = imread_unicode(path)
        if image is None:
            failed += 1
            continue
        original_h, original_w = image.shape[:2]
        removed = 0.0
        if args.mask_ui:
            mask = build_mask(args, image)
            removed = float(1.0 - (mask > 0).mean())
            image = cv2.bitwise_and(image, image, mask=mask)
            masked_ratio.append(removed)

        processed, scale = resize_letterbox(image, target_w, target_h)
        imwrite_unicode(images_dir / path.name, processed)

        rows.append({
            "name": path.name,
            "orig_w": original_w,
            "orig_h": original_h,
            "scale": round(scale, 4),
            "masked_ratio": round(removed, 4),
        })

        if args.preview and index <= args.preview:
            original = imread_unicode(path)
            if original is not None:
                left_scale = target_h / original.shape[0]
                left = cv2.resize(
                    original,
                    (max(1, int(round(original.shape[1] * left_scale))), target_h),
                    interpolation=cv2.INTER_AREA,
                )
                canvas = np.hstack([left, processed])
                imwrite_unicode(preview_dir / f"{path.stem}_compare.jpg", canvas)

        if index % 200 == 0 or index == len(selected):
            print(f"  [{index}/{len(selected)}] 已处理")

    with (out / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["name", "orig_w", "orig_h", "scale", "masked_ratio"])
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "source": str(source),
        "frames_total": len(files),
        "every": args.every,
        "frames_selected": len(selected),
        "frames_written": len(rows),
        "frames_failed": failed,
        "target_size": [target_w, target_h],
        "target_rule": args.target,
        "mask_ui": args.mask_ui,
        "threshold": args.threshold,
        "source_sizes": {f"{w}x{h}": c for (w, h), c in census.most_common()},
        "masked_ratio": {
            "mean": round(float(np.mean(masked_ratio)), 4) if masked_ratio else 0.0,
            "p50": round(float(np.median(masked_ratio)), 4) if masked_ratio else 0.0,
            "max": round(float(np.max(masked_ratio)), 4) if masked_ratio else 0.0,
        },
    }
    save_json(out / "report.json", report)

    print(f"\n完成 -> {images_dir}")
    print(f"  写入 {len(rows)} 帧，失败 {failed}")
    if masked_ratio:
        print(f"  置黑比例 均值 {report['masked_ratio']['mean'] * 100:.1f}%"
              f"，中位 {report['masked_ratio']['p50'] * 100:.1f}%"
              f"，最大 {report['masked_ratio']['max'] * 100:.1f}%")
    print(f"  清单 {out / 'manifest.csv'}")
    print(f"  报告 {out / 'report.json'}")
    if args.preview:
        print(f"  对比图 {preview_dir}（前 {args.preview} 张）")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="抽帧 + 去界面文字 + 统一分辨率",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", required=True, help="原始帧目录")
    parser.add_argument("--out", required=True, help="输出目录")
    parser.add_argument("--every", type=int, default=8, help="每 N 帧取 1 帧")
    parser.add_argument("--target", default="min",
                        help="目标分辨率：min=全量最小，或 宽x高（如 640x480）")
    parser.add_argument("--mask-ui", dest="mask_ui", action="store_true", default=True,
                        help="去掉机器文字/心电条/标尺")
    parser.add_argument("--no-mask-ui", dest="mask_ui", action="store_false")
    parser.add_argument("--mask-mode", default="ui", choices=["ui", "sector", "both"],
                        help="ui=只删边缘小亮块（保守，推荐）；sector=凸包外全置黑（激进）；both=两者叠加")
    parser.add_argument("--border", type=float, default=0.15, help="边缘带宽度（占画面比例）")
    parser.add_argument("--white", type=int, default=200, help="判定为界面文字的白度阈值")
    parser.add_argument("--no-color", dest="drop_color", action="store_false", default=True,
                        help="不去除边缘带里的彩色界面元素（角度弧、彩色刻度条）")
    parser.add_argument("--threshold", type=int, default=35, help="sector 模式的亮度阈值，画面暗时调小")
    parser.add_argument("--close", type=int, default=25, help="sector 模式闭运算核大小")
    parser.add_argument("--dilate", type=int, default=9, help="sector 模式掩膜膨胀像素")
    parser.add_argument("--recursive", action="store_true", help="递归子目录")
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 帧（调试）")
    parser.add_argument("--preview", type=int, default=0, help="输出前 N 张处理前后对比图")
    return parser


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
