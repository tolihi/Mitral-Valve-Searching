"""rebase_paths.py —— 把数据集 data.yaml 里的绝对路径改写成本机当前位置。

为什么需要：`prepare_dataset.py` 写出的 `data.yaml` 里 `path:` 是绝对路径
（例如 `D:/桌面/claw/echo-relation-seg/dataset_tee`）。把项目拷到另一台机器、
或者换个盘符之后，ultralytics 会按旧路径找图像，直接报找不到文件。

用法：
    :: 自动修：把指定目录下所有 data.yaml 的 path 改成本机绝对路径
    python rebase_paths.py --root "E:\\your\\echo-relation-seg"

    :: 只打印将要改什么，不落盘
    python rebase_paths.py --root "E:\\your\\echo-relation-seg" --dry-run

    :: 只处理某几个数据集
    python rebase_paths.py --root . --only dataset_tee dataset_tee_group

做两件事：
    1. `path:` 改成该 yaml 所在目录的绝对路径；
    2. 同时把 Windows 反斜杠统一成正斜杠（跨平台更稳）。
其它字段（train/val/nc/names）原样保留。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml


def fix_one(yaml_path: Path, dry_run: bool) -> str:
    try:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        return f"[skip] {yaml_path}: 解析失败（{exc}）"

    if not isinstance(data, dict) or "path" not in data:
        return f"[skip] {yaml_path}: 没有 path 字段"

    old = str(data.get("path", ""))
    new = str(yaml_path.parent.resolve()).replace("\\", "/")
    if old.replace("\\", "/") == new:
        return f"[ok]   {yaml_path}: 已经是本机路径"

    data["path"] = new
    if dry_run:
        return f"[dry]  {yaml_path}\n         {old}  ->  {new}"

    with yaml_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, allow_unicode=True, sort_keys=False)
    return f"[fix]  {yaml_path}\n         {old}  ->  {new}"


def run(args: argparse.Namespace) -> int:
    root = Path(args.root)
    if not root.is_dir():
        print(f"[error] 找不到目录：{root}", file=sys.stderr)
        return 1

    targets = sorted(root.rglob("data.y*ml"))
    if args.only:
        wanted = {name.strip() for name in args.only}
        targets = [p for p in targets if p.parent.name in wanted or p.name in wanted]
    if not targets:
        print(f"[error] 在 {root} 下没找到 data.yaml", file=sys.stderr)
        return 1

    print(f"扫描 {root}：找到 {len(targets)} 个 data.yaml")
    fixed = 0
    for yaml_path in targets:
        message = fix_one(yaml_path, args.dry_run)
        print(message)
        if message.startswith("[fix]"):
            fixed += 1

    print(f"\n完成：修改 {fixed} 个" + ("（dry-run，未落盘）" if args.dry_run else ""))
    if fixed and not args.dry_run:
        print("下一步：随便跑一次 predict/evaluate 验证，例如")
        print("  python evaluate.py --weights <权重> --data <数据集目录> --split val --no-relation")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="把 data.yaml 的 path 改成本机绝对路径（迁移/换盘后用）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--root", required=True, help="项目根目录（会递归查找 data.yaml）")
    parser.add_argument("--only", nargs="*", default=None,
                        help="只处理这些数据集目录名，如 dataset_tee dataset_tee_group")
    parser.add_argument("--dry-run", action="store_true", help="只打印，不改文件")
    return parser


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
