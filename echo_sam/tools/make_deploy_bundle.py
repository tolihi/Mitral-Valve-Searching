"""Pack everything needed to run the models on another computer.

    python make_deploy_bundle.py --out D:\\deploy\\echo_sam
    python make_deploy_bundle.py --out D:\\deploy\\echo_sam --zip D:\\deploy\\echo_sam.zip

What goes in (default):
  seg/ tools/ docs/ README.md requirements.txt      code + docs
  runs/ew*, runs/unet_nnunet_ew*, runs/route_eval    weights + metrics of the ew / ew1218 work
  weights/yolo11n-seg.pt, yolo11s-seg.pt             base weights (only needed for retraining)
  raw/ew1218/{2k,ew,1218}.zip                        raw data + annotations (rebuild datasets with tools)
  smoke/                                             10 val images + labels for a quick self-test
Not included (too big, rebuildable or not needed): data/, dataset_* images, _archive/, old dataset runs,
_nnunet_raw*/_nnunet_preprocessed* (rebuild with build_nnunet_dataset + plan_and_preprocess).
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(r"D:\APP\CLAW\echo-sam")
RUN_PATTERNS = ("ew", "unet_nnunet_ew", "unet_nnunet_1218", "route_eval")


def copy_tree(src: Path, dst: Path, exclude: tuple[str, ...] = ()) -> None:
    if not src.exists():
        return
    for p in src.rglob("*"):
        if p.is_dir():
            continue
        rel = p.relative_to(src)
        if any(part in exclude for part in rel.parts):
            continue
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--zip", default="", help="also create a zip of the bundle")
    ap.add_argument("--all-runs", action="store_true", help="include every run (default: only ew / ew1218)")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # code + docs
    for d in ("seg", "tools", "docs"):
        copy_tree(ROOT / d, out / d, exclude=("__pycache__",))
    for f in ("README.md", "requirements.txt"):
        if (ROOT / f).exists():
            shutil.copy2(ROOT / f, out / f)

    # runs
    runs = out / "runs"
    runs.mkdir()
    for rd in sorted((ROOT / "runs").iterdir()):
        if not rd.is_dir():
            continue
        if not args.all_runs and not rd.name.startswith(RUN_PATTERNS):
            continue
        dst = runs / rd.name
        dst.mkdir()
        copy_tree(rd, dst, exclude=("__pycache__",))
        # drop the bulky duplicate "last" checkpoints (best is what we use)
        for last in list(dst.rglob("last.pt")):
            last.unlink()
        print("run:", rd.name)

    # base weights (for retraining)
    w = out / "weights"
    w.mkdir(exist_ok=True)
    for name in ("yolo11n-seg.pt", "yolo11s-seg.pt"):
        p = ROOT / "weights" / name
        if p.exists():
            shutil.copy2(p, w / name)

    # raw data + annotations to rebuild datasets
    raw = out / "raw" / "ew1218"
    raw.mkdir(parents=True, exist_ok=True)
    for name in ("2k.zip", "ew.zip", "1218.zip"):
        p = ROOT / "ew1218" / name
        if p.exists():
            shutil.copy2(p, raw / name)

    # smoke test set: 10 val frames with their labels (from dataset_ew1218 if present, else dataset_ew)
    smoke_src = ROOT / "dataset_ew1218" if (ROOT / "dataset_ew1218" / "images" / "val").exists() else ROOT / "dataset_ew"
    smoke = out / "smoke"
    (smoke / "images").mkdir(parents=True, exist_ok=True)
    (smoke / "labels").mkdir(parents=True, exist_ok=True)
    for p in sorted((smoke_src / "images" / "val").glob("*.jpg"))[:10]:
        shutil.copy2(p, smoke / "images" / p.name)
        lp = smoke_src / "labels" / "val" / f"{p.stem}.txt"
        if lp.exists():
            shutil.copy2(lp, smoke / "labels" / lp.name)
    print("smoke frames:", len(list((smoke / "images").glob("*.jpg"))))

    # deploy readme
    (out / "DEPLOY_README.md").write_text(DEPLOY_README, encoding="utf-8")

    if args.zip:
        zpath = Path(args.zip)
        zpath.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for p in out.rglob("*"):
                if p.is_file():
                    z.write(p, p.relative_to(out))
        print("zip:", zpath, round(zpath.stat().st_size / 1048576, 1), "MB")

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1048576
    print(f"bundle: {out}  {total:.0f} MB")
    return 0


DEPLOY_README = r"""# echo-sam 迁移包

## 包里有什么

| 路径 | 内容 |
| --- | --- |
| `seg\` `tools\` `docs\` `README.md` `requirements.txt` | 代码、文档、依赖清单（与 GitHub 仓库 `echo_sam/` 同步） |
| `runs\ew_*`、`runs\ew1218_*`、`runs\unet_nnunet_ew*`、`runs\route_eval` | 权重和评测 JSON（当前工作用到的） |
| `weights\yolo11n-seg.pt`、`yolo11s-seg.pt` | 基础 YOLO 权重（只有重新训练才需要） |
| `raw\ew1218\*.zip` | tee_dedup 的 2k.zip 标注、1218 的 ew.zip 标注、1218.zip 图像（重建数据集用） |
| `smoke\` | 10 张验证帧 + 标签，用于自测 |

**不在包里**：`data\` 原始数据、`dataset_*` 的图像副本（可由 `raw` 里的 zip 重建）、`_archive\`、旧数据集的训练结果。

## 新电脑上安装环境

1. Python 3.10+（本机用的是 3.14）。
2. 有 NVIDIA GPU 时，先装对应 CUDA 的 torch（页面 https://pytorch.org/get-started/locally/）：
   `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`
3. `pip install -r requirements.txt`（ultralytics、segmentation-models-pytorch、timm、nnunetv2、opencv 等）。
   本机验证过的版本：torch 2.14.1+cu126、ultralytics 8.4.224、segmentation-models-pytorch 0.6.0、
   timm 1.0.22、nnunetv2 2.9.0、numpy 2.5.4、opencv-python 5.1.0.95。
4. 无 GPU 也能跑推理（YOLO / U-Net / ViT），只是慢；nnU-Net GPU 推荐。

## 加载权重（路径按实际改）

YOLO：
```python
from ultralytics import YOLO
m = YOLO(r"runs\ew_yolo11n_long\weights\best.pt")
r = m.predict(r"D:\new_frames", imgsz=1024, conf=0.25)
```

U-Net / ViT（smp）的权重是 dict：`{"state_dict": ..., "args": {...}}`，架构要从 `args` 读：
```python
import torch, segmentation_models_pytorch as smp
ck = torch.load(r"runs\ew_unet384\best.pt", map_location="cpu")
a = ck["args"]          # arch(unet/segformer), encoder(resnet34/mit_b0), classes, imgsz
```
直接复用 `tools\eval_routes.py` / `tools\eval_mv.py` 就能加载并评测（它们已处理这些细节）。

nnU-Net：模型不是单个文件，要整个文件夹
`runs\unet_nnunet_ew\Dataset502_Ew\nnUNetTrainer_20epochs__nnUNetPlans__2d\fold_0\checkpoint_best.safetensors`
+ 同级的 `plans.json`、`dataset.json`；预测前设置环境变量
```bat
set nnUNet_results=<包目录>\runs\unet_nnunet_ew
nnUNetv2_predict -i <输入文件夹> -o <输出文件夹> -d 502 -c 2d -f 0 -tr nnUNetTrainer_20epochs -chk checkpoint_best.safetensors --disable_tta
```
输入文件名须为 `<名字>_0000.png`（灰度 PNG）。

## 数据重建（只训练才需要）

数据集的 `data.yaml` 里是绝对路径 `D:\APP\CLAW\echo-sam\...`，换机器后要改；
或者直接用 `tools` 里的脚本重建：
```bat
python tools\build_ew_dataset.py --root ew1218 --out dataset_ew          # 需要 ew1218/tee_dedup/images + 2k.zip
python tools\build_ew1218_dataset.py --out dataset_ew1218 ...            # 需要 ew1218/1218 + ew.zip
python tools\precompute_masks.py --data dataset_ew --size 512
```
没有放进包的 `dataset_ew/images` 等图像副本，用 `raw\ew1218` 的 zip 或 `ew1218\tee_dedup\images` 重建。

## 快速自测

```bat
python tools\eval_routes.py --yolo runs\ew_yolo11n_long\weights\best.pt ^
    --unet runs\ew_unet384\best.pt --data <一个含 images/val 的 dataset> --out runs\route_eval
```
"""


if __name__ == "__main__":
    raise SystemExit(main())
