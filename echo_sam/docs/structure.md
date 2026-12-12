
## 目录结构（整理后）

```
echo-sam\
├── data\              原始数据：EchoNet-TEEView（520 段）、SR-TEE（20,677 帧）        1.3 GB
├── dataset_v4\        当前训练集：2,102 帧（1,348 标注 + 754 空帧），3 类               144 MB
├── out_v4_full\       全量推理产物：masks / overlays / records / hints.csv             954 MB
├── prelabel_srtee\    给 CVAT 的自动标注包（cvat_full\*.xml、labels、review.csv、拼图）   17 MB
├── runs\              训练权重：ann4_v1 / v2_layout / v3_n / v3_s / v4_n              111 MB
├── weights\           SAM 2.1-b（150 MB）+ SAM 3.1（3.3 GB）                          3.5 GB
├── seg\               推理/训练/标注工具脚本
├── tools\             数据集构建、CVAT 转换、统计、导出
├── docs\report.md     全部实验记录（含 SAM2/SAM3 评测、v2–v4 指标）
├── index\             帧索引 csv（可由 tools/build_index.py 重建）
├── _archive\          已归档的一次性产物                                            963 MB
├── 启动标注工具.cmd    本地网页标注（http://127.0.0.1:8123）
└── 训练与全量推理.cmd  一键：建数据集 → 微调 → 全量推理
```

### `_archive/` 里是什么

| 子目录 | 内容 | 还需要吗 |
| --- | --- | --- |
| `sam_runs/` | 早期 SAM 2.1 / SAM 3 的试验输出（扇形候选、AMG、解剖标注尝试） | 只作证据，可删 |
| `experiments/` | 各轮跨域测试、演示图 | 可删 |
| `datasets_old/` | dataset_ft / v2 / v3 / ann4（旧版本数据集） | 可由 `tools/build_from_export.py` 重建 |
| `annotations_raw/` | 两次 CVAT 导出的解包结果（`_annot_in*`） | 原始 zip 还在 `D:\APP\annotation.zip` |

确认不需要后，`Remove-Item _archive -Recurse` 可回收约 0.96 GB；
`weights\sam3.1_multiplex.pt` 不用的话再省 3.3 GB（SAM 3 实测对 TEE 无可用解剖概念，见 report §2.5）。

### 常用入口

| 想做什么 | 命令 |
| --- | --- |
| 重新训练 | `python seg\train_seg_ft.py --data dataset_v4 --model runs\v3_n\weights\best.pt --imgsz 1024` |
| 全量推理 | `python seg\run_yolo_full.py --weights runs\v4_n\weights\best.pt --dataset srtee --out out_v4_full` |
| 生成 CVAT 标注包 | `python tools\make_cvat_export.py --run out_v4_full --out-dir prelabel_srtee\cvat_full --chunk 999999` |
| 从 CVAT 导出建数据集 | `python tools\build_from_export.py --labels <导出目录>\labels\train --images data\... --include-unlabeled` |
| 标注 | 双击 `启动标注工具.cmd` |
