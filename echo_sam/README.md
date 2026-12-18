## 当前主流程入口（2026-12）

本仓库最早是 SAM 2.1 探索（见下文），当前实际在用的是 YOLO11-seg / U-Net 路线，入口如下：

| 要做什么 | 主文件 |
| --- | --- |
| 用训练好的模型给数据**出标注**（推理） | seg\run_yolo_full.py |
| **训练** YOLO11-seg | seg\train_seg_ft.py |
| 训练 U-Net（对比路线） | seg\train_unet.py |
| 导出 CVAT for images 1.1 | 	ools\make_cvat_export.py |
| CVAT 导出 -> 训练集 | 	ools\from_cvat.py |
| 保留前 N 帧人工标注、只替换后面的（合并） | 	ools\merge_sim_annotations.py |
| 两条路线像素级评估 | 	ools\eval_routes.py |
| 接入外部 MVSeg2023 瓣叶套件 | seg\run_mvseg_kit.py |

最小推理命令：

`at
python seg\run_yolo_full.py --weights runs\v10_n\weights\best.pt ^
  --dataset srtee --subset srtee/sim/ --out out_sim --imgsz 1024 --conf 0.25 ^
  --relgeom runs\v2_relgeom.json
`

一键脚本：训练与全量推理.cmd（训练 + 全量推理 + 导出 CVAT）。

---

# echo-sam — 用 SAM 2.1 分割 EchoNet-TEEView 与 SR-TEE

目标：把 `D:\APP` 里两套经食管超声数据切成**可肉眼复核的掩膜**，由人判断哪个候选是二尖瓣 / 卵圆孔。

结论先说（细节见 `docs/report.md`）：**SAM 2.1 能给出边界干净的"区域"，但没法自己说出
"这是二尖瓣"**；能不能用，取决于提示（prompt）从哪来。本仓库把这件事量化了，并给出两条可走的路。

## 0. 三个必须先知道的事实（都实测过）

**① 本项目自己的 YOLO 检测器迁移不过来。** `echo-relation-seg/runs/segment/tee_ft1024`
（在单一探头、单一检查号队列上训练）在新数据上几乎不触发：

| 数据 | 抽样 | 有检出帧比例 |
| --- | --- | --- |
| SR-TEE 真实病例 | 60 帧 | **1.7 %** |
| SR-TEE 仿真 | 60 帧 | **0 %** |
| EchoNet-TEEView | 60 段 | **11.7 %** |

→ "YOLO 出框 + SAM2 精修"在这两套数据上不成立（`seg/probe_yolo.py` 可复现）。

**② 纯点提示会塌缩。** 在 1200×1000 的仿真四腔心帧上打 256 个点，SAM 2.1 只返回 **2 个不同掩膜**：
"整个扇形暗区"（40 %）和"扇形外的纯黑背景"（58 %）。点落在亮的心壁上，返回的仍是同一块扇形。
原因很直白：单点提示问的是"这个点属于哪个物体"，而回声图里最大的"物体"就是扇形本身。

**③ 框提示能救回来。** 同一个点换成"框住这块结构"的框，SAM 2.1 就能描出细结构：
在四腔心帧上框住二尖瓣区域，得到 1.03 % 面积、score 0.52 的叶片状掩膜；框住心室壁段，
得到沿心内膜走行的 7 % 面积掩膜（score 0.75）。

→ 瓶颈不是模型，是**提示从哪来**。没有该域检测器时，只能：人工给框，或者用图像统计造候选框。

## 1. 做法（本仓库最终采用的）

每帧：

1. **扇形检测**：灰度 > 阈值取最大连通域 → 凸包 = 超声扇形。扇形外的黑区、ECG 条、厂商文字
   一律不算解剖。
2. **经典候选框**（`seg/proposals.py`）：
   - `T`（组织）：扇形内亮度 > p50+0.35·(p90−p50) 的连通域，面积 0.15 %–12 %，按"细长 + 面积"排序
     （细长 = 高周长/面积比，正是瓣叶、卵圆窝的形状先验）；
   - `C`（心腔）：亮度 < p50−0.15·(p90−p50)、solidity ≥ 0.8、面积 2 %–45 % 的连通域。
3. **SAM 2.1 精修**：每个候选框一次框提示，得到像素级掩膜；掩膜面积必须在框面积的
   0.15–6 倍之间（跑飞了就丢）、与扇形的 IoU ≤ 0.8（"整个扇形"不算解剖）、彼此 IoU ≤ 0.8 去重。
4. **落盘**：标签图 `masks/<ds>/<frame>.png`（值 k = 第 k 个候选）、复核叠加图
   `overlays/<ds>/<frame>.jpg`（每个候选一色，底部图例 `#k[T/C] score area% 平均灰度`）、
   逐帧 JSON `records/<ds>.jsonl`。

每帧 ~0.28 s（RTX 4060 Laptop 8 GB，SAM2.1-b，imgsz 1024，fp16）。

## 2. 目录

```
echo-sam\
├── data\EchoNet-TEEView\   520 个 112×112 视频 / 11 类，manifest.xlsx 里有视图标签
├── data\SR-TEE\TEE\        real_cases 4484 帧、simulated 16193 帧（另有 2 个 csv 存参数）
├── index\                  echonet_videos.csv（含视图标签）、srtee_frames.csv
├── weights\sam2.1_b.pt     SAM 2.1 base+（154 MiB，来源 ultralytics assets）
├── seg\run_seg.py          主程序（--prompts box|point）
├── seg\proposals.py        经典候选框（T/C 两类）
├── seg\prompt_tool.py      人工给框/点 → 掩膜（单图或批量 JSON）
├── seg\probe_yolo.py       YOLO 迁移性探针
├── seg\bench.py            GPU 上点阵/批大小/分辨率的速度-显存基准
├── tools\build_index.py    建帧索引
├── tools\dl.py             多镜像断点续传下载器（GitHub release 慢时用）
├── tools\review.py         拼图与汇总表
└── out\                    masks\ overlays\ records\ sheets\
```

## 3. 命令

```bat
set PY=D:\APP\pycharm\project\.venv\Scripts\python.exe

%PY% tools\build_index.py

:: 全量（真实病例 → EchoNet → 仿真，约 2 小时）
%PY% seg\run_seg.py --dataset srtee --subset srtee/real/ --out out --imgsz 768
%PY% seg\run_seg.py --dataset echonet --per-video 8 --out out --imgsz 512
%PY% seg\run_seg.py --dataset srtee --subset srtee/sim/  --out out --imgsz 1024

:: 只看某几帧（调试）
%PY% seg\run_seg.py --dataset srtee --subset srtee/sim/ --limit 6 --out out_try --overwrite

:: 人工给框（这条路的精度最高）
%PY% seg\prompt_tool.py --image D:\APP\CLAW\echo-sam\data\SR-TEE\TEE\real_cases_data_frames\a1_05.jpg ^
    --box 300,150,520,260 --out out\prompted\a1_05.png

:: 复核材料
%PY% tools\review.py sheets  --out out --sheet-dir out\sheets --per-sheet 25 --cols 5
%PY% tools\review.py summary --out out --csv out\summary.csv
```

`run_seg.py` 断点续跑：`records\*.jsonl` 里已有的帧会跳过（`--overwrite` 强制重跑）。

## 4. 怎么用这些结果判断

- 先看 `out\sheets\`：每张 25 格，按 `echonet :: <视图>` 和 `srtee :: real|sim` 分组，
  一眼能看出"哪些帧 SAM 抓到的是心肌/心内膜、哪些抓的是心腔、哪些啥也没抓到"。
- 再看 `out\summary.csv`：每组的帧数、无候选比例、平均候选数、最优分数中位数、平均耗时。
- 单帧细看：`overlays\<ds>\<frame>.jpg`，底部图例给出每个候选的分数、面积、平均灰度；
  `masks\<ds>\<frame>.png` 是可直接进 CVAT / 训练脚本的标签图（0 背景，1..k 候选）。

## 5. 已知限制（判断时请带上）

1. **EchoNet-TEEView 只有 112×112**（当年做视图分类用的降采样版）。这个尺寸上瓣膜细节不存在，
   SAM 只能给"扇形/血池"级别的块；它的价值在视图标签，不在分割精度。
2. **T/C 只是强度与形状先验，不是语义**。"T" 里大部分是心肌、心内膜、室间隔，瓣叶只占一小部分；
   要具体到二尖瓣/卵圆孔，必须人工过一遍（`prompt_tool.py` 或 CVAT 里改标签图）。
3. **单帧独立推理，无时序约束**：同一序列相邻帧的候选编号不保持（#2 在下一帧可能是别的东西）。
   要做"一个结构推另一个"，还得在关键帧上人工给定，再用视频分割传播。
4. 液面反射、扇形边缘的亮带、探头近场的强回声都可能被当成 T 候选；面积/细长/灰度先验只能挡一部分。
5. 仿真帧（1200×1000）比真实帧（636×432）干净得多，两者指标不可混着比。

## 6. 从你的标注到全量自动分割（当前工作流）

1. 双击 启动标注工具.cmd，浏览器打开 http://127.0.0.1:8123
   - 拖框 → 选 1/2 → Enter：自动用 SAM 2.1 描膜并存盘（带类别）
   - 按 S：把这帧记成空帧/无目标（负样本，关系模型必须要有）
2. 标到 20~30 帧（建议覆盖：能看到二尖瓣、能看到卵圆窝、两者都在、两者都不在）
3. 双击 训练与全量推理.cmd，它会依次：
   - 	ools/build_dataset.py：把 out_annot 转成 YOLO-seg 数据集（**按病例/序列分组划分**，
     避免同一次扫查的帧同时进训练和验证），写到 dataset_ft\
   - echo-relation-seg\train_seg.py 微调（从 	ee_ft1024 热启动，imgsz 1024）
   - seg/run_yolo_full.py 全量推理：SR-TEE 20,677 帧 + EchoNet 每段 8 帧，写 out_ft\
4. 结果：out_ft\masks（1=二尖瓣 2=卵圆窝）、out_ft\overlays、out_ft\records；
   拼图 	ools/review.py sheets --out out_ft --sheet-dir out_ft\sheets

### 标注量参考

| 目标 | 标注帧数 | 预期 |
| --- | --- | --- |
| 只求能跑通 | 10~15 | 能出框，mAP 不可信 |
| 可用初版（推荐先到这） | 20~30 | 真实帧上能稳定检出二尖瓣，卵圆窝偏弱 |
| 比较可信 | 80~120 | 两个类都有像样的 mask mAP50，可拿来预标注 |
| 接近生产 | 300+ | 跨病例稳定 |

每帧 3~5 秒，30 帧约 2~3 分钟。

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
