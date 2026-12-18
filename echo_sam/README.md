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

## 目录结构（2026-12-18 精简后，共约 4.3 GB）

```
echo-sam\
├── data\              原始数据：SR-TEE（zip 原件 + 解压的 real/sim 帧）、EchoNet-TEEView   2.5 GB
├── dataset_v10\       唯一保留的数据集：train 19,174（真实 4,917 + 仿真 14,257）
│                      val 3,605（真实 1,669 + 仿真 1,936），3 类，附 masks512 缓存      1.1 GB
├── runs\              当前权重与评测：v10_n（最优 YOLO）、unet_v10（最优 U-Net）、
│                      expA/expB/expC_unet512_v10、route_eval 对比结果                  358 MB
├── weights\           基础权重：yolo11n-seg、yolo11s-seg、sam2.1_b                      180 MB
├── prelabel_sim_v9\   最新 CVAT 标注（前 11000 帧保留用户修改 + 后 5193 帧模型标注）     10 MB
├── prelabel_srtee\    真实帧旧 CVAT 标注包（v4 模型，已过期，可删）                       43 MB
├── seg\  tools\  docs\  index\                                                         <5 MB
├── _archive\          历史资料（旧预标注、XML 原文件、新病例试验、旧标注解包）            129 MB
├── 启动标注工具.cmd
├── 训练与全量推理.cmd
└── README.md
```

### 2026-12-18 清理记录（删除约 12.6 GB）

删除的都是可由脚本/原始数据再生成的副本：

| 删除项 | 大小 | 说明 |
| --- | --- | --- |
| `dataset_v8` / `v9` / `v11` | 2.1 GB | `dataset_v10` 的子集，可用 tools 里的构建脚本重建 |
| `out_v4_full`、`out_v5_sim`…`out_v9_sim` | 5.1 GB | 旧模型的推理产物；对应 CVAT XML 已保留在 `_archive\prelabel_history` |
| `data\SR-TEE\TEE\data` | 0.9 GB | 真实+仿真合并副本（当初为 CVAT 建的），原始 zip 与两个子文件夹仍在 |
| `runs` 旧权重（ann4_v1 / v2 / v3 / v3_s / v4–v9 / unet_v11_512） | 0.4 GB | 被 v10_n、unet_v10、expA/B/C 取代 |
| `_archive\sam_runs`、`_archive\datasets_old` | 0.95 GB | 早期 SAM 试验与旧数据集 |
| `weights\sam3.1_multiplex.pt` | 3.3 GB | SAM 3 对 TEE 无可用解剖概念（report §2.5），可重新下载 |
| 训练日志、`_valtmp` | 0.06 GB | |

保留说明：

- `dataset_v10` 是当前唯一数据集；任何子集都可以从它的 labels + 构建脚本重建。
- `_archive\` 现在只放小文件：`prelabel_history`（v5–v8 的 CVAT XML）、`annotations_xml`
  （各轮 simulate*.zip 解包）、`newcase_063915`（2026-12-18 新病例试验）、`experiments`、`annotations_raw`。
- `data\SR-TEE\TEE\*.zip` 是压缩包原件（约 1.5 GB），确认不再需要可再省 1.5 GB。

### 常用入口

| 想做什么 | 命令 |
| --- | --- |
| 训练 YOLO | `python seg\train_seg_ft.py --data dataset_v10 --model runs\v10_n\weights\best.pt --imgsz 1024 --batch 8` |
| 训练 U-Net | `python seg\train_unet.py --data dataset_v10 --out runs\unet_new --imgsz 512 --mask-cache dataset_v10\masks512` |
| 仿真帧推理 | `python seg\run_yolo_full.py --weights runs\v10_n\weights\best.pt --dataset srtee --subset srtee/sim/ --out out_new_sim` |
| 导出 CVAT 标注 | `python tools\make_cvat_export.py --run out_new_sim --out-dir prelabel_new --chunk 999999` |
| 两条路线对比 | `python tools\eval_routes.py --yolo runs\v10_n\weights\best.pt --unet runs\unet_v10\best.pt --data dataset_v10 --out runs\route_eval` |
| 重建平衡数据 | `python tools\build_balanced_dataset.py --v10 dataset_v10 --images data\SR-TEE\TEE\simulated_data_frames --out dataset_v11` |
| 标注 | 双击 `启动标注工具.cmd` |
