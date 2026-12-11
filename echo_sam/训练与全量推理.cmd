@echo off
chcp 65001 >nul
setlocal
set PY=D:\APP\pycharm\project\.venv\Scripts\python.exe
set ROOT=D:\APP\CLAW\echo-sam
set REL=D:\APP\CLAW\echo-relation-seg

echo ============================================================
echo  1/3  生成 YOLO-seg 数据集（CVAT 导出优先，其次网页标注）
echo ============================================================
if exist "%ROOT%\cvat\" (
  echo 使用 CVAT 导出目录：%ROOT%\cvat\
  "%PY%" "%ROOT%\tools\from_cvat.py" --annot "%ROOT%\cvat" ^
    --images "%ROOT%\data\SR-TEE\TEE\real_cases_data_frames" "%ROOT%\data\SR-TEE\TEE\simulated_data_frames" ^
    --out "%ROOT%\dataset_ft"
) else (
  "%PY%" "%ROOT%\tools\build_dataset.py" --out "%ROOT%\dataset_ft"
)
if errorlevel 1 goto :fail

echo.
echo ============================================================
echo  2/3  微调 YOLO11-seg（从 tee_ft1024 热启动）
echo ============================================================
pushd "%REL%"
"%PY%" train_seg.py --data "%ROOT%\dataset_ft" --model "%REL%\runs\segment\tee_ft1024\weights\best.pt" ^
  --imgsz 1024 --batch 4 --epochs 80 --patience 30 --device 0 --workers 4 ^
  --mosaic 0 --fliplr 0 --scale 0.5 --degrees 5 --lr0 0.0005 ^
  --project "%ROOT%\runs" --name ft_v1 --exist-ok
popd
if errorlevel 1 goto :fail

echo.
echo ============================================================
echo  3/3  全量推理（SR-TEE 全部帧 + EchoNet 每段 8 帧）
echo ============================================================
"%PY%" "%ROOT%\seg\run_yolo_full.py" --weights "%ROOT%\runs\ft_v1\weights\best.pt" ^
  --dataset srtee --out "%ROOT%\out_ft" --imgsz 1024 --conf 0.25
"%PY%" "%ROOT%\seg\run_yolo_full.py" --weights "%ROOT%\runs\ft_v1\weights\best.pt" ^
  --dataset echonet --per-video 8 --out "%ROOT%\out_ft" --imgsz 768 --conf 0.25

echo.
echo 结果：%ROOT%\out_ft\masks 、%ROOT%\out_ft\overlays
echo 拼图： "%PY%" "%ROOT%\tools\review.py" sheets --out "%ROOT%\out_ft" --sheet-dir "%ROOT%\out_ft\sheets"
pause
exit /b 0

:fail
echo 上一步失败，已停止。
pause
exit /b 1
