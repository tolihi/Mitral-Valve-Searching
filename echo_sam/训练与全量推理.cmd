@echo off
chcp 65001 >nul
setlocal
set PY=D:\APP\pycharm\project\.venv\Scripts\python.exe
set ROOT=D:\APP\CLAW\echo-sam

echo ============================================================
echo  1/3  训练 YOLO11-seg（从 v9 热启动，数据集 dataset_v10）
echo ============================================================
"%PY%" "%ROOT%\seg\train_seg_ft.py" --data "%ROOT%\dataset_v10" --model "%ROOT%\runs\v9_n\weights\best.pt" ^
  --imgsz 1024 --batch 8 --epochs 12 --patience 5 --device 0 --workers 2 ^
  --lr0 0.0001 --freeze 10 --mosaic 0.3 --copy-paste 0.1 --erasing 0.2 ^
  --shear 2 --scale 0.4 --degrees 5 --translate 0.1 --fliplr 0 --flipud 0 ^
  --project "%ROOT%\runs" --name v10_n --exist-ok
if errorlevel 1 goto :fail

echo.
echo ============================================================
echo  2/3  仿真数据全量推理
echo ============================================================
"%PY%" "%ROOT%\seg\run_yolo_full.py" --weights "%ROOT%\runs\v10_n\weights\best.pt" ^
  --dataset srtee --subset "srtee/sim/" --out "%ROOT%\out_v10_sim" ^
  --imgsz 1024 --conf 0.25 --relgeom "%ROOT%\runs\v2_relgeom.json"
if errorlevel 1 goto :fail

echo.
echo ============================================================
echo  3/3  导出 CVAT for images 1.1 标注
echo ============================================================
"%PY%" "%ROOT%\tools\make_cvat_export.py" --run "%ROOT%\out_v10_sim" ^
  --out-dir "%ROOT%\prelabel_sim_v10" --chunk 999999 --single
echo.
echo 完成。CVAT 文件在 %ROOT%\prelabel_sim_v10
pause
exit /b 0

:fail
echo 出错了，请检查上面的报错。
pause
exit /b 1
