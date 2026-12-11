@echo off
chcp 65001 >nul
setlocal
set PY=D:\APP\pycharm\project\.venv\Scripts\python.exe
set ROOT=D:\APP\CLAW\echo-sam
cd /d "%ROOT%"

if not exist "%PY%" (
  echo 找不到 python: %PY%
  pause
  exit /b 1
)

echo 启动标注工具，浏览器会自动打开 http://127.0.0.1:8123
echo 关闭这个窗口即停止服务。
start "" cmd /c "timeout /t 4 >nul & start http://127.0.0.1:8123"
"%PY%" seg\annotate_server.py --images "%ROOT%\data\SR-TEE\TEE" --port 8123
pause
