½@echo off
title hand-yolo-tracker Dashboard
cd /d "%~dp0"

if exist .venv\Scripts\python.exe (
    .venv\Scripts\python.exe src\dashboard.py %*
) else (
    python src\dashboard.py %*
)
pause
