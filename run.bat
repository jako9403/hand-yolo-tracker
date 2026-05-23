@echo off
set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
set "MAIN_FILE=%~dp0src\main.py"

if not exist "%PYTHON_EXE%" (
  echo No .venv found for this project.
  echo Run install.bat first.
  exit /b 1
)

if not exist "%MAIN_FILE%" (
  echo Could not find src\main.py
  exit /b 1
)

"%PYTHON_EXE%" "%MAIN_FILE%" %*
