@echo off
set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
  echo No .venv found for this project.
  echo Run install.bat first.
  exit /b 1
)

"%PYTHON_EXE%" -m pip freeze > "%~dp0requirements.txt"
echo Updated requirements.txt
