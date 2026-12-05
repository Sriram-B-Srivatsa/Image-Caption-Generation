@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"
set "PYTHONPATH=%~dp0"
set "USE_TF=0"
set "TRANSFORMERS_NO_TF=1"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"

set "PYTHON_EXE="
if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
if not defined PYTHON_EXE if exist "%~dp0..\.venv\Scripts\python.exe" set "PYTHON_EXE=%~dp0..\.venv\Scripts\python.exe"
if not defined PYTHON_EXE if exist "%~dp0venv\Scripts\python.exe" set "PYTHON_EXE=%~dp0venv\Scripts\python.exe"
if not defined PYTHON_EXE (
    where python >nul 2>&1
    if !errorlevel! equ 0 set "PYTHON_EXE=python"
)
if not defined PYTHON_EXE (
    where py >nul 2>&1
    if !errorlevel! equ 0 set "PYTHON_EXE=py -3"
)

if not defined PYTHON_EXE (
    echo [Error] Python 3 was not found in PATH or a local virtual environment.
    echo Please install Python 3.10+ and run: pip install -r requirements.txt
    pause
    exit /b 1
)

echo Starting Neural Caption server on http://127.0.0.1:8000 ...
echo Press Ctrl+C in this window to stop the server.
echo.

start "" /b cmd /c "timeout /t 4 /nobreak >nul && start http://127.0.0.1:8000"
%PYTHON_EXE% "%~dp0app\web_dashboard.py"
if errorlevel 1 (
    echo.
    echo [Error] Server exited unexpectedly. Check that dependencies are installed:
    echo         pip install -r "%~dp0requirements.txt"
    pause
)
endlocal
