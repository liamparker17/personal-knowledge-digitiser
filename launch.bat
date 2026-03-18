@echo off
title Personal Knowledge Digitiser
cd /d "%~dp0"

:: Check Python is available
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not on PATH.
    echo         Download from https://www.python.org/downloads/
    pause
    exit /b 1
)

:: Install dependencies if needed (first-run)
if not exist ".venv" (
    echo [SETUP] Creating virtual environment...
    python -m venv .venv
    call .venv\Scripts\activate.bat
    echo [SETUP] Installing dependencies...
    pip install -r requirements.txt >nul 2>&1
    echo [SETUP] Done.
) else (
    call .venv\Scripts\activate.bat
)

:: Check .env exists
if not exist ".env" (
    echo.
    echo [WARNING] No .env file found.
    echo           Copy .env.example to .env and add your Azure credentials.
    echo.
)

:: Launch the GUI
echo Starting Personal Knowledge Digitiser...
pythonw gui.py
if %errorlevel% neq 0 (
    :: Fallback to python if pythonw fails (shows console for debugging)
    python gui.py
)
