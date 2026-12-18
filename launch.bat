@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found.
    echo Run this first:
    echo   py -3 -m venv .venv
    echo   .venv\Scripts\activate
    echo   pip install -e .
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat

py ui/app.py
if errorlevel 1 (
    echo.
    echo [ERROR] App exited with an error. See above for details.
    pause
)
