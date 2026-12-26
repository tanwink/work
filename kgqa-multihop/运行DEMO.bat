@echo off
chcp 65001 >nul
cd /d "%~dp0"
title KGQA Multi-hop Reasoning Agent - DEMO
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

echo Starting demo, please wait...
echo.
python demo.py

if errorlevel 1 (
    echo.
    echo [ERROR] python not found or crashed.
    echo Try with full path:
    echo     D:\Anda\Anaconda3\python.exe demo.py
)

echo.
pause
