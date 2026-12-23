@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe call install.bat
set PYTHONUTF8=1
.venv\Scripts\python.exe sensillm.py %*
pause
