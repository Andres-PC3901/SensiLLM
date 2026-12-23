@echo off
cd /d "%~dp0"
echo Creating the environment (about 3 GB of downloads the first time)...
py -3.13 -m venv .venv || python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
echo.
echo Done. Open SensiLLM.bat
pause
