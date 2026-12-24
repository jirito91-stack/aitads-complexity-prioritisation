@echo off
cd /d "%~dp0"
py -3.14 --version >nul 2>&1
if errorlevel 1 (
    echo Python 3.14 was not found. Install Python 3.14.10 from https://www.python.org/downloads/ and run this file again.
    pause
    exit /b 1
)
echo Creating virtual environment...
py -3.14 -m venv .venv
echo Installing requirements...
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
    echo Installation failed.
    pause
    exit /b 1
)
echo Installation complete.
pause
