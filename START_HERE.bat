@echo off
REM One-click start for Windows: creates a virtual environment, installs packages,
REM prepares the data, trains the model (first time only) and opens the web app.
cd /d "%~dp0"
python --version >nul 2>&1
if errorlevel 1 (
  echo Python was not found. Install Python 3.11 from python.org ^(tick "Add Python to PATH"^) and run this again.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  python -m venv .venv
)
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo Package installation failed. Python 3.10 - 3.12 is recommended for TensorFlow.
  pause
  exit /b 1
)
python run_all.py
pause
