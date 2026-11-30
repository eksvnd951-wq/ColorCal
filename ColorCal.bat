@echo off
rem Opens ColorCal in its own window (no browser). Installs packages on first run.
cd /d "%~dp0"
python -c "import streamlit, cv2, webview" 2>nul || python -m pip install -r requirements.txt
start "" pythonw "%~dp0desktop.py"
