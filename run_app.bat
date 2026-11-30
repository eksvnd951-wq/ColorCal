@echo off
rem Opens ColorCal in the web browser (local only: http://localhost:8501). Close this window to stop.
cd /d "%~dp0"
python -c "import streamlit, cv2" 2>nul || python -m pip install -r requirements.txt
python -m streamlit run app.py --server.headless false
pause
