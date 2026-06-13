@echo off
title HousemanHelper MY
echo ================================================
echo  HousemanHelper MY - Ward Round Assistant
echo ================================================
echo.
echo Starting app... please wait.
echo.

REM Change to the app folder
cd /d "%~dp0"

REM Install/update dependencies silently
python -m pip install -r requirements.txt -q

REM Get local IP for sharing
echo Your local network URL (share with colleagues on same WiFi):
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /c:"IPv4"') do (
    set IP=%%a
    goto :found
)
:found
set IP=%IP: =%
echo   http://%IP%:8501
echo.
echo Opening in browser...
start http://localhost:8501

REM Run the app (accessible on network)
python -m streamlit run houseman_assistant.py --server.port 8501 --server.address 0.0.0.0 --server.headless true

pause
