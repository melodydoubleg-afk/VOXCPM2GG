@echo off
title Khmer Dubbing Studio – Cast Confirmation
echo.
echo ====================================================
echo   Khmer Dubbing Studio  –  Cast Confirmation UI
echo ====================================================
echo.

cd /d "%~dp0"

echo [1/3] Extracting faces and building character cards...
.\.venv\Scripts\python.exe step3_face_speaker_cast.py
if errorlevel 1 (
    echo.
    echo ERROR: Face extraction failed. Check the output above.
    pause
    exit /b 1
)

echo.
echo [2/3] Starting Cast Confirmation UI on http://localhost:5050 ...
echo       Your browser will open automatically.
echo       When done confirming, click "Export Final Mapping" in the UI.
echo.
start "" http://localhost:5050

echo [3/3] Flask server running (Ctrl+C to stop)...
.\.venv\Scripts\python.exe cast_confirmation_ui.py
pause
