@echo off
title VoxCPM2 Khmer Studio TTS Server (Port 9880)
cd /d "%~dp0"
echo ======================================================================
echo Starting VoxCPM2 Khmer Studio TTS Server for pyVideoTrans...
echo Endpoint: http://127.0.0.1:9880
echo ======================================================================
.\.venv\Scripts\python.exe voxcpm2_api_server.py
pause
