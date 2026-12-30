@echo off
cd /d "%~dp0"
echo Starting VOXCPM2 Cue Voice Studio at http://127.0.0.1:5050 ...
start "" http://127.0.0.1:5050
".venv\Scripts\python.exe" cue_voice_studio.py --host 127.0.0.1 --port 5050
pause
