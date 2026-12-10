@echo off
setlocal
cd /d "%~dp0"
"PPE_team\runtime\python.exe" -B -X utf8 -u "outputs\PPE-iPad\server.py" --port 0
if errorlevel 1 pause
