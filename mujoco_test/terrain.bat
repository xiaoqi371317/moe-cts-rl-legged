@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" run.py --model terrain
if errorlevel 1 pause
