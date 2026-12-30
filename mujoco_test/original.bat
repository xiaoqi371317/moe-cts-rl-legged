@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" run.py --demo --model original
if errorlevel 1 pause
