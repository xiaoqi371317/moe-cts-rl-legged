@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" run.py --demo --track stairs
if errorlevel 1 pause
