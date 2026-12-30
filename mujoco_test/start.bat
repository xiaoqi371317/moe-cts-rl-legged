@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONDONTWRITEBYTECODE=1"
set "ENV=%LOCALAPPDATA%\0bug-mujoco\py313-v1"
set "PY=%ENV%\Scripts\python.exe"
if exist "%PY%" goto deps
echo Creating the 0bug simulation environment...
py -3.13 -V >nul 2>&1
if errorlevel 1 goto fallback
py -3.13 -m venv "%ENV%" || goto failed
goto deps
:fallback
python -c "import sys;sys.exit(sys.version_info[:2]!=(3,13))" || goto missing
python -m venv "%ENV%" || goto failed
:deps
if exist "%ENV%\ready.txt" goto play
"%PY%" -m pip install --disable-pip-version-check -r requirements.txt || goto failed
"%PY%" -c "import glfw, mujoco, numpy, onnxruntime" || goto failed
echo ready>"%ENV%\ready.txt"
:play
"%PY%" run.py %*
if errorlevel 1 goto failed
exit /b 0
:missing
echo Please install 64-bit Python 3.13 and enable Add Python to PATH.
:failed
echo 0bug could not start or a check failed. See the message above.
pause
exit /b 1
