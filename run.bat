@echo off
chcp 65001 > nul
setlocal
cd /d "%~dp0"

echo ========================================
echo   Construction Safety Monitor
echo ========================================

set "PYTHONHOME="
set "PYTHONPATH="

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found.
    echo Please run setup.bat first.
    pause
    exit /b 1
)

set "VENV_PY=.venv\Scripts\python.exe"

for /f "usebackq delims=" %%P in (`"%VENV_PY%" -c "import sys; print(sys.base_prefix)"`) do set "BASE_DIR=%%P"

set "PATH=%~dp0.venv\Scripts;%BASE_DIR%;%SystemRoot%\System32;%SystemRoot%;%SystemRoot%\System32\Wbem"

echo.
echo [1/2] Checking environment...

"%VENV_PY%" check_environment.py

if errorlevel 1 (
    echo.
    echo [ERROR] Environment check failed.
    echo Please run setup.bat.
    pause
    exit /b 1
)

echo.
echo [2/2] Starting application...

"%VENV_PY%" main.py

if errorlevel 1 (
    echo.
    echo [ERROR] Application execution failed.
    pause
    exit /b 1
)

exit /b 0