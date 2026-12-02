@echo off
chcp 65001 > nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ========================================
echo   Construction Safety Monitor
echo   Automatic Environment Setup
echo ========================================

set "PYTHONHOME="
set "PYTHONPATH="

echo.
echo [1/5] Checking official Python 3.12...

for /f "delims=" %%P in ('py -3.12 -c "import sys; print(sys.executable)" 2^>nul') do set "BASE_PYTHON=%%P"

if not defined BASE_PYTHON (
    for /f "delims=" %%P in ('python -c "import sys; print(sys.executable if sys.version_info[:2]==(3,12) else '')" 2^>nul') do (
        if not "%%P"=="" set "BASE_PYTHON=%%P"
    )
)

if not defined BASE_PYTHON (
    echo [ERROR] Official Python 3.12 not found.
    echo Please install Python 3.12 and try again.
    goto ERROR
)

for %%I in ("%BASE_PYTHON%") do set "BASE_DIR=%%~dpI"

echo Python: %BASE_PYTHON%

set "PATH=%BASE_DIR%;%SystemRoot%\System32;%SystemRoot%;%SystemRoot%\System32\Wbem;%SystemRoot%\System32\WindowsPowerShell\v1.0"

echo.
echo [2/5] Checking existing environment...

if exist ".venv" (
    ".venv\Scripts\python.exe" -c "import sys; from PySide6 import QtCore, QtWidgets; sys.exit(0 if sys.version_info[:2] == (3,12) else 1)" >nul 2>&1

    if errorlevel 1 (
        echo Existing environment is incompatible.
        echo Creating backup...

        set "BACKUP=.venv_backup_!RANDOM!_!RANDOM!"

        if exist "!BACKUP!" set "BACKUP=.venv_backup_!RANDOM!_!RANDOM!"

        ren ".venv" "!BACKUP!"

        if errorlevel 1 goto ERROR

        echo Backup created: !BACKUP!
    ) else (
        echo Existing environment is compatible.
    )
)

echo.
echo [3/5] Creating virtual environment...

if not exist ".venv\Scripts\python.exe" (
    "%BASE_PYTHON%" -m venv .venv
    if errorlevel 1 goto ERROR
)

set "VENV_PY=.venv\Scripts\python.exe"
set "PATH=%~dp0.venv\Scripts;%BASE_DIR%;%SystemRoot%\System32;%SystemRoot%"

echo.
echo [4/5] Installing packages...

"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 goto ERROR

"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 goto ERROR

echo.
echo [5/5] Checking environment...

"%VENV_PY%" check_environment.py
if errorlevel 1 goto ERROR

echo.
echo ========================================
echo   SETUP COMPLETED SUCCESSFULLY
echo   Run run.bat to start.
echo ========================================
pause
exit /b 0

:ERROR
echo.
echo ========================================
echo   SETUP FAILED
echo   Check the error messages above.
echo ========================================
pause
exit /b 1