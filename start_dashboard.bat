@echo off
setlocal
cd /d "%~dp0"

set "MPLCONFIGDIR=%~dp0.mplcache"
set "PY_EXE="
set "ST_EXE="

REM 1. Use local .venv if already created on this laptop
if exist "%~dp0.venv\Scripts\python.exe" (
    set "PY_EXE=%~dp0.venv\Scripts\python.exe"
    set "ST_EXE=%~dp0.venv\Scripts\streamlit.exe"
    goto :check_outputs
)

REM 2. Use sibling shared .venv on original laptop if present
if exist "%~dp0..\coal_mine_subsidence_dbscan\.venv\Scripts\python.exe" (
    set "PY_EXE=%~dp0..\coal_mine_subsidence_dbscan\.venv\Scripts\python.exe"
    set "ST_EXE=%~dp0..\coal_mine_subsidence_dbscan\.venv\Scripts\streamlit.exe"
    goto :check_outputs
)

REM 3. First-time setup on a friend's laptop: create .venv and install dependencies
echo First-time setup detected on this PC. Checking Python...
set "SYS_PY="
where py >nul 2>&1
if %errorlevel%==0 (
    set "SYS_PY=py -3"
) else (
    where python >nul 2>&1
    if %errorlevel%==0 set "SYS_PY=python"
)

if "%SYS_PY%"=="" (
    echo [ERROR] Python is not installed on this laptop.
    echo Please install Python 3.11+ from https://www.python.org/downloads/ ^(check "Add Python to PATH"^),
    echo or open dashboard\static_report.html in any browser for the offline results page.
    pause
    exit /b 1
)

echo Creating virtual environment in "%~dp0.venv"...
%SYS_PY% -m venv "%~dp0.venv"
if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment.
    pause
    exit /b 1
)

set "PY_EXE=%~dp0.venv\Scripts\python.exe"
set "ST_EXE=%~dp0.venv\Scripts\streamlit.exe"

echo Installing required packages from requirements.txt (requires internet once)...
"%PY_EXE%" -m pip install --upgrade pip
"%PY_EXE%" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo [ERROR] Package installation failed. Check internet connection.
    pause
    exit /b 1
)

:check_outputs
if not exist "%~dp0outputs\cluster_results.csv" (
    echo Generating datasets, clusters, metrics, and graphs...
    "%PY_EXE%" "%~dp0main.py"
)

echo.
echo Starting Coal Mine Subsidence Web Dashboard...
echo Your browser will open at http://localhost:8501
echo Keep this window open while presenting. Press Ctrl+C to stop.
echo.
"%ST_EXE%" run "%~dp0dashboard\app.py" --server.port 8501 --server.headless false
pause
