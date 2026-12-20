@echo off
setlocal

set "TASK_NAME=IsaacSim Standalone WebRTC"
set "PROJECT_DIR=%~dp0"
set "APP_SCRIPT=%~1"

if "%APP_SCRIPT%"=="" set "APP_SCRIPT=jetbot_approach.py"

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%PROJECT_DIR%select_script.ps1" "%APP_SCRIPT%" "%~2"
if errorlevel 1 exit /b 1

schtasks /Run /TN "%TASK_NAME%" >nul
if errorlevel 1 (
    echo [ERROR] Could not start scheduled task: %TASK_NAME%
    echo Run install_interactive_task.ps1 once from an Administrator PowerShell.
    exit /b 1
)

echo Isaac Sim start request sent to the logged-in Windows desktop session.
echo Selected script: %APP_SCRIPT%
echo Startup normally takes 40-90 seconds.
echo.
echo IMPORTANT: If Isaac Sim was already running, STOP it first and run START again.
echo.
echo Check status/log with:
echo   powershell -NoProfile -ExecutionPolicy Bypass -File "%PROJECT_DIR%status_remote.ps1"
echo.
echo Mac WebRTC client:
echo   Server 100.100.191.1 / Port 49100
exit /b 0
