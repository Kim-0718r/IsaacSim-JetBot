@echo off
setlocal

set "PROJECT_DIR=C:\Users\tomo7\Desktop\kimstudy\IssacSim_Standalone"

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%PROJECT_DIR%\run_selected_interactive.ps1"
exit /b %ERRORLEVEL%
