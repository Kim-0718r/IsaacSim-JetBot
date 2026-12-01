@echo off
setlocal

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop_remote.ps1"
exit /b %errorlevel%
