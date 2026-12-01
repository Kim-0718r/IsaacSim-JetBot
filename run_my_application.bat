@echo off
setlocal

set "ISAAC_SIM_ROOT=C:\Users\tomo7\Desktop\Issacsim"
set "APP_SCRIPT=%~dp0my_application.py"

if not exist "%ISAAC_SIM_ROOT%\python.bat" (
    echo [ERROR] Isaac Sim python.bat not found:
    echo         %ISAAC_SIM_ROOT%\python.bat
    exit /b 1
)

if not exist "%APP_SCRIPT%" (
    echo [ERROR] Application script not found:
    echo         %APP_SCRIPT%
    exit /b 1
)

echo Isaac Sim root : %ISAAC_SIM_ROOT%
echo Application    : %APP_SCRIPT%
echo.

cd /d "%ISAAC_SIM_ROOT%"
call "%ISAAC_SIM_ROOT%\python.bat" "%APP_SCRIPT%" %*
set "APP_EXIT_CODE=%ERRORLEVEL%"

if not "%APP_EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] Isaac Sim exited with code %APP_EXIT_CODE%.
)

exit /b %APP_EXIT_CODE%
