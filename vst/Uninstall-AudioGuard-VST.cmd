@echo off
setlocal
set "HERE=%~dp0"
if "%HERE:~-1%"=="\" set "HERE=%HERE:~0,-1%"

set "NEED_ADMIN=0"
if exist "C:\Program Files\EqualizerAPO\VSTPlugins\audioguard_vst.dll" set "NEED_ADMIN=1"
if exist "C:\Program Files\EqualizerAPO\config\audioguard.txt" set "NEED_ADMIN=1"
if exist "C:\Program Files\VSTPlugins\audioguard_vst.dll" set "NEED_ADMIN=1"

if "%NEED_ADMIN%"=="1" (
    net session >nul 2>&1
    if errorlevel 1 (
        echo Requesting Administrator permission to remove AudioGuard VST2 from Program Files...
        powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath 'cmd.exe' -Verb RunAs -ArgumentList '/c','\"%~f0\" %*'"
        exit /b 0
    )
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%HERE%\uninstall_vst.ps1" %*
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" (
    echo [ERROR] Uninstall failed with exit code %RC%.
)
pause
exit /b %RC%
