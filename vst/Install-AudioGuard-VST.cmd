@echo off
setlocal
set "HERE=%~dp0"
if "%HERE:~-1%"=="\" set "HERE=%HERE:~0,-1%"

REM Request Administrator elevation when Equalizer APO or system VSTPlugins is targeted
set "NEED_ADMIN=0"
if exist "C:\Program Files\EqualizerAPO" set "NEED_ADMIN=1"
echo %* | findstr /I /C:"-InstallObs" /C:"-ObsOnly" >nul && set "NEED_ADMIN=1"

if "%NEED_ADMIN%"=="1" (
    net session >nul 2>&1
    if errorlevel 1 (
        echo Requesting Administrator permission to install AudioGuard VST2 into Program Files...
        powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath 'cmd.exe' -Verb RunAs -ArgumentList '/c','\"%~f0\" %*'"
        exit /b 0
    )
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%HERE%\install_vst.ps1" -SourceDir "%HERE%" %*
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" (
    echo [ERROR] Installation failed with exit code %RC%.
)
pause
exit /b %RC%
