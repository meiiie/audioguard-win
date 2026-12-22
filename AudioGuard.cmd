@echo off
setlocal
pushd "%~dp0"
chcp 65001 >nul
title AudioGuard-Win
set "app=dist\cpu\audioguard.exe"
if not exist "%app%" (
  echo Binary not found. Run: powershell -ExecutionPolicy Bypass -File tools\setup.ps1
  pause
  exit /b 1
)
:home
cls
echo.
echo    AUDIOGUARD-WIN   ^|   Real-Time CPU Mic Denoising ^& Offline Vietnamese F8 Dictation
echo.
echo    1   Live Mic Denoising ^(Speech ^+ Singing HarmonicShield^) -^> VB-CABLE
echo    2   Live Mic Denoising ^(Speech-Only DFN3-LL Baseline^) -^> VB-CABLE
echo    3   Live Mic Denoising ^+ Speaker Echo Cancellation ^(AEC Loopback^) -^> VB-CABLE
echo    4   Mic Self-Test ^(Headphones: live loop ^| Speakers: safe 6s RAM A/B^)
echo    5   Offline Vietnamese F8 Dictation ^(Zipformer-Vi · Tap or Hold F8 ^+ Preview Bar^)
echo    6   Preview F8 Dictation ^(Does NOT type into other apps^)
echo    7   Diagnostics ^(WASAPI Devices ^& 10s Internal Meter^)
echo    0   Exit
echo.
echo    Note: Select "CABLE Output" as your mic in Discord/Zoom/OBS for modes 1-3.
echo    To run both denoising and F8 dictation together, open a second AudioGuard window.
echo.
choice /C 12345670 /N /M "   Select mode [1-7, 0] "
if errorlevel 8 goto end
if errorlevel 7 goto diag
if errorlevel 6 goto preview_rust
if errorlevel 5 goto dictate_rust
if errorlevel 4 goto mictest_menu
if errorlevel 3 goto live_aec
if errorlevel 2 goto live_speech
if errorlevel 1 goto live_universal
goto end

:live_universal
echo Select "CABLE Output (VB-Audio Virtual Cable)" in your call/recording app.
"%app%" live --fast --steady-capture --deadline --prime 3 --singing
goto done

:live_speech
echo Select "CABLE Output (VB-Audio Virtual Cable)" in your call/recording app.
"%app%" live --fast --steady-capture --deadline --prime 3
goto done

:live_aec
echo Captures Windows loopback reference (no admin required) to suppress speaker echo.
"%app%" live --fast --steady-capture --deadline --prime 3 --singing --aec
goto done

:mictest_menu
echo [1] Live monitor (WEAR HEADPHONES · Space toggles denoiser on/off)
echo [2] Safe speaker A/B (records 6s in RAM, closes mic, plays Raw then Denoised)
choice /C 12 /N /M "   Select [1-2] "
if errorlevel 2 (
  "%app%" mic-test --ab
) else (
  "%app%" mic-test
)
goto done

:dictate_rust
echo Focus a text field. Tap F8 for hands-free mode or hold F8 to speak. Press Esc to cancel.
"%app%" dictate --provider zipformer-vi --mode hybrid
goto done

:preview_rust
echo Preview mode: does not send keystrokes to other windows. Press Esc to cancel.
"%app%" dictate --provider zipformer-vi --mode hybrid --preview
goto done

:diag
echo [1/2] WASAPI audio devices:
"%app%" devices
echo.
echo [2/2] 10-second internal processing meter (no speaker output, excludes VB-CABLE):
echo       For full mic-to-virtual-mic latency measurements, see docs\bai18-ketqua.md.
"%app%" live --local-meter --forecast projected --seconds 10
goto done

:done
echo.
pause
goto home

:end
popd
endlocal
