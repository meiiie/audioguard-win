#Requires -Version 5.1
[CmdletBinding()]
param(
    [switch]$RunBench
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$apoDir   = $PSScriptRoot
$ffiDir   = Join-Path $apoDir 'dsp_ffi'
$outDir   = Join-Path $repoRoot 'dist\apo'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

Write-Host '[1/3] Building zero-alloc Rust C-ABI static library (audioguard-apo-dsp)...'
Push-Location $ffiDir
try {
    & cargo build --release
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed in $ffiDir" }
} finally {
    Pop-Location
}
$rustLib = Join-Path $ffiDir 'target\release\audioguard_apo_dsp.lib'
if (-not (Test-Path $rustLib)) { throw "Missing Rust staticlib: $rustLib" }

# Locate MSVC 2022 vcvars64.bat
$vcvarsCandidates = @(
    'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat',
    'C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat',
    'C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat',
    'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
)
$vcvars = $vcvarsCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $vcvars) { throw 'MSVC 2022 vcvars64.bat not found.' }

Write-Host "[2/3] Compiling AudioGuardAPO.dll and apo_bench.exe with MSVC 2022 x64 (/W4 /WX)..."
$dllOut   = Join-Path $outDir 'AudioGuardAPO.dll'
$benchOut = Join-Path $outDir 'apo_bench.exe'
$objDir   = Join-Path $outDir 'obj'
New-Item -ItemType Directory -Force -Path $objDir | Out-Null

$cmdScript = @"
@echo off
call "$vcvars" >nul
if errorlevel 1 exit /b 1
cl.exe /nologo /std:c++17 /O2 /W4 /WX /EHsc /DNDEBUG /MD /LD ^
  /Fo"$objDir\\" "$apoDir\AudioGuardAPO.cpp" ^
  /Fe:"$dllOut" ^
  /link /DEF:"$apoDir\AudioGuardAPO.def" "$rustLib" ^
  ole32.lib advapi32.lib userenv.lib ws2_32.lib bcrypt.lib ntdll.lib
if errorlevel 1 exit /b 1
cl.exe /nologo /std:c++17 /O2 /W4 /WX /EHsc /DNDEBUG /MD ^
  /Fo"$objDir\\" "$apoDir\apo_bench.cpp" ^
  /Fe:"$benchOut" ^
  /link ole32.lib avrt.lib
if errorlevel 1 exit /b 1
"@
$tmpBat = Join-Path $objDir 'build_msvc.cmd'
Set-Content -Path $tmpBat -Value $cmdScript -Encoding ASCII
& cmd.exe /c $tmpBat
if ($LASTEXITCODE -ne 0) { throw "MSVC compile/link failed with exit code $LASTEXITCODE" }

Copy-Item -Force (Join-Path $apoDir 'AudioGuardAPO.inf') (Join-Path $outDir 'AudioGuardAPO.inf')
Write-Host "[3/3] Built cleanly:"
Write-Host "  DLL:   $dllOut"
Write-Host "  Bench: $benchOut"

if ($RunBench) {
    Write-Host "`nRunning 30,000-hop (5 min) real COM IAudioProcessingObjectRT::APOProcess benchmark..."
    & $benchOut $dllOut 30000
    if ($LASTEXITCODE -ne 0) { throw "apo_bench.exe failed with exit code $LASTEXITCODE" }
}
