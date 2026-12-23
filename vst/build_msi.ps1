#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$Version = '0.1.0',
    [string]$WixExe = ''
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/..").Path
$vstDir = Join-Path $root 'vst'
$stageDir = Join-Path $root "dist\AudioGuard-VST-$Version-win-x64"
$msiOut = Join-Path $root "dist\AudioGuard-$Version-win-x64.msi"

if (-not (Test-Path -LiteralPath (Join-Path $stageDir 'audioguard_deck.exe'))) {
    throw "Missing staged release directory at '$stageDir'. Run vst/build_release_zip.ps1 first."
}

# Copy standalone unbundled AudioGuardSetup.exe into stage for MSI helper inclusion
$setupSrc = Join-Path $vstDir 'target\release\AudioGuardSetup.exe'
if (-not (Test-Path -LiteralPath $setupSrc)) {
    throw "Missing built AudioGuardSetup.exe at '$setupSrc'. Run vst/build_vst.ps1 first."
}
Copy-Item -LiteralPath $setupSrc -Destination (Join-Path $stageDir 'AudioGuardSetup.exe') -Force

# Locate procedurally generated audioguard.ico from cargo build OUT_DIR
$icoFile = Get-ChildItem -Path (Join-Path $vstDir 'target\release\build') -Recurse -Filter 'audioguard.ico' -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($null -eq $icoFile) {
    throw "Could not locate generated audioguard.ico in vst/target/release/build. Rebuild with cargo build --release."
}

# Locate wix.exe (PATH or provided -WixExe)
if ([string]::IsNullOrWhiteSpace($WixExe)) {
    $cmd = Get-Command 'wix.exe' -ErrorAction SilentlyContinue
    if ($cmd) {
        $WixExe = $cmd.Source
    } else {
        throw "WiX Toolset v5 ('wix.exe') not found. Install via: dotnet tool install --global wix --version 5.*"
    }
}

if (Test-Path -LiteralPath $msiOut) { Remove-Item -LiteralPath $msiOut -Force }
$wxsPath = Join-Path $vstDir 'msi\AudioGuard.wxs'

& $WixExe build $wxsPath `
    -arch x64 `
    -d "ProductVersion=$Version" `
    -d "StageDir=$stageDir" `
    -d "IconPath=$($icoFile.FullName)" `
    -o $msiOut
if ($LASTEXITCODE -ne 0) { throw "wix build failed with exit code $LASTEXITCODE" }

# Remove helper copy from zip stage folder so ZIP contents remain clean
Remove-Item -LiteralPath (Join-Path $stageDir 'AudioGuardSetup.exe') -Force -ErrorAction SilentlyContinue

$msiItem = Get-Item -LiteralPath $msiOut
$msiSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $msiOut).Hash
$kb = [Math]::Round($msiItem.Length / 1024.0, 1)

Write-Host ""
Write-Host "[OK] Built official Windows Installer MSI:" -ForegroundColor Green
Write-Host "  Path   : $msiOut"
Write-Host "  Size   : $kb KB"
Write-Host "  SHA256 : $msiSha"
Write-Host ""
