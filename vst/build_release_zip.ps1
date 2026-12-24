#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$Version = '0.1.0',
    [switch]$SkipBuild,
    [switch]$IncludeModels
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/..").Path
$vstSrc = Join-Path $root 'vst'
$distVst = Join-Path $root 'dist\vst'

if (-not $SkipBuild) {
    & (Join-Path $vstSrc 'build_vst.ps1')
    if ($LASTEXITCODE -ne 0) { throw "vst/build_vst.ps1 failed" }
}

$pkgName = if ($IncludeModels) {
    "AudioGuard-VST-$Version-win-x64-offline"
} else {
    "AudioGuard-VST-$Version-win-x64"
}
$stageDir = Join-Path $root "dist\$pkgName"
$zipPath = Join-Path $root "dist\$pkgName.zip"

if (Test-Path -LiteralPath $stageDir) { Remove-Item -LiteralPath $stageDir -Recurse -Force }
if (Test-Path -LiteralPath $zipPath) { Remove-Item -LiteralPath $zipPath -Force }
New-Item -ItemType Directory -Force -Path $stageDir | Out-Null

# Binaries
foreach ($bin in 'audioguard_vst.dll', 'audioguard_deck.exe') {
    $p = Join-Path $distVst $bin
    if (-not (Test-Path -LiteralPath $p)) { throw "Missing built binary: $p" }
    Copy-Item -LiteralPath $p -Destination (Join-Path $stageDir $bin) -Force
}

# Installer / uninstaller scripts & docs
foreach ($f in 'Install-AudioGuard-VST.cmd', 'Uninstall-AudioGuard-VST.cmd', 'install_vst.ps1', 'auto_eqapo_mic.ps1', 'uninstall_vst.ps1', 'README.md') {
    Copy-Item -LiteralPath (Join-Path $vstSrc $f) -Destination (Join-Path $stageDir $f) -Force
}

# Legal notices
foreach ($doc in 'LICENSE', 'NOTICE', 'THIRD_PARTY_NOTICES.md') {
    Copy-Item -LiteralPath (Join-Path $root $doc) -Destination (Join-Path $stageDir $doc) -Force
}

# Optional offline ONNX weights (default portable ZIP lets install_vst.ps1 download & SHA-256-verify DeepFilterNet3-LL MIT weights)
if ($IncludeModels) {
    $llSrc = Join-Path $distVst 'll'
    if (-not (Test-Path -LiteralPath (Join-Path $llSrc 'enc.onnx'))) {
        throw "Missing dist/vst/ll/*.onnx for -IncludeModels build."
    }
    $llDst = Join-Path $stageDir 'll'
    New-Item -ItemType Directory -Force -Path $llDst | Out-Null
    foreach ($m in 'enc.onnx', 'erb_dec.onnx', 'df_dec.onnx') {
        Copy-Item -LiteralPath (Join-Path $llSrc $m) -Destination (Join-Path $llDst $m) -Force
    }
}

Compress-Archive -Path (Join-Path $stageDir '*') -DestinationPath $zipPath -CompressionLevel Optimal -Force
$zipItem = Get-Item -LiteralPath $zipPath
$zipSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $zipPath).Hash
$kb = [Math]::Round($zipItem.Length / 1024.0, 1)

# Build self-contained single-EXE GUI installer (AudioGuardSetup.exe + AGBUNDLE ZIP trailer + SHA-256)
$setupStub = Join-Path $vstSrc 'target\release\AudioGuardSetup.exe'
$setupFullOut = Join-Path $root 'dist\AudioGuardSetup.exe'
$sumsLines = @("$($zipSha.ToLowerInvariant())  $pkgName.zip")

if (Test-Path -LiteralPath $setupStub) {
    $stubBytes = [System.IO.File]::ReadAllBytes($setupStub)
    $zipBytes = [System.IO.File]::ReadAllBytes($zipPath)
    $shaAlg = [System.Security.Cryptography.SHA256]::Create()
    $zipShaBytes = $shaAlg.ComputeHash($zipBytes)
    $shaAlg.Dispose()
    $lenBytes = [System.BitConverter]::GetBytes([UInt64]$zipBytes.LongLength)
    $magicBytes = [System.Text.Encoding]::ASCII.GetBytes('AGBUNDLE')

    $fs = [System.IO.File]::Create($setupFullOut)
    try {
        $fs.Write($stubBytes, 0, $stubBytes.Length)
        $fs.Write($zipBytes, 0, $zipBytes.Length)
        $fs.Write($lenBytes, 0, $lenBytes.Length)
        $fs.Write($zipShaBytes, 0, $zipShaBytes.Length)
        $fs.Write($magicBytes, 0, $magicBytes.Length)
    } finally {
        $fs.Dispose()
    }
    $exeSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $setupFullOut).Hash
    $exeKb = [Math]::Round((Get-Item -LiteralPath $setupFullOut).Length / 1024.0, 1)
    $sumsLines += "$($exeSha.ToLowerInvariant())  AudioGuardSetup.exe"
    Write-Host "[OK] Built single-file GUI installer: $setupFullOut ($exeKb KB, SHA256=$exeSha)" -ForegroundColor Green
}

# Build official WiX v5 MSI if `wix` is available on PATH, then include its checksum
$msiScript = Join-Path $vstSrc 'build_msi.ps1'
if ((Test-Path -LiteralPath $msiScript) -and (Get-Command wix -ErrorAction SilentlyContinue)) {
    & $msiScript -Version $Version
    if ($LASTEXITCODE -ne 0) { throw "vst/build_msi.ps1 failed" }
}
$msiPath = Join-Path $root "dist\AudioGuard-$Version-win-x64.msi"
if (Test-Path -LiteralPath $msiPath) {
    $msiSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $msiPath).Hash
    $sumsLines += "$($msiSha.ToLowerInvariant())  AudioGuard-$Version-win-x64.msi"
}
foreach ($extraPkg in "AudioGuard-P47C1-$Version.zip", "AudioGuard-Dictate-$Version-win-x64.zip") {
    $extraPath = Join-Path $root "dist\$extraPkg"
    if (Test-Path -LiteralPath $extraPath) {
        $extraSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $extraPath).Hash
        $sumsLines += "$($extraSha.ToLowerInvariant())  $extraPkg"
    }
}

# Emit unified SHA256SUMS.txt alongside ZIP/EXE/MSI for GitHub Releases & quick_install.ps1
$sumsPath = Join-Path $root 'dist\SHA256SUMS.txt'
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($sumsPath, ($sumsLines -join "`n") + "`n", $utf8NoBom)

Write-Host ""
Write-Host "[OK] Built portable release archive:" -ForegroundColor Green
Write-Host "  Path   : $zipPath"
Write-Host "  Size   : $kb KB"
Write-Host "  SHA256 : $zipSha"
Write-Host "  Sums   : $sumsPath"
Write-Host ""
