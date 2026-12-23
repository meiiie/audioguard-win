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
foreach ($f in 'Install-AudioGuard-VST.cmd', 'Uninstall-AudioGuard-VST.cmd', 'install_vst.ps1', 'uninstall_vst.ps1', 'README.md') {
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

# Emit SHA256SUMS.txt alongside ZIP for GitHub Releases & quick_install.ps1 verification
$sumsPath = Join-Path $root 'dist\SHA256SUMS.txt'
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($sumsPath, "$($zipSha.ToLowerInvariant())  $pkgName.zip`n", $utf8NoBom)

Write-Host ""
Write-Host "[OK] Built portable release archive:" -ForegroundColor Green
Write-Host "  Path   : $zipPath"
Write-Host "  Size   : $kb KB"
Write-Host "  SHA256 : $zipSha"
Write-Host "  Sums   : $sumsPath"
Write-Host ""
