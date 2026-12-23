#Requires -Version 5.1
<#
.SYNOPSIS
    1-line instant installer for AudioGuard-Win VST2 & Desktop Control (Windows x64).
.EXAMPLE
    irm https://raw.githubusercontent.com/meiiie/audioguard-win/main/vst/quick_install.ps1 | iex
#>
[CmdletBinding()]
param(
    [string]$Version = '0.1.0',
    [string]$Repo = 'meiiie/audioguard-win',
    [string]$LocalZip = '',
    [string]$EqApoDir = 'C:\Program Files\EqualizerAPO',
    [string]$ObsVstDir = 'C:\Program Files\VSTPlugins',
    [string]$AppInstallDir = '',
    [string]$IpcDir = '',
    [string]$StartMenuDir = '',
    [switch]$InstallObs,
    [switch]$ObsOnly,
    [switch]$NoAutostart,
    [switch]$SkipShortcut,
    [switch]$SkipRegistry,
    [switch]$SkipPath,
    [switch]$NoLaunch,
    [switch]$SkipModelDownload
)

$ErrorActionPreference = 'Stop'
try { [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false) } catch {}
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

if ([string]::IsNullOrWhiteSpace($AppInstallDir)) {
    $AppInstallDir = Join-Path $env:LOCALAPPDATA 'AudioGuard'
}
$stageRoot = Join-Path $AppInstallDir 'release_stage'

Write-Host ""
Write-Host "=== AudioGuard Quick Installer (Windows x64) ===" -ForegroundColor Cyan

# Step 1/4: Acquire and SHA-256 verify release bundle (with 3x automatic retry)
New-Item -ItemType Directory -Force -Path $AppInstallDir | Out-Null
$zipFile = ''
$expectedZipSha = ''

if (-not [string]::IsNullOrWhiteSpace($LocalZip)) {
    if (-not (Test-Path -LiteralPath $LocalZip)) {
        throw "Specified -LocalZip does not exist: $LocalZip"
    }
    Write-Host "[1/4] Using local package: $LocalZip" -ForegroundColor Yellow
    $zipFile = (Resolve-Path -LiteralPath $LocalZip).Path
} else {
    $assetName = "AudioGuard-VST-$Version-win-x64.zip"
    $baseUrl = "https://github.com/$Repo/releases/download/v$Version"
    $zipUrl = "$baseUrl/$assetName"
    $shaUrl = "$baseUrl/SHA256SUMS.txt"
    $zipFile = Join-Path $AppInstallDir $assetName
    $tmpZip = "$zipFile.tmp"
    $shaFile = Join-Path $AppInstallDir 'SHA256SUMS.txt.tmp'

    Write-Host "[1/4] Downloading AudioGuard v$Version from GitHub Releases..." -ForegroundColor Yellow
    $ok = $false
    for ($try = 1; $try -le 3; $try++) {
        try {
            Remove-Item -Force -ErrorAction SilentlyContinue $tmpZip, $zipFile, $shaFile
            Invoke-WebRequest -Uri $shaUrl -OutFile $shaFile -UseBasicParsing -TimeoutSec 30
            Invoke-WebRequest -Uri $zipUrl -OutFile $tmpZip -UseBasicParsing -TimeoutSec 120
            if ((Test-Path -LiteralPath $tmpZip) -and (Get-Item -LiteralPath $tmpZip).Length -ge 200000) {
                $ok = $true
                break
            }
        } catch {
            if ($try -lt 3) {
                Write-Host "      Retry $try/3 after transient download error..." -ForegroundColor DarkYellow
                Start-Sleep -Seconds (2 * $try)
            } else {
                throw "Download failed from $zipUrl : $($_.Exception.Message)"
            }
        }
    }
    if (-not $ok) { throw "Could not download $zipUrl" }

    # Verify SHA-256 against published SHA256SUMS.txt
    $shaLines = Get-Content -LiteralPath $shaFile -ErrorAction Stop
    foreach ($line in $shaLines) {
        if ($line -match '^\s*([A-Fa-f0-9]{64})\s+\*?(.+?)\s*$') {
            if ($Matches[2].Trim() -ieq $assetName) {
                $expectedZipSha = $Matches[1].ToUpperInvariant()
                break
            }
        }
    }
    if ([string]::IsNullOrWhiteSpace($expectedZipSha)) {
        throw "Could not find checksum for $assetName in SHA256SUMS.txt"
    }
    $actualZipSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $tmpZip).Hash.ToUpperInvariant()
    if ($actualZipSha -ne $expectedZipSha) {
        Remove-Item -Force -ErrorAction SilentlyContinue $tmpZip, $shaFile
        throw "Release ZIP SHA-256 mismatch (expected $expectedZipSha, got $actualZipSha)."
    }
    Move-Item -LiteralPath $tmpZip -Destination $zipFile -Force
    Remove-Item -Force -ErrorAction SilentlyContinue $shaFile
    Write-Host "      Verified release archive ($([math]::Round((Get-Item $zipFile).Length / 1KB, 1)) KB, SHA-256 OK)" -ForegroundColor Green
}

# Step 2/4: Extract into staging directory and prepare user PATH
Write-Host "[2/4] Extracting binaries and configuring user PATH..." -ForegroundColor Yellow
if (Test-Path -LiteralPath $stageRoot) {
    Remove-Item -LiteralPath $stageRoot -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $stageRoot | Out-Null
Expand-Archive -LiteralPath $zipFile -DestinationPath $stageRoot -Force
if ([string]::IsNullOrWhiteSpace($LocalZip)) {
    Remove-Item -Force -ErrorAction SilentlyContinue $zipFile
}

if (-not $SkipPath) {
    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    if ($userPath -notlike "*$AppInstallDir*") {
        $newPath = if ([string]::IsNullOrWhiteSpace($userPath)) { $AppInstallDir } else { "$userPath;$AppInstallDir" }
        [Environment]::SetEnvironmentVariable('Path', $newPath, 'User')
        $env:Path = "$env:Path;$AppInstallDir"
    }
}

# Step 3/4: Run verified install_vst.ps1 (models + Equalizer APO / OBS + Mic Deck)
Write-Host "[3/4] Installing AudioGuard desktop control and verified noise model..." -ForegroundColor Yellow
$installPs1 = Join-Path $stageRoot 'install_vst.ps1'
if (-not (Test-Path -LiteralPath $installPs1)) {
    throw "Extracted bundle is missing install_vst.ps1"
}

$params = @{
    SourceDir     = $stageRoot
    EqApoDir      = $EqApoDir
    ObsVstDir     = $ObsVstDir
    AppInstallDir = $AppInstallDir
    NoLaunch      = $true
}
if (-not [string]::IsNullOrWhiteSpace($IpcDir)) { $params['IpcDir'] = $IpcDir }
if (-not [string]::IsNullOrWhiteSpace($StartMenuDir)) { $params['StartMenuDir'] = $StartMenuDir }
if ($InstallObs) { $params['InstallObs'] = $true }
if ($ObsOnly) { $params['ObsOnly'] = $true }
if ($NoAutostart) { $params['NoAutostart'] = $true }
if ($SkipShortcut) { $params['SkipShortcut'] = $true }
if ($SkipRegistry) { $params['SkipRegistry'] = $true }
if ($SkipModelDownload) { $params['SkipModelDownload'] = $true }

# Check whether Program Files target requires UAC elevation
$needsAdmin = (-not $ObsOnly -and (Test-Path -LiteralPath $EqApoDir) -and ($EqApoDir -like 'C:\Program Files*')) -or
              (($InstallObs -or $ObsOnly) -and ($ObsVstDir -like 'C:\Program Files*'))
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)

if ($needsAdmin -and -not $isAdmin) {
    Write-Host "      Requesting Administrator permission to install plugin into Program Files..." -ForegroundColor Cyan
    $argParts = @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$installPs1`"",
        '-SourceDir', "`"$stageRoot`"",
        '-EqApoDir', "`"$EqApoDir`"",
        '-ObsVstDir', "`"$ObsVstDir`"",
        '-AppInstallDir', "`"$AppInstallDir`"",
        '-NoLaunch'
    )
    if ($InstallObs) { $argParts += '-InstallObs' }
    if ($ObsOnly) { $argParts += '-ObsOnly' }
    if ($NoAutostart) { $argParts += '-NoAutostart' }
    if ($SkipShortcut) { $argParts += '-SkipShortcut' }
    if ($SkipRegistry) { $argParts += '-SkipRegistry' }
    if ($SkipModelDownload) { $argParts += '-SkipModelDownload' }
    $proc = Start-Process -FilePath 'powershell.exe' -Verb RunAs -ArgumentList $argParts -Wait -PassThru
    if ($proc.ExitCode -ne 0) {
        throw "Elevated installation exited with code $($proc.ExitCode)."
    }
} else {
    & $installPs1 @params
    if ($LASTEXITCODE -ne 0) { throw "install_vst.ps1 failed with exit code $LASTEXITCODE" }
}

# Keep copy of install_vst.ps1 inside $AppInstallDir so in-app Setup button works anytime
foreach ($keep in 'install_vst.ps1', 'Install-AudioGuard-VST.cmd', 'audioguard_vst.dll') {
    $srcKeep = Join-Path $stageRoot $keep
    if (Test-Path -LiteralPath $srcKeep) {
        Copy-Item -LiteralPath $srcKeep -Destination (Join-Path $AppInstallDir $keep) -Force
    }
}
Remove-Item -LiteralPath $stageRoot -Recurse -Force -ErrorAction SilentlyContinue

# Step 4/4: Open AudioGuard straight into the Welcome / Setup screen
$deckExe = Join-Path $AppInstallDir 'audioguard_deck.exe'
if (-not $NoLaunch -and (Test-Path -LiteralPath $deckExe)) {
    Write-Host "[4/4] Launching AudioGuard..." -ForegroundColor Green
    Start-Process -FilePath $deckExe -ArgumentList '--welcome' -WorkingDirectory $AppInstallDir
} else {
    Write-Host "[4/4] AudioGuard ready at $deckExe" -ForegroundColor Green
}

Write-Host ""
Write-Host "Installation complete. You can close this window." -ForegroundColor Green
Write-Host ""
