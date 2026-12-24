#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$EqApoDir = 'C:\Program Files\EqualizerAPO',
    [string]$ObsVstDir = 'C:\Program Files\VSTPlugins',
    [string]$AppInstallDir = '',
    [string]$IpcDir = '',
    [string]$StartMenuDir = '',
    [switch]$RemoveObs,
    [switch]$KeepIpcState,
    [switch]$SkipRegistry
)

$ErrorActionPreference = 'Stop'

$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$BlockStart = '# >>> AudioGuard-Win >>>'
$BlockEnd = '# <<< AudioGuard-Win <<<'

function Remove-AudioGuardBlock([string]$Text) {
    $pattern = '(?ms)(?:\r?\n)*' + [regex]::Escape($BlockStart) + '.*?' + [regex]::Escape($BlockEnd) + '\r?\n?'
    $cleaned = [regex]::Replace($Text, $pattern, '')
    if ([string]::IsNullOrEmpty($cleaned.Trim())) {
        return ''
    }
    return $cleaned.TrimEnd("`r", "`n") + "`r`n"
}

function Remove-VstBundle([string]$VstDir) {
    if (-not (Test-Path -LiteralPath $VstDir)) { return $false }
    $removedAny = $false
    $dllPath = Join-Path $VstDir 'audioguard_vst.dll'
    if (Test-Path -LiteralPath $dllPath) {
        Remove-Item -LiteralPath $dllPath -Force
        $removedAny = $true
    }
    foreach ($sub in 'll', 'll_h4', 'll_p47_c1', 'll_p47_b1') {
        $subDir = Join-Path $VstDir $sub
        if (Test-Path -LiteralPath $subDir) {
            Remove-Item -LiteralPath $subDir -Recurse -Force -ErrorAction SilentlyContinue
            $removedAny = $true
        }
    }
    $oldDll = Join-Path $VstDir 'audioguard_vst.dll.old'
    if (Test-Path -LiteralPath $oldDll) {
        Remove-Item -LiteralPath $oldDll -Force -ErrorAction SilentlyContinue
    }
    return $removedAny
}

if ([string]::IsNullOrWhiteSpace($AppInstallDir)) {
    $AppInstallDir = Join-Path $env:LOCALAPPDATA 'AudioGuard'
}
if ([string]::IsNullOrWhiteSpace($IpcDir)) {
    $pub = if (-not [string]::IsNullOrWhiteSpace($env:PUBLIC)) { $env:PUBLIC } else { 'C:\Users\Public' }
    $IpcDir = Join-Path $pub 'AudioGuard'
}
if ([string]::IsNullOrWhiteSpace($StartMenuDir)) {
    $StartMenuDir = [Environment]::GetFolderPath('Programs')
}

Write-Host ""
Write-Host "=== AudioGuard-Win VST2 + Streamer Mic Deck Uninstaller ===" -ForegroundColor Cyan

# 1. Stop AudioGuard Mic Deck & Bài 18 Dictate helper if running from this install dir
foreach ($pair in @(
    @{ Name = 'audioguard_deck'; Path = (Join-Path $AppInstallDir 'audioguard_deck.exe') },
    @{ Name = 'audioguard'; Path = (Join-Path $AppInstallDir 'audioguard.exe') }
)) {
    $procs = Get-Process -Name $pair.Name -ErrorAction SilentlyContinue
    foreach ($p in $procs) {
        try {
            if ([string]::IsNullOrEmpty($p.Path) -or ($p.Path -ieq $pair.Path)) {
                $p.CloseMainWindow() | Out-Null
                if (-not $p.WaitForExit(1500)) {
                    $p.Kill()
                    $p.WaitForExit(1500) | Out-Null
                }
                Write-Host "[OK] Stopped running $($pair.Name)" -ForegroundColor Green
            }
        } catch {
            # Ignore race
        }
    }
}

# 2. Surgically remove ONLY AudioGuard lines from Equalizer APO config.txt
if (Test-Path -LiteralPath $EqApoDir) {
    $eqCfgDir = Join-Path $EqApoDir 'config'
    $mainCfgPath = Join-Path $eqCfgDir 'config.txt'
    if (Test-Path -LiteralPath $mainCfgPath) {
        $origText = [System.IO.File]::ReadAllText($mainCfgPath, [System.Text.Encoding]::UTF8)
        if ($origText -match [regex]::Escape($BlockStart)) {
            $restored = Remove-AudioGuardBlock $origText
            [System.IO.File]::WriteAllText($mainCfgPath, $restored, $Utf8NoBom)
            Write-Host "[OK] Removed AudioGuard block from $mainCfgPath (your other filters were preserved)" -ForegroundColor Green
        }
    }
    $agCfgPath = Join-Path $eqCfgDir 'audioguard.txt'
    if (Test-Path -LiteralPath $agCfgPath) {
        Remove-Item -LiteralPath $agCfgPath -Force
        Write-Host "[OK] Removed $agCfgPath" -ForegroundColor Green
    }
    if (Remove-VstBundle (Join-Path $EqApoDir 'VSTPlugins')) {
        Write-Host "[OK] Removed AudioGuard VST2 DLL + ONNX models from $EqApoDir\VSTPlugins" -ForegroundColor Green
    }
}

# 3. Remove OBS / DAW VST2 copy if requested or present and removable
if ($RemoveObs -or (Test-Path -LiteralPath (Join-Path $ObsVstDir 'audioguard_vst.dll'))) {
    try {
        if (Remove-VstBundle $ObsVstDir) {
            Write-Host "[OK] Removed AudioGuard VST2 from $ObsVstDir" -ForegroundColor Green
        }
    } catch {
        Write-Warning "Could not remove AudioGuard VST2 from '$ObsVstDir': $($_.Exception.Message)"
    }
}

# 4. Remove Start Menu shortcuts & HKCU autostart
if (-not [string]::IsNullOrWhiteSpace($StartMenuDir)) {
    foreach ($lnkName in 'AudioGuard.lnk', 'AudioGuard Mic Deck.lnk') {
        $lnkPath = Join-Path $StartMenuDir $lnkName
        if (Test-Path -LiteralPath $lnkPath) {
            Remove-Item -LiteralPath $lnkPath -Force
            Write-Host "[OK] Removed Start Menu shortcut ($lnkName)" -ForegroundColor Green
        }
    }
}

if (-not $SkipRegistry) {
    $runKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'
    if (Test-Path $runKey) {
        $prop = Get-ItemProperty -Path $runKey -Name 'AudioGuardMicDeck' -ErrorAction SilentlyContinue
        if ($null -ne $prop) {
            Remove-ItemProperty -Path $runKey -Name 'AudioGuardMicDeck' -Force
            Write-Host "[OK] Removed per-user autostart entry" -ForegroundColor Green
        }
    }
}

# 5. Remove IPC files (unless -KeepIpcState)
if (-not $KeepIpcState -and (Test-Path -LiteralPath $IpcDir)) {
    foreach ($f in 'live_state.bin', 'live_state.bin.tmp', 'live_telemetry.bin', 'live_telemetry.bin.tmp', 'voiceprint_vst.bin', 'campp_voiceprint.bin') {
        $p = Join-Path $IpcDir $f
        if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force }
    }
    $rem = Get-ChildItem -LiteralPath $IpcDir -Force -ErrorAction SilentlyContinue
    if (-not $rem) { Remove-Item -LiteralPath $IpcDir -Force }
    Write-Host "[OK] Cleaned IPC directory $IpcDir" -ForegroundColor Green
}

# 6. Remove installed AudioGuard Mic Deck folder
if (Test-Path -LiteralPath $AppInstallDir) {
    Remove-Item -LiteralPath $AppInstallDir -Recurse -Force -ErrorAction SilentlyContinue
    if (-not (Test-Path -LiteralPath $AppInstallDir)) {
        Write-Host "[OK] Removed $AppInstallDir" -ForegroundColor Green
    } else {
        Write-Host "[Info] Remaining files in $AppInstallDir can be deleted after this window closes." -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "Uninstall complete. Equalizer APO itself was left untouched." -ForegroundColor Green
Write-Host ""
