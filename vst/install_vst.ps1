#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$SourceDir = '',
    [string]$EqApoDir = 'C:\Program Files\EqualizerAPO',
    [string]$ObsVstDir = 'C:\Program Files\VSTPlugins',
    [string]$AppInstallDir = '',
    [string]$IpcDir = '',
    [string]$StartMenuDir = '',
    [string]$DeviceFilter = 'all',
    [switch]$InstallObs,
    [switch]$ObsOnly,
    [switch]$NoAutostart,
    [switch]$SkipShortcut,
    [switch]$SkipRegistry,
    [switch]$NoLaunch,
    [switch]$PreserveDeck,
    [switch]$SkipModelDownload
)

$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrWhiteSpace($SourceDir)) {
    $SourceDir = if (-not [string]::IsNullOrWhiteSpace($PSScriptRoot)) {
        $PSScriptRoot
    } elseif (-not [string]::IsNullOrWhiteSpace($MyInvocation.MyCommand.Path)) {
        Split-Path -Parent $MyInvocation.MyCommand.Path
    } else {
        (Get-Location).Path
    }
}

# Pinned upstream DeepFilterNet3-LL (MIT / Apache-2.0) hashes from tools/models.json
$DfnArchiveUrl = 'https://raw.githubusercontent.com/Rikorose/DeepFilterNet/7b14b895fe7fc42cab72b4a4c1e49c982bd6404b/models/DeepFilterNet3_ll_onnx.tar.gz'
$DfnArchiveSha = '5998E58E8BA0E09BB76986EF97B84AFA065A571EF282D4A1222F341E3251CF3A'
$ModelHashes = @{
    'enc.onnx'     = 'C881C5AA9B43C1C1842A323CEA1A4ECE78CB23F98B856AA3FC743118A93C1FFB'
    'erb_dec.onnx' = 'B43B7D841CF3DF9069FA35063F1B0E42B165E94E4198CBFBF1B0D45C9D9F8E31'
    'df_dec.onnx'  = 'FD5D9E15CBBD66F8FFE995BBA8300FF720CB20DA9F5B6A962500A6FC38CA226C'
}

$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$BlockStart = '# >>> AudioGuard-Win >>>'
$BlockEnd = '# <<< AudioGuard-Win <<<'

function Resolve-BinaryDir([string]$BaseDir) {
    $candidates = @(
        $BaseDir,
        (Join-Path $BaseDir '..\dist\vst'),
        (Join-Path $BaseDir 'dist\vst')
    )
    foreach ($c in $candidates) {
        if ((Test-Path -LiteralPath (Join-Path $c 'audioguard_vst.dll')) -and
            (Test-Path -LiteralPath (Join-Path $c 'audioguard_deck.exe'))) {
            return (Resolve-Path -LiteralPath $c).Path
        }
    }
    throw "Could not find audioguard_vst.dll and audioguard_deck.exe in '$BaseDir'. Run vst/build_vst.ps1 first or extract the full release ZIP."
}

function Test-VerifiedModels([string]$Dir) {
    if (-not (Test-Path -LiteralPath $Dir)) { return $false }
    foreach ($name in $ModelHashes.Keys) {
        $p = Join-Path $Dir $name
        if (-not (Test-Path -LiteralPath $p)) { return $false }
        $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $p).Hash.ToUpperInvariant()
        if ($hash -ne $ModelHashes[$name]) {
            throw "SHA-256 mismatch for '$p' (expected $($ModelHashes[$name]), got $hash). Refusing to install tampered model."
        }
    }
    return $true
}

function Resolve-OrDownloadModels([string]$BaseDir, [string]$BinDir, [string]$CacheRoot) {
    $candidates = @(
        (Join-Path $BinDir 'll'),
        (Join-Path $BaseDir 'll'),
        (Join-Path $CacheRoot 'll'),
        (Join-Path $CacheRoot 'll_cache'),
        (Join-Path $BaseDir '..\assets\ll'),
        (Join-Path $BaseDir 'assets\ll')
    )
    foreach ($c in $candidates) {
        if (Test-VerifiedModels $c) {
            return (Resolve-Path -LiteralPath $c).Path
        }
    }

    if ($SkipModelDownload) {
        throw "DeepFilterNet3-LL ONNX models not found locally and -SkipModelDownload was set."
    }

    Write-Host "[Models] Downloading verified DeepFilterNet3-LL weights (MIT / Apache-2.0)..." -ForegroundColor Cyan
    $llCache = Join-Path $CacheRoot 'll_cache'
    New-Item -ItemType Directory -Force -Path $llCache | Out-Null
    $archive = Join-Path $llCache 'DeepFilterNet3_ll_onnx.tar.gz'
    $partial = "$archive.partial"

    if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial -Force }
    & curl.exe --fail --location --silent --show-error --retry 3 --max-time 300 $DfnArchiveUrl --output $partial
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to download DeepFilterNet3-LL archive from upstream GitHub."
    }
    $dlHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $partial).Hash.ToUpperInvariant()
    if ($dlHash -ne $DfnArchiveSha) {
        Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
        throw "Downloaded archive SHA-256 mismatch (expected $DfnArchiveSha, got $dlHash)."
    }
    Move-Item -LiteralPath $partial -Destination $archive -Force

    & tar.exe -xf $archive -C $llCache --strip-components 2
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to extract DeepFilterNet3_ll_onnx.tar.gz using tar.exe."
    }
    if (-not (Test-VerifiedModels $llCache)) {
        throw "Extracted ONNX files failed SHA-256 verification."
    }
    Write-Host "[Models] Verified enc.onnx, erb_dec.onnx, df_dec.onnx (SHA-256 OK)." -ForegroundColor Green
    return $llCache
}

function Test-SamePath([string]$A, [string]$B) {
    try {
        $fa = [System.IO.Path]::GetFullPath($A).TrimEnd('\', '/')
        $fb = [System.IO.Path]::GetFullPath($B).TrimEnd('\', '/')
        return $fa.Equals($fb, [System.StringComparison]::OrdinalIgnoreCase)
    } catch {
        return $false
    }
}

function Copy-VstBundle([string]$BinDir, [string]$ModelDir, [string]$TargetVstDir) {
    New-Item -ItemType Directory -Force -Path $TargetVstDir | Out-Null
    $srcDll = Join-Path $BinDir 'audioguard_vst.dll'
    $targetDll = Join-Path $TargetVstDir 'audioguard_vst.dll'
    if (-not (Test-SamePath $srcDll $targetDll)) {
        try {
            Copy-Item -LiteralPath $srcDll -Destination $targetDll -Force
        } catch {
            throw "Could not overwrite '$targetDll' (it may be loaded by audiodg.exe or OBS). Close OBS / temporarily disable the VST in Equalizer APO Configurator, then re-run the installer. Details: $($_.Exception.Message)"
        }
    }
    $targetLl = Join-Path $TargetVstDir 'll'
    New-Item -ItemType Directory -Force -Path $targetLl | Out-Null
    foreach ($name in $ModelHashes.Keys) {
        $srcM = Join-Path $ModelDir $name
        $dstM = Join-Path $targetLl $name
        if (-not (Test-SamePath $srcM $dstM)) {
            Copy-Item -LiteralPath $srcM -Destination $dstM -Force
        }
    }
    return $targetDll
}

function Remove-AudioGuardBlock([string]$Text) {
    $pattern = '(?ms)(?:\r?\n)*' + [regex]::Escape($BlockStart) + '.*?' + [regex]::Escape($BlockEnd) + '\r?\n?'
    $cleaned = [regex]::Replace($Text, $pattern, '')
    return $cleaned.TrimEnd("`r", "`n")
}

function Stop-RunningDeck([string]$TargetExe) {
    $procs = Get-Process -Name 'audioguard_deck' -ErrorAction SilentlyContinue
    foreach ($p in $procs) {
        try {
            $pPath = $p.Path
            if ([string]::IsNullOrEmpty($pPath) -or ($pPath -ieq $TargetExe)) {
                $p.CloseMainWindow() | Out-Null
                if (-not $p.WaitForExit(1500)) {
                    $p.Kill()
                    $p.WaitForExit(1500) | Out-Null
                }
            }
        } catch {
            # Ignore process exit race
        }
    }
}

function Write-Shortcut([string]$LinkPath, [string]$TargetPath, [string]$WorkDir, [string]$Description) {
    $shell = New-Object -ComObject WScript.Shell
    $sc = $shell.CreateShortcut($LinkPath)
    $sc.TargetPath = $TargetPath
    $sc.WorkingDirectory = $WorkDir
    $sc.Description = $Description
    $sc.Save()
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

$binDir = Resolve-BinaryDir $SourceDir
$modelDir = Resolve-OrDownloadModels $SourceDir $binDir $AppInstallDir

Write-Host ""
Write-Host "=== AudioGuard-Win VST2 + Streamer Mic Deck Installer ===" -ForegroundColor Cyan
Write-Host "Source binaries : $binDir"
Write-Host "Verified models : $modelDir"

# 1. Install AudioGuard desktop control + local helper bundle into user LocalAppData
New-Item -ItemType Directory -Force -Path $AppInstallDir | Out-Null
$srcDeck = Join-Path $binDir 'audioguard_deck.exe'
$deckTarget = Join-Path $AppInstallDir 'audioguard_deck.exe'
if ((-not $PreserveDeck) -and (-not (Test-SamePath $srcDeck $deckTarget))) {
    Stop-RunningDeck $deckTarget
    Copy-Item -LiteralPath $srcDeck -Destination $deckTarget -Force
}
$srcAppDll = Join-Path $binDir 'audioguard_vst.dll'
$dstAppDll = Join-Path $AppInstallDir 'audioguard_vst.dll'
if (-not (Test-SamePath $srcAppDll $dstAppDll)) {
    Copy-Item -LiteralPath $srcAppDll -Destination $dstAppDll -Force
}
$appLl = Join-Path $AppInstallDir 'll'
New-Item -ItemType Directory -Force -Path $appLl | Out-Null
foreach ($m in $ModelHashes.Keys) {
    $srcM = Join-Path $modelDir $m
    $dstM = Join-Path $appLl $m
    if (-not (Test-SamePath $srcM $dstM)) {
        Copy-Item -LiteralPath $srcM -Destination $dstM -Force
    }
}
foreach ($extra in 'install_vst.ps1', 'auto_eqapo_mic.ps1', 'Install-AudioGuard-VST.cmd', 'uninstall_vst.ps1', 'Uninstall-AudioGuard-VST.cmd', 'README.md', 'LICENSE', 'NOTICE', 'THIRD_PARTY_NOTICES.md') {
    $srcExtra = Join-Path $SourceDir $extra
    if (-not (Test-Path -LiteralPath $srcExtra)) {
        $srcExtra = Join-Path $binDir $extra
    }
    if (Test-Path -LiteralPath $srcExtra) {
        $dstExtra = Join-Path $AppInstallDir $extra
        if (-not (Test-SamePath $srcExtra $dstExtra)) {
            Copy-Item -LiteralPath $srcExtra -Destination $dstExtra -Force
        }
    }
}
# Link local Bai 18 Dictate engine (audioguard.exe + assets/vi) & optional H4 Beta weights if present on host
foreach ($candRoot in @((Join-Path $SourceDir '..'), $SourceDir, (Join-Path $binDir '..\..'))) {
    try {
        $fullRoot = (Resolve-Path -LiteralPath $candRoot -ErrorAction Stop).Path
        if ((Test-Path -LiteralPath (Join-Path $fullRoot 'dist\cpu\audioguard.exe')) -and
            (Test-Path -LiteralPath (Join-Path $fullRoot 'assets\vi\tokens.txt'))) {
            [System.IO.File]::WriteAllText((Join-Path $AppInstallDir 'dictate_root.txt'), $fullRoot, $Utf8NoBom)
            Write-Host "[OK] Linked Bai 18 Dictate engine (F8) -> $fullRoot" -ForegroundColor Green
            $h4Src = Join-Path $fullRoot 'runs\phase41\kaggle_out\extracted\P41_H4_sp80_paired\folded_onnx_ep_final'
            if ((Test-Path -LiteralPath (Join-Path $h4Src 'enc.onnx')) -and
                (Test-Path -LiteralPath (Join-Path $h4Src 'erb_dec.onnx')) -and
                (Test-Path -LiteralPath (Join-Path $h4Src 'df_dec.onnx'))) {
                $appH4 = Join-Path $AppInstallDir 'll_h4'
                New-Item -ItemType Directory -Force -Path $appH4 | Out-Null
                foreach ($m in 'enc.onnx', 'erb_dec.onnx', 'df_dec.onnx') {
                    Copy-Item -LiteralPath (Join-Path $h4Src $m) -Destination (Join-Path $appH4 $m) -Force
                }
                Write-Host "[OK] Installed optional H4 Beta weights -> $appH4" -ForegroundColor Green
            }
            foreach ($p47Spec in @(
                @{ Name = 'll_p47_c1'; Rel = 'runs\phase47\modal_out\s47c_c1_4701\stage1_P47_C1\onnx_ep24' },
                @{ Name = 'll_p47_b1'; Rel = 'runs\phase47\modal_out\s47b_b1_4701\stage1_P47_B1\onnx_ep24' }
            )) {
                $p47Src = Join-Path $fullRoot $p47Spec.Rel
                if ((Test-Path -LiteralPath (Join-Path $p47Src 'priv_enc.onnx')) -and
                    (Test-Path -LiteralPath (Join-Path $p47Src 'p47_router.onnx')) -and
                    (Test-Path -LiteralPath (Join-Path $p47Src 'p47_gate.onnx'))) {
                    $appP47 = Join-Path $AppInstallDir $p47Spec.Name
                    New-Item -ItemType Directory -Force -Path $appP47 | Out-Null
                    foreach ($f in 'priv_enc.onnx', 'priv_erb_dec.onnx', 'priv_df_dec.onnx', 'p47_router.onnx', 'p47_gate.onnx', 'p47_meta.json') {
                        $sf = Join-Path $p47Src $f
                        if (Test-Path -LiteralPath $sf) {
                            Copy-Item -LiteralPath $sf -Destination (Join-Path $appP47 $f) -Force
                        }
                    }
                    $trainedRt = Join-Path $fullRoot 'runs\phase48\screen\exported_B3_s4701_ep6\p47_router.onnx'
                    if (Test-Path -LiteralPath $trainedRt) {
                        Copy-Item -LiteralPath $trainedRt -Destination (Join-Path $appP47 'p47_router.onnx') -Force
                    }
                    Write-Host "[OK] Installed optional $($p47Spec.Name) weights -> $appP47" -ForegroundColor Green
                }
            }
            break
        }
    } catch {}
}
Write-Host "[OK] Installed AudioGuard Desktop -> $deckTarget" -ForegroundColor Green

# 2. Initialize cross-session IPC folder (C:\Users\Public\AudioGuard) + grant LOCAL SERVICE access for audiodg.exe
New-Item -ItemType Directory -Force -Path $IpcDir | Out-Null
try {
    & icacls.exe $IpcDir /grant '*S-1-5-19:(OI)(CI)M' '*S-1-5-32-545:(OI)(CI)M' /Q 2>$null | Out-Null
} catch {}
$stateFile = Join-Path $IpcDir 'live_state.bin'
if (-not (Test-Path -LiteralPath $stateFile)) {
    $prevIpc = $env:AUDIOGUARD_IPC_DIR
    try {
        $env:AUDIOGUARD_IPC_DIR = $IpcDir
        Start-Process -FilePath $deckTarget -ArgumentList '--cmd', 'on' -Wait -NoNewWindow
    } finally {
        if ($null -eq $prevIpc) {
            Remove-Item Env:AUDIOGUARD_IPC_DIR -ErrorAction SilentlyContinue
        } else {
            $env:AUDIOGUARD_IPC_DIR = $prevIpc
        }
    }
}
Write-Host "[OK] Cross-session live IPC ready -> $IpcDir" -ForegroundColor Green

# 3. Start Menu shortcut & optional per-user autostart
if (-not $SkipShortcut -and -not [string]::IsNullOrWhiteSpace($StartMenuDir)) {
    New-Item -ItemType Directory -Force -Path $StartMenuDir | Out-Null
    $lnkPath = Join-Path $StartMenuDir 'AudioGuard.lnk'
    Write-Shortcut $lnkPath $deckTarget $AppInstallDir 'AudioGuard live microphone denoiser (Ctrl+Alt+N/S/M/A)'
    Write-Host "[OK] Created Start Menu shortcut -> $lnkPath" -ForegroundColor Green
}

if (-not $NoAutostart -and -not $SkipRegistry) {
    $runKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'
    if (Test-Path $runKey) {
        Set-ItemProperty -Path $runKey -Name 'AudioGuardMicDeck' -Value "`"$deckTarget`" --minimized"
        Write-Host "[OK] Enabled per-user autostart (minimized to tray)" -ForegroundColor Green
    }
}

# 4. Install VST2 plugin into Equalizer APO (physical microphone, Stage: capture only)
$eqInstalled = $false
if (-not $ObsOnly) {
    if (Test-Path -LiteralPath $EqApoDir) {
        $eqVstDir = Join-Path $EqApoDir 'VSTPlugins'
        $eqCfgDir = Join-Path $EqApoDir 'config'
        New-Item -ItemType Directory -Force -Path $eqCfgDir | Out-Null

        $installedDll = Copy-VstBundle $binDir $modelDir $eqVstDir
        $appH4Dir = Join-Path $AppInstallDir 'll_h4'
        if ((Test-Path -LiteralPath (Join-Path $appH4Dir 'enc.onnx')) -and
            (Test-Path -LiteralPath (Join-Path $appH4Dir 'erb_dec.onnx')) -and
            (Test-Path -LiteralPath (Join-Path $appH4Dir 'df_dec.onnx'))) {
            $eqH4 = Join-Path $eqVstDir 'll_h4'
            New-Item -ItemType Directory -Force -Path $eqH4 | Out-Null
            foreach ($m in 'enc.onnx', 'erb_dec.onnx', 'df_dec.onnx') {
                Copy-Item -LiteralPath (Join-Path $appH4Dir $m) -Destination (Join-Path $eqH4 $m) -Force
            }
        }
        foreach ($p47Name in 'll_p47_c1', 'll_p47_b1') {
            $appP47Dir = Join-Path $AppInstallDir $p47Name
            if ((Test-Path -LiteralPath (Join-Path $appP47Dir 'priv_enc.onnx')) -and
                (Test-Path -LiteralPath (Join-Path $appP47Dir 'p47_router.onnx'))) {
                $eqP47 = Join-Path $eqVstDir $p47Name
                New-Item -ItemType Directory -Force -Path $eqP47 | Out-Null
                foreach ($f in 'priv_enc.onnx', 'priv_erb_dec.onnx', 'priv_df_dec.onnx', 'p47_router.onnx', 'p47_gate.onnx', 'p47_meta.json') {
                    $sf = Join-Path $appP47Dir $f
                    if (Test-Path -LiteralPath $sf) {
                        Copy-Item -LiteralPath $sf -Destination (Join-Path $eqP47 $f) -Force
                    }
                }
            }
        }
        # Ensure audiodg.exe (NT AUTHORITY\LOCAL SERVICE / Users) always has Read+Execute on DLL & ONNX weights
        try {
            & icacls.exe $eqVstDir /grant '*S-1-5-19:(OI)(CI)RX' '*S-1-5-32-545:(OI)(CI)RX' /Q 2>$null | Out-Null
        } catch {}

        $agCfgPath = Join-Path $eqCfgDir 'audioguard.txt'
        $agCfgLines = @(
            '# AudioGuard-Win Physical Microphone Denoiser (DFN3-LL + HarmonicShield)',
            '# Managed by AudioGuard-Win installer. Live hotkeys via AudioGuard Mic Deck: Ctrl+Alt+N / S / M / A.',
            '# Scoped strictly to Stage: capture so playback speakers and headphones are never processed.',
            'Stage: capture',
            "Device: $DeviceFilter",
            'VSTPlugin: Library audioguard_vst.dll'
        )
        [System.IO.File]::WriteAllText($agCfgPath, ($agCfgLines -join "`r`n") + "`r`n", $Utf8NoBom)

        $mainCfgPath = Join-Path $eqCfgDir 'config.txt'
        $backupPath = Join-Path $eqCfgDir 'config.txt.audioguard.bak'
        $existingText = ''
        if (Test-Path -LiteralPath $mainCfgPath) {
            $existingText = [System.IO.File]::ReadAllText($mainCfgPath, [System.Text.Encoding]::UTF8)
            if (-not (Test-Path -LiteralPath $backupPath)) {
                Copy-Item -LiteralPath $mainCfgPath -Destination $backupPath -Force
                Write-Host "[OK] Backed up original Equalizer APO config -> $backupPath" -ForegroundColor Green
            }
        }

        $cleanBody = Remove-AudioGuardBlock $existingText
        # Equalizer APO's untouched stock demo applies `Preamp: -6 dB` + `example.txt` (+4 dB bass) to capture mics too;
        # scope stock demo strictly to playback (`Stage: post-mix`) so the mic runs at clean 0 dB unity gain.
        if ((-not [string]::IsNullOrWhiteSpace($cleanBody)) -and ($cleanBody -notmatch '(?mi)^\s*Stage\s*:') -and ($cleanBody -match '(?mi)^\s*Include\s*:\s*example\.txt')) {
            $cleanBody = "Stage: post-mix`r`n$cleanBody"
        }
        $agBlock = "$BlockStart`r`nInclude: audioguard.txt`r`n$BlockEnd`r`n"
        $newConfig = if ([string]::IsNullOrEmpty($cleanBody)) {
            $agBlock
        } else {
            "$cleanBody`r`n`r`n$agBlock"
        }
        [System.IO.File]::WriteAllText($mainCfgPath, $newConfig, $Utf8NoBom)
        try {
            & icacls.exe $eqCfgDir /grant '*S-1-5-19:(OI)(CI)R' '*S-1-5-32-545:(OI)(CI)R' /Q 2>$null | Out-Null
        } catch {}
        $eqInstalled = $true

        Write-Host "[OK] Installed VST2 plugin -> $installedDll" -ForegroundColor Green
        Write-Host "[OK] Configured Equalizer APO capture filter -> $agCfgPath" -ForegroundColor Green
    } else {
        Write-Warning "Equalizer APO was not detected at '$EqApoDir'."
        Write-Host "  To filter your physical Windows microphone globally (Discord/Zoom/Zalo/games):" -ForegroundColor Yellow
        Write-Host "    1. Install Equalizer APO (GPLv2): https://sourceforge.net/projects/equalizerapo/" -ForegroundColor Yellow
        Write-Host "    2. Open Equalizer APO Configurator -> Capture devices -> check your mic -> reboot." -ForegroundColor Yellow
        Write-Host "    3. Re-run Install-AudioGuard-VST.cmd (or use -ObsOnly for OBS Studio only)." -ForegroundColor Yellow
    }
}

# 5. Optional OBS Studio / DAW VST2 path
$obsInstalled = $false
if ($InstallObs -or $ObsOnly) {
    $obsDll = Copy-VstBundle $binDir $modelDir $ObsVstDir
    $obsInstalled = $true
    Write-Host "[OK] Installed OBS / DAW VST2 plugin -> $obsDll" -ForegroundColor Green
}

# 6. Launch Streamer Mic Deck
if ((-not $NoLaunch) -and (-not $PreserveDeck)) {
    Start-Process -FilePath $deckTarget -WorkingDirectory $AppInstallDir
}

Write-Host ""
Write-Host "=== Installation Summary ===" -ForegroundColor Cyan
Write-Host "  AudioGuard Mic Deck : Installed ($deckTarget)"
Write-Host "  Equalizer APO VST2  : $(if ($eqInstalled) { "Installed ($EqApoDir\VSTPlugins\audioguard_vst.dll)" } else { 'Not installed' })"
Write-Host "  OBS / DAW VST2      : $(if ($obsInstalled) { "Installed ($ObsVstDir\audioguard_vst.dll)" } else { 'Skipped (pass -InstallObs to add)' })"
Write-Host ""
Write-Host "  Live Streamer Hotkeys (work mid-call / in-game, 10 ms click-free crossfade):"
Write-Host "    Ctrl+Alt+N  : Toggle Denoiser ON / BYPASS"
Write-Host "    Ctrl+Alt+S  : Cycle Mode (Speech -> Universal -> Singing v6 -> Singing v7)"
Write-Host "    Ctrl+Alt+M  : Streamer Mic MUTE (pins red corner HUD)"
Write-Host "    Ctrl+Alt+A  : Cycle Strength (Max 100 dB -> Natural 20 dB -> Light 12 dB)"
Write-Host "    Ctrl+Alt+D  : Toggle Voice-to-Keyboard Dictation (F8)"
Write-Host ""
