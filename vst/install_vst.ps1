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
    [string]$ProgressFile = '',
    [string]$Lang = 'vi',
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

# Pinned full-stack companion packs (P47_C1 Singing+Speech, sherpa-onnx v2.0.4, CAM++ 192D, Bai 18 F8 Zipformer-Vi + Silero VAD)
$ReleaseBaseUrl = 'https://github.com/meiiie/audioguard-win/releases/download/v0.1.0'
$SherpaBaseUrl  = 'https://github.com/k2-fsa/sherpa-onnx/releases/download'
$P47C1Url       = "$ReleaseBaseUrl/AudioGuard-P47C1-0.1.0.zip"
$P47C1ZipSha    = 'B01D80C716F81DFE6D34A03A4055F263BC1B0D10807B05EF2556D5B6D94C9CF2'
$P47C1Hashes    = @{
    'priv_enc.onnx'     = 'F01DB225307DF7BA7BBED7DC10B5F6074038A4D3B9DC3CF7C02FA4B6D7EDA396'
    'priv_erb_dec.onnx' = 'AFBCF62B439F711DC595493FCF85EA6663CB7BE926F24A9634B97CC16AB6F6EB'
    'priv_df_dec.onnx'  = '8933C923B17018D51CCA671758CC2144490C55D004113121F8AD7ADD725E906D'
    'p47_router.onnx'   = 'EDF13D51D081CDF17C55D95E57A0893556774053A91445C3D136F6F4429CDD5D'
    'p47_gate.onnx'     = '83FCAC54E7633F750C628A9B81E3FD8CCE063F7D7C1B27B505B780695F6A201E'
    'p47_meta.json'     = '5207262E063CCF771667C563421E1965D07D480CB51D922D806491A340416437'
}
$SherpaRtUrl    = "$SherpaBaseUrl/v2.0.4/sherpa-onnx-v2.0.4-win-x64-shared-MT-Release-lib.tar.bz2"
$SherpaRtSha    = '895A0160132486804490370626028FC97EAC9C2FA3FCF6284B838EBBE4D15050'
$CamppUrl       = "$SherpaBaseUrl/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
$CamppSha       = '53CAB20BA8F2EB2F6E2D89ECC18E88EF3222169B61B4419CBC13666744A4574B'
$DictateUrl     = "$ReleaseBaseUrl/AudioGuard-Dictate-0.1.0-win-x64.zip"
$DictateZipSha  = '2EFFE37B220EA159A6FEAA1EAE52E2BE682BC06A472F64DD21FEB3B1D51FE06A'
$DictateExeSha  = '070510AD1D11EB6257B0EB6E318A3555542DFC9E3A94FB689D94B3F2B836E85B'
$ZipViUrl       = "$SherpaBaseUrl/asr-models/sherpa-onnx-zipformer-vi-30M-int8-2026-02-09.tar.bz2"
$ZipViSha       = 'DA8B637947091829D7EE9EDA23DA2A4EC7CAA399233A3F4E34EB719FB2EA6B9B'
$ZipViHashes    = @{
    'tokens.txt'        = 'CA8171F8BBD516C050B627582F2125C8F5F1F6ED967AB41B0FA9AAE2CF61B492'
    'encoder.int8.onnx' = '8EF5286DD427EB108055C2DDC1982AA31E544706072D5EA228729292DACADE68'
    'decoder.onnx'      = 'CF2AA385B82C9D5D40CD29C3188AF52D0249B3B78F0D4B7EB84AD502D50C7E7F'
    'joiner.int8.onnx'  = '7311D2E17B810ECEA515D79C71CC4668AF8759256A06FA01D27047772320C821'
}
$SileroVadUrl   = "$SherpaBaseUrl/asr-models/silero_vad.onnx"
$SileroVadSha   = '9E2449E1087496D8D4CABA907F23E0BD3F78D91FA552479BB9C23AC09CBB1FD6'

$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$BlockStart = '# >>> AudioGuard-Win >>>'
$BlockEnd = '# <<< AudioGuard-Win <<<'

function Set-InstallProgress([int]$Pct, [string]$Vi, [string]$En) {
    $msg = if ($Lang -ieq 'en') { $En } else { $Vi }
    if (-not [string]::IsNullOrWhiteSpace($ProgressFile)) {
        try {
            $pDir = Split-Path -Parent $ProgressFile
            if (-not [string]::IsNullOrWhiteSpace($pDir)) {
                New-Item -ItemType Directory -Force -Path $pDir | Out-Null
            }
            [System.IO.File]::WriteAllText($ProgressFile, "$Pct|$msg", $Utf8NoBom)
        } catch {}
    }
    Write-Host "[$Pct%] $msg" -ForegroundColor Cyan
}

function Test-FileSha256([string]$Path, [string]$ExpectedUpper) {
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    try {
        return ((Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToUpperInvariant() -eq $ExpectedUpper)
    } catch {
        return $false
    }
}

function Test-DirHashes([string]$Dir, [hashtable]$HashMap) {
    if (-not (Test-Path -LiteralPath $Dir)) { return $false }
    foreach ($k in $HashMap.Keys) {
        if (-not (Test-FileSha256 (Join-Path $Dir $k) $HashMap[$k])) { return $false }
    }
    return $true
}

function Get-VerifiedDownload([string]$Url, [string]$DestPath, [string]$ExpectedSha) {
    if (Test-FileSha256 $DestPath $ExpectedSha) { return }
    $parent = Split-Path -Parent $DestPath
    if (-not [string]::IsNullOrWhiteSpace($parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    $partial = "$DestPath.partial"
    if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue }
    & curl.exe --fail --location --silent --show-error --retry 3 --retry-delay 2 --max-time 600 $Url --output $partial
    if ($LASTEXITCODE -ne 0) {
        Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
        throw "Download failed: $Url"
    }
    if (-not (Test-FileSha256 $partial $ExpectedSha)) {
        Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
        throw "SHA-256 verification failed for $Url"
    }
    Move-Item -LiteralPath $partial -Destination $DestPath -Force
}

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
    $oldDll = Join-Path $TargetVstDir 'audioguard_vst.dll.old'
    if (Test-Path -LiteralPath $oldDll) {
        Remove-Item -LiteralPath $oldDll -Force -ErrorAction SilentlyContinue
    }
    if (-not (Test-SamePath $srcDll $targetDll)) {
        try {
            Copy-Item -LiteralPath $srcDll -Destination $targetDll -Force
        } catch {
            # Loaded by audiodg.exe: rename-in-place allows safe live upgrade on Windows
            try {
                Move-Item -LiteralPath $targetDll -Destination $oldDll -Force
                Copy-Item -LiteralPath $srcDll -Destination $targetDll -Force
            } catch {
                throw "Could not overwrite '$targetDll' (it may be loaded by audiodg.exe or OBS). Close OBS / temporarily disable the VST in Equalizer APO Configurator, then re-run the installer. Details: $($_.Exception.Message)"
            }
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

function Copy-OptionalModelsToVst([string]$AppDir, [string]$TargetVstDir) {
    $appH4Dir = Join-Path $AppDir 'll_h4'
    if ((Test-Path -LiteralPath (Join-Path $appH4Dir 'enc.onnx')) -and
        (Test-Path -LiteralPath (Join-Path $appH4Dir 'erb_dec.onnx')) -and
        (Test-Path -LiteralPath (Join-Path $appH4Dir 'df_dec.onnx'))) {
        $dstH4 = Join-Path $TargetVstDir 'll_h4'
        New-Item -ItemType Directory -Force -Path $dstH4 | Out-Null
        foreach ($m in 'enc.onnx', 'erb_dec.onnx', 'df_dec.onnx') {
            Copy-Item -LiteralPath (Join-Path $appH4Dir $m) -Destination (Join-Path $dstH4 $m) -Force
        }
    }
    foreach ($p47Name in 'll_p47_c1', 'll_p47_b1') {
        $appP47Dir = Join-Path $AppDir $p47Name
        if ((Test-Path -LiteralPath (Join-Path $appP47Dir 'priv_enc.onnx')) -and
            (Test-Path -LiteralPath (Join-Path $appP47Dir 'p47_router.onnx'))) {
            $dstP47 = Join-Path $TargetVstDir $p47Name
            New-Item -ItemType Directory -Force -Path $dstP47 | Out-Null
            foreach ($f in 'priv_enc.onnx', 'priv_erb_dec.onnx', 'priv_df_dec.onnx', 'p47_router.onnx', 'p47_gate.onnx', 'p47_meta.json') {
                $sf = Join-Path $appP47Dir $f
                if (Test-Path -LiteralPath $sf) {
                    Copy-Item -LiteralPath $sf -Destination (Join-Path $dstP47 $f) -Force
                }
            }
        }
    }
}

function Stop-RunningAppProcess([string]$ProcName, [string]$TargetExe) {
    $procs = Get-Process -Name $ProcName -ErrorAction SilentlyContinue
    foreach ($p in $procs) {
        try {
            if ([string]::IsNullOrEmpty($p.Path) -or ($p.Path -ieq $TargetExe)) {
                $p.CloseMainWindow() | Out-Null
                if (-not $p.WaitForExit(1500)) {
                    $p.Kill()
                    $p.WaitForExit(1500) | Out-Null
                }
            }
        } catch {}
    }
}

function Install-FullStackPacks([string]$AppDir, [string]$BaseDir, [string]$BinDir) {
    if ($SkipModelDownload) { return }
    Stop-RunningAppProcess 'audioguard' (Join-Path $AppDir 'audioguard.exe')
    $dlDir = Join-Path $AppDir 'dl_tmp'
    New-Item -ItemType Directory -Force -Path $dlDir | Out-Null
    try {
        # Pack 2: P47_C1 best Singing + Speech denoiser core (35.3 MB)
        $p47Dir = Join-Path $AppDir 'll_p47_c1'
        if (-not (Test-DirHashes $p47Dir $P47C1Hashes)) {
            try {
                Set-InstallProgress 56 'Đang tải lõi lọc Nói + Hát P47_C1 (35 MB)...' 'Downloading P47_C1 Speech + Singing core (35 MB)...'
                $z = Join-Path $dlDir 'AudioGuard-P47C1-0.1.0.zip'
                Get-VerifiedDownload $P47C1Url $z $P47C1ZipSha
                New-Item -ItemType Directory -Force -Path $p47Dir | Out-Null
                Expand-Archive -LiteralPath $z -DestinationPath $p47Dir -Force
                Remove-Item -LiteralPath $z -Force -ErrorAction SilentlyContinue
                if (-not (Test-DirHashes $p47Dir $P47C1Hashes)) { throw 'Extracted P47_C1 failed SHA-256 verification.' }
                Write-Host "[OK] Installed P47_C1 Singing + Speech core -> $p47Dir" -ForegroundColor Green
            } catch {
                Write-Warning "Optional P47_C1 download skipped: $($_.Exception.Message)"
            }
        }

        # Pack 3: sherpa-onnx v2.0.4 runtime DLLs (powers BOTH CAM++ 192D and Bai 18 F8 Dictation)
        $needRt = -not ((Test-Path -LiteralPath (Join-Path $AppDir 'sherpa-onnx-c-api.dll')) -and
                        (Test-Path -LiteralPath (Join-Path $AppDir 'onnxruntime.dll')) -and
                        (Test-Path -LiteralPath (Join-Path $AppDir 'onnxruntime_providers_shared.dll')))
        if ($needRt) {
            try {
                Set-InstallProgress 64 'Đang tải thư viện suy luận sherpa-onnx (8 MB)...' 'Downloading sherpa-onnx runtime DLLs (8 MB)...'
                $rtArc = Join-Path $dlDir 'sherpa-onnx-rt.tar.bz2'
                Get-VerifiedDownload $SherpaRtUrl $rtArc $SherpaRtSha
                $rtStage = Join-Path $dlDir 'rt_stage'
                New-Item -ItemType Directory -Force -Path $rtStage | Out-Null
                & tar.exe -xf $rtArc -C $rtStage --strip-components 1
                if ($LASTEXITCODE -ne 0) { throw 'tar.exe failed extracting sherpa-onnx runtime.' }
                foreach ($dllName in 'sherpa-onnx-c-api.dll', 'onnxruntime.dll', 'onnxruntime_providers_shared.dll') {
                    $srcDll = Join-Path $rtStage "lib\$dllName"
                    if (-not (Test-Path -LiteralPath $srcDll)) { throw "Missing $dllName in runtime archive." }
                    Copy-Item -LiteralPath $srcDll -Destination (Join-Path $AppDir $dllName) -Force
                }
                Remove-Item -LiteralPath $rtArc -Force -ErrorAction SilentlyContinue
                Remove-Item -LiteralPath $rtStage -Recurse -Force -ErrorAction SilentlyContinue
                Write-Host "[OK] Installed sherpa-onnx v2.0.4 runtime DLLs -> $AppDir" -ForegroundColor Green
            } catch {
                Write-Warning "Optional sherpa-onnx runtime skipped: $($_.Exception.Message)"
            }
        }

        # Pack 4: CAM++ 192D gender-symmetric Male+Female speaker verification (Apache-2.0, 27 MB)
        $camppDst = Join-Path $AppDir 'campplus_sv.onnx'
        if (-not (Test-FileSha256 $camppDst $CamppSha)) {
            try {
                Set-InstallProgress 71 'Đang tải mô hình khóa giọng CAM++ 192D Nam/Nữ (27 MB)...' 'Downloading CAM++ 192D Male & Female Voice Lock (27 MB)...'
                Get-VerifiedDownload $CamppUrl $camppDst $CamppSha
                Write-Host "[OK] Installed CAM++ 192D Voice Lock -> $camppDst" -ForegroundColor Green
            } catch {
                Write-Warning "Optional CAM++ 192D download skipped: $($_.Exception.Message)"
            }
        }

        # Pack 5: Bai 18 Voice-to-Keyboard Dictation (audioguard.exe + Zipformer-Vi 30M int8 + Silero VAD)
        $dicExe = Join-Path $AppDir 'audioguard.exe'
        if (-not (Test-FileSha256 $dicExe $DictateExeSha)) {
            $localDic = $null
            foreach ($cand in @(
                (Join-Path $BaseDir 'audioguard.exe'),
                (Join-Path $BaseDir '..\dist\cpu\audioguard.exe'),
                (Join-Path $BinDir '..\cpu\audioguard.exe')
            )) {
                if (Test-FileSha256 $cand $DictateExeSha) {
                    $localDic = $cand
                    break
                }
            }
            if ($null -ne $localDic) {
                Copy-Item -LiteralPath $localDic -Destination $dicExe -Force
                Write-Host "[OK] Installed local Bai 18 F8 Dictation engine -> $dicExe" -ForegroundColor Green
            } else {
                try {
                    Set-InstallProgress 76 'Đang tải động cơ gõ giọng nói F8 Bài 18 (9 MB)...' 'Downloading Bai 18 F8 Dictation engine (9 MB)...'
                    $dz = Join-Path $dlDir 'AudioGuard-Dictate-0.1.0-win-x64.zip'
                    Get-VerifiedDownload $DictateUrl $dz $DictateZipSha
                    Expand-Archive -LiteralPath $dz -DestinationPath $AppDir -Force
                    Remove-Item -LiteralPath $dz -Force -ErrorAction SilentlyContinue
                    if (-not (Test-FileSha256 $dicExe $DictateExeSha)) { throw 'Extracted audioguard.exe failed SHA-256 verification.' }
                    Write-Host "[OK] Installed Bai 18 F8 Dictation engine -> $dicExe" -ForegroundColor Green
                } catch {
                    Write-Warning "Optional Bai 18 dictate binary skipped: $($_.Exception.Message)"
                }
            }
        }

        $viDir = Join-Path $AppDir 'assets\vi'
        if (-not (Test-DirHashes $viDir $ZipViHashes)) {
            try {
                Set-InstallProgress 80 'Đang tải mô hình gõ tiếng Việt Zipformer-Vi (69 MB)...' 'Downloading Vietnamese Zipformer-Vi F8 model (69 MB)...'
                $vz = Join-Path $dlDir 'zipformer-vi.tar.bz2'
                Get-VerifiedDownload $ZipViUrl $vz $ZipViSha
                New-Item -ItemType Directory -Force -Path $viDir | Out-Null
                & tar.exe -xf $vz -C $viDir --strip-components 1
                if ($LASTEXITCODE -ne 0) { throw 'tar.exe failed extracting Zipformer-Vi.' }
                Remove-Item -LiteralPath $vz -Force -ErrorAction SilentlyContinue
                if (-not (Test-DirHashes $viDir $ZipViHashes)) { throw 'Extracted Zipformer-Vi failed SHA-256 verification.' }
                Write-Host "[OK] Installed Zipformer-Vi F8 model -> $viDir" -ForegroundColor Green
            } catch {
                Write-Warning "Optional Zipformer-Vi download skipped: $($_.Exception.Message)"
            }
        }

        $vadDst = Join-Path $AppDir 'assets\stt\silero_vad.onnx'
        if (-not (Test-FileSha256 $vadDst $SileroVadSha)) {
            try {
                Get-VerifiedDownload $SileroVadUrl $vadDst $SileroVadSha
                Write-Host "[OK] Installed Silero VAD -> $vadDst" -ForegroundColor Green
            } catch {
                Write-Warning "Optional Silero VAD download skipped: $($_.Exception.Message)"
            }
        }
    } finally {
        Remove-Item -LiteralPath $dlDir -Recurse -Force -ErrorAction SilentlyContinue
    }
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

Set-InstallProgress 50 'Đang kiểm tra & tải lõi lọc nền DFN3-LL (35 MB)...' 'Verifying & downloading DFN3-LL base core (35 MB)...'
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
            if (Test-Path -LiteralPath $dstExtra) {
                try { attrib -R $dstExtra 2>$null | Out-Null } catch {}
            }
            Copy-Item -LiteralPath $srcExtra -Destination $dstExtra -Force
        }
    }
}
# Ensure per-user AppInstallDir files remain writable for future non-elevated MSI upgrades
try {
    & icacls.exe $AppInstallDir /inheritance:e /Q 2>$null | Out-Null
} catch {}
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
                    Write-Host "[OK] Installed optional $($p47Spec.Name) weights -> $appP47" -ForegroundColor Green
                }
            }
            break
        }
    } catch {}
}
Install-FullStackPacks $AppInstallDir $SourceDir $binDir
Write-Host "[OK] Installed AudioGuard Desktop -> $deckTarget" -ForegroundColor Green

# 2. Initialize cross-session IPC folder (C:\Users\Public\AudioGuard) + grant LOCAL SERVICE access for audiodg.exe
Set-InstallProgress 84 'Đang cấu hình lõi tối ưu P47_C1 & kênh điều khiển thời gian thực...' 'Configuring optimal P47_C1 core & real-time IPC...'
New-Item -ItemType Directory -Force -Path $IpcDir | Out-Null
try {
    & icacls.exe $IpcDir /grant '*S-1-5-19:(OI)(CI)M' '*S-1-5-32-545:(OI)(CI)M' /Q 2>$null | Out-Null
} catch {}
$stateFile = Join-Path $IpcDir 'live_state.bin'
$hasP47C1 = (Test-Path -LiteralPath (Join-Path $AppInstallDir 'll_p47_c1\priv_enc.onnx')) -and
            (Test-Path -LiteralPath (Join-Path $AppInstallDir 'll_p47_c1\p47_gate.onnx'))
$p47Flag = Join-Path $AppInstallDir 'p47_c1_auto_activated.flag'
$prevIpc = $env:AUDIOGUARD_IPC_DIR
try {
    $env:AUDIOGUARD_IPC_DIR = $IpcDir
    if (-not (Test-Path -LiteralPath $stateFile)) {
        Start-Process -FilePath $deckTarget -ArgumentList '--cmd', 'on' -Wait -NoNewWindow
    }
    if ($hasP47C1 -and (-not (Test-Path -LiteralPath $p47Flag))) {
        $prefsPath = Join-Path $AppInstallDir 'prefs.ini'
        if (Test-Path -LiteralPath $prefsPath) {
            $ptxt = [System.IO.File]::ReadAllText($prefsPath, [System.Text.Encoding]::UTF8)
            if ($ptxt -match '(?m)^model_slot=0\s*$') {
                $ptxt = [regex]::Replace($ptxt, '(?m)^model_slot=0\s*$', 'model_slot=2')
                [System.IO.File]::WriteAllText($prefsPath, $ptxt, $Utf8NoBom)
            }
        }
        Start-Process -FilePath $deckTarget -ArgumentList '--cmd', 'model', 'p47c1' -Wait -NoNewWindow
        [System.IO.File]::WriteAllText($p47Flag, '1', $Utf8NoBom)
        Write-Host "[OK] Auto-activated optimal P47_C1 Speech + Singing core (slot=2)" -ForegroundColor Green
    }
} finally {
    if ($null -eq $prevIpc) {
        Remove-Item Env:AUDIOGUARD_IPC_DIR -ErrorAction SilentlyContinue
    } else {
        $env:AUDIOGUARD_IPC_DIR = $prevIpc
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
Set-InstallProgress 88 'Đang gắn bộ lọc VST2 vào luồng micro hệ thống...' 'Attaching VST2 filter to system microphone pipeline...'
$eqInstalled = $false
if (-not $ObsOnly) {
    if (Test-Path -LiteralPath $EqApoDir) {
        $eqVstDir = Join-Path $EqApoDir 'VSTPlugins'
        $eqCfgDir = Join-Path $EqApoDir 'config'
        New-Item -ItemType Directory -Force -Path $eqCfgDir | Out-Null

        $installedDll = Copy-VstBundle $binDir $modelDir $eqVstDir
        Copy-OptionalModelsToVst $AppInstallDir $eqVstDir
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
    Copy-OptionalModelsToVst $AppInstallDir $ObsVstDir
    $obsInstalled = $true
    Write-Host "[OK] Installed OBS / DAW VST2 plugin -> $obsDll" -ForegroundColor Green
}
Set-InstallProgress 91 'Hoàn tất cài đặt trọn bộ AudioGuard!' 'All AudioGuard components installed!'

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
Write-Host "    Ctrl+Alt+S  : Cycle Mode (Speech -> Auto -> Singing -> Studio)"
Write-Host "    Ctrl+Alt+M  : Streamer Mic MUTE (pins red corner HUD)"
Write-Host "    Ctrl+Alt+A  : Cycle Strength (Max 100 dB -> Natural 20 dB -> Light 12 dB)"
Write-Host "    Ctrl+Alt+D  : Toggle Voice-to-Keyboard Dictation (F8)"
Write-Host ""
