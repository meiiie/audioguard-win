#Requires -Version 5.1
[CmdletBinding()]
param([switch]$WithModels)
$ErrorActionPreference = 'Stop'
if ($PSVersionTable.PSVersion.Major -ge 7) {
    $PSNativeCommandUseErrorActionPreference = $true
}
Set-Location "$PSScriptRoot/.."
$timer = [Diagnostics.Stopwatch]::StartNew()

function Invoke-Checked([string]$Label, [scriptblock]$Cmd) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $Cmd
        $ec = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prev
    }
    if ($ec -ne 0) {
        throw "Verification command failed (exit=$ec): $Label"
    }
}

$python = if ($env:VERIFY_PYTHON) {
    $env:VERIFY_PYTHON
} elseif (!$env:CI -and (Get-Command py -ErrorAction SilentlyContinue)) {
    'py'
} else {
    'python'
}

Invoke-Checked 'check_release.py' { & $python -B scripts/check_release.py }
Invoke-Checked 'latency_figure.py --check' { & $python -B scripts/latency_figure.py --check }
Invoke-Checked 'cargo fmt' { cargo fmt --all -- --check }
Invoke-Checked 'cargo clippy' { cargo clippy --workspace --all-targets --locked -- -D warnings }

$metaJson = (cargo metadata --locked --format-version 1 --no-deps)
if ($LASTEXITCODE -ne 0) { throw "cargo metadata failed" }
$packages = ($metaJson | ConvertFrom-Json).packages
$core = $packages | Where-Object name -eq 'audio-core'
if (!$core -or $core.dependencies.Count -ne 0) { throw "audio-core must stay dependency-free" }

foreach ($file in Get-ChildItem src,core/src -Filter '*.rs' -Recurse) {
    $text = Get-Content -LiteralPath $file.FullName -Raw
    if ($text.Split("`n").Count -gt 800) { throw "Module size limit exceeded: $file" }
    if ($file.FullName.Contains('core\src') -and $text -match 'std::(fs|net|process|thread|env|io)') {
        throw "I/O in audio-core: $file"
    }
    if ($file.Name -eq 'audio.rs' -and $text -match 'Mutex|RwLock|\.lock\(|sherpa_onnx|tract_onnx|::mpsc') {
        throw "Blocking primitive or model in WASAPI adapter"
    }
    if ($file.Name -eq 'speech.rs' -and $text -match 'vivos|test_wavs|dns\.sha256') {
        throw 'Model must not read test data'
    }
}

Invoke-Checked 'cargo test' { cargo test --workspace --locked --all-targets }

if ($WithModels) {
    & ./tools/setup.ps1 -ModelsOnly
    Invoke-Checked 'cargo test release --no-run' { cargo test --release --workspace --locked --all-targets --no-run }
    $release = Join-Path (cargo metadata --locked --format-version 1 --no-deps | ConvertFrom-Json).target_directory 'release'
    $depsDir = Join-Path $release 'deps'
    New-Item -ItemType Directory -Force -Path $depsDir | Out-Null
    foreach ($lib in 'onnxruntime.dll','onnxruntime_providers_shared.dll','sherpa-onnx-c-api.dll') {
        $srcLib = Join-Path $release $lib
        if (!(Test-Path -LiteralPath $srcLib)) {
            $srcLib = Join-Path 'target/release' $lib
        }
        Copy-Item -LiteralPath $srcLib -Destination (Join-Path $depsDir $lib) -Force
    }
    Invoke-Checked 'cargo test release ignored' { cargo test --release --workspace --locked --all-targets -- --ignored --test-threads=1 }
}

Write-Host ("Verified in {0:N1}s" -f $timer.Elapsed.TotalSeconds)
