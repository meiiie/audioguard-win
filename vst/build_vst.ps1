#Requires -Version 5.1
[CmdletBinding()]
param(
    [switch]$RunBench,
    [int]$Hops = 3000
)
$ErrorActionPreference = 'Stop'
$root = Resolve-Path "$PSScriptRoot/.."
$vstDir = Join-Path $root 'vst'
$outDir = Join-Path $root 'dist/vst'

Push-Location $vstDir
try {
    # DDD 5-layer Modular Monolith & Anti-God-Code architectural guardrails (ZERO exemptions!)
    foreach ($rs in Get-ChildItem (Join-Path $vstDir 'src') -Filter '*.rs' -Recurse) {
        $txt = Get-Content -LiteralPath $rs.FullName -Raw
        $lines = $txt.Split("`n").Count
        if ($lines -gt 600) {
            throw "Anti-God-Code limit (>600 lines) exceeded: $($rs.FullName) ($lines lines)"
        }
        if ($rs.FullName.Contains('src\domain\')) {
            if ($txt -match '\bunsafe\b|std::(fs|net|process|thread|env|io)|windows_sys|df::|crate::(dsp|app|infra|ui)\b') {
                throw "DDD Layer 1 (domain) boundary violation in: $($rs.FullName)"
            }
        }
        if ($rs.FullName.Contains('src\dsp\')) {
            if ($txt -match 'windows_sys|crate::(app|infra|ui)\b') {
                throw "DDD Layer 2 (dsp) boundary violation in: $($rs.FullName)"
            }
        }
        if ($rs.FullName.Contains('src\ui\')) {
            if ($txt -match 'std::(fs|net|process|thread|env|io|time::Instant)|\bunsafe\b|windows_sys|crate::(dsp|app|infra)\b') {
                throw "DDD Layer 5 (ui) pure determinism violation in: $($rs.FullName)"
            }
        }
    }

    $prevRustFlags = $env:RUSTFLAGS
    $env:RUSTFLAGS = if ([string]::IsNullOrWhiteSpace($prevRustFlags)) {
        '-C target-feature=+crt-static'
    } else {
        "$prevRustFlags -C target-feature=+crt-static"
    }
    try {
        cargo fmt --all -- --check
        if ($LASTEXITCODE -ne 0) { throw "vst cargo fmt failed" }
        cargo clippy --all-targets --locked -- -D warnings
        if ($LASTEXITCODE -ne 0) { throw "vst cargo clippy failed" }
        cargo test --release --all-targets --locked
        if ($LASTEXITCODE -ne 0) { throw "vst cargo test failed" }
        cargo build --release --locked
        if ($LASTEXITCODE -ne 0) { throw "vst cargo build --release failed" }
    } finally {
        if ($null -eq $prevRustFlags) {
            Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
        } else {
            $env:RUSTFLAGS = $prevRustFlags
        }
    }

    New-Item -ItemType Directory -Force -Path $outDir | Out-Null
    Copy-Item -LiteralPath (Join-Path $vstDir 'target/release/audioguard_vst.dll') -Destination (Join-Path $outDir 'audioguard_vst.dll') -Force
    Copy-Item -LiteralPath (Join-Path $vstDir 'target/release/audioguard_deck.exe') -Destination (Join-Path $outDir 'audioguard_deck.exe') -Force
    Copy-Item -LiteralPath (Join-Path $vstDir 'target/release/AudioGuardSetup.exe') -Destination (Join-Path $outDir 'AudioGuardSetup.exe') -Force
    Copy-Item -LiteralPath (Join-Path $vstDir 'target/release/vst_bench.exe') -Destination (Join-Path $outDir 'vst_bench.exe') -Force
    foreach ($script in 'Install-AudioGuard-VST.cmd','Uninstall-AudioGuard-VST.cmd','install_vst.ps1','auto_eqapo_mic.ps1','uninstall_vst.ps1','quick_install.ps1','README.md') {
        $srcScript = Join-Path $vstDir $script
        if (Test-Path -LiteralPath $srcScript) {
            Copy-Item -LiteralPath $srcScript -Destination (Join-Path $outDir $script) -Force
        }
    }

    $llSrc = Join-Path $root 'assets/ll'
    if (Test-Path (Join-Path $llSrc 'enc.onnx')) {
        $llDst = Join-Path $outDir 'll'
        New-Item -ItemType Directory -Force -Path $llDst | Out-Null
        foreach ($f in 'enc.onnx','erb_dec.onnx','df_dec.onnx') {
            Copy-Item -LiteralPath (Join-Path $llSrc $f) -Destination (Join-Path $llDst $f) -Force
        }
        Write-Host "Staged dist/vst/audioguard_vst.dll + dist/vst/ll/{enc,erb_dec,df_dec}.onnx"
    } else {
        Write-Warning "assets/ll/*.onnx not found yet. Run tools/setup.ps1 first, then re-run vst/build_vst.ps1."
    }

    if ($RunBench) {
        foreach ($preset in 0, 1, 2, 3) {
            & (Join-Path $outDir 'vst_bench.exe') (Join-Path $outDir 'audioguard_vst.dll') $Hops $preset
            if ($LASTEXITCODE -ne 0) { throw "vst_bench failed on preset $preset" }
        }
    }
} finally {
    Pop-Location
}
