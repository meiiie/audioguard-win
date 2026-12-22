#Requires -Version 5.1
[CmdletBinding()]
param([switch]$ModelsOnly)
$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot/.."
$assets=New-Item -ItemType Directory -Path assets -Force

function Get-VerifiedFile([string]$Url,[string]$Path,[string]$Hash) {
    if (Test-Path -LiteralPath $Path) {
        if ((Get-FileHash -LiteralPath $Path).Hash -eq $Hash) {return}
        throw "Existing file has the wrong SHA-256. Inspect $Path before replacing it."
    }
    $partial="$Path.partial"
    curl.exe --fail --location --silent --show-error --retry 3 --max-time 600 $Url --output $partial
    if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath $partial).Hash -ne $Hash) {
        throw "Download or checksum failure: $Url"
    }
    Move-Item -LiteralPath $partial -Destination $Path
}

$base='https://raw.githubusercontent.com/Rikorose/DeepFilterNet/7b14b895fe7fc42cab72b4a4c1e49c982bd6404b/models'
$sherpa='https://github.com/k2-fsa/sherpa-onnx/releases/download'
$archives=@(
    @{folder='ll';file='ll.tar.gz';url="$base/DeepFilterNet3_ll_onnx.tar.gz";skip=2;sha='5998e58e8ba0e09bb76986ef97b84afa065a571ef282d4a1222f341e3251cf3a'},
    @{folder='dfn3';file='dfn3.tar.gz';url="$base/DeepFilterNet3_onnx.tar.gz";skip=2;sha='c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616'},
    @{folder='stt';file='tiny.tar.bz2';url="$sherpa/asr-models/sherpa-onnx-whisper-tiny.tar.bz2";skip=1;sha='c46116994e539aa165266d96b325252728429c12535eb9d8b6a2b10f129e66b1'},
    @{folder='vi';file='vi.tar.bz2';url="$sherpa/asr-models/sherpa-onnx-zipformer-vi-30M-int8-2026-02-09.tar.bz2";skip=1;sha='da8b637947091829d7ee9eda23da2a4ec7caa399233a3f4e34eb719fb2ea6b9b'}
)
foreach($entry in $archives) {
    $dir=New-Item -ItemType Directory -Force (Join-Path $assets $entry.folder)
    $archive=Join-Path $assets $entry.file
    Get-VerifiedFile $entry.url $archive $entry.sha
    $expectedObj=(Get-Content tools/models.json -Raw | ConvertFrom-Json)
    $expected=@{}
    foreach ($prop in $expectedObj.PSObject.Properties) { $expected[$prop.Name] = $prop.Value }
    $extract=$false
    foreach ($model in $expected.Keys) {
        if (!$model.StartsWith("$($entry.folder)/") -or $model.EndsWith('silero_vad.onnx')) {continue}
        $path=Join-Path $assets $model
        if (!(Test-Path -LiteralPath $path)) { $extract=$true }
        elseif ((Get-FileHash $path).Hash -ne $expected[$model]) {throw "Unexpected model bytes in $model"}
    }
    if ($extract) {
        tar.exe -xf $archive -C $dir --strip-components $entry.skip
        if ($LASTEXITCODE -ne 0) {throw "Unable to extract $archive"}
    }
}
Get-VerifiedFile "$sherpa/asr-models/silero_vad.onnx" 'assets/stt/silero_vad.onnx' '9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6'
foreach ($model in $expected.Keys) {
    if ((Get-FileHash (Join-Path $assets $model)).Hash -ne $expected[$model]) {throw "Hash mismatch for $model"}
}
if (!$ModelsOnly) {
    $runtime='sherpa-onnx-v2.0.4-win-x64-shared-MT-Release-lib.tar.bz2'
    $null=New-Item -ItemType Directory -Force target/sherpa-onnx-prebuilt
    Get-VerifiedFile "$sherpa/v2.0.4/$runtime" "target/sherpa-onnx-prebuilt/$runtime" '895a0160132486804490370626028fc97eac9c2fa3fcf6284b838ebbe4d15050'
    cargo build --locked --release
    if ($LASTEXITCODE -ne 0) {throw 'Rust release build failed'}
    $null=New-Item -ItemType Directory -Force dist/cpu
    Copy-Item target/release/audioguard.exe,target/release/sherpa-onnx-c-api.dll,target/release/onnxruntime.dll,target/release/onnxruntime_providers_shared.dll dist/cpu
    & ./dist/cpu/audioguard.exe --version
    if ($LASTEXITCODE -ne 0) {throw 'CPU runtime did not start'}
}
Write-Host 'Models verified. No audio device settings changed.'
