#Requires -Version 7
$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot/.."
if (!(Test-Path 'target/release/audioguard.exe')) { & ./tools/setup.ps1 }
$rev='4d40f91e0ddedf4bc7937aee5a2ca5862785a745'
$cm=(Get-Command cmake.exe -ErrorAction SilentlyContinue).Source
if (!$cm) {
    $vs=& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    $cm=Join-Path $vs 'Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe'
}
if (!(Test-Path 'target/sherpa-src')) {
    git clone --depth 1 --branch v2.0.4 https://github.com/k2-fsa/sherpa-onnx.git target/sherpa-src
}
if ((git -C target/sherpa-src rev-parse HEAD) -ne $rev) {throw 'Unexpected sherpa-onnx revision'}
$flags=@('-DSHERPA_ONNX_ENABLE_DIRECTML=ON','-DBUILD_SHARED_LIBS=ON','-DSHERPA_ONNX_ENABLE_TTS=OFF',
    '-DSHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION=OFF','-DSHERPA_ONNX_ENABLE_BINARY=OFF',
    '-DSHERPA_ONNX_ENABLE_PORTAUDIO=OFF','-DSHERPA_ONNX_ENABLE_WEBSOCKET=OFF',
    '-DSHERPA_ONNX_ENABLE_TESTS=OFF','-DSHERPA_ONNX_BUILD_C_API_EXAMPLES=OFF','-DSHERPA_ONNX_ENABLE_C_API=ON')
& $cm -S target/sherpa-src -B target/dml -G 'Visual Studio 17 2022' -A x64 @flags "-DCMAKE_INSTALL_PREFIX=$PWD/target/dml-out"
if ($LASTEXITCODE -ne 0) {throw 'CMake configure failed'}
& $cm --build target/dml --target install --config Release --parallel 2
if ($LASTEXITCODE -ne 0) {throw 'DirectML build failed'}
$null=New-Item -ItemType Directory -Force dist/dml
Copy-Item target/release/audioguard.exe,target/dml-out/lib/DirectML.dll,target/dml-out/lib/sherpa-onnx-c-api.dll,target/dml-out/lib/onnxruntime.dll dist/dml
$rev | Set-Content dist/dml/sherpa-dml.version
& ./dist/dml/audioguard.exe --version
if ($LASTEXITCODE -ne 0) {throw 'DirectML runtime did not start'}
