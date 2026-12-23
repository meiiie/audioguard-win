# Build and reproduce

Run all commands from the repository root on **Windows x64**.

## Requirements

- [Rust via rustup](https://rustup.rs/) (pinned Rust 1.97.1 MSVC toolchain with `rustfmt` and `clippy`, see [rust-toolchain.toml](rust-toolchain.toml))
- Visual Studio 2022 Build Tools (Desktop development with C++ and Windows SDK)
- Windows PowerShell 5.1 or PowerShell 7 (`pwsh`), `curl.exe`, and `tar.exe`
- Python 3.10 or newer (standard library only for release checks and chart verification)
- Optional: [VB-CABLE](https://vb-audio.com/Cable/) if you want to route denoised microphone audio to Zoom, Discord, or other apps via `CABLE Output`

On a laptop, limit parallel compilation with `$env:CARGO_BUILD_JOBS = "2"` if needed.

## Offline checks (no models, no microphone)

These checks run without downloading ONNX models or opening audio devices:

```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked --all-targets
python scripts/latency_figure.py --check
```

`tests/realtime.rs` verifies zero heap allocation on the hot framing, ring-buffer, resampling, clock-drift, guarded-handoff, singing-shield, and conformal-gate paths.

## Download verified models and build

Model weights and runtime DLLs are excluded from Git (`/assets/` and `/dist/` are ignored). Run the setup script once to download the pinned archives, verify every SHA-256 digest against [tools/models.json](tools/models.json), build the release binary, and stage `dist/cpu/audioguard.exe`:

```powershell
powershell -ExecutionPolicy Bypass -File tools/setup.ps1
```

| Model downloaded | Use | Upstream license |
|---|---|---|
| DeepFilterNet3 / DeepFilterNet3-LL | Real-time mic denoising (48 kHz) | MIT / Apache-2.0 |
| Silero VAD | Speech detection before ASR | MIT |
| `hynt/Zipformer-30M-RNNT-6000h` | Offline Vietnamese F8 dictation | **CC-BY-NC-ND-4.0** |
| Whisper Tiny | Optional English dictation | MIT |

Review [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [NOTICE](NOTICE) before redistributing or using the Vietnamese Zipformer model commercially.

To run the full verification suite including isolated ONNX model integration tests:

```powershell
powershell -ExecutionPolicy Bypass -File tools/verify.ps1 -WithModels
```

## Offline audio checks (WAV files only)

After running `tools/setup.ps1`, you can test denoising and transcription on local WAV files without opening a microphone or injecting keystrokes:

```powershell
$app = ".\dist\cpu\audioguard.exe"
& $app enhance assets\vi\test_wavs\0.wav cleaned.wav
& $app transcribe assets\vi\test_wavs\0.wav --provider zipformer-vi --smart-gate
& $app transcribe assets\stt\test_wavs\0.wav --lang en --provider cpu
```

`enhance` reads mono PCM16 or float32 WAV (16 or 48 kHz, up to 300 s) and writes a new 48 kHz WAV without overwriting existing files. `transcribe` accepts clips up to 25 s.

## Real-device measurements (microphone and VB-CABLE)

Run real-device commands only when no call or recording app is using `CABLE Output`. Microphone audio stays in RAM; none of these commands save microphone recordings to disk.

```powershell
$app = ".\dist\cpu\audioguard.exe"
& $app devices
& $app mic-test --ab
& $app cable-probe
& $app cable-probe --fast
```

To measure end-to-end latency during live denoising, start `live` in one terminal and run `latency` in a second terminal (replace `Realtek` with a unique substring of your microphone name from `devices`):

```powershell
# Terminal 1
.\dist\cpu\audioguard.exe live --input Realtek --fast --steady-capture --deadline --prime 3 --seconds 60

# Terminal 2 (while Terminal 1 is running)
.\dist\cpu\audioguard.exe latency --input Realtek --seconds 12
```

To test offline Vietnamese F8 dictation without sending keystrokes to other windows, use `--preview`:

```powershell
.\dist\cpu\audioguard.exe dictate --provider zipformer-vi --mode hybrid --preview
```

## Interpreting the checked-in results

The compact evidence files referenced in [results/bai18_summary.csv](results/bai18_summary.csv) and [docs/bai18-ketqua.md](docs/bai18-ketqua.md) were recorded on one Windows 11 laptop (Intel Core i7-11800H, 16 GiB RAM, built-in Realtek microphone, VB-CABLE 48 kHz):

- **End-to-end latency (`93.94–111.43 ms`)** does **not** meet `< 25 ms`. `cable-probe` shows `64.34 ms` (fast) and `104.11 ms` (default) across Windows + VB-CABLE without any microphone or neural model, and DFN3-LL adds a `~20 ms` algorithmic floor (10 ms hop + 10 ms overlap-add shift).
- **F8 dictation timing (`p95 = 247.96 ms`, `max = 255.24 ms`)** measures 80 repeated 5-second public VIVOS clips from 48 kHz mono PCM to prepared UTF-16 `SendInput` events (`injected = false`). It does not measure OS event delivery after key release inside third-party apps.
- **CPU-only check (`0/60` GPU engine rows)** samples Windows GPU engine counters by PID during the 30-minute live denoising run. It does not guarantee zero shared-memory usage across all drivers or DirectML builds.
- **Windows sAPO prototype (`apo/`)** is a COM benchmark harness containing AEC, WOLA, and TSE only (unity noise-suppression gain, no DFN3-LL). See [apo/README.md](apo/README.md).
- **Standalone VST2 plugin, Desktop Deck & Windows Installers (`vst/`)** compiles `audioguard_vst.dll` (zero-allocation AVX2+FMA DFN3-LL + HarmonicShield), `audioguard_deck.exe` (native Win32 tray GUI, floating HUD, `Ctrl+Alt+N/S/M/A` live hotkeys), `AudioGuardSetup.exe` (self-contained zero-checkbox Win32 GUI installer & Windows Installed Apps uninstaller), and `AudioGuard-0.1.0-win-x64.msi` (WiX Toolset v5 per-user MSI) for Equalizer APO (physical mic without VB-CABLE) and OBS Studio. Build and verify with `powershell -ExecutionPolicy Bypass -File vst/build_vst.ps1 -RunBench`; package `.zip`, `.exe`, `.msi`, and `SHA256SUMS.txt` with `vst/build_release_zip.ps1`; see [vst/README.md](vst/README.md).

[Model licenses](THIRD_PARTY_NOTICES.md) · [Architecture](docs/architecture.md) · [Contributing](CONTRIBUTING.md) · [Back to AudioGuard-Win](README.md)
