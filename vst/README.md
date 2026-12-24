# AudioGuard-Win VST2 Plugin & Streamer Mic Deck

Standalone 64-bit Windows VST 2.4 audio plugin (`audioguard_vst.dll`) and native Win32 live control deck (`audioguard_deck.exe`) wrapping AudioGuard-Win's pure-Rust AVX2+FMA **DeepFilterNet3-LL** denoiser, optional **P41_H4 Beta** (0 ms folded LoRA) and **P47_C1 / P47_B1** (Immutable Stock + Private Singing + Dual-Branch CleanGate + Neural Router), **HarmonicShield** (`v4.1`, `v6 SST`, `v7 SF-MRTSRC`), **0 ms `TransientGuard v2` + opt-in `Strict Non-Speech Gate`**, **5 s RAM `CP-TSE Voice Lock`**, **Post-Synthesis 68 Hz Butterworth HPF + `-1.0 dBFS` Soft-Knee Limiter (`VoiceChain`)**, and **Bài 18 Voice-to-Keyboard Dictation (`F8`)**.

Use it directly inside **Equalizer APO** (filtering your physical Windows microphone globally for Discord, Zoom, Zalo, and games without VB-CABLE or disabling Secure Boot) or inside **OBS Studio**, **Reaper**, **Audacity**, and **VoiceMeeter**.

## Architecture (5-layer DDD modular monolith)

Every module inside `vst/src/` is organized into 5 unidirectional layers enforced at build time by `vst/build_vst.ps1`, `vst/clippy.toml`, and `[lints.clippy]` in `vst/Cargo.toml`:

| Layer | Path | Rules enforced by CI / `build_vst.ps1` | Responsibility |
|---|---|---|---|
| **1. Domain** | `vst/src/domain/` | `#![forbid(unsafe_code)]`, 0 I/O, 0 `windows_sys`, 0 `df`, 0 imports from outer layers | `ShieldMode`, `ModelSlot` (`Stock`/`H4Beta`/`P47C1`/`P47B1`), `MeterBallistics`, CRC32 `LiveControlState`/`LiveTelemetry`/`VoiceprintBlob`, `AppPrefs`, `HotkeySpec` |
| **2. DSP** | `vst/src/dsp/` | 0 `windows_sys`, 0 `app`/`infra`/`ui`, `0` per-hop heap allocations (`tests/no_alloc.rs`) | `DenoiserBackend`, F16C L3 `Dfn3Core`, `Dfn3Engine`, 0-thread inline `P47Engine`, `P47RouterNet`/`P47GateNet`, gender-symmetric `VoiceLock` (`CP-TSE`), `VoiceChain`, `MicroSED` (`GRU-48`) + `TransientGuard v2` + `Strict Non-Speech Gate`, `VstProcessor`, `ProcessorBridge`, 37-band `spectrum` |
| **3. Application** | `vst/src/app/` | Use-case orchestration only | `LiveMicMonitor`, 15 s RAM A/B `audition`, live telemetry frame assembly, `setup_core` / `setup_actions` / `setup_crypto` |
| **4. Infrastructure** | `vst/src/infra/` | All Win32 FFI, Registry, Filesystem IPC, WinMM, and VST2 C-ABI adapters isolated here | `vst2` (`VSTPluginMain`), `ipc_store` (`VstIpcWatcher`, `AuditionBypassGuard`), `win_audio_io`, `eqapo`, `hotkeys`, `dictate_mgr`, `deck_shell`, `win_dib`, `win_tray`, `win_window`, `win_cli` |
| **5. Pure UI** | `vst/src/ui/` | `#![forbid(unsafe_code)]`, 0 I/O, 0 wall-clock (`Instant`), 0 `windows_sys`, depends only on `domain` | Deterministic pixel & SVG SDF renderer, OKLab palette, analytical springs, `Neko Peek` brand mark, 24-LED Gain Reduction meter + Peak-Hold + `HO`/`ĐỈNH` LEDs, A/B playhead rail, physical hotkey keycaps |

Static quality gates locked permanently in `vst/clippy.toml`, `vst/Cargo.toml`, and `vst/build_vst.ps1`:
- **Anti-God-Code:** `<= 600` lines per `.rs` file across all of `vst/src/` with zero exemptions (largest file: `596` lines).
- **Function discipline:** `clippy::too_many_lines = "deny"` (`<= 100` lines), `clippy::cognitive_complexity = "deny"` (`<= 25`), plus `unwrap_used`, `expect_used`, `panic`, `todo`, `dbg_macro` all denied on production targets.
- **Zero new dependencies:** `vst/Cargo.lock` stays minimal with static CRT (`+crt-static`, zero `VCRUNTIME140.dll`).

## Streamer live controls (`audioguard_deck.exe`)

Control your physical microphone mid-call or mid-game without opening Equalizer APO or restarting your voice app:

| Global Hotkey (Customizable in Settings) | Action | Behavior |
|---|---|---|
| `Ctrl+Alt+N` | Toggle Filter (`ON` / `BYPASS`) | 20 ms phase-exact STFT crossfade (keeps DFN3-LL and HPF warm, zero click) |
| `Ctrl+Alt+S` | Cycle Mode | `Speech` -> `Universal (v4.1)` -> `Singing (v6 SST)` -> `Singing Max (v7 MR-TSRC)` |
| `Ctrl+Alt+M` | Streamer Mic Mute | 10 ms smooth ramp to silence (`0` click), pins crimson corner HUD |
| `Ctrl+Alt+A` | Cycle Strength | `Max (100 dB)` -> `Natural (20 dB)` -> `Light (12 dB)` |
| `Ctrl+Alt+D` | Toggle Voice Typing (`F8`) | Starts/stops Bài 18 offline Vietnamese/English keyboard dictation (`Zipformer-Vi <0.2s` / `Auto-Vi`) |

Highlights:
- **Studio Precision Instrumentation:** 24-segment Gain Reduction LED meter with 1.15 s gravity-weighted Peak-Hold cursor, tabular monospace (`Consolas`) dB readout, phosphor `HO`/`CGH`, `KHÓA`/`LCK` (Voice Lock), and `ĐỈNH`/`LIM` status micro-LEDs, smooth A/B audition playback progress rail, quick-toggle bar (`Lọc gắt` / `Chỉ giọng bạn` / active core), and tactile physical hardware keycaps (`Ctrl` `Alt` `N`) in Settings.
- **Official The Wiii Lab x AudioGuard Brand System (`vst/src/ui/brand.rs`, `vst/build.rs`):** canonical 256x256 cubic Bézier **Neko Peek** mark rendered via 4x4 SSAA + linear-light gamma-2.2 compositing, plus an 8-resolution Win32 `.ico` (`256px` PNG-in-ICO + `128..16px` DIB) generated procedurally at build time.
- **Real-Time Living Audio, 15 s RAM A/B Studio & 5 s RAM Voice Lock:** opens the selected Windows microphone in RAM when visible (`winmm.dll` 48 kHz), drives 37 Goertzel spectrum bars (`85 Hz - 7.6 kHz`), auto-engages `AuditionBypassGuard` during A/B recording and 5 s RAM voiceprint enrollment (zero raw WAV saved to disk), and syncs `voiceprint_vst.bin` (288-byte CRC32 profile) live into `audioguard_vst.dll`.
- **Macro CLI:** `audioguard_deck.exe --cmd <action>` supports `toggle`, `on`, `off`, `mute`, `unmute`, `mute-toggle`, `mode [0|1|2|3|v7]`, `att [max|natural|light]`, `cough [on|off|toggle]`, `strict [on|off|toggle]`, `voicelock [on|off|toggle]`, `model [stock|h4|p47c1|p47b1]`, `mix <0..100>`, `status`.
- **Cross-session IPC with zero Admin at runtime:** 32-byte CRC32-protected `C:\Users\Public\AudioGuard\live_state.bin` and `live_telemetry.bin` (carries peak meters, quantized GR dB, and cough/limiter flags).

## Quick install (`.exe`, `.msi`, or 1-line PowerShell)

All three Windows x64 options automatically download and SHA-256-verify the complete runtime bundle (`DeepFilterNet3-LL` MIT base, `P47_C1` Speech + Singing core, `sherpa-onnx v2.0.4` + `CAM++ 192D` Male/Female Voice Lock, and Bài 18 offline Vietnamese F8 dictation `audioguard.exe` + `Zipformer-Vi` + `Silero VAD`) with zero Rust compiler or VB-CABLE required:

1. **1-click GUI installer & Maintenance Hub — `AudioGuardSetup.exe`** (recommended):
   Download `AudioGuardSetup.exe` from [GitHub Releases](https://github.com/meiiie/audioguard-win/releases/latest) and run it. Re-running on an already-installed PC opens the **Maintenance Hub** (**Open AudioGuard** / **Repair & Update** / **Uninstall**). Supports `--silent`, `--repair`, `--maintenance`, and `--uninstall`.
2. **Windows Installer MSI — `AudioGuard-0.1.0-win-x64.msi`** (WiX v5):
   Per-user MSI (zero Admin UAC required) with `MajorUpgrade`, Desktop + Start Menu shortcuts, and silent deployment (`msiexec /i AudioGuard-0.1.0-win-x64.msi /qn`).
3. **1-line PowerShell quick install:**

```powershell
irm https://raw.githubusercontent.com/meiiie/audioguard-win/main/vst/quick_install.ps1 | iex
```

### Option A — Filter your physical Windows microphone globally (Equalizer APO)

1. Open **AudioGuard -> Set up microphone** (`Thiết lập micro`) and click **`Auto-install & enable`** (`Tự động cài & kích hoạt`). Under one single UAC prompt, AudioGuard downloads `EqualizerAPO-x64-1.4.2.exe` (pinned SHA-256 `7403be74...`), runs silent `/S` install, auto-selects your default microphone in `DeviceSelector.exe` (`auto_eqapo_mic.ps1`), waits for `AudioSrv` restart, and wires `audioguard_vst.dll` into `Stage: capture`.
2. Set your microphone format to **48000 Hz** in Windows Recording Properties (44100 Hz also works via built-in resampling) and disable Exclusive Mode if an app bypasses Equalizer APO.
3. Select your **physical microphone directly** in Discord, Zoom, Zalo, or OBS.

To uninstall cleanly without removing Equalizer APO or your other filters, run `Uninstall-AudioGuard-VST.cmd` or `uninstall_vst.ps1`.

### Option B — OBS Studio / DAW only (no Equalizer APO)

```powershell
powershell -ExecutionPolicy Bypass -File vst/install_vst.ps1 -ObsOnly
```

## Build, test, and package from source

Run from the repository root on Windows x64 (Rust `1.97.1` MSVC):

```powershell
powershell -ExecutionPolicy Bypass -File vst/build_vst.ps1 -RunBench
powershell -ExecutionPolicy Bypass -File vst/build_release_zip.ps1 -SkipBuild
```

## Measured host-harness performance & 200-clip DSP benchmark

Recorded on Windows 11 x64 (Intel Core i7-11800H, 48 kHz, 480-sample / 10 ms hops) directly through the compiled `audioguard_vst.dll` VST 2.4 C ABI:

| Check | Measured result |
|---|---|
| PE64 imports (`audioguard_vst.dll`) | `KERNEL32.dll`, `api-ms-win-core-synch-l1-2-0.dll`, `bcryptprimitives.dll`, `ntdll.dll` only (0 `VCRUNTIME140.dll`, 0 `onnxruntime.dll`) |
| 1,000-hop VST2 latency (`vst_bench.exe`) | Preset 0 `Univ`: mean `2.12 ms` (p95 `2.66 ms`), Preset 1 `Speech`: mean `2.01 ms` (p95 `2.48 ms`), Preset 2 `SingV6`: mean `2.06 ms` (p95 `2.54 ms`), Preset 3 `SingV7`: mean `2.14 ms` (p95 `2.58 ms`); `0` hops over `10 ms`, `0` non-finite |
| Hot-path heap allocations (`tests/no_alloc.rs`) | `0` allocations per hop across all 4 presets including live Mute and Bypass transitions |
| Click-free live transitions (`tests/live_control.rs`) | `3/3` pass (CRC32 telemetry with GR/cough/limiter bits, 10 ms mute ramp, `AuditionBypassGuard`) |
| UI software frame time (`525x785` @ 125% DPI, `tests/ui_bench.rs`) | Welcome `4.74-4.82 ms`, Control `4.83-5.22 ms`, Setup `2.63 ms`, Settings `3.54 ms` (< 6 ms even under CPU load; 0 per-frame GDI handle churn) |

### 200-clip real-audio DSP comparison (0 ms added latency, isolated IPC)

| Real-audio dataset (`48 kHz` VST2 C ABI) | DFN3-LL only (`CG=off`) | v10 + `CoughGuard v1` | **v11 (`Post-HPF 68 Hz + TransientGuard v2 + Limiter`)** |
|---|---:|---:|---:|
| **50 Hz mains hum** | `-1.38 dB` | `-1.38 dB` | **`-12.41 dB`** |
| **ESC-50 Clapping (`n=40`, Preset 0)** | `-35.07 dB` med (`-34.78` mean) | `-46.91 dB` med (`-44.55` mean) | **`-53.23 dB` med (`-50.07` mean)** |
| **ESC-50 Keyboard (`n=40`, Preset 0)** | `-23.99 dB` med (`-24.23` mean) | `-25.46 dB` med (`-25.76` mean) | **`-30.36 dB` med (`-29.96` mean)** |
| **ESC-50 Cough (`n=40`, Preset 0)** | `-17.89 dB` med (`-18.28` mean) | `-20.09 dB` med (`-22.57` mean) | **`-20.89 dB` med (`-24.86` mean)** |
| **ESC-50 Sneeze (`n=40`, Preset 0)** | `-10.87 dB` med (`-13.86` mean) | `-17.84 dB` med (`p90 -3.17`) | **`-18.08 dB` med (`-21.12` mean, `p90 -6.38`)** |
| **VocalSet Singing (`n=20`, Preset 3 v7)** | `-0.55 dB` med (`-1.04` mean) | `-0.55 dB` med (`-1.04` mean) | **`-0.55 dB` med (`-1.04` mean, `0.00 dB` delta)** |
| **VIVOS Vietnamese Speech (`n=20`, Preset 0/1)** | `-0.22 dB` med (`-0.25` mean) | `-0.22 dB` med (`-0.25` mean) | **`-0.29 dB` med (`-0.35` mean)** |
| **Hot Speech `5.0x` overload (`+14 dB`)** | Hard clips at `1.0000` | Hard clips at `1.0000` | **`0` hard clips (`max_abs = 0.9811`)** |

### Pure-Rust v12 multi-engine & Strict Non-Speech Gate measurements (`audioguard_vst.dll` C ABI)

- **Pure-Rust `P47_C1` CPU latency (500 hops, 0 allocs/hop):** `Speech` `2.83 ms` (`p95 4.75 ms`, `0` > 10 ms), `Singing` `2.97 ms` (`p95 4.84 ms`, `0` > 10 ms), `Universal` `4.83 ms` (`p95 6.25 ms`, `0` > 10 ms); bit-exact `0.00` diff vs Stock on `Speech` and `< 1e-5` parity vs ONNX Runtime on `p47_router.onnx` & `p47_gate.onnx`.
- **`P47_C1` Singing branch (`Mode: Singing`):** VocalSet Singing `-0.02 dB` median while attenuating ESC-50 Cough `-16.18 dB`, Sneeze `-22.10 dB`, Laugh `-20.40 dB`, Crying Baby `-25.68 dB`, Keyboard `-33.34 dB`.
- **`Strict Non-Speech Gate` (`P47_C1 Universal + Strict`):** preserves VIVOS Vietnamese speech (`-0.33 dB` median) while deepening suppression on ESC-50 Snoring (`-14.96` -> `-21.15 dB`), Breathing (`-24.65` -> `-30.14 dB`), Laughing (`-17.64` -> `-19.23 dB`), Coughing (`-16.72` -> `-18.01 dB`), Crying Baby (`-40.05 dB`), and Clapping (`-56.80 dB`).
- **`CP-TSE Voice Lock` (0-DLL pure-Rust 5 s RAM voiceprint, E2E through `audioguard_vst.dll`):** preserves target speaker VIVOS held-out speech (`-0.76 dB` median) while cutting cross-gender VIVOS impostors `-29.12 dB` median (`5/5` > 12 dB; same-gender similar voices remain an honest limitation without an external 28 MB neural speaker embedding model).

## Parameters and presets

All VST 2.4 parameter strings stay within `<= 7` ASCII characters (`char[8]` safe) and the plugin declares no custom editor (`effFlagsHasEditor = 0`) for clean Equalizer APO compatibility.

| Index | Name | Range | Meaning |
|---:|---|---|---|
| `0` | `Enable` | `0.0` / `1.0` | `Bypass` (`< 0.5`) or `On` (`>= 0.5`, default `1.0`). Displays `NoModel` and passes audio through cleanly if ONNX files are missing. |
| `1` | `Mode` | `0.0` / `0.35` / `0.70` / `1.0` | `Speech` (DFN3-LL), `Univ` (HarmonicShield v4.1), `SingV6` (HarmonicShield v6 SST), or `SingV7` (HarmonicShield v7 SF-MRTSRC). |
| `2` | `Mix` | `0.0..1.0` | Phase-aligned wet/dry blend (`0%..100%`, default `100%`). |
| `3` | `AttLim` | `0.0..1.0` | Attenuation limit `6..100 dB` (`1.0 = Max`, default `1.0`). |
| `4` | `Mute` | `0.0` / `1.0` | `Live` (`< 0.5`, default `0.0`) or `Muted` (`>= 0.5`, 10 ms click-free fade to zero). |

Presets: `0` = `Universal (v4.1)`, `1` = `Speech (DFN3-LL)`, `2` = `Singing (v6 SST)`, `3` = `Singing Max (v7)`.

## Model discovery inside `audiodg.exe`

Because `audiodg.exe` runs under `NT AUTHORITY\LOCAL SERVICE` with working directory `C:\Windows\System32`, the DLL locates `enc.onnx`, `erb_dec.onnx`, and `df_dec.onnx` relative to its own path (`GetModuleFileNameW`):

1. `%AUDIOGUARD_MODELS_DIR%` (or `%AUDIOGUARD_MODELS_DIR%\ll`)
2. `<dll_dir>\ll\` (default layout written by `install_vst.ps1`)
3. `<dll_dir>\audioguard_ll\`
4. `<dll_dir>\..\assets\ll\` or `<dll_dir>\..\..\assets\ll\`
5. `%ProgramData%\AudioGuard\ll\`
