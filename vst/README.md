# AudioGuard-Win VST2 Plugin & Streamer Mic Deck

Standalone 64-bit Windows VST 2.4 audio plugin (`audioguard_vst.dll`) and native Win32 live control deck (`audioguard_deck.exe`) wrapping AudioGuard-Win's pure-Rust AVX2+FMA **DeepFilterNet3-LL** denoiser, **HarmonicShield** (`v4.1 Universal`, `v6 SST`, and `v7 SF-MRTSRC`), **0 ms causal `CoughGuard`**, optional **P41_H4 Beta** 0 ms folded LoRA weights, **Bài 18 Voice-to-Keyboard Dictation (`F8`)**, and a customizable **Settings & Hotkeys** view.

Use it directly inside **Equalizer APO** (filtering your physical Windows microphone globally for Discord, Zoom, Zalo, and games — without VB-CABLE or disabling Secure Boot) or inside **OBS Studio**, **Reaper**, **Audacity**, and **VoiceMeeter**.

## Streamer live controls (`audioguard_deck.exe`)

Control your physical microphone mid-call or mid-game without opening Equalizer APO or restarting your voice app:

| Global Hotkey (Customizable in Settings) | Action | Behavior |
|---|---|---|
| `Ctrl+Alt+N` | Toggle Filter (`ON` / `BYPASS`) | 20 ms phase-exact STFT crossfade (keeps DFN3-LL warm, zero click) |
| `Ctrl+Alt+S` | Cycle Mode | `Speech` → `Universal (v4.1)` → `Singing (v6 SST)` → `Singing Max (v7 MR-TSRC)` |
| `Ctrl+Alt+M` | Streamer Mic Mute | 10 ms smooth ramp to silence (`0` click), pins crimson corner HUD |
| `Ctrl+Alt+A` | Cycle Strength | `Max (100 dB)` → `Natural (20 dB)` → `Light (12 dB)` |
| `Ctrl+Alt+D` | Toggle Voice Typing (`F8`) | Starts/stops Bài 18 offline Vietnamese/English keyboard dictation (`Zipformer-Vi <0.2s` / `Auto-Vi`) |

Features:
- **Deterministic Studio Desktop v5 (`#![forbid(unsafe_code)]` `vst/src/ui/`):**
  - **Official The Wiii Lab × AudioGuard Brand System (`vst/src/ui/brand.rs`, `vst/build.rs`):** renders the canonical 256×256 cubic Bézier **Neko Peek** vector mark (`the-wiii-lab/.github` & `meiiie/wiii`) via 4×4 supersampled scanline coverage + linear-light gamma-2.2 compositing, strictly obeying `BRAND_SYSTEM.md` (Milk `#F5F0E6` ivory body, Cocoa `#2A2928` eyes, lifted `#666363`/`#858080` tail on dark tiles, calm `Peek` → `Mochi` → `Nap` behavioral states with zero forbidden accessories or sad error faces). Procedurally embeds an **8-resolution Win32 `.ico` (`256px` PNG-in-ICO + `128/64/48/32/24/20/16px` DIB)** at compile time with zero binary assets in Git.
  - **Real-Time Living Audio, 15s RAM A/B Studio & 1-Click Full Auto-Setup (`vst/src/live_mic.rs`, `vst/src/setup_actions.rs`, `vst/auto_eqapo_mic.ps1`):** opens the default Windows microphone in RAM when visible (`winmm.dll` 48 kHz, closed immediately when hidden/muted), drives all 37 vertical Wiii Lab spectrum bars from real Goertzel frequency-band energies (`85 Hz – 7.6 kHz`), displays live hardware mic name + real measured dB noise cut + real `Dfn3Engine` CPU `ms/hop`, provides a self-paced **up-to-15 s RAM-only A/B mic audition** (`Test mic` → `Done`) with persistent **`Raw`**, **`Filtered`** (re-runs `Dfn3Engine` live when you switch Mode/Cut and reports real dB reduction), and **`Retake`** pills, probes real Equalizer APO capture-device hooks via read-only `HKLM` inspection, automates **Equalizer APO 1.4.2** direct download (pinned SHA-256 `7403be74...`, zero browser/ad pages) + silent `/S` install + Windows UI Automation default-microphone selection (`auto_eqapo_mic.ps1` driving Equalizer APO's own `DeviceSelector.exe` & `DeviceTestDialog`) + static-CRT (`+crt-static`, zero `VCRUNTIME140.dll`) VST2 `Stage: capture` hookup under **one single UAC confirmation** with live step-by-step progress, and responds with native `IDC_HAND` pointer cursors + `WM_MOUSELEAVE` cleanup.
- **System Tray + Per-Pixel Alpha Floating HUD:** 32×32 Neko Peek status-ringed tray/window icon (cobalt = active, teal = voice, amber = paused, crimson = muted) and per-pixel anti-aliased non-focus-stealing top-right HUD capsule (`UpdateLayeredWindow` + `WS_EX_NOACTIVATE | WS_EX_TRANSPARENT`, auto-hides after 1.8 s when unmuted, stays pinned crimson while muted).
- **Macro CLI for Stream Deck / AutoHotkey / gaming mice:** run `audioguard_deck.exe --cmd <action>` (supports `toggle`, `on`, `off`, `mute`, `unmute`, `mute-toggle`, `mode [0|1|2|3|v7]`, `att [max|natural|light]`, `cough [on|off|toggle]`, `model [stock|h4]`, `mix <0..100>`, `status`).
- **Cross-session IPC with zero Admin at runtime:** communicates via 32-byte CRC32-protected `C:\Users\Public\AudioGuard\live_state.bin` and `live_telemetry.bin` (Windows default ACLs grant both `NT AUTHORITY\INTERACTIVE` and `audiodg.exe`'s `NT AUTHORITY\LOCAL SERVICE` access).

## Quick install (`.exe`, `.msi`, or 1-line PowerShell)

Choose whichever Windows x64 installer fits your workflow — all three download or verify the pinned MIT DeepFilterNet3-LL weights by SHA-256 and require no Rust compiler or VB-CABLE:

1. **Zero-checkbox 1-click GUI installer & Maintenance Hub — `AudioGuardSetup.exe`** (`~2.31 MB`, recommended):
   Download `AudioGuardSetup.exe` from [GitHub Releases](https://github.com/meiiie/audioguard-win/releases/latest) and double-click it. On a fresh PC it extracts its embedded SHA-256-verified `AGBUNDLE` payload, downloads/verifies the ONNX models with live progress, registers **AudioGuard** in Windows **Settings → Apps → Installed Apps**, adds Start Menu + Desktop shortcuts and User `PATH`, wires Equalizer APO `Stage: capture` automatically if installed, and launches `AudioGuard` (plus keeps explicit **Open / Close** controls). Re-running `AudioGuardSetup.exe` on an already-installed PC automatically opens the **Maintenance Hub** (**Open AudioGuard** / **Repair & Update** / **Uninstall**) with single-instance wake-up (`WM_WAKE_WINDOW`). Supports `--silent`, `--repair`, `--maintenance`, and `--uninstall`.
2. **Official Windows Installer MSI — `AudioGuard-0.1.0-win-x64.msi`** (`~1.42 MB`, WiX v5):
   Per-user Windows Installer package (zero Admin UAC required) with `MajorUpgrade AllowSameVersionUpgrades="yes"`, Desktop + Start Menu shortcuts, interactive post-install handoff (`--msi-finish` / `--maintenance`), and 100% silent enterprise deployment (`msiexec /i AudioGuard-0.1.0-win-x64.msi /qn`).
3. **1-line PowerShell quick install** (downloads verified release ZIP + `SHA256SUMS.txt` from GitHub Releases):

```powershell
irm https://raw.githubusercontent.com/meiiie/audioguard-win/main/vst/quick_install.ps1 | iex
```

### Option A — Filter your physical Windows microphone globally (Equalizer APO)

No Secure Boot changes or virtual audio cables are required.

1. **Recommended (1-Click Full Auto-Setup):** Open **AudioGuard → Set up microphone** (`Thiết lập micro`) and click **`Auto-install & enable`** (`Tự động cài & kích hoạt`). Under **one single Administrator (UAC) prompt**, AudioGuard automatically downloads `EqualizerAPO-x64-1.4.2.exe` directly with pinned SHA-256 verification (or reuses a verified copy already in `Downloads`, zero browser/ad pages), runs silent `/S` installation, uses Windows UI Automation (`auto_eqapo_mic.ps1`) to automatically select your active default microphone under **Capture devices** inside Equalizer APO's official `DeviceSelector.exe` (never touching playback devices, falling back cleanly if no active mic is found), waits for `DeviceTestDialog` to restart `AudioSrv` and verify your audio driver, and wires `audioguard_vst.dll` (`Stage: capture`) automatically.
2. **Manual alternative:** You can still download [Equalizer APO](https://sourceforge.net/projects/equalizerapo/) (GPLv2) yourself, tick your mic in **Capture devices**, and run `Install-AudioGuard-VST.cmd` (or `install_vst.ps1`).
3. In Windows **Sound Settings → More sound settings → Recording → Properties → Advanced**:
   - Set the microphone format to **48000 Hz** (native rate, lowest latency; `44100 Hz` also works via built-in resampling).
   - Uncheck **Allow applications to take exclusive control of this device** if an app bypasses Equalizer APO.
4. Select your **physical microphone directly** in Discord, Zoom, Zalo, or OBS — no `CABLE Output` needed.

To uninstall cleanly without touching Equalizer APO or your other filters, double-click **`Uninstall-AudioGuard-VST.cmd`** (or run `uninstall_vst.ps1`).

**Caveats:** Equalizer APO sets `DisableProtectedAudioDG = 1` while installed (affecting protected DRM audio paths), and major Windows feature updates can require re-applying the microphone hook in Equalizer APO Configurator.

### Option B — Use in OBS Studio / DAW only (no Equalizer APO)

Run:

```powershell
powershell -ExecutionPolicy Bypass -File vst/install_vst.ps1 -ObsOnly
```

Or copy `audioguard_vst.dll` and `ll/` into `C:\Program Files\VSTPlugins\`, then in OBS Studio right-click your Microphone source → **Filters** → **+** → **VST 2.x Plug-in** → choose `audioguard_vst`.

## Build, test, and package from source

Run from the repository root on Windows x64 (requires Rust `1.97.1` MSVC):

```powershell
powershell -ExecutionPolicy Bypass -File vst/build_vst.ps1 -RunBench
powershell -ExecutionPolicy Bypass -File vst/build_release_zip.ps1 -SkipBuild
```

- `build_vst.ps1` runs `cargo fmt`, `cargo clippy --all-targets --locked -- -D warnings`, unit tests, `tests/no_alloc.rs`, `tests/live_control.rs`, compiles `audioguard_vst.dll`, `audioguard_deck.exe`, `AudioGuardSetup.exe` (with procedurally generated multi-resolution `.ico`, `VS_VERSION_INFO`, and Per-Monitor V2 manifest compiled by Windows SDK `rc.exe`), and `vst_bench.exe`, and stages everything into `dist/vst/`.
- `build_release_zip.ps1` packages `dist/AudioGuard-VST-0.1.0-win-x64.zip`, builds the self-contained `dist/AudioGuardSetup.exe` (`AGBUNDLE` ZIP trailer + SHA-256), compiles `dist/AudioGuard-0.1.0-win-x64.msi` via `vst/build_msi.ps1` (WiX Toolset v5), and writes `dist/SHA256SUMS.txt` (pass `-IncludeModels` to bundle `ll/*.onnx` for offline installs).

## Measured host-harness performance

Recorded on Windows 11 x64 (Intel Core i7-11800H, 48 kHz, 480-sample / 10 ms hops) via `vst_bench.exe` (`LoadLibraryW` + `VSTPluginMain`) and verified against `audioguard.exe enhance --profile ll` via independent Python `ctypes` C-ABI calls:

| Check | Result |
|---|---|
| Binaries & imports | `audioguard_vst.dll` (`+crt-static` zero-VCRUNTIME: `KERNEL32.dll`, `api-ms-win-core-synch-l1-2-0.dll`, `bcryptprimitives.dll`, `ntdll.dll` only — no `VCRUNTIME140.dll`, `onnxruntime.dll`, or `tract`) + `audioguard_deck.exe` + `AudioGuardSetup.exe` |
| UI software frame time (`525×705` @ 125% DPI, `vst/tests/ui_bench.rs`) | Welcome `3.55 ms` (down from `7.90 ms`, **2.23× faster**), Control `2.61–2.76 ms` (down from `4.89–5.34 ms`, **1.9× faster**), Setup `2.43 ms` (down from `3.97 ms`, **1.63× faster**); `0` per-frame GDI DIB/Font kernel churn |
| Hot-path heap allocations | `0` allocations per hop across all 3 modes including live Mute & Bypass transitions (`vst/tests/no_alloc.rs`) |
| Click-free live transitions | `3/3` pass in `vst/tests/live_control.rs` (CRC corruption guard, 10 ms mute / 20 ms bypass crossfade `max_step < 0.08`, live IPC watcher + telemetry) |
| 30,000 hops (5 min, Preset 0 `Univ`) | `mean 2.13 ms`, `p50 2.08 ms`, `p95 2.55 ms`, `p99 2.79 ms`, `max 4.46 ms`, `0 / 30,000` over 10 ms, `0` non-finite |
| Block sizes & aliasing | Passes `128, 256, 441, 480, 512, 1024` samples (`initialDelay = 480` on 480-sample quantum, `960` otherwise) + in-place `inputs == outputs` |
| Numerical parity vs `audioguard.exe` | `max |EXE - VST| = 0.000000` on 5 real DNS 2020 clips (`+1.85` to `+15.14 dB` ΔSI-SDR) |

**Structural latency estimate on a 10 ms Equalizer APO capture path:** `10 ms` capture frame + `10 ms` DFN3-LL OLA (`initialDelay = 480`) + `~2.1–2.6 ms` CPU compute + `~2.5 ms` hardware ADC/DMA ≈ **`~25 ms`** (structural estimate; not yet measured end-to-end through a live Equalizer APO installation on this host).

## Parameters and presets

All VST 2.4 parameter strings stay within `<= 7` ASCII characters (`char[8]` safe) and the plugin declares no custom editor (`effFlagsHasEditor = 0`) for clean Equalizer APO compatibility. Live IPC updates from `audioguard_deck.exe` override the active settings smoothly while audio is running.

| Index | Name | Range | Meaning |
|---:|---|---|---|
| `0` | `Enable` | `0.0` / `1.0` | `Bypass` (`< 0.5`) or `On` (`>= 0.5`, default `1.0`). Displays `NoModel` and passes audio through cleanly if ONNX files are missing. |
| `1` | `Mode` | `0.0` / `0.5` / `1.0` | `Speech` (pure DFN3-LL), `Univ` (DFN3-LL + HarmonicShield v4.1, default `0.5`), or `SingV6` (DFN3-LL + HarmonicShield v6 SST). |
| `2` | `Mix` | `0.0..1.0` | Phase-aligned wet/dry blend (`0%..100%`, default `100%`). |
| `3` | `AttLim` | `0.0..1.0` | Attenuation limit `6..100 dB` (`1.0 = Max`, default `1.0`). Lower to `~0.15` (`~20 dB`) to preserve light room ambience. |
| `4` | `Mute` | `0.0` / `1.0` | `Live` (`< 0.5`, default `0.0`) or `Muted` (`>= 0.5`, 10 ms click-free fade to zero). |

Presets: `0` = `Universal (v4.1)`, `1` = `Speech (DFN3-LL)`, `2` = `Singing (v6 SST)`.

## Model discovery inside `audiodg.exe`

Because `audiodg.exe` runs under `NT AUTHORITY\LOCAL SERVICE` with working directory `C:\Windows\System32`, the DLL locates `enc.onnx`, `erb_dec.onnx`, and `df_dec.onnx` relative to its own path (`GetModuleFileNameW`) in this order:

1. `%AUDIOGUARD_MODELS_DIR%` (or `%AUDIOGUARD_MODELS_DIR%\ll`)
2. `<dll_dir>\ll\` (default layout written by `install_vst.ps1`)
3. `<dll_dir>\audioguard_ll\`
4. `<dll_dir>\..\assets\ll\` or `<dll_dir>\..\..\assets\ll\`
5. `%ProgramData%\AudioGuard\ll\`

If the weights are missing, the plugin **does not crash** the host; it passes audio through unchanged and reports `NoModel` on parameter `Enable`.
