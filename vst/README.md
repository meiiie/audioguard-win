# AudioGuard-Win VST2 Plugin (`audioguard_vst.dll`)

Standalone 64-bit Windows VST 2.4 audio plugin wrapping AudioGuard-Win's pure-Rust AVX2+FMA **DeepFilterNet3-LL** denoiser and **HarmonicShield** (`v4.1 Universal` and `v6 SST`).

Use it directly inside **Equalizer APO** (filtering your physical Windows microphone without VB-CABLE or disabling Secure Boot) or inside **OBS Studio**, **Reaper**, **Audacity**, and **VoiceMeeter**.

## Build and verify

Run from the repository root on Windows x64 (requires Rust `1.97.1` MSVC and ONNX weights downloaded once via `tools/setup.ps1`):

```powershell
powershell -ExecutionPolicy Bypass -File vst/build_vst.ps1 -RunBench
```

This runs `cargo fmt`, `cargo clippy --all-targets -- -D warnings`, unit tests, the zero-allocation hot-path test (`tests/no_alloc.rs`), compiles `dist/vst/audioguard_vst.dll` (`~1.4 MB`, no external third-party DLLs), copies `assets/ll/{enc,erb_dec,df_dec}.onnx` into `dist/vst/ll/`, and runs the C-ABI VST2 host harness `dist/vst/vst_bench.exe`.

## Measured host-harness performance

Recorded on Windows 11 x64 (Intel Core i7-11800H, 48 kHz, 480-sample / 10 ms hops) via `vst_bench.exe` (`LoadLibraryW` + `VSTPluginMain`) and verified against `audioguard.exe enhance --profile ll` via independent Python `ctypes` C-ABI calls:

| Check | Result |
|---|---|
| Binary & imports | `audioguard_vst.dll` (`1.37 MB`); Windows OS + UCRT/VCRUNTIME140 only (no `onnxruntime.dll` or `tract`) |
| Hot-path heap allocations | `0` allocations per hop across all 3 modes (`vst/tests/no_alloc.rs`) |
| 30,000 hops (5 min, Preset 0 `Univ`) | `mean 2.13 ms`, `p50 2.08 ms`, `p95 2.55 ms`, `p99 2.79 ms`, `max 4.46 ms`, `0 / 30,000` over 10 ms, `0` non-finite |
| Block sizes & aliasing | Passes `128, 256, 441, 480, 512, 1024` samples (`initialDelay = 480` on 480-sample quantum, `960` otherwise) + in-place `inputs == outputs` |
| Numerical parity vs `audioguard.exe` | `max |EXE - VST| = 0.000000` on 5 real DNS 2020 clips (`+1.85` to `+15.14 dB` ΔSI-SDR) |

**Structural latency estimate on a 10 ms Equalizer APO capture path:** `10 ms` capture frame + `10 ms` DFN3-LL OLA (`initialDelay = 480`) + `~2.1–2.6 ms` CPU compute + `~2.5 ms` hardware ADC/DMA ≈ **`~25 ms`** (structural estimate; not yet measured end-to-end through a live Equalizer APO installation on this host).

## Parameters and presets

All VST 2.4 parameter strings stay within `<= 7` ASCII characters (`char[8]` safe) and the plugin declares no custom editor (`effFlagsHasEditor = 0`) for clean Equalizer APO compatibility.

| Index | Name | Range | Meaning |
|---:|---|---|---|
| `0` | `Enable` | `0.0` / `1.0` | `Bypass` (`< 0.5`) or `On` (`>= 0.5`, default `1.0`). Displays `NoModel` and passes audio through cleanly if ONNX files are missing. |
| `1` | `Mode` | `0.0` / `0.5` / `1.0` | `Speech` (pure DFN3-LL), `Univ` (DFN3-LL + HarmonicShield v4.1, default `0.5`), or `SingV6` (DFN3-LL + HarmonicShield v6 SST). |
| `2` | `Mix` | `0.0..1.0` | Phase-aligned wet/dry blend (`0%..100%`, default `100%`). |
| `3` | `AttLim` | `0.0..1.0` | Attenuation limit `6..100 dB` (`1.0 = Max`, default `1.0`). Lower to `~0.15` (`~20 dB`) to preserve light room ambience. |

Presets: `0` = `Universal (v4.1)`, `1` = `Speech (DFN3-LL)`, `2` = `Singing (v6 SST)`.

## Model discovery inside `audiodg.exe`

Because `audiodg.exe` runs under `NT AUTHORITY\LOCAL SERVICE` with working directory `C:\Windows\System32`, the DLL locates `enc.onnx`, `erb_dec.onnx`, and `df_dec.onnx` relative to its own path (`GetModuleFileNameW`) in this order:

1. `%AUDIOGUARD_MODELS_DIR%` (or `%AUDIOGUARD_MODELS_DIR%\ll`)
2. `<dll_dir>\ll\` (recommended: copy `dist\vst\audioguard_vst.dll` and `dist\vst\ll\` together)
3. `<dll_dir>\audioguard_ll\`
4. `<dll_dir>\..\assets\ll\` or `<dll_dir>\..\..\assets\ll\`
5. `%ProgramData%\AudioGuard\ll\`

If the weights are missing, the plugin **does not crash** the host; it passes audio through unchanged and reports `NoModel` on parameter `Enable`.

## Use directly on your physical Windows microphone (Equalizer APO)

No Secure Boot changes or virtual audio cables are required.

1. Download and install [Equalizer APO](https://sourceforge.net/projects/equalizerapo/) (GPLv2, requires Administrator once).
2. In Equalizer APO **Configurator**, open the **Capture devices** tab, check your physical microphone (for example `Microphone Array (Realtek(R) Audio)`), and reboot when prompted.
3. In Windows **Sound Settings -> More sound settings -> Recording -> Properties -> Advanced**:
   - Set the microphone format to **48000 Hz** (native rate, lowest latency; `44100 Hz` also works via built-in resampling).
   - Uncheck **Allow applications to take exclusive control of this device** if an app bypasses Equalizer APO.
4. Copy **both** `dist\vst\audioguard_vst.dll` and the folder `dist\vst\ll\` into `C:\Program Files\EqualizerAPO\VSTPlugins\` (files inside `Program Files` are readable by `LOCAL SERVICE`).
5. Open Equalizer APO **Configuration Editor** (or edit `C:\Program Files\EqualizerAPO\config\config.txt`) and add:

```text
Device: Microphone Array
VSTPlugin: Library "audioguard_vst.dll" Enable 1 Mode 0.5 Mix 1 AttLim 1
```

6. Select your **physical microphone directly** in Discord, Zoom, Zalo, or OBS — no `CABLE Output` needed.

**Caveats:** Equalizer APO sets `DisableProtectedAudioDG = 1` while installed (affecting protected DRM audio paths), and major Windows feature updates can require re-applying the microphone hook in Equalizer APO Configurator.

## Use in OBS Studio (no Equalizer APO, no Admin)

1. Copy `dist\vst\audioguard_vst.dll` and `dist\vst\ll\` into `C:\Program Files\VSTPlugins\`.
2. In OBS Studio, right-click your Microphone source → **Filters** → **+** → **VST 2.x Plug-in** → choose `audioguard_vst`.
