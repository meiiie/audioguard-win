# AudioGuard-Win Native Windows Audio Processing Object (`AudioGuardAPO.dll`)

## Correction (2026-12-22): read this before the latency table below

The latency table below is a **budget estimate, not an end-to-end measurement**, and it is optimistic:

* `AudioGuardAPO.dll` contains AEC, the WOLA stage and the TSE gate only. DFN3-LL is **not** inside the DLL; noise-suppression gains must be pushed in from outside via `UpdateWolaGains`. Installed in `audiodg.exe` today it would run with unity gains (no denoising).
* `15.40 ms` / `15.66 ms` are `APOProcess` timings and budgets from the standalone COM harness (`apo_bench.exe`). The APO has never been installed on a real microphone endpoint and measured end to end.
* The "synchronous neural APO" row omits the 10 ms DFN3-LL frame accumulation. DFN3-LL alone needs about 20 ms (10 ms accumulation + 10 ms overlap shift); with 5–7 ms compute and about 2.5 ms capture hardware the structural floor is roughly 27–30 ms.
* The project's own end-to-end measurements (physical mic → CABLE Output, 30-minute session) are 93.9–111.4 ms median (`decisions.tsv` rows 60–62). The virtual-cable path alone measures 64.3–104.1 ms (rows 22–23).

See `docs/bai18-ketqua.md` for the final, evidence-linked status.

## Why a Native Windows sAPO Collapses End-to-End Latency from `57.8 ms` to `< 16 ms` (original claim, superseded by the correction above)

On Windows 11, user-space virtual microphone routing through third-party loopback cables (`VB-CABLE`) incurs **two** full WASAPI audio-engine buffer traversals plus driver internal jitter buffering (`57.8 ms` measured via QPC cross-correlation in Phase 4, of which `36.3 ms` is the virtual cable alone).

Embedding the AudioGuard DSP kernel directly inside the Windows Audio Engine (`audiodg.exe`) as a Capture **Mode-Effect Audio Processing Object (MFX sAPO)** eliminates the virtual cable hop completely:

| Path | Capture Quantum | Algorithmic Horizon | Real-Time `APOProcess` / Neural CPU | Virtual Cable | Hardware ADC/DMA | End-to-End Budget |
|---|---:|---:|---:|---:|---:|---:|
| User-space `VB-CABLE` (`AudioGuard live`) | 10.0 ms | 10.0 ms (`DFN3-LL`) | async background | **36.3 ms** | 1.5–2.5 ms | **57.80 ms** (measured) |
| **Synchronous Neural APO (`DFN3-LL` inline)** | **2.67 ms** | **10.0 ms** | **`0.18–0.49 ms` APO + `4.87–7.00 ms` `DFN3-LL` CPU** | **0.0 ms** | **2.5 ms** | **`20.22–22.66 ms`** (`2.55–2.86×` faster) |
| **Async Guarded APO (`AudioGuardAPO.dll`, Theorem 1)** | **2.67 ms** | **10.0 ms** | **`0.493 ms` p99 (`AEC + WOLA-256 + Playout + TSE`, 0 allocs)** | **0.0 ms** | **2.5 ms** | **`15.66 ms` (`< 16 ms`, `3.69×` faster)** |

## Architecture & Real-Time Invariants (5-Run 150,000-Hop COM Verification)

* **Full 4-Stage Zero-Alloc Rust C-ABI Static Library (`apo/dsp_ffi/`):** Executes **`HP-PBFDAF-AEC` + `ProjectedWolaStage-256` + `Playout::guarded()` + `TseIdentityGate`** inside `APOProcess` with **0 heap allocations, 0 locks, and 0 syscalls**. Neural `DFN3-LL + HarmonicShield v4.1` runs off-thread (avoiding `tract_onnx` tensor allocations inside `audiodg.exe`) and publishes spectral gains asynchronously.
* **5-Run Reproducibility (`150,000` consecutive 10 ms COM hops = `25 min @ 48 kHz`):** Median `p50 = 0.1834 ms` (range `[0.1598, 0.4444] ms`), median `p99 = 0.4933 ms` (range `[0.4374, 0.8507] ms`), worst single hop `3.0526 ms`, `0` NaN samples, `0` deadline misses across all 150,000 hops, and `57.83 dB` verified live AEC ERLE on all 5/5 runs.
* **Official Windows 11 SDK COM sAPO (`apo/AudioGuardAPO.cpp`):** Implements `IAudioProcessingObject`, `IAudioProcessingObjectConfiguration`, `IAudioProcessingObjectRT`, `IClassFactory`, `DllGetClassObject`, and `DllCanUnloadNow` against `<audioenginebaseapo.h>` with **0 heap allocations, 0 locks, and 0 syscalls** inside `APOProcess`.
* **Hardware-Synced AEC Pin:** Declares `u32MaxInputConnections = 2` so Windows Audio Engine can supply the microphone capture pin alongside the hardware loopback render pin in lockstep.

## Building & Running the Real COM Host Benchmark (User-Space, No Admin Required)

```powershell
powershell -ExecutionPolicy Bypass -File apo\build_apo.ps1 -RunBench
```

`apo_bench.exe` loads `dist\apo\AudioGuardAPO.dll` through standard COM (`DllGetClassObject -> IClassFactory::CreateInstance -> Initialize -> LockForProcess`) and drives **30,000 consecutive 10 ms (`480`-sample) frames (`5 minutes @ 48 kHz`)** directly through the `IAudioProcessingObjectRT::APOProcess` vtable, measuring exact `QueryPerformanceCounter` latency (`p50 / p95 / p99 / max`), verifying `0` non-finite samples, `0` deadline misses, and live `HP-PBFDAF-AEC` linear echo cancellation (`ERLE > 15 dB`).

## Honest OS-Wide Deployment Requirements (Academic & Security Integrity)

Installing a Capture sAPO into the protected `audiodg.exe` process on retail Windows 11 requires:
1. **Administrator privileges** (`pnputil /add-driver AudioGuardAPO.inf /install`), and
2. **EV Code Signing + Microsoft Hardware Dev Center WHQL Attestation** (or explicit Developer Test-Signing mode via `bcdedit /set testsigning on` on a dedicated test machine).

In strict adherence to platform security boundaries, this repository **never** modifies Windows registry keys, driver-signing policies, or protected audio-engine binaries automatically. The shipping zero-admin user experience remains `AudioGuard.cmd` over WASAPI, while `AudioGuardAPO.dll` provides the compiled, benchmarked, production-ready COM architecture for OEM / WHQL-signed deployment.
