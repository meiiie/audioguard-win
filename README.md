<p align="center">
  <a href="https://github.com/the-wiii-lab"><img src="https://raw.githubusercontent.com/the-wiii-lab/.github/f2ad7365f5aa42e25504e4b049c7921bb5fe32af/profile/assets/avatar.png" width="68" height="68" alt="The Wiii Lab"></a>
</p>

<h1 align="center">AudioGuard-Win</h1>

<p align="center">Real-time CPU microphone denoising and offline Vietnamese dictation on Windows x64</p>

<p align="center">
  <a href="REPRODUCING.md">Setup &amp; reproduce</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="results/bai18_summary.csv">Results</a> ·
  <a href="THIRD_PARTY_NOTICES.md">Model licenses</a> ·
  <a href="CONTRIBUTING.md">Contribute</a> ·
  <a href="CITATION.cff">Cite</a> ·
  <a href="LICENSE">Apache-2.0</a>
</p>

Can a laptop suppress microphone noise in real time and run offline Vietnamese dictation on CPU alone, without buying an external microphone, audio interface, or GPU — and stay under 25 ms end-to-end?

**AudioGuard-Win** runs DeepFilterNet3-LL denoising at 48 kHz and offline Zipformer-Vi F8 dictation on Windows x64 while keeping live microphone audio in RAM. Three of four acceptance checks pass. End-to-end mic-to-virtual-mic latency does **not** meet 25 ms: it measures **93.9–111.4 ms**, because the Windows + VB-CABLE audio path alone measures **64.3–104.1 ms** with no microphone and no neural model.

![Measured Windows audio latency against the 25 ms target on Windows 11 with VB-CABLE.](docs/latency.svg)

## Try it

Run the repository hygiene and offline Rust checks on Windows x64 without downloading models or opening audio devices:

```powershell
python scripts/check_release.py
cargo test --workspace --locked --all-targets
```

To download the SHA-256-verified ONNX models (`assets/` is excluded from Git) and build `dist/cpu/audioguard.exe`:

```powershell
powershell -ExecutionPolicy Bypass -File tools/setup.ps1
.\AudioGuard.cmd
```

To install the standalone physical-microphone VST2 plugin and desktop control app directly on Windows x64 (no Rust compiler or VB-CABLE required), download **`AudioGuardSetup.exe`** (`~2.31 MB` 1-click GUI installer & Maintenance Hub) or **`AudioGuard-0.1.0-win-x64.msi`** (`~1.42 MB` WiX v5 MSI) from [GitHub Releases](https://github.com/meiiie/audioguard-win/releases/latest), or run the 1-line PowerShell installer:

```powershell
irm https://raw.githubusercontent.com/meiiie/audioguard-win/main/vst/quick_install.ps1 | iex
```

Or run individual CLI commands directly (`mic-test --ab` records 6 s in RAM, closes the microphone to prevent feedback, and plays back raw vs denoised; `dictate --preview` tests F8 without sending keystrokes):

```powershell
.\dist\cpu\audioguard.exe devices
.\dist\cpu\audioguard.exe mic-test --ab
.\dist\cpu\audioguard.exe live --fast --steady-capture --deadline --prime 3 --singing
.\dist\cpu\audioguard.exe dictate --provider zipformer-vi --mode hybrid --preview
```

## Measured results

Recorded on Windows 11 x64, Intel Core i7-11800H, 16 GiB RAM, built-in Realtek microphone, VB-CABLE, 48 kHz. See [docs/bai18-ketqua.md](docs/bai18-ketqua.md) and [results/bai18_summary.csv](results/bai18_summary.csv) for full details.

| Check | Measured result | Status | Evidence |
|---|---|---|---|
| Built-in mic &amp; CPU only | `0/60` PID GPU-engine rows during 30-min live run | Pass | [steady-gpu.json](bench/validation/endurance/steady-gpu.json) |
| 30-min stability (with background load) | `0` underruns, `0` overruns, `0` capture discontinuities, `81.14 MiB` peak RAM | Pass | [steady.json](bench/validation/endurance/steady.json) |
| Vietnamese F8 processing (`< 600 ms`) | `80 × 5 s` turns: `p95 = 247.96 ms`, `max = 255.24 ms` (PCM → UTF-16 events) | Pass (processing) | [zipformer-vi.json](bench/validation/turns/zipformer-vi.json) |
| Offline Vietnamese accuracy (VIVOS test) | `4.61%` WER (`356/7,722` words, 19 speakers), `2.56%` CER | Reference | [vivos-zipformer-vi.score.json](bench/results/vivos-zipformer-vi.score.json) |
| Denoising quality (DNS 2020, DFN3-LL) | `+7.79 dB` mean ΔSI-SDR (`+7.04 dB` median, `2/150` slight regressions) | Reference | [dns-ll.score.json](bench/results/dns-ll.score.json) |
| End-to-end mic → virtual mic (`< 25 ms`) | `93.94 / 111.43 / 108.63 ms` median (VB-CABLE alone: `64.34–104.11 ms`) | **Not met** | [probe-fast.json](bench/results/probe-fast.json) |

**Limits and scope.** F8 timing stops at prepared `SendInput` events (`injected = false`) and does not measure final character delivery inside third-party apps. The `apo/` directory is an experimental Windows sAPO COM harness containing AEC, WOLA, and TSE with unity denoising gain (no DFN3-LL); see [apo/README.md](apo/README.md). Results reflect one laptop and do not claim superiority over commercial noise suppressors.

## Follow audio through the system

| Stage | Responsibility | Implementation |
|---|---|---|
| Core DSP &amp; state machines | Zero-dependency, `#![forbid(unsafe_code)]` framing, resampling, clock drift, guarded handoffs, singing shield, conformal gates | [lib.rs](core/src/lib.rs) · [singing.rs](core/src/singing.rs) · [conformal.rs](core/src/conformal.rs) |
| WASAPI audio I/O | Event-driven capture/render, loopback reference, speaker-loop guard, RAM-only mic self-test | [audio.rs](src/audio.rs) · [live.rs](src/live.rs) · [mictest.rs](src/mictest.rs) |
| Neural denoising | 48 kHz DeepFilterNet3 / DFN3-LL pulsed ONNX inference via `tract-onnx` | [filter.rs](src/filter.rs) · [forecast.rs](src/forecast.rs) |
| Offline dictation &amp; desktop | Silero VAD, causal gain gate, Zipformer-Vi / Whisper via `sherpa-onnx`, F8 hotkey, floating preview, `SendInput` UTF-16 | [speech.rs](src/speech.rs) · [streaming_gate.rs](src/streaming_gate.rs) · [desktop.rs](src/desktop.rs) |
| Diagnostics &amp; offline eval | WAV enhancement, DNS/VIVOS evaluation, WASAPI cross-correlation latency and cable probes | [eval.rs](src/eval.rs) · [latency.rs](src/latency.rs) |
| Physical-mic VST2, Desktop Deck &amp; Installers | Standalone 64-bit VST 2.4 DLL (`audioguard_vst.dll`, 0 allocs/hop, ~2.1 ms/hop), Win32 Mic Deck (`audioguard_deck.exe`, `Ctrl+Alt+N/S/M/A`), native GUI installer (`AudioGuardSetup.exe`), and WiX v5 MSI (`AudioGuard.wxs`) for Equalizer APO &amp; OBS | [vst/README.md](vst/README.md) · [vst2.rs](vst/src/infra/vst2.rs) · [audioguard_deck.rs](vst/src/bin/audioguard_deck.rs) · [audioguard_setup.rs](vst/src/bin/audioguard_setup.rs) |

Live microphone audio stays in RAM and is never written to disk or sent over the network. Close `live` when not in a call (`CABLE Output` streams to any app reading it); use `--preview` before testing F8 dictation and avoid terminals or password fields.

## Reproduce and verify

Follow [REPRODUCING.md](REPRODUCING.md) to run offline unit and allocation checks, verify the latency chart against `bench/`, download SHA-256-verified models, and repeat real-device measurements. For standalone anytime-valid sequential monitoring of pre-decoder speech recognition gates (`M4`), see [ASR Gate Monitor](https://github.com/the-wiii-lab/asr-gate-monitor).

## Authors, disclosure, and license

Manh Hung Nguyen, Thi Minh Hong Pham, and Thi My Linh Nghiem · [The Wiii Lab](https://github.com/the-wiii-lab)

Please cite the [software version](CITATION.cff) and exact commit you ran. To report a discrepancy, follow [CONTRIBUTING.md](CONTRIBUTING.md).

The authors used ChatGPT, Gemini, Codex, and Antigravity to assist with code, testing, analysis, and documentation. Reported metrics are computed directly from the checked-in measurement records in `bench/`.

Source code and documentation are available under the [Apache-2.0 License](LICENSE) (see [NOTICE](NOTICE)). Pre-trained models are downloaded separately under their own licenses; in particular, `hynt/Zipformer-30M-RNNT-6000h` for Vietnamese F8 dictation is **CC-BY-NC-ND-4.0** (non-commercial, no derivatives) — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The linked lab logo is a separate brand asset.
