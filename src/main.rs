mod aec_study;
mod audio;
mod cohere_bridge;
mod comparison;
mod deadline;
mod desktop;
mod eval;
mod filter;
mod fleurs;
mod forecast;
mod keyboard;
mod latency;
mod live;
mod meter;
mod mictest;
#[cfg(test)]
mod model_tests;
mod overlay;
mod p44_filter;
mod p45_filter;
mod p46_filter;
mod p47_b1_worker;
mod p47_bench;
mod p47_filter;
mod p47_sys;
mod p47_worker;
mod p48_bench;
mod p48_conv_ops;
mod p48_dfn3_fast;
mod p48_filter;
mod p48_gru;
mod p48_worker;
mod phase10;
mod phase11;
mod phase12;
mod phase13;
mod phase15;
mod phase16;
mod singing_study;
mod speech;
mod streaming_gate;
mod tse_engine;
mod tse_study;
mod wav;
use anyhow::Result;
use clap::{Parser, Subcommand};
use filter::Profile;
use speech::Provider;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    version,
    about = "AudioGuard-Win | Local audio enhancement and offline dictation"
)]
struct Cli {
    #[arg(long, global = true, default_value = "assets")]
    assets: PathBuf,
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Clone, Copy, Debug, Default, clap::ValueEnum)]
enum TriggerMode {
    /// Quick tap F8 (<350 ms) = hands-free toggle + auto-pause; hold F8 (>=350 ms) = push-to-talk.
    #[default]
    Hybrid,
    /// Click F8 once to start listening, click F8 again to stop (hands-free).
    Toggle,
    /// Classic hold-to-talk only.
    Hold,
}

#[derive(Subcommand)]
enum Command {
    /// Research only. Blinded Phase 16 strictly causal online gating and mixture export.
    Phase16 {
        #[arg(long, value_enum)]
        mode: phase16::Mode,
        #[arg(long,default_value_t=6,value_parser=clap::value_parser!(u8).range(1..=8))]
        workers: u8,
    },
    /// Research only. Blinded Phase 15 short-command, verbatim-basin, and factored p95 latency study.
    Phase15 {
        #[arg(long, value_enum)]
        mode: phase15::Mode,
        #[arg(long,value_enum,default_value_t=Provider::ZipformerVi)]
        provider: Provider,
        #[arg(long,default_value_t=6,value_parser=clap::value_parser!(u8).range(1..=8))]
        workers: u8,
    },
    /// Research only. Blinded Phase 13-14 CDMV, extreme stress, and English cross-lingual study.
    Phase13 {
        #[arg(long, value_enum)]
        mode: phase13::Mode,
        #[arg(long,value_enum,default_value_t=Provider::ZipformerVi)]
        provider: Provider,
        #[arg(long,default_value_t=6,value_parser=clap::value_parser!(u8).range(1..=8))]
        workers: u8,
    },
    /// Research only. Blinded Phase 12 SOTA 2026 verification (TEN VAD + Moonshine-v2-Base-Vi).
    Phase12 {
        #[arg(long, value_enum)]
        mode: phase12::Mode,
        #[arg(long,default_value_t=6,value_parser=clap::value_parser!(u8).range(1..=8))]
        workers: u8,
    },
    /// Research only. Blinded Phase 11 19-speaker VIVOS quiet-mic & gain-conditioned gate study.
    Phase11 {
        #[arg(long,default_value_t=6,value_parser=clap::value_parser!(u8).range(1..=8))]
        workers: u8,
        /// Run clean single-process retry latency benchmark (K5) only.
        #[arg(long)]
        latency_only: bool,
    },
    /// Research only. Blinded Phase 10 unseen speech + ESC-50 multi-noise & early-stop benchmark.
    Phase10 {
        #[arg(long,default_value_t=4,value_parser=clap::value_parser!(u8).range(1..=8))]
        workers: u8,
        #[arg(long,value_enum,default_value_t=Provider::ZipformerVi)]
        provider: Provider,
        #[arg(long, default_value_t = 0)]
        limit: u16,
    },
    /// Research only. Emit three matched ASR hypotheses without any transcript access.
    Fleurs {
        #[arg(long,default_value_t=1,value_parser=clap::value_parser!(u8).range(1..=4))]
        workers: u8,
        /// Diagnose VAD rejections on the frozen public mixtures, never on the microphone.
        #[arg(long)]
        gate_audit: bool,
    },
    /// Replay a single-server deadline schedule on paired reverberant speech.
    DeadlineStudy {
        #[arg(long)]
        export: PathBuf,
        #[arg(long)]
        canary: bool,
        /// Also export aligned entering, leaving and mixed 48 kHz fade windows.
        #[arg(long)]
        transitions: bool,
    },
    /// Research only. Compare earlier estimates on a fixed corpus, optionally exporting aligned PCM.
    Compare {
        #[arg(long, value_enum)]
        corpus: comparison::Corpus,
        #[arg(long)]
        export: Option<PathBuf>,
    },
    /// Enumerate active WASAPI endpoints without opening the microphone.
    Devices,
    /// Observe an already running live route. Volatile mic and cable taps only.
    Latency {
        /// Compare CABLE Input loopback with CABLE Output, skipping the physical mic.
        #[arg(long, conflicts_with_all=["input","fast"])]
        cable_only: bool,
        #[arg(long)]
        input: Option<String>,
        #[arg(long,default_value_t=8,value_parser=clap::value_parser!(u16).range(4..=30))]
        seconds: u16,
        #[arg(long)]
        fast: bool,
    },
    /// Measure virtual write-to-capture delay with a quiet generated signal. No mic.
    CableProbe {
        #[arg(long)]
        fast: bool,
    },
    /// Tap or hold F8 to speak with live streaming captions. Right click tray icon to stop.
    Dictate {
        #[arg(long)]
        input: Option<String>,
        #[arg(long, default_value = "vi")]
        lang: String,
        #[arg(long,value_enum,default_value_t=Provider::ZipformerVi)]
        provider: Provider,
        #[arg(long)]
        preview: bool,
        /// Trigger gesture: hybrid (tap=hands-free + hold=PTT), toggle (tap-only), or hold (PTT-only).
        #[arg(long, value_enum, default_value_t = TriggerMode::Hybrid)]
        mode: TriggerMode,
        /// Hide the translucent floating Win32 live-caption bar.
        #[arg(long)]
        no_hud: bool,
        /// Disable the streaming causal gate (Theorem 5) and single-pass AM-CRC conformal guard (Theorem 3).
        #[arg(long)]
        legacy_gate: bool,
        /// Preview only. Legacy full-clip LL retry after an empty decode.
        #[arg(long, requires = "preview")]
        retry_mix: bool,
    },
    /// Route the microphone to VB-CABLE. No recording or transcription.
    Live(live::Options),
    /// Discord-style self-monitoring Mic Test (live headphone A/B or feedback-free 6s speaker A/B).
    MicTest(mictest::Options),
    /// Enroll 5s personal voiceprint in RAM for `CP-TSE` (`3D-Speaker CAM++`, 0 audio saved to disk).
    Enroll {
        #[arg(long)]
        input: Option<String>,
        #[arg(long,default_value_t=5,value_parser=clap::value_parser!(u16).range(3..=15))]
        seconds: u16,
    },
    /// Research only. Blinded Phase 26/30 Speaker-Reference AEC (`HP-PBFDAF-AEC`) benchmark.
    AecStudy {
        /// Optional output directory for aligned 48 kHz WAVs used by STOI / DNSMOS / MUSHRA audits.
        #[arg(long)]
        export_dir: Option<PathBuf>,
        /// Optional directory containing real-room ICASSP AEC Challenge pairs (`manifest.json`).
        #[arg(long)]
        real_dir: Option<PathBuf>,
        /// Use Phase 31 State-Space Kalman `SS-FDAF` + `E_1(v)` MMSE-LSA AEC (`Theorem 11`).
        #[arg(long)]
        kalman: bool,
        /// Disable `MMSE-LSA` post-filter when `--kalman` is active (linear Kalman ablation).
        #[arg(long)]
        no_lsa: bool,
    },
    /// Research only. Blinded Phase 26 Personalized 5s CP-TSE (`CAM++`) benchmark (`P26-2`).
    TseStudy {
        /// Optional output directory for aligned 48 kHz WAVs used by STOI / DNSMOS / MUSHRA audits.
        #[arg(long)]
        export_dir: Option<PathBuf>,
    },
    /// Research only. Extract 192-dim `3D-Speaker CAM++` embeddings for a JSON list of WAV files.
    EmbedBatch {
        /// Path to a JSON file containing an array of WAV file paths.
        paths_json: PathBuf,
    },
    /// Research only. Multi-threaded batch DFN3 enhancer for JSON `[src, dst]` WAV pairs.
    EnhanceBatch {
        pairs_json: PathBuf,
        #[arg(long, value_enum, default_value_t = Profile::Ll)]
        profile: Profile,
        #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u8).range(1..=8))]
        workers: u8,
        /// Enable Phase 33 Single-Real-FFT 3-Tap Erasure-Gated `HarmonicShield v6`.
        #[arg(long)]
        v6: bool,
        /// Enable Phase 34 `SF-MRTSRC` Multi-Resolution Coherent `HarmonicShield v7`.
        #[arg(long)]
        v7: bool,
        /// Write full 48 kHz WAVs instead of downsampling to 16 kHz.
        #[arg(long)]
        rate48: bool,
    },
    /// Research only. Model-agnostic pure-Rust `HarmonicShield v7` plugin for `[noisy, enh, out]` WAV triples.
    V7PluginBatch {
        triples_json: PathBuf,
        #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u8).range(1..=8))]
        workers: u8,
    },
    /// Research only. Evaluate real-time singing preservation (`HarmonicShield`) on VocalSet CC-BY-4.0.
    SingingStudy {
        /// Run brutal hard-mode audit: -5 dB, RT60=0.6s reverb, Keychron 0 dB, and ESC-50 noise leakage.
        #[arg(long)]
        hard: bool,
        /// Use completely disjoint unseen singers (`assets/sota2026/vocalset_holdout`).
        #[arg(long)]
        holdout: bool,
        /// Audit ALL 140 held_esc50 + ALL 100 ood_esc50 (240 unseen noises) + dynamic Talk<->Sing<->Pause streams.
        #[arg(long)]
        full_leakage: bool,
        /// Optional explicit VocalSet manifest directory (e.g. `assets/sota2026/vocalset_20singers/holdout`).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Enable Phase 31 Theorem 12 (`SST-IF`) zero-extra-FFT Synchrosqueezed `HarmonicShield v5`.
        #[arg(long)]
        sst: bool,
        /// Enable Phase 33 Single-Real-FFT 3-Tap Erasure-Gated `HarmonicShield v6`.
        #[arg(long)]
        v6: bool,
        /// Enable Phase 34 `SF-MRTSRC` Multi-Resolution Coherent `HarmonicShield v7`.
        #[arg(long)]
        v7: bool,
        /// Evaluate standard 40 ms lookahead DeepFilterNet3 (`Profile::Regular`) instead of LL.
        #[arg(long)]
        regular: bool,
        /// Optional export directory for aligned 48 kHz WAVs used by external MIR metrics.
        #[arg(long)]
        export_dir: Option<PathBuf>,
    },
    /// Remove noise and compensate algorithmic delay. Writes a new 48 kHz WAV.
    Enhance {
        input: PathBuf,
        output: PathBuf,
        #[arg(long,value_enum,default_value_t=Profile::Ll)]
        profile: Profile,
        /// Preserve singing harmonics (`HarmonicShield`).
        #[arg(long)]
        singing: bool,
    },
    /// Silero + Whisper Tiny or Zipformer-Vi. Returns JSON, never injects keystrokes.
    Transcribe {
        input: PathBuf,
        #[arg(long, default_value = "vi")]
        lang: String,
        #[arg(long,value_enum,default_value_t=Provider::Cpu)]
        provider: Provider,
        #[arg(long,default_value_t=1,value_parser=clap::value_parser!(u16).range(1..=100))]
        runs: u16,
        /// Retry an empty result with the same 48 kHz mix as the experimental preview.
        #[arg(long)]
        retry_mix: bool,
        /// Enable the streaming causal decoupled gate and single-pass AM-CRC conformal guard.
        #[arg(long)]
        smart_gate: bool,
    },
    /// Exercise four public five-second turns, stopping before any key injection.
    TurnStudy {
        #[arg(long,value_enum,default_value_t=Provider::ZipformerVi)]
        provider: Provider,
        /// Compare two per-stream token rates on the same Whisper fixtures.
        #[arg(long)]
        token_study: bool,
        /// Exercise the shipping streaming causal gate + single-pass AM-CRC conformal guard.
        #[arg(long)]
        smart_gate: bool,
    },
    /// Decode all VIVOS test files without loading reference text.
    Vivos {
        #[arg(long,value_enum,default_value_t=Provider::ZipformerVi)]
        provider: Provider,
    },
    /// Compare raw and filtered speech mixed with recorded mechanical typing.
    Keyboard,
    /// Paired DNS corpus, sorted by file ID. Limit only for smoke tests.
    Dns {
        /// Compare fixed and adaptive residual mixing (research only).
        #[arg(long)]
        study: bool,
        #[arg(long,value_enum,default_value_t=Profile::Ll)]
        profile: Profile,
        #[arg(long,default_value_t=150,value_parser=clap::value_parser!(u16).range(1..=150))]
        limit: u16,
        /// Measure spoken-speech impact of `HarmonicShield` singing mode.
        #[arg(long)]
        singing: bool,
        /// Enable Phase 31 Theorem 12 (`SST-IF`) inside singing mode.
        #[arg(long)]
        sst: bool,
    },
    /// Phase 44 Stage D integrated single-thread streaming parity & latency benchmark.
    P44Bench {
        /// Path to pure-ops single-step `p44_expert.onnx`.
        #[arg(long)]
        expert_onnx: PathBuf,
        #[arg(long, default_value_t = 3)]
        runs: usize,
        #[arg(long, default_value_t = 100_000)]
        hops: usize,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        enable_mute: bool,
        /// Optional 48 kHz mono WAV input for end-to-end Rust streaming parity verification.
        #[arg(long)]
        wav_in: Option<PathBuf>,
        /// Optional 48 kHz float32 WAV output path paired with `--wav-in`.
        #[arg(long)]
        wav_out: Option<PathBuf>,
    },
    /// Phase 45 Stage D integrated single-thread streaming parity & latency benchmark (`P45-00..P45-11`).
    P45Bench {
        /// Directory containing `p45_meta.json`, `p45_ctrl.onnx`, `p45_v_erb.onnx`, `p45_v_df.onnx`.
        #[arg(long)]
        bundle_dir: PathBuf,
        #[arg(long, default_value_t = 3)]
        runs: usize,
        #[arg(long, default_value_t = 100_000)]
        hops: usize,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        enable_mute: bool,
        /// Optional 48 kHz mono WAV input for end-to-end Rust streaming parity verification.
        #[arg(long)]
        wav_in: Option<PathBuf>,
        /// Optional 48 kHz float32 WAV output path paired with `--wav-in`.
        #[arg(long)]
        wav_out: Option<PathBuf>,
    },
    /// Phase 46 Stage 0/D single-graph streaming parity & latency benchmark (`P46-00..P46-11`).
    P46Bench {
        /// Directory containing folded `enc.onnx`, `erb_dec.onnx`, `df_dec.onnx`, `p46_ctrl.onnx`, `p46_meta.json`.
        #[arg(long)]
        bundle_dir: PathBuf,
        #[arg(long, default_value_t = 3)]
        runs: usize,
        #[arg(long, default_value_t = 10_000)]
        hops: usize,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        enable_mute: bool,
        #[arg(long, default_value_t = false)]
        paced_10ms: bool,
        #[arg(long)]
        wav_in: Option<PathBuf>,
        #[arg(long)]
        wav_out: Option<PathBuf>,
    },
    /// Phase 47 Stage 0/D Option A immutable-stock + slim private singing streaming benchmark (`A1`/`A2`).
    P47Bench {
        /// Directory containing `p47_sing.onnx`, `p47_router.onnx`, `p47_meta.json`.
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long, default_value_t = 3)]
        runs: usize,
        #[arg(long, default_value_t = 10_000)]
        hops: usize,
        #[arg(long, default_value_t = 1_000)]
        warmup: usize,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        enable_mute: bool,
        #[arg(long, default_value_t = false)]
        high_priority: bool,
        #[arg(long, default_value_t = false)]
        paced_10ms: bool,
        /// Run `P47_A2` private singing branch on a dedicated persistent worker thread in parallel with immutable stock.
        #[arg(long, default_value_t = false)]
        parallel_branch: bool,
        /// Exclusive two-mode product execution (Speech mode runs stock only; A2 Singing mode runs private singing only).
        #[arg(long, default_value_t = false)]
        two_mode: bool,
        /// Workload selection: `all`, `speech`, `singing`, `mixed`, or `transitions`.
        #[arg(long, default_value = "all")]
        workload: String,
        /// Optional real 48 kHz mono development WAV timed as an additional automatic mixed workload.
        #[arg(long)]
        real_wav: Option<PathBuf>,
        /// Optional 48 kHz mono WAV input for end-to-end Rust streaming parity verification.
        #[arg(long)]
        wav_in: Option<PathBuf>,
        /// Optional 48 kHz float32 WAV output path paired with `--wav-in`.
        #[arg(long)]
        wav_out: Option<PathBuf>,
        /// Forced mode for `--wav-in`/`--wav-out`: `auto`, `base`, `vocal`, `clean_identity`, `mute`.
        #[arg(long, default_value = "auto")]
        wav_mode: String,
    },
    /// Phase 48 Stage 0 2-core `<= 4.500 ms` dual-head causal singing protection benchmark (`P48_DualHead`).
    P48Bench {
        /// Directory containing `priv_{enc,erb_dec,df_dec}.onnx`, `p48_gate_heads.onnx`, `p47_router.onnx`, `p48_meta.json`.
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long, default_value_t = 3)]
        runs: usize,
        #[arg(long, default_value_t = 10_000)]
        hops: usize,
        #[arg(long, default_value_t = 1_000)]
        warmup: usize,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        enable_mute: bool,
        #[arg(long, default_value_t = false)]
        high_priority: bool,
        #[arg(long, default_value_t = false)]
        paced_10ms: bool,
        #[arg(long, default_value_t = false)]
        parallel_branch: bool,
        #[arg(long, default_value = "all")]
        workload: String,
        #[arg(long)]
        real_wav: Option<PathBuf>,
        #[arg(long)]
        wav_in: Option<PathBuf>,
        #[arg(long)]
        wav_out: Option<PathBuf>,
        #[arg(long, default_value = "auto")]
        wav_mode: String,
        /// Optional directory to preserve raw per-hop compute & scheduled-completion f64 vectors.
        #[arg(long)]
        dump_raw_dir: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let root = &cli.assets;
    let result = match cli.cmd {
        Command::Devices => audio::devices()?,
        Command::Phase16 { mode, workers } => phase16::run(root, mode, usize::from(workers))?,
        Command::Phase15 {
            mode,
            provider,
            workers,
        } => phase15::run(root, mode, provider, usize::from(workers))?,
        Command::Phase13 {
            mode,
            provider,
            workers,
        } => phase13::run(root, mode, provider, usize::from(workers))?,
        Command::Phase12 { mode, workers } => phase12::run(root, mode, usize::from(workers))?,
        Command::Phase11 {
            workers,
            latency_only,
        } => phase11::run(root, usize::from(workers), latency_only)?,
        Command::Phase10 {
            workers,
            provider,
            limit,
        } => phase10::run(root, usize::from(workers), provider, usize::from(limit))?,
        Command::Fleurs {
            workers,
            gate_audit,
        } => fleurs::run(root, usize::from(workers), gate_audit)?,
        Command::DeadlineStudy {
            export,
            canary,
            transitions,
        } => deadline::run(root, &export, canary, transitions)?,
        Command::Compare { corpus, export } => comparison::run(root, corpus, export.as_deref())?,
        Command::Keyboard => keyboard::compare(root)?,
        Command::CableProbe { fast } => latency::probe(fast)?,
        Command::Latency {
            cable_only,
            input,
            seconds,
            fast,
        } => latency::observe(input.as_deref(), seconds as usize, fast, cable_only)?,
        Command::TurnStudy {
            provider,
            token_study,
            smart_gate,
        } => eval::turn_study(root, provider, token_study, smart_gate)?,
        Command::Vivos { provider } => eval::vivos(root, provider)?,
        Command::SingingStudy {
            hard,
            holdout,
            full_leakage,
            dir,
            sst,
            v6,
            v7,
            regular,
            export_dir,
        } => singing_study::run(
            root,
            singing_study::StudyOptions {
                hard,
                holdout,
                full_leakage,
                dir_override: dir.as_deref(),
                use_sst: sst,
                use_v6: v6,
                use_v7: v7,
                regular_profile: regular,
                export_dir: export_dir.as_deref(),
            },
        )?,
        Command::Dictate {
            input,
            lang,
            provider,
            preview,
            mode,
            no_hud,
            legacy_gate,
            retry_mix,
        } => {
            let use_smart = !legacy_gate && !retry_mix;
            let smart_gate = if use_smart {
                match streaming_gate::StreamingCausalGate::load(root) {
                    Ok(g) => Some(g),
                    Err(e) => {
                        eprintln!(
                            "Cảnh báo: không nạp được SmartGate ({e:#}); chuyển sang gõ trực tiếp."
                        );
                        None
                    }
                }
            } else {
                None
            };
            let engine = if matches!(provider, Provider::CohereNano) {
                let bridge = cohere_bridge::CohereBridge::spawn(&lang, legacy_gate)?;
                eprintln!(
                    "Cohere Transcribe 2.0 Nano (Apache 2.0, lang={lang}, SPG-Subspace={}) sẵn sàng.",
                    bridge.spg_subspace
                );
                desktop::DictationEngine::Cohere(bridge)
            } else if matches!(provider, Provider::ChunkformerVi) {
                let bridge = cohere_bridge::CohereBridge::spawn_chunkformer(&lang, legacy_gate)?;
                eprintln!(
                    "ChunkFormer-Vi + ViBERT-capu (dấu câu 0-sửa-từ, SPG-Subspace={}) sẵn sàng.",
                    bridge.spg_subspace
                );
                desktop::DictationEngine::Cohere(bridge)
            } else if matches!(provider, Provider::AutoVi) {
                let bridge = cohere_bridge::CohereBridge::spawn_auto_vi(&lang, legacy_gate)?;
                eprintln!(
                    "Tri-Expert Auto-Vi v2 (ChunkFormer <-> Zipformer+Capu <-> Cohere 2.0 + Song ngữ OOV + Chữ chảy trực tiếp, SPG={}) sẵn sàng.",
                    bridge.spg_subspace
                );
                desktop::DictationEngine::Cohere(bridge)
            } else {
                desktop::DictationEngine::Local(
                    speech::Speech::load(root, provider, &lang)?,
                    provider,
                )
            };
            let gesture_mode = match mode {
                TriggerMode::Hybrid => audio_core::GestureMode::Hybrid,
                TriggerMode::Toggle => audio_core::GestureMode::Toggle,
                TriggerMode::Hold => audio_core::GestureMode::Hold,
            };
            desktop::dictate(
                engine,
                input.as_deref(),
                preview,
                speech::retry_filter(root, provider, retry_mix)?,
                smart_gate,
                gesture_mode,
                !no_hud,
            )?
        }
        Command::Live(options) => live::run(root, options)?,
        Command::MicTest(options) => mictest::run(root, options)?,
        Command::Enroll { input, seconds } => tse_engine::enroll(root, input.as_deref(), seconds)?,
        Command::AecStudy {
            export_dir,
            real_dir,
            kalman,
            no_lsa,
        } => {
            let engine = if !kalman {
                aec_study::AecEngine::Nlms
            } else if no_lsa {
                aec_study::AecEngine::KalmanLinear
            } else {
                aec_study::AecEngine::KalmanLsa
            };
            match real_dir {
                Some(rd) => aec_study::run_real_aec(root, &rd, export_dir.as_deref(), engine)?,
                None => aec_study::run(root, export_dir.as_deref(), engine)?,
            }
        }
        Command::TseStudy { export_dir } => tse_study::run(root, export_dir.as_deref())?,
        Command::EmbedBatch { paths_json } => tse_engine::embed_batch(root, &paths_json)?,
        Command::EnhanceBatch {
            pairs_json,
            profile,
            workers,
            v6,
            v7,
            rate48,
        } => eval::enhance_batch(root, profile, &pairs_json, workers as usize, v6, v7, rate48)?,
        Command::V7PluginBatch {
            triples_json,
            workers,
        } => eval::v7_plugin_batch(&triples_json, workers as usize)?,
        Command::Enhance {
            input,
            output,
            profile,
            singing,
        } => eval::file(root, profile, &input, &output, singing)?,
        Command::Transcribe {
            input,
            lang,
            provider,
            runs,
            retry_mix,
            smart_gate,
        } => eval::transcribe(root, provider, &lang, &input, runs, retry_mix, smart_gate)?,
        Command::Dns {
            profile,
            limit,
            study,
            singing,
            sst,
        } => eval::dns(root, profile, limit as usize, study, singing, sst)?,
        Command::P44Bench {
            expert_onnx,
            runs,
            hops,
            enable_mute,
            wav_in,
            wav_out,
        } => p44_filter::run_stage_d_bench(
            root,
            &expert_onnx,
            runs,
            hops,
            enable_mute,
            wav_in.as_deref(),
            wav_out.as_deref(),
        )?,
        Command::P45Bench {
            bundle_dir,
            runs,
            hops,
            enable_mute,
            wav_in,
            wav_out,
        } => p45_filter::run_stage_d_bench(
            root,
            &bundle_dir,
            runs,
            hops,
            enable_mute,
            wav_in.as_deref(),
            wav_out.as_deref(),
        )?,
        Command::P46Bench {
            bundle_dir,
            runs,
            hops,
            enable_mute,
            paced_10ms,
            wav_in,
            wav_out,
        } => p46_filter::run_stage0_bench(
            root,
            &bundle_dir,
            runs,
            hops,
            enable_mute,
            paced_10ms,
            wav_in.as_deref(),
            wav_out.as_deref(),
        )?,
        Command::P47Bench {
            bundle,
            runs,
            hops,
            warmup,
            enable_mute,
            high_priority,
            paced_10ms,
            parallel_branch,
            two_mode,
            workload,
            real_wav,
            wav_in,
            wav_out,
            wav_mode,
        } => p47_bench::run_stage0_bench(
            root,
            &bundle,
            runs,
            hops,
            warmup,
            enable_mute,
            high_priority,
            paced_10ms,
            parallel_branch,
            two_mode,
            &workload,
            real_wav.as_deref(),
            wav_in.as_deref(),
            wav_out.as_deref(),
            &wav_mode,
        )?,
        Command::P48Bench {
            bundle,
            runs,
            hops,
            warmup,
            enable_mute,
            high_priority,
            paced_10ms,
            parallel_branch,
            workload,
            real_wav,
            wav_in,
            wav_out,
            wav_mode,
            dump_raw_dir,
        } => p48_bench::run_p48_stage0_bench(
            root,
            &bundle,
            runs,
            hops,
            warmup,
            enable_mute,
            high_priority,
            paced_10ms,
            parallel_branch,
            &workload,
            real_wav.as_deref(),
            wav_in.as_deref(),
            wav_out.as_deref(),
            &wav_mode,
            dump_raw_dir.as_deref(),
        )?,
    };
    println!("{result}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_can_never_be_requested_for_automatic_typing() {
        assert!(Cli::try_parse_from(["app", "dictate", "--retry-mix"]).is_err());
        assert!(Cli::try_parse_from(["app", "dictate", "--preview", "--retry-mix"]).is_ok());
        assert!(Cli::try_parse_from(["app", "live", "--local-meter", "--deadline"]).is_err());
    }
}
