use crate::filter::{Filter, Profile, blend};
use anyhow::{Context, Result, ensure};
use audio_core::{Downsampler48To16, HOP, RATE, resample};
use clap::ValueEnum;
use sherpa_onnx::{
    OfflineMoonshineModelConfig, OfflineRecognizer, OfflineRecognizerConfig,
    OfflineSenseVoiceModelConfig, OfflineWhisperModelConfig, SileroVadModelConfig,
    TenVadModelConfig, VadModelConfig, VoiceActivityDetector,
};
use std::path::Path;

pub const SR: usize = 16000;
pub const MAX_SEC: usize = 25;

#[derive(Clone, Copy, Default, Debug, ValueEnum)]
pub enum Provider {
    #[default]
    Cpu,
    Directml,
    ZipformerVi,
    MoonshineVi,
    MoonshineEn,
    SenseVoiceEn,
    CohereNano,
    ChunkformerVi,
    AutoVi,
    NghiAsr,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct RecognitionDetail {
    pub(crate) text: String,
    pub(crate) token_count: usize,
    pub(crate) mean_log_prob: Option<f64>,
    pub(crate) min_log_prob: Option<f64>,
    pub(crate) q20_log_prob: Option<f64>,
}

pub(crate) fn retry_filter(
    root: &Path,
    provider: Provider,
    enabled: bool,
) -> Result<Option<Filter>> {
    if !enabled {
        return Ok(None);
    }
    ensure!(
        matches!(provider, Provider::ZipformerVi),
        "--retry-mix requires --provider zipformer-vi"
    );
    Filter::load(root, Profile::Ll).map(Some)
}

fn create_vad(root: &Path, threshold: f32) -> Result<VoiceActivityDetector> {
    ensure!(
        (0.05..=0.95).contains(&threshold),
        "VAD threshold must lie in [0.05, 0.95]"
    );
    let executable = std::env::current_exe()?;
    let dir = executable.parent().context("No executable directory")?;
    ensure!(
        dir.join("onnxruntime.dll").is_file() && dir.join("sherpa-onnx-c-api.dll").is_file(),
        "Keep the matching ONNX Runtime and Sherpa DLLs beside the executable. Use tools/verify.ps1 -WithModels for model tests."
    );
    let path = root.join("stt").join("silero_vad.onnx");
    ensure!(
        path.is_file(),
        "Missing {}. Run tools/setup.ps1",
        path.display()
    );
    VoiceActivityDetector::create(
        &VadModelConfig {
            silero_vad: SileroVadModelConfig {
                model: Some(path.to_str().context("Invalid path")?.to_owned()),
                threshold,
                window_size: 512,
                min_speech_duration: 0.16,
                min_silence_duration: 0.35,
                max_speech_duration: MAX_SEC as f32,
            },
            sample_rate: SR as i32,
            num_threads: 1,
            provider: Some("cpu".into()),
            ..Default::default()
        },
        (MAX_SEC + 2) as f32,
    )
    .context("Silero initialization failed")
}

fn create_ten_vad(root: &Path, threshold: f32) -> Result<VoiceActivityDetector> {
    ensure!(
        (0.05..=0.95).contains(&threshold),
        "VAD threshold must lie in [0.05, 0.95]"
    );
    let executable = std::env::current_exe()?;
    let dir = executable.parent().context("No executable directory")?;
    ensure!(
        dir.join("onnxruntime.dll").is_file() && dir.join("sherpa-onnx-c-api.dll").is_file(),
        "Keep the matching ONNX Runtime and Sherpa DLLs beside the executable. Use tools/verify.ps1 -WithModels for model tests."
    );
    let path = root.join("sota2026").join("ten-vad.onnx");
    ensure!(
        path.is_file(),
        "Missing {}. Download TEN VAD for Phase 12.",
        path.display()
    );
    VoiceActivityDetector::create(
        &VadModelConfig {
            ten_vad: TenVadModelConfig {
                model: Some(path.to_str().context("Invalid path")?.to_owned()),
                threshold,
                window_size: 256,
                min_speech_duration: 0.16,
                min_silence_duration: 0.35,
                max_speech_duration: MAX_SEC as f32,
            },
            sample_rate: SR as i32,
            num_threads: 1,
            provider: Some("cpu".into()),
            ..Default::default()
        },
        (MAX_SEC + 2) as f32,
    )
    .context("TEN VAD initialization failed")
}

fn early_stop_mixed_gate_inner(
    vad: &VoiceActivityDetector,
    window_size: usize,
    filter: &mut Filter,
    original: &[f32],
    gain: f32,
) -> Result<(bool, usize)> {
    ensure!(original.len() <= MAX_SEC * RATE, "Turn too long");
    ensure!(gain.is_finite() && gain >= 1.0, "Invalid gate gain");
    ensure!(
        window_size == 256 || window_size == 512,
        "Unsupported VAD window"
    );
    if original.is_empty() {
        return Ok((false, 0));
    }
    filter.reset()?;
    vad.reset();
    let delay_hops = filter.delay() / HOP;
    let input_hops = original.len().div_ceil(HOP);
    let mut ds = Downsampler48To16::new();
    let mut vad_buf = [0.0f32; 512];
    let mut vad_len = 0usize;
    let mut hops = 0usize;
    for step in 0..(input_hops + delay_hops) {
        let mut frame = [0.0f32; HOP];
        if step < input_hops {
            let start = step * HOP;
            let end = (start + HOP).min(original.len());
            for (dst, &src) in frame[..end - start].iter_mut().zip(&original[start..end]) {
                *dst = audio_core::pcm(src * gain);
            }
        }
        let wet = filter.process(&frame)?;
        hops += 1;
        if step >= delay_hops {
            let out_start = (step - delay_hops) * HOP;
            let valid = (original.len() - out_start).min(HOP);
            for (i, &y) in wet[..valid].iter().enumerate() {
                let x = audio_core::pcm(original[out_start + i] * gain);
                let mixed = 0.25 * x + 0.75 * y;
                if let Some(s) = ds.push(mixed) {
                    vad_buf[vad_len] = s;
                    vad_len += 1;
                    if vad_len == window_size {
                        vad.accept_waveform(&vad_buf[..window_size]);
                        vad_len = 0;
                        if vad.detected() || !vad.is_empty() {
                            return Ok((true, hops));
                        }
                    }
                }
            }
        }
    }
    let mut admitted = false;
    ds.finish(|s| {
        if admitted {
            return;
        }
        vad_buf[vad_len] = s;
        vad_len += 1;
        if vad_len == window_size {
            vad.accept_waveform(&vad_buf[..window_size]);
            vad_len = 0;
            if vad.detected() || !vad.is_empty() {
                admitted = true;
            }
        }
    });
    if admitted {
        return Ok((true, hops));
    }
    if vad_len > 0 {
        vad_buf[vad_len..window_size].fill(0.0);
        vad.accept_waveform(&vad_buf[..window_size]);
        if vad.detected() || !vad.is_empty() {
            return Ok((true, hops));
        }
    }
    vad.flush();
    Ok((!vad.is_empty(), hops))
}

/// Strictly causal online decoupled speech gate (Theorem 5): processes hop-by-hop during capture
/// using `CausalGateGain` with zero future lookahead and fixed stack ring alignment.
fn causal_online_gate_inner(
    vad: &VoiceActivityDetector,
    window_size: usize,
    filter: &mut Filter,
    original: &[f32],
) -> Result<(bool, usize)> {
    ensure!(original.len() <= MAX_SEC * RATE, "Turn too long");
    ensure!(
        window_size == 256 || window_size == 512,
        "Unsupported VAD window"
    );
    if original.is_empty() {
        return Ok((false, 0));
    }
    filter.reset()?;
    vad.reset();
    let delay_hops = filter.delay() / HOP;
    ensure!(delay_hops < 4, "Filter delay exceeds stack ring");
    let input_hops = original.len().div_ceil(HOP);
    let mut cg = audio_core::CausalGateGain::new();
    let mut ds = Downsampler48To16::new();
    let mut dry_ring = [[0.0f32; HOP]; 4];
    let mut valid_ring = [0usize; 4];
    let mut vad_buf = [0.0f32; 512];
    let mut vad_len = 0usize;
    let mut hops = 0usize;
    let mut ever_active = false;
    for step in 0..(input_hops + delay_hops) {
        let mut frame = [0.0f32; HOP];
        let valid_in = if step < input_hops {
            let start = step * HOP;
            let end = (start + HOP).min(original.len());
            let slice = &original[start..end];
            if let Some(gain) = cg.next_gain(slice) {
                ever_active = true;
                for (dst, &src) in frame[..end - start].iter_mut().zip(slice) {
                    *dst = audio_core::pcm(src * gain);
                }
            }
            end - start
        } else {
            0
        };
        dry_ring[step % 4] = frame;
        valid_ring[step % 4] = valid_in;
        if !ever_active {
            continue;
        }
        let wet = filter.process(&frame)?;
        hops += 1;
        if step >= delay_hops {
            let slot = (step - delay_hops) % 4;
            let dry = &dry_ring[slot];
            let valid = valid_ring[slot];
            for i in 0..valid {
                let mixed = 0.25 * dry[i] + 0.75 * wet[i];
                if let Some(s) = ds.push(mixed) {
                    vad_buf[vad_len] = s;
                    vad_len += 1;
                    if vad_len == window_size {
                        vad.accept_waveform(&vad_buf[..window_size]);
                        vad_len = 0;
                        if vad.detected() || !vad.is_empty() {
                            return Ok((true, hops));
                        }
                    }
                }
            }
        }
    }
    if !ever_active {
        return Ok((false, 0));
    }
    let mut admitted = false;
    ds.finish(|s| {
        if admitted {
            return;
        }
        vad_buf[vad_len] = s;
        vad_len += 1;
        if vad_len == window_size {
            vad.accept_waveform(&vad_buf[..window_size]);
            vad_len = 0;
            if vad.detected() || !vad.is_empty() {
                admitted = true;
            }
        }
    });
    if admitted {
        return Ok((true, hops));
    }
    if vad_len > 0 {
        vad_buf[vad_len..window_size].fill(0.0);
        vad.accept_waveform(&vad_buf[..window_size]);
        if vad.detected() || !vad.is_empty() {
            return Ok((true, hops));
        }
    }
    vad.flush();
    Ok((!vad.is_empty(), hops))
}

/// Standalone Silero or TEN VAD gate without duplicating ASR weights.
pub struct VadGate {
    vad: VoiceActivityDetector,
    window_size: usize,
}

impl VadGate {
    pub fn load(root: &Path, threshold: f32) -> Result<Self> {
        Ok(Self {
            vad: create_vad(root, threshold)?,
            window_size: 512,
        })
    }

    pub fn load_ten(root: &Path, threshold: f32) -> Result<Self> {
        Ok(Self {
            vad: create_ten_vad(root, threshold)?,
            window_size: 256,
        })
    }

    pub fn reset(&self) {
        self.vad.reset();
    }

    pub fn accept_window(&self, window: &[f32]) {
        self.vad.accept_waveform(window);
    }

    pub fn detected_or_queued(&self) -> bool {
        self.vad.detected() || !self.vad.is_empty()
    }

    pub fn flush(&self) {
        self.vad.flush();
    }

    pub fn has_speech(&self, samples: &[f32]) -> Result<bool> {
        ensure!(samples.len() <= SR * MAX_SEC, "PTT exceeds {MAX_SEC}s");
        self.vad.reset();
        let mut buf = [0.0f32; 512];
        for part in samples.chunks(self.window_size) {
            buf[..self.window_size].fill(0.0);
            buf[..part.len()].copy_from_slice(part);
            self.vad.accept_waveform(&buf[..self.window_size]);
        }
        self.vad.flush();
        Ok(!self.vad.is_empty())
    }

    pub(crate) fn early_stop_mixed_gate(
        &self,
        filter: &mut Filter,
        original: &[f32],
    ) -> Result<(bool, usize)> {
        early_stop_mixed_gate_inner(&self.vad, self.window_size, filter, original, 1.0)
    }

    pub(crate) fn early_stop_conditioned_gate(
        &self,
        filter: &mut Filter,
        original: &[f32],
    ) -> Result<(bool, usize, f32)> {
        ensure!(original.len() <= MAX_SEC * RATE, "Turn too long");
        let Some(gain) = audio_core::gate_gain(original) else {
            return Ok((false, 0, 0.0));
        };
        let (admitted, hops) =
            early_stop_mixed_gate_inner(&self.vad, self.window_size, filter, original, gain)?;
        Ok((admitted, hops, gain))
    }

    pub(crate) fn causal_online_gate(
        &self,
        filter: &mut Filter,
        original: &[f32],
    ) -> Result<(bool, usize)> {
        causal_online_gate_inner(&self.vad, self.window_size, filter, original)
    }
}

pub struct Speech {
    vad: VoiceActivityDetector,
    asr: OfflineRecognizer,
    token_rate: Option<u8>,
}
impl Speech {
    pub fn load(root: &Path, provider: Provider, lang: &str) -> Result<Self> {
        Self::load_with_threshold(root, provider, lang, 0.5)
    }

    pub fn load_with_threshold(
        root: &Path,
        provider: Provider,
        lang: &str,
        threshold: f32,
    ) -> Result<Self> {
        ensure!(
            !matches!(
                provider,
                Provider::CohereNano | Provider::ChunkformerVi | Provider::AutoVi
            ),
            "CohereNano, ChunkformerVi and AutoVi use the ONNX RAM-pipe bridge, not Sherpa"
        );
        ensure!(
            lang == "auto" || (lang.len() == 2 && lang.bytes().all(|b| b.is_ascii_lowercase())),
            "Use vi, en or auto"
        );
        let executable = std::env::current_exe()?;
        let dir = executable.parent().context("No executable directory")?;
        let vad = create_vad(root, threshold)?;
        let folder = root.join("stt");
        let file = |name: &str| -> Result<Option<String>> {
            let path = folder.join(name);
            ensure!(
                path.is_file(),
                "Missing {}. Run tools/setup.ps1",
                path.display()
            );
            Ok(Some(path.to_str().context("Invalid path")?.to_owned()))
        };
        let mut config = OfflineRecognizerConfig::default();
        config.model_config.num_threads = 3;
        if matches!(provider, Provider::ZipformerVi) {
            ensure!(lang == "vi", "Zipformer-Vi requires --lang vi");
            config.model_config.provider = Some("cpu".into());
            config.model_config.model_type = Some("transducer".into());
            config.model_config.tokens = file("../vi/tokens.txt")?;
            config.model_config.transducer = sherpa_onnx::OfflineTransducerModelConfig {
                encoder: file("../vi/encoder.int8.onnx")?,
                decoder: file("../vi/decoder.onnx")?,
                joiner: file("../vi/joiner.int8.onnx")?,
            };
        } else if matches!(provider, Provider::NghiAsr) {
            ensure!(
                lang == "vi" || lang == "auto",
                "NghiASR (Vi-En code-switching) requires --lang vi or auto"
            );
            let ndir = root.join("sota2026").join("nghiasr");
            let nfile = |name: &str| -> Result<Option<String>> {
                let p = ndir.join(name);
                ensure!(
                    p.is_file(),
                    "Missing {}. Run tools/fetch_phase28_assets.py",
                    p.display()
                );
                Ok(Some(p.to_str().context("Invalid path")?.to_owned()))
            };
            config.model_config.provider = Some("cpu".into());
            config.model_config.model_type = Some("transducer".into());
            config.model_config.tokens = nfile("tokens.txt")?;
            config.model_config.transducer = sherpa_onnx::OfflineTransducerModelConfig {
                encoder: nfile("encoder-epoch-4-avg-4.int8.onnx")?,
                decoder: nfile("decoder-epoch-4-avg-4.int8.onnx")?,
                joiner: nfile("joiner-epoch-4-avg-4.int8.onnx")?,
            };
        } else if matches!(provider, Provider::MoonshineVi | Provider::MoonshineEn) {
            let (req_lang, folder_name) = match provider {
                Provider::MoonshineVi => {
                    ("vi", "sherpa-onnx-moonshine-base-vi-quantized-2026-02-27")
                }
                _ => ("en", "sherpa-onnx-moonshine-base-en-quantized-2026-02-27"),
            };
            ensure!(
                lang == req_lang,
                "Moonshine provider requires --lang {req_lang}"
            );
            let mdir = root.join("sota2026").join(folder_name);
            let mfile = |name: &str| -> Result<Option<String>> {
                let p = mdir.join(name);
                ensure!(
                    p.is_file(),
                    "Missing {}. Download Moonshine-v2.",
                    p.display()
                );
                Ok(Some(p.to_str().context("Invalid path")?.to_owned()))
            };
            config.model_config.provider = Some("cpu".into());
            config.model_config.tokens = mfile("tokens.txt")?;
            config.model_config.moonshine = OfflineMoonshineModelConfig {
                encoder: mfile("encoder_model.ort")?,
                merged_decoder: mfile("decoder_model_merged.ort")?,
                ..Default::default()
            };
        } else if matches!(provider, Provider::SenseVoiceEn) {
            ensure!(lang == "en", "SenseVoiceEn requires --lang en");
            let sdir = root
                .join("sota2026")
                .join("sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17");
            let sfile = |name: &str| -> Result<Option<String>> {
                let p = sdir.join(name);
                ensure!(
                    p.is_file(),
                    "Missing {}. Download SenseVoice INT8.",
                    p.display()
                );
                Ok(Some(p.to_str().context("Invalid path")?.to_owned()))
            };
            config.model_config.provider = Some("cpu".into());
            config.model_config.tokens = sfile("tokens.txt")?;
            config.model_config.sense_voice = OfflineSenseVoiceModelConfig {
                model: sfile("model.int8.onnx")?,
                language: Some("en".into()),
                use_itn: false,
            };
        } else {
            config.model_config.model_type = Some("whisper".into());
            config.model_config.tokens = file("tiny-tokens.txt")?;
            let (ep, enc, dec) = match provider {
                Provider::Cpu
                | Provider::ZipformerVi
                | Provider::MoonshineVi
                | Provider::MoonshineEn
                | Provider::SenseVoiceEn
                | Provider::CohereNano
                | Provider::ChunkformerVi
                | Provider::AutoVi
                | Provider::NghiAsr => ("cpu", "tiny-encoder.int8.onnx", "tiny-decoder.int8.onnx"),
                Provider::Directml => {
                    // A CPU-only Sherpa DLL silently falls back even if DirectML is installed.
                    ensure!(
                        dir.join("DirectML.dll").is_file()
                            && dir.join("sherpa-dml.version").is_file(),
                        "DirectML build required. Run tools/directml.ps1 then use dist/dml/audioguard.exe"
                    );
                    ("directml", "tiny-encoder.onnx", "tiny-decoder.onnx")
                }
            };
            config.model_config.provider = Some(ep.into());
            config.model_config.whisper = OfflineWhisperModelConfig {
                encoder: file(enc)?,
                decoder: file(dec)?,
                language: if lang == "auto" {
                    None
                } else {
                    Some(lang.into())
                },
                task: Some("transcribe".into()),
                tail_paddings: 400,
                ..Default::default()
            };
        }
        config.decoding_method = Some("greedy_search".into());
        let asr = OfflineRecognizer::create(&config).context("ASR initialization failed")?;
        Ok(Self {
            vad,
            asr,
            token_rate: None,
        })
    }

    pub fn set_whisper_rate(&mut self, rate: u8) {
        self.token_rate = Some(rate);
    }

    pub fn decode(&self, samples: &[f32]) -> Result<String> {
        if !self.has_speech(samples)? {
            return Ok(String::new());
        }
        self.recognize(samples)
    }

    /// One independent retry after an empty transcript. Keep the ordinary
    /// speech gate on the mixed waveform, including for pure background noise.
    pub(crate) fn retry_mixed(&self, filter: &mut Filter, original: &[f32]) -> Result<String> {
        ensure!(original.len() <= MAX_SEC * RATE, "Turn too long");
        filter.reset()?;
        let (full, _) = filter.enhance(original)?;
        self.decode(&resample(&blend(original, &full), RATE, SR))
    }

    pub(crate) fn has_speech(&self, samples: &[f32]) -> Result<bool> {
        ensure!(samples.len() <= SR * MAX_SEC, "PTT exceeds {MAX_SEC}s");
        self.vad.reset();
        for part in samples.chunks(512) {
            let mut buf = [0.; 512];
            buf[..part.len()].copy_from_slice(part);
            self.vad.accept_waveform(&buf);
        }
        self.vad.flush();
        Ok(!self.vad.is_empty())
    }

    /// Decision-equivalent early-stop speech gate on raw 16 kHz audio.
    /// Returns `(admitted, windows_processed)`.
    pub(crate) fn has_speech_early_stop(&self, samples: &[f32]) -> Result<(bool, usize)> {
        ensure!(samples.len() <= SR * MAX_SEC, "PTT exceeds {MAX_SEC}s");
        self.vad.reset();
        let mut windows = 0usize;
        for part in samples.chunks(512) {
            let mut buf = [0.; 512];
            buf[..part.len()].copy_from_slice(part);
            self.vad.accept_waveform(&buf);
            windows += 1;
            if self.vad.detected() || !self.vad.is_empty() {
                return Ok((true, windows));
            }
        }
        self.vad.flush();
        Ok((!self.vad.is_empty(), windows))
    }

    /// Causal early-stop speech gate on `0.25 * (g*x) + 0.75 * filter(g*x)`.
    /// Bit-exact sample stream with full-utterance `enhance -> blend -> resample -> has_speech`,
    /// terminating at the first hop where Silero confirms speech.
    pub(crate) fn early_stop_mixed_gate(
        &self,
        filter: &mut Filter,
        original: &[f32],
    ) -> Result<(bool, usize)> {
        self.early_stop_mixed_gate_with_gain(filter, original, 1.0)
    }

    /// Floor-guarded gain-conditioned causal early-stop speech gate.
    /// Rejects thermal silence (`rms < 1e-4`) in 0 hops, otherwise lifts quiet signals
    /// into the denoiser's linear operating range inside the gate only.
    pub(crate) fn early_stop_conditioned_gate(
        &self,
        filter: &mut Filter,
        original: &[f32],
    ) -> Result<(bool, usize, f32)> {
        ensure!(original.len() <= MAX_SEC * RATE, "Turn too long");
        let Some(gain) = audio_core::gate_gain(original) else {
            return Ok((false, 0, 0.0));
        };
        let (admitted, hops) = self.early_stop_mixed_gate_with_gain(filter, original, gain)?;
        Ok((admitted, hops, gain))
    }

    pub(crate) fn early_stop_mixed_gate_with_gain(
        &self,
        filter: &mut Filter,
        original: &[f32],
        gain: f32,
    ) -> Result<(bool, usize)> {
        early_stop_mixed_gate_inner(&self.vad, 512, filter, original, gain)
    }

    pub(crate) fn recognize(&self, samples: &[f32]) -> Result<String> {
        Ok(self.recognize_detail(samples)?.text)
    }

    pub(crate) fn recognize_detail(&self, samples: &[f32]) -> Result<RecognitionDetail> {
        ensure!(samples.len() <= SR * MAX_SEC, "Input too long");
        // Gate complete turns, keeping pauses and weak syllables within them.
        let stream = self.asr.create_stream();
        if let Some(rate) = self.token_rate {
            stream.set_option("max_tokens_per_second", &rate.to_string());
        }
        stream.accept_waveform(SR as i32, samples);
        self.asr.decode(&stream);
        let result = stream.get_result().context("No ASR result")?;
        let text = result.text.trim().to_owned();
        let token_count = result.tokens.len();
        let mut lp: Vec<f64> = result
            .ys_log_probs
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .map(f64::from)
            .collect();
        let (mean_log_prob, min_log_prob, q20_log_prob) = if lp.is_empty() {
            (None, None, None)
        } else {
            let mean = lp.iter().sum::<f64>() / lp.len() as f64;
            lp.sort_by(f64::total_cmp);
            let min = lp[0];
            let q20 = lp[(lp.len() - 1) / 5];
            (Some(mean), Some(min), Some(q20))
        };
        Ok(RecognitionDetail {
            text,
            token_count,
            mean_log_prob,
            min_log_prob,
            q20_log_prob,
        })
    }
}
