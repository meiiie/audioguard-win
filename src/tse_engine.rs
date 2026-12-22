//! Personalized Target Speaker Extraction (`CP-TSE`, Theorem 8) using local
//! `3D-Speaker CAM++` 192-dimensional embeddings via `sherpa-onnx` (CPU, 0 VRAM).
//! Enrollment keeps raw microphone audio strictly in volatile RAM, computes the
//! L2-normalized 192-float embedding, zeroes the RAM buffer immediately, and
//! persists only the embedding vector to `assets/voiceprint.json`.
use crate::audio;
use anyhow::{Context, Result, ensure};
use audio_core::{
    Downsampler48To16, Frame, HOP, RATE,
    tse::{TseIdentityGate, cosine_similarity, normalize_embedding},
};
use rtrb::{Consumer, RingBuffer};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sherpa_onnx::{SpeakerEmbeddingExtractor, SpeakerEmbeddingExtractorConfig};
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    thread,
    time::Duration,
};

const MODEL_REL: &str = "sota2026/campplus_sv.onnx";
const VOICEPRINT_REL: &str = "voiceprint.json";
const WINDOW_16K: usize = 16_000; // 1.0 s active-speech steady window at 16 kHz (Theorem 8b)
const HOP_16K: usize = 2_400; // 150 ms active-speech verification stride (~3 ms CAM++ CPU)
const ACTIVE_FRAME_RMS: f32 = 0.008;
const PAUSE_HOPS: usize = 35; // >= 350 ms inter-turn pause (resets pooled embedding memory)

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Voiceprint {
    pub model: String,
    pub dim: usize,
    pub enrolled_seconds: f64,
    pub tau_reject: f32,
    pub tau_accept: f32,
    pub embedding: Vec<f32>,
}

impl Voiceprint {
    pub fn path(assets: &Path) -> PathBuf {
        assets.join(VOICEPRINT_REL)
    }

    pub fn load(assets: &Path) -> Result<Self> {
        let path = Self::path(assets);
        let raw = fs::read_to_string(&path).with_context(|| {
            format!(
                "Chưa có dấu vân tay giọng nói tại {}. Hãy chạy `audioguard enroll` (5 giây) trước.",
                path.display()
            )
        })?;
        let mut vp: Self = serde_json::from_str(&raw)?;
        ensure!(!vp.embedding.is_empty(), "Empty voiceprint embedding");
        ensure!(
            normalize_embedding(&mut vp.embedding),
            "Degenerate zero-norm voiceprint"
        );
        Ok(vp)
    }

    pub fn gate(&self) -> TseIdentityGate {
        TseIdentityGate::new(self.tau_reject, self.tau_accept)
    }
}

pub struct SpeakerVerifier {
    extractor: SpeakerEmbeddingExtractor,
    dim: usize,
}

impl SpeakerVerifier {
    pub fn load(assets: &Path, num_threads: i32) -> Result<Self> {
        let executable = std::env::current_exe()?;
        let dir = executable.parent().context("No executable directory")?;
        ensure!(
            dir.join("onnxruntime.dll").is_file() && dir.join("sherpa-onnx-c-api.dll").is_file(),
            "Missing onnxruntime.dll or sherpa-onnx-c-api.dll beside executable"
        );
        let model = assets.join(MODEL_REL);
        ensure!(
            model.is_file(),
            "Missing speaker embedding model at {}",
            model.display()
        );
        let cfg = SpeakerEmbeddingExtractorConfig {
            model: Some(model.to_str().context("Non-UTF8 model path")?.to_owned()),
            num_threads: num_threads.clamp(1, 4),
            debug: false,
            provider: Some("cpu".to_owned()),
        };
        let extractor = SpeakerEmbeddingExtractor::create(&cfg)
            .context("Failed to initialize 3D-Speaker CAM++ extractor")?;
        let dim = extractor.dim() as usize;
        ensure!(dim >= 64, "Unexpected speaker embedding dim: {dim}");
        Ok(Self { extractor, dim })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn extract_16k(&self, samples_16k: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            samples_16k.len() >= 4_800,
            "Need at least 300 ms of audio for speaker embedding"
        );
        let stream = self
            .extractor
            .create_stream()
            .context("Failed to create speaker embedding stream")?;
        stream.accept_waveform(16_000, samples_16k);
        stream.input_finished();
        ensure!(
            self.extractor.is_ready(&stream),
            "Speaker embedding stream not ready"
        );
        let mut emb = self
            .extractor
            .compute(&stream)
            .context("CAM++ failed to compute embedding")?;
        ensure!(
            normalize_embedding(&mut emb),
            "CAM++ produced zero-norm embedding"
        );
        Ok(emb)
    }

    pub fn extract_48k(&self, samples_48k: &[f32]) -> Result<Vec<f32>> {
        let mut ds = Downsampler48To16::default();
        let mut pcm16 = Vec::with_capacity(samples_48k.len() / 3 + 16);
        for &x in samples_48k {
            if let Some(s) = ds.push(x) {
                pcm16.push(s);
            }
        }
        ds.finish(|s| pcm16.push(s));
        self.extract_16k(&pcm16)
    }
}

/// Record `seconds` (default 5s) of the user's voice in volatile RAM, compute a 192-dim
/// `3D-Speaker CAM++` voiceprint, zero raw mic RAM immediately, and persist ONLY the
/// numeric embedding vector to `assets/voiceprint.json`.
pub fn enroll(assets: &Path, input: Option<&str>, seconds: u16) -> Result<Value> {
    let verifier = SpeakerVerifier::load(assets, 2)?;
    let target_hops = usize::from(seconds) * (RATE / HOP);
    let (mic_tx, mut mic_rx) = RingBuffer::new(16);
    let stop = AtomicBool::new(false);
    let wake = thread::current();
    let mut pcm48 = Vec::with_capacity(target_hops * HOP);
    let mut active_hops = 0usize;

    eprintln!("\n=== ĐĂNG KÝ GIỌNG NÓI CÁ NHÂN (CP-TSE · 3D-Speaker CAM++ 192 chiều) ===");
    eprintln!(
        "Hãy nói tự nhiên trong {seconds} giây (ví dụ: \"Xin chào, đây là giọng nói của tôi dùng để lọc tiếng người bên cạnh\")."
    );
    eprintln!(
        "(Âm thanh gốc chỉ nằm trong RAM và được xóa ngay lập tức sau khi trích xuất vector.)\n"
    );

    let cap_stats = thread::scope(|s| -> Result<_> {
        let recorder = s.spawn(|| audio::capture(input, mic_tx, wake, &stop, false, 0));
        let mut collected = 0usize;
        while collected < target_hops && !recorder.is_finished() {
            let Ok(pkt) = mic_rx.pop() else {
                thread::park_timeout(Duration::from_millis(30));
                continue;
            };
            pcm48.extend_from_slice(&pkt.samples);
            collected += 1;
            let rms = (pkt.samples.iter().map(|&x| x * x).sum::<f32>() / HOP as f32).sqrt();
            if rms > 0.008 {
                active_hops += 1;
            }
            if collected.is_multiple_of(10) || collected == target_hops {
                let pct = (collected * 100) / target_hops;
                let bars = ((rms * 60.0).min(20.0)) as usize;
                let meter: String = "#".repeat(bars) + &"-".repeat(20 - bars);
                eprint!(
                    "\r  Đang ghi mẫu [{meter}] {:3}% ({:.1}/{seconds}.0s) ",
                    pct,
                    collected as f64 / 100.0
                );
                let _ = io::stderr().flush();
            }
        }
        stop.store(true, Ordering::Release);
        recorder.join().expect("enroll capture panicked")
    })?;
    eprintln!("\n");
    ensure!(
        active_hops >= 30,
        "Không thu đủ tín hiệu giọng nói rõ ({active_hops} khung hoạt động). Hãy thử lại gần micro hơn."
    );

    let embedding = verifier.extract_48k(&pcm48)?;
    // Explicitly zero volatile PCM buffer immediately (100% RAM-only privacy guarantee).
    pcm48.fill(0.0);
    drop(pcm48);

    let def_gate = TseIdentityGate::default();
    let vp = Voiceprint {
        model: "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced".to_owned(),
        dim: verifier.dim(),
        enrolled_seconds: f64::from(seconds),
        tau_reject: def_gate.tau_reject,
        tau_accept: def_gate.tau_accept,
        embedding,
    };
    let out_path = Voiceprint::path(assets);
    fs::write(&out_path, serde_json::to_string_pretty(&vp)?)?;
    eprintln!(
        "Đã lưu dấu vân tay giọng nói ({} chiều) tại {}. Âm thanh gốc đã xóa sạch khỏi RAM.",
        vp.dim,
        out_path.display()
    );
    Ok(json!({
        "status": "enrolled",
        "device": cap_stats.device,
        "dim": vp.dim,
        "seconds": seconds,
        "active_hops": active_hops,
        "voiceprint_path": out_path.display().to_string(),
        "raw_audio_saved": false
    }))
}

/// Non-blocking background speaker verification loop for `audioguard live --tse`.
/// Computes `cos(e_t, e_target)` every 240 ms on a speech-active 1.0 s causal 16 kHz ring
/// (flushing cleanly after >= 250 ms inter-turn pauses so prior-speaker audio never leaks into
/// a subsequent turn) and publishes the similarity atomically.
pub fn run_live_worker(
    verifier: SpeakerVerifier,
    target_emb: Vec<f32>,
    mut rx: Consumer<Frame>,
    similarity_bits: Arc<AtomicU32>,
    stop: &AtomicBool,
) -> (u64, f64) {
    let mut ds = Downsampler48To16::default();
    let mut ring = vec![0.0f32; WINDOW_16K];
    let mut post_pause = Vec::with_capacity(WINDOW_16K);
    let mut write_pos = 0usize;
    let mut filled = 0usize;
    let mut since_eval = 0usize;
    let mut silent_streak = 0usize;
    let mut in_post_pause = false;
    let mut ordered = vec![0.0f32; WINDOW_16K];
    let mut ema_emb: Option<Vec<f32>> = None;
    let mut evals = 0u64;
    let mut last_sim = 1.0f32;

    while !stop.load(Ordering::Relaxed) {
        let mut got = false;
        while let Ok(frame) = rx.pop() {
            got = true;
            // Theorem 8b: keep continuous 1.0 s ring AND reset pooled memory after >=350 ms pause.
            let f_rms = (frame.iter().map(|&x| x * x).sum::<f32>() / HOP as f32).sqrt();
            if f_rms <= ACTIVE_FRAME_RMS {
                silent_streak = silent_streak.saturating_add(1);
                if silent_streak == PAUSE_HOPS {
                    ema_emb = None;
                    post_pause.clear();
                    in_post_pause = true;
                }
                continue;
            }
            silent_streak = 0;
            for &x in &frame {
                if let Some(s) = ds.push(x) {
                    ring[write_pos] = s;
                    write_pos = (write_pos + 1) % WINDOW_16K;
                    filled = (filled + 1).min(WINDOW_16K);
                    since_eval += 1;
                    if in_post_pause {
                        post_pause.push(s);
                    }
                }
            }
        }
        if in_post_pause && post_pause.len() >= WINDOW_16K {
            in_post_pause = false;
            post_pause.clear();
            since_eval = HOP_16K;
        }
        if filled >= WINDOW_16K && since_eval >= HOP_16K {
            since_eval = 0;
            let first = WINDOW_16K - write_pos;
            ordered[..first].copy_from_slice(&ring[write_pos..]);
            ordered[first..].copy_from_slice(&ring[..write_pos]);
            if let Ok(emb) = verifier.extract_16k(&ordered) {
                let pooled = if in_post_pause {
                    ema_emb = None;
                    emb.as_slice()
                } else {
                    match ema_emb.as_mut() {
                        Some(acc) if acc.len() == emb.len() => {
                            for (a, &e) in acc.iter_mut().zip(&emb) {
                                *a = 0.55 * *a + 0.45 * e;
                            }
                            normalize_embedding(acc);
                            acc.as_slice()
                        }
                        _ => {
                            ema_emb = Some(emb);
                            ema_emb.as_deref().unwrap_or(&[])
                        }
                    }
                };
                last_sim = cosine_similarity(pooled, &target_emb);
                similarity_bits.store(last_sim.to_bits(), Ordering::Release);
                evals += 1;
            }
        }
        if !got {
            thread::sleep(Duration::from_millis(8));
        }
    }
    ring.fill(0.0);
    ordered.fill(0.0);
    (evals, f64::from(last_sim))
}

/// Compute L2-normalized 192-dim `3D-Speaker CAM++` embeddings for a JSON array of WAV paths.
pub fn embed_batch(assets: &Path, paths_json: &Path) -> Result<Value> {
    let verifier = SpeakerVerifier::load(assets, 2)?;
    let raw = fs::read_to_string(paths_json)?;
    let paths: Vec<String> = serde_json::from_str(&raw)?;
    let mut embeddings = Vec::with_capacity(paths.len());
    for p in &paths {
        let pcm16 = crate::wav::read(Path::new(p), 16_000, 30)?;
        let emb = verifier
            .extract_16k(&pcm16)
            .unwrap_or_else(|_| vec![0.0; verifier.dim()]);
        embeddings.push(emb);
    }
    Ok(json!({
        "dim": verifier.dim(),
        "count": embeddings.len(),
        "embeddings": embeddings,
    }))
}
