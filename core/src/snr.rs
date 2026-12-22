//! Zero-allocation, gain-invariant causal utterance SNR estimator (`CausalSnrMeter`).
//!
//! Pure Rust, `#![forbid(unsafe_code)]`, zero external dependencies, zero heap allocations.
//! Accumulates 10 ms frame energies into a 64-bin fixed stack histogram (`-80..0 dBFS`,
//! `1.25 dB/bin`, 256 bytes) during capture. At utterance release, `p90 - p15` estimates
//! active-speech-to-background-noise SNR in `O(64)` time (~1 µs), invariant to overall
//! microphone gain and immune to isolated click spikes or zero-padded silence.

const HIST_BINS: usize = 64;
const MIN_DB: f32 = -80.0;
const BIN_WIDTH_DB: f32 = 1.25; // covers -80.0 .. 0.0 dBFS

#[derive(Debug, Clone)]
pub struct CausalSnrMeter {
    bins: [u32; HIST_BINS],
    total_frames: u32,
}

impl Default for CausalSnrMeter {
    fn default() -> Self {
        Self::new()
    }
}

impl CausalSnrMeter {
    pub const fn new() -> Self {
        Self {
            bins: [0; HIST_BINS],
            total_frames: 0,
        }
    }

    pub fn reset(&mut self) {
        self.bins = [0; HIST_BINS];
        self.total_frames = 0;
    }

    /// Push one causal audio frame (typically 10 ms: 480 samples @ 48 kHz or 160 @ 16 kHz).
    pub fn push_frame(&mut self, frame: &[f32]) {
        if frame.is_empty() {
            return;
        }
        let mut sum_sq = 0.0f64;
        for &s in frame {
            let v = f64::from(s);
            if v.is_finite() {
                sum_sq += v * v;
            }
        }
        let rms = (sum_sq / frame.len() as f64).sqrt();
        if rms < 1e-4 {
            // Skip pure digital silence / <-80 dBFS thermal floor.
            return;
        }
        let db = (20.0 * rms.log10()) as f32;
        let idx = (((db - MIN_DB) / BIN_WIDTH_DB).floor() as isize)
            .clamp(0, (HIST_BINS - 1) as isize) as usize;
        self.bins[idx] = self.bins[idx].saturating_add(1);
        self.total_frames = self.total_frames.saturating_add(1);
    }

    fn quantile_db(&self, q: f32) -> f32 {
        if self.total_frames == 0 {
            return MIN_DB;
        }
        let target = ((self.total_frames as f32 * q).ceil() as u32).clamp(1, self.total_frames);
        let mut acc = 0u32;
        for (i, &c) in self.bins.iter().enumerate() {
            acc = acc.saturating_add(c);
            if acc >= target {
                return MIN_DB + (i as f32 + 0.5) * BIN_WIDTH_DB;
            }
        }
        0.0
    }

    /// Gain-invariant SNR estimate in dB (`p90 - p15`), returning `None` if `< 8` active frames.
    pub fn estimate_snr_db(&self) -> Option<f32> {
        if self.total_frames < 8 {
            return None;
        }
        let hi = self.quantile_db(0.90);
        let lo = self.quantile_db(0.15);
        Some((hi - lo).max(0.0))
    }

    /// Convenience offline wrapper for 10 ms frame slicing at `sample_rate`.
    pub fn estimate_clip(samples: &[f32], sample_rate: usize) -> Option<f32> {
        let hop = (sample_rate / 100).max(1);
        let mut m = Self::new();
        for chunk in samples.chunks(hop) {
            if chunk.len() == hop {
                m.push_frame(chunk);
            }
        }
        m.estimate_snr_db()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_snr_meter_separates_clean_speech_from_noisy_and_is_gain_invariant() {
        // Synthetic intermittent speech (100 frames active at 0.20 RMS, 50 pause frames at 0.002 RMS -> ~40 dB)
        let mut clean = Vec::with_capacity(150 * 160);
        for f in 0..150 {
            let amp = if f % 3 == 0 { 0.002f32 } else { 0.20f32 };
            for i in 0..160 {
                let s = amp * ((i as f32 * 0.2).sin());
                clean.push(s);
            }
        }
        let snr_clean = CausalSnrMeter::estimate_clip(&clean, 16000).unwrap();
        assert!(snr_clean > 20.0, "expected high clean SNR, got {snr_clean}");

        // Gain invariance: scaling down by -20 dB (0.1x) keeps identical SNR estimate!
        let quiet: Vec<f32> = clean.iter().map(|&x| x * 0.1).collect();
        let snr_quiet = CausalSnrMeter::estimate_clip(&quiet, 16000).unwrap();
        assert!(
            (snr_clean - snr_quiet).abs() <= 2.5,
            "SNR not gain-invariant: clean={snr_clean} vs quiet={snr_quiet}"
        );

        // Heavy 0 dB stationary background noise floor (0.14 RMS everywhere -> pauses filled!)
        let noisy: Vec<f32> = clean
            .iter()
            .enumerate()
            .map(|(i, &x)| x + 0.14 * ((i as f32 * 1.73).sin()))
            .collect();
        let snr_noisy = CausalSnrMeter::estimate_clip(&noisy, 16000).unwrap();
        assert!(snr_noisy < 8.0, "expected low noisy SNR, got {snr_noisy}");
    }
}
