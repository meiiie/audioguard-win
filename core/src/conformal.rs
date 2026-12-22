//! Single-pass conformal anti-hallucination guards (Theorems 2–4).
//! Pure Rust, `#![forbid(unsafe_code)]`, zero external dependencies, fixed-stack DSP.

use crate::pcm;

const FFT_N: usize = 1024;
const HARM_WIN: usize = 480; // 30 ms at 16 kHz
const HARM_HOP: usize = 240; // 15 ms at 16 kHz
const LAG_MIN: usize = 32; // 500 Hz at 16 kHz
const LAG_MAX: usize = 213; // ~75 Hz at 16 kHz

/// In-place radix-2 Cooley-Tukey forward FFT of length `FFT_N = 1024` (stack-only).
fn fft_1024(re: &mut [f32; FFT_N], im: &mut [f32; FFT_N]) {
    let mut j = 0usize;
    for i in 1..FFT_N {
        let mut bit = FFT_N >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= FFT_N {
        let half = len >> 1;
        let angle = -std::f32::consts::TAU / len as f32;
        let (w_sin, w_cos) = angle.sin_cos();
        let mut start = 0usize;
        while start < FFT_N {
            let (mut wr, mut wi) = (1.0f32, 0.0f32);
            for k in 0..half {
                let u = start + k;
                let v = u + half;
                let tr = re[v] * wr - im[v] * wi;
                let ti = re[v] * wi + im[v] * wr;
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
                let nwr = wr * w_cos - wi * w_sin;
                wi = wr * w_sin + wi * w_cos;
                wr = nwr;
            }
            start += len;
        }
        len <<= 1;
    }
}

/// Unsupervised pure-DSP pitch-band harmonicity in `[0, 1]` (75–500 Hz, 30 ms frames at 16 kHz).
/// Bit-consistent with `tools/phase16_spg_existing.py::acoustic_harmonicity`, using zero heap
/// allocations via stack-allocated 1024-point FFT autocorrelation.
pub fn acoustic_harmonicity_16k(audio_16k: &[f32]) -> f64 {
    if audio_16k.len() < HARM_WIN {
        return 0.0;
    }
    let mut re = [0.0f32; FFT_N];
    let mut im = [0.0f32; FFT_N];
    let mut max_h = 0.0f64;
    let mut start = 0usize;
    while start + HARM_WIN <= audio_16k.len() {
        let frame = &audio_16k[start..start + HARM_WIN];
        let mean = frame.iter().map(|&s| f64::from(pcm(s))).sum::<f64>() / HARM_WIN as f64;
        let mut energy = 0.0f64;
        re.fill(0.0);
        im.fill(0.0);
        for (i, &s) in frame.iter().enumerate() {
            let v = (f64::from(pcm(s)) - mean) as f32;
            re[i] = v;
            energy += f64::from(v) * f64::from(v);
        }
        if energy >= 1e-8 {
            fft_1024(&mut re, &mut im);
            for k in 0..FFT_N {
                re[k] = re[k] * re[k] + im[k] * im[k];
                im[k] = 0.0;
            }
            // Power spectrum is real & even, so IFFT(P)[n] = Re(FFT(P)[n]) / N.
            fft_1024(&mut re, &mut im);
            let r0 = f64::from(re[0]) / FFT_N as f64;
            if r0 > 0.0 {
                let mut peak = f64::NEG_INFINITY;
                for &val in &re[LAG_MIN..=LAG_MAX] {
                    let ac = f64::from(val) / FFT_N as f64;
                    if ac > peak {
                        peak = ac;
                    }
                }
                let h = peak / (r0 + 1e-12);
                if h.is_finite() && h > max_h {
                    max_h = h;
                }
            }
        }
        start += HARM_HOP;
    }
    max_h.clamp(0.0, 1.0)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuardVerdict {
    pub accepted: bool,
    pub score: f64,
    pub threshold: f64,
    pub harmonicity: f64,
    pub stratum: &'static str,
}

/// Zero-extra-decode Acoustic-Stratified Mondrian Conformal Risk Control (`AM-CRC`, Theorem 3)
/// over single-pass ASR token posterior confidence (`exp(mean_log_prob)`).
#[derive(Debug, Clone, Copy)]
pub struct ConformalPostGuard {
    pub harm_median: f64,
    pub tau_non_harmonic: f64,
    pub tau_harmonic: f64,
}

impl ConformalPostGuard {
    /// Frozen Phase 16 calibration for `Zipformer-Vi` (`cal_esc50`, `m = 100`, `alpha = 0.05`;
    /// never calibrated on held-out test labels).
    pub const fn zipformer_vi() -> Self {
        Self {
            harm_median: 0.840_395_271_778_106_7,
            tau_non_harmonic: 0.245_204_194_865_380_36,
            tau_harmonic: 0.698_020_363_946_813_9,
        }
    }

    /// Evaluate single-pass conformal acceptance without any extra ASR decode.
    /// Providers that do not report `mean_log_prob` pass through safely.
    pub fn verify(
        &self,
        audio_16k: &[f32],
        text: &str,
        mean_log_prob: Option<f64>,
    ) -> GuardVerdict {
        if text.trim().is_empty() {
            return GuardVerdict {
                accepted: false,
                score: 0.0,
                threshold: self.tau_non_harmonic,
                harmonicity: 0.0,
                stratum: "empty",
            };
        }
        let Some(lp) = mean_log_prob.filter(|v| v.is_finite()) else {
            return GuardVerdict {
                accepted: true,
                score: 1.0,
                threshold: 0.0,
                harmonicity: 0.0,
                stratum: "unscored",
            };
        };
        let score = lp.exp();
        let harmonicity = acoustic_harmonicity_16k(audio_16k);
        let (threshold, stratum) = if harmonicity >= self.harm_median {
            (self.tau_harmonic, "harmonic")
        } else {
            (self.tau_non_harmonic, "non_harmonic")
        };
        GuardVerdict {
            accepted: score > threshold,
            score,
            threshold,
            harmonicity,
            stratum,
        }
    }
}

/// Convert ALL-CAPS dictation strings (such as Zipformer-Vi's uppercase vocabulary) into
/// natural Unicode sentence case ("EM ĐÃ CÓ..." -> "Em đã có..."). Strings that already
/// contain lowercase letters (such as Cohere Transcribe 2.0 Nano or Moonshine-v2) are
/// returned unchanged so proper nouns and punctuation stay intact.
pub fn format_dictation_text(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let has_alpha = trimmed.chars().any(char::is_alphabetic);
    let has_lower = trimmed.chars().any(char::is_lowercase);
    if !has_alpha || has_lower {
        return trimmed.to_owned();
    }
    let mut out = String::with_capacity(trimmed.len());
    let mut seen_alpha = false;
    for ch in trimmed.chars() {
        if !seen_alpha && ch.is_alphabetic() {
            seen_alpha = true;
            for c in ch.to_uppercase() {
                out.push(c);
            }
        } else {
            for c in ch.to_lowercase() {
                out.push(c);
            }
        }
    }
    out
}

/// Non-exchangeable Online Adaptive Conformal Risk Control (`Online-ACI`, Theorem 4)
/// over a fixed-capacity sliding ring of `100` recent non-speech observations (`0` heap allocs).
#[derive(Debug, Clone)]
pub struct OnlineAciTracker {
    alpha_target: f64,
    alpha_t: f64,
    eta: f64,
    ring: [f64; 100],
    len: usize,
    head: usize,
}

/// Frozen `cal_esc50` positive `CDMV-Post` scores (`m = 100`, 71 gated at `-1e9`, 29 positive;
/// never touches held-out test labels). Rank 96 recovers exact `tau = 0.422874`.
const ZIPFORMER_CAL_POSITIVE: [f64; 29] = [
    0.026448, 0.028251, 0.031556, 0.047396, 0.049642, 0.052687, 0.054245, 0.066294, 0.084795,
    0.099995, 0.104885, 0.110084, 0.162414, 0.187296, 0.190932, 0.192443, 0.203443, 0.204709,
    0.236519, 0.245204, 0.351720, 0.352255, 0.382276, 0.388739, 0.422874, 0.568089, 0.631985,
    0.698020, 0.772496,
];

impl OnlineAciTracker {
    /// Frozen Phase 16 calibration seed for live `Zipformer-Vi` sessions (`alpha=0.05, eta=0.05`).
    pub fn zipformer_vi() -> Self {
        let mut init = [-1e9f64; 100];
        init[71..].copy_from_slice(&ZIPFORMER_CAL_POSITIVE);
        Self::new(0.05, 0.05, &init)
    }

    pub fn new(alpha_target: f64, eta: f64, initial_scores: &[f64]) -> Self {
        let mut tracker = Self {
            alpha_target: alpha_target.clamp(0.001, 0.5),
            alpha_t: alpha_target.clamp(0.001, 0.5),
            eta: eta.clamp(0.001, 0.5),
            ring: [f64::NEG_INFINITY; 100],
            len: 0,
            head: 0,
        };
        for &s in initial_scores {
            tracker.push(s);
        }
        tracker
    }

    fn push(&mut self, score: f64) {
        self.ring[self.head] = score;
        self.head = (self.head + 1) % self.ring.len();
        if self.len < self.ring.len() {
            self.len += 1;
        }
    }

    pub fn alpha(&self) -> f64 {
        self.alpha_t
    }

    /// Current split-conformal quantile over the sliding window at level `alpha_t`.
    pub fn threshold(&self) -> f64 {
        let eff = self.alpha_t.clamp(0.0, 1.0);
        if eff <= 0.0 || self.len == 0 {
            return f64::INFINITY;
        }
        let mut sorted = [0.0f64; 100];
        sorted[..self.len].copy_from_slice(&self.ring[..self.len]);
        sorted[..self.len].sort_by(f64::total_cmp);
        let rank = ((self.len as f64 + 1.0) * (1.0 - eff)).ceil() as usize;
        if rank > self.len {
            return f64::INFINITY;
        }
        sorted[rank.saturating_sub(1)]
    }

    /// Observe one unlabeled non-speech step (`score` if emitted, `-1e9` if silent/gated).
    /// Returns `true` if the non-speech observation exceeded the adaptive threshold (an error).
    pub fn observe_non_speech(&mut self, score: f64) -> bool {
        let tau = self.threshold();
        let err = score > tau;
        self.alpha_t = (self.alpha_t + self.eta * (self.alpha_target - f64::from(err)))
            .clamp(-self.eta, 1.0 + self.eta);
        self.push(score);
        err
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harmonicity_separates_periodic_tone_from_white_noise() {
        // 200 Hz (period 80) over 480-sample window has exact biased autocorrelation (480-80)/480 = 5/6.
        let tone200: Vec<f32> = (0..4800)
            .map(|i| 0.4 * (std::f32::consts::TAU * 200.0 * i as f32 / 16_000.0).sin())
            .collect();
        let h200 = acoustic_harmonicity_16k(&tone200);
        assert!((h200 - 5.0 / 6.0).abs() < 1e-4, "expected 5/6, got {h200}");

        // 400 Hz (period 40) gives 440/480 = 11/12 > 0.91.
        let tone400: Vec<f32> = (0..4800)
            .map(|i| 0.4 * (std::f32::consts::TAU * 400.0 * i as f32 / 16_000.0).sin())
            .collect();
        let h400 = acoustic_harmonicity_16k(&tone400);
        assert!(
            (h400 - 11.0 / 12.0).abs() < 1e-4,
            "expected 11/12, got {h400}"
        );

        let mut seed = 42u32;
        let noise: Vec<f32> = (0..4800)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                0.2 * (seed as i32 as f32 / i32::MAX as f32)
            })
            .collect();
        let h_noise = acoustic_harmonicity_16k(&noise);
        assert!(
            h_noise < 0.35,
            "expected low harmonicity for white noise, got {h_noise}"
        );
        assert_eq!(acoustic_harmonicity_16k(&[0.0; 4800]), 0.0);
        assert_eq!(acoustic_harmonicity_16k(&tone200[..100]), 0.0);
    }

    #[test]
    fn conformal_guard_applies_stratum_thresholds_and_passes_unscored_models() {
        let guard = ConformalPostGuard::zipformer_vi();
        let tone: Vec<f32> = (0..4800)
            .map(|i| 0.3 * (std::f32::consts::TAU * 400.0 * i as f32 / 16_000.0).sin())
            .collect();
        // Low-confidence vocal distractor (score ~0.55 < tau_harmonic 0.698) is rejected.
        let v_rej = guard.verify(&tone, "à", Some(0.55f64.ln()));
        assert!(!v_rej.accepted && v_rej.stratum == "harmonic");
        // High-confidence speech (score ~0.88 > tau_harmonic 0.698) is accepted.
        let v_ok = guard.verify(&tone, "xin chào", Some(0.88f64.ln()));
        assert!(v_ok.accepted && v_ok.stratum == "harmonic");
        // Non-posterior models pass through untouched.
        let v_unscored = guard.verify(&tone, "hello", None);
        assert!(v_unscored.accepted && v_unscored.stratum == "unscored");
        // Empty text is always rejected.
        assert!(!guard.verify(&tone, "   ", Some(0.99f64.ln())).accepted);
    }

    #[test]
    fn online_aci_tightens_under_ood_shift_and_bounds_cumulative_risk() {
        let init = [0.1f64; 50];
        let mut aci = OnlineAciTracker::new(0.05, 0.05, &init);
        let mut errs = 0usize;
        // Sudden persistent OOD shift to 0.90 scores: Online-ACI must tighten and cap errors.
        for _ in 0..200 {
            if aci.observe_non_speech(0.90) {
                errs += 1;
            }
        }
        assert!(
            errs <= 16,
            "expected Online-ACI error rate near 5% on 200-step OOD shift, got {errs}/200"
        );
        let seeded = OnlineAciTracker::zipformer_vi();
        assert!((seeded.threshold() - 0.422_874).abs() < 1e-6);
    }

    #[test]
    fn format_dictation_text_converts_all_caps_and_preserves_mixed_case() {
        assert_eq!(
            format_dictation_text("EM ĐÃ CÓ VẾT THƯƠNG BAO NGƯỜI"),
            "Em đã có vết thương bao người"
        );
        assert_eq!(format_dictation_text("ALO"), "Alo");
        assert_eq!(
            format_dictation_text("Những điếu thuốc trên chiếc sofa bọc vải."),
            "Những điếu thuốc trên chiếc sofa bọc vải."
        );
        assert_eq!(format_dictation_text("   "), "");
    }
}
