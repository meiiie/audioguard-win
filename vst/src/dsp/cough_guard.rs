//! Zero-allocation, zero-extra-FFT, 0 ms lookahead causal `TransientGuard v2`
//! (Cough, Sneeze & Explosive Impulse Suppressor).
//!
//! Operates directly on DeepFilterNet3-LL's already-computed 960-pt STFT spectrum (`50 Hz/bin`)
//! plus a trailing 960-sample PCM window and slow energy/magnitude trackers to suppress:
//! 1. Explosive chest-blast coughs & throat clears (Branch A)
//! 2. High-energy broadband sneezes & air-blasts via Spectral Flux + Onset Delta + Crest Factor
//!    with voiced speech context veto (Branch B)
//!    while preserving voiced speech/singing and normal high-frequency fricatives (`/s, sh, f/`).

#![forbid(unsafe_code)]

use audio_core::{Frame, HOP};
use df::Complex32 as C;

const SPEC_BINS: usize = HOP + 1;
const FLAT_LO: usize = 6; // 300 Hz
const FLAT_HI: usize = 120; // 6000 Hz
const FLAT_N: usize = FLAT_HI - FLAT_LO;
const ATT_GAIN: f32 = 0.035; // -29 dB peak suppression on confirmed explosive cough/sneeze

#[derive(Debug, Clone, Copy)]
struct FrameMetrics {
    db: f32,
    crest: f32,
    best_r: f32,
    flat: f32,
    chest_ratio: f32,
    mid_ratio: f32,
    hi_ratio: f32,
    flux_ratio: f32,
}

pub struct CoughGuard {
    prev_hop: Frame,
    prev_mag: [f32; FLAT_N],
    env_db: f32,
    voiced_ttl: u8,
    aper_streak: u8,
    cough_hold: u8,
    gain: f32,
}

impl Default for CoughGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl CoughGuard {
    pub fn new() -> Self {
        Self {
            prev_hop: [0.0; HOP],
            prev_mag: [0.0; FLAT_N],
            env_db: -55.0,
            voiced_ttl: 0,
            aper_streak: 0,
            cough_hold: 0,
            gain: 1.0,
        }
    }

    pub fn reset(&mut self) {
        self.prev_hop.fill(0.0);
        self.prev_mag.fill(0.0);
        self.env_db = -55.0;
        self.voiced_ttl = 0;
        self.aper_streak = 0;
        self.cough_hold = 0;
        self.gain = 1.0;
    }

    fn compute_periodicity(&mut self, input: &Frame, db: f32) -> f32 {
        let mut dec = [0.0f32; HOP];
        let mut mean = 0.0f32;
        for i in 0..(HOP / 2) {
            let a = self.prev_hop[i * 2];
            let b = input[i * 2];
            dec[i] = a;
            dec[i + HOP / 2] = b;
            mean += a + b;
        }
        mean /= HOP as f32;
        let mut ed = 1e-12f32;
        for v in &mut dec {
            *v -= mean;
            ed += *v * *v;
        }
        self.prev_hop = *input;
        if db <= -46.0 {
            return 0.0;
        }
        let mut best_r = 0.0f32;
        let mut lag = 54usize;
        while lag < 300 {
            let mut dot = 0.0f32;
            let n = HOP - lag;
            let mut i = 0usize;
            while i < n {
                dot += dec[i] * dec[i + lag];
                i += 1;
            }
            best_r = best_r.max(dot / ed);
            lag += 2;
        }
        best_r
    }

    fn extract_metrics(&mut self, input: &Frame, enhanced: &[C; SPEC_BINS]) -> FrameMetrics {
        let mut sum_sq = 0.0f32;
        let mut peak = 0.0f32;
        for &s in input {
            sum_sq += s * s;
            peak = peak.max(s.abs());
        }
        let rms = (sum_sq / HOP as f32).sqrt();
        let db = 20.0 * (rms + 1e-12).log10();
        let crest = peak / (rms + 1e-9);
        let best_r = self.compute_periodicity(input, db);

        let mut log_sum = 0.0f32;
        let mut lin_sum = 0.0f32;
        let mut pos_flux = 0.0f32;
        for (i, c) in enhanced[FLAT_LO..FLAT_HI].iter().enumerate() {
            let p = c.re * c.re + c.im * c.im + 1e-12;
            let mag = p.sqrt();
            let diff = (mag - self.prev_mag[i]).max(0.0);
            pos_flux += diff * diff;
            self.prev_mag[i] = mag;
            log_sum += p.ln();
            lin_sum += p;
        }
        let n_flat = FLAT_N as f32;
        let flat = (log_sum / n_flat).exp() / (lin_sum / n_flat);
        let flux_ratio = pos_flux / (lin_sum + 1e-12);

        let band_energy = |lo: usize, hi: usize| -> f32 {
            enhanced[lo..hi]
                .iter()
                .map(|c| c.re * c.re + c.im * c.im)
                .sum()
        };
        let e_chest = band_energy(2, 25);
        let e_mid = band_energy(25, 80);
        let e_hi = band_energy(80, 120);
        let e_tot = e_chest + e_mid + e_hi + 1e-12;

        FrameMetrics {
            db,
            crest,
            best_r,
            flat,
            chest_ratio: e_chest / e_tot,
            mid_ratio: e_mid / e_tot,
            hi_ratio: e_hi / e_tot,
            flux_ratio,
        }
    }

    /// Analyze the current 10 ms hop & already-computed 481-bin spectrum in-place.
    /// Returns `(applied_gain, gate_active)` where `applied_gain` is in `[ATT_GAIN, 1.0]`.
    pub fn process_frame(&mut self, input: &Frame, enhanced: &mut [C; SPEC_BINS]) -> (f32, bool) {
        let m = self.extract_metrics(input, enhanced);
        let onset_db = m.db - self.env_db;
        // Slow asymmetric background energy tracker (~160 ms rise, ~260 ms fall)
        let env_alpha = if m.db > self.env_db { 0.06 } else { 0.038 };
        self.env_db += (m.db - self.env_db) * env_alpha;

        // 1. Voiced speech/singing protection (high periodicity + tonal spectrum)
        let is_clean_voiced = m.db > -44.0 && m.best_r >= 0.48 && m.flat < 0.018;
        if is_clean_voiced && self.cough_hold == 0 {
            self.voiced_ttl = 20; // 200 ms speech context guard
            self.aper_streak = 0;
        } else if self.voiced_ttl > 0 {
            self.voiced_ttl -= 1;
        }

        // 2. Branch A — Explosive chest-blast cough / throat clear
        let has_chest_blast = m.chest_ratio >= 0.22 && m.mid_ratio >= 0.12;
        let is_hard_cough = m.db > -25.0 && m.best_r < 0.41 && m.flat >= 0.052 && has_chest_blast;
        let is_cough_turb = m.db > -33.0 && m.best_r < 0.40 && m.flat >= 0.036 && has_chest_blast;

        // 3. Branch B — Broadband sneeze / high-energy air blast (requires strong mid+hi spread
        //    AND sharp transient onset/flux/crest so normal high-freq /s, sh, f/ never triggers)
        let is_broadband_sneeze_shape =
            m.mid_ratio >= 0.22 && (m.mid_ratio + m.hi_ratio) >= 0.52 && m.flat >= 0.058;
        let has_transient_shock = onset_db >= 7.5 || m.flux_ratio >= 0.42 || m.crest >= 4.2;
        let is_sneeze_blast = m.db > -29.0
            && m.best_r < 0.36
            && is_broadband_sneeze_shape
            && (has_transient_shock || m.flat >= 0.095);

        if is_cough_turb || is_hard_cough || is_sneeze_blast {
            self.aper_streak = self.aper_streak.saturating_add(1);
        } else if self.aper_streak > 0 {
            self.aper_streak -= 1;
        }

        let quiet_ctx_trigger = self.voiced_ttl == 0
            && (self.aper_streak >= 2
                || (is_hard_cough && m.flat >= 0.090)
                || (is_sneeze_blast && m.db > -23.0 && has_transient_shock));
        let mid_speech_override =
            (self.aper_streak >= 4 && m.flat >= 0.065 && m.db > -24.0 && has_chest_blast)
                || (self.aper_streak >= 4
                    && is_sneeze_blast
                    && m.db > -20.0
                    && m.flat >= 0.085
                    && m.mid_ratio >= 0.28);

        if quiet_ctx_trigger || mid_speech_override {
            self.cough_hold = 24; // 240 ms hold covers expulsive blast + turbulent tail
        } else if self.cough_hold > 0 {
            self.cough_hold -= 1;
        }

        let target = if self.cough_hold > 0 { ATT_GAIN } else { 1.0 };
        if target < self.gain {
            self.gain = target;
        } else {
            self.gain = (self.gain + 0.18).min(1.0);
        }

        let active = self.gain < 0.95;
        if self.gain < 0.999 {
            for c in enhanced.iter_mut() {
                *c *= self.gain;
            }
        }
        (self.gain, active)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn harmonic_voiced_speech_stays_untouched() {
        let mut guard = CoughGuard::new();
        let mut spec = [C::default(); SPEC_BINS];
        spec[4] = C::new(10.0, 0.0);
        spec[7] = C::new(6.0, 0.0);
        spec[11] = C::new(3.0, 0.0);
        spec[14] = C::new(1.5, 0.0);
        for h in 0..25usize {
            let fr: Frame = std::array::from_fn(|i| {
                let t = (h * HOP + i) as f32 / 48_000.0;
                0.22 * (TAU * 180.0 * t).sin() + 0.10 * (TAU * 360.0 * t).sin()
            });
            let mut s = spec;
            let (g, active) = guard.process_frame(&fr, &mut s);
            assert!(
                !active && (g - 1.0).abs() < 1e-6,
                "voiced harmonic hop {h} must not be attenuated, got {g}"
            );
        }
    }

    #[test]
    fn explosive_broadband_cough_and_sneeze_trigger_suppression() {
        for (chest_mag, mid_mag, hi_mag, label) in
            [(1.8f32, 1.0f32, 0.6f32, "cough"), (0.4, 1.4, 1.2, "sneeze")]
        {
            let mut guard = CoughGuard::new();
            let mut rng: u32 = 0x1234_5678;
            let mut min_gain = 1.0f32;
            for _ in 0..10 {
                let fr: Frame = std::array::from_fn(|_| {
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    let u = ((rng >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0;
                    u * 0.35
                });
                let mut spec = [C::default(); SPEC_BINS];
                for c in &mut spec[2..25] {
                    *c = C::new(chest_mag, 0.25);
                }
                for c in &mut spec[25..80] {
                    *c = C::new(mid_mag, 0.20);
                }
                for c in &mut spec[80..120] {
                    *c = C::new(hi_mag, 0.15);
                }
                let (g, _) = guard.process_frame(&fr, &mut spec);
                min_gain = min_gain.min(g);
            }
            assert!(
                min_gain <= 0.10,
                "{label} burst must trigger strong attenuation, got {min_gain}"
            );
        }
    }

    #[test]
    fn high_frequency_fricative_s_does_not_trigger() {
        let mut guard = CoughGuard::new();
        let mut rng: u32 = 0xCAFE_BABE;
        for _ in 0..12 {
            let fr: Frame = std::array::from_fn(|_| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                let u = ((rng >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0;
                u * 0.20
            });
            let mut spec = [C::default(); SPEC_BINS];
            for c in &mut spec[80..120] {
                *c = C::new(2.0, 0.0);
            }
            let (g, active) = guard.process_frame(&fr, &mut spec);
            assert!(
                !active && (g - 1.0).abs() < 1e-6,
                "high-freq sibilant 's' must not trigger guard, got {g}"
            );
        }
    }
}
