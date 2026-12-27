//! Zero-allocation, zero-extra-FFT, 0 ms lookahead causal `TransientGuard v2`
//! + opt-in `Strict Non-Speech Gate` (`Cổng lọc gắt phi-ngôn-ngữ`).
//!
//! Operates directly on DeepFilterNet3-LL's already-computed 960-pt STFT spectrum (`50 Hz/bin`):
//! 1. Standard mode (`strict_gate = false`): suppresses explosive coughs, throat clears, and
//!    broadband sneezes while preserving voiced speech/singing and `/s, sh, f/` fricatives.
//! 2. Strict mode (`strict_gate = true`): additionally suppresses rhythmic aspirative laughter
//!    (`hahaha`), snoring, heavy breathing, voiced cough tails, and shrill crying/cackling.

#![forbid(unsafe_code)]

use audio_core::{Frame, HOP};
use df::Complex32 as C;

use super::micro_sed::MicroSed;

const SPEC_BINS: usize = HOP + 1;
const FLAT_LO: usize = 6; // 300 Hz
const FLAT_HI: usize = 120; // 6000 Hz
const FLAT_N: usize = FLAT_HI - FLAT_LO;
const ATT_GAIN: f32 = 0.035; // -29 dB peak suppression on confirmed explosive cough/sneeze
const STRICT_ATT_GAIN: f32 = 0.025; // -32 dB peak suppression on strict non-speech bursts

#[derive(Debug, Clone, Copy)]
struct FrameMetrics {
    db: f32,
    crest: f32,
    best_r: f32,
    hi_r: f32,
    flat: f32,
    chest_ratio: f32,
    mid_ratio: f32,
    hi_ratio: f32,
    flux_ratio: f32,
}

pub struct CoughGuard {
    sed: MicroSed,
    prev_hop: Frame,
    prev_mag: [f32; FLAT_N],
    env_db: f32,
    voiced_ttl: u8,
    aper_streak: u8,
    sed_imp_streak: u8,
    sed_str_streak: u8,
    cough_hold: u8,
    strict_burst_score: f32,
    was_valley: bool,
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
            sed: MicroSed::new(),
            prev_hop: [0.0; HOP],
            prev_mag: [0.0; FLAT_N],
            env_db: -55.0,
            voiced_ttl: 0,
            aper_streak: 0,
            sed_imp_streak: 0,
            sed_str_streak: 0,
            cough_hold: 0,
            strict_burst_score: 0.0,
            was_valley: true,
            gain: 1.0,
        }
    }

    pub fn reset(&mut self) {
        self.sed.reset();
        self.prev_hop.fill(0.0);
        self.prev_mag.fill(0.0);
        self.env_db = -55.0;
        self.voiced_ttl = 0;
        self.aper_streak = 0;
        self.sed_imp_streak = 0;
        self.sed_str_streak = 0;
        self.cough_hold = 0;
        self.strict_burst_score = 0.0;
        self.was_valley = true;
        self.gain = 1.0;
    }

    fn compute_periodicity(&mut self, input: &Frame, db: f32) -> (f32, f32) {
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
            return (0.0, 0.0);
        }
        // High-pitch shrill band (430..750 Hz, lags 32..54 at 24 kHz) for baby cry / shrill cackle
        let mut hi_r = 0.0f32;
        let mut lag = 32usize;
        while lag < 54 {
            let mut dot = 0.0f32;
            let n = HOP - lag;
            let mut i = 0usize;
            while i < n {
                dot += dec[i] * dec[i + lag];
                i += 1;
            }
            hi_r = hi_r.max(dot / ed);
            lag += 2;
        }
        // Adult vocal fundamental band (80..444 Hz, lags 54..300 at 24 kHz)
        let mut best_r = 0.0f32;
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
        (best_r, hi_r)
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
        let (best_r, hi_r) = self.compute_periodicity(input, db);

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
            hi_r,
            flat,
            chest_ratio: e_chest / e_tot,
            mid_ratio: e_mid / e_tot,
            hi_ratio: e_hi / e_tot,
            flux_ratio,
        }
    }

    fn eval_strict_trigger(&mut self, m: FrameMetrics, onset_db: f32) -> (bool, bool) {
        // Decay rhythmic staccato burst accumulator (~0.9 s time constant)
        self.strict_burst_score *= 0.985;
        let is_valley = m.db < self.env_db - 2.5 || m.db < -38.0 || m.best_r < 0.36;
        if is_valley {
            self.was_valley = true;
        } else if self.was_valley && (onset_db >= 4.5 || m.flux_ratio >= 0.32) && m.db > -34.0 {
            if m.flat >= 0.035 && m.best_r < 0.42 {
                self.strict_burst_score = (self.strict_burst_score + 1.0).min(6.0);
            }
            self.was_valley = false;
        }

        let is_breathy_snore = self.voiced_ttl == 0
            && m.db > -39.0
            && m.best_r < 0.34
            && m.flat >= 0.045
            && (m.chest_ratio >= 0.25 || m.mid_ratio >= 0.24);
        let is_shrill_cry = m.db > -34.0
            && m.hi_r >= 0.50
            && m.hi_r > m.best_r + 0.10
            && m.mid_ratio >= 0.28
            && m.flat >= 0.025;
        let is_staccato_laugh =
            self.strict_burst_score >= 2.8 && m.db > -36.0 && m.flat >= 0.032 && m.best_r < 0.44;

        (
            is_breathy_snore || is_shrill_cry || is_staccato_laugh,
            is_shrill_cry,
        )
    }

    /// Standard `TransientGuard v2` entry point (100% compatible with v11 behavior).
    pub fn process_frame(&mut self, input: &Frame, enhanced: &mut [C; SPEC_BINS]) -> (f32, bool) {
        self.process_frame_ext(input, enhanced, false)
    }

    /// Extended entry point supporting opt-in `strict_gate` (`Cổng lọc gắt phi-ngôn-ngữ`).
    pub fn process_frame_ext(
        &mut self,
        input: &Frame,
        enhanced: &mut [C; SPEC_BINS],
        strict_gate: bool,
    ) -> (f32, bool) {
        self.process_frame_inner(input, None, enhanced, strict_gate)
    }

    /// Full entry point with pre-denoiser `raw_spec` feeding embedded causal `MicroSED` (`GRU-48`).
    pub fn process_frame_with_raw(
        &mut self,
        input: &Frame,
        raw_spec: &[C; SPEC_BINS],
        enhanced: &mut [C; SPEC_BINS],
        strict_gate: bool,
    ) -> (f32, bool) {
        self.process_frame_inner(input, Some(raw_spec), enhanced, strict_gate)
    }

    fn eval_micro_sed(
        &mut self,
        input: &Frame,
        raw_spec: Option<&[C; SPEC_BINS]>,
        m: FrameMetrics,
        strict_gate: bool,
    ) -> (bool, bool, bool) {
        let (p_imp, p_str, sed_db) = if let Some(rs) = raw_spec {
            self.sed.step(input, rs)
        } else {
            (0.0, 0.0, m.db)
        };
        let sed_active = sed_db > -36.0;
        let is_voiced_tonal = m.best_r >= 0.44 && m.flat < 0.036;
        let sed_imp_frame = sed_active && p_imp >= 0.72 && !is_voiced_tonal && m.flat >= 0.035;
        let sed_str_frame = strict_gate
            && sed_active
            && !is_voiced_tonal
            && self.voiced_ttl == 0
            && m.best_r < 0.40
            && ((p_str >= 0.88 && m.flat >= 0.032) || (p_str >= 0.96 && m.best_r < 0.34));
        self.sed_imp_streak = if sed_imp_frame {
            self.sed_imp_streak.saturating_add(1).min(20)
        } else {
            self.sed_imp_streak.saturating_sub(1)
        };
        self.sed_str_streak = if sed_str_frame {
            self.sed_str_streak.saturating_add(1).min(20)
        } else {
            self.sed_str_streak.saturating_sub(1)
        };
        let sed_imp_trigger = (sed_active
            && !is_voiced_tonal
            && p_imp >= 0.88
            && m.flat >= 0.055
            && self.voiced_ttl == 0)
            || (sed_imp_frame
                && self.sed_imp_streak >= if self.voiced_ttl > 0 { 4 } else { 2 }
                && (self.voiced_ttl == 0 || (m.flat >= 0.065 && m.db > -24.0)));
        let sed_str_trigger = (strict_gate
            && sed_active
            && self.voiced_ttl == 0
            && p_str >= 0.96
            && m.best_r < 0.34
            && m.flat >= 0.035)
            || (sed_str_frame && self.sed_str_streak >= 4);
        let sed_clear = p_imp < 0.62 && (!strict_gate || p_str < 0.82);
        (sed_imp_trigger, sed_str_trigger, sed_clear)
    }

    fn process_frame_inner(
        &mut self,
        input: &Frame,
        raw_spec: Option<&[C; SPEC_BINS]>,
        enhanced: &mut [C; SPEC_BINS],
        strict_gate: bool,
    ) -> (f32, bool) {
        let m = self.extract_metrics(input, enhanced);
        let onset_db = m.db - self.env_db;
        let env_alpha = if m.db > self.env_db { 0.06 } else { 0.038 };
        self.env_db += (m.db - self.env_db) * env_alpha;

        // 0. Embedded pure-Rust causal MicroSED (13K params, ~12 us/hop) on unmodified raw_spec.
        let (sed_imp_trigger, sed_str_trigger, sed_clear) =
            self.eval_micro_sed(input, raw_spec, m, strict_gate);

        // 1. Optional Branch C — Strict non-speech vocalization gate (laughter/snoring/breath/cry)
        let (strict_hit, is_shrill_cry) = if strict_gate {
            self.eval_strict_trigger(m, onset_db)
        } else {
            self.strict_burst_score = 0.0;
            (false, false)
        };

        // 2. Voiced speech/singing protection (high periodicity + tonal spectrum)
        let is_clean_voiced =
            m.db > -44.0 && m.best_r >= 0.46 && m.flat < 0.035 && !is_shrill_cry && sed_clear;
        if is_clean_voiced {
            self.voiced_ttl = if strict_gate { 22 } else { 24 };
            self.aper_streak = 0;
            if !strict_hit && !sed_imp_trigger && !sed_str_trigger {
                self.cough_hold = 0;
            }
        } else if self.voiced_ttl > 0 {
            self.voiced_ttl -= 1;
        }

        // 3. Branch A — Explosive chest-blast cough / throat clear
        let has_chest_blast = m.chest_ratio >= 0.22 && m.mid_ratio >= 0.12;
        let is_hard_cough = m.db > -25.0 && m.best_r < 0.41 && m.flat >= 0.052 && has_chest_blast;
        let is_cough_turb = m.db > -33.0 && m.best_r < 0.40 && m.flat >= 0.036 && has_chest_blast;

        // 4. Branch B — Broadband sneeze / high-energy air blast
        let is_broadband_sneeze_shape =
            m.mid_ratio >= 0.22 && (m.mid_ratio + m.hi_ratio) >= 0.52 && m.flat >= 0.058;
        let has_transient_shock = onset_db >= 7.5 || m.flux_ratio >= 0.42 || m.crest >= 4.2;
        let is_sneeze_blast = m.db > -29.0
            && m.best_r < 0.36
            && is_broadband_sneeze_shape
            && (has_transient_shock || m.flat >= 0.095);

        let std_hit = is_cough_turb || is_hard_cough || is_sneeze_blast;
        if std_hit || strict_hit {
            self.aper_streak = self.aper_streak.saturating_add(1);
        } else if self.aper_streak > 0 {
            self.aper_streak -= 1;
        }

        let quiet_ctx_trigger = self.voiced_ttl == 0
            && ((std_hit && self.aper_streak >= 2)
                || (strict_hit && self.aper_streak >= 3)
                || (is_hard_cough && m.flat >= 0.090)
                || (is_sneeze_blast && m.db > -23.0 && has_transient_shock));
        let mid_speech_override =
            (self.aper_streak >= 4 && m.flat >= 0.065 && m.db > -24.0 && has_chest_blast)
                || (self.aper_streak >= 4
                    && is_sneeze_blast
                    && m.db > -20.0
                    && m.flat >= 0.085
                    && m.mid_ratio >= 0.28)
                || (strict_gate && is_shrill_cry && self.aper_streak >= 4)
                || (strict_gate && strict_hit && self.aper_streak >= 7);

        if sed_imp_trigger {
            self.cough_hold = self.cough_hold.max(22);
        } else if sed_str_trigger {
            self.cough_hold = self.cough_hold.max(18);
        } else if quiet_ctx_trigger || mid_speech_override {
            self.cough_hold = if strict_gate && !std_hit { 18 } else { 24 };
        } else if self.cough_hold > 0 {
            self.cough_hold -= 1;
        }

        let floor = if strict_gate {
            STRICT_ATT_GAIN
        } else {
            ATT_GAIN
        };
        let target = if self.cough_hold > 0 { floor } else { 1.0 };
        if target < self.gain {
            // Fast impulse attack for claps/coughs, smooth ramp for strict non-speech to avoid clicks.
            let atk = if std_hit || sed_imp_trigger {
                0.08
            } else {
                0.35
            };
            self.gain = (self.gain * atk).max(target);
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
    fn harmonic_voiced_speech_stays_untouched_in_standard_and_strict_modes() {
        for strict in [false, true] {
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
                let (g, active) = guard.process_frame_ext(&fr, &mut s, strict);
                assert!(
                    !active && (g - 1.0).abs() < 1e-6,
                    "voiced harmonic hop {h} (strict={strict}) must not be attenuated, got {g}"
                );
            }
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
    fn strict_gate_suppresses_rhythmic_aspirative_laughter_bursts() {
        let mut guard = CoughGuard::new();
        let mut rng: u32 = 0x55AA_1234;
        let mut min_gain = 1.0f32;
        // 4 rhythmic "ha" bursts separated by 60 ms valleys
        for h in 0..56usize {
            let phase = h % 14;
            let is_burst = phase < 7;
            let fr: Frame = std::array::from_fn(|i| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                let n = ((rng >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0;
                if is_burst {
                    let t = (h * HOP + i) as f32 / 48_000.0;
                    0.16 * (TAU * 210.0 * t).sin() + 0.18 * n
                } else {
                    0.005 * n
                }
            });
            let mut spec = [C::default(); SPEC_BINS];
            if is_burst {
                for c in &mut spec[4..60] {
                    *c = C::new(0.9, 0.2);
                }
                for c in &mut spec[60..120] {
                    *c = C::new(0.45, 0.1);
                }
            }
            let (g, _) = guard.process_frame_ext(&fr, &mut spec, true);
            min_gain = min_gain.min(g);
        }
        assert!(
            min_gain <= 0.08,
            "strict gate must attenuate rhythmic aspirative laughter, got {min_gain}"
        );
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
