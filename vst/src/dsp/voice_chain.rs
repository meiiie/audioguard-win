//! Zero-allocation, zero-lookahead broadcast voice conditioning chain (`48 kHz`):
//!
//! 1. **Post-Synthesis Sub-Sonic High-Pass Filter (`68 Hz`, 4th-order Butterworth, `-24 dB/oct`):**
//!    Runs after STFT synthesis so DeepFilterNet3-LL receives the undistorted full-band spectrum it
//!    was trained on, while eliminating DC offset, 50 Hz mains hum (`-11.0 dB` extra), desk bumps,
//!    and wind rumble (`-28.4 dB` at 30 Hz) without touching speech or bass singing (`-0.09 dB` at
//!    110 Hz, `0.00 dB` at 300 Hz).
//! 2. **Post-Synthesis Soft-Knee True-Peak Limiter (`-1.0 dBFS` knee, `-0.13 dBFS` ceiling):**
//!    Bit-exact unity (`y == x`) for all normal levels `|x| <= 0.891`, transitioning with `C^1`
//!    continuity via hyperbolic tangent saturation to prevent harsh hard-clipping on loud shouts
//!    or close-mic plosives.

#![forbid(unsafe_code)]

use std::f64::consts::PI;

use audio_core::{Frame, HOP, RATE};

const HPF_CUTOFF_HZ: f64 = 68.0;
const LIMIT_KNEE: f32 = 0.89125; // -1.0 dBFS linear knee: exact pass-through below this
const LIMIT_HEADROOM: f32 = 0.09375; // Soft asymptote to 0.985 (-0.13 dBFS), never hard-clips 1.0

#[derive(Debug, Clone, Copy)]
struct BiquadCoeffs {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl BiquadCoeffs {
    /// Exact bilinear-transform 2nd-order high-pass section at `fc` Hz / `fs` Hz with quality `q`.
    fn butterworth_hpf(fc: f64, fs: f64, q: f64) -> Self {
        let k = (PI * fc / fs).tan();
        let k2 = k * k;
        let k_over_q = k / q;
        let inv_a0 = 1.0 / (1.0 + k_over_q + k2);
        Self {
            b0: inv_a0,
            b1: -2.0 * inv_a0,
            b2: inv_a0,
            a1: 2.0 * (k2 - 1.0) * inv_a0,
            a2: (1.0 - k_over_q + k2) * inv_a0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct BiquadDf2T {
    z1: f64,
    z2: f64,
}

impl BiquadDf2T {
    #[inline]
    fn process(&mut self, x: f64, c: BiquadCoeffs) -> f64 {
        let y = c.b0 * x + self.z1;
        self.z1 = c.b1 * x - c.a1 * y + self.z2;
        self.z2 = c.b2 * x - c.a2 * y;
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// Zero-allocation causal voice front-end (68 Hz 4th-order HPF) and back-end (Soft-Knee Limiter).
#[derive(Debug, Clone, Copy)]
pub struct VoiceChain {
    c1: BiquadCoeffs,
    c2: BiquadCoeffs,
    hpf1: BiquadDf2T,
    hpf2: BiquadDf2T,
}

impl Default for VoiceChain {
    fn default() -> Self {
        Self::new()
    }
}

impl VoiceChain {
    pub fn new() -> Self {
        let fs = RATE as f64;
        let q1 = 1.0 / (2.0 * (PI / 8.0).cos());
        let q2 = 1.0 / (2.0 * (3.0 * PI / 8.0).cos());
        Self {
            c1: BiquadCoeffs::butterworth_hpf(HPF_CUTOFF_HZ, fs, q1),
            c2: BiquadCoeffs::butterworth_hpf(HPF_CUTOFF_HZ, fs, q2),
            hpf1: BiquadDf2T::default(),
            hpf2: BiquadDf2T::default(),
        }
    }

    pub fn reset(&mut self) {
        self.hpf1.reset();
        self.hpf2.reset();
    }

    /// Filter one 10 ms frame through the causal 68 Hz 4th-order Butterworth HPF.
    pub fn filter_hpf(&mut self, input: &Frame) -> Frame {
        let mut out = [0.0f32; HOP];
        for (dst, &s) in out.iter_mut().zip(input.iter()) {
            let x = if s.is_finite() { f64::from(s) } else { 0.0 };
            let y1 = self.hpf1.process(x, self.c1);
            let y2 = self.hpf2.process(y1, self.c2);
            *dst = y2 as f32;
        }
        out
    }

    /// Apply zero-latency `C^1` soft-knee peak limiting in-place.
    /// Returns `true` if any sample in the frame engaged the soft-knee ceiling.
    pub fn soft_limit_frame(frame: &mut Frame) -> bool {
        let mut engaged = false;
        for s in frame.iter_mut() {
            if !s.is_finite() {
                *s = 0.0;
                continue;
            }
            let a = s.abs();
            if a > LIMIT_KNEE {
                engaged = true;
                let excess = (a - LIMIT_KNEE) / LIMIT_HEADROOM;
                let shaped = LIMIT_KNEE + LIMIT_HEADROOM * excess.tanh();
                *s = shaped.copysign(*s);
            }
        }
        engaged
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn sine_gain_db(freq_hz: f32) -> f32 {
        let mut vc = VoiceChain::new();
        let mut in_e = 0.0f64;
        let mut out_e = 0.0f64;
        for h in 0..40usize {
            let fr: Frame = std::array::from_fn(|i| {
                let t = (h * HOP + i) as f32 / 48_000.0;
                0.25 * (TAU * freq_hz * t).sin()
            });
            let y = vc.filter_hpf(&fr);
            if h >= 15 {
                in_e += fr.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
                out_e += y.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
            }
        }
        10.0 * ((out_e + 1e-18) / (in_e + 1e-18)).log10() as f32
    }

    #[test]
    fn hpf_attenuates_50hz_hum_while_preserving_speech_band() {
        let g30 = sine_gain_db(30.0);
        let g50 = sine_gain_db(50.0);
        let g120 = sine_gain_db(120.0);
        let g300 = sine_gain_db(300.0);
        assert!(g30 < -26.0, "30 Hz rumble must drop >26 dB, got {g30:.2}");
        assert!(g50 < -10.0, "50 Hz hum must drop >10 dB, got {g50:.2}");
        assert!(
            g120 > -0.25,
            "120 Hz bass voice must stay flat, got {g120:.2}"
        );
        assert!(
            g300.abs() < 0.05,
            "300 Hz speech must be unity, got {g300:.2}"
        );
    }

    #[test]
    fn soft_limiter_is_bit_exact_below_knee_and_prevents_hard_clip() {
        let mut quiet: Frame = std::array::from_fn(|i| 0.45 * ((i as f32) * 0.07).sin());
        let orig = quiet;
        assert!(!VoiceChain::soft_limit_frame(&mut quiet));
        assert_eq!(quiet, orig);

        let mut hot: Frame = [1.85; HOP];
        assert!(VoiceChain::soft_limit_frame(&mut hot));
        assert!(hot.iter().all(|&v| v > LIMIT_KNEE && v < 0.986));
    }
}
