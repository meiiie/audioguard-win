//! Zero-dependency 37-band logarithmic Goertzel spectrum analyzer & RMS dBFS meter (`48 kHz`).

#![forbid(unsafe_code)]

use std::f32::consts::TAU;
use std::sync::OnceLock;

use audio_core::{Frame, HOP};

pub const SPECTRUM_BANDS: usize = 37;
const BRIDGE_SR: f32 = 48_000.0;

struct SpectrumLut {
    hann: [f32; HOP],
    coeffs: [f32; SPECTRUM_BANDS],
}

static SPEC_LUT: OnceLock<SpectrumLut> = OnceLock::new();

fn spec_lut() -> &'static SpectrumLut {
    SPEC_LUT.get_or_init(|| {
        let mut hann = [0.0f32; HOP];
        for (i, slot) in hann.iter_mut().enumerate() {
            *slot = 0.5 - 0.5 * (TAU * i as f32 / (HOP - 1) as f32).cos();
        }
        let mut coeffs = [0.0f32; SPECTRUM_BANDS];
        let f_min = 85.0f32;
        let ratio = 7_600.0f32 / f_min;
        for (b, slot) in coeffs.iter_mut().enumerate() {
            let hz = f_min * ratio.powf(b as f32 / (SPECTRUM_BANDS - 1) as f32);
            *slot = 2.0 * (TAU * hz / BRIDGE_SR).cos();
        }
        SpectrumLut { hann, coeffs }
    })
}

/// Computes 37 real log-spaced acoustic band energies (`85 Hz .. 7.6 kHz`) in `0.0..=1.0`.
pub fn compute_37_bands(frame: &Frame) -> [f32; SPECTRUM_BANDS] {
    let lut = spec_lut();
    let mut win = [0.0f32; HOP];
    for i in 0..HOP {
        win[i] = frame[i] * lut.hann[i];
    }
    let mut out = [0.0f32; SPECTRUM_BANDS];
    let norm = 2.0 / (HOP as f32 * 0.5);
    for (b, &coeff) in lut.coeffs.iter().enumerate() {
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        for &x in &win {
            let s0 = x + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        let mag2 = (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0);
        let db = 20.0 * (mag2.sqrt() * norm + 1e-6).log10();
        out[b] = ((db + 56.0) / 48.0).clamp(0.0, 1.0);
    }
    out
}

#[inline]
pub fn rms_db(frame: &Frame) -> (f32, f32) {
    let mut peak = 0.0f32;
    let mut sum2 = 0.0f32;
    for &s in frame {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sum2 += s * s;
    }
    let rms = (sum2 / HOP as f32).sqrt();
    let db = if rms <= 1e-5 {
        -72.0
    } else {
        (20.0 * rms.log10()).clamp(-72.0, 0.0)
    };
    (peak, db)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn goertzel_37_bands_resolve_pitch_and_silence_accurately() {
        let silent = [0.0f32; HOP];
        let z = compute_37_bands(&silent);
        assert!(z.iter().all(|&v| v <= 0.01));

        let mut tone = [0.0f32; HOP];
        for (i, s) in tone.iter_mut().enumerate() {
            *s = 0.45 * (TAU * 1_000.0 * i as f32 / BRIDGE_SR).sin();
        }
        let b = compute_37_bands(&tone);
        let peak_idx = b
            .iter()
            .enumerate()
            .max_by(|a, c| a.1.total_cmp(c.1))
            .map_or(0, |(idx, _)| idx);
        assert!(
            (18..=22).contains(&peak_idx),
            "1 kHz tone should peak near band 20, got {peak_idx}"
        );
        assert!(b[peak_idx] > 0.70);
    }
}
