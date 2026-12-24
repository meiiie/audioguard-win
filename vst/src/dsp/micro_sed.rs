//! Pure-Rust, `#![forbid(unsafe_code)]`, zero-allocation, 0 ms lookahead causal `MicroSED`
//! (`40 -> GRU(48) -> 2`, ~13K params / 26 KB FP16 embedded directly in `audioguard_vst.dll`).
//!
//! Trained strictly without test-set leakage (`FSD50K CC0` + `ESC-50 Folds 3-5` vs
//! `VoiceBank + DNS + FLEURS + VocalSet-train`, evaluated zero-shot on unseen `VIVOS` 19 speakers,
//! unseen `VocalSet` singers, and unseen `ESC-50 Folds 1-2`).
//! - Output `p_imp`: impulsive cough, sneeze, hand clap, keyboard/mouse burst (`cough_guard`).
//! - Output `p_strict`: broader human non-speech (laughter, crying, snoring, breathing + impulsive).

#![forbid(unsafe_code)]

use audio_core::{Frame, HOP};
use df::{Complex32 as C, DFState};

use super::kernels::f16_to_f32;

pub const FEAT_DIM: usize = 40;
pub const HIDDEN: usize = 48;
const G3: usize = HIDDEN * 3;
const SPEC_BINS: usize = HOP + 1;
const BANDS: usize = 24;
const FLAT_LO: usize = 6; // 300 Hz
const FLAT_HI: usize = 120; // 6000 Hz
const FLAT_N: usize = FLAT_HI - FLAT_LO;

/// 24 log-spaced band edges strictly inside 100..8,000 Hz (invariant across 16 kHz & 48 kHz mics).
const BAND_EDGES: [usize; BANDS + 1] = [
    2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 17, 20, 24, 28, 33, 39, 46, 54, 63, 74, 87, 102, 120, 140, 161,
];

static WEIGHTS_BIN: &[u8] = include_bytes!("micro_sed_weights.bin");

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

struct MicroSedWeights {
    w_ih: [[f32; FEAT_DIM]; G3],
    w_hh: [[f32; HIDDEN]; G3],
    b_ih: [f32; G3],
    b_hh: [f32; G3],
    head_w: [[f32; HIDDEN]; 2],
    head_b: [f32; 2],
}

impl MicroSedWeights {
    fn from_bytes(raw: &[u8]) -> Option<Box<Self>> {
        if raw.len() < 8 || &raw[0..4] != b"AGMS" {
            return None;
        }
        let d = u16::from_le_bytes([raw[4], raw[5]]) as usize;
        let h = u16::from_le_bytes([raw[6], raw[7]]) as usize;
        if d != FEAT_DIM || h != HIDDEN {
            return None;
        }
        let mut off = 8usize;
        let read_f16 = |buf: &[u8], o: &mut usize| -> Option<f32> {
            let v = u16::from_le_bytes([*buf.get(*o)?, *buf.get(*o + 1)?]);
            *o += 2;
            Some(f16_to_f32(v))
        };
        let read_f32 = |buf: &[u8], o: &mut usize| -> Option<f32> {
            let b = buf.get(*o..*o + 4)?;
            *o += 4;
            Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };

        let mut w = Box::new(Self {
            w_ih: [[0.0; FEAT_DIM]; G3],
            w_hh: [[0.0; HIDDEN]; G3],
            b_ih: [0.0; G3],
            b_hh: [0.0; G3],
            head_w: [[0.0; HIDDEN]; 2],
            head_b: [0.0; 2],
        });
        for row in &mut w.w_ih {
            for dst in row.iter_mut() {
                *dst = read_f16(raw, &mut off)?;
            }
        }
        for row in &mut w.w_hh {
            for dst in row.iter_mut() {
                *dst = read_f16(raw, &mut off)?;
            }
        }
        for dst in &mut w.b_ih {
            *dst = read_f32(raw, &mut off)?;
        }
        for dst in &mut w.b_hh {
            *dst = read_f32(raw, &mut off)?;
        }
        for row in &mut w.head_w {
            for dst in row.iter_mut() {
                *dst = read_f16(raw, &mut off)?;
            }
        }
        for dst in &mut w.head_b {
            *dst = read_f32(raw, &mut off)?;
        }
        Some(w)
    }
}

pub struct MicroSed {
    weights: Box<MicroSedWeights>,
    power_scale: f32,
    h: [f32; HIDDEN],
    prev_hop: Frame,
    prev_coarse: [f32; 8],
    prev_mag: [f32; FLAT_N],
    env_db: f32,
    primed: bool,
}

impl Default for MicroSed {
    fn default() -> Self {
        Self::new()
    }
}

impl MicroSed {
    pub fn new() -> Self {
        let weights = MicroSedWeights::from_bytes(WEIGHTS_BIN).unwrap_or_else(|| {
            Box::new(MicroSedWeights {
                w_ih: [[0.0; FEAT_DIM]; G3],
                w_hh: [[0.0; HIDDEN]; G3],
                b_ih: [0.0; G3],
                b_hh: [0.0; G3],
                head_w: [[0.0; HIDDEN]; 2],
                head_b: [-10.0; 2],
            })
        });
        // Match Python `WNORM = 2.0` exactly regardless of `DFState::default().wnorm` scaling.
        let r = 2.0f32 / DFState::default().wnorm.max(1e-9);
        Self {
            weights,
            power_scale: r * r,
            h: [0.0; HIDDEN],
            prev_hop: [0.0; HOP],
            prev_coarse: [0.0; 8],
            prev_mag: [0.0; FLAT_N],
            env_db: -55.0,
            primed: false,
        }
    }

    pub fn reset(&mut self) {
        self.h.fill(0.0);
        self.prev_hop.fill(0.0);
        self.prev_coarse.fill(0.0);
        self.prev_mag.fill(0.0);
        self.env_db = -55.0;
        self.primed = false;
    }

    /// Extract exact 40-dim causal features matching `train_micro_sed.py` bit-for-bit.
    pub fn extract_features(
        &mut self,
        input: &Frame,
        raw_spec: &[C; SPEC_BINS],
    ) -> ([f32; FEAT_DIM], f32) {
        let mut feats = [0.0f32; FEAT_DIM];

        let mut log_b = [0.0f32; BANDS];
        let mut mean_b = 0.0f32;
        let ps = self.power_scale;
        for b in 0..BANDS {
            let lo = BAND_EDGES[b];
            let hi = BAND_EDGES[b + 1];
            let mut sum_p = 0.0f32;
            for c in &raw_spec[lo..hi] {
                sum_p += (c.re * c.re + c.im * c.im) * ps;
            }
            let lp = (sum_p / (hi - lo) as f32 + 1e-12).ln();
            log_b[b] = lp;
            mean_b += lp;
        }
        mean_b /= BANDS as f32;
        for b in 0..BANDS {
            feats[b] = ((log_b[b] - mean_b) * 0.25).clamp(-3.0, 3.0);
        }

        let mut coarse = [0.0f32; 8];
        for g in 0..8 {
            coarse[g] = (log_b[g * 3] + log_b[g * 3 + 1] + log_b[g * 3 + 2]) * (1.0 / 3.0);
            feats[24 + g] = if self.primed {
                ((coarse[g] - self.prev_coarse[g]) * 0.25).clamp(-3.0, 3.0)
            } else {
                0.0
            };
        }
        self.prev_coarse = coarse;

        let mut sum_sq = 0.0f32;
        let mut peak = 0.0f32;
        let mut zc = 0u32;
        for i in 0..HOP {
            let s = input[i];
            sum_sq += s * s;
            peak = peak.max(s.abs());
            if i > 0 && (s * input[i - 1]) < 0.0 {
                zc += 1;
            }
        }
        let rms = (sum_sq / HOP as f32 + 1e-12).sqrt();
        let hop_db = 20.0 * (rms + 1e-12).log10();
        let crest = (peak / (rms + 1e-9)).min(12.0) / 6.0;
        let zcr = (zc as f32 / (HOP - 1) as f32) * 4.0;
        let onset = ((hop_db - self.env_db) / 15.0).clamp(-3.0, 3.0);
        let env_a = if hop_db > self.env_db { 0.06 } else { 0.038 };
        self.env_db += (hop_db - self.env_db) * env_a;

        let mut log_sum = 0.0f32;
        let mut lin_sum = 0.0f32;
        let mut pos_flux = 0.0f32;
        for (i, c) in raw_spec[FLAT_LO..FLAT_HI].iter().enumerate() {
            let p = (c.re * c.re + c.im * c.im) * ps + 1e-12;
            let mag = p.sqrt();
            let d = (mag - self.prev_mag[i]).max(0.0);
            pos_flux += d * d;
            self.prev_mag[i] = mag;
            log_sum += p.ln();
            lin_sum += p;
        }
        let nf = FLAT_N as f32;
        let flat = (log_sum / nf).exp() / (lin_sum / nf);
        let flux_ratio = (pos_flux / (lin_sum + 1e-12)).min(2.0);

        let (best_r, hi_r) = self.compute_periodicity(input, hop_db);
        self.primed = true;

        feats[32] = ((hop_db + 45.0) / 30.0).clamp(-2.0, 2.0);
        feats[33] = onset;
        feats[34] = crest;
        feats[35] = best_r;
        feats[36] = hi_r;
        feats[37] = (flat * 5.0).min(3.0);
        feats[38] = flux_ratio;
        feats[39] = zcr.min(3.0);
        (feats, hop_db)
    }

    fn compute_periodicity(&mut self, input: &Frame, hop_db: f32) -> (f32, f32) {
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
        if hop_db <= -46.0 {
            return (0.0, 0.0);
        }
        let mut hi_r = 0.0f32;
        let mut lag = 32usize;
        while lag < 54 {
            let mut dot = 0.0f32;
            for i in 0..(HOP - lag) {
                dot += dec[i] * dec[i + lag];
            }
            hi_r = hi_r.max(dot / ed);
            lag += 2;
        }
        let mut best_r = 0.0f32;
        while lag < 300 {
            let mut dot = 0.0f32;
            for i in 0..(HOP - lag) {
                dot += dec[i] * dec[i + lag];
            }
            best_r = best_r.max(dot / ed);
            lag += 2;
        }
        (best_r.clamp(0.0, 1.0), hi_r.clamp(0.0, 1.0))
    }

    /// Run one zero-allocation causal `GRU(48) -> Linear(2)` inference step (`~12 us` CPU).
    pub fn step(&mut self, input: &Frame, raw_spec: &[C; SPEC_BINS]) -> (f32, f32, f32) {
        let (x, hop_db) = self.extract_features(input, raw_spec);
        let w = &self.weights;
        let mut ih = w.b_ih;
        let mut hh = w.b_hh;
        for j in 0..G3 {
            let mut acc_i = ih[j];
            for (&wij, &xk) in w.w_ih[j].iter().zip(&x) {
                acc_i = wij.mul_add(xk, acc_i);
            }
            ih[j] = acc_i;
            let mut acc_h = hh[j];
            for (&whj, &hk) in w.w_hh[j].iter().zip(&self.h) {
                acc_h = whj.mul_add(hk, acc_h);
            }
            hh[j] = acc_h;
        }
        let mut h_next = [0.0f32; HIDDEN];
        for i in 0..HIDDEN {
            let r = sigmoid(ih[i] + hh[i]);
            let z = sigmoid(ih[HIDDEN + i] + hh[HIDDEN + i]);
            let n = (ih[2 * HIDDEN + i] + r * hh[2 * HIDDEN + i]).tanh();
            h_next[i] = (1.0 - z) * n + z * self.h[i];
        }
        self.h = h_next;
        let mut l0 = w.head_b[0];
        let mut l1 = w.head_b[1];
        for k in 0..HIDDEN {
            l0 = w.head_w[0][k].mul_add(self.h[k], l0);
            l1 = w.head_w[1][k].mul_add(self.h[k], l1);
        }
        (sigmoid(l0), sigmoid(l1), hop_db)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use df::DFState;
    use std::f32::consts::TAU;

    #[test]
    fn micro_sed_matches_pytorch_fp16_parity_on_harmonic_voice() {
        let mut sed = MicroSed::new();
        let fft = DFState::default();
        let mut scratch = fft.fft_forward.make_scratch_vec();
        let mut mem = [0.0f32; HOP];
        let mut buf = [0.0f32; HOP * 2];
        let mut spec = [C::default(); SPEC_BINS];

        let expected_p_imp = [
            0.01755f32, 0.04012, 0.00786, 0.00454, 0.00400, 0.00344, 0.00251, 0.00266, 0.00236,
            0.00247, 0.00247, 0.00194, 0.00222, 0.00229, 0.00231, 0.00240, 0.00182, 0.00189,
            0.00188, 0.00207,
        ];
        let expected_p_str = [
            0.04021f32, 0.04156, 0.00790, 0.00603, 0.00599, 0.00616, 0.00539, 0.00648, 0.00594,
            0.00609, 0.00691, 0.00600, 0.00776, 0.00852, 0.00797, 0.00829, 0.00675, 0.00710,
            0.00709, 0.00797,
        ];

        for h in 0..20usize {
            let fr: Frame = std::array::from_fn(|i| {
                let t = (h * HOP + i) as f32 / 48_000.0;
                0.25 * (TAU * 220.0 * t).sin() + 0.12 * (TAU * 660.0 * t).sin()
            });
            for i in 0..HOP {
                buf[i] = mem[i] * fft.window[i];
                buf[HOP + i] = fr[i] * fft.window[HOP + i];
            }
            mem = fr;
            let _ = fft
                .fft_forward
                .process_with_scratch(&mut buf, &mut spec, &mut scratch);
            for x in &mut spec {
                *x *= fft.wnorm;
            }
            let (pi, ps, _) = sed.step(&fr, &spec);
            assert!(
                (pi - expected_p_imp[h]).abs() < 0.001,
                "hop {h} p_imp parity drift: rust={pi:.5} py={:.5}",
                expected_p_imp[h]
            );
            assert!(
                (ps - expected_p_str[h]).abs() < 0.001,
                "hop {h} p_strict parity drift: rust={ps:.5} py={:.5}",
                expected_p_str[h]
            );
        }
    }
}
