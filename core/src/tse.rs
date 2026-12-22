//! Conformal Personalized Target-Speaker Extraction (`CP-TSE`, Theorem 8).
//!
//! Pure Rust, `#![forbid(unsafe_code)]`, zero external dependencies, zero heap allocations.
//! Combines:
//! 1. **Conformal Cosine-Similarity Identity Gate (`TseIdentityGate`):** Uses an enrolled 5-second
//!    speaker voiceprint (`192`-dim L2-normalized embedding from `3D-Speaker CAM++`) with a split
//!    conformal impostor threshold `tau_impostor` (calibrated strictly on disjoint non-target pairs)
//!    to smoothly attenuate nearby non-target talkers (`-32 dB`) while preserving target turns.
//! 2. **Soft Target-Envelope Overlap Gain:** In the ambiguity band `[tau_low, tau_high]` where both
//!    target and interfering speakers overlap simultaneously, computes an interpolation gain rather
//!    than hard-chopping the target user's words.

use crate::{HOP, pcm};

pub const VOICEPRINT_DIM: usize = 192;

/// Compute exact L2-normalized cosine similarity in `[-1.0, 1.0]` without heap allocations.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..n {
        let va = f64::from(a[i]);
        let vb = f64::from(b[i]);
        if va.is_finite() && vb.is_finite() {
            dot += va * vb;
            na += va * va;
            nb += vb * vb;
        }
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0) as f32
    }
}

/// L2-normalize an embedding slice in place. Returns `false` if energy is zero.
pub fn normalize_embedding(emb: &mut [f32]) -> bool {
    let norm = emb
        .iter()
        .map(|&v| {
            let x = if v.is_finite() { f64::from(v) } else { 0.0 };
            x * x
        })
        .sum::<f64>()
        .sqrt();
    if norm <= 1e-12 {
        return false;
    }
    let inv = (1.0 / norm) as f32;
    for v in emb.iter_mut() {
        *v = if v.is_finite() { *v * inv } else { 0.0 };
    }
    true
}

#[derive(Debug, Clone, Copy)]
pub struct TseGateState {
    pub similarity: f32,
    pub gain: f32,
    pub target_active: bool,
}

/// Real-time zero-allocation conformal speaker-identity gate (`10 ms/hop` smooth envelope).
pub struct TseIdentityGate {
    /// Split-conformal impostor rejection floor (below this -> attenuate to `floor_gain`).
    pub tau_reject: f32,
    /// Full-acceptance threshold (above this -> unity `1.0` gain).
    pub tau_accept: f32,
    /// Residual attenuation floor for rejected interfering speakers (e.g. `0.025` ≈ `-32 dB`).
    pub floor_gain: f32,
    /// Holdover hops (`10 ms` each) after verified target speech to preserve unvoiced consonants/tails.
    pub hold_hops: u16,
    current_gain: f32,
    target_gain: f32,
    last_sim: f32,
    hold_rem: u16,
}

impl Default for TseIdentityGate {
    fn default() -> Self {
        Self::new(0.32, 0.52)
    }
}

impl TseIdentityGate {
    pub fn new(tau_reject: f32, tau_accept: f32) -> Self {
        let lo = tau_reject.clamp(-0.5, 0.95);
        let hi = tau_accept.max(lo + 0.05).clamp(lo + 0.05, 0.99);
        Self {
            tau_reject: lo,
            tau_accept: hi,
            floor_gain: 0.025, // -32.0 dB suppression of nearby non-target speakers
            hold_hops: 28,     // 280 ms consonant & breath holdover for target speaker
            current_gain: 1.0,
            target_gain: 1.0,
            last_sim: 0.0,
            hold_rem: 0,
        }
    }

    pub fn reset(&mut self) {
        self.current_gain = 1.0;
        self.target_gain = 1.0;
        self.last_sim = 0.0;
        self.hold_rem = 0;
    }

    /// Feed a newly computed streaming speaker cosine similarity (`cos(e_t, e_target)`).
    pub fn observe_similarity(&mut self, sim: f32, speech_active: bool) {
        if !speech_active {
            return;
        }
        self.last_sim = sim.clamp(-1.0, 1.0);
        if self.last_sim >= self.tau_accept {
            self.target_gain = 1.0;
            self.hold_rem = self.hold_hops;
        } else if self.last_sim <= self.tau_reject {
            if self.hold_rem == 0 {
                self.target_gain = self.floor_gain;
            }
        } else {
            // Smooth linear interpolation in the overlapping-speech ambiguity band `[tau_reject, tau_accept]`.
            let frac = (self.last_sim - self.tau_reject) / (self.tau_accept - self.tau_reject);
            let mapped = self.floor_gain + frac * (1.0 - self.floor_gain);
            if mapped >= self.target_gain || self.hold_rem == 0 {
                self.target_gain = mapped;
            }
        }
    }

    /// Apply click-free sample-by-sample gain ramp across one `480`-sample (`10 ms`) frame.
    pub fn apply_hop(&mut self, frame: &mut [f32; HOP]) -> TseGateState {
        if self.hold_rem > 0 {
            self.hold_rem -= 1;
        }
        // Fast attack (`~25 ms`) so target voice onset is never clipped; smooth release (`~120 ms`).
        let coeff = if self.target_gain > self.current_gain {
            0.35f32
        } else {
            0.12f32
        };
        let next_gain = self.current_gain + coeff * (self.target_gain - self.current_gain);
        let step = (next_gain - self.current_gain) / HOP as f32;
        let mut g = self.current_gain;
        for s in frame.iter_mut() {
            *s = pcm(*s * g);
            g += step;
        }
        self.current_gain = next_gain;
        TseGateState {
            similarity: self.last_sim,
            gain: self.current_gain,
            target_active: self.current_gain >= 0.50,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tse_identity_gate_suppresses_impostor_and_preserves_target_smoothly() {
        let mut gate = TseIdentityGate::new(0.32, 0.52);
        // 1. Target speaker active -> unity gain preserved
        gate.observe_similarity(0.78, true);
        let mut frame = [0.25f32; HOP];
        let st = gate.apply_hop(&mut frame);
        assert!(st.target_active);
        assert!((st.gain - 1.0).abs() < 1e-4);

        // 2. After holdover expires, nearby impostor (sim = 0.08) is attenuated > 25 dB
        for _ in 0..60 {
            gate.observe_similarity(0.08, true);
            frame = [0.25f32; HOP];
            let _ = gate.apply_hop(&mut frame);
        }
        let rms = (frame.iter().map(|&x| x * x).sum::<f32>() / HOP as f32).sqrt();
        let atten_db = 20.0 * (0.25f32 / rms.max(1e-9)).log10();
        assert!(
            atten_db >= 25.0,
            "Expected >=25 dB impostor suppression, got {atten_db:.2} dB"
        );

        // 3. Target resumes -> fast attack recovers > 85% within 60 ms (6 hops)
        for _ in 0..6 {
            gate.observe_similarity(0.80, true);
            frame = [0.25f32; HOP];
            let _ = gate.apply_hop(&mut frame);
        }
        assert!(gate.current_gain >= 0.85);
    }

    #[test]
    fn cosine_similarity_is_exact_and_finite() {
        let mut a = [3.0f32, 4.0, 0.0];
        assert!(normalize_embedding(&mut a));
        let b = [0.6f32, 0.8, 0.0];
        let c = [-0.8f32, 0.6, 0.0];
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 1e-6);
        assert!(cosine_similarity(&a, &c).abs() < 1e-6);
    }
}
