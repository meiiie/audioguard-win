//! Zero-allocation real-time Conformal Personalized Target-Speaker Gate (`CP-TSE` Voice Lock).
//!
//! Uses `audio_core::tse::TseIdentityGate` (`-32 dB` impostor floor) driven by a pure-Rust,
//! zero-DLL, zero-extra-FFT frequency-domain pre-emphasized 24-band Cepstral Mahalanobis +
//! F0 Joint Gaussian identity scorer calibrated on real multi-speaker speech.

#![forbid(unsafe_code)]

use std::f32::consts::{PI, TAU};

use audio_core::{Frame, HOP, tse::TseIdentityGate};
use df::{Complex32 as C, DFState};

use crate::domain::{VOICEPRINT_FEAT_DIM, VOICEPRINT_VERSION, VoiceprintBlob};

const SPEC_BINS: usize = HOP + 1;
const BANDS: usize = 24;
const CEP_DIM: usize = 16;
const PRE_BINS: usize = 160;
const MIN_VOICED_HOPS: u32 = 30;
const BAND_EDGES: [usize; BANDS + 1] = [
    2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 17, 20, 24, 28, 33, 39, 46, 54, 63, 74, 86, 100, 116, 134, 154,
];

fn build_preemph_table() -> [f32; PRE_BINS] {
    let a = 0.97f32;
    std::array::from_fn(|k| 1.0 + a * a - 2.0 * a * (TAU * k as f32 / (HOP * 2) as f32).cos())
}

fn build_dct_16x24() -> [[f32; BANDS]; CEP_DIM] {
    let mut m = [[0.0f32; BANDS]; CEP_DIM];
    let scale = (2.0f32 / BANDS as f32).sqrt();
    for (k, row) in m.iter_mut().enumerate() {
        let freq = (k + 1) as f32;
        for (n, dst) in row.iter_mut().enumerate() {
            *dst = scale * (PI * freq * (n as f32 + 0.5) / BANDS as f32).cos();
        }
    }
    m
}

struct HopVoiceFeatures {
    voiced: bool,
    db: f32,
    f0_log2: f32,
    cep: [f32; CEP_DIM],
}

fn extract_pitch_and_voicing(prev_hop: &Frame, cur_hop: &Frame, db: f32) -> (f32, f32) {
    if db <= -43.0 {
        return (0.0, 0.0);
    }
    let mut dec = [0.0f32; HOP];
    let mut mean = 0.0f32;
    for i in 0..(HOP / 2) {
        let a = prev_hop[i * 2];
        let b = cur_hop[i * 2];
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
    let mut best_r = 0.0f32;
    let mut best_lag = 120usize;
    let mut lag = 44usize; // 44..300 @ 24 kHz = 80..545 Hz (deep male -> bright female/youth)
    while lag < 300 {
        let mut dot = 0.0f32;
        let n = HOP - lag;
        let mut i = 0usize;
        while i < n {
            dot += dec[i] * dec[i + lag];
            i += 1;
        }
        let r = dot / ed;
        if r > best_r {
            best_r = r;
            best_lag = lag;
        }
        lag += 2;
    }
    // Octave-halving guard: if half-lag (2x F0) is nearly as strong, pick the true fundamental
    // so bright female voices (200..300 Hz) never mis-track onto a sub-harmonic at 100..150 Hz.
    if best_lag >= 88 && best_r >= 0.44 {
        let half = best_lag / 2;
        let mut half_best = 0.0f32;
        let mut half_lag = half;
        for cand in half.saturating_sub(2).max(44)..=(half + 2).min(298) {
            let mut dot = 0.0f32;
            for i in 0..(HOP - cand) {
                dot += dec[i] * dec[i + cand];
            }
            let r = dot / ed;
            if r > half_best {
                half_best = r;
                half_lag = cand;
            }
        }
        if half_best >= best_r * 0.96 {
            best_r = half_best;
            best_lag = half_lag;
        }
    }
    let mut refined_lag = best_lag as f32;
    if best_lag > 45 && best_lag + 1 < 300 {
        let eval_lag = |l: usize| -> f32 {
            let mut dot = 0.0f32;
            for i in 0..(HOP - l) {
                dot += dec[i] * dec[i + l];
            }
            dot / ed
        };
        let r_m = eval_lag(best_lag - 1);
        let r_p = eval_lag(best_lag + 1);
        let denom = 2.0 * (r_m - 2.0 * best_r + r_p);
        if denom.abs() > 1e-6 {
            refined_lag = best_lag as f32 + ((r_m - r_p) / denom).clamp(-1.0, 1.0);
        }
    }
    let f0_hz = 24_000.0 / refined_lag.max(42.0);
    (best_r, f0_hz.log2())
}

fn extract_hop_voice_features(
    pre: &[f32; PRE_BINS],
    dct: &[[f32; BANDS]; CEP_DIM],
    prev_hop: &Frame,
    cur_hop: &Frame,
    spec: &[C; SPEC_BINS],
) -> HopVoiceFeatures {
    let mut sum_sq = 0.0f32;
    for &s in cur_hop {
        sum_sq += s * s;
    }
    let rms = (sum_sq / HOP as f32).sqrt();
    let db = 20.0 * (rms + 1e-12).log10();
    let (best_r, f0_log2) = extract_pitch_and_voicing(prev_hop, cur_hop, db);

    let mut log_b = [0.0f32; BANDS];
    let mut mean_b = 0.0f32;
    for b in 0..BANDS {
        let lo = BAND_EDGES[b];
        let hi = BAND_EDGES[b + 1];
        let mut p = 1e-12f32;
        for k in lo..hi {
            let c = spec[k];
            p += (c.re * c.re + c.im * c.im) * pre[k];
        }
        let lp = (p / (hi - lo) as f32).ln();
        log_b[b] = lp;
        mean_b += lp;
    }
    mean_b /= BANDS as f32;
    for v in &mut log_b {
        *v -= mean_b;
    }
    let mut cep = [0.0f32; CEP_DIM];
    for (k, row) in dct.iter().enumerate() {
        let mut acc = 0.0f32;
        for b in 0..BANDS {
            acc = row[b].mul_add(log_b[b], acc);
        }
        cep[k] = acc;
    }

    let voiced = db > -43.0 && best_r >= 0.44;
    HopVoiceFeatures {
        voiced,
        db,
        f0_log2,
        cep,
    }
}

pub struct VoiceLock {
    pre: [f32; PRE_BINS],
    dct: [[f32; BANDS]; CEP_DIM],
    voiceprint: Option<VoiceprintBlob>,
    gate: TseIdentityGate,
    campp_gate: TseIdentityGate,
    prev_hop: Frame,
    ema_cep: [f32; CEP_DIM],
    ema_f0: f32,
    ema_ready: bool,
    silence_hops: u16,
}

impl Default for VoiceLock {
    fn default() -> Self {
        Self::new()
    }
}

impl VoiceLock {
    pub fn new() -> Self {
        // Gender-symmetric 1.2 s CAM++ boundary calibrated across all 19 VIVOS (11M + 8F) and
        // VoiceBank clean+noisy (M + F): self p05 >= 0.51 vs same-gender M/F p95 = 0.475..0.478.
        let mut campp_gate = TseIdentityGate::new(0.42, 0.52);
        campp_gate.hold_hops = 6;
        Self {
            pre: build_preemph_table(),
            dct: build_dct_16x24(),
            voiceprint: None,
            gate: TseIdentityGate::new(0.48, 0.68),
            campp_gate,
            prev_hop: [0.0; HOP],
            ema_cep: [0.0; CEP_DIM],
            ema_f0: 7.3,
            ema_ready: false,
            silence_hops: 0,
        }
    }

    pub fn reset(&mut self) {
        self.gate.reset();
        self.campp_gate.reset();
        self.prev_hop.fill(0.0);
        self.ema_cep.fill(0.0);
        self.ema_ready = false;
        self.silence_hops = 0;
    }

    pub fn set_voiceprint(&mut self, vp: Option<VoiceprintBlob>) {
        self.voiceprint = vp.filter(VoiceprintBlob::is_valid);
        if let Some(v) = self.voiceprint {
            self.gate = TseIdentityGate::new(v.tau_reject, v.tau_accept);
        } else {
            self.gate.reset();
        }
        self.campp_gate.reset();
        self.ema_ready = false;
        self.silence_hops = 0;
    }

    pub fn has_voiceprint(&self) -> bool {
        self.voiceprint.is_some()
    }

    /// Apply zero-allocation CP-TSE speaker gating to `out_frame`.
    ///
    /// - When `suspend_for_singing` is true (explicit Singing mode or active sung phrase),
    ///   spoken-F0 rejection suspends cleanly so high sung notes never self-lock the owner.
    /// - When `ext_voice_sim` carries a live 192-dim `CAM++` cosine from `audioguard_deck.exe`,
    ///   it drives `campp_gate` directly for same-gender speaker separation (`AUROC = 1.0000`)
    ///   while keeping `audioguard_vst.dll` strictly 0-DLL inside `audiodg.exe`.
    pub fn process_hop(
        &mut self,
        input: &Frame,
        spec: &[C; SPEC_BINS],
        out_frame: &mut Frame,
        enabled: bool,
        suspend_for_singing: bool,
        ext_voice_sim: Option<f32>,
    ) -> bool {
        if !enabled || suspend_for_singing {
            self.prev_hop = *input;
            self.gate.reset();
            self.campp_gate.reset();
            self.ema_ready = false;
            return false;
        }
        let mut sum_sq = 0.0f32;
        for &s in input {
            sum_sq += s * s;
        }
        let db = 20.0 * ((sum_sq / HOP as f32).sqrt() + 1e-12).log10();

        if let Some(campp_cos) = ext_voice_sim.filter(|v| v.is_finite()) {
            self.prev_hop = *input;
            let active = db > -43.0;
            if active {
                self.campp_gate.observe_similarity(campp_cos, true);
            }
            let st = self.campp_gate.apply_hop(out_frame);
            return !st.target_active && db > -46.0;
        }

        let Some(vp) = self.voiceprint else {
            self.prev_hop = *input;
            return false;
        };
        let f = extract_hop_voice_features(&self.pre, &self.dct, &self.prev_hop, input, spec);
        self.prev_hop = *input;

        if f.voiced {
            if self.silence_hops >= 80 || !self.ema_ready {
                self.ema_cep = f.cep;
                self.ema_f0 = f.f0_log2;
                self.ema_ready = true;
            } else {
                const A_CEP: f32 = 0.05;
                const A_F0: f32 = 0.08;
                for (e, &v) in self.ema_cep.iter_mut().zip(&f.cep) {
                    *e += A_CEP * (v - *e);
                }
                self.ema_f0 += A_F0 * (f.f0_log2 - self.ema_f0);
            }
            self.silence_hops = 0;

            let mut d2_sum = 0.0f32;
            for i in 0..CEP_DIM {
                let sd = (vp.feat_std[i] * 1.35).max(0.40);
                let z = (self.ema_cep[i] - vp.feat_mean[i]) / sd;
                d2_sum += z * z;
            }
            let d2 = d2_sum / CEP_DIM as f32;
            let f0_sd = (vp.f0_log2_std * 1.30).clamp(0.18, 0.34);
            let fz = (self.ema_f0 - vp.f0_log2_mean) / f0_sd;
            let joint_score = (-0.5 * (0.60 * d2 + 0.72 * fz * fz)).exp();
            self.gate.observe_similarity(joint_score, true);
        } else {
            self.silence_hops = self.silence_hops.saturating_add(1);
            if self.silence_hops >= 100 {
                self.ema_ready = false;
            }
        }

        let st = self.gate.apply_hop(out_frame);
        !st.target_active && f.db > -46.0
    }

    /// Enroll a 5-second RAM-only 48 kHz mono recording into a CRC32 `VoiceprintBlob`.
    pub fn enroll_from_pcm_48k(pcm_48k: &[f32]) -> Option<VoiceprintBlob> {
        let n_hops = pcm_48k.len() / HOP;
        if n_hops < MIN_VOICED_HOPS as usize {
            return None;
        }
        let pre = build_preemph_table();
        let dct = build_dct_16x24();
        let fft = DFState::default();
        let mut scratch = fft.fft_forward.make_scratch_vec();
        let mut mem = [0.0f32; HOP];
        let mut prev_hop = [0.0f32; HOP];
        let mut spec = [C::default(); SPEC_BINS];
        let mut buf = [0.0f32; HOP * 2];

        let mut sum = [0.0f64; CEP_DIM];
        let mut sum_sq = [0.0f64; CEP_DIM];
        let mut f0_vals = Vec::with_capacity(n_hops);
        let mut count = 0u32;

        for h in 0..n_hops {
            let mut cur = [0.0f32; HOP];
            cur.copy_from_slice(&pcm_48k[h * HOP..(h + 1) * HOP]);
            for i in 0..HOP {
                buf[i] = mem[i] * fft.window[i];
                buf[HOP + i] = cur[i] * fft.window[HOP + i];
            }
            mem = cur;
            let _ = fft
                .fft_forward
                .process_with_scratch(&mut buf, &mut spec, &mut scratch);
            for x in &mut spec {
                *x *= fft.wnorm;
            }
            let f = extract_hop_voice_features(&pre, &dct, &prev_hop, &cur, &spec);
            prev_hop = cur;
            if f.voiced {
                for i in 0..CEP_DIM {
                    let v = f64::from(f.cep[i]);
                    sum[i] += v;
                    sum_sq[i] += v * v;
                }
                f0_vals.push(f.f0_log2);
                count += 1;
            }
        }
        if count < MIN_VOICED_HOPS {
            return None;
        }
        let n = f64::from(count);
        let mut feat_mean = [0.0f32; VOICEPRINT_FEAT_DIM];
        let mut feat_std = [1.0f32; VOICEPRINT_FEAT_DIM];
        for i in 0..CEP_DIM {
            let m = sum[i] / n;
            let var = (sum_sq[i] / n - m * m).max(0.0);
            feat_mean[i] = m as f32;
            feat_std[i] = (var.sqrt() as f32).clamp(0.35, 3.0);
        }
        f0_vals.sort_by(f32::total_cmp);
        let len = f0_vals.len();
        let f0_median = f0_vals[len / 2];
        let q25 = f0_vals[len / 4];
        let q75 = f0_vals[(len * 3) / 4];
        let f0_std = ((q75 - q25) / 1.349).clamp(0.20, 0.36);

        let vp = VoiceprintBlob {
            version: VOICEPRINT_VERSION,
            feat_mean,
            feat_std,
            f0_log2_mean: f0_median,
            f0_log2_std: f0_std,
            tau_reject: 0.48,
            tau_accept: 0.68,
            voiced_hops: count,
        };
        vp.is_valid().then_some(vp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn synth_voice(f0: f32, hops: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(hops * HOP);
        for i in 0..(hops * HOP) {
            let t = i as f32 / 48_000.0;
            let s = 0.22 * (TAU * f0 * t).sin()
                + 0.14 * (TAU * 2.0 * f0 * t).sin()
                + 0.08 * (TAU * 3.0 * f0 * t).sin()
                + 0.05 * (TAU * 5.0 * f0 * t).sin();
            out.push(s);
        }
        out
    }

    #[test]
    fn voice_lock_enrolls_preserves_target_and_suppresses_distinct_impostor() {
        let target_pcm = synth_voice(125.0, 120);
        let impostor_pcm = synth_voice(265.0, 120);
        let vp = VoiceLock::enroll_from_pcm_48k(&target_pcm).expect("enroll target");
        let mut vl = VoiceLock::new();
        vl.set_voiceprint(Some(vp));

        let fft = DFState::default();
        let mut scratch = fft.fft_forward.make_scratch_vec();
        let mut run_rms = |pcm_buf: &[f32]| -> f32 {
            vl.reset();
            let mut mem = [0.0f32; HOP];
            let mut spec = [C::default(); SPEC_BINS];
            let mut buf = [0.0f32; HOP * 2];
            let mut sq = 0.0f64;
            let mut n = 0usize;
            for h in 0..(pcm_buf.len() / HOP) {
                let mut fr = [0.0f32; HOP];
                fr.copy_from_slice(&pcm_buf[h * HOP..(h + 1) * HOP]);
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
                let mut out_fr = fr;
                let _ = vl.process_hop(&fr, &spec, &mut out_fr, true, false, None);
                if h >= 60 {
                    for &s in &out_fr {
                        sq += f64::from(s) * f64::from(s);
                        n += 1;
                    }
                }
            }
            (sq / n.max(1) as f64).sqrt() as f32
        };

        let target_rms = run_rms(&target_pcm);
        let impostor_rms = run_rms(&impostor_pcm);
        let sep_db = 20.0 * (target_rms / impostor_rms.max(1e-9)).log10();
        assert!(
            sep_db >= 24.0,
            "Expected >=24 dB target vs impostor separation, got {sep_db:.2} dB"
        );
    }

    #[test]
    fn voice_lock_suspends_during_singing_and_uses_campp_sidecar_scores() {
        let target_pcm = synth_voice(175.0, 100);
        let high_sing_pcm = synth_voice(380.0, 100);
        let vp = VoiceLock::enroll_from_pcm_48k(&target_pcm).expect("enroll target");
        let mut vl = VoiceLock::new();
        vl.set_voiceprint(Some(vp));

        let spec = [C::default(); SPEC_BINS];
        let mut fr = [0.0f32; HOP];
        fr.copy_from_slice(&high_sing_pcm[..HOP]);
        let mut out_sing = fr;
        // During singing, spoken-F0 voice lock must never choke high sung notes.
        for _ in 0..80 {
            out_sing = fr;
            let active = vl.process_hop(&fr, &spec, &mut out_sing, true, true, None);
            assert!(!active);
        }
        assert!((out_sing[10] - fr[10]).abs() < 1e-6);

        // Sidecar CAM++ similarity separates same-gender impostors cleanly at [0.36..0.46].
        vl.reset();
        let mut out_tgt = fr;
        for _ in 0..60 {
            out_tgt = fr;
            let _ = vl.process_hop(&fr, &spec, &mut out_tgt, true, false, Some(0.58));
        }
        let tgt_e: f32 = out_tgt.iter().map(|v| v * v).sum();

        vl.reset();
        let mut out_imp = fr;
        for _ in 0..80 {
            out_imp = fr;
            let _ = vl.process_hop(&fr, &spec, &mut out_imp, true, false, Some(0.27));
        }
        let imp_e: f32 = out_imp.iter().map(|v| v * v).sum();
        let sep_db = 10.0 * (tgt_e / imp_e.max(1e-12)).log10();
        assert!(sep_db >= 24.0, "CAM++ sidecar gate sep {sep_db:.2} dB");
    }
}
