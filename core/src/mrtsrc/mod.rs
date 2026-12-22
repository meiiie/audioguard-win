//! Phase 34 — HarmonicShield v7 (`SF-MRTSRC`):
//! Subharmonic-Free Multi-Resolution Temporal-Spectral Residual Correction
//! with Phase-Aligned 4-Frame Coherent Harmonic Filtering and IVR-Gated Clean Bypass.
//!
//! Pure Rust, `#![forbid(unsafe_code)]`, 0 external dependencies, 0 heap allocations on the
//! real-time audio path, and `0.00 ms` extra algorithmic lookahead (reuses the backbone's
//! native 960-sample analysis/synthesis window while computing a causal 4x-decimated
//! 512-point trailing FFT at 12 kHz for `23.4375 Hz` bin spacing).

mod coherent;
mod dsp;
mod pitch;
#[cfg(test)]
mod tests;

use coherent::CoherentState;
use dsp::{
    BINS_L, DECIM, DECIM_FIR, DF_STFT, EPS, FIR_LEN, H_WIN, HALF_L, HOP_L, INV_Q25_EXP, LUT_LEN,
    MAX_M, N_LONG, SB, SCAN_L, median_small, quickselect_f32,
};
pub use dsp::{MR_BINS, MR_HOP, RealFft512};
use pitch::detect_pitch_long;
use std::f32::consts::TAU;

/// Frozen Phase 34 `HarmonicShield v7` (`SF-MRTSRC`) zero-allocation processor.
pub struct HarmonicShieldV7 {
    fft: RealFft512,
    hann_long: [f32; N_LONG],
    win_lut: [f32; LUT_LEN],
    phase_re: [f32; SB + 4],
    phase_im: [f32; SB + 4],

    // Causal x4 decimator & 512-pt 12 kHz trailing ring
    fir_hist: [f32; FIR_LEN - 1],
    long_ring: [f32; N_LONG],
    fft_re: [f32; HALF_L],
    fft_im: [f32; HALF_L],
    fft_out: [[f32; 2]; BINS_L],

    // 6-frame causal temporal spectral ring
    u_ring: [[f32; SB]; 6],
    u_count: usize,

    // Harmonic-exclusion MCRA stationary floor
    s_smooth: [f32; SB],
    min_sub: [[f32; SB]; 5],
    sub_cur: [f32; SB],
    sub_idx: usize,
    sub_hop: usize,
    n_mcra: [f32; SB],
    mcra_init: bool,

    // Always-updating clipped broadband valley baseline
    b_floor: f32,
    b_init: bool,
    prev_v: f32,
    click_run: u8,

    // Decoupled pitch & singing authorization state
    hop_idx: u64,
    prev_f0: f32,
    pitch_miss_hops: u16,
    streak: u16,
    ttl: u8,
    phrase_ttl: u8,
    auth_smooth: f32,
    clean_streak: u8,
    f0_hist: [f32; H_WIN],
    hist_len: usize,
    hist_pos: usize,

    // Continuously-integrated phase clock & 4-frame coherent harmonic ring
    phi_clock: f64,
    coh: CoherentState,
}

impl Default for HarmonicShieldV7 {
    fn default() -> Self {
        Self::new_vorbis()
    }
}

impl HarmonicShieldV7 {
    /// Construct for native DeepFilterNet3 Vorbis-960 analysis/synthesis window (`n_c = 479.5`).
    pub fn new_vorbis() -> Self {
        Self::build(true)
    }

    /// Construct for periodic Hann-960 analysis/synthesis window (`n_c = 480.0`, e.g., RNNoise plugin).
    pub fn new_hann() -> Self {
        Self::build(false)
    }

    fn build(vorbis: bool) -> Self {
        let mut hann_long = [0.0f32; N_LONG];
        for (i, slot) in hann_long.iter_mut().enumerate() {
            *slot = 0.5 * (1.0 - (TAU * (i as f32) / (N_LONG as f32)).cos());
        }
        let n_stft = 960usize;
        let nc: f64 = if vorbis { 479.5 } else { 480.0 };
        let mut w = [0.0f64; 960];
        let mut wsum = 0.0f64;
        for (i, slot) in w.iter_mut().enumerate() {
            let wi = if vorbis {
                let s = (0.5 * std::f64::consts::PI * ((i as f64) + 0.5) / 480.0).sin();
                (0.5 * std::f64::consts::PI * s * s).sin()
            } else {
                0.5 * (1.0 - (std::f64::consts::TAU * (i as f64) / (n_stft as f64)).cos())
            };
            *slot = wi;
            wsum += wi;
        }
        let mut win_lut = [0.0f32; LUT_LEN];
        for (idx, slot) in win_lut.iter_mut().enumerate() {
            let d = (idx as f64) * 0.025;
            let mut acc = 0.0f64;
            for (i, &wi) in w.iter().enumerate() {
                acc += wi * (std::f64::consts::TAU * d * ((i as f64) - nc) / (n_stft as f64)).cos();
            }
            *slot = (acc / wsum) as f32;
        }
        let mut phase_re = [0.0f32; SB + 4];
        let mut phase_im = [0.0f32; SB + 4];
        for k in 0..(SB + 4) {
            let ang = -std::f64::consts::TAU * (k as f64) * nc / (n_stft as f64);
            phase_re[k] = ang.cos() as f32;
            phase_im[k] = ang.sin() as f32;
        }
        Self {
            fft: RealFft512::new(),
            hann_long,
            win_lut,
            phase_re,
            phase_im,
            fir_hist: [0.0; FIR_LEN - 1],
            long_ring: [0.0; N_LONG],
            fft_re: [0.0; HALF_L],
            fft_im: [0.0; HALF_L],
            fft_out: [[0.0; 2]; BINS_L],
            u_ring: [[0.0; SB]; 6],
            u_count: 0,
            s_smooth: [0.0; SB],
            min_sub: [[1e30; SB]; 5],
            sub_cur: [1e30; SB],
            sub_idx: 0,
            sub_hop: 0,
            n_mcra: [0.0; SB],
            mcra_init: false,
            b_floor: 0.0,
            b_init: false,
            prev_v: 0.0,
            click_run: 0,
            hop_idx: 0,
            prev_f0: 0.0,
            pitch_miss_hops: 0,
            streak: 0,
            ttl: 0,
            phrase_ttl: 0,
            auth_smooth: 0.0,
            clean_streak: 0,
            f0_hist: [0.0; H_WIN],
            hist_len: 0,
            hist_pos: 0,
            phi_clock: 0.0,
            coh: CoherentState::new(),
        }
    }

    pub fn reset(&mut self) {
        self.fir_hist.fill(0.0);
        self.long_ring.fill(0.0);
        for row in &mut self.u_ring {
            row.fill(0.0);
        }
        self.u_count = 0;
        self.s_smooth.fill(0.0);
        for row in &mut self.min_sub {
            row.fill(1e30);
        }
        self.sub_cur.fill(1e30);
        self.sub_idx = 0;
        self.sub_hop = 0;
        self.n_mcra.fill(0.0);
        self.mcra_init = false;
        self.b_floor = 0.0;
        self.b_init = false;
        self.prev_v = 0.0;
        self.click_run = 0;
        self.hop_idx = 0;
        self.prev_f0 = 0.0;
        self.pitch_miss_hops = 0;
        self.streak = 0;
        self.ttl = 0;
        self.phrase_ttl = 0;
        self.auth_smooth = 0.0;
        self.clean_streak = 0;
        self.f0_hist.fill(0.0);
        self.hist_len = 0;
        self.hist_pos = 0;
        self.phi_clock = 0.0;
        self.coh.reset();
    }

    #[inline]
    fn eval_lut(win_lut: &[f32; LUT_LEN], delta: f32) -> f32 {
        let ad = delta.abs();
        if ad >= 1.60 {
            return 0.0;
        }
        let pos = ad * 40.0;
        let idx = pos as usize;
        let frac = pos - (idx as f32);
        if idx >= LUT_LEN - 1 {
            win_lut[LUT_LEN - 1]
        } else {
            win_lut[idx] * (1.0 - frac) + win_lut[idx + 1] * frac
        }
    }

    #[inline]
    fn lut_w(&self, delta: f32) -> f32 {
        Self::eval_lut(&self.win_lut, delta)
    }

    /// Process one 480-sample (10 ms) hop directly in-place on `enhanced_spec` (`0` heap allocs,
    /// `0 ms` extra lookahead). Returns the continuous singing authorization level in `[0, 1]`.
    pub fn process_frame(
        &mut self,
        hop_pcm: &[f32; MR_HOP],
        raw_spec: &[[f32; 2]; MR_BINS],
        enhanced_spec: &mut [[f32; 2]; MR_BINS],
    ) -> f32 {
        // Frozen v7-SEAL2 hyperparameters (locked strictly on Dev-10!)
        const ONSET_ARM: u16 = 5;
        const ONSET_PHRASE: u16 = 1;
        const ERASURE_ARM: f32 = 0.40;
        const ERASURE_MILD: f32 = 0.56;
        const ERASURE_SUSTAIN: f32 = 0.68;
        const RSTD_MAX: f32 = 0.052;
        const RSTD_MILD_MAX: f32 = 0.012;
        const GLIDE_DRIFT_MIN: f32 = 0.080;
        const GLIDE_RATIO_MAX: f32 = 0.78;
        const CRYSTAL_RSTD_MIN: f32 = 0.000_45;
        const CRYSTAL_HOPS: usize = 6;
        const M3_MAX_NOISY: f32 = 0.88;
        const CLEAN_IVR_DB: f32 = 30.0;
        const CLEAN_BLEND_MAX: f32 = 0.98;
        const HARMONIC_COMB_ONLY: f32 = 0.82;
        const MCRA_WEIGHT: f32 = 0.52;
        const TTL_MAX: u8 = 5;
        const PHRASE_TTL_MAX: u8 = 10;
        const Q_MULT: f32 = 1.48;
        const MIN_VOC_RATIO: f32 = 0.38;
        const MIN_LO_RATIO: f32 = 0.28;

        self.hop_idx = self.hop_idx.saturating_add(1);

        // 1. Causal x4 decimation -> 512-pt trailing Hann FFT at 12 kHz (df = 23.4375 Hz)
        let mut ext = [0.0f32; MR_HOP + FIR_LEN - 1];
        ext[..FIR_LEN - 1].copy_from_slice(&self.fir_hist);
        for (dst, &s) in ext[FIR_LEN - 1..].iter_mut().zip(hop_pcm) {
            *dst = if s.is_finite() {
                s.clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }
        self.fir_hist
            .copy_from_slice(&ext[MR_HOP..MR_HOP + FIR_LEN - 1]);

        self.long_ring.copy_within(HOP_L..N_LONG, 0);
        for j in 0..HOP_L {
            let base = j * DECIM;
            let mut acc = 0.0f32;
            for (t, &c) in DECIM_FIR.iter().enumerate() {
                acc += ext[base + t] * c;
            }
            self.long_ring[N_LONG - HOP_L + j] = acc;
        }

        let mut win_in = [0.0f32; N_LONG];
        for ((dst, &sample), &w) in win_in.iter_mut().zip(&self.long_ring).zip(&self.hann_long) {
            *dst = sample * w;
        }
        self.fft.forward(
            &win_in,
            &mut self.fft_re,
            &mut self.fft_im,
            &mut self.fft_out,
        );

        let mut pl = [0.0f32; SCAN_L];
        for (dst, &[r, i]) in pl.iter_mut().zip(&self.fft_out[..SCAN_L]) {
            *dst = r * r + i * i;
        }

        let pe = detect_pitch_long(&pl, self.prev_f0, self.phrase_ttl);
        let best_f0 = pe.best_f0;
        let best_locks = pe.best_locks;
        let ivr_db = pe.ivr_db;
        let strong_pitch = pe.strong_pitch;
        let pitch_ok = pe.pitch_ok;

        // 2. Synthesis STFT powers & noise PSD (25-bin Q_0.25 + 6-frame temporal median + MCRA)
        let mut raw_clean = [[0.0f32; 2]; SB];
        let mut enh_clean = [[0.0f32; 2]; SB];
        let mut p_in = [0.0f32; SB];
        let mut p_en = [0.0f32; SB];
        for k in 0..SB {
            let xr = if raw_spec[k][0].is_finite() {
                raw_spec[k][0]
            } else {
                0.0
            };
            let xi = if raw_spec[k][1].is_finite() {
                raw_spec[k][1]
            } else {
                0.0
            };
            let dr = if enhanced_spec[k][0].is_finite() {
                enhanced_spec[k][0]
            } else {
                0.0
            };
            let di = if enhanced_spec[k][1].is_finite() {
                enhanced_spec[k][1]
            } else {
                0.0
            };
            raw_clean[k] = [xr, xi];
            enh_clean[k] = [dr, di];
            if !enhanced_spec[k][0].is_finite() || !enhanced_spec[k][1].is_finite() {
                enhanced_spec[k] = [dr, di];
            }
            p_in[k] = xr * xr + xi * xi;
            p_en[k] = dr * dr + di * di;
        }
        let mut q_loc = [0.0f32; SB];
        let mut w25 = [0.0f32; 25];
        for (k, slot) in q_loc.iter_mut().enumerate() {
            for (j, ws) in w25.iter_mut().enumerate() {
                let idx = (k as isize + j as isize - 12).clamp(0, (SB - 1) as isize) as usize;
                *ws = p_in[idx];
            }
            *slot = quickselect_f32(&mut w25, 6) * INV_Q25_EXP;
        }

        let slot_u = self.u_count % 6;
        self.u_ring[slot_u][0] = p_in[0];
        self.u_ring[slot_u][SB - 1] = p_in[SB - 1];
        for k in 1..(SB - 1) {
            self.u_ring[slot_u][k] = p_in[k] + 0.5 * (p_in[k - 1] + p_in[k + 1]);
        }
        self.u_count += 1;
        let n_u = self.u_count.min(6);
        let mut t_med = [0.0f32; SB];
        let mut tbuf = [0.0f32; 6];
        for (k, slot) in t_med.iter_mut().enumerate() {
            for (r, tb) in tbuf.iter_mut().enumerate().take(n_u) {
                *tb = self.u_ring[r][k];
            }
            *slot = median_small(&mut tbuf[..n_u]);
        }

        // Harmonic-exclusion MCRA
        if !self.mcra_init {
            self.s_smooth = p_in;
            self.n_mcra = q_loc;
            self.sub_cur = p_in;
            for row in &mut self.min_sub {
                *row = p_in;
            }
            self.mcra_init = true;
        } else {
            for (k, &pin_k) in p_in.iter().enumerate() {
                self.s_smooth[k] = 0.80 * self.s_smooth[k] + 0.20 * pin_k;
                if self.s_smooth[k] < self.sub_cur[k] {
                    self.sub_cur[k] = self.s_smooth[k];
                }
            }
            self.sub_hop += 1;
            if self.sub_hop >= 10 {
                self.min_sub[self.sub_idx] = self.sub_cur;
                self.sub_idx = (self.sub_idx + 1) % 5;
                self.sub_cur.fill(1e30);
                self.sub_hop = 0;
            }
            for (k, &pin_k) in p_in.iter().enumerate() {
                let mut m_min = self.sub_cur[k];
                for r in 0..5 {
                    if self.min_sub[r][k] < m_min {
                        m_min = self.min_sub[r][k];
                    }
                }
                let mut p_pres = ((self.s_smooth[k] / (m_min + EPS) - 1.5) / 3.5).clamp(0.0, 1.0);
                if pitch_ok && best_f0 >= 85.0 {
                    let khz = (k as f32) * DF_STFT;
                    let m_near = (khz / best_f0).round().max(1.0);
                    if (khz - m_near * best_f0).abs() < 68.0 {
                        p_pres = 1.0 - (1.0 - p_pres) * 0.08;
                    }
                }
                let beta = 0.15 * (1.0 - p_pres) + 0.002 * p_pres;
                self.n_mcra[k] =
                    (1.0 - beta) * self.n_mcra[k] + beta * pin_k.min(4.0 * self.n_mcra[k] + EPS);
            }
        }

        let mut n_eff = [0.0f32; SB];
        for k in 0..SB {
            n_eff[k] = q_loc[k].max(MCRA_WEIGHT * self.n_mcra[k]);
        }

        // Clipped always-updating broadband valley floor
        let v_now: f32 = q_loc[10..150].iter().sum::<f32>() / 140.0;
        if !self.b_init {
            self.b_floor = v_now.max(1e-16);
            self.prev_v = v_now;
            self.b_init = true;
        }
        let is_bb_impulse = v_now > 6.0 * self.b_floor
            && v_now > 4.0 * (self.prev_v + EPS)
            && self.click_run < 2
            && ivr_db < 26.0;
        self.click_run = if is_bb_impulse { self.click_run + 1 } else { 0 };
        if v_now < self.b_floor {
            self.b_floor += 0.25 * (v_now - self.b_floor);
        } else {
            self.b_floor += 0.08 * (v_now - self.b_floor).min(3.0 * self.b_floor);
        }
        self.prev_v = v_now;

        // Continuously advance phase clock (NEVER stale!)
        let f_for_phi = if pitch_ok { best_f0 } else { self.prev_f0 };
        if f_for_phi >= 85.0 {
            let f_pc = if self.prev_f0 >= 85.0 {
                self.prev_f0
            } else {
                f_for_phi
            };
            self.phi_clock = (self.phi_clock
                + std::f64::consts::PI * 0.01 * ((f_pc + f_for_phi) as f64))
                % std::f64::consts::TAU;
        }

        // 3. Matched-filter harmonic erasure ratio E_t & vocal ratios
        let tot_e: f32 = p_in[2..SB].iter().sum::<f32>() + EPS;
        let voc_e: f32 = p_in[2..96].iter().sum::<f32>();
        let lo_e: f32 = p_in[2..50].iter().sum::<f32>();
        let mut max_3 = 0.0f32;
        for k in 2..96 {
            let s3 = p_in[k - 1] + p_in[k] + p_in[k + 1];
            if s3 > max_3 {
                max_3 = s3;
            }
        }
        let m3_ratio = max_3 / (voc_e + EPS);

        let mut e_t = 1.0f32;
        if pitch_ok && best_f0 >= 85.0 {
            let max_m_e = ((7800.0 / best_f0) as usize).min(MAX_M);
            let (mut num_e, mut den_e) = (0.0f32, 0.0f32);
            for m in 1..=max_m_e {
                let bm = (m as f32) * best_f0 / DF_STFT;
                let c = bm.round() as isize;
                if !(2..(SB as isize - 1)).contains(&c) {
                    continue;
                }
                let lo = (c - 1).max(1) as usize;
                let hi = (c + 1).min((SB - 1) as isize) as usize;
                let (mut su, mut zr, mut zi, mut dr, mut di) =
                    (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for k in lo..=hi {
                    let w = self.lut_w(bm - (k as f32));
                    let ur = self.phase_re[k] * w;
                    let ui = self.phase_im[k] * w;
                    su += ur * ur + ui * ui;
                    let [xr, xi] = raw_clean[k];
                    let [er, ei] = enh_clean[k];
                    zr += ur * xr + ui * xi;
                    zi += ur * xi - ui * xr;
                    dr += ur * er + ui * ei;
                    di += ur * ei - ui * er;
                }
                if su < 1e-6 {
                    continue;
                }
                let inv_s = 1.0 / su;
                zr *= inv_s;
                zi *= inv_s;
                dr *= inv_s;
                di *= inv_s;
                let z2 = zr * zr + zi * zi;
                let d2 = dr * dr + di * di;
                let rm = n_eff[c as usize] * inv_s;
                let sp = (z2 - rm).max(0.0);
                let wm = sp / (sp + rm + EPS);
                num_e += wm * d2.min(sp);
                den_e += wm * sp;
            }
            if den_e > 1e-20 {
                e_t = num_e / den_e;
            }
        }

        // Update decoupled pitch history BEFORE authorization!
        if pitch_ok {
            self.pitch_miss_hops = 0;
            let jump = if self.prev_f0 >= 85.0 {
                (best_f0 / self.prev_f0).ln().abs()
            } else {
                1.0
            };
            if self.prev_f0 >= 85.0 && jump <= 0.14 {
                self.streak = self.streak.saturating_add(1).min(255);
                self.hist_len = (self.hist_len + 1).min(H_WIN);
            } else {
                self.streak = 1;
                self.hist_len = 1;
                self.coh.invalidate();
            }
            self.f0_hist[self.hist_pos] = best_f0.ln();
            self.hist_pos = (self.hist_pos + 1) % H_WIN;
            self.prev_f0 = best_f0;
        } else {
            self.streak = 0;
            self.hist_len = 0;
            self.coh.invalidate();
            self.pitch_miss_hops = self.pitch_miss_hops.saturating_add(1);
            // Expire historical F0 after PHRASE_TTL_MAX silent/unpitched hops (100 ms)
            if self.pitch_miss_hops > u16::from(PHRASE_TTL_MAX) {
                self.prev_f0 = 0.0;
            }
        }

        // 4. Vibrato-Safe & Siren/Crystal/DNS-Safe Pre-Arm Safety Gate
        let m3_ok =
            m3_ratio <= M3_MAX_NOISY || (ivr_db >= 28.0 && best_locks >= 3 && m3_ratio <= 0.992);
        let vocal_ok = voc_e > 1e-16
            && voc_e / tot_e >= MIN_VOC_RATIO
            && lo_e / (voc_e + EPS) >= MIN_LO_RATIO
            && m3_ok;

        let mut rstd = 0.0f32;
        let mut pitch_stable_ok = true;
        if self.hist_len >= 5 {
            let cnt = self.hist_len.min(12);
            let mut vals = [0.0f32; 12];
            let mut mean = 0.0f32;
            for (i, v) in vals.iter_mut().enumerate().take(cnt) {
                let idx = (self.hist_pos + H_WIN - 1 - i) % H_WIN;
                *v = self.f0_hist[idx];
                mean += *v;
            }
            mean /= cnt as f32;
            let mut var = 0.0f32;
            let mut path = 1e-9f32;
            for i in 0..cnt {
                let dv = vals[i] - mean;
                var += dv * dv;
                if i > 0 {
                    path += (vals[i] - vals[i - 1]).abs();
                }
            }
            rstd = (var / (cnt as f32)).sqrt();
            let drift = (vals[0] - vals[cnt - 1]).abs();
            let siren_sweep = drift > GLIDE_DRIFT_MIN && (drift / path) > GLIDE_RATIO_MAX;
            let too_unstable = rstd > RSTD_MAX;
            let crystal_osc = self.hist_len >= CRYSTAL_HOPS
                && (rstd < CRYSTAL_RSTD_MIN || (best_f0 > 700.0 && rstd < 0.0022));
            pitch_stable_ok = !siren_sweep && !too_unstable && !crystal_osc;
        }

        let is_ultra_clean = ivr_db >= CLEAN_IVR_DB + 2.0;
        let in_phrase = self.ttl > 0 || self.phrase_ttl > 0;
        let mut can_arm = false;
        let mut er_thresh = ERASURE_SUSTAIN;
        if pitch_ok && vocal_ok && pitch_stable_ok && !is_bb_impulse {
            if in_phrase {
                er_thresh = if is_ultra_clean {
                    0.94
                } else {
                    ERASURE_SUSTAIN
                };
                if e_t < er_thresh && self.streak >= ONSET_PHRASE {
                    can_arm = true;
                }
            } else if (e_t < ERASURE_ARM && self.streak >= ONSET_ARM)
                || (e_t < ERASURE_MILD
                    && self.streak >= (ONSET_ARM + 2)
                    && self.hist_len >= ((ONSET_ARM + 2) as usize)
                    && rstd <= RSTD_MILD_MAX)
            {
                can_arm = true;
            }
        }

        if can_arm {
            self.ttl = TTL_MAX;
            self.phrase_ttl = PHRASE_TTL_MAX;
        } else if !vocal_ok || !pitch_stable_ok || is_bb_impulse {
            self.ttl = 0;
            self.auth_smooth = 0.0;
            self.clean_streak = 0;
            self.phrase_ttl = self.phrase_ttl.saturating_sub(1);
        } else {
            self.ttl = self.ttl.saturating_sub(1);
            self.phrase_ttl = self.phrase_ttl.saturating_sub(1);
        }

        if self.ttl > 0 {
            let er_w = if pitch_ok {
                ((er_thresh - e_t) / 0.14).clamp(0.0, 1.0)
            } else {
                0.72
            };
            let auth_target = er_w
                * if pitch_ok {
                    1.0
                } else {
                    (self.ttl as f32) / (TTL_MAX as f32)
                };
            self.auth_smooth = if auth_target > self.auth_smooth {
                0.88 * auth_target + 0.12 * self.auth_smooth
            } else {
                0.65 * auth_target + 0.35 * self.auth_smooth
            };
        } else {
            self.auth_smooth = 0.0;
            self.clean_streak = 0;
        }

        if self.auth_smooth <= 0.02 {
            self.coh.invalidate();
            return 0.0;
        }

        // 5. Clean-Floor Formant Bypass check FIRST
        let mut clean_bypass_active = false;
        if pitch_ok && !is_bb_impulse {
            if ivr_db >= CLEAN_IVR_DB && self.auth_smooth > 0.25 {
                self.clean_streak = self.clean_streak.saturating_add(1).min(50);
            } else {
                self.clean_streak = self.clean_streak.saturating_sub(2);
            }
            clean_bypass_active = self.clean_streak >= 1;
        }

        // 6. Harmonic-Comb Temporal-Spectral Residual Correction (W * R * C)
        let mut w_k = [0.0f32; SB];
        let mut r_k = [0.0f32; SB];
        let mut yb_re = [0.0f32; SB];
        let mut yb_im = [0.0f32; SB];
        for k in 0..SB {
            let wk = (1.0 - Q_MULT * n_eff[k] / (p_in[k] + EPS)).clamp(0.0, 1.0);
            let rk = (1.0 - Q_MULT * n_eff[k] / (t_med[k] + EPS)).clamp(0.0, 1.0);
            w_k[k] = wk;
            r_k[k] = rk;
            let ck = (2.0 * t_med[k] / (p_in[k] + EPS)).sqrt().min(1.0);
            let mut al = if k >= 2 && p_in[k] > p_en[k] {
                self.auth_smooth * wk * rk * ck
            } else {
                0.0
            };
            if al > 0.0 && self.prev_f0 >= 85.0 && !clean_bypass_active {
                let khz = (k as f32) * DF_STFT;
                let m_near = (khz / self.prev_f0).round().max(1.0);
                let d_hz = (khz - m_near * self.prev_f0).abs();
                let sig = (0.034 * m_near * self.prev_f0).max(54.0);
                let h_win = (-0.5 * (d_hz / sig) * (d_hz / sig)).exp();
                al *= (1.0 - HARMONIC_COMB_ONLY) + HARMONIC_COMB_ONLY * h_win;
            }
            let [xr, xi] = raw_clean[k];
            let [dr, di] = enh_clean[k];
            yb_re[k] = dr + al * (xr - dr);
            yb_im[k] = di + al * (xi - di);
        }

        // 7. Phase-Aligned 4-Frame Coherent Harmonic Refinement (noisy regimes ONLY!)
        if pitch_ok && best_f0 >= 85.0 && !clean_bypass_active {
            let win_lut = &self.win_lut;
            self.coh.refine_frame(
                self.hop_idx,
                best_f0,
                strong_pitch,
                self.auth_smooth,
                self.phi_clock,
                &raw_clean,
                &n_eff,
                &w_k,
                &r_k,
                &self.phase_re,
                &self.phase_im,
                |delta| Self::eval_lut(win_lut, delta),
                &mut yb_re,
                &mut yb_im,
            );
        } else {
            self.coh.invalidate();
        }

        // 8. Clean-Floor Formant Bypass (0..8 kHz)
        if clean_bypass_active {
            let b_ramp = ((ivr_db - (CLEAN_IVR_DB - 2.0)) / 8.0).clamp(0.0, 1.0);
            let b_clean = (self.auth_smooth * b_ramp).min(CLEAN_BLEND_MAX);
            for k in 2..SB {
                let [xr, xi] = raw_clean[k];
                yb_re[k] = (1.0 - b_clean) * yb_re[k] + b_clean * xr;
                yb_im[k] = (1.0 - b_clean) * yb_im[k] + b_clean * xi;
            }
        }

        for k in 2..SB {
            enhanced_spec[k] = [yb_re[k], yb_im[k]];
        }
        self.auth_smooth
    }

    /// Expose last tracked fundamental frequency (Hz) for diagnostics/tests.
    pub fn last_f0_hz(&self) -> f32 {
        self.prev_f0
    }
}

/// Pure-Rust microbenchmark for `HarmonicShieldV7::process_frame` (`0` heap allocs), returning `µs/hop`.
pub fn benchmark_v7_us_per_hop(iters: usize) -> f64 {
    let mut shield = HarmonicShieldV7::new_vorbis();
    let mut hop = [0.0f32; MR_HOP];
    let mut raw = [[0.0f32; 2]; MR_BINS];
    let mut enh = [[0.0f32; 2]; MR_BINS];
    for (i, s) in hop.iter_mut().enumerate() {
        let t = (i as f32) / 48_000.0;
        *s = 0.25 * (TAU * 220.0 * t).sin()
            + 0.15 * (TAU * 440.0 * t).sin()
            + 0.10 * (TAU * 660.0 * t).sin();
    }
    for k in 2..SB {
        raw[k] = [
            0.5 * ((k as f32) * 0.3).cos(),
            0.5 * ((k as f32) * 0.3).sin(),
        ];
        enh[k] = [0.02 * raw[k][0], 0.02 * raw[k][1]];
    }
    for _ in 0..20 {
        std::hint::black_box(shield.process_frame(&hop, &raw, &mut enh));
    }
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        let mut e_copy = enh;
        std::hint::black_box(shield.process_frame(&hop, &raw, &mut e_copy));
    }
    t0.elapsed().as_secs_f64() * 1e6 / (iters.max(1) as f64)
}
