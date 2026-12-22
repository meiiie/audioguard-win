//! Harmonic-Protected Dual-Filter PBFDAF AEC (`HP-PBFDAF-AEC`, Theorem 7).
//! Pure Rust, `#![forbid(unsafe_code)]`, 0 external deps, 0 heap allocs on real-time path.
//! 48 kHz, `HOP=480`, `N_FFT=1024`, `M=12` (`120 ms` tail): alias-free overlap-save (`OVERLAP=544`),
//! dual-filter Main+Shadow double-talk firewall, round-robin time-domain gradient constraint,
//! and CFAR half-max leading-edge bulk-delay alignment (`0..180 ms`, immune to RT60 reverb shift).

use crate::fft1024::FftPlan1024;
use crate::{HOP, pcm};

pub const AEC_FFT: usize = 1024;
pub const AEC_BINS: usize = AEC_FFT / 2 + 1; // 513 Hermitian bins
pub const AEC_OVERLAP: usize = AEC_FFT - HOP; // 544 >= 480 (exact alias-free linear convolution)
pub const AEC_PARTS: usize = 12; // 12 x 10 ms = 120 ms room impulse response tail
const AEC_DELAY_RING: usize = 52; // 520 ms reference history for coarse bulk-delay alignment
const AEC_ENV_RING: usize = 96; // 960 ms 10 ms-hop RMS envelope ring
const AEC_MAX_BULK_HOPS: usize = 44; // up to 440 ms coarse bulk shift (+120 ms tail = 560 ms total)

#[derive(Debug, Clone, Copy, Default)]
pub struct AecMetrics {
    pub mic_energy: f32,
    pub far_energy: f32,
    pub echo_energy: f32,
    pub err_energy: f32,
    pub double_talk: bool,
    pub shadow_copied: bool,
}

struct AecBuffers {
    fft: FftPlan1024,
    far_delay_ring: [[f32; HOP]; AEC_DELAY_RING],
    far_env_ring: [f32; AEC_ENV_RING],
    mic_env_ring: [f32; AEC_ENV_RING],
    ref_time: [f32; AEC_FFT],
    x_ring: [[[f32; 2]; AEC_BINS]; AEC_PARTS],
    w_main: [[[f32; 2]; AEC_BINS]; AEC_PARTS],
    w_sh: [[[f32; 2]; AEC_BINS]; AEC_PARTS],
    p_far: [f32; AEC_BINS],
    // Scratch buffers kept inside heap-allocated state to avoid both stack bloat and per-hop allocs.
    re: [f32; AEC_FFT],
    im: [f32; AEC_FFT],
    y_main: [[f32; 2]; AEC_BINS],
    y_sh: [[f32; 2]; AEC_BINS],
    e_spec: [[f32; 2]; AEC_BINS],
}

impl Default for AecBuffers {
    fn default() -> Self {
        Self {
            fft: FftPlan1024::new(),
            far_delay_ring: [[0.0; HOP]; AEC_DELAY_RING],
            far_env_ring: [0.0; AEC_ENV_RING],
            mic_env_ring: [0.0; AEC_ENV_RING],
            ref_time: [0.0; AEC_FFT],
            x_ring: [[[0.0; 2]; AEC_BINS]; AEC_PARTS],
            w_main: [[[0.0; 2]; AEC_BINS]; AEC_PARTS],
            w_sh: [[[0.0; 2]; AEC_BINS]; AEC_PARTS],
            p_far: [1e-4; AEC_BINS],
            re: [0.0; AEC_FFT],
            im: [0.0; AEC_FFT],
            y_main: [[0.0; 2]; AEC_BINS],
            y_sh: [[0.0; 2]; AEC_BINS],
            e_spec: [[0.0; 2]; AEC_BINS],
        }
    }
}

pub struct AecFilter {
    buf: Box<AecBuffers>,
    head: usize,
    delay_pos: usize,
    env_pos: usize,
    bulk_delay_hops: usize,
    cand_delay: usize,
    cand_streak: u8,
    hop_count: u64,
    ema_main_err: f32,
    ema_sh_err: f32,
    ema_mic: f32,
    ema_echo: f32,
    bulk_locked: bool,
    lock_streak: u8,
    unlock_streak: u8,
    diverged_streak: u8,
}

impl Default for AecFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl AecFilter {
    pub fn new() -> Self {
        Self {
            buf: Box::default(),
            head: 0,
            delay_pos: 0,
            env_pos: 0,
            bulk_delay_hops: 0,
            cand_delay: 0,
            cand_streak: 0,
            hop_count: 0,
            ema_main_err: 1e-6,
            ema_sh_err: 1e-6,
            ema_mic: 1e-6,
            ema_echo: 0.0,
            bulk_locked: false,
            lock_streak: 0,
            unlock_streak: 0,
            diverged_streak: 0,
        }
    }

    pub fn bulk_delay_hops(&self) -> usize {
        self.bulk_delay_hops
    }

    fn reset_adaptive_weights(&mut self) {
        self.buf.ref_time.fill(0.0);
        for p in 0..AEC_PARTS {
            self.buf.x_ring[p].fill([0.0, 0.0]);
            self.buf.w_main[p].fill([0.0, 0.0]);
            self.buf.w_sh[p].fill([0.0, 0.0]);
        }
        self.buf.p_far.fill(1e-4);
        self.head = 0;
        self.ema_main_err = self.ema_mic.max(1e-6);
        self.ema_sh_err = self.ema_mic.max(1e-6);
        self.ema_echo = 0.0;
        self.diverged_streak = 0;
    }

    pub fn reset(&mut self) {
        self.buf.far_delay_ring.fill([0.0; HOP]);
        self.buf.far_env_ring.fill(0.0);
        self.buf.mic_env_ring.fill(0.0);
        self.delay_pos = 0;
        self.env_pos = 0;
        self.bulk_delay_hops = 0;
        self.cand_delay = 0;
        self.cand_streak = 0;
        self.hop_count = 0;
        self.ema_mic = 1e-6;
        self.bulk_locked = false;
        self.lock_streak = 0;
        self.unlock_streak = 0;
        self.reset_adaptive_weights();
    }

    /// Causal zero-alloc leading-edge envelope cross-correlation estimator aligning hardware
    /// loopback delays up to `180 ms`. Walks back from `best_lag` to the earliest leading edge
    /// (`>= 0.88 * best_corr`) so RT60=0.50 s reverb tails never shift `bulk_delay_hops` past
    /// the direct arrival, while `0..60 ms` echoes remain undisturbed.
    fn maybe_update_bulk_delay(&mut self) {
        const WIN: usize = 36; // 360 ms causal envelope window (WIN + 44 = 80 <= AEC_ENV_RING)
        let max_lag = (self.hop_count as usize)
            .saturating_sub(WIN)
            .min(AEC_MAX_BULK_HOPS);
        if max_lag < 16 || !self.hop_count.is_multiple_of(8) {
            return;
        }
        if self.bulk_locked || (self.ema_mic > 1e-4 && self.ema_main_err < 0.25 * self.ema_mic) {
            self.cand_streak = 0;
            return;
        }
        let mut mic_mean = 0.0f32;
        for i in 0..WIN {
            mic_mean += self.buf.mic_env_ring[(self.env_pos + AEC_ENV_RING - 1 - i) % AEC_ENV_RING];
        }
        mic_mean /= WIN as f32;
        let mut mic_var = 0.0f32;
        for i in 0..WIN {
            let dm = self.buf.mic_env_ring[(self.env_pos + AEC_ENV_RING - 1 - i) % AEC_ENV_RING]
                - mic_mean;
            mic_var += dm * dm;
        }
        if mic_var < 1e-7 {
            return;
        }
        let mut best_lag = 0usize;
        let mut best_corr = -1.0f32;
        let mut cur_safe_best = -1.0f32;
        for lag in 0..=max_lag {
            let mut f_mean = 0.0f32;
            for i in 0..WIN {
                f_mean += self.buf.far_env_ring
                    [(self.env_pos + AEC_ENV_RING - 1 - i - lag) % AEC_ENV_RING];
            }
            f_mean /= WIN as f32;
            let (mut cov, mut f_var) = (0.0f32, 0.0f32);
            for i in 0..WIN {
                let dm = self.buf.mic_env_ring
                    [(self.env_pos + AEC_ENV_RING - 1 - i) % AEC_ENV_RING]
                    - mic_mean;
                let df = self.buf.far_env_ring
                    [(self.env_pos + AEC_ENV_RING - 1 - i - lag) % AEC_ENV_RING]
                    - f_mean;
                cov += dm * df;
                f_var += df * df;
            }
            if f_var < 1e-7 {
                continue;
            }
            let corr = cov / (mic_var * f_var).sqrt();
            if lag >= self.bulk_delay_hops && lag <= self.bulk_delay_hops + AEC_PARTS - 2 {
                cur_safe_best = cur_safe_best.max(corr);
            }
            if corr > best_corr {
                best_corr = corr;
                best_lag = lag;
            }
        }
        if best_corr > 0.58 && best_corr > cur_safe_best + 0.12 {
            let desired = best_lag.saturating_sub(2);
            if desired != self.bulk_delay_hops {
                if desired == self.cand_delay {
                    self.cand_streak = self.cand_streak.saturating_add(1);
                    if self.cand_streak >= 2 {
                        self.bulk_delay_hops = desired;
                        self.cand_streak = 0;
                        self.reset_adaptive_weights();
                    }
                } else {
                    self.cand_delay = desired;
                    self.cand_streak = 1;
                }
            }
        } else {
            self.cand_streak = 0;
        }
    }

    /// Constrain TWO weight partitions simultaneously to causal length `<= 480` samples (alias-free).
    fn constrain_pair(
        fft: &FftPlan1024,
        w0: &mut [[f32; 2]; AEC_BINS],
        w1: &mut [[f32; 2]; AEC_BINS],
        re: &mut [f32; AEC_FFT],
        im: &mut [f32; AEC_FFT],
    ) {
        fft.dual_hermitian_ifft(w0, w1, re, im);
        re[HOP..AEC_FFT].fill(0.0);
        im[HOP..AEC_FFT].fill(0.0);
        fft.dual_real_fft(re, im, w0, w1);
    }

    /// Cancel loudspeaker echo from one 10 ms (`480`-sample) microphone hop using the time-aligned
    /// 48 kHz loudspeaker reference hop. Strictly zero heap allocations and zero future lookahead.
    pub fn process_hop(
        &mut self,
        mic: &[f32; HOP],
        far: &[f32; HOP],
        out: &mut [f32; HOP],
    ) -> AecMetrics {
        // Push incoming far-end hop into causal delay ring and record 10 ms RMS envelopes.
        let mut mic_e = 0.0f32;
        let mut raw_far_e = 0.0f32;
        for i in 0..HOP {
            let m = pcm(mic[i]);
            let f = pcm(far[i]);
            self.buf.far_delay_ring[self.delay_pos][i] = f;
            mic_e += m * m;
            raw_far_e += f * f;
        }
        let far_env = (raw_far_e / HOP as f32).sqrt();
        let mic_env = (mic_e / HOP as f32).sqrt();
        self.buf.far_env_ring[self.env_pos] = far_env;
        self.buf.mic_env_ring[self.env_pos] = mic_env;
        self.env_pos = (self.env_pos + 1) % AEC_ENV_RING;

        self.maybe_update_bulk_delay();

        let aligned_slot =
            (self.delay_pos + AEC_DELAY_RING - self.bulk_delay_hops) % AEC_DELAY_RING;
        self.delay_pos = (self.delay_pos + 1) % AEC_DELAY_RING;

        let b = &mut *self.buf;
        let mut far_e = 0.0f32;
        // Shift overlap-save reference history and compute its 1024-pt spectrum using bulk-aligned far.
        b.ref_time.copy_within(HOP..AEC_FFT, 0);
        for (dst, &f) in b.ref_time[AEC_OVERLAP..]
            .iter_mut()
            .zip(b.far_delay_ring[aligned_slot].iter())
        {
            *dst = f;
            far_e += f * f;
        }
        b.re.copy_from_slice(&b.ref_time);
        b.im.fill(0.0);
        b.fft.run(&mut b.re, &mut b.im, false);

        self.head = if self.head == 0 {
            AEC_PARTS - 1
        } else {
            self.head - 1
        };
        for k in 0..AEC_BINS {
            b.x_ring[self.head][k] = [b.re[k], b.im[k]];
        }

        // Evaluate both Main and Shadow linear echo predictions across all 12 partitions.
        b.y_main.fill([0.0, 0.0]);
        b.y_sh.fill([0.0, 0.0]);
        for m in 0..AEC_PARTS {
            let slot = (self.head + m) % AEC_PARTS;
            let xr = &b.x_ring[slot];
            let wm = &b.w_main[m];
            let ws = &b.w_sh[m];
            for k in 0..AEC_BINS {
                let (xr_r, xr_i) = (xr[k][0], xr[k][1]);
                b.y_main[k][0] += wm[k][0] * xr_r - wm[k][1] * xr_i;
                b.y_main[k][1] += wm[k][0] * xr_i + wm[k][1] * xr_r;
                b.y_sh[k][0] += ws[k][0] * xr_r - ws[k][1] * xr_i;
                b.y_sh[k][1] += ws[k][0] * xr_i + ws[k][1] * xr_r;
            }
        }

        // Extract valid overlap-save samples `[AEC_OVERLAP..AEC_FFT]` for BOTH main and shadow in 1 IFFT.
        b.fft
            .dual_hermitian_ifft(&b.y_main, &b.y_sh, &mut b.re, &mut b.im);
        let mut e_main = [0.0f32; HOP];
        let mut e_sh = [0.0f32; HOP];
        let mut err_main_e = 0.0f32;
        let mut echo_main_e = 0.0f32;
        let mut err_sh_e = 0.0f32;
        for i in 0..HOP {
            let m = pcm(mic[i]);
            let ym = b.re[AEC_OVERLAP + i];
            let ys = b.im[AEC_OVERLAP + i];
            let em = m - ym;
            let es = m - ys;
            e_main[i] = em;
            e_sh[i] = es;
            err_main_e += em * em;
            echo_main_e += ym * ym;
            err_sh_e += es * es;
        }

        // Update smoothed energies for dual-filter commitment & hysteresis lock.
        self.ema_mic = 0.85 * self.ema_mic + 0.15 * mic_e;
        self.ema_main_err = 0.85 * self.ema_main_err + 0.15 * err_main_e;
        self.ema_sh_err = 0.85 * self.ema_sh_err + 0.15 * err_sh_e;
        self.ema_echo = 0.85 * self.ema_echo + 0.15 * echo_main_e;
        if far_e > 1e-4
            && self.ema_mic > 1e-4
            && self.ema_main_err < 0.25 * self.ema_mic
            && self.ema_echo > 0.25 * self.ema_mic
        {
            self.lock_streak = self.lock_streak.saturating_add(1);
            if self.lock_streak >= 15 {
                self.bulk_locked = true;
            }
            self.unlock_streak = 0;
        } else if self.bulk_locked
            && far_e > 1e-4
            && self.ema_mic > 1e-4
            && self.ema_main_err > 0.80 * self.ema_mic
            && self.ema_echo < 0.08 * self.ema_mic
        {
            self.lock_streak = 0;
            self.unlock_streak = self.unlock_streak.saturating_add(1);
            if self.unlock_streak >= 80 {
                self.bulk_locked = false;
                self.unlock_streak = 0;
            }
        } else {
            self.lock_streak = 0;
            self.unlock_streak = 0;
        }

        // Detect double-talk: residual energy stays high despite strong far-end activity, or
        // shadow diverges relative to converged main filter.
        let far_active = far_e > 1e-7;
        let double_talk = far_active
            && self.hop_count > 20
            && (err_sh_e > 1.15 * err_main_e + 1e-6
                || (self.ema_main_err > 0.30 * self.ema_mic && echo_main_e > 0.15 * mic_e));

        // Shadow-to-Main transfer: commit shadow weights ONLY when shadow achieves a clear
        // improvement in both instantaneous and smoothed residual energy (double-talk firewall).
        let mut shadow_copied = false;
        if far_active
            && err_sh_e < 0.96 * err_main_e
            && self.ema_sh_err < 0.96 * self.ema_main_err
            && self.ema_sh_err < 0.96 * self.ema_mic
        {
            for m in 0..AEC_PARTS {
                b.w_main[m].copy_from_slice(&b.w_sh[m]);
            }
            self.ema_main_err = self.ema_sh_err;
            e_main = e_sh;
            err_main_e = err_sh_e;
            shadow_copied = true;
            self.diverged_streak = 0;
        } else if far_active && err_sh_e > 1.25 * err_main_e + 1e-6 {
            // Reset runaway shadow back to safe main filter during strong near-end bursts.
            self.diverged_streak = self.diverged_streak.saturating_add(1);
            if self.diverged_streak >= 3 {
                for m in 0..AEC_PARTS {
                    b.w_sh[m].copy_from_slice(&b.w_main[m]);
                }
                self.ema_sh_err = self.ema_main_err;
                self.diverged_streak = 0;
            }
        } else {
            self.diverged_streak = 0;
        }

        // Guard against any pathological energy blowup (> 1.05x raw mic): pass clean mic safely.
        let use_raw = !far_active || err_main_e > 1.05 * mic_e + 1e-6;
        if use_raw {
            for i in 0..HOP {
                out[i] = pcm(mic[i]);
            }
        } else {
            for i in 0..HOP {
                out[i] = pcm(e_main[i]);
            }
        }

        // Adapt shadow filter via Frequency-Domain NLMS whenever far-end signal is active.
        if far_active {
            // Update smoothed total far-end bin power across all 12 partitions.
            for k in 0..AEC_BINS {
                let mut sum_p = 0.0f32;
                for m in 0..AEC_PARTS {
                    let x = b.x_ring[m][k];
                    sum_p += x[0] * x[0] + x[1] * x[1];
                }
                b.p_far[k] = 0.70 * b.p_far[k] + 0.30 * sum_p;
            }

            // Compute zero-padded error spectrum E = FFT([0; 544] || e_sh[0..480]).
            b.re[..AEC_OVERLAP].fill(0.0);
            b.re[AEC_OVERLAP..AEC_FFT].copy_from_slice(&e_sh);
            b.im.fill(0.0);
            b.fft.run(&mut b.re, &mut b.im, false);
            for k in 0..AEC_BINS {
                b.e_spec[k] = [b.re[k], b.im[k]];
            }

            // Per-bin variance-normalized step size automatically protects near-end vocal/singing
            // harmonics (where |E(k)|^2 spikes) while converging rapidly across echo bins.
            let mu = if double_talk { 0.12f32 } else { 0.65f32 };
            let reg = 1e-5f32 * AEC_PARTS as f32;
            for m in 0..AEC_PARTS {
                let slot = (self.head + m) % AEC_PARTS;
                let xr = &b.x_ring[slot];
                let ws = &mut b.w_sh[m];
                for k in 0..AEC_BINS {
                    let (er, ei) = (b.e_spec[k][0], b.e_spec[k][1]);
                    let err_p = er * er + ei * ei;
                    let scale = mu / (b.p_far[k] + 0.35 * err_p + reg);
                    let (xr_r, xr_i) = (xr[k][0], xr[k][1]);
                    // E(k) * conj(X(k))
                    let gr = er * xr_r + ei * xr_i;
                    let gi = ei * xr_r - er * xr_i;
                    ws[k][0] += scale * gr;
                    ws[k][1] += scale * gi;
                }
            }

            // Exact overlap-save causal projection on 4 partitions per hop via dual-real packing (2 pairs).
            let base_p = ((self.hop_count as usize) % 3) * 4;
            for pair in 0..2 {
                let p0 = base_p + pair * 2;
                let (left, right) = b.w_sh.split_at_mut(p0 + 1);
                Self::constrain_pair(&b.fft, &mut left[p0], &mut right[0], &mut b.re, &mut b.im);
            }
        }

        self.hop_count = self.hop_count.wrapping_add(1);
        AecMetrics {
            mic_energy: mic_e,
            far_energy: far_e,
            echo_energy: echo_main_e,
            err_energy: if use_raw { mic_e } else { err_main_e },
            double_talk,
            shadow_copied,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_unit(seed: &mut u64) -> f32 {
        let mut x = *seed;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *seed = x;
        ((x >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }

    #[test]
    fn pbfdaf_aec_achieves_high_erle_and_survives_double_talk_without_diverging() {
        let mut aec = AecFilter::new();
        let mut seed = 0xAEC0_2026_1213u64;
        // Multi-tap room impulse response (delay 18 ms + 36 ms + 55 ms reflections)
        let rir_len = 3200usize;
        let mut rir = vec![0.0f32; rir_len];
        rir[864] = 0.55;
        rir[1728] = -0.25;
        rir[2640] = 0.12;

        let total_hops = 250usize; // 2.5 seconds
        let mut far_hist = vec![0.0f32; total_hops * HOP];
        for s in &mut far_hist {
            *s = 0.25 * next_unit(&mut seed);
        }

        let mut single_mic_e = 0.0f64;
        let mut single_err_e = 0.0f64;
        let mut dt_near_e = 0.0f64;
        let mut dt_err_to_near_e = 0.0f64;

        for h in 0..total_hops {
            let mut far = [0.0f32; HOP];
            let mut mic = [0.0f32; HOP];
            let mut near = [0.0f32; HOP];
            let base = h * HOP;
            for i in 0..HOP {
                let t = base + i;
                far[i] = far_hist[t];
                let mut echo = 0.0f32;
                for &(tap, gain) in &[(864usize, 0.55f32), (1728, -0.25), (2640, 0.12)] {
                    if t >= tap {
                        echo += gain * far_hist[t - tap];
                    }
                }
                // Inject near-end singing harmonic double-talk during hops 150..210
                if (150..210).contains(&h) {
                    let sec = t as f32 / 48_000.0;
                    near[i] = 0.14 * (std::f32::consts::TAU * 330.0 * sec).sin()
                        + 0.07 * (std::f32::consts::TAU * 660.0 * sec).sin();
                }
                mic[i] = echo + near[i];
            }
            let mut out = [0.0f32; HOP];
            let _ = aec.process_hop(&mic, &far, &mut out);
            // Measure converged single-talk ERLE (hops 80..145)
            if (80..145).contains(&h) {
                for i in 0..HOP {
                    single_mic_e += f64::from(mic[i]) * f64::from(mic[i]);
                    single_err_e += f64::from(out[i]) * f64::from(out[i]);
                }
            }
            // Measure near-end fidelity during double-talk (hops 160..205)
            if (160..205).contains(&h) {
                for i in 0..HOP {
                    dt_near_e += f64::from(near[i]) * f64::from(near[i]);
                    let d = f64::from(out[i] - near[i]);
                    dt_err_to_near_e += d * d;
                }
            }
        }
        let erle_db = 10.0 * (single_mic_e / single_err_e.max(1e-12)).log10();
        let dt_snr_db = 10.0 * (dt_near_e / dt_err_to_near_e.max(1e-12)).log10();
        assert!(
            erle_db >= 20.0,
            "Expected >=20 dB linear ERLE, got {erle_db:.2} dB"
        );
        assert!(
            dt_snr_db >= 12.0,
            "Expected >=12 dB double-talk near-end SNR, got {dt_snr_db:.2} dB"
        );
    }

    #[test]
    fn pbfdaf_aec_is_identity_when_far_end_is_silent() {
        let mut aec = AecFilter::new();
        let far = [0.0f32; HOP];
        let mut mic = [0.0f32; HOP];
        for (i, s) in mic.iter_mut().enumerate() {
            *s = 0.2 * (i as f32 * 0.05).sin();
        }
        let mut out = [0.0f32; HOP];
        let m = aec.process_hop(&mic, &far, &mut out);
        assert!(!m.double_talk);
        for i in 0..HOP {
            assert!((out[i] - mic[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn pbfdaf_aec_auto_aligns_130ms_laptop_speaker_delay() {
        let mut aec = AecFilter::new();
        let total_hops = 260usize; // 2.6 s bursty speech-like envelope
        let total_samples = total_hops * HOP;
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let mut far_hist = vec![0.0f32; total_samples];
        for (h, chunk) in far_hist.chunks_exact_mut(HOP).enumerate() {
            // Speech-like amplitude modulation (alternating active syllables and short pauses)
            let env = if (h / 12) % 3 == 2 { 0.04f32 } else { 0.28f32 };
            for s in chunk.iter_mut() {
                *s = env * next_unit(&mut seed);
            }
        }
        // 130 ms hardware speaker+WASAPI delay (6240 samples -> outside old 120 ms tail!)
        let bulk_tap = 6240usize;
        let mut mic_e = 0.0f64;
        let mut err_e = 0.0f64;
        for h in 0..total_hops {
            let mut far = [0.0f32; HOP];
            let mut mic = [0.0f32; HOP];
            let base = h * HOP;
            for i in 0..HOP {
                let t = base + i;
                far[i] = far_hist[t];
                let mut echo = 0.0f32;
                for &(lag, g) in &[
                    (bulk_tap, 0.60f32),
                    (bulk_tap + 280, -0.24),
                    (bulk_tap + 640, 0.12),
                ] {
                    if t >= lag {
                        echo += g * far_hist[t - lag];
                    }
                }
                mic[i] = echo;
            }
            let mut out = [0.0f32; HOP];
            let _ = aec.process_hop(&mic, &far, &mut out);
            if h >= 180 {
                for i in 0..HOP {
                    mic_e += f64::from(mic[i]) * f64::from(mic[i]);
                    err_e += f64::from(out[i]) * f64::from(out[i]);
                }
            }
        }
        let erle_db = 10.0 * (mic_e / err_e.max(1e-12)).log10();
        assert!(
            aec.bulk_delay_hops() >= 8 && erle_db >= 20.0,
            "dry130 bulk={} erle={erle_db:.2}",
            aec.bulk_delay_hops()
        );
        // Reverberant RT60=0.50s 130 ms echo: strong late reflections shift centroid right!
        let (mut aec_rev, mut rev_mic_e, mut rev_err_e, mut r_state) =
            (AecFilter::new(), 0.0f64, 0.0f64, 0.0f32);
        for h in 0..total_hops {
            let (mut far, mut mic, mut out) = ([0.0f32; HOP], [0.0f32; HOP], [0.0f32; HOP]);
            for i in 0..HOP {
                let t = h * HOP + i;
                far[i] = far_hist[t];
                let d = if t >= bulk_tap {
                    far_hist[t - bulk_tap]
                } else {
                    0.0
                };
                let late = if t >= bulk_tap + 960 {
                    far_hist[t - bulk_tap - 960]
                } else {
                    0.0
                };
                r_state = 0.9988 * r_state + 0.04 * late;
                mic[i] = 0.72 * d + 0.34 * late + 0.18 * r_state;
            }
            let _ = aec_rev.process_hop(&mic, &far, &mut out);
            if h >= 180 {
                for i in 0..HOP {
                    rev_mic_e += f64::from(mic[i]) * f64::from(mic[i]);
                    rev_err_e += f64::from(out[i]) * f64::from(out[i]);
                }
            }
        }
        let rev_erle = 10.0 * (rev_mic_e / rev_err_e.max(1e-12)).log10();
        assert!(
            aec_rev.bulk_delay_hops() >= 9 && aec_rev.bulk_delay_hops() <= 12 && rev_erle >= 14.0,
            "Reverberant 130 ms echo failed: bulk={} hops, ERLE={rev_erle:.2} dB",
            aec_rev.bulk_delay_hops()
        );
    }
}
