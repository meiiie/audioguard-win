//! State-Space Diagonal Frequency-Domain Kalman AEC (`SS-FDAF`, Enzner & Vary 2006)
//! paired with Orthogonalized Odd-Cubic Hammerstein Nonlinear Echo Prediction (`phi_3(x)=x|x|^2`)
//! and Exact Minimax-Chebyshev Exponential-Integral `E_1(v)` Ephraim-Malah `MMSE-LSA` Post-Filter
//! via Causal Minimum-Phase Cepstral Lifting (Theorem 11).
//!
//! Pure Rust, `#![forbid(unsafe_code)]`, 0 external deps, 0 heap allocs on real-time path.

use crate::aec::{AEC_BINS, AEC_FFT, AEC_OVERLAP, AEC_PARTS, AecMetrics};
use crate::fft1024::FftPlan1024;
use crate::mmse_lsa::{build_minimum_phase, mmse_lsa_gain};
use crate::{HOP, pcm};

const DELAY_RING: usize = 52;
const ENV_RING: usize = 96;
const MAX_BULK_HOPS: usize = 44; // up to 440 ms bulk shift (+120 ms tail = 560 ms total span)
const R_OVERLAP: f32 = HOP as f32 / AEC_FFT as f32; // 480 / 1024 = 0.46875
const P_INIT: f32 = 1.0; // Unbiased unit prior state variance per partition (Enzner & Vary 2006)
const P_FLOOR: f32 = 5.0e-4;
const A_SQ: f32 = 0.998; // Gauss-Markov state transition A^2 (tracks room movement)

struct KalmanBuffers {
    fft: FftPlan1024,
    far_delay_ring: [[f32; HOP]; DELAY_RING],
    far_env_ring: [f32; ENV_RING],
    mic_env_ring: [f32; ENV_RING],
    ref_time: [f32; AEC_FFT],
    e_ring: [f32; AEC_FFT],
    x_ring: [[[f32; 2]; AEC_BINS]; AEC_PARTS],
    x_nl: [[f32; 2]; AEC_BINS],
    w_main: [[[f32; 2]; AEC_BINS]; AEC_PARTS],
    w_sh: [[[f32; 2]; AEC_BINS]; AEC_PARTS],
    p_state: [[f32; AEC_BINS]; AEC_PARTS], // Diagonal Kalman posterior variance P_m(k)
    phi_ee: [f32; AEC_BINS],               // Smoothed shadow error PSD
    s_xx: [f32; AEC_BINS],                 // Smoothed |X_lin|^2 for Hammerstein orthogonalization
    s_nx_re: [f32; AEC_BINS],              // Smoothed Re(X_nl * conj(X_lin))
    s_nx_im: [f32; AEC_BINS],              // Smoothed Im(X_nl * conj(X_lin))
    c_nl: [f32; AEC_BINS],                 // Adaptive nonlinear residual coupling ratio
    c_leak: [f32; AEC_BINS],               // Adaptive per-bin residual echo leakage ratio
    psi_late: [f32; AEC_BINS],             // Late-reverb (>120 ms) echo tail PSD
    prev_clean_pow: [f32; AEC_BINS],       // Decision-Directed previous clean speech PSD
    g_lsa: [f32; AEC_BINS],
    g_smooth: [f32; AEC_BINS],
    re: [f32; AEC_FFT],
    im: [f32; AEC_FFT],
    y_main: [[f32; 2]; AEC_BINS],
    y_sh: [[f32; 2]; AEC_BINS],
    e_spec: [[f32; 2]; AEC_BINS],
    e_ring_spec: [[f32; 2]; AEC_BINS],
    h_min: [[f32; 2]; AEC_BINS],
}

impl Default for KalmanBuffers {
    fn default() -> Self {
        Self {
            fft: FftPlan1024::new(),
            far_delay_ring: [[0.0; HOP]; DELAY_RING],
            far_env_ring: [0.0; ENV_RING],
            mic_env_ring: [0.0; ENV_RING],
            ref_time: [0.0; AEC_FFT],
            e_ring: [0.0; AEC_FFT],
            x_ring: [[[0.0; 2]; AEC_BINS]; AEC_PARTS],
            x_nl: [[0.0; 2]; AEC_BINS],
            w_main: [[[0.0; 2]; AEC_BINS]; AEC_PARTS],
            w_sh: [[[0.0; 2]; AEC_BINS]; AEC_PARTS],
            p_state: [[P_INIT; AEC_BINS]; AEC_PARTS],
            phi_ee: [1e-5; AEC_BINS],
            s_xx: [1e-5; AEC_BINS],
            s_nx_re: [0.0; AEC_BINS],
            s_nx_im: [0.0; AEC_BINS],
            c_nl: [0.0; AEC_BINS],
            c_leak: [0.12; AEC_BINS],
            psi_late: [0.0; AEC_BINS],
            prev_clean_pow: [0.0; AEC_BINS],
            g_lsa: [1.0; AEC_BINS],
            g_smooth: [1.0; AEC_BINS],
            re: [0.0; AEC_FFT],
            im: [0.0; AEC_FFT],
            y_main: [[0.0; 2]; AEC_BINS],
            y_sh: [[0.0; 2]; AEC_BINS],
            e_spec: [[0.0; 2]; AEC_BINS],
            e_ring_spec: [[0.0; 2]; AEC_BINS],
            h_min: [[1.0, 0.0]; AEC_BINS],
        }
    }
}

pub struct KalmanAecFilter {
    buf: Box<KalmanBuffers>,
    use_lsa_postfilter: bool,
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
    ema_sh_my: f32,
    ema_sh_yy: f32,
    ema_main_my: f32,
    ema_main_yy: f32,
    bulk_locked: bool,
    lock_streak: u8,
    unlock_streak: u8,
    diverged_streak: u8,
    unaligned_streak: u8,
    res_floor: f32,
}

impl Default for KalmanAecFilter {
    fn default() -> Self {
        Self::new(true)
    }
}

impl KalmanAecFilter {
    /// Construct a new zero-alloc `SS-FDAF` Kalman AEC. Set `use_lsa_postfilter = true` for
    /// exact `E_1(v)` Ephraim-Malah MMSE-LSA + Odd-Cubic Hammerstein residual echo suppression.
    pub fn new(use_lsa_postfilter: bool) -> Self {
        Self {
            buf: Box::default(),
            use_lsa_postfilter,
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
            ema_sh_my: 0.0,
            ema_sh_yy: 0.0,
            ema_main_my: 0.0,
            ema_main_yy: 0.0,
            bulk_locked: false,
            lock_streak: 0,
            unlock_streak: 0,
            diverged_streak: 0,
            unaligned_streak: 0,
            res_floor: 0.45,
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
            self.buf.p_state[p].fill(P_INIT);
        }
        self.buf.phi_ee.fill(1e-5);
        self.buf.c_nl.fill(0.0);
        self.buf.c_leak.fill(0.12);
        self.buf.psi_late.fill(0.0);
        self.buf.prev_clean_pow.fill(0.0);
        self.buf.g_lsa.fill(1.0);
        self.buf.g_smooth.fill(1.0);
        self.head = 0;
        self.ema_main_err = self.ema_mic.max(1e-6);
        self.ema_sh_err = self.ema_mic.max(1e-6);
        self.ema_echo = 0.0;
        self.ema_sh_my = 0.0;
        self.ema_sh_yy = 0.0;
        self.ema_main_my = 0.0;
        self.ema_main_yy = 0.0;
        self.diverged_streak = 0;
        self.unaligned_streak = 0;
        self.res_floor = 0.45;
    }

    pub fn reset(&mut self) {
        self.buf.far_delay_ring.fill([0.0; HOP]);
        self.buf.far_env_ring.fill(0.0);
        self.buf.mic_env_ring.fill(0.0);
        self.buf.e_ring.fill(0.0);
        self.buf.s_xx.fill(1e-5);
        self.buf.s_nx_re.fill(0.0);
        self.buf.s_nx_im.fill(0.0);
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

    fn maybe_update_bulk_delay(&mut self) {
        const WIN: usize = 36;
        let max_lag = (self.hop_count as usize)
            .saturating_sub(WIN)
            .min(MAX_BULK_HOPS);
        if max_lag < 16 || !self.hop_count.is_multiple_of(8) {
            return;
        }
        if self.bulk_locked || (self.ema_mic > 1e-4 && self.ema_main_err < 0.25 * self.ema_mic) {
            self.cand_streak = 0;
            return;
        }
        let mut mic_mean = 0.0f32;
        for i in 0..WIN {
            mic_mean += self.buf.mic_env_ring[(self.env_pos + ENV_RING - 1 - i) % ENV_RING];
        }
        mic_mean /= WIN as f32;
        let mut mic_var = 0.0f32;
        for i in 0..WIN {
            let dm = self.buf.mic_env_ring[(self.env_pos + ENV_RING - 1 - i) % ENV_RING] - mic_mean;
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
                f_mean += self.buf.far_env_ring[(self.env_pos + ENV_RING - 1 - i - lag) % ENV_RING];
            }
            f_mean /= WIN as f32;
            let (mut cov, mut f_var) = (0.0f32, 0.0f32);
            for i in 0..WIN {
                let dm =
                    self.buf.mic_env_ring[(self.env_pos + ENV_RING - 1 - i) % ENV_RING] - mic_mean;
                let df = self.buf.far_env_ring[(self.env_pos + ENV_RING - 1 - i - lag) % ENV_RING]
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
        if best_corr > 0.60 && best_corr > cur_safe_best + 0.12 {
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

    pub fn process_hop(
        &mut self,
        mic: &[f32; HOP],
        far: &[f32; HOP],
        out: &mut [f32; HOP],
    ) -> AecMetrics {
        let mut mic_e = 0.0f32;
        let mut raw_far_e = 0.0f32;
        for i in 0..HOP {
            let m = pcm(mic[i]);
            let f = pcm(far[i]);
            self.buf.far_delay_ring[self.delay_pos][i] = f;
            mic_e += m * m;
            raw_far_e += f * f;
        }
        self.buf.far_env_ring[self.env_pos] = (raw_far_e / HOP as f32).sqrt();
        self.buf.mic_env_ring[self.env_pos] = (mic_e / HOP as f32).sqrt();
        self.env_pos = (self.env_pos + 1) % ENV_RING;

        self.maybe_update_bulk_delay();

        let aligned_slot = (self.delay_pos + DELAY_RING - self.bulk_delay_hops) % DELAY_RING;
        self.delay_pos = (self.delay_pos + 1) % DELAY_RING;

        let b = &mut *self.buf;
        let mut far_e = 0.0f32;
        b.ref_time.copy_within(HOP..AEC_FFT, 0);
        for (dst, &f) in b.ref_time[AEC_OVERLAP..]
            .iter_mut()
            .zip(b.far_delay_ring[aligned_slot].iter())
        {
            *dst = f;
            far_e += f * f;
        }
        // Compute BOTH linear X_lin = FFT(x) AND odd-cubic Hammerstein X_nl = FFT(x^3) in ONE FFT!
        for i in 0..AEC_FFT {
            let x = b.ref_time[i];
            b.re[i] = x;
            b.im[i] = x * x * x;
        }
        self.head = if self.head == 0 {
            AEC_PARTS - 1
        } else {
            self.head - 1
        };
        let head = self.head;
        b.fft
            .dual_real_fft(&mut b.re, &mut b.im, &mut b.x_ring[head], &mut b.x_nl);

        // Predict Main and Shadow linear echoes across all 12 partitions.
        b.y_main.fill([0.0, 0.0]);
        b.y_sh.fill([0.0, 0.0]);
        for m in 0..AEC_PARTS {
            let slot = (head + m) % AEC_PARTS;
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
        b.fft
            .dual_hermitian_ifft(&b.y_main, &b.y_sh, &mut b.re, &mut b.im);

        let mut e_main = [0.0f32; HOP];
        let mut e_sh = [0.0f32; HOP];
        let (mut err_main_e, mut echo_main_e, mut err_sh_e) = (0.0f32, 0.0f32, 0.0f32);
        let (mut sh_my, mut sh_yy, mut main_my) = (0.0f32, 0.0f32, 0.0f32);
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
            sh_my += m * ys;
            sh_yy += ys * ys;
            main_my += m * ym;
        }

        // Update smoothed energies and geometric cross-projection statistics.
        self.ema_mic = 0.85 * self.ema_mic + 0.15 * mic_e;
        self.ema_main_err = 0.85 * self.ema_main_err + 0.15 * err_main_e;
        self.ema_sh_err = 0.85 * self.ema_sh_err + 0.15 * err_sh_e;
        self.ema_echo = 0.85 * self.ema_echo + 0.15 * echo_main_e;
        self.ema_sh_my = 0.88 * self.ema_sh_my + 0.12 * sh_my;
        self.ema_sh_yy = 0.88 * self.ema_sh_yy + 0.12 * sh_yy;
        self.ema_main_my = 0.88 * self.ema_main_my + 0.12 * main_my;
        self.ema_main_yy = 0.88 * self.ema_main_yy + 0.12 * echo_main_e;

        // Hysteresis lock for bulk-delay alignment after 150 ms sustained >6 dB real ERLE.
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

        let far_active = far_e > 1e-7;
        // Track room's steady-state single-talk linear residual floor so real nonlinear rooms
        // (~5 dB linear ERLE) are NOT falsely flagged as double-talk during far-end single-talk!
        if far_active
            && self.ema_mic > 1e-4
            && err_sh_e <= 1.08 * err_main_e + 1e-6
            && self.ema_main_yy > 1e-6
            && self.ema_main_my > 0.55 * self.ema_main_yy
        {
            let r = (self.ema_main_err / self.ema_mic).clamp(0.04, 0.65);
            self.res_floor = if r < self.res_floor {
                0.88 * self.res_floor + 0.12 * r
            } else {
                0.996 * self.res_floor + 0.004 * r
            };
        }
        let double_talk = far_active
            && self.hop_count > 15
            && (err_sh_e > 1.15 * err_main_e + 1e-6
                || (err_main_e > (1.65 * self.res_floor).max(0.28) * mic_e
                    && echo_main_e > 0.06 * mic_e));

        // Geometric Positive-Alignment Commit Firewall: defeats headphone near-end overfitting
        // by proving `<m, y_sh> > 0.65 ||y_sh||^2` (strictly positive out-of-sample projection).
        let sh_aligned = self.ema_sh_yy > 1e-7 && self.ema_sh_my > 0.65 * self.ema_sh_yy;
        let mut shadow_copied = false;
        if far_active
            && sh_aligned
            && err_sh_e < 0.95 * err_main_e
            && self.ema_sh_err < 0.94 * self.ema_main_err
            && self.ema_sh_err < 0.90 * self.ema_mic
        {
            for m in 0..AEC_PARTS {
                b.w_main[m].copy_from_slice(&b.w_sh[m]);
            }
            b.y_main.copy_from_slice(&b.y_sh);
            self.ema_main_err = self.ema_sh_err;
            self.ema_main_my = self.ema_sh_my;
            self.ema_main_yy = self.ema_sh_yy;
            e_main = e_sh;
            err_main_e = err_sh_e;
            echo_main_e = sh_yy;
            shadow_copied = true;
            self.diverged_streak = 0;
            self.unaligned_streak = 0;
        } else if far_active && err_sh_e > 1.25 * err_main_e + 1e-6 {
            self.diverged_streak = self.diverged_streak.saturating_add(1);
            if self.diverged_streak >= 3 {
                for m in 0..AEC_PARTS {
                    b.w_sh[m].copy_from_slice(&b.w_main[m]);
                    b.p_state[m].fill(0.10);
                }
                self.ema_sh_err = self.ema_main_err;
                self.ema_sh_my = self.ema_main_my;
                self.ema_sh_yy = self.ema_main_yy;
                self.diverged_streak = 0;
            }
        } else {
            self.diverged_streak = 0;
        }

        // Guard against headphone / zero-echo drift on w_main: if main filter stops explaining
        // genuine positive echo correlation, reset main cleanly to identity!
        if far_active
            && self.ema_main_yy > 1e-6
            && self.ema_main_my < 0.35 * self.ema_main_yy
            && self.ema_main_err > 0.98 * self.ema_mic
        {
            self.unaligned_streak = self.unaligned_streak.saturating_add(1);
            if self.unaligned_streak >= 15 {
                for m in 0..AEC_PARTS {
                    b.w_main[m].fill([0.0, 0.0]);
                }
                self.ema_main_err = self.ema_mic;
                self.ema_main_my = 0.0;
                self.ema_main_yy = 0.0;
                self.ema_echo = 0.0;
                self.unaligned_streak = 0;
                for i in 0..HOP {
                    e_main[i] = pcm(mic[i]);
                }
                err_main_e = mic_e;
                echo_main_e = 0.0;
            }
        } else {
            self.unaligned_streak = 0;
        }

        let main_has_echo = far_active
            && self.ema_main_yy > 1e-6
            && self.ema_echo > 0.02 * self.ema_mic
            && self.ema_main_my > 0.50 * self.ema_main_yy;
        let use_raw = !far_active || err_main_e > 1.02 * mic_e + 1e-6;
        let lin_hop: [f32; HOP] = if use_raw {
            let mut tmp = [0.0f32; HOP];
            for i in 0..HOP {
                tmp[i] = pcm(mic[i]);
            }
            tmp
        } else {
            e_main
        };

        // Update causal overlap-save residual ring for zero-delay MMSE-LSA post-filtering.
        b.e_ring.copy_within(HOP..AEC_FFT, 0);
        b.e_ring[AEC_OVERLAP..].copy_from_slice(&lin_hop);

        // Compute shadow error spectrum E_sh (and e_ring spectrum simultaneously via dual_real_fft!).
        if far_active {
            b.re[..AEC_OVERLAP].fill(0.0);
            b.re[AEC_OVERLAP..AEC_FFT].copy_from_slice(&e_sh);
            b.im.copy_from_slice(&b.e_ring);
            b.fft
                .dual_real_fft(&mut b.re, &mut b.im, &mut b.e_spec, &mut b.e_ring_spec);

            // Step 1: Diagonal Frequency-Domain Kalman Filter (`SS-FDAF`, Enzner & Vary 2006).
            for k in 0..AEC_BINS {
                let (er, ei) = (b.e_spec[k][0], b.e_spec[k][1]);
                let err_p = er * er + ei * ei;
                b.phi_ee[k] = 0.65 * b.phi_ee[k] + 0.35 * err_p;
                let mut psi_echo = 0.0f32;
                let mut p_plus_arr = [0.0f32; AEC_PARTS];
                for (m, pp_slot) in p_plus_arr.iter_mut().enumerate() {
                    let slot = (head + m) % AEC_PARTS;
                    let x = b.x_ring[slot][k];
                    let xp = x[0] * x[0] + x[1] * x[1];
                    let w = b.w_sh[m][k];
                    let wp = w[0] * w[0] + w[1] * w[1];
                    let pp = A_SQ * b.p_state[m][k] + (1.0 - A_SQ) * wp.max(P_FLOOR);
                    *pp_slot = pp;
                    psi_echo += pp * xp;
                }
                // Near-end observation noise variance Psi_s(k): subtracts predicted echo variance
                // when unconverged, spikes immediately when near-end speech dominates |E(k)|^2.
                let psi_s = ((b.phi_ee[k] - 0.5 * R_OVERLAP * psi_echo)
                    .max(0.30 * err_p)
                    .max(0.20 * b.phi_ee[k]))
                    + 1.0e-5;
                let denom = psi_echo + psi_s + 1.0e-6;
                let dt_damp = if double_talk { 0.25f32 } else { 0.85f32 };
                for (m, &pp) in p_plus_arr.iter().enumerate() {
                    let slot = (head + m) % AEC_PARTS;
                    let (xr_r, xr_i) = (b.x_ring[slot][k][0], b.x_ring[slot][k][1]);
                    let xp = xr_r * xr_r + xr_i * xr_i;
                    let k_gain = dt_damp * pp / denom;
                    let gr = er * xr_r + ei * xr_i;
                    let gi = ei * xr_r - er * xr_i;
                    b.w_sh[m][k][0] += k_gain * gr;
                    b.w_sh[m][k][1] += k_gain * gi;
                    let contract = (1.0 - R_OVERLAP * k_gain * xp).clamp(0.5, 1.0);
                    b.p_state[m][k] = (contract * pp).max(P_FLOOR);
                }
            }

            // Round-robin alias-free causal weight projection (4 partitions per hop = 2 dual pairs).
            let base_p = ((self.hop_count as usize) % 3) * 4;
            for pair in 0..2 {
                let p0 = base_p + pair * 2;
                let (left, right) = b.w_sh.split_at_mut(p0 + 1);
                Self::constrain_pair(&b.fft, &mut left[p0], &mut right[0], &mut b.re, &mut b.im);
            }

            // Step 2: Exact Ephraim-Malah MMSE-LSA (`E_1(v)`) + Odd-Cubic Hammerstein Post-Filter.
            if self.use_lsa_postfilter && main_has_echo && !use_raw {
                let single_talk_cal = !double_talk
                    && self.ema_main_err < 0.72 * self.ema_mic
                    && echo_main_e > 0.08 * mic_e;
                let g_min = if double_talk { 0.48f32 } else { 0.03f32 };

                for k in 0..AEC_BINS {
                    let (er, ei) = (b.e_ring_spec[k][0], b.e_ring_spec[k][1]);
                    let e_pow = er * er + ei * ei;
                    let (yr, yi) = (b.y_main[k][0], b.y_main[k][1]);
                    let y_pow = yr * yr + yi * yi;

                    // Orthogonalize odd-cubic Hammerstein X_nl against linear X_lin.
                    let (xl_r, xl_i) = (b.x_ring[head][k][0], b.x_ring[head][k][1]);
                    let (nl_r, nl_i) = (b.x_nl[k][0], b.x_nl[k][1]);
                    let xl_p = xl_r * xl_r + xl_i * xl_i;
                    b.s_xx[k] = 0.88 * b.s_xx[k] + 0.12 * xl_p;
                    b.s_nx_re[k] = 0.88 * b.s_nx_re[k] + 0.12 * (nl_r * xl_r + nl_i * xl_i);
                    b.s_nx_im[k] = 0.88 * b.s_nx_im[k] + 0.12 * (nl_i * xl_r - nl_r * xl_i);
                    let inv_sxx = 1.0 / (b.s_xx[k] + 1.0e-7);
                    let pr = b.s_nx_re[k] * inv_sxx;
                    let pi = b.s_nx_im[k] * inv_sxx;
                    let on_r = nl_r - (pr * xl_r - pi * xl_i);
                    let on_i = nl_i - (pr * xl_i + pi * xl_r);
                    let nl_orth_p = on_r * on_r + on_i * on_i;

                    // Update self-calibrating residual leakage and nonlinear ratio during single-talk.
                    if single_talk_cal {
                        if y_pow > 1.0e-6 {
                            let ratio = (e_pow / y_pow).clamp(0.02, 1.25);
                            b.c_leak[k] = 0.88 * b.c_leak[k] + 0.12 * ratio;
                        }
                        if nl_orth_p > 1.0e-7 {
                            let nl_r_est = (e_pow / nl_orth_p).clamp(0.0, 2.0);
                            b.c_nl[k] = 0.90 * b.c_nl[k] + 0.10 * nl_r_est;
                        }
                    }

                    // Properly scaled 3-component residual echo PSD (bounded against P_INIT inflation):
                    let mut psi_kalman = 0.0f32;
                    for m in 0..AEC_PARTS {
                        let slot = (head + m) % AEC_PARTS;
                        let x = b.x_ring[slot][k];
                        psi_kalman += b.p_state[m][k] * (x[0] * x[0] + x[1] * x[1]);
                    }
                    let kalman_res = (0.08 * psi_kalman).min(0.45 * y_pow);
                    b.psi_late[k] = 0.78 * b.psi_late[k] + 0.22 * (0.14 * y_pow);
                    let psi_nl = (b.c_nl[k] * nl_orth_p).min(1.5 * y_pow + 1.0e-5);
                    let over = if double_talk { 0.85f32 } else { 1.35f32 };
                    let lambda_d = (over
                        * (b.c_leak[k] * y_pow + b.psi_late[k] + kalman_res + psi_nl))
                        .max(1.0e-10);

                    let gamma = (e_pow / lambda_d).min(1000.0);
                    let xi_prev = b.prev_clean_pow[k] / lambda_d;
                    let xi = (0.92 * xi_prev + 0.08 * (gamma - 1.0).max(0.0)).clamp(1.0e-4, 1000.0);
                    let g_new = mmse_lsa_gain(xi, gamma, g_min);
                    b.g_lsa[k] = 0.30 * b.g_lsa[k] + 0.70 * g_new;
                    b.prev_clean_pow[k] = (b.g_lsa[k] * b.g_lsa[k]) * e_pow;
                }

                // Upper-envelope peak-preserving spectral smoothing: protects narrow near-end
                // speech/singing harmonic peaks (never averaging a 1.0 peak down toward echo valleys).
                b.g_smooth[0] = b.g_lsa[0];
                b.g_smooth[AEC_BINS - 1] = b.g_lsa[AEC_BINS - 1];
                for k in 1..(AEC_BINS - 1) {
                    let avg = 0.25 * b.g_lsa[k - 1] + 0.50 * b.g_lsa[k] + 0.25 * b.g_lsa[k + 1];
                    b.g_smooth[k] = b.g_lsa[k].max(avg);
                }

                build_minimum_phase(&b.fft, &b.g_smooth, &mut b.h_min, &mut b.re, &mut b.im);
                for k in 0..AEC_BINS {
                    let (er, ei) = (b.e_ring_spec[k][0], b.e_ring_spec[k][1]);
                    let (hr, hi) = (b.h_min[k][0], b.h_min[k][1]);
                    b.e_spec[k] = [er * hr - ei * hi, er * hi + ei * hr];
                }
                b.fft.hermitian_ifft(&b.e_spec, &mut b.re, &mut b.im);
                let mut out_e = 0.0f32;
                for (dst, &raw) in out.iter_mut().zip(b.re[AEC_OVERLAP..AEC_FFT].iter()) {
                    let s = pcm(raw);
                    *dst = s;
                    out_e += s * s;
                }
                self.hop_count = self.hop_count.wrapping_add(1);
                return AecMetrics {
                    mic_energy: mic_e,
                    far_energy: far_e,
                    echo_energy: echo_main_e,
                    err_energy: out_e,
                    double_talk,
                    shadow_copied,
                };
            }
        }

        // Fallback / headphone near-end single-talk: bit-exact linear or raw pass-through!
        out.copy_from_slice(&lin_hop);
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
    fn kalman_aec_beats_nonlinear_echo_and_protects_headphones_and_doubletalk() {
        // 1) Multi-tap RIR + strong tanh(3x) nonlinear clipping + singing double-talk!
        let mut aec_lin = KalmanAecFilter::new(false);
        let mut aec_lsa = KalmanAecFilter::new(true);
        let mut seed = 0x31AE_C202_6121_4001u64;
        let total_hops = 260usize;
        let mut far_hist = vec![0.0f32; total_hops * HOP];
        for s in &mut far_hist {
            *s = 0.30 * next_unit(&mut seed);
        }
        let (mut st_mic, mut st_lin, mut st_lsa) = (0.0f64, 0.0f64, 0.0f64);
        let (mut dt_near, mut dt_err_lin, mut dt_err_lsa) = (0.0f64, 0.0f64, 0.0f64);
        for h in 0..total_hops {
            let (mut far, mut mic, mut near) = ([0.0f32; HOP], [0.0f32; HOP], [0.0f32; HOP]);
            for i in 0..HOP {
                let t = h * HOP + i;
                far[i] = far_hist[t];
                // Clipped loudspeaker nonlinearity before room impulse response!
                let spk = |idx: usize| (2.5 * far_hist[idx]).tanh() * 0.40;
                let mut echo = 0.0f32;
                for &(tap, g) in &[(864usize, 0.65f32), (1728, -0.28), (2640, 0.14)] {
                    if t >= tap {
                        echo += g * spk(t - tap);
                    }
                }
                if (160..220).contains(&h) {
                    let sec = t as f32 / 48_000.0;
                    near[i] = 0.16 * (std::f32::consts::TAU * 330.0 * sec).sin()
                        + 0.08 * (std::f32::consts::TAU * 660.0 * sec).sin();
                }
                mic[i] = echo + near[i];
            }
            let (mut out_lin, mut out_lsa) = ([0.0f32; HOP], [0.0f32; HOP]);
            let _ = aec_lin.process_hop(&mic, &far, &mut out_lin);
            let _ = aec_lsa.process_hop(&mic, &far, &mut out_lsa);
            if (90..155).contains(&h) {
                for i in 0..HOP {
                    st_mic += f64::from(mic[i]).powi(2);
                    st_lin += f64::from(out_lin[i]).powi(2);
                    st_lsa += f64::from(out_lsa[i]).powi(2);
                }
            }
            if (170..215).contains(&h) {
                for i in 0..HOP {
                    dt_near += f64::from(near[i]).powi(2);
                    dt_err_lin += f64::from(out_lin[i] - near[i]).powi(2);
                    dt_err_lsa += f64::from(out_lsa[i] - near[i]).powi(2);
                }
            }
        }
        let erle_lin = 10.0 * (st_mic / st_lin.max(1e-12)).log10();
        let erle_lsa = 10.0 * (st_mic / st_lsa.max(1e-12)).log10();
        let dt_snr_lin = 10.0 * (dt_near / dt_err_lin.max(1e-12)).log10();
        let dt_snr = 10.0 * (dt_near / dt_err_lsa.max(1e-12)).log10();
        assert!(dt_snr_lin >= 20.0, "linear Kalman DT SNR {dt_snr_lin:.2}");
        assert!(
            erle_lsa > erle_lin + 4.0 && erle_lsa >= 24.0,
            "Expected MMSE-LSA + Hammerstein to beat linear on clipped speaker: lin={erle_lin:.2}, lsa={erle_lsa:.2}"
        );
        assert!(
            dt_snr >= 12.0,
            "Expected >=12 dB double-talk SNR with Kalman+LSA, got {dt_snr:.2} dB"
        );

        // 2) Adversarial Headphone Near-End Single-Talk (loud uncorrelated far + loud near-end voice):
        let mut hp_aec = KalmanAecFilter::new(true);
        let (mut sig_e, mut diff_e) = (0.0f64, 0.0f64);
        for h in 0..300usize {
            let (mut far, mut mic, mut out) = ([0.0f32; HOP], [0.0f32; HOP], [0.0f32; HOP]);
            for i in 0..HOP {
                let sec = (h * HOP + i) as f32 / 48_000.0;
                // Two completely independent speech-like modulated harmonic streams!
                far[i] = 0.20
                    * (std::f32::consts::TAU * 185.0 * sec).sin()
                    * (0.5 + 0.5 * (std::f32::consts::TAU * 3.1 * sec).sin())
                    + 0.05 * next_unit(&mut seed);
                mic[i] = 0.18
                    * (std::f32::consts::TAU * 260.0 * sec).sin()
                    * (0.5 + 0.5 * (std::f32::consts::TAU * 4.3 * sec).sin())
                    + 0.04 * next_unit(&mut seed);
            }
            let _ = hp_aec.process_hop(&mic, &far, &mut out);
            for i in 0..HOP {
                sig_e += f64::from(mic[i]).powi(2);
                diff_e += f64::from(out[i] - mic[i]).powi(2);
            }
        }
        let hp_snr = 10.0 * (sig_e / diff_e.max(1e-12)).log10();
        assert!(
            hp_snr >= 30.0,
            "Headphone near-end single-talk must stay untouched (>=30 dB), got {hp_snr:.2} dB"
        );
    }
}
