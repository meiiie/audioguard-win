//! Phase 44 Frequency-Local Expert DSP & 3-Way Frozen-Base Routing (`V0..V4`).
//! Pure Rust, `#![forbid(unsafe_code)]`, 0 external deps, 0 heap allocations on hot path.
//!
//! Bit-exact port of `tools/p43_upstream_expert.py` + `tools/p44_freq_local_expert.py`:
//!   - 168-dim causal acoustic features (32 raw ERB log-power + 96 low-bin log-power +
//!     32 causal 100 ms/500 ms ERB EMA contrasts + 8 global acoustic & 12 kHz pitch features)
//!   - 5-tap causal normalized raw complex history (`96 x 10` floats)
//!   - Clean identity inside vocal expert (`d = H(z_d)`) + exact 3-way thresholded simplex
//!     `(w_B, w_V, w_M)` with `w_V * w_M == 0` identically and `0.000 ms` added lookahead.

use crate::fft1024::{FFT_N, FftPlan1024};
use crate::{Frame, HOP};

pub const P44_BINS: usize = HOP + 1; // 481
pub const P44_ERB: usize = 32;
pub const P44_DF: usize = 96;
pub const P44_TAPS: usize = 5;
pub const P44_ACOUSTIC_DIM: usize = 168;

const DECIM_FIR_13: [f32; 13] = [
    1.0 / 256.0,
    4.0 / 256.0,
    10.0 / 256.0,
    20.0 / 256.0,
    31.0 / 256.0,
    40.0 / 256.0,
    44.0 / 256.0,
    40.0 / 256.0,
    31.0 / 256.0,
    20.0 / 256.0,
    10.0 / 256.0,
    4.0 / 256.0,
    1.0 / 256.0,
];
const HOP_12K: usize = HOP / 4; // 120 samples = 10 ms at 12 kHz
const WIN_12K: usize = 480; // 40 ms trailing window at 12 kHz
const LAG_MIN: usize = 12; // 1000 Hz
const LAG_MAX: usize = 200; // 60 Hz
const N_LAGS: usize = LAG_MAX - LAG_MIN + 1; // 189
const AC_GATE_THR: f32 = 0.30;
const ALPHA_100MS: f64 = 0.904_837_418_035_959_5; // exp(-0.01 / 0.100)
const ALPHA_500MS: f64 = 0.980_198_673_306_755_3; // exp(-0.01 / 0.500)

#[inline]
pub fn hard_sigmoid_gate(z: f32) -> f32 {
    let sig = 1.0 / (1.0 + (-z).exp());
    ((sig - 0.02) / 0.96).clamp(0.0, 1.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum P44ForceMode {
    Auto,
    Base,
    VocalExpert,
    CleanIdentity,
    Mute,
}

#[derive(Debug, Clone, Copy)]
pub struct P44RouteWeights {
    pub w_b: f32,
    pub w_v: f32,
    pub w_m: f32,
    pub d_proc: f32,
}

/// Zero-allocation causal 168-dim acoustic feature extractor + 5-tap raw complex normalizer.
pub struct P44AcousticExtractor {
    fft: FftPlan1024,
    fir_hist: [f32; 12],
    win_12k: [f32; WIN_12K],
    ema_100: [f64; P44_ERB],
    ema_500: [f64; P44_ERB],
    initialized: bool,
    prev_voiced: bool,
    prev_log_f0: f32,
    fft_re: [f32; FFT_N],
    fft_im: [f32; FFT_N],
    csum: [f32; WIN_12K],
    nac: [f32; N_LAGS],
}

impl Default for P44AcousticExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl P44AcousticExtractor {
    pub fn new() -> Self {
        Self {
            fft: FftPlan1024::new(),
            fir_hist: [0.0; 12],
            win_12k: [0.0; WIN_12K],
            ema_100: [0.0; P44_ERB],
            ema_500: [0.0; P44_ERB],
            initialized: false,
            prev_voiced: false,
            prev_log_f0: 0.0,
            fft_re: [0.0; FFT_N],
            fft_im: [0.0; FFT_N],
            csum: [0.0; WIN_12K],
            nac: [0.0; N_LAGS],
        }
    }

    pub fn reset(&mut self) {
        self.fir_hist.fill(0.0);
        self.win_12k.fill(0.0);
        self.ema_100.fill(0.0);
        self.ema_500.fill(0.0);
        self.initialized = false;
        self.prev_voiced = false;
        self.prev_log_f0 = 0.0;
    }

    /// Extract exact 168-dim causal acoustic features for current 10 ms hop (`0.000 ms` lookahead).
    /// `spec_re_im` holds the 481 complex STFT bins `[re, im]` of the current frame, and
    /// `erb_widths` holds the 32 ERB band bin widths summing to 481.
    pub fn extract_hop(
        &mut self,
        hop_48k: &Frame,
        spec_re_im: &[[f32; 2]; P44_BINS],
        erb_widths: &[usize],
        out: &mut [f32; P44_ACOUSTIC_DIM],
    ) {
        const EPS: f32 = 1e-12;
        let mut px = [0.0f32; P44_BINS];
        let mut p_sum = 0.0f64;
        for (i, &[re, im]) in spec_re_im.iter().enumerate() {
            let p = (re * re + im * im).max(0.0);
            px[i] = p;
            p_sum += f64::from(p);
        }
        let p_mean = (p_sum / P44_BINS as f64) as f32;
        let p_sum_eps = p_sum as f32 + EPS;

        // 1. [0..32]: instantaneous relative ERB log-power `r_b` + [128..160]: causal EMA contrast `d_b`
        let mut off = 0usize;
        let mut r_b = [0.0f32; P44_ERB];
        for (b, &w) in erb_widths.iter().take(P44_ERB).enumerate() {
            let mut s = 0.0f32;
            for &v in &px[off..off + w] {
                s += v;
            }
            off += w;
            let erb_p = s / w.max(1) as f32;
            let rb = 10.0 * ((erb_p + EPS) / (p_mean + EPS)).log10();
            r_b[b] = rb;
            out[b] = rb;
        }

        // 2. [32..128]: instantaneous relative low-bin log-power `q_f`
        let inv_pm = 1.0 / (p_mean + EPS);
        for f in 0..P44_DF {
            out[32 + f] = 10.0 * ((px[f] + EPS) * inv_pm).log10();
        }

        // 3. [128..160]: causal EMA contrast `EMA_100ms(r_b) - EMA_500ms(r_b)` (`s_0 = r_0`)
        if !self.initialized {
            for b in 0..P44_ERB {
                let v = f64::from(r_b[b]);
                self.ema_100[b] = v;
                self.ema_500[b] = v;
                out[128 + b] = 0.0;
            }
            self.initialized = true;
        } else {
            for b in 0..P44_ERB {
                let v = f64::from(r_b[b]);
                self.ema_100[b] = ALPHA_100MS * self.ema_100[b] + (1.0 - ALPHA_100MS) * v;
                self.ema_500[b] = ALPHA_500MS * self.ema_500[b] + (1.0 - ALPHA_500MS) * v;
                out[128 + b] = (self.ema_100[b] - self.ema_500[b]) as f32;
            }
        }

        // 4. [160..168]: 8 global causal descriptors
        let abs_log_p = 10.0 * (p_mean + EPS).log10();
        let mut s_gt2 = 0.0f32;
        let mut s_gt4 = 0.0f32;
        let mut s_gt8 = 0.0f32;
        let mut log_sum = 0.0f64;
        let mut ac_sum = 0.0f64;
        for (k, &v) in px.iter().enumerate() {
            if k >= 1 {
                let va = f64::from(v + EPS);
                log_sum += va.ln();
                ac_sum += va;
            }
            if k >= 40 {
                s_gt2 += v;
            }
            if k >= 80 {
                s_gt4 += v;
            }
            if k >= 160 {
                s_gt8 += v;
            }
        }
        let gmean = (log_sum / 480.0).exp();
        let amean = ac_sum / 480.0;
        let flatness = ((gmean / amean) as f32).clamp(0.0, 1.0);
        let (log_f0, ac_peak, dlog_f0) = self.update_pitch_12k(hop_48k);

        out[160] = abs_log_p;
        out[161] = s_gt2 / p_sum_eps;
        out[162] = s_gt4 / p_sum_eps;
        out[163] = s_gt8 / p_sum_eps;
        out[164] = log_f0;
        out[165] = ac_peak;
        out[166] = dlog_f0;
        out[167] = flatness;
    }

    fn update_pitch_12k(&mut self, hop_48k: &Frame) -> (f32, f32, f32) {
        // Shift trailing 40 ms 12 kHz buffer left by 120 samples (`10 ms`)
        self.win_12k.copy_within(HOP_12K.., 0);

        // Exact causal 13-tap FIR lowpass + 4x decimation at indices `4*m + 3` (`m = 0..119`)
        let dst_off = WIN_12K - HOP_12K;
        for m in 0..HOP_12K {
            let n = 4 * m + 3;
            let mut acc = 0.0f32;
            for (k, &tap) in DECIM_FIR_13.iter().enumerate() {
                let idx_signed = n as isize - 12 + k as isize;
                let sample = if idx_signed < 0 {
                    self.fir_hist[(12 + idx_signed) as usize]
                } else {
                    hop_48k[idx_signed as usize]
                };
                acc += tap * sample;
            }
            self.win_12k[dst_off + m] = acc;
        }
        self.fir_hist.copy_from_slice(&hop_48k[HOP - 12..]);

        // Zero-mean 480-sample trailing window -> 1024-pt zero-padded autocorrelation via FFT
        let mut mean = 0.0f64;
        for &v in &self.win_12k {
            mean += f64::from(v);
        }
        let mean = (mean / WIN_12K as f64) as f32;

        self.fft_re.fill(0.0);
        self.fft_im.fill(0.0);
        let mut run_sq = 0.0f32;
        for i in 0..WIN_12K {
            let w = self.win_12k[i] - mean;
            self.fft_re[i] = w;
            run_sq += w * w;
            self.csum[i] = run_sq;
        }
        let e_tot = run_sq;
        if (e_tot / WIN_12K as f32) < 1e-10 {
            self.prev_voiced = false;
            self.prev_log_f0 = 0.0;
            return (0.0, 0.0, 0.0);
        }

        self.fft.run(&mut self.fft_re, &mut self.fft_im, false);
        for i in 0..FFT_N {
            let r = self.fft_re[i];
            let im = self.fft_im[i];
            self.fft_re[i] = r * r + im * im;
            self.fft_im[i] = 0.0;
        }
        self.fft.run(&mut self.fft_re, &mut self.fft_im, true);

        let mut ac_peak = 0.0f32;
        let mut argmax_i = 0usize;
        for idx in 0..N_LAGS {
            let lag = LAG_MIN + idx;
            let e_left = self.csum[WIN_12K - 1 - lag];
            let e_right = (e_tot - self.csum[lag - 1]).max(0.0);
            let denom = (e_left * e_right + 1e-12).sqrt();
            let v = (self.fft_re[lag] / denom).clamp(-1.0, 1.0);
            self.nac[idx] = v;
            if v > ac_peak {
                ac_peak = v;
                argmax_i = idx;
            }
        }
        ac_peak = ac_peak.clamp(0.0, 1.0);

        // McLeod/YIN first-strong-peak rule (`>= 0.95 * ac_peak`) prevents octave halving
        let thr = 0.95 * ac_peak;
        let mut best_idx = argmax_i;
        for idx in 0..N_LAGS {
            let v = self.nac[idx];
            if v < thr {
                continue;
            }
            let left_ok = idx == 0 || v >= self.nac[idx - 1];
            let right_ok = idx + 1 == N_LAGS || v >= self.nac[idx + 1];
            if left_ok && right_ok {
                best_idx = idx;
                break;
            }
        }

        let voiced = ac_peak >= AC_GATE_THR;
        let log_f0 = if voiced {
            let f0_hz = 12_000.0 / (LAG_MIN + best_idx) as f32;
            (f0_hz / 220.0).log2()
        } else {
            0.0
        };
        let dlog_f0 = if voiced && self.prev_voiced {
            (log_f0 - self.prev_log_f0).clamp(-2.0, 2.0)
        } else {
            0.0
        };
        self.prev_voiced = voiced;
        self.prev_log_f0 = log_f0;
        (log_f0, ac_peak, dlog_f0)
    }
}

/// Build strictly causal normalized 5-tap raw complex history (`96 * 10` floats) from `[t-4..t]`.
pub fn fill_raw_5tap_norm_history(
    spec_hist: &[[[f32; 2]; P44_BINS]; P44_TAPS],
    out: &mut [f32; P44_DF * P44_TAPS * 2],
) {
    for f in 0..P44_DF {
        let mut e = 1e-12f32;
        for tap in spec_hist {
            let [re, im] = tap[f];
            e += re * re + im * im;
        }
        let inv = 1.0 / e.sqrt();
        for (k, tap) in spec_hist.iter().enumerate() {
            let idx = 2 * (f * P44_TAPS + k);
            out[idx] = tap[f][0] * inv;
            out[idx + 1] = tap[f][1] * inv;
        }
    }
}

/// Exact Astra Audit #10 Section 4.2-4.3 clean identity & 3-way thresholded simplex routing.
#[allow(clippy::too_many_arguments)]
pub fn route_and_mix_hop(
    m0: &[f32; P44_ERB],
    c0: &[f32; P44_DF * P44_TAPS * 2],
    rp: &[f32; 4],                // [z_B, z_V, z_M, z_d]
    a_erb_logit: &[f32; P44_ERB], // 32
    df_out: &[f32; P44_DF * 11],  // per bin: [a_f, R_0..R_9]
    enable_mute: bool,
    force_mode: P44ForceMode,
    m_out: &mut [f32; P44_ERB],
    c_out: &mut [f32; P44_DF * P44_TAPS * 2],
) -> P44RouteWeights {
    let mut d_proc = hard_sigmoid_gate(rp[3]);
    if force_mode == P44ForceMode::CleanIdentity {
        d_proc = 0.0;
    }

    // Softmax over [z_B, z_V, z_M]
    let z_max = rp[0].max(rp[1]).max(rp[2]);
    let eb = (rp[0] - z_max).exp();
    let ev = (rp[1] - z_max).exp();
    let em = (rp[2] - z_max).exp();
    let inv_s = 1.0 / (eb + ev + em);
    let p_v = ev * inv_s;
    let p_m = em * inv_s;

    let (w_b, w_v, w_m) = match force_mode {
        P44ForceMode::Base => (1.0, 0.0, 0.0),
        P44ForceMode::VocalExpert | P44ForceMode::CleanIdentity => (0.0, 1.0, 0.0),
        P44ForceMode::Mute => (0.0, 0.0, 1.0),
        P44ForceMode::Auto => {
            let wv = ((p_v - 0.55) / 0.43).clamp(0.0, 1.0);
            let wm = if enable_mute {
                ((p_m - 0.90) / 0.095).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (1.0 - wv - wm, wv, wm)
        }
    };

    let one_m_d = 1.0 - d_proc;
    for b in 0..P44_ERB {
        let a_b = hard_sigmoid_gate(a_erb_logit[b]);
        let m_e = one_m_d + d_proc * a_b;
        m_out[b] = w_b * m0[b] + w_v * m_e;
    }

    for f in 0..P44_DF {
        let df_base = f * 11;
        let a_f = hard_sigmoid_gate(df_out[df_base]);
        let c_base = f * 10;
        for j in 0..10 {
            let mut c_proc = 0.5 * df_out[df_base + 1 + j].tanh();
            if j == 8 {
                // Tap 4 real component (`I_4 = 1 + 0j`)
                c_proc += a_f;
            }
            let mut c_e = d_proc * c_proc;
            if j == 8 {
                c_e += one_m_d;
            }
            c_out[c_base + j] = w_b * c0[c_base + j] + w_v * c_e;
        }
    }

    P44RouteWeights {
        w_b,
        w_v,
        w_m,
        d_proc,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simplex_and_operating_points_exact() {
        let m0 = [0.6f32; P44_ERB];
        let c0 = [0.1f32; P44_DF * P44_TAPS * 2];
        let a_erb = [0.0f32; P44_ERB];
        let df_out = [0.0f32; P44_DF * 11];
        let mut mo = [0.0f32; P44_ERB];
        let mut co = [0.0f32; P44_DF * P44_TAPS * 2];

        // Deadband prior -> exact Base!
        let prior = [0.90f32.ln(), 0.05f32.ln(), 0.05f32.ln(), 0.0];
        let rw = route_and_mix_hop(
            &m0,
            &c0,
            &prior,
            &a_erb,
            &df_out,
            true,
            P44ForceMode::Auto,
            &mut mo,
            &mut co,
        );
        assert_eq!(rw.w_b, 1.0);
        assert_eq!(rw.w_v, 0.0);
        assert_eq!(rw.w_m, 0.0);
        assert!((mo[0] - 0.6).abs() < 1e-6);

        // Clean identity -> m_out == 1.0, c_out[tap4_re] == 1.0, others == 0.0!
        route_and_mix_hop(
            &m0,
            &c0,
            &prior,
            &a_erb,
            &df_out,
            true,
            P44ForceMode::CleanIdentity,
            &mut mo,
            &mut co,
        );
        assert!((mo[0] - 1.0).abs() < 1e-6);
        assert!((co[8] - 1.0).abs() < 1e-6);
        assert!(co[0].abs() < 1e-6 && co[9].abs() < 1e-6);

        // Mute -> exact zeros!
        route_and_mix_hop(
            &m0,
            &c0,
            &prior,
            &a_erb,
            &df_out,
            true,
            P44ForceMode::Mute,
            &mut mo,
            &mut co,
        );
        assert!(mo.iter().all(|&x| x == 0.0));
        assert!(co.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn pitch_220hz_matches_fundamental() {
        let mut ext = P44AcousticExtractor::new();
        let erb_widths = [
            2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 12, 14, 16, 19, 22,
            26, 31, 36, 43, 176,
        ];
        assert_eq!(erb_widths.iter().sum::<usize>(), P44_BINS);
        let spec = [[0.01f32, 0.0f32]; P44_BINS];
        let mut out = [0.0f32; P44_ACOUSTIC_DIM];
        for h in 0..20usize {
            let frame: Frame = std::array::from_fn(|i| {
                let n = h * HOP + i;
                0.2 * (std::f32::consts::TAU * 220.0 * n as f32 / 48_000.0).sin()
            });
            ext.extract_hop(&frame, &spec, &erb_widths, &mut out);
        }
        assert!(out[165] > 0.99, "ac_peak={}", out[165]);
        assert!(out[164].abs() < 0.05, "log_f0={}", out[164]);
        assert!(out[166].abs() < 0.02, "dlog_f0={}", out[166]);
    }
}
