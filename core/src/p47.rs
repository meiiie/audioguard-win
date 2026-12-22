//! Phase 47 Option A — Immutable Stock Speech Path + Dual-Branch CleanGate + Isolated-OLA Routing.
//! Pure Rust, `#![forbid(unsafe_code)]`, 0 external deps, 0 heap allocations on hot path.
//!
//! Exact bit-for-bit mirror of `tools/p47_model.py` (Audit #15 §12–§15):
//!   1. `P47AcousticExtractor`: 176-dim strictly causal acoustic features (`0` lookahead):
//!      - `[0..168]`: exact `P44AcousticExtractor` descriptors
//!      - `[168..176]`: 8 new causal scalar descriptors (sub-75 Hz & sub-125 Hz energy fractions,
//!        full-band & >=4 kHz positive spectral flux, hop time-domain transient crest, 200 ms energy
//!        contrast, sustained periodicity EMA, periodicity stability)
//!   2. `P47DualGateState`: persistent logit-space asymmetric hold `d_h` combined with fast transient
//!      branch `d_f = clip((sigmoid(z_f) - 0.50) / 0.35, 0, 1)` via `d = 1 - (1 - d_h)(1 - d_f)`.
//!   3. `p47_mix_isolated_waveforms`: exact isolated-synthesis waveform routing returning `y_stock_pcm`
//!      bit-for-bit (`f32::to_bits()` invariant) whenever exclusive stock speech is selected.

use crate::p44::{
    P44_ACOUSTIC_DIM, P44_BINS, P44_DF, P44_ERB, P44_TAPS, P44AcousticExtractor, P44ForceMode,
    P44RouteWeights,
};
use crate::p45::P45Thresholds;
use crate::p46::{P46CleanHoldConfig, P46CleanHoldState};
use crate::{Frame, HOP, pcm};

pub const P47_ACOUSTIC_EXTRA: usize = 8;
pub const P47_ACOUSTIC_DIM: usize = P44_ACOUSTIC_DIM + P47_ACOUSTIC_EXTRA; // 176

const ALPHA_200MS: f64 = 0.951_229_424_500_714; // exp(-0.01 / 0.200)

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct P47DualGateConfig {
    pub attack: f32,
    pub release: f32,
    pub d_lo: f32,
    pub d_hi: f32,
    pub f_lo: f32,
    pub f_span: f32,
}

impl Default for P47DualGateConfig {
    fn default() -> Self {
        Self {
            attack: 0.5,
            release: 0.015,
            d_lo: 0.15,
            d_hi: 0.55,
            f_lo: 0.50,
            f_span: 0.35,
        }
    }
}

impl P47DualGateConfig {
    pub fn hold_cfg(&self) -> P46CleanHoldConfig {
        P46CleanHoldConfig {
            attack: self.attack,
            release: self.release,
            d_lo: self.d_lo,
            d_hi: self.d_hi,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct P47DualGateState {
    hold: P46CleanHoldState,
}

impl P47DualGateState {
    pub const fn new() -> Self {
        Self {
            hold: P46CleanHoldState::new(),
        }
    }

    pub fn reset(&mut self) {
        self.hold.reset();
    }

    pub fn current_logit(&self) -> f32 {
        self.hold.current_logit()
    }

    /// Update persistent logit-space hold (`z_p`) and combine with fast transient branch (`z_f`).
    /// Returns `(d_comb, d_h, d_f)`.
    pub fn step(&mut self, z_p: f32, z_f: f32, cfg: &P47DualGateConfig) -> (f32, f32, f32) {
        let d_h = self.hold.step(z_p, &cfg.hold_cfg());
        let zf = if z_f.is_finite() {
            z_f.clamp(-30.0, 30.0)
        } else {
            -30.0
        };
        let sig_f = 1.0 / (1.0 + (-zf).exp());
        let d_f = ((sig_f - cfg.f_lo) / cfg.f_span.max(1e-6)).clamp(0.0, 1.0);
        let d_comb = 1.0 - (1.0 - d_h) * (1.0 - d_f);
        (d_comb, d_h, d_f)
    }
}

/// Zero-allocation causal 176-dim acoustic descriptor extractor (`0` lookahead).
pub struct P47AcousticExtractor {
    base: P44AcousticExtractor,
    prev_log_px_ac: [f32; P44_BINS - 1], // bins 1..481
    prev_sfm_hi: f32,
    ema200_logp: f64,
    ema200_ac: f64,
    initialized: bool,
}

impl Default for P47AcousticExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl P47AcousticExtractor {
    pub fn new() -> Self {
        Self {
            base: P44AcousticExtractor::new(),
            prev_log_px_ac: [0.0; P44_BINS - 1],
            prev_sfm_hi: 0.0,
            ema200_logp: 0.0,
            ema200_ac: 0.0,
            initialized: false,
        }
    }

    pub fn reset(&mut self) {
        self.base.reset();
        self.prev_log_px_ac.fill(0.0);
        self.prev_sfm_hi = 0.0;
        self.ema200_logp = 0.0;
        self.ema200_ac = 0.0;
        self.initialized = false;
    }

    /// Extract exact 176-dim causal acoustic features for current 10 ms hop (`0` heap allocs).
    pub fn extract_hop(
        &mut self,
        hop_48k: &Frame,
        spec_re_im: &[[f32; 2]; P44_BINS],
        erb_widths: &[usize],
        out: &mut [f32; P47_ACOUSTIC_DIM],
    ) {
        const EPS: f32 = 1e-12;
        let mut base_out = [0.0f32; P44_ACOUSTIC_DIM];
        self.base
            .extract_hop(hop_48k, spec_re_im, erb_widths, &mut base_out);
        out[..P44_ACOUSTIC_DIM].copy_from_slice(&base_out);

        let mut p_sum = 0.0f64;
        let mut p0 = 0.0f32;
        let mut p1 = 0.0f32;
        let mut p2 = 0.0f32;
        let mut flux_sum = 0.0f64;
        let mut hi_p_sum = 0.0f64;
        let mut hi_log_sum = 0.0f64;

        for (k, &[re, im]) in spec_re_im.iter().enumerate() {
            let p = (re * re + im * im).max(0.0);
            p_sum += f64::from(p);
            if k == 0 {
                p0 = p;
            } else {
                if k == 1 {
                    p1 = p;
                } else if k == 2 {
                    p2 = p;
                }
                let lp = (p + EPS).ln();
                let idx = k - 1;
                if self.initialized {
                    let df = (lp - self.prev_log_px_ac[idx]).max(0.0);
                    flux_sum += f64::from(df);
                }
                if k >= 40 {
                    hi_p_sum += f64::from(p);
                    hi_log_sum += f64::from(lp);
                }
                self.prev_log_px_ac[idx] = lp;
            }
        }
        let p_sum_eps = (p_sum as f32) + EPS;
        let lf65_frac = (p0 + p1) / p_sum_eps;
        let lf120_frac = (p0 + p1 + p2) / p_sum_eps;
        let pos_spec_flux = if self.initialized {
            (flux_sum / (P44_BINS - 1) as f64) as f32
        } else {
            0.0
        };
        const HI_BINS: f64 = (P44_BINS - 40) as f64;
        let sfm_hi = (((hi_log_sum / HI_BINS).exp()) / ((hi_p_sum / HI_BINS) + f64::from(EPS)))
            .clamp(0.0, 1.0) as f32;
        let subband_flatness_jump = if self.initialized {
            (sfm_hi - self.prev_sfm_hi).max(0.0)
        } else {
            0.0
        };
        self.prev_sfm_hi = sfm_hi;

        // Time-domain hop transient crest factor
        let mut hop_peak = 0.0f32;
        let mut hop_sq = 0.0f64;
        for &s in hop_48k.iter() {
            let a = s.abs();
            if a > hop_peak {
                hop_peak = a;
            }
            hop_sq += f64::from(s) * f64::from(s);
        }
        let hop_rms = ((hop_sq / HOP as f64) + 1e-12).sqrt() as f32;
        let transient_crest = (hop_peak / (hop_rms + 1e-6)).clamp(0.0, 30.0).ln_1p();

        // 200 ms causal EMAs for energy contrast & periodicity stability (`s_0 = x_0`)
        let abs_log_p = f64::from(base_out[160]);
        let ac_peak = f64::from(base_out[165]);
        if !self.initialized {
            self.ema200_logp = abs_log_p;
            self.ema200_ac = ac_peak;
            self.initialized = true;
        } else {
            self.ema200_logp = ALPHA_200MS * self.ema200_logp + (1.0 - ALPHA_200MS) * abs_log_p;
            self.ema200_ac = ALPHA_200MS * self.ema200_ac + (1.0 - ALPHA_200MS) * ac_peak;
        }
        let fast_slow_energy = (abs_log_p - self.ema200_logp) as f32;
        let ac_ema = self.ema200_ac as f32;
        let per_stab = (ac_peak - self.ema200_ac).abs() as f32;

        out[168] = lf65_frac;
        out[169] = lf120_frac;
        out[170] = pos_spec_flux;
        out[171] = transient_crest;
        out[172] = fast_slow_energy;
        out[173] = subband_flatness_jump;
        out[174] = ac_ema;
        out[175] = per_stab;
    }
}

/// Zero-allocation clean-identity filter blend inside the private singing branch.
pub fn p47_apply_clean_identity_filters(
    m_v: &[f32; P44_ERB],
    c_v: &[f32; P44_DF * P44_TAPS * 2],
    d_proc: f32,
    m_out: &mut [f32; P44_ERB],
    c_out: &mut [f32; P44_DF * P44_TAPS * 2],
) {
    let d = d_proc.clamp(0.0, 1.0);
    let one_m_d = 1.0 - d;
    for b in 0..P44_ERB {
        m_out[b] = d * m_v[b] + one_m_d;
    }
    for f in 0..P44_DF {
        let row = f * P44_TAPS * 2;
        for tap in 0..P44_TAPS {
            let re_i = row + tap * 2;
            let im_i = re_i + 1;
            let id_re = if tap == P44_TAPS - 1 { one_m_d } else { 0.0 };
            c_out[re_i] = d * c_v[re_i] + id_re;
            c_out[im_i] = d * c_v[im_i];
        }
    }
}

/// Compute dual-branch clean gate + calibrated 3-way simplex route weights (`0` heap allocs).
/// Always updates `gate_state` even under forced modes so state continuity is preserved.
#[allow(clippy::too_many_arguments)]
pub fn p47_compute_route_weights(
    z_p: f32,
    z_f: f32,
    z_route: &[f32; 3],
    gate_cfg: &P47DualGateConfig,
    gate_state: &mut P47DualGateState,
    thr: &P45Thresholds,
    enable_mute: bool,
    force_mode: P44ForceMode,
) -> P44RouteWeights {
    let (d_auto, _, _) = gate_state.step(z_p, z_f, gate_cfg);
    let d_proc = match force_mode {
        P44ForceMode::CleanIdentity => 0.0,
        P44ForceMode::Base => 1.0,
        _ => d_auto,
    };

    let inv_t = 1.0 / thr.temperature.max(1e-3);
    let s0 = z_route[0] * inv_t;
    let s1 = z_route[1] * inv_t;
    let s2 = z_route[2] * inv_t;
    let zmax = s0.max(s1).max(s2);
    let e0 = (s0 - zmax).exp();
    let e1 = (s1 - zmax).exp();
    let e2 = (s2 - zmax).exp();
    let inv_sum = 1.0 / (e0 + e1 + e2 + 1e-12);
    let p_v = e1 * inv_sum;
    let p_m = e2 * inv_sum;

    let (w_b, w_v, w_m) = match force_mode {
        P44ForceMode::Base => (1.0, 0.0, 0.0),
        P44ForceMode::VocalExpert | P44ForceMode::CleanIdentity => (0.0, 1.0, 0.0),
        P44ForceMode::Mute => (0.0, 0.0, 1.0),
        P44ForceMode::Auto => {
            let denom_v = (thr.h_v - thr.l_v).max(1e-6);
            let wv = ((p_v - thr.l_v) / denom_v).clamp(0.0, 1.0);
            let wm = if enable_mute {
                let denom_m = (thr.h_m - thr.l_m).max(1e-6);
                ((p_m - thr.l_m) / denom_m).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let ws = (1.0 - wv - wm).clamp(0.0, 1.0);
            (ws, wv, wm)
        }
    };

    P44RouteWeights {
        w_b,
        w_v,
        w_m,
        d_proc,
    }
}

/// Isolated-synthesis waveform mixing (Audit #15 §13.4):
/// - Exclusive stock speech (`w_b == 1.0 && w_v == 0.0 && w_m == 0.0`): copies `y_stock_pcm` directly,
///   preserving exact `f32::to_bits()` equality against unmodified stock `Filter::process`.
/// - Exclusive mute (`w_m == 1.0 && w_b == 0.0 && w_v == 0.0`): exact zeros.
/// - Otherwise: `pcm(w_b * y_stock_raw[i] + w_v * y_sing_raw[i])`.
pub fn p47_mix_isolated_waveforms(
    y_stock_raw: &Frame,
    y_stock_pcm: &Frame,
    y_sing_raw: &Frame,
    rw: &P44RouteWeights,
    out: &mut Frame,
) {
    if rw.w_b == 1.0 && rw.w_v == 0.0 && rw.w_m == 0.0 {
        out.copy_from_slice(y_stock_pcm);
    } else if rw.w_m == 1.0 && rw.w_b == 0.0 && rw.w_v == 0.0 {
        out.fill(0.0);
    } else if rw.w_v == 1.0 && rw.w_b == 0.0 && rw.w_m == 0.0 {
        for i in 0..HOP {
            out[i] = pcm(y_sing_raw[i]);
        }
    } else {
        for i in 0..HOP {
            out[i] = pcm(rw.w_b * y_stock_raw[i] + rw.w_v * y_sing_raw[i]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_gate_fast_transient_overrides_quiet_persistent_branch() {
        let cfg = P47DualGateConfig::default();
        let mut st = P47DualGateState::new();

        // Clean steady singing: persistent logit -3.0, transient logit -3.0 -> d = 0.0
        let (d0, dh0, df0) = st.step(-3.0, -3.0, &cfg);
        assert_eq!(dh0, 0.0);
        assert_eq!(df0, 0.0);
        assert_eq!(d0, 0.0);

        // Sudden mouse click: persistent logit still low (-2.5), transient logit spikes (+2.5 -> sig=0.924 -> df=1.0)
        let (d1, dh1, df1) = st.step(-2.5, 2.5, &cfg);
        assert_eq!(dh1, 0.0);
        assert!((df1 - 1.0).abs() < 1e-6);
        assert!((d1 - 1.0).abs() < 1e-6);

        // Immediately next hop after click: transient drops back (-3.0) -> clean identity returns immediately!
        let (d2, dh2, df2) = st.step(-3.0, -3.0, &cfg);
        assert_eq!(dh2, 0.0);
        assert_eq!(df2, 0.0);
        assert_eq!(d2, 0.0);
    }

    #[test]
    fn isolated_waveform_mix_is_bit_exact_on_exclusive_stock_speech() {
        let stock_raw: Frame = std::array::from_fn(|i| (i as f32) * 0.001 - 0.25);
        let stock_pcm: Frame = std::array::from_fn(|i| pcm(stock_raw[i]));
        let sing_raw: Frame = [0.777f32; HOP];
        let mut out = [0.0f32; HOP];
        let rw = P44RouteWeights {
            w_b: 1.0,
            w_v: 0.0,
            w_m: 0.0,
            d_proc: 1.0,
        };
        p47_mix_isolated_waveforms(&stock_raw, &stock_pcm, &sing_raw, &rw, &mut out);
        for i in 0..HOP {
            assert_eq!(out[i].to_bits(), stock_pcm[i].to_bits());
        }
    }

    #[test]
    fn acoustic_176_extractor_is_finite_and_detects_subbass_and_click() {
        let mut ext = P47AcousticExtractor::new();
        let erb = [
            2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 12, 14, 16, 19, 22, 26,
            30, 36, 42, 50, 60, 71,
        ];
        assert_eq!(erb.iter().sum::<usize>(), P44_BINS);
        let mut spec = [[0.0f32; 2]; P44_BINS];
        spec[1] = [1.0, 0.0]; // 50 Hz sub-bass
        spec[60] = [1.0, 0.0]; // 3 kHz tonal harmonic -> low high-band spectral flatness
        let hop_smooth: Frame = std::array::from_fn(|i| 0.1 * ((i as f32) * 0.05).sin());
        let mut out0 = [0.0f32; P47_ACOUSTIC_DIM];
        ext.extract_hop(&hop_smooth, &spec, &erb, &mut out0);
        assert!(out0.iter().all(|x| x.is_finite()));
        assert!((out0[168] - 0.5).abs() < 1e-5); // lf65_frac = 1 / 2

        // Click hop: impulse at sample 100 + flat broadband high-band spike
        let mut hop_click = hop_smooth;
        hop_click[100] = 0.95;
        let mut spec_click = spec;
        for bin in spec_click.iter_mut().skip(40) {
            *bin = [0.5, 0.0];
        }
        let mut out1 = [0.0f32; P47_ACOUSTIC_DIM];
        ext.extract_hop(&hop_click, &spec_click, &erb, &mut out1);
        assert!(out1.iter().all(|x| x.is_finite()));
        assert!(out1[171] > out0[171] + 0.5); // transient crest jumped
        assert!(out1[173] > 0.5 && out1[173] <= 1.0); // sub-band spectral flatness jumped sharply
    }
}
