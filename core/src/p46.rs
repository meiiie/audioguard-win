//! Phase 46 Single Jointly Adapted Graph + Causal Logit-Space Clean Hold + 3-Way Simplex Routing.
//! Pure Rust, `#![forbid(unsafe_code)]`, 0 external deps, 0 heap allocations on hot path.
//!
//! Exact bit-for-bit mirror of `tools/p46_model.py`:
//! 1. Causal asymmetric logit-space hold (Audit #13 Section 4.1):
//!    `h_0 = z_0`,
//!    `h_t = h_{t-1} + attack*(z_t - h_{t-1})` if `z_t > h_{t-1}` else `h_{t-1} + release*(z_t - h_{t-1})`,
//!    `d_t = clip((sigmoid(h_t) - d_lo) / (d_hi - d_lo), 0, 1)`.
//!    Default verified params: `attack = 0.5`, `release = 0.015`, `d_lo = 0.15`, `d_hi = 0.55`.
//! 2. Calibrated temperature-scaled 3-way simplex `(w_s, w_v, w_m)` (`w_s + w_v + w_m = 1`, `w_v * w_m == 0`).
//! 3. Single adapted filter blend (Audit #13 Section 6):
//!    `Y = w_s * E(X) + w_v * [d * E(X) + (1 - d) * X] = (w_s + w_v * d) * E(X) + w_v * (1 - d) * X`.
//!    Mute vertex `w_m` contributes `0`. Zero added lookahead (`0` samples).

use crate::p44::{P44_DF, P44_ERB, P44_TAPS, P44ForceMode, P44RouteWeights};
use crate::p45::P45Thresholds;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct P46CleanHoldConfig {
    pub attack: f32,
    pub release: f32,
    pub d_lo: f32,
    pub d_hi: f32,
}

impl Default for P46CleanHoldConfig {
    fn default() -> Self {
        Self {
            attack: 0.5,
            release: 0.015,
            d_lo: 0.15,
            d_hi: 0.55,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct P46CleanHoldState {
    initialized: bool,
    h_logit: f32,
}

impl P46CleanHoldState {
    pub const fn new() -> Self {
        Self {
            initialized: false,
            h_logit: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.initialized = false;
        self.h_logit = 0.0;
    }

    pub fn current_logit(&self) -> f32 {
        self.h_logit
    }

    /// Update causal logit-space asymmetric hold and return `d_t in [0, 1]`.
    pub fn step(&mut self, z_d: f32, cfg: &P46CleanHoldConfig) -> f32 {
        let z = if z_d.is_finite() { z_d } else { 0.0 };
        if !self.initialized {
            self.h_logit = z;
            self.initialized = true;
        } else {
            let alpha = if z > self.h_logit {
                cfg.attack
            } else {
                cfg.release
            };
            self.h_logit += alpha * (z - self.h_logit);
        }
        let sig = 1.0 / (1.0 + (-self.h_logit.clamp(-30.0, 30.0)).exp());
        let denom = (cfg.d_hi - cfg.d_lo).max(1e-6);
        ((sig - cfg.d_lo) / denom).clamp(0.0, 1.0)
    }
}

/// Zero-allocation single-graph hop-level clean-hold + 3-way simplex blend.
/// Always updates `hold_state` even under forced modes so state continuity is preserved.
#[allow(clippy::too_many_arguments)]
pub fn p46_route_and_mix_hop(
    m_e: &[f32; P44_ERB],
    c_e: &[f32; P44_DF * P44_TAPS * 2],
    z_d: f32,
    z_route: &[f32; 3],
    hold_cfg: &P46CleanHoldConfig,
    hold_state: &mut P46CleanHoldState,
    thr: &P45Thresholds,
    enable_mute: bool,
    force_mode: P44ForceMode,
    m_out: &mut [f32; P44_ERB],
    c_out: &mut [f32; P44_DF * P44_TAPS * 2],
) -> P44RouteWeights {
    let d_auto = hold_state.step(z_d, hold_cfg);
    let d_proc = match force_mode {
        P44ForceMode::CleanIdentity => 0.0,
        P44ForceMode::Base => 1.0,
        _ => d_auto,
    };

    // Numerically stable temperature-scaled 3-way softmax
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

    let (w_s, w_v, w_m) = match force_mode {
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

    // Single adapted graph blend: Y = (w_s + w_v * d) * E(X) + w_v * (1 - d) * X
    let alpha_enh = w_s + w_v * d_proc;
    let alpha_id = w_v * (1.0 - d_proc);

    for b in 0..P44_ERB {
        m_out[b] = alpha_enh * m_e[b] + alpha_id;
    }

    for f in 0..P44_DF {
        let row = f * P44_TAPS * 2;
        for tap in 0..P44_TAPS {
            let re_i = row + tap * 2;
            let im_i = re_i + 1;
            let id_re = if tap == P44_TAPS - 1 { alpha_id } else { 0.0 };
            c_out[re_i] = alpha_enh * c_e[re_i] + id_re;
            c_out[im_i] = alpha_enh * c_e[im_i];
        }
    }

    P44RouteWeights {
        w_b: w_s,
        w_v,
        w_m,
        d_proc,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logit_hold_exact_recurrence_and_streaming_transitions() {
        let cfg = P46CleanHoldConfig::default();
        let mut st = P46CleanHoldState::new();

        // First hop initializes directly to z_0
        let d0 = st.step(-3.0, &cfg);
        assert!((st.current_logit() - (-3.0)).abs() < 1e-6);
        assert_eq!(d0, 0.0); // sigmoid(-3.0) = 0.0474 < 0.15

        // Sudden clapping attack: +4.0 logit -> fast attack (alpha = 0.5)
        let d1 = st.step(4.0, &cfg);
        assert!((st.current_logit() - 0.5).abs() < 1e-6);
        assert!((d1 - 1.0).abs() < 1e-6); // sigmoid(0.5) = 0.622 > 0.55

        // Transition from noise (+4.0) to clean (-4.0): verify smooth decay (Audit #13 Section 4.4)
        let mut st2 = P46CleanHoldState::new();
        let _ = st2.step(4.0, &cfg);
        let mut hops_to_drop_below_1 = 0usize;
        let mut hops_to_identity = 0usize;
        for h in 1..=150 {
            let d = st2.step(-4.0, &cfg);
            if hops_to_drop_below_1 == 0 && d < 1.0 - 1e-6 {
                hops_to_drop_below_1 = h;
            }
            if hops_to_identity == 0 && d <= 1e-6 {
                hops_to_identity = h;
            }
        }
        // Analytical Audit #13 values: ~43 hops (~430 ms) full-open, ~84 hops (~840 ms) to identity
        assert!(
            (40..=48).contains(&hops_to_drop_below_1),
            "hops_open={hops_to_drop_below_1}"
        );
        assert!(
            (80..=90).contains(&hops_to_identity),
            "hops_id={hops_to_identity}"
        );

        // Reset clears state cleanly
        st2.reset();
        assert_eq!(st2.step(-3.0, &cfg), 0.0);
    }

    #[test]
    fn single_graph_blend_forced_modes_and_simplex_exact() {
        let m_e = [0.42f32; P44_ERB];
        let mut c_e = [-0.03f32; P44_DF * P44_TAPS * 2];
        c_e[8] = 0.88;
        let mut m_out = [0.0f32; P44_ERB];
        let mut c_out = [0.0f32; P44_DF * P44_TAPS * 2];
        let cfg = P46CleanHoldConfig::default();
        let thr = P45Thresholds::default();
        let mut st = P46CleanHoldState::new();

        // Forced Speech/Base -> exact adapted E(X)
        let rs = p46_route_and_mix_hop(
            &m_e,
            &c_e,
            -4.0,
            &[-5.0, 5.0, -5.0],
            &cfg,
            &mut st,
            &thr,
            true,
            P44ForceMode::Base,
            &mut m_out,
            &mut c_out,
        );
        assert_eq!((rs.w_b, rs.w_v, rs.w_m), (1.0, 0.0, 0.0));
        assert_eq!(m_out, m_e);
        assert_eq!(c_out, c_e);

        // Forced CleanIdentity -> exact identity (m = 1, C = I_4)
        let rid = p46_route_and_mix_hop(
            &m_e,
            &c_e,
            5.0,
            &[5.0, -5.0, -5.0],
            &cfg,
            &mut st,
            &thr,
            true,
            P44ForceMode::CleanIdentity,
            &mut m_out,
            &mut c_out,
        );
        assert_eq!(rid.d_proc, 0.0);
        assert!(m_out.iter().all(|&x| (x - 1.0).abs() < 1e-6));
        for f in 0..P44_DF {
            for tap in 0..P44_TAPS {
                let i = (f * P44_TAPS + tap) * 2;
                let exp_re = if tap == 4 { 1.0 } else { 0.0 };
                assert!((c_out[i] - exp_re).abs() < 1e-6);
                assert!(c_out[i + 1].abs() < 1e-6);
            }
        }

        // Forced Mute -> exact 0
        let rm = p46_route_and_mix_hop(
            &m_e,
            &c_e,
            0.0,
            &[5.0, -5.0, -5.0],
            &cfg,
            &mut st,
            &thr,
            true,
            P44ForceMode::Mute,
            &mut m_out,
            &mut c_out,
        );
        assert_eq!(rm.w_m, 1.0);
        assert!(m_out.iter().all(|&x| x == 0.0));
        assert!(c_out.iter().all(|&x| x == 0.0));

        // Speech route (`w_s = 1`) NEVER applies clean bypass even when z_d = -5!
        st.reset();
        let rw_sp = p46_route_and_mix_hop(
            &m_e,
            &c_e,
            -5.0,
            &[6.0, -6.0, -6.0],
            &cfg,
            &mut st,
            &thr,
            true,
            P44ForceMode::Auto,
            &mut m_out,
            &mut c_out,
        );
        assert_eq!(rw_sp.d_proc, 0.0);
        assert!((rw_sp.w_b - 1.0).abs() < 1e-5);
        assert!((m_out[0] - m_e[0]).abs() < 1e-5);

        // Singing route (`w_v = 1`) with clean logit (`z_d = -5`) -> exact identity!
        let rw_cln = p46_route_and_mix_hop(
            &m_e,
            &c_e,
            -5.0,
            &[-6.0, 6.0, -6.0],
            &cfg,
            &mut st,
            &thr,
            true,
            P44ForceMode::Auto,
            &mut m_out,
            &mut c_out,
        );
        assert_eq!(rw_cln.d_proc, 0.0);
        assert!((rw_cln.w_v - 1.0).abs() < 1e-5);
        assert!((m_out[0] - 1.0).abs() < 1e-5);

        // Auto sweep: simplex sums to 1 and w_v * w_m == 0
        for a in -5..=5 {
            for b in -5..=5 {
                let rw = p46_route_and_mix_hop(
                    &m_e,
                    &c_e,
                    0.2,
                    &[a as f32, b as f32, 0.0],
                    &cfg,
                    &mut st,
                    &thr,
                    true,
                    P44ForceMode::Auto,
                    &mut m_out,
                    &mut c_out,
                );
                assert!((rw.w_b + rw.w_v + rw.w_m - 1.0).abs() < 1e-5);
                assert_eq!(rw.w_v * rw.w_m, 0.0);
            }
        }
    }
}
