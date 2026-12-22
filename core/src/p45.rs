//! Phase 45 Clean-Identity Blend & Calibrated 3-Way Simplex Routing (`P45-00..P45-11`).
//! Pure Rust, `#![forbid(unsafe_code)]`, 0 external deps, 0 heap allocations on hot path.
//!
//! Bit-exact port of `tools/p45_vocal_expert.py::apply_clean_identity_blend` and
//! `tools/p45_router.py::route_and_mix_phase45`:
//! - Clean identity inside vocal expert:
//!   `d = H(z_d) = clip((sigmoid(z_d) - 0.02) / 0.96, 0, 1)`,
//!   `m^E = (1 - d)*1 + d*m^V`, `C^E = (1 - d)*I + d*C^V` (`I_4 = 1 + 0j`).
//! - Calibrated temperature-scaled 3-way simplex (`l_V > 0.5, l_M > 0.5 => w_V * w_M == 0`):
//!   `p = softmax(z_route / T)`, `w_V = clip((p_V - l_V)/(h_V - l_V), 0, 1)`,
//!   `w_M = clip((p_M - l_M)/(h_M - l_M), 0, 1)` (when `enable_mute`), `w_B = 1 - w_V - w_M`.
//! - `0.000 ms` added lookahead, exact forced Base/CleanIdentity/Mute support.

use crate::p44::{P44_DF, P44_ERB, P44_TAPS, P44ForceMode, P44RouteWeights, hard_sigmoid_gate};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct P45Thresholds {
    pub temperature: f32,
    pub l_v: f32,
    pub h_v: f32,
    pub l_m: f32,
    pub h_m: f32,
}

impl Default for P45Thresholds {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            l_v: 0.60,
            h_v: 0.88,
            l_m: 0.72,
            h_m: 0.94,
        }
    }
}

/// Zero-allocation hop-level clean identity blend + calibrated 3-way simplex mixing.
#[allow(clippy::too_many_arguments)]
pub fn p45_route_and_mix_hop(
    m0: &[f32; P44_ERB],
    c0: &[f32; P44_DF * P44_TAPS * 2],
    m_v: &[f32; P44_ERB],
    c_v: &[f32; P44_DF * P44_TAPS * 2],
    z_d: f32,
    z_route: &[f32; 3],
    thr: &P45Thresholds,
    enable_mute: bool,
    force_mode: P44ForceMode,
    m_out: &mut [f32; P44_ERB],
    c_out: &mut [f32; P44_DF * P44_TAPS * 2],
) -> P44RouteWeights {
    let d_proc = if force_mode == P44ForceMode::CleanIdentity {
        0.0
    } else {
        hard_sigmoid_gate(z_d)
    };
    let one_minus_d = 1.0 - d_proc;

    // Temperature-scaled 3-way softmax (numerically stable)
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
            let wb = (1.0 - wv - wm).clamp(0.0, 1.0);
            (wb, wv, wm)
        }
    };

    for b in 0..P44_ERB {
        let m_e = one_minus_d + d_proc * m_v[b];
        m_out[b] = w_b * m0[b] + w_v * m_e;
    }

    for f in 0..P44_DF {
        let row = f * P44_TAPS * 2;
        for tap in 0..P44_TAPS {
            let re_i = row + tap * 2;
            let im_i = re_i + 1;
            let id_re = if tap == P44_TAPS - 1 {
                one_minus_d
            } else {
                0.0
            };
            let c_e_re = id_re + d_proc * c_v[re_i];
            let c_e_im = d_proc * c_v[im_i];
            c_out[re_i] = w_b * c0[re_i] + w_v * c_e_re;
            c_out[im_i] = w_b * c0[im_i] + w_v * c_e_im;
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
    fn simplex_disjoint_and_forced_modes_exact() {
        let m0 = [0.65f32; P44_ERB];
        let mut c0 = [0.02f32; P44_DF * P44_TAPS * 2];
        let m_v = [0.85f32; P44_ERB];
        let c_v = [-0.03f32; P44_DF * P44_TAPS * 2];
        c0[4 * 2] = 0.9;
        let mut m_out = [0.0f32; P44_ERB];
        let mut c_out = [0.0f32; P44_DF * P44_TAPS * 2];
        let thr = P45Thresholds::default();

        // Forced Base exact
        let rb = p45_route_and_mix_hop(
            &m0,
            &c0,
            &m_v,
            &c_v,
            2.0,
            &[-5.0, 5.0, -5.0],
            &thr,
            true,
            P44ForceMode::Base,
            &mut m_out,
            &mut c_out,
        );
        assert_eq!((rb.w_b, rb.w_v, rb.w_m), (1.0, 0.0, 0.0));
        assert_eq!(m_out, m0);
        assert_eq!(c_out, c0);

        // Forced CleanIdentity exact (m = 1, C = I_4)
        let rid = p45_route_and_mix_hop(
            &m0,
            &c0,
            &m_v,
            &c_v,
            9.0,
            &[5.0, -5.0, -5.0],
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

        // Forced Mute exact 0
        let rm = p45_route_and_mix_hop(
            &m0,
            &c0,
            &m_v,
            &c_v,
            0.0,
            &[5.0, -5.0, -5.0],
            &thr,
            true,
            P44ForceMode::Mute,
            &mut m_out,
            &mut c_out,
        );
        assert_eq!(rm.w_m, 1.0);
        assert!(m_out.iter().all(|&x| x == 0.0));
        assert!(c_out.iter().all(|&x| x == 0.0));

        // Auto mode disjointness over sweeping logits
        for a in -6..=6 {
            for b in -6..=6 {
                let rw = p45_route_and_mix_hop(
                    &m0,
                    &c0,
                    &m_v,
                    &c_v,
                    0.5,
                    &[a as f32, b as f32, 0.0],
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
