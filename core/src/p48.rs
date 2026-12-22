//! Phase 48 — Fixed-Capacity Dual-Head Causal Singing Protection (`P48_DualHead`).
//! Pure Rust, `#![forbid(unsafe_code)]`, 0 external deps, 0 heap allocations on hot path,
//! 0 samples added algorithmic lookahead.
//!
//! Exact bit-for-bit mirror of `bench/phase48-protocol.md` §3 and `tools/p48_model.py`:
//!   1. Independent confident-interference attenuation `A_{t,b} in [0.25, 1.0]`:
//!      `A_{t,b} = 1 - 0.75 * sat((0.20 - p_{t,b}) / 0.20) * sat((q_{t,b} - 0.80) / 0.20)`.
//!   2. Uncertainty-bounded vocal protection floor `F_{t,b} in [0, 10^(-5/20)]`:
//!      `U_{t,b} = 4 * p_{t,b} * (1 - p_{t,b})`,
//!      `F_{t,b} = 10^(-5/20) * 1[p_{t,b} > 0.90] * sat(1 - U_{t,b} / 0.36) * sqrt(1 - q_{t,b})`.
//!   3. High-frequency ERB correction (`f >= 96`): `M'_{t,b} = max(A_{t,b} * M^0_{t,b}, F_{t,b})`.
//!   4. Low-frequency exact complex current-tap DF correction (`f < 96`):
//!      Updates ONLY the current-frame complex tap `k = 4` (`C'_{t,f,4} = C^a_{t,f,4} + Delta C`)
//!      so realized mixture gain satisfies `|Z'_{t,f}| = max(|Z^a_{t,f}|, F_{t,b(f)} |X_{t,f}|)`
//!      while preserving real DC/Nyquist conventions and exact mixture-frozen component additivity
//!      `H_X(S + N) = H_X(S) + H_X(N)`.

use crate::p44::{P44_BINS, P44_DF, P44_ERB, P44_TAPS};

pub const P48_ERB: usize = P44_ERB;
pub const P48_DF: usize = P44_DF;
pub const P48_BINS: usize = P44_BINS;
pub const P48_TAPS: usize = P44_TAPS;

/// Exact 48 kHz / 960-window / 32-band DeepFilterNet3 ERB bin widths (sum = 481).
pub const P48_CANONICAL_ERB_WIDTHS: [usize; P48_ERB] = [
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 5, 5, 7, 7, 8, 10, 12, 13, 15, 18, 20, 24, 28, 31, 37,
    42, 50, 56, 67,
];

/// `10^(-5/20)` in IEEE-754 single precision (`0.56234133`).
pub const P48_FLOOR_MAX: f32 = 0.562_341_33;
pub const P48_PRESENCE_FLOOR_THR: f32 = 0.90;
pub const P48_UNCERTAINTY_SCALE: f32 = 0.36;
pub const P48_SUPP_P_THR: f32 = 0.20;
pub const P48_SUPP_Q_THR: f32 = 0.80;
pub const P48_SUPP_MAX_DROP: f32 = 0.75;
pub const P48_X_EPS: f32 = 1e-8;
pub const P48_UNIT_EPS: f32 = 1e-12;

/// Structural correction mode for controlled Phase 48 screening ablations (`B0..B6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum P48CorrectionMode {
    /// `B0`: Reallocated capacity, both `A` and `F` bypassed (`A = 1`, `F = 0`).
    Bypass,
    /// `B1`: Confident-interference attenuation `A` only (`F = 0`).
    SuppOnly,
    /// `B2`: Uncertainty-bounded vocal protection floor `F` only (`A = 1`).
    FloorOnly,
    /// `B3 / B5 / B6`: Both `A` and uncertainty-bounded `F` active (production default).
    #[default]
    Both,
    /// `B4`: Both `A` and constant floor `F_fixed = 10^(-5/20) * 1[p > 0.90]` without uncertainty scaling.
    BothFixedFloor,
}

impl P48CorrectionMode {
    pub fn from_str_name(name: &str) -> Option<Self> {
        match name {
            "bypass" | "b0" => Some(Self::Bypass),
            "supp_only" | "a_only" | "b1" => Some(Self::SuppOnly),
            "floor_only" | "f_only" | "b2" => Some(Self::FloorOnly),
            "both" | "full" | "b3" | "b5" | "b6" => Some(Self::Both),
            "both_fixed_floor" | "fixed_floor" | "b4" => Some(Self::BothFixedFloor),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bypass => "bypass",
            Self::SuppOnly => "supp_only",
            Self::FloorOnly => "floor_only",
            Self::Both => "both",
            Self::BothFixedFloor => "both_fixed_floor",
        }
    }
}

/// Precomputed stack-allocated frequency-bin (`0..481`) to ERB-band (`0..32`) lookup table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct P48ErbMap {
    pub bin_to_band: [u8; P48_BINS],
}

impl Default for P48ErbMap {
    fn default() -> Self {
        Self::canonical()
    }
}

impl P48ErbMap {
    /// Compile-time canonical DeepFilterNet3 ERB bin map (`0` allocations).
    pub const fn canonical() -> Self {
        let mut bin_to_band = [0u8; P48_BINS];
        let mut offset = 0usize;
        let mut band = 0usize;
        while band < P48_ERB {
            let w = P48_CANONICAL_ERB_WIDTHS[band];
            let mut k = 0usize;
            while k < w && offset < P48_BINS {
                bin_to_band[offset] = band as u8;
                offset += 1;
                k += 1;
            }
            band += 1;
        }
        Self { bin_to_band }
    }

    /// Build exact bin-to-ERB map from runtime `DFState.erb` widths (`0` allocations).
    pub fn from_widths(widths: &[usize]) -> Self {
        let mut bin_to_band = [(P48_ERB - 1) as u8; P48_BINS];
        let mut offset = 0usize;
        for (band, &w) in widths.iter().enumerate().take(P48_ERB) {
            let end = (offset + w).min(P48_BINS);
            for slot in &mut bin_to_band[offset..end] {
                *slot = band as u8;
            }
            offset = end;
        }
        Self { bin_to_band }
    }
}

/// Per-band Phase 48 control outputs for a single 10 ms hop.
#[derive(Debug, Clone, Copy)]
pub struct P48BandControls {
    pub a: [f32; P48_ERB],
    pub u: [f32; P48_ERB],
    pub f: [f32; P48_ERB],
}

impl Default for P48BandControls {
    fn default() -> Self {
        Self {
            a: [1.0; P48_ERB],
            u: [1.0; P48_ERB],
            f: [0.0; P48_ERB],
        }
    }
}

#[inline]
pub fn sat(x: f32) -> f32 {
    if x.is_finite() {
        x.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Compute bounded per-band attenuation `A`, Bernoulli ambiguity `U`, and protection floor `F`.
/// Nonfinite estimator inputs sanitize defensively to neutral `(p=0.5, q=0.5) -> (A=1.0, F=0.0)`.
pub fn p48_compute_band_controls(
    presence: &[f32; P48_ERB],
    interference: &[f32; P48_ERB],
    mode: P48CorrectionMode,
) -> P48BandControls {
    let mut out = P48BandControls::default();
    if mode == P48CorrectionMode::Bypass {
        return out;
    }
    let use_supp = matches!(
        mode,
        P48CorrectionMode::SuppOnly | P48CorrectionMode::Both | P48CorrectionMode::BothFixedFloor
    );
    let use_floor = matches!(
        mode,
        P48CorrectionMode::FloorOnly | P48CorrectionMode::Both | P48CorrectionMode::BothFixedFloor
    );
    let fixed_floor = mode == P48CorrectionMode::BothFixedFloor;

    for b in 0..P48_ERB {
        let p = if presence[b].is_finite() {
            presence[b].clamp(0.0, 1.0)
        } else {
            0.5
        };
        let q = if interference[b].is_finite() {
            interference[b].clamp(0.0, 1.0)
        } else {
            0.5
        };
        let u = (4.0 * p * (1.0 - p)).clamp(0.0, 1.0);
        out.u[b] = u;

        if use_supp {
            let s_p = sat((P48_SUPP_P_THR - p) / P48_SUPP_P_THR);
            let s_q = sat((q - P48_SUPP_Q_THR) / (1.0 - P48_SUPP_Q_THR));
            out.a[b] = (1.0 - P48_SUPP_MAX_DROP * s_p * s_q).clamp(0.25, 1.0);
        }

        if use_floor && p > P48_PRESENCE_FLOOR_THR {
            out.f[b] = if fixed_floor {
                P48_FLOOR_MAX
            } else {
                let u_scale = sat(1.0 - u / P48_UNCERTAINTY_SCALE);
                let q_scale = (1.0 - q).max(0.0).sqrt();
                (P48_FLOOR_MAX * u_scale * q_scale).clamp(0.0, P48_FLOOR_MAX)
            };
        }
    }
    out
}

/// Apply Phase 48 dual-head correction to raw private expert filters `(m_in, c_in)` using
/// mixture spectrum history `spec_history` (`tap = 0..4` where `tap = 4` is current frame `t`).
///
/// Guarantees:
///   - Zero heap allocations (`O(P48_DF * P48_TAPS)` fixed stack arithmetic).
///   - High-frequency ERB gains (`f >= 96`): `M'_{t,b} = max(A_{t,b} M^0_{t,b}, F_{t,b})`.
///   - Low-frequency DF taps (`f < 96`): `C^a = A * C^0`, then current tap `k = 4` receives
///     `Delta C` so `|Z'_{t,f}| = max(|Z^a_{t,f}|, F_{t,b(f)} |X_{t,f}|)` for `|X_{t,f}| > 1e-8`,
///     with `|Delta C| <= F_{t,b(f)}` and real DC convention preserved at `f = 0`.
#[allow(clippy::too_many_arguments)]
pub fn p48_apply_dual_head_correction(
    m_in: &[f32; P48_ERB],
    c_in: &[f32; P48_DF * P48_TAPS * 2],
    spec_history: &[[[f32; 2]; P48_BINS]; P48_TAPS],
    presence: &[f32; P48_ERB],
    interference: &[f32; P48_ERB],
    erb_map: &P48ErbMap,
    mode: P48CorrectionMode,
    m_out: &mut [f32; P48_ERB],
    c_out: &mut [f32; P48_DF * P48_TAPS * 2],
) -> P48BandControls {
    let ctrl = p48_compute_band_controls(presence, interference, mode);
    if mode == P48CorrectionMode::Bypass {
        *m_out = *m_in;
        *c_out = *c_in;
        return ctrl;
    }

    for b in 0..P48_ERB {
        m_out[b] = (ctrl.a[b] * m_in[b]).max(ctrl.f[b]);
    }

    for f in 0..P48_DF {
        let band = erb_map.bin_to_band[f] as usize;
        let a_f = ctrl.a[band];
        let f_floor = ctrl.f[band];
        let row = f * P48_TAPS * 2;

        let mut z_re = 0.0f32;
        let mut z_im = 0.0f32;
        for (tap, hist_frame) in spec_history.iter().enumerate() {
            let idx = row + tap * 2;
            let cre = a_f * c_in[idx];
            let cim = a_f * c_in[idx + 1];
            c_out[idx] = cre;
            c_out[idx + 1] = cim;
            let [xre, xim] = hist_frame[f];
            z_re += cre * xre - cim * xim;
            z_im += cre * xim + cim * xre;
        }

        if f_floor > 0.0 {
            let [x_cur_re, x_cur_im] = spec_history[P48_TAPS - 1][f];
            let cur_idx = row + (P48_TAPS - 1) * 2;
            if f == 0 {
                let x_abs = x_cur_re.abs();
                if x_abs > P48_X_EPS {
                    let r = z_re.abs() / x_abs;
                    let delta = (f_floor - r).max(0.0);
                    if delta > 0.0 {
                        let sz = if z_re >= 0.0 { 1.0 } else { -1.0 };
                        let sx = if x_cur_re > 0.0 { 1.0 } else { -1.0 };
                        c_out[cur_idx] += delta * sz * sx;
                    }
                }
            } else {
                let x_abs = (x_cur_re * x_cur_re + x_cur_im * x_cur_im).sqrt();
                if x_abs > P48_X_EPS {
                    let z_abs = (z_re * z_re + z_im * z_im).sqrt();
                    let r = z_abs / x_abs;
                    let delta = (f_floor - r).max(0.0);
                    if delta > 0.0 {
                        let (uz_re, uz_im) = if z_abs > P48_UNIT_EPS {
                            (z_re / z_abs, z_im / z_abs)
                        } else {
                            (1.0, 0.0)
                        };
                        let ux_re = x_cur_re / x_abs;
                        let ux_im = x_cur_im / x_abs;
                        // delta * unit(Z^a) * conj(unit(X))
                        let dc_re = delta * (uz_re * ux_re + uz_im * ux_im);
                        let dc_im = delta * (uz_im * ux_re - uz_re * ux_im);
                        c_out[cur_idx] += dc_re;
                        c_out[cur_idx + 1] += dc_im;
                    }
                }
            }
        }
    }

    ctrl
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply_df_bin(
        c: &[f32; P48_DF * P48_TAPS * 2],
        hist: &[[[f32; 2]; P48_BINS]; P48_TAPS],
        f: usize,
    ) -> [f32; 2] {
        let row = f * P48_TAPS * 2;
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        for (tap, fr) in hist.iter().enumerate() {
            let idx = row + tap * 2;
            let [xr, xi] = fr[f];
            re += c[idx] * xr - c[idx + 1] * xi;
            im += c[idx] * xi + c[idx + 1] * xr;
        }
        [re, im]
    }

    #[test]
    fn canonical_erb_map_covers_all_481_bins() {
        let sum: usize = P48_CANONICAL_ERB_WIDTHS.iter().sum();
        assert_eq!(sum, P48_BINS);
        let m1 = P48ErbMap::canonical();
        let m2 = P48ErbMap::from_widths(&P48_CANONICAL_ERB_WIDTHS);
        assert_eq!(m1, m2);
        assert_eq!(m1.bin_to_band[0], 0);
        assert_eq!(m1.bin_to_band[95], 21);
        assert_eq!(m1.bin_to_band[96], 21);
        assert_eq!(m1.bin_to_band[480], 31);
    }

    #[test]
    fn neutral_and_mutually_exclusive_regions() {
        let p_mid = [0.5f32; P48_ERB];
        let q_mid = [0.5f32; P48_ERB];
        let c_mid = p48_compute_band_controls(&p_mid, &q_mid, P48CorrectionMode::Both);
        for b in 0..P48_ERB {
            assert_eq!(c_mid.a[b], 1.0);
            assert_eq!(c_mid.f[b], 0.0);
        }

        // Confident interference -> A = 0.25, F = 0.0
        let p_neg = [0.0f32; P48_ERB];
        let q_neg = [1.0f32; P48_ERB];
        let c_neg = p48_compute_band_controls(&p_neg, &q_neg, P48CorrectionMode::Both);
        for b in 0..P48_ERB {
            assert!((c_neg.a[b] - 0.25).abs() < 1e-6);
            assert_eq!(c_neg.f[b], 0.0);
        }

        // Confident vocal -> A = 1.0, F = P48_FLOOR_MAX when p=1, q=0
        let p_voc = [1.0f32; P48_ERB];
        let q_voc = [0.0f32; P48_ERB];
        let c_voc = p48_compute_band_controls(&p_voc, &q_voc, P48CorrectionMode::Both);
        for b in 0..P48_ERB {
            assert_eq!(c_voc.a[b], 1.0);
            assert!((c_voc.f[b] - P48_FLOOR_MAX).abs() < 1e-6);
        }

        // Sweep all (p, q) grid: A < 1 and F > 0 NEVER co-occur!
        for pi in 0..=100 {
            for qi in 0..=100 {
                let p = [pi as f32 / 100.0; P48_ERB];
                let q = [qi as f32 / 100.0; P48_ERB];
                let c = p48_compute_band_controls(&p, &q, P48CorrectionMode::Both);
                assert!(!(c.a[0] < 1.0 && c.f[0] > 0.0));
                assert!(c.a[0] >= 0.25 && c.a[0] <= 1.0);
                assert!(c.f[0] >= 0.0 && c.f[0] <= P48_FLOOR_MAX);
            }
        }
    }

    #[test]
    fn complex_df_current_tap_exact_gain_bound_and_component_additivity() {
        let map = P48ErbMap::canonical();
        let mut s_hist = [[[0.0f32; 2]; P48_BINS]; P48_TAPS];
        let mut n_hist = [[[0.0f32; 2]; P48_BINS]; P48_TAPS];
        let mut x_hist = [[[0.0f32; 2]; P48_BINS]; P48_TAPS];
        let mut c_in = [0.0f32; P48_DF * P48_TAPS * 2];
        let m_in = [0.05f32; P48_ERB];

        let mut seed = 1234567u32;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / 8_388_608.0) - 1.0
        };
        for tap in 0..P48_TAPS {
            for f in 0..P48_BINS {
                let sr = next_f() * 0.4;
                let si = if f == 0 || f == P48_BINS - 1 {
                    0.0
                } else {
                    next_f() * 0.4
                };
                let nr = next_f() * 0.3;
                let ni = if f == 0 || f == P48_BINS - 1 {
                    0.0
                } else {
                    next_f() * 0.3
                };
                s_hist[tap][f] = [sr, si];
                n_hist[tap][f] = [nr, ni];
                x_hist[tap][f] = [sr + nr, si + ni];
            }
        }
        // Make bin 7 exact cancellation (`Z^a == 0`) to test zero-vector fallback!
        for v in &mut c_in {
            *v = next_f() * 0.04;
        }
        for tap in 0..P48_TAPS {
            c_in[7 * P48_TAPS * 2 + tap * 2] = 0.0;
            c_in[7 * P48_TAPS * 2 + tap * 2 + 1] = 0.0;
        }
        // Make bin 9 near-zero mixture (`|X| < 1e-8`) to test negligible-bin guard!
        x_hist[P48_TAPS - 1][9] = [1e-10, -1e-10];
        s_hist[P48_TAPS - 1][9] = [1e-10, 0.0];
        n_hist[P48_TAPS - 1][9] = [0.0, -1e-10];

        let mut p = [0.98f32; P48_ERB];
        let mut q = [0.10f32; P48_ERB];
        p[2] = 0.05;
        q[2] = 0.95; // suppression region on bins 4..5

        let mut m_out = [0.0f32; P48_ERB];
        let mut c_out = [0.0f32; P48_DF * P48_TAPS * 2];
        let ctrl = p48_apply_dual_head_correction(
            &m_in,
            &c_in,
            &x_hist,
            &p,
            &q,
            &map,
            P48CorrectionMode::Both,
            &mut m_out,
            &mut c_out,
        );

        // Verify exact gain bound, |Delta C| <= F, unchanged earlier taps, and additivity!
        for f in 0..P48_DF {
            let b = map.bin_to_band[f] as usize;
            let row = f * P48_TAPS * 2;
            for tap in 0..(P48_TAPS - 1) {
                let idx = row + tap * 2;
                assert!((c_out[idx] - ctrl.a[b] * c_in[idx]).abs() < 1e-7);
                assert!((c_out[idx + 1] - ctrl.a[b] * c_in[idx + 1]).abs() < 1e-7);
            }
            let cur = row + (P48_TAPS - 1) * 2;
            let dcre = c_out[cur] - ctrl.a[b] * c_in[cur];
            let dcim = c_out[cur + 1] - ctrl.a[b] * c_in[cur + 1];
            let dc_norm = (dcre * dcre + dcim * dcim).sqrt();
            assert!(dc_norm <= ctrl.f[b] + 1e-6);
            if f == 0 {
                assert_eq!(dcim, 0.0);
            }

            let zx = apply_df_bin(&c_out, &x_hist, f);
            let zs = apply_df_bin(&c_out, &s_hist, f);
            let zn = apply_df_bin(&c_out, &n_hist, f);
            assert!((zx[0] - (zs[0] + zn[0])).abs() < 1e-5);
            assert!((zx[1] - (zs[1] + zn[1])).abs() < 1e-5);

            if f == 9 {
                assert_eq!(dcre, 0.0);
                assert_eq!(dcim, 0.0);
            } else if ctrl.f[b] > 0.0 {
                let [xr, xi] = x_hist[P48_TAPS - 1][f];
                if f == 0 {
                    let x_abs = xr.abs();
                    if x_abs > P48_X_EPS {
                        assert!(zx[0].abs() + 1e-5 >= ctrl.f[b] * x_abs);
                    }
                } else {
                    let x_abs = (xr * xr + xi * xi).sqrt();
                    let z_abs = (zx[0] * zx[0] + zx[1] * zx[1]).sqrt();
                    assert!(z_abs + 1e-5 >= ctrl.f[b] * x_abs);
                }
            }
        }
    }

    #[test]
    fn nonfinite_inputs_sanitize_to_neutral() {
        let p = [f32::NAN; P48_ERB];
        let q = [f32::INFINITY; P48_ERB];
        let c = p48_compute_band_controls(&p, &q, P48CorrectionMode::Both);
        for b in 0..P48_ERB {
            assert_eq!(c.a[b], 1.0);
            assert_eq!(c.f[b], 0.0);
        }
    }
}
