//! Special-function Ephraim-Malah MMSE Log-Spectral Amplitude (`MMSE-LSA`) gain via
//! Minimax-Chebyshev Exponential Integral `E_1(v)` and Causal Minimum-Phase Cepstral Lifting.
//!
//! Pure Rust, `#![forbid(unsafe_code)]`, 0 external deps, 0 heap allocs on real-time path.

use crate::fft1024::{FFT_BINS, FFT_N, FftPlan1024};

/// Exact exponential integral `E_1(v) = integral_v^inf (exp(-t) / t) dt` for `v > 0`.
/// Minimax rational Chebyshev approximation (Abramowitz & Stegun 5.1.53 & 5.1.56):
/// `< 2e-7` absolute error on `(0, 1]` and `< 2e-8` relative error on `(1, inf)`.
#[inline]
pub fn expint_e1(v: f32) -> f32 {
    if !v.is_finite() || v <= 0.0 {
        return 30.0;
    }
    if v > 40.0 {
        return 0.0;
    }
    let x = f64::from(v);
    let val = if x <= 1.0 {
        let poly = -0.577_215_66
            + x * (0.999_991_93
                + x * (-0.249_910_55
                    + x * (0.055_199_68 + x * (-0.009_760_04 + x * 0.001_078_57))));
        -x.ln() + poly
    } else {
        let num = (((x + 8.573_328_740_1) * x + 18.059_016_973_0) * x + 8.634_760_892_5) * x
            + 0.267_773_734_3;
        let den = (((x + 9.573_322_345_4) * x + 25.632_956_148_6) * x + 21.099_653_082_7) * x
            + 3.958_496_922_8;
        (num / den) * (-x).exp() / x
    };
    (val as f32).max(0.0)
}

/// Exact Ephraim-Malah MMSE Log-Spectral Amplitude (MMSE-LSA) gain:
/// `G_LSA(xi, gamma) = (xi / (1 + xi)) * exp(0.5 * E_1(gamma * xi / (1 + xi)))`.
#[inline]
pub fn mmse_lsa_gain(xi: f32, gamma: f32, g_min: f32) -> f32 {
    let xi_c = xi.clamp(1.0e-5, 1.0e4);
    let gam_c = gamma.clamp(1.0e-5, 1.0e4);
    let ratio = xi_c / (1.0 + xi_c);
    let v = (ratio * gam_c).clamp(1.0e-6, 40.0);
    let g = ratio * (0.5 * expint_e1(v)).exp();
    if g.is_finite() {
        g.clamp(g_min, 1.0)
    } else {
        g_min
    }
}

/// Construct exact causal minimum-phase transfer function `H_min[k] = G[k] * exp(j * phi_min[k])`
/// via real-cepstrum Hilbert lifting (`0`-sample delay, compact causal tail `<< 544` overlap).
pub fn build_minimum_phase(
    fft: &FftPlan1024,
    g_mag: &[f32; FFT_BINS],
    h_min: &mut [[f32; 2]; FFT_BINS],
    re: &mut [f32; FFT_N],
    im: &mut [f32; FFT_N],
) {
    for k in 0..FFT_BINS {
        re[k] = g_mag[k].clamp(1.0e-3, 1.0).ln();
        im[k] = 0.0;
    }
    for k in 1..(FFT_BINS - 1) {
        re[FFT_N - k] = re[k];
        im[FFT_N - k] = 0.0;
    }
    fft.run(re, im, true);
    im.fill(0.0);
    for (n, slot) in re.iter_mut().enumerate().take(FFT_N / 2).skip(1) {
        let taper = if n < 384 {
            1.0
        } else {
            0.5 * (1.0 + (std::f32::consts::PI * (n - 384) as f32 / 128.0).cos())
        };
        *slot *= 2.0 * taper;
    }
    re[FFT_N / 2] = 0.0;
    re[(FFT_N / 2 + 1)..FFT_N].fill(0.0);
    fft.run(re, im, false);
    for k in 0..FFT_BINS {
        let mag = re[k].clamp(-7.0, 0.0).exp();
        let (s, c) = im[k].sin_cos();
        h_min[k] = [mag * c, mag * s];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expint_e1_matches_high_precision_reference_table() {
        let refs = [
            (1.0e-4f32, 8.633_224_7f32),
            (0.01, 4.037_929_6),
            (0.1, 1.822_924),
            (0.5, 0.559_773_6),
            (1.0, 0.219_383_93),
            (2.0, 0.048_900_51),
            (5.0, 1.148_295_6e-3),
            (10.0, 4.156_969e-6),
        ];
        for &(v, truth) in &refs {
            let got = expint_e1(v);
            let rel = (got - truth).abs() / truth;
            assert!(
                rel < 2.0e-5,
                "expint_e1({v}) = {got}, truth = {truth}, rel_err = {rel:.2e}"
            );
        }
        assert_eq!(expint_e1(50.0), 0.0);
        assert!(mmse_lsa_gain(100.0, 100.0, 0.04) > 0.98);
        assert!((mmse_lsa_gain(1e-4, 0.1, 0.04) - 0.04).abs() < 1e-4);

        // Unity magnitude gain yields exact unity identity H_min[k] == (1, 0).
        let fft = FftPlan1024::new();
        let g = [1.0f32; FFT_BINS];
        let mut h_min = [[0.0f32; 2]; FFT_BINS];
        let mut re = [0.0f32; FFT_N];
        let mut im = [0.0f32; FFT_N];
        build_minimum_phase(&fft, &g, &mut h_min, &mut re, &mut im);
        for h in h_min.iter().take(FFT_BINS) {
            assert!((h[0] - 1.0).abs() < 1e-5 && h[1].abs() < 1e-5);
        }
    }
}
