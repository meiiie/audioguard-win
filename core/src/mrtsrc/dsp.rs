//! Zero-allocation DSP primitives (`RealFft512`, quickselect, constants) for `HarmonicShield v7`.
use std::f32::consts::TAU;

pub const MR_HOP: usize = 480;
pub const MR_BINS: usize = 481; // 960-sample STFT single-sided spectrum (0..24 kHz, df = 50 Hz)
pub(super) const SB: usize = 160; // 0..8 kHz restoration band (99% of full-band oracle ceiling)
pub(super) const DF_STFT: f32 = 50.0;

pub(super) const DECIM: usize = 4;
pub(super) const HOP_L: usize = MR_HOP / DECIM; // 120 samples at 12 kHz
pub(super) const N_LONG: usize = 512; // 42.67 ms causal trailing window at 12 kHz
pub(super) const HALF_L: usize = N_LONG / 2; // 256-pt complex core for 512-pt real FFT
pub(super) const BINS_L: usize = N_LONG / 2 + 1; // 257 Hermitian bins
pub(super) const DF_LONG: f32 = 12_000.0 / (N_LONG as f32); // 23.4375 Hz
pub(super) const SCAN_L: usize = 185; // 0..4.34 kHz long-grid scan

pub(super) const FIR_LEN: usize = 13;
pub(super) const DECIM_FIR: [f32; FIR_LEN] = [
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

pub(super) const LUT_LEN: usize = 65; // delta in [0.0, 1.60] step 0.025
pub(super) const MAX_M: usize = 20;
pub(super) const H_WIN: usize = 16;
pub(super) const MAX_PEAKS: usize = 14;
pub(super) const MAX_CANDS: usize = 40;
pub(super) const INV_Q25_EXP: f32 = 1.0 / 0.287_682_1; // 1 / (-ln 0.75)
pub(super) const EPS: f32 = 1e-22;

/// Zero-allocation 512-point real forward FFT via a 256-point complex radix-2 core.
#[derive(Clone)]
pub struct RealFft512 {
    bitrev: [u16; HALF_L],
    cos_h: [f32; HALF_L / 2],
    sin_h: [f32; HALF_L / 2],
    cos_u: [f32; HALF_L],
    sin_u: [f32; HALF_L],
}

impl Default for RealFft512 {
    fn default() -> Self {
        Self::new()
    }
}

impl RealFft512 {
    pub fn new() -> Self {
        let mut bitrev = [0u16; HALF_L];
        let mut j = 0usize;
        for slot in &mut bitrev {
            *slot = j as u16;
            let mut bit = HALF_L >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
        }
        let mut cos_h = [0.0f32; HALF_L / 2];
        let mut sin_h = [0.0f32; HALF_L / 2];
        for k in 0..(HALF_L / 2) {
            let (s, c) = (TAU * (k as f32) / (HALF_L as f32)).sin_cos();
            cos_h[k] = c;
            sin_h[k] = s;
        }
        let mut cos_u = [0.0f32; HALF_L];
        let mut sin_u = [0.0f32; HALF_L];
        for k in 0..HALF_L {
            let (s, c) = (TAU * (k as f32) / (N_LONG as f32)).sin_cos();
            cos_u[k] = c;
            sin_u[k] = s;
        }
        Self {
            bitrev,
            cos_h,
            sin_h,
            cos_u,
            sin_u,
        }
    }

    #[inline]
    pub fn forward(
        &self,
        x: &[f32; N_LONG],
        re: &mut [f32; HALF_L],
        im: &mut [f32; HALF_L],
        out: &mut [[f32; 2]; BINS_L],
    ) {
        for m in 0..HALF_L {
            re[m] = x[2 * m];
            im[m] = x[2 * m + 1];
        }
        for i in 0..HALF_L {
            let j = self.bitrev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2usize;
        while len <= HALF_L {
            let half = len >> 1;
            let stride = HALF_L / len;
            let mut start = 0usize;
            while start < HALF_L {
                for k in 0..half {
                    let tw = k * stride;
                    let wr = self.cos_h[tw];
                    let wi = -self.sin_h[tw];
                    let u = start + k;
                    let v = u + half;
                    let rv = re[v];
                    let iv = im[v];
                    let tr = rv * wr - iv * wi;
                    let ti = rv * wi + iv * wr;
                    re[v] = re[u] - tr;
                    im[v] = im[u] - ti;
                    re[u] += tr;
                    im[u] += ti;
                }
                start += len;
            }
            len <<= 1;
        }
        out[0] = [re[0] + im[0], 0.0];
        out[HALF_L] = [re[0] - im[0], 0.0];
        let q = HALF_L / 2;
        out[q] = [re[q], -im[q]];
        for k in 1..q {
            let nk = HALF_L - k;
            let (zr, zi) = (re[k], im[k]);
            let (cr, ci) = (re[nk], -im[nk]);
            let er = 0.5 * (zr + cr);
            let ei = 0.5 * (zi + ci);
            let or = 0.5 * (zi - ci);
            let oi = 0.5 * (cr - zr);
            let wr = self.cos_u[k];
            let wi = -self.sin_u[k];
            let tr = wr * or - wi * oi;
            let ti = wr * oi + wi * or;
            out[k] = [er + tr, ei + ti];
            out[nk] = [er - tr, -(ei - ti)];
        }
    }
}

/// Exact fast order statistic `idx` from a small slice using in-place quickselect (`0` heap alloc).
#[inline]
pub(super) fn quickselect_f32(buf: &mut [f32], k: usize) -> f32 {
    let mut left = 0usize;
    let mut right = buf.len() - 1;
    while left < right {
        let mid = (left + right) >> 1;
        let pivot = buf[mid];
        buf.swap(mid, right);
        let mut store = left;
        for i in left..right {
            if buf[i] < pivot {
                buf.swap(store, i);
                store += 1;
            }
        }
        buf.swap(store, right);
        if store == k {
            return buf[k];
        } else if store < k {
            left = store + 1;
        } else {
            right = store - 1;
        }
    }
    buf[left]
}

#[inline]
pub(super) fn median_small(buf: &mut [f32]) -> f32 {
    let n = buf.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        quickselect_f32(buf, n / 2)
    } else {
        let hi = quickselect_f32(buf, n / 2);
        let lo = quickselect_f32(&mut buf[..n / 2], n / 2 - 1);
        0.5 * (lo + hi)
    }
}
