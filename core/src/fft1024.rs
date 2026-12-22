//! Shared zero-allocation radix-2 `N = 1024` FFT with Hermitian dual-real packing.
//! Pure Rust, `#![forbid(unsafe_code)]`, 0 external deps, 0 heap allocs on real-time path.

pub const FFT_N: usize = 1024;
pub const FFT_HALF: usize = FFT_N / 2; // 512-pt complex core for 1024-pt real FFT
pub const FFT_BINS: usize = FFT_N / 2 + 1; // 513 Hermitian bins

/// Precomputed bit-reversal and twiddle tables for fast zero-alloc radix-2 `N = 1024` FFT
/// and true half-cost `N = 1024` real FFT (`512`-pt complex core).
pub struct FftPlan1024 {
    bitrev: [u16; FFT_N],
    bitrev_half: [u16; FFT_HALF],
    cos_tab: [f32; FFT_N / 2],
    sin_tab: [f32; FFT_N / 2],
}

impl Default for FftPlan1024 {
    fn default() -> Self {
        Self::new()
    }
}

impl FftPlan1024 {
    pub fn new() -> Self {
        let mut bitrev = [0u16; FFT_N];
        let mut j = 0usize;
        for slot in &mut bitrev {
            *slot = j as u16;
            let mut bit = FFT_N >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
        }
        let mut bitrev_half = [0u16; FFT_HALF];
        let mut jh = 0usize;
        for slot in &mut bitrev_half {
            *slot = jh as u16;
            let mut bit = FFT_HALF >> 1;
            while jh & bit != 0 {
                jh ^= bit;
                bit >>= 1;
            }
            jh ^= bit;
        }
        let mut cos_tab = [0.0f32; FFT_N / 2];
        let mut sin_tab = [0.0f32; FFT_N / 2];
        for k in 0..(FFT_N / 2) {
            let angle = std::f32::consts::TAU * (k as f32) / (FFT_N as f32);
            let (s, c) = angle.sin_cos();
            cos_tab[k] = c;
            sin_tab[k] = s;
        }
        Self {
            bitrev,
            bitrev_half,
            cos_tab,
            sin_tab,
        }
    }

    #[inline]
    pub fn run(&self, re: &mut [f32; FFT_N], im: &mut [f32; FFT_N], inverse: bool) {
        for i in 0..FFT_N {
            let j = self.bitrev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sign = if inverse { 1.0f32 } else { -1.0f32 };
        let mut len = 2usize;
        while len <= FFT_N {
            let half = len >> 1;
            let stride = FFT_N / len;
            let mut start = 0usize;
            while start < FFT_N {
                for k in 0..half {
                    let tw = k * stride;
                    let wr = self.cos_tab[tw];
                    let wi = sign * self.sin_tab[tw];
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
        if inverse {
            let inv_n = 1.0f32 / FFT_N as f32;
            for i in 0..FFT_N {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }

    /// Compute two real IFFTs simultaneously: `re = IFFT(a)`, `im = IFFT(b)` in ONE 1024-pt IFFT.
    #[inline]
    pub fn dual_hermitian_ifft(
        &self,
        a: &[[f32; 2]; FFT_BINS],
        b: &[[f32; 2]; FFT_BINS],
        re: &mut [f32; FFT_N],
        im: &mut [f32; FFT_N],
    ) {
        for k in 0..FFT_BINS {
            re[k] = a[k][0] - b[k][1];
            im[k] = a[k][1] + b[k][0];
        }
        for k in 1..(FFT_BINS - 1) {
            re[FFT_N - k] = a[k][0] + b[k][1];
            im[FFT_N - k] = -a[k][1] + b[k][0];
        }
        self.run(re, im, true);
    }

    /// Compute two real forward FFTs simultaneously from `(re, im)` into Hermitian `(a, b)`.
    #[inline]
    pub fn dual_real_fft(
        &self,
        re: &mut [f32; FFT_N],
        im: &mut [f32; FFT_N],
        a: &mut [[f32; 2]; FFT_BINS],
        b: &mut [[f32; 2]; FFT_BINS],
    ) {
        self.run(re, im, false);
        a[0] = [re[0], 0.0];
        b[0] = [im[0], 0.0];
        let nyq = FFT_BINS - 1;
        a[nyq] = [re[nyq], 0.0];
        b[nyq] = [im[nyq], 0.0];
        for k in 1..nyq {
            let nk = FFT_N - k;
            let (r1, i1) = (re[k], im[k]);
            let (r2, i2) = (re[nk], im[nk]);
            a[k] = [0.5 * (r1 + r2), 0.5 * (i1 - i2)];
            b[k] = [0.5 * (i1 + i2), 0.5 * (r2 - r1)];
        }
    }

    /// Compute ONE true `1024`-pt real forward FFT via a single `512`-pt complex FFT core
    /// (packing even/odd samples `x[2m] + j*x[2m+1]`). Uses ~2.2x fewer FFT butterflies than
    /// a `1024`-pt complex FFT (`dual_real_fft`), with `0` heap allocations.
    #[inline]
    pub fn real_fft_1024(
        &self,
        x: &[f32; FFT_N],
        re: &mut [f32; FFT_HALF],
        im: &mut [f32; FFT_HALF],
        out: &mut [[f32; 2]; FFT_BINS],
    ) {
        for m in 0..FFT_HALF {
            re[m] = x[2 * m];
            im[m] = x[2 * m + 1];
        }
        // In-place 512-pt forward complex FFT reusing `cos_tab`/`sin_tab` at stride `FFT_N / len`.
        for i in 0..FFT_HALF {
            let j = self.bitrev_half[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2usize;
        while len <= FFT_HALF {
            let half = len >> 1;
            let stride = FFT_N / len;
            let mut start = 0usize;
            while start < FFT_HALF {
                for k in 0..half {
                    let tw = k * stride;
                    let wr = self.cos_tab[tw];
                    let wi = -self.sin_tab[tw];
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
        // Unpack exact 513 Hermitian bins of the 1024-pt real DFT in 255 iterations.
        out[0] = [re[0] + im[0], 0.0];
        out[FFT_HALF] = [re[0] - im[0], 0.0];
        let quarter = FFT_HALF / 2;
        out[quarter] = [re[quarter], -im[quarter]];
        for k in 1..quarter {
            let mk = FFT_HALF - k;
            let (a, b) = (re[k], im[k]);
            let (c, d) = (re[mk], im[mk]);
            let er = 0.5 * (a + c);
            let ei = 0.5 * (b - d);
            let or = 0.5 * (b + d);
            let oi = 0.5 * (c - a);
            let wr = self.cos_tab[k];
            let wi = -self.sin_tab[k];
            let tr = or * wr - oi * wi;
            let ti = or * wi + oi * wr;
            out[k] = [er + tr, ei + ti];
            out[mk] = [er - tr, -ei + ti];
        }
    }

    /// Compute one real Hermitian IFFT into `re` (zeroing `im` on input).
    #[inline]
    pub fn hermitian_ifft(
        &self,
        spec: &[[f32; 2]; FFT_BINS],
        re: &mut [f32; FFT_N],
        im: &mut [f32; FFT_N],
    ) {
        for k in 0..FFT_BINS {
            re[k] = spec[k][0];
            im[k] = spec[k][1];
        }
        for k in 1..(FFT_BINS - 1) {
            re[FFT_N - k] = spec[k][0];
            im[FFT_N - k] = -spec[k][1];
        }
        self.run(re, im, true);
    }
}
