//! Zero-allocation-per-hop AVX2+FMA `DFN3-LL` engine + `HarmonicShield` (v4.1 Universal & v6 SST).
//!
//! Directly runs DeepFilterNet3-LL from `enc.onnx`, `erb_dec.onnx`, `df_dec.onnx` without
//! `tract-onnx` or `onnxruntime.dll`, matching the reference graph to `<= 1e-5`.

use crate::cough_guard::CoughGuard;
use crate::onnx_pb::{load_onnx_f32_map, take_vec};
use audio_core::{
    Frame, HOP, mrtsrc::HarmonicShieldV7, pcm, singing::HarmonicShield, sst::SstHarmonicShieldV6,
};
use df::{Complex32 as C, DFState};
use std::collections::HashMap;
use std::path::Path;

const H512: usize = 512;
const H256: usize = 256;
const G3H: usize = 1536;
const G3H_HALF: usize = 768;
const C64: usize = 64;
const ERB_BANDS: usize = 32;
const DF_BINS: usize = 96;
const DF_TAPS: usize = 5;
const SPEC_BINS: usize = HOP + 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShieldMode {
    Speech = 0,
    Universal = 1,
    SingingV6 = 2,
    SingingV7 = 3,
}

impl ShieldMode {
    pub fn from_param(v: f32) -> Self {
        if v < 0.20 {
            Self::Speech
        } else if v < 0.55 {
            Self::Universal
        } else if v < 0.85 {
            Self::SingingV6
        } else {
            Self::SingingV7
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Speech => "Speech",
            Self::Universal => "Univ",
            Self::SingingV6 => "SingV6",
            Self::SingingV7 => "SingV7",
        }
    }
}

#[inline]
fn relu(x: f32) -> f32 {
    x.max(0.0)
}

fn transpose_64x64(src: &[f32]) -> Vec<f32> {
    let mut dst = vec![0.0f32; C64 * C64];
    for oc in 0..C64 {
        for ic in 0..C64 {
            dst[ic * C64 + oc] = src[oc * C64 + ic];
        }
    }
    dst
}

#[inline]
fn split_half_row(half: usize, blk: usize, j: usize) -> usize {
    let gate = blk / 8;
    let sub = (blk % 8) * 32 + j;
    gate * H512 + half * H256 + sub
}

fn pack_half_1536x512(src: &[f32], half: usize) -> Vec<f32> {
    let mut packed = vec![0.0f32; 24 * H512 * 32];
    for blk in 0..24usize {
        for k in 0..H512 {
            let dst_base = blk * H512 * 32 + k * 32;
            for j in 0..32usize {
                let row = split_half_row(half, blk, j);
                packed[dst_base + j] = src[row * H512 + k];
            }
        }
    }
    packed
}

fn pack_half_bias(src: &[f32], half: usize) -> [f32; G3H_HALF] {
    let mut out = [0.0f32; G3H_HALF];
    for blk in 0..24usize {
        for j in 0..32usize {
            out[blk * 32 + j] = src[split_half_row(half, blk, j)];
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemv1_half_avx2(
    mat_half: &[f32],
    x: &[f32; H512],
    bias_half: &[f32; G3H_HALF],
    out_half: &mut [f32; G3H_HALF],
) {
    use std::arch::x86_64::*;
    let m_ptr = mat_half.as_ptr();
    let b_ptr = bias_half.as_ptr();
    let o_ptr = out_half.as_mut_ptr();
    for blk in 0..24usize {
        let bo = blk * 32;
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut s2 = _mm256_setzero_ps();
        let mut s3 = _mm256_setzero_ps();
        let mut wp = unsafe { m_ptr.add(blk * H512 * 32) };
        for &xk in x.iter() {
            let xv = _mm256_set1_ps(xk);
            unsafe {
                s0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp), s0);
                s1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(8)), s1);
                s2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(16)), s2);
                s3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(24)), s3);
                wp = wp.add(32);
            }
        }
        unsafe {
            _mm256_storeu_ps(
                o_ptr.add(bo),
                _mm256_add_ps(s0, _mm256_loadu_ps(b_ptr.add(bo))),
            );
            _mm256_storeu_ps(
                o_ptr.add(bo + 8),
                _mm256_add_ps(s1, _mm256_loadu_ps(b_ptr.add(bo + 8))),
            );
            _mm256_storeu_ps(
                o_ptr.add(bo + 16),
                _mm256_add_ps(s2, _mm256_loadu_ps(b_ptr.add(bo + 16))),
            );
            _mm256_storeu_ps(
                o_ptr.add(bo + 24),
                _mm256_add_ps(s3, _mm256_loadu_ps(b_ptr.add(bo + 24))),
            );
        }
    }
}

fn gemv1_half_scalar(
    mat_half: &[f32],
    x: &[f32; H512],
    bias_half: &[f32; G3H_HALF],
    out_half: &mut [f32; G3H_HALF],
) {
    out_half.fill(0.0);
    for blk in 0..24usize {
        let bo = blk * 32;
        for (k, &xk) in x.iter().enumerate() {
            let row = &mat_half[blk * H512 * 32 + k * 32..blk * H512 * 32 + (k + 1) * 32];
            for j in 0..32 {
                out_half[bo + j] = xk.mul_add(row[j], out_half[bo + j]);
            }
        }
        for j in 0..32 {
            out_half[bo + j] += bias_half[bo + j];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pw64_relu_avx2(
    dw_tmp: &[f32],
    f_out: usize,
    pw_t: &[f32],
    pw_b: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let b_ptr = pw_b.as_ptr();
    let wt_ptr = pw_t.as_ptr();
    let mut tmp = [0.0f32; C64];
    let t_ptr = tmp.as_mut_ptr();
    for fo in 0..f_out {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut a4 = _mm256_setzero_ps();
        let mut a5 = _mm256_setzero_ps();
        let mut a6 = _mm256_setzero_ps();
        let mut a7 = _mm256_setzero_ps();
        let dv = &dw_tmp[fo * C64..(fo + 1) * C64];
        let mut wp = wt_ptr;
        for &x in dv {
            let xv = _mm256_set1_ps(x);
            unsafe {
                a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp), a0);
                a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(8)), a1);
                a2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(16)), a2);
                a3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(24)), a3);
                a4 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(32)), a4);
                a5 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(40)), a5);
                a6 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(48)), a6);
                a7 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(56)), a7);
                wp = wp.add(64);
            }
        }
        unsafe {
            _mm256_storeu_ps(
                t_ptr,
                _mm256_max_ps(_mm256_add_ps(a0, _mm256_loadu_ps(b_ptr)), zero),
            );
            _mm256_storeu_ps(
                t_ptr.add(8),
                _mm256_max_ps(_mm256_add_ps(a1, _mm256_loadu_ps(b_ptr.add(8))), zero),
            );
            _mm256_storeu_ps(
                t_ptr.add(16),
                _mm256_max_ps(_mm256_add_ps(a2, _mm256_loadu_ps(b_ptr.add(16))), zero),
            );
            _mm256_storeu_ps(
                t_ptr.add(24),
                _mm256_max_ps(_mm256_add_ps(a3, _mm256_loadu_ps(b_ptr.add(24))), zero),
            );
            _mm256_storeu_ps(
                t_ptr.add(32),
                _mm256_max_ps(_mm256_add_ps(a4, _mm256_loadu_ps(b_ptr.add(32))), zero),
            );
            _mm256_storeu_ps(
                t_ptr.add(40),
                _mm256_max_ps(_mm256_add_ps(a5, _mm256_loadu_ps(b_ptr.add(40))), zero),
            );
            _mm256_storeu_ps(
                t_ptr.add(48),
                _mm256_max_ps(_mm256_add_ps(a6, _mm256_loadu_ps(b_ptr.add(48))), zero),
            );
            _mm256_storeu_ps(
                t_ptr.add(56),
                _mm256_max_ps(_mm256_add_ps(a7, _mm256_loadu_ps(b_ptr.add(56))), zero),
            );
        }
        for (oc, &v) in tmp.iter().enumerate() {
            out[oc * f_out + fo] = v;
        }
    }
}

fn pw64_relu(
    dw_tmp: &[f32],
    f_out: usize,
    pw_t: &[f32],
    pw_b: &[f32],
    out: &mut [f32],
    use_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        unsafe { pw64_relu_avx2(dw_tmp, f_out, pw_t, pw_b, out) };
        return;
    }
    let _ = use_avx2;
    let mut tmp = [0.0f32; C64];
    for fo in 0..f_out {
        tmp.copy_from_slice(pw_b);
        let dv = &dw_tmp[fo * C64..(fo + 1) * C64];
        for (ic, &x) in dv.iter().enumerate() {
            let wr = &pw_t[ic * C64..(ic + 1) * C64];
            for oc in 0..C64 {
                tmp[oc] = x.mul_add(wr[oc], tmp[oc]);
            }
        }
        for (oc, &v) in tmp.iter().enumerate() {
            out[oc * f_out + fo] = relu(v);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn grouped_linear_avx2(
    x: &[f32],
    w: &[f32],
    g: usize,
    in_g: usize,
    out_g: usize,
    y: &mut [f32],
) {
    use std::arch::x86_64::*;
    let w_ptr = w.as_ptr();
    let y_ptr = y.as_mut_ptr();
    let chunks8 = out_g / 8;
    let rem_start = chunks8 * 8;
    for grp in 0..g {
        let x_g = &x[grp * in_g..(grp + 1) * in_g];
        let y_base = grp * out_g;
        let w_base = grp * in_g * out_g;
        if out_g == 32 {
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut wp = unsafe { w_ptr.add(w_base) };
            for &xv in x_g {
                let v = _mm256_set1_ps(xv);
                unsafe {
                    a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wp), a0);
                    a1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wp.add(8)), a1);
                    a2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wp.add(16)), a2);
                    a3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wp.add(24)), a3);
                    wp = wp.add(32);
                }
            }
            unsafe {
                _mm256_storeu_ps(y_ptr.add(y_base), a0);
                _mm256_storeu_ps(y_ptr.add(y_base + 8), a1);
                _mm256_storeu_ps(y_ptr.add(y_base + 16), a2);
                _mm256_storeu_ps(y_ptr.add(y_base + 24), a3);
            }
        } else {
            let y_g = &mut y[y_base..y_base + out_g];
            y_g.fill(0.0);
            for (i, &xv) in x_g.iter().enumerate() {
                let v = _mm256_set1_ps(xv);
                let row_off = w_base + i * out_g;
                for c in 0..chunks8 {
                    let o = c * 8;
                    unsafe {
                        let yp = y_g.as_mut_ptr().add(o);
                        let acc = _mm256_fmadd_ps(
                            v,
                            _mm256_loadu_ps(w_ptr.add(row_off + o)),
                            _mm256_loadu_ps(yp),
                        );
                        _mm256_storeu_ps(yp, acc);
                    }
                }
                for o in rem_start..out_g {
                    y_g[o] = xv.mul_add(w[row_off + o], y_g[o]);
                }
            }
        }
    }
}

fn grouped_linear(
    x: &[f32],
    w: &[f32],
    g: usize,
    in_g: usize,
    out_g: usize,
    y: &mut [f32],
    use_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        unsafe { grouped_linear_avx2(x, w, g, in_g, out_g, y) };
        return;
    }
    let _ = use_avx2;
    y.fill(0.0);
    for grp in 0..g {
        let x_g = &x[grp * in_g..(grp + 1) * in_g];
        let y_g = &mut y[grp * out_g..(grp + 1) * out_g];
        let w_base = grp * in_g * out_g;
        for (i, &xv) in x_g.iter().enumerate() {
            let w_row = &w[w_base + i * out_g..w_base + (i + 1) * out_g];
            for o in 0..out_g {
                y_g[o] = xv.mul_add(w_row[o], y_g[o]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dw2x3_pw64_relu(
    prev: &[f32],
    cur: &[f32],
    f_in: usize,
    stride_f: usize,
    dw_w: &[f32],
    pw_t: &[f32],
    pw_b: &[f32],
    dw_tmp: &mut [f32],
    out: &mut [f32],
    use_avx2: bool,
) {
    let f_out = f_in / stride_f;
    for c in 0..C64 {
        let p_c = &prev[c * f_in..(c + 1) * f_in];
        let u_c = &cur[c * f_in..(c + 1) * f_in];
        let w = &dw_w[c * 6..(c + 1) * 6];
        for fo in 0..f_out {
            let fc = fo * stride_f;
            let mut acc = w[1] * p_c[fc] + w[4] * u_c[fc];
            if fc > 0 {
                acc = w[0].mul_add(p_c[fc - 1], acc);
                acc = w[3].mul_add(u_c[fc - 1], acc);
            }
            if fc + 1 < f_in {
                acc = w[2].mul_add(p_c[fc + 1], acc);
                acc = w[5].mul_add(u_c[fc + 1], acc);
            }
            dw_tmp[fo * C64 + c] = acc;
        }
    }
    pw64_relu(dw_tmp, f_out, pw_t, pw_b, out, use_avx2);
}

#[allow(clippy::too_many_arguments)]
fn deconv_dw1x3_pw64_relu(
    inp: &[f32],
    f_in: usize,
    dw_w: &[f32],
    pw_t: &[f32],
    pw_b: &[f32],
    dw_tmp: &mut [f32],
    out: &mut [f32],
    use_avx2: bool,
) {
    let f_out = f_in * 2;
    dw_tmp[..f_out * C64].fill(0.0);
    for c in 0..C64 {
        let ic = &inp[c * f_in..(c + 1) * f_in];
        let w0 = dw_w[c * 3];
        let w1 = dw_w[c * 3 + 1];
        let w2 = dw_w[c * 3 + 2];
        for (fi, &v) in ic.iter().enumerate() {
            let p1 = 2 * fi;
            if p1 > 0 {
                dw_tmp[(p1 - 1) * C64 + c] = v.mul_add(w0, dw_tmp[(p1 - 1) * C64 + c]);
            }
            dw_tmp[p1 * C64 + c] = v.mul_add(w1, dw_tmp[p1 * C64 + c]);
            dw_tmp[(p1 + 1) * C64 + c] = v.mul_add(w2, dw_tmp[(p1 + 1) * C64 + c]);
        }
    }
    pw64_relu(dw_tmp, f_out, pw_t, pw_b, out, use_avx2);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn df_convp_g_avx2(c0_refs: [&[f32]; 5], df_convp_g: &[f32], g_out: &mut [[f32; 96]; 10]) {
    use std::arch::x86_64::*;
    for (oc, dst) in g_out.iter_mut().enumerate() {
        dst.fill(0.0);
        let ic_off = if oc < 5 { 0 } else { 32 };
        let w_oc = &df_convp_g[oc * 32 * 5..(oc + 1) * 32 * 5];
        let d_ptr = dst.as_mut_ptr();
        for ic_l in 0..32 {
            let w_ic = &w_oc[ic_l * 5..(ic_l + 1) * 5];
            let ch_base = (ic_off + ic_l) * 96;
            for tap in 0..5 {
                let wv = _mm256_set1_ps(w_ic[tap]);
                unsafe {
                    let s_ptr = c0_refs[tap].as_ptr().add(ch_base);
                    for blk in 0..12 {
                        let o = blk * 8;
                        let acc = _mm256_fmadd_ps(
                            wv,
                            _mm256_loadu_ps(s_ptr.add(o)),
                            _mm256_loadu_ps(d_ptr.add(o)),
                        );
                        _mm256_storeu_ps(d_ptr.add(o), acc);
                    }
                }
            }
        }
    }
}

fn df_convp_add(
    c0_refs: [&[f32]; 5],
    df_convp_g: &[f32],
    df_convp_pw: &[f32],
    df_convp_b: &[f32],
    c_out: &mut [f32],
    use_avx2: bool,
) {
    let mut g_out = [[0.0f32; 96]; 10];
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        unsafe { df_convp_g_avx2(c0_refs, df_convp_g, &mut g_out) };
    } else {
        for (oc, dst) in g_out.iter_mut().enumerate() {
            let ic_off = if oc < 5 { 0 } else { 32 };
            let w_oc = &df_convp_g[oc * 32 * 5..(oc + 1) * 32 * 5];
            for ic_l in 0..32 {
                let w_ic = &w_oc[ic_l * 5..(ic_l + 1) * 5];
                let ch_base = (ic_off + ic_l) * 96;
                for tap in 0..5 {
                    let wv = w_ic[tap];
                    let src = &c0_refs[tap][ch_base..ch_base + 96];
                    for f in 0..96 {
                        dst[f] = wv.mul_add(src[f], dst[f]);
                    }
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = use_avx2;
        for (oc, dst) in g_out.iter_mut().enumerate() {
            let ic_off = if oc < 5 { 0 } else { 32 };
            let w_oc = &df_convp_g[oc * 32 * 5..(oc + 1) * 32 * 5];
            for ic_l in 0..32 {
                let w_ic = &w_oc[ic_l * 5..(ic_l + 1) * 5];
                let ch_base = (ic_off + ic_l) * 96;
                for tap in 0..5 {
                    let wv = w_ic[tap];
                    let src = &c0_refs[tap][ch_base..ch_base + 96];
                    for f in 0..96 {
                        dst[f] = wv.mul_add(src[f], dst[f]);
                    }
                }
            }
        }
    }
    for f in 0..96 {
        let out_f = &mut c_out[f * 10..(f + 1) * 10];
        for oc in 0..10 {
            let wr = &df_convp_pw[oc * 10..(oc + 1) * 10];
            let mut acc = df_convp_b[oc];
            for ic in 0..10 {
                acc = wr[ic].mul_add(g_out[ic][f], acc);
            }
            out_f[oc] += relu(acc);
        }
    }
}

struct PackedGru512 {
    w_lo: Vec<f32>,
    w_hi: Vec<f32>,
    r_lo: Vec<f32>,
    r_hi: Vec<f32>,
    bw_lo: [f32; G3H_HALF],
    bw_hi: [f32; G3H_HALF],
    br_lo: [f32; G3H_HALF],
    br_hi: [f32; G3H_HALF],
}

impl PackedGru512 {
    fn from_onnx(
        map: &HashMap<String, Vec<f32>>,
        wn: &str,
        rn: &str,
        bn: &str,
    ) -> Result<Self, String> {
        let w = take_vec(map, wn, G3H * H512)?;
        let r = take_vec(map, rn, G3H * H512)?;
        let b = take_vec(map, bn, 2 * G3H)?;
        Ok(Self {
            w_lo: pack_half_1536x512(&w, 0),
            w_hi: pack_half_1536x512(&w, 1),
            r_lo: pack_half_1536x512(&r, 0),
            r_hi: pack_half_1536x512(&r, 1),
            bw_lo: pack_half_bias(&b[..G3H], 0),
            bw_hi: pack_half_bias(&b[..G3H], 1),
            br_lo: pack_half_bias(&b[G3H..2 * G3H], 0),
            br_hi: pack_half_bias(&b[G3H..2 * G3H], 1),
        })
    }

    fn gemv1_half(
        &self,
        is_rec: bool,
        half: usize,
        x: &[f32; H512],
        out: &mut [f32; G3H_HALF],
        use_avx2: bool,
    ) {
        let (mat, bias) = match (is_rec, half) {
            (false, 0) => (&self.w_lo, &self.bw_lo),
            (false, _) => (&self.w_hi, &self.bw_hi),
            (true, 0) => (&self.r_lo, &self.br_lo),
            (true, _) => (&self.r_hi, &self.br_hi),
        };
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe { gemv1_half_avx2(mat, x, bias, out) };
            return;
        }
        let _ = use_avx2;
        gemv1_half_scalar(mat, x, bias, out);
    }
}

#[inline]
fn gru_update_half(wx: &[f32; G3H_HALF], rh: &[f32; G3H_HALF], h_prev: &[f32], h_out: &mut [f32]) {
    for i in 0..H256 {
        let z = 1.0 / (1.0 + (-(wx[i] + rh[i])).exp());
        let r = 1.0 / (1.0 + (-(wx[H256 + i] + rh[H256 + i])).exp());
        let n = (wx[2 * H256 + i] + r * rh[2 * H256 + i]).tanh();
        h_out[i] = (1.0 - z) * n + z * h_prev[i];
    }
}

struct ConvPart {
    use_avx2: bool,
    erb_conv0_w: Vec<f32>,
    erb_conv0_b: Vec<f32>,
    erb_conv1_dw: Vec<f32>,
    erb_conv1_pw: Vec<f32>,
    erb_conv1_b: Vec<f32>,
    erb_conv2_dw: Vec<f32>,
    erb_conv2_pw: Vec<f32>,
    erb_conv2_b: Vec<f32>,
    erb_conv3_dw: Vec<f32>,
    erb_conv3_pw: Vec<f32>,
    erb_conv3_b: Vec<f32>,
    df_conv0_g: Vec<f32>,
    df_conv0_pw: Vec<f32>,
    df_conv0_b: Vec<f32>,
    df_conv1_dw: Vec<f32>,
    df_conv1_pw: Vec<f32>,
    df_conv1_b: Vec<f32>,
    df_fc_emb_w: Vec<f32>,
    enc_gru_in_w: Vec<f32>,
    enc_gru_out_w: Vec<f32>,
    erb_gru_in_w: Vec<f32>,
    erb_gru_out_w: Vec<f32>,
    conv3p_w: Vec<f32>,
    conv3p_b: Vec<f32>,
    convt3_dw: Vec<f32>,
    convt3_pw: Vec<f32>,
    convt3_b: Vec<f32>,
    conv2p_w: Vec<f32>,
    conv2p_b: Vec<f32>,
    convt2_dw: Vec<f32>,
    convt2_pw: Vec<f32>,
    convt2_b: Vec<f32>,
    conv1p_w: Vec<f32>,
    conv1p_b: Vec<f32>,
    convt1_dw: Vec<f32>,
    convt1_pw: Vec<f32>,
    convt1_b: Vec<f32>,
    conv0p_w: Vec<f32>,
    conv0p_b: Vec<f32>,
    conv0_out_w: Vec<f32>,
    conv0_out_b: f32,
    df_gru_in_w: Vec<f32>,
    df_skip_w: Vec<f32>,
    df_convp_g: Vec<f32>,
    df_convp_pw: Vec<f32>,
    df_convp_b: Vec<f32>,
    df_out_w: Vec<f32>,
    buf_ferb: [[f32; ERB_BANDS]; 2],
    buf_fspec: [[f32; DF_BINS * 2]; 2],
    buf_e0: Vec<f32>,
    buf_e1: Vec<f32>,
    buf_e2: Vec<f32>,
    buf_c0_enc: Vec<f32>,
    buf_convt3: Vec<f32>,
    buf_conv0: Vec<f32>,
    buf_c0_df: [Vec<f32>; 4],
    e0: Vec<f32>,
    e1: Vec<f32>,
    e2: Vec<f32>,
    e3: Vec<f32>,
    c0: Vec<f32>,
    c1: Vec<f32>,
    c1_flat: Vec<f32>,
    dw_tmp: Vec<f32>,
    x8: Vec<f32>,
    x16: Vec<f32>,
    x32: Vec<f32>,
}

impl ConvPart {
    fn from_maps(
        te: &HashMap<String, Vec<f32>>,
        tb: &HashMap<String, Vec<f32>>,
        td: &HashMap<String, Vec<f32>>,
    ) -> Result<Box<Self>, String> {
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        Ok(Box::new(Self {
            use_avx2,
            erb_conv0_w: take_vec(te, "onnx::Conv_375", 64 * 9)?,
            erb_conv0_b: take_vec(te, "onnx::Conv_376", 64)?,
            erb_conv1_dw: take_vec(te, "erb_conv1.1.weight", 64 * 6)?,
            erb_conv1_pw: transpose_64x64(&take_vec(te, "onnx::Conv_378", 64 * 64)?),
            erb_conv1_b: take_vec(te, "onnx::Conv_379", 64)?,
            erb_conv2_dw: take_vec(te, "erb_conv2.1.weight", 64 * 6)?,
            erb_conv2_pw: transpose_64x64(&take_vec(te, "onnx::Conv_381", 64 * 64)?),
            erb_conv2_b: take_vec(te, "onnx::Conv_382", 64)?,
            erb_conv3_dw: take_vec(te, "erb_conv3.1.weight", 64 * 6)?,
            erb_conv3_pw: transpose_64x64(&take_vec(te, "onnx::Conv_384", 64 * 64)?),
            erb_conv3_b: take_vec(te, "onnx::Conv_385", 64)?,
            df_conv0_g: take_vec(te, "df_conv0.1.weight", 64 * 9)?,
            df_conv0_pw: transpose_64x64(&take_vec(te, "onnx::Conv_387", 64 * 64)?),
            df_conv0_b: take_vec(te, "onnx::Conv_388", 64)?,
            df_conv1_dw: take_vec(te, "df_conv1.1.weight", 64 * 6)?,
            df_conv1_pw: transpose_64x64(&take_vec(te, "onnx::Conv_390", 64 * 64)?),
            df_conv1_b: take_vec(te, "onnx::Conv_391", 64)?,
            df_fc_emb_w: take_vec(te, "df_fc_emb.0.weight", 16 * 192 * 32)?,
            enc_gru_in_w: take_vec(te, "emb_gru.linear_in.0.weight", 16 * 32 * 32)?,
            enc_gru_out_w: take_vec(te, "emb_gru.linear_out.0.weight", 16 * 32 * 32)?,
            erb_gru_in_w: take_vec(tb, "emb_gru.linear_in.0.weight", 16 * 32 * 32)?,
            erb_gru_out_w: take_vec(tb, "emb_gru.linear_out.0.weight", 16 * 32 * 32)?,
            conv3p_w: take_vec(tb, "onnx::Conv_335", 64)?,
            conv3p_b: take_vec(tb, "onnx::Conv_336", 64)?,
            convt3_dw: take_vec(tb, "convt3.1.weight", 64 * 6)?,
            convt3_pw: transpose_64x64(&take_vec(tb, "onnx::Conv_338", 64 * 64)?),
            convt3_b: take_vec(tb, "onnx::Conv_339", 64)?,
            conv2p_w: take_vec(tb, "onnx::Conv_341", 64)?,
            conv2p_b: take_vec(tb, "onnx::Conv_342", 64)?,
            convt2_dw: take_vec(tb, "convt2.0.weight", 64 * 3)?,
            convt2_pw: transpose_64x64(&take_vec(tb, "onnx::Conv_344", 64 * 64)?),
            convt2_b: take_vec(tb, "onnx::Conv_345", 64)?,
            conv1p_w: take_vec(tb, "onnx::Conv_347", 64)?,
            conv1p_b: take_vec(tb, "onnx::Conv_348", 64)?,
            convt1_dw: take_vec(tb, "convt1.0.weight", 64 * 3)?,
            convt1_pw: transpose_64x64(&take_vec(tb, "onnx::Conv_350", 64 * 64)?),
            convt1_b: take_vec(tb, "onnx::Conv_351", 64)?,
            conv0p_w: take_vec(tb, "onnx::Conv_353", 64)?,
            conv0p_b: take_vec(tb, "onnx::Conv_354", 64)?,
            conv0_out_w: take_vec(tb, "onnx::Conv_356", 64 * 6)?,
            conv0_out_b: take_vec(tb, "onnx::Conv_357", 1)?[0],
            df_gru_in_w: take_vec(td, "df_gru.linear_in.0.weight", 8 * 64 * 64)?,
            df_skip_w: take_vec(td, "df_skip.weight", 16 * 32 * 32)?,
            df_convp_g: take_vec(td, "df_convp.1.weight", 10 * 32 * 5)?,
            df_convp_pw: take_vec(td, "onnx::Conv_335", 10 * 10)?,
            df_convp_b: take_vec(td, "onnx::Conv_336", 10)?,
            df_out_w: take_vec(td, "df_out.0.weight", 16 * 32 * 60)?,
            buf_ferb: [[0.0; ERB_BANDS]; 2],
            buf_fspec: [[0.0; DF_BINS * 2]; 2],
            buf_e0: vec![0.0; C64 * 32],
            buf_e1: vec![0.0; C64 * 16],
            buf_e2: vec![0.0; C64 * 8],
            buf_c0_enc: vec![0.0; C64 * 96],
            buf_convt3: vec![0.0; C64 * 8],
            buf_conv0: vec![0.0; C64 * 32],
            buf_c0_df: [
                vec![0.0; C64 * 96],
                vec![0.0; C64 * 96],
                vec![0.0; C64 * 96],
                vec![0.0; C64 * 96],
            ],
            e0: vec![0.0; C64 * 32],
            e1: vec![0.0; C64 * 16],
            e2: vec![0.0; C64 * 8],
            e3: vec![0.0; C64 * 8],
            c0: vec![0.0; C64 * 96],
            c1: vec![0.0; C64 * 48],
            c1_flat: vec![0.0; 48 * C64],
            dw_tmp: vec![0.0; 96 * C64],
            x8: vec![0.0; C64 * 8],
            x16: vec![0.0; C64 * 16],
            x32: vec![0.0; C64 * 32],
        }))
    }

    fn reset(&mut self) {
        self.buf_ferb = [[0.0; ERB_BANDS]; 2];
        self.buf_fspec = [[0.0; DF_BINS * 2]; 2];
        self.buf_e0.fill(0.0);
        self.buf_e1.fill(0.0);
        self.buf_e2.fill(0.0);
        self.buf_c0_enc.fill(0.0);
        self.buf_convt3.fill(0.0);
        self.buf_conv0.fill(0.0);
        for b in &mut self.buf_c0_df {
            b.fill(0.0);
        }
    }

    fn enc_pre_gru(
        &mut self,
        feat_erb: &[f32; ERB_BANDS],
        feat_spec: &[f32; DF_BINS * 2],
        h_in: &mut [f32; H512],
    ) {
        let avx = self.use_avx2;
        let f0 = &self.buf_ferb[0];
        let f1 = &self.buf_ferb[1];
        let f2 = feat_erb;
        for oc in 0..C64 {
            let w = &self.erb_conv0_w[oc * 9..(oc + 1) * 9];
            let b = self.erb_conv0_b[oc];
            let out_c = &mut self.e0[oc * ERB_BANDS..(oc + 1) * ERB_BANDS];
            for (fi, dst) in out_c.iter_mut().enumerate() {
                let mut acc = b + w[1] * f0[fi] + w[4] * f1[fi] + w[7] * f2[fi];
                if fi > 0 {
                    acc = w[0].mul_add(f0[fi - 1], acc);
                    acc = w[3].mul_add(f1[fi - 1], acc);
                    acc = w[6].mul_add(f2[fi - 1], acc);
                }
                if fi + 1 < ERB_BANDS {
                    acc = w[2].mul_add(f0[fi + 1], acc);
                    acc = w[5].mul_add(f1[fi + 1], acc);
                    acc = w[8].mul_add(f2[fi + 1], acc);
                }
                *dst = relu(acc);
            }
        }
        self.buf_ferb[0] = self.buf_ferb[1];
        self.buf_ferb[1] = *feat_erb;

        dw2x3_pw64_relu(
            &self.buf_e0,
            &self.e0,
            32,
            2,
            &self.erb_conv1_dw,
            &self.erb_conv1_pw,
            &self.erb_conv1_b,
            &mut self.dw_tmp,
            &mut self.e1,
            avx,
        );
        self.buf_e0.copy_from_slice(&self.e0);
        dw2x3_pw64_relu(
            &self.buf_e1,
            &self.e1,
            16,
            2,
            &self.erb_conv2_dw,
            &self.erb_conv2_pw,
            &self.erb_conv2_b,
            &mut self.dw_tmp,
            &mut self.e2,
            avx,
        );
        self.buf_e1.copy_from_slice(&self.e1);
        dw2x3_pw64_relu(
            &self.buf_e2,
            &self.e2,
            8,
            1,
            &self.erb_conv3_dw,
            &self.erb_conv3_pw,
            &self.erb_conv3_b,
            &mut self.dw_tmp,
            &mut self.e3,
            avx,
        );
        self.buf_e2.copy_from_slice(&self.e2);

        let s0 = &self.buf_fspec[0];
        let s1 = &self.buf_fspec[1];
        let s2 = feat_spec;
        for oc in 0..C64 {
            let off = if oc < 32 { 0 } else { DF_BINS };
            let r0 = &s0[off..off + DF_BINS];
            let r1 = &s1[off..off + DF_BINS];
            let r2 = &s2[off..off + DF_BINS];
            let w = &self.df_conv0_g[oc * 9..(oc + 1) * 9];
            for fi in 0..DF_BINS {
                let mut acc = w[1] * r0[fi] + w[4] * r1[fi] + w[7] * r2[fi];
                if fi > 0 {
                    acc = w[0].mul_add(r0[fi - 1], acc);
                    acc = w[3].mul_add(r1[fi - 1], acc);
                    acc = w[6].mul_add(r2[fi - 1], acc);
                }
                if fi + 1 < DF_BINS {
                    acc = w[2].mul_add(r0[fi + 1], acc);
                    acc = w[5].mul_add(r1[fi + 1], acc);
                    acc = w[8].mul_add(r2[fi + 1], acc);
                }
                self.dw_tmp[fi * C64 + oc] = acc;
            }
        }
        self.buf_fspec[0] = self.buf_fspec[1];
        self.buf_fspec[1] = *feat_spec;
        pw64_relu(
            &self.dw_tmp,
            DF_BINS,
            &self.df_conv0_pw,
            &self.df_conv0_b,
            &mut self.c0,
            avx,
        );

        dw2x3_pw64_relu(
            &self.buf_c0_enc,
            &self.c0,
            DF_BINS,
            2,
            &self.df_conv1_dw,
            &self.df_conv1_pw,
            &self.df_conv1_b,
            &mut self.dw_tmp,
            &mut self.c1,
            avx,
        );
        self.buf_c0_enc.copy_from_slice(&self.c0);

        for f in 0..48 {
            for c in 0..C64 {
                self.c1_flat[f * C64 + c] = self.c1[c * 48 + f];
            }
        }
        let mut cemb = [0.0f32; H512];
        grouped_linear(
            &self.c1_flat,
            &self.df_fc_emb_w,
            16,
            192,
            32,
            &mut cemb,
            avx,
        );
        let mut comb = [0.0f32; H512];
        for f in 0..8 {
            for c in 0..C64 {
                let idx = f * C64 + c;
                comb[idx] = self.e3[c * 8 + f] + relu(cemb[idx]);
            }
        }
        grouped_linear(&comb, &self.enc_gru_in_w, 16, 32, 32, h_in, avx);
        for v in h_in.iter_mut() {
            *v = relu(*v);
        }
    }

    fn enc_out_and_dec_in(
        &self,
        h_enc: &[f32; H512],
        emb: &mut [f32; H512],
        eh: &mut [f32; H512],
        dh: &mut [f32; H512],
    ) {
        let avx = self.use_avx2;
        grouped_linear(h_enc, &self.enc_gru_out_w, 16, 32, 32, emb, avx);
        for v in emb.iter_mut() {
            *v = relu(*v);
        }
        grouped_linear(emb, &self.erb_gru_in_w, 16, 32, 32, eh, avx);
        for v in eh.iter_mut() {
            *v = relu(*v);
        }
        grouped_linear(emb, &self.df_gru_in_w, 8, 64, 64, dh, avx);
        for v in dh.iter_mut() {
            *v = relu(*v);
        }
    }

    fn erb_post_gru(&mut self, h_erb1: &[f32; H512], m_out: &mut [f32; ERB_BANDS]) {
        let avx = self.use_avx2;
        let mut eo = [0.0f32; H512];
        grouped_linear(h_erb1, &self.erb_gru_out_w, 16, 32, 32, &mut eo, avx);
        for c in 0..C64 {
            let w = self.conv3p_w[c];
            let b = self.conv3p_b[c];
            for f in 0..8 {
                let idx = c * 8 + f;
                self.x8[idx] = relu(w.mul_add(self.e3[idx], b)) + relu(eo[f * C64 + c]);
            }
        }
        let mut t3_out = [0.0f32; C64 * 8];
        dw2x3_pw64_relu(
            &self.buf_convt3,
            &self.x8,
            8,
            1,
            &self.convt3_dw,
            &self.convt3_pw,
            &self.convt3_b,
            &mut self.dw_tmp,
            &mut t3_out,
            avx,
        );
        self.buf_convt3.copy_from_slice(&self.x8);
        for c in 0..C64 {
            let w = self.conv2p_w[c];
            let b = self.conv2p_b[c];
            for f in 0..8 {
                let idx = c * 8 + f;
                self.x8[idx] = relu(w.mul_add(self.e2[idx], b)) + t3_out[idx];
            }
        }
        deconv_dw1x3_pw64_relu(
            &self.x8,
            8,
            &self.convt2_dw,
            &self.convt2_pw,
            &self.convt2_b,
            &mut self.dw_tmp,
            &mut self.x16,
            avx,
        );
        for c in 0..C64 {
            let w = self.conv1p_w[c];
            let b = self.conv1p_b[c];
            for f in 0..16 {
                let idx = c * 16 + f;
                self.x16[idx] += relu(w.mul_add(self.e1[idx], b));
            }
        }
        deconv_dw1x3_pw64_relu(
            &self.x16,
            16,
            &self.convt1_dw,
            &self.convt1_pw,
            &self.convt1_b,
            &mut self.dw_tmp,
            &mut self.x32,
            avx,
        );
        for c in 0..C64 {
            let w = self.conv0p_w[c];
            let b = self.conv0p_b[c];
            for f in 0..32 {
                let idx = c * 32 + f;
                self.x32[idx] += relu(w.mul_add(self.e0[idx], b));
            }
        }
        for (fi, dst) in m_out.iter_mut().enumerate() {
            let mut acc = self.conv0_out_b;
            for c in 0..C64 {
                let p = &self.buf_conv0[c * 32..(c + 1) * 32];
                let u = &self.x32[c * 32..(c + 1) * 32];
                let w = &self.conv0_out_w[c * 6..(c + 1) * 6];
                acc = w[1].mul_add(p[fi], acc);
                acc = w[4].mul_add(u[fi], acc);
                if fi > 0 {
                    acc = w[0].mul_add(p[fi - 1], acc);
                    acc = w[3].mul_add(u[fi - 1], acc);
                }
                if fi + 1 < 32 {
                    acc = w[2].mul_add(p[fi + 1], acc);
                    acc = w[5].mul_add(u[fi + 1], acc);
                }
            }
            *dst = 1.0 / (1.0 + (-acc).exp());
        }
        self.buf_conv0.copy_from_slice(&self.x32);
    }

    fn df_post_gru(
        &mut self,
        emb: &[f32; H512],
        h_df2: &[f32; H512],
        c_out: &mut [f32; DF_BINS * DF_TAPS * 2],
    ) {
        let avx = self.use_avx2;
        let mut skip = [0.0f32; H512];
        grouped_linear(emb, &self.df_skip_w, 16, 32, 32, &mut skip, avx);
        let mut df_h = [0.0f32; H512];
        for i in 0..H512 {
            df_h[i] = h_df2[i] + skip[i];
        }
        grouped_linear(&df_h, &self.df_out_w, 16, 32, 60, c_out, avx);
        for v in c_out.iter_mut() {
            *v = v.tanh();
        }
        let c0_refs: [&[f32]; 5] = [
            &self.buf_c0_df[0],
            &self.buf_c0_df[1],
            &self.buf_c0_df[2],
            &self.buf_c0_df[3],
            &self.c0,
        ];
        df_convp_add(
            c0_refs,
            &self.df_convp_g,
            &self.df_convp_pw,
            &self.df_convp_b,
            c_out,
            avx,
        );
        self.buf_c0_df.rotate_left(1);
        self.buf_c0_df[3].copy_from_slice(&self.c0);
    }
}

pub struct Dfn3Engine {
    conv: Box<ConvPart>,
    grus: Box<[PackedGru512; 6]>,
    h: [[f32; H512]; 6],
    fft: DFState,
    analysis_mem: [f32; HOP],
    synthesis_mem: [f32; HOP],
    analysis_scratch: Vec<C>,
    synthesis_scratch: Vec<C>,
    mean: [f32; ERB_BANDS],
    unit: [f32; DF_BINS],
    history: [[C; SPEC_BINS]; DF_TAPS],
    shield_v4: HarmonicShield,
    shield_v6: SstHarmonicShieldV6,
    shield_v7: Box<HarmonicShieldV7>,
    cough_guard: CoughGuard,
}

impl Dfn3Engine {
    pub fn load(ll_dir: &Path) -> Result<Box<Self>, String> {
        let te = load_onnx_f32_map(&ll_dir.join("enc.onnx"))?;
        let tb = load_onnx_f32_map(&ll_dir.join("erb_dec.onnx"))?;
        let td = load_onnx_f32_map(&ll_dir.join("df_dec.onnx"))?;
        let conv = ConvPart::from_maps(&te, &tb, &td)?;
        let grus = Box::new([
            PackedGru512::from_onnx(
                &te,
                "/emb_gru/Constant_3_output_0",
                "/emb_gru/Constant_4_output_0",
                "/emb_gru/Constant_5_output_0",
            )?,
            PackedGru512::from_onnx(
                &tb,
                "/emb_gru/Constant_3_output_0",
                "/emb_gru/Constant_4_output_0",
                "/emb_gru/Constant_5_output_0",
            )?,
            PackedGru512::from_onnx(
                &tb,
                "/emb_gru/Constant_9_output_0",
                "/emb_gru/Constant_10_output_0",
                "/emb_gru/Constant_11_output_0",
            )?,
            PackedGru512::from_onnx(&td, "onnx::GRU_358", "onnx::GRU_359", "onnx::GRU_360")?,
            PackedGru512::from_onnx(&td, "onnx::GRU_378", "onnx::GRU_379", "onnx::GRU_380")?,
            PackedGru512::from_onnx(&td, "onnx::GRU_398", "onnx::GRU_399", "onnx::GRU_400")?,
        ]);
        let fft = DFState::default();
        let analysis_scratch = fft.fft_forward.make_scratch_vec();
        let synthesis_scratch = fft.fft_inverse.make_scratch_vec();
        Ok(Box::new(Self {
            conv,
            grus,
            h: [[0.0; H512]; 6],
            fft,
            analysis_mem: [0.0; HOP],
            synthesis_mem: [0.0; HOP],
            analysis_scratch,
            synthesis_scratch,
            mean: std::array::from_fn(|i| -60.0 - 30.0 * i as f32 / 31.0),
            unit: std::array::from_fn(|i| 0.001 - 0.0009 * i as f32 / 95.0),
            history: [[C::default(); SPEC_BINS]; DF_TAPS],
            shield_v4: HarmonicShield::default(),
            shield_v6: SstHarmonicShieldV6::default(),
            shield_v7: Box::new(HarmonicShieldV7::new_vorbis()),
            cough_guard: CoughGuard::new(),
        }))
    }

    pub fn reset(&mut self) {
        self.conv.reset();
        self.h = [[0.0; H512]; 6];
        self.fft.reset();
        self.analysis_mem.fill(0.0);
        self.synthesis_mem.fill(0.0);
        self.mean = std::array::from_fn(|i| -60.0 - 30.0 * i as f32 / 31.0);
        self.unit = std::array::from_fn(|i| 0.001 - 0.0009 * i as f32 / 95.0);
        self.history.fill([C::default(); SPEC_BINS]);
        self.shield_v4.reset();
        self.shield_v6.reset();
        self.shield_v7.reset();
        self.cough_guard.reset();
    }

    fn analysis_zero_alloc(&mut self, input: &Frame, spec: &mut [C; SPEC_BINS]) {
        let mut buf = [0.0f32; HOP * 2];
        for i in 0..HOP {
            buf[i] = self.analysis_mem[i] * self.fft.window[i];
            buf[HOP + i] = input[i] * self.fft.window[HOP + i];
        }
        self.analysis_mem = *input;
        let _ =
            self.fft
                .fft_forward
                .process_with_scratch(&mut buf, spec, &mut self.analysis_scratch);
        let norm = self.fft.wnorm;
        for x in spec.iter_mut() {
            *x *= norm;
        }
    }

    fn synthesis_zero_alloc(&mut self, spec: &mut [C; SPEC_BINS], out: &mut Frame) {
        let mut x = [0.0f32; HOP * 2];
        let _ =
            self.fft
                .fft_inverse
                .process_with_scratch(spec, &mut x, &mut self.synthesis_scratch);
        for (xi, &wi) in x.iter_mut().zip(&self.fft.window) {
            *xi *= wi;
        }
        for i in 0..HOP {
            out[i] = x[i] + self.synthesis_mem[i];
            self.synthesis_mem[i] = x[HOP + i];
        }
    }

    fn step_gru(&mut self, idx: usize, x: &[f32; H512]) {
        let avx = self.conv.use_avx2;
        let h_prev = self.h[idx];
        let mut wx = [0.0f32; G3H_HALF];
        let mut rh = [0.0f32; G3H_HALF];
        for half in 0..2usize {
            self.grus[idx].gemv1_half(false, half, x, &mut wx, avx);
            self.grus[idx].gemv1_half(true, half, &h_prev, &mut rh, avx);
            let off = half * H256;
            gru_update_half(
                &wx,
                &rh,
                &h_prev[off..off + H256],
                &mut self.h[idx][off..off + H256],
            );
        }
    }

    /// Process one 10 ms (`480`-sample) mono frame at `48 kHz` with zero per-hop heap allocations.
    pub fn process_hop(
        &mut self,
        input: &Frame,
        mode: ShieldMode,
        mix: f32,
        att_lim_db: f32,
    ) -> Frame {
        self.process_hop_ext(input, mode, mix, att_lim_db, false)
    }

    /// Extended zero-allocation hop processor with optional causal `CoughGuard`.
    pub fn process_hop_ext(
        &mut self,
        input: &Frame,
        mode: ShieldMode,
        mix: f32,
        att_lim_db: f32,
        cough_guard: bool,
    ) -> Frame {
        self.history.rotate_left(1);
        let mut cur_spec = [C::default(); SPEC_BINS];
        self.analysis_zero_alloc(input, &mut cur_spec);
        self.history[DF_TAPS - 1] = cur_spec;
        let spec = &self.history[DF_TAPS - 1];

        let mut bands = [0.0f32; ERB_BANDS];
        df::compute_band_corr(&mut bands, spec, spec, &self.fft.erb);
        for x in &mut bands {
            *x = 10.0 * (*x + 1e-10).log10();
        }
        df::band_mean_norm_erb(&mut bands, &mut self.mean, 0.99);

        let mut low = [C::default(); DF_BINS];
        low.copy_from_slice(&spec[..DF_BINS]);
        df::band_unit_norm(&mut low, &mut self.unit, 0.99);
        let mut feat_spec = [0.0f32; DF_BINS * 2];
        for (i, x) in low.iter().enumerate() {
            feat_spec[i] = x.re;
            feat_spec[i + DF_BINS] = x.im;
        }

        let mut h_in = [0.0f32; H512];
        self.conv.enc_pre_gru(&bands, &feat_spec, &mut h_in);
        self.step_gru(0, &h_in);
        let h_enc = self.h[0];
        let mut emb = [0.0f32; H512];
        let mut eh = [0.0f32; H512];
        let mut dh = [0.0f32; H512];
        self.conv
            .enc_out_and_dec_in(&h_enc, &mut emb, &mut eh, &mut dh);
        self.step_gru(1, &eh);
        let h_e0 = self.h[1];
        self.step_gru(2, &h_e0);
        let h_e1 = self.h[2];
        self.step_gru(3, &dh);
        let h_d0 = self.h[3];
        self.step_gru(4, &h_d0);
        let h_d1 = self.h[4];
        self.step_gru(5, &h_d1);
        let h_d2 = self.h[5];

        let mut gains = [0.0f32; ERB_BANDS];
        let mut weights = [0.0f32; DF_BINS * DF_TAPS * 2];
        self.conv.erb_post_gru(&h_e1, &mut gains);
        self.conv.df_post_gru(&emb, &h_d2, &mut weights);

        let raw_spec = self.history[DF_TAPS - 1];
        let mut enhanced = raw_spec;
        let mut offset = 0usize;
        for (&width, &gain) in self.fft.erb.iter().zip(&gains) {
            for x in &mut enhanced[offset..offset + width] {
                *x *= gain;
            }
            offset += width;
        }
        for (bin, out) in enhanced[..DF_BINS].iter_mut().enumerate() {
            *out = C::default();
            for (tap, prev) in self.history.iter().enumerate() {
                let idx = 2 * (bin * DF_TAPS + tap);
                *out += prev[bin] * C::new(weights[idx], weights[idx + 1]);
            }
        }

        match mode {
            ShieldMode::Speech => {}
            ShieldMode::Universal => {
                let raw_pairs: [[f32; 2]; SPEC_BINS] =
                    std::array::from_fn(|i| [raw_spec[i].re, raw_spec[i].im]);
                let mut enh_pairs: [[f32; 2]; SPEC_BINS] =
                    std::array::from_fn(|i| [enhanced[i].re, enhanced[i].im]);
                let _ = self
                    .shield_v4
                    .apply_with_sst(&raw_pairs, &mut enh_pairs, None);
                for (dst, src) in enhanced.iter_mut().zip(&enh_pairs) {
                    *dst = C::new(src[0], src[1]);
                }
            }
            ShieldMode::SingingV6 => {
                let raw_pairs: [[f32; 2]; SPEC_BINS] =
                    std::array::from_fn(|i| [raw_spec[i].re, raw_spec[i].im]);
                let mut enh_pairs: [[f32; 2]; SPEC_BINS] =
                    std::array::from_fn(|i| [enhanced[i].re, enhanced[i].im]);
                let _ = self
                    .shield_v6
                    .process_frame(input, &raw_pairs, &mut enh_pairs);
                for (dst, src) in enhanced.iter_mut().zip(&enh_pairs) {
                    *dst = C::new(src[0], src[1]);
                }
            }
            ShieldMode::SingingV7 => {
                let raw_pairs: [[f32; 2]; SPEC_BINS] =
                    std::array::from_fn(|i| [raw_spec[i].re, raw_spec[i].im]);
                let mut enh_pairs: [[f32; 2]; SPEC_BINS] =
                    std::array::from_fn(|i| [enhanced[i].re, enhanced[i].im]);
                let _ = self
                    .shield_v7
                    .process_frame(input, &raw_pairs, &mut enh_pairs);
                for (dst, src) in enhanced.iter_mut().zip(&enh_pairs) {
                    *dst = C::new(src[0], src[1]);
                }
            }
        }

        if cough_guard && mix > 0.01 {
            let _ = self.cough_guard.process_frame(input, &mut enhanced);
        }

        // Phase-exact spectral attenuation limit + dry/wet mix (same STFT frame = zero comb filtering!)
        let att_alpha = if att_lim_db >= 99.5 {
            0.0
        } else {
            10.0f32.powf(-att_lim_db.clamp(6.0, 100.0) / 20.0)
        };
        let dry_alpha = (1.0 - mix.clamp(0.0, 1.0)).max(att_alpha);
        if dry_alpha > 1e-6 {
            let wet_alpha = 1.0 - dry_alpha;
            for (e, r) in enhanced.iter_mut().zip(&raw_spec) {
                *e = C::new(
                    wet_alpha * e.re + dry_alpha * r.re,
                    wet_alpha * e.im + dry_alpha * r.im,
                );
            }
        }

        enhanced[0].im = 0.0;
        enhanced[HOP].im = 0.0;
        let mut out = [0.0f32; HOP];
        self.synthesis_zero_alloc(&mut enhanced, &mut out);
        out.map(pcm)
    }
}
