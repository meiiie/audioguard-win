//! AVX2+FMA and portable scalar tensor micro-kernels for real-time `DFN3-LL` inference.

pub const H512: usize = 512;
pub const H256: usize = 256;
pub const G3H: usize = 1536;
pub const G3H_HALF: usize = 768;
pub const C64: usize = 64;

#[inline]
pub fn relu(x: f32) -> f32 {
    x.max(0.0)
}

pub fn transpose_64x64(src: &[f32]) -> Vec<f32> {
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

/// IEEE-754 binary32 -> binary16 (round-to-nearest-even), used once at model load time.
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 112; // 127 - 15
    if new_exp >= 31 {
        return sign | 0x7BFF; // saturate to max finite f16 (65504)
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half_bit = 1u32 << (shift - 1);
        let rounded = (mant + half_bit - 1 + ((mant >> shift) & 1)) >> shift;
        return sign | (rounded as u16);
    }
    let round_bias = 0x0FFF + ((frac >> 13) & 1);
    let rounded_frac = frac + round_bias;
    if rounded_frac >= 0x0080_0000 {
        let next_e = new_exp + 1;
        if next_e >= 31 {
            return sign | 0x7BFF;
        }
        return sign | ((next_e as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded_frac >> 13) as u16)
}

/// Portable scalar IEEE-754 binary16 -> binary32 fallback (used only when CPU lacks F16C).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let frac = u32::from(h & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut m = frac;
        let mut e = 113u32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        return f32::from_bits(sign | (e << 23) | ((m & 0x03FF) << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

pub fn pack_half_1536x512_f16(src: &[f32], half: usize) -> Vec<u16> {
    let mut packed = vec![0u16; 24 * H512 * 32];
    for blk in 0..24usize {
        for k in 0..H512 {
            let dst_base = blk * H512 * 32 + k * 32;
            for j in 0..32usize {
                let row = split_half_row(half, blk, j);
                packed[dst_base + j] = f32_to_f16(src[row * H512 + k]);
            }
        }
    }
    packed
}

pub fn pack_half_bias(src: &[f32], half: usize) -> [f32; G3H_HALF] {
    let mut out = [0.0f32; G3H_HALF];
    for blk in 0..24usize {
        for j in 0..32usize {
            out[blk * 32 + j] = src[split_half_row(half, blk, j)];
        }
    }
    out
}

#[inline]
pub fn gru_update_half(
    wx: &[f32; G3H_HALF],
    rh: &[f32; G3H_HALF],
    h_prev: &[f32],
    h_out: &mut [f32],
) {
    for i in 0..H256 {
        let z = 1.0 / (1.0 + (-(wx[i] + rh[i])).exp());
        let r = 1.0 / (1.0 + (-(wx[H256 + i] + rh[H256 + i])).exp());
        let n = (wx[2 * H256 + i] + r * rh[2 * H256 + i]).tanh();
        h_out[i] = (1.0 - z) * n + z * h_prev[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv1_half_f16_avx2(
    mat_half: &[u16],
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
                let w0 = _mm256_cvtph_ps(_mm_loadu_si128(wp as *const __m128i));
                let w1 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(8) as *const __m128i));
                let w2 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(16) as *const __m128i));
                let w3 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(24) as *const __m128i));
                s0 = _mm256_fmadd_ps(xv, w0, s0);
                s1 = _mm256_fmadd_ps(xv, w1, s1);
                s2 = _mm256_fmadd_ps(xv, w2, s2);
                s3 = _mm256_fmadd_ps(xv, w3, s3);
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

pub fn gemv1_half_f16(
    mat_half: &[u16],
    x: &[f32; H512],
    bias_half: &[f32; G3H_HALF],
    out_half: &mut [f32; G3H_HALF],
    use_f16c: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_f16c {
        unsafe { gemv1_half_f16_avx2(mat_half, x, bias_half, out_half) };
        return;
    }
    let _ = use_f16c;
    out_half.fill(0.0);
    for blk in 0..24usize {
        let bo = blk * 32;
        for (k, &xk) in x.iter().enumerate() {
            let row = &mat_half[blk * H512 * 32 + k * 32..blk * H512 * 32 + (k + 1) * 32];
            for j in 0..32 {
                out_half[bo + j] = xk.mul_add(f16_to_f32(row[j]), out_half[bo + j]);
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
        let mut a = [_mm256_setzero_ps(); 8];
        let dv = &dw_tmp[fo * C64..(fo + 1) * C64];
        let mut wp = wt_ptr;
        for &x in dv {
            let xv = _mm256_set1_ps(x);
            for (k, acc) in a.iter_mut().enumerate() {
                unsafe { *acc = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(k * 8)), *acc) };
            }
            wp = unsafe { wp.add(64) };
        }
        for (k, acc) in a.iter().enumerate() {
            let off = k * 8;
            unsafe {
                let sum = _mm256_add_ps(*acc, _mm256_loadu_ps(b_ptr.add(off)));
                _mm256_storeu_ps(t_ptr.add(off), _mm256_max_ps(sum, zero));
            }
        }
        for (oc, &v) in tmp.iter().enumerate() {
            out[oc * f_out + fo] = v;
        }
    }
}

pub fn pw64_relu(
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
            let mut a = [_mm256_setzero_ps(); 4];
            let mut wp = unsafe { w_ptr.add(w_base) };
            for &xv in x_g {
                let v = _mm256_set1_ps(xv);
                for (k, acc) in a.iter_mut().enumerate() {
                    unsafe { *acc = _mm256_fmadd_ps(v, _mm256_loadu_ps(wp.add(k * 8)), *acc) };
                }
                wp = unsafe { wp.add(32) };
            }
            for (k, acc) in a.iter().enumerate() {
                unsafe { _mm256_storeu_ps(y_ptr.add(y_base + k * 8), *acc) };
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

pub fn grouped_linear(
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
pub fn dw2x3_pw64_relu(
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
pub fn deconv_dw1x3_pw64_relu(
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
        let (w0, w1, w2) = (dw_w[c * 3], dw_w[c * 3 + 1], dw_w[c * 3 + 2]);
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

fn df_convp_g_scalar(c0_refs: [&[f32]; 5], df_convp_g: &[f32], g_out: &mut [[f32; 96]; 10]) {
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

pub fn df_convp_add(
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
        df_convp_g_scalar(c0_refs, df_convp_g, &mut g_out);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = use_avx2;
        df_convp_g_scalar(c0_refs, df_convp_g, &mut g_out);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_f16_roundtrip_and_f16c_gemv_parity() {
        for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.25, -0.125, 2.345, 1e-4, -2.75] {
            let rt = f16_to_f32(f32_to_f16(v));
            let tol = v.abs() * 1e-3 + 1e-4;
            assert!((rt - v).abs() <= tol, "f16 roundtrip mismatch: {v} -> {rt}");
        }
        let mat: Vec<u16> = (0..24 * H512 * 32)
            .map(|i| f32_to_f16(((i % 97) as f32 - 48.0) * 0.01))
            .collect();
        let x: [f32; H512] = std::array::from_fn(|i| ((i % 29) as f32 - 14.0) * 0.05);
        let bias: [f32; G3H_HALF] = std::array::from_fn(|i| (i as f32) * 0.001 - 0.3);
        let mut ref_out = [0.0f32; G3H_HALF];
        let mut simd_out = [0.0f32; G3H_HALF];
        gemv1_half_f16(&mat, &x, &bias, &mut ref_out, false);
        #[cfg(target_arch = "x86_64")]
        let has_f16c = is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c");
        #[cfg(not(target_arch = "x86_64"))]
        let has_f16c = false;
        gemv1_half_f16(&mat, &x, &bias, &mut simd_out, has_f16c);
        let max_err = ref_out
            .iter()
            .zip(&simd_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "F16C AVX2 GEMV diverged from scalar: {max_err}"
        );
    }
}
