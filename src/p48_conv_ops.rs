//! Phase 48 AVX2+FMA Conv, Pointwise-64, Grouped-Linear, and `df_convp` Kernels.

use crate::p48_gru::C64;

#[inline]
pub(crate) fn relu(x: f32) -> f32 {
    x.max(0.0)
}

pub(crate) fn transpose_64x64(src: &[f32]) -> Vec<f32> {
    debug_assert_eq!(src.len(), C64 * C64);
    let mut dst = vec![0.0f32; C64 * C64];
    for oc in 0..C64 {
        for ic in 0..C64 {
            dst[ic * C64 + oc] = src[oc * C64 + ic];
        }
    }
    dst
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
            // SAFETY: `wp` iterates over `pw_t` (`64*64` elements) in 64-element strides.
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
        // SAFETY: `t_ptr` and `b_ptr` both point to 64 contiguous `f32` elements.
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

pub(crate) fn pw64_relu(
    dw_tmp: &[f32],
    f_out: usize,
    pw_t: &[f32],
    pw_b: &[f32],
    out: &mut [f32],
    use_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: `use_avx2` verified via runtime CPU feature detection (`avx2` + `fma`).
        unsafe {
            pw64_relu_avx2(dw_tmp, f_out, pw_t, pw_b, out);
        }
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
            // SAFETY: `w_base + in_g * 32 <= w.len()` and `y_base + 32 <= y.len()`.
            let mut wp = unsafe { w_ptr.add(w_base) };
            for &xv in x_g {
                let v = _mm256_set1_ps(xv);
                // SAFETY: `wp` steps by 32 within `w[w_base .. w_base + in_g * 32]`.
                unsafe {
                    a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wp), a0);
                    a1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wp.add(8)), a1);
                    a2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wp.add(16)), a2);
                    a3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(wp.add(24)), a3);
                    wp = wp.add(32);
                }
            }
            // SAFETY: `y_base + 32 <= y.len()`.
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
                    // SAFETY: `o + 8 <= out_g` and `row_off + o + 8 <= w.len()`.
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

#[inline]
pub(crate) fn grouped_linear(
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
        // SAFETY: `use_avx2` verified via runtime CPU feature detection (`avx2` + `fma`).
        unsafe {
            grouped_linear_avx2(x, w, g, in_g, out_g, y);
        }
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
pub(crate) fn dw2x3_pw64_relu(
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
pub(crate) fn deconv_dw1x3_pw64_relu(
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
                // SAFETY: `ch_base + 96 <= c0_refs[tap].len()` and `dst` has length 96 (`12 * 8`).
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

pub(crate) fn df_convp_add(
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
        // SAFETY: `use_avx2` verified via runtime CPU feature detection (`avx2` + `fma`).
        unsafe {
            df_convp_g_avx2(c0_refs, df_convp_g, &mut g_out);
        }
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

/// Zero-allocation `[in_d] @ [in_d, out_d] + bias` using AVX2+FMA when `out_d` is a multiple of 8.
fn matvec_rowmajor(x: &[f32], w: &[f32], bias: &[f32], out: &mut [f32], use_avx2: bool) {
    let out_d = out.len();
    out.fill(0.0);
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && out_d.is_multiple_of(8) {
        // SAFETY: `use_avx2` verified via runtime CPU feature detection and `out_d % 8 == 0`.
        unsafe {
            matvec_rowmajor_avx2(x, w, out);
        }
        for o in 0..out_d {
            out[o] += bias[o];
        }
        return;
    }
    let _ = use_avx2;
    for (i, &xv) in x.iter().enumerate() {
        let row = &w[i * out_d..(i + 1) * out_d];
        for o in 0..out_d {
            out[o] = xv.mul_add(row[o], out[o]);
        }
    }
    for o in 0..out_d {
        out[o] += bias[o];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_rowmajor_avx2(x: &[f32], w: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let out_d = out.len();
    let chunks = out_d / 8;
    let w_ptr = w.as_ptr();
    let o_ptr = out.as_mut_ptr();
    for (i, &xv) in x.iter().enumerate() {
        let v = _mm256_set1_ps(xv);
        let r_base = i * out_d;
        for c in 0..chunks {
            let o = c * 8;
            // SAFETY: `o + 8 <= out_d` and `r_base + o + 8 <= w.len()`.
            unsafe {
                let acc = _mm256_fmadd_ps(
                    v,
                    _mm256_loadu_ps(w_ptr.add(r_base + o)),
                    _mm256_loadu_ps(o_ptr.add(o)),
                );
                _mm256_storeu_ps(o_ptr.add(o), acc);
            }
        }
    }
}

type OrderedOnnxWeights = (std::collections::HashMap<String, Vec<f32>>, Vec<Vec<f32>>);

fn load_ordered_matmul_weights(path: &std::path::Path) -> anyhow::Result<OrderedOnnxWeights> {
    use anyhow::{Context, anyhow};
    use tract_onnx::prelude::Framework;
    let map = crate::p48_gru::load_onnx_f32_map(path)?;
    let mut reader = std::io::BufReader::new(
        std::fs::File::open(path).with_context(|| format!("Open ONNX {}", path.display()))?,
    );
    let proto = tract_onnx::onnx()
        .proto_model_for_read(&mut reader)
        .with_context(|| format!("Parse ONNX {}", path.display()))?;
    let graph = proto
        .graph
        .as_ref()
        .ok_or_else(|| anyhow!("ONNX {} missing graph", path.display()))?;
    let mut mats = Vec::new();
    for node in &graph.node {
        if node.op_type == "MatMul"
            && let Some(wn) = node.input.get(1)
            && let Some(v) = map.get(wn)
        {
            mats.push(v.clone());
        }
    }
    Ok((map, mats))
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Zero-allocation pure-Rust single-step evaluator for `p48_gate_heads.onnx` (0 heap allocs, 0 AVX-512!).
pub(crate) struct P48GateHeadsFast {
    use_avx2: bool,
    ac_mean: [f32; 176],
    ac_std: [f32; 176],
    w_in: Vec<f32>, // 432 x 64
    b_in: [f32; 64],
    w_ih: Vec<f32>, // 64 x 192
    b_ih: [f32; 192],
    w_hh: Vec<f32>, // 64 x 192
    b_hh: [f32; 192],
    w_head: Vec<f32>, // 64 x 2
    b_head: [f32; 2],
    w_pres: Vec<f32>, // 255 x 32
    b_pres: [f32; 32],
    w_intf: Vec<f32>, // 255 x 32
    b_intf: [f32; 32],
    pub(crate) h_gate: [f32; 64],
}

impl P48GateHeadsFast {
    pub(crate) fn load(path: &std::path::Path) -> anyhow::Result<Self> {
        use crate::p48_gru::take_vec;
        use anyhow::ensure;
        let (map, mats) = load_ordered_matmul_weights(path)?;
        ensure!(
            mats.len() == 6,
            "p48_gate_heads expected 6 MatMuls, got {}",
            mats.len()
        );
        ensure!(
            mats[0].len() == 432 * 64 && mats[1].len() == 64 * 192 && mats[2].len() == 64 * 192
        );
        ensure!(mats[3].len() == 64 * 2 && mats[4].len() == 255 * 32 && mats[5].len() == 255 * 32);
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;
        Ok(Self {
            use_avx2,
            ac_mean: take_vec(&map, "ac_mean", 176)?.try_into().unwrap(),
            ac_std: take_vec(&map, "ac_std", 176)?.try_into().unwrap(),
            w_in: mats[0].clone(),
            b_in: take_vec(&map, "clean_gate.in_proj.bias", 64)?
                .try_into()
                .unwrap(),
            w_ih: mats[1].clone(),
            b_ih: take_vec(&map, "clean_gate.gru.bias_ih_l0", 192)?
                .try_into()
                .unwrap(),
            w_hh: mats[2].clone(),
            b_hh: take_vec(&map, "clean_gate.gru.bias_hh_l0", 192)?
                .try_into()
                .unwrap(),
            w_head: mats[3].clone(),
            b_head: take_vec(&map, "clean_gate.head.bias", 2)?
                .try_into()
                .unwrap(),
            w_pres: mats[4].clone(),
            b_pres: take_vec(&map, "dual_heads.presence_head.bias", 32)?
                .try_into()
                .unwrap(),
            w_intf: mats[5].clone(),
            b_intf: take_vec(&map, "dual_heads.interference_head.bias", 32)?
                .try_into()
                .unwrap(),
            h_gate: [0.0; 64],
        })
    }

    pub(crate) fn reset(&mut self) {
        self.h_gate.fill(0.0);
    }

    pub(crate) fn states_finite(&self) -> bool {
        self.h_gate.iter().all(|v| v.is_finite())
    }

    pub(crate) fn run_hop(
        &mut self,
        emb_priv: &[f32; 512],
        ac176: &[f32; 176],
    ) -> ([f32; 2], [f32; 32], [f32; 32]) {
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
        let mut x432 = [0.0f32; 432];
        for j in 0..256 {
            x432[j] = (emb_priv[j] + emb_priv[j + 256]) * inv_sqrt2;
        }
        for i in 0..176 {
            x432[256 + i] = ((ac176[i] - self.ac_mean[i]) / self.ac_std[i]).clamp(-10.0, 10.0);
        }
        let mut g_in = [0.0f32; 64];
        matvec_rowmajor(&x432, &self.w_in, &self.b_in, &mut g_in, self.use_avx2);
        for v in &mut g_in {
            *v = silu(*v);
        }
        let mut gi = [0.0f32; 192];
        let mut gh = [0.0f32; 192];
        matvec_rowmajor(&g_in, &self.w_ih, &self.b_ih, &mut gi, self.use_avx2);
        matvec_rowmajor(&self.h_gate, &self.w_hh, &self.b_hh, &mut gh, self.use_avx2);
        for i in 0..64 {
            let r = sigmoid(gi[i] + gh[i]);
            let z = sigmoid(gi[64 + i] + gh[64 + i]);
            let n = (gi[128 + i] + r * gh[128 + i]).tanh();
            self.h_gate[i] = (1.0 - z) * n + z * self.h_gate[i];
        }
        let mut z_pf = [0.0f32; 2];
        matvec_rowmajor(&self.h_gate, &self.w_head, &self.b_head, &mut z_pf, false);
        let mut pres = [0.0f32; 32];
        let mut intf = [0.0f32; 32];
        matvec_rowmajor(
            &x432[..255],
            &self.w_pres,
            &self.b_pres,
            &mut pres,
            self.use_avx2,
        );
        matvec_rowmajor(
            &x432[..255],
            &self.w_intf,
            &self.b_intf,
            &mut intf,
            self.use_avx2,
        );
        for v in &mut pres {
            *v = sigmoid(*v);
        }
        for v in &mut intf {
            *v = sigmoid(*v);
        }
        (z_pf, pres, intf)
    }
}

/// Zero-allocation pure-Rust single-step evaluator for `p47_router.onnx` (0 heap allocs, 0 AVX-512!).
pub(crate) struct P47RouterFast {
    use_avx2: bool,
    feat_mean: [f32; 168],
    feat_std: [f32; 168],
    w_in: Vec<f32>, // 680 x 96
    b_in: [f32; 96],
    w_ih: Vec<f32>, // 96 x 288
    b_ih: [f32; 288],
    w_hh: Vec<f32>, // 96 x 288
    b_hh: [f32; 288],
    w_out: Vec<f32>, // 96 x 3
    b_out: [f32; 3],
    pub(crate) h_rt: [f32; 96],
}

impl P47RouterFast {
    pub(crate) fn load(path: &std::path::Path) -> anyhow::Result<Self> {
        use crate::p48_gru::take_vec;
        use anyhow::ensure;
        let (map, mats) = load_ordered_matmul_weights(path)?;
        ensure!(
            mats.len() == 4,
            "p47_router expected 4 MatMuls, got {}",
            mats.len()
        );
        ensure!(
            mats[0].len() == 680 * 96
                && mats[1].len() == 96 * 288
                && mats[2].len() == 96 * 288
                && mats[3].len() == 96 * 3
        );
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;
        let mut std_arr: [f32; 168] = take_vec(&map, "router.feat_std", 168)?.try_into().unwrap();
        for s in &mut std_arr {
            *s = s.max(1e-4);
        }
        Ok(Self {
            use_avx2,
            feat_mean: take_vec(&map, "router.feat_mean", 168)?.try_into().unwrap(),
            feat_std: std_arr,
            w_in: mats[0].clone(),
            b_in: take_vec(&map, "router.in_proj.bias", 96)?
                .try_into()
                .unwrap(),
            w_ih: mats[1].clone(),
            b_ih: take_vec(&map, "router.gru.bias_ih_l0", 288)?
                .try_into()
                .unwrap(),
            w_hh: mats[2].clone(),
            b_hh: take_vec(&map, "router.gru.bias_hh_l0", 288)?
                .try_into()
                .unwrap(),
            w_out: mats[3].clone(),
            b_out: take_vec(&map, "router.out_proj.bias", 3)?
                .try_into()
                .unwrap(),
            h_rt: [0.0; 96],
        })
    }

    pub(crate) fn reset(&mut self) {
        self.h_rt.fill(0.0);
    }

    pub(crate) fn states_finite(&self) -> bool {
        self.h_rt.iter().all(|v| v.is_finite())
    }

    pub(crate) fn run_hop(&mut self, emb_stock: &[f32; 512], ac168: &[f32]) -> [f32; 3] {
        let mut x680 = [0.0f32; 680];
        x680[..512].copy_from_slice(emb_stock);
        for i in 0..168 {
            x680[512 + i] = ((ac168[i] - self.feat_mean[i]) / self.feat_std[i]).clamp(-5.0, 5.0);
        }
        let mut r_in = [0.0f32; 96];
        matvec_rowmajor(&x680, &self.w_in, &self.b_in, &mut r_in, self.use_avx2);
        for v in &mut r_in {
            *v = silu(*v);
        }
        let mut gi = [0.0f32; 288];
        let mut gh = [0.0f32; 288];
        matvec_rowmajor(&r_in, &self.w_ih, &self.b_ih, &mut gi, self.use_avx2);
        matvec_rowmajor(&self.h_rt, &self.w_hh, &self.b_hh, &mut gh, self.use_avx2);
        for i in 0..96 {
            let r = sigmoid(gi[i] + gh[i]);
            let z = sigmoid(gi[96 + i] + gh[96 + i]);
            let n = (gi[192 + i] + r * gh[192 + i]).tanh();
            self.h_rt[i] = (1.0 - z) * n + z * self.h_rt[i];
        }
        let mut z_route = [0.0f32; 3];
        matvec_rowmajor(&self.h_rt, &self.w_out, &self.b_out, &mut z_route, false);
        z_route
    }
}
