//! Pure-Rust zero-allocation `P47` Neural Router (`GRU-96`) & Dual-Branch CleanGate (`GRU-64`)
//! loaded directly from `p47_router.onnx`, `p47_gate.onnx`, and `p47_meta.json` (zero extra deps).

#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;

use audio_core::{
    p44::P44_ACOUSTIC_DIM,
    p45::P45Thresholds,
    p47::{P47_ACOUSTIC_DIM, P47DualGateConfig},
};

use super::kernels::H512;
use super::onnx_pb::{load_onnx_f32_map, take_vec};

const RT_IN: usize = H512 + P44_ACOUSTIC_DIM; // 680
const RT_H: usize = 96;
const RT_G3: usize = RT_H * 3; // 288
const RT_OUT: usize = 3;

const GT_IN: usize = H512 + P47_ACOUSTIC_DIM; // 688
const GT_H: usize = 64;
const GT_G3: usize = GT_H * 3; // 192
const GT_OUT: usize = 2;

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn matmul_add(x: &[f32], w_row_major: &[f32], bias: &[f32], out: &mut [f32]) {
    out.copy_from_slice(bias);
    let cols = out.len();
    for (i, &xv) in x.iter().enumerate() {
        let row = &w_row_major[i * cols..(i + 1) * cols];
        for (dst, &wv) in out.iter_mut().zip(row) {
            *dst = xv.mul_add(wv, *dst);
        }
    }
}

/// Pure-Rust `p47_router.onnx`: `(emb_stock[512], ac168[168], h[96]) -> z_route[3]`.
pub struct P47RouterNet {
    feat_mean: [f32; P44_ACOUSTIC_DIM],
    feat_std: [f32; P44_ACOUSTIC_DIM],
    w_in: Vec<f32>, // [680, 96]
    b_in: [f32; RT_H],
    w_ih: Vec<f32>, // [96, 288]
    b_ih: [f32; RT_G3],
    w_hh: Vec<f32>, // [96, 288]
    b_hh: [f32; RT_G3],
    w_out: Vec<f32>, // [96, 3]
    b_out: [f32; RT_OUT],
    h: [f32; RT_H],
}

impl P47RouterNet {
    pub fn load(path: &Path) -> Result<Box<Self>, String> {
        let map = load_onnx_f32_map(path)?;
        let mean_v = take_vec(&map, "router.feat_mean", P44_ACOUSTIC_DIM)?;
        let std_v = take_vec(&map, "router.feat_std", P44_ACOUSTIC_DIM)?;
        let b_in_v = take_vec(&map, "router.in_proj.bias", RT_H)?;
        let b_ih_v = take_vec(&map, "router.gru.bias_ih_l0", RT_G3)?;
        let b_hh_v = take_vec(&map, "router.gru.bias_hh_l0", RT_G3)?;
        let b_out_v = take_vec(&map, "router.out_proj.bias", RT_OUT)?;
        let w_in = take_vec(&map, "onnx::MatMul_121", RT_IN * RT_H)?;
        let w_ih = take_vec(&map, "onnx::MatMul_122", RT_H * RT_G3)?;
        let w_hh = take_vec(&map, "onnx::MatMul_123", RT_H * RT_G3)?;
        let w_out = take_vec(&map, "onnx::MatMul_148", RT_H * RT_OUT)?;
        Ok(Box::new(Self {
            feat_mean: mean_v.try_into().map_err(|_| "feat_mean len")?,
            feat_std: std_v.try_into().map_err(|_| "feat_std len")?,
            w_in,
            b_in: b_in_v.try_into().map_err(|_| "b_in len")?,
            w_ih,
            b_ih: b_ih_v.try_into().map_err(|_| "b_ih len")?,
            w_hh,
            b_hh: b_hh_v.try_into().map_err(|_| "b_hh len")?,
            w_out,
            b_out: b_out_v.try_into().map_err(|_| "b_out len")?,
            h: [0.0; RT_H],
        }))
    }

    pub fn reset(&mut self) {
        self.h.fill(0.0);
    }

    /// Detects stage-1 placeholder routers whose output projection is all zeros.
    pub fn is_untrained_zero(&self) -> bool {
        self.w_out.iter().all(|&v| v.abs() < 1e-12) && self.b_out.iter().all(|&v| v.abs() < 1e-12)
    }

    pub fn step(
        &mut self,
        emb_stock: &[f32; H512],
        ac168: &[f32; P44_ACOUSTIC_DIM],
    ) -> [f32; RT_OUT] {
        let mut x = [0.0f32; RT_IN];
        x[..H512].copy_from_slice(emb_stock);
        for i in 0..P44_ACOUSTIC_DIM {
            let denom = self.feat_std[i].max(0.001);
            x[H512 + i] = ((ac168[i] - self.feat_mean[i]) / denom).clamp(-5.0, 5.0);
        }
        let mut u = [0.0f32; RT_H];
        matmul_add(&x, &self.w_in, &self.b_in, &mut u);
        for v in &mut u {
            *v *= sigmoid(*v);
        }
        let mut ih = [0.0f32; RT_G3];
        let mut hh = [0.0f32; RT_G3];
        matmul_add(&u, &self.w_ih, &self.b_ih, &mut ih);
        matmul_add(&self.h, &self.w_hh, &self.b_hh, &mut hh);
        for i in 0..RT_H {
            let r = sigmoid(ih[i] + hh[i]);
            let z = sigmoid(ih[RT_H + i] + hh[RT_H + i]);
            let n = (ih[2 * RT_H + i] + r * hh[2 * RT_H + i]).tanh();
            self.h[i] = (1.0 - z) * n + z * self.h[i];
        }
        let mut out = [0.0f32; RT_OUT];
        matmul_add(&self.h, &self.w_out, &self.b_out, &mut out);
        out
    }
}

/// Pure-Rust `p47_gate.onnx`: `(emb_priv[512], ac176[176], h[64]) -> [z_p, z_f]`.
pub struct P47GateNet {
    ac_mean: [f32; P47_ACOUSTIC_DIM],
    ac_std: [f32; P47_ACOUSTIC_DIM],
    w_in: Vec<f32>, // [688, 64]
    b_in: [f32; GT_H],
    w_ih: Vec<f32>, // [64, 192]
    b_ih: [f32; GT_G3],
    w_hh: Vec<f32>, // [64, 192]
    b_hh: [f32; GT_G3],
    w_out: Vec<f32>, // [64, 2]
    b_out: [f32; GT_OUT],
    h: [f32; GT_H],
}

impl P47GateNet {
    pub fn load(path: &Path) -> Result<Box<Self>, String> {
        let map = load_onnx_f32_map(path)?;
        let mean_v = take_vec(&map, "ac_mean", P47_ACOUSTIC_DIM)?;
        let std_v = take_vec(&map, "ac_std", P47_ACOUSTIC_DIM)?;
        let b_in_v = take_vec(&map, "clean_gate.in_proj.bias", GT_H)?;
        let b_ih_v = take_vec(&map, "clean_gate.gru.bias_ih_l0", GT_G3)?;
        let b_hh_v = take_vec(&map, "clean_gate.gru.bias_hh_l0", GT_G3)?;
        let b_out_v = take_vec(&map, "clean_gate.head.bias", GT_OUT)?;
        let w_in = take_vec(&map, "onnx::MatMul_114", GT_IN * GT_H)?;
        let w_ih = take_vec(&map, "onnx::MatMul_115", GT_H * GT_G3)?;
        let w_hh = take_vec(&map, "onnx::MatMul_116", GT_H * GT_G3)?;
        let w_out = take_vec(&map, "onnx::MatMul_141", GT_H * GT_OUT)?;
        Ok(Box::new(Self {
            ac_mean: mean_v.try_into().map_err(|_| "ac_mean len")?,
            ac_std: std_v.try_into().map_err(|_| "ac_std len")?,
            w_in,
            b_in: b_in_v.try_into().map_err(|_| "gate b_in len")?,
            w_ih,
            b_ih: b_ih_v.try_into().map_err(|_| "gate b_ih len")?,
            w_hh,
            b_hh: b_hh_v.try_into().map_err(|_| "gate b_hh len")?,
            w_out,
            b_out: b_out_v.try_into().map_err(|_| "gate b_out len")?,
            h: [0.0; GT_H],
        }))
    }

    pub fn reset(&mut self) {
        self.h.fill(0.0);
    }

    /// Detects stage-1 placeholder routers whose output projection is all zeros.
    pub fn is_untrained_zero(&self) -> bool {
        self.w_out.iter().all(|&v| v.abs() < 1e-12) && self.b_out.iter().all(|&v| v.abs() < 1e-12)
    }

    pub fn step(
        &mut self,
        emb_priv: &[f32; H512],
        ac176: &[f32; P47_ACOUSTIC_DIM],
    ) -> [f32; GT_OUT] {
        let mut x = [0.0f32; GT_IN];
        x[..H512].copy_from_slice(emb_priv);
        for i in 0..P47_ACOUSTIC_DIM {
            let denom = if self.ac_std[i].abs() > 1e-12 {
                self.ac_std[i]
            } else {
                1.0
            };
            x[H512 + i] = ((ac176[i] - self.ac_mean[i]) / denom).clamp(-10.0, 10.0);
        }
        let mut u = [0.0f32; GT_H];
        matmul_add(&x, &self.w_in, &self.b_in, &mut u);
        for v in &mut u {
            *v *= sigmoid(*v);
        }
        let mut ih = [0.0f32; GT_G3];
        let mut hh = [0.0f32; GT_G3];
        matmul_add(&u, &self.w_ih, &self.b_ih, &mut ih);
        matmul_add(&self.h, &self.w_hh, &self.b_hh, &mut hh);
        for i in 0..GT_H {
            let r = sigmoid(ih[i] + hh[i]);
            let z = sigmoid(ih[GT_H + i] + hh[GT_H + i]);
            let n = (ih[2 * GT_H + i] + r * hh[2 * GT_H + i]).tanh();
            self.h[i] = (1.0 - z) * n + z * self.h[i];
        }
        let mut out = [0.0f32; GT_OUT];
        matmul_add(&self.h, &self.w_out, &self.b_out, &mut out);
        out
    }
}

fn find_json_f32(txt: &str, key: &str) -> Option<f32> {
    let needle = format!("\"{key}\"");
    let pos = txt.find(&needle)?;
    let rest = &txt[pos + needle.len()..];
    let colon = rest.find(':')?;
    let val_str = rest[colon + 1..].trim_start();
    let end = val_str
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(val_str.len());
    val_str[..end].parse::<f32>().ok().filter(|v| v.is_finite())
}

/// Zero-dependency parser for `p47_meta.json` (`gate_cfg` + `thresholds`), with exact P47 defaults.
pub fn load_p47_meta(meta_path: &Path) -> (P47DualGateConfig, P45Thresholds) {
    let mut cfg = P47DualGateConfig::default();
    let mut thr = P45Thresholds {
        temperature: 1.0,
        l_v: 0.60,
        h_v: 0.88,
        l_m: 0.72,
        h_m: 0.94,
    };
    let Ok(txt) = fs::read_to_string(meta_path) else {
        return (cfg, thr);
    };
    if let Some(v) = find_json_f32(&txt, "attack") {
        cfg.attack = v;
    }
    if let Some(v) = find_json_f32(&txt, "release") {
        cfg.release = v;
    }
    if let Some(v) = find_json_f32(&txt, "d_lo") {
        cfg.d_lo = v;
    }
    if let Some(v) = find_json_f32(&txt, "d_hi") {
        cfg.d_hi = v;
    }
    if let Some(v) = find_json_f32(&txt, "f_lo") {
        cfg.f_lo = v;
    }
    if let Some(v) = find_json_f32(&txt, "f_span") {
        cfg.f_span = v;
    }
    if let Some(v) = find_json_f32(&txt, "temperature") {
        thr.temperature = v;
    }
    if let Some(v) = find_json_f32(&txt, "l_v") {
        thr.l_v = v;
    }
    if let Some(v) = find_json_f32(&txt, "h_v") {
        thr.h_v = v;
    }
    if let Some(v) = find_json_f32(&txt, "l_m") {
        thr.l_m = v;
    }
    if let Some(v) = find_json_f32(&txt, "h_m") {
        thr.h_m = v;
    }
    (cfg, thr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_real_p47_c1_heads_and_runs_finitely() {
        let dir = Path::new("../runs/phase47/modal_out/s47c_c1_4701/stage1_P47_C1/onnx_ep24");
        if !dir.join("p47_router.onnx").is_file() {
            return;
        }
        let mut rt = P47RouterNet::load(&dir.join("p47_router.onnx")).expect("router load");
        let mut gt = P47GateNet::load(&dir.join("p47_gate.onnx")).expect("gate load");
        let (cfg, thr) = load_p47_meta(&dir.join("p47_meta.json"));
        assert!((cfg.attack - 0.5).abs() < 1e-6);
        assert!((thr.l_v - 0.6).abs() < 1e-6);

        let emb = [0.05f32; H512];
        let ac168 = [0.1f32; P44_ACOUSTIC_DIM];
        let ac176 = [0.1f32; P47_ACOUSTIC_DIM];
        let zr = rt.step(&emb, &ac168);
        let zpf = gt.step(&emb, &ac176);
        assert!(zr.iter().all(|v| v.is_finite()));
        assert!(zpf.iter().all(|v| v.is_finite()));
        // Exact numerical parity against ONNX Runtime (`p47_gate.onnx` step 1 & step 2)
        assert!((zpf[0] - (-0.424_387_04)).abs() < 1e-5, "zpf[0]={}", zpf[0]);
        assert!((zpf[1] - (-2.349_242)).abs() < 1e-5, "zpf[1]={}", zpf[1]);
        let emb2 = [0.10f32; H512];
        let ac176_2 = [0.15f32; P47_ACOUSTIC_DIM];
        let zpf2 = gt.step(&emb2, &ac176_2);
        assert!(
            (zpf2[0] - (-0.382_000_2)).abs() < 1e-5,
            "zpf2[0]={}",
            zpf2[0]
        );
        assert!(
            (zpf2[1] - (-2.332_812_3)).abs() < 1e-5,
            "zpf2[1]={}",
            zpf2[1]
        );

        let trained_rt = Path::new("../runs/phase48/screen/exported_B3_s4701_ep6/p47_router.onnx");
        if trained_rt.is_file() {
            let mut trt = P47RouterNet::load(trained_rt).expect("trained router load");
            assert!(!trt.is_untrained_zero());
            let tzr = trt.step(&emb, &ac168);
            assert!((tzr[0] - 0.072_082_44).abs() < 1e-5, "tzr[0]={}", tzr[0]);
            assert!((tzr[1] - 0.674_917_6).abs() < 1e-5, "tzr[1]={}", tzr[1]);
            assert!((tzr[2] - (-0.328_519_6)).abs() < 1e-5, "tzr[2]={}", tzr[2]);
        }
    }
}
