//! Phase 48 Zero-Allocation Single-Step `DFN3-LL` Stages (`Dfn3ConvPart`, `SharedGruWeights6`, `StockFastRef`).
//!
//! Decouples the lightweight conv/linear front+back ends (`1.2 MB`, L2/L3-hot) from the 6
//! `GRU(512)` layers (`37.75 MB`) so `P48DualEngine` streams immutable `W_stock` ONCE from DRAM
//! across both physical cores (`18.88 MB/core`) while `StockFastRef` runs the bit-identical
//! single-branch `gemv1_half` sequence (`0` `f32::to_bits()` stock mismatches!).

use crate::p48_conv_ops::{
    deconv_dw1x3_pw64_relu, df_convp_add, dw2x3_pw64_relu, grouped_linear, pw64_relu, relu,
    transpose_64x64,
};
use crate::p48_gru::{
    C64, G3H_HALF, H256, H512, LowRankGruDelta, PackedGru512Weights, gru_update_half,
    load_onnx_f32_map, take_vec,
};
use anyhow::Result;
use audio_core::p44::{P44_DF, P44_ERB, P44_TAPS};
use std::{collections::HashMap, path::Path};

pub(crate) struct SharedGruWeights6 {
    pub(crate) grus: [PackedGru512Weights; 6], // 0=enc, 1=erb0, 2=erb1, 3=df0, 4=df1, 5=df2
}

impl SharedGruWeights6 {
    pub(crate) fn from_maps(
        te: &HashMap<String, Vec<f32>>,
        tb: &HashMap<String, Vec<f32>>,
        td: &HashMap<String, Vec<f32>>,
    ) -> Result<Self> {
        Ok(Self {
            grus: [
                PackedGru512Weights::from_onnx(
                    te,
                    "/emb_gru/Constant_3_output_0",
                    "/emb_gru/Constant_4_output_0",
                    "/emb_gru/Constant_5_output_0",
                )?,
                PackedGru512Weights::from_onnx(
                    tb,
                    "/emb_gru/Constant_3_output_0",
                    "/emb_gru/Constant_4_output_0",
                    "/emb_gru/Constant_5_output_0",
                )?,
                PackedGru512Weights::from_onnx(
                    tb,
                    "/emb_gru/Constant_9_output_0",
                    "/emb_gru/Constant_10_output_0",
                    "/emb_gru/Constant_11_output_0",
                )?,
                PackedGru512Weights::from_onnx(
                    td,
                    "onnx::GRU_358",
                    "onnx::GRU_359",
                    "onnx::GRU_360",
                )?,
                PackedGru512Weights::from_onnx(
                    td,
                    "onnx::GRU_378",
                    "onnx::GRU_379",
                    "onnx::GRU_380",
                )?,
                PackedGru512Weights::from_onnx(
                    td,
                    "onnx::GRU_398",
                    "onnx::GRU_399",
                    "onnx::GRU_400",
                )?,
            ],
        })
    }
}

pub(crate) struct LowRankGruDeltas6 {
    pub(crate) deltas: [LowRankGruDelta; 6],
}

impl LowRankGruDeltas6 {
    pub(crate) fn from_maps(
        se: &HashMap<String, Vec<f32>>,
        sb: &HashMap<String, Vec<f32>>,
        sd: &HashMap<String, Vec<f32>>,
        pe: &HashMap<String, Vec<f32>>,
        pb: &HashMap<String, Vec<f32>>,
        pd: &HashMap<String, Vec<f32>>,
    ) -> Result<Self> {
        Ok(Self {
            deltas: [
                LowRankGruDelta::from_onnx_pair(
                    se,
                    pe,
                    "/emb_gru/Constant_3_output_0",
                    "/emb_gru/Constant_4_output_0",
                    "/emb_gru/Constant_5_output_0",
                    "enc_gru",
                )?,
                LowRankGruDelta::from_onnx_pair(
                    sb,
                    pb,
                    "/emb_gru/Constant_3_output_0",
                    "/emb_gru/Constant_4_output_0",
                    "/emb_gru/Constant_5_output_0",
                    "erb_gru0",
                )?,
                LowRankGruDelta::from_onnx_pair(
                    sb,
                    pb,
                    "/emb_gru/Constant_9_output_0",
                    "/emb_gru/Constant_10_output_0",
                    "/emb_gru/Constant_11_output_0",
                    "erb_gru1",
                )?,
                LowRankGruDelta::from_onnx_pair(
                    sd,
                    pd,
                    "onnx::GRU_358",
                    "onnx::GRU_359",
                    "onnx::GRU_360",
                    "df_gru0",
                )?,
                LowRankGruDelta::from_onnx_pair(
                    sd,
                    pd,
                    "onnx::GRU_378",
                    "onnx::GRU_379",
                    "onnx::GRU_380",
                    "df_gru1",
                )?,
                LowRankGruDelta::from_onnx_pair(
                    sd,
                    pd,
                    "onnx::GRU_398",
                    "onnx::GRU_399",
                    "onnx::GRU_400",
                    "df_gru2",
                )?,
            ],
        })
    }
}

/// All non-GRU conv, deconv, grouped-linear weights + temporal conv buffers (`1.2 MB`, L2/L3-hot).
pub(crate) struct Dfn3ConvPart {
    pub(crate) use_avx2: bool,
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
    // Causal temporal state ring buffers (allocated once at load, zero alloc per hop!)
    buf_ferb: [[f32; P44_ERB]; 2],
    buf_fspec: [[f32; P44_DF * 2]; 2],
    buf_e0: Vec<f32>,
    buf_e1: Vec<f32>,
    buf_e2: Vec<f32>,
    buf_c0_enc: Vec<f32>,
    buf_convt3: Vec<f32>,
    buf_conv0: Vec<f32>,
    buf_c0_df: [Vec<f32>; 4],
    // Scratch buffers (0 per-hop allocs)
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

impl Dfn3ConvPart {
    pub(crate) fn from_maps(
        te: &HashMap<String, Vec<f32>>,
        tb: &HashMap<String, Vec<f32>>,
        td: &HashMap<String, Vec<f32>>,
    ) -> Result<Box<Self>> {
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
            buf_ferb: [[0.0; P44_ERB]; 2],
            buf_fspec: [[0.0; P44_DF * 2]; 2],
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

    pub(crate) fn reset(&mut self) {
        self.buf_ferb = [[0.0; P44_ERB]; 2];
        self.buf_fspec = [[0.0; P44_DF * 2]; 2];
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

    /// Stage 1: Encoder convs + grouped bottleneck -> `h_in[512]` feeding `enc_gru`.
    pub(crate) fn enc_pre_gru(
        &mut self,
        feat_erb: &[f32; P44_ERB],
        feat_spec: &[f32; P44_DF * 2],
        h_in: &mut [f32; H512],
    ) {
        let avx = self.use_avx2;
        let f0 = &self.buf_ferb[0];
        let f1 = &self.buf_ferb[1];
        let f2 = feat_erb;
        for oc in 0..C64 {
            let w = &self.erb_conv0_w[oc * 9..(oc + 1) * 9];
            let b = self.erb_conv0_b[oc];
            let out_c = &mut self.e0[oc * P44_ERB..(oc + 1) * P44_ERB];
            for (fi, dst) in out_c.iter_mut().enumerate() {
                let mut acc = b + w[1] * f0[fi] + w[4] * f1[fi] + w[7] * f2[fi];
                if fi > 0 {
                    acc = w[0].mul_add(f0[fi - 1], acc);
                    acc = w[3].mul_add(f1[fi - 1], acc);
                    acc = w[6].mul_add(f2[fi - 1], acc);
                }
                if fi + 1 < P44_ERB {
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
            let off = if oc < 32 { 0 } else { P44_DF };
            let r0 = &s0[off..off + P44_DF];
            let r1 = &s1[off..off + P44_DF];
            let r2 = &s2[off..off + P44_DF];
            let w = &self.df_conv0_g[oc * 9..(oc + 1) * 9];
            for fi in 0..P44_DF {
                let mut acc = w[1] * r0[fi] + w[4] * r1[fi] + w[7] * r2[fi];
                if fi > 0 {
                    acc = w[0].mul_add(r0[fi - 1], acc);
                    acc = w[3].mul_add(r1[fi - 1], acc);
                    acc = w[6].mul_add(r2[fi - 1], acc);
                }
                if fi + 1 < P44_DF {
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
            P44_DF,
            &self.df_conv0_pw,
            &self.df_conv0_b,
            &mut self.c0,
            avx,
        );

        dw2x3_pw64_relu(
            &self.buf_c0_enc,
            &self.c0,
            P44_DF,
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

    /// Stage 2: `enc_gru` hidden -> `emb[512]`, `eh_in[512]` (for `erb_gru0`), `dh_in[512]` (for `df_gru0`).
    pub(crate) fn enc_out_and_dec_in(
        &self,
        h_enc: &[f32; H512],
        emb_out: &mut [f32; H512],
        eh_in: &mut [f32; H512],
        dh_in: &mut [f32; H512],
    ) {
        let avx = self.use_avx2;
        grouped_linear(h_enc, &self.enc_gru_out_w, 16, 32, 32, emb_out, avx);
        for v in emb_out.iter_mut() {
            *v = relu(*v);
        }
        grouped_linear(emb_out, &self.erb_gru_in_w, 16, 32, 32, eh_in, avx);
        for v in eh_in.iter_mut() {
            *v = relu(*v);
        }
        grouped_linear(emb_out, &self.df_gru_in_w, 8, 64, 64, dh_in, avx);
        for v in dh_in.iter_mut() {
            *v = relu(*v);
        }
    }

    /// Stage 3: ERB decoder conv/deconv stack (`h_erb1` -> `m_out[32]`).
    pub(crate) fn erb_post_gru(&mut self, h_erb1: &[f32; H512], m_out: &mut [f32; P44_ERB]) {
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

    /// Stage 4: DF decoder output + `df_convp` (`(emb, h_df2)` -> `c_out[960]`).
    pub(crate) fn df_post_gru(
        &mut self,
        emb: &[f32; H512],
        h_df2: &[f32; H512],
        c_out: &mut [f32; P44_DF * P44_TAPS * 2],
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

/// Standalone immutable stock `DFN3-LL` reference executing the bit-identical `gemv1_half` path.
pub(crate) struct StockFastRef {
    conv: Box<Dfn3ConvPart>,
    grus: Box<SharedGruWeights6>,
    h: [[f32; H512]; 6],
    fft: df::DFState,
    mean: [f32; P44_ERB],
    unit: [f32; P44_DF],
    history: [[df::Complex32; audio_core::p44::P44_BINS]; P44_TAPS],
}

impl StockFastRef {
    pub(crate) fn load(assets_dir: &Path) -> Result<Box<Self>> {
        let ll = assets_dir.join("ll");
        let te = load_onnx_f32_map(&ll.join("enc.onnx"))?;
        let tb = load_onnx_f32_map(&ll.join("erb_dec.onnx"))?;
        let td = load_onnx_f32_map(&ll.join("df_dec.onnx"))?;
        Ok(Box::new(Self {
            conv: Dfn3ConvPart::from_maps(&te, &tb, &td)?,
            grus: Box::new(SharedGruWeights6::from_maps(&te, &tb, &td)?),
            h: [[0.0; H512]; 6],
            fft: df::DFState::default(),
            mean: std::array::from_fn(|i| -60. - 30. * i as f32 / 31.),
            unit: std::array::from_fn(|i| 0.001 - 0.0009 * i as f32 / 95.),
            history: [[df::Complex32::default(); audio_core::p44::P44_BINS]; P44_TAPS],
        }))
    }

    pub(crate) fn reset(&mut self) {
        self.conv.reset();
        self.h = [[0.0; H512]; 6];
        self.fft.reset();
        self.mean = std::array::from_fn(|i| -60. - 30. * i as f32 / 31.);
        self.unit = std::array::from_fn(|i| 0.001 - 0.0009 * i as f32 / 95.);
        self.history
            .fill([df::Complex32::default(); audio_core::p44::P44_BINS]);
    }

    fn step_gru(&mut self, idx: usize, x: &[f32; H512]) {
        let avx = self.conv.use_avx2;
        let h_prev = self.h[idx];
        let mut wx = [0.0f32; G3H_HALF];
        let mut rh = [0.0f32; G3H_HALF];
        for half in 0..2usize {
            self.grus.grus[idx].gemv1_half(false, half, x, &mut wx, avx);
            self.grus.grus[idx].gemv1_half(true, half, &h_prev, &mut rh, avx);
            let off = half * H256;
            gru_update_half(
                &wx,
                &rh,
                &h_prev[off..off + H256],
                &mut self.h[idx][off..off + H256],
            );
        }
    }

    pub(crate) fn process(&mut self, input: &audio_core::Frame) -> audio_core::Frame {
        use df::Complex32 as C;
        self.history.rotate_left(1);
        let spec = &mut self.history[P44_TAPS - 1];
        self.fft.analysis(input, spec);
        let mut bands = [0.0f32; P44_ERB];
        df::compute_band_corr(&mut bands, spec, spec, &self.fft.erb);
        bands
            .iter_mut()
            .for_each(|x| *x = 10. * (*x + 1e-10).log10());
        df::band_mean_norm_erb(&mut bands, &mut self.mean, 0.99);
        let mut low = [C::default(); P44_DF];
        low.copy_from_slice(&spec[..P44_DF]);
        df::band_unit_norm(&mut low, &mut self.unit, 0.99);
        let mut feat_spec = [0.0f32; P44_DF * 2];
        for (i, x) in low.iter().enumerate() {
            feat_spec[i] = x.re;
            feat_spec[i + P44_DF] = x.im;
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
        let mut gains = [0.0f32; P44_ERB];
        let mut weights = [0.0f32; P44_DF * P44_TAPS * 2];
        self.conv.erb_post_gru(&h_e1, &mut gains);
        self.conv.df_post_gru(&emb, &h_d2, &mut weights);

        let mut enhanced = self.history[P44_TAPS - 1];
        let mut offset = 0usize;
        for (&width, &gain) in self.fft.erb.iter().zip(&gains) {
            for x in &mut enhanced[offset..offset + width] {
                *x *= gain;
            }
            offset += width;
        }
        for (bin, out) in enhanced[..P44_DF].iter_mut().enumerate() {
            *out = C::default();
            for (tap, prev) in self.history.iter().enumerate() {
                let idx = 2 * (bin * P44_TAPS + tap);
                *out += prev[bin] * C::new(weights[idx], weights[idx + 1]);
            }
        }
        enhanced[0].im = 0.0;
        enhanced[audio_core::HOP].im = 0.0;
        let mut out = [0.0f32; audio_core::HOP];
        self.fft.synthesis(&mut enhanced, &mut out);
        out.map(audio_core::pcm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::{Filter, Profile};

    #[test]
    #[ignore = "requires verified ONNX assets"]
    fn dfn3_ll_fast_matches_legacy_tract_stock_to_1e5() {
        let assets = Path::new("assets");
        let mut fast = StockFastRef::load(assets).unwrap();
        let mut legacy = Filter::load(assets, Profile::Ll).unwrap();
        let mut max_err = 0.0f32;
        for h in 0..40usize {
            let fr: audio_core::Frame = std::array::from_fn(|i| {
                let t = (h * audio_core::HOP + i) as f32 / 48_000.0;
                0.22 * (std::f32::consts::TAU * 220.0 * t).sin()
                    + 0.11 * (std::f32::consts::TAU * 660.0 * t).sin()
                    + 0.04 * ((h * 313 + i * 17) as f32 * 0.113).sin()
            });
            let yf = fast.process(&fr);
            let yl = legacy.process(&fr).unwrap();
            for (&a, &b) in yf.iter().zip(&yl) {
                assert!(a.is_finite());
                max_err = max_err.max((a - b).abs());
            }
        }
        assert!(
            max_err <= 1e-5,
            "Dfn3LlFast vs legacy tract max_err={max_err} > 1e-5!"
        );
    }
}
