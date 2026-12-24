//! Convolutional encoder/decoder & packed GRU state for `DFN3-LL`.

#![forbid(unsafe_code)]

use std::collections::HashMap;

use super::kernels::{
    C64, G3H, G3H_HALF, H512, deconv_dw1x3_pw64_relu, df_convp_add, dw2x3_pw64_relu,
    gemv1_half_f16, grouped_linear, pack_half_1536x512_f16, pack_half_bias, pw64_relu, relu,
    transpose_64x64,
};
use super::onnx_pb::take_vec;

pub const ERB_BANDS: usize = 32;
pub const DF_BINS: usize = 96;
pub const DF_TAPS: usize = 5;

pub struct PackedGru512 {
    w_lo: Vec<u16>,
    w_hi: Vec<u16>,
    r_lo: Vec<u16>,
    r_hi: Vec<u16>,
    bw_lo: [f32; G3H_HALF],
    bw_hi: [f32; G3H_HALF],
    br_lo: [f32; G3H_HALF],
    br_hi: [f32; G3H_HALF],
}

impl PackedGru512 {
    pub fn from_onnx(
        map: &HashMap<String, Vec<f32>>,
        wn: &str,
        rn: &str,
        bn: &str,
    ) -> Result<Self, String> {
        let w = take_vec(map, wn, G3H * H512)?;
        let r = take_vec(map, rn, G3H * H512)?;
        let b = take_vec(map, bn, 2 * G3H)?;
        Ok(Self {
            w_lo: pack_half_1536x512_f16(&w, 0),
            w_hi: pack_half_1536x512_f16(&w, 1),
            r_lo: pack_half_1536x512_f16(&r, 0),
            r_hi: pack_half_1536x512_f16(&r, 1),
            bw_lo: pack_half_bias(&b[..G3H], 0),
            bw_hi: pack_half_bias(&b[..G3H], 1),
            br_lo: pack_half_bias(&b[G3H..2 * G3H], 0),
            br_hi: pack_half_bias(&b[G3H..2 * G3H], 1),
        })
    }

    pub fn gemv1_half(
        &self,
        is_rec: bool,
        half: usize,
        x: &[f32; H512],
        out: &mut [f32; G3H_HALF],
        use_f16c: bool,
    ) {
        let (mat, bias) = match (is_rec, half) {
            (false, 0) => (&self.w_lo, &self.bw_lo),
            (false, _) => (&self.w_hi, &self.bw_hi),
            (true, 0) => (&self.r_lo, &self.br_lo),
            (true, _) => (&self.r_hi, &self.br_hi),
        };
        gemv1_half_f16(mat, x, bias, out, use_f16c);
    }
}

pub struct ConvPart {
    pub use_avx2: bool,
    pub use_f16c: bool,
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
    pub fn from_maps(
        te: &HashMap<String, Vec<f32>>,
        tb: &HashMap<String, Vec<f32>>,
        td: &HashMap<String, Vec<f32>>,
    ) -> Result<Box<Self>, String> {
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(target_arch = "x86_64")]
        let use_f16c = use_avx2 && is_x86_feature_detected!("f16c");
        #[cfg(not(target_arch = "x86_64"))]
        let (use_avx2, use_f16c) = (false, false);

        Ok(Box::new(Self {
            use_avx2,
            use_f16c,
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

    pub fn reset(&mut self) {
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

    fn encode_erb_pyramid(&mut self, feat_erb: &[f32; ERB_BANDS]) {
        let avx = self.use_avx2;
        let (f0, f1, f2) = (&self.buf_ferb[0], &self.buf_ferb[1], feat_erb);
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
    }

    fn encode_df_branch(&mut self, feat_spec: &[f32; DF_BINS * 2]) {
        let avx = self.use_avx2;
        let (s0, s1, s2) = (&self.buf_fspec[0], &self.buf_fspec[1], feat_spec);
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
    }

    pub fn enc_pre_gru(
        &mut self,
        feat_erb: &[f32; ERB_BANDS],
        feat_spec: &[f32; DF_BINS * 2],
        h_in: &mut [f32; H512],
    ) {
        self.encode_erb_pyramid(feat_erb);
        self.encode_df_branch(feat_spec);
        let avx = self.use_avx2;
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

    pub fn enc_out_and_dec_in(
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

    pub fn erb_post_gru(&mut self, h_erb1: &[f32; H512], m_out: &mut [f32; ERB_BANDS]) {
        let avx = self.use_avx2;
        let mut eo = [0.0f32; H512];
        grouped_linear(h_erb1, &self.erb_gru_out_w, 16, 32, 32, &mut eo, avx);
        for c in 0..C64 {
            let (w, b) = (self.conv3p_w[c], self.conv3p_b[c]);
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
            let (w, b) = (self.conv2p_w[c], self.conv2p_b[c]);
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
            let (w, b) = (self.conv1p_w[c], self.conv1p_b[c]);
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
            let (w, b) = (self.conv0p_w[c], self.conv0p_b[c]);
            for f in 0..32 {
                let idx = c * 32 + f;
                self.x32[idx] += relu(w.mul_add(self.e0[idx], b));
            }
        }
        self.erb_out_head(m_out);
    }

    fn erb_out_head(&mut self, m_out: &mut [f32; ERB_BANDS]) {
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

    pub fn df_post_gru(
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
