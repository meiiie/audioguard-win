//! Reusable zero-allocation `DFN3-LL` neural core (AVX2+FMA `ConvPart` + 6x `PackedGru512`).
//!
//! Shared identically by Stock `DFN3-LL`, `P41_H4 Beta`, and both branches (`stock` + `priv`)
//! of pure-Rust `P47_C1` / `P47_B1` without any duplicated tensor logic.

#![forbid(unsafe_code)]

use std::path::Path;

use super::dfn3_conv::{ConvPart, DF_BINS, DF_TAPS, ERB_BANDS, PackedGru512};
use super::kernels::{G3H_HALF, H256, H512, gru_update_half};
use super::onnx_pb::load_onnx_f32_map;

pub struct Dfn3Core {
    conv: Box<ConvPart>,
    grus: Box<[PackedGru512; 6]>,
    h: [[f32; H512]; 6],
}

impl Dfn3Core {
    pub fn load_files(
        enc_path: &Path,
        erb_path: &Path,
        df_path: &Path,
    ) -> Result<Box<Self>, String> {
        let te = load_onnx_f32_map(enc_path)?;
        let tb = load_onnx_f32_map(erb_path)?;
        let td = load_onnx_f32_map(df_path)?;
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
        Ok(Box::new(Self {
            conv,
            grus,
            h: [[0.0; H512]; 6],
        }))
    }

    pub fn load_dir(ll_dir: &Path) -> Result<Box<Self>, String> {
        Self::load_files(
            &ll_dir.join("enc.onnx"),
            &ll_dir.join("erb_dec.onnx"),
            &ll_dir.join("df_dec.onnx"),
        )
    }

    pub fn reset(&mut self) {
        self.conv.reset();
        self.h = [[0.0; H512]; 6];
    }

    fn step_gru(&mut self, idx: usize, x: &[f32; H512]) {
        let f16c = self.conv.use_f16c;
        let h_prev = self.h[idx];
        let mut wx = [0.0f32; G3H_HALF];
        let mut rh = [0.0f32; G3H_HALF];
        for half in 0..2usize {
            self.grus[idx].gemv1_half(false, half, x, &mut wx, f16c);
            self.grus[idx].gemv1_half(true, half, &h_prev, &mut rh, f16c);
            let off = half * H256;
            gru_update_half(
                &wx,
                &rh,
                &h_prev[off..off + H256],
                &mut self.h[idx][off..off + H256],
            );
        }
    }

    /// Run one streaming hop and return `(erb_gains[32], df_weights[96*5*2], emb[512])`.
    pub fn step(
        &mut self,
        bands: &[f32; ERB_BANDS],
        feat_spec: &[f32; DF_BINS * 2],
    ) -> ([f32; ERB_BANDS], [f32; DF_BINS * DF_TAPS * 2], [f32; H512]) {
        let mut h_in = [0.0f32; H512];
        self.conv.enc_pre_gru(bands, feat_spec, &mut h_in);
        self.step_gru(0, &h_in);
        let h_enc = self.h[0];
        let (mut emb, mut eh, mut dh) = ([0.0f32; H512], [0.0f32; H512], [0.0f32; H512]);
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
        (gains, weights, emb)
    }
}
