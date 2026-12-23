//! Zero-allocation streaming `DFN3-LL` engine combining DeepFilterNet3-LL,
//! HarmonicShield (v4.1 / v6 SST / v7 SF-MRTSRC), `TransientGuard v2`, post-synthesis
//! 68 Hz 4th-order Butterworth HPF, and `-1.0 dBFS` Soft-Knee True-Peak Limiting.

#![forbid(unsafe_code)]

use std::path::Path;

use audio_core::{
    Frame, HOP, mrtsrc::HarmonicShieldV7, pcm, singing::HarmonicShield, sst::SstHarmonicShieldV6,
};
use df::{Complex32 as C, DFState};

use super::cough_guard::CoughGuard;
use super::dfn3_conv::{ConvPart, DF_BINS, DF_TAPS, ERB_BANDS, PackedGru512};
use super::kernels::{G3H_HALF, H256, H512, gru_update_half};
use super::onnx_pb::load_onnx_f32_map;
use super::voice_chain::VoiceChain;
use crate::domain::ShieldMode;

const SPEC_BINS: usize = HOP + 1;

#[derive(Debug, Clone, Copy)]
pub struct HopReport {
    pub frame: Frame,
    pub gr_db: f32,
    pub cough_active: bool,
    pub limiter_active: bool,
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
    voice_chain: VoiceChain,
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
            voice_chain: VoiceChain::new(),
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
        self.voice_chain.reset();
    }

    fn analysis_zero_alloc(
        fft: &DFState,
        mem: &mut [f32; HOP],
        scratch: &mut [C],
        input: &Frame,
        spec: &mut [C; SPEC_BINS],
    ) {
        let mut buf = [0.0f32; HOP * 2];
        for i in 0..HOP {
            buf[i] = mem[i] * fft.window[i];
            buf[HOP + i] = input[i] * fft.window[HOP + i];
        }
        *mem = *input;
        let _ = fft
            .fft_forward
            .process_with_scratch(&mut buf, spec, scratch);
        let norm = fft.wnorm;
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

    fn run_dfn3_network(&mut self) -> ([f32; ERB_BANDS], [f32; DF_BINS * DF_TAPS * 2]) {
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
        (gains, weights)
    }

    fn apply_shield(
        &mut self,
        mode: ShieldMode,
        cond_input: &Frame,
        raw_spec: &[C; SPEC_BINS],
        enhanced: &mut [C; SPEC_BINS],
    ) {
        if mode == ShieldMode::Speech {
            return;
        }
        let raw_pairs: [[f32; 2]; SPEC_BINS] =
            std::array::from_fn(|i| [raw_spec[i].re, raw_spec[i].im]);
        let mut enh_pairs: [[f32; 2]; SPEC_BINS] =
            std::array::from_fn(|i| [enhanced[i].re, enhanced[i].im]);
        match mode {
            ShieldMode::Speech => {}
            ShieldMode::Universal => {
                let _ = self
                    .shield_v4
                    .apply_with_sst(&raw_pairs, &mut enh_pairs, None);
            }
            ShieldMode::SingingV6 => {
                let _ = self
                    .shield_v6
                    .process_frame(cond_input, &raw_pairs, &mut enh_pairs);
            }
            ShieldMode::SingingV7 => {
                let _ = self
                    .shield_v7
                    .process_frame(cond_input, &raw_pairs, &mut enh_pairs);
            }
        }
        for (dst, src) in enhanced.iter_mut().zip(&enh_pairs) {
            *dst = C::new(src[0], src[1]);
        }
    }

    pub fn process_hop(
        &mut self,
        input: &Frame,
        mode: ShieldMode,
        mix: f32,
        att_lim_db: f32,
    ) -> Frame {
        self.process_hop_with_report(input, mode, mix, att_lim_db, false)
            .frame
    }

    pub fn process_hop_ext(
        &mut self,
        input: &Frame,
        mode: ShieldMode,
        mix: f32,
        att_lim_db: f32,
        cough_guard: bool,
    ) -> Frame {
        self.process_hop_with_report(input, mode, mix, att_lim_db, cough_guard)
            .frame
    }

    /// Extended zero-allocation hop processor returning denoised audio + real-time telemetry.
    pub fn process_hop_with_report(
        &mut self,
        input: &Frame,
        mode: ShieldMode,
        mix: f32,
        att_lim_db: f32,
        cough_guard: bool,
    ) -> HopReport {
        let mix_c = mix.clamp(0.0, 1.0);

        // Feed unmodified full-band audio to DFN3-LL so ERB band 0 and low-bin unit norm match training.
        self.history.rotate_left(1);
        let mut cur_spec = [C::default(); SPEC_BINS];
        Self::analysis_zero_alloc(
            &self.fft,
            &mut self.analysis_mem,
            &mut self.analysis_scratch,
            input,
            &mut cur_spec,
        );
        self.history[DF_TAPS - 1] = cur_spec;

        let (gains, weights) = self.run_dfn3_network();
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

        self.apply_shield(mode, input, &raw_spec, &mut enhanced);
        let cough_active = if cough_guard && mix_c > 0.01 {
            self.cough_guard.process_frame(input, &mut enhanced).1
        } else {
            false
        };

        let att_alpha = if att_lim_db >= 99.5 {
            0.0
        } else {
            10.0f32.powf(-att_lim_db.clamp(6.0, 100.0) / 20.0)
        };
        let dry_alpha = (1.0 - mix_c) + mix_c * att_alpha;
        if dry_alpha > 1e-6 {
            let wet = 1.0 - dry_alpha;
            for (e, r) in enhanced.iter_mut().zip(&raw_spec) {
                *e = C::new(wet * e.re + dry_alpha * r.re, wet * e.im + dry_alpha * r.im);
            }
        }

        let mut e_in = 0.0f32;
        let mut e_out = 0.0f32;
        for (r, e) in raw_spec.iter().zip(&enhanced) {
            e_in += r.re * r.re + r.im * r.im;
            e_out += e.re * e.re + e.im * e.im;
        }
        let gr_db = if e_in > 1e-8 && mix_c > 0.01 {
            (10.0 * ((e_in + 1e-12) / (e_out + 1e-12)).log10()).clamp(0.0, 48.0)
        } else {
            0.0
        };

        enhanced[0].im = 0.0;
        enhanced[HOP].im = 0.0;
        let mut out = [0.0f32; HOP];
        self.synthesis_zero_alloc(&mut enhanced, &mut out);

        // Post-synthesis 68 Hz 4th-order Butterworth HPF (always warm for click-free bypass toggle).
        let hpf_out = self.voice_chain.filter_hpf(&out);
        if mix_c >= 0.999 {
            out = hpf_out;
        } else if mix_c > 0.001 {
            let dry = 1.0 - mix_c;
            for (dst, &hf) in out.iter_mut().zip(&hpf_out) {
                *dst = *dst * dry + hf * mix_c;
            }
        }

        let limiter_active = if mix_c > 0.01 {
            VoiceChain::soft_limit_frame(&mut out)
        } else {
            false
        };
        HopReport {
            frame: out.map(pcm),
            gr_db,
            cough_active,
            limiter_active,
        }
    }
}
