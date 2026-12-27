//! Zero-allocation streaming `DFN3-LL` engine combining DeepFilterNet3-LL (Stock or H4 Beta),
//! HarmonicShield (v4.1 / v6 SST / v7 SF-MRTSRC), `TransientGuard v2` + `Strict Non-Speech Gate`,
//! `CP-TSE Voice Lock`, post-synthesis 68 Hz Butterworth HPF, and `-1.0 dBFS` Soft-Knee Limiting.

#![forbid(unsafe_code)]

use std::path::Path;

use audio_core::{
    Frame, HOP, mrtsrc::HarmonicShieldV7, pcm, singing::HarmonicShield, sst::SstHarmonicShieldV6,
};
use df::{Complex32 as C, DFState};

use super::backend::{HopOptions, HopReport};
use super::cough_guard::CoughGuard;
use super::dfn3_conv::{DF_BINS, DF_TAPS, ERB_BANDS};
use super::dfn3_core::Dfn3Core;
use super::voice_chain::VoiceChain;
use super::voice_lock::VoiceLock;
use crate::domain::{ShieldMode, VoiceprintBlob};

const SPEC_BINS: usize = HOP + 1;

pub struct Dfn3Engine {
    core: Box<Dfn3Core>,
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
    voice_lock: VoiceLock,
    voice_chain: VoiceChain,
}

impl Dfn3Engine {
    pub fn load(ll_dir: &Path) -> Result<Box<Self>, String> {
        let core = Dfn3Core::load_dir(ll_dir)?;
        let fft = DFState::default();
        let analysis_scratch = fft.fft_forward.make_scratch_vec();
        let synthesis_scratch = fft.fft_inverse.make_scratch_vec();
        Ok(Box::new(Self {
            core,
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
            voice_lock: VoiceLock::new(),
            voice_chain: VoiceChain::new(),
        }))
    }

    pub fn reset(&mut self) {
        self.core.reset();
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
        self.voice_lock.reset();
        self.voice_chain.reset();
    }

    pub fn set_voiceprint(&mut self, vp: Option<VoiceprintBlob>) {
        self.voice_lock.set_voiceprint(vp);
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
        let (gains, weights, _) = self.core.step(&bands, &feat_spec);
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

    pub fn process_hop_with_report(
        &mut self,
        input: &Frame,
        mode: ShieldMode,
        mix: f32,
        att_lim_db: f32,
        cough_guard: bool,
    ) -> HopReport {
        self.process_hop_opts(
            input,
            HopOptions {
                mode,
                mix,
                att_lim_db,
                cough_guard,
                strict_gate: false,
                voice_lock: false,
                ext_voice_sim: None,
            },
        )
    }

    /// Extended zero-allocation hop processor returning denoised audio + real-time telemetry.
    pub fn process_hop_opts(&mut self, input: &Frame, opts: HopOptions) -> HopReport {
        let mix_c = opts.mix.clamp(0.0, 1.0);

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

        self.apply_shield(opts.mode, input, &raw_spec, &mut enhanced);
        let cough_active = self.apply_att_and_guard(input, &raw_spec, &mut enhanced, opts, mix_c);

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

        let suspend_vl = matches!(opts.mode, ShieldMode::SingingV6 | ShieldMode::SingingV7);
        let voice_lock_active = self.voice_lock.process_hop(
            input,
            &raw_spec,
            &mut out,
            opts.voice_lock && mix_c > 0.01,
            suspend_vl,
            opts.ext_voice_sim,
        );

        let (mut e_in, mut e_out) = (0.0f32, 0.0f32);
        for (&x, &y) in input.iter().zip(&out) {
            e_in += x * x;
            e_out += y * y;
        }
        let gr_db = if e_in > 1e-8 && mix_c > 0.01 {
            (10.0 * ((e_in + 1e-12) / (e_out + 1e-12)).log10()).clamp(0.0, 48.0)
        } else {
            0.0
        };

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
            voice_lock_active,
        }
    }

    fn apply_att_and_guard(
        &mut self,
        input: &Frame,
        raw_spec: &[C; SPEC_BINS],
        enhanced: &mut [C; SPEC_BINS],
        opts: HopOptions,
        mix_c: f32,
    ) -> bool {
        let att_alpha = if opts.att_lim_db >= 99.5 {
            0.0
        } else {
            10.0f32.powf(-opts.att_lim_db.clamp(6.0, 100.0) / 20.0)
        };
        if att_alpha > 1e-6 {
            let wet = 1.0 - att_alpha;
            for (e, r) in enhanced.iter_mut().zip(raw_spec) {
                *e = C::new(wet * e.re + att_alpha * r.re, wet * e.im + att_alpha * r.im);
            }
        }
        let allow_guard = opts.mode != ShieldMode::SingingV7;
        let eff_strict =
            opts.strict_gate && !matches!(opts.mode, ShieldMode::SingingV6 | ShieldMode::SingingV7);
        let cough_active = if allow_guard && (opts.cough_guard || eff_strict) && mix_c > 0.01 {
            self.cough_guard
                .process_frame_with_raw(input, raw_spec, enhanced, eff_strict)
                .1
        } else {
            false
        };
        let bypass_dry = 1.0 - mix_c;
        if bypass_dry > 1e-6 {
            for (e, r) in enhanced.iter_mut().zip(raw_spec) {
                *e = C::new(
                    mix_c * e.re + bypass_dry * r.re,
                    mix_c * e.im + bypass_dry * r.im,
                );
            }
        }
        cough_active
    }
}
