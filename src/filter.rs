//! DeepFilterNet3, mono. Graph contracts follow Rikorose/DeepFilterNet
//! libDF/src/tract.rs (MIT), adapted for tract 0.23 pulsed execution.
use anyhow::{Context, Result, ensure};
use audio_core::{Frame, HOP, pcm};
use clap::ValueEnum;
use df::{Complex32 as C, DFState};
use std::{path::Path, time::Instant};
use tract_onnx::{prelude::*, tract_core::model::TypedSimpleState};
use tract_pulse::{
    internal::ToDim,
    model::{PulsedModel, PulsedModelExt},
};

#[derive(Debug, Default, Clone, Copy, ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Profile {
    #[default]
    Ll,
    Dfn3,
}

impl Profile {
    pub fn delay(self) -> usize {
        match self {
            Self::Ll => HOP,
            Self::Dfn3 => 3 * HOP,
        }
    }
}

fn graph(
    path: &Path,
    inputs: &[(&str, usize, usize)],
    outputs: &[&str],
) -> Result<TypedSimpleState> {
    let mut model = onnx()
        .with_ignore_output_shapes(true)
        .model_for_path(path)?
        .with_input_names(inputs.iter().map(|a| a.0))?
        .with_outputs_by_name(outputs.iter().copied())?;
    let s = model.symbols.sym("S");
    for (i, &(_, channels, width)) in inputs.iter().enumerate() {
        let mut shape = tvec![1.to_dim()];
        if channels != 0 {
            shape.push(channels.to_dim());
        }
        shape.push(s.to_dim());
        shape.push(width.to_dim());
        model.set_input_fact(i, InferenceFact::dt_shape(f32::datum_type(), shape))?;
    }
    model.analyse(true)?;
    let mut typed = model.into_typed()?;
    typed.declutter()?;
    let plan = PulsedModel::new(&typed, s, &1.to_dim())?
        .into_typed()?
        .into_optimized()?
        .into_runnable()?;
    TypedSimpleState::new(&plan)
}

const BINS: usize = HOP + 1;
const LOW: usize = 96;
const TAPS: usize = 5;
const BANDS: usize = 32;
type Spectrum = [C; BINS];

pub struct Filter {
    encoder: TypedSimpleState,
    erb: TypedSimpleState,
    deep: TypedSimpleState,
    fft: DFState,
    mean: [f32; BANDS],
    unit: [f32; LOW],
    history: [Spectrum; TAPS],
    pcm_history: [Frame; TAPS],
    profile: Profile,
    singing: Option<audio_core::singing::HarmonicShield>,
    sst: Option<audio_core::sst::CausalSstAnalyzer>,
    sst_v6: Option<audio_core::sst::SstHarmonicShieldV6>,
    mrtsrc_v7: Option<audio_core::mrtsrc::HarmonicShieldV7>,
    last_singing: audio_core::singing::SingingState,
}

impl Filter {
    pub fn load(assets: &Path, profile: Profile) -> Result<Self> {
        let folder = assets.join(match profile {
            Profile::Ll => "ll",
            Profile::Dfn3 => "dfn3",
        });
        let load = |name: &str, inputs: &[(&str, usize, usize)], outputs: &[&str]| {
            let path = folder.join(name);
            graph(&path, inputs, outputs)
                .with_context(|| format!("Load {} (run tools/setup.ps1)", path.display()))
        };
        Ok(Self {
            encoder: load(
                "enc.onnx",
                &[("feat_erb", 1, 32), ("feat_spec", 2, 96)],
                &["e0", "e1", "e2", "e3", "emb", "c0"],
            )?,
            erb: load(
                "erb_dec.onnx",
                &[
                    ("emb", 0, 512),
                    ("e3", 64, 8),
                    ("e2", 64, 8),
                    ("e1", 64, 16),
                    ("e0", 64, 32),
                ],
                &["m"],
            )?,
            deep: load(
                "df_dec.onnx",
                &[("emb", 0, 512), ("c0", 64, 96)],
                &["coefs"],
            )?,
            fft: DFState::default(),
            mean: std::array::from_fn(|i| -60. - 30. * i as f32 / 31.),
            unit: std::array::from_fn(|i| 0.001 - 0.0009 * i as f32 / 95.),
            history: [[C::default(); BINS]; TAPS],
            pcm_history: [[0.0; HOP]; TAPS],
            profile,
            singing: None,
            sst: None,
            sst_v6: None,
            mrtsrc_v7: None,
            last_singing: audio_core::singing::SingingState {
                sing_prob: 0.0,
                f0_hz: 0.0,
                active_harmonics: 0,
            },
        })
    }

    pub fn set_singing_mode(&mut self, enabled: bool) {
        self.singing = enabled.then(audio_core::singing::HarmonicShield::default);
        self.sst = None;
        self.sst_v6 = None;
        self.mrtsrc_v7 = None;
        self.last_singing = audio_core::singing::SingingState {
            sing_prob: 0.0,
            f0_hz: 0.0,
            active_harmonics: 0,
        };
    }

    pub fn set_singing_sst_mode(&mut self, enabled: bool) {
        self.singing = enabled.then(audio_core::singing::HarmonicShield::default);
        self.sst = enabled.then(audio_core::sst::CausalSstAnalyzer::new);
        self.sst_v6 = None;
        self.mrtsrc_v7 = None;
        self.last_singing = audio_core::singing::SingingState {
            sing_prob: 0.0,
            f0_hz: 0.0,
            active_harmonics: 0,
        };
    }

    pub fn set_singing_v6_mode(&mut self, enabled: bool) {
        self.singing = None;
        self.sst = None;
        self.sst_v6 = enabled.then(audio_core::sst::SstHarmonicShieldV6::default);
        self.mrtsrc_v7 = None;
        self.last_singing = audio_core::singing::SingingState {
            sing_prob: 0.0,
            f0_hz: 0.0,
            active_harmonics: 0,
        };
    }

    pub fn set_singing_v7_mode(&mut self, enabled: bool) {
        self.singing = None;
        self.sst = None;
        self.sst_v6 = None;
        self.mrtsrc_v7 = enabled.then(audio_core::mrtsrc::HarmonicShieldV7::new_vorbis);
        self.last_singing = audio_core::singing::SingingState {
            sing_prob: 0.0,
            f0_hz: 0.0,
            active_harmonics: 0,
        };
    }

    pub fn last_singing_state(&self) -> audio_core::singing::SingingState {
        self.last_singing
    }

    pub fn delay(&self) -> usize {
        self.profile.delay()
    }

    pub fn reset(&mut self) -> Result<()> {
        self.encoder = self.encoder.plan().spawn()?;
        self.deep = self.deep.plan().spawn()?;
        self.erb = self.erb.plan().spawn()?;
        self.fft.reset();
        self.mean = std::array::from_fn(|i| -60. - 30. * i as f32 / 31.);
        self.unit = std::array::from_fn(|i| 0.001 - 0.0009 * i as f32 / 95.);
        self.history.fill([C::default(); BINS]);
        self.pcm_history.fill([0.0; HOP]);
        if let Some(shield) = &mut self.singing {
            shield.reset();
        }
        if let Some(sst) = &mut self.sst {
            sst.reset();
        }
        if let Some(v6) = &mut self.sst_v6 {
            v6.reset();
        }
        if let Some(v7) = &mut self.mrtsrc_v7 {
            v7.reset();
        }
        Ok(())
    }
    pub fn process(&mut self, input: &Frame) -> Result<Frame> {
        self.history.rotate_left(1);
        self.pcm_history.rotate_left(1);
        self.pcm_history[TAPS - 1] = *input;
        let spec = &mut self.history[TAPS - 1];
        self.fft.analysis(input, spec);
        let mut bands = [0.; BANDS];
        df::compute_band_corr(&mut bands, spec, spec, &self.fft.erb);
        bands
            .iter_mut()
            .for_each(|x| *x = 10. * (*x + 1e-10).log10());
        df::band_mean_norm_erb(&mut bands, &mut self.mean, 0.99);
        let mut low = [C::default(); LOW];
        low.copy_from_slice(&spec[..LOW]);
        df::band_unit_norm(&mut low, &mut self.unit, 0.99);
        let mut features = [0.; LOW * 2];
        for (i, x) in low.iter().enumerate() {
            features[i] = x.re;
            features[i + LOW] = x.im;
        }
        let mut encoded = self.encoder.run(tvec![
            Tensor::from_shape(&[1, 1, 1, BANDS], &bands)?.into_tvalue(),
            Tensor::from_shape(&[1, 2, 1, LOW], &features)?.into_tvalue()
        ])?;
        ensure!(encoded.len() == 6, "DFN3 encoder contract");
        let c0 = encoded.pop().unwrap();
        encoded.reverse(); // emb, e3, e2, e1, e0
        let deep = self.deep.run(tvec![encoded[0].clone(), c0])?;
        let masks = self.erb.run(encoded)?;
        let gains = masks[0].to_plain_array_view::<f32>()?;
        let weights = deep[0].to_plain_array_view::<f32>()?;
        ensure!(
            gains.len() == BANDS && weights.len() == LOW * TAPS * 2,
            "DFN3 decoder contract"
        );
        let weights = weights
            .as_slice()
            .context("DF coefficients must be contiguous")?;
        let raw_spec = self.history[TAPS - self.profile.delay() / HOP];
        let mut enhanced = raw_spec;
        let mut offset = 0;
        for (&width, &gain) in self.fft.erb.iter().zip(&gains) {
            for x in &mut enhanced[offset..offset + width] {
                *x *= gain;
            }
            offset += width;
        }
        for (bin, out) in enhanced[..LOW].iter_mut().enumerate() {
            *out = C::default();
            for (tap, prev) in self.history.iter().enumerate() {
                let idx = 2 * (bin * TAPS + tap);
                *out += prev[bin] * C::new(weights[idx], weights[idx + 1]);
            }
        }
        if let Some(v7) = &mut self.mrtsrc_v7 {
            let aligned_hop = &self.pcm_history[TAPS - self.profile.delay() / HOP];
            let raw_pairs: [[f32; 2]; BINS] =
                std::array::from_fn(|i| [raw_spec[i].re, raw_spec[i].im]);
            let mut enh_pairs: [[f32; 2]; BINS] =
                std::array::from_fn(|i| [enhanced[i].re, enhanced[i].im]);
            let auth = v7.process_frame(aligned_hop, &raw_pairs, &mut enh_pairs);
            self.last_singing = audio_core::singing::SingingState {
                sing_prob: auth,
                f0_hz: v7.last_f0_hz(),
                active_harmonics: if auth > 0.02 { 4 } else { 0 },
            };
            for (dst, src) in enhanced.iter_mut().zip(&enh_pairs) {
                *dst = C::new(src[0], src[1]);
            }
        } else if let Some(v6) = &mut self.sst_v6 {
            let aligned_hop = &self.pcm_history[TAPS - self.profile.delay() / HOP];
            let raw_pairs: [[f32; 2]; BINS] =
                std::array::from_fn(|i| [raw_spec[i].re, raw_spec[i].im]);
            let mut enh_pairs: [[f32; 2]; BINS] =
                std::array::from_fn(|i| [enhanced[i].re, enhanced[i].im]);
            self.last_singing = v6.process_frame(aligned_hop, &raw_pairs, &mut enh_pairs);
            for (dst, src) in enhanced.iter_mut().zip(&enh_pairs) {
                *dst = C::new(src[0], src[1]);
            }
        } else if let Some(shield) = &mut self.singing {
            let aligned_hop = &self.pcm_history[TAPS - self.profile.delay() / HOP];
            let sst_stats = self.sst.as_mut().map(|s| s.analyze_hop(aligned_hop));
            let raw_pairs: [[f32; 2]; BINS] =
                std::array::from_fn(|i| [raw_spec[i].re, raw_spec[i].im]);
            let mut enh_pairs: [[f32; 2]; BINS] =
                std::array::from_fn(|i| [enhanced[i].re, enhanced[i].im]);
            self.last_singing = shield.apply_with_sst(&raw_pairs, &mut enh_pairs, sst_stats);
            for (dst, src) in enhanced.iter_mut().zip(&enh_pairs) {
                *dst = C::new(src[0], src[1]);
            }
        }
        enhanced[0].im = 0.;
        enhanced[HOP].im = 0.;
        let mut out = [0.; HOP];
        self.fft.synthesis(&mut enhanced, &mut out);
        ensure!(
            out.iter().all(|x| x.is_finite()),
            "non-finite inference output"
        );
        Ok(out.map(pcm))
    }
}

pub(crate) fn blend(input: &[f32], full: &[f32]) -> Vec<f32> {
    assert_eq!(input.len(), full.len());
    input
        .iter()
        .zip(full)
        .map(|(x, y)| 0.25 * x + 0.75 * y)
        .collect()
}

impl Filter {
    pub fn enhance(&mut self, input: &[f32]) -> Result<(Vec<f32>, Vec<f64>)> {
        let delay = self.profile.delay();
        let mut output = Vec::with_capacity(input.len() + delay + HOP);
        let mut timings = Vec::with_capacity(input.len() / HOP + 4);
        for chunk in input
            .chunks(HOP)
            .chain(std::iter::repeat_n(&[][..], delay / HOP))
        {
            let mut frame = [0.; HOP];
            frame[..chunk.len()].copy_from_slice(chunk);
            let t = Instant::now();
            let y = self.process(&frame)?;
            timings.push(t.elapsed().as_secs_f64() * 1000.);
            output.extend_from_slice(&y);
        }
        Ok((output[delay..delay + input.len()].to_vec(), timings))
    }
}
