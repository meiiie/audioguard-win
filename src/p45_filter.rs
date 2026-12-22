//! Phase 45 Integrated Single-Thread Streaming Engine (`P45-00..P45-11`) & Stage D Benchmark.
//!
//! Executes the complete causal hop loop (`0.000 ms` added lookahead) on one inference thread:
//! 1. Vorbis STFT analysis (`DFState`, 48 kHz, 960 FFT, 480 hop)
//! 2. Zero-alloc 168-dim acoustic features (`audio_core::p44::P44AcousticExtractor`)
//! 3. Frozen stock `DFN3-LL Base` (`assets/ll/{enc,erb_dec,df_dec}.onnx`) via `tract-pulse`,
//!    exposing `/emb_gru/Squeeze_output_0` (`h_erb0`) & `/df_gru/gru/Squeeze_1_output_0` (`h_df1`)
//!    in shared-prefix mode (`P45-00/01`) without altering `assets/ll` or Base outputs (`<= 1e-6`).
//! 4. Folded pure-ops single-step `p45_ctrl.onnx`, `p45_v_erb.onnx`, `p45_v_df.onnx` via `tract-onnx`
//!    (ZERO LoRA runtime overhead, ZERO ONNX `GRU` op).
//! 5. Exact clean identity `d = H(z_d)` + calibrated 3-way simplex `(w_B, w_V, w_M)` + synthesis.

use anyhow::{Context, Result, ensure};
use audio_core::{
    Frame, HOP,
    p44::{
        P44_ACOUSTIC_DIM, P44_BINS, P44_DF, P44_ERB, P44_TAPS, P44AcousticExtractor, P44ForceMode,
        P44RouteWeights,
    },
    p45::{P45Thresholds, p45_route_and_mix_hop},
    pcm,
};
use df::{Complex32 as C, DFState};
use std::{fs, path::Path, time::Instant};
use tract_onnx::{prelude::*, tract_core::model::TypedSimpleState};
use tract_pulse::{
    internal::ToDim,
    model::{PulsedModel, PulsedModelExt},
};

use crate::{
    filter::{Filter, Profile},
    wav,
};

type Spectrum = [C; P44_BINS];

fn load_pulsed(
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

fn load_step_model(path: &Path) -> Result<(TypedSimpleState, Vec<String>)> {
    let inf = onnx()
        .model_for_path(path)
        .with_context(|| format!("Load Phase 45 step ONNX {}", path.display()))?;
    let typed = inf.into_typed()?.into_decluttered()?;
    let mut names = Vec::with_capacity(typed.input_outlets()?.len());
    for &outlet in typed.input_outlets()? {
        names.push(typed.node(outlet.node).name.clone());
    }
    let plan = typed.into_optimized()?.into_runnable()?;
    Ok((TypedSimpleState::new(&plan)?, names))
}

#[derive(Debug, Clone, Copy, Default)]
pub struct P45HopBreakdown {
    pub enc_ms: f64,
    pub base_erb_ms: f64,
    pub base_df_ms: f64,
    pub ctrl_ms: f64,
    pub v_erb_ms: f64,
    pub v_df_ms: f64,
    pub dsp_ms: f64,
    pub total_ms: f64,
}

pub struct P45Filter {
    arm: String,
    private_early: bool,
    thresholds: P45Thresholds,
    enable_mute: bool,
    encoder: TypedSimpleState,
    erb: TypedSimpleState,
    deep: TypedSimpleState,
    ctrl: TypedSimpleState,
    ctrl_inputs: Vec<String>,
    v_erb: TypedSimpleState,
    v_erb_inputs: Vec<String>,
    v_df: TypedSimpleState,
    v_df_inputs: Vec<String>,
    fft: DFState,
    mean: [f32; P44_ERB],
    unit: [f32; P44_DF],
    history: [Spectrum; P44_TAPS],
    spec_pairs: [[[f32; 2]; P44_BINS]; P44_TAPS],
    ac_ext: P44AcousticExtractor,
    ac_buf: [f32; P44_ACOUSTIC_DIM],
    // Recurrent & causal conv states
    h_adp: TValue,
    h_gate: TValue,
    h_rt: TValue,
    he0: TValue,
    he1: TValue,
    s_ct3: TValue,
    s_c0_e: TValue,
    hd0: TValue,
    hd1: TValue,
    hd2: TValue,
    s_c0_d: TValue,
}

impl P45Filter {
    pub fn load(assets_dir: &Path, bundle_dir: &Path, enable_mute: bool) -> Result<Self> {
        let meta_path = bundle_dir.join("p45_meta.json");
        let meta_raw = fs::read_to_string(&meta_path)
            .with_context(|| format!("Read {}", meta_path.display()))?;
        let meta: serde_json::Value = serde_json::from_str(&meta_raw)?;
        let arm = meta["arm"].as_str().unwrap_or("unknown").to_string();
        let private_early = meta["private_early"].as_bool().unwrap_or(false);
        let t_obj = &meta["thresholds"];
        let thresholds = P45Thresholds {
            temperature: t_obj["temperature"].as_f64().unwrap_or(1.0) as f32,
            l_v: t_obj["l_v"].as_f64().unwrap_or(0.60) as f32,
            h_v: t_obj["h_v"].as_f64().unwrap_or(0.88) as f32,
            l_m: t_obj["l_m"].as_f64().unwrap_or(0.72) as f32,
            h_m: t_obj["h_m"].as_f64().unwrap_or(0.94) as f32,
        };

        let folder = assets_dir.join("ll");
        let load = |name: &str, inputs: &[(&str, usize, usize)], outputs: &[&str]| {
            let path = folder.join(name);
            load_pulsed(&path, inputs, outputs)
                .with_context(|| format!("Load {} (run tools/setup.ps1)", path.display()))
        };
        let encoder = load(
            "enc.onnx",
            &[("feat_erb", 1, 32), ("feat_spec", 2, 96)],
            &["e0", "e1", "e2", "e3", "emb", "c0"],
        )?;
        let erb_outs: &[&str] = if private_early {
            &["m"]
        } else {
            &["m", "/emb_gru/Squeeze_output_0"]
        };
        let df_outs: &[&str] = if private_early {
            &["coefs"]
        } else {
            &["coefs", "/df_gru/gru/Squeeze_1_output_0"]
        };
        let erb = load(
            "erb_dec.onnx",
            &[
                ("emb", 0, 512),
                ("e3", 64, 8),
                ("e2", 64, 8),
                ("e1", 64, 16),
                ("e0", 64, 32),
            ],
            erb_outs,
        )?;
        let deep = load("df_dec.onnx", &[("emb", 0, 512), ("c0", 64, 96)], df_outs)?;

        let (ctrl, ctrl_inputs) = load_step_model(&bundle_dir.join("p45_ctrl.onnx"))?;
        let (v_erb, v_erb_inputs) = load_step_model(&bundle_dir.join("p45_v_erb.onnx"))?;
        let (v_df, v_df_inputs) = load_step_model(&bundle_dir.join("p45_v_df.onnx"))?;

        Ok(Self {
            arm,
            private_early,
            thresholds,
            enable_mute,
            encoder,
            erb,
            deep,
            ctrl,
            ctrl_inputs,
            v_erb,
            v_erb_inputs,
            v_df,
            v_df_inputs,
            fft: DFState::default(),
            mean: std::array::from_fn(|i| -60. - 30. * i as f32 / 31.),
            unit: std::array::from_fn(|i| 0.001 - 0.0009 * i as f32 / 95.),
            history: [[C::default(); P44_BINS]; P44_TAPS],
            spec_pairs: [[[0.0; 2]; P44_BINS]; P44_TAPS],
            ac_ext: P44AcousticExtractor::new(),
            ac_buf: [0.0; P44_ACOUSTIC_DIM],
            h_adp: Tensor::zero::<f32>(&[1, 1, 64])?.into_tvalue(),
            h_gate: Tensor::zero::<f32>(&[1, 1, 64])?.into_tvalue(),
            h_rt: Tensor::zero::<f32>(&[1, 1, 96])?.into_tvalue(),
            he0: Tensor::zero::<f32>(&[1, 1, 512])?.into_tvalue(),
            he1: Tensor::zero::<f32>(&[1, 1, 512])?.into_tvalue(),
            s_ct3: Tensor::zero::<f32>(&[1, 64, 1, 8])?.into_tvalue(),
            s_c0_e: Tensor::zero::<f32>(&[1, 64, 1, 32])?.into_tvalue(),
            hd0: Tensor::zero::<f32>(&[1, 1, 512])?.into_tvalue(),
            hd1: Tensor::zero::<f32>(&[1, 1, 512])?.into_tvalue(),
            hd2: Tensor::zero::<f32>(&[1, 1, 512])?.into_tvalue(),
            s_c0_d: Tensor::zero::<f32>(&[1, 64, 4, 96])?.into_tvalue(),
        })
    }

    pub fn reset(&mut self) -> Result<()> {
        self.encoder = self.encoder.plan().spawn()?;
        self.erb = self.erb.plan().spawn()?;
        self.deep = self.deep.plan().spawn()?;
        self.fft.reset();
        self.mean = std::array::from_fn(|i| -60. - 30. * i as f32 / 31.);
        self.unit = std::array::from_fn(|i| 0.001 - 0.0009 * i as f32 / 95.);
        self.history.fill([C::default(); P44_BINS]);
        self.spec_pairs.fill([[0.0; 2]; P44_BINS]);
        self.ac_ext.reset();
        self.h_adp = Tensor::zero::<f32>(&[1, 1, 64])?.into_tvalue();
        self.h_gate = Tensor::zero::<f32>(&[1, 1, 64])?.into_tvalue();
        self.h_rt = Tensor::zero::<f32>(&[1, 1, 96])?.into_tvalue();
        self.he0 = Tensor::zero::<f32>(&[1, 1, 512])?.into_tvalue();
        self.he1 = Tensor::zero::<f32>(&[1, 1, 512])?.into_tvalue();
        self.s_ct3 = Tensor::zero::<f32>(&[1, 64, 1, 8])?.into_tvalue();
        self.s_c0_e = Tensor::zero::<f32>(&[1, 64, 1, 32])?.into_tvalue();
        self.hd0 = Tensor::zero::<f32>(&[1, 1, 512])?.into_tvalue();
        self.hd1 = Tensor::zero::<f32>(&[1, 1, 512])?.into_tvalue();
        self.hd2 = Tensor::zero::<f32>(&[1, 1, 512])?.into_tvalue();
        self.s_c0_d = Tensor::zero::<f32>(&[1, 64, 4, 96])?.into_tvalue();
        Ok(())
    }

    pub fn process_hop(
        &mut self,
        input: &Frame,
        force_mode: P44ForceMode,
    ) -> Result<(Frame, P44RouteWeights, P45HopBreakdown)> {
        let t_total = Instant::now();
        let t_dsp0 = Instant::now();
        self.history.rotate_left(1);
        self.spec_pairs.rotate_left(1);
        let spec = &mut self.history[P44_TAPS - 1];
        self.fft.analysis(input, spec);
        let cur_pairs = &mut self.spec_pairs[P44_TAPS - 1];
        for (dst, &src) in cur_pairs.iter_mut().zip(spec.iter()) {
            *dst = [src.re, src.im];
        }
        self.ac_ext.extract_hop(
            input,
            &self.spec_pairs[P44_TAPS - 1],
            &self.fft.erb,
            &mut self.ac_buf,
        );

        let mut bands = [0.; P44_ERB];
        df::compute_band_corr(&mut bands, spec, spec, &self.fft.erb);
        bands
            .iter_mut()
            .for_each(|x| *x = 10. * (*x + 1e-10).log10());
        df::band_mean_norm_erb(&mut bands, &mut self.mean, 0.99);
        let mut low = [C::default(); P44_DF];
        low.copy_from_slice(&spec[..P44_DF]);
        df::band_unit_norm(&mut low, &mut self.unit, 0.99);
        let mut feat_spec = [0.; P44_DF * 2];
        for (i, x) in low.iter().enumerate() {
            feat_spec[i] = x.re;
            feat_spec[i + P44_DF] = x.im;
        }
        let dsp_pre_ms = t_dsp0.elapsed().as_secs_f64() * 1000.0;

        // 1. Frozen stock encoder
        let t_enc = Instant::now();
        let enc_out = self.encoder.run(tvec![
            Tensor::from_shape(&[1, 1, 1, P44_ERB], &bands)?.into_tvalue(),
            Tensor::from_shape(&[1, 2, 1, P44_DF], &feat_spec)?.into_tvalue(),
        ])?;
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
        ensure!(enc_out.len() == 6, "DFN3 encoder contract");
        let e0 = enc_out[0].clone();
        let e1 = enc_out[1].clone();
        let e2 = enc_out[2].clone();
        let e3 = enc_out[3].clone();
        let emb = enc_out[4].clone();
        let c0 = enc_out[5].clone();

        // 2. Frozen stock Base decoders (exposing h_erb0 & h_df1 in shared-prefix mode)
        let t_berb = Instant::now();
        let erb_out = self.erb.run(tvec![
            emb.clone(),
            e3.clone(),
            e2.clone(),
            e1.clone(),
            e0.clone(),
        ])?;
        let base_erb_ms = t_berb.elapsed().as_secs_f64() * 1000.0;

        let t_bdf = Instant::now();
        let deep_out = self.deep.run(tvec![emb.clone(), c0.clone()])?;
        let base_df_ms = t_bdf.elapsed().as_secs_f64() * 1000.0;

        let m0_fixed: [f32; P44_ERB] = erb_out[0]
            .to_plain_array_view::<f32>()?
            .as_slice()
            .context("m0 contiguous")?
            .try_into()?;
        let c0_fixed: [f32; P44_DF * P44_TAPS * 2] = deep_out[0]
            .to_plain_array_view::<f32>()?
            .as_slice()
            .context("c0 contiguous")?
            .try_into()?;

        // 3. Phase 45 Controller (Adapter + CleanGate + Router)
        let t_ctrl = Instant::now();
        let ac_t = Tensor::from_shape(&[1, 1, P44_ACOUSTIC_DIM], &self.ac_buf)?.into_tvalue();
        let mut c_in = TVec::with_capacity(self.ctrl_inputs.len());
        for name in &self.ctrl_inputs {
            c_in.push(match name.as_str() {
                "emb" => emb.clone(),
                "ac_feats" => ac_t.clone(),
                "h_adp_in" => self.h_adp.clone(),
                "h_gate_in" => self.h_gate.clone(),
                "h_rt_in" => self.h_rt.clone(),
                other => anyhow::bail!("Unknown p45_ctrl input: {other}"),
            });
        }
        let mut c_out = self.ctrl.run(c_in)?;
        let ctrl_ms = t_ctrl.elapsed().as_secs_f64() * 1000.0;
        ensure!(c_out.len() == 6, "p45_ctrl output contract");
        self.h_rt = c_out.pop().unwrap();
        self.h_gate = c_out.pop().unwrap();
        self.h_adp = c_out.pop().unwrap();
        let zr_t = c_out.pop().unwrap();
        let zd_t = c_out.pop().unwrap();
        let adp_res = c_out.pop().unwrap();

        let z_d = zd_t.to_plain_array_view::<f32>()?.as_slice().unwrap()[0];
        let z_route: [f32; 3] = zr_t
            .to_plain_array_view::<f32>()?
            .as_slice()
            .unwrap()
            .try_into()?;

        // 4. Phase 45 Folded Vocal ERB Decoder
        let t_verb = Instant::now();
        let erb_main = if self.private_early {
            emb.clone()
        } else {
            erb_out[1].clone()
        };
        let mut ve_in = TVec::with_capacity(self.v_erb_inputs.len());
        for name in &self.v_erb_inputs {
            ve_in.push(match name.as_str() {
                "in_main" => erb_main.clone(),
                "adp_res" => adp_res.clone(),
                "e3" => e3.clone(),
                "e2" => e2.clone(),
                "e1" => e1.clone(),
                "e0" => e0.clone(),
                "h_g0_in" => self.he0.clone(),
                "h_g1_in" => self.he1.clone(),
                "s_ct3_in" => self.s_ct3.clone(),
                "s_c0_in" => self.s_c0_e.clone(),
                other => anyhow::bail!("Unknown p45_v_erb input: {other}"),
            });
        }
        let mut ve_out = self.v_erb.run(ve_in)?;
        let v_erb_ms = t_verb.elapsed().as_secs_f64() * 1000.0;
        self.s_c0_e = ve_out.pop().unwrap();
        self.s_ct3 = ve_out.pop().unwrap();
        self.he1 = ve_out.pop().unwrap();
        if self.private_early {
            self.he0 = ve_out.pop().unwrap();
        }
        let mv_t = ve_out.pop().unwrap();
        let m_v: [f32; P44_ERB] = mv_t
            .to_plain_array_view::<f32>()?
            .as_slice()
            .context("m_v contiguous")?
            .try_into()?;

        // 5. Phase 45 Folded Vocal DF Decoder
        let t_vdf = Instant::now();
        let df_main = if self.private_early {
            emb.clone()
        } else {
            deep_out[1].clone()
        };
        let mut vd_in = TVec::with_capacity(self.v_df_inputs.len());
        for name in &self.v_df_inputs {
            vd_in.push(match name.as_str() {
                "in_main" => df_main.clone(),
                "emb" => emb.clone(),
                "adp_res" => adp_res.clone(),
                "c0" => c0.clone(),
                "h_g0_in" => self.hd0.clone(),
                "h_g1_in" => self.hd1.clone(),
                "h_g2_in" => self.hd2.clone(),
                "s_c0_in" => self.s_c0_d.clone(),
                other => anyhow::bail!("Unknown p45_v_df input: {other}"),
            });
        }
        let mut vd_out = self.v_df.run(vd_in)?;
        let v_df_ms = t_vdf.elapsed().as_secs_f64() * 1000.0;
        self.s_c0_d = vd_out.pop().unwrap();
        self.hd2 = vd_out.pop().unwrap();
        if self.private_early {
            self.hd1 = vd_out.pop().unwrap();
            self.hd0 = vd_out.pop().unwrap();
        }
        let cv_t = vd_out.pop().unwrap();
        let c_v: [f32; P44_DF * P44_TAPS * 2] = cv_t
            .to_plain_array_view::<f32>()?
            .as_slice()
            .context("c_v contiguous")?
            .try_into()?;

        // 6. Clean Identity + Calibrated 3-Way Simplex Mix + Vorbis OLA Synthesis
        let t_dsp1 = Instant::now();
        let mut m_mix = [0.0f32; P44_ERB];
        let mut c_mix = [0.0f32; P44_DF * P44_TAPS * 2];
        let rw = p45_route_and_mix_hop(
            &m0_fixed,
            &c0_fixed,
            &m_v,
            &c_v,
            z_d,
            &z_route,
            &self.thresholds,
            self.enable_mute,
            force_mode,
            &mut m_mix,
            &mut c_mix,
        );

        let mut enhanced = self.history[P44_TAPS - 1];
        let mut offset = 0usize;
        for (&width, &gain) in self.fft.erb.iter().zip(&m_mix) {
            for x in &mut enhanced[offset..offset + width] {
                *x *= gain;
            }
            offset += width;
        }
        for (bin, out) in enhanced[..P44_DF].iter_mut().enumerate() {
            *out = C::default();
            for (tap, prev) in self.history.iter().enumerate() {
                let idx = 2 * (bin * P44_TAPS + tap);
                *out += prev[bin] * C::new(c_mix[idx], c_mix[idx + 1]);
            }
        }
        let mut out_frame = [0.0f32; HOP];
        self.fft.synthesis(&mut enhanced, &mut out_frame);
        for x in &mut out_frame {
            *x = pcm(*x);
        }
        let dsp_post_ms = t_dsp1.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        Ok((
            out_frame,
            rw,
            P45HopBreakdown {
                enc_ms,
                base_erb_ms,
                base_df_ms,
                ctrl_ms,
                v_erb_ms,
                v_df_ms,
                dsp_ms: dsp_pre_ms + dsp_post_ms,
                total_ms,
            },
        ))
    }
}

fn percentile_ms(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn r3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

pub fn run_stage_d_bench(
    assets_dir: &Path,
    bundle_dir: &Path,
    runs: usize,
    hops: usize,
    enable_mute: bool,
    wav_in: Option<&Path>,
    wav_out: Option<&Path>,
) -> Result<serde_json::Value> {
    let mut p45 = P45Filter::load(assets_dir, bundle_dir, enable_mute)?;
    if let (Some(in_p), Some(out_p)) = (wav_in, wav_out) {
        let samples = wav::read(in_p, 48_000, 60)?;
        let n = samples.len();
        let n_hops = n.div_ceil(HOP);
        let mut rendered = Vec::with_capacity((n_hops + 1) * HOP);
        for h in 0..=n_hops {
            let mut fr = [0.0f32; HOP];
            let start = h * HOP;
            if start < n {
                let take = (n - start).min(HOP);
                fr[..take].copy_from_slice(&samples[start..start + take]);
            }
            let (y, _, _) = p45.process_hop(&fr, P44ForceMode::Auto)?;
            rendered.extend_from_slice(&y);
        }
        let aligned = &rendered[HOP..HOP + n];
        wav::write_f32_at_rate(out_p, 48_000, aligned)?;
        if runs == 0 || hops == 0 {
            return Ok(serde_json::json!({
                "arm": p45.arm,
                "private_early": p45.private_early,
                "wav_in": in_p.display().to_string(),
                "wav_out": out_p.display().to_string(),
                "samples": n,
            }));
        }
        p45.reset()?;
    }

    let mut base = Filter::load(assets_dir, Profile::Ll)?;
    let mut probe_frames: Vec<Frame> = Vec::with_capacity(40);
    for h in 0..40usize {
        probe_frames.push(std::array::from_fn(|i| {
            let t = (h * HOP + i) as f32 / 48_000.0;
            0.18 * (std::f32::consts::TAU * 220.0 * t).sin()
                + 0.09 * (std::f32::consts::TAU * 440.0 * t).sin()
                + 0.04 * (std::f32::consts::TAU * 1350.0 * t).sin()
        }));
    }

    // 1. Exact functional verification: Forced Base, Clean Identity, Mute, Transitions
    let mut forced_base_max_err = 0.0f32;
    for fr in &probe_frames {
        let yb = base.process(fr)?;
        let (yp, _, _) = p45.process_hop(fr, P44ForceMode::Base)?;
        for (&a, &b) in yb.iter().zip(&yp) {
            forced_base_max_err = forced_base_max_err.max((a - b).abs());
        }
    }

    p45.reset()?;
    let mut clean_id_max_err = 0.0f32;
    for (h, fr) in probe_frames.iter().enumerate() {
        let (yp, _, _) = p45.process_hop(fr, P44ForceMode::CleanIdentity)?;
        if h >= 2 {
            let prev = &probe_frames[h - 1];
            for (&a, &b) in prev.iter().zip(&yp) {
                clean_id_max_err = clean_id_max_err.max((a - b).abs());
            }
        }
    }

    p45.reset()?;
    let mut mute_max_abs = 0.0f32;
    for fr in &probe_frames {
        let (yp, _, _) = p45.process_hop(fr, P44ForceMode::Mute)?;
        for &v in &yp {
            mute_max_abs = mute_max_abs.max(v.abs());
        }
    }

    p45.reset()?;
    let mut trans_ok = true;
    for (h, fr) in probe_frames.iter().enumerate() {
        let mode = match (h / 5) % 4 {
            0 => P44ForceMode::Base,
            1 => P44ForceMode::VocalExpert,
            2 => P44ForceMode::Mute,
            _ => P44ForceMode::Auto,
        };
        let (yp, _, _) = p45.process_hop(fr, mode)?;
        if !yp.iter().all(|x| x.is_finite() && x.abs() <= 1.0) {
            trans_ok = false;
        }
    }

    // 2. Integrated single-thread latency benchmark (`runs x hops`) + component breakdown
    let mut run_reports = Vec::with_capacity(runs);
    let mut all_p99_under_5ms = true;
    let mut all_finite = true;
    for r in 0..runs {
        p45.reset()?;
        for h in 0..200usize {
            let _ = p45.process_hop(&probe_frames[h % probe_frames.len()], P44ForceMode::Auto)?;
        }
        let mut dts = Vec::with_capacity(hops);
        let mut b_enc = Vec::with_capacity(hops);
        let mut b_berb = Vec::with_capacity(hops);
        let mut b_bdf = Vec::with_capacity(hops);
        let mut b_ctrl = Vec::with_capacity(hops);
        let mut b_verb = Vec::with_capacity(hops);
        let mut b_vdf = Vec::with_capacity(hops);
        let mut b_dsp = Vec::with_capacity(hops);
        let mut miss_5ms = 0usize;
        let mut miss_10ms = 0usize;
        for h in 0..hops {
            let fr = &probe_frames[h % probe_frames.len()];
            let (yp, _, br) = p45.process_hop(fr, P44ForceMode::Auto)?;
            if br.total_ms >= 5.0 {
                miss_5ms += 1;
            }
            if br.total_ms >= 10.0 {
                miss_10ms += 1;
            }
            if !yp.iter().all(|x| x.is_finite()) {
                all_finite = false;
            }
            dts.push(br.total_ms);
            b_enc.push(br.enc_ms);
            b_berb.push(br.base_erb_ms);
            b_bdf.push(br.base_df_ms);
            b_ctrl.push(br.ctrl_ms);
            b_verb.push(br.v_erb_ms);
            b_vdf.push(br.v_df_ms);
            b_dsp.push(br.dsp_ms);
        }
        for v in [
            &mut dts,
            &mut b_enc,
            &mut b_berb,
            &mut b_bdf,
            &mut b_ctrl,
            &mut b_verb,
            &mut b_vdf,
            &mut b_dsp,
        ] {
            v.sort_by(f64::total_cmp);
        }
        let p50 = percentile_ms(&dts, 50.0);
        let p95 = percentile_ms(&dts, 95.0);
        let p99 = percentile_ms(&dts, 99.0);
        let p999 = percentile_ms(&dts, 99.9);
        let max_ms = *dts.last().unwrap_or(&0.0);
        if p99 >= 5.0 {
            all_p99_under_5ms = false;
        }
        run_reports.push(serde_json::json!({
            "run": r + 1,
            "hops": hops,
            "p50_ms": r3(p50),
            "p95_ms": r3(p95),
            "p99_ms": r3(p99),
            "p999_ms": r3(p999),
            "max_ms": r3(max_ms),
            "miss_ge_5ms": miss_5ms,
            "miss_ge_10ms": miss_10ms,
            "breakdown_p50_ms": {
                "enc": r3(percentile_ms(&b_enc, 50.0)),
                "base_erb": r3(percentile_ms(&b_berb, 50.0)),
                "base_df": r3(percentile_ms(&b_bdf, 50.0)),
                "p45_ctrl": r3(percentile_ms(&b_ctrl, 50.0)),
                "p45_v_erb": r3(percentile_ms(&b_verb, 50.0)),
                "p45_v_df": r3(percentile_ms(&b_vdf, 50.0)),
                "dsp": r3(percentile_ms(&b_dsp, 50.0)),
            },
        }));
    }

    Ok(serde_json::json!({
        "arm": p45.arm,
        "private_early": p45.private_early,
        "bundle_dir": bundle_dir.display().to_string(),
        "enable_mute": enable_mute,
        "forced_base_max_err": forced_base_max_err,
        "clean_identity_max_err": clean_id_max_err,
        "mute_max_abs": mute_max_abs,
        "transitions_finite_bounded": trans_ok,
        "long_stream_finite": all_finite,
        "all_runs_p99_lt_5ms": all_p99_under_5ms,
        "runs": run_reports,
    }))
}
