//! Phase 44 Integrated Single-Thread Streaming Engine (`V0..V4`) & Stage D Benchmark.
//!
//! Executes the complete causal hop loop (`0.000 ms` added lookahead) on one inference thread:
//!   1. Vorbis STFT analysis (`DFState`, 48 kHz, 960 FFT, 480 hop)
//!   2. Zero-alloc 168-dim acoustic features (`audio_core::p44::P44AcousticExtractor`) + 5-tap raw norm history
//!   3. Frozen stock `DFN3-LL Base` (`assets/ll/{enc,erb_dec,df_dec}.onnx`) via `tract-pulse`
//!   4. Pure-ops stateful single-step `p44_expert.onnx` via `tract-onnx` (`68,096`-float conv ring state + 128-dim GRU)
//!   5. Exact clean identity `d = H(z_d)` + 3-way thresholded simplex `(w_B, w_V, w_M)` + synthesis & Vorbis OLA.

use anyhow::{Context, Result, ensure};
use audio_core::{
    Frame, HOP,
    p44::{
        P44_ACOUSTIC_DIM, P44_BINS, P44_DF, P44_ERB, P44_TAPS, P44AcousticExtractor, P44ForceMode,
        P44RouteWeights, fill_raw_5tap_norm_history, route_and_mix_hop,
    },
    pcm,
};
use df::{Complex32 as C, DFState};
use std::{path::Path, time::Instant};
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
type ExpertPlan = TypedSimpleState;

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

#[derive(Clone, Copy)]
enum ExpertInputKind {
    E0,
    E1,
    E2,
    E3,
    Emb,
    C0,
    M0,
    C0Coefs,
    FeatSpecNorm,
    RawHist5Tap,
    AcFeats,
    HIn,
    SDf1,
    SDf2,
    SDf4,
    SE8,
    SE16,
    SE32,
}

fn map_expert_input(name: &str) -> Result<ExpertInputKind> {
    match name {
        "e0" => Ok(ExpertInputKind::E0),
        "e1" => Ok(ExpertInputKind::E1),
        "e2" => Ok(ExpertInputKind::E2),
        "e3" => Ok(ExpertInputKind::E3),
        "emb" => Ok(ExpertInputKind::Emb),
        "c0" => Ok(ExpertInputKind::C0),
        "m0" => Ok(ExpertInputKind::M0),
        "c0_coefs" => Ok(ExpertInputKind::C0Coefs),
        "feat_spec_norm" => Ok(ExpertInputKind::FeatSpecNorm),
        "raw_hist_5tap" => Ok(ExpertInputKind::RawHist5Tap),
        "ac_feats" => Ok(ExpertInputKind::AcFeats),
        "h_in" => Ok(ExpertInputKind::HIn),
        "s_df1" => Ok(ExpertInputKind::SDf1),
        "s_df2" => Ok(ExpertInputKind::SDf2),
        "s_df4" => Ok(ExpertInputKind::SDf4),
        "s_e8" => Ok(ExpertInputKind::SE8),
        "s_e16" => Ok(ExpertInputKind::SE16),
        "s_e32" => Ok(ExpertInputKind::SE32),
        other => anyhow::bail!("Unknown p44_expert ONNX input: {other}"),
    }
}

pub struct P44Filter {
    encoder: TypedSimpleState,
    erb: TypedSimpleState,
    deep: TypedSimpleState,
    expert: ExpertPlan,
    expert_inputs: Vec<ExpertInputKind>,
    enable_mute: bool,
    fft: DFState,
    mean: [f32; P44_ERB],
    unit: [f32; P44_DF],
    history: [Spectrum; P44_TAPS],
    spec_pairs: [[[f32; 2]; P44_BINS]; P44_TAPS],
    ac_ext: P44AcousticExtractor,
    ac_buf: [f32; P44_ACOUSTIC_DIM],
    raw_hist_buf: [f32; P44_DF * P44_TAPS * 2],
    h_state: TValue,
    s_df1: TValue,
    s_df2: TValue,
    s_df4: TValue,
    s_e8: TValue,
    s_e16: TValue,
    s_e32: TValue,
}

impl P44Filter {
    pub fn load(assets_dir: &Path, expert_onnx: &Path, enable_mute: bool) -> Result<Self> {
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
        let erb = load(
            "erb_dec.onnx",
            &[
                ("emb", 0, 512),
                ("e3", 64, 8),
                ("e2", 64, 8),
                ("e1", 64, 16),
                ("e0", 64, 32),
            ],
            &["m"],
        )?;
        let deep = load(
            "df_dec.onnx",
            &[("emb", 0, 512), ("c0", 64, 96)],
            &["coefs"],
        )?;

        let exp_inf = onnx()
            .model_for_path(expert_onnx)
            .with_context(|| format!("Load Phase 44 expert {}", expert_onnx.display()))?;
        let typed = exp_inf.into_typed()?.into_decluttered()?;
        let mut expert_inputs = Vec::with_capacity(typed.input_outlets()?.len());
        for &outlet in typed.input_outlets()? {
            let name = &typed.node(outlet.node).name;
            expert_inputs.push(map_expert_input(name)?);
        }
        let expert_plan = typed.into_optimized()?.into_runnable()?;
        let expert = TypedSimpleState::new(&expert_plan)?;

        Ok(Self {
            encoder,
            erb,
            deep,
            expert,
            expert_inputs,
            enable_mute,
            fft: DFState::default(),
            mean: std::array::from_fn(|i| -60. - 30. * i as f32 / 31.),
            unit: std::array::from_fn(|i| 0.001 - 0.0009 * i as f32 / 95.),
            history: [[C::default(); P44_BINS]; P44_TAPS],
            spec_pairs: [[[0.0; 2]; P44_BINS]; P44_TAPS],
            ac_ext: P44AcousticExtractor::new(),
            ac_buf: [0.0; P44_ACOUSTIC_DIM],
            raw_hist_buf: [0.0; P44_DF * P44_TAPS * 2],
            h_state: Tensor::zero::<f32>(&[1, 1, 128])?.into_tvalue(),
            s_df1: Tensor::zero::<f32>(&[1, 48, 2, 96])?.into_tvalue(),
            s_df2: Tensor::zero::<f32>(&[1, 48, 4, 96])?.into_tvalue(),
            s_df4: Tensor::zero::<f32>(&[1, 48, 8, 96])?.into_tvalue(),
            s_e8: Tensor::zero::<f32>(&[1, 32, 2, 8])?.into_tvalue(),
            s_e16: Tensor::zero::<f32>(&[1, 32, 2, 16])?.into_tvalue(),
            s_e32: Tensor::zero::<f32>(&[1, 32, 2, 32])?.into_tvalue(),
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
        self.h_state = Tensor::zero::<f32>(&[1, 1, 128])?.into_tvalue();
        self.s_df1 = Tensor::zero::<f32>(&[1, 48, 2, 96])?.into_tvalue();
        self.s_df2 = Tensor::zero::<f32>(&[1, 48, 4, 96])?.into_tvalue();
        self.s_df4 = Tensor::zero::<f32>(&[1, 48, 8, 96])?.into_tvalue();
        self.s_e8 = Tensor::zero::<f32>(&[1, 32, 2, 8])?.into_tvalue();
        self.s_e16 = Tensor::zero::<f32>(&[1, 32, 2, 16])?.into_tvalue();
        self.s_e32 = Tensor::zero::<f32>(&[1, 32, 2, 32])?.into_tvalue();
        Ok(())
    }

    pub fn process_hop(
        &mut self,
        input: &Frame,
        force_mode: P44ForceMode,
    ) -> Result<(Frame, P44RouteWeights)> {
        self.history.rotate_left(1);
        self.spec_pairs.rotate_left(1);
        let spec = &mut self.history[P44_TAPS - 1];
        self.fft.analysis(input, spec);
        let cur_pairs = &mut self.spec_pairs[P44_TAPS - 1];
        for (dst, &src) in cur_pairs.iter_mut().zip(spec.iter()) {
            *dst = [src.re, src.im];
        }

        // 1. Causal 168-dim acoustic features & 5-tap raw normalized history (zero-alloc!)
        self.ac_ext.extract_hop(
            input,
            &self.spec_pairs[P44_TAPS - 1],
            &self.fft.erb,
            &mut self.ac_buf,
        );
        fill_raw_5tap_norm_history(&self.spec_pairs, &mut self.raw_hist_buf);

        // 2. Frozen Base feature extraction (`DFState` exact contract)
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
        let feat_spec_t = Tensor::from_shape(&[1, 2, 1, P44_DF], &feat_spec)?.into_tvalue();

        // 3. Frozen stock Base: enc -> erb_dec + df_dec
        let enc_out = self.encoder.run(tvec![
            Tensor::from_shape(&[1, 1, 1, P44_ERB], &bands)?.into_tvalue(),
            feat_spec_t.clone(),
        ])?;
        ensure!(enc_out.len() == 6, "DFN3 encoder contract");
        let e0 = enc_out[0].clone();
        let e1 = enc_out[1].clone();
        let e2 = enc_out[2].clone();
        let e3 = enc_out[3].clone();
        let emb = enc_out[4].clone();
        let c0 = enc_out[5].clone();

        let deep_out = self.deep.run(tvec![emb.clone(), c0.clone()])?;
        let erb_out = self.erb.run(tvec![
            emb.clone(),
            e3.clone(),
            e2.clone(),
            e1.clone(),
            e0.clone(),
        ])?;

        let m0_arr = erb_out[0].to_plain_array_view::<f32>()?;
        let c0_arr = deep_out[0].to_plain_array_view::<f32>()?;
        let m0_slice = m0_arr.as_slice().context("m0 contiguous")?;
        let c0_slice = c0_arr.as_slice().context("c0 contiguous")?;
        ensure!(m0_slice.len() == P44_ERB && c0_slice.len() == P44_DF * P44_TAPS * 2);

        let m0_fixed: [f32; P44_ERB] = m0_slice.try_into()?;
        let c0_fixed: [f32; P44_DF * P44_TAPS * 2] = c0_slice.try_into()?;

        // 4. Phase 44 pure-ops stateful single-step expert
        let m0_t = Tensor::from_shape(&[1, 1, 1, P44_ERB], &m0_fixed)?.into_tvalue();
        let c0_coefs_t =
            Tensor::from_shape(&[1, 1, P44_DF, P44_TAPS * 2], &c0_fixed)?.into_tvalue();
        let raw_hist_t =
            Tensor::from_shape(&[1, 1, P44_DF, P44_TAPS * 2], &self.raw_hist_buf)?.into_tvalue();
        let ac_t = Tensor::from_shape(&[1, 1, P44_ACOUSTIC_DIM], &self.ac_buf)?.into_tvalue();

        let mut exp_in = TVec::with_capacity(self.expert_inputs.len());
        for &kind in &self.expert_inputs {
            exp_in.push(match kind {
                ExpertInputKind::E0 => e0.clone(),
                ExpertInputKind::E1 => e1.clone(),
                ExpertInputKind::E2 => e2.clone(),
                ExpertInputKind::E3 => e3.clone(),
                ExpertInputKind::Emb => emb.clone(),
                ExpertInputKind::C0 => c0.clone(),
                ExpertInputKind::M0 => m0_t.clone(),
                ExpertInputKind::C0Coefs => c0_coefs_t.clone(),
                ExpertInputKind::FeatSpecNorm => feat_spec_t.clone(),
                ExpertInputKind::RawHist5Tap => raw_hist_t.clone(),
                ExpertInputKind::AcFeats => ac_t.clone(),
                ExpertInputKind::HIn => self.h_state.clone(),
                ExpertInputKind::SDf1 => self.s_df1.clone(),
                ExpertInputKind::SDf2 => self.s_df2.clone(),
                ExpertInputKind::SDf4 => self.s_df4.clone(),
                ExpertInputKind::SE8 => self.s_e8.clone(),
                ExpertInputKind::SE16 => self.s_e16.clone(),
                ExpertInputKind::SE32 => self.s_e32.clone(),
            });
        }
        let mut exp_out = self.expert.run(exp_in)?;
        ensure!(exp_out.len() == 10, "p44_expert output contract");

        // Update persistent recurrent & conv ring states (`68,096` conv floats + 128 GRU)
        self.s_e32 = exp_out.pop().unwrap();
        self.s_e16 = exp_out.pop().unwrap();
        self.s_e8 = exp_out.pop().unwrap();
        self.s_df4 = exp_out.pop().unwrap();
        self.s_df2 = exp_out.pop().unwrap();
        self.s_df1 = exp_out.pop().unwrap();
        self.h_state = exp_out.pop().unwrap();

        let df_t = exp_out.pop().unwrap();
        let erb_e_t = exp_out.pop().unwrap();
        let rp_t = exp_out.pop().unwrap();

        let rp_v: [f32; 4] = rp_t
            .to_plain_array_view::<f32>()?
            .as_slice()
            .context("rp")?
            .try_into()?;
        let erb_e_v: [f32; P44_ERB] = erb_e_t
            .to_plain_array_view::<f32>()?
            .as_slice()
            .context("erb_e")?
            .try_into()?;
        let df_v: [f32; P44_DF * 11] = df_t
            .to_plain_array_view::<f32>()?
            .as_slice()
            .context("df_out")?
            .try_into()?;

        // 5. Exact clean identity + 3-way thresholded simplex routing
        let mut m_mix = [0.0f32; P44_ERB];
        let mut c_mix = [0.0f32; P44_DF * P44_TAPS * 2];
        let rw = route_and_mix_hop(
            &m0_fixed,
            &c0_fixed,
            &rp_v,
            &erb_e_v,
            &df_v,
            self.enable_mute,
            force_mode,
            &mut m_mix,
            &mut c_mix,
        );

        // 6. Coefficient application & Vorbis OLA synthesis (`0.000 ms` added lookahead -> tap 4!)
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
        Ok((out_frame, rw))
    }
}

fn percentile_ms(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Run Stage D integrated single-thread Rust verification & latency benchmark.
pub fn run_stage_d_bench(
    assets_dir: &Path,
    expert_onnx: &Path,
    runs: usize,
    hops: usize,
    enable_mute: bool,
    wav_in: Option<&Path>,
    wav_out: Option<&Path>,
) -> Result<serde_json::Value> {
    let mut p44 = P44Filter::load(assets_dir, expert_onnx, enable_mute)?;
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
            let (y, _) = p44.process_hop(&fr, P44ForceMode::Auto)?;
            rendered.extend_from_slice(&y);
        }
        // Align exact 1-hop Vorbis OLA delay (`HOP = 480`) to match `DFStateVorbisSTFT.synthesis`!
        let aligned = &rendered[HOP..HOP + n];
        wav::write_f32_at_rate(out_p, 48_000, aligned)?;
        if runs == 0 || hops == 0 {
            return Ok(serde_json::json!({
                "wav_in": in_p.display().to_string(),
                "wav_out": out_p.display().to_string(),
                "samples": n,
            }));
        }
        p44.reset()?;
    }
    let mut base = Filter::load(assets_dir, Profile::Ll)?;

    // 1. Exact functional verification: Forced-Base, Clean-Identity, Mute, and Transitions
    let mut probe_frames: Vec<Frame> = Vec::with_capacity(40);
    for h in 0..40usize {
        probe_frames.push(std::array::from_fn(|i| {
            let t = (h * HOP + i) as f32 / 48_000.0;
            0.18 * (std::f32::consts::TAU * 220.0 * t).sin()
                + 0.09 * (std::f32::consts::TAU * 440.0 * t).sin()
                + 0.04 * (std::f32::consts::TAU * 1350.0 * t).sin()
        }));
    }

    let mut forced_base_max_err = 0.0f32;
    for fr in &probe_frames {
        let yb = base.process(fr)?;
        let (yp, _) = p44.process_hop(fr, P44ForceMode::Base)?;
        for (&a, &b) in yb.iter().zip(&yp) {
            forced_base_max_err = forced_base_max_err.max((a - b).abs());
        }
    }

    p44.reset()?;
    let mut clean_id_max_err = 0.0f32;
    for (h, fr) in probe_frames.iter().enumerate() {
        let (yp, _) = p44.process_hop(fr, P44ForceMode::CleanIdentity)?;
        if h >= 2 {
            // DFState LL analysis/synthesis has 1-hop Vorbis OLA delay!
            let prev = &probe_frames[h - 1];
            for (&a, &b) in prev.iter().zip(&yp) {
                clean_id_max_err = clean_id_max_err.max((a - b).abs());
            }
        }
    }

    p44.reset()?;
    let mut mute_max_abs = 0.0f32;
    for fr in &probe_frames {
        let (yp, _) = p44.process_hop(fr, P44ForceMode::Mute)?;
        for &v in &yp {
            mute_max_abs = mute_max_abs.max(v.abs());
        }
    }

    // Alternating Base -> VocalExpert -> Mute -> Base transitions (finite & bounded!)
    p44.reset()?;
    let mut trans_ok = true;
    for (h, fr) in probe_frames.iter().enumerate() {
        let mode = match (h / 5) % 4 {
            0 => P44ForceMode::Base,
            1 => P44ForceMode::VocalExpert,
            2 => P44ForceMode::Mute,
            _ => P44ForceMode::Auto,
        };
        let (yp, _) = p44.process_hop(fr, mode)?;
        if !yp.iter().all(|x| x.is_finite() && x.abs() <= 1.0) {
            trans_ok = false;
        }
    }

    // 2. Integrated single-thread latency benchmark (`runs x hops`)
    let mut run_reports = Vec::with_capacity(runs);
    let mut all_p99_under_5ms = true;
    let mut all_finite = true;
    for r in 0..runs {
        p44.reset()?;
        // Warmup 200 hops
        for h in 0..200usize {
            let _ = p44.process_hop(&probe_frames[h % probe_frames.len()], P44ForceMode::Auto)?;
        }
        let mut dts = Vec::with_capacity(hops);
        let mut miss_5ms = 0usize;
        let mut miss_10ms = 0usize;
        for h in 0..hops {
            let fr = &probe_frames[h % probe_frames.len()];
            let t0 = Instant::now();
            let (yp, _) = p44.process_hop(fr, P44ForceMode::Auto)?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            if ms >= 5.0 {
                miss_5ms += 1;
            }
            if ms >= 10.0 {
                miss_10ms += 1;
            }
            if !yp.iter().all(|x| x.is_finite()) {
                all_finite = false;
            }
            dts.push(ms);
        }
        dts.sort_by(f64::total_cmp);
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
            "p50_ms": (p50 * 1000.0).round() / 1000.0,
            "p95_ms": (p95 * 1000.0).round() / 1000.0,
            "p99_ms": (p99 * 1000.0).round() / 1000.0,
            "p999_ms": (p999 * 1000.0).round() / 1000.0,
            "max_ms": (max_ms * 1000.0).round() / 1000.0,
            "miss_ge_5ms": miss_5ms,
            "miss_ge_10ms": miss_10ms,
        }));
    }

    let report = serde_json::json!({
        "expert_onnx": expert_onnx.display().to_string(),
        "enable_mute": enable_mute,
        "forced_base_max_err": forced_base_max_err,
        "clean_identity_max_err": clean_id_max_err,
        "mute_max_abs": mute_max_abs,
        "transitions_finite_bounded": trans_ok,
        "long_stream_finite": all_finite,
        "all_runs_p99_lt_5ms": all_p99_under_5ms,
        "runs": run_reports,
    });
    Ok(report)
}
