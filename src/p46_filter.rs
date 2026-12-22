//! Phase 46 Single Jointly Adapted Full-Width Streaming Engine (`P46-00..P46-11`) & Stage 0/D Bench.
//!
//! Executes the complete causal hop loop (`0.000 ms` added lookahead) on one inference thread:
//! 1. Vorbis STFT analysis (`DFState`, 48 kHz, 960 FFT, 480 hop)
//! 2. Zero-alloc 168-dim acoustic features (`audio_core::p44::P44AcousticExtractor`)
//! 3. Single adapted full-width `DFN3-LL` (`enc.onnx`, `erb_dec.onnx`, `df_dec.onnx` from bundle)
//!    via `tract-pulse` (ZERO duplicate decoder execution!)
//! 4. Lightweight pure-ops single-step `p46_ctrl.onnx` (`CleanProcessingGate` + 3-way `Router`,
//!    ZERO ONNX `GRU` ops, pre-resolved input slot indices)
//! 5. Zero-alloc causal logit-space hold + single-graph blend (`audio_core::p46::p46_route_and_mix_hop`):
//!    `Y = (w_s + w_v * d) * E(X) + w_v * (1 - d) * X`, with `w_s + w_v + w_m = 1`, `w_v * w_m == 0`.

use anyhow::{Context, Result, ensure};
use audio_core::{
    Frame, HOP,
    p44::{
        P44_ACOUSTIC_DIM, P44_BINS, P44_DF, P44_ERB, P44_TAPS, P44AcousticExtractor, P44ForceMode,
        P44RouteWeights,
    },
    p45::P45Thresholds,
    p46::{P46CleanHoldConfig, P46CleanHoldState, p46_route_and_mix_hop},
    pcm,
};
use df::{Complex32 as C, DFState};
use std::{
    fs,
    path::Path,
    thread,
    time::{Duration, Instant},
};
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

#[derive(Debug, Clone, Copy)]
enum CtrlSlot {
    Emb,
    AcFeats,
    HGate,
    HRt,
}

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

fn load_ctrl_model(path: &Path) -> Result<(TypedSimpleState, Vec<CtrlSlot>)> {
    let inf = onnx()
        .model_for_path(path)
        .with_context(|| format!("Load Phase 46 controller ONNX {}", path.display()))?;
    let typed = inf.into_typed()?.into_decluttered()?;
    let mut slots = Vec::with_capacity(typed.input_outlets()?.len());
    for &outlet in typed.input_outlets()? {
        let name = typed.node(outlet.node).name.as_str();
        slots.push(match name {
            "emb" => CtrlSlot::Emb,
            "ac_feats" => CtrlSlot::AcFeats,
            "h_gate_in" => CtrlSlot::HGate,
            "h_rt_in" => CtrlSlot::HRt,
            other => anyhow::bail!("Unknown p46_ctrl input: {other}"),
        });
    }
    let plan = typed.into_optimized()?.into_runnable()?;
    Ok((TypedSimpleState::new(&plan)?, slots))
}

#[derive(Debug, Clone, Copy, Default)]
pub struct P46HopBreakdown {
    pub enc_ms: f64,
    pub erb_ms: f64,
    pub df_ms: f64,
    pub ctrl_ms: f64,
    pub dsp_ms: f64,
    pub total_ms: f64,
}

pub struct P46Filter {
    arm: String,
    hold_cfg: P46CleanHoldConfig,
    hold_state: P46CleanHoldState,
    thresholds: P45Thresholds,
    enable_mute: bool,
    encoder: TypedSimpleState,
    erb: TypedSimpleState,
    deep: TypedSimpleState,
    ctrl: TypedSimpleState,
    ctrl_slots: Vec<CtrlSlot>,
    fft: DFState,
    mean: [f32; P44_ERB],
    unit: [f32; P44_DF],
    history: [Spectrum; P44_TAPS],
    spec_pairs: [[[f32; 2]; P44_BINS]; P44_TAPS],
    ac_ext: P44AcousticExtractor,
    ac_buf: [f32; P44_ACOUSTIC_DIM],
    h_gate: TValue,
    h_rt: TValue,
}

impl P46Filter {
    pub fn load(bundle_dir: &Path, enable_mute: bool) -> Result<Self> {
        let meta_path = bundle_dir.join("p46_meta.json");
        let meta_raw = fs::read_to_string(&meta_path)
            .with_context(|| format!("Read {}", meta_path.display()))?;
        let meta: serde_json::Value = serde_json::from_str(&meta_raw)?;
        let arm = meta["arm"].as_str().unwrap_or("unknown").to_string();

        let hc = &meta["hold_cfg"];
        let hold_cfg = P46CleanHoldConfig {
            attack: hc["attack"].as_f64().unwrap_or(0.5) as f32,
            release: hc["release"].as_f64().unwrap_or(0.015) as f32,
            d_lo: hc["d_lo"].as_f64().unwrap_or(0.15) as f32,
            d_hi: hc["d_hi"].as_f64().unwrap_or(0.55) as f32,
        };

        let t_obj = &meta["thresholds"];
        let thresholds = P45Thresholds {
            temperature: t_obj["temperature"].as_f64().unwrap_or(1.0) as f32,
            l_v: t_obj["l_v"].as_f64().unwrap_or(0.60) as f32,
            h_v: t_obj["h_v"].as_f64().unwrap_or(0.88) as f32,
            l_m: t_obj["l_m"].as_f64().unwrap_or(0.72) as f32,
            h_m: t_obj["h_m"].as_f64().unwrap_or(0.94) as f32,
        };

        let load = |name: &str, inputs: &[(&str, usize, usize)], outputs: &[&str]| {
            let path = bundle_dir.join(name);
            load_pulsed(&path, inputs, outputs)
                .with_context(|| format!("Load Phase 46 folded {}", path.display()))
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
        let (ctrl, ctrl_slots) = load_ctrl_model(&bundle_dir.join("p46_ctrl.onnx"))?;

        Ok(Self {
            arm,
            hold_cfg,
            hold_state: P46CleanHoldState::new(),
            thresholds,
            enable_mute,
            encoder,
            erb,
            deep,
            ctrl,
            ctrl_slots,
            fft: DFState::default(),
            mean: std::array::from_fn(|i| -60. - 30. * i as f32 / 31.),
            unit: std::array::from_fn(|i| 0.001 - 0.0009 * i as f32 / 95.),
            history: [[C::default(); P44_BINS]; P44_TAPS],
            spec_pairs: [[[0.0; 2]; P44_BINS]; P44_TAPS],
            ac_ext: P44AcousticExtractor::new(),
            ac_buf: [0.0; P44_ACOUSTIC_DIM],
            h_gate: Tensor::zero::<f32>(&[1, 1, 64])?.into_tvalue(),
            h_rt: Tensor::zero::<f32>(&[1, 1, 96])?.into_tvalue(),
        })
    }

    pub fn reset(&mut self) -> Result<()> {
        self.encoder = self.encoder.plan().spawn()?;
        self.erb = self.erb.plan().spawn()?;
        self.deep = self.deep.plan().spawn()?;
        self.hold_state.reset();
        self.fft.reset();
        self.mean = std::array::from_fn(|i| -60. - 30. * i as f32 / 31.);
        self.unit = std::array::from_fn(|i| 0.001 - 0.0009 * i as f32 / 95.);
        self.history.fill([C::default(); P44_BINS]);
        self.spec_pairs.fill([[0.0; 2]; P44_BINS]);
        self.ac_ext.reset();
        self.h_gate = Tensor::zero::<f32>(&[1, 1, 64])?.into_tvalue();
        self.h_rt = Tensor::zero::<f32>(&[1, 1, 96])?.into_tvalue();
        Ok(())
    }

    pub fn process_hop(
        &mut self,
        input: &Frame,
        force_mode: P44ForceMode,
    ) -> Result<(Frame, P44RouteWeights, P46HopBreakdown)> {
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

        // 1. Single Adapted Full-Width Encoder
        let t_enc = Instant::now();
        let mut enc_out = self.encoder.run(tvec![
            Tensor::from_shape(&[1, 1, 1, P44_ERB], &bands)?.into_tvalue(),
            Tensor::from_shape(&[1, 2, 1, P44_DF], &feat_spec)?.into_tvalue(),
        ])?;
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
        ensure!(enc_out.len() == 6, "Phase 46 encoder contract");
        let c0 = enc_out.pop().unwrap();
        let emb = enc_out.pop().unwrap();
        let e3 = enc_out.pop().unwrap();
        let e2 = enc_out.pop().unwrap();
        let e1 = enc_out.pop().unwrap();
        let e0 = enc_out.pop().unwrap();

        // 2. Single Adapted ERB Decoder
        let t_erb = Instant::now();
        let erb_out = self.erb.run(tvec![emb.clone(), e3, e2, e1, e0])?;
        let erb_ms = t_erb.elapsed().as_secs_f64() * 1000.0;

        // 3. Single Adapted DF Decoder
        let t_df = Instant::now();
        let deep_out = self.deep.run(tvec![emb.clone(), c0])?;
        let df_ms = t_df.elapsed().as_secs_f64() * 1000.0;

        let m_e: [f32; P44_ERB] = erb_out[0]
            .to_plain_array_view::<f32>()?
            .as_slice()
            .context("m_e contiguous")?
            .try_into()?;
        let c_e: [f32; P44_DF * P44_TAPS * 2] = deep_out[0]
            .to_plain_array_view::<f32>()?
            .as_slice()
            .context("c_e contiguous")?
            .try_into()?;

        // 4. Lightweight Pure-Ops Controller (CleanGate + 3-Way Router ONLY!)
        let t_ctrl = Instant::now();
        let ac_t = Tensor::from_shape(&[1, 1, P44_ACOUSTIC_DIM], &self.ac_buf)?.into_tvalue();
        let mut c_in = TVec::with_capacity(self.ctrl_slots.len());
        for &slot in &self.ctrl_slots {
            c_in.push(match slot {
                CtrlSlot::Emb => emb.clone(),
                CtrlSlot::AcFeats => ac_t.clone(),
                CtrlSlot::HGate => self.h_gate.clone(),
                CtrlSlot::HRt => self.h_rt.clone(),
            });
        }
        let mut c_out = self.ctrl.run(c_in)?;
        let ctrl_ms = t_ctrl.elapsed().as_secs_f64() * 1000.0;
        ensure!(c_out.len() == 4, "p46_ctrl output contract");
        self.h_rt = c_out.pop().unwrap();
        self.h_gate = c_out.pop().unwrap();
        let zr_t = c_out.pop().unwrap();
        let zd_t = c_out.pop().unwrap();

        let z_d = zd_t.to_plain_array_view::<f32>()?.as_slice().unwrap()[0];
        let z_route: [f32; 3] = zr_t
            .to_plain_array_view::<f32>()?
            .as_slice()
            .unwrap()
            .try_into()?;

        // 5. Zero-Alloc Causal Logit-Hold + Single-Graph Simplex Blend + Vorbis OLA Synthesis
        let t_dsp1 = Instant::now();
        let mut m_mix = [0.0f32; P44_ERB];
        let mut c_mix = [0.0f32; P44_DF * P44_TAPS * 2];
        let rw = p46_route_and_mix_hop(
            &m_e,
            &c_e,
            z_d,
            &z_route,
            &self.hold_cfg,
            &mut self.hold_state,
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
            P46HopBreakdown {
                enc_ms,
                erb_ms,
                df_ms,
                ctrl_ms,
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

#[allow(clippy::too_many_arguments)]
pub fn run_stage0_bench(
    assets_dir: &Path,
    bundle_dir: &Path,
    runs: usize,
    hops: usize,
    enable_mute: bool,
    paced_10ms: bool,
    wav_in: Option<&Path>,
    wav_out: Option<&Path>,
) -> Result<serde_json::Value> {
    let mut p46 = P46Filter::load(bundle_dir, enable_mute)?;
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
            let (y, _, _) = p46.process_hop(&fr, P44ForceMode::Auto)?;
            rendered.extend_from_slice(&y);
        }
        let aligned = &rendered[HOP..HOP + n];
        wav::write_f32_at_rate(out_p, 48_000, aligned)?;
        if runs == 0 || hops == 0 {
            return Ok(serde_json::json!({
                "arm": p46.arm,
                "wav_in": in_p.display().to_string(),
                "wav_out": out_p.display().to_string(),
                "samples": n,
            }));
        }
        p46.reset()?;
    }

    let mut probe_frames: Vec<Frame> = Vec::with_capacity(40);
    for h in 0..40usize {
        probe_frames.push(std::array::from_fn(|i| {
            let t = (h * HOP + i) as f32 / 48_000.0;
            0.18 * (std::f32::consts::TAU * 220.0 * t).sin()
                + 0.09 * (std::f32::consts::TAU * 440.0 * t).sin()
                + 0.04 * (std::f32::consts::TAU * 1350.0 * t).sin()
        }));
    }

    // 1. Exact functional verification: Clean Identity, Mute, Transitions
    p46.reset()?;
    let mut clean_id_max_err = 0.0f32;
    for (h, fr) in probe_frames.iter().enumerate() {
        let (yp, _, _) = p46.process_hop(fr, P44ForceMode::CleanIdentity)?;
        if h >= 2 {
            let prev = &probe_frames[h - 1];
            for (&a, &b) in prev.iter().zip(&yp) {
                clean_id_max_err = clean_id_max_err.max((a - b).abs());
            }
        }
    }

    p46.reset()?;
    let mut mute_max_abs = 0.0f32;
    for fr in &probe_frames {
        let (yp, _, _) = p46.process_hop(fr, P44ForceMode::Mute)?;
        for &v in &yp {
            mute_max_abs = mute_max_abs.max(v.abs());
        }
    }

    p46.reset()?;
    let mut trans_ok = true;
    for (h, fr) in probe_frames.iter().enumerate() {
        let mode = match (h / 5) % 4 {
            0 => P44ForceMode::Base,
            1 => P44ForceMode::VocalExpert,
            2 => P44ForceMode::Mute,
            _ => P44ForceMode::Auto,
        };
        let (yp, _, _) = p46.process_hop(fr, mode)?;
        if !yp.iter().all(|x| x.is_finite() && x.abs() <= 1.0) {
            trans_ok = false;
        }
    }

    // 2. Paired Stock Base-only reference timing (1 run of `hops` on the exact same core/state!)
    let mut base = Filter::load(assets_dir, Profile::Ll)?;
    for h in 0..200usize {
        let _ = base.process(&probe_frames[h % probe_frames.len()])?;
    }
    let mut base_dts = Vec::with_capacity(hops);
    let mut base_miss5 = 0usize;
    let mut base_miss10 = 0usize;
    for h in 0..hops {
        let t0 = Instant::now();
        let _ = base.process(&probe_frames[h % probe_frames.len()])?;
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        if dt >= 5.0 {
            base_miss5 += 1;
        }
        if dt >= 10.0 {
            base_miss10 += 1;
        }
        base_dts.push(dt);
    }
    base_dts.sort_by(f64::total_cmp);

    // 3. Integrated single-thread Phase 46 latency benchmark (`runs x hops`) + component breakdown
    let mut run_reports = Vec::with_capacity(runs);
    let mut all_p99_under_5ms = true;
    let mut all_zero_miss10 = true;
    let mut all_finite = true;
    for r in 0..runs {
        p46.reset()?;
        for h in 0..200usize {
            let _ = p46.process_hop(&probe_frames[h % probe_frames.len()], P44ForceMode::Auto)?;
        }
        let mut dts = Vec::with_capacity(hops);
        let mut b_enc = Vec::with_capacity(hops);
        let mut b_erb = Vec::with_capacity(hops);
        let mut b_df = Vec::with_capacity(hops);
        let mut b_ctrl = Vec::with_capacity(hops);
        let mut b_dsp = Vec::with_capacity(hops);
        let mut miss_5ms = 0usize;
        let mut miss_10ms = 0usize;
        let run_start = Instant::now();
        for h in 0..hops {
            if paced_10ms {
                let target = Duration::from_millis((h as u64) * 10);
                let elapsed = run_start.elapsed();
                if target > elapsed {
                    let rem = target - elapsed;
                    if rem > Duration::from_millis(2) {
                        thread::sleep(rem - Duration::from_millis(1));
                    }
                    while run_start.elapsed() < target {
                        std::hint::spin_loop();
                    }
                }
            }
            let fr = &probe_frames[h % probe_frames.len()];
            let (yp, _, br) = p46.process_hop(fr, P44ForceMode::Auto)?;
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
            b_erb.push(br.erb_ms);
            b_df.push(br.df_ms);
            b_ctrl.push(br.ctrl_ms);
            b_dsp.push(br.dsp_ms);
        }
        for v in [
            &mut dts,
            &mut b_enc,
            &mut b_erb,
            &mut b_df,
            &mut b_ctrl,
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
        if miss_10ms > 0 {
            all_zero_miss10 = false;
        }
        run_reports.push(serde_json::json!({
            "run": r + 1,
            "hops": hops,
            "paced_10ms": paced_10ms,
            "p50_ms": r3(p50),
            "p95_ms": r3(p95),
            "p99_ms": r3(p99),
            "p999_ms": r3(p999),
            "max_ms": r3(max_ms),
            "miss_ge_5ms": miss_5ms,
            "miss_ge_10ms": miss_10ms,
            "breakdown_p50_ms": {
                "enc": r3(percentile_ms(&b_enc, 50.0)),
                "erb": r3(percentile_ms(&b_erb, 50.0)),
                "df": r3(percentile_ms(&b_df, 50.0)),
                "p46_ctrl": r3(percentile_ms(&b_ctrl, 50.0)),
                "dsp": r3(percentile_ms(&b_dsp, 50.0)),
            },
        }));
    }

    Ok(serde_json::json!({
        "phase": "46",
        "arm": p46.arm,
        "bundle_dir": bundle_dir.display().to_string(),
        "enable_mute": enable_mute,
        "paced_10ms": paced_10ms,
        "clean_identity_max_err": clean_id_max_err,
        "mute_max_abs": mute_max_abs,
        "transitions_finite_bounded": trans_ok,
        "long_stream_finite": all_finite,
        "all_runs_p99_lt_5ms": all_p99_under_5ms,
        "all_runs_zero_miss10": all_zero_miss10,
        "paired_stock_base": {
            "hops": hops,
            "p50_ms": r3(percentile_ms(&base_dts, 50.0)),
            "p95_ms": r3(percentile_ms(&base_dts, 95.0)),
            "p99_ms": r3(percentile_ms(&base_dts, 99.0)),
            "p999_ms": r3(percentile_ms(&base_dts, 99.9)),
            "max_ms": r3(*base_dts.last().unwrap_or(&0.0)),
            "miss_ge_5ms": base_miss5,
            "miss_ge_10ms": base_miss10,
        },
        "runs": run_reports,
    }))
}
