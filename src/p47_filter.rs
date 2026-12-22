//! Phase 47 Option A Streaming Engine (`P47_A1` & `P47_A2`).

use anyhow::{Context, Result, ensure};
use audio_core::{
    Frame, HOP,
    p44::{P44_ACOUSTIC_DIM, P44_BINS, P44_DF, P44_ERB, P44_TAPS, P44ForceMode, P44RouteWeights},
    p45::P45Thresholds,
    p47::{
        P47_ACOUSTIC_DIM, P47AcousticExtractor, P47DualGateConfig, P47DualGateState,
        p47_apply_clean_identity_filters, p47_compute_route_weights, p47_mix_isolated_waveforms,
    },
    pcm,
};
use df::{Complex32 as C, DFState};
use std::{fs, path::Path, time::Instant};
use tract_onnx::{prelude::*, tract_core::model::TypedSimpleState};

use crate::{
    p47_b1_worker::{B1SingInline, B1SingWorker},
    p47_sys::{PhysicalCoreTopology, ThreadAffinityGuard, query_physical_topology},
    p47_worker::{
        A2SingWorker, P47Arch, P47HopBreakdown, RouterSlot, SingSlot, StockErbWorker, load_pulsed,
        load_router_model, load_sing_model, make_zero_states, tvalue_all_finite,
    },
};

type Spectrum = [C; P44_BINS];

pub struct P47Filter {
    pub(crate) arm: String,
    pub(crate) arch: P47Arch,
    gate_cfg: P47DualGateConfig,
    gate_state: P47DualGateState,
    thresholds: P45Thresholds,
    enable_mute: bool,
    pub(crate) two_mode_exclusive: bool,
    // Explicit two-mode transition state (deterministic branch reset + 10 ms raised-cosine crossfade)
    last_two_mode_is_sing: Option<bool>,
    prev_two_mode_out: Frame,
    // Immutable stock speech path (`assets/ll/*.onnx`)
    stock_enc: TypedSimpleState,
    stock_erb: Option<TypedSimpleState>,
    stock_df: TypedSimpleState,
    // Single fused private singing branch (`p47_sing.onnx`), inline OR on dedicated bounded co-workers
    sing: Option<TypedSimpleState>,
    sing_slots: Vec<SingSlot>,
    sing_states: Vec<TValue>,
    pub(crate) sing_worker: Option<A2SingWorker>,
    pub(crate) b1_worker: Option<B1SingWorker>,
    b1_inline: Option<B1SingInline>,
    pub(crate) erb_worker: Option<StockErbWorker>,
    pub(crate) topology: PhysicalCoreTopology,
    pub(crate) main_affinity: ThreadAffinityGuard,
    router: TypedSimpleState,
    router_slots: Vec<RouterSlot>,
    h_rt: TValue,
    // Dedicated isolated synthesis states (stock OLA never touched by singing!)
    stock_fft: DFState,
    sing_fft: DFState,
    mean: [f32; P44_ERB],
    unit: [f32; P44_DF],
    history: [Spectrum; P44_TAPS],
    spec_pairs: [[[f32; 2]; P44_BINS]; P44_TAPS],
    ac_ext: P47AcousticExtractor,
    ac_buf: [f32; P47_ACOUSTIC_DIM],
}

#[inline]
fn all_finite(xs: &[f32]) -> bool {
    xs.iter().all(|v| v.is_finite())
}

#[inline]
fn crossfade_10ms(prev: &Frame, next: &Frame) -> Frame {
    let mut out = [0.0f32; HOP];
    let inv = std::f32::consts::PI / HOP as f32;
    for i in 0..HOP {
        let w = 0.5 * (1.0 - ((i as f32 + 0.5) * inv).cos());
        out[i] = (1.0 - w) * prev[i] + w * next[i];
    }
    out
}

impl P47Filter {
    pub fn load(
        assets_dir: &Path,
        bundle_dir: &Path,
        enable_mute: bool,
        parallel_branch: bool,
        two_mode_exclusive: bool,
        high_priority: bool,
    ) -> Result<Self> {
        let meta_path = bundle_dir.join("p47_meta.json");
        let meta_raw = fs::read_to_string(&meta_path)
            .with_context(|| format!("Read {}", meta_path.display()))?;
        let meta: serde_json::Value = serde_json::from_str(&meta_raw)?;
        let arm = meta["arm"].as_str().unwrap_or("P47_A2").to_string();
        let arch = match meta["arch"].as_str().unwrap_or("A2") {
            "A1" => P47Arch::A1,
            "A2" => P47Arch::A2,
            "B1" => P47Arch::B1,
            other => anyhow::bail!("Unsupported Phase 47 arch: {other}"),
        };

        let gc = &meta["gate_cfg"];
        let gate_cfg = P47DualGateConfig {
            attack: gc["attack"].as_f64().unwrap_or(0.5) as f32,
            release: gc["release"].as_f64().unwrap_or(0.015) as f32,
            d_lo: gc["d_lo"].as_f64().unwrap_or(0.15) as f32,
            d_hi: gc["d_hi"].as_f64().unwrap_or(0.55) as f32,
            f_lo: gc["f_lo"].as_f64().unwrap_or(0.50) as f32,
            f_span: gc["f_span"].as_f64().unwrap_or(0.35) as f32,
        };

        let t_obj = &meta["thresholds"];
        let thresholds = P45Thresholds {
            temperature: t_obj["temperature"].as_f64().unwrap_or(1.0) as f32,
            l_v: t_obj["l_v"].as_f64().unwrap_or(0.60) as f32,
            h_v: t_obj["h_v"].as_f64().unwrap_or(0.88) as f32,
            l_m: t_obj["l_m"].as_f64().unwrap_or(0.72) as f32,
            h_m: t_obj["h_m"].as_f64().unwrap_or(0.94) as f32,
        };

        let ll_dir = assets_dir.join("ll");
        let load_stock = |name: &str, inputs: &[(&str, usize, usize)], outputs: &[&str]| {
            let path = ll_dir.join(name);
            load_pulsed(&path, inputs, outputs)
                .with_context(|| format!("Load immutable stock {}", path.display()))
        };
        let stock_enc = load_stock(
            "enc.onnx",
            &[("feat_erb", 1, 32), ("feat_spec", 2, 96)],
            &["e0", "e1", "e2", "e3", "emb", "c0"],
        )?;
        let stock_erb = load_stock(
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
        let stock_df = load_stock(
            "df_dec.onnx",
            &[("emb", 0, 512), ("c0", 64, 96)],
            &["coefs"],
        )?;

        let (router, router_slots) = load_router_model(&bundle_dir.join("p47_router.onnx"))?;
        let topology = query_physical_topology();
        let main_affinity = if !two_mode_exclusive && parallel_branch && arch == P47Arch::B1 {
            ThreadAffinityGuard::pin(topology.main_core_mask)
        } else {
            ThreadAffinityGuard::pin(None)
        };

        let (
            stock_erb_out,
            sing,
            sing_slots_out,
            sing_states_out,
            sing_worker,
            b1_worker,
            b1_inline,
            erb_worker,
        ) = if arch == P47Arch::B1 {
            let b1_eng = B1SingInline::load(bundle_dir)?;
            if !two_mode_exclusive && parallel_branch {
                let bw = B1SingWorker::spawn(b1_eng, high_priority, topology.worker_core_mask);
                (
                    Some(stock_erb),
                    None,
                    Vec::new(),
                    Vec::new(),
                    None,
                    Some(bw),
                    None,
                    None,
                )
            } else {
                (
                    Some(stock_erb),
                    None,
                    Vec::new(),
                    Vec::new(),
                    None,
                    None,
                    Some(b1_eng),
                    None,
                )
            }
        } else {
            let (sing_mod, sing_slots) = load_sing_model(&bundle_dir.join("p47_sing.onnx"), arch)?;
            let sing_states = make_zero_states(arch)?;
            if !two_mode_exclusive && parallel_branch && arch == P47Arch::A2 {
                let sw = A2SingWorker::spawn(sing_mod, sing_slots, sing_states, high_priority);
                let ew = StockErbWorker::spawn(stock_erb, high_priority);
                (
                    None,
                    None,
                    Vec::new(),
                    Vec::new(),
                    Some(sw),
                    None,
                    None,
                    Some(ew),
                )
            } else {
                (
                    Some(stock_erb),
                    Some(sing_mod),
                    sing_slots,
                    sing_states,
                    None,
                    None,
                    None,
                    None,
                )
            }
        };

        Ok(Self {
            arm,
            arch,
            gate_cfg,
            gate_state: P47DualGateState::new(),
            thresholds,
            enable_mute,
            two_mode_exclusive,
            last_two_mode_is_sing: None,
            prev_two_mode_out: [0.0; HOP],
            stock_enc,
            stock_erb: stock_erb_out,
            stock_df,
            sing,
            sing_slots: sing_slots_out,
            sing_states: sing_states_out,
            sing_worker,
            b1_worker,
            b1_inline,
            erb_worker,
            topology,
            main_affinity,
            router,
            router_slots,
            h_rt: Tensor::zero::<f32>(&[1, 1, 96])?.into_tvalue(),
            stock_fft: DFState::default(),
            sing_fft: DFState::default(),
            mean: std::array::from_fn(|i| -60. - 30. * i as f32 / 31.),
            unit: std::array::from_fn(|i| 0.001 - 0.0009 * i as f32 / 95.),
            history: [[C::default(); P44_BINS]; P44_TAPS],
            spec_pairs: [[[0.0; 2]; P44_BINS]; P44_TAPS],
            ac_ext: P47AcousticExtractor::new(),
            ac_buf: [0.0; P47_ACOUSTIC_DIM],
        })
    }

    pub fn worker_thread_count(&self) -> usize {
        usize::from(self.sing_worker.is_some())
            + usize::from(self.b1_worker.is_some())
            + usize::from(self.erb_worker.is_some())
    }

    pub fn parallel_active(&self) -> bool {
        self.sing_worker.is_some() || self.b1_worker.is_some()
    }

    pub fn reset(&mut self) -> Result<()> {
        self.stock_enc = self.stock_enc.plan().spawn()?;
        if let Some(se) = &mut self.stock_erb {
            *se = se.plan().spawn()?;
        }
        self.stock_df = self.stock_df.plan().spawn()?;
        if let Some(w) = &mut self.sing_worker {
            w.reset()?;
        } else if let Some(bw) = &mut self.b1_worker {
            bw.reset()?;
        } else if let Some(bi) = &mut self.b1_inline {
            bi.reset()?;
        } else {
            self.sing_states = make_zero_states(self.arch)?;
        }
        if let Some(w) = &mut self.erb_worker {
            w.reset()?;
        }
        self.h_rt = Tensor::zero::<f32>(&[1, 1, 96])?.into_tvalue();
        self.gate_state.reset();
        self.stock_fft.reset();
        self.sing_fft.reset();
        self.last_two_mode_is_sing = None;
        self.prev_two_mode_out = [0.0; HOP];
        self.mean = std::array::from_fn(|i| -60. - 30. * i as f32 / 31.);
        self.unit = std::array::from_fn(|i| 0.001 - 0.0009 * i as f32 / 95.);
        self.history.fill([C::default(); P44_BINS]);
        self.spec_pairs.fill([[0.0; 2]; P44_BINS]);
        self.ac_ext.reset();
        self.ac_buf.fill(0.0);
        Ok(())
    }

    #[inline]
    fn synthesize_spec(
        fft: &mut DFState,
        history: &[Spectrum; P44_TAPS],
        gains: &[f32],
        weights: &[f32],
    ) -> Frame {
        let mut enhanced = history[P44_TAPS - 1];
        let mut offset = 0usize;
        for (&width, &gain) in fft.erb.iter().zip(gains) {
            for x in &mut enhanced[offset..offset + width] {
                *x *= gain;
            }
            offset += width;
        }
        for (bin, out) in enhanced[..P44_DF].iter_mut().enumerate() {
            *out = C::default();
            for (tap, prev) in history.iter().enumerate() {
                let idx = 2 * (bin * P44_TAPS + tap);
                *out += prev[bin] * C::new(weights[idx], weights[idx + 1]);
            }
        }
        enhanced[0].im = 0.0;
        enhanced[HOP].im = 0.0;
        let mut out = [0.0f32; HOP];
        fft.synthesis(&mut enhanced, &mut out);
        out
    }

    pub fn process_hop(
        &mut self,
        input: &Frame,
        force_mode: P44ForceMode,
    ) -> Result<(Frame, P44RouteWeights, P47HopBreakdown)> {
        let t_total = Instant::now();
        let t_dsp0 = Instant::now();

        self.history.rotate_left(1);
        self.spec_pairs.rotate_left(1);
        let spec = &mut self.history[P44_TAPS - 1];
        self.stock_fft.analysis(input, spec);
        let cur_pairs = &mut self.spec_pairs[P44_TAPS - 1];
        for (dst, &src) in cur_pairs.iter_mut().zip(spec.iter()) {
            *dst = [src.re, src.im];
        }
        self.ac_ext.extract_hop(
            input,
            &self.spec_pairs[P44_TAPS - 1],
            &self.stock_fft.erb,
            &mut self.ac_buf,
        );

        let mut bands = [0.0f32; P44_ERB];
        df::compute_band_corr(&mut bands, spec, spec, &self.stock_fft.erb);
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
        let feat_erb_tv = Tensor::from_shape(&[1, 1, 1, P44_ERB], &bands)?.into_tvalue();
        let feat_spec_tv = Tensor::from_shape(&[1, 2, 1, P44_DF], &feat_spec)?.into_tvalue();
        let ac176_tv = Tensor::from_shape(&[1, 1, P47_ACOUSTIC_DIM], &self.ac_buf)?.into_tvalue();
        let dsp_pre_ms = t_dsp0.elapsed().as_secs_f64() * 1000.0;

        // Exclusive two-mode product paths (explicitly disclosed & reset/crossfade specified!)
        if self.two_mode_exclusive && force_mode == P44ForceMode::Base {
            let switched = self.last_two_mode_is_sing == Some(true);
            if switched {
                self.stock_enc = self.stock_enc.plan().spawn()?;
                if let Some(se) = &mut self.stock_erb {
                    *se = se.plan().spawn()?;
                }
                self.stock_df = self.stock_df.plan().spawn()?;
            }
            self.last_two_mode_is_sing = Some(false);

            let t_enc = Instant::now();
            let mut enc_out = self.stock_enc.run(tvec![feat_erb_tv, feat_spec_tv])?;
            let stock_enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
            ensure!(enc_out.len() == 6, "Stock encoder contract");
            let c0 = enc_out.pop().unwrap();
            let emb = enc_out.pop().unwrap();
            let e3 = enc_out.pop().unwrap();
            let e2 = enc_out.pop().unwrap();
            let e1 = enc_out.pop().unwrap();
            let e0 = enc_out.pop().unwrap();

            let t_sdec = Instant::now();
            let stock_deep = self.stock_df.run(tvec![emb.clone(), c0])?;
            let stock_masks = self
                .stock_erb
                .as_mut()
                .context("stock_erb missing in two-mode")?
                .run(tvec![emb, e3, e2, e1, e0])?;
            let stock_dec_ms = t_sdec.elapsed().as_secs_f64() * 1000.0;

            let t_dsp1 = Instant::now();
            let stock_masks_view = stock_masks[0].to_plain_array_view::<f32>()?;
            let stock_gains = stock_masks_view.as_slice().context("stock gains")?;
            let stock_deep_view = stock_deep[0].to_plain_array_view::<f32>()?;
            let stock_weights = stock_deep_view.as_slice().context("stock weights")?;
            let y_stock_raw = Self::synthesize_spec(
                &mut self.stock_fft,
                &self.history,
                stock_gains,
                stock_weights,
            );
            let raw_nonfinite =
                !(all_finite(stock_gains) && all_finite(stock_weights) && all_finite(&y_stock_raw));
            let mut out_frame = y_stock_raw.map(pcm);
            if switched {
                out_frame = crossfade_10ms(&self.prev_two_mode_out, &out_frame).map(pcm);
            }
            self.prev_two_mode_out = out_frame;
            let dsp_post_ms = t_dsp1.elapsed().as_secs_f64() * 1000.0;
            let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            return Ok((
                out_frame,
                P44RouteWeights {
                    w_b: 1.0,
                    w_v: 0.0,
                    w_m: 0.0,
                    d_proc: 1.0,
                },
                P47HopBreakdown {
                    stock_enc_ms,
                    stock_dec_ms,
                    stock_erb_ms: 0.0,
                    sing_ms: 0.0,
                    router_ms: 0.0,
                    dsp_ms: dsp_pre_ms + dsp_post_ms,
                    total_ms,
                    raw_nonfinite,
                    z_route: [0.0; 3],
                },
            ));
        }
        if self.two_mode_exclusive
            && self.arch == P47Arch::A2
            && matches!(
                force_mode,
                P44ForceMode::VocalExpert | P44ForceMode::CleanIdentity
            )
            && let Some(sing_mod) = self.sing.as_mut()
        {
            let switched = self.last_two_mode_is_sing == Some(false);
            if switched {
                self.sing_states = make_zero_states(self.arch)?;
                self.gate_state.reset();
            }
            self.last_two_mode_is_sing = Some(true);

            let t_sing = Instant::now();
            let mut s_in = TVec::with_capacity(self.sing_slots.len());
            for &slot in &self.sing_slots {
                s_in.push(match slot {
                    SingSlot::FeatErb => feat_erb_tv.clone(),
                    SingSlot::FeatSpec => feat_spec_tv.clone(),
                    SingSlot::Ac176 => ac176_tv.clone(),
                    SingSlot::State(idx) => self.sing_states[idx].clone(),
                    _ => anyhow::bail!("Unexpected A2 two-mode slot"),
                });
            }
            let mut s_out = sing_mod.run(s_in)?;
            let sing_ms = t_sing.elapsed().as_secs_f64() * 1000.0;
            for idx in (0..self.sing_states.len()).rev() {
                self.sing_states[idx] = s_out.pop().unwrap();
            }
            let zpf_t = s_out.pop().unwrap();
            let cv_t = s_out.pop().unwrap();
            let mv_t = s_out.pop().unwrap();

            let t_dsp1 = Instant::now();
            let m_v: [f32; P44_ERB] = mv_t
                .to_plain_array_view::<f32>()?
                .as_slice()
                .context("m_v")?
                .try_into()?;
            let c_v: [f32; P44_DF * P44_TAPS * 2] = cv_t
                .to_plain_array_view::<f32>()?
                .as_slice()
                .context("c_v")?
                .try_into()?;
            let z_pf_view = zpf_t.to_plain_array_view::<f32>()?;
            let z_pf = z_pf_view.as_slice().context("z_pf")?;
            let rw = p47_compute_route_weights(
                z_pf[0],
                z_pf[1],
                &[0.0, 0.0, 0.0],
                &self.gate_cfg,
                &mut self.gate_state,
                &self.thresholds,
                self.enable_mute,
                force_mode,
            );
            let mut m_hold = [0.0f32; P44_ERB];
            let mut c_hold = [0.0f32; P44_DF * P44_TAPS * 2];
            p47_apply_clean_identity_filters(&m_v, &c_v, rw.d_proc, &mut m_hold, &mut c_hold);
            let y_sing_raw =
                Self::synthesize_spec(&mut self.sing_fft, &self.history, &m_hold, &c_hold);
            let sing_states_finite = self.sing_states.iter().all(tvalue_all_finite);
            let raw_nonfinite = !(all_finite(&m_v)
                && all_finite(&c_v)
                && all_finite(z_pf)
                && all_finite(&y_sing_raw)
                && sing_states_finite);
            let mut out_frame = y_sing_raw.map(pcm);
            if switched {
                out_frame = crossfade_10ms(&self.prev_two_mode_out, &out_frame).map(pcm);
            }
            self.prev_two_mode_out = out_frame;
            let dsp_post_ms = t_dsp1.elapsed().as_secs_f64() * 1000.0;
            let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            return Ok((
                out_frame,
                rw,
                P47HopBreakdown {
                    stock_enc_ms: 0.0,
                    stock_dec_ms: 0.0,
                    stock_erb_ms: 0.0,
                    sing_ms,
                    router_ms: 0.0,
                    dsp_ms: dsp_pre_ms + dsp_post_ms,
                    total_ms,
                    raw_nonfinite,
                    z_route: [0.0; 3],
                },
            ));
        }

        // Launch A2 or B1 private singing branch immediately on its dedicated worker (concurrent with Stock!)
        let sing_seq = match self.sing_worker.as_mut() {
            Some(w) => {
                Some(w.submit(feat_erb_tv.clone(), feat_spec_tv.clone(), ac176_tv.clone())?)
            }
            None => None,
        };
        let b1_seq = match self.b1_worker.as_mut() {
            Some(bw) => {
                Some(bw.submit(feat_erb_tv.clone(), feat_spec_tv.clone(), ac176_tv.clone())?)
            }
            None => None,
        };

        // 1. Immutable Stock Encoder (runs ONCE per hop!)
        let t_enc = Instant::now();
        let mut enc_out = self
            .stock_enc
            .run(tvec![feat_erb_tv.clone(), feat_spec_tv.clone()])?;
        let stock_enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
        ensure!(enc_out.len() == 6, "Stock encoder contract");
        let c0 = enc_out.pop().unwrap();
        let emb = enc_out.pop().unwrap();
        let e3 = enc_out.pop().unwrap();
        let e2 = enc_out.pop().unwrap();
        let e1 = enc_out.pop().unwrap();
        let e0 = enc_out.pop().unwrap();

        // Dispatch immutable `stock_erb` IMMEDIATELY on Worker 2 (in parallel with `stock_df` + `router`, 0 wait on `p47_sing`!)
        let erb_seq = match self.erb_worker.as_mut() {
            Some(w) => {
                Some(w.submit(emb.clone(), e3.clone(), e2.clone(), e1.clone(), e0.clone())?)
            }
            None => None,
        };

        // 2. Immutable Stock DF Decoder (+ inline ERB decoder when single-threaded)
        let t_sdec = Instant::now();
        let stock_deep = self.stock_df.run(tvec![emb.clone(), c0.clone()])?;
        let stock_masks_inline = if let Some(se) = self.stock_erb.as_mut() {
            Some(se.run(tvec![
                emb.clone(),
                e3.clone(),
                e2.clone(),
                e1.clone(),
                e0.clone(),
            ])?)
        } else {
            None
        };
        let stock_dec_ms = t_sdec.elapsed().as_secs_f64() * 1000.0;

        // 3. Independent Router (`p47_router.onnx`, conditioned on immutable stock emb + ac168)
        let t_rt = Instant::now();
        let ac168_tv =
            Tensor::from_shape(&[1, 1, P44_ACOUSTIC_DIM], &self.ac_buf[..P44_ACOUSTIC_DIM])?
                .into_tvalue();
        let mut r_in = TVec::with_capacity(self.router_slots.len());
        for &slot in &self.router_slots {
            r_in.push(match slot {
                RouterSlot::EmbStock => emb.clone(),
                RouterSlot::Ac168 => ac168_tv.clone(),
                RouterSlot::HRt => self.h_rt.clone(),
            });
        }
        let mut r_out = self.router.run(r_in)?;
        let router_ms = t_rt.elapsed().as_secs_f64() * 1000.0;
        ensure!(r_out.len() == 2, "p47_router output contract");
        self.h_rt = r_out.pop().unwrap();
        let zr_t = r_out.pop().unwrap();

        // 4. Join bounded co-workers OR execute private singing inline on 1 thread
        let (stock_gains_arr, stock_erb_ms) = if let Some(seq) = erb_seq {
            let eo = self.erb_worker.as_ref().unwrap().wait(seq)?;
            (eo.stock_gains, eo.stock_erb_ms)
        } else {
            let sm = stock_masks_inline.as_ref().unwrap();
            let arr: [f32; P44_ERB] = sm[0]
                .to_plain_array_view::<f32>()?
                .as_slice()
                .context("stock gains contiguous")?
                .try_into()?;
            (arr, 0.0)
        };

        let (m_v, c_v, z_pf_pair, sing_states_finite, sing_ms) = if let Some(seq) = b1_seq {
            let so = self.b1_worker.as_ref().unwrap().wait(seq)?;
            (so.m_v, so.c_v, so.z_pf, so.states_finite, so.sing_ms)
        } else if let Some(bi) = self.b1_inline.as_mut() {
            bi.run_hop(feat_erb_tv.clone(), feat_spec_tv.clone(), ac176_tv.clone())?
        } else if let Some(seq) = sing_seq {
            let so = self.sing_worker.as_ref().unwrap().wait(seq)?;
            (so.m_v, so.c_v, so.z_pf, so.states_finite, so.sing_ms)
        } else {
            let t_sing = Instant::now();
            let mut s_in = TVec::with_capacity(self.sing_slots.len());
            for &slot in &self.sing_slots {
                s_in.push(match slot {
                    SingSlot::EmbStock => emb.clone(),
                    SingSlot::E0 => e0.clone(),
                    SingSlot::E1 => e1.clone(),
                    SingSlot::E2 => e2.clone(),
                    SingSlot::E3 => e3.clone(),
                    SingSlot::C0 => c0.clone(),
                    SingSlot::FeatErb => feat_erb_tv.clone(),
                    SingSlot::FeatSpec => feat_spec_tv.clone(),
                    SingSlot::Ac176 => ac176_tv.clone(),
                    SingSlot::State(idx) => self.sing_states[idx].clone(),
                });
            }
            let mut s_out = self.sing.as_mut().unwrap().run(s_in)?;
            let sing_ms = t_sing.elapsed().as_secs_f64() * 1000.0;
            ensure!(
                s_out.len() == 3 + self.sing_states.len(),
                "p47_sing output count mismatch"
            );
            for idx in (0..self.sing_states.len()).rev() {
                self.sing_states[idx] = s_out.pop().unwrap();
            }
            let zpf_t = s_out.pop().unwrap();
            let cv_t = s_out.pop().unwrap();
            let mv_t = s_out.pop().unwrap();
            let m_v: [f32; P44_ERB] = mv_t
                .to_plain_array_view::<f32>()?
                .as_slice()
                .context("m_v contiguous")?
                .try_into()?;
            let c_v: [f32; P44_DF * P44_TAPS * 2] = cv_t
                .to_plain_array_view::<f32>()?
                .as_slice()
                .context("c_v contiguous")?
                .try_into()?;
            let z_pf_view = zpf_t.to_plain_array_view::<f32>()?;
            let z_pf = z_pf_view.as_slice().context("z_pf contiguous")?;
            let sing_states_finite = self.sing_states.iter().all(tvalue_all_finite);
            (m_v, c_v, [z_pf[0], z_pf[1]], sing_states_finite, sing_ms)
        };

        // 5. Unsanitized Pre-PCM Finiteness Validation + Isolated-OLA Synthesis + Bit-Exact Stock Routing
        let t_dsp1 = Instant::now();
        let stock_deep_view = stock_deep[0].to_plain_array_view::<f32>()?;
        let stock_weights = stock_deep_view
            .as_slice()
            .context("stock weights contiguous")?;
        let y_stock_raw = Self::synthesize_spec(
            &mut self.stock_fft,
            &self.history,
            &stock_gains_arr,
            stock_weights,
        );
        let y_stock_pcm = y_stock_raw.map(pcm);

        let z_route: [f32; 3] = zr_t
            .to_plain_array_view::<f32>()?
            .as_slice()
            .context("z_route contiguous")?
            .try_into()?;

        let rw = p47_compute_route_weights(
            z_pf_pair[0],
            z_pf_pair[1],
            &z_route,
            &self.gate_cfg,
            &mut self.gate_state,
            &self.thresholds,
            self.enable_mute,
            force_mode,
        );
        let mut m_hold = [0.0f32; P44_ERB];
        let mut c_hold = [0.0f32; P44_DF * P44_TAPS * 2];
        p47_apply_clean_identity_filters(&m_v, &c_v, rw.d_proc, &mut m_hold, &mut c_hold);
        let y_sing_raw = Self::synthesize_spec(&mut self.sing_fft, &self.history, &m_hold, &c_hold);

        let raw_nonfinite = !(all_finite(&stock_gains_arr)
            && all_finite(stock_weights)
            && all_finite(&m_v)
            && all_finite(&c_v)
            && all_finite(&z_pf_pair)
            && all_finite(&z_route)
            && all_finite(&y_stock_raw)
            && all_finite(&y_sing_raw)
            && sing_states_finite
            && tvalue_all_finite(&self.h_rt));

        let mut out_frame = [0.0f32; HOP];
        p47_mix_isolated_waveforms(&y_stock_raw, &y_stock_pcm, &y_sing_raw, &rw, &mut out_frame);

        let dsp_post_ms = t_dsp1.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        Ok((
            out_frame,
            rw,
            P47HopBreakdown {
                stock_enc_ms,
                stock_dec_ms,
                stock_erb_ms,
                sing_ms,
                router_ms,
                dsp_ms: dsp_pre_ms + dsp_post_ms,
                total_ms,
                raw_nonfinite,
                z_route,
            },
        ))
    }
}
