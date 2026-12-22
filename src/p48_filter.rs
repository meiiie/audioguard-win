//! Phase 48 Dual-Head Causal Singing Protection Streaming Engine (`P48_DualHead`).
//!
//! Runs two completely isolated full-width `DFN3-LL` branches via zero-allocation panel-packed
//! AVX2+FMA `Dfn3LlFast` engines:
//!   - Core 1 (main thread): Immutable stock speech `assets/ll/*.onnx` + `p47_router.onnx`
//!     + `core/src/p48.rs` dual-head correction + CleanGate + isolated OLA synthesis.
//!   - Core 2 (1 dedicated `P48SingWorker` thread): Folded private singing `priv_*.onnx`
//!     + combined `p48_gate_heads.onnx` (`z_pf`, `h_gate_out`, `presence`, `interference`).

use anyhow::{Context, Result};
use audio_core::{
    Frame, HOP,
    p44::{P44_ACOUSTIC_DIM, P44_BINS, P44_DF, P44_ERB, P44_TAPS, P44ForceMode, P44RouteWeights},
    p45::P45Thresholds,
    p47::{
        P47_ACOUSTIC_DIM, P47AcousticExtractor, P47DualGateConfig, P47DualGateState,
        p47_apply_clean_identity_filters, p47_compute_route_weights, p47_mix_isolated_waveforms,
    },
    p48::{P48CorrectionMode, P48ErbMap, p48_apply_dual_head_correction},
    pcm,
};
use df::{Complex32 as C, DFState};
use std::{fs, path::Path, time::Instant};

use crate::{
    filter::Filter,
    p47_sys::{PhysicalCoreTopology, ThreadAffinityGuard, query_physical_topology, sha256_bytes},
    p48_conv_ops::P47RouterFast,
    p48_dfn3_fast::{LowRankGruDeltas6, SharedGruWeights6, StockFastRef},
    p48_gru::{G3H_HALF, H256, H512, gru_update_half},
    p48_worker::P48DualEngine,
    wav,
};

pub(crate) struct DualHopOutputs {
    pub(crate) stock_emb: [f32; H512],
    pub(crate) stock_gains: [f32; P44_ERB],
    pub(crate) stock_weights: [f32; P44_DF * P44_TAPS * 2],
    pub(crate) m0: [f32; P44_ERB],
    pub(crate) c0: [f32; P44_DF * P44_TAPS * 2],
    pub(crate) z_pf: [f32; 2],
    pub(crate) presence: [f32; P44_ERB],
    pub(crate) interference: [f32; P44_ERB],
    pub(crate) states_finite: bool,
    pub(crate) stock_ms: f64,
    pub(crate) sing_ms: f64,
    pub(crate) gate_heads_ms: f64,
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn eval_dual_gru_half(
    grus: &SharedGruWeights6,
    deltas: &LowRankGruDeltas6,
    idx: usize,
    half: usize,
    x_s: &[f32; H512],
    x_p: &[f32; H512],
    h_s_prev: &[f32; H512],
    h_p_prev: &[f32; H512],
    h_s_out: &mut [f32; H256],
    h_p_out: &mut [f32; H256],
    use_avx2: bool,
) {
    let gw = &grus.grus[idx];
    let gd = &deltas.deltas[idx];
    let (bw_p, br_p) = if half == 0 {
        (&gd.bw_lo, &gd.br_lo)
    } else {
        (&gd.bw_hi, &gd.br_hi)
    };
    let mut wx_s = [0.0f32; G3H_HALF];
    let mut wx_p = [0.0f32; G3H_HALF];
    let mut rh_s = [0.0f32; G3H_HALF];
    let mut rh_p = [0.0f32; G3H_HALF];

    gw.gemv2_half(false, half, x_s, x_p, bw_p, &mut wx_s, &mut wx_p, use_avx2);
    gd.dw.add_half(half, x_p, &mut wx_p, use_avx2);

    gw.gemv2_half(
        true, half, h_s_prev, h_p_prev, br_p, &mut rh_s, &mut rh_p, use_avx2,
    );
    gd.dr.add_half(half, h_p_prev, &mut rh_p, use_avx2);

    let off = half * H256;
    gru_update_half(&wx_s, &rh_s, &h_s_prev[off..off + H256], h_s_out);
    gru_update_half(&wx_p, &rh_p, &h_p_prev[off..off + H256], h_p_out);
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn eval_dual_gru_both(
    grus: &SharedGruWeights6,
    deltas: &LowRankGruDeltas6,
    idx: usize,
    xs: &[f32; H512],
    xp: &[f32; H512],
    h_s: &mut [f32; H512],
    h_p: &mut [f32; H512],
    use_avx2: bool,
) {
    let mut hs_lo = [0.0f32; H256];
    let mut hp_lo = [0.0f32; H256];
    let mut hs_hi = [0.0f32; H256];
    let mut hp_hi = [0.0f32; H256];
    eval_dual_gru_half(
        grus, deltas, idx, 0, xs, xp, h_s, h_p, &mut hs_lo, &mut hp_lo, use_avx2,
    );
    eval_dual_gru_half(
        grus, deltas, idx, 1, xs, xp, h_s, h_p, &mut hs_hi, &mut hp_hi, use_avx2,
    );
    h_s[..H256].copy_from_slice(&hs_lo);
    h_s[H256..].copy_from_slice(&hs_hi);
    h_p[..H256].copy_from_slice(&hp_lo);
    h_p[H256..].copy_from_slice(&hp_hi);
}

type Spectrum = [C; P44_BINS];

#[derive(Debug, Clone, Copy, Default)]
pub struct P48HopBreakdown {
    pub stock_ms: f64,
    pub router_ms: f64,
    pub sing_ms: f64,
    pub gate_heads_ms: f64,
    pub corr_ms: f64,
    pub dsp_ms: f64,
    pub total_ms: f64,
    pub raw_nonfinite: bool,
    pub z_route: [f32; 3],
    pub rescue_bands: u8,
    pub supp_bands: u8,
    pub neutral_bands: u8,
    pub mutual_excl_violation: bool,
    pub band_decisions: [u8; P44_ERB],
}

#[inline]
fn all_finite(xs: &[f32]) -> bool {
    xs.iter().all(|v| v.is_finite())
}

pub struct P48Filter {
    pub(crate) arm: String,
    pub(crate) correction_mode: P48CorrectionMode,
    gate_cfg: P47DualGateConfig,
    gate_state: P47DualGateState,
    thresholds: P45Thresholds,
    enable_mute: bool,
    pub(crate) dual: Box<P48DualEngine>,
    pub(crate) topology: PhysicalCoreTopology,
    pub(crate) main_affinity: ThreadAffinityGuard,
    router: P47RouterFast,
    stock_fft: DFState,
    sing_fft: DFState,
    erb_map: P48ErbMap,
    mean: [f32; P44_ERB],
    unit: [f32; P44_DF],
    history: [Spectrum; P44_TAPS],
    spec_pairs: [[[f32; 2]; P44_BINS]; P44_TAPS],
    ac_ext: P47AcousticExtractor,
    ac_buf: [f32; P47_ACOUSTIC_DIM],
}

impl P48Filter {
    pub fn load(
        assets_dir: &Path,
        bundle_dir: &Path,
        enable_mute: bool,
        parallel_branch: bool,
        high_priority: bool,
    ) -> Result<Box<Self>> {
        let meta_path = bundle_dir.join("p48_meta.json");
        let meta_raw = fs::read_to_string(&meta_path)
            .with_context(|| format!("Read {}", meta_path.display()))?;
        let meta: serde_json::Value = serde_json::from_str(&meta_raw)?;
        let arm = meta["arm"].as_str().unwrap_or("P48_DualHead").to_string();
        let mode_s = meta["correction_mode"].as_str().unwrap_or("both");
        let correction_mode = P48CorrectionMode::from_str_name(mode_s)
            .ok_or_else(|| anyhow::anyhow!("Unknown Phase 48 correction_mode '{mode_s}'"))?;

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

        let router = P47RouterFast::load(&bundle_dir.join("p47_router.onnx"))?;
        let topology = query_physical_topology();
        let main_affinity = if parallel_branch {
            ThreadAffinityGuard::pin(topology.main_core_mask)
        } else {
            ThreadAffinityGuard::pin(None)
        };
        let dual = P48DualEngine::load(
            assets_dir,
            bundle_dir,
            parallel_branch,
            high_priority,
            topology.worker_core_mask,
        )?;

        let stock_fft = DFState::default();
        let sing_fft = DFState::default();
        let erb_map = P48ErbMap::from_widths(&sing_fft.erb);

        Ok(Box::new(Self {
            arm,
            correction_mode,
            gate_cfg,
            gate_state: P47DualGateState::new(),
            thresholds,
            enable_mute,
            dual,
            topology,
            main_affinity,
            router,
            stock_fft,
            sing_fft,
            erb_map,
            mean: std::array::from_fn(|i| -60. - 30. * i as f32 / 31.),
            unit: std::array::from_fn(|i| 0.001 - 0.0009 * i as f32 / 95.),
            history: [[C::default(); P44_BINS]; P44_TAPS],
            spec_pairs: [[[0.0; 2]; P44_BINS]; P44_TAPS],
            ac_ext: P47AcousticExtractor::new(),
            ac_buf: [0.0; P47_ACOUSTIC_DIM],
        }))
    }

    pub fn worker_thread_count(&self) -> usize {
        usize::from(self.dual.parallel_active())
    }

    pub fn parallel_active(&self) -> bool {
        self.dual.parallel_active()
    }

    pub fn reset(&mut self) -> Result<()> {
        self.dual.reset()?;
        self.router.reset();
        self.gate_state.reset();
        self.stock_fft.reset();
        self.sing_fft.reset();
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
    ) -> Result<(Frame, P44RouteWeights, P48HopBreakdown)> {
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
        let dsp_pre_ms = t_dsp0.elapsed().as_secs_f64() * 1000.0;

        let mut z_route = [0.0f32; 3];
        let mut router_ms = 0.0f64;
        let router = &mut self.router;
        let ac168_slice = &self.ac_buf[..P44_ACOUSTIC_DIM];

        let dual_out = self
            .dual
            .run_hop(&bands, &feat_spec, &self.ac_buf, |emb_s| {
                let t_rt = Instant::now();
                z_route = router.run_hop(emb_s, ac168_slice);
                router_ms = t_rt.elapsed().as_secs_f64() * 1000.0;
                Ok(())
            })?;

        let t_dsp1 = Instant::now();
        let y_stock_raw = Self::synthesize_spec(
            &mut self.stock_fft,
            &self.history,
            &dual_out.stock_gains,
            &dual_out.stock_weights,
        );
        let y_stock_pcm = y_stock_raw.map(pcm);
        let dsp_mid_ms = t_dsp1.elapsed().as_secs_f64() * 1000.0;

        let t_corr = Instant::now();
        let mut m_v = [0.0f32; P44_ERB];
        let mut c_v = [0.0f32; P44_DF * P44_TAPS * 2];
        let ctrl = p48_apply_dual_head_correction(
            &dual_out.m0,
            &dual_out.c0,
            &self.spec_pairs,
            &dual_out.presence,
            &dual_out.interference,
            &self.erb_map,
            self.correction_mode,
            &mut m_v,
            &mut c_v,
        );
        let corr_ms = t_corr.elapsed().as_secs_f64() * 1000.0;

        let mut rescue_bands = 0u8;
        let mut supp_bands = 0u8;
        let mut neutral_bands = 0u8;
        let mut mutual_excl_violation = false;
        let mut band_decisions = [0u8; P44_ERB];
        for (b, slot) in band_decisions.iter_mut().enumerate() {
            let is_rescue = ctrl.f[b] > 0.0;
            let is_supp = ctrl.a[b] < 1.0;
            if is_rescue && is_supp {
                mutual_excl_violation = true;
                *slot = 3;
            } else if is_rescue {
                rescue_bands += 1;
                *slot = 1;
            } else if is_supp {
                supp_bands += 1;
                *slot = 2;
            } else {
                neutral_bands += 1;
                *slot = 0;
            }
        }

        let t_dsp2 = Instant::now();
        let rw = p47_compute_route_weights(
            dual_out.z_pf[0],
            dual_out.z_pf[1],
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

        let raw_nonfinite = !(all_finite(&dual_out.stock_emb)
            && all_finite(&dual_out.stock_gains)
            && all_finite(&dual_out.stock_weights)
            && all_finite(&dual_out.m0)
            && all_finite(&dual_out.c0)
            && all_finite(&dual_out.presence)
            && all_finite(&dual_out.interference)
            && all_finite(&m_v)
            && all_finite(&c_v)
            && all_finite(&dual_out.z_pf)
            && all_finite(&z_route)
            && all_finite(&y_stock_raw)
            && all_finite(&y_sing_raw)
            && dual_out.states_finite
            && self.router.states_finite());

        let mut out_frame = [0.0f32; HOP];
        p47_mix_isolated_waveforms(&y_stock_raw, &y_stock_pcm, &y_sing_raw, &rw, &mut out_frame);
        let dsp_post_ms = t_dsp2.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        Ok((
            out_frame,
            rw,
            P48HopBreakdown {
                stock_ms: dual_out.stock_ms,
                router_ms,
                sing_ms: dual_out.sing_ms,
                gate_heads_ms: dual_out.gate_heads_ms,
                corr_ms,
                dsp_ms: dsp_pre_ms + dsp_mid_ms + dsp_post_ms,
                total_ms,
                raw_nonfinite,
                z_route,
                rescue_bands,
                supp_bands,
                neutral_bands,
                mutual_excl_violation,
                band_decisions,
            },
        ))
    }
}

pub(crate) fn render_p48_wav(
    p48: &mut P48Filter,
    in_p: &Path,
    out_p: &Path,
    wav_mode: &str,
    fmode: P44ForceMode,
) -> Result<serde_json::Value> {
    let samples = wav::read(in_p, 48_000, 60)?;
    let n = samples.len();
    let n_hops = n.div_ceil(HOP);
    let mut rendered = Vec::with_capacity((n_hops + 1) * HOP);
    let mut raw_nf = 0usize;
    let mut rescue_total = 0u64;
    let mut supp_total = 0u64;
    let mut neutral_total = 0u64;
    let mut me_viol = 0u64;
    let mut route_class_hops = [0u64; 4];
    let mut decision_trace = Vec::with_capacity((n_hops + 1) * P44_ERB);
    let mut route_class_trace = Vec::with_capacity(n_hops + 1);
    let mut route_weights_q1000 = Vec::with_capacity((n_hops + 1) * 6);
    let mut route_weights_sum = [0.0f64; 3];
    for h in 0..=n_hops {
        let mut fr = [0.0f32; HOP];
        let start = h * HOP;
        if start < n {
            let take = (n - start).min(HOP);
            fr[..take].copy_from_slice(&samples[start..start + take]);
        }
        let (y, rw, br) = p48.process_hop(&fr, fmode)?;
        if br.raw_nonfinite {
            raw_nf += 1;
        }
        rescue_total += u64::from(br.rescue_bands);
        supp_total += u64::from(br.supp_bands);
        neutral_total += u64::from(br.neutral_bands);
        if br.mutual_excl_violation {
            me_viol += 1;
        }
        decision_trace.extend_from_slice(&br.band_decisions);
        for (i, w) in [rw.w_b, rw.w_v, rw.w_m].iter().enumerate() {
            route_weights_sum[i] += f64::from(*w);
            let q = (w.clamp(0.0, 1.0) * 1000.0).round() as u16;
            route_weights_q1000.extend_from_slice(&q.to_le_bytes());
        }
        let rcls: u8 = if rw.w_b == 1.0 && rw.w_v == 0.0 && rw.w_m == 0.0 {
            0
        } else if rw.w_v >= 0.999 {
            1
        } else if rw.w_m >= 0.999 {
            2
        } else {
            3
        };
        route_class_hops[rcls as usize] += 1;
        route_class_trace.push(rcls);
        rendered.extend_from_slice(&y);
    }
    let aligned = &rendered[HOP..HOP + n];
    wav::write_f32_at_rate(out_p, 48_000, aligned)?;
    let distinct_routes = route_class_hops.iter().filter(|&&c| c > 0).count();
    let denom = (n_hops + 1) as f64;
    Ok(serde_json::json!({
        "phase": "48",
        "arm": p48.arm,
        "correction_mode": p48.correction_mode.as_str(),
        "parallel_branch_active": p48.parallel_active(),
        "wav_mode": wav_mode,
        "wav_in": in_p.display().to_string(),
        "wav_out": out_p.display().to_string(),
        "samples": n,
        "raw_nonfinite_hops": raw_nf,
        "rescue_band_hops": rescue_total,
        "supp_band_hops": supp_total,
        "neutral_band_hops": neutral_total,
        "mutual_excl_violations": me_viol,
        "distinct_routes": distinct_routes,
        "route_class_hops": {
            "stock": route_class_hops[0],
            "vocal": route_class_hops[1],
            "mute": route_class_hops[2],
            "blended": route_class_hops[3],
        },
        "route_weights_mean": [
            route_weights_sum[0] / denom,
            route_weights_sum[1] / denom,
            route_weights_sum[2] / denom,
        ],
        "decision_trace_sha256": sha256_bytes(&decision_trace),
        "route_class_trace_sha256": sha256_bytes(&route_class_trace),
        "route_weights_q1000_sha256": sha256_bytes(&route_weights_q1000),
    }))
}

pub(crate) fn run_per_run_func_check_p48(
    p48: &mut P48Filter,
    stock_fast: &mut StockFastRef,
    legacy_tract: &mut Filter,
    probe_frames: &[Frame],
) -> Result<serde_json::Value> {
    let n_base = probe_frames.len().min(60);
    p48.reset()?;
    stock_fast.reset();
    legacy_tract.reset()?;
    let mut stock_mm = 0usize;
    let mut legacy_max_diff = 0.0f32;
    let mut raw_nf = 0usize;
    let mut me_viol = 0usize;
    for fr in &probe_frames[..n_base] {
        let y_fast = stock_fast.process(fr);
        let y_leg = legacy_tract.process(fr)?;
        let (y_p48, _, br) = p48.process_hop(fr, P44ForceMode::Base)?;
        if br.raw_nonfinite {
            raw_nf += 1;
        }
        if br.mutual_excl_violation {
            me_viol += 1;
        }
        for (&a, &b) in y_fast.iter().zip(&y_p48) {
            if a.to_bits() != b.to_bits() {
                stock_mm += 1;
            }
        }
        for (&a, &b) in y_leg.iter().zip(&y_p48) {
            legacy_max_diff = legacy_max_diff.max((a - b).abs());
        }
    }

    p48.reset()?;
    stock_fast.reset();
    let mut post_switch_mm = 0usize;
    let route_cycle = [
        P44ForceMode::Base,
        P44ForceMode::VocalExpert,
        P44ForceMode::CleanIdentity,
        P44ForceMode::Mute,
        P44ForceMode::VocalExpert,
        P44ForceMode::Base,
    ];
    for (h, fr) in probe_frames[..n_base].iter().enumerate() {
        let y_fast = stock_fast.process(fr);
        let mode = route_cycle[(h / 5) % route_cycle.len()];
        let (y_p48, _, br) = p48.process_hop(fr, mode)?;
        if br.raw_nonfinite {
            raw_nf += 1;
        }
        if br.mutual_excl_violation {
            me_viol += 1;
        }
        if mode == P44ForceMode::Base {
            for (&a, &b) in y_fast.iter().zip(&y_p48) {
                if a.to_bits() != b.to_bits() {
                    post_switch_mm += 1;
                }
            }
        }
    }

    p48.reset()?;
    let mut clean_id_err = 0.0f32;
    let n_cid = probe_frames.len().min(12);
    for (h, fr) in probe_frames[..n_cid].iter().enumerate() {
        let (y_id, _, br) = p48.process_hop(fr, P44ForceMode::CleanIdentity)?;
        if br.raw_nonfinite {
            raw_nf += 1;
        }
        if h >= 1 {
            for (&a, &b) in y_id.iter().zip(&probe_frames[h - 1]) {
                clean_id_err = clean_id_err.max((a - b).abs());
            }
        }
    }

    p48.reset()?;
    let mut mute_max = 0.0f32;
    for fr in &probe_frames[..probe_frames.len().min(6)] {
        let (y_m, _, br) = p48.process_hop(fr, P44ForceMode::Mute)?;
        if br.raw_nonfinite {
            raw_nf += 1;
        }
        for &v in &y_m {
            mute_max = mute_max.max(v.abs());
        }
    }

    let pass = stock_mm == 0
        && post_switch_mm == 0
        && legacy_max_diff.is_finite()
        && legacy_max_diff <= 1e-5
        && clean_id_err.is_finite()
        && clean_id_err <= 1e-5
        && mute_max == 0.0
        && raw_nf == 0
        && me_viol == 0;
    Ok(serde_json::json!({
        "pass": pass,
        "stock_bit_exact_mismatches": stock_mm,
        "stock_post_switch_bit_exact_mismatches": post_switch_mm,
        "stock_legacy_tract_max_abs_diff": legacy_max_diff,
        "clean_identity_max_err": clean_id_err,
        "mute_max_abs": mute_max,
        "raw_nonfinite_hops": raw_nf,
        "mutual_excl_violations": me_viol,
    }))
}
