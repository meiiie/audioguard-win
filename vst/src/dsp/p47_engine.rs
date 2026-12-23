//! Pure-Rust zero-allocation Phase 47 Engine (`P47_C1` & `P47_B1`).
//!
//! Runs Immutable Stock `DFN3-LL` + Private Folded `DFN3-LL` + `P47RouterNet` (GRU-96) +
//! `P47GateNet` (GRU-64) + `audio_core::p47` Dual-Branch CleanGate & Isolated-OLA waveform
//! mixing with ZERO external runtime DLLs, ZERO extra crates, and ZERO per-hop heap allocations.

#![forbid(unsafe_code)]

use std::path::Path;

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

use super::backend::{HopOptions, HopReport};
use super::cough_guard::CoughGuard;
use super::dfn3_conv::{DF_BINS, DF_TAPS, ERB_BANDS};
use super::dfn3_core::Dfn3Core;
use super::p47_heads::{P47GateNet, P47RouterNet, load_p47_meta};
use super::p47_worker::P47PrivWorker;
use super::voice_chain::VoiceChain;
use super::voice_lock::VoiceLock;
use crate::domain::{ShieldMode, VoiceprintBlob};

const SPEC_BINS: usize = P44_BINS;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveBranch {
    None,
    StockOnly,
    SingOnly,
    AutoDual,
}

pub struct P47Engine {
    stock: Box<Dfn3Core>,
    priv_worker: P47PrivWorker,
    router: Box<P47RouterNet>,
    gate_cfg: P47DualGateConfig,
    gate_state: P47DualGateState,
    thresholds: P45Thresholds,
    fft: DFState,
    analysis_mem: [f32; HOP],
    stock_syn_mem: [f32; HOP],
    sing_syn_mem: [f32; HOP],
    analysis_scratch: Vec<C>,
    synthesis_scratch: Vec<C>,
    mean: [f32; ERB_BANDS],
    unit: [f32; DF_BINS],
    history: [[C; SPEC_BINS]; DF_TAPS],
    ac_ext: P47AcousticExtractor,
    ac_buf: [f32; P47_ACOUSTIC_DIM],
    last_branch: ActiveBranch,
    prev_out: Frame,
    cough_guard: CoughGuard,
    voice_lock: VoiceLock,
    voice_chain: VoiceChain,
}

impl P47Engine {
    pub fn load(stock_ll_dir: &Path, p47_bundle_dir: &Path) -> Result<Box<Self>, String> {
        Self::load_with_router(stock_ll_dir, p47_bundle_dir, None)
    }

    pub fn load_with_router(
        stock_ll_dir: &Path,
        p47_bundle_dir: &Path,
        fallback_router_path: Option<&Path>,
    ) -> Result<Box<Self>, String> {
        let stock = Dfn3Core::load_dir(stock_ll_dir)?;
        let priv_core = Dfn3Core::load_files(
            &p47_bundle_dir.join("priv_enc.onnx"),
            &p47_bundle_dir.join("priv_erb_dec.onnx"),
            &p47_bundle_dir.join("priv_df_dec.onnx"),
        )?;
        let mut router = P47RouterNet::load(&p47_bundle_dir.join("p47_router.onnx"))?;
        if router.is_untrained_zero()
            && let Some(alt_path) = fallback_router_path
            && let Ok(trained) = P47RouterNet::load(alt_path)
            && !trained.is_untrained_zero()
        {
            router = trained;
        }
        let gate = P47GateNet::load(&p47_bundle_dir.join("p47_gate.onnx"))?;
        let (gate_cfg, thresholds) = load_p47_meta(&p47_bundle_dir.join("p47_meta.json"));

        let fft = DFState::default();
        let analysis_scratch = fft.fft_forward.make_scratch_vec();
        let synthesis_scratch = fft.fft_inverse.make_scratch_vec();

        Ok(Box::new(Self {
            stock,
            priv_worker: P47PrivWorker::spawn(priv_core, gate),
            router,
            gate_cfg,
            gate_state: P47DualGateState::new(),
            thresholds,
            fft,
            analysis_mem: [0.0; HOP],
            stock_syn_mem: [0.0; HOP],
            sing_syn_mem: [0.0; HOP],
            analysis_scratch,
            synthesis_scratch,
            mean: std::array::from_fn(|i| -60.0 - 30.0 * i as f32 / 31.0),
            unit: std::array::from_fn(|i| 0.001 - 0.0009 * i as f32 / 95.0),
            history: [[C::default(); SPEC_BINS]; DF_TAPS],
            ac_ext: P47AcousticExtractor::new(),
            ac_buf: [0.0; P47_ACOUSTIC_DIM],
            last_branch: ActiveBranch::None,
            prev_out: [0.0; HOP],
            cough_guard: CoughGuard::new(),
            voice_lock: VoiceLock::new(),
            voice_chain: VoiceChain::new(),
        }))
    }

    pub fn reset(&mut self) {
        self.stock.reset();
        self.priv_worker.reset();
        self.router.reset();
        self.gate_state.reset();
        self.fft.reset();
        self.analysis_mem.fill(0.0);
        self.stock_syn_mem.fill(0.0);
        self.sing_syn_mem.fill(0.0);
        self.mean = std::array::from_fn(|i| -60.0 - 30.0 * i as f32 / 31.0);
        self.unit = std::array::from_fn(|i| 0.001 - 0.0009 * i as f32 / 95.0);
        self.history.fill([C::default(); SPEC_BINS]);
        self.ac_ext.reset();
        self.ac_buf.fill(0.0);
        self.last_branch = ActiveBranch::None;
        self.prev_out.fill(0.0);
        self.cough_guard.reset();
        self.voice_lock.reset();
        self.voice_chain.reset();
    }

    pub fn set_voiceprint(&mut self, vp: Option<VoiceprintBlob>) {
        self.voice_lock.set_voiceprint(vp);
    }

    fn analysis_and_features(&mut self, input: &Frame) -> ([f32; ERB_BANDS], [f32; DF_BINS * 2]) {
        self.history.rotate_left(1);
        let mut buf = [0.0f32; HOP * 2];
        for i in 0..HOP {
            buf[i] = self.analysis_mem[i] * self.fft.window[i];
            buf[HOP + i] = input[i] * self.fft.window[HOP + i];
        }
        self.analysis_mem = *input;
        let mut spec = [C::default(); SPEC_BINS];
        let _ = self.fft.fft_forward.process_with_scratch(
            &mut buf,
            &mut spec,
            &mut self.analysis_scratch,
        );
        let norm = self.fft.wnorm;
        for x in &mut spec {
            *x *= norm;
        }
        self.history[DF_TAPS - 1] = spec;

        let spec_pairs: [[f32; 2]; SPEC_BINS] = std::array::from_fn(|i| [spec[i].re, spec[i].im]);
        self.ac_ext
            .extract_hop(input, &spec_pairs, &self.fft.erb, &mut self.ac_buf);

        let mut bands = [0.0f32; ERB_BANDS];
        df::compute_band_corr(&mut bands, &spec, &spec, &self.fft.erb);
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
        (bands, feat_spec)
    }

    fn build_filtered_spec(
        erb: &[usize],
        history: &[[C; SPEC_BINS]; DF_TAPS],
        gains: &[f32; P44_ERB],
        weights: &[f32; P44_DF * P44_TAPS * 2],
    ) -> [C; SPEC_BINS] {
        let mut enhanced = history[DF_TAPS - 1];
        let mut offset = 0usize;
        for (&width, &gain) in erb.iter().zip(gains) {
            for x in &mut enhanced[offset..offset + width] {
                *x *= gain;
            }
            offset += width;
        }
        for (bin, out) in enhanced[..DF_BINS].iter_mut().enumerate() {
            *out = C::default();
            for (tap, prev) in history.iter().enumerate() {
                let idx = 2 * (bin * DF_TAPS + tap);
                *out += prev[bin] * C::new(weights[idx], weights[idx + 1]);
            }
        }
        enhanced[0].im = 0.0;
        enhanced[HOP].im = 0.0;
        enhanced
    }

    fn synthesize_into(
        fft: &DFState,
        scratch: &mut [C],
        syn_mem: &mut [f32; HOP],
        spec: &mut [C; SPEC_BINS],
        out: &mut Frame,
    ) {
        spec[0].im = 0.0;
        spec[HOP].im = 0.0;
        let mut x = [0.0f32; HOP * 2];
        let _ = fft.fft_inverse.process_with_scratch(spec, &mut x, scratch);
        for (xi, &wi) in x.iter_mut().zip(&fft.window) {
            *xi *= wi;
        }
        for i in 0..HOP {
            out[i] = x[i] + syn_mem[i];
            syn_mem[i] = x[HOP + i];
        }
    }

    /// Raw Phase 47 hop without post-HPF/limiter/cough/voice-lock (for exact parity testing).
    pub fn process_hop_raw_p47(
        &mut self,
        input: &Frame,
        force_mode: P44ForceMode,
        enable_mute: bool,
    ) -> (Frame, P44RouteWeights) {
        let (bands, feat_spec) = self.analysis_and_features(input);
        self.priv_worker.submit(&bands, &feat_spec, &self.ac_buf);
        let (s_gains, s_weights, emb_stock) = self.stock.step(&bands, &feat_spec);
        let ac168: &[f32; P44_ACOUSTIC_DIM] = self.ac_buf[..P44_ACOUSTIC_DIM]
            .try_into()
            .unwrap_or(&[0.0; P44_ACOUSTIC_DIM]);
        let z_route = self.router.step(&emb_stock, ac168);
        let (m_v, c_v, z_pf) = self.priv_worker.wait();
        let rw = p47_compute_route_weights(
            z_pf[0],
            z_pf[1],
            &z_route,
            &self.gate_cfg,
            &mut self.gate_state,
            &self.thresholds,
            enable_mute,
            force_mode,
        );
        let mut m_hold = [0.0f32; P44_ERB];
        let mut c_hold = [0.0f32; P44_DF * P44_TAPS * 2];
        p47_apply_clean_identity_filters(&m_v, &c_v, rw.d_proc, &mut m_hold, &mut c_hold);

        let mut stock_spec =
            Self::build_filtered_spec(&self.fft.erb, &self.history, &s_gains, &s_weights);
        let mut sing_spec =
            Self::build_filtered_spec(&self.fft.erb, &self.history, &m_hold, &c_hold);

        let mut y_stock_raw = [0.0f32; HOP];
        let mut y_sing_raw = [0.0f32; HOP];
        Self::synthesize_into(
            &self.fft,
            &mut self.synthesis_scratch,
            &mut self.stock_syn_mem,
            &mut stock_spec,
            &mut y_stock_raw,
        );
        Self::synthesize_into(
            &self.fft,
            &mut self.synthesis_scratch,
            &mut self.sing_syn_mem,
            &mut sing_spec,
            &mut y_sing_raw,
        );
        let y_stock_pcm = y_stock_raw.map(pcm);
        let mut out = [0.0f32; HOP];
        p47_mix_isolated_waveforms(&y_stock_raw, &y_stock_pcm, &y_sing_raw, &rw, &mut out);
        (out, rw)
    }

    fn sync_branch_transition(&mut self, next: ActiveBranch) -> bool {
        if self.last_branch == next {
            return false;
        }
        let switched = self.last_branch != ActiveBranch::None;
        let need_stock = matches!(next, ActiveBranch::StockOnly | ActiveBranch::AutoDual);
        let had_stock = matches!(
            self.last_branch,
            ActiveBranch::StockOnly | ActiveBranch::AutoDual
        );
        let need_sing = matches!(next, ActiveBranch::SingOnly | ActiveBranch::AutoDual);
        let had_sing = matches!(
            self.last_branch,
            ActiveBranch::SingOnly | ActiveBranch::AutoDual
        );
        if need_stock && !had_stock {
            self.stock.reset();
            self.stock_syn_mem.fill(0.0);
        }
        if need_sing && !had_sing {
            self.priv_worker.reset();
            self.gate_state.reset();
            self.sing_syn_mem.fill(0.0);
        }
        if next == ActiveBranch::AutoDual && self.last_branch != ActiveBranch::AutoDual {
            self.router.reset();
        }
        self.last_branch = next;
        switched
    }

    fn run_stock_branch(
        &mut self,
        input: &Frame,
        bands: &[f32; ERB_BANDS],
        feat_spec: &[f32; DF_BINS * 2],
        run_guard: bool,
        strict_gate: bool,
    ) -> (Frame, bool) {
        let (g, w, _) = self.stock.step(bands, feat_spec);
        let mut sp = Self::build_filtered_spec(&self.fft.erb, &self.history, &g, &w);
        let ca = run_guard
            && self
                .cough_guard
                .process_frame_ext(input, &mut sp, strict_gate)
                .1;
        let mut y = [0.0f32; HOP];
        Self::synthesize_into(
            &self.fft,
            &mut self.synthesis_scratch,
            &mut self.stock_syn_mem,
            &mut sp,
            &mut y,
        );
        (y, ca)
    }

    fn run_sing_branch(
        &mut self,
        input: &Frame,
        bands: &[f32; ERB_BANDS],
        feat_spec: &[f32; DF_BINS * 2],
        run_guard: bool,
        strict_gate: bool,
    ) -> (Frame, bool) {
        self.priv_worker.submit(bands, feat_spec, &self.ac_buf);
        let (m_v, c_v, z_pf) = self.priv_worker.wait();
        let rw = p47_compute_route_weights(
            z_pf[0],
            z_pf[1],
            &[0.0; 3],
            &self.gate_cfg,
            &mut self.gate_state,
            &self.thresholds,
            false,
            P44ForceMode::VocalExpert,
        );
        let (mut m_h, mut c_h) = ([0.0f32; P44_ERB], [0.0f32; P44_DF * P44_TAPS * 2]);
        p47_apply_clean_identity_filters(&m_v, &c_v, rw.d_proc, &mut m_h, &mut c_h);
        let mut sp = Self::build_filtered_spec(&self.fft.erb, &self.history, &m_h, &c_h);
        let ca = run_guard
            && self
                .cough_guard
                .process_frame_ext(input, &mut sp, strict_gate)
                .1;
        let mut y = [0.0f32; HOP];
        Self::synthesize_into(
            &self.fft,
            &mut self.synthesis_scratch,
            &mut self.sing_syn_mem,
            &mut sp,
            &mut y,
        );
        (y, ca)
    }

    fn run_auto_dual_branch(
        &mut self,
        input: &Frame,
        bands: &[f32; ERB_BANDS],
        feat_spec: &[f32; DF_BINS * 2],
        run_guard: bool,
        strict_gate: bool,
    ) -> (Frame, bool) {
        self.priv_worker.submit(bands, feat_spec, &self.ac_buf);
        let (s_g, s_w, emb_stock) = self.stock.step(bands, feat_spec);
        let ac168: &[f32; P44_ACOUSTIC_DIM] = self.ac_buf[..P44_ACOUSTIC_DIM]
            .try_into()
            .unwrap_or(&[0.0; P44_ACOUSTIC_DIM]);
        let z_route = self.router.step(&emb_stock, ac168);
        let (m_v, c_v, z_pf) = self.priv_worker.wait();
        let rw = p47_compute_route_weights(
            z_pf[0],
            z_pf[1],
            &z_route,
            &self.gate_cfg,
            &mut self.gate_state,
            &self.thresholds,
            false,
            P44ForceMode::Auto,
        );
        let (mut m_h, mut c_h) = ([0.0f32; P44_ERB], [0.0f32; P44_DF * P44_TAPS * 2]);
        p47_apply_clean_identity_filters(&m_v, &c_v, rw.d_proc, &mut m_h, &mut c_h);
        let mut s_sp = Self::build_filtered_spec(&self.fft.erb, &self.history, &s_g, &s_w);
        let mut v_sp = Self::build_filtered_spec(&self.fft.erb, &self.history, &m_h, &c_h);
        let ca = if run_guard {
            let (cg_gain, active) =
                self.cough_guard
                    .process_frame_ext(input, &mut s_sp, strict_gate);
            if cg_gain < 0.999 {
                for c in &mut v_sp {
                    *c *= cg_gain;
                }
            }
            active
        } else {
            false
        };
        let (mut y_stock_raw, mut y_sing_raw) = ([0.0f32; HOP], [0.0f32; HOP]);
        Self::synthesize_into(
            &self.fft,
            &mut self.synthesis_scratch,
            &mut self.stock_syn_mem,
            &mut s_sp,
            &mut y_stock_raw,
        );
        Self::synthesize_into(
            &self.fft,
            &mut self.synthesis_scratch,
            &mut self.sing_syn_mem,
            &mut v_sp,
            &mut y_sing_raw,
        );
        let y_stock_pcm = y_stock_raw.map(pcm);
        let mut mixed = [0.0f32; HOP];
        p47_mix_isolated_waveforms(&y_stock_raw, &y_stock_pcm, &y_sing_raw, &rw, &mut mixed);
        (mixed, ca)
    }

    pub fn process_hop_opts(&mut self, input: &Frame, opts: HopOptions) -> HopReport {
        let mix_c = opts.mix.clamp(0.0, 1.0);
        let branch = match opts.mode {
            ShieldMode::Speech => ActiveBranch::StockOnly,
            ShieldMode::Universal => ActiveBranch::AutoDual,
            ShieldMode::SingingV6 | ShieldMode::SingingV7 => ActiveBranch::SingOnly,
        };
        let switched = self.sync_branch_transition(branch);
        let (bands, feat_spec) = self.analysis_and_features(input);
        let raw_spec = self.history[DF_TAPS - 1];
        let run_guard = (opts.cough_guard || opts.strict_gate) && mix_c > 0.01;
        let (mut out, cough_active) = match branch {
            ActiveBranch::StockOnly => {
                self.run_stock_branch(input, &bands, &feat_spec, run_guard, opts.strict_gate)
            }
            ActiveBranch::SingOnly => {
                self.run_sing_branch(input, &bands, &feat_spec, run_guard, opts.strict_gate)
            }
            ActiveBranch::AutoDual | ActiveBranch::None => {
                self.run_auto_dual_branch(input, &bands, &feat_spec, run_guard, opts.strict_gate)
            }
        };
        if switched {
            let inv = std::f32::consts::PI / HOP as f32;
            for (i, (y, &prev)) in out.iter_mut().zip(&self.prev_out).enumerate() {
                let w = 0.5 * (1.0 - ((i as f32 + 0.5) * inv).cos());
                *y = (1.0 - w) * prev + w * *y;
            }
        }
        self.prev_out = out;

        let att_alpha = if opts.att_lim_db >= 99.5 {
            0.0
        } else {
            10.0f32.powf(-opts.att_lim_db.clamp(6.0, 100.0) / 20.0)
        };
        let dry_alpha = (1.0 - mix_c) + mix_c * att_alpha;
        if dry_alpha > 1e-6 {
            let wet = 1.0 - dry_alpha;
            for (y, &x) in out.iter_mut().zip(input) {
                *y = wet * *y + dry_alpha * x;
            }
        }
        let hpf_out = self.voice_chain.filter_hpf(&out);
        if mix_c >= 0.999 {
            out = hpf_out;
        } else if mix_c > 0.001 {
            let dry = 1.0 - mix_c;
            for (dst, &hf) in out.iter_mut().zip(&hpf_out) {
                *dst = *dst * dry + hf * mix_c;
            }
        }
        let voice_lock_active = self.voice_lock.process_hop(
            input,
            &raw_spec,
            &mut out,
            opts.voice_lock && mix_c > 0.01,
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
        let limiter_active = mix_c > 0.01 && VoiceChain::soft_limit_frame(&mut out);
        HopReport {
            frame: out.map(pcm),
            gr_db,
            cough_active,
            limiter_active,
            voice_lock_active,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn p47_c1_pure_rust_runs_finitely_across_all_modes() {
        let ll = Path::new("../assets/ll");
        let c1 = Path::new("../runs/phase47/modal_out/s47c_c1_4701/stage1_P47_C1/onnx_ep24");
        if !ll.join("enc.onnx").is_file() || !c1.join("priv_enc.onnx").is_file() {
            return;
        }
        let mut eng = P47Engine::load(ll, c1).expect("load P47_C1");
        for mode in [
            ShieldMode::Speech,
            ShieldMode::Universal,
            ShieldMode::SingingV6,
        ] {
            for h in 0..8usize {
                let fr: Frame = std::array::from_fn(|i| {
                    let t = (h * HOP + i) as f32 / 48_000.0;
                    0.22 * (TAU * 220.0 * t).sin() + 0.08 * (TAU * 440.0 * t).sin()
                });
                let rep = eng.process_hop_opts(
                    &fr,
                    HopOptions {
                        mode,
                        mix: 1.0,
                        att_lim_db: 100.0,
                        cough_guard: true,
                        strict_gate: false,
                        voice_lock: false,
                    },
                );
                assert!(rep.frame.iter().all(|v| v.is_finite()));
                assert!(rep.gr_db.is_finite());
            }
        }
    }
}
