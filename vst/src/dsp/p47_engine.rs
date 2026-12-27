//! Pure-Rust zero-allocation Phase 47 Engine (`P47_C1` & `P47_B1`).
//!
//! Runs Immutable Stock `DFN3-LL` + Private Folded `DFN3-LL` + `P47GateNet` (GRU-64) +
//! causal acoustic singing router (`SstHarmonicShieldV6` + `CausalSstAnalyzer`) with on-demand
//! branch scheduling: single-branch `~2.0 ms` in steady speech or steady singing (avoiding 78 MB
//! L3 cache thrashing) and click-free isolated-OLA crossfading on transitions.

#![forbid(unsafe_code)]

use std::path::Path;

use audio_core::{
    Frame, HOP,
    p44::{P44_ACOUSTIC_DIM, P44_DF, P44_ERB, P44_TAPS, P44ForceMode, P44RouteWeights},
    p45::P45Thresholds,
    p47::{
        P47DualGateConfig, P47DualGateState, p47_apply_clean_identity_filters,
        p47_compute_route_weights, p47_mix_isolated_waveforms,
    },
    pcm,
    sst::{CausalSstAnalyzer, SstHarmonicShieldV6},
};
use df::Complex32 as C;

use super::backend::{HopOptions, HopReport};
use super::cough_guard::CoughGuard;
use super::dfn3_conv::{DF_BINS, DF_TAPS, ERB_BANDS};
use super::dfn3_core::Dfn3Core;
use super::p47_heads::{P47GateNet, P47RouterNet, load_p47_meta};
use super::p47_spec::{P47Frontend, SPEC_BINS, blend_att_limit};
use super::voice_chain::VoiceChain;
use super::voice_lock::VoiceLock;
use crate::domain::{ShieldMode, VoiceprintBlob};

const SING_HOLD_HOPS: u8 = 35; // 350 ms phrase sustain across sung consonants/breaths
const SUSTAIN_STREAK_MIN: u8 = 36; // 360 ms steady-pitch high-HNR vocal sustain (gender-agnostic)
const HIGH_NOTE_STREAK_MIN: u8 = 18; // 180 ms supra-speech sung note (>=340 Hz) rescues soprano/belt
const SUPRA_SPEECH_F0_HZ: f32 = 340.0; // Strictly above normal female & male spoken F0 (85..280 Hz)

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveBranch {
    None,
    StockOnly,
    SingOnly,
    AutoDual,
}

pub struct P47Engine {
    stock: Box<Dfn3Core>,
    priv_core: Box<Dfn3Core>,
    gate: Box<P47GateNet>,
    router: Box<P47RouterNet>,
    shield_v6: SstHarmonicShieldV6,
    sst_sustain: CausalSstAnalyzer,
    sing_mix: f32,
    sing_hold: u8,
    sustain_streak: u8,
    ema_f0_log2: f32,
    stock_warm: bool,
    priv_warm: bool,
    gate_cfg: P47DualGateConfig,
    gate_state: P47DualGateState,
    thresholds: P45Thresholds,
    fe: P47Frontend,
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
        Ok(Box::new(Self {
            stock,
            priv_core,
            gate,
            router,
            shield_v6: SstHarmonicShieldV6::default(),
            sst_sustain: CausalSstAnalyzer::new(),
            sing_mix: 0.0,
            sing_hold: 0,
            sustain_streak: 0,
            ema_f0_log2: 0.0,
            stock_warm: false,
            priv_warm: false,
            gate_cfg,
            gate_state: P47DualGateState::new(),
            thresholds,
            fe: P47Frontend::new(),
            last_branch: ActiveBranch::None,
            prev_out: [0.0; HOP],
            cough_guard: CoughGuard::new(),
            voice_lock: VoiceLock::new(),
            voice_chain: VoiceChain::new(),
        }))
    }

    pub fn reset(&mut self) {
        self.stock.reset();
        self.priv_core.reset();
        self.gate.reset();
        self.router.reset();
        self.shield_v6.reset();
        self.sst_sustain.reset();
        self.sing_mix = 0.0;
        self.sing_hold = 0;
        self.sustain_streak = 0;
        self.ema_f0_log2 = 0.0;
        self.stock_warm = false;
        self.priv_warm = false;
        self.gate_state.reset();
        self.fe.reset();
        self.last_branch = ActiveBranch::None;
        self.prev_out.fill(0.0);
        self.cough_guard.reset();
        self.voice_lock.reset();
        self.voice_chain.reset();
    }

    pub fn set_voiceprint(&mut self, vp: Option<VoiceprintBlob>) {
        self.voice_lock.set_voiceprint(vp);
    }

    /// Raw Phase 47 hop without post-HPF/limiter/cough/voice-lock (for exact parity testing).
    pub fn process_hop_raw_p47(
        &mut self,
        input: &Frame,
        force_mode: P44ForceMode,
        enable_mute: bool,
    ) -> (Frame, P44RouteWeights) {
        let (bands, feat_spec) = self.fe.analyze_hop(input);
        let (s_gains, s_weights, emb_stock) = self.stock.step(&bands, &feat_spec);
        let ac168: &[f32; P44_ACOUSTIC_DIM] = self.fe.ac_buf[..P44_ACOUSTIC_DIM]
            .try_into()
            .unwrap_or(&[0.0; P44_ACOUSTIC_DIM]);
        let z_route = self.router.step(&emb_stock, ac168);
        let (m_v, c_v, emb_priv) = self.priv_core.step(&bands, &feat_spec);
        let z_pf = self.gate.step(&emb_priv, &self.fe.ac_buf);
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

        let mut stock_spec = self.fe.build_filtered_spec(&s_gains, &s_weights);
        let mut sing_spec = self.fe.build_filtered_spec(&m_hold, &c_hold);

        let (mut y_stock_raw, mut y_sing_raw) = ([0.0f32; HOP], [0.0f32; HOP]);
        self.fe.synthesize_stock(&mut stock_spec, &mut y_stock_raw);
        self.fe.synthesize_sing(&mut sing_spec, &mut y_sing_raw);
        let y_stock_pcm = y_stock_raw.map(pcm);
        let mut out = [0.0f32; HOP];
        p47_mix_isolated_waveforms(&y_stock_raw, &y_stock_pcm, &y_sing_raw, &rw, &mut out);
        (out, rw)
    }

    fn ensure_stock_warm(&mut self) {
        if !self.stock_warm {
            self.stock.reset();
            self.fe.stock_syn_mem = if self.priv_warm {
                self.fe.sing_syn_mem
            } else {
                [0.0; HOP]
            };
            self.stock_warm = true;
        }
    }

    fn ensure_priv_warm(&mut self) {
        if !self.priv_warm {
            self.priv_core.reset();
            self.gate.reset();
            self.gate_state.reset();
            self.fe.sing_syn_mem = if self.stock_warm {
                self.fe.stock_syn_mem
            } else {
                [0.0; HOP]
            };
            self.priv_warm = true;
        }
    }

    fn step_priv_spec(
        &mut self,
        bands: &[f32; ERB_BANDS],
        feat_spec: &[f32; DF_BINS * 2],
    ) -> [C; SPEC_BINS] {
        let (m_v, c_v, emb_priv) = self.priv_core.step(bands, feat_spec);
        let z_pf = self.gate.step(&emb_priv, &self.fe.ac_buf);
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
        self.fe.build_filtered_spec(&m_h, &c_h)
    }

    fn sync_branch_transition(&mut self, next: ActiveBranch) -> bool {
        if self.last_branch == next {
            return false;
        }
        let switched = self.last_branch != ActiveBranch::None;
        if matches!(next, ActiveBranch::StockOnly | ActiveBranch::AutoDual) {
            self.ensure_stock_warm();
        }
        if next == ActiveBranch::SingOnly {
            self.ensure_priv_warm();
        }
        if next == ActiveBranch::AutoDual {
            self.shield_v6.reset();
            self.sst_sustain.reset();
            self.sing_mix = 0.0;
            self.sing_hold = 0;
            self.sustain_streak = 0;
            self.ema_f0_log2 = 0.0;
        }
        self.last_branch = next;
        switched
    }

    fn run_stock_branch(
        &mut self,
        input: &Frame,
        bands: &[f32; ERB_BANDS],
        feat_spec: &[f32; DF_BINS * 2],
        att_alpha: f32,
        run_guard: bool,
        strict_gate: bool,
    ) -> (Frame, bool) {
        self.ensure_stock_warm();
        let raw_spec = self.fe.history[DF_TAPS - 1];
        let (g, w, _) = self.stock.step(bands, feat_spec);
        let mut sp = self.fe.build_filtered_spec(&g, &w);
        blend_att_limit(&mut sp, &raw_spec, att_alpha);
        let ca = run_guard
            && self
                .cough_guard
                .process_frame_with_raw(input, &raw_spec, &mut sp, strict_gate)
                .1;
        let mut y = [0.0f32; HOP];
        self.fe.synthesize_stock(&mut sp, &mut y);
        (y, ca)
    }

    fn run_sing_branch(
        &mut self,
        input: &Frame,
        bands: &[f32; ERB_BANDS],
        feat_spec: &[f32; DF_BINS * 2],
        att_alpha: f32,
        run_guard: bool,
        strict_gate: bool,
    ) -> (Frame, bool) {
        self.ensure_priv_warm();
        let raw_spec = self.fe.history[DF_TAPS - 1];
        let mut sp = self.step_priv_spec(bands, feat_spec);
        // Erasure-gated SST safety net: 100% inert when `priv_core` preserves singing
        // (`erasure_ratio >= 0.72`), rescues soprano harmonics immediately on mid-note cold starts.
        let _ = self.probe_sst_singing(input, &mut sp);
        blend_att_limit(&mut sp, &raw_spec, att_alpha);
        let ca = run_guard
            && self
                .cough_guard
                .process_frame_with_raw(input, &raw_spec, &mut sp, strict_gate)
                .1;
        let mut y = [0.0f32; HOP];
        self.fe.synthesize_sing(&mut sp, &mut y);
        (y, ca)
    }

    fn probe_sst_singing(&mut self, input: &Frame, s_sp: &mut [C; SPEC_BINS]) -> f32 {
        let raw_spec = self.fe.history[DF_TAPS - 1];
        let raw_pairs: [[f32; 2]; SPEC_BINS] =
            std::array::from_fn(|i| [raw_spec[i].re, raw_spec[i].im]);
        let mut enh_pairs: [[f32; 2]; SPEC_BINS] =
            std::array::from_fn(|i| [s_sp[i].re, s_sp[i].im]);
        let st = self
            .shield_v6
            .process_frame(input, &raw_pairs, &mut enh_pairs);
        if st.sing_prob > 0.05 {
            for (dst, src) in s_sp.iter_mut().zip(&enh_pairs) {
                *dst = C::new(src[0], src[1]);
            }
        }
        st.sing_prob
    }

    /// Acoustic singing-routed Universal (`Nói+Hát`) branch with on-demand single-branch scheduling.
    fn run_auto_dual_branch(
        &mut self,
        input: &Frame,
        bands: &[f32; ERB_BANDS],
        feat_spec: &[f32; DF_BINS * 2],
        att_alpha: f32,
        run_guard: bool,
        strict_gate: bool,
    ) -> (Frame, bool) {
        let sst_now = self.sst_sustain.analyze_hop(input);
        let harmonic_sustain = sst_now.f0_hz >= 85.0
            && sst_now.locked_harmonics >= 3
            && sst_now.sst_coherence >= 0.48
            && sst_now.hnr >= 3.5;
        let pitch_stable = if harmonic_sustain {
            let f0_l2 = sst_now.f0_hz.log2();
            let diff = (f0_l2 - self.ema_f0_log2).abs();
            if self.sustain_streak == 0 || self.ema_f0_log2 <= 0.0 || diff > 0.35 {
                self.ema_f0_log2 = f0_l2;
                true
            } else {
                self.ema_f0_log2 += 0.12 * (f0_l2 - self.ema_f0_log2);
                diff <= 0.16 // within ~1.9 semitones of held note or vibrato center
            }
        } else {
            false
        };
        if harmonic_sustain && pitch_stable && sst_now.sst_coherence >= 0.62 && sst_now.hnr >= 6.8 {
            self.sustain_streak = self.sustain_streak.saturating_add(1).min(50);
        } else if harmonic_sustain
            && sst_now.f0_hz >= SUPRA_SPEECH_F0_HZ
            && sst_now.sst_coherence >= 0.56
            && sst_now.hnr >= 5.2
        {
            self.sustain_streak = self.sustain_streak.saturating_add(2).min(50);
        } else {
            self.sustain_streak = self.sustain_streak.saturating_sub(2);
        }
        let sustain_trigger = self.sustain_streak >= SUSTAIN_STREAK_MIN
            || (sst_now.f0_hz >= SUPRA_SPEECH_F0_HZ
                && self.sustain_streak >= HIGH_NOTE_STREAK_MIN * 2);
        let strong_sing_sustain = sustain_trigger
            || (harmonic_sustain
                && sst_now.f0_hz >= SUPRA_SPEECH_F0_HZ
                && sst_now.sst_coherence >= 0.58
                && sst_now.hnr >= 5.5);

        // Fast Path A: Sustained singing runs ONLY `priv_core` (~1.3 ms).
        // Refresh hold ONLY on genuine singing sustain so normal speech exits within 350 ms.
        if self.sing_mix >= 0.999 && (self.sing_hold > 0 || strong_sing_sustain) {
            self.sing_hold = if strong_sing_sustain {
                SING_HOLD_HOPS
            } else {
                self.sing_hold.saturating_sub(1)
            };
            self.stock_warm = false;
            return self.run_sing_branch(
                input,
                bands,
                feat_spec,
                att_alpha,
                run_guard,
                strict_gate,
            );
        }

        let allow_sst_route = pitch_stable || sst_now.f0_hz >= SUPRA_SPEECH_F0_HZ;

        // Fast Path B: Pure speech/noise runs ONLY `stock` (~1.3 ms).
        if self.sing_mix <= 0.001 {
            self.ensure_stock_warm();
            let raw_spec = self.fe.history[DF_TAPS - 1];
            let (s_g, s_w, _) = self.stock.step(bands, feat_spec);
            let mut s_sp = self.fe.build_filtered_spec(&s_g, &s_w);
            let sst_p = self.probe_sst_singing(input, &mut s_sp);
            if (allow_sst_route && sst_p >= 0.38) || sustain_trigger {
                self.sing_hold = SING_HOLD_HOPS;
                self.sing_mix = (self.sing_mix + 0.16).min(1.0);
            } else {
                self.priv_warm = false;
            }
            blend_att_limit(&mut s_sp, &raw_spec, att_alpha);
            let ca = run_guard
                && self
                    .cough_guard
                    .process_frame_with_raw(input, &raw_spec, &mut s_sp, strict_gate)
                    .1;
            let mut y = [0.0f32; HOP];
            self.fe.synthesize_stock(&mut s_sp, &mut y);
            return (y, ca);
        }

        self.run_crossfade_branch(
            input,
            bands,
            feat_spec,
            att_alpha,
            run_guard,
            strict_gate,
            strong_sing_sustain,
            allow_sst_route,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_crossfade_branch(
        &mut self,
        input: &Frame,
        bands: &[f32; ERB_BANDS],
        feat_spec: &[f32; DF_BINS * 2],
        att_alpha: f32,
        run_guard: bool,
        strict_gate: bool,
        harmonic_sustain: bool,
        allow_sst_route: bool,
    ) -> (Frame, bool) {
        let raw_spec = self.fe.history[DF_TAPS - 1];
        self.ensure_stock_warm();
        self.ensure_priv_warm();
        let (s_g, s_w, _) = self.stock.step(bands, feat_spec);
        let mut v_sp = self.step_priv_spec(bands, feat_spec);
        let mut s_sp = self.fe.build_filtered_spec(&s_g, &s_w);
        let sst_p = self.probe_sst_singing(input, &mut s_sp);
        if (allow_sst_route && sst_p >= 0.38) || harmonic_sustain {
            self.sing_hold = SING_HOLD_HOPS;
            self.sing_mix = (self.sing_mix + 0.22).min(1.0);
        } else if self.sing_hold > 0 {
            self.sing_hold = self.sing_hold.saturating_sub(1);
        } else {
            self.sing_mix = (self.sing_mix - 0.12).max(0.0);
        }
        blend_att_limit(&mut s_sp, &raw_spec, att_alpha);
        blend_att_limit(&mut v_sp, &raw_spec, att_alpha);
        let eff_strict = strict_gate && self.sing_mix < 0.25;
        let ca = if run_guard {
            let (cg_gain, active) = self
                .cough_guard
                .process_frame_with_raw(input, &raw_spec, &mut s_sp, eff_strict);
            if cg_gain < 0.999 {
                for c in &mut v_sp {
                    *c *= cg_gain;
                }
            }
            active
        } else {
            false
        };
        let (mut y_stock, mut y_sing) = ([0.0f32; HOP], [0.0f32; HOP]);
        self.fe.synthesize_stock(&mut s_sp, &mut y_stock);
        self.fe.synthesize_sing(&mut v_sp, &mut y_sing);
        let w_s = self.sing_mix.clamp(0.0, 1.0);
        let mut mixed = [0.0f32; HOP];
        for i in 0..HOP {
            mixed[i] = (1.0 - w_s) * y_stock[i] + w_s * y_sing[i];
        }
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
        let (bands, feat_spec) = self.fe.analyze_hop(input);
        let raw_spec = self.fe.history[DF_TAPS - 1];
        let att_alpha = if opts.att_lim_db >= 99.5 {
            0.0
        } else {
            10.0f32.powf(-opts.att_lim_db.clamp(6.0, 100.0) / 20.0)
        };
        // `SingingV7` ("Hát sâu / Studio") bypasses transient gating for pure expressive singing.
        // `SingingV6` ("Hát chuẩn") keeps cough/clap guard but disables strict cry/laugh gate so
        // sustained high soprano notes are never muted.
        let allow_guard = opts.mode != ShieldMode::SingingV7;
        let eff_strict =
            opts.strict_gate && !matches!(opts.mode, ShieldMode::SingingV6 | ShieldMode::SingingV7);
        let run_guard = allow_guard && (opts.cough_guard || eff_strict) && mix_c > 0.01;
        let (mut out, cough_active) = match branch {
            ActiveBranch::StockOnly => {
                self.run_stock_branch(input, &bands, &feat_spec, att_alpha, run_guard, eff_strict)
            }
            ActiveBranch::SingOnly => {
                self.run_sing_branch(input, &bands, &feat_spec, att_alpha, run_guard, false)
            }
            ActiveBranch::AutoDual | ActiveBranch::None => self
                .run_auto_dual_branch(input, &bands, &feat_spec, att_alpha, run_guard, eff_strict),
        };
        if switched {
            let inv = std::f32::consts::PI / HOP as f32;
            for (i, (y, &prev)) in out.iter_mut().zip(&self.prev_out).enumerate() {
                let w = 0.5 * (1.0 - ((i as f32 + 0.5) * inv).cos());
                *y = (1.0 - w) * prev + w * *y;
            }
        }
        self.prev_out = out;

        let bypass_dry = 1.0 - mix_c;
        if bypass_dry > 1e-6 {
            for (y, &x) in out.iter_mut().zip(input) {
                *y = mix_c * *y + bypass_dry * x;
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
        let suspend_vl = matches!(opts.mode, ShieldMode::SingingV6 | ShieldMode::SingingV7)
            || (self.sing_mix > 0.35 && self.sustain_streak >= HIGH_NOTE_STREAK_MIN);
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
