//! Phase 47b (`P47_B1_StockCopyFull_L64`) Private Singing Branch Engine & Dedicated 2nd-Core Worker.
//!
//! Runs the full-width folded private singing branch (`priv_enc.onnx` -> `priv_erb_dec.onnx` ->
//! `priv_df_dec.onnx` -> `p47_gate.onnx`) either inline (1-thread parity / two-mode) OR on ONE
//! dedicated worker thread explicitly pinned to a distinct physical CPU core (2-core parallel mode:
//! Core A = immutable stock speech + router, Core B = private singing + dual CleanGate).

use crate::{
    p47_sys::{ProAudioGuard, ThreadAffinityGuard},
    p47_worker::{SingWorkerOut, bounded_join_worker, load_pulsed, tvalue_all_finite},
};
use anyhow::{Context, Result, ensure};
use audio_core::p44::{P44_DF, P44_ERB, P44_TAPS};
use std::{
    path::Path,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
use tract_onnx::{prelude::*, tract_core::model::TypedSimpleState};

const WORKER_WAIT_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Copy)]
pub(crate) enum GateSlot {
    EmbPriv,
    Ac176,
    HGate,
}

pub(crate) fn load_gate_model(path: &Path) -> Result<(TypedSimpleState, Vec<GateSlot>)> {
    let inf = onnx()
        .model_for_path(path)
        .with_context(|| format!("Load Phase 47b gate ONNX {}", path.display()))?;
    let typed = inf.into_typed()?.into_decluttered()?;
    let mut slots = Vec::with_capacity(typed.input_outlets()?.len());
    for &outlet in typed.input_outlets()? {
        let name = typed.node(outlet.node).name.as_str();
        slots.push(match name {
            "emb_priv" => GateSlot::EmbPriv,
            "ac176" => GateSlot::Ac176,
            "h_gate_in" => GateSlot::HGate,
            other => anyhow::bail!("Unknown p47_gate input: {other}"),
        });
    }
    let plan = typed.into_optimized()?.into_runnable()?;
    Ok((TypedSimpleState::new(&plan)?, slots))
}

pub(crate) struct B1SingInline {
    priv_enc: TypedSimpleState,
    priv_erb: TypedSimpleState,
    priv_df: TypedSimpleState,
    gate: TypedSimpleState,
    gate_slots: Vec<GateSlot>,
    h_gate: TValue,
}

pub(crate) type B1HopOut = (
    [f32; P44_ERB],
    [f32; P44_DF * P44_TAPS * 2],
    [f32; 2],
    bool,
    f64,
);

impl B1SingInline {
    pub(crate) fn load(bundle_dir: &Path) -> Result<Self> {
        let load_priv = |name: &str, inputs: &[(&str, usize, usize)], outputs: &[&str]| {
            let p = bundle_dir.join(name);
            load_pulsed(&p, inputs, outputs)
                .with_context(|| format!("Load private folded {}", p.display()))
        };
        let priv_enc = load_priv(
            "priv_enc.onnx",
            &[("feat_erb", 1, 32), ("feat_spec", 2, 96)],
            &["e0", "e1", "e2", "e3", "emb", "c0"],
        )?;
        let priv_erb = load_priv(
            "priv_erb_dec.onnx",
            &[
                ("emb", 0, 512),
                ("e3", 64, 8),
                ("e2", 64, 8),
                ("e1", 64, 16),
                ("e0", 64, 32),
            ],
            &["m"],
        )?;
        let priv_df = load_priv(
            "priv_df_dec.onnx",
            &[("emb", 0, 512), ("c0", 64, 96)],
            &["coefs"],
        )?;
        let (gate, gate_slots) = load_gate_model(&bundle_dir.join("p47_gate.onnx"))?;
        Ok(Self {
            priv_enc,
            priv_erb,
            priv_df,
            gate,
            gate_slots,
            h_gate: Tensor::zero::<f32>(&[1, 1, 64])?.into_tvalue(),
        })
    }

    pub(crate) fn reset(&mut self) -> Result<()> {
        self.priv_enc = self.priv_enc.plan().spawn()?;
        self.priv_erb = self.priv_erb.plan().spawn()?;
        self.priv_df = self.priv_df.plan().spawn()?;
        self.h_gate = Tensor::zero::<f32>(&[1, 1, 64])?.into_tvalue();
        Ok(())
    }

    pub(crate) fn run_hop(
        &mut self,
        feat_erb: TValue,
        feat_spec: TValue,
        ac176: TValue,
    ) -> Result<B1HopOut> {
        let t0 = Instant::now();
        let mut enc_out = self.priv_enc.run(tvec![feat_erb, feat_spec])?;
        ensure!(enc_out.len() == 6, "Private B1 encoder contract");
        let c0 = enc_out.pop().unwrap();
        let emb = enc_out.pop().unwrap();
        let e3 = enc_out.pop().unwrap();
        let e2 = enc_out.pop().unwrap();
        let e1 = enc_out.pop().unwrap();
        let e0 = enc_out.pop().unwrap();

        let erb_out = self.priv_erb.run(tvec![emb.clone(), e3, e2, e1, e0])?;
        let df_out = self.priv_df.run(tvec![emb.clone(), c0])?;

        let mut g_in = TVec::with_capacity(self.gate_slots.len());
        for &slot in &self.gate_slots {
            g_in.push(match slot {
                GateSlot::EmbPriv => emb.clone(),
                GateSlot::Ac176 => ac176.clone(),
                GateSlot::HGate => self.h_gate.clone(),
            });
        }
        let mut g_out = self.gate.run(g_in)?;
        ensure!(g_out.len() == 2, "p47_gate output contract");
        self.h_gate = g_out.pop().unwrap();
        let zpf_t = g_out.pop().unwrap();

        let sing_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let m_v: [f32; P44_ERB] = erb_out[0]
            .to_plain_array_view::<f32>()?
            .as_slice()
            .context("B1 m_v contiguous")?
            .try_into()?;
        let c_v: [f32; P44_DF * P44_TAPS * 2] = df_out[0]
            .to_plain_array_view::<f32>()?
            .as_slice()
            .context("B1 c_v contiguous")?
            .try_into()?;
        let z_v = zpf_t.to_plain_array_view::<f32>()?;
        let zs = z_v.as_slice().context("B1 z_pf contiguous")?;
        let states_finite = tvalue_all_finite(&self.h_gate) && tvalue_all_finite(&emb);
        Ok((m_v, c_v, [zs[0], zs[1]], states_finite, sing_ms))
    }
}

enum B1Msg {
    Run {
        seq: u64,
        feat_erb: TValue,
        feat_spec: TValue,
        ac176: TValue,
    },
    Reset {
        seq: u64,
    },
}

struct B1AliveGuard {
    dead: Arc<AtomicBool>,
    resp: Arc<(Mutex<Option<SingWorkerOut>>, Condvar)>,
}

impl Drop for B1AliveGuard {
    fn drop(&mut self) {
        // Hold `resp` mutex before storing `dead` + notifying so waiter cannot miss wakeup (Audit #16e P1-1).
        let _guard = self.resp.0.lock();
        self.dead.store(true, Ordering::Release);
        self.resp.1.notify_all();
    }
}

/// Single bounded worker thread running the entire private `P47_B1` stream pinned to Core 2.
pub(crate) struct B1SingWorker {
    req: Arc<(Mutex<Option<B1Msg>>, Condvar)>,
    resp: Arc<(Mutex<Option<SingWorkerOut>>, Condvar)>,
    stop: Arc<AtomicBool>,
    dead: Arc<AtomicBool>,
    pub(crate) affinity_applied: bool,
    pub(crate) affinity_mask: usize,
    seq: u64,
    handle: Option<JoinHandle<()>>,
}

impl B1SingWorker {
    pub(crate) fn spawn(
        mut engine: B1SingInline,
        high_priority: bool,
        core_mask: Option<usize>,
    ) -> Self {
        let req = Arc::new((Mutex::new(None::<B1Msg>), Condvar::new()));
        let resp = Arc::new((Mutex::new(None::<SingWorkerOut>), Condvar::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let dead = Arc::new(AtomicBool::new(false));
        let aff_ready = Arc::new((Mutex::new(None::<(bool, usize)>), Condvar::new()));

        let (req_c, resp_c, stop_c, dead_c, aff_c) = (
            Arc::clone(&req),
            Arc::clone(&resp),
            Arc::clone(&stop),
            Arc::clone(&dead),
            Arc::clone(&aff_ready),
        );

        let handle = thread::spawn(move || {
            let _alive = B1AliveGuard {
                dead: dead_c,
                resp: Arc::clone(&resp_c),
            };
            let _prio = ProAudioGuard::enter(high_priority);
            let aff = ThreadAffinityGuard::pin(core_mask);
            if let Ok(mut g) = aff_c.0.lock() {
                *g = Some((aff.applied, aff.mask));
                aff_c.1.notify_one();
            }

            loop {
                let msg = {
                    let (lock, cv) = &*req_c;
                    let Ok(mut g) = lock.lock() else { break };
                    while g.is_none() && !stop_c.load(Ordering::Acquire) {
                        let Ok(ng) = cv.wait(g) else { return };
                        g = ng;
                    }
                    if stop_c.load(Ordering::Acquire) {
                        break;
                    }
                    match g.take() {
                        Some(m) => m,
                        None => continue,
                    }
                };
                let out = match msg {
                    B1Msg::Reset { seq } => SingWorkerOut {
                        seq,
                        m_v: [0.0; P44_ERB],
                        c_v: [0.0; P44_DF * P44_TAPS * 2],
                        z_pf: [0.0; 2],
                        states_finite: true,
                        sing_ms: 0.0,
                        err: engine.reset().err().map(|e| e.to_string()),
                    },
                    B1Msg::Run {
                        seq,
                        feat_erb,
                        feat_spec,
                        ac176,
                    } => match engine.run_hop(feat_erb, feat_spec, ac176) {
                        Ok((m_v, c_v, z_pf, states_finite, sing_ms)) => SingWorkerOut {
                            seq,
                            m_v,
                            c_v,
                            z_pf,
                            states_finite,
                            sing_ms,
                            err: None,
                        },
                        Err(e) => SingWorkerOut {
                            seq,
                            m_v: [0.0; P44_ERB],
                            c_v: [0.0; P44_DF * P44_TAPS * 2],
                            z_pf: [0.0; 2],
                            states_finite: false,
                            sing_ms: 0.0,
                            err: Some(e.to_string()),
                        },
                    },
                };
                let (lock, cv) = &*resp_c;
                if let Ok(mut g) = lock.lock() {
                    *g = Some(out);
                    cv.notify_one();
                }
            }
        });

        let (affinity_applied, affinity_mask) = {
            let (lock, cv) = &*aff_ready;
            let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
            let dl = Instant::now() + Duration::from_secs(2);
            while g.is_none() && Instant::now() < dl {
                match cv.wait_timeout(g, Duration::from_millis(50)) {
                    Ok((ng, _)) => g = ng,
                    Err(e) => {
                        g = e.into_inner().0;
                        break;
                    }
                }
            }
            g.unwrap_or((false, 0))
        };

        Self {
            req,
            resp,
            stop,
            dead,
            affinity_applied,
            affinity_mask,
            seq: 0,
            handle: Some(handle),
        }
    }

    pub(crate) fn submit(
        &mut self,
        feat_erb: TValue,
        feat_spec: TValue,
        ac176: TValue,
    ) -> Result<u64> {
        ensure!(
            !self.dead.load(Ordering::Acquire),
            "B1SingWorker exited unexpectedly"
        );
        self.seq += 1;
        let seq = self.seq;
        let (lock, cv) = &*self.req;
        let mut g = lock
            .lock()
            .map_err(|_| anyhow::anyhow!("B1SingWorker req lock poisoned"))?;
        *g = Some(B1Msg::Run {
            seq,
            feat_erb,
            feat_spec,
            ac176,
        });
        cv.notify_one();
        Ok(seq)
    }

    pub(crate) fn wait(&self, expected_seq: u64) -> Result<SingWorkerOut> {
        let (lock, cv) = &*self.resp;
        let mut g = lock
            .lock()
            .map_err(|_| anyhow::anyhow!("B1SingWorker resp lock poisoned"))?;
        let deadline = Instant::now() + WORKER_WAIT_TIMEOUT;
        loop {
            if let Some(o) = g.take() {
                ensure!(o.seq == expected_seq, "B1SingWorker seq mismatch");
                if let Some(err) = o.err {
                    anyhow::bail!("B1SingWorker error: {err}");
                }
                return Ok(o);
            }
            ensure!(
                !self.dead.load(Ordering::Acquire),
                "B1SingWorker died before completing seq {expected_seq}"
            );
            let now = Instant::now();
            ensure!(
                now < deadline,
                "B1SingWorker timed out waiting for seq {expected_seq}"
            );
            let (ng, _) = cv
                .wait_timeout(g, deadline.saturating_duration_since(now))
                .map_err(|_| anyhow::anyhow!("B1SingWorker wait poisoned"))?;
            g = ng;
        }
    }

    pub(crate) fn reset(&mut self) -> Result<()> {
        ensure!(!self.dead.load(Ordering::Acquire), "B1SingWorker dead");
        self.seq += 1;
        let seq = self.seq;
        {
            let (lock, cv) = &*self.req;
            let mut g = lock
                .lock()
                .map_err(|_| anyhow::anyhow!("B1SingWorker req lock poisoned"))?;
            *g = Some(B1Msg::Reset { seq });
            cv.notify_one();
        }
        let _ = self.wait(seq)?;
        Ok(())
    }
}

impl Drop for B1SingWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Ok(_g) = self.req.0.lock() {
            self.req.1.notify_all();
        }
        bounded_join_worker(&self.dead, &self.resp, self.handle.take(), "B1SingWorker");
    }
}

/// Audit #16e P0-1: Per-run functional verification executed outside timed loop after every run.
pub(crate) fn run_per_run_func_check(
    p47: &mut crate::p47_filter::P47Filter,
    stock_ref: &mut crate::filter::Filter,
    probe_frames: &[audio_core::Frame],
    two_mode: bool,
) -> Result<serde_json::Value> {
    use audio_core::p44::P44ForceMode;
    let n_base = probe_frames.len().min(20);
    p47.reset()?;
    stock_ref.reset()?;
    let mut stock_mm = 0usize;
    let mut raw_nf = 0usize;
    for fr in &probe_frames[..n_base] {
        let y_ref = stock_ref.process(fr)?;
        let (y_p47, _, br) = p47.process_hop(fr, P44ForceMode::Base)?;
        if br.raw_nonfinite {
            raw_nf += 1;
        }
        for (&a, &b) in y_ref.iter().zip(&y_p47) {
            if a.to_bits() != b.to_bits() {
                stock_mm += 1;
            }
        }
    }

    let mut post_switch_mm = 0usize;
    if !two_mode {
        p47.reset()?;
        stock_ref.reset()?;
        for (h, fr) in probe_frames[..n_base].iter().enumerate() {
            let y_ref = stock_ref.process(fr)?;
            let mode = if h < 8 {
                P44ForceMode::VocalExpert
            } else {
                P44ForceMode::Base
            };
            let (y_p47, _, br) = p47.process_hop(fr, mode)?;
            if br.raw_nonfinite {
                raw_nf += 1;
            }
            if h >= 8 {
                for (&a, &b) in y_ref.iter().zip(&y_p47) {
                    if a.to_bits() != b.to_bits() {
                        post_switch_mm += 1;
                    }
                }
            }
        }
    }

    p47.reset()?;
    let mut clean_id_err = 0.0f32;
    let n_cid = probe_frames.len().min(12);
    for (h, fr) in probe_frames[..n_cid].iter().enumerate() {
        let (y_id, _, br) = p47.process_hop(fr, P44ForceMode::CleanIdentity)?;
        if br.raw_nonfinite {
            raw_nf += 1;
        }
        if h >= 1 {
            for (&a, &b) in y_id.iter().zip(&probe_frames[h - 1]) {
                clean_id_err = clean_id_err.max((a - b).abs());
            }
        }
    }

    p47.reset()?;
    let mut mute_max = 0.0f32;
    for fr in &probe_frames[..probe_frames.len().min(6)] {
        let (y_m, _, br) = p47.process_hop(fr, P44ForceMode::Mute)?;
        if br.raw_nonfinite {
            raw_nf += 1;
        }
        for &v in &y_m {
            mute_max = mute_max.max(v.abs());
        }
    }

    let pass = stock_mm == 0
        && (two_mode || post_switch_mm == 0)
        && clean_id_err.is_finite()
        && clean_id_err <= 1e-5
        && mute_max == 0.0
        && raw_nf == 0;
    Ok(serde_json::json!({
        "pass": pass,
        "stock_bit_exact_mismatches": stock_mm,
        "stock_post_switch_bit_exact_mismatches": post_switch_mm,
        "clean_identity_max_err": clean_id_err,
        "mute_max_abs": mute_max,
        "raw_nonfinite_hops": raw_nf,
    }))
}

/// Audit #16d §9.2 + Audit #16e P0-1 exact per-run 2-physical-core Stage 0 acceptance predicate for `P47_B1`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_b1_2core_stage0(
    workloads: &[serde_json::Value],
    is_b1: bool,
    two_mode: bool,
    worker_threads: usize,
    two_core_affinity_ok: bool,
    functional_pass: bool,
    auto_wl_router_ok: bool,
    prio_ok: bool,
    full_length_ok: bool,
    full_matrix_ok: bool,
) -> bool {
    if workloads.is_empty()
        || !is_b1
        || two_mode
        || worker_threads != 1
        || !two_core_affinity_ok
        || !functional_pass
        || !auto_wl_router_ok
        || !prio_ok
        || !full_length_ok
        || !full_matrix_ok
    {
        return false;
    }
    for wl in workloads {
        let wl_name = wl["workload"].as_str().unwrap_or("");
        let req_auto_routes = matches!(
            wl_name,
            "simultaneous_mixed_auto" | "adversarial_transitions" | "real_dev_audio_auto"
        );
        let Some(runs_arr) = wl["runs"].as_array() else {
            return false;
        };
        if runs_arr.is_empty() {
            return false;
        }
        for r in runs_arr {
            let p99 = r["p99_ms"].as_f64().unwrap_or(999.0);
            let comp_p99 = r["completion_p99_ms"].as_f64().unwrap_or(999.0);
            let m10 = r["miss_ge_10ms"].as_u64().unwrap_or(1);
            let dm10 = r["deadline_miss_ge_10ms"].as_u64().unwrap_or(1);
            let nf = r["nonfinite_hops"].as_u64().unwrap_or(1)
                + r["raw_nonfinite_hops"].as_u64().unwrap_or(1);
            let rf_ok = r["functional"]["pass"].as_bool().unwrap_or(false);
            if p99 > 9.0 || comp_p99 > 9.0 || m10 > 0 || dm10 > 0 || nf > 0 || !rf_ok {
                return false;
            }
            if req_auto_routes {
                let rz = r["router_z_span"].as_f64().unwrap_or(0.0);
                let rd = r["distinct_routes"].as_u64().unwrap_or(0);
                if rz <= 1.0 || rd < 3 {
                    return false;
                }
            }
        }
    }
    true
}

/// Build Stage 0 provenance + CPU topology JSON payloads (keeps `p47_bench.rs` < 800 lines).
pub(crate) fn build_stage0_provenance_json(
    bundle_dir: &Path,
    assets_dir: &Path,
    real_wav: Option<&Path>,
) -> serde_json::Value {
    use crate::p47_sys::{query_cpu_model, query_git_rev, query_power_scheme, sha256_file};
    let exe_sha = std::env::current_exe()
        .ok()
        .and_then(|p| sha256_file(&p).ok())
        .unwrap_or_else(|| "unknown".to_string());
    let ll_dir = assets_dir.join("ll");
    serde_json::json!({
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "cpu_model": query_cpu_model(),
        "git_rev": query_git_rev(),
        "power_scheme": query_power_scheme(),
        "exe_sha256": exe_sha,
        "sing_onnx_sha256": sha256_file(&bundle_dir.join("p47_sing.onnx")).unwrap_or_default(),
        "priv_enc_onnx_sha256": sha256_file(&bundle_dir.join("priv_enc.onnx")).unwrap_or_default(),
        "priv_erb_onnx_sha256": sha256_file(&bundle_dir.join("priv_erb_dec.onnx")).unwrap_or_default(),
        "priv_df_onnx_sha256": sha256_file(&bundle_dir.join("priv_df_dec.onnx")).unwrap_or_default(),
        "gate_onnx_sha256": sha256_file(&bundle_dir.join("p47_gate.onnx")).unwrap_or_default(),
        "router_onnx_sha256": sha256_file(&bundle_dir.join("p47_router.onnx")).unwrap_or_default(),
        "stock_enc_sha256": sha256_file(&ll_dir.join("enc.onnx")).unwrap_or_default(),
        "stock_erb_sha256": sha256_file(&ll_dir.join("erb_dec.onnx")).unwrap_or_default(),
        "stock_df_sha256": sha256_file(&ll_dir.join("df_dec.onnx")).unwrap_or_default(),
        "real_wav_sha256": real_wav.and_then(|p| sha256_file(p).ok()),
    })
}

pub(crate) fn build_stage0_probe_frames() -> Vec<audio_core::Frame> {
    let mut probe_frames: Vec<audio_core::Frame> = Vec::with_capacity(64);
    for h in 0..64usize {
        probe_frames.push(std::array::from_fn(|i| {
            let t = (h * audio_core::HOP + i) as f32 / 48_000.0;
            match (h / 16) % 4 {
                0 => {
                    0.18 * (std::f32::consts::TAU * 220.0 * t).sin()
                        + 0.09 * (std::f32::consts::TAU * 440.0 * t).sin()
                }
                1 => {
                    0.22 * (std::f32::consts::TAU * 523.25 * t).sin()
                        + 0.11 * (std::f32::consts::TAU * 1046.5 * t).sin()
                        + 0.05 * (std::f32::consts::TAU * 1569.75 * t).sin()
                }
                2 => {
                    let x = ((h * 977 + i * 31) as f32 * 0.137).sin();
                    0.15 * x * (std::f32::consts::TAU * 3100.0 * t).cos()
                }
                _ => 0.01 * (std::f32::consts::TAU * 120.0 * t).sin(),
            }
        }));
    }
    probe_frames
}

pub(crate) fn render_stage0_wav(
    p47: &mut crate::p47_filter::P47Filter,
    in_p: &Path,
    out_p: &Path,
    wav_mode: &str,
    fmode: audio_core::p44::P44ForceMode,
) -> Result<serde_json::Value> {
    let samples = crate::wav::read(in_p, 48_000, 60)?;
    let n = samples.len();
    let n_hops = n.div_ceil(audio_core::HOP);
    let mut rendered = Vec::with_capacity((n_hops + 1) * audio_core::HOP);
    let mut raw_nf = 0usize;
    for h in 0..=n_hops {
        let mut fr = [0.0f32; audio_core::HOP];
        let start = h * audio_core::HOP;
        if start < n {
            let take = (n - start).min(audio_core::HOP);
            fr[..take].copy_from_slice(&samples[start..start + take]);
        }
        let (y, _, br) = p47.process_hop(&fr, fmode)?;
        if br.raw_nonfinite {
            raw_nf += 1;
        }
        rendered.extend_from_slice(&y);
    }
    let aligned = &rendered[audio_core::HOP..audio_core::HOP + n];
    crate::wav::write_f32_at_rate(out_p, 48_000, aligned)?;
    Ok(serde_json::json!({
        "phase": "47",
        "arm": p47.arm,
        "wav_mode": wav_mode,
        "wav_in": in_p.display().to_string(),
        "wav_out": out_p.display().to_string(),
        "samples": n,
        "raw_nonfinite_hops": raw_nf,
    }))
}
