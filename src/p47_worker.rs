//! Phase 47 ONNX loaders, bounded parallel co-workers (`P47_A2` + `stock_erb`), ProAudio guard, and SHA-256 provenance.

use crate::p47_sys::ProAudioGuard;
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
use tract_pulse::{
    internal::ToDim,
    model::{PulsedModel, PulsedModelExt},
};

const WORKER_WAIT_TIMEOUT: Duration = Duration::from_secs(5);
const WORKER_DROP_TIMEOUT: Duration = Duration::from_secs(2);

pub(crate) fn tvalue_all_finite(tv: &TValue) -> bool {
    tv.to_plain_array_view::<f32>()
        .map(|v| v.iter().all(|x| x.is_finite()))
        .unwrap_or(false)
}

pub(crate) fn bounded_join_worker<T>(
    dead: &AtomicBool,
    resp: &(Mutex<Option<T>>, Condvar),
    handle: Option<JoinHandle<()>>,
    label: &str,
) {
    let deadline = Instant::now() + WORKER_DROP_TIMEOUT;
    if let Ok(mut g) = resp.0.lock() {
        while !dead.load(Ordering::Acquire) {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            match resp
                .1
                .wait_timeout(g, deadline.saturating_duration_since(now))
            {
                Ok((ng, _)) => g = ng,
                Err(_) => break,
            }
        }
    }
    if let Some(h) = handle {
        if dead.load(Ordering::Acquire) {
            let _ = h.join();
        } else {
            eprintln!(
                "[P47] Warning: {label} did not exit within {WORKER_DROP_TIMEOUT:?}; detaching on Drop."
            );
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum P47Arch {
    A1,
    A2,
    B1,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum SingSlot {
    EmbStock,
    E0,
    E1,
    E2,
    E3,
    C0,
    FeatErb,
    FeatSpec,
    Ac176,
    State(usize),
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum RouterSlot {
    EmbStock,
    Ac168,
    HRt,
}

const A1_STATE_NAMES: [&str; 10] = [
    "h_adp",
    "h_e0",
    "h_e1",
    "h_d0",
    "h_d1",
    "h_d2",
    "h_gate",
    "buf_convt3",
    "buf_conv0",
    "buf_c0",
];

const A2_STATE_NAMES: [&str; 16] = [
    "h_adp",
    "h_e0",
    "h_e1",
    "h_d0",
    "h_d1",
    "h_d2",
    "h_gate",
    "buf_convt3",
    "buf_conv0",
    "buf_c0",
    "buf_ferb",
    "buf_fspec",
    "buf_pe0",
    "buf_pe1",
    "buf_pe2",
    "buf_pc0",
];

pub(crate) fn make_zero_states(arch: P47Arch) -> Result<Vec<TValue>> {
    let mut v = vec![
        Tensor::zero::<f32>(&[1, 1, 128])?.into_tvalue(),
        Tensor::zero::<f32>(&[1, 1, 192])?.into_tvalue(),
        Tensor::zero::<f32>(&[1, 1, 192])?.into_tvalue(),
        Tensor::zero::<f32>(&[1, 1, 256])?.into_tvalue(),
        Tensor::zero::<f32>(&[1, 1, 256])?.into_tvalue(),
        Tensor::zero::<f32>(&[1, 1, 256])?.into_tvalue(),
        Tensor::zero::<f32>(&[1, 1, 64])?.into_tvalue(),
        Tensor::zero::<f32>(&[1, 64, 1, 8])?.into_tvalue(),
        Tensor::zero::<f32>(&[1, 64, 1, 32])?.into_tvalue(),
        Tensor::zero::<f32>(&[1, 64, 4, 96])?.into_tvalue(),
    ];
    if arch == P47Arch::A2 {
        v.extend([
            Tensor::zero::<f32>(&[1, 1, 2, 32])?.into_tvalue(),
            Tensor::zero::<f32>(&[1, 2, 2, 96])?.into_tvalue(),
            Tensor::zero::<f32>(&[1, 64, 1, 32])?.into_tvalue(),
            Tensor::zero::<f32>(&[1, 64, 1, 16])?.into_tvalue(),
            Tensor::zero::<f32>(&[1, 64, 1, 8])?.into_tvalue(),
            Tensor::zero::<f32>(&[1, 64, 1, 96])?.into_tvalue(),
        ]);
    }
    Ok(v)
}

pub(crate) fn load_pulsed(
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

pub(crate) fn load_sing_model(
    path: &Path,
    arch: P47Arch,
) -> Result<(TypedSimpleState, Vec<SingSlot>)> {
    let inf = onnx()
        .model_for_path(path)
        .with_context(|| format!("Load Phase 47 singing ONNX {}", path.display()))?;
    let typed = inf.into_typed()?.into_decluttered()?;
    let state_names: &[&str] = match arch {
        P47Arch::A1 => &A1_STATE_NAMES,
        P47Arch::A2 => &A2_STATE_NAMES,
        P47Arch::B1 => anyhow::bail!("load_sing_model not used for B1"),
    };
    let mut slots = Vec::with_capacity(typed.input_outlets()?.len());
    for &outlet in typed.input_outlets()? {
        let name = typed.node(outlet.node).name.as_str();
        let slot = match name {
            "emb_stock" => SingSlot::EmbStock,
            "e0" => SingSlot::E0,
            "e1" => SingSlot::E1,
            "e2" => SingSlot::E2,
            "e3" => SingSlot::E3,
            "c0" => SingSlot::C0,
            "feat_erb" => SingSlot::FeatErb,
            "feat_spec" => SingSlot::FeatSpec,
            "ac176" => SingSlot::Ac176,
            other => {
                let idx = state_names
                    .iter()
                    .position(|&s| s == other)
                    .with_context(|| format!("Unknown p47_sing input '{other}'"))?;
                SingSlot::State(idx)
            }
        };
        slots.push(slot);
    }
    let plan = typed.into_optimized()?.into_runnable()?;
    Ok((TypedSimpleState::new(&plan)?, slots))
}

pub(crate) fn load_router_model(path: &Path) -> Result<(TypedSimpleState, Vec<RouterSlot>)> {
    let inf = onnx()
        .model_for_path(path)
        .with_context(|| format!("Load Phase 47 router ONNX {}", path.display()))?;
    let typed = inf.into_typed()?.into_decluttered()?;
    let mut slots = Vec::with_capacity(typed.input_outlets()?.len());
    for &outlet in typed.input_outlets()? {
        let name = typed.node(outlet.node).name.as_str();
        slots.push(match name {
            "emb_stock" => RouterSlot::EmbStock,
            "ac168" => RouterSlot::Ac168,
            "h_rt_in" => RouterSlot::HRt,
            other => anyhow::bail!("Unknown p47_router input: {other}"),
        });
    }
    let plan = typed.into_optimized()?.into_runnable()?;
    Ok((TypedSimpleState::new(&plan)?, slots))
}

#[derive(Debug, Clone, Copy, Default)]
pub struct P47HopBreakdown {
    pub stock_enc_ms: f64,
    pub stock_dec_ms: f64,
    pub stock_erb_ms: f64,
    pub sing_ms: f64,
    pub router_ms: f64,
    pub dsp_ms: f64,
    pub total_ms: f64,
    pub raw_nonfinite: bool,
    pub z_route: [f32; 3],
}

/// RAII guard that marks a worker thread dead and wakes waiters on any exit or panic.
struct WorkerAliveGuard<T> {
    dead: Arc<AtomicBool>,
    resp: Arc<(Mutex<Option<T>>, Condvar)>,
}

impl<T> Drop for WorkerAliveGuard<T> {
    fn drop(&mut self) {
        self.dead.store(true, Ordering::Release);
        let (_, cv) = &*self.resp;
        cv.notify_all();
    }
}

enum SingMsg {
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

pub(crate) struct SingWorkerOut {
    pub(crate) seq: u64,
    pub(crate) m_v: [f32; P44_ERB],
    pub(crate) c_v: [f32; P44_DF * P44_TAPS * 2],
    pub(crate) z_pf: [f32; 2],
    pub(crate) states_finite: bool,
    pub(crate) sing_ms: f64,
    pub(crate) err: Option<String>,
}

pub(crate) struct A2SingWorker {
    req: Arc<(Mutex<Option<SingMsg>>, Condvar)>,
    resp: Arc<(Mutex<Option<SingWorkerOut>>, Condvar)>,
    stop: Arc<AtomicBool>,
    dead: Arc<AtomicBool>,
    seq: u64,
    handle: Option<JoinHandle<()>>,
}

impl A2SingWorker {
    pub(crate) fn spawn(
        mut sing: TypedSimpleState,
        sing_slots: Vec<SingSlot>,
        mut sing_states: Vec<TValue>,
        high_priority: bool,
    ) -> Self {
        let req = Arc::new((Mutex::new(None::<SingMsg>), Condvar::new()));
        let resp = Arc::new((Mutex::new(None::<SingWorkerOut>), Condvar::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let dead = Arc::new(AtomicBool::new(false));
        let (req_c, resp_c, stop_c, dead_c) = (
            Arc::clone(&req),
            Arc::clone(&resp),
            Arc::clone(&stop),
            Arc::clone(&dead),
        );

        let handle = thread::spawn(move || {
            let _alive = WorkerAliveGuard {
                dead: dead_c,
                resp: Arc::clone(&resp_c),
            };
            let _prio = ProAudioGuard::enter(high_priority);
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
                    SingMsg::Reset { seq } => {
                        let err = make_zero_states(P47Arch::A2)
                            .map(|st| sing_states = st)
                            .err()
                            .map(|e| e.to_string());
                        SingWorkerOut {
                            seq,
                            m_v: [0.0; P44_ERB],
                            c_v: [0.0; P44_DF * P44_TAPS * 2],
                            z_pf: [0.0; 2],
                            states_finite: true,
                            sing_ms: 0.0,
                            err,
                        }
                    }
                    SingMsg::Run {
                        seq,
                        feat_erb,
                        feat_spec,
                        ac176,
                    } => {
                        let t0 = Instant::now();
                        let res: Result<([f32; P44_ERB], [f32; P44_DF * P44_TAPS * 2], [f32; 2])> =
                            (|| {
                                let mut s_in = TVec::with_capacity(sing_slots.len());
                                for &slot in &sing_slots {
                                    s_in.push(match slot {
                                        SingSlot::FeatErb => feat_erb.clone(),
                                        SingSlot::FeatSpec => feat_spec.clone(),
                                        SingSlot::Ac176 => ac176.clone(),
                                        SingSlot::State(idx) => sing_states[idx].clone(),
                                        _ => anyhow::bail!("Invalid slot for A2 worker"),
                                    });
                                }
                                let mut s_out = sing.run(s_in)?;
                                ensure!(
                                    s_out.len() == 3 + sing_states.len(),
                                    "p47_sing A2 worker output mismatch"
                                );
                                for idx in (0..sing_states.len()).rev() {
                                    sing_states[idx] = s_out.pop().unwrap();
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
                                let z_v = zpf_t.to_plain_array_view::<f32>()?;
                                let zs = z_v.as_slice().context("z_pf contiguous")?;
                                Ok((m_v, c_v, [zs[0], zs[1]]))
                            })();
                        let sing_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        match res {
                            Ok((m_v, c_v, z_pf)) => {
                                let states_finite = sing_states.iter().all(tvalue_all_finite);
                                SingWorkerOut {
                                    seq,
                                    m_v,
                                    c_v,
                                    z_pf,
                                    states_finite,
                                    sing_ms,
                                    err: None,
                                }
                            }
                            Err(e) => SingWorkerOut {
                                seq,
                                m_v: [0.0; P44_ERB],
                                c_v: [0.0; P44_DF * P44_TAPS * 2],
                                z_pf: [0.0; 2],
                                states_finite: false,
                                sing_ms,
                                err: Some(e.to_string()),
                            },
                        }
                    }
                };
                let (lock, cv) = &*resp_c;
                if let Ok(mut g) = lock.lock() {
                    *g = Some(out);
                    cv.notify_one();
                }
            }
        });

        Self {
            req,
            resp,
            stop,
            dead,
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
            "A2SingWorker exited unexpectedly"
        );
        self.seq += 1;
        let seq = self.seq;
        let (lock, cv) = &*self.req;
        let mut g = lock
            .lock()
            .map_err(|_| anyhow::anyhow!("A2SingWorker req lock poisoned"))?;
        *g = Some(SingMsg::Run {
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
            .map_err(|_| anyhow::anyhow!("A2SingWorker resp lock poisoned"))?;
        let deadline = Instant::now() + WORKER_WAIT_TIMEOUT;
        loop {
            if let Some(o) = g.take() {
                ensure!(o.seq == expected_seq, "A2SingWorker seq mismatch");
                if let Some(err) = o.err {
                    anyhow::bail!("A2SingWorker error: {err}");
                }
                return Ok(o);
            }
            ensure!(
                !self.dead.load(Ordering::Acquire),
                "A2SingWorker died before completing seq {expected_seq}"
            );
            let now = Instant::now();
            ensure!(
                now < deadline,
                "A2SingWorker timed out waiting for seq {expected_seq}"
            );
            let (ng, _) = cv
                .wait_timeout(g, deadline.saturating_duration_since(now))
                .map_err(|_| anyhow::anyhow!("A2SingWorker wait poisoned"))?;
            g = ng;
        }
    }

    pub(crate) fn reset(&mut self) -> Result<()> {
        ensure!(
            !self.dead.load(Ordering::Acquire),
            "A2SingWorker dead on reset"
        );
        self.seq += 1;
        let seq = self.seq;
        {
            let (lock, cv) = &*self.req;
            let mut g = lock
                .lock()
                .map_err(|_| anyhow::anyhow!("A2SingWorker req lock poisoned"))?;
            *g = Some(SingMsg::Reset { seq });
            cv.notify_one();
        }
        let _ = self.wait(seq)?;
        Ok(())
    }
}

impl Drop for A2SingWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Ok(_g) = self.req.0.lock() {
            self.req.1.notify_all();
        }
        bounded_join_worker(&self.dead, &self.resp, self.handle.take(), "A2SingWorker");
    }
}

enum ErbMsg {
    Run {
        seq: u64,
        emb: TValue,
        e3: TValue,
        e2: TValue,
        e1: TValue,
        e0: TValue,
    },
    Reset {
        seq: u64,
    },
}

pub(crate) struct ErbWorkerOut {
    pub(crate) seq: u64,
    pub(crate) stock_gains: [f32; P44_ERB],
    pub(crate) stock_erb_ms: f64,
    pub(crate) err: Option<String>,
}

/// Dedicated bounded co-worker executing immutable `stock_erb` concurrently with `stock_df`.
pub(crate) struct StockErbWorker {
    req: Arc<(Mutex<Option<ErbMsg>>, Condvar)>,
    resp: Arc<(Mutex<Option<ErbWorkerOut>>, Condvar)>,
    stop: Arc<AtomicBool>,
    dead: Arc<AtomicBool>,
    seq: u64,
    handle: Option<JoinHandle<()>>,
}

impl StockErbWorker {
    pub(crate) fn spawn(mut stock_erb: TypedSimpleState, high_priority: bool) -> Self {
        let req = Arc::new((Mutex::new(None::<ErbMsg>), Condvar::new()));
        let resp = Arc::new((Mutex::new(None::<ErbWorkerOut>), Condvar::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let dead = Arc::new(AtomicBool::new(false));
        let (req_c, resp_c, stop_c, dead_c) = (
            Arc::clone(&req),
            Arc::clone(&resp),
            Arc::clone(&stop),
            Arc::clone(&dead),
        );

        let handle = thread::spawn(move || {
            let _alive = WorkerAliveGuard {
                dead: dead_c,
                resp: Arc::clone(&resp_c),
            };
            let _prio = ProAudioGuard::enter(high_priority);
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
                    ErbMsg::Reset { seq } => {
                        let err = stock_erb
                            .plan()
                            .spawn()
                            .map(|st| stock_erb = st)
                            .err()
                            .map(|e| e.to_string());
                        ErbWorkerOut {
                            seq,
                            stock_gains: [0.0; P44_ERB],
                            stock_erb_ms: 0.0,
                            err,
                        }
                    }
                    ErbMsg::Run {
                        seq,
                        emb,
                        e3,
                        e2,
                        e1,
                        e0,
                    } => {
                        let t0 = Instant::now();
                        let res: Result<[f32; P44_ERB]> = (|| {
                            let out = stock_erb.run(tvec![emb, e3, e2, e1, e0])?;
                            let view = out[0].to_plain_array_view::<f32>()?;
                            let sl = view.as_slice().context("stock gains contiguous")?;
                            Ok(sl.try_into()?)
                        })();
                        let stock_erb_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        match res {
                            Ok(stock_gains) => ErbWorkerOut {
                                seq,
                                stock_gains,
                                stock_erb_ms,
                                err: None,
                            },
                            Err(e) => ErbWorkerOut {
                                seq,
                                stock_gains: [0.0; P44_ERB],
                                stock_erb_ms,
                                err: Some(e.to_string()),
                            },
                        }
                    }
                };
                let (lock, cv) = &*resp_c;
                if let Ok(mut g) = lock.lock() {
                    *g = Some(out);
                    cv.notify_one();
                }
            }
        });

        Self {
            req,
            resp,
            stop,
            dead,
            seq: 0,
            handle: Some(handle),
        }
    }

    pub(crate) fn submit(
        &mut self,
        emb: TValue,
        e3: TValue,
        e2: TValue,
        e1: TValue,
        e0: TValue,
    ) -> Result<u64> {
        ensure!(
            !self.dead.load(Ordering::Acquire),
            "StockErbWorker exited unexpectedly"
        );
        self.seq += 1;
        let seq = self.seq;
        let (lock, cv) = &*self.req;
        let mut g = lock
            .lock()
            .map_err(|_| anyhow::anyhow!("StockErbWorker req lock poisoned"))?;
        *g = Some(ErbMsg::Run {
            seq,
            emb,
            e3,
            e2,
            e1,
            e0,
        });
        cv.notify_one();
        Ok(seq)
    }

    pub(crate) fn wait(&self, expected_seq: u64) -> Result<ErbWorkerOut> {
        let (lock, cv) = &*self.resp;
        let mut g = lock
            .lock()
            .map_err(|_| anyhow::anyhow!("StockErbWorker resp lock poisoned"))?;
        let deadline = Instant::now() + WORKER_WAIT_TIMEOUT;
        loop {
            if let Some(o) = g.take() {
                ensure!(o.seq == expected_seq, "StockErbWorker seq mismatch");
                if let Some(err) = o.err {
                    anyhow::bail!("StockErbWorker error: {err}");
                }
                return Ok(o);
            }
            ensure!(
                !self.dead.load(Ordering::Acquire),
                "StockErbWorker died before completing seq {expected_seq}"
            );
            let now = Instant::now();
            ensure!(
                now < deadline,
                "StockErbWorker timed out waiting for seq {expected_seq}"
            );
            let (ng, _) = cv
                .wait_timeout(g, deadline.saturating_duration_since(now))
                .map_err(|_| anyhow::anyhow!("StockErbWorker wait poisoned"))?;
            g = ng;
        }
    }

    pub(crate) fn reset(&mut self) -> Result<()> {
        ensure!(
            !self.dead.load(Ordering::Acquire),
            "StockErbWorker dead on reset"
        );
        self.seq += 1;
        let seq = self.seq;
        {
            let (lock, cv) = &*self.req;
            let mut g = lock
                .lock()
                .map_err(|_| anyhow::anyhow!("StockErbWorker req lock poisoned"))?;
            *g = Some(ErbMsg::Reset { seq });
            cv.notify_one();
        }
        let _ = self.wait(seq)?;
        Ok(())
    }
}

impl Drop for StockErbWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Ok(_g) = self.req.0.lock() {
            self.req.1.notify_all();
        }
        bounded_join_worker(&self.dead, &self.resp, self.handle.take(), "StockErbWorker");
    }
}
