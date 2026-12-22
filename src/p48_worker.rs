//! Phase 48 Shared-Base Split-Half 2-Core Dual-Branch Engine & Worker (`P48DualEngine`).
//!
//! Reads immutable stock `DFN3-LL` GRU weights (`37.75 MB`) ONCE per hop across 2 distinct
//! physical cores (`18.88 MB/core`) while evaluating `W_stock @ [x_stock, x_priv]` simultaneously
//! and adding exact L3-resident rank-64 LoRA deltas (`6.29 MB` total, verified to `<= 1e-5`).
//!
//! Guarantees:
//!   - Exactly `1` dedicated persistent worker thread pinned to Physical Core 2 (`Condvar` sleep
//!     between 10 ms paced hops; lock-free split-half `AtomicU64` sync during a hop).
//!   - EXACT `0` `f32::to_bits()` mismatches between 1-thread serial and 2-core parallel modes.
//!   - EXACT `0` `f32::to_bits()` mismatches on stock speech vs standalone `StockFastRef`.

use anyhow::{Result, ensure};
use audio_core::{
    p44::{P44_DF, P44_ERB, P44_TAPS},
    p47::P47_ACOUSTIC_DIM,
};
use std::{
    path::Path,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[path = "p48_sync.rs"]
mod sync;
use sync::{SyncBus, WORKER_WAIT_TIMEOUT, join_halves};

use crate::{
    p47_sys::{ProAudioGuard, ThreadAffinityGuard},
    p47_worker::bounded_join_worker,
    p48_conv_ops::P48GateHeadsFast,
    p48_dfn3_fast::{Dfn3ConvPart, LowRankGruDeltas6, SharedGruWeights6},
    p48_filter::{DualHopOutputs, eval_dual_gru_both, eval_dual_gru_half},
    p48_gru::{H256, H512, load_onnx_f32_map},
};

#[allow(clippy::large_enum_variant)]
enum DualMsg {
    Run {
        seq: u64,
        base_sync: u64,
        feat_erb: [f32; P44_ERB],
        feat_spec: [f32; P44_DF * 2],
        ac176: [f32; P47_ACOUSTIC_DIM],
    },
    Reset {
        seq: u64,
    },
}

struct WorkerResp {
    seq: u64,
    m0: [f32; P44_ERB],
    c0: [f32; P44_DF * P44_TAPS * 2],
    z_pf: [f32; 2],
    presence: [f32; P44_ERB],
    interference: [f32; P44_ERB],
    states_finite: bool,
    sing_ms: f64,
    gate_heads_ms: f64,
    err: Option<String>,
}

struct DualAliveGuard {
    dead: Arc<AtomicBool>,
    resp: Arc<(Mutex<Option<WorkerResp>>, Condvar)>,
}

impl Drop for DualAliveGuard {
    fn drop(&mut self) {
        let _g = self.resp.0.lock();
        self.dead.store(true, Ordering::Release);
        self.resp.1.notify_all();
    }
}

struct ParallelCtx {
    bus: Arc<SyncBus>,
    req: Arc<(Mutex<Option<DualMsg>>, Condvar)>,
    resp: Arc<(Mutex<Option<WorkerResp>>, Condvar)>,
    stop: Arc<AtomicBool>,
    dead: Arc<AtomicBool>,
    failed: Arc<AtomicBool>,
    affinity_applied: bool,
    affinity_mask: usize,
    seq: u64,
    sync_cursor: u64,
    handle: Option<JoinHandle<()>>,
}

impl ParallelCtx {
    fn mark_failed(&self) {
        self.failed.store(true, Ordering::Release);
        self.stop.store(true, Ordering::Release);
        if let Ok(_g) = self.req.0.try_lock() {
            self.req.1.notify_all();
        } else {
            self.req.1.notify_all();
        }
    }

    fn ensure_healthy(&self) -> Result<()> {
        ensure!(
            !self.failed.load(Ordering::Acquire),
            "P48DualWorker unavailable after prior sync/execution failure"
        );
        ensure!(!self.dead.load(Ordering::Acquire), "P48DualWorker dead");
        Ok(())
    }

    fn alloc_seq(&mut self) -> Result<u64> {
        let Some(next) = self.seq.checked_add(1) else {
            self.mark_failed();
            anyhow::bail!("P48DualWorker seq counter exhausted");
        };
        self.seq = next;
        Ok(next)
    }

    fn alloc_sync_base(&mut self) -> Result<u64> {
        let base = self.sync_cursor;
        let Some(next) = base.checked_add(16) else {
            self.mark_failed();
            anyhow::bail!("P48DualWorker sync_cursor exhausted near u64::MAX");
        };
        self.sync_cursor = next;
        Ok(base)
    }

    fn execute_guarded_tx<T>(
        &mut self,
        body: impl FnOnce(&ParallelCtx, u64, u64) -> Result<T>,
    ) -> Result<T> {
        self.ensure_healthy()?;
        let seq = self.alloc_seq()?;
        let base_sync = self.alloc_sync_base()?;
        let mut op_guard = InFlightGuard::new(self);
        let out = body(self, seq, base_sync)?;
        op_guard.disarm();
        Ok(out)
    }

    fn run_reset_with_timeout(&mut self, timeout: Duration) -> Result<()> {
        self.ensure_healthy()?;
        let seq = self.alloc_seq()?;
        let mut op_guard = InFlightGuard::new(self);
        {
            let (lock, cv) = &*self.req;
            let mut g = lock
                .lock()
                .map_err(|_| anyhow::anyhow!("P48DualWorker req lock poisoned"))?;
            *g = Some(DualMsg::Reset { seq });
            cv.notify_one();
        }
        let _ = P48DualEngine::wait_resp_with_timeout(self, seq, timeout)?;
        op_guard.disarm();
        Ok(())
    }
}

/// RAII failure guard: any error or panic between request publication and clean response
/// completion permanently invalidates the worker context (`R2`/`R3`).
struct InFlightGuard<'a> {
    ctx: &'a ParallelCtx,
    disarmed: bool,
}

impl<'a> InFlightGuard<'a> {
    fn new(ctx: &'a ParallelCtx) -> Self {
        Self {
            ctx,
            disarmed: false,
        }
    }

    fn disarm(&mut self) {
        self.disarmed = true;
    }
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if !self.disarmed {
            self.ctx.mark_failed();
        }
    }
}

impl Drop for ParallelCtx {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Ok(_g) = self.req.0.try_lock() {
            self.req.1.notify_all();
        } else {
            self.req.1.notify_all();
        }
        bounded_join_worker(&self.dead, &self.resp, self.handle.take(), "P48DualWorker");
    }
}

struct SerialPriv {
    priv_conv: Box<Dfn3ConvPart>,
    gate_heads: P48GateHeadsFast,
}

/// Complete Shared-Base Dual-Branch Engine supporting both 1-thread serial and 2-core parallel modes.
pub(crate) struct P48DualEngine {
    use_avx2: bool,
    grus: Arc<SharedGruWeights6>,
    deltas: Arc<LowRankGruDeltas6>,
    stock_conv: Box<Dfn3ConvPart>,
    h_s: [[f32; H512]; 6],
    h_p: [[f32; H512]; 6],
    serial: Option<SerialPriv>,
    par: Option<ParallelCtx>,
}

impl P48DualEngine {
    pub(crate) fn load(
        assets_dir: &Path,
        bundle_dir: &Path,
        parallel_branch: bool,
        high_priority: bool,
        worker_core_mask: Option<usize>,
    ) -> Result<Box<Self>> {
        let ll = assets_dir.join("ll");
        let se = load_onnx_f32_map(&ll.join("enc.onnx"))?;
        let sb = load_onnx_f32_map(&ll.join("erb_dec.onnx"))?;
        let sd = load_onnx_f32_map(&ll.join("df_dec.onnx"))?;
        let pe = load_onnx_f32_map(&bundle_dir.join("priv_enc.onnx"))?;
        let pb = load_onnx_f32_map(&bundle_dir.join("priv_erb_dec.onnx"))?;
        let pd = load_onnx_f32_map(&bundle_dir.join("priv_df_dec.onnx"))?;

        let stock_conv = Dfn3ConvPart::from_maps(&se, &sb, &sd)?;
        let priv_conv = Dfn3ConvPart::from_maps(&pe, &pb, &pd)?;
        let use_avx2 = stock_conv.use_avx2;
        let grus = Arc::new(SharedGruWeights6::from_maps(&se, &sb, &sd)?);
        let deltas = Arc::new(LowRankGruDeltas6::from_maps(&se, &sb, &sd, &pe, &pb, &pd)?);
        let gate_heads = P48GateHeadsFast::load(&bundle_dir.join("p48_gate_heads.onnx"))?;

        if !parallel_branch {
            return Ok(Box::new(Self {
                use_avx2,
                grus,
                deltas,
                stock_conv,
                h_s: [[0.0; H512]; 6],
                h_p: [[0.0; H512]; 6],
                serial: Some(SerialPriv {
                    priv_conv,
                    gate_heads,
                }),
                par: None,
            }));
        }

        let bus = Arc::new(SyncBus::new());
        let req = Arc::new((Mutex::new(None::<DualMsg>), Condvar::new()));
        let resp = Arc::new((Mutex::new(None::<WorkerResp>), Condvar::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let dead = Arc::new(AtomicBool::new(false));
        let failed = Arc::new(AtomicBool::new(false));
        let aff_ready = Arc::new((Mutex::new(None::<(bool, usize)>), Condvar::new()));

        let (bus_c, req_c, resp_c, stop_c, dead_c, failed_c, aff_c, grus_c, deltas_c) = (
            Arc::clone(&bus),
            Arc::clone(&req),
            Arc::clone(&resp),
            Arc::clone(&stop),
            Arc::clone(&dead),
            Arc::clone(&failed),
            Arc::clone(&aff_ready),
            Arc::clone(&grus),
            Arc::clone(&deltas),
        );

        let handle = thread::spawn(move || {
            let _alive = DualAliveGuard {
                dead: dead_c,
                resp: Arc::clone(&resp_c),
            };
            let _prio = ProAudioGuard::enter(high_priority);
            let aff = ThreadAffinityGuard::pin(worker_core_mask);
            if let Ok(mut g) = aff_c.0.lock() {
                *g = Some((aff.applied, aff.mask));
                aff_c.1.notify_one();
            }

            let mut p_conv = priv_conv;
            let mut gh = gate_heads;
            let mut w_hs = [[0.0f32; H512]; 6];
            let mut w_hp = [[0.0f32; H512]; 6];

            loop {
                let msg = {
                    let (lock, cv) = &*req_c;
                    let Ok(mut g) = lock.lock() else { break };
                    while g.is_none() && !stop_c.load(Ordering::Acquire) {
                        // Bounded 20 ms idle wait: zero spurious wakeups during 10 ms paced streaming
                        // while guaranteeing bounded worker shutdown even under a lost-wakeup race.
                        let Ok((ng, _)) = cv.wait_timeout(g, Duration::from_millis(20)) else {
                            return;
                        };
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
                    DualMsg::Reset { seq } => {
                        p_conv.reset();
                        gh.reset();
                        w_hs = [[0.0; H512]; 6];
                        w_hp = [[0.0; H512]; 6];
                        WorkerResp {
                            seq,
                            m0: [0.0; P44_ERB],
                            c0: [0.0; P44_DF * P44_TAPS * 2],
                            z_pf: [0.0; 2],
                            presence: [0.5; P44_ERB],
                            interference: [0.5; P44_ERB],
                            states_finite: true,
                            sing_ms: 0.0,
                            gate_heads_ms: 0.0,
                            err: None,
                        }
                    }
                    DualMsg::Run {
                        seq,
                        base_sync,
                        feat_erb,
                        feat_spec,
                        ac176,
                    } => {
                        let t0 = Instant::now();
                        let mut h_in_p = [0.0f32; H512];
                        p_conv.enc_pre_gru(&feat_erb, &feat_spec, &mut h_in_p);
                        // SAFETY: Single per-hop write to `c2_pre_x` synchronized on `base_sync + 1`.
                        let Some(x_s0) = (unsafe { bus_c.c2_pre(base_sync + 1, h_in_p, &stop_c) })
                        else {
                            failed_c.store(true, Ordering::Release);
                            break;
                        };
                        let (mut hs_hi, mut hp_hi) = ([0.0f32; H256], [0.0f32; H256]);
                        eval_dual_gru_half(
                            &grus_c, &deltas_c, 0, 1, &x_s0, &h_in_p, &w_hs[0], &w_hp[0],
                            &mut hs_hi, &mut hp_hi, use_avx2,
                        );
                        // SAFETY: Single per-hop write to `c2_gru_hi[0]` synchronized on `base_sync + 2`.
                        let Some(lo0) =
                            (unsafe { bus_c.c2_gru(0, base_sync + 2, (hs_hi, hp_hi), &stop_c) })
                        else {
                            failed_c.store(true, Ordering::Release);
                            break;
                        };
                        join_halves(&mut w_hs[0], &mut w_hp[0], lo0, (hs_hi, hp_hi));

                        let (mut emb_p, mut eh_p, mut dh_p) =
                            ([0.0f32; H512], [0.0f32; H512], [0.0f32; H512]);
                        p_conv.enc_out_and_dec_in(&w_hp[0], &mut emb_p, &mut eh_p, &mut dh_p);
                        let t_gh = Instant::now();
                        let (z_pf, presence, interference) = gh.run_hop(&emb_p, &ac176);
                        let gate_heads_ms = t_gh.elapsed().as_secs_f64() * 1000.0;

                        // SAFETY: Single per-hop write to `c2_dec_x` synchronized on `base_sync + 3`.
                        let Some((eh_s, dh_s)) =
                            (unsafe { bus_c.c2_dec(base_sync + 3, (eh_p, dh_p), &stop_c) })
                        else {
                            failed_c.store(true, Ordering::Release);
                            break;
                        };
                        let mut aborted = false;
                        for step_i in 0..5usize {
                            let g = step_i + 1;
                            let (in_s, in_p) = match g {
                                1 => (eh_s, eh_p),
                                2 => (w_hs[1], w_hp[1]),
                                3 => (dh_s, dh_p),
                                4 => (w_hs[3], w_hp[3]),
                                _ => (w_hs[4], w_hp[4]),
                            };
                            eval_dual_gru_half(
                                &grus_c, &deltas_c, g, 1, &in_s, &in_p, &w_hs[g], &w_hp[g],
                                &mut hs_hi, &mut hp_hi, use_avx2,
                            );
                            let tag = base_sync + 4 + step_i as u64;
                            // SAFETY: Single per-hop write to `c2_gru_hi[g]` synchronized on `tag`.
                            let Some(lo_g) =
                                (unsafe { bus_c.c2_gru(g, tag, (hs_hi, hp_hi), &stop_c) })
                            else {
                                failed_c.store(true, Ordering::Release);
                                aborted = true;
                                break;
                            };
                            join_halves(&mut w_hs[g], &mut w_hp[g], lo_g, (hs_hi, hp_hi));
                        }
                        if aborted {
                            break;
                        }

                        // Final private convs
                        let mut m0 = [0.0f32; P44_ERB];
                        let mut c0 = [0.0f32; P44_DF * P44_TAPS * 2];
                        p_conv.erb_post_gru(&w_hp[2], &mut m0);
                        p_conv.df_post_gru(&emb_p, &w_hp[5], &mut c0);
                        let sing_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        let states_finite = w_hp.iter().all(|h| h.iter().all(|v| v.is_finite()))
                            && emb_p.iter().all(|v| v.is_finite())
                            && gh.states_finite();
                        WorkerResp {
                            seq,
                            m0,
                            c0,
                            z_pf,
                            presence,
                            interference,
                            states_finite,
                            sing_ms,
                            gate_heads_ms,
                            err: None,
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

        Ok(Box::new(Self {
            use_avx2,
            grus,
            deltas,
            stock_conv,
            h_s: [[0.0; H512]; 6],
            h_p: [[0.0; H512]; 6],
            serial: None,
            par: Some(ParallelCtx {
                bus,
                req,
                resp,
                stop,
                dead,
                failed,
                affinity_applied,
                affinity_mask,
                seq: 0,
                sync_cursor: 0,
                handle: Some(handle),
            }),
        }))
    }

    pub(crate) fn parallel_active(&self) -> bool {
        self.par.is_some()
    }

    pub(crate) fn worker_affinity(&self) -> (bool, usize) {
        self.par
            .as_ref()
            .map(|p| (p.affinity_applied, p.affinity_mask))
            .unwrap_or((false, 0))
    }

    pub(crate) fn stock_states_finite(&self) -> bool {
        self.h_s.iter().all(|h| h.iter().all(|v| v.is_finite()))
    }

    pub(crate) fn reset(&mut self) -> Result<()> {
        self.stock_conv.reset();
        self.h_s = [[0.0; H512]; 6];
        self.h_p = [[0.0; H512]; 6];
        if let Some(s) = &mut self.serial {
            s.priv_conv.reset();
            s.gate_heads.reset();
        } else if let Some(p) = &mut self.par {
            p.run_reset_with_timeout(WORKER_WAIT_TIMEOUT)?;
        }
        Ok(())
    }

    fn wait_resp(p: &ParallelCtx, expected_seq: u64) -> Result<WorkerResp> {
        Self::wait_resp_with_timeout(p, expected_seq, WORKER_WAIT_TIMEOUT)
    }

    fn wait_resp_with_timeout(
        p: &ParallelCtx,
        expected_seq: u64,
        timeout: Duration,
    ) -> Result<WorkerResp> {
        let (lock, cv) = &*p.resp;
        let mut g = lock
            .lock()
            .map_err(|_| anyhow::anyhow!("P48DualWorker resp lock poisoned"))?;
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(o) = g.take() {
                ensure!(o.seq == expected_seq, "P48DualWorker seq mismatch");
                if let Some(err) = o.err {
                    anyhow::bail!("P48DualWorker error: {err}");
                }
                return Ok(o);
            }
            ensure!(
                !p.dead.load(Ordering::Acquire),
                "P48DualWorker died waiting for seq {expected_seq}"
            );
            let now = Instant::now();
            ensure!(
                now < deadline,
                "P48DualWorker timed out on seq {expected_seq}"
            );
            let (ng, _) = cv
                .wait_timeout(g, deadline.saturating_duration_since(now))
                .map_err(|_| anyhow::anyhow!("P48DualWorker wait poisoned"))?;
            g = ng;
        }
    }

    pub(crate) fn run_hop(
        &mut self,
        feat_erb: &[f32; P44_ERB],
        feat_spec: &[f32; P44_DF * 2],
        ac176: &[f32; P47_ACOUSTIC_DIM],
        mut on_stock_emb: impl FnMut(&[f32; H512]) -> Result<()>,
    ) -> Result<DualHopOutputs> {
        let t0 = Instant::now();
        if let Some(p) = &mut self.par {
            let stock_conv = &mut self.stock_conv;
            let grus = &self.grus;
            let deltas = &self.deltas;
            let h_s = &mut self.h_s;
            let h_p = &mut self.h_p;
            let use_avx2 = self.use_avx2;
            let out = p.execute_guarded_tx(|p, seq, base_sync| {
                {
                    let (lock, cv) = &*p.req;
                    let mut g = lock
                        .lock()
                        .map_err(|_| anyhow::anyhow!("P48DualWorker req lock poisoned"))?;
                    *g = Some(DualMsg::Run {
                        seq,
                        base_sync,
                        feat_erb: *feat_erb,
                        feat_spec: *feat_spec,
                        ac176: *ac176,
                    });
                    cv.notify_one();
                }

                let mut h_in_s = [0.0f32; H512];
                stock_conv.enc_pre_gru(feat_erb, feat_spec, &mut h_in_s);
                // SAFETY: Single per-hop write to `c1_pre_x` synchronized on `base_sync + 1`.
                let Some(h_in_p) = (unsafe { p.bus.c1_pre(base_sync + 1, h_in_s, &p.dead) }) else {
                    anyhow::bail!("P48DualWorker timed out or died at sync 1");
                };
                let (mut hs_lo, mut hp_lo) = ([0.0f32; H256], [0.0f32; H256]);
                eval_dual_gru_half(
                    grus, deltas, 0, 0, &h_in_s, &h_in_p, &h_s[0], &h_p[0], &mut hs_lo, &mut hp_lo,
                    use_avx2,
                );
                // SAFETY: Single per-hop write to `c1_gru_lo[0]` synchronized on `base_sync + 2`.
                let Some(hi0) =
                    (unsafe { p.bus.c1_gru(0, base_sync + 2, (hs_lo, hp_lo), &p.dead) })
                else {
                    anyhow::bail!("P48DualWorker timed out or died at sync 2");
                };
                join_halves(&mut h_s[0], &mut h_p[0], (hs_lo, hp_lo), hi0);

                let (mut emb_s, mut eh_s, mut dh_s) =
                    ([0.0f32; H512], [0.0f32; H512], [0.0f32; H512]);
                stock_conv.enc_out_and_dec_in(&h_s[0], &mut emb_s, &mut eh_s, &mut dh_s);
                on_stock_emb(&emb_s)?;
                // SAFETY: Single per-hop write to `c1_dec_x` synchronized on `base_sync + 3`.
                let Some((eh_p, dh_p)) =
                    (unsafe { p.bus.c1_dec(base_sync + 3, (eh_s, dh_s), &p.dead) })
                else {
                    anyhow::bail!("P48DualWorker timed out or died at sync 3");
                };
                for step_i in 0..5usize {
                    let g = step_i + 1;
                    let (in_s, in_p) = match g {
                        1 => (eh_s, eh_p),
                        2 => (h_s[1], h_p[1]),
                        3 => (dh_s, dh_p),
                        4 => (h_s[3], h_p[3]),
                        _ => (h_s[4], h_p[4]),
                    };
                    eval_dual_gru_half(
                        grus, deltas, g, 0, &in_s, &in_p, &h_s[g], &h_p[g], &mut hs_lo, &mut hp_lo,
                        use_avx2,
                    );
                    let tag = base_sync + 4 + step_i as u64;
                    // SAFETY: Single per-hop write to `c1_gru_lo[g]` synchronized on `tag`.
                    let Some(hi_g) = (unsafe { p.bus.c1_gru(g, tag, (hs_lo, hp_lo), &p.dead) })
                    else {
                        anyhow::bail!("P48DualWorker timed out or died at decoder sync {step_i}");
                    };
                    join_halves(&mut h_s[g], &mut h_p[g], (hs_lo, hp_lo), hi_g);
                }

                let mut stock_gains = [0.0f32; P44_ERB];
                let mut stock_weights = [0.0f32; P44_DF * P44_TAPS * 2];
                stock_conv.erb_post_gru(&h_s[2], &mut stock_gains);
                stock_conv.df_post_gru(&emb_s, &h_s[5], &mut stock_weights);
                let stock_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let wr = Self::wait_resp(p, seq)?;
                let stock_fin = h_s.iter().all(|h| h.iter().all(|v| v.is_finite()));
                Ok(DualHopOutputs {
                    stock_emb: emb_s,
                    stock_gains,
                    stock_weights,
                    m0: wr.m0,
                    c0: wr.c0,
                    z_pf: wr.z_pf,
                    presence: wr.presence,
                    interference: wr.interference,
                    states_finite: wr.states_finite && stock_fin,
                    stock_ms,
                    sing_ms: wr.sing_ms,
                    gate_heads_ms: wr.gate_heads_ms,
                })
            })?;
            return Ok(out);
        }

        // Exact 1-thread serial path (identical per-half math -> 0 bit mismatches vs parallel!)
        let sp = self.serial.as_mut().unwrap();
        let mut h_in_s = [0.0f32; H512];
        let mut h_in_p = [0.0f32; H512];
        self.stock_conv
            .enc_pre_gru(feat_erb, feat_spec, &mut h_in_s);
        sp.priv_conv.enc_pre_gru(feat_erb, feat_spec, &mut h_in_p);

        eval_dual_gru_both(
            &self.grus,
            &self.deltas,
            0,
            &h_in_s,
            &h_in_p,
            &mut self.h_s[0],
            &mut self.h_p[0],
            self.use_avx2,
        );

        let mut emb_s = [0.0f32; H512];
        let mut eh_s = [0.0f32; H512];
        let mut dh_s = [0.0f32; H512];
        let mut emb_p = [0.0f32; H512];
        let mut eh_p = [0.0f32; H512];
        let mut dh_p = [0.0f32; H512];
        self.stock_conv
            .enc_out_and_dec_in(&self.h_s[0], &mut emb_s, &mut eh_s, &mut dh_s);
        sp.priv_conv
            .enc_out_and_dec_in(&self.h_p[0], &mut emb_p, &mut eh_p, &mut dh_p);
        on_stock_emb(&emb_s)?;
        let t_gh = Instant::now();
        let (z_pf, presence, interference) = sp.gate_heads.run_hop(&emb_p, ac176);
        let gate_heads_ms = t_gh.elapsed().as_secs_f64() * 1000.0;

        for g_idx in 1..=5usize {
            let (in_s, in_p) = match g_idx {
                1 => (eh_s, eh_p),
                2 => (self.h_s[1], self.h_p[1]),
                3 => (dh_s, dh_p),
                4 => (self.h_s[3], self.h_p[3]),
                _ => (self.h_s[4], self.h_p[4]),
            };
            eval_dual_gru_both(
                &self.grus,
                &self.deltas,
                g_idx,
                &in_s,
                &in_p,
                &mut self.h_s[g_idx],
                &mut self.h_p[g_idx],
                self.use_avx2,
            );
        }

        let mut stock_gains = [0.0f32; P44_ERB];
        let mut stock_weights = [0.0f32; P44_DF * P44_TAPS * 2];
        let mut m0 = [0.0f32; P44_ERB];
        let mut c0 = [0.0f32; P44_DF * P44_TAPS * 2];
        self.stock_conv.erb_post_gru(&self.h_s[2], &mut stock_gains);
        self.stock_conv
            .df_post_gru(&emb_s, &self.h_s[5], &mut stock_weights);
        sp.priv_conv.erb_post_gru(&self.h_p[2], &mut m0);
        sp.priv_conv.df_post_gru(&emb_p, &self.h_p[5], &mut c0);

        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gate_fin = sp.gate_heads.states_finite();
        let states_finite = self.stock_states_finite()
            && self.h_p.iter().all(|h| h.iter().all(|v| v.is_finite()))
            && emb_p.iter().all(|v| v.is_finite())
            && gate_fin;
        Ok(DualHopOutputs {
            stock_emb: emb_s,
            stock_gains,
            stock_weights,
            m0,
            c0,
            z_pf,
            presence,
            interference,
            states_finite,
            stock_ms: total_ms,
            sing_ms: total_ms,
            gate_heads_ms,
        })
    }
}

#[cfg(test)]
#[path = "p48_worker_tests.rs"]
mod tests;
