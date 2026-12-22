//! Unit & failure-handling regression tests for `p48_worker::SyncBus` and `ParallelCtx`
//! (Audit #17 P0-1 & Audit #18 R1..R3).

use super::*;
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Barrier, atomic::AtomicU64},
    time::{Duration, Instant},
};

fn make_test_ctx(seq: u64, sync_cursor: u64, handle: Option<JoinHandle<()>>) -> ParallelCtx {
    ParallelCtx {
        bus: Arc::new(SyncBus::new()),
        req: Arc::new((Mutex::new(None), Condvar::new())),
        resp: Arc::new((Mutex::new(None), Condvar::new())),
        stop: Arc::new(AtomicBool::new(false)),
        dead: Arc::new(AtomicBool::new(false)),
        failed: Arc::new(AtomicBool::new(false)),
        affinity_applied: false,
        affinity_mask: 0,
        seq,
        sync_cursor,
        handle,
    }
}

fn empty_resp(seq: u64, err: Option<String>) -> WorkerResp {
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
        err,
    }
}

#[test]
fn sync_bus_wait_peer_times_out_when_peer_stalled_alive() {
    let seq = AtomicU64::new(0);
    let abort = AtomicBool::new(false);
    let t0 = Instant::now();
    let ok = SyncBus::wait_peer(&seq, 1, &abort, Duration::from_millis(30));
    let elapsed = t0.elapsed();
    assert!(!ok, "stalled alive peer must return false after timeout");
    assert!(
        elapsed >= Duration::from_millis(20) && elapsed < Duration::from_secs(2),
        "unexpected timeout duration: {elapsed:?}"
    );
}

#[test]
fn sync_bus_wait_peer_aborts_immediately_on_termination_flag() {
    let seq = AtomicU64::new(0);
    let abort = Arc::new(AtomicBool::new(false));
    let abort_c = Arc::clone(&abort);
    let h = thread::spawn(move || {
        thread::sleep(Duration::from_millis(15));
        abort_c.store(true, Ordering::Release);
    });
    let t0 = Instant::now();
    let ok = SyncBus::wait_peer(&seq, 1, &abort, Duration::from_secs(5));
    let elapsed = t0.elapsed();
    h.join().expect("aborter thread joined");
    assert!(!ok, "abort flag must terminate wait_peer");
    assert!(
        elapsed < Duration::from_secs(1),
        "abort took too long: {elapsed:?}"
    );
}

#[test]
fn sync_bus_production_exchanges_concurrent_hops_with_resp_handshake() {
    // Exercises production `SyncBus::{c1_pre,c2_pre,c1_gru,c2_gru,c1_dec,c2_dec}` and production
    // Mutex/Condvar req/resp framing (no artificial `base + 15` barrier).
    let bus = Arc::new(SyncBus::new());
    let req = Arc::new((Mutex::new(None::<(u64, u64)>), Condvar::new()));
    let resp = Arc::new((Mutex::new(None::<u64>), Condvar::new()));
    let stop = Arc::new(AtomicBool::new(false));

    let (bus_c, req_c, resp_c, stop_c) = (
        Arc::clone(&bus),
        Arc::clone(&req),
        Arc::clone(&resp),
        Arc::clone(&stop),
    );
    let hops = 64u64;

    let worker = thread::spawn(move || {
        loop {
            let (seq, base) = {
                let mut g = req_c.0.lock().unwrap();
                while g.is_none() && !stop_c.load(Ordering::Acquire) {
                    g = req_c.1.wait(g).unwrap();
                }
                if stop_c.load(Ordering::Acquire) {
                    break;
                }
                g.take().unwrap()
            };
            let tag_f = (seq - 1) as f32;
            // SAFETY: Single writer per hop via production SyncBus methods.
            let pre_s =
                unsafe { bus_c.c2_pre(base + 1, [tag_f + 1.0; H512], &stop_c) }.expect("c2_pre ok");
            assert_eq!(pre_s[0].to_bits(), (tag_f + 0.5).to_bits());

            // SAFETY: Single writer per hop on `c2_gru_hi[0]`.
            let (lo_s, lo_p) = unsafe {
                bus_c.c2_gru(
                    0,
                    base + 2,
                    ([tag_f + 2.0; H256], [tag_f + 3.0; H256]),
                    &stop_c,
                )
            }
            .expect("c2_gru 0 ok");
            assert_eq!(lo_s[H256 - 1].to_bits(), (tag_f + 2.5).to_bits());
            assert_eq!(lo_p[H256 - 1].to_bits(), (tag_f + 3.5).to_bits());

            // SAFETY: Single writer per hop on `c2_dec_x`.
            let (eh_s, dh_s) = unsafe {
                bus_c.c2_dec(
                    base + 3,
                    ([tag_f + 4.0; H512], [tag_f + 5.0; H512]),
                    &stop_c,
                )
            }
            .expect("c2_dec ok");
            assert_eq!(eh_s[1].to_bits(), (tag_f + 4.5).to_bits());
            assert_eq!(dh_s[1].to_bits(), (tag_f + 5.5).to_bits());

            for step_i in 0..5usize {
                let g = step_i + 1;
                let tag = base + 4 + step_i as u64;
                // SAFETY: Single writer per hop on `c2_gru_hi[g]`.
                let (ls, lp) = unsafe {
                    bus_c.c2_gru(
                        g,
                        tag,
                        (
                            [tag_f + 10.0 + g as f32; H256],
                            [tag_f + 20.0 + g as f32; H256],
                        ),
                        &stop_c,
                    )
                }
                .expect("c2_gru dec ok");
                assert_eq!(ls[0].to_bits(), (tag_f + 10.5 + g as f32).to_bits());
                assert_eq!(lp[0].to_bits(), (tag_f + 20.5 + g as f32).to_bits());
            }
            let mut rg = resp_c.0.lock().unwrap();
            *rg = Some(seq);
            resp_c.1.notify_one();
        }
    });

    for hop in 0..hops {
        let seq = hop + 1;
        let base = hop * 16;
        let tag_f = hop as f32;
        {
            let mut g = req.0.lock().unwrap();
            *g = Some((seq, base));
            req.1.notify_one();
        }
        // SAFETY: Single writer per hop via production SyncBus methods.
        let c2_pre =
            unsafe { bus.c1_pre(base + 1, [tag_f + 0.5; H512], &stop) }.expect("c1_pre ok");
        assert_eq!(c2_pre[0].to_bits(), (tag_f + 1.0).to_bits());

        // SAFETY: Single writer per hop on `c1_gru_lo[0]`.
        let (hs, hp) = unsafe {
            bus.c1_gru(
                0,
                base + 2,
                ([tag_f + 2.5; H256], [tag_f + 3.5; H256]),
                &stop,
            )
        }
        .expect("c1_gru 0 ok");
        assert_eq!(hs[0].to_bits(), (tag_f + 2.0).to_bits());
        assert_eq!(hp[0].to_bits(), (tag_f + 3.0).to_bits());

        // SAFETY: Single writer per hop on `c1_dec_x`.
        let (ep, dp) =
            unsafe { bus.c1_dec(base + 3, ([tag_f + 4.5; H512], [tag_f + 5.5; H512]), &stop) }
                .expect("c1_dec ok");
        assert_eq!(ep[1].to_bits(), (tag_f + 4.0).to_bits());
        assert_eq!(dp[1].to_bits(), (tag_f + 5.0).to_bits());

        for step_i in 0..5usize {
            let g = step_i + 1;
            let tag = base + 4 + step_i as u64;
            // SAFETY: Single writer per hop on `c1_gru_lo[g]`.
            let (hs_g, hp_g) = unsafe {
                bus.c1_gru(
                    g,
                    tag,
                    (
                        [tag_f + 10.5 + g as f32; H256],
                        [tag_f + 20.5 + g as f32; H256],
                    ),
                    &stop,
                )
            }
            .expect("c1_gru dec ok");
            assert_eq!(hs_g[0].to_bits(), (tag_f + 10.0 + g as f32).to_bits());
            assert_eq!(hp_g[0].to_bits(), (tag_f + 20.0 + g as f32).to_bits());
        }
        // Production end-of-hop response handshake
        let mut rg = resp.0.lock().unwrap();
        while rg.is_none() {
            rg = resp.1.wait(rg).unwrap();
        }
        assert_eq!(rg.take(), Some(seq));
    }

    stop.store(true, Ordering::Release);
    {
        let _g = req.0.lock().unwrap();
        req.1.notify_all();
    }
    worker.join().expect("worker joined cleanly");
}

#[test]
fn sync_cursor_overflow_fails_closed_near_u64_max() {
    // Audit #18 R1: sequence / sync_cursor wraparound must fail closed before overflowing.
    let mut ctx = make_test_ctx(1, u64::MAX - 15, None);
    let err = ctx
        .alloc_sync_base()
        .expect_err("sync_cursor near u64::MAX must fail closed");
    assert!(err.to_string().contains("sync_cursor exhausted"));
    assert!(ctx.failed.load(Ordering::Acquire));
    assert!(ctx.ensure_healthy().is_err());

    let mut ctx2 = make_test_ctx(u64::MAX, 0, None);
    let err2 = ctx2
        .alloc_seq()
        .expect_err("seq at u64::MAX must fail closed");
    assert!(err2.to_string().contains("seq counter exhausted"));
    assert!(ctx2.failed.load(Ordering::Acquire));
}

#[test]
fn stalled_reset_marks_context_failed_and_rejects_subsequent_calls() {
    // Audit #18 R2: a timed-out reset must permanently invalidate the context so delayed
    // responses can never corrupt a subsequent call.
    let mut ctx = make_test_ctx(0, 0, None);
    let req_c = Arc::clone(&ctx.req);
    let stop_c = Arc::clone(&ctx.stop);
    let dead_c = Arc::clone(&ctx.dead);
    let resp_c = Arc::clone(&ctx.resp);

    // Spawn a stalled worker that consumes Reset but never responds until stop is set.
    let handle = thread::spawn(move || {
        let _alive = DualAliveGuard {
            dead: dead_c,
            resp: resp_c,
        };
        while !stop_c.load(Ordering::Acquire) {
            let mut g = req_c.0.lock().unwrap();
            let _ = g.take();
            let (ng, _) = req_c.1.wait_timeout(g, Duration::from_millis(10)).unwrap();
            drop(ng);
        }
    });
    ctx.handle = Some(handle);

    let err = ctx
        .run_reset_with_timeout(Duration::from_millis(40))
        .expect_err("stalled reset must time out");
    assert!(err.to_string().contains("timed out"));
    assert!(
        ctx.failed.load(Ordering::Acquire),
        "failed reset must mark context failed"
    );
    assert!(
        ctx.stop.load(Ordering::Acquire),
        "failed reset must signal worker stop"
    );
    let err2 = ctx
        .run_reset_with_timeout(Duration::from_millis(40))
        .expect_err("subsequent reset after failed reset must be rejected immediately");
    assert!(err2.to_string().contains("prior sync/execution failure"));
}

#[test]
fn in_flight_guard_marks_failed_on_panic() {
    // Audit #18 R3: caught panic during in-flight operation must invalidate the context.
    let ctx = make_test_ctx(1, 16, None);
    let res = catch_unwind(AssertUnwindSafe(|| {
        let _guard = InFlightGuard::new(&ctx);
        panic!("simulated callback panic");
    }));
    assert!(res.is_err());
    assert!(ctx.failed.load(Ordering::Acquire));
    assert!(ctx.stop.load(Ordering::Acquire));
    assert!(ctx.ensure_healthy().is_err());
}

#[test]
fn worker_panic_sets_dead_and_wakes_wait_resp() {
    // Audit #19 §2.2: deterministic barrier-synchronized worker panic wakes waiting caller promptly.
    let mut ctx = make_test_ctx(0, 0, None);
    let dead_c = Arc::clone(&ctx.dead);
    let resp_c = Arc::clone(&ctx.resp);
    let req_c = Arc::clone(&ctx.req);
    let handle = thread::spawn(move || {
        let _alive = DualAliveGuard {
            dead: dead_c,
            resp: resp_c,
        };
        // Wait deterministically until main publishes the Reset request before panicking.
        let mut g = req_c.0.lock().unwrap();
        while g.is_none() {
            g = req_c.1.wait(g).unwrap();
        }
        panic!("simulated worker panic after request publication");
    });
    ctx.handle = Some(handle);

    let t0 = Instant::now();
    let err = ctx
        .run_reset_with_timeout(Duration::from_secs(5))
        .expect_err("panicking worker must abort wait_resp");
    assert!(err.to_string().contains("died"), "unexpected error: {err}");
    assert!(t0.elapsed() < Duration::from_secs(2));
    assert!(ctx.failed.load(Ordering::Acquire));
}

#[test]
fn mark_failed_lost_wakeup_exits_bounded_without_hang() {
    // Audit #19 §2.2: Deterministic barrier-synchronized reproduction of the lost-wakeup
    // interleaving (`worker holds req mutex -> observes g.is_none() && !stop -> main calls
    // mark_failed() hitting try_lock() miss + early notify_all() -> worker enters wait_timeout`).
    let mut ctx = make_test_ctx(0, 0, None);
    let req_c = Arc::clone(&ctx.req);
    let stop_c = Arc::clone(&ctx.stop);
    let dead_c = Arc::clone(&ctx.dead);
    let resp_c = Arc::clone(&ctx.resp);
    let b_lock_held = Arc::new(Barrier::new(2));
    let b_after_notify = Arc::new(Barrier::new(2));
    let (b1, b2) = (Arc::clone(&b_lock_held), Arc::clone(&b_after_notify));

    let handle = thread::spawn(move || {
        let _alive = DualAliveGuard {
            dead: dead_c,
            resp: resp_c,
        };
        let mut g = req_c.0.lock().unwrap();
        assert!(g.is_none() && !stop_c.load(Ordering::Acquire));
        // Hold `req.0` across the barrier so `mark_failed()` hits the `try_lock()` failure path
        // and emits `notify_all()` BEFORE this worker enters `cv.wait_timeout(...)`.
        b1.wait();
        b2.wait();
        let (ng, _) = req_c.1.wait_timeout(g, Duration::from_millis(20)).unwrap();
        g = ng;
        assert!(stop_c.load(Ordering::Acquire));
        drop(g);
    });
    ctx.handle = Some(handle);

    b_lock_held.wait();
    let t0 = Instant::now();
    ctx.mark_failed();
    b_after_notify.wait();

    ctx.handle
        .take()
        .unwrap()
        .join()
        .expect("worker exited cleanly");
    assert!(ctx.dead.load(Ordering::Acquire));
    assert!(
        t0.elapsed() < Duration::from_millis(500),
        "lost-wakeup recovery took too long: {:?}",
        t0.elapsed()
    );
}

#[test]
fn execute_guarded_tx_callback_error_and_panic_invalidate_live_tx() {
    // Audit #19 §2.2: Exercise production `execute_guarded_tx` on BOTH callback error AND callback
    // panic while a live transaction has published a request to a running worker thread.
    let mut ctx_err = make_test_ctx(0, 0, None);
    let err = ctx_err
        .execute_guarded_tx(|p, seq, base| -> Result<()> {
            assert_eq!(seq, 1);
            assert_eq!(base, 0);
            let mut g = p.req.0.lock().unwrap();
            *g = Some(DualMsg::Reset { seq });
            p.req.1.notify_one();
            anyhow::bail!("simulated on_stock_emb callback error")
        })
        .expect_err("callback error must propagate");
    assert!(err.to_string().contains("callback error"));
    assert!(ctx_err.failed.load(Ordering::Acquire));
    assert!(ctx_err.stop.load(Ordering::Acquire));
    assert!(ctx_err.ensure_healthy().is_err());

    let mut ctx_panic = make_test_ctx(0, 0, None);
    let res = catch_unwind(AssertUnwindSafe(|| {
        let _ = ctx_panic.execute_guarded_tx(|p, seq, _base| -> Result<()> {
            let mut g = p.req.0.lock().unwrap();
            *g = Some(DualMsg::Reset { seq });
            p.req.1.notify_one();
            panic!("simulated on_stock_emb live callback panic");
        });
    }));
    assert!(res.is_err());
    assert!(ctx_panic.failed.load(Ordering::Acquire));
    assert!(ctx_panic.stop.load(Ordering::Acquire));
    assert!(ctx_panic.ensure_healthy().is_err());
}

#[test]
fn delayed_stale_response_seq_mismatch_marks_failed() {
    // Audit #18 R2/R3: stale response with wrong sequence fails closed & invalidates context.
    let mut ctx = make_test_ctx(5, 80, None);
    {
        let mut g = ctx.resp.0.lock().unwrap();
        *g = Some(empty_resp(4, None));
    }
    let err = ctx
        .run_reset_with_timeout(Duration::from_millis(50))
        .expect_err("stale seq mismatch must fail");
    assert!(err.to_string().contains("seq mismatch"));
    assert!(ctx.failed.load(Ordering::Acquire));
    assert!(ctx.ensure_healthy().is_err());
}
