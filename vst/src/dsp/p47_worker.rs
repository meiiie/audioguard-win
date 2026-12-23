//! Zero-allocation low-jitter co-worker running the Private Folded `Dfn3Core` + `P47GateNet`
//! concurrently with the main thread's Immutable Stock `Dfn3Core`.
//!
//! Uses a hybrid atomic spin-then-park wakeup (pure safe Rust, `#![forbid(unsafe_code)]`,
//! zero per-hop heap allocations, deterministic `Drop`) to eliminate Windows Condvar wakeup
//! jitter during live speech/singing transitions.

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use audio_core::{p44::P44_DF, p44::P44_ERB, p44::P44_TAPS, p47::P47_ACOUSTIC_DIM};

use super::dfn3_conv::{DF_BINS, ERB_BANDS};
use super::dfn3_core::Dfn3Core;
use super::p47_heads::P47GateNet;

const CMD_IDLE: u8 = 0;
const CMD_RUN: u8 = 1;
const CMD_RESET: u8 = 2;
const CMD_STOP: u8 = 3;
const SPIN_ITERS: u32 = 8_192;

struct SharedSlot {
    cmd: u8,
    seq: u64,
    bands: [f32; ERB_BANDS],
    feat_spec: [f32; DF_BINS * 2],
    ac_buf: [f32; P47_ACOUSTIC_DIM],
    m_v: [f32; P44_ERB],
    c_v: [f32; P44_DF * P44_TAPS * 2],
    z_pf: [f32; 2],
}

impl SharedSlot {
    fn new() -> Self {
        Self {
            cmd: CMD_IDLE,
            seq: 0,
            bands: [0.0; ERB_BANDS],
            feat_spec: [0.0; DF_BINS * 2],
            ac_buf: [0.0; P47_ACOUSTIC_DIM],
            m_v: [0.0; P44_ERB],
            c_v: [0.0; P44_DF * P44_TAPS * 2],
            z_pf: [0.0; 2],
        }
    }
}

struct WorkerSync {
    slot: Mutex<SharedSlot>,
    wake_worker: Condvar,
    wake_main: Condvar,
    req_seq: AtomicU64,
    done_seq: AtomicU64,
    stop: AtomicBool,
}

impl WorkerSync {
    fn new() -> Self {
        Self {
            slot: Mutex::new(SharedSlot::new()),
            wake_worker: Condvar::new(),
            wake_main: Condvar::new(),
            req_seq: AtomicU64::new(0),
            done_seq: AtomicU64::new(0),
            stop: AtomicBool::new(false),
        }
    }
}

pub struct P47PrivWorker {
    sync: Arc<WorkerSync>,
    handle: Option<JoinHandle<()>>,
    last_seq: u64,
}

impl P47PrivWorker {
    pub fn spawn(mut priv_core: Box<Dfn3Core>, mut gate: Box<P47GateNet>) -> Self {
        let sync = Arc::new(WorkerSync::new());
        let w_sync = Arc::clone(&sync);
        let handle = thread::Builder::new()
            .name("ag-p47-priv".into())
            .spawn(move || worker_loop(&w_sync, &mut priv_core, &mut gate))
            .ok();
        Self {
            sync,
            handle,
            last_seq: 0,
        }
    }

    pub fn submit(
        &mut self,
        bands: &[f32; ERB_BANDS],
        feat_spec: &[f32; DF_BINS * 2],
        ac_buf: &[f32; P47_ACOUSTIC_DIM],
    ) {
        self.last_seq = self.last_seq.wrapping_add(1).max(1);
        if let Ok(mut g) = self.sync.slot.lock() {
            g.bands = *bands;
            g.feat_spec = *feat_spec;
            g.ac_buf = *ac_buf;
            g.cmd = CMD_RUN;
            g.seq = self.last_seq;
        }
        self.sync.req_seq.store(self.last_seq, Ordering::Release);
        self.sync.wake_worker.notify_one();
    }

    pub fn wait(&self) -> ([f32; P44_ERB], [f32; P44_DF * P44_TAPS * 2], [f32; 2]) {
        for _ in 0..SPIN_ITERS {
            if self.sync.done_seq.load(Ordering::Acquire) == self.last_seq {
                break;
            }
            std::hint::spin_loop();
        }
        let Ok(mut g) = self.sync.slot.lock() else {
            return ([1.0; P44_ERB], [0.0; P44_DF * P44_TAPS * 2], [0.0; 2]);
        };
        while self.sync.done_seq.load(Ordering::Acquire) != self.last_seq {
            if self.sync.stop.load(Ordering::Acquire) {
                return ([1.0; P44_ERB], [0.0; P44_DF * P44_TAPS * 2], [0.0; 2]);
            }
            g = match self
                .sync
                .wake_main
                .wait_timeout(g, Duration::from_millis(5))
            {
                Ok((guard, _)) => guard,
                Err(_) => return ([1.0; P44_ERB], [0.0; P44_DF * P44_TAPS * 2], [0.0; 2]),
            };
        }
        (g.m_v, g.c_v, g.z_pf)
    }

    pub fn reset(&mut self) {
        self.last_seq = self.last_seq.wrapping_add(1).max(1);
        if let Ok(mut g) = self.sync.slot.lock() {
            g.cmd = CMD_RESET;
            g.seq = self.last_seq;
        }
        self.sync.req_seq.store(self.last_seq, Ordering::Release);
        self.sync.wake_worker.notify_one();
        let _ = self.wait();
    }
}

fn worker_loop(sync: &WorkerSync, priv_core: &mut Dfn3Core, gate: &mut P47GateNet) {
    let mut seen_seq = 0u64;
    loop {
        for _ in 0..SPIN_ITERS {
            if sync.req_seq.load(Ordering::Acquire) != seen_seq || sync.stop.load(Ordering::Acquire)
            {
                break;
            }
            std::hint::spin_loop();
        }
        let (cmd, seq, bands, feat_spec, ac_buf) = {
            let Ok(mut g) = sync.slot.lock() else {
                return;
            };
            while sync.req_seq.load(Ordering::Acquire) == seen_seq
                && !sync.stop.load(Ordering::Acquire)
            {
                g = match sync.wake_worker.wait(g) {
                    Ok(guard) => guard,
                    Err(_) => return,
                };
            }
            if sync.stop.load(Ordering::Acquire) || g.cmd == CMD_STOP {
                return;
            }
            (g.cmd, g.seq, g.bands, g.feat_spec, g.ac_buf)
        };
        seen_seq = seq;
        match cmd {
            CMD_RESET => {
                priv_core.reset();
                gate.reset();
            }
            CMD_RUN => {
                let (m_v, c_v, emb_priv) = priv_core.step(&bands, &feat_spec);
                let z_pf = gate.step(&emb_priv, &ac_buf);
                if let Ok(mut g) = sync.slot.lock() {
                    g.m_v = m_v;
                    g.c_v = c_v;
                    g.z_pf = z_pf;
                }
            }
            _ => {}
        }
        sync.done_seq.store(seq, Ordering::Release);
        sync.wake_main.notify_one();
    }
}

impl Drop for P47PrivWorker {
    fn drop(&mut self) {
        self.sync.stop.store(true, Ordering::Release);
        if let Ok(mut g) = self.sync.slot.lock() {
            g.cmd = CMD_STOP;
            g.seq = g.seq.wrapping_add(1).max(1);
        }
        self.sync.req_seq.fetch_add(1, Ordering::Release);
        self.sync.wake_worker.notify_one();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
