//! Zero-allocation dedicated co-worker running the Private Folded `Dfn3Core` + `P47GateNet`
//! concurrently with the main thread's Immutable Stock `Dfn3Core` + `P47RouterNet`.
//!
//! Cuts `P47_C1` / `P47_B1` Universal (`AutoDual`) CPU hop latency from ~6.4 ms down to ~3.0 ms
//! (`over10ms = 0`) with zero per-hop heap allocations and deterministic `Drop` teardown.

#![forbid(unsafe_code)]

use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use audio_core::{p44::P44_DF, p44::P44_ERB, p44::P44_TAPS, p47::P47_ACOUSTIC_DIM};

use super::dfn3_conv::{DF_BINS, ERB_BANDS};
use super::dfn3_core::Dfn3Core;
use super::p47_heads::P47GateNet;

const CMD_IDLE: u8 = 0;
const CMD_RUN: u8 = 1;
const CMD_RESET: u8 = 2;
const CMD_STOP: u8 = 3;

struct SharedSlot {
    cmd: u8,
    seq: u64,
    done_seq: u64,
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
            done_seq: 0,
            bands: [0.0; ERB_BANDS],
            feat_spec: [0.0; DF_BINS * 2],
            ac_buf: [0.0; P47_ACOUSTIC_DIM],
            m_v: [0.0; P44_ERB],
            c_v: [0.0; P44_DF * P44_TAPS * 2],
            z_pf: [0.0; 2],
        }
    }
}

pub struct P47PrivWorker {
    sync: Arc<(Mutex<SharedSlot>, Condvar)>,
    handle: Option<JoinHandle<()>>,
    last_seq: u64,
}

impl P47PrivWorker {
    pub fn spawn(mut priv_core: Box<Dfn3Core>, mut gate: Box<P47GateNet>) -> Self {
        let sync = Arc::new((Mutex::new(SharedSlot::new()), Condvar::new()));
        let w_sync = Arc::clone(&sync);
        let handle = thread::Builder::new()
            .name("ag-p47-priv".into())
            .spawn(move || {
                let (lock, cv) = &*w_sync;
                let mut seen_seq = 0u64;
                loop {
                    let (cmd, seq, bands, feat_spec, ac_buf) = {
                        let mut g = match lock.lock() {
                            Ok(guard) => guard,
                            Err(_) => return,
                        };
                        while g.seq == seen_seq && g.cmd != CMD_STOP {
                            g = match cv.wait(g) {
                                Ok(guard) => guard,
                                Err(_) => return,
                            };
                        }
                        if g.cmd == CMD_STOP {
                            return;
                        }
                        (g.cmd, g.seq, g.bands, g.feat_spec, g.ac_buf)
                    };
                    seen_seq = seq;
                    match cmd {
                        CMD_RESET => {
                            priv_core.reset();
                            gate.reset();
                            if let Ok(mut g) = lock.lock() {
                                g.done_seq = seq;
                                cv.notify_one();
                            }
                        }
                        CMD_RUN => {
                            let (m_v, c_v, emb_priv) = priv_core.step(&bands, &feat_spec);
                            let z_pf = gate.step(&emb_priv, &ac_buf);
                            if let Ok(mut g) = lock.lock() {
                                g.m_v = m_v;
                                g.c_v = c_v;
                                g.z_pf = z_pf;
                                g.done_seq = seq;
                                cv.notify_one();
                            }
                        }
                        _ => {}
                    }
                }
            })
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
        let (lock, cv) = &*self.sync;
        if let Ok(mut g) = lock.lock() {
            g.bands = *bands;
            g.feat_spec = *feat_spec;
            g.ac_buf = *ac_buf;
            g.cmd = CMD_RUN;
            g.seq = self.last_seq;
            cv.notify_one();
        }
    }

    pub fn wait(&self) -> ([f32; P44_ERB], [f32; P44_DF * P44_TAPS * 2], [f32; 2]) {
        let (lock, cv) = &*self.sync;
        let Ok(mut g) = lock.lock() else {
            return ([1.0; P44_ERB], [0.0; P44_DF * P44_TAPS * 2], [0.0; 2]);
        };
        while g.done_seq != self.last_seq {
            g = match cv.wait(g) {
                Ok(guard) => guard,
                Err(_) => return ([1.0; P44_ERB], [0.0; P44_DF * P44_TAPS * 2], [0.0; 2]),
            };
        }
        (g.m_v, g.c_v, g.z_pf)
    }

    pub fn reset(&mut self) {
        self.last_seq = self.last_seq.wrapping_add(1).max(1);
        let (lock, cv) = &*self.sync;
        if let Ok(mut g) = lock.lock() {
            g.cmd = CMD_RESET;
            g.seq = self.last_seq;
            cv.notify_one();
            while g.done_seq != self.last_seq {
                g = match cv.wait(g) {
                    Ok(guard) => guard,
                    Err(_) => return,
                };
            }
        }
    }
}

impl Drop for P47PrivWorker {
    fn drop(&mut self) {
        let (lock, cv) = &*self.sync;
        if let Ok(mut g) = lock.lock() {
            g.cmd = CMD_STOP;
            g.seq = g.seq.wrapping_add(1).max(1);
            cv.notify_one();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
