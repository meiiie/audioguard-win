//! Real-time RAM-only Windows microphone monitor, live DFN3-LL + HarmonicShield preview engine,
//! and A/B speaker audition coordinator.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use audio_core::{Frame, HOP};

use super::audition::{
    AuditionTake, play_pcm_blocking, record_audition_take, smooth_spectrum_step,
};
use crate::domain::{LiveControlState, MODEL_SLOT_H4_BETA, MODEL_SLOT_STOCK, ShieldMode};
use crate::dsp::{Dfn3Engine, SPECTRUM_BANDS, compute_37_bands, rms_db};
use crate::infra::eqapo::{query_default_mic_name, resolve_wavein_device_id};
use crate::infra::model_paths::discover_models_dir_for_slot;
use crate::infra::win_audio_io::WaveInSession;

pub const CMD_NONE: u8 = 0;
pub const CMD_RECORD: u8 = 1;
pub const CMD_PLAY_RAW: u8 = 2;
pub const CMD_PLAY_CLEAN: u8 = 3;
pub const CMD_STOP: u8 = 4;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AuditionState {
    Idle,
    Recording {
        elapsed_s: f32,
        max_s: f32,
    },
    Ready {
        duration_s: f32,
        cut_db: f32,
    },
    PlayingRaw {
        progress: f32,
        duration_s: f32,
        cut_db: f32,
    },
    PlayingClean {
        progress: f32,
        duration_s: f32,
        cut_db: f32,
    },
}

#[derive(Debug, Clone)]
pub struct LiveMicSnapshot {
    pub mic_active: bool,
    pub mic_name: String,
    pub has_engine: bool,
    pub has_h4_models: bool,
    pub in_peak: f32,
    pub out_peak: f32,
    pub in_db: f32,
    pub out_db: f32,
    pub reduction_db: f32,
    pub proc_ms: f32,
    pub cough_active: bool,
    pub limiter_active: bool,
    pub bands: [f32; SPECTRUM_BANDS],
    pub audition: AuditionState,
}

impl Default for LiveMicSnapshot {
    fn default() -> Self {
        Self {
            mic_active: false,
            mic_name: String::new(),
            has_engine: false,
            has_h4_models: false,
            in_peak: 0.0,
            out_peak: 0.0,
            in_db: -72.0,
            out_db: -72.0,
            reduction_db: 0.0,
            proc_ms: 0.0,
            cough_active: false,
            limiter_active: false,
            bands: [0.0; SPECTRUM_BANDS],
            audition: AuditionState::Idle,
        }
    }
}

struct SharedState {
    stop: AtomicBool,
    want_capture: AtomicBool,
    audition_cmd: AtomicU8,
    control: Mutex<LiveControlState>,
    mic_device: Mutex<String>,
    snap: Mutex<LiveMicSnapshot>,
}

pub struct LiveMicMonitor {
    shared: Arc<SharedState>,
    thread: Option<JoinHandle<()>>,
}

impl LiveMicMonitor {
    pub fn start(
        app_dir: PathBuf,
        ipc_dir: PathBuf,
        initial_control: LiveControlState,
        initial_mic: String,
    ) -> Self {
        let mic_name = if initial_mic.trim().is_empty() {
            query_default_mic_name().unwrap_or_default()
        } else {
            initial_mic.clone()
        };
        let has_h4 = discover_models_dir_for_slot(MODEL_SLOT_H4_BETA, Some(&app_dir)).is_some();
        let init_snap = LiveMicSnapshot {
            mic_name,
            has_h4_models: has_h4,
            ..LiveMicSnapshot::default()
        };
        let shared = Arc::new(SharedState {
            stop: AtomicBool::new(false),
            want_capture: AtomicBool::new(false),
            audition_cmd: AtomicU8::new(CMD_NONE),
            control: Mutex::new(initial_control),
            mic_device: Mutex::new(initial_mic),
            snap: Mutex::new(init_snap),
        });
        let worker_shared = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name("ag-live-mic".into())
            .spawn(move || mic_worker_loop(worker_shared, app_dir, ipc_dir))
            .ok();
        Self {
            shared,
            thread: handle,
        }
    }

    pub fn set_mic_device(&self, name: String) {
        if let Ok(mut g) = self.shared.mic_device.lock() {
            *g = name;
        }
    }

    pub fn set_capture_desired(&self, active: bool) {
        self.shared.want_capture.store(active, Ordering::Relaxed);
    }

    pub fn set_control(&self, ctrl: LiveControlState) {
        if let Ok(mut g) = self.shared.control.lock() {
            *g = ctrl;
        }
    }

    pub fn toggle_record(&self) {
        let cur = self.snapshot().audition;
        let cmd = if matches!(cur, AuditionState::Recording { .. }) {
            CMD_STOP
        } else {
            CMD_RECORD
        };
        self.shared.audition_cmd.store(cmd, Ordering::Release);
    }

    pub fn toggle_play_raw(&self) {
        let cur = self.snapshot().audition;
        let cmd = if matches!(cur, AuditionState::PlayingRaw { .. }) {
            CMD_STOP
        } else {
            CMD_PLAY_RAW
        };
        self.shared.audition_cmd.store(cmd, Ordering::Release);
    }

    pub fn toggle_play_clean(&self) {
        let cur = self.snapshot().audition;
        let cmd = if matches!(cur, AuditionState::PlayingClean { .. }) {
            CMD_STOP
        } else {
            CMD_PLAY_CLEAN
        };
        self.shared.audition_cmd.store(cmd, Ordering::Release);
    }

    pub fn snapshot(&self) -> LiveMicSnapshot {
        self.shared
            .snap
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

impl Drop for LiveMicMonitor {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        self.shared.audition_cmd.store(CMD_STOP, Ordering::Release);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

fn load_engine_for_slot(app_dir: &Path, slot: u8) -> (Option<Box<Dfn3Engine>>, u8) {
    if let Some(d) = discover_models_dir_for_slot(slot, Some(app_dir))
        && let Ok(e) = Dfn3Engine::load(&d)
    {
        return (Some(e), slot);
    }
    if slot != MODEL_SLOT_STOCK
        && let Some(d) = discover_models_dir_for_slot(MODEL_SLOT_STOCK, Some(app_dir))
        && let Ok(e) = Dfn3Engine::load(&d)
    {
        return (Some(e), MODEL_SLOT_STOCK);
    }
    (None, MODEL_SLOT_STOCK)
}

struct WorkerCtx {
    app_dir: PathBuf,
    ipc_dir: PathBuf,
    engine: Option<Box<Dfn3Engine>>,
    loaded_slot: u8,
    session: Option<WaveInSession>,
    open_mic_name: String,
    saved_take: Option<AuditionTake>,
    smooth_bands: [f32; SPECTRUM_BANDS],
    smooth_red: f32,
    smooth_ms: f32,
    last_probe: Instant,
}

impl WorkerCtx {
    fn sync_engine_slot(&mut self, shared: &SharedState) {
        let want_slot = shared
            .control
            .lock()
            .map_or(MODEL_SLOT_STOCK, |g| g.model_slot);
        let should_reload = (self.engine.is_none()
            && self.last_probe.elapsed() >= Duration::from_secs(3))
            || (self.engine.is_some() && want_slot != self.loaded_slot);
        if !should_reload {
            return;
        }
        self.last_probe = Instant::now();
        let (new_eng, actual_slot) = load_engine_for_slot(&self.app_dir, want_slot);
        if new_eng.is_some() {
            self.engine = new_eng;
            self.loaded_slot = actual_slot;
        }
        if let Ok(mut g) = shared.snap.lock() {
            g.has_engine = self.engine.is_some();
            g.has_h4_models =
                discover_models_dir_for_slot(MODEL_SLOT_H4_BETA, Some(&self.app_dir)).is_some();
        }
    }

    fn handle_audition_cmd(&mut self, shared: &SharedState, want_mic: &str, cmd: u8) -> bool {
        if cmd == CMD_NONE {
            return false;
        }
        if cmd == CMD_STOP {
            self.publish_ready_or_idle(shared);
            return true;
        }
        self.session = None;
        if cmd == CMD_RECORD {
            let rec_ctrl = shared.control.lock().map(|g| *g).unwrap_or_default();
            if let Some(take) = record_audition_take(
                &self.ipc_dir,
                want_mic,
                rec_ctrl,
                &shared.stop,
                &shared.audition_cmd,
                &shared.snap,
                &mut self.engine,
                self.loaded_slot,
                &mut self.smooth_bands,
            ) {
                self.saved_take = Some(take);
            }
            self.publish_ready_or_idle(shared);
            return true;
        }
        if (cmd == CMD_PLAY_RAW || cmd == CMD_PLAY_CLEAN)
            && let Some(ref mut take) = self.saved_take
        {
            let is_clean = cmd == CMD_PLAY_CLEAN;
            if is_clean {
                let ctrl = shared.control.lock().map(|g| *g).unwrap_or_default();
                take.refresh_clean_if_stale(&mut self.engine, ctrl, self.loaded_slot);
            }
            let buf = if is_clean {
                &take.clean_pcm
            } else {
                &take.raw_pcm
            };
            play_pcm_blocking(
                &shared.stop,
                &shared.audition_cmd,
                &shared.snap,
                buf,
                is_clean,
                take.duration_s,
                take.cut_db,
                &mut self.smooth_bands,
            );
            self.publish_ready_or_idle(shared);
        }
        true
    }

    fn publish_ready_or_idle(&self, shared: &SharedState) {
        if let Ok(mut g) = shared.snap.lock() {
            g.audition = self
                .saved_take
                .as_ref()
                .map_or(AuditionState::Idle, AuditionTake::ready_state);
        }
    }

    fn process_live_hop(&mut self, shared: &SharedState, fr: &Frame) {
        let ctrl = shared.control.lock().map(|g| *g).unwrap_or_default();
        let (in_pk, in_db) = rms_db(fr);
        let (out_fr, proc_ms, cough_active, limiter_active, rep_gr) = if ctrl.muted {
            ([0.0f32; HOP], 0.0, false, false, 0.0)
        } else if ctrl.enabled
            && let Some(ref mut eng) = self.engine
        {
            let mode = ShieldMode::from_param(ctrl.mode_param());
            let t0 = Instant::now();
            let rep =
                eng.process_hop_with_report(fr, mode, ctrl.mix, ctrl.att_db(), ctrl.cough_guard);
            (
                rep.frame,
                t0.elapsed().as_secs_f32() * 1000.0,
                rep.cough_active,
                rep.limiter_active,
                rep.gr_db,
            )
        } else {
            (*fr, 0.0, false, false, 0.0)
        };
        let (out_pk, out_db) = rms_db(&out_fr);
        let inst_red = if ctrl.enabled && !ctrl.muted && in_db > -64.0 {
            rep_gr.max((in_db - out_db).clamp(0.0, 48.0))
        } else {
            0.0
        };
        self.smooth_red = self.smooth_red * 0.86 + inst_red * 0.14;
        self.smooth_ms = if proc_ms > 0.0 {
            if self.smooth_ms <= 0.01 {
                proc_ms
            } else {
                self.smooth_ms * 0.90 + proc_ms * 0.10
            }
        } else {
            self.smooth_ms * 0.85
        };
        let display_fr = if ctrl.enabled { &out_fr } else { fr };
        smooth_spectrum_step(
            &mut self.smooth_bands,
            &compute_37_bands(display_fr),
            0.62,
            0.84,
        );
        if let Ok(mut g) = shared.snap.lock() {
            g.mic_active = true;
            g.in_peak = in_pk;
            g.out_peak = out_pk;
            g.in_db = in_db;
            g.out_db = out_db;
            g.reduction_db = self.smooth_red;
            g.proc_ms = self.smooth_ms;
            g.cough_active = cough_active;
            g.limiter_active = limiter_active;
            g.bands = self.smooth_bands;
        }
    }
}

fn mic_worker_loop(shared: Arc<SharedState>, app_dir: PathBuf, ipc_dir: PathBuf) {
    let init_slot = shared
        .control
        .lock()
        .map_or(MODEL_SLOT_STOCK, |g| g.model_slot);
    let (engine, loaded_slot) = load_engine_for_slot(&app_dir, init_slot);
    if let Ok(mut g) = shared.snap.lock() {
        g.has_engine = engine.is_some();
        g.has_h4_models =
            discover_models_dir_for_slot(MODEL_SLOT_H4_BETA, Some(&app_dir)).is_some();
    }
    let mut ctx = WorkerCtx {
        app_dir,
        ipc_dir,
        engine,
        loaded_slot,
        session: None,
        open_mic_name: String::new(),
        saved_take: None,
        smooth_bands: [0.0; SPECTRUM_BANDS],
        smooth_red: 0.0,
        smooth_ms: 0.0,
        last_probe: Instant::now(),
    };

    while !shared.stop.load(Ordering::Relaxed) {
        ctx.sync_engine_slot(&shared);
        let want_mic = shared
            .mic_device
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        if ctx.session.is_some() && want_mic != ctx.open_mic_name {
            ctx.session = None;
        }
        let cmd = shared.audition_cmd.swap(CMD_NONE, Ordering::AcqRel);
        if ctx.handle_audition_cmd(&shared, &want_mic, cmd) {
            continue;
        }
        if !shared.want_capture.load(Ordering::Relaxed) {
            if ctx.session.take().is_some() {
                ctx.smooth_bands = [0.0; SPECTRUM_BANDS];
                if let Ok(mut g) = shared.snap.lock() {
                    g.mic_active = false;
                    g.in_peak = 0.0;
                    g.out_peak = 0.0;
                    g.in_db = -72.0;
                    g.out_db = -72.0;
                    g.reduction_db = 0.0;
                    g.cough_active = false;
                    g.limiter_active = false;
                    g.bands = [0.0; SPECTRUM_BANDS];
                }
            }
            thread::sleep(Duration::from_millis(35));
            continue;
        }
        if ctx.session.is_none() {
            ctx.session = WaveInSession::open(resolve_wavein_device_id(&want_mic));
            ctx.open_mic_name = want_mic.clone();
            if ctx.session.is_none() {
                if let Ok(mut g) = shared.snap.lock() {
                    g.mic_active = false;
                }
                thread::sleep(Duration::from_millis(350));
                continue;
            }
            if let Ok(mut g) = shared.snap.lock() {
                g.mic_active = true;
                g.mic_name = if want_mic.trim().is_empty() {
                    query_default_mic_name().unwrap_or_default()
                } else {
                    want_mic.clone()
                };
            }
        }
        if let Some(fr) = ctx.session.as_mut().and_then(WaveInSession::poll_hop) {
            ctx.process_live_hop(&shared, &fr);
        } else {
            thread::sleep(Duration::from_millis(4));
        }
    }
}
