//! Real-time RAM-only Windows microphone monitor, live unified denoiser preview engine
//! (`Stock / H4 Beta / P47_C1 / P47_B1`), 5 s RAM voiceprint enrollment, and A/B auditioner.

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use audio_core::{Frame, HOP};

pub use super::audition::{
    AuditionState, CMD_ENROLL_VOICE, CMD_NONE, CMD_PLAY_CLEAN, CMD_PLAY_RAW, CMD_RECORD, CMD_STOP,
};
use super::audition::{
    AuditionTake, play_pcm_blocking, record_and_enroll_voice, record_audition_take,
    smooth_spectrum_step,
};
use crate::domain::{LiveControlState, MODEL_SLOT_STOCK, ShieldMode};
use crate::dsp::{DenoiserBackend, HopOptions, SPECTRUM_BANDS, compute_37_bands, rms_db};
use crate::infra::campp_sidecar::{CamppRollingScorer, CamppSidecar, load_campp_embedding};
use crate::infra::eqapo::{query_default_mic_name, resolve_wavein_device_id};
use crate::infra::ipc_store::read_voiceprint;
use crate::infra::model_paths::{
    discover_models_dir_for_slot, load_backend_for_slot, probe_model_inventory,
};
use crate::infra::win_audio_io::WaveInSession;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnrollOutcome {
    pub ok: bool,
    pub voiced_hops: u32,
}

#[derive(Debug, Clone)]
pub struct LiveMicSnapshot {
    pub mic_active: bool,
    pub mic_name: String,
    pub has_engine: bool,
    pub active_slot: u8,
    pub has_h4_models: bool,
    pub has_p47_c1: bool,
    pub has_p47_b1: bool,
    pub has_voiceprint: bool,
    pub has_campp: bool,
    pub in_peak: f32,
    pub out_peak: f32,
    pub in_db: f32,
    pub out_db: f32,
    pub reduction_db: f32,
    pub proc_ms: f32,
    pub cough_active: bool,
    pub limiter_active: bool,
    pub voice_lock_active: bool,
    pub bands: [f32; SPECTRUM_BANDS],
    pub audition: AuditionState,
}

impl LiveMicSnapshot {
    fn clear_meters(&mut self) {
        self.mic_active = false;
        self.in_peak = 0.0;
        self.out_peak = 0.0;
        self.in_db = -72.0;
        self.out_db = -72.0;
        self.reduction_db = 0.0;
        self.cough_active = false;
        self.limiter_active = false;
        self.voice_lock_active = false;
        self.bands = [0.0; SPECTRUM_BANDS];
    }
}

impl Default for LiveMicSnapshot {
    fn default() -> Self {
        Self {
            mic_active: false,
            mic_name: String::new(),
            has_engine: false,
            active_slot: MODEL_SLOT_STOCK,
            has_h4_models: false,
            has_p47_c1: false,
            has_p47_b1: false,
            has_voiceprint: false,
            has_campp: false,
            in_peak: 0.0,
            out_peak: 0.0,
            in_db: -72.0,
            out_db: -72.0,
            reduction_db: 0.0,
            proc_ms: 0.0,
            cough_active: false,
            limiter_active: false,
            voice_lock_active: false,
            bands: [0.0; SPECTRUM_BANDS],
            audition: AuditionState::Idle,
        }
    }
}

struct SharedState {
    stop: AtomicBool,
    want_capture: AtomicBool,
    sidecar_only: AtomicBool,
    audition_cmd: AtomicU8,
    control: Mutex<LiveControlState>,
    mic_device: Mutex<String>,
    snap: Mutex<LiveMicSnapshot>,
    enroll_outcome: Mutex<Option<EnrollOutcome>>,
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
        let inv = probe_model_inventory(Some(&app_dir));
        let has_vp = read_voiceprint(&ipc_dir).is_some();
        let has_models = discover_models_dir_for_slot(MODEL_SLOT_STOCK, Some(&app_dir)).is_some();
        let init_snap = LiveMicSnapshot {
            mic_name,
            has_engine: has_models,
            has_h4_models: inv.has_h4,
            has_p47_c1: inv.has_p47_c1,
            has_p47_b1: inv.has_p47_b1,
            has_voiceprint: has_vp,
            ..LiveMicSnapshot::default()
        };
        let shared = Arc::new(SharedState {
            stop: AtomicBool::new(false),
            want_capture: AtomicBool::new(false),
            sidecar_only: AtomicBool::new(false),
            audition_cmd: AtomicU8::new(CMD_NONE),
            control: Mutex::new(initial_control),
            mic_device: Mutex::new(initial_mic),
            snap: Mutex::new(init_snap),
            enroll_outcome: Mutex::new(None),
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

    pub fn set_capture_mode(&self, active: bool, sidecar_only: bool) {
        self.shared
            .sidecar_only
            .store(sidecar_only, Ordering::Relaxed);
        self.shared.want_capture.store(active, Ordering::Relaxed);
    }

    pub fn set_control(&self, ctrl: LiveControlState) {
        if let Ok(mut g) = self.shared.control.lock() {
            *g = ctrl;
        }
    }

    pub fn toggle_record(&self) {
        let stop = matches!(
            self.snapshot().audition,
            AuditionState::Recording { .. } | AuditionState::EnrollingVoice { .. }
        );
        self.shared
            .audition_cmd
            .store(if stop { CMD_STOP } else { CMD_RECORD }, Ordering::Release);
    }

    pub fn start_enroll_voice(&self) {
        let stop = matches!(
            self.snapshot().audition,
            AuditionState::EnrollingVoice { .. }
        );
        self.shared.audition_cmd.store(
            if stop { CMD_STOP } else { CMD_ENROLL_VOICE },
            Ordering::Release,
        );
    }

    pub fn take_enroll_outcome(&self) -> Option<EnrollOutcome> {
        self.shared
            .enroll_outcome
            .lock()
            .ok()
            .and_then(|mut g| g.take())
    }

    pub fn toggle_play_raw(&self) {
        let stop = matches!(self.snapshot().audition, AuditionState::PlayingRaw { .. });
        self.shared.audition_cmd.store(
            if stop { CMD_STOP } else { CMD_PLAY_RAW },
            Ordering::Release,
        );
    }

    pub fn toggle_play_clean(&self) {
        let stop = matches!(self.snapshot().audition, AuditionState::PlayingClean { .. });
        self.shared.audition_cmd.store(
            if stop { CMD_STOP } else { CMD_PLAY_CLEAN },
            Ordering::Release,
        );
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

struct WorkerCtx {
    app_dir: PathBuf,
    ipc_dir: PathBuf,
    engine: Option<DenoiserBackend>,
    campp: Option<CamppSidecar>,
    campp_target: Option<Vec<f32>>,
    campp_scorer: CamppRollingScorer,
    loaded_slot: u8,
    loaded_vp_seq: u8,
    session: Option<WaveInSession>,
    open_mic_name: String,
    saved_take: Option<AuditionTake>,
    smooth_bands: [f32; SPECTRUM_BANDS],
    smooth_red: f32,
    smooth_ms: f32,
    last_probe: Instant,
}

impl WorkerCtx {
    fn sync_engine_and_voiceprint(&mut self, shared: &SharedState) {
        let ctrl = shared.control.lock().map(|g| *g).unwrap_or_default();
        let should_reload = (self.engine.is_none()
            && self.last_probe.elapsed() >= Duration::from_secs(3))
            || (self.engine.is_some() && ctrl.model_slot != self.loaded_slot);
        if should_reload {
            self.last_probe = Instant::now();
            if let Some(mut new_eng) = load_backend_for_slot(ctrl.model_slot, Some(&self.app_dir)) {
                let vp = read_voiceprint(&self.ipc_dir);
                new_eng.set_voiceprint(vp);
                self.loaded_slot = new_eng.slot();
                self.engine = Some(new_eng);
            }
            let inv = probe_model_inventory(Some(&self.app_dir));
            if let Ok(mut g) = shared.snap.lock() {
                g.has_engine = self.engine.is_some();
                g.active_slot = self.loaded_slot;
                g.has_h4_models = inv.has_h4;
                g.has_p47_c1 = inv.has_p47_c1;
                g.has_p47_b1 = inv.has_p47_b1;
                g.has_voiceprint = read_voiceprint(&self.ipc_dir).is_some();
            }
        }
        if ctrl.vp_seq != self.loaded_vp_seq {
            self.loaded_vp_seq = ctrl.vp_seq;
            let vp = read_voiceprint(&self.ipc_dir);
            self.campp_target = load_campp_embedding(&self.ipc_dir);
            self.campp_scorer.reset();
            if let Some(eng) = self.engine.as_mut() {
                eng.set_voiceprint(vp);
            }
            if let Ok(mut g) = shared.snap.lock() {
                g.has_voiceprint = vp.is_some();
            }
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
        if cmd == CMD_ENROLL_VOICE {
            let rec_ctrl = shared.control.lock().map(|g| *g).unwrap_or_default();
            let (res, campp_emb) = record_and_enroll_voice(
                &self.ipc_dir,
                want_mic,
                rec_ctrl,
                &shared.stop,
                &shared.audition_cmd,
                &shared.snap,
                self.campp.as_ref(),
                &mut self.smooth_bands,
            );
            if campp_emb.is_some() {
                self.campp_target = campp_emb;
                self.campp_scorer.reset();
            }
            let outcome = match res {
                Some(vp) => {
                    if let Some(eng) = self.engine.as_mut() {
                        eng.set_voiceprint(Some(vp));
                    }
                    if let Ok(mut g) = shared.snap.lock() {
                        g.has_voiceprint = true;
                    }
                    EnrollOutcome {
                        ok: true,
                        voiced_hops: vp.voiced_hops,
                    }
                }
                None => EnrollOutcome {
                    ok: false,
                    voiced_hops: 0,
                },
            };
            if let Ok(mut out) = shared.enroll_outcome.lock() {
                *out = Some(outcome);
            }
            self.publish_ready_or_idle(shared);
            return true;
        }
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
                self.campp.as_ref(),
                self.campp_target.as_deref(),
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
                take.refresh_clean_if_stale(
                    &mut self.engine,
                    ctrl,
                    self.loaded_slot,
                    self.campp.as_ref(),
                    self.campp_target.as_deref(),
                );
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

    fn process_live_hop(&mut self, shared: &SharedState, fr: &Frame, sidecar_only: bool) {
        let ctrl = shared.control.lock().map(|g| *g).unwrap_or_default();
        let campp_sim = self.campp_scorer.push_hop_48k(
            fr,
            self.campp.as_ref(),
            self.campp_target.as_deref(),
            &self.ipc_dir,
            ctrl,
        );
        if sidecar_only {
            return;
        }
        let (in_pk, in_db) = rms_db(fr);
        let (out_fr, proc_ms, cough_active, limiter_active, voice_lock_active, rep_gr) =
            if ctrl.muted {
                ([0.0f32; HOP], 0.0, false, false, false, 0.0)
            } else if ctrl.enabled
                && let Some(ref mut eng) = self.engine
            {
                let mode = ShieldMode::from_param(ctrl.mode_param());
                let t0 = Instant::now();
                let rep = eng.process_hop(
                    fr,
                    HopOptions {
                        mode,
                        mix: ctrl.mix,
                        att_lim_db: ctrl.att_db(),
                        cough_guard: ctrl.cough_guard,
                        strict_gate: ctrl.strict_gate,
                        voice_lock: ctrl.voice_lock,
                        ext_voice_sim: campp_sim,
                    },
                );
                (
                    rep.frame,
                    t0.elapsed().as_secs_f32() * 1000.0,
                    rep.cough_active,
                    rep.limiter_active,
                    rep.voice_lock_active,
                    rep.gr_db,
                )
            } else {
                (*fr, 0.0, false, false, false, 0.0)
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
            g.active_slot = self.loaded_slot;
            g.in_peak = in_pk;
            g.out_peak = out_pk;
            g.in_db = in_db;
            g.out_db = out_db;
            g.reduction_db = self.smooth_red;
            g.proc_ms = self.smooth_ms;
            g.cough_active = cough_active;
            g.limiter_active = limiter_active;
            g.voice_lock_active = voice_lock_active;
            g.bands = self.smooth_bands;
        }
    }
}

fn mic_worker_loop(shared: Arc<SharedState>, app_dir: PathBuf, ipc_dir: PathBuf) {
    let init_ctrl = shared.control.lock().map(|g| *g).unwrap_or_default();
    let mut engine = load_backend_for_slot(init_ctrl.model_slot, Some(&app_dir));
    let init_vp = read_voiceprint(&ipc_dir);
    if let Some(eng) = engine.as_mut() {
        eng.set_voiceprint(init_vp);
    }
    let loaded_slot = engine
        .as_ref()
        .map_or(MODEL_SLOT_STOCK, DenoiserBackend::slot);
    let inv = probe_model_inventory(Some(&app_dir));
    if let Ok(mut g) = shared.snap.lock() {
        g.has_engine = engine.is_some();
        g.active_slot = loaded_slot;
        g.has_h4_models = inv.has_h4;
        g.has_p47_c1 = inv.has_p47_c1;
        g.has_p47_b1 = inv.has_p47_b1;
        g.has_voiceprint = init_vp.is_some();
    }
    let campp = CamppSidecar::try_load(&app_dir);
    let campp_target = load_campp_embedding(&ipc_dir);
    if let Ok(mut g) = shared.snap.lock() {
        g.has_campp = campp.is_some();
    }
    let mut ctx = WorkerCtx {
        app_dir,
        ipc_dir,
        engine,
        campp,
        campp_target,
        campp_scorer: CamppRollingScorer::new(),
        loaded_slot,
        loaded_vp_seq: init_ctrl.vp_seq,
        session: None,
        open_mic_name: String::new(),
        saved_take: None,
        smooth_bands: [0.0; SPECTRUM_BANDS],
        smooth_red: 0.0,
        smooth_ms: 0.0,
        last_probe: Instant::now(),
    };

    while !shared.stop.load(Ordering::Relaxed) {
        ctx.sync_engine_and_voiceprint(&shared);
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
                    g.clear_meters();
                }
            }
            thread::sleep(Duration::from_millis(35));
            continue;
        }
        let sidecar_only = shared.sidecar_only.load(Ordering::Relaxed);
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
            if !sidecar_only && let Ok(mut g) = shared.snap.lock() {
                g.mic_active = true;
                g.mic_name = if want_mic.trim().is_empty() {
                    query_default_mic_name().unwrap_or_default()
                } else {
                    want_mic.clone()
                };
            }
        }
        if let Some(fr) = ctx.session.as_mut().and_then(WaveInSession::poll_hop) {
            ctx.process_live_hop(&shared, &fr, sidecar_only);
        } else {
            thread::sleep(Duration::from_millis(4));
        }
    }
}
