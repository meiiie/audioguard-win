//! Filesystem & background-thread cross-session IPC adapter (`C:\Users\Public\AudioGuard`).
//!
//! Bridges the pure `domain::ipc_codec` & `domain::voiceprint` wire formats and lock-free
//! `dsp::ProcessorBridge` with the Windows filesystem without introducing I/O into `domain`/`dsp`.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::domain::{
    LiveControlState, LiveTelemetry, MODEL_SLOT_MAX, MODEL_SLOT_STOCK, VoiceprintBlob,
};
use crate::dsp::{ProcessorBridge, VstProcessor};
use crate::infra::model_paths::load_backend_for_slot;

pub fn default_ipc_dir() -> PathBuf {
    if let Ok(override_dir) = std::env::var("AUDIOGUARD_IPC_DIR")
        && !override_dir.trim().is_empty()
    {
        return PathBuf::from(override_dir);
    }
    if let Ok(public_dir) = std::env::var("PUBLIC")
        && !public_dir.trim().is_empty()
    {
        return PathBuf::from(public_dir).join("AudioGuard");
    }
    PathBuf::from(r"C:\Users\Public\AudioGuard")
}

pub fn control_file_path(dir: &Path) -> PathBuf {
    dir.join("live_state.bin")
}

pub fn telemetry_file_path(dir: &Path) -> PathBuf {
    dir.join("live_telemetry.bin")
}

pub fn voiceprint_file_path(dir: &Path) -> PathBuf {
    dir.join("voiceprint_vst.bin")
}

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

pub fn read_control(dir: &Path) -> Option<LiveControlState> {
    let data = fs::read(control_file_path(dir)).ok()?;
    LiveControlState::decode(&data)
}

pub fn write_control(st: LiveControlState, dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let target = control_file_path(dir);
    fs::write(&target, st.encode()).map_err(|e| format!("write {}: {e}", target.display()))
}

pub fn read_telemetry(dir: &Path) -> Option<LiveTelemetry> {
    let data = fs::read(telemetry_file_path(dir)).ok()?;
    LiveTelemetry::decode(&data)
}

pub fn write_telemetry(t: LiveTelemetry, dir: &Path) {
    if fs::create_dir_all(dir).is_ok() {
        let _ = fs::write(telemetry_file_path(dir), t.encode());
    }
}

pub fn read_voiceprint(dir: &Path) -> Option<VoiceprintBlob> {
    let data = fs::read(voiceprint_file_path(dir)).ok()?;
    VoiceprintBlob::decode(&data)
}

pub fn write_voiceprint(vp: &VoiceprintBlob, dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let target = voiceprint_file_path(dir);
    fs::write(&target, vp.encode()).map_err(|e| format!("write {}: {e}", target.display()))
}

pub fn is_telemetry_fresh(t: LiveTelemetry) -> bool {
    t.is_fresh_at(now_unix_ms())
}

/// Builds a `VstProcessor` loaded with the persisted model slot, voiceprint & control state.
pub fn build_default_vst_processor() -> VstProcessor {
    let ipc_dir = default_ipc_dir();
    let initial_ctrl = read_control(&ipc_dir);
    let initial_vp = read_voiceprint(&ipc_dir);
    let wanted_slot = initial_ctrl.map_or(MODEL_SLOT_STOCK, |st| st.model_slot);
    let backend = load_backend_for_slot(wanted_slot, None);
    VstProcessor::with_backend(backend, initial_ctrl, initial_vp)
}

/// Background IPC watcher thread for `VstProcessor` (model + voiceprint hot-swap & telemetry).
#[derive(Default)]
pub struct VstIpcWatcher {
    bridge: Option<Arc<ProcessorBridge>>,
    handle: Option<JoinHandle<()>>,
}

impl VstIpcWatcher {
    pub fn start(&mut self, bridge: Arc<ProcessorBridge>) {
        if self.handle.is_some() {
            return;
        }
        bridge.clear_stop();
        let worker_bridge = Arc::clone(&bridge);
        let ipc_dir = default_ipc_dir();
        if let Ok(handle) = thread::Builder::new()
            .name("audioguard-vst-ipc".into())
            .spawn(move || ipc_watcher_loop(worker_bridge, ipc_dir))
        {
            self.bridge = Some(bridge);
            self.handle = Some(handle);
        }
    }

    pub fn stop(&mut self) {
        if let Some(b) = &self.bridge {
            b.request_stop();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.bridge = None;
    }
}

impl Drop for VstIpcWatcher {
    fn drop(&mut self) {
        self.stop();
    }
}

fn ipc_watcher_loop(shared: Arc<ProcessorBridge>, ipc_dir: PathBuf) {
    let initial_st = read_control(&ipc_dir);
    let mut last_seq = initial_st.map_or(0, |s| s.seq);
    let mut loaded_slot = initial_st.map_or(MODEL_SLOT_STOCK, |s| s.model_slot);
    let mut loaded_vp_seq = initial_st.map_or(0, |s| s.vp_seq);
    let mut last_tick = shared.audio_tick();
    let mut telem_counter = 0u32;

    while !shared.is_stopped() {
        shared.reap_retired_engine();
        if let Some(st) = read_control(&ipc_dir)
            && st.seq != last_seq
        {
            last_seq = st.seq;
            shared.apply_live_control(st);
            let want_slot = st.model_slot.min(MODEL_SLOT_MAX);
            if want_slot != loaded_slot
                && let Some(new_backend) = load_backend_for_slot(want_slot, None)
            {
                loaded_slot = new_backend.slot();
                shared.stage_hot_swap(new_backend);
            }
            if st.vp_seq != loaded_vp_seq {
                loaded_vp_seq = st.vp_seq;
                shared.stage_voiceprint(read_voiceprint(&ipc_dir));
            }
        }
        telem_counter = telem_counter.wrapping_add(1);
        if telem_counter.is_multiple_of(2) {
            let cur_tick = shared.audio_tick();
            if cur_tick != last_tick {
                last_tick = cur_tick;
                write_telemetry(shared.snapshot_telemetry(now_unix_ms()), &ipc_dir);
            }
        }
        thread::sleep(Duration::from_millis(30));
    }
}

/// RAII guard that temporarily sets `audition_bypass = true` in cross-session IPC while
/// recording the raw A/B audition or 5 s voiceprint sample, and ALWAYS clears it on drop.
pub struct AuditionBypassGuard {
    ipc_dir: PathBuf,
    active: bool,
}

impl AuditionBypassGuard {
    pub fn engage(ipc_dir: &Path, ctrl: LiveControlState) -> Self {
        let mut cur = read_control(ipc_dir).unwrap_or(ctrl);
        cur.enabled = ctrl.enabled;
        cur.muted = ctrl.muted;
        cur.mode = ctrl.mode;
        cur.mix = ctrl.mix;
        cur.att_lim = ctrl.att_lim;
        cur.cough_guard = ctrl.cough_guard;
        cur.strict_gate = ctrl.strict_gate;
        cur.voice_lock = ctrl.voice_lock;
        cur.model_slot = ctrl.model_slot;
        cur.vp_seq = ctrl.vp_seq;
        cur.audition_bypass = true;
        cur.seq = cur.seq.wrapping_add(1).max(1);
        let ok = write_control(cur, ipc_dir).is_ok();
        Self {
            ipc_dir: ipc_dir.to_path_buf(),
            active: ok,
        }
    }
}

impl Drop for AuditionBypassGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        if let Some(mut cur) = read_control(&self.ipc_dir)
            && cur.audition_bypass
        {
            cur.audition_bypass = false;
            cur.seq = cur.seq.wrapping_add(1).max(1);
            let _ = write_control(cur, &self.ipc_dir);
        }
    }
}
