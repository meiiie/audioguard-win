//! Lock-free atomic state bridge between the real-time audio thread and outer IPC adapters.

#![forbid(unsafe_code)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

use audio_core::RATE;

use super::backend::DenoiserBackend;
use crate::domain::{
    LiveControlState, LiveTelemetry, MODEL_SLOT_MAX, MODEL_SLOT_STOCK, ShieldMode, VoiceprintBlob,
};

pub const NUM_PARAMS: usize = 5;
pub const PARAM_ENABLED: usize = 0;
pub const PARAM_MODE: usize = 1;
pub const PARAM_MIX: usize = 2;
pub const PARAM_ATTEN_LIM: usize = 3;
pub const PARAM_MUTE: usize = 4;

/// Lock-free atomic bridge shared between the real-time audio thread and outer IPC adapters.
pub struct ProcessorBridge {
    params: [AtomicU32; NUM_PARAMS],
    pub(super) cough_guard: AtomicBool,
    pub(super) strict_gate: AtomicBool,
    pub(super) voice_lock: AtomicBool,
    pub(super) ext_voice_sim_q8: AtomicU8,
    pub(super) audition_bypass: AtomicBool,
    pub(super) model_slot: AtomicU8,
    pub(super) active_slot: AtomicU8,
    pub(super) pending_engine: Mutex<Option<DenoiserBackend>>,
    pub(super) retired_engine: Mutex<Option<DenoiserBackend>>,
    pub(super) pending_voiceprint: Mutex<Option<Option<VoiceprintBlob>>>,
    pub(super) sample_rate_hz: AtomicU32,
    pub(super) in_peak_bits: AtomicU32,
    pub(super) out_peak_bits: AtomicU32,
    pub(super) gr_db_bits: AtomicU32,
    pub(super) cough_latched: AtomicBool,
    pub(super) limit_latched: AtomicBool,
    pub(super) voice_lock_latched: AtomicBool,
    pub(super) audio_frames_tick: AtomicU32,
    has_models: AtomicBool,
    stop: AtomicBool,
}

impl ProcessorBridge {
    pub fn new(has_models: bool, initial_slot: u8) -> Self {
        Self {
            params: [
                AtomicU32::new(1.0f32.to_bits()),
                AtomicU32::new(0.35f32.to_bits()),
                AtomicU32::new(1.0f32.to_bits()),
                AtomicU32::new(1.0f32.to_bits()),
                AtomicU32::new(0.0f32.to_bits()),
            ],
            cough_guard: AtomicBool::new(true),
            strict_gate: AtomicBool::new(false),
            voice_lock: AtomicBool::new(false),
            ext_voice_sim_q8: AtomicU8::new(0),
            audition_bypass: AtomicBool::new(false),
            model_slot: AtomicU8::new(initial_slot.min(MODEL_SLOT_MAX)),
            active_slot: AtomicU8::new(initial_slot.min(MODEL_SLOT_MAX)),
            pending_engine: Mutex::new(None),
            retired_engine: Mutex::new(None),
            pending_voiceprint: Mutex::new(None),
            sample_rate_hz: AtomicU32::new(RATE as u32),
            in_peak_bits: AtomicU32::new(0.0f32.to_bits()),
            out_peak_bits: AtomicU32::new(0.0f32.to_bits()),
            gr_db_bits: AtomicU32::new(0.0f32.to_bits()),
            cough_latched: AtomicBool::new(false),
            limit_latched: AtomicBool::new(false),
            voice_lock_latched: AtomicBool::new(false),
            audio_frames_tick: AtomicU32::new(0),
            has_models: AtomicBool::new(has_models),
            stop: AtomicBool::new(false),
        }
    }

    pub fn apply_live_control(&self, st: LiveControlState) {
        self.params[PARAM_ENABLED].store(
            if st.enabled { 1.0f32 } else { 0.0f32 }.to_bits(),
            Ordering::Release,
        );
        self.params[PARAM_MODE].store(st.mode_param().to_bits(), Ordering::Release);
        self.params[PARAM_MIX].store(st.mix.clamp(0.0, 1.0).to_bits(), Ordering::Release);
        self.params[PARAM_ATTEN_LIM].store(st.att_lim.clamp(0.0, 1.0).to_bits(), Ordering::Release);
        self.params[PARAM_MUTE].store(
            if st.muted { 1.0f32 } else { 0.0f32 }.to_bits(),
            Ordering::Release,
        );
        self.cough_guard.store(st.cough_guard, Ordering::Release);
        self.strict_gate.store(st.strict_gate, Ordering::Release);
        self.voice_lock.store(st.voice_lock, Ordering::Release);
        self.ext_voice_sim_q8
            .store(st.ext_voice_sim_q8, Ordering::Release);
        self.audition_bypass
            .store(st.audition_bypass, Ordering::Release);
        self.model_slot
            .store(st.model_slot.min(MODEL_SLOT_MAX), Ordering::Release);
    }

    pub fn get_param(&self, idx: usize) -> f32 {
        if idx < NUM_PARAMS {
            f32::from_bits(self.params[idx].load(Ordering::Acquire))
        } else {
            0.0
        }
    }

    pub fn set_param(&self, idx: usize, val: f32) {
        if idx < NUM_PARAMS && val.is_finite() {
            self.params[idx].store(val.clamp(0.0, 1.0).to_bits(), Ordering::Release);
        }
    }

    pub fn stage_hot_swap(&self, new_eng: DenoiserBackend) {
        let slot = new_eng.slot();
        if let Ok(mut pend) = self.pending_engine.lock() {
            *pend = Some(new_eng);
            self.has_models.store(true, Ordering::Release);
            self.active_slot.store(slot, Ordering::Release);
        }
    }

    pub fn stage_voiceprint(&self, vp: Option<VoiceprintBlob>) {
        if let Ok(mut pend) = self.pending_voiceprint.lock() {
            *pend = Some(vp);
        }
    }

    pub fn reap_retired_engine(&self) {
        if let Ok(mut ret) = self.retired_engine.try_lock() {
            let _ = ret.take();
        }
    }

    pub fn audio_tick(&self) -> u32 {
        self.audio_frames_tick.load(Ordering::Relaxed)
    }

    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Release);
    }

    pub fn clear_stop(&self) {
        self.stop.store(false, Ordering::Release);
    }

    pub fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    pub fn snapshot_telemetry(&self, now_ms: u64) -> LiveTelemetry {
        let in_p = f32::from_bits(self.in_peak_bits.swap(0.0f32.to_bits(), Ordering::Relaxed));
        let out_p = f32::from_bits(self.out_peak_bits.swap(0.0f32.to_bits(), Ordering::Relaxed));
        let gr_db = f32::from_bits(self.gr_db_bits.swap(0.0f32.to_bits(), Ordering::Relaxed));
        let cough_active = self.cough_latched.swap(false, Ordering::Relaxed);
        let limiter_active = self.limit_latched.swap(false, Ordering::Relaxed);
        let voice_lock_active = self.voice_lock_latched.swap(false, Ordering::Relaxed);
        LiveTelemetry {
            heartbeat_ms: now_ms,
            in_peak: in_p,
            out_peak: out_p,
            sample_rate: self.sample_rate_hz.load(Ordering::Relaxed),
            enabled: self.get_param(PARAM_ENABLED) >= 0.5,
            muted: self.get_param(PARAM_MUTE) >= 0.5,
            has_models: self.has_models.load(Ordering::Relaxed),
            mode: ShieldMode::from_param(self.get_param(PARAM_MODE)) as u32,
            cough_active,
            limiter_active,
            gr_db_x4: LiveTelemetry::pack_gr_db(gr_db),
            voice_lock_active,
            active_slot: self.active_slot.load(Ordering::Relaxed).min(MODEL_SLOT_MAX),
        }
    }
}

impl Default for ProcessorBridge {
    fn default() -> Self {
        Self::new(false, MODEL_SLOT_STOCK)
    }
}
