//! Lock-free atomic state bridge between the real-time audio thread and outer IPC adapters.

#![forbid(unsafe_code)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

use audio_core::RATE;

use super::dfn3_engine::Dfn3Engine;
use crate::domain::{
    LiveControlState, LiveTelemetry, MODEL_SLOT_H4_BETA, MODEL_SLOT_STOCK, ShieldMode,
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
    pub(super) audition_bypass: AtomicBool,
    pub(super) model_slot: AtomicU8,
    pub(super) pending_engine: Mutex<Option<Box<Dfn3Engine>>>,
    pub(super) retired_engine: Mutex<Option<Box<Dfn3Engine>>>,
    pub(super) sample_rate_hz: AtomicU32,
    pub(super) in_peak_bits: AtomicU32,
    pub(super) out_peak_bits: AtomicU32,
    pub(super) gr_db_bits: AtomicU32,
    pub(super) cough_latched: AtomicBool,
    pub(super) limit_latched: AtomicBool,
    pub(super) audio_frames_tick: AtomicU32,
    has_models: AtomicBool,
    stop: AtomicBool,
}

impl ProcessorBridge {
    pub fn new(has_models: bool) -> Self {
        Self {
            params: [
                AtomicU32::new(1.0f32.to_bits()),
                AtomicU32::new(0.35f32.to_bits()),
                AtomicU32::new(1.0f32.to_bits()),
                AtomicU32::new(1.0f32.to_bits()),
                AtomicU32::new(0.0f32.to_bits()),
            ],
            cough_guard: AtomicBool::new(true),
            audition_bypass: AtomicBool::new(false),
            model_slot: AtomicU8::new(MODEL_SLOT_STOCK),
            pending_engine: Mutex::new(None),
            retired_engine: Mutex::new(None),
            sample_rate_hz: AtomicU32::new(RATE as u32),
            in_peak_bits: AtomicU32::new(0.0f32.to_bits()),
            out_peak_bits: AtomicU32::new(0.0f32.to_bits()),
            gr_db_bits: AtomicU32::new(0.0f32.to_bits()),
            cough_latched: AtomicBool::new(false),
            limit_latched: AtomicBool::new(false),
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
        self.audition_bypass
            .store(st.audition_bypass, Ordering::Release);
        self.model_slot
            .store(st.model_slot.min(MODEL_SLOT_H4_BETA), Ordering::Release);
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

    pub fn stage_hot_swap(&self, new_eng: Box<Dfn3Engine>) {
        if let Ok(mut pend) = self.pending_engine.lock() {
            *pend = Some(new_eng);
            self.has_models.store(true, Ordering::Release);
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
        }
    }
}
