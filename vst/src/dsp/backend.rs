//! Unified zero-allocation denoiser backend abstraction across all 4 model slots:
//! - Slot 0: Stock `DFN3-LL` (MIT) + HarmonicShield (v4.1 / v6 / v7)
//! - Slot 1: `P41_H4 Beta` (0 ms Folded LoRA) + HarmonicShield
//! - Slot 2: Pure-Rust `P47_C1` (Immutable Stock + Private Singing + Dual-Branch CleanGate + Router)
//! - Slot 3: Pure-Rust `P47_B1` (Immutable Stock + Private Singing + Dual-Branch CleanGate + Router)
//!
//! Every slot shares the unified post-chain: `TransientGuard v2` + opt-in `Strict Non-Speech Gate`
//! + `CP-TSE Voice Lock` + Post-Synthesis 68 Hz Butterworth HPF + `-1.0 dBFS` Soft-Knee Limiter.

#![forbid(unsafe_code)]

use audio_core::Frame;

use super::dfn3_engine::Dfn3Engine;
use super::p47_engine::P47Engine;
use crate::domain::{ShieldMode, VoiceprintBlob};

#[derive(Debug, Clone, Copy)]
pub struct HopOptions {
    pub mode: ShieldMode,
    pub mix: f32,
    pub att_lim_db: f32,
    pub cough_guard: bool,
    pub strict_gate: bool,
    pub voice_lock: bool,
    /// Optional out-of-process 192-dim `CAM++` speaker similarity (`[-0.2, 1.0]`).
    pub ext_voice_sim: Option<f32>,
}

impl Default for HopOptions {
    fn default() -> Self {
        Self {
            mode: ShieldMode::Universal,
            mix: 1.0,
            att_lim_db: 100.0,
            cough_guard: true,
            strict_gate: false,
            voice_lock: false,
            ext_voice_sim: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HopReport {
    pub frame: Frame,
    pub gr_db: f32,
    pub cough_active: bool,
    pub limiter_active: bool,
    pub voice_lock_active: bool,
}

pub enum DenoiserBackend {
    Dfn3 { slot: u8, engine: Box<Dfn3Engine> },
    P47 { slot: u8, engine: Box<P47Engine> },
}

impl DenoiserBackend {
    pub fn from_dfn3(slot: u8, engine: Box<Dfn3Engine>) -> Self {
        Self::Dfn3 { slot, engine }
    }

    pub fn from_p47(slot: u8, engine: Box<P47Engine>) -> Self {
        Self::P47 { slot, engine }
    }

    pub fn slot(&self) -> u8 {
        match self {
            Self::Dfn3 { slot, .. } | Self::P47 { slot, .. } => *slot,
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::Dfn3 { engine, .. } => engine.reset(),
            Self::P47 { engine, .. } => engine.reset(),
        }
    }

    pub fn set_voiceprint(&mut self, vp: Option<VoiceprintBlob>) {
        match self {
            Self::Dfn3 { engine, .. } => engine.set_voiceprint(vp),
            Self::P47 { engine, .. } => engine.set_voiceprint(vp),
        }
    }

    pub fn process_hop(&mut self, input: &Frame, opts: HopOptions) -> HopReport {
        match self {
            Self::Dfn3 { engine, .. } => engine.process_hop_opts(input, opts),
            Self::P47 { engine, .. } => engine.process_hop_opts(input, opts),
        }
    }
}
