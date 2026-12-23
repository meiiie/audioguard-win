//! Layer 1 — Pure Domain Model (`#![forbid(unsafe_code)]`, zero I/O, zero OS or DSP crates).

#![forbid(unsafe_code)]

pub mod audio_types;
pub mod ipc_codec;
pub mod prefs;
pub mod voiceprint;

pub use audio_types::{
    MODEL_SLOT_H4_BETA, MODEL_SLOT_MAX, MODEL_SLOT_P47_B1, MODEL_SLOT_P47_C1, MODEL_SLOT_STOCK,
    MeterBallistics, ModelSlot, ShieldMode,
};
pub use ipc_codec::{CTRL_MAGIC, LiveControlState, LiveTelemetry, PAYLOAD_BYTES, TELEM_MAGIC};
pub use prefs::{
    AppPrefs, DictateEnginePref, DictateGesturePref, HotkeySlot, HotkeySpec, Lang, MOD_BIT_ALT,
    MOD_BIT_CTRL, MOD_BIT_SHIFT, ThemePref, VK_F1, VK_F12,
};
pub use voiceprint::{
    VOICEPRINT_BYTES, VOICEPRINT_FEAT_DIM, VOICEPRINT_MAGIC, VOICEPRINT_VERSION, VoiceprintBlob,
};
