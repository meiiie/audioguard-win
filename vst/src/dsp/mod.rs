//! Layer 2 — Real-Time DSP Kernel (zero Win32/UI dependencies, zero per-hop heap allocations).
//!
//! Depends strictly on `domain`, `audio_core`, and `df`.

pub mod backend;
pub mod bridge;
pub mod cough_guard;
pub mod dfn3_conv;
pub mod dfn3_core;
pub mod dfn3_engine;
pub mod kernels;
pub mod onnx_pb;
pub mod p47_engine;
pub mod p47_heads;
pub mod p47_spec;
pub mod p47_worker;
pub mod processor;
pub mod resampler;
pub mod spectrum;
pub mod voice_chain;
pub mod voice_lock;

pub use backend::{DenoiserBackend, HopOptions, HopReport};
pub use bridge::{
    NUM_PARAMS, PARAM_ATTEN_LIM, PARAM_ENABLED, PARAM_MIX, PARAM_MODE, PARAM_MUTE, ProcessorBridge,
};
pub use cough_guard::CoughGuard;
pub use dfn3_core::Dfn3Core;
pub use dfn3_engine::Dfn3Engine;
pub use p47_engine::P47Engine;
pub use processor::VstProcessor;
pub use spectrum::{SPECTRUM_BANDS, compute_37_bands, rms_db};
pub use voice_chain::VoiceChain;
pub use voice_lock::VoiceLock;
