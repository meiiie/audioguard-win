//! Layer 5 — Pure, deterministic, zero-I/O UI Presentation Engine.
//!
//! Enforces `#![forbid(unsafe_code)]`, zero OS/filesystem/clock dependencies, and strict
//! unidirectional dependency on `crate::domain` only.

#![forbid(unsafe_code)]

pub mod brand;
pub mod color;
pub mod control_stage;
pub mod controls;
pub mod deck_onboarding;
pub mod deck_setup_view;
pub mod deck_view;
pub mod hud_view;
pub mod i18n;
pub mod meters;
pub mod orb;
pub mod physics;
pub mod settings_audio_view;
pub mod settings_state;
pub mod settings_view;
pub mod setup_state;
pub mod setup_view;
pub mod state;
pub mod state_types;
pub mod surface;
pub mod svg;
pub mod svg_path;
pub mod wave;
