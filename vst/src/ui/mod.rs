//! Pure, deterministic, zero-I/O UI domain modules for AudioGuard Desktop & Setup.
//!
//! Enforces `#![forbid(unsafe_code)]` and zero OS/filesystem/clock dependencies so every
//! color transition, spring step, SVG icon rasterization, acoustic waveform frame, and
//! state transition is 100% deterministic and unit-testable.

#![forbid(unsafe_code)]

pub mod brand;
pub mod color;
pub mod controls;
pub mod deck_onboarding;
pub mod deck_view;
pub mod hud_view;
pub mod i18n;
pub mod physics;
pub mod settings_state;
pub mod settings_view;
pub mod setup_state;
pub mod setup_view;
pub mod state;
pub mod surface;
pub mod svg;
pub mod wave;
