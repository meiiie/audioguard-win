//! Layer 4 — Operating System, Hardware, Persistence & Plugin ABI Adapters.
//!
//! All Win32 FFI, Registry, Filesystem IPC, WinMM audio I/O, and VST2 C-ABI bindings live here.

pub mod campp_sidecar;
pub mod deck_shell;
pub mod dictate_mgr;
pub mod eqapo;
pub mod hotkeys;
pub mod ipc_store;
pub mod model_paths;
pub mod vst2;
pub mod win_audio_io;
pub mod win_cli;
pub mod win_dib;
pub mod win_tray;
pub mod win_window;
