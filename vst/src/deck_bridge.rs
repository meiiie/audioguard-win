//! Bridge utilities keeping `audioguard_deck.rs` slim (`<= 760` lines):
//! live telemetry frame assembly (VST IPC vs local real-time microphone monitor)
//! and Windows system-tray icon lifecycle.

use std::path::PathBuf;
use std::ptr;
use std::sync::{Arc, Mutex};
use std::thread;

use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::UI::Shell::{
    NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY, NOTIFYICONDATAW,
    Shell_NotifyIconW,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{DestroyIcon, HICON};

use crate::ipc::LiveTelemetry;
use crate::live_mic::{AuditionState, LiveMicMonitor};
use crate::setup_actions::{ActionOutcome, SetupAction, execute_setup_action};
use crate::ui::i18n::{Lang, deck_strings};
use crate::ui::state::{AudioSource, AuditionUi, BtnId, DeckModel, LiveFrame};
use crate::win_platform::{create_status_icon, wide};

/// Background setup action channel delivering live progress text + final outcome to the UI.
#[derive(Default)]
pub struct ActionChannel {
    progress: Arc<Mutex<Option<String>>>,
    outcome: Arc<Mutex<Option<ActionOutcome>>>,
}

impl ActionChannel {
    pub fn spawn(&self, action: SetupAction, app_dir: PathBuf, lang: Lang) {
        let prog = Arc::clone(&self.progress);
        let out = Arc::clone(&self.outcome);
        let _ = thread::Builder::new()
            .name("ag-action".into())
            .spawn(move || {
                let res = execute_setup_action(action, &app_dir, lang, &prog);
                if let Ok(mut g) = prog.lock() {
                    *g = None;
                }
                if let Ok(mut g) = out.lock() {
                    *g = Some(res);
                }
            });
    }

    pub fn take_progress(&self) -> Option<String> {
        self.progress.lock().ok().and_then(|mut g| g.take())
    }

    pub fn take_outcome(&self) -> Option<ActionOutcome> {
        self.outcome.lock().ok().and_then(|mut g| g.take())
    }
}

/// Applies deterministic CLI preview flags (`--demo-*`) for visual QA screenshots.
pub fn apply_demo_flags(model: &mut DeckModel, args: &[String]) {
    if args.iter().any(|a| a == "--demo-paused") {
        model.control.enabled = false;
        model.control.muted = false;
    }
    if args.iter().any(|a| a == "--demo-muted") {
        model.control.muted = true;
    }
    if args.iter().any(|a| a == "--demo-setup-fresh") {
        model.sys.models_ready = true;
        model.sys.eq_apo_installed = false;
        model.sys.eq_apo_mic_hooked = false;
        model.sys.eq_apo_connected = false;
        model.sys.obs_connected = false;
    }
    if args.iter().any(|a| a == "--demo-setup-need-mic") {
        model.sys.models_ready = true;
        model.sys.eq_apo_installed = true;
        model.sys.eq_apo_mic_hooked = false;
        model.sys.eq_apo_connected = false;
        model.sys.obs_connected = false;
    }
    if args.iter().any(|a| a == "--demo-setup-busy") {
        model.sys.models_ready = true;
        model.sys.eq_apo_installed = true;
        model.sys.eq_apo_mic_hooked = false;
        model.sys.eq_apo_connected = false;
        model.action_busy = Some(BtnId::SetupAutoAll);
        model.toast_ok = true;
        model.toast_text = if model.lang == Lang::Vi {
            "Đang tự động chọn micro mặc định (Microphone Array)...".into()
        } else {
            "Auto-selecting default microphone (Microphone Array)...".into()
        };
    }
    if args.iter().any(|a| a == "--demo-live") {
        model.vst_live = true;
        model.wave.voice_amp = 0.78;
        model.wave.noise_amp = 0.42;
    }
}

/// Assembles the next pure `LiveFrame` from either live VST IPC telemetry or the local mic monitor.
#[allow(clippy::too_many_arguments)]
pub fn sample_live_frame(
    dt: f32,
    poll_count: u32,
    demo_live: bool,
    visible: bool,
    reduced_motion: bool,
    telem: Option<LiveTelemetry>,
    live_mic: Option<&LiveMicMonitor>,
) -> (LiveFrame, Option<String>) {
    let rm = reduced_motion || !visible;
    if demo_live {
        let t = poll_count as f32 * 0.12;
        let p = (0.46 + 0.36 * t.sin().abs() + 0.14 * (t * 2.3).cos().abs()).min(0.95);
        return (
            LiveFrame {
                dt,
                in_peak: p,
                out_peak: p * 0.72,
                in_db: -18.0,
                out_db: -24.0,
                reduction_db: 12.0,
                proc_ms: 2.1,
                bands: [0.0; 37],
                has_real_bands: false,
                source: AudioSource::VstLive,
                audition: AuditionUi::Idle,
                reduced_motion: rm,
            },
            None,
        );
    }

    if let Some(t) = telem {
        let in_db = if t.in_peak > 1e-5 {
            (20.0 * t.in_peak.log10()).clamp(-72.0, 0.0)
        } else {
            -72.0
        };
        let out_db = if t.out_peak > 1e-5 {
            (20.0 * t.out_peak.log10()).clamp(-72.0, 0.0)
        } else {
            -72.0
        };
        return (
            LiveFrame {
                dt,
                in_peak: t.in_peak,
                out_peak: t.out_peak,
                in_db,
                out_db,
                reduction_db: (in_db - out_db).max(0.0),
                proc_ms: 0.0,
                bands: [0.0; 37],
                has_real_bands: false,
                source: AudioSource::VstLive,
                audition: AuditionUi::Idle,
                reduced_motion: rm,
            },
            None,
        );
    }

    if let Some(mic) = live_mic {
        let snap = mic.snapshot();
        let aud = match snap.audition {
            AuditionState::Idle => AuditionUi::Idle,
            AuditionState::Recording { remaining_s, .. } => AuditionUi::Recording { remaining_s },
            AuditionState::PlayingRaw { .. } => AuditionUi::PlayingRaw,
            AuditionState::PlayingClean { .. } => AuditionUi::PlayingClean,
        };
        let mic_name = (!snap.mic_name.is_empty()).then_some(snap.mic_name);
        return (
            LiveFrame {
                dt,
                in_peak: snap.in_peak,
                out_peak: snap.out_peak,
                in_db: snap.in_db,
                out_db: snap.out_db,
                reduction_db: snap.reduction_db,
                proc_ms: snap.proc_ms,
                bands: snap.bands,
                has_real_bands: snap.mic_active || aud != AuditionUi::Idle,
                source: if snap.mic_active {
                    AudioSource::LocalMic
                } else {
                    AudioSource::Idle
                },
                audition: aud,
                reduced_motion: rm,
            },
            mic_name,
        );
    }

    (
        LiveFrame {
            dt,
            reduced_motion: rm,
            ..LiveFrame::default()
        },
        None,
    )
}

/// Manages the dynamic Neko Peek status-ringed Windows system tray icon.
pub struct TrayController {
    tray_icon: HICON,
    tray_key: u8,
}

impl Default for TrayController {
    fn default() -> Self {
        Self {
            tray_icon: ptr::null_mut(),
            tray_key: 255,
        }
    }
}

impl TrayController {
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn update(&mut self, hwnd: HWND, wm_tray: u32, model: &DeckModel, add: bool) {
        if hwnd.is_null() {
            return;
        }
        let pal = model.palette();
        let (key, col) = if model.control.muted {
            (0u8, pal.danger_accent)
        } else if !model.control.enabled {
            (1u8, pal.warn_accent)
        } else if model.control.mode == 0 {
            (2u8, pal.ok_accent)
        } else {
            (3u8, pal.wave_cobalt)
        };
        if add || key != self.tray_key {
            let ic = create_status_icon(col);
            if !self.tray_icon.is_null() {
                unsafe { DestroyIcon(self.tray_icon) };
            }
            self.tray_icon = ic;
            self.tray_key = key;
        }
        let s = deck_strings(model.lang);
        let tip = if model.control.muted {
            s.tray_tip_muted
        } else if !model.control.enabled {
            s.tray_tip_paused
        } else {
            s.tray_tip_active
        };
        let mut nid: NOTIFYICONDATAW = unsafe { std::mem::zeroed() };
        nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
        nid.hWnd = hwnd;
        nid.uID = 1;
        nid.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
        nid.uCallbackMessage = wm_tray;
        nid.hIcon = self.tray_icon;
        let tip_w = wide(tip);
        let n = tip_w.len().min(nid.szTip.len() - 1);
        nid.szTip[..n].copy_from_slice(&tip_w[..n]);
        unsafe { Shell_NotifyIconW(if add { NIM_ADD } else { NIM_MODIFY }, &nid) };
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn remove(&mut self, hwnd: HWND) {
        if !hwnd.is_null() {
            let mut nid: NOTIFYICONDATAW = unsafe { std::mem::zeroed() };
            nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
            nid.hWnd = hwnd;
            nid.uID = 1;
            unsafe { Shell_NotifyIconW(NIM_DELETE, &nid) };
        }
        if !self.tray_icon.is_null() {
            unsafe { DestroyIcon(self.tray_icon) };
            self.tray_icon = ptr::null_mut();
        }
    }
}

#[link(name = "advapi32")]
unsafe extern "system" {
    fn RegOpenKeyExW(
        hkey: isize,
        subkey: *const u16,
        options: u32,
        sam: u32,
        result: *mut isize,
    ) -> i32;
    fn RegEnumKeyExW(
        hkey: isize,
        index: u32,
        name: *mut u16,
        name_len: *mut u32,
        reserved: *mut u32,
        class: *mut u16,
        class_len: *mut u32,
        last_write: *mut std::ffi::c_void,
    ) -> i32;
    fn RegCloseKey(hkey: isize) -> i32;
}

const HKEY_LOCAL_MACHINE: isize = 0x8000_0002u32 as isize;
const KEY_READ_64: u32 = 0x0002_0119;

fn reg_open_hklm_ro(subkey: &str) -> Option<isize> {
    let w = wide(subkey);
    let mut h: isize = 0;
    let rc = unsafe { RegOpenKeyExW(HKEY_LOCAL_MACHINE, w.as_ptr(), 0, KEY_READ_64, &mut h) };
    (rc == 0).then_some(h)
}

/// Returns `true` iff at least one Windows Capture (microphone) endpoint GUID is registered
/// under `HKLM\SOFTWARE\EqualizerAPO\Child APOs` (pure read-only HKLM query, zero Admin).
pub fn has_eqapo_capture_hook() -> bool {
    let Some(h_child) = reg_open_hklm_ro(r"SOFTWARE\EqualizerAPO\Child APOs") else {
        return false;
    };
    let mut hooked = false;
    let mut idx = 0u32;
    let mut name_buf = [0u16; 128];
    loop {
        let mut len = name_buf.len() as u32;
        let rc = unsafe {
            RegEnumKeyExW(
                h_child,
                idx,
                name_buf.as_mut_ptr(),
                &mut len,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        if rc != 0 {
            break;
        }
        let guid = String::from_utf16_lossy(&name_buf[..len as usize]);
        let cap_sub =
            format!(r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Capture\{guid}");
        if let Some(h_cap) = reg_open_hklm_ro(&cap_sub) {
            unsafe { RegCloseKey(h_cap) };
            hooked = true;
            break;
        }
        idx += 1;
    }
    unsafe { RegCloseKey(h_child) };
    hooked
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eqapo_capture_hook_probe_is_safe_without_admin() {
        let _ = has_eqapo_capture_hook();
    }
}
