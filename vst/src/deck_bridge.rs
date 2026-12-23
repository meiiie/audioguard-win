//! Bridge utilities keeping `audioguard_deck.rs` slim (`<= 760` lines):
//! live telemetry frame assembly (VST IPC vs local real-time microphone monitor)
//! and Windows system-tray icon lifecycle.

use std::f32::consts::TAU;
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;

use audio_core::{Frame, HOP};

use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    MOD_NOREPEAT, RegisterHotKey, UnregisterHotKey,
};
use windows_sys::Win32::UI::Shell::{
    NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY, NOTIFYICONDATAW,
    Shell_NotifyIconW,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{DestroyIcon, HICON};

use crate::ipc::{LiveControlState, LiveTelemetry};
use crate::live_mic::{AuditionState, LiveMicMonitor};
use crate::prefs::{AppPrefs, HotkeySlot};
use crate::setup_actions::{ActionOutcome, SetupAction, execute_setup_action};
use crate::ui::color::ThemePref;
use crate::ui::i18n::{Lang, deck_strings};
use crate::ui::settings_state::{DictateUiState, SettingsTab};
use crate::ui::state::{AudioSource, AuditionUi, BtnId, DeckModel, LiveFrame, View};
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
    if args.iter().any(|a| a == "--demo-audition-ready") {
        model.audition = AuditionUi::Ready {
            duration_s: 6.4,
            cut_db: 18.6,
        };
        model.has_engine = true;
        model.wave.voice_amp = 0.56;
        model.wave.noise_amp = 0.24;
    }
    if args.iter().any(|a| a == "--demo-audition-clean") {
        model.audition = AuditionUi::PlayingClean {
            duration_s: 6.4,
            cut_db: 18.6,
        };
        model.has_engine = true;
        model.wave.voice_amp = 0.72;
        model.wave.noise_amp = 0.14;
    }
    if args.iter().any(|a| a == "--demo-live") {
        model.vst_live = true;
        model.wave.voice_amp = 0.78;
        model.wave.noise_amp = 0.42;
    }
    if args.iter().any(|a| a == "--demo-dictate-on") {
        model.settings.dictate_state = DictateUiState::Running;
        model.control.mode = 3;
        model.mode_pill.set_target(3.0);
        model.mode_pill.value = 3.0;
        model.settings.has_h4_models = true;
    }
    if args.iter().any(|a| a == "--demo-settings-hotkeys") {
        model.view = View::Settings;
        model.settings.tab = SettingsTab::DictateHotkeys;
        model.settings.dictate_state = DictateUiState::Running;
    }
    if args.iter().any(|a| a == "--demo-settings-audio") {
        model.view = View::Settings;
        model.settings.tab = SettingsTab::AudioModels;
        model.settings.has_h4_models = true;
        model.mic_name = "Realtek(R) Audio".into();
        model.sys.models_ready = true;
        model.sys.eq_apo_installed = true;
        model.sys.eq_apo_mic_hooked = true;
        model.sys.eq_apo_connected = true;
    }
}

pub fn load_app_prefs(app_dir: &Path) -> AppPrefs {
    fs::read_to_string(app_dir.join("prefs.ini"))
        .map(|s| AppPrefs::decode_ini(&s))
        .unwrap_or_default()
}

pub fn save_app_prefs(app_dir: &Path, prefs: &AppPrefs, lang: Lang, theme: ThemePref) {
    let _ = fs::create_dir_all(app_dir);
    let _ = fs::write(app_dir.join("prefs.ini"), prefs.encode_ini(lang, theme));
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn unregister_deck_hotkeys(hwnd: HWND, base_id: i32) {
    if hwnd.is_null() {
        return;
    }
    for slot in HotkeySlot::ALL {
        unsafe { UnregisterHotKey(hwnd, base_id + slot.index() as i32) };
    }
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn register_deck_hotkeys(hwnd: HWND, base_id: i32, prefs: &AppPrefs) {
    if hwnd.is_null() {
        return;
    }
    unregister_deck_hotkeys(hwnd, base_id);
    for slot in HotkeySlot::ALL {
        let spec = prefs.hotkey(slot);
        unsafe {
            RegisterHotKey(
                hwnd,
                base_id + slot.index() as i32,
                spec.mods | MOD_NOREPEAT,
                spec.vk,
            );
        }
    }
}

#[link(name = "advapi32")]
unsafe extern "system" {
    fn RegSetValueExW(
        hkey: isize,
        value_name: *const u16,
        reserved: u32,
        dw_type: u32,
        data: *const u8,
        cb_data: u32,
    ) -> i32;
    fn RegDeleteValueW(hkey: isize, value_name: *const u16) -> i32;
}

const HKEY_CURRENT_USER: isize = 0x8000_0001u32 as isize;
const KEY_SET_VALUE: u32 = 0x0002;
const REG_SZ: u32 = 1;

/// Synchronizes `HKCU\Software\Microsoft\Windows\CurrentVersion\Run\AudioGuardMicDeck`.
pub fn sync_windows_autostart(enabled: bool) {
    let sub = wide(r"Software\Microsoft\Windows\CurrentVersion\Run");
    let mut hkey: isize = 0;
    let rc = unsafe { RegOpenKeyExW(HKEY_CURRENT_USER, sub.as_ptr(), 0, KEY_SET_VALUE, &mut hkey) };
    if rc != 0 {
        return;
    }
    let val_name = wide("AudioGuardMicDeck");
    if enabled {
        if let Ok(exe) = std::env::current_exe() {
            let cmd = format!("\"{}\" --minimized", exe.display());
            let wcmd = wide(&cmd);
            let bytes = (wcmd.len() * 2) as u32;
            unsafe {
                RegSetValueExW(
                    hkey,
                    val_name.as_ptr(),
                    0,
                    REG_SZ,
                    wcmd.as_ptr().cast(),
                    bytes,
                );
            }
        }
    } else {
        unsafe { RegDeleteValueW(hkey, val_name.as_ptr()) };
    }
    unsafe { RegCloseKey(hkey) };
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
    cur_audition: AuditionUi,
) -> (LiveFrame, Option<String>) {
    let rm = reduced_motion || !visible;
    let mic_snap = live_mic.map(LiveMicMonitor::snapshot);
    let mic_aud = mic_snap
        .as_ref()
        .map_or(cur_audition, |s| match s.audition {
            AuditionState::Idle => AuditionUi::Idle,
            AuditionState::Recording { elapsed_s, max_s } => {
                AuditionUi::Recording { elapsed_s, max_s }
            }
            AuditionState::Ready { duration_s, cut_db } => AuditionUi::Ready { duration_s, cut_db },
            AuditionState::PlayingRaw {
                duration_s, cut_db, ..
            } => AuditionUi::PlayingRaw { duration_s, cut_db },
            AuditionState::PlayingClean {
                duration_s, cut_db, ..
            } => AuditionUi::PlayingClean { duration_s, cut_db },
        });
    let aud_active = matches!(
        mic_aud,
        AuditionUi::Recording { .. }
            | AuditionUi::PlayingRaw { .. }
            | AuditionUi::PlayingClean { .. }
    );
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
                has_engine: true,
                source: AudioSource::VstLive,
                audition: mic_aud,
                reduced_motion: rm,
            },
            None,
        );
    }

    if !aud_active && let Some(t) = telem {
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
                has_engine: t.has_models,
                source: AudioSource::VstLive,
                audition: mic_aud,
                reduced_motion: rm,
            },
            None,
        );
    }

    if let Some(snap) = mic_snap {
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
                has_real_bands: snap.mic_active || aud_active,
                has_engine: snap.has_engine,
                source: if snap.mic_active {
                    AudioSource::LocalMic
                } else {
                    AudioSource::Idle
                },
                audition: mic_aud,
                reduced_motion: rm,
            },
            mic_name,
        );
    }

    (
        LiveFrame {
            dt,
            audition: cur_audition,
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

pub const SPECTRUM_BANDS: usize = 37;
const BRIDGE_SR: f32 = 48_000.0;

#[repr(C)]
struct WaveInCapsW {
    w_mid: u16,
    w_pid: u16,
    v_driver_version: u32,
    sz_pname: [u16; 32],
    dw_formats: u32,
    w_channels: u16,
    w_reserved1: u16,
}

#[link(name = "winmm")]
unsafe extern "system" {
    fn waveInGetNumDevs() -> u32;
    fn waveInGetDevCapsW(u_device_id: usize, pwic: *mut WaveInCapsW, cbwic: u32) -> u32;
}

/// Enumerates all available Windows capture microphone names via `winmm`.
pub fn enumerate_input_mics() -> Vec<String> {
    let mut out = Vec::new();
    unsafe {
        let count = waveInGetNumDevs();
        for id in 0..count {
            let mut caps: WaveInCapsW = std::mem::zeroed();
            if waveInGetDevCapsW(
                id as usize,
                &mut caps,
                std::mem::size_of::<WaveInCapsW>() as u32,
            ) == 0
            {
                let len = caps
                    .sz_pname
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(caps.sz_pname.len());
                let raw = String::from_utf16_lossy(&caps.sz_pname[..len]);
                let trimmed = raw.trim();
                if !trimmed.is_empty() && !out.iter().any(|s| s == trimmed) {
                    out.push(trimmed.to_string());
                }
            }
        }
    }
    out
}

/// Resolves a chosen microphone display name to its `waveInOpen` device ID (`WAVE_MAPPER` for default).
pub fn resolve_wavein_device_id(selected: &str) -> u32 {
    const WAVE_MAPPER: u32 = 0xFFFF_FFFF;
    let target = selected.trim();
    if target.is_empty() {
        return WAVE_MAPPER;
    }
    unsafe {
        let count = waveInGetNumDevs();
        for id in 0..count {
            let mut caps: WaveInCapsW = std::mem::zeroed();
            if waveInGetDevCapsW(
                id as usize,
                &mut caps,
                std::mem::size_of::<WaveInCapsW>() as u32,
            ) == 0
            {
                let len = caps
                    .sz_pname
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(caps.sz_pname.len());
                let raw = String::from_utf16_lossy(&caps.sz_pname[..len]);
                if raw.trim().eq_ignore_ascii_case(target) {
                    return id;
                }
            }
        }
    }
    WAVE_MAPPER
}

/// Queries the active default Windows capture microphone name.
pub fn query_default_mic_name() -> Option<String> {
    enumerate_input_mics().into_iter().next()
}

/// RAII guard that temporarily sets `audition_bypass = true` in cross-session IPC while
/// recording the raw A/B audition sample, preventing double-filtering when Equalizer APO
/// is active on the Windows microphone, and ALWAYS restores `audition_bypass = false` on drop.
pub struct AuditionBypassGuard {
    ipc_dir: PathBuf,
    active: bool,
}

impl AuditionBypassGuard {
    pub fn engage(ipc_dir: &Path, mut ctrl: LiveControlState) -> Self {
        let mut cur = LiveControlState::read_from(ipc_dir).unwrap_or(ctrl);
        cur.enabled = ctrl.enabled;
        cur.muted = ctrl.muted;
        cur.mode = ctrl.mode;
        cur.mix = ctrl.mix;
        cur.att_lim = ctrl.att_lim;
        cur.cough_guard = ctrl.cough_guard;
        cur.model_slot = ctrl.model_slot;
        cur.audition_bypass = true;
        cur.seq = cur.seq.wrapping_add(1).max(1);
        ctrl = cur;
        let ok = ctrl.write_to(ipc_dir).is_ok();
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
        if let Some(mut cur) = LiveControlState::read_from(&self.ipc_dir)
            && cur.audition_bypass
        {
            cur.audition_bypass = false;
            cur.seq = cur.seq.wrapping_add(1).max(1);
            let _ = cur.write_to(&self.ipc_dir);
        }
    }
}

struct SpectrumLut {
    hann: [f32; HOP],
    coeffs: [f32; SPECTRUM_BANDS],
}

static SPEC_LUT: OnceLock<SpectrumLut> = OnceLock::new();

fn spec_lut() -> &'static SpectrumLut {
    SPEC_LUT.get_or_init(|| {
        let mut hann = [0.0f32; HOP];
        for (i, slot) in hann.iter_mut().enumerate() {
            *slot = 0.5 - 0.5 * (TAU * i as f32 / (HOP - 1) as f32).cos();
        }
        let mut coeffs = [0.0f32; SPECTRUM_BANDS];
        let f_min = 85.0f32;
        let ratio = 7_600.0f32 / f_min;
        for (b, slot) in coeffs.iter_mut().enumerate() {
            let hz = f_min * ratio.powf(b as f32 / (SPECTRUM_BANDS - 1) as f32);
            *slot = 2.0 * (TAU * hz / BRIDGE_SR).cos();
        }
        SpectrumLut { hann, coeffs }
    })
}

/// Computes 37 real log-spaced acoustic band energies (`85 Hz .. 7.6 kHz`) in `0.0..=1.0`.
pub fn compute_37_bands(frame: &Frame) -> [f32; SPECTRUM_BANDS] {
    let lut = spec_lut();
    let mut win = [0.0f32; HOP];
    for i in 0..HOP {
        win[i] = frame[i] * lut.hann[i];
    }
    let mut out = [0.0f32; SPECTRUM_BANDS];
    let norm = 2.0 / (HOP as f32 * 0.5);
    for (b, &coeff) in lut.coeffs.iter().enumerate() {
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        for &x in &win {
            let s0 = x + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        let mag2 = (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0);
        let db = 20.0 * (mag2.sqrt() * norm + 1e-6).log10();
        out[b] = ((db + 56.0) / 48.0).clamp(0.0, 1.0);
    }
    out
}

#[inline]
pub fn rms_db(frame: &Frame) -> (f32, f32) {
    let mut peak = 0.0f32;
    let mut sum2 = 0.0f32;
    for &s in frame {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sum2 += s * s;
    }
    let rms = (sum2 / HOP as f32).sqrt();
    let db = if rms <= 1e-5 {
        -72.0
    } else {
        (20.0 * rms.log10()).clamp(-72.0, 0.0)
    };
    (peak, db)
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
