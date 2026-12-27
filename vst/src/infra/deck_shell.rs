//! Win32 Deck Shell controller bridging pure `ui::DeckModel` effects with Windows OS adapters.

use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;
use std::time::Instant;

use windows_sys::Win32::Foundation::{HWND, RECT};
use windows_sys::Win32::Graphics::Gdi::{
    BeginPaint, BitBlt, EndPaint, InvalidateRect, PAINTSTRUCT, SRCCOPY,
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetKeyState, VK_CONTROL, VK_ESCAPE, VK_MENU, VK_RETURN, VK_SHIFT, VK_SPACE, VK_TAB,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    DestroyIcon, DestroyWindow, GetClientRect, HICON, IsWindowVisible, SW_HIDE, SW_RESTORE,
    SetForegroundWindow, SetTimer, ShowWindow, WM_APP,
};

use super::campp_sidecar::{CamppSidecar, load_campp_embedding};
use super::dictate_mgr::{DictateManager, DictateStatus};
use super::eqapo::enumerate_input_mics;
use super::hotkeys::{
    load_app_prefs, register_deck_hotkeys, save_app_prefs, sync_windows_autostart,
};
use super::ipc_store::{
    is_telemetry_fresh, read_control, read_telemetry, read_voiceprint, write_control,
};
use super::model_paths::probe_model_inventory;
use super::win_dib::{FontCache, GdiTextSink, RetainedDib};
use super::win_tray::TrayController;
use super::win_window::{
    apply_dwm_window_chrome, detect_os_lang, detect_os_light_theme, probe_system_status,
    trim_process_working_set, update_layered_hud,
};
use crate::app::live_mic::LiveMicMonitor;
use crate::app::setup_actions::SetupAction;
use crate::app::telemetry::{ActionChannel, apply_demo_flags, sample_live_frame};
use crate::domain::{HotkeySpec, Lang, LiveControlState, ThemePref};
use crate::ui::deck_view::{HitTarget, paint_deck};
use crate::ui::settings_state::DictateUiState;
use crate::ui::state::{BtnId, DeckEffect, DeckEvent, DeckModel, View};
use crate::ui::surface::Surface;

pub const WM_TRAY: u32 = WM_APP + 1;
pub const WM_SYNC_STATE: u32 = WM_APP + 2;
pub const TIMER_POLL: usize = 1;
pub const TIMER_HUD_HIDE: usize = 2;

pub const HK_BASE: i32 = 101;
pub const HK_TOGGLE: i32 = 101;
pub const HK_MODE: i32 = 102;
pub const HK_MUTE: i32 = 103;
pub const HK_ATT: i32 = 104;
pub const HK_DICTATE: i32 = 105;

pub const MENU_SHOW: usize = 2001;
pub const MENU_SETUP: usize = 2004;
pub const MENU_SETTINGS: usize = 2007;
pub const MENU_DICTATE: usize = 2008;
pub const MENU_TOGGLE: usize = 2002;
pub const MENU_MUTE: usize = 2003;
pub const MENU_THEME: usize = 2005;
pub const MENU_LANG: usize = 2006;
pub const MENU_QUIT: usize = 2099;

pub const DECK_CLASS: &str = "AudioGuardMicDeckWindow";
pub const HUD_CLASS: &str = "AudioGuardMicDeckHud";

pub fn map_dictate_status(st: DictateStatus) -> DictateUiState {
    match st {
        DictateStatus::Running => DictateUiState::Running,
        DictateStatus::Stopped => DictateUiState::Stopped,
        DictateStatus::MissingBundle => DictateUiState::MissingBundle,
    }
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1).cloned())
}

pub fn build_initial_model(
    args: &[String],
    app_dir: &Path,
    ipc_dir: &Path,
) -> (DeckModel, DictateManager, LiveControlState) {
    let mut prefs = load_app_prefs(app_dir);
    let lang = arg_val(args, "--lang")
        .and_then(|v| Lang::parse(&v))
        .or(prefs.lang)
        .unwrap_or_else(detect_os_lang);
    let theme_pref = arg_val(args, "--theme")
        .and_then(|v| ThemePref::parse(&v))
        .or(prefs.theme)
        .unwrap_or(ThemePref::Auto);
    let os_light = detect_os_light_theme();
    let sys = probe_system_status(app_dir);
    let view = if args.iter().any(|a| a == "--welcome") {
        View::Welcome
    } else if args.iter().any(|a| a == "--setup") {
        View::Setup
    } else if args.iter().any(|a| a == "--settings") {
        View::Settings
    } else if args.iter().any(|a| a == "--control")
        || app_dir.join("welcome.done").is_file()
        || sys.all_ready()
    {
        View::Control
    } else {
        View::Welcome
    };
    let inv = probe_model_inventory(Some(app_dir));
    if !prefs.model_slot_explicit {
        prefs.model_slot = inv.best_slot();
    }
    let mut control = read_control(ipc_dir).unwrap_or_default();
    control.cough_guard = prefs.cough_guard;
    control.strict_gate = prefs.strict_gate;
    control.voice_lock = prefs.voice_lock;
    control.model_slot = prefs.model_slot;
    control.audition_bypass = false;
    let has_vp = read_voiceprint(ipc_dir).is_some();
    let has_campp = CamppSidecar::is_available(app_dir);
    let has_campp_enrolled = load_campp_embedding(ipc_dir).is_some();
    let mut model = DeckModel::new(view, lang, theme_pref, os_light, control, sys);
    model.settings.prefs = prefs;
    model.settings.available_mics = enumerate_input_mics();
    model.settings.has_h4_models = inv.has_h4;
    model.settings.has_p47_c1 = inv.has_p47_c1;
    model.settings.has_p47_b1 = inv.has_p47_b1;
    model.settings.has_voiceprint = has_vp;
    model.settings.has_campp = has_campp;
    model.settings.has_campp_enrolled = has_campp_enrolled;
    let mut dictate = DictateManager::new(app_dir.to_path_buf());
    model.settings.dictate_state = map_dictate_status(dictate.status());
    apply_demo_flags(&mut model, args);
    (model, dictate, control)
}

pub struct DeckShell {
    pub model: DeckModel,
    pub ipc_dir: PathBuf,
    pub app_dir: PathBuf,
    pub hits: Vec<HitTarget>,
    pub main_hwnd: HWND,
    pub hud_hwnd: HWND,
    pub tray: TrayController,
    pub app_icon: HICON,
    pub dpi: u32,
    pub dib: RetainedDib,
    pub fonts: FontCache,
    pub live_mic: Option<LiveMicMonitor>,
    pub dictate: DictateManager,
    pub actions: ActionChannel,
    pub tracking_leave: bool,
    pub reduced_motion: bool,
    pub is_demo: bool,
    pub demo_live: bool,
    pub last_tick: Instant,
    pub poll_count: u32,
}

impl DeckShell {
    pub fn hit_at(&self, x: i32, y: i32) -> Option<BtnId> {
        self.hits
            .iter()
            .rev()
            .find(|h| h.rect.contains(x, y))
            .map(|h| h.id)
    }

    pub fn dispatch(&mut self, ev: DeckEvent) {
        let (redraw, effects) = self.model.handle(ev);
        for fx in effects {
            self.run_effect(fx);
        }
        if redraw && !self.main_hwnd.is_null() {
            unsafe { InvalidateRect(self.main_hwnd, ptr::null(), 0) };
        }
    }

    fn run_effect(&mut self, fx: DeckEffect) {
        match fx {
            DeckEffect::PersistControlState => {
                let _ = write_control(self.model.control, &self.ipc_dir);
                if let Some(ref mic) = self.live_mic {
                    mic.set_control(self.model.control);
                }
            }
            DeckEffect::PersistPrefs => save_app_prefs(
                &self.app_dir,
                &self.model.settings.prefs,
                self.model.lang,
                self.model.theme_pref,
            ),
            DeckEffect::RebindHotkeys => {
                register_deck_hotkeys(self.main_hwnd, HK_BASE, &self.model.settings.prefs);
            }
            DeckEffect::SyncAutostart => {
                sync_windows_autostart(self.model.settings.prefs.autostart)
            }
            DeckEffect::SyncMicDevice => {
                if let Some(ref mic) = self.live_mic {
                    mic.set_mic_device(self.model.settings.prefs.mic_device.clone());
                }
            }
            DeckEffect::ToggleDictate => {
                let (st, ok, msg, ttl) = self
                    .dictate
                    .toggle_with_toast(&self.model.settings.prefs, self.model.lang == Lang::Vi);
                self.model.settings.dictate_state = st;
                self.model.toast_ok = ok;
                self.model.toast_text = msg;
                self.model.toast_ttl = ttl;
            }
            DeckEffect::RestartDictateIfRunning => {
                if self.dictate.status() == DictateStatus::Running {
                    let _ = self.dictate.start(&self.model.settings.prefs, false);
                }
            }
            DeckEffect::MarkWelcomeDone => {
                let _ = fs::create_dir_all(&self.app_dir);
                let _ = fs::write(self.app_dir.join("welcome.done"), "1");
            }
            DeckEffect::SyncDwmTheme => {
                apply_dwm_window_chrome(
                    self.main_hwnd,
                    &self.model.palette(),
                    self.model.is_light(),
                    true,
                );
                self.update_hud(false);
            }
            DeckEffect::ShowHud { sticky } => {
                self.update_hud(true);
                if !sticky && !self.hud_hwnd.is_null() {
                    unsafe { SetTimer(self.hud_hwnd, TIMER_HUD_HIDE, 1800, None) };
                }
            }
            DeckEffect::RefreshTray => self.update_tray(false),
            DeckEffect::HideToTray if !self.main_hwnd.is_null() => unsafe {
                ShowWindow(self.main_hwnd, SW_HIDE);
            },
            DeckEffect::QuitApp if !self.main_hwnd.is_null() => unsafe {
                DestroyWindow(self.main_hwnd);
            },
            other => self.run_setup_or_audition_effect(other),
        }
    }

    fn run_setup_or_audition_effect(&mut self, fx: DeckEffect) {
        match fx {
            DeckEffect::AutoSetupAll
            | DeckEffect::VerifyOrInstallModels
            | DeckEffect::DriverAction
            | DeckEffect::ConnectFilter => {
                let act = match fx {
                    DeckEffect::AutoSetupAll => SetupAction::AutoSetupAll,
                    DeckEffect::VerifyOrInstallModels => SetupAction::VerifyOrInstallModels,
                    DeckEffect::DriverAction => SetupAction::DriverAction,
                    _ => SetupAction::ConnectFilter,
                };
                self.actions
                    .spawn(act, self.app_dir.clone(), self.model.lang);
            }
            DeckEffect::ToggleMicAudition => {
                if let Some(ref mic) = self.live_mic {
                    mic.set_control(self.model.control);
                    mic.toggle_record();
                }
            }
            DeckEffect::ToggleAuditionPlayRaw => {
                if let Some(ref mic) = self.live_mic {
                    mic.toggle_play_raw();
                }
            }
            DeckEffect::ToggleAuditionPlayClean => {
                if let Some(ref mic) = self.live_mic {
                    mic.set_control(self.model.control);
                    mic.toggle_play_clean();
                }
            }
            DeckEffect::StartVoiceEnroll => {
                if let Some(ref mic) = self.live_mic {
                    mic.set_control(self.model.control);
                    mic.start_enroll_voice();
                }
            }
            _ => {}
        }
    }

    pub fn on_timer(&mut self) {
        self.poll_count = self.poll_count.wrapping_add(1);
        let now = Instant::now();
        let dt = now
            .duration_since(self.last_tick)
            .as_secs_f32()
            .clamp(0.004, 0.08);
        self.last_tick = now;

        if let Some(msg) = self.actions.take_progress() {
            self.dispatch(DeckEvent::ActionProgress(msg));
        }
        if let Some(out) = self.actions.take_outcome() {
            self.dispatch(DeckEvent::ActionFinished {
                ok: out.ok,
                message: out.message,
                sys: out.sys,
            });
        }
        let probe_every = if self.model.view == View::Setup {
            45
        } else {
            90
        };
        if self.poll_count.is_multiple_of(probe_every) {
            self.dispatch(DeckEvent::SystemStatusUpdated(probe_system_status(
                &self.app_dir,
            )));
            let mics = enumerate_input_mics();
            let inv = probe_model_inventory(Some(&self.app_dir));
            let has_vp = read_voiceprint(&self.ipc_dir).is_some();
            let has_campp = self.live_mic.as_ref().map_or_else(
                || CamppSidecar::is_available(&self.app_dir),
                |m| m.snapshot().has_campp,
            );
            let has_campp_enrolled = load_campp_embedding(&self.ipc_dir).is_some();
            self.dispatch(DeckEvent::AvailableMicsUpdated {
                mics,
                has_h4: inv.has_h4,
                has_p47_c1: inv.has_p47_c1,
                has_p47_b1: inv.has_p47_b1,
                has_voiceprint: has_vp,
                has_campp,
                has_campp_enrolled,
            });
        }
        if let Some(out) = self
            .live_mic
            .as_ref()
            .and_then(LiveMicMonitor::take_enroll_outcome)
        {
            self.dispatch(DeckEvent::VoiceEnrollFinished {
                ok: out.ok,
                voiced_hops: out.voiced_hops,
            });
        }
        if !self.is_demo && self.poll_count.is_multiple_of(15) {
            let st = map_dictate_status(self.dictate.status());
            self.dispatch(DeckEvent::DictateStateChanged(st));
        }
        if let Some(ext) = read_control(&self.ipc_dir) {
            self.dispatch(DeckEvent::ExternalControl(ext));
            if let Some(ref mic) = self.live_mic {
                mic.set_control(self.model.control);
            }
        }
        self.tick_audio_frame(dt);
    }

    fn tick_audio_frame(&mut self, dt: f32) {
        let visible = !self.main_hwnd.is_null() && unsafe { IsWindowVisible(self.main_hwnd) != 0 };
        if !visible && !self.dib.dc.is_null() {
            self.dib.destroy();
            trim_process_working_set();
        }
        let telem = read_telemetry(&self.ipc_dir).filter(|t| is_telemetry_fresh(*t));
        let want_local = visible
            && !self.demo_live
            && telem.is_none()
            && self.model.view == View::Control
            && !self.model.control.muted;
        let want_sidecar = !self.demo_live
            && telem.is_some()
            && self.model.control.enabled
            && !self.model.control.muted
            && self.model.control.voice_lock
            && self.model.settings.has_campp
            && self.model.settings.has_campp_enrolled;
        if let Some(ref mic) = self.live_mic {
            mic.set_capture_mode(
                want_local || want_sidecar,
                want_sidecar && !want_local,
                visible,
            );
        }
        let (frame, mic_name) = sample_live_frame(
            dt,
            self.poll_count,
            self.demo_live,
            visible,
            self.reduced_motion,
            telem,
            self.live_mic.as_ref(),
            self.model.audition,
        );
        if let Some(name) = mic_name
            && name != self.model.mic_name
        {
            self.dispatch(DeckEvent::MicNameUpdated(name));
        }
        self.dispatch(DeckEvent::Tick(frame));
    }

    pub fn update_tray(&mut self, add: bool) {
        self.tray.update(self.main_hwnd, WM_TRAY, &self.model, add);
    }

    pub fn update_hud(&self, show: bool) {
        update_layered_hud(self.hud_hwnd, &self.model, &self.fonts, self.dpi, show);
    }

    pub fn dispatch_tray_cmd(&mut self, cmd: usize) {
        let hwnd = self.main_hwnd;
        let show = || unsafe {
            ShowWindow(hwnd, SW_RESTORE);
            SetForegroundWindow(hwnd);
        };
        match cmd {
            MENU_SHOW => show(),
            MENU_SETUP => {
                self.dispatch(DeckEvent::Click(BtnId::OpenSetup, 0.0, 0.0));
                show();
            }
            MENU_SETTINGS => {
                self.dispatch(DeckEvent::Click(BtnId::OpenSettings, 0.0, 0.0));
                show();
            }
            MENU_DICTATE => self.dispatch(DeckEvent::HotkeyToggleDictate),
            MENU_TOGGLE => self.dispatch(DeckEvent::HotkeyToggleFilter),
            MENU_MUTE => self.dispatch(DeckEvent::HotkeyToggleMute),
            MENU_THEME => self.dispatch(DeckEvent::Click(BtnId::ToggleTheme, 0.0, 0.0)),
            MENU_LANG => self.dispatch(DeckEvent::Click(BtnId::ToggleLang, 0.0, 0.0)),
            MENU_QUIT => self.dispatch(DeckEvent::Click(BtnId::Quit, 0.0, 0.0)),
            _ => {}
        }
    }

    pub fn handle_key(&mut self, vk: u16) {
        if self.model.settings.capturing_hotkey.is_some() {
            if vk == VK_ESCAPE {
                self.dispatch(DeckEvent::KeyEscape);
            } else {
                let ctrl = unsafe { GetKeyState(i32::from(VK_CONTROL)) < 0 };
                let alt = unsafe { GetKeyState(i32::from(VK_MENU)) < 0 };
                let shift = unsafe { GetKeyState(i32::from(VK_SHIFT)) < 0 };
                if let Some(spec) = HotkeySpec::from_capture(ctrl, alt, shift, u32::from(vk)) {
                    self.dispatch(DeckEvent::CaptureHotkey(spec));
                }
            }
        } else if vk == VK_TAB {
            let backward = unsafe { GetKeyState(i32::from(VK_SHIFT)) < 0 };
            self.dispatch(DeckEvent::KeyTab { backward });
        } else if vk == VK_SPACE || vk == VK_RETURN {
            self.dispatch(DeckEvent::KeyActivate);
        } else if vk == VK_ESCAPE {
            self.dispatch(DeckEvent::KeyEscape);
        }
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn paint(&mut self, hwnd: HWND) {
        let mut ps: PAINTSTRUCT = unsafe { std::mem::zeroed() };
        let hdc = unsafe { BeginPaint(hwnd, &mut ps) };
        let mut rc = RECT {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        };
        unsafe { GetClientRect(hwnd, &mut rc) };
        let cw = (rc.right - rc.left).max(1);
        let ch = (rc.bottom - rc.top).max(1);
        self.fonts.ensure_dpi(self.dpi);
        if self.dib.ensure(hdc, cw, ch) {
            let mem_dc = self.dib.dc;
            if let Some(px) = self.dib.pixels_mut() {
                let mut surf = Surface { w: cw, h: ch, px };
                let mut sink = GdiTextSink {
                    hdc: mem_dc,
                    fonts: &self.fonts,
                };
                paint_deck(&self.model, &mut surf, &mut sink, &mut self.hits, self.dpi);
                unsafe { BitBlt(hdc, 0, 0, cw, ch, mem_dc, 0, 0, SRCCOPY) };
            }
        }
        unsafe { EndPaint(hwnd, &ps) };
    }

    pub fn remove_tray(&mut self) {
        self.tray.remove(self.main_hwnd);
        if !self.app_icon.is_null() {
            unsafe { DestroyIcon(self.app_icon) };
            self.app_icon = ptr::null_mut();
        }
    }
}
