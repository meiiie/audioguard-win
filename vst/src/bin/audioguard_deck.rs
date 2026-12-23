//! AudioGuard Desktop Control v4 — thin Win32 shell over pure deterministic `audioguard_vst::ui`.

#![windows_subsystem = "windows"]

use audioguard_vst::deck_bridge::{TrayController, sample_live_frame};
use audioguard_vst::ipc::{LiveControlState, LiveTelemetry, default_ipc_dir};
use audioguard_vst::live_mic::LiveMicMonitor;
use audioguard_vst::setup_actions::{ActionOutcome, SetupAction, execute_setup_action};
use audioguard_vst::ui::color::ThemePref;
use audioguard_vst::ui::deck_view::{
    BASE_H, BASE_W, HUD_H, HUD_W, HitTarget, paint_deck, scale_px,
};
use audioguard_vst::ui::i18n::{Lang, deck_strings};
use audioguard_vst::ui::state::{BtnId, DeckEffect, DeckEvent, DeckModel, View};
use audioguard_vst::ui::surface::Surface;
use audioguard_vst::win_platform::{
    FontCache, GdiTextSink, RetainedDib, WM_MOUSELEAVE, WM_WAKE_WINDOW, apply_dwm_window_chrome,
    create_status_icon, default_app_dir, detect_os_lang, detect_os_light_theme, load_prefs,
    probe_system_status, query_reduced_motion, run_deck_cli_cmd, save_prefs, set_pointer_cursor,
    signal_existing_window, track_mouse_leave, update_layered_hud, wake_window_to_front, wide,
};

use std::cell::RefCell;
use std::fs;
use std::path::PathBuf;
use std::ptr;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{BeginPaint, BitBlt, EndPaint, PAINTSTRUCT, SRCCOPY};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::Threading::CreateMutexW;
use windows_sys::Win32::UI::HiDpi::{
    AdjustWindowRectExForDpi, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, GetDpiForWindow,
    SetProcessDpiAwarenessContext,
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetKeyState, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, RegisterHotKey, UnregisterHotKey, VK_ESCAPE,
    VK_RETURN, VK_SHIFT, VK_SPACE, VK_TAB,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyIcon, DestroyMenu,
    DestroyWindow, DispatchMessageW, GetClientRect, GetCursorPos, GetMessageW, HICON, HTCLIENT,
    ICON_BIG, ICON_SMALL, IDC_ARROW, IsWindowVisible, LoadCursorW, MF_CHECKED, MF_SEPARATOR,
    MF_STRING, MF_UNCHECKED, MSG, PostMessageW, PostQuitMessage, RegisterClassExW, SPI_GETWORKAREA,
    SW_HIDE, SW_RESTORE, SW_SHOW, SW_SHOWNOACTIVATE, SWP_NOMOVE, SWP_NOZORDER, SetForegroundWindow,
    SetTimer, SetWindowPos, ShowWindow, SystemParametersInfoW, TPM_BOTTOMALIGN, TPM_LEFTALIGN,
    TPM_RETURNCMD, TrackPopupMenu, TranslateMessage, WM_APP, WM_CLOSE, WM_DESTROY, WM_ERASEBKGND,
    WM_HOTKEY, WM_KEYDOWN, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE, WM_PAINT, WM_RBUTTONUP,
    WM_SETCURSOR, WM_SETICON, WM_SETTINGCHANGE, WM_TIMER, WNDCLASSEXW, WS_CAPTION, WS_EX_LAYERED,
    WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_MINIMIZEBOX, WS_POPUP,
    WS_SYSMENU,
};

const WM_TRAY: u32 = WM_APP + 1;
const WM_SYNC_STATE: u32 = WM_APP + 2;
const TIMER_POLL: usize = 1;
const TIMER_HUD_HIDE: usize = 2;

const HK_TOGGLE: i32 = 101;
const HK_MODE: i32 = 102;
const HK_MUTE: i32 = 103;
const HK_ATT: i32 = 104;

const MENU_SHOW: usize = 2001;
const MENU_SETUP: usize = 2004;
const MENU_TOGGLE: usize = 2002;
const MENU_MUTE: usize = 2003;
const MENU_THEME: usize = 2005;
const MENU_LANG: usize = 2006;
const MENU_QUIT: usize = 2099;

const DECK_CLASS: &str = "AudioGuardMicDeckWindow";
const HUD_CLASS: &str = "AudioGuardMicDeckHud";

struct DeckShell {
    model: DeckModel,
    ipc_dir: PathBuf,
    app_dir: PathBuf,
    hits: Vec<HitTarget>,
    main_hwnd: HWND,
    hud_hwnd: HWND,
    tray: TrayController,
    app_icon: HICON,
    dpi: u32,
    dib: RetainedDib,
    fonts: FontCache,
    live_mic: Option<LiveMicMonitor>,
    action_out: Arc<Mutex<Option<ActionOutcome>>>,
    tracking_leave: bool,
    reduced_motion: bool,
    demo_live: bool,
    last_tick: Instant,
    poll_count: u32,
}

thread_local! {
    static SHELL: RefCell<Option<DeckShell>> = const { RefCell::new(None) };
}

impl DeckShell {
    fn hit_at(&self, x: i32, y: i32) -> Option<BtnId> {
        self.hits
            .iter()
            .rev()
            .find(|h| h.rect.contains(x, y))
            .map(|h| h.id)
    }

    fn dispatch(&mut self, ev: DeckEvent) {
        let (redraw, effects) = self.model.handle(ev);
        for fx in effects {
            self.run_effect(fx);
        }
        if redraw && !self.main_hwnd.is_null() {
            unsafe {
                windows_sys::Win32::Graphics::Gdi::InvalidateRect(self.main_hwnd, ptr::null(), 0);
            }
        }
    }

    fn run_effect(&mut self, fx: DeckEffect) {
        match fx {
            DeckEffect::PersistControlState => {
                let _ = self.model.control.write_to(&self.ipc_dir);
                if let Some(ref mic) = self.live_mic {
                    mic.set_control(self.model.control);
                }
            }
            DeckEffect::PersistPrefs => {
                save_prefs(&self.app_dir, self.model.lang, self.model.theme_pref);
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
            DeckEffect::HideToTray => {
                if !self.main_hwnd.is_null() {
                    unsafe { ShowWindow(self.main_hwnd, SW_HIDE) };
                }
            }
            DeckEffect::VerifyOrInstallModels => {
                self.spawn_setup_action(SetupAction::VerifyOrInstallModels);
            }
            DeckEffect::DriverAction => {
                self.spawn_setup_action(SetupAction::DriverAction);
            }
            DeckEffect::ConnectFilter => {
                self.spawn_setup_action(SetupAction::ConnectFilter);
            }
            DeckEffect::ToggleMicAudition => {
                if let Some(ref mic) = self.live_mic {
                    mic.set_control(self.model.control);
                    mic.toggle_audition();
                }
            }
            DeckEffect::QuitApp => {
                if !self.main_hwnd.is_null() {
                    unsafe { DestroyWindow(self.main_hwnd) };
                }
            }
        }
    }

    fn spawn_setup_action(&self, action: SetupAction) {
        let app_dir = self.app_dir.clone();
        let lang = self.model.lang;
        let slot = Arc::clone(&self.action_out);
        let _ = thread::Builder::new()
            .name("ag-action".into())
            .spawn(move || {
                let outcome = execute_setup_action(action, &app_dir, lang);
                if let Ok(mut g) = slot.lock() {
                    *g = Some(outcome);
                }
            });
    }

    fn on_timer(&mut self) {
        self.poll_count = self.poll_count.wrapping_add(1);
        let now = Instant::now();
        let dt = now
            .duration_since(self.last_tick)
            .as_secs_f32()
            .clamp(0.004, 0.08);
        self.last_tick = now;

        if let Some(out) = self.action_out.lock().ok().and_then(|mut g| g.take()) {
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
            let sys = probe_system_status(&self.app_dir);
            self.dispatch(DeckEvent::SystemStatusUpdated(sys));
        }
        if let Some(ext) = LiveControlState::read_from(&self.ipc_dir) {
            self.dispatch(DeckEvent::ExternalControl(ext));
            if let Some(ref mic) = self.live_mic {
                mic.set_control(self.model.control);
            }
        }

        let visible = !self.main_hwnd.is_null() && unsafe { IsWindowVisible(self.main_hwnd) != 0 };
        let telem = LiveTelemetry::read_from(&self.ipc_dir).filter(|t| t.is_fresh());
        let want_local = visible
            && !self.demo_live
            && telem.is_none()
            && self.model.view == View::Control
            && !self.model.control.muted;
        if let Some(ref mic) = self.live_mic {
            mic.set_capture_desired(want_local);
        }

        let (frame, mic_name) = sample_live_frame(
            dt,
            self.poll_count,
            self.demo_live,
            visible,
            self.reduced_motion,
            telem,
            self.live_mic.as_ref(),
        );
        if let Some(name) = mic_name
            && name != self.model.mic_name
        {
            self.dispatch(DeckEvent::MicNameUpdated(name));
        }
        self.dispatch(DeckEvent::Tick(frame));
    }

    fn update_tray(&mut self, add: bool) {
        self.tray.update(self.main_hwnd, WM_TRAY, &self.model, add);
    }

    fn update_hud(&self, show: bool) {
        update_layered_hud(self.hud_hwnd, &self.model, &self.fonts, self.dpi, show);
    }

    fn remove_tray(&mut self) {
        self.tray.remove(self.main_hwnd);
        if !self.app_icon.is_null() {
            unsafe { DestroyIcon(self.app_icon) };
            self.app_icon = ptr::null_mut();
        }
    }
}

fn show_tray_menu(hwnd: HWND) {
    let Some((lang, enabled, muted)) = SHELL.with(|c| {
        c.borrow()
            .as_ref()
            .map(|s| (s.model.lang, s.model.control.enabled, s.model.control.muted))
    }) else {
        return;
    };
    let st = deck_strings(lang);
    unsafe {
        let menu = CreatePopupMenu();
        let add = |id: usize, txt: &str, checked: bool| {
            let w = wide(txt);
            AppendMenuW(
                menu,
                MF_STRING | if checked { MF_CHECKED } else { MF_UNCHECKED },
                id,
                w.as_ptr(),
            );
        };
        add(MENU_SHOW, st.tray_open, false);
        add(MENU_SETUP, st.tray_setup, false);
        AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());
        add(MENU_TOGGLE, st.tray_toggle_filter, enabled);
        add(MENU_MUTE, st.tray_toggle_mute, muted);
        AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());
        add(MENU_THEME, st.tray_theme_switch, false);
        add(MENU_LANG, st.tray_lang_switch, false);
        AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());
        add(MENU_QUIT, st.tray_quit, false);

        let mut pt = POINT { x: 0, y: 0 };
        GetCursorPos(&mut pt);
        SetForegroundWindow(hwnd);
        let cmd = TrackPopupMenu(
            menu,
            TPM_LEFTALIGN | TPM_BOTTOMALIGN | TPM_RETURNCMD,
            pt.x,
            pt.y,
            0,
            hwnd,
            ptr::null(),
        ) as usize;
        DestroyMenu(menu);

        SHELL.with(|cell| {
            if let Some(sh) = cell.borrow_mut().as_mut() {
                match cmd {
                    MENU_SHOW => {
                        ShowWindow(hwnd, SW_RESTORE);
                        SetForegroundWindow(hwnd);
                    }
                    MENU_SETUP => {
                        sh.dispatch(DeckEvent::Click(BtnId::OpenSetup, 0.0, 0.0));
                        ShowWindow(hwnd, SW_RESTORE);
                        SetForegroundWindow(hwnd);
                    }
                    MENU_TOGGLE => sh.dispatch(DeckEvent::HotkeyToggleFilter),
                    MENU_MUTE => sh.dispatch(DeckEvent::HotkeyToggleMute),
                    MENU_THEME => sh.dispatch(DeckEvent::Click(BtnId::ToggleTheme, 0.0, 0.0)),
                    MENU_LANG => sh.dispatch(DeckEvent::Click(BtnId::ToggleLang, 0.0, 0.0)),
                    MENU_QUIT => sh.dispatch(DeckEvent::Click(BtnId::Quit, 0.0, 0.0)),
                    _ => {}
                }
            }
        });
    }
}

unsafe extern "system" fn deck_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_ERASEBKGND => 1,
        WM_MOUSEMOVE => {
            let x = (lparam & 0xFFFF) as i16 as i32;
            let y = ((lparam >> 16) & 0xFFFF) as i16 as i32;
            SHELL.with(|c| {
                if let Some(sh) = c.borrow_mut().as_mut() {
                    if !sh.tracking_leave {
                        track_mouse_leave(hwnd);
                        sh.tracking_leave = true;
                    }
                    let s = sh.dpi as f32 / 96.0;
                    let hit = sh.hit_at(x, y);
                    sh.dispatch(DeckEvent::Hover(hit, x as f32 / s, y as f32 / s));
                }
            });
            0
        }
        WM_MOUSELEAVE => {
            SHELL.with(|c| {
                if let Some(sh) = c.borrow_mut().as_mut() {
                    sh.tracking_leave = false;
                    sh.dispatch(DeckEvent::PointerLeave);
                }
            });
            0
        }
        WM_SETCURSOR => {
            if (lparam & 0xFFFF) as u32 == HTCLIENT {
                let hand = SHELL.with(|c| {
                    c.borrow()
                        .as_ref()
                        .is_some_and(|s| s.model.hover_btn.is_some())
                });
                set_pointer_cursor(hand);
                return 1;
            }
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
        WM_LBUTTONDOWN => {
            let x = (lparam & 0xFFFF) as i16 as i32;
            let y = ((lparam >> 16) & 0xFFFF) as i16 as i32;
            SHELL.with(|c| {
                if let Some(sh) = c.borrow_mut().as_mut() {
                    let s = sh.dpi as f32 / 96.0;
                    let hit = sh.hit_at(x, y);
                    sh.dispatch(DeckEvent::PressDown(hit, x as f32 / s, y as f32 / s));
                }
            });
            0
        }
        WM_LBUTTONUP => {
            let x = (lparam & 0xFFFF) as i16 as i32;
            let y = ((lparam >> 16) & 0xFFFF) as i16 as i32;
            SHELL.with(|c| {
                if let Some(sh) = c.borrow_mut().as_mut() {
                    let s = sh.dpi as f32 / 96.0;
                    let hit = sh.hit_at(x, y);
                    if let Some(id) = hit
                        && sh.model.pressed_btn == Some(id)
                    {
                        sh.dispatch(DeckEvent::Click(id, x as f32 / s, y as f32 / s));
                    } else {
                        sh.dispatch(DeckEvent::PressUp);
                    }
                }
            });
            0
        }
        WM_KEYDOWN => {
            let vk = wparam as u16;
            SHELL.with(|c| {
                if let Some(sh) = c.borrow_mut().as_mut() {
                    if vk == VK_TAB {
                        let backward = unsafe { GetKeyState(i32::from(VK_SHIFT)) < 0 };
                        sh.dispatch(DeckEvent::KeyTab { backward });
                    } else if vk == VK_SPACE || vk == VK_RETURN {
                        sh.dispatch(DeckEvent::KeyActivate);
                    } else if vk == VK_ESCAPE {
                        sh.dispatch(DeckEvent::KeyEscape);
                    }
                }
            });
            0
        }
        WM_SETTINGCHANGE => {
            let os_light = detect_os_light_theme();
            SHELL.with(|c| {
                if let Some(sh) = c.borrow_mut().as_mut() {
                    sh.reduced_motion = query_reduced_motion();
                    sh.dispatch(DeckEvent::OsThemeChanged(os_light));
                }
            });
            0
        }
        WM_HOTKEY => {
            SHELL.with(|c| {
                if let Some(sh) = c.borrow_mut().as_mut() {
                    match wparam as i32 {
                        HK_TOGGLE => sh.dispatch(DeckEvent::HotkeyToggleFilter),
                        HK_MODE => sh.dispatch(DeckEvent::HotkeyCycleMode),
                        HK_MUTE => sh.dispatch(DeckEvent::HotkeyToggleMute),
                        HK_ATT => sh.dispatch(DeckEvent::HotkeyCycleAtt),
                        _ => {}
                    }
                }
            });
            0
        }
        WM_TIMER => {
            if wparam == TIMER_POLL {
                SHELL.with(|c| {
                    if let Some(sh) = c.borrow_mut().as_mut() {
                        sh.on_timer();
                    }
                });
            }
            0
        }
        WM_PAINT => {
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
            SHELL.with(|c| {
                if let Some(sh) = c.borrow_mut().as_mut() {
                    sh.fonts.ensure_dpi(sh.dpi);
                    if sh.dib.ensure(hdc, cw, ch) {
                        let mem_dc = sh.dib.dc;
                        if let Some(px) = sh.dib.pixels_mut() {
                            let mut surf = Surface { w: cw, h: ch, px };
                            let mut sink = GdiTextSink {
                                hdc: mem_dc,
                                fonts: &sh.fonts,
                            };
                            paint_deck(&sh.model, &mut surf, &mut sink, &mut sh.hits, sh.dpi);
                            unsafe { BitBlt(hdc, 0, 0, cw, ch, mem_dc, 0, 0, SRCCOPY) };
                        }
                    }
                }
            });
            unsafe { EndPaint(hwnd, &ps) };
            0
        }
        WM_TRAY => {
            let ev = (lparam & 0xFFFF) as u32;
            if ev == WM_LBUTTONUP {
                unsafe {
                    ShowWindow(hwnd, SW_RESTORE);
                    SetForegroundWindow(hwnd);
                }
            } else if ev == WM_RBUTTONUP {
                show_tray_menu(hwnd);
            }
            0
        }
        WM_SYNC_STATE => {
            SHELL.with(|c| {
                if let Some(sh) = c.borrow_mut().as_mut() {
                    sh.on_timer();
                }
            });
            0
        }
        WM_WAKE_WINDOW => {
            wake_window_to_front(hwnd);
            unsafe {
                windows_sys::Win32::Graphics::Gdi::InvalidateRect(hwnd, ptr::null(), 0);
            }
            0
        }
        WM_CLOSE => {
            unsafe { ShowWindow(hwnd, SW_HIDE) };
            0
        }
        WM_DESTROY => {
            unsafe {
                UnregisterHotKey(hwnd, HK_TOGGLE);
                UnregisterHotKey(hwnd, HK_MODE);
                UnregisterHotKey(hwnd, HK_MUTE);
                UnregisterHotKey(hwnd, HK_ATT);
            }
            SHELL.with(|c| {
                if let Some(sh) = c.borrow_mut().as_mut() {
                    sh.remove_tray();
                    if !sh.hud_hwnd.is_null() {
                        unsafe { DestroyWindow(sh.hud_hwnd) };
                        sh.hud_hwnd = ptr::null_mut();
                    }
                }
            });
            unsafe { PostQuitMessage(0) };
            0
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

unsafe extern "system" fn hud_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if msg == WM_TIMER && wparam == TIMER_HUD_HIDE {
        let muted = SHELL.with(|c| c.borrow().as_ref().is_some_and(|s| s.model.control.muted));
        if !muted {
            unsafe { ShowWindow(hwnd, SW_HIDE) };
        }
        return 0;
    }
    unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1).cloned())
}

fn main() {
    unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(pos) = args.iter().position(|a| a == "--cmd") {
        std::process::exit(run_deck_cli_cmd(
            &args[pos + 1..],
            DECK_CLASS,
            WM_SYNC_STATE,
        ));
    }

    let app_dir = default_app_dir();
    let ipc_dir = default_ipc_dir();
    let (saved_lang, saved_theme) = load_prefs(&app_dir);
    let lang = arg_val(&args, "--lang")
        .and_then(|v| Lang::parse(&v))
        .or(saved_lang)
        .unwrap_or_else(detect_os_lang);
    let theme_pref = arg_val(&args, "--theme")
        .and_then(|v| ThemePref::parse(&v))
        .or(saved_theme)
        .unwrap_or(ThemePref::Auto);
    let os_light = detect_os_light_theme();
    let sys = probe_system_status(&app_dir);
    let view = if args.iter().any(|a| a == "--welcome") {
        View::Welcome
    } else if args.iter().any(|a| a == "--setup") {
        View::Setup
    } else if args.iter().any(|a| a == "--control")
        || app_dir.join("welcome.done").is_file()
        || sys.all_ready()
    {
        View::Control
    } else {
        View::Welcome
    };
    let start_minimized = args.iter().any(|a| a == "--minimized");
    let allow_multi = args.iter().any(|a| a == "--allow-multi");

    if !allow_multi {
        let mtx = wide("Local\\AudioGuardMicDeck_SingleInstance");
        unsafe {
            let _h = CreateMutexW(ptr::null(), 1, mtx.as_ptr());
            if windows_sys::Win32::Foundation::GetLastError()
                == windows_sys::Win32::Foundation::ERROR_ALREADY_EXISTS
            {
                let _ = signal_existing_window(DECK_CLASS, WM_WAKE_WINDOW);
                return;
            }
        }
    }

    let mut control = LiveControlState::read_from(&ipc_dir).unwrap_or_default();
    if args.iter().any(|a| a == "--demo-paused") {
        control.enabled = false;
        control.muted = false;
    }
    if args.iter().any(|a| a == "--demo-muted") {
        control.muted = true;
    }
    let mut model = DeckModel::new(view, lang, theme_pref, os_light, control, sys);
    if args.iter().any(|a| a == "--demo-live") {
        model.vst_live = true;
        model.wave.voice_amp = 0.78;
        model.wave.noise_amp = 0.42;
    }

    let hinst = unsafe { GetModuleHandleW(ptr::null()) };
    let cls_w = wide(DECK_CLASS);
    let hud_w = wide(HUD_CLASS);
    let title_w = wide("AudioGuard");
    let hud_title_w = wide("AudioGuard HUD");
    let app_icon = create_status_icon(model.palette().wave_cobalt);

    unsafe {
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            style: 0,
            lpfnWndProc: Some(deck_wnd_proc),
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: hinst,
            hIcon: app_icon,
            hCursor: LoadCursorW(ptr::null_mut(), IDC_ARROW),
            hbrBackground: ptr::null_mut(),
            lpszMenuName: ptr::null(),
            lpszClassName: cls_w.as_ptr(),
            hIconSm: app_icon,
        };
        RegisterClassExW(&wc);

        let hc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            style: 0,
            lpfnWndProc: Some(hud_wnd_proc),
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: hinst,
            hIcon: ptr::null_mut(),
            hCursor: LoadCursorW(ptr::null_mut(), IDC_ARROW),
            hbrBackground: ptr::null_mut(),
            lpszMenuName: ptr::null(),
            lpszClassName: hud_w.as_ptr(),
            hIconSm: ptr::null_mut(),
        };
        RegisterClassExW(&hc);

        let style = WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
        let hwnd = CreateWindowExW(
            0,
            cls_w.as_ptr(),
            title_w.as_ptr(),
            style,
            120,
            80,
            BASE_W + 16,
            BASE_H + 39,
            ptr::null_mut(),
            ptr::null_mut(),
            hinst,
            ptr::null(),
        );
        let dpi = GetDpiForWindow(hwnd).max(96);
        apply_dwm_window_chrome(hwnd, &model.palette(), model.is_light(), true);
        PostMessageW(hwnd, WM_SETICON, ICON_SMALL as usize, app_icon as isize);
        PostMessageW(hwnd, WM_SETICON, ICON_BIG as usize, app_icon as isize);

        let mut adj = RECT {
            left: 0,
            top: 0,
            right: scale_px(BASE_W, dpi),
            bottom: scale_px(BASE_H, dpi),
        };
        AdjustWindowRectExForDpi(&mut adj, style, 0, 0, dpi);
        SetWindowPos(
            hwnd,
            ptr::null_mut(),
            0,
            0,
            adj.right - adj.left,
            adj.bottom - adj.top,
            SWP_NOMOVE | SWP_NOZORDER,
        );

        let mut work = RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1080,
        };
        SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut work as *mut RECT).cast(), 0);
        let hw = scale_px(HUD_W, dpi);
        let hh = scale_px(HUD_H, dpi);
        let hud_hwnd = CreateWindowExW(
            WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TRANSPARENT,
            hud_w.as_ptr(),
            hud_title_w.as_ptr(),
            WS_POPUP,
            work.right - hw - scale_px(20, dpi),
            work.top + scale_px(20, dpi),
            hw,
            hh,
            ptr::null_mut(),
            ptr::null_mut(),
            hinst,
            ptr::null(),
        );

        let is_demo = args.iter().any(|a| a.starts_with("--demo-"));
        let live_mic = (!is_demo).then(|| LiveMicMonitor::start(app_dir.clone(), control));
        let mut sh = DeckShell {
            model,
            ipc_dir,
            app_dir,
            hits: Vec::with_capacity(24),
            main_hwnd: hwnd,
            hud_hwnd,
            tray: TrayController::default(),
            app_icon,
            dpi,
            dib: RetainedDib::default(),
            fonts: FontCache::new(dpi),
            live_mic,
            action_out: Arc::new(Mutex::new(None)),
            tracking_leave: false,
            reduced_motion: query_reduced_motion(),
            demo_live: args.iter().any(|a| a == "--demo-live"),
            last_tick: Instant::now(),
            poll_count: 0,
        };
        sh.update_hud(false);
        sh.update_tray(true);

        let mods = MOD_CONTROL | MOD_ALT | MOD_NOREPEAT;
        RegisterHotKey(hwnd, HK_TOGGLE, mods, b'N' as u32);
        RegisterHotKey(hwnd, HK_MODE, mods, b'S' as u32);
        RegisterHotKey(hwnd, HK_MUTE, mods, b'M' as u32);
        RegisterHotKey(hwnd, HK_ATT, mods, b'A' as u32);
        SetTimer(hwnd, TIMER_POLL, 16, None);

        let show_muted = sh.model.control.muted;
        SHELL.with(|c| *c.borrow_mut() = Some(sh));
        if !start_minimized {
            ShowWindow(hwnd, SW_SHOW);
        }
        if show_muted {
            ShowWindow(hud_hwnd, SW_SHOWNOACTIVATE);
        }

        let mut msg: MSG = std::mem::zeroed();
        while GetMessageW(&mut msg, ptr::null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}
