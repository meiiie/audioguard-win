//! AudioGuard Desktop Control v5 — razor-thin Win32 entrypoint over `infra::deck_shell` & `ui`.

#![windows_subsystem = "windows"]

use std::cell::RefCell;
use std::ptr;
use std::time::Instant;

use audioguard_vst::app::live_mic::LiveMicMonitor;
use audioguard_vst::app::telemetry::ActionChannel;
use audioguard_vst::infra::deck_shell::{
    DECK_CLASS, DeckShell, HK_ATT, HK_BASE, HK_DICTATE, HK_MODE, HK_MUTE, HK_TOGGLE, HUD_CLASS,
    TIMER_HUD_HIDE, TIMER_POLL, WM_SYNC_STATE, WM_TRAY, build_initial_model,
};
use audioguard_vst::infra::hotkeys::{register_deck_hotkeys, unregister_deck_hotkeys};
use audioguard_vst::infra::ipc_store::default_ipc_dir;
use audioguard_vst::infra::win_cli::run_deck_cli_cmd;
use audioguard_vst::infra::win_dib::{FontCache, RetainedDib, create_status_icon};
use audioguard_vst::infra::win_tray::{TrayController, create_deck_windows, track_tray_popup_menu};
use audioguard_vst::infra::win_window::{
    WM_MOUSELEAVE, WM_WAKE_WINDOW, default_app_dir, detect_os_light_theme, query_reduced_motion,
    set_pointer_cursor, signal_existing_window, track_mouse_leave, wake_window_to_front, wide,
};
use audioguard_vst::ui::settings_state::DictateUiState;
use audioguard_vst::ui::state::DeckEvent;

use windows_sys::Win32::Foundation::{
    ERROR_ALREADY_EXISTS, GetLastError, HWND, LPARAM, LRESULT, WPARAM,
};
use windows_sys::Win32::Graphics::Gdi::InvalidateRect;
use windows_sys::Win32::System::Threading::CreateMutexW;
use windows_sys::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    DefWindowProcW, DestroyWindow, DispatchMessageW, GetMessageW, HTCLIENT, MSG, PostQuitMessage,
    SW_HIDE, SW_RESTORE, SW_SHOW, SW_SHOWNOACTIVATE, SetForegroundWindow, SetTimer, ShowWindow,
    TranslateMessage, WM_CLOSE, WM_DESTROY, WM_ERASEBKGND, WM_HOTKEY, WM_KEYDOWN, WM_LBUTTONDOWN,
    WM_LBUTTONUP, WM_MOUSEMOVE, WM_PAINT, WM_RBUTTONUP, WM_SETCURSOR, WM_SETTINGCHANGE,
    WM_SYSKEYDOWN, WM_TIMER,
};

thread_local! {
    static SHELL: RefCell<Option<DeckShell>> = const { RefCell::new(None) };
}

fn show_tray_menu(hwnd: HWND) {
    let Some((lang, enabled, muted, dic_on)) = SHELL.with(|c| {
        c.borrow().as_ref().map(|s| {
            (
                s.model.lang,
                s.model.control.enabled,
                s.model.control.muted,
                s.model.settings.dictate_state == DictateUiState::Running,
            )
        })
    }) else {
        return;
    };
    let cmd = track_tray_popup_menu(hwnd, lang, enabled, muted, dic_on);
    SHELL.with(|cell| {
        if let Some(sh) = cell.borrow_mut().as_mut() {
            sh.dispatch_tray_cmd(cmd);
        }
    });
}

fn handle_pointer_msg(hwnd: HWND, msg: u32, lparam: LPARAM) {
    let x = (lparam & 0xFFFF) as i16 as i32;
    let y = ((lparam >> 16) & 0xFFFF) as i16 as i32;
    SHELL.with(|c| {
        let mut cell = c.borrow_mut();
        let Some(sh) = cell.as_mut() else {
            return;
        };
        let s = sh.dpi as f32 / 96.0;
        let (lx, ly) = (x as f32 / s, y as f32 / s);
        match msg {
            WM_MOUSEMOVE => {
                if !sh.tracking_leave {
                    track_mouse_leave(hwnd);
                    sh.tracking_leave = true;
                }
                let hit = sh.hit_at(x, y);
                sh.dispatch(DeckEvent::Hover(hit, lx, ly));
            }
            WM_LBUTTONDOWN => {
                let hit = sh.hit_at(x, y);
                sh.dispatch(DeckEvent::PressDown(hit, lx, ly));
            }
            WM_LBUTTONUP => {
                let hit = sh.hit_at(x, y);
                if let Some(id) = hit
                    && sh.model.pressed_btn == Some(id)
                {
                    sh.dispatch(DeckEvent::Click(id, lx, ly));
                } else {
                    sh.dispatch(DeckEvent::PressUp);
                }
            }
            _ => {}
        }
    });
}

fn handle_hotkey_msg(id: i32) {
    SHELL.with(|c| {
        if let Some(sh) = c.borrow_mut().as_mut() {
            match id {
                HK_TOGGLE => sh.dispatch(DeckEvent::HotkeyToggleFilter),
                HK_MODE => sh.dispatch(DeckEvent::HotkeyCycleMode),
                HK_MUTE => sh.dispatch(DeckEvent::HotkeyToggleMute),
                HK_ATT => sh.dispatch(DeckEvent::HotkeyCycleAtt),
                HK_DICTATE => sh.dispatch(DeckEvent::HotkeyToggleDictate),
                _ => {}
            }
        }
    });
}

fn handle_tray_msg(hwnd: HWND, lparam: LPARAM) {
    let ev = (lparam & 0xFFFF) as u32;
    if ev == WM_LBUTTONUP {
        unsafe {
            ShowWindow(hwnd, SW_RESTORE);
            SetForegroundWindow(hwnd);
        }
    } else if ev == WM_RBUTTONUP {
        show_tray_menu(hwnd);
    }
}

fn handle_deck_destroy(hwnd: HWND) {
    unregister_deck_hotkeys(hwnd, HK_BASE);
    SHELL.with(|c| {
        if let Some(sh) = c.borrow_mut().as_mut() {
            sh.dictate.stop();
            sh.remove_tray();
            if !sh.hud_hwnd.is_null() {
                unsafe { DestroyWindow(sh.hud_hwnd) };
                sh.hud_hwnd = ptr::null_mut();
            }
        }
    });
    unsafe { PostQuitMessage(0) };
}

unsafe extern "system" fn deck_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_ERASEBKGND => 1,
        WM_MOUSEMOVE | WM_LBUTTONDOWN | WM_LBUTTONUP => {
            handle_pointer_msg(hwnd, msg, lparam);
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
        WM_SETCURSOR if (lparam & 0xFFFF) as u32 == HTCLIENT => {
            let hand = SHELL.with(|c| {
                c.borrow()
                    .as_ref()
                    .is_some_and(|s| s.model.hover_btn.is_some())
            });
            set_pointer_cursor(hand);
            1
        }
        WM_KEYDOWN | WM_SYSKEYDOWN => {
            SHELL.with(|c| {
                if let Some(sh) = c.borrow_mut().as_mut() {
                    sh.handle_key(wparam as u16);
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
            handle_hotkey_msg(wparam as i32);
            0
        }
        WM_TIMER if wparam == TIMER_POLL => {
            SHELL.with(|c| {
                if let Some(sh) = c.borrow_mut().as_mut() {
                    sh.on_timer();
                }
            });
            0
        }
        WM_PAINT => {
            SHELL.with(|c| {
                if let Some(sh) = c.borrow_mut().as_mut() {
                    sh.paint(hwnd);
                }
            });
            0
        }
        WM_TRAY => {
            handle_tray_msg(hwnd, lparam);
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
            unsafe { InvalidateRect(hwnd, ptr::null(), 0) };
            0
        }
        WM_CLOSE => {
            unsafe { ShowWindow(hwnd, SW_HIDE) };
            0
        }
        WM_DESTROY => {
            handle_deck_destroy(hwnd);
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
    if !args.iter().any(|a| a == "--allow-multi") {
        let mtx = wide("Local\\AudioGuardMicDeck_SingleInstance");
        unsafe {
            let _h = CreateMutexW(ptr::null(), 1, mtx.as_ptr());
            if GetLastError() == ERROR_ALREADY_EXISTS {
                let _ = signal_existing_window(DECK_CLASS, WM_WAKE_WINDOW);
                return;
            }
        }
    }

    let app_dir = default_app_dir();
    let ipc_dir = default_ipc_dir();
    let (model, dictate, control) = build_initial_model(&args, &app_dir, &ipc_dir);
    let app_icon = create_status_icon(model.palette().wave_cobalt);
    let mic_pref = model.settings.prefs.mic_device.clone();
    let is_demo = args.iter().any(|a| a.starts_with("--demo-"));

    unsafe {
        let (hwnd, hud_hwnd, dpi) = create_deck_windows(
            DECK_CLASS,
            HUD_CLASS,
            Some(deck_wnd_proc),
            Some(hud_wnd_proc),
            app_icon,
            &model,
        );
        let live_mic = (!is_demo)
            .then(|| LiveMicMonitor::start(app_dir.clone(), ipc_dir.clone(), control, mic_pref));
        let mut sh = DeckShell {
            model,
            ipc_dir,
            app_dir,
            hits: Vec::with_capacity(32),
            main_hwnd: hwnd,
            hud_hwnd,
            tray: TrayController::default(),
            app_icon,
            dpi,
            dib: RetainedDib::default(),
            fonts: FontCache::new(dpi),
            live_mic,
            dictate,
            actions: ActionChannel::default(),
            tracking_leave: false,
            reduced_motion: query_reduced_motion(),
            is_demo,
            demo_live: args.iter().any(|a| a == "--demo-live"),
            last_tick: Instant::now(),
            poll_count: 0,
        };
        sh.update_hud(false);
        sh.update_tray(true);
        register_deck_hotkeys(hwnd, HK_BASE, &sh.model.settings.prefs);
        SetTimer(hwnd, TIMER_POLL, 16, None);

        let show_muted = sh.model.control.muted;
        SHELL.with(|c| *c.borrow_mut() = Some(sh));
        if !args.iter().any(|a| a == "--minimized") {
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
