//! AudioGuardSetup v6 — thin Win32 frameless installer & Maintenance Hub shell over
//! pure deterministic `ui::setup_view`, `setup_core`, and `win_platform`.

#![windows_subsystem = "windows"]

use audioguard_vst::setup_core::{
    SetupArgs, detect_installed_lifecycle, launch_or_wake_deck, run_pipeline,
};
use audioguard_vst::ui::color::{Palette, ThemePref};
use audioguard_vst::ui::deck_view::scale_px;
use audioguard_vst::ui::setup_state::{SetupMotion, SetupPhase, SetupSnapshot};
use audioguard_vst::ui::setup_view::{
    SETUP_LOGICAL_H, SETUP_LOGICAL_W, SetupBtn, hit_test_setup, paint_setup_surface,
};
use audioguard_vst::ui::surface::Surface;
use audioguard_vst::win_platform::{
    FontCache, GdiTextSink, RetainedDib, WM_MOUSELEAVE, WM_WAKE_WINDOW, apply_dwm_window_chrome,
    detect_os_lang, detect_os_light_theme, query_reduced_motion, set_pointer_cursor,
    signal_existing_window, track_mouse_leave, wake_window_to_front, wide,
};

use std::cell::RefCell;
use std::path::PathBuf;
use std::process::Command;
use std::ptr;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use windows_sys::Win32::Foundation::{
    ERROR_ALREADY_EXISTS, GetLastError, HWND, LPARAM, LRESULT, RECT, WPARAM,
};
use windows_sys::Win32::Graphics::Gdi::{
    BeginPaint, BitBlt, EndPaint, InvalidateRect, PAINTSTRUCT, SRCCOPY,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::Threading::CreateMutexW;
use windows_sys::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, GetDpiForWindow, SetProcessDpiAwarenessContext,
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{ReleaseCapture, VK_ESCAPE, VK_RETURN};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CS_DROPSHADOW, CS_HREDRAW, CS_VREDRAW, CreateWindowExW, DefWindowProcW, DestroyWindow,
    DispatchMessageW, GetClientRect, GetMessageW, GetSystemMetrics, HTCLIENT, IDC_ARROW, KillTimer,
    LoadCursorW, LoadIconW, MSG, MoveWindow, PostQuitMessage, RegisterClassExW, SM_CXSCREEN,
    SM_CYSCREEN, SW_MINIMIZE, SendMessageW, SetTimer, ShowWindow, TranslateMessage, WM_DESTROY,
    WM_ERASEBKGND, WM_KEYDOWN, WM_LBUTTONDOWN, WM_MOUSEMOVE, WM_NCLBUTTONDOWN, WM_PAINT,
    WM_SETCURSOR, WM_SETTINGCHANGE, WM_TIMER, WNDCLASSEXW, WS_EX_APPWINDOW, WS_POPUP, WS_VISIBLE,
};

const SETUP_CLASS: &str = "AudioGuardSetupWindowClass";
const TIMER_ID: usize = 1;
const HTCAPTION: usize = 2;

struct SetupShell {
    args: SetupArgs,
    app_dir: PathBuf,
    log_path: PathBuf,
    snapshot: Arc<Mutex<SetupSnapshot>>,
    motion: SetupMotion,
    last_tick: Instant,
    last_uninstall: bool,
    reduced_motion: bool,
    hover: Option<SetupBtn>,
    dpi: u32,
    dib: RetainedDib,
    fonts: FontCache,
}

thread_local! {
    static SHELL: RefCell<Option<SetupShell>> = const { RefCell::new(None) };
}

fn spawn_pipeline_worker(args: SetupArgs, snap: Arc<Mutex<SetupSnapshot>>, log_path: PathBuf) {
    let _ = std::thread::Builder::new()
        .name("ag-setup-worker".into())
        .spawn(move || {
            if let Err(err) = run_pipeline(&args, Arc::clone(&snap))
                && let Ok(mut g) = snap.lock()
            {
                g.fail(err, log_path.is_file());
            }
        });
}

fn handle_action_click(hwnd: HWND, btn: SetupBtn) {
    let mut launch_dir: Option<PathBuf> = None;
    let mut open_log: Option<PathBuf> = None;
    let mut close_win = false;
    let mut min_win = false;

    SHELL.with(|c| {
        if let Some(sh) = c.borrow_mut().as_mut() {
            match btn {
                SetupBtn::Lang => {
                    sh.motion.lang = sh.motion.lang.toggle();
                    unsafe { InvalidateRect(hwnd, ptr::null(), 0) };
                }
                SetupBtn::Theme => {
                    sh.motion.toggle_theme();
                    let tgt = if sh.motion.is_light() { 1.0 } else { 0.0 };
                    apply_dwm_window_chrome(
                        hwnd,
                        &Palette::blended(tgt),
                        sh.motion.is_light(),
                        false,
                    );
                    unsafe { InvalidateRect(hwnd, ptr::null(), 0) };
                }
                SetupBtn::Min => min_win = true,
                SetupBtn::CloseWin | SetupBtn::ReadyClose | SetupBtn::ErrorClose => {
                    close_win = true;
                }
                SetupBtn::ErrorLog => open_log = Some(sh.log_path.clone()),
                SetupBtn::MaintLaunch | SetupBtn::ReadyLaunch => {
                    launch_dir = Some(sh.app_dir.clone());
                    close_win = true;
                }
                SetupBtn::MaintRepair => {
                    sh.last_uninstall = false;
                    if let Ok(mut g) = sh.snapshot.lock() {
                        g.begin_action(SetupPhase::Preparing);
                    }
                    let mut next = sh.args.clone();
                    next.uninstall = false;
                    next.maintenance = false;
                    next.force_install = true;
                    next.preview_mode = None;
                    spawn_pipeline_worker(next, Arc::clone(&sh.snapshot), sh.log_path.clone());
                    unsafe { InvalidateRect(hwnd, ptr::null(), 0) };
                }
                SetupBtn::MaintUninstall => {
                    sh.last_uninstall = true;
                    if let Ok(mut g) = sh.snapshot.lock() {
                        g.begin_action(SetupPhase::Removing);
                    }
                    let mut next = sh.args.clone();
                    next.uninstall = true;
                    next.maintenance = false;
                    next.preview_mode = None;
                    spawn_pipeline_worker(next, Arc::clone(&sh.snapshot), sh.log_path.clone());
                    unsafe { InvalidateRect(hwnd, ptr::null(), 0) };
                }
                SetupBtn::Retry => {
                    let phase = if sh.last_uninstall {
                        SetupPhase::Removing
                    } else {
                        SetupPhase::Preparing
                    };
                    if let Ok(mut g) = sh.snapshot.lock() {
                        g.begin_action(phase);
                    }
                    let mut next = sh.args.clone();
                    next.uninstall = sh.last_uninstall;
                    next.maintenance = false;
                    next.force_install = !sh.last_uninstall;
                    next.preview_mode = None;
                    spawn_pipeline_worker(next, Arc::clone(&sh.snapshot), sh.log_path.clone());
                    unsafe { InvalidateRect(hwnd, ptr::null(), 0) };
                }
            }
        }
    });

    if let Some(dir) = launch_dir {
        let _ = launch_or_wake_deck(&dir, false);
    }
    if let Some(lp) = open_log {
        let _ = Command::new("notepad.exe").arg(lp).spawn();
    }
    if min_win {
        unsafe { ShowWindow(hwnd, SW_MINIMIZE) };
    }
    if close_win {
        unsafe { DestroyWindow(hwnd) };
    }
}

unsafe extern "system" fn setup_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_ERASEBKGND => 1,
        WM_WAKE_WINDOW => {
            wake_window_to_front(hwnd);
            unsafe { InvalidateRect(hwnd, ptr::null(), 0) };
            0
        }
        WM_MOUSEMOVE => {
            let x = (lparam & 0xFFFF) as i16 as i32;
            let y = ((lparam >> 16) & 0xFFFF) as i16 as i32;
            let mut rc = RECT {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            };
            unsafe { GetClientRect(hwnd, &mut rc) };
            SHELL.with(|c| {
                if let Some(sh) = c.borrow_mut().as_mut() {
                    track_mouse_leave(hwnd);
                    let snap = sh.snapshot.lock().map(|g| g.clone()).unwrap_or_default();
                    let h =
                        hit_test_setup(x, y, rc.right - rc.left, rc.bottom - rc.top, sh.dpi, &snap);
                    if h != sh.hover {
                        sh.hover = h;
                        unsafe { InvalidateRect(hwnd, ptr::null(), 0) };
                    }
                }
            });
            0
        }
        WM_MOUSELEAVE => {
            SHELL.with(|c| {
                if let Some(sh) = c.borrow_mut().as_mut()
                    && sh.hover.is_some()
                {
                    sh.hover = None;
                    unsafe { InvalidateRect(hwnd, ptr::null(), 0) };
                }
            });
            0
        }
        WM_SETCURSOR => {
            if (lparam & 0xFFFF) as u32 == HTCLIENT {
                let hand = SHELL.with(|c| c.borrow().as_ref().is_some_and(|s| s.hover.is_some()));
                set_pointer_cursor(hand);
                return 1;
            }
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
        WM_KEYDOWN => {
            let vk = wparam as u16;
            if vk == VK_ESCAPE {
                let can_close = SHELL.with(|c| {
                    c.borrow()
                        .as_ref()
                        .and_then(|s| s.snapshot.lock().ok().map(|g| !g.is_busy()))
                        .unwrap_or(false)
                });
                if can_close {
                    unsafe { DestroyWindow(hwnd) };
                }
            } else if vk == VK_RETURN {
                let default_btn = SHELL.with(|c| {
                    c.borrow().as_ref().and_then(|s| {
                        s.snapshot.lock().ok().and_then(|g| {
                            if g.is_maintenance() {
                                Some(if g.lifecycle.models_ready {
                                    SetupBtn::MaintLaunch
                                } else {
                                    SetupBtn::MaintRepair
                                })
                            } else if g.is_ready() {
                                Some(SetupBtn::ReadyLaunch)
                            } else if g.is_finished() {
                                Some(SetupBtn::ReadyClose)
                            } else if g.is_failed() {
                                Some(SetupBtn::Retry)
                            } else {
                                None
                            }
                        })
                    })
                });
                if let Some(btn) = default_btn {
                    handle_action_click(hwnd, btn);
                }
            }
            0
        }
        WM_SETTINGCHANGE => {
            let os_light = detect_os_light_theme();
            SHELL.with(|c| {
                if let Some(sh) = c.borrow_mut().as_mut() {
                    sh.reduced_motion = query_reduced_motion();
                    sh.motion.os_light = os_light;
                    let target = if sh.motion.is_light() { 1.0 } else { 0.0 };
                    sh.motion.theme_blend.set_target(target);
                    apply_dwm_window_chrome(
                        hwnd,
                        &Palette::blended(target),
                        sh.motion.is_light(),
                        false,
                    );
                    unsafe { InvalidateRect(hwnd, ptr::null(), 0) };
                }
            });
            0
        }
        WM_LBUTTONDOWN => {
            let x = (lparam & 0xFFFF) as i16 as i32;
            let y = ((lparam >> 16) & 0xFFFF) as i16 as i32;
            let mut rc = RECT {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            };
            unsafe { GetClientRect(hwnd, &mut rc) };
            let clicked = SHELL.with(|c| {
                let mut cell = c.borrow_mut();
                let sh = cell.as_mut()?;
                let snap = sh.snapshot.lock().map(|g| g.clone()).unwrap_or_default();
                let btn =
                    hit_test_setup(x, y, rc.right - rc.left, rc.bottom - rc.top, sh.dpi, &snap);
                if btn.is_some() {
                    let sc = sh.dpi as f32 / 96.0;
                    sh.motion.ripples.emit(x as f32 / sc, y as f32 / sc, 36.0);
                }
                btn
            });
            if let Some(btn) = clicked {
                handle_action_click(hwnd, btn);
            } else {
                unsafe {
                    ReleaseCapture();
                    SendMessageW(hwnd, WM_NCLBUTTONDOWN, HTCAPTION, 0);
                }
            }
            0
        }
        WM_TIMER => {
            if wparam == TIMER_ID {
                SHELL.with(|c| {
                    if let Some(sh) = c.borrow_mut().as_mut() {
                        let now = Instant::now();
                        let dt = now
                            .duration_since(sh.last_tick)
                            .as_secs_f32()
                            .clamp(0.004, 0.08);
                        sh.last_tick = now;
                        let snap = sh.snapshot.lock().map(|g| g.clone()).unwrap_or_default();
                        sh.motion.step(dt, &snap, sh.reduced_motion);
                    }
                });
                unsafe { InvalidateRect(hwnd, ptr::null(), 0) };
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
                        let snap = sh.snapshot.lock().map(|g| g.clone()).unwrap_or_default();
                        let mem_dc = sh.dib.dc;
                        if let Some(px) = sh.dib.pixels_mut() {
                            let mut surf = Surface { w: cw, h: ch, px };
                            let mut sink = GdiTextSink {
                                hdc: mem_dc,
                                fonts: &sh.fonts,
                            };
                            paint_setup_surface(
                                &snap, &sh.motion, sh.hover, &mut surf, &mut sink, sh.dpi,
                            );
                            unsafe { BitBlt(hdc, 0, 0, cw, ch, mem_dc, 0, 0, SRCCOPY) };
                        }
                    }
                }
            });
            unsafe { EndPaint(hwnd, &ps) };
            0
        }
        WM_DESTROY => {
            unsafe {
                KillTimer(hwnd, TIMER_ID);
                PostQuitMessage(0);
            }
            0
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

fn run_gui(args: SetupArgs) {
    unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
    if args.preview_mode.is_none() {
        let mtx = wide("Local\\AudioGuardSetup_SingleInstance");
        unsafe {
            let _h = CreateMutexW(ptr::null(), 1, mtx.as_ptr());
            if GetLastError() == ERROR_ALREADY_EXISTS {
                let _ = signal_existing_window(SETUP_CLASS, WM_WAKE_WINDOW);
                return;
            }
        }
    }

    let hinst = unsafe { GetModuleHandleW(ptr::null()) };
    let cls_w = wide(SETUP_CLASS);
    let title_w = wide("AudioGuard Setup");
    let hicon = unsafe { LoadIconW(hinst, ptr::without_provenance::<u16>(1)) };

    let wc = WNDCLASSEXW {
        cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
        style: CS_HREDRAW | CS_VREDRAW | CS_DROPSHADOW,
        lpfnWndProc: Some(setup_wnd_proc),
        cbClsExtra: 0,
        cbWndExtra: 0,
        hInstance: hinst,
        hIcon: hicon,
        hCursor: unsafe { LoadCursorW(ptr::null_mut(), IDC_ARROW) },
        hbrBackground: ptr::null_mut(),
        lpszMenuName: ptr::null(),
        lpszClassName: cls_w.as_ptr(),
        hIconSm: hicon,
    };
    unsafe { RegisterClassExW(&wc) };

    let hwnd = unsafe {
        CreateWindowExW(
            WS_EX_APPWINDOW,
            cls_w.as_ptr(),
            title_w.as_ptr(),
            WS_POPUP | WS_VISIBLE,
            200,
            200,
            SETUP_LOGICAL_W,
            SETUP_LOGICAL_H,
            ptr::null_mut(),
            ptr::null_mut(),
            hinst,
            ptr::null(),
        )
    };
    let dpi = unsafe { GetDpiForWindow(hwnd) }.max(96);
    let win_w = scale_px(SETUP_LOGICAL_W, dpi);
    let win_h = scale_px(SETUP_LOGICAL_H, dpi);
    let sx = unsafe { GetSystemMetrics(SM_CXSCREEN) };
    let sy = unsafe { GetSystemMetrics(SM_CYSCREEN) };
    unsafe { MoveWindow(hwnd, (sx - win_w) / 2, (sy - win_h) / 2, win_w, win_h, 1) };

    let lang = args.lang_override.unwrap_or_else(detect_os_lang);
    let theme_pref = args.theme_override.unwrap_or(ThemePref::Auto);
    let os_light = detect_os_light_theme();
    let app_dir = args.resolved_install_dir();
    let log_path = app_dir.join("setup.log");

    let lifecycle = detect_installed_lifecycle(&app_dir);
    let open_maintenance = args.preview_mode.is_none()
        && !args.uninstall
        && !args.force_install
        && !args.msi_finish
        && (args.maintenance || lifecycle.is_installed);

    let init_snap = if open_maintenance {
        SetupSnapshot::maintenance(lifecycle)
    } else if args.uninstall {
        let mut s = SetupSnapshot::default();
        s.begin_action(SetupPhase::Removing);
        s
    } else {
        SetupSnapshot::default()
    };

    let init_pct = if open_maintenance { 100.0 } else { 0.0 };
    let motion = SetupMotion::new(lang, theme_pref, os_light, init_pct);
    apply_dwm_window_chrome(
        hwnd,
        &Palette::blended(if motion.is_light() { 1.0 } else { 0.0 }),
        motion.is_light(),
        false,
    );

    let snapshot = Arc::new(Mutex::new(init_snap));
    let worker_snap = Arc::clone(&snapshot);
    let worker_args = args.clone();
    let worker_log = log_path.clone();

    let shell = SetupShell {
        args,
        app_dir,
        log_path,
        snapshot,
        motion,
        last_tick: Instant::now(),
        last_uninstall: worker_args.uninstall,
        reduced_motion: query_reduced_motion(),
        hover: None,
        dpi,
        dib: RetainedDib::default(),
        fonts: FontCache::new(dpi),
    };
    SHELL.with(|c| *c.borrow_mut() = Some(shell));

    if !open_maintenance {
        spawn_pipeline_worker(worker_args, worker_snap, worker_log);
    }

    unsafe {
        SetTimer(hwnd, TIMER_ID, 24, None);
        wake_window_to_front(hwnd);
        let mut msg: MSG = std::mem::zeroed();
        while GetMessageW(&mut msg, ptr::null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

fn main() {
    let args = SetupArgs::parse();
    if args.silent {
        let snap = Arc::new(Mutex::new(SetupSnapshot::default()));
        if run_pipeline(&args, snap).is_err() {
            std::process::exit(1);
        }
        return;
    }
    run_gui(args);
}
