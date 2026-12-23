//! AudioGuardSetup v4 — thin Win32 frameless installer GUI over `ui`, `setup_core`, and `win_platform`.

#![windows_subsystem = "windows"]

use audioguard_vst::setup_core::{SetupArgs, run_pipeline};
use audioguard_vst::ui::color::{Palette, ThemePref};
use audioguard_vst::ui::deck_view::{TextAlign, scale_px};
use audioguard_vst::ui::i18n::setup_strings;
use audioguard_vst::ui::state::{SetupMotion, SetupSnapshot};
use audioguard_vst::ui::surface::{RectI, Surface};
use audioguard_vst::ui::svg::{self, Icon};
use audioguard_vst::ui::wave::{OrbMood, draw_aura_orb};
use audioguard_vst::win_platform::{
    apply_dwm_window_chrome, detect_os_lang, detect_os_light_theme, draw_gdi_text,
    query_reduced_motion, wide,
};

use std::cell::RefCell;
use std::path::PathBuf;
use std::process::Command;
use std::ptr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BeginPaint, BitBlt, CreateCompatibleDC, CreateDIBSection,
    DIB_RGB_COLORS, DeleteDC, DeleteObject, EndPaint, HDC, InvalidateRect, PAINTSTRUCT, SRCCOPY,
    SelectObject,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, GetDpiForWindow, SetProcessDpiAwarenessContext,
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{ReleaseCapture, VK_ESCAPE, VK_RETURN};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CS_DROPSHADOW, CS_HREDRAW, CS_VREDRAW, CreateWindowExW, DefWindowProcW, DestroyWindow,
    DispatchMessageW, GetClientRect, GetMessageW, GetSystemMetrics, IDC_ARROW, KillTimer,
    LoadCursorW, LoadIconW, MSG, MoveWindow, PostQuitMessage, RegisterClassExW, SM_CXSCREEN,
    SM_CYSCREEN, SW_MINIMIZE, SW_SHOW, SendMessageW, SetTimer, ShowWindow, TranslateMessage,
    WM_DESTROY, WM_ERASEBKGND, WM_KEYDOWN, WM_LBUTTONDOWN, WM_MOUSEMOVE, WM_NCLBUTTONDOWN,
    WM_PAINT, WM_SETTINGCHANGE, WM_TIMER, WNDCLASSEXW, WS_EX_APPWINDOW, WS_POPUP, WS_VISIBLE,
};

const LOGICAL_W: i32 = 464;
const LOGICAL_H: i32 = 296;
const TIMER_ID: usize = 1;
const HTCAPTION: usize = 2;

#[derive(Clone, Copy, PartialEq, Eq)]
enum SetupBtn {
    Lang,
    Theme,
    Min,
    CloseWin,
    ErrorClose,
    ErrorLog,
}

struct SetupShell {
    snapshot: Arc<Mutex<SetupSnapshot>>,
    motion: SetupMotion,
    log_path: PathBuf,
    started: Instant,
    last_tick: Instant,
    auto_close_at: Option<Instant>,
    reduced_motion: bool,
    hover: Option<SetupBtn>,
    dpi: u32,
}

thread_local! {
    static SHELL: RefCell<Option<SetupShell>> = const { RefCell::new(None) };
}

fn header_rects(w: i32, dpi: u32) -> (RectI, RectI, RectI, RectI) {
    let sc = |v: i32| scale_px(v, dpi);
    let top = sc(12);
    let bh = sc(26);
    let rpad = sc(12);
    let bw = sc(28);
    let close_r = RectI::new(w - rpad - bw, top, w - rpad, top + bh);
    let min_r = RectI::new(
        close_r.left - sc(4) - bw,
        top,
        close_r.left - sc(4),
        top + bh,
    );
    let theme_r = RectI::new(min_r.left - sc(8) - bw, top, min_r.left - sc(8), top + bh);
    let lang_r = RectI::new(
        theme_r.left - sc(4) - sc(32),
        top,
        theme_r.left - sc(4),
        top + bh,
    );
    (lang_r, theme_r, min_r, close_r)
}

fn error_rects(w: i32, h: i32, dpi: u32, has_log: bool) -> (RectI, Option<RectI>) {
    let sc = |v: i32| scale_px(v, dpi);
    let bh = sc(34);
    let by = h - sc(48);
    if has_log {
        let gap = sc(10);
        let lw = sc(108);
        let cw = sc(96);
        let x0 = (w - (lw + gap + cw)) / 2;
        let log_r = RectI::new(x0, by, x0 + lw, by + bh);
        let close_r = RectI::new(log_r.right + gap, by, log_r.right + gap + cw, by + bh);
        (close_r, Some(log_r))
    } else {
        let cw = sc(108);
        let x0 = (w - cw) / 2;
        (RectI::new(x0, by, x0 + cw, by + bh), None)
    }
}

fn hit_test(x: i32, y: i32, w: i32, h: i32, dpi: u32, snap: &SetupSnapshot) -> Option<SetupBtn> {
    let (lang_r, theme_r, min_r, close_r) = header_rects(w, dpi);
    if close_r.contains(x, y) {
        return Some(SetupBtn::CloseWin);
    }
    if min_r.contains(x, y) {
        return Some(SetupBtn::Min);
    }
    if theme_r.contains(x, y) {
        return Some(SetupBtn::Theme);
    }
    if lang_r.contains(x, y) {
        return Some(SetupBtn::Lang);
    }
    if snap.is_failed() {
        let (ec, el) = error_rects(w, h, dpi, snap.has_log);
        if ec.contains(x, y) {
            return Some(SetupBtn::ErrorClose);
        }
        if let Some(lr) = el
            && lr.contains(x, y)
        {
            return Some(SetupBtn::ErrorLog);
        }
    }
    None
}

fn paint_setup(sh: &SetupShell, hdc: HDC, px: &mut [u32], w: i32, h: i32) {
    let dpi = sh.dpi;
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let snap = sh.snapshot.lock().map(|g| g.clone()).unwrap_or_default();
    let pal = Palette::blended(sh.motion.theme_blend.value);
    let strs = setup_strings(sh.motion.lang);

    let mut surf = Surface { w, h, px };
    surf.clear(pal.bg_canvas, 0xFF);

    let (lang_r, theme_r, min_r, close_r) = header_rects(w, dpi);
    for (btn, rect, is_close) in [
        (SetupBtn::Lang, lang_r, false),
        (SetupBtn::Theme, theme_r, false),
        (SetupBtn::Min, min_r, false),
        (SetupBtn::CloseWin, close_r, true),
    ] {
        let hov = sh.hover == Some(btn);
        if hov {
            let bg = if is_close {
                pal.danger_soft
            } else {
                pal.bg_hover
            };
            surf.round_rect(rect, 7.0 * s, Some((bg, 1.0)), None);
        } else if matches!(btn, SetupBtn::Lang | SetupBtn::Theme) {
            surf.round_rect(
                rect,
                7.0 * s,
                Some((pal.bg_track, 0.65)),
                Some((pal.border_subtle, 1.0 * s, 0.65)),
            );
        }
    }

    let ic_col = |b: SetupBtn, danger: bool| {
        if sh.hover == Some(b) {
            if danger {
                pal.danger_ink
            } else {
                pal.ink_primary
            }
        } else {
            pal.ink_secondary
        }
    };
    let theme_ic = if sh.motion.is_light() {
        Icon::Moon
    } else {
        Icon::Sun
    };
    svg::draw_icon(
        &mut surf,
        theme_ic,
        (theme_r.left + theme_r.right) as f32 * 0.5,
        (theme_r.top + theme_r.bottom) as f32 * 0.5,
        13.5 * s,
        1.65 * s,
        ic_col(SetupBtn::Theme, false),
        0.94,
    );
    svg::draw_icon(
        &mut surf,
        Icon::Minus,
        (min_r.left + min_r.right) as f32 * 0.5,
        (min_r.top + min_r.bottom) as f32 * 0.5,
        13.5 * s,
        1.7 * s,
        ic_col(SetupBtn::Min, false),
        0.92,
    );
    svg::draw_icon(
        &mut surf,
        Icon::X,
        (close_r.left + close_r.right) as f32 * 0.5,
        (close_r.top + close_r.bottom) as f32 * 0.5,
        13.5 * s,
        1.7 * s,
        ic_col(SetupBtn::CloseWin, true),
        0.92,
    );

    let dot_col = if snap.is_failed() {
        pal.danger_accent
    } else if snap.is_finished() {
        pal.ok_accent
    } else {
        pal.wave_cobalt
    };
    surf.fill_circle(sc(20) as f32, sc(25) as f32, 3.4 * s, dot_col, 0.94);

    let (mood, glyph) = if snap.is_failed() {
        (OrbMood::Error, Icon::X)
    } else if snap.is_finished() {
        (OrbMood::Success, Icon::Check)
    } else {
        (OrbMood::Acoustic, Icon::Mic)
    };
    draw_aura_orb(
        &mut surf,
        w as f32 * 0.5,
        sc(90) as f32,
        40.0 * s,
        s,
        sh.motion.orb_phase,
        0.55,
        mood,
        Some(glyph),
        &pal,
    );

    let bar_x = sc(46);
    let bar_w = w - bar_x * 2;
    let bar_y = sc(208);
    let bar_h = sc(6).max(4);
    if !snap.is_failed() {
        let track_r = RectI::new(bar_x, bar_y, bar_x + bar_w, bar_y + bar_h);
        surf.round_rect(track_r, bar_h as f32 * 0.5, Some((pal.bg_track, 1.0)), None);
        let fill_col = if snap.is_finished() {
            pal.ok_accent
        } else {
            pal.wave_cobalt
        };
        if snap.is_finished() {
            surf.round_rect(track_r, bar_h as f32 * 0.5, Some((fill_col, 1.0)), None);
        } else if snap.target_pct.is_some() {
            let pct = (sh.motion.progress_spring.value / 100.0).clamp(0.0, 1.0);
            let fw = ((bar_w as f32) * pct).round() as i32;
            if fw >= bar_h {
                surf.round_rect(
                    RectI::new(bar_x, bar_y, bar_x + fw.min(bar_w), bar_y + bar_h),
                    bar_h as f32 * 0.5,
                    Some((fill_col, 1.0)),
                    None,
                );
            }
        } else {
            let t = (sh.started.elapsed().as_secs_f32() * 0.85).fract();
            let sw = (bar_w as f32 * 0.30).round() as i32;
            let travel = bar_w + sw;
            let x0 = (bar_x - sw + (t * travel as f32) as i32).max(bar_x);
            let x1 = (bar_x - sw + (t * travel as f32) as i32 + sw).min(bar_x + bar_w);
            if x1 > x0 + 2 {
                surf.round_rect(
                    RectI::new(x0, bar_y, x1, bar_y + bar_h),
                    bar_h as f32 * 0.5,
                    Some((fill_col, 1.0)),
                    None,
                );
            }
        }
    } else {
        let (ec, el) = error_rects(w, h, dpi, snap.has_log);
        if let Some(lr) = el {
            let bg = if sh.hover == Some(SetupBtn::ErrorLog) {
                pal.bg_hover
            } else {
                pal.bg_surface
            };
            surf.elevated_pill(
                lr,
                9.0 * s,
                bg,
                Some((pal.border_strong, 0.9)),
                &pal,
                5.0 * s,
                s,
            );
        }
        let cbg = if sh.hover == Some(SetupBtn::ErrorClose) {
            pal.bg_hover
        } else {
            pal.bg_surface
        };
        surf.elevated_pill(
            ec,
            9.0 * s,
            cbg,
            Some((pal.border_strong, 0.95)),
            &pal,
            5.0 * s,
            s,
        );
    }

    surf.draw_ripples(&sh.motion.ripples, s, pal.wave_cobalt);

    let title = snap.localized_title(sh.motion.lang);
    let sub = snap.localized_subtitle(sh.motion.lang);
    draw_gdi_text(
        hdc,
        strs.brand,
        RectI::new(sc(30), sc(12), sc(240), sc(38)),
        sc(12),
        500,
        "Segoe UI Variable Text",
        pal.ink_muted,
        TextAlign::Left,
        false,
    );
    draw_gdi_text(
        hdc,
        sh.motion.lang.code(),
        lang_r,
        sc(11),
        600,
        "Segoe UI Variable Text",
        ic_col(SetupBtn::Lang, false),
        TextAlign::Center,
        false,
    );
    draw_gdi_text(
        hdc,
        title,
        RectI::new(
            sc(24),
            if snap.is_failed() { sc(146) } else { sc(152) },
            w - sc(24),
            if snap.is_failed() { sc(182) } else { sc(190) },
        ),
        sc(20),
        600,
        "Segoe UI Variable Display",
        if snap.is_failed() {
            pal.danger_ink
        } else {
            pal.ink_primary
        },
        TextAlign::Center,
        false,
    );
    if !sub.is_empty() {
        draw_gdi_text(
            hdc,
            sub,
            RectI::new(
                sc(34),
                if snap.is_failed() { sc(188) } else { sc(228) },
                w - sc(34),
                if snap.is_failed() {
                    h - sc(56)
                } else {
                    h - sc(16)
                },
            ),
            sc(12),
            400,
            "Segoe UI Variable Text",
            pal.ink_secondary,
            TextAlign::Center,
            true,
        );
    }
    if snap.is_failed() {
        let (ec, el) = error_rects(w, h, dpi, snap.has_log);
        if let Some(lr) = el {
            draw_gdi_text(
                hdc,
                strs.btn_open_log,
                lr,
                sc(12),
                600,
                "Segoe UI Variable Text",
                pal.ink_secondary,
                TextAlign::Center,
                false,
            );
        }
        draw_gdi_text(
            hdc,
            strs.btn_close,
            ec,
            sc(12),
            600,
            "Segoe UI Variable Text",
            pal.ink_primary,
            TextAlign::Center,
            false,
        );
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
                    let snap = sh.snapshot.lock().map(|g| g.clone()).unwrap_or_default();
                    let h = hit_test(x, y, rc.right - rc.left, rc.bottom - rc.top, sh.dpi, &snap);
                    if h != sh.hover {
                        sh.hover = h;
                        unsafe { InvalidateRect(hwnd, ptr::null(), 0) };
                    }
                }
            });
            0
        }
        WM_KEYDOWN => {
            let vk = wparam as u16;
            if vk == VK_ESCAPE || vk == VK_RETURN {
                let can_close = SHELL.with(|c| {
                    c.borrow()
                        .as_ref()
                        .and_then(|s| {
                            s.snapshot
                                .lock()
                                .ok()
                                .map(|g| g.is_failed() || g.is_finished())
                        })
                        .unwrap_or(false)
                });
                if can_close {
                    unsafe { DestroyWindow(hwnd) };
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
            let mut act: Option<(SetupBtn, PathBuf)> = None;
            SHELL.with(|c| {
                if let Some(sh) = c.borrow_mut().as_mut() {
                    let snap = sh.snapshot.lock().map(|g| g.clone()).unwrap_or_default();
                    if let Some(btn) =
                        hit_test(x, y, rc.right - rc.left, rc.bottom - rc.top, sh.dpi, &snap)
                    {
                        let sc = sh.dpi as f32 / 96.0;
                        sh.motion.ripples.emit(x as f32 / sc, y as f32 / sc, 36.0);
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
                            _ => act = Some((btn, sh.log_path.clone())),
                        }
                    } else {
                        unsafe {
                            ReleaseCapture();
                            SendMessageW(hwnd, WM_NCLBUTTONDOWN, HTCAPTION, 0);
                        }
                    }
                }
            });
            if let Some((btn, lp)) = act {
                match btn {
                    SetupBtn::CloseWin | SetupBtn::ErrorClose => {
                        unsafe { DestroyWindow(hwnd) };
                    }
                    SetupBtn::Min => {
                        unsafe { ShowWindow(hwnd, SW_MINIMIZE) };
                    }
                    SetupBtn::ErrorLog => {
                        let _ = Command::new("notepad.exe").arg(lp).spawn();
                    }
                    _ => {}
                }
            }
            0
        }
        WM_TIMER => {
            if wparam == TIMER_ID {
                let mut should_close = false;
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
                        if snap.is_finished() {
                            let close_at = *sh
                                .auto_close_at
                                .get_or_insert_with(|| Instant::now() + Duration::from_millis(850));
                            if Instant::now() >= close_at {
                                should_close = true;
                            }
                        }
                    }
                });
                if should_close {
                    unsafe { DestroyWindow(hwnd) };
                } else {
                    unsafe { InvalidateRect(hwnd, ptr::null(), 0) };
                }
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
                if let Some(sh) = c.borrow().as_ref() {
                    let bmi = BITMAPINFO {
                        bmiHeader: BITMAPINFOHEADER {
                            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                            biWidth: cw,
                            biHeight: -ch,
                            biPlanes: 1,
                            biBitCount: 32,
                            biCompression: BI_RGB,
                            biSizeImage: 0,
                            biXPelsPerMeter: 0,
                            biYPelsPerMeter: 0,
                            biClrUsed: 0,
                            biClrImportant: 0,
                        },
                        bmiColors: [unsafe { std::mem::zeroed() }],
                    };
                    let mut bits: *mut std::ffi::c_void = ptr::null_mut();
                    unsafe {
                        let mem = CreateCompatibleDC(hdc);
                        let bmp = CreateDIBSection(
                            hdc,
                            &bmi,
                            DIB_RGB_COLORS,
                            &mut bits,
                            ptr::null_mut(),
                            0,
                        );
                        if !bmp.is_null() && !bits.is_null() {
                            let old = SelectObject(mem, bmp);
                            let px = std::slice::from_raw_parts_mut(
                                bits as *mut u32,
                                (cw * ch) as usize,
                            );
                            paint_setup(sh, mem, px, cw, ch);
                            BitBlt(hdc, 0, 0, cw, ch, mem, 0, 0, SRCCOPY);
                            SelectObject(mem, old);
                            DeleteObject(bmp);
                        }
                        DeleteDC(mem);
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
    let hinst = unsafe { GetModuleHandleW(ptr::null()) };
    let cls_w = wide("AudioGuardSetupWindowClass");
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

    let lang = args.lang_override.unwrap_or_else(detect_os_lang);
    let theme_pref = args.theme_override.unwrap_or(ThemePref::Auto);
    let os_light = detect_os_light_theme();
    let preview_active = args.preview_mode.is_some();
    let log_path = args.resolved_install_dir().join("setup.log");

    let snapshot = Arc::new(Mutex::new(SetupSnapshot::default()));
    let worker_snap = Arc::clone(&snapshot);
    let worker_args = args.clone();
    std::thread::spawn(move || {
        if let Err(err) = run_pipeline(&worker_args, Arc::clone(&worker_snap))
            && let Ok(mut g) = worker_snap.lock()
        {
            g.fail(err, true);
        }
    });

    let hwnd = unsafe {
        CreateWindowExW(
            WS_EX_APPWINDOW,
            cls_w.as_ptr(),
            title_w.as_ptr(),
            WS_POPUP | WS_VISIBLE,
            0,
            0,
            LOGICAL_W,
            LOGICAL_H,
            ptr::null_mut(),
            ptr::null_mut(),
            hinst,
            ptr::null(),
        )
    };
    if hwnd.is_null() {
        return;
    }

    let dpi = unsafe { GetDpiForWindow(hwnd) }.max(96);
    let pw = scale_px(LOGICAL_W, dpi);
    let ph = scale_px(LOGICAL_H, dpi);
    let sw = unsafe { GetSystemMetrics(SM_CXSCREEN) };
    let sh = unsafe { GetSystemMetrics(SM_CYSCREEN) };
    let motion = SetupMotion::new(
        lang,
        theme_pref,
        os_light,
        if preview_active { 64.0 } else { 0.0 },
    );
    let pal = Palette::blended(motion.theme_blend.value);
    apply_dwm_window_chrome(hwnd, &pal, motion.is_light(), false);
    unsafe { MoveWindow(hwnd, (sw - pw) / 2, (sh - ph) / 2, pw, ph, 1) };

    let shell = SetupShell {
        snapshot,
        motion,
        log_path,
        started: Instant::now(),
        last_tick: Instant::now(),
        auto_close_at: preview_active.then(|| Instant::now() + Duration::from_secs(3600)),
        reduced_motion: query_reduced_motion(),
        hover: None,
        dpi,
    };
    SHELL.with(|c| *c.borrow_mut() = Some(shell));

    unsafe {
        SetTimer(hwnd, TIMER_ID, 16, None);
        ShowWindow(hwnd, SW_SHOW);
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
        match run_pipeline(&args, snap) {
            Ok(()) => std::process::exit(0),
            Err(err) => {
                eprintln!("AudioGuardSetup error: {err}");
                std::process::exit(1);
            }
        }
    }
    run_gui(args);
}
