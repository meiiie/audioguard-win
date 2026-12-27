//! Native Win32 translucent floating live-caption HUD (`WS_EX_NOACTIVATE`).
//!
//! Zero external crates beyond `windows-sys` already in `Cargo.toml`.
//! Guarantees zero focus stealing (`WS_EX_NOACTIVATE | WS_EX_TOPMOST | WS_EX_TOOLWINDOW` +
//! `ShowWindow(SW_SHOWNOACTIVATE)` + `WM_MOUSEACTIVATE => MA_NOACTIVATE`) so Zalo, Facebook,
//! Word, and browsers keep uninterrupted keyboard focus while streaming text appears live.

use std::{
    ptr::null_mut,
    sync::{
        Arc, Mutex,
        atomic::{AtomicIsize, Ordering},
    },
    thread::{self, JoinHandle},
};
use windows_sys::{
    Win32::{
        Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM},
        Graphics::Gdi::*,
        System::LibraryLoader::GetModuleHandleW,
        UI::WindowsAndMessaging::*,
    },
    core::w,
};

const WM_OVERLAY_UPDATE: u32 = WM_APP + 41;
const WM_OVERLAY_CLOSE: u32 = WM_APP + 42;
const HUD_W: i32 = 760;
const HUD_H: i32 = 82;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum HudTone {
    Hidden,
    Listening,
    HandsFree,
    Decoding,
    Committed,
}

#[derive(Clone)]
struct HudState {
    tone: HudTone,
    status: String,
    caption: String,
    level: f32,
}

impl Default for HudState {
    fn default() -> Self {
        Self {
            tone: HudTone::Hidden,
            status: String::new(),
            caption: String::new(),
            level: 0.0,
        }
    }
}

static SHARED: Mutex<Option<Arc<Mutex<HudState>>>> = Mutex::new(None);

fn rgb(r: u8, g: u8, b: u8) -> u32 {
    u32::from(r) | (u32::from(g) << 8) | (u32::from(b) << 16)
}

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// SAFETY: Standard Win32 window procedure invoked by the OS message loop on the overlay thread.
unsafe extern "system" fn wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_MOUSEACTIVATE => return MA_NOACTIVATE as isize,
        WM_ERASEBKGND => return 1,
        WM_OVERLAY_UPDATE => {
            let visible = SHARED
                .lock()
                .ok()
                .and_then(|g| g.as_ref().cloned())
                .and_then(|st| st.lock().ok().map(|s| s.tone != HudTone::Hidden))
                .unwrap_or(false);
            // SAFETY: `hwnd` is owned by this thread; `SW_SHOWNOACTIVATE` never steals focus.
            unsafe {
                ShowWindow(hwnd, if visible { SW_SHOWNOACTIVATE } else { SW_HIDE });
                if visible {
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                }
            }
            return 0;
        }
        WM_OVERLAY_CLOSE => {
            // SAFETY: closes only this thread's owned overlay window.
            unsafe {
                DestroyWindow(hwnd);
                PostQuitMessage(0);
            }
            return 0;
        }
        WM_PAINT => {
            let snapshot = SHARED
                .lock()
                .ok()
                .and_then(|g| g.as_ref().cloned())
                .and_then(|st| st.lock().ok().map(|s| s.clone()))
                .unwrap_or_default();
            let mut ps = PAINTSTRUCT::default();
            // SAFETY: valid `BeginPaint`/`EndPaint` pair on the thread-owned `hwnd`.
            unsafe {
                let hdc = BeginPaint(hwnd, &mut ps);
                if !hdc.is_null() {
                    let mut rc = RECT::default();
                    GetClientRect(hwnd, &mut rc);

                    let bg = CreateSolidBrush(rgb(16, 25, 35));
                    let pen = CreatePen(PS_SOLID, 2, rgb(37, 68, 88));
                    let old_brush = SelectObject(hdc, bg as _);
                    let old_pen = SelectObject(hdc, pen as _);
                    FillRect(hdc, &rc, bg);
                    Rectangle(hdc, rc.left, rc.top, rc.right, rc.bottom);
                    SelectObject(hdc, old_pen);
                    SelectObject(hdc, old_brush);
                    DeleteObject(pen as _);
                    DeleteObject(bg as _);

                    // Accent status indicator bar on the left
                    let dot_color = match snapshot.tone {
                        HudTone::Listening => rgb(239, 68, 68),
                        HudTone::HandsFree => rgb(14, 165, 233),
                        HudTone::Decoding => rgb(245, 158, 11),
                        HudTone::Committed => rgb(16, 185, 129),
                        HudTone::Hidden => rgb(100, 116, 139),
                    };
                    let bar_brush = CreateSolidBrush(dot_color);
                    let bar_rc = RECT {
                        left: 0,
                        top: 0,
                        right: 6,
                        bottom: rc.bottom,
                    };
                    FillRect(hdc, &bar_rc, bar_brush);
                    DeleteObject(bar_brush as _);

                    // Live audio VU meter bar on top-right
                    let vu_track = RECT {
                        left: rc.right - 134,
                        top: 13,
                        right: rc.right - 16,
                        bottom: 22,
                    };
                    let track_b = CreateSolidBrush(rgb(30, 44, 58));
                    FillRect(hdc, &vu_track, track_b);
                    DeleteObject(track_b as _);
                    let fill_w =
                        ((118.0 * snapshot.level.clamp(0.0, 1.0)).round() as i32).clamp(0, 118);
                    if fill_w > 0 {
                        let fill_rc = RECT {
                            left: vu_track.left,
                            top: vu_track.top,
                            right: vu_track.left + fill_w,
                            bottom: vu_track.bottom,
                        };
                        let fill_b = CreateSolidBrush(dot_color);
                        FillRect(hdc, &fill_rc, fill_b);
                        DeleteObject(fill_b as _);
                    }

                    SetBkMode(hdc, TRANSPARENT as i32);
                    let font_name = to_wide("Segoe UI");
                    let f_small = CreateFontW(
                        -14,
                        0,
                        0,
                        0,
                        FW_SEMIBOLD as i32,
                        0,
                        0,
                        0,
                        DEFAULT_CHARSET as u32,
                        OUT_DEFAULT_PRECIS as u32,
                        CLIP_DEFAULT_PRECIS as u32,
                        CLEARTYPE_QUALITY as u32,
                        DEFAULT_PITCH as u32,
                        font_name.as_ptr(),
                    );
                    let f_main = CreateFontW(
                        -20,
                        0,
                        0,
                        0,
                        FW_NORMAL as i32,
                        0,
                        0,
                        0,
                        DEFAULT_CHARSET as u32,
                        OUT_DEFAULT_PRECIS as u32,
                        CLIP_DEFAULT_PRECIS as u32,
                        CLEARTYPE_QUALITY as u32,
                        DEFAULT_PITCH as u32,
                        font_name.as_ptr(),
                    );

                    // Status line
                    let old_f = SelectObject(hdc, f_small as _);
                    SetTextColor(hdc, rgb(148, 197, 214));
                    let mut st_rc = RECT {
                        left: 18,
                        top: 8,
                        right: rc.right - 144,
                        bottom: 30,
                    };
                    let st_w = to_wide(&snapshot.status);
                    DrawTextW(
                        hdc,
                        st_w.as_ptr(),
                        (st_w.len() - 1) as i32,
                        &mut st_rc,
                        DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX,
                    );

                    // Live streaming caption line
                    SelectObject(hdc, f_main as _);
                    SetTextColor(hdc, rgb(241, 245, 249));
                    let mut cap_rc = RECT {
                        left: 18,
                        top: 34,
                        right: rc.right - 16,
                        bottom: rc.bottom - 8,
                    };
                    let cap_txt = if snapshot.caption.is_empty() {
                        "Hãy nói tiếng Việt hoặc tiếng Anh..."
                    } else {
                        snapshot.caption.as_str()
                    };
                    let cap_w = to_wide(cap_txt);
                    DrawTextW(
                        hdc,
                        cap_w.as_ptr(),
                        (cap_w.len() - 1) as i32,
                        &mut cap_rc,
                        DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX,
                    );

                    SelectObject(hdc, old_f);
                    DeleteObject(f_small as _);
                    DeleteObject(f_main as _);
                }
                EndPaint(hwnd, &ps);
            }
            return 0;
        }
        _ => {}
    }
    // SAFETY: forwards unhandled messages to Win32 default handler.
    unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
}

pub struct CaptionOverlay {
    state: Arc<Mutex<HudState>>,
    hwnd: Arc<AtomicIsize>,
    worker: Option<JoinHandle<()>>,
}

impl CaptionOverlay {
    pub fn spawn() -> Self {
        let state = Arc::new(Mutex::new(HudState::default()));
        if let Ok(mut slot) = SHARED.lock() {
            *slot = Some(Arc::clone(&state));
        }
        let hwnd_slot = Arc::new(AtomicIsize::new(0));
        let hwnd_bg = Arc::clone(&hwnd_slot);
        let worker = thread::spawn(move || {
            // SAFETY: Win32 window creation and message pump fully contained on this UI thread.
            unsafe {
                let hinst = GetModuleHandleW(std::ptr::null());
                let cls = w!("AudioGuardCaptionHud");
                let wc = WNDCLASSW {
                    lpfnWndProc: Some(wnd_proc),
                    hInstance: hinst,
                    lpszClassName: cls,
                    ..Default::default()
                };
                let _ = RegisterClassW(&wc);
                let sw = GetSystemMetrics(SM_CXSCREEN);
                let sh = GetSystemMetrics(SM_CYSCREEN);
                let x = ((sw - HUD_W) / 2).max(20);
                let y = (sh - HUD_H - 72).max(20);
                let hwnd = CreateWindowExW(
                    WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_LAYERED,
                    cls,
                    w!("AudioGuard Live"),
                    WS_POPUP,
                    x,
                    y,
                    HUD_W,
                    HUD_H,
                    null_mut(),
                    null_mut(),
                    hinst,
                    std::ptr::null(),
                );
                if hwnd.is_null() {
                    return;
                }
                SetLayeredWindowAttributes(hwnd, 0, 236, LWA_ALPHA);
                hwnd_bg.store(hwnd as isize, Ordering::Release);
                PostMessageW(hwnd, WM_OVERLAY_UPDATE, 0, 0);
                let mut msg = MSG::default();
                while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
                hwnd_bg.store(0, Ordering::Release);
            }
        });
        Self {
            state,
            hwnd: hwnd_slot,
            worker: Some(worker),
        }
    }

    pub fn update(&self, tone: HudTone, status: &str, caption: &str, level: f32) {
        if let Ok(mut st) = self.state.lock() {
            st.tone = tone;
            st.status.clear();
            st.status.push_str(status);
            st.caption.clear();
            st.caption.push_str(caption);
            st.level = level.clamp(0.0, 1.0);
        }
        let raw = self.hwnd.load(Ordering::Acquire);
        if raw != 0 {
            // SAFETY: `PostMessageW` is thread-safe for posting custom `WM_APP` notifications.
            unsafe {
                PostMessageW(raw as HWND, WM_OVERLAY_UPDATE, 0, 0);
            }
        }
    }

    pub fn hide(&self) {
        self.update(HudTone::Hidden, "", "", 0.0);
    }
}

impl Drop for CaptionOverlay {
    fn drop(&mut self) {
        let raw = self.hwnd.load(Ordering::Acquire);
        if raw != 0 {
            // SAFETY: signals the overlay UI thread to destroy its window and exit cleanly.
            unsafe {
                PostMessageW(raw as HWND, WM_OVERLAY_CLOSE, 0, 0);
            }
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
        if let Ok(mut slot) = SHARED.lock() {
            *slot = None;
        }
    }
}
