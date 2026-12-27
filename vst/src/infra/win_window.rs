//! Win32 window chrome (DWM), OS theme/language/accessibility probes, and layered corner HUD.

use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;

use windows_sys::Win32::Foundation::{COLORREF, HWND, POINT, SIZE};
use windows_sys::Win32::Graphics::Dwm::{
    DWMWA_BORDER_COLOR, DWMWA_CAPTION_COLOR, DWMWA_TEXT_COLOR, DWMWA_USE_IMMERSIVE_DARK_MODE,
    DWMWA_WINDOW_CORNER_PREFERENCE, DwmSetWindowAttribute,
};
use windows_sys::Win32::Graphics::Gdi::{
    AC_SRC_ALPHA, AC_SRC_OVER, BLENDFUNCTION, CreateCompatibleDC, CreateDIBSection, DIB_RGB_COLORS,
    DeleteDC, DeleteObject, GetDC, ReleaseDC, SelectObject,
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    TME_LEAVE, TRACKMOUSEEVENT, TrackMouseEvent,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    FindWindowW, HWND_NOTOPMOST, HWND_TOPMOST, IDC_ARROW, IDC_HAND, LoadCursorW, PostMessageW,
    SPI_GETCLIENTAREAANIMATION, SW_RESTORE, SW_SHOW, SW_SHOWNOACTIVATE, SWP_NOMOVE, SWP_NOSIZE,
    SWP_SHOWWINDOW, SetCursor, SetForegroundWindow, SetWindowPos, ShowWindow,
    SystemParametersInfoW, ULW_ALPHA, UpdateLayeredWindow,
};

use super::eqapo::has_eqapo_capture_hook;
use super::model_paths::has_ll_models;
use super::win_dib::{FontCache, GdiTextSink, make_topdown_dib};
use crate::domain::Lang;
use crate::ui::color::Palette;
use crate::ui::deck_view::{HUD_H, HUD_W, paint_hud, scale_px};
use crate::ui::state::{DeckModel, SystemStatus};
use crate::ui::surface::Surface;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetUserDefaultUILanguage() -> u16;
    fn GetCurrentProcess() -> isize;
    fn SetProcessWorkingSetSize(hprocess: isize, min_ws: usize, max_ws: usize) -> i32;
}

#[link(name = "advapi32")]
unsafe extern "system" {
    fn RegGetValueW(
        hkey: isize,
        lpsubkey: *const u16,
        lpvalue: *const u16,
        dwflags: u32,
        pdwtype: *mut u32,
        pvdata: *mut std::ffi::c_void,
        pcbdata: *mut u32,
    ) -> i32;
}

#[link(name = "shell32")]
unsafe extern "system" {
    fn SHChangeNotify(
        w_event_id: i32,
        u_flags: u32,
        dw_item1: *const std::ffi::c_void,
        dw_item2: *const std::ffi::c_void,
    );
}

const HKEY_CURRENT_USER: isize = 0x8000_0001u32 as isize;
const RRF_RT_REG_DWORD: u32 = 0x0000_0010;
pub const WM_WAKE_WINDOW: u32 = 0x8003;
pub const WM_MOUSELEAVE: u32 = 0x02A3;

pub fn wide(s: &str) -> Vec<u16> {
    OsStr::new(s).encode_wide().chain(Some(0)).collect()
}

pub fn refresh_shell_icons() {
    unsafe { SHChangeNotify(0x0800_0000, 0, ptr::null(), ptr::null()) };
}

/// Hint Windows memory manager to trim freed pages out of the process working set after
/// releasing idle preview/sidecar models or hiding the UI to the system tray.
pub fn trim_process_working_set() {
    unsafe {
        let h = GetCurrentProcess();
        let _ = SetProcessWorkingSetSize(h, usize::MAX, usize::MAX);
    }
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn wake_window_to_front(hwnd: HWND) {
    if hwnd.is_null() {
        return;
    }
    unsafe {
        ShowWindow(hwnd, SW_SHOW);
        ShowWindow(hwnd, SW_RESTORE);
        SetWindowPos(
            hwnd,
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
        );
        SetWindowPos(
            hwnd,
            HWND_NOTOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
        );
        SetForegroundWindow(hwnd);
    }
}

pub fn is_window_class_open(cls: &str) -> bool {
    let w = wide(cls);
    unsafe { !FindWindowW(w.as_ptr(), ptr::null()).is_null() }
}

pub fn signal_existing_window(cls: &str, msg: u32) -> bool {
    let w = wide(cls);
    let hwnd = unsafe { FindWindowW(w.as_ptr(), ptr::null()) };
    if hwnd.is_null() {
        return false;
    }
    unsafe { PostMessageW(hwnd, msg, 0, 0) };
    true
}

pub fn detect_os_light_theme() -> bool {
    let sub = wide(r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize");
    let val = wide("AppsUseLightTheme");
    let mut data: u32 = 0;
    let mut size: u32 = 4;
    let rc = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            sub.as_ptr(),
            val.as_ptr(),
            RRF_RT_REG_DWORD,
            ptr::null_mut(),
            (&mut data as *mut u32).cast(),
            &mut size,
        )
    };
    rc == 0 && data != 0
}

pub fn detect_os_lang() -> Lang {
    Lang::from_win32_langid(unsafe { GetUserDefaultUILanguage() })
}

pub fn query_reduced_motion() -> bool {
    let mut enabled: i32 = 1;
    let ok = unsafe {
        SystemParametersInfoW(
            SPI_GETCLIENTAREAANIMATION,
            0,
            (&mut enabled as *mut i32).cast(),
            0,
        )
    };
    ok != 0 && enabled == 0
}

pub fn default_app_dir() -> PathBuf {
    if let Ok(over) = std::env::var("AUDIOGUARD_APP_DIR")
        && !over.trim().is_empty()
    {
        return PathBuf::from(over);
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA")
        && !local.trim().is_empty()
    {
        return PathBuf::from(local).join("AudioGuard");
    }
    PathBuf::from(r"C:\Users\Public\AudioGuardApp")
}

pub fn probe_system_status(app_dir: &Path) -> SystemStatus {
    let eq = Path::new(r"C:\Program Files\EqualizerAPO");
    let eq_apo_installed = eq.is_dir();
    let eq_apo_mic_hooked = eq_apo_installed && has_eqapo_capture_hook();
    let eq_apo_connected = eq.join("VSTPlugins").join("audioguard_vst.dll").is_file()
        && eq.join("config").join("audioguard.txt").is_file();
    let obs_connected = Path::new(r"C:\Program Files\VSTPlugins\audioguard_vst.dll").is_file();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let models_ready = has_ll_models(&eq.join("VSTPlugins").join("ll"))
        || has_ll_models(Path::new(r"C:\Program Files\VSTPlugins\ll"))
        || has_ll_models(&app_dir.join("ll"))
        || has_ll_models(&app_dir.join("ll_cache"))
        || exe_dir.is_some_and(|d| {
            has_ll_models(&d.join("ll")) || has_ll_models(&d.join(r"..\..\assets\ll"))
        });
    SystemStatus {
        models_ready,
        eq_apo_installed,
        eq_apo_mic_hooked,
        eq_apo_connected,
        obs_connected,
    }
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn apply_dwm_window_chrome(hwnd: HWND, pal: &Palette, is_light: bool, with_caption: bool) {
    if hwnd.is_null() {
        return;
    }
    let dark: i32 = i32::from(!is_light);
    let cap = pal.bg_canvas.to_colorref();
    let txt = pal.ink_primary.to_colorref();
    let border = pal.border_subtle.to_colorref();
    let round: i32 = 2;
    unsafe {
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE as u32,
            (&round as *const i32).cast(),
            4,
        );
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_BORDER_COLOR as u32,
            (&border as *const COLORREF).cast(),
            4,
        );
        if with_caption {
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_USE_IMMERSIVE_DARK_MODE as u32,
                (&dark as *const i32).cast(),
                4,
            );
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_CAPTION_COLOR as u32,
                (&cap as *const COLORREF).cast(),
                4,
            );
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_TEXT_COLOR as u32,
                (&txt as *const COLORREF).cast(),
                4,
            );
        }
    }
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn track_mouse_leave(hwnd: HWND) {
    let mut tme = TRACKMOUSEEVENT {
        cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32,
        dwFlags: TME_LEAVE,
        hwndTrack: hwnd,
        dwHoverTime: 0,
    };
    unsafe { TrackMouseEvent(&mut tme) };
}

pub fn set_pointer_cursor(hand: bool) {
    unsafe {
        let id = if hand { IDC_HAND } else { IDC_ARROW };
        let cur = LoadCursorW(ptr::null_mut(), id);
        if !cur.is_null() {
            SetCursor(cur);
        }
    }
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn update_layered_hud(
    hud_hwnd: HWND,
    model: &DeckModel,
    fonts: &FontCache,
    dpi: u32,
    show: bool,
) {
    if hud_hwnd.is_null() {
        return;
    }
    let (hw, hh) = (scale_px(HUD_W, dpi), scale_px(HUD_H, dpi));
    unsafe {
        let screen_dc = GetDC(ptr::null_mut());
        let mem = CreateCompatibleDC(screen_dc);
        let bmi = make_topdown_dib(hw, hh);
        let mut bits: *mut std::ffi::c_void = ptr::null_mut();
        let bmp = CreateDIBSection(
            screen_dc,
            &bmi,
            DIB_RGB_COLORS,
            &mut bits,
            ptr::null_mut(),
            0,
        );
        if !bmp.is_null() && !bits.is_null() {
            let old = SelectObject(mem, bmp);
            let px = std::slice::from_raw_parts_mut(bits as *mut u32, (hw * hh) as usize);
            let mut surf = Surface { w: hw, h: hh, px };
            let mut sink = GdiTextSink { hdc: mem, fonts };
            paint_hud(model, &mut surf, &mut sink, dpi, true);
            for p in px.iter_mut() {
                if (*p >> 24) == 0 && (*p & 0x00FF_FFFF) != 0 {
                    *p |= 0xFF00_0000;
                }
            }
            let pt_src = POINT { x: 0, y: 0 };
            let sz = SIZE { cx: hw, cy: hh };
            let blend = BLENDFUNCTION {
                BlendOp: AC_SRC_OVER as u8,
                BlendFlags: 0,
                SourceConstantAlpha: 255,
                AlphaFormat: AC_SRC_ALPHA as u8,
            };
            UpdateLayeredWindow(
                hud_hwnd,
                screen_dc,
                ptr::null(),
                &sz,
                mem,
                &pt_src,
                0,
                &blend,
                ULW_ALPHA,
            );
            SelectObject(mem, old);
            DeleteObject(bmp);
        }
        DeleteDC(mem);
        ReleaseDC(ptr::null_mut(), screen_dc);
        if show {
            ShowWindow(hud_hwnd, SW_SHOWNOACTIVATE);
        }
    }
}
