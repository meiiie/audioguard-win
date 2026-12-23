//! Windows system tray icon lifecycle, popup context menu, and Win32 Deck window creation.

use std::ptr;

use windows_sys::Win32::Foundation::{HWND, POINT, RECT};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::HiDpi::{AdjustWindowRectExForDpi, GetDpiForWindow};
use windows_sys::Win32::UI::Shell::{
    NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY, NOTIFYICONDATAW,
    Shell_NotifyIconW,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreatePopupMenu, CreateWindowExW, DestroyIcon, DestroyMenu, GetCursorPos, HICON,
    ICON_BIG, ICON_SMALL, IDC_ARROW, LoadCursorW, MF_CHECKED, MF_SEPARATOR, MF_STRING,
    MF_UNCHECKED, PostMessageW, RegisterClassExW, SPI_GETWORKAREA, SWP_NOMOVE, SWP_NOZORDER,
    SetForegroundWindow, SetWindowPos, SystemParametersInfoW, TPM_BOTTOMALIGN, TPM_LEFTALIGN,
    TPM_RETURNCMD, TrackPopupMenu, WM_SETICON, WNDCLASSEXW, WNDPROC, WS_CAPTION, WS_EX_LAYERED,
    WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_MINIMIZEBOX, WS_POPUP,
    WS_SYSMENU,
};

use super::win_dib::create_status_icon;
use super::win_window::{apply_dwm_window_chrome, wide};
use crate::domain::Lang;
use crate::ui::deck_view::{BASE_H, BASE_W, HUD_H, HUD_W, scale_px};
use crate::ui::i18n::deck_strings;
use crate::ui::state::DeckModel;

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

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn track_tray_popup_menu(
    hwnd: HWND,
    lang: Lang,
    enabled: bool,
    muted: bool,
    dic_on: bool,
) -> usize {
    let st = deck_strings(lang);
    let vi = lang == Lang::Vi;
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
        add(2001, st.tray_open, false);
        add(2004, st.tray_setup, false);
        add(
            2007,
            if vi {
                "Cài đặt & Phím tắt..."
            } else {
                "Settings & Shortcuts..."
            },
            false,
        );
        AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());
        add(
            2008,
            if vi {
                "Gõ giọng nói (F8)"
            } else {
                "Voice Dictation (F8)"
            },
            dic_on,
        );
        add(2002, st.tray_toggle_filter, enabled);
        add(2003, st.tray_toggle_mute, muted);
        AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());
        add(2005, st.tray_theme_switch, false);
        add(2006, st.tray_lang_switch, false);
        AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());
        add(2099, st.tray_quit, false);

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
        cmd
    }
}

unsafe fn register_class(
    hinst: *mut std::ffi::c_void,
    cls: *const u16,
    proc: WNDPROC,
    icon: HICON,
) {
    let wc = WNDCLASSEXW {
        cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
        style: 0,
        lpfnWndProc: proc,
        cbClsExtra: 0,
        cbWndExtra: 0,
        hInstance: hinst,
        hIcon: icon,
        hCursor: unsafe { LoadCursorW(ptr::null_mut(), IDC_ARROW) },
        hbrBackground: ptr::null_mut(),
        lpszMenuName: ptr::null(),
        lpszClassName: cls,
        hIconSm: icon,
    };
    unsafe { RegisterClassExW(&wc) };
}

/// Registers main & HUD Win32 classes and creates both DPI-scaled desktop windows.
///
/// # Safety
/// Must be called on the UI thread with valid Win32 `WNDPROC` callbacks and icon handle.
pub unsafe fn create_deck_windows(
    deck_cls: &str,
    hud_cls: &str,
    deck_proc: WNDPROC,
    hud_proc: WNDPROC,
    app_icon: HICON,
    model: &DeckModel,
) -> (HWND, HWND, u32) {
    let hinst = unsafe { GetModuleHandleW(ptr::null()) };
    let (cls_w, hud_w) = (wide(deck_cls), wide(hud_cls));
    let (title_w, hud_title_w) = (wide("AudioGuard"), wide("AudioGuard HUD"));
    unsafe {
        register_class(hinst, cls_w.as_ptr(), deck_proc, app_icon);
        register_class(hinst, hud_w.as_ptr(), hud_proc, ptr::null_mut());
    }
    let style = WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    let hwnd = unsafe {
        CreateWindowExW(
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
        )
    };
    let dpi = unsafe { GetDpiForWindow(hwnd) }.max(96);
    apply_dwm_window_chrome(hwnd, &model.palette(), model.is_light(), true);
    let mut adj = RECT {
        left: 0,
        top: 0,
        right: scale_px(BASE_W, dpi),
        bottom: scale_px(BASE_H, dpi),
    };
    let mut work = RECT {
        left: 0,
        top: 0,
        right: 1920,
        bottom: 1080,
    };
    unsafe {
        PostMessageW(hwnd, WM_SETICON, ICON_SMALL as usize, app_icon as isize);
        PostMessageW(hwnd, WM_SETICON, ICON_BIG as usize, app_icon as isize);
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
        SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut work as *mut RECT).cast(), 0);
    }
    let (hw, hh) = (scale_px(HUD_W, dpi), scale_px(HUD_H, dpi));
    let hud_hwnd = unsafe {
        CreateWindowExW(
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
        )
    };
    (hwnd, hud_hwnd, dpi)
}
