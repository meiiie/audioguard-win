//! AudioGuard Mic Deck: native Win32 streamer control panel, system tray, global hotkeys,
//! floating corner HUD pill, and single-command macro CLI for `audioguard_vst.dll`.

#![windows_subsystem = "windows"]

use audioguard_vst::ipc::{LiveControlState, LiveTelemetry, default_ipc_dir};
use std::cell::RefCell;
use std::ffi::OsStr;
use std::fs::File;
use std::io::Write;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;
use windows_sys::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BeginPaint, BitBlt, CreateCompatibleBitmap,
    CreateCompatibleDC, CreateDIBSection, CreateFontW, CreatePen, CreateSolidBrush, DIB_RGB_COLORS,
    DT_CENTER, DT_LEFT, DT_RIGHT, DT_SINGLELINE, DT_VCENTER, DeleteDC, DeleteObject, DrawTextW,
    Ellipse, EndPaint, FillRect, GetDC, HBRUSH, HFONT, HPEN, InvalidateRect, PAINTSTRUCT, PS_SOLID,
    ReleaseDC, RoundRect, SRCCOPY, SelectObject, SetBkMode, SetTextColor, TRANSPARENT,
};
use windows_sys::Win32::System::Console::{ATTACH_PARENT_PROCESS, AttachConsole};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::Threading::CreateMutexW;
use windows_sys::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, GetDpiForWindow, SetProcessDpiAwarenessContext,
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, RegisterHotKey, UnregisterHotKey,
};
use windows_sys::Win32::UI::Shell::{
    NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY, NOTIFYICONDATAW,
    Shell_NotifyIconW,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreateIconIndirect, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyIcon,
    DestroyMenu, DestroyWindow, DispatchMessageW, FindWindowW, GetCursorPos, GetMessageW, HICON,
    ICONINFO, IDC_ARROW, LWA_ALPHA, LoadCursorW, MF_CHECKED, MF_SEPARATOR, MF_STRING, MF_UNCHECKED,
    MSG, PostMessageW, PostQuitMessage, RegisterClassExW, SPI_GETWORKAREA, SW_HIDE, SW_RESTORE,
    SW_SHOW, SW_SHOWNOACTIVATE, SetForegroundWindow, SetLayeredWindowAttributes, SetTimer,
    ShowWindow, SystemParametersInfoW, TPM_BOTTOMALIGN, TPM_LEFTALIGN, TPM_RETURNCMD,
    TrackPopupMenu, TranslateMessage, WM_APP, WM_CLOSE, WM_DESTROY, WM_HOTKEY, WM_LBUTTONDOWN,
    WM_LBUTTONUP, WM_MOUSEMOVE, WM_PAINT, WM_RBUTTONUP, WM_TIMER, WNDCLASSEXW, WS_CAPTION,
    WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT,
    WS_MINIMIZEBOX, WS_POPUP, WS_SYSMENU,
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
const MENU_TOGGLE: usize = 2002;
const MENU_MUTE: usize = 2003;
const MENU_MODE_SPEECH: usize = 2010;
const MENU_MODE_UNIV: usize = 2011;
const MENU_MODE_SING: usize = 2012;
const MENU_ATT_MAX: usize = 2020;
const MENU_ATT_NAT: usize = 2021;
const MENU_ATT_LIGHT: usize = 2022;
const MENU_QUIT: usize = 2099;

const BASE_W: i32 = 460;
const BASE_H: i32 = 528;
const HUD_W: i32 = 286;
const HUD_H: i32 = 42;

const DECK_CLASS: &str = "AudioGuardMicDeckWindow";
const HUD_CLASS: &str = "AudioGuardMicDeckHud";

#[inline]
const fn rgb(r: u8, g: u8, b: u8) -> COLORREF {
    (r as u32) | ((g as u32) << 8) | ((b as u32) << 16)
}

const COL_BG: COLORREF = rgb(15, 23, 42);
const COL_CARD: COLORREF = rgb(30, 41, 59);
const COL_CARD_HOVER: COLORREF = rgb(41, 55, 78);
const COL_BORDER: COLORREF = rgb(51, 65, 85);
const COL_TEXT: COLORREF = rgb(248, 250, 252);
const COL_MUTED_TXT: COLORREF = rgb(148, 163, 184);
const COL_GREEN: COLORREF = rgb(16, 185, 129);
const COL_GREEN_BG: COLORREF = rgb(6, 78, 59);
const COL_AMBER: COLORREF = rgb(245, 158, 11);
const COL_AMBER_BG: COLORREF = rgb(69, 26, 3);
const COL_RED: COLORREF = rgb(239, 68, 68);
const COL_RED_BG: COLORREF = rgb(69, 10, 10);
const COL_SKY: COLORREF = rgb(14, 165, 233);
const COL_SKY_BG: COLORREF = rgb(12, 74, 110);
const COL_TRACK: COLORREF = rgb(15, 23, 42);

#[derive(Clone, Copy, PartialEq, Eq)]
enum BtnId {
    ToggleFilter,
    ToggleMute,
    ModeSpeech,
    ModeUniv,
    ModeSing,
    AttMax,
    AttNat,
    AttLight,
    Mix100,
    Mix85,
    Mix70,
    HideTray,
    Quit,
}

#[derive(Clone, Copy)]
struct HitRect {
    id: BtnId,
    rect: RECT,
}

struct DeckApp {
    ipc_dir: PathBuf,
    state: LiveControlState,
    telem: Option<LiveTelemetry>,
    in_vu: f32,
    out_vu: f32,
    main_hwnd: HWND,
    hud_hwnd: HWND,
    tray_icon: HICON,
    tray_color_key: u8,
    hover_btn: Option<BtnId>,
    eq_apo_installed: bool,
    eq_apo_dll_installed: bool,
    dpi: u32,
    hits: Vec<HitRect>,
}

thread_local! {
    static APP: RefCell<Option<DeckApp>> = const { RefCell::new(None) };
}

fn wide(s: &str) -> Vec<u16> {
    OsStr::new(s)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

fn scale(v: i32, dpi: u32) -> i32 {
    (v * dpi as i32 + 48) / 96
}

fn detect_eq_apo() -> (bool, bool) {
    let base = Path::new(r"C:\Program Files\EqualizerAPO");
    let installed = base.is_dir();
    let dll = base.join("VSTPlugins").join("audioguard_vst.dll").is_file();
    (installed, dll)
}

fn peak_to_norm(peak: f32) -> f32 {
    if peak <= 1e-4 {
        return 0.0;
    }
    let db = 20.0 * peak.log10();
    ((db + 60.0) / 60.0).clamp(0.0, 1.0)
}

fn peak_to_db_str(peak: f32) -> String {
    if peak <= 1e-4 {
        "-inf dB".into()
    } else {
        format!("{:+.0} dB", 20.0 * peak.log10())
    }
}

fn create_status_icon(r: u8, g: u8, b: u8) -> HICON {
    const SZ: i32 = 32;
    let bmi = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: SZ,
            biHeight: -SZ,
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
        let hdc = GetDC(ptr::null_mut());
        let hbm_color = CreateDIBSection(hdc, &bmi, DIB_RGB_COLORS, &mut bits, ptr::null_mut(), 0);
        let hbm_mask = CreateCompatibleBitmap(hdc, SZ, SZ);
        ReleaseDC(ptr::null_mut(), hdc);
        if !hbm_color.is_null() && !bits.is_null() {
            let px = std::slice::from_raw_parts_mut(bits as *mut u32, (SZ * SZ) as usize);
            let cx = 15.5f32;
            let cy = 15.5f32;
            for y in 0..SZ {
                for x in 0..SZ {
                    let dx = x as f32 - cx;
                    let dy = y as f32 - cy;
                    let d = (dx * dx + dy * dy).sqrt();
                    let idx = (y * SZ + x) as usize;
                    if d <= 13.5 {
                        // Outer crisp ring + inner microphone badge dot
                        let (pr, pg, pb) = if d >= 10.8 {
                            (248u8, 250u8, 252u8)
                        } else {
                            (r, g, b)
                        };
                        px[idx] = (0xFFu32 << 24)
                            | ((pr as u32) << 16)
                            | ((pg as u32) << 8)
                            | (pb as u32);
                    } else {
                        px[idx] = 0;
                    }
                }
            }
        }
        let ii = ICONINFO {
            fIcon: 1,
            xHotspot: 0,
            yHotspot: 0,
            hbmMask: hbm_mask,
            hbmColor: hbm_color,
        };
        let icon = CreateIconIndirect(&ii);
        if !hbm_color.is_null() {
            DeleteObject(hbm_color);
        }
        if !hbm_mask.is_null() {
            DeleteObject(hbm_mask);
        }
        icon
    }
}

impl DeckApp {
    fn new(ipc_dir: PathBuf) -> Self {
        let state = LiveControlState::read_from(&ipc_dir).unwrap_or_default();
        let _ = state.write_to(&ipc_dir);
        let (eq_apo_installed, eq_apo_dll_installed) = detect_eq_apo();
        let telem = LiveTelemetry::read_from(&ipc_dir);
        Self {
            ipc_dir,
            state,
            telem,
            in_vu: 0.0,
            out_vu: 0.0,
            main_hwnd: ptr::null_mut(),
            hud_hwnd: ptr::null_mut(),
            tray_icon: ptr::null_mut(),
            tray_color_key: 255,
            hover_btn: None,
            eq_apo_installed,
            eq_apo_dll_installed,
            dpi: 96,
            hits: Vec::with_capacity(16),
        }
    }

    fn is_live(&self) -> bool {
        self.telem.is_some_and(LiveTelemetry::is_fresh)
    }

    fn commit_state(&mut self, show_hud: bool) {
        self.state.seq = self.state.seq.wrapping_add(1).max(1);
        let _ = self.state.write_to(&self.ipc_dir);
        self.update_tray(false);
        if !self.main_hwnd.is_null() {
            unsafe { InvalidateRect(self.main_hwnd, ptr::null(), 0) };
        }
        if !self.hud_hwnd.is_null() {
            if self.state.muted {
                unsafe {
                    ShowWindow(self.hud_hwnd, SW_SHOWNOACTIVATE);
                    InvalidateRect(self.hud_hwnd, ptr::null(), 0);
                }
            } else if show_hud {
                unsafe {
                    ShowWindow(self.hud_hwnd, SW_SHOWNOACTIVATE);
                    InvalidateRect(self.hud_hwnd, ptr::null(), 0);
                    SetTimer(self.hud_hwnd, TIMER_HUD_HIDE, 1800, None);
                }
            } else {
                unsafe { ShowWindow(self.hud_hwnd, SW_HIDE) };
            }
        }
    }

    fn handle_action(&mut self, id: BtnId, show_hud: bool) {
        match id {
            BtnId::ToggleFilter => {
                self.state.enabled = !self.state.enabled;
                self.commit_state(show_hud);
            }
            BtnId::ToggleMute => {
                self.state.muted = !self.state.muted;
                self.commit_state(true);
            }
            BtnId::ModeSpeech => {
                self.state.mode = 0;
                self.state.enabled = true;
                self.commit_state(show_hud);
            }
            BtnId::ModeUniv => {
                self.state.mode = 1;
                self.state.enabled = true;
                self.commit_state(show_hud);
            }
            BtnId::ModeSing => {
                self.state.mode = 2;
                self.state.enabled = true;
                self.commit_state(show_hud);
            }
            BtnId::AttMax => {
                self.state.att_lim = 1.0;
                self.commit_state(show_hud);
            }
            BtnId::AttNat => {
                self.state.att_lim = (20.0 - 6.0) / 94.0;
                self.commit_state(show_hud);
            }
            BtnId::AttLight => {
                self.state.att_lim = (12.0 - 6.0) / 94.0;
                self.commit_state(show_hud);
            }
            BtnId::Mix100 => {
                self.state.mix = 1.0;
                self.commit_state(show_hud);
            }
            BtnId::Mix85 => {
                self.state.mix = 0.85;
                self.commit_state(show_hud);
            }
            BtnId::Mix70 => {
                self.state.mix = 0.70;
                self.commit_state(show_hud);
            }
            BtnId::HideTray => unsafe {
                ShowWindow(self.main_hwnd, SW_HIDE);
            },
            BtnId::Quit => unsafe {
                DestroyWindow(self.main_hwnd);
            },
        }
    }

    fn cycle_mode(&mut self) {
        self.state.mode = (self.state.mode + 1) % 3;
        self.state.enabled = true;
        self.commit_state(true);
    }

    fn cycle_att(&mut self) {
        let db = self.state.att_db();
        if db > 50.0 {
            self.state.att_lim = (20.0 - 6.0) / 94.0;
        } else if db > 15.0 {
            self.state.att_lim = (12.0 - 6.0) / 94.0;
        } else {
            self.state.att_lim = 1.0;
        }
        self.commit_state(true);
    }

    fn poll_telemetry(&mut self) {
        if let Some(ext) = LiveControlState::read_from(&self.ipc_dir)
            && ext.seq != self.state.seq
        {
            self.state = ext;
            self.update_tray(false);
            if !self.main_hwnd.is_null() {
                unsafe { InvalidateRect(self.main_hwnd, ptr::null(), 0) };
            }
            if !self.hud_hwnd.is_null() {
                unsafe {
                    ShowWindow(self.hud_hwnd, SW_SHOWNOACTIVATE);
                    InvalidateRect(self.hud_hwnd, ptr::null(), 0);
                    if !self.state.muted {
                        SetTimer(self.hud_hwnd, TIMER_HUD_HIDE, 1600, None);
                    }
                }
            }
        }
        self.telem = LiveTelemetry::read_from(&self.ipc_dir);
        let (target_in, target_out) = if let Some(t) = self.telem
            && t.is_fresh()
        {
            (peak_to_norm(t.in_peak), peak_to_norm(t.out_peak))
        } else {
            (0.0, 0.0)
        };
        // Smooth ballistics: fast attack, smooth decay
        self.in_vu = if target_in > self.in_vu {
            target_in
        } else {
            (self.in_vu * 0.80).max(target_in)
        };
        self.out_vu = if target_out > self.out_vu {
            target_out
        } else {
            (self.out_vu * 0.80).max(target_out)
        };
        self.update_tray(false);
        if !self.main_hwnd.is_null() {
            unsafe { InvalidateRect(self.main_hwnd, ptr::null(), 0) };
        }
    }

    fn update_tray(&mut self, add: bool) {
        if self.main_hwnd.is_null() {
            return;
        }
        let color_key = if self.state.muted {
            1
        } else if !self.state.enabled {
            2
        } else if self.is_live() {
            3
        } else {
            4
        };
        if add || color_key != self.tray_color_key {
            if !self.tray_icon.is_null() {
                unsafe { DestroyIcon(self.tray_icon) };
            }
            self.tray_icon = match color_key {
                1 => create_status_icon(239, 68, 68),  // Red = Muted
                2 => create_status_icon(245, 158, 11), // Amber = Bypass
                3 => create_status_icon(16, 185, 129), // Emerald = Live filtering
                _ => create_status_icon(14, 165, 233), // Sky = Armed / Standby
            };
            self.tray_color_key = color_key;
        }
        let tip_str = if self.state.muted {
            "AudioGuard Mic Deck — MIC MUTED (Ctrl+Alt+M)".to_string()
        } else if !self.state.enabled {
            "AudioGuard Mic Deck — BYPASS (Raw Mic)".to_string()
        } else {
            format!(
                "AudioGuard Mic Deck — {} ({})",
                self.state.mode_name(),
                if self.is_live() { "Active" } else { "Standby" }
            )
        };
        let mut nid: NOTIFYICONDATAW = unsafe { std::mem::zeroed() };
        nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
        nid.hWnd = self.main_hwnd;
        nid.uID = 1;
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
        nid.uCallbackMessage = WM_TRAY;
        nid.hIcon = self.tray_icon;
        let tip_w = wide(&tip_str);
        let n = tip_w.len().min(nid.szTip.len() - 1);
        nid.szTip[..n].copy_from_slice(&tip_w[..n]);
        unsafe {
            Shell_NotifyIconW(if add { NIM_ADD } else { NIM_MODIFY }, &nid);
        }
    }

    fn remove_tray(&mut self) {
        if !self.main_hwnd.is_null() {
            let mut nid: NOTIFYICONDATAW = unsafe { std::mem::zeroed() };
            nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
            nid.hWnd = self.main_hwnd;
            nid.uID = 1;
            unsafe { Shell_NotifyIconW(NIM_DELETE, &nid) };
        }
        if !self.tray_icon.is_null() {
            unsafe { DestroyIcon(self.tray_icon) };
            self.tray_icon = ptr::null_mut();
        }
    }
}

unsafe fn make_font(pt: i32, weight: i32, dpi: u32) -> HFONT {
    let h = -scale(pt, dpi);
    let face = wide("Segoe UI");
    unsafe { CreateFontW(h, 0, 0, 0, weight, 0, 0, 0, 0, 0, 0, 5, 0, face.as_ptr()) }
}

unsafe fn draw_round_box(
    hdc: *mut std::ffi::c_void,
    r: RECT,
    radius: i32,
    fill: COLORREF,
    border: COLORREF,
    border_w: i32,
) {
    unsafe {
        let br: HBRUSH = CreateSolidBrush(fill);
        let pen: HPEN = CreatePen(PS_SOLID, border_w, border);
        let old_b = SelectObject(hdc, br);
        let old_p = SelectObject(hdc, pen);
        RoundRect(hdc, r.left, r.top, r.right, r.bottom, radius, radius);
        SelectObject(hdc, old_b);
        SelectObject(hdc, old_p);
        DeleteObject(br);
        DeleteObject(pen);
    }
}

unsafe fn draw_text(
    hdc: *mut std::ffi::c_void,
    font: HFONT,
    color: COLORREF,
    mut r: RECT,
    text: &str,
    flags: u32,
) {
    let w = wide(text);
    unsafe {
        let old_f = SelectObject(hdc, font);
        SetTextColor(hdc, color);
        DrawTextW(hdc, w.as_ptr(), (w.len() - 1) as i32, &mut r, flags);
        SelectObject(hdc, old_f);
    }
}

unsafe fn paint_deck_to_dc(app: &mut DeckApp, hdc: *mut std::ffi::c_void, w: i32, h: i32) {
    let dpi = app.dpi;
    let s = |v: i32| scale(v, dpi);
    app.hits.clear();

    unsafe {
        SetBkMode(hdc, TRANSPARENT as i32);
        let bg = CreateSolidBrush(COL_BG);
        let full = RECT {
            left: 0,
            top: 0,
            right: w,
            bottom: h,
        };
        FillRect(hdc, &full, bg);
        DeleteObject(bg);

        let f_title = make_font(20, 700, dpi);
        let f_sub = make_font(12, 400, dpi);
        let f_sec = make_font(11, 700, dpi);
        let f_pad_big = make_font(19, 700, dpi);
        let f_btn = make_font(13, 600, dpi);
        let f_small = make_font(11, 400, dpi);

        // Header
        draw_text(
            hdc,
            f_title,
            COL_TEXT,
            RECT {
                left: s(20),
                top: s(14),
                right: s(290),
                bottom: s(40),
            },
            "AudioGuard Mic Deck",
            DT_LEFT | DT_SINGLELINE | DT_VCENTER,
        );
        draw_text(
            hdc,
            f_sub,
            COL_MUTED_TXT,
            RECT {
                left: s(20),
                top: s(40),
                right: s(300),
                bottom: s(60),
            },
            "Physical Mic · VST2 Live Control",
            DT_LEFT | DT_SINGLELINE | DT_VCENTER,
        );

        // Live status pill (top-right)
        let (pill_txt, pill_col, pill_bg) = if app.state.muted {
            ("MIC MUTED", COL_RED, COL_RED_BG)
        } else if app.is_live() {
            let sr = app.telem.map_or(48, |t| t.sample_rate / 1000);
            if app.state.enabled {
                if sr == 48 {
                    ("LIVE · 48 kHz", COL_GREEN, COL_GREEN_BG)
                } else {
                    ("LIVE · ACTIVE", COL_GREEN, COL_GREEN_BG)
                }
            } else {
                ("LIVE · BYPASS", COL_AMBER, COL_AMBER_BG)
            }
        } else {
            ("STANDBY", COL_MUTED_TXT, COL_CARD)
        };
        let pill_r = RECT {
            left: s(308),
            top: s(22),
            right: s(440),
            bottom: s(50),
        };
        draw_round_box(hdc, pill_r, s(14), pill_bg, pill_col, s(1).max(1));
        let dot_br = CreateSolidBrush(pill_col);
        let dot_pen = CreatePen(PS_SOLID, 1, pill_col);
        let ob = SelectObject(hdc, dot_br);
        let op = SelectObject(hdc, dot_pen);
        Ellipse(
            hdc,
            pill_r.left + s(12),
            pill_r.top + s(10),
            pill_r.left + s(20),
            pill_r.top + s(18),
        );
        SelectObject(hdc, ob);
        SelectObject(hdc, op);
        DeleteObject(dot_br);
        DeleteObject(dot_pen);
        draw_text(
            hdc,
            f_sec,
            pill_col,
            RECT {
                left: pill_r.left + s(26),
                top: pill_r.top,
                right: pill_r.right - s(8),
                bottom: pill_r.bottom,
            },
            pill_txt,
            DT_LEFT | DT_SINGLELINE | DT_VCENTER,
        );

        // VU Meter Card
        let vu_card = RECT {
            left: s(20),
            top: s(72),
            right: s(440),
            bottom: s(146),
        };
        draw_round_box(hdc, vu_card, s(12), COL_CARD, COL_BORDER, 1);

        let draw_meter =
            |y_off: i32, label: &str, vu: f32, pk_opt: Option<f32>, bar_col: COLORREF| {
                draw_text(
                    hdc,
                    f_small,
                    COL_MUTED_TXT,
                    RECT {
                        left: s(34),
                        top: s(y_off),
                        right: s(104),
                        bottom: s(y_off + 20),
                    },
                    label,
                    DT_LEFT | DT_SINGLELINE | DT_VCENTER,
                );
                let tr = RECT {
                    left: s(108),
                    top: s(y_off + 5),
                    right: s(362),
                    bottom: s(y_off + 15),
                };
                draw_round_box(hdc, tr, s(5), COL_TRACK, COL_BORDER, 1);
                let fill_w = ((tr.right - tr.left) as f32 * vu.clamp(0.0, 1.0)).round() as i32;
                if fill_w > 2 {
                    let fr = RECT {
                        left: tr.left,
                        top: tr.top,
                        right: tr.left + fill_w,
                        bottom: tr.bottom,
                    };
                    draw_round_box(hdc, fr, s(5), bar_col, bar_col, 1);
                }
                let db_lbl = match pk_opt {
                    Some(p) => peak_to_db_str(p),
                    None => "Idle".into(),
                };
                draw_text(
                    hdc,
                    f_small,
                    COL_MUTED_TXT,
                    RECT {
                        left: s(368),
                        top: s(y_off),
                        right: s(428),
                        bottom: s(y_off + 20),
                    },
                    &db_lbl,
                    DT_RIGHT | DT_SINGLELINE | DT_VCENTER,
                );
            };
        let live_in = app.telem.filter(|t| t.is_fresh()).map(|t| t.in_peak);
        let live_out = app.telem.filter(|t| t.is_fresh()).map(|t| t.out_peak);
        draw_meter(84, "Raw Mic", app.in_vu, live_in, COL_SKY);
        let out_col = if app.state.muted {
            COL_RED
        } else if app.state.enabled {
            COL_GREEN
        } else {
            COL_AMBER
        };
        draw_meter(114, "Filtered", app.out_vu, live_out, out_col);

        // Primary Streamer Pads: Noise Filter + Mute
        let pad_f = RECT {
            left: s(20),
            top: s(160),
            right: s(224),
            bottom: s(242),
        };
        app.hits.push(HitRect {
            id: BtnId::ToggleFilter,
            rect: pad_f,
        });
        let (f_bg, f_bd, f_lbl, f_val) = if app.state.enabled {
            (
                if app.hover_btn == Some(BtnId::ToggleFilter) {
                    rgb(8, 95, 72)
                } else {
                    COL_GREEN_BG
                },
                COL_GREEN,
                "NOISE FILTER",
                "ON",
            )
        } else {
            (
                if app.hover_btn == Some(BtnId::ToggleFilter) {
                    rgb(90, 36, 6)
                } else {
                    COL_AMBER_BG
                },
                COL_AMBER,
                "NOISE FILTER",
                "BYPASS",
            )
        };
        draw_round_box(hdc, pad_f, s(12), f_bg, f_bd, s(2).max(1));
        draw_text(
            hdc,
            f_sec,
            COL_MUTED_TXT,
            RECT {
                left: pad_f.left + s(14),
                top: pad_f.top + s(10),
                right: pad_f.right - s(10),
                bottom: pad_f.top + s(26),
            },
            f_lbl,
            DT_LEFT | DT_SINGLELINE,
        );
        draw_text(
            hdc,
            f_pad_big,
            f_bd,
            RECT {
                left: pad_f.left + s(14),
                top: pad_f.top + s(28),
                right: pad_f.right - s(10),
                bottom: pad_f.top + s(58),
            },
            f_val,
            DT_LEFT | DT_SINGLELINE | DT_VCENTER,
        );
        draw_text(
            hdc,
            f_small,
            COL_MUTED_TXT,
            RECT {
                left: pad_f.left + s(14),
                top: pad_f.top + s(60),
                right: pad_f.right - s(10),
                bottom: pad_f.bottom - s(6),
            },
            "Hotkey: Ctrl+Alt+N",
            DT_LEFT | DT_SINGLELINE,
        );

        let pad_m = RECT {
            left: s(236),
            top: s(160),
            right: s(440),
            bottom: s(242),
        };
        app.hits.push(HitRect {
            id: BtnId::ToggleMute,
            rect: pad_m,
        });
        let (m_bg, m_bd, m_val) = if app.state.muted {
            (
                if app.hover_btn == Some(BtnId::ToggleMute) {
                    rgb(98, 16, 16)
                } else {
                    COL_RED_BG
                },
                COL_RED,
                "MUTED",
            )
        } else {
            (
                if app.hover_btn == Some(BtnId::ToggleMute) {
                    COL_CARD_HOVER
                } else {
                    COL_CARD
                },
                COL_BORDER,
                "MIC LIVE",
            )
        };
        draw_round_box(hdc, pad_m, s(12), m_bg, m_bd, s(2).max(1));
        draw_text(
            hdc,
            f_sec,
            COL_MUTED_TXT,
            RECT {
                left: pad_m.left + s(14),
                top: pad_m.top + s(10),
                right: pad_m.right - s(10),
                bottom: pad_m.top + s(26),
            },
            "STREAMER MUTE",
            DT_LEFT | DT_SINGLELINE,
        );
        let m_txt_col = if app.state.muted { COL_RED } else { COL_TEXT };
        draw_text(
            hdc,
            f_pad_big,
            m_txt_col,
            RECT {
                left: pad_m.left + s(14),
                top: pad_m.top + s(28),
                right: pad_m.right - s(10),
                bottom: pad_m.top + s(58),
            },
            m_val,
            DT_LEFT | DT_SINGLELINE | DT_VCENTER,
        );
        draw_text(
            hdc,
            f_small,
            COL_MUTED_TXT,
            RECT {
                left: pad_m.left + s(14),
                top: pad_m.top + s(60),
                right: pad_m.right - s(10),
                bottom: pad_m.bottom - s(6),
            },
            "Hotkey: Ctrl+Alt+M",
            DT_LEFT | DT_SINGLELINE,
        );

        // Mode Card
        let mode_card = RECT {
            left: s(20),
            top: s(256),
            right: s(440),
            bottom: s(344),
        };
        draw_round_box(hdc, mode_card, s(12), COL_CARD, COL_BORDER, 1);
        draw_text(
            hdc,
            f_sec,
            COL_MUTED_TXT,
            RECT {
                left: s(34),
                top: s(266),
                right: s(240),
                bottom: s(282),
            },
            "FILTER MODE",
            DT_LEFT | DT_SINGLELINE,
        );
        draw_text(
            hdc,
            f_small,
            COL_MUTED_TXT,
            RECT {
                left: s(260),
                top: s(266),
                right: s(426),
                bottom: s(282),
            },
            "Ctrl+Alt+S",
            DT_RIGHT | DT_SINGLELINE,
        );

        let modes = [
            (BtnId::ModeSpeech, 0u32, "Speech", "DFN3-LL", 34, 158),
            (
                BtnId::ModeUniv,
                1u32,
                "Universal",
                "Speech + Sing",
                168,
                292,
            ),
            (
                BtnId::ModeSing,
                2u32,
                "Singing v6",
                "Shield v6 SST",
                302,
                426,
            ),
        ];
        for (id, idx, name, sub, x0, x1) in modes {
            let r = RECT {
                left: s(x0),
                top: s(288),
                right: s(x1),
                bottom: s(334),
            };
            app.hits.push(HitRect { id, rect: r });
            let active = app.state.mode == idx;
            let fill = if active {
                COL_SKY_BG
            } else if app.hover_btn == Some(id) {
                COL_CARD_HOVER
            } else {
                COL_BG
            };
            let bd = if active { COL_SKY } else { COL_BORDER };
            draw_round_box(hdc, r, s(8), fill, bd, if active { s(2).max(1) } else { 1 });
            draw_text(
                hdc,
                f_btn,
                if active { COL_TEXT } else { COL_MUTED_TXT },
                RECT {
                    left: r.left,
                    top: r.top + s(5),
                    right: r.right,
                    bottom: r.top + s(24),
                },
                name,
                DT_CENTER | DT_SINGLELINE | DT_VCENTER,
            );
            draw_text(
                hdc,
                f_small,
                if active { COL_SKY } else { COL_MUTED_TXT },
                RECT {
                    left: r.left,
                    top: r.top + s(24),
                    right: r.right,
                    bottom: r.bottom - s(4),
                },
                sub,
                DT_CENTER | DT_SINGLELINE | DT_VCENTER,
            );
        }

        // Strength & Mix Card
        let tune_card = RECT {
            left: s(20),
            top: s(358),
            right: s(440),
            bottom: s(442),
        };
        draw_round_box(hdc, tune_card, s(12), COL_CARD, COL_BORDER, 1);
        draw_text(
            hdc,
            f_sec,
            COL_MUTED_TXT,
            RECT {
                left: s(34),
                top: s(368),
                right: s(230),
                bottom: s(384),
            },
            "STRENGTH (Ctrl+Alt+A)",
            DT_LEFT | DT_SINGLELINE,
        );
        draw_text(
            hdc,
            f_sec,
            COL_MUTED_TXT,
            RECT {
                left: s(250),
                top: s(368),
                right: s(426),
                bottom: s(384),
            },
            "WET MIX",
            DT_LEFT | DT_SINGLELINE,
        );

        let cur_db = app.state.att_db();
        let atts = [
            (BtnId::AttMax, cur_db > 50.0, "Max", 34, 96),
            (
                BtnId::AttNat,
                cur_db <= 50.0 && cur_db > 15.0,
                "20 dB",
                102,
                164,
            ),
            (BtnId::AttLight, cur_db <= 15.0, "12 dB", 170, 232),
        ];
        for (id, active, lbl, x0, x1) in atts {
            let r = RECT {
                left: s(x0),
                top: s(392),
                right: s(x1),
                bottom: s(428),
            };
            app.hits.push(HitRect { id, rect: r });
            let fill = if active {
                COL_SKY_BG
            } else if app.hover_btn == Some(id) {
                COL_CARD_HOVER
            } else {
                COL_BG
            };
            draw_round_box(
                hdc,
                r,
                s(8),
                fill,
                if active { COL_SKY } else { COL_BORDER },
                1,
            );
            draw_text(
                hdc,
                f_btn,
                if active { COL_TEXT } else { COL_MUTED_TXT },
                r,
                lbl,
                DT_CENTER | DT_SINGLELINE | DT_VCENTER,
            );
        }

        let mixes = [
            (BtnId::Mix100, app.state.mix > 0.92, "100%", 250, 304),
            (
                BtnId::Mix85,
                app.state.mix <= 0.92 && app.state.mix > 0.77,
                "85%",
                310,
                364,
            ),
            (BtnId::Mix70, app.state.mix <= 0.77, "70%", 370, 426),
        ];
        for (id, active, lbl, x0, x1) in mixes {
            let r = RECT {
                left: s(x0),
                top: s(392),
                right: s(x1),
                bottom: s(428),
            };
            app.hits.push(HitRect { id, rect: r });
            let fill = if active {
                COL_SKY_BG
            } else if app.hover_btn == Some(id) {
                COL_CARD_HOVER
            } else {
                COL_BG
            };
            draw_round_box(
                hdc,
                r,
                s(8),
                fill,
                if active { COL_SKY } else { COL_BORDER },
                1,
            );
            draw_text(
                hdc,
                f_btn,
                if active { COL_TEXT } else { COL_MUTED_TXT },
                r,
                lbl,
                DT_CENTER | DT_SINGLELINE | DT_VCENTER,
            );
        }

        // Footer: Equalizer APO status + Hide to Tray / Quit
        let eq_status = match (app.eq_apo_installed, app.eq_apo_dll_installed) {
            (true, true) => "Equalizer APO: Installed · VST DLL ready",
            (true, false) => "Equalizer APO: Installed · Run Install-VST",
            (false, _) => "Equalizer APO: Not detected (see vst/README.md)",
        };
        draw_text(
            hdc,
            f_small,
            COL_MUTED_TXT,
            RECT {
                left: s(20),
                top: s(458),
                right: s(282),
                bottom: s(486),
            },
            eq_status,
            DT_LEFT | DT_SINGLELINE | DT_VCENTER,
        );

        let hide_r = RECT {
            left: s(286),
            top: s(456),
            right: s(378),
            bottom: s(486),
        };
        app.hits.push(HitRect {
            id: BtnId::HideTray,
            rect: hide_r,
        });
        draw_round_box(
            hdc,
            hide_r,
            s(8),
            if app.hover_btn == Some(BtnId::HideTray) {
                COL_CARD_HOVER
            } else {
                COL_CARD
            },
            COL_BORDER,
            1,
        );
        draw_text(
            hdc,
            f_small,
            COL_TEXT,
            hide_r,
            "Hide to Tray",
            DT_CENTER | DT_SINGLELINE | DT_VCENTER,
        );

        let quit_r = RECT {
            left: s(386),
            top: s(456),
            right: s(440),
            bottom: s(486),
        };
        app.hits.push(HitRect {
            id: BtnId::Quit,
            rect: quit_r,
        });
        draw_round_box(
            hdc,
            quit_r,
            s(8),
            if app.hover_btn == Some(BtnId::Quit) {
                COL_RED_BG
            } else {
                COL_CARD
            },
            if app.hover_btn == Some(BtnId::Quit) {
                COL_RED
            } else {
                COL_BORDER
            },
            1,
        );
        draw_text(
            hdc,
            f_small,
            COL_TEXT,
            quit_r,
            "Quit",
            DT_CENTER | DT_SINGLELINE | DT_VCENTER,
        );

        DeleteObject(f_title);
        DeleteObject(f_sub);
        DeleteObject(f_sec);
        DeleteObject(f_pad_big);
        DeleteObject(f_btn);
        DeleteObject(f_small);
    }
}

unsafe fn paint_hud_to_dc(app: &DeckApp, hdc: *mut std::ffi::c_void, w: i32, h: i32) {
    let dpi = app.dpi;
    let s = |v: i32| scale(v, dpi);
    let (bg, border, text) = if app.state.muted {
        (COL_RED_BG, COL_RED, "MIC MUTED · Ctrl+Alt+M".to_string())
    } else if !app.state.enabled {
        (
            COL_AMBER_BG,
            COL_AMBER,
            "AudioGuard · BYPASS (Raw Mic)".to_string(),
        )
    } else {
        let m = match app.state.mode {
            0 => "Speech",
            1 => "Universal",
            _ => "Singing v6",
        };
        let db = app.state.att_db();
        let att = if db > 50.0 {
            "Max"
        } else if db > 15.0 {
            "20 dB"
        } else {
            "12 dB"
        };
        (
            COL_GREEN_BG,
            COL_GREEN,
            format!("AudioGuard · ON · {m} · {att}"),
        )
    };
    unsafe {
        SetBkMode(hdc, TRANSPARENT as i32);
        let full = RECT {
            left: 0,
            top: 0,
            right: w,
            bottom: h,
        };
        draw_round_box(hdc, full, s(10), bg, border, s(2).max(1));
        let dot_br = CreateSolidBrush(border);
        let dot_pen = CreatePen(PS_SOLID, 1, border);
        let ob = SelectObject(hdc, dot_br);
        let op = SelectObject(hdc, dot_pen);
        Ellipse(hdc, s(14), h / 2 - s(5), s(24), h / 2 + s(5));
        SelectObject(hdc, ob);
        SelectObject(hdc, op);
        DeleteObject(dot_br);
        DeleteObject(dot_pen);

        let f = make_font(13, 700, dpi);
        draw_text(
            hdc,
            f,
            COL_TEXT,
            RECT {
                left: s(32),
                top: 0,
                right: w - s(10),
                bottom: h,
            },
            &text,
            DT_LEFT | DT_SINGLELINE | DT_VCENTER,
        );
        DeleteObject(f);
    }
}

fn save_bmp_preview(
    path: &Path,
    w: i32,
    h: i32,
    draw_fn: impl FnOnce(*mut std::ffi::c_void),
) -> Result<(), String> {
    let bmi = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: w,
            biHeight: -h,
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
        let screen = GetDC(ptr::null_mut());
        let mem = CreateCompatibleDC(screen);
        let bmp = CreateDIBSection(screen, &bmi, DIB_RGB_COLORS, &mut bits, ptr::null_mut(), 0);
        ReleaseDC(ptr::null_mut(), screen);
        if bmp.is_null() || bits.is_null() {
            DeleteDC(mem);
            return Err("CreateDIBSection failed".into());
        }
        let old = SelectObject(mem, bmp);
        draw_fn(mem);
        let row_bytes = (w * 4) as usize;
        let img_bytes = row_bytes * h as usize;
        let pixels = std::slice::from_raw_parts(bits as *const u8, img_bytes);

        let mut f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let file_size = 54u32 + img_bytes as u32;
        let mut hdr = [0u8; 54];
        hdr[0..2].copy_from_slice(b"BM");
        hdr[2..6].copy_from_slice(&file_size.to_le_bytes());
        hdr[10..14].copy_from_slice(&54u32.to_le_bytes());
        hdr[14..18].copy_from_slice(&40u32.to_le_bytes());
        hdr[18..22].copy_from_slice(&w.to_le_bytes());
        hdr[22..26].copy_from_slice(&(-h).to_le_bytes());
        hdr[26..28].copy_from_slice(&1u16.to_le_bytes());
        hdr[28..30].copy_from_slice(&32u16.to_le_bytes());
        hdr[34..38].copy_from_slice(&(img_bytes as u32).to_le_bytes());
        f.write_all(&hdr).map_err(|e| e.to_string())?;
        f.write_all(pixels).map_err(|e| e.to_string())?;

        SelectObject(mem, old);
        DeleteObject(bmp);
        DeleteDC(mem);
    }
    Ok(())
}

fn show_tray_menu(hwnd: HWND) {
    let st = APP
        .with(|c| c.borrow().as_ref().map(|a| a.state))
        .unwrap_or_default();
    unsafe {
        let menu = CreatePopupMenu();
        let add = |id: usize, label: &str, checked: bool| {
            let w = wide(label);
            let flags = MF_STRING | if checked { MF_CHECKED } else { MF_UNCHECKED };
            AppendMenuW(menu, flags, id, w.as_ptr());
        };
        add(MENU_SHOW, "Open AudioGuard Mic Deck", false);
        AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());
        add(MENU_TOGGLE, "Noise Filter Enabled (Ctrl+Alt+N)", st.enabled);
        add(MENU_MUTE, "Mute Physical Mic (Ctrl+Alt+M)", st.muted);
        AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());
        add(
            MENU_MODE_UNIV,
            "Mode: Universal (Speech + Sing)",
            st.mode == 1,
        );
        add(
            MENU_MODE_SPEECH,
            "Mode: Speech Only (DFN3-LL)",
            st.mode == 0,
        );
        add(
            MENU_MODE_SING,
            "Mode: Singing (Shield v6 SST)",
            st.mode == 2,
        );
        AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());
        let db = st.att_db();
        add(MENU_ATT_MAX, "Strength: Max (100 dB)", db > 50.0);
        add(
            MENU_ATT_NAT,
            "Strength: Natural (20 dB)",
            db <= 50.0 && db > 15.0,
        );
        add(MENU_ATT_LIGHT, "Strength: Light (12 dB)", db <= 15.0);
        AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());
        add(MENU_QUIT, "Quit AudioGuard Mic Deck", false);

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

        APP.with(|cell| {
            if let Some(app) = cell.borrow_mut().as_mut() {
                match cmd {
                    MENU_SHOW => {
                        ShowWindow(app.main_hwnd, SW_RESTORE);
                        SetForegroundWindow(app.main_hwnd);
                    }
                    MENU_TOGGLE => app.handle_action(BtnId::ToggleFilter, true),
                    MENU_MUTE => app.handle_action(BtnId::ToggleMute, true),
                    MENU_MODE_SPEECH => app.handle_action(BtnId::ModeSpeech, true),
                    MENU_MODE_UNIV => app.handle_action(BtnId::ModeUniv, true),
                    MENU_MODE_SING => app.handle_action(BtnId::ModeSing, true),
                    MENU_ATT_MAX => app.handle_action(BtnId::AttMax, true),
                    MENU_ATT_NAT => app.handle_action(BtnId::AttNat, true),
                    MENU_ATT_LIGHT => app.handle_action(BtnId::AttLight, true),
                    MENU_QUIT => app.handle_action(BtnId::Quit, false),
                    _ => {}
                }
            }
        });
    }
}

fn hit_test(app: &DeckApp, x: i32, y: i32) -> Option<BtnId> {
    for h in &app.hits {
        if x >= h.rect.left && x <= h.rect.right && y >= h.rect.top && y <= h.rect.bottom {
            return Some(h.id);
        }
    }
    None
}

unsafe extern "system" fn deck_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_PAINT => {
            let mut ps: PAINTSTRUCT = unsafe { std::mem::zeroed() };
            let hdc = unsafe { BeginPaint(hwnd, &mut ps) };
            let w = ps.rcPaint.right - ps.rcPaint.left;
            let h = ps.rcPaint.bottom - ps.rcPaint.top;
            if w > 0 && h > 0 {
                APP.with(|cell| {
                    if let Some(app) = cell.borrow_mut().as_mut() {
                        let cw = scale(BASE_W, app.dpi);
                        let ch = scale(BASE_H, app.dpi);
                        unsafe {
                            let mem = CreateCompatibleDC(hdc);
                            let bmp = CreateCompatibleBitmap(hdc, cw, ch);
                            let old = SelectObject(mem, bmp);
                            paint_deck_to_dc(app, mem, cw, ch);
                            BitBlt(hdc, 0, 0, cw, ch, mem, 0, 0, SRCCOPY);
                            SelectObject(mem, old);
                            DeleteObject(bmp);
                            DeleteDC(mem);
                        }
                    }
                });
            }
            unsafe { EndPaint(hwnd, &ps) };
            0
        }
        WM_MOUSEMOVE => {
            let x = (lparam & 0xFFFF) as i16 as i32;
            let y = ((lparam >> 16) & 0xFFFF) as i16 as i32;
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    let next = hit_test(app, x, y);
                    if next != app.hover_btn {
                        app.hover_btn = next;
                        unsafe { InvalidateRect(hwnd, ptr::null(), 0) };
                    }
                }
            });
            0
        }
        WM_LBUTTONDOWN => {
            let x = (lparam & 0xFFFF) as i16 as i32;
            let y = ((lparam >> 16) & 0xFFFF) as i16 as i32;
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut()
                    && let Some(id) = hit_test(app, x, y)
                {
                    app.handle_action(id, false);
                }
            });
            0
        }
        WM_HOTKEY => {
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    match wparam as i32 {
                        HK_TOGGLE => app.handle_action(BtnId::ToggleFilter, true),
                        HK_MODE => app.cycle_mode(),
                        HK_MUTE => app.handle_action(BtnId::ToggleMute, true),
                        HK_ATT => app.cycle_att(),
                        _ => {}
                    }
                }
            });
            0
        }
        WM_TIMER => {
            if wparam == TIMER_POLL {
                APP.with(|cell| {
                    if let Some(app) = cell.borrow_mut().as_mut() {
                        app.poll_telemetry();
                    }
                });
            }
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
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    app.poll_telemetry();
                }
            });
            0
        }
        WM_CLOSE => {
            // Hide to tray so hotkeys and HUD stay active like Stream Deck / Discord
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
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    app.remove_tray();
                    if !app.hud_hwnd.is_null() {
                        unsafe { DestroyWindow(app.hud_hwnd) };
                        app.hud_hwnd = ptr::null_mut();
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
    match msg {
        WM_PAINT => {
            let mut ps: PAINTSTRUCT = unsafe { std::mem::zeroed() };
            let hdc = unsafe { BeginPaint(hwnd, &mut ps) };
            APP.with(|cell| {
                if let Some(app) = cell.borrow().as_ref() {
                    let cw = scale(HUD_W, app.dpi);
                    let ch = scale(HUD_H, app.dpi);
                    unsafe {
                        let mem = CreateCompatibleDC(hdc);
                        let bmp = CreateCompatibleBitmap(hdc, cw, ch);
                        let old = SelectObject(mem, bmp);
                        paint_hud_to_dc(app, mem, cw, ch);
                        BitBlt(hdc, 0, 0, cw, ch, mem, 0, 0, SRCCOPY);
                        SelectObject(mem, old);
                        DeleteObject(bmp);
                        DeleteDC(mem);
                    }
                }
            });
            unsafe { EndPaint(hwnd, &ps) };
            0
        }
        WM_TIMER => {
            if wparam == TIMER_HUD_HIDE {
                let muted = APP.with(|c| c.borrow().as_ref().is_some_and(|a| a.state.muted));
                if !muted {
                    unsafe { ShowWindow(hwnd, SW_HIDE) };
                }
            }
            0
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

fn run_cli_cmd(args: &[String]) -> i32 {
    unsafe { AttachConsole(ATTACH_PARENT_PROCESS) };
    let ipc_dir = default_ipc_dir();
    let mut st = LiveControlState::read_from(&ipc_dir).unwrap_or_default();
    let cmd = args.first().map(String::as_str).unwrap_or("status");
    let mut changed = true;
    match cmd {
        "toggle" => st.enabled = !st.enabled,
        "on" => st.enabled = true,
        "off" | "bypass" => st.enabled = false,
        "mute" => st.muted = true,
        "unmute" => st.muted = false,
        "mute-toggle" => st.muted = !st.muted,
        "mode" => {
            match args.get(1).map(String::as_str).unwrap_or("next") {
                "speech" => st.mode = 0,
                "universal" | "univ" => st.mode = 1,
                "singing" | "sing" | "v6" => st.mode = 2,
                _ => st.mode = (st.mode + 1) % 3,
            }
            st.enabled = true;
        }
        "att" => match args.get(1).map(String::as_str).unwrap_or("next") {
            "max" | "100" => st.att_lim = 1.0,
            "natural" | "20" => st.att_lim = (20.0 - 6.0) / 94.0,
            "light" | "12" => st.att_lim = (12.0 - 6.0) / 94.0,
            _ => {
                let db = st.att_db();
                st.att_lim = if db > 50.0 {
                    (20.0 - 6.0) / 94.0
                } else if db > 15.0 {
                    (12.0 - 6.0) / 94.0
                } else {
                    1.0
                };
            }
        },
        "mix" => {
            if let Some(pct) = args.get(1).and_then(|s| s.parse::<f32>().ok()) {
                st.mix = (pct / 100.0).clamp(0.0, 1.0);
            }
        }
        "status" => changed = false,
        other => {
            eprintln!(
                "Unknown --cmd '{other}'. Use: toggle|on|off|mute|unmute|mute-toggle|mode|att|mix|status"
            );
            return 2;
        }
    }
    if changed {
        st.seq = st.seq.wrapping_add(1).max(1);
        if let Err(e) = st.write_to(&ipc_dir) {
            eprintln!("Failed to update live state: {e}");
            return 1;
        }
        // Wake running Deck window immediately if open
        let cls = wide(DECK_CLASS);
        let existing = unsafe { FindWindowW(cls.as_ptr(), ptr::null()) };
        if !existing.is_null() {
            unsafe { PostMessageW(existing, WM_SYNC_STATE, 0, 0) };
        }
    }
    let telem = LiveTelemetry::read_from(&ipc_dir);
    let live = telem.is_some_and(LiveTelemetry::is_fresh);
    println!(
        "seq={} enabled={} muted={} mode={} mix={:.0}% att_db={:.0} vst_live={}",
        st.seq,
        st.enabled,
        st.muted,
        st.mode_name(),
        st.mix * 100.0,
        st.att_db(),
        live
    );
    0
}

fn main() {
    unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
    let args: Vec<String> = std::env::args().skip(1).collect();

    if let Some(pos) = args.iter().position(|a| a == "--cmd") {
        std::process::exit(run_cli_cmd(&args[pos + 1..]));
    }

    if let Some(pos) = args.iter().position(|a| a == "--screenshot") {
        let out_dir = PathBuf::from(args.get(pos + 1).map_or(".", String::as_str));
        let mut app = DeckApp::new(default_ipc_dir());
        app.dpi = 96;
        app.in_vu = 0.68;
        app.out_vu = 0.42;
        let deck_bmp = out_dir.join("deck_preview.bmp");
        let hud_bmp = out_dir.join("hud_preview.bmp");
        let _ = save_bmp_preview(&deck_bmp, BASE_W, BASE_H, |dc| unsafe {
            paint_deck_to_dc(&mut app, dc, BASE_W, BASE_H);
        });
        let _ = save_bmp_preview(&hud_bmp, HUD_W, HUD_H, |dc| unsafe {
            paint_hud_to_dc(&app, dc, HUD_W, HUD_H);
        });
        app.state.muted = true;
        let hud_mute_bmp = out_dir.join("hud_muted_preview.bmp");
        let _ = save_bmp_preview(&hud_mute_bmp, HUD_W, HUD_H, |dc| unsafe {
            paint_hud_to_dc(&app, dc, HUD_W, HUD_H);
        });
        return;
    }

    let start_minimized = args.iter().any(|a| a == "--minimized");

    // Single-instance mutex: if already running, bring existing window to front
    let mtx_name = wide("Local\\AudioGuardMicDeck_SingleInstance");
    unsafe {
        let _h = CreateMutexW(ptr::null(), 1, mtx_name.as_ptr());
        if windows_sys::Win32::Foundation::GetLastError()
            == windows_sys::Win32::Foundation::ERROR_ALREADY_EXISTS
        {
            let cls = wide(DECK_CLASS);
            let existing = FindWindowW(cls.as_ptr(), ptr::null());
            if !existing.is_null() {
                ShowWindow(existing, SW_RESTORE);
                SetForegroundWindow(existing);
            }
            return;
        }
    }

    let hinst = unsafe { GetModuleHandleW(ptr::null()) };
    let cls_w = wide(DECK_CLASS);
    let hud_w = wide(HUD_CLASS);
    let title_w = wide("AudioGuard Mic Deck");
    let hud_title_w = wide("AudioGuard HUD");

    unsafe {
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            style: 0,
            lpfnWndProc: Some(deck_wnd_proc),
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: hinst,
            hIcon: ptr::null_mut(),
            hCursor: LoadCursorW(ptr::null_mut(), IDC_ARROW),
            hbrBackground: ptr::null_mut(),
            lpszMenuName: ptr::null(),
            lpszClassName: cls_w.as_ptr(),
            hIconSm: ptr::null_mut(),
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

        let mut app = DeckApp::new(default_ipc_dir());
        let hwnd = CreateWindowExW(
            0,
            cls_w.as_ptr(),
            title_w.as_ptr(),
            WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
            120,
            120,
            BASE_W + 16,
            BASE_H + 39,
            ptr::null_mut(),
            ptr::null_mut(),
            hinst,
            ptr::null(),
        );
        let dpi = GetDpiForWindow(hwnd).max(96);
        app.dpi = dpi;
        app.main_hwnd = hwnd;

        // Resize to exact DPI-scaled client size
        let win_w = scale(BASE_W, dpi) + 16;
        let win_h = scale(BASE_H, dpi) + 39;
        windows_sys::Win32::UI::WindowsAndMessaging::SetWindowPos(
            hwnd,
            ptr::null_mut(),
            0,
            0,
            win_w,
            win_h,
            windows_sys::Win32::UI::WindowsAndMessaging::SWP_NOMOVE
                | windows_sys::Win32::UI::WindowsAndMessaging::SWP_NOZORDER,
        );

        let mut work = RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1080,
        };
        SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut work as *mut RECT).cast(), 0);
        let hw = scale(HUD_W, dpi);
        let hh = scale(HUD_H, dpi);
        let hud_hwnd = CreateWindowExW(
            WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TRANSPARENT,
            hud_w.as_ptr(),
            hud_title_w.as_ptr(),
            WS_POPUP,
            work.right - hw - scale(20, dpi),
            work.top + scale(20, dpi),
            hw,
            hh,
            ptr::null_mut(),
            ptr::null_mut(),
            hinst,
            ptr::null(),
        );
        SetLayeredWindowAttributes(hud_hwnd, 0, 238, LWA_ALPHA);
        app.hud_hwnd = hud_hwnd;
        app.update_tray(true);

        // Register global streamer hotkeys (Ctrl+Alt+N/S/M/A)
        let mods = MOD_CONTROL | MOD_ALT | MOD_NOREPEAT;
        RegisterHotKey(hwnd, HK_TOGGLE, mods, b'N' as u32);
        RegisterHotKey(hwnd, HK_MODE, mods, b'S' as u32);
        RegisterHotKey(hwnd, HK_MUTE, mods, b'M' as u32);
        RegisterHotKey(hwnd, HK_ATT, mods, b'A' as u32);
        SetTimer(hwnd, TIMER_POLL, 60, None);

        let show_muted = app.state.muted;
        APP.with(|cell| *cell.borrow_mut() = Some(app));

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
