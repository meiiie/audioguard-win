//! Shared Win32 OS integration helpers + retained GDI backbuffer & font cache.
//!
//! Eliminates per-frame `CreateDIBSection` and `CreateFontW` kernel churn, and draws
//! The Wiii Lab's Neko Peek inside status-ringed tray/window icons.

use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;

use windows_sys::Win32::Foundation::{COLORREF, HWND, POINT, RECT, SIZE};
use windows_sys::Win32::Graphics::Dwm::{
    DWMWA_BORDER_COLOR, DWMWA_CAPTION_COLOR, DWMWA_TEXT_COLOR, DWMWA_USE_IMMERSIVE_DARK_MODE,
    DWMWA_WINDOW_CORNER_PREFERENCE, DwmSetWindowAttribute,
};
use windows_sys::Win32::Graphics::Gdi::{
    AC_SRC_ALPHA, AC_SRC_OVER, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BLENDFUNCTION,
    CLEARTYPE_QUALITY, CLIP_DEFAULT_PRECIS, CreateCompatibleBitmap, CreateCompatibleDC,
    CreateDIBSection, CreateFontW, DEFAULT_CHARSET, DEFAULT_PITCH, DIB_RGB_COLORS, DT_CENTER,
    DT_LEFT, DT_NOPREFIX, DT_RIGHT, DT_SINGLELINE, DT_VCENTER, DT_WORDBREAK, DeleteDC,
    DeleteObject, DrawTextW, FF_DONTCARE, GdiFlush, GetDC, HBITMAP, HDC, HFONT, HGDIOBJ,
    OUT_DEFAULT_PRECIS, ReleaseDC, SelectObject, SetBkMode, SetTextColor, TRANSPARENT,
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    TME_LEAVE, TRACKMOUSEEVENT, TrackMouseEvent,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateIconIndirect, FindWindowW, HICON, HWND_NOTOPMOST, HWND_TOPMOST, ICONINFO, IDC_ARROW,
    IDC_HAND, LoadCursorW, PostMessageW, SPI_GETCLIENTAREAANIMATION, SW_RESTORE, SW_SHOW,
    SW_SHOWNOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_SHOWWINDOW, SetCursor, SetForegroundWindow,
    SetWindowPos, ShowWindow, SystemParametersInfoW, ULW_ALPHA, UpdateLayeredWindow,
};

use crate::ui::brand::{NekoPose, draw_neko_mark};
use crate::ui::color::{Palette, Rgb, ThemePref};
use crate::ui::deck_view::{HUD_H, HUD_W, TextAlign, TextSink, TextStyle, paint_hud, scale_px};
use crate::ui::i18n::Lang;
use crate::ui::state::{DeckModel, SystemStatus};
use crate::ui::surface::{RectI, Surface};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetUserDefaultUILanguage() -> u16;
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
pub const WM_WAKE_WINDOW: u32 = 0x8003; // WM_APP + 3

/// Notifies Windows Explorer to refresh cached executable/shortcut icons immediately.
pub fn refresh_shell_icons() {
    unsafe { SHChangeNotify(0x0800_0000, 0, ptr::null(), ptr::null()) };
}

/// Reliably restores and brings a window (even one hidden to tray or behind Explorer) to front.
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

pub fn wide(s: &str) -> Vec<u16> {
    OsStr::new(s).encode_wide().chain(Some(0)).collect()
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

pub fn load_prefs(app_dir: &Path) -> (Option<Lang>, Option<ThemePref>) {
    let p = crate::deck_bridge::load_app_prefs(app_dir);
    (p.lang, p.theme)
}

pub fn save_prefs(app_dir: &Path, lang: Lang, theme: ThemePref) {
    let p = crate::deck_bridge::load_app_prefs(app_dir);
    crate::deck_bridge::save_app_prefs(app_dir, &p, lang, theme);
}

fn has_ll_models(dir: &Path) -> bool {
    dir.join("enc.onnx").is_file()
        && dir.join("erb_dec.onnx").is_file()
        && dir.join("df_dec.onnx").is_file()
}

pub fn probe_system_status(app_dir: &Path) -> SystemStatus {
    let eq = Path::new(r"C:\Program Files\EqualizerAPO");
    let eq_apo_installed = eq.is_dir();
    let eq_apo_mic_hooked = eq_apo_installed && crate::deck_bridge::has_eqapo_capture_hook();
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

pub const WM_MOUSELEAVE: u32 = 0x02A3;

/// Requests a `WM_MOUSELEAVE` notification once the pointer exits `hwnd`.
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

/// Switches the active Win32 cursor between pointing hand (interactive) and default arrow.
pub fn set_pointer_cursor(hand: bool) {
    unsafe {
        let id = if hand { IDC_HAND } else { IDC_ARROW };
        let cur = LoadCursorW(ptr::null_mut(), id);
        if !cur.is_null() {
            SetCursor(cur);
        }
    }
}

pub fn make_topdown_dib(w: i32, h: i32) -> BITMAPINFO {
    BITMAPINFO {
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
    }
}

/// Persistent 32-bit DIB section + memory DC avoiding per-frame GDI allocations.
pub struct RetainedDib {
    pub dc: HDC,
    pub bmp: HBITMAP,
    old_obj: HGDIOBJ,
    pub bits: *mut u32,
    pub w: i32,
    pub h: i32,
}

impl Default for RetainedDib {
    fn default() -> Self {
        Self {
            dc: ptr::null_mut(),
            bmp: ptr::null_mut(),
            old_obj: ptr::null_mut(),
            bits: ptr::null_mut(),
            w: 0,
            h: 0,
        }
    }
}

impl RetainedDib {
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn ensure(&mut self, target_dc: HDC, w: i32, h: i32) -> bool {
        let w = w.max(1);
        let h = h.max(1);
        if self.w == w && self.h == h && !self.dc.is_null() && !self.bits.is_null() {
            return true;
        }
        self.destroy();
        unsafe {
            let dc = CreateCompatibleDC(target_dc);
            if dc.is_null() {
                return false;
            }
            let bmi = make_topdown_dib(w, h);
            let mut bits: *mut std::ffi::c_void = ptr::null_mut();
            let bmp = CreateDIBSection(
                target_dc,
                &bmi,
                DIB_RGB_COLORS,
                &mut bits,
                ptr::null_mut(),
                0,
            );
            if bmp.is_null() || bits.is_null() {
                DeleteDC(dc);
                return false;
            }
            let old = SelectObject(dc, bmp);
            self.dc = dc;
            self.bmp = bmp;
            self.old_obj = old;
            self.bits = bits as *mut u32;
            self.w = w;
            self.h = h;
            true
        }
    }

    pub fn flush_gdi(&self) {
        unsafe { GdiFlush() };
    }

    pub fn pixels_mut(&mut self) -> Option<&mut [u32]> {
        if self.bits.is_null() || self.w <= 0 || self.h <= 0 {
            return None;
        }
        self.flush_gdi();
        Some(unsafe { std::slice::from_raw_parts_mut(self.bits, (self.w * self.h) as usize) })
    }

    pub fn destroy(&mut self) {
        unsafe {
            if !self.dc.is_null() {
                if !self.old_obj.is_null() {
                    SelectObject(self.dc, self.old_obj);
                }
                if !self.bmp.is_null() {
                    DeleteObject(self.bmp);
                }
                DeleteDC(self.dc);
            }
        }
        // Reset fields directly (never `*self = Self::default()`, which invokes `Drop` recursively!).
        self.dc = ptr::null_mut();
        self.bmp = ptr::null_mut();
        self.old_obj = ptr::null_mut();
        self.bits = ptr::null_mut();
        self.w = 0;
        self.h = 0;
    }
}

impl Drop for RetainedDib {
    fn drop(&mut self) {
        self.destroy();
    }
}

/// Pre-created ClearType HFONT set per DPI — zero `CreateFontW` calls during painting.
pub struct FontCache {
    dpi: u32,
    fonts: [HFONT; 7],
}

impl FontCache {
    pub fn new(dpi: u32) -> Self {
        let specs = [
            ("Segoe UI Variable Display", 23, 600), // DisplayLg
            ("Segoe UI Variable Display", 17, 600), // TitleMd
            ("Segoe UI Variable Text", 13, 400),    // Body
            ("Segoe UI Variable Text", 12, 600),    // LabelSm
            ("Segoe UI Variable Text", 13, 600),    // Control
            ("Segoe UI Variable Text", 11, 400),    // Micro
            ("Segoe UI Variable Text", 11, 600),    // MicroBold
        ];
        let mut fonts = [ptr::null_mut(); 7];
        for (i, &(face, pt, weight)) in specs.iter().enumerate() {
            let face_w = wide(face);
            fonts[i] = unsafe {
                CreateFontW(
                    -scale_px(pt, dpi),
                    0,
                    0,
                    0,
                    weight,
                    0,
                    0,
                    0,
                    u32::from(DEFAULT_CHARSET),
                    u32::from(OUT_DEFAULT_PRECIS),
                    u32::from(CLIP_DEFAULT_PRECIS),
                    u32::from(CLEARTYPE_QUALITY),
                    u32::from(DEFAULT_PITCH | FF_DONTCARE),
                    face_w.as_ptr(),
                )
            };
        }
        Self { dpi, fonts }
    }

    pub fn ensure_dpi(&mut self, dpi: u32) {
        if self.dpi != dpi {
            *self = Self::new(dpi);
        }
    }

    pub fn get(&self, style: TextStyle) -> HFONT {
        match style {
            TextStyle::DisplayLg => self.fonts[0],
            TextStyle::TitleMd => self.fonts[1],
            TextStyle::Body => self.fonts[2],
            TextStyle::LabelSm => self.fonts[3],
            TextStyle::Control => self.fonts[4],
            TextStyle::Micro => self.fonts[5],
            TextStyle::MicroBold => self.fonts[6],
        }
    }
}

impl Drop for FontCache {
    fn drop(&mut self) {
        for f in &mut self.fonts {
            if !f.is_null() {
                unsafe { DeleteObject(*f) };
                *f = ptr::null_mut();
            }
        }
    }
}

pub struct GdiTextSink<'a> {
    pub hdc: HDC,
    pub fonts: &'a FontCache,
}

impl<'a> TextSink for GdiTextSink<'a> {
    fn draw_text(
        &mut self,
        text: &str,
        rect: RectI,
        style: TextStyle,
        color: Rgb,
        align: TextAlign,
        wrap: bool,
    ) {
        draw_with_hfont(
            self.hdc,
            text,
            rect,
            self.fonts.get(style),
            color,
            align,
            wrap,
        );
    }
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn draw_with_hfont(
    hdc: HDC,
    text: &str,
    rect: RectI,
    font: HFONT,
    color: Rgb,
    align: TextAlign,
    wrap: bool,
) {
    let txt_w = wide(text);
    let mut rc = RECT {
        left: rect.left,
        top: rect.top,
        right: rect.right,
        bottom: rect.bottom,
    };
    let mut flags = DT_NOPREFIX
        | match align {
            TextAlign::Left => DT_LEFT,
            TextAlign::Center => DT_CENTER,
            TextAlign::Right => DT_RIGHT,
        };
    if wrap {
        flags |= DT_WORDBREAK;
    } else {
        flags |= DT_SINGLELINE | DT_VCENTER;
    }
    unsafe {
        let old = SelectObject(hdc, font);
        SetTextColor(hdc, color.to_colorref());
        SetBkMode(hdc, TRANSPARENT as i32);
        DrawTextW(
            hdc,
            txt_w.as_ptr(),
            (txt_w.len() - 1) as i32,
            &mut rc,
            flags,
        );
        SelectObject(hdc, old);
    }
}

/// Renders a crisp 32x32 The Wiii Lab Neko Peek icon framed by a state-colored acoustic ring
/// for Windows Taskbar & System Tray (`BRAND_SYSTEM.md` §3).
pub fn create_status_icon(ring_col: Rgb) -> HICON {
    let sz = 32i32;
    let mut px = vec![0u32; (sz * sz) as usize];
    // 1. Rounded charcoal squircle base + crisp status acoustic ring
    for y in 0..sz {
        for x in 0..sz {
            let nx = (x as f32 + 0.5 - 16.0) / 14.5;
            let ny = (y as f32 + 0.5 - 16.0) / 14.5;
            let sq = (nx.abs().powi(4) + ny.abs().powi(4)).powf(0.25);
            let cov = ((1.0 - sq) * 14.5 + 0.5).clamp(0.0, 1.0);
            if cov > 0.01 {
                let is_ring = (sq - 0.91).abs() < 0.095;
                let base = if is_ring {
                    Rgb(36, 36, 36).lerp_srgb(ring_col, 0.85)
                } else {
                    Rgb(36, 36, 36)
                };
                px[(y * sz + x) as usize] = base.pack_bgra((cov * 255.0).round() as u8);
            }
        }
    }
    // 2. Render canonical Neko Peek on-dark cleanly inside the squircle (preserving alpha!)
    let mut tmp = vec![Rgb(36, 36, 36).pack_bgra(0xFF); (sz * sz) as usize];
    {
        let mut s = Surface {
            w: sz,
            h: sz,
            px: &mut tmp,
        };
        draw_neko_mark(&mut s, 16.0, 16.0, 23.0, true, NekoPose::Peek, 0.0, 1.0);
    }
    for i in 0..px.len() {
        let a = px[i] >> 24;
        if a > 0 && tmp[i] != Rgb(36, 36, 36).pack_bgra(0xFF) {
            px[i] = (tmp[i] & 0x00FF_FFFF) | (a << 24);
        }
    }
    unsafe {
        let hdc = GetDC(ptr::null_mut());
        let bmi = make_topdown_dib(sz, sz);
        let mut bits: *mut std::ffi::c_void = ptr::null_mut();
        let hbm = CreateDIBSection(hdc, &bmi, DIB_RGB_COLORS, &mut bits, ptr::null_mut(), 0);
        if !bits.is_null() {
            ptr::copy_nonoverlapping(px.as_ptr(), bits as *mut u32, px.len());
        }
        let hmask = CreateCompatibleBitmap(hdc, sz, sz);
        let ii = ICONINFO {
            fIcon: 1,
            xHotspot: 0,
            yHotspot: 0,
            hbmMask: hmask,
            hbmColor: hbm,
        };
        let icon = CreateIconIndirect(&ii);
        DeleteObject(hbm);
        DeleteObject(hmask);
        ReleaseDC(ptr::null_mut(), hdc);
        icon
    }
}

pub fn run_deck_cli_cmd(args: &[String], deck_class: &str, wm_sync: u32) -> i32 {
    use crate::ipc::{LiveControlState, LiveTelemetry, default_ipc_dir};
    use windows_sys::Win32::System::Console::{ATTACH_PARENT_PROCESS, AttachConsole};
    use windows_sys::Win32::UI::WindowsAndMessaging::{FindWindowW, PostMessageW};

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
            st.mode = match args.get(1).map(String::as_str).unwrap_or("next") {
                "0" | "speech" | "voice" => 0,
                "1" | "universal" | "univ" | "balanced" => 1,
                "2" | "singing" | "sing" | "v6" => 2,
                "3" | "v7" | "sing7" | "mrtsrc" => 3,
                _ => (st.mode + 1) % 4,
            };
            st.enabled = true;
        }
        "cough" => {
            st.cough_guard = match args.get(1).map(String::as_str).unwrap_or("toggle") {
                "on" | "1" | "true" => true,
                "off" | "0" | "false" => false,
                _ => !st.cough_guard,
            };
        }
        "model" => {
            st.model_slot = match args.get(1).map(String::as_str).unwrap_or("stock") {
                "1" | "h4" | "beta" => 1,
                _ => 0,
            };
        }
        "att" => {
            st.att_lim = match args.get(1).map(String::as_str).unwrap_or("next") {
                "max" | "full" | "100" => 1.0,
                "natural" | "20" => (20.0 - 6.0) / 94.0,
                "light" | "12" => (12.0 - 6.0) / 94.0,
                _ => {
                    if st.att_db() > 50.0 {
                        (20.0 - 6.0) / 94.0
                    } else if st.att_db() > 15.0 {
                        (12.0 - 6.0) / 94.0
                    } else {
                        1.0
                    }
                }
            };
        }
        "mix" => {
            if let Some(pct) = args.get(1).and_then(|s| s.parse::<f32>().ok()) {
                st.mix = (pct / 100.0).clamp(0.0, 1.0);
            }
        }
        "status" => changed = false,
        other => {
            eprintln!("Unknown --cmd '{other}'.");
            return 2;
        }
    }
    if changed {
        st.seq = st.seq.wrapping_add(1).max(1);
        if let Err(e) = st.write_to(&ipc_dir) {
            eprintln!("Failed to update live state: {e}");
            return 1;
        }
        let cls = wide(deck_class);
        let existing = unsafe { FindWindowW(cls.as_ptr(), ptr::null()) };
        if !existing.is_null() {
            unsafe { PostMessageW(existing, wm_sync, 0, 0) };
        }
    }
    let live = LiveTelemetry::read_from(&ipc_dir).is_some_and(LiveTelemetry::is_fresh);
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
    let hw = scale_px(HUD_W, dpi);
    let hh = scale_px(HUD_H, dpi);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_dib_ensure_resize_and_destroy_do_not_recurse() {
        let mut dib = RetainedDib::default();
        dib.destroy();
        let hdc = unsafe { GetDC(ptr::null_mut()) };
        assert!(dib.ensure(hdc, 64, 48));
        assert_eq!(dib.pixels_mut().as_deref().map(<[u32]>::len), Some(64 * 48));
        assert!(dib.ensure(hdc, 96, 72));
        assert_eq!(dib.pixels_mut().as_deref().map(<[u32]>::len), Some(96 * 72));
        dib.destroy();
        unsafe { ReleaseDC(ptr::null_mut(), hdc) };
    }
}
