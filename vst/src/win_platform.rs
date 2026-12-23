//! Shared Win32 OS integration helpers for AudioGuard Desktop & Setup.
//!
//! Isolates OS theme detection (`AppsUseLightTheme`), UI locale detection (`VI`/`EN`),
//! reduced-motion query, DWM chrome theming, ClearType GDI text sink, and prefs storage.

use std::ffi::OsStr;
use std::fs;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;

use windows_sys::Win32::Foundation::{COLORREF, HWND, RECT};
use windows_sys::Win32::Graphics::Dwm::{
    DWMWA_BORDER_COLOR, DWMWA_CAPTION_COLOR, DWMWA_TEXT_COLOR, DWMWA_USE_IMMERSIVE_DARK_MODE,
    DWMWA_WINDOW_CORNER_PREFERENCE, DwmSetWindowAttribute,
};
use windows_sys::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CLEARTYPE_QUALITY, CLIP_DEFAULT_PRECIS,
    CreateCompatibleBitmap, CreateDIBSection, CreateFontW, DEFAULT_CHARSET, DEFAULT_PITCH,
    DIB_RGB_COLORS, DT_CENTER, DT_LEFT, DT_NOPREFIX, DT_RIGHT, DT_SINGLELINE, DT_VCENTER,
    DT_WORDBREAK, DeleteObject, DrawTextW, FF_DONTCARE, GetDC, HDC, HFONT, OUT_DEFAULT_PRECIS,
    ReleaseDC, SelectObject, SetBkMode, SetTextColor, TRANSPARENT,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateIconIndirect, HICON, ICONINFO, SPI_GETCLIENTAREAANIMATION, SystemParametersInfoW,
};

use crate::ui::color::{Palette, Rgb, ThemePref};
use crate::ui::deck_view::{TextAlign, TextSink, TextStyle, scale_px};
use crate::ui::i18n::Lang;
use crate::ui::state::SystemStatus;
use crate::ui::surface::RectI;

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

const HKEY_CURRENT_USER: isize = 0x8000_0001u32 as isize;
const RRF_RT_REG_DWORD: u32 = 0x0000_0010;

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
    let Ok(txt) = fs::read_to_string(app_dir.join("prefs.ini")) else {
        return (None, None);
    };
    let mut lang = None;
    let mut theme = None;
    for line in txt.lines() {
        if let Some((k, v)) = line.split_once('=') {
            match k.trim() {
                "lang" => lang = Lang::parse(v),
                "theme" => theme = ThemePref::parse(v),
                _ => {}
            }
        }
    }
    (lang, theme)
}

pub fn save_prefs(app_dir: &Path, lang: Lang, theme: ThemePref) {
    let _ = fs::create_dir_all(app_dir);
    let _ = fs::write(
        app_dir.join("prefs.ini"),
        format!("lang={}\ntheme={}\n", lang.code(), theme.as_str()),
    );
}

fn has_ll_models(dir: &Path) -> bool {
    dir.join("enc.onnx").is_file()
        && dir.join("erb_dec.onnx").is_file()
        && dir.join("df_dec.onnx").is_file()
}

pub fn probe_system_status(app_dir: &Path) -> SystemStatus {
    let eq = Path::new(r"C:\Program Files\EqualizerAPO");
    let eq_apo_installed = eq.is_dir();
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

pub fn create_status_icon(c: Rgb) -> HICON {
    let sz = 32i32;
    let mut px = vec![0u32; (sz * sz) as usize];
    for y in 0..sz {
        for x in 0..sz {
            let dx = x as f32 + 0.5 - 16.0;
            let dy = y as f32 + 0.5 - 16.0;
            let d = dx.hypot(dy);
            let ring = (2.8 - (d - 11.2).abs()).clamp(0.0, 1.0);
            let core = (1.0 - (d / 5.2)).clamp(0.0, 1.0);
            let a = (ring * 0.96 + core * 0.85).min(1.0);
            if a > 0.01 {
                px[(y * sz + x) as usize] = c.pack_bgra((a * 255.0) as u8);
            }
        }
    }
    unsafe {
        let hdc = GetDC(ptr::null_mut());
        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: sz,
                biHeight: -sz,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                biSizeImage: 0,
                biXPelsPerMeter: 0,
                biYPelsPerMeter: 0,
                biClrUsed: 0,
                biClrImportant: 0,
            },
            bmiColors: [std::mem::zeroed()],
        };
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

pub struct GdiTextSink {
    pub hdc: HDC,
    pub dpi: u32,
}

impl TextSink for GdiTextSink {
    fn draw_text(
        &mut self,
        text: &str,
        rect: RectI,
        style: TextStyle,
        color: Rgb,
        align: TextAlign,
        wrap: bool,
    ) {
        let (face, pt, weight) = match style {
            TextStyle::DisplayLg => ("Segoe UI Variable Display", 23, 600),
            TextStyle::TitleMd => ("Segoe UI Variable Display", 17, 600),
            TextStyle::Body => ("Segoe UI Variable Text", 13, 400),
            TextStyle::LabelSm => ("Segoe UI Variable Text", 12, 600),
            TextStyle::Control => ("Segoe UI Variable Text", 13, 600),
            TextStyle::Micro => ("Segoe UI Variable Text", 11, 400),
            TextStyle::MicroBold => ("Segoe UI Variable Text", 11, 600),
        };
        draw_gdi_text(
            self.hdc,
            text,
            rect,
            scale_px(pt, self.dpi),
            weight,
            face,
            color,
            align,
            wrap,
        );
    }
}

#[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
pub fn draw_gdi_text(
    hdc: HDC,
    text: &str,
    rect: RectI,
    px: i32,
    weight: i32,
    face: &str,
    color: Rgb,
    align: TextAlign,
    wrap: bool,
) {
    let face_w = wide(face);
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
        let font: HFONT = CreateFontW(
            -px,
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
        );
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
        DeleteObject(font);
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
                _ => (st.mode + 1) % 3,
            };
            st.enabled = true;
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
    model: &crate::ui::state::DeckModel,
    dpi: u32,
    show: bool,
) {
    use crate::ui::deck_view::{HUD_H, HUD_W, paint_hud};
    use crate::ui::surface::Surface;
    use windows_sys::Win32::Foundation::{POINT, SIZE};
    use windows_sys::Win32::Graphics::Gdi::{
        AC_SRC_ALPHA, AC_SRC_OVER, BLENDFUNCTION, CreateCompatibleDC, DeleteDC,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        SW_SHOWNOACTIVATE, ShowWindow, ULW_ALPHA, UpdateLayeredWindow,
    };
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
            let mut sink = GdiTextSink { hdc: mem, dpi };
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
