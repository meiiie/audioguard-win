//! AudioGuard Mic Deck: native Win32 luminous obsidian control panel, system tray,
//! global streamer hotkeys, per-pixel anti-aliased floating corner HUD, and macro CLI
//! for `audioguard_vst.dll`.

#![windows_subsystem = "windows"]

use audioguard_vst::ipc::{LiveControlState, LiveTelemetry, default_ipc_dir};
use std::cell::RefCell;
use std::f32::consts::TAU;
use std::ffi::OsStr;
use std::fs::File;
use std::io::Write;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;
use windows_sys::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM};
use windows_sys::Win32::Graphics::Dwm::{
    DWMWA_BORDER_COLOR, DWMWA_CAPTION_COLOR, DWMWA_TEXT_COLOR, DWMWA_USE_IMMERSIVE_DARK_MODE,
    DWMWA_WINDOW_CORNER_PREFERENCE, DwmSetWindowAttribute,
};
use windows_sys::Win32::Graphics::Gdi::{
    AC_SRC_ALPHA, AC_SRC_OVER, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BLENDFUNCTION, BeginPaint,
    BitBlt, CLEARTYPE_QUALITY, CLIP_DEFAULT_PRECIS, CreateCompatibleBitmap, CreateCompatibleDC,
    CreateDIBSection, CreateFontW, DEFAULT_CHARSET, DEFAULT_PITCH, DIB_RGB_COLORS, DT_CENTER,
    DT_LEFT, DT_RIGHT, DT_SINGLELINE, DT_VCENTER, DeleteDC, DeleteObject, DrawTextW, EndPaint,
    FF_DONTCARE, GetDC, HFONT, InvalidateRect, OUT_DEFAULT_PRECIS, PAINTSTRUCT, ReleaseDC, SRCCOPY,
    SelectObject, SetBkMode, SetTextColor, TRANSPARENT,
};
use windows_sys::Win32::System::Console::{ATTACH_PARENT_PROCESS, AttachConsole};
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
use windows_sys::Win32::UI::Shell::{
    NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY, NOTIFYICONDATAW,
    Shell_NotifyIconW,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreateIconIndirect, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyIcon,
    DestroyMenu, DestroyWindow, DispatchMessageW, FindWindowW, GetCursorPos, GetMessageW, HICON,
    ICON_BIG, ICON_SMALL, ICONINFO, IDC_ARROW, IsWindowVisible, LoadCursorW, MF_CHECKED,
    MF_SEPARATOR, MF_STRING, MF_UNCHECKED, MSG, PostMessageW, PostQuitMessage, RegisterClassExW,
    SPI_GETCLIENTAREAANIMATION, SPI_GETWORKAREA, SW_HIDE, SW_RESTORE, SW_SHOW, SW_SHOWNOACTIVATE,
    SWP_NOMOVE, SWP_NOZORDER, SetForegroundWindow, SetTimer, SetWindowPos, ShowWindow,
    SystemParametersInfoW, TPM_BOTTOMALIGN, TPM_LEFTALIGN, TPM_RETURNCMD, TrackPopupMenu,
    TranslateMessage, ULW_ALPHA, UpdateLayeredWindow, WM_APP, WM_CLOSE, WM_DESTROY, WM_HOTKEY,
    WM_KEYDOWN, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE, WM_PAINT, WM_RBUTTONUP, WM_SETICON,
    WM_TIMER, WNDCLASSEXW, WS_CAPTION, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
    WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_MINIMIZEBOX, WS_POPUP, WS_SYSMENU,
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

const BASE_W: i32 = 420;
const BASE_H: i32 = 640;
const HUD_W: i32 = 304;
const HUD_H: i32 = 48;

const DECK_CLASS: &str = "AudioGuardMicDeckWindow";
const HUD_CLASS: &str = "AudioGuardMicDeckHud";

// Midnight Obsidian & Bioluminescent Sapphire palette (WCAG AA >= 4.5:1 text, >= 3:1 controls)
#[derive(Clone, Copy)]
struct Rgb(u8, u8, u8);

impl Rgb {
    const fn to_colorref(self) -> COLORREF {
        (self.0 as u32) | ((self.1 as u32) << 8) | ((self.2 as u32) << 16)
    }
}

const BG_OBSIDIAN: Rgb = Rgb(4, 8, 18); // #040812
const SURFACE_PILL: Rgb = Rgb(10, 17, 33); // #0A1121
const SURFACE_HOVER: Rgb = Rgb(17, 29, 54); // #111D36
const BORDER_HAIR: Rgb = Rgb(26, 42, 72); // #1A2A48
const BORDER_SUBTLE: Rgb = Rgb(18, 30, 54); // #121E36

const INK_PRIMARY: Rgb = Rgb(244, 248, 255); // #F4F8FF (>17:1 on obsidian)
const INK_SECONDARY: Rgb = Rgb(146, 166, 196); // #92A6C4 (~7.5:1 on obsidian)
const INK_MUTED: Rgb = Rgb(118, 139, 170); // #768BAA (~5.4:1 on obsidian)

const SAPPHIRE_DEEP: Rgb = Rgb(29, 78, 216); // #1D4ED8
const SAPPHIRE_MID: Rgb = Rgb(14, 165, 233); // #0EA5E9
const SAPPHIRE_BRIGHT: Rgb = Rgb(56, 189, 248); // #38BDF8
const SAPPHIRE_ICE: Rgb = Rgb(224, 244, 255); // #E0F4FF
const SAPPHIRE_FILL: Rgb = Rgb(15, 36, 72); // #0F2448

const TEAL_DEEP: Rgb = Rgb(13, 148, 136); // #0D9488
const TEAL_BRIGHT: Rgb = Rgb(45, 212, 191); // #2DD4BF
const TEAL_ICE: Rgb = Rgb(204, 251, 241); // #CCFBF1

const AMBER_DEEP: Rgb = Rgb(180, 83, 9); // #B45309
const AMBER_BRIGHT: Rgb = Rgb(251, 191, 36); // #FBBF24
const AMBER_ICE: Rgb = Rgb(254, 243, 199); // #FEF3C7
const AMBER_FILL: Rgb = Rgb(48, 26, 8); // #301A08

const CRIMSON_DEEP: Rgb = Rgb(185, 28, 28); // #B91C1C
const CRIMSON_BRIGHT: Rgb = Rgb(248, 113, 113); // #F87171
const CRIMSON_ICE: Rgb = Rgb(254, 226, 226); // #FEE2E2
const CRIMSON_FILL: Rgb = Rgb(54, 13, 18); // #360D12

const FOCUS_RING: Rgb = Rgb(125, 211, 252); // #7DD3FC

#[derive(Clone, Copy, PartialEq, Eq)]
enum BtnId {
    ToggleFilter,
    ToggleMute,
    HideTray,
    ModeSpeech,
    ModeUniv,
    ModeSing,
    AttMax,
    AttNat,
    AttLight,
    Mix100,
    Mix85,
    Mix70,
    Quit,
}

const TAB_ORDER: &[BtnId] = &[
    BtnId::ToggleFilter,
    BtnId::ToggleMute,
    BtnId::HideTray,
    BtnId::ModeSpeech,
    BtnId::ModeUniv,
    BtnId::ModeSing,
    BtnId::AttMax,
    BtnId::AttNat,
    BtnId::AttLight,
    BtnId::Mix100,
    BtnId::Mix85,
    BtnId::Mix70,
    BtnId::Quit,
];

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
    anim_phase: f32,
    poll_ticks: u32,
    reduced_motion: bool,
    main_hwnd: HWND,
    hud_hwnd: HWND,
    tray_icon: HICON,
    app_icon: HICON,
    tray_color_key: u8,
    hover_btn: Option<BtnId>,
    focus_btn: Option<BtnId>,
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

fn query_reduced_motion() -> bool {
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
        format!("{:.0} dB", 20.0 * peak.log10())
    }
}

// ============================================================================
// Pure-Rust Anti-Aliased 32-bit BGRA Luminous Graphics Surface
// ============================================================================

struct Surface<'a> {
    w: i32,
    h: i32,
    px: &'a mut [u32],
}

#[inline]
fn pack_bgra(r: u8, g: u8, b: u8, a: u8) -> u32 {
    ((a as u32) << 24) | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
}

#[inline]
fn clamp_u8(v: f32) -> u8 {
    v.clamp(0.0, 255.0) as u8
}

#[inline]
fn sdf_round_rect(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, r: f32) -> f32 {
    let qx = (px - cx).abs() - (hx - r);
    let qy = (py - cy).abs() - (hy - r);
    let ox = qx.max(0.0);
    let oy = qy.max(0.0);
    (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - r
}

#[inline]
fn dist_point_seg(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len2 = dx * dx + dy * dy;
    if len2 <= 1e-6 {
        return ((px - x0) * (px - x0) + (py - y0) * (py - y0)).sqrt();
    }
    let t = (((px - x0) * dx + (py - y0) * dy) / len2).clamp(0.0, 1.0);
    let qx = x0 + t * dx;
    let qy = y0 + t * dy;
    ((px - qx) * (px - qx) + (py - qy) * (py - qy)).sqrt()
}

impl<'a> Surface<'a> {
    fn clear(&mut self, c: Rgb, alpha: u8) {
        let p = pack_bgra(c.0, c.1, c.2, alpha);
        self.px.fill(p);
    }

    #[inline]
    fn blend_px(&mut self, x: i32, y: i32, c: Rgb, a: f32) {
        if x < 0 || y < 0 || x >= self.w || y >= self.h || a <= 0.002 {
            return;
        }
        let a = a.min(1.0);
        let idx = (y * self.w + x) as usize;
        let dst = self.px[idx];
        let dr = ((dst >> 16) & 0xFF) as f32;
        let dg = ((dst >> 8) & 0xFF) as f32;
        let db = (dst & 0xFF) as f32;
        let inv = 1.0 - a;
        let nr = clamp_u8(dr * inv + c.0 as f32 * a);
        let ng = clamp_u8(dg * inv + c.1 as f32 * a);
        let nb = clamp_u8(db * inv + c.2 as f32 * a);
        self.px[idx] = pack_bgra(nr, ng, nb, 0xFF);
    }

    #[inline]
    fn add_px(&mut self, x: i32, y: i32, c: Rgb, a: f32) {
        if x < 0 || y < 0 || x >= self.w || y >= self.h || a <= 0.002 {
            return;
        }
        let idx = (y * self.w + x) as usize;
        let dst = self.px[idx];
        let dr = ((dst >> 16) & 0xFF) as f32;
        let dg = ((dst >> 8) & 0xFF) as f32;
        let db = (dst & 0xFF) as f32;
        let nr = clamp_u8(dr + c.0 as f32 * a);
        let ng = clamp_u8(dg + c.1 as f32 * a);
        let nb = clamp_u8(db + c.2 as f32 * a);
        self.px[idx] = pack_bgra(nr, ng, nb, 0xFF);
    }

    fn radial_glow(&mut self, cx: f32, cy: f32, radius: f32, c: Rgb, peak_a: f32, power: f32) {
        let x0 = ((cx - radius).floor() as i32).max(0);
        let y0 = ((cy - radius).floor() as i32).max(0);
        let x1 = ((cx + radius).ceil() as i32).min(self.w - 1);
        let y1 = ((cy + radius).ceil() as i32).min(self.h - 1);
        let inv_r = 1.0 / radius.max(1.0);
        for y in y0..=y1 {
            let dy = (y as f32 + 0.5 - cy) * inv_r;
            let dy2 = dy * dy;
            for x in x0..=x1 {
                let dx = (x as f32 + 0.5 - cx) * inv_r;
                let d2 = dx * dx + dy2;
                if d2 < 1.0 {
                    let fall = (1.0 - d2.sqrt()).powf(power);
                    self.add_px(x, y, c, peak_a * fall);
                }
            }
        }
    }

    fn fill_circle(&mut self, cx: f32, cy: f32, radius: f32, c: Rgb, alpha: f32) {
        let x0 = ((cx - radius - 1.5).floor() as i32).max(0);
        let y0 = ((cy - radius - 1.5).floor() as i32).max(0);
        let x1 = ((cx + radius + 1.5).ceil() as i32).min(self.w - 1);
        let y1 = ((cy + radius + 1.5).ceil() as i32).min(self.h - 1);
        for y in y0..=y1 {
            let dy = y as f32 + 0.5 - cy;
            for x in x0..=x1 {
                let dx = x as f32 + 0.5 - cx;
                let d = (dx * dx + dy * dy).sqrt() - radius;
                let cov = (0.5 - d).clamp(0.0, 1.0);
                if cov > 0.0 {
                    self.blend_px(x, y, c, cov * alpha);
                }
            }
        }
    }

    fn stroke_circle(&mut self, cx: f32, cy: f32, radius: f32, width: f32, c: Rgb, alpha: f32) {
        let half = width * 0.5;
        let pad = half + 1.5;
        let x0 = ((cx - radius - pad).floor() as i32).max(0);
        let y0 = ((cy - radius - pad).floor() as i32).max(0);
        let x1 = ((cx + radius + pad).ceil() as i32).min(self.w - 1);
        let y1 = ((cy + radius + pad).ceil() as i32).min(self.h - 1);
        for y in y0..=y1 {
            let dy = y as f32 + 0.5 - cy;
            for x in x0..=x1 {
                let dx = x as f32 + 0.5 - cx;
                let d = ((dx * dx + dy * dy).sqrt() - radius).abs() - half;
                let cov = (0.5 - d).clamp(0.0, 1.0);
                if cov > 0.0 {
                    self.blend_px(x, y, c, cov * alpha);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn round_rect(
        &mut self,
        r: RECT,
        radius: f32,
        fill: Option<(Rgb, f32)>,
        stroke: Option<(Rgb, f32, f32)>,
    ) {
        let cx = (r.left + r.right) as f32 * 0.5;
        let cy = (r.top + r.bottom) as f32 * 0.5;
        let hx = ((r.right - r.left) as f32 * 0.5).max(1.0);
        let hy = ((r.bottom - r.top) as f32 * 0.5).max(1.0);
        let rad = radius.min(hx).min(hy);
        let pad = stroke.map_or(1.5, |(_, w, _)| w + 1.5);
        let x0 = ((r.left as f32 - pad).floor() as i32).max(0);
        let y0 = ((r.top as f32 - pad).floor() as i32).max(0);
        let x1 = ((r.right as f32 + pad).ceil() as i32).min(self.w - 1);
        let y1 = ((r.bottom as f32 + pad).ceil() as i32).min(self.h - 1);

        for y in y0..=y1 {
            let py = y as f32 + 0.5;
            for x in x0..=x1 {
                let px = x as f32 + 0.5;
                let d = sdf_round_rect(px, py, cx, cy, hx, hy, rad);
                if let Some((fc, fa)) = fill {
                    let cov = (0.5 - d).clamp(0.0, 1.0);
                    if cov > 0.0 {
                        self.blend_px(x, y, fc, cov * fa);
                    }
                }
                if let Some((sc, sw, sa)) = stroke {
                    let sd = (d + sw * 0.5).abs() - sw * 0.5;
                    let cov = (0.5 - sd).clamp(0.0, 1.0);
                    if cov > 0.0 {
                        self.blend_px(x, y, sc, cov * sa);
                    }
                }
            }
        }
    }

    /// Smooth top-edge specular rim inside a rounded surface (gives quiet obsidian glass depth).
    fn top_specular_rim(&mut self, r: RECT, radius: f32, c: Rgb, alpha: f32) {
        let x_start = (r.left as f32 + radius * 0.7).ceil() as i32;
        let x_end = (r.right as f32 - radius * 0.7).floor() as i32;
        let y = r.top;
        if x_end <= x_start || y < 0 || y >= self.h {
            return;
        }
        let span = (x_end - x_start) as f32;
        for x in x_start..=x_end {
            let t = (x - x_start) as f32 / span;
            let env = (t * std::f32::consts::PI).sin();
            self.add_px(x, y, c, alpha * env);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn stroke_seg(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        half_w: f32,
        soft: f32,
        c: Rgb,
        alpha: f32,
        additive: bool,
    ) {
        let pad = half_w + soft + 1.0;
        let min_x = (x0.min(x1) - pad).floor().max(0.0) as i32;
        let max_x = (x0.max(x1) + pad).ceil().min((self.w - 1) as f32) as i32;
        let min_y = (y0.min(y1) - pad).floor().max(0.0) as i32;
        let max_y = (y0.max(y1) + pad).ceil().min((self.h - 1) as f32) as i32;
        let inv_soft = 1.0 / soft.max(0.5);
        for y in min_y..=max_y {
            let py = y as f32 + 0.5;
            for x in min_x..=max_x {
                let px = x as f32 + 0.5;
                let d = dist_point_seg(px, py, x0, y0, x1, y1);
                if d < half_w + soft {
                    let cov = if d <= half_w {
                        1.0
                    } else {
                        let t = 1.0 - (d - half_w) * inv_soft;
                        t * t * (3.0 - 2.0 * t)
                    };
                    if additive {
                        self.add_px(x, y, c, cov * alpha);
                    } else {
                        self.blend_px(x, y, c, cov * alpha);
                    }
                }
            }
        }
    }

    fn hline(&mut self, x0: i32, x1: i32, y: i32, c: Rgb, alpha: f32) {
        if y < 0 || y >= self.h {
            return;
        }
        let a = x0.max(0);
        let b = x1.min(self.w - 1);
        for x in a..=b {
            self.blend_px(x, y, c, alpha);
        }
    }
}

// ============================================================================
// Vector Icons & Bioluminescent Acoustic Harmonic Orb
// ============================================================================

fn draw_icon_mic(surf: &mut Surface<'_>, cx: f32, cy: f32, s: f32, color: Rgb, muted: bool) {
    // Condenser mic capsule (rounded pill)
    let cap = RECT {
        left: (cx - 4.4 * s).round() as i32,
        top: (cy - 11.5 * s).round() as i32,
        right: (cx + 4.4 * s).round() as i32,
        bottom: (cy + 1.5 * s).round() as i32,
    };
    surf.round_rect(cap, 4.4 * s, Some((color, 0.96)), None);

    // U-cradle arc (180 degrees underneath capsule)
    let arc_r = 8.2 * s;
    let arc_cy = cy - 2.0 * s;
    let steps = 22;
    let stroke_hw = 1.05 * s;
    for i in 0..steps {
        let a0 = std::f32::consts::PI * (i as f32 / steps as f32);
        let a1 = std::f32::consts::PI * ((i + 1) as f32 / steps as f32);
        surf.stroke_seg(
            cx + arc_r * a0.cos(),
            arc_cy + arc_r * a0.sin(),
            cx + arc_r * a1.cos(),
            arc_cy + arc_r * a1.sin(),
            stroke_hw,
            0.9,
            color,
            0.95,
            false,
        );
    }
    // Stem + base
    surf.stroke_seg(
        cx,
        arc_cy + arc_r,
        cx,
        cy + 10.6 * s,
        stroke_hw,
        0.9,
        color,
        0.95,
        false,
    );
    surf.stroke_seg(
        cx - 5.2 * s,
        cy + 10.6 * s,
        cx + 5.2 * s,
        cy + 10.6 * s,
        stroke_hw,
        0.9,
        color,
        0.95,
        false,
    );

    if muted {
        // Dark cutout behind slash for unmistakable muted silhouette
        surf.stroke_seg(
            cx - 10.5 * s,
            cy - 10.5 * s,
            cx + 10.5 * s,
            cy + 10.5 * s,
            2.3 * s,
            1.0,
            CRIMSON_FILL,
            0.95,
            false,
        );
        surf.stroke_seg(
            cx - 10.5 * s,
            cy - 10.5 * s,
            cx + 10.5 * s,
            cy + 10.5 * s,
            1.15 * s,
            0.9,
            CRIMSON_ICE,
            0.98,
            false,
        );
    }
}

fn draw_icon_wave(surf: &mut Surface<'_>, cx: f32, cy: f32, s: f32, color: Rgb, active: bool) {
    let heights = [4.0f32, 8.5, 11.5, 7.5, 4.5];
    let pitch = 4.2 * s;
    let hw = 1.05 * s;
    for (i, &h) in heights.iter().enumerate() {
        let x = cx + (i as f32 - 2.0) * pitch;
        let hh = h * s * if active { 1.0 } else { 0.72 };
        surf.stroke_seg(x, cy - hh, x, cy + hh, hw, 0.9, color, 0.95, false);
    }
    if !active {
        surf.stroke_seg(
            cx - 9.5 * s,
            cy + 8.5 * s,
            cx + 9.5 * s,
            cy - 8.5 * s,
            1.1 * s,
            0.9,
            AMBER_ICE,
            0.92,
            false,
        );
    }
}

fn draw_icon_tray(surf: &mut Surface<'_>, cx: f32, cy: f32, s: f32, color: Rgb) {
    let hw = 1.0 * s;
    // Down chevron into dock line
    surf.stroke_seg(
        cx,
        cy - 7.5 * s,
        cx,
        cy + 2.2 * s,
        hw,
        0.9,
        color,
        0.92,
        false,
    );
    surf.stroke_seg(
        cx - 4.8 * s,
        cy - 2.2 * s,
        cx,
        cy + 2.8 * s,
        hw,
        0.9,
        color,
        0.92,
        false,
    );
    surf.stroke_seg(
        cx + 4.8 * s,
        cy - 2.2 * s,
        cx,
        cy + 2.8 * s,
        hw,
        0.9,
        color,
        0.92,
        false,
    );
    surf.stroke_seg(
        cx - 7.5 * s,
        cy + 7.2 * s,
        cx + 7.5 * s,
        cy + 7.2 * s,
        hw,
        0.9,
        color,
        0.92,
        false,
    );
}

/// Rasterize a closed or open polyline into a continuous scalar min-distance field (`box_w x box_h`),
/// eliminating vertex-overlap beading completely so multi-pass optical bloom renders like a GPU shader.
#[allow(clippy::too_many_arguments)]
fn rasterize_polyline_sdf(
    pts: &[(f32, f32)],
    box_x0: i32,
    box_y0: i32,
    box_w: i32,
    box_h: i32,
    max_r: f32,
    dist: &mut [f32],
) {
    dist.fill(max_r + 2.0);
    for seg in pts.windows(2) {
        let (x0, y0) = seg[0];
        let (x1, y1) = seg[1];
        let pad = max_r + 1.0;
        let lx0 = ((x0.min(x1) - pad).floor() as i32 - box_x0).max(0);
        let lx1 = ((x0.max(x1) + pad).ceil() as i32 - box_x0).min(box_w - 1);
        let ly0 = ((y0.min(y1) - pad).floor() as i32 - box_y0).max(0);
        let ly1 = ((y0.max(y1) + pad).ceil() as i32 - box_y0).min(box_h - 1);
        for ly in ly0..=ly1 {
            let py = (box_y0 + ly) as f32 + 0.5;
            let row = (ly * box_w) as usize;
            for lx in lx0..=lx1 {
                let px = (box_x0 + lx) as f32 + 0.5;
                let d = dist_point_seg(px, py, x0, y0, x1, y1);
                let cell = &mut dist[row + lx as usize];
                if d < *cell {
                    *cell = d;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_harmonic_orb(
    surf: &mut Surface<'_>,
    cx: f32,
    cy: f32,
    s: f32,
    phase: f32,
    in_vu: f32,
    out_vu: f32,
    state: LiveControlState,
    live: bool,
) {
    let (deep, mid, bright, ice) = if state.muted {
        (CRIMSON_DEEP, CRIMSON_DEEP, CRIMSON_BRIGHT, CRIMSON_ICE)
    } else if !state.enabled {
        (AMBER_DEEP, AMBER_DEEP, AMBER_BRIGHT, AMBER_ICE)
    } else if state.mode == 0 {
        (SAPPHIRE_DEEP, TEAL_DEEP, TEAL_BRIGHT, TEAL_ICE)
    } else {
        (SAPPHIRE_DEEP, SAPPHIRE_MID, SAPPHIRE_BRIGHT, SAPPHIRE_ICE)
    };

    let energy = if state.muted {
        0.06
    } else if live {
        (0.28 + in_vu * 0.72).clamp(0.24, 1.0)
    } else {
        0.34
    };
    let clean_energy = if state.muted {
        0.03
    } else if live {
        (0.18 + out_vu * 0.75).clamp(0.16, 1.0)
    } else {
        0.24
    };

    // 1. Soft radial atmospheric depth directly on obsidian canvas (no enclosing box)
    surf.radial_glow(cx, cy, 146.0 * s, deep, 0.24 + 0.14 * energy, 2.2);
    surf.radial_glow(
        cx + 14.0 * s,
        cy - 12.0 * s,
        94.0 * s,
        mid,
        0.13 + 0.10 * clean_energy,
        2.4,
    );

    // Subtle dark obsidian acoustic core disc so center label/icon reads with >= 10:1 contrast
    surf.fill_circle(cx, cy, 52.0 * s, BG_OBSIDIAN, 0.62);

    // 2. Three interwoven silky liquid-light harmonic loops via exact continuous SDF
    const SEGS: usize = 160;
    let base_r = 72.0 * s;
    let halo_r = 12.5 * s;
    let box_pad = (base_r * 1.38 + halo_r).ceil() as i32;
    let bx0 = (cx.floor() as i32 - box_pad).max(0);
    let by0 = (cy.floor() as i32 - box_pad).max(0);
    let bx1 = (cx.ceil() as i32 + box_pad).min(surf.w - 1);
    let by1 = (cy.ceil() as i32 + box_pad).min(surf.h - 1);
    let bw = (bx1 - bx0 + 1).max(1);
    let bh = (by1 - by0 + 1).max(1);
    let mut dist = vec![0.0f32; (bw * bh) as usize];

    let strand_cfgs: [(f32, f32, f32, f32, f32, f32); 3] = if state.muted {
        [
            (0.97, 2.6, 1.1, 0.0, 0.72, 0.90),
            (0.89, 1.8, 1.2, 2.1, 0.48, 0.65),
            (1.04, 2.2, 0.9, 4.2, 0.36, 0.55),
        ]
    } else {
        [
            (1.02, 10.8 * energy, 4.8 * energy, 0.0, 1.00, 1.00),
            (0.93, 8.6 * energy, 5.8 * clean_energy, 2.09, 0.84, 0.85),
            (1.09, 7.2 * energy, 4.2 * energy, 4.18, 0.62, 0.70),
        ]
    };

    let mut pts = [(0.0f32, 0.0f32); SEGS + 1];
    for (si, &(r_mul, a2, a3, off, intensity, core_mul)) in strand_cfgs.iter().enumerate() {
        let dir = if si % 2 == 0 { 1.0 } else { -1.0 };
        let t = phase * (0.75 + 0.22 * si as f32) * dir + off;
        let l5 = if state.mode == 2 && !state.muted {
            3.0 * energy
        } else {
            1.3 * energy
        };
        for (i, pt) in pts.iter_mut().enumerate() {
            let th = TAU * (i as f32 / SEGS as f32);
            let wobble = a2 * s * (2.0 * th + t).sin()
                + a3 * s * (3.0 * th - t * 1.35 + off).cos()
                + l5 * s * (5.0 * th + t * 0.8).sin();
            let rad = base_r * r_mul + wobble;
            *pt = (cx + rad * 1.05 * th.cos(), cy + rad * 0.95 * th.sin());
        }

        rasterize_polyline_sdf(&pts, bx0, by0, bw, bh, halo_r, &mut dist);

        // Single-pass continuous optical bloom per pixel (zero beading!)
        for ly in 0..bh {
            let y = by0 + ly;
            let row = (ly * bw) as usize;
            for lx in 0..bw {
                let d = dist[row + lx as usize];
                if d >= halo_r {
                    continue;
                }
                let x = bx0 + lx;
                let u_halo = (1.0 - d / halo_r).max(0.0);
                let a_halo = u_halo * u_halo * u_halo * 0.34 * intensity;
                if a_halo > 0.003 {
                    surf.add_px(x, y, deep, a_halo);
                }
                let body_r = 4.6 * s;
                if d < body_r {
                    let u = 1.0 - d / body_r;
                    surf.add_px(x, y, mid, u * u * 0.56 * intensity);
                }
                let crown_r = 2.0 * s;
                if d < crown_r {
                    let u = 1.0 - d / crown_r;
                    let sm = u * u * (3.0 - 2.0 * u);
                    surf.add_px(x, y, bright, sm * 0.85 * intensity);
                }
                let core_r = 0.95 * s;
                if d < core_r && core_mul > 0.65 {
                    let u = 1.0 - d / core_r;
                    surf.add_px(x, y, ice, u * 0.72 * core_mul);
                }
            }
        }
    }

    // 3. Continuous dual horizontal acoustic ribbon below orb (Raw ghost vs Clean luminous)
    let wave_y = cy + 104.0 * s;
    let wave_x0 = cx - 154.0 * s;
    let wave_w = 308.0 * s;
    const WSEGS: usize = 96;
    let raw_amp = if live {
        (2.8 + in_vu * 13.5) * s
    } else {
        3.4 * s
    };
    let clean_amp = if state.muted {
        0.35 * s
    } else if live {
        (1.8 + out_vu * 11.5) * s
    } else {
        2.2 * s
    };

    let mut raw_pts = [(0.0f32, 0.0f32); WSEGS + 1];
    let mut cln_pts = [(0.0f32, 0.0f32); WSEGS + 1];
    for i in 0..=WSEGS {
        let u = i as f32 / WSEGS as f32;
        let env = (u * std::f32::consts::PI).sin().powf(1.55);
        let x = wave_x0 + u * wave_w;
        raw_pts[i] = (
            x,
            wave_y
                + env
                    * raw_amp
                    * ((u * 13.0 + phase * 1.4).sin() * 0.65
                        + (u * 23.0 - phase * 2.1).cos() * 0.35),
        );
        cln_pts[i] = (
            x,
            wave_y
                + env
                    * clean_amp
                    * ((u * 9.0 + phase * 1.1).sin() * 0.72
                        + (u * 17.0 - phase * 1.6).cos() * 0.28),
        );
    }

    let w_halo = 6.5 * s;
    let wy0 = (wave_y - raw_amp.max(clean_amp) - w_halo - 2.0)
        .floor()
        .max(0.0) as i32;
    let wy1 = (wave_y + raw_amp.max(clean_amp) + w_halo + 2.0)
        .ceil()
        .min((surf.h - 1) as f32) as i32;
    let wx0 = (wave_x0 - w_halo).floor().max(0.0) as i32;
    let wx1 = (wave_x0 + wave_w + w_halo).ceil().min((surf.w - 1) as f32) as i32;
    let wbw = (wx1 - wx0 + 1).max(1);
    let wbh = (wy1 - wy0 + 1).max(1);
    let mut wdist = vec![0.0f32; (wbw * wbh) as usize];

    rasterize_polyline_sdf(&raw_pts, wx0, wy0, wbw, wbh, 3.0 * s, &mut wdist);
    for ly in 0..wbh {
        let y = wy0 + ly;
        let row = (ly * wbw) as usize;
        for lx in 0..wbw {
            let d = wdist[row + lx as usize];
            if d < 1.8 * s {
                let u = 1.0 - d / (1.8 * s);
                surf.blend_px(wx0 + lx, y, INK_MUTED, u * u * 0.42);
            }
        }
    }

    rasterize_polyline_sdf(&cln_pts, wx0, wy0, wbw, wbh, w_halo, &mut wdist);
    for ly in 0..wbh {
        let y = wy0 + ly;
        let row = (ly * wbw) as usize;
        for lx in 0..wbw {
            let d = wdist[row + lx as usize];
            if d >= w_halo {
                continue;
            }
            let x = wx0 + lx;
            let uh = 1.0 - d / w_halo;
            surf.add_px(x, y, mid, uh * uh * uh * 0.45);
            let cr = 1.75 * s;
            if d < cr {
                let u = 1.0 - d / cr;
                surf.add_px(x, y, bright, u * u * (3.0 - 2.0 * u) * 0.90);
            }
            let ir = 0.85 * s;
            if d < ir {
                let u = 1.0 - d / ir;
                surf.add_px(x, y, ice, u * 0.68);
            }
        }
    }
}

// ============================================================================
// Anti-Aliased App & System Tray Icon (Luminous Sapphire / Status Ring)
// ============================================================================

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
                    let outer_cov = (14.6 - d).clamp(0.0, 1.0);
                    if outer_cov > 0.0 {
                        // Deep obsidian disc + luminous glowing status ring + center core dot
                        let ring = (1.0 - ((d - 10.6).abs() / 2.2)).clamp(0.0, 1.0);
                        let core = (4.6 - d).clamp(0.0, 1.0);
                        let glow = (ring * 0.95 + core * 0.85).min(1.0);
                        let pr = clamp_u8(BG_OBSIDIAN.0 as f32 * (1.0 - glow) + r as f32 * glow);
                        let pg = clamp_u8(BG_OBSIDIAN.1 as f32 * (1.0 - glow) + g as f32 * glow);
                        let pb = clamp_u8(BG_OBSIDIAN.2 as f32 * (1.0 - glow) + b as f32 * glow);
                        let pa = clamp_u8(outer_cov * 255.0);
                        px[idx] = pack_bgra(pr, pg, pb, pa);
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

// ============================================================================
// App State, Telemetry, Tray & Hotkeys
// ============================================================================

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
            anim_phase: 0.6,
            poll_ticks: 0,
            reduced_motion: query_reduced_motion(),
            main_hwnd: ptr::null_mut(),
            hud_hwnd: ptr::null_mut(),
            tray_icon: ptr::null_mut(),
            app_icon: ptr::null_mut(),
            tray_color_key: 255,
            hover_btn: None,
            focus_btn: None,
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
                update_hud_layered(self);
                unsafe { ShowWindow(self.hud_hwnd, SW_SHOWNOACTIVATE) };
            } else if show_hud {
                update_hud_layered(self);
                unsafe {
                    ShowWindow(self.hud_hwnd, SW_SHOWNOACTIVATE);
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

    fn step_focus(&mut self, reverse: bool) {
        let next = match self
            .focus_btn
            .and_then(|f| TAB_ORDER.iter().position(|&b| b == f))
        {
            Some(idx) => {
                if reverse {
                    if idx == 0 {
                        TAB_ORDER.len() - 1
                    } else {
                        idx - 1
                    }
                } else {
                    (idx + 1) % TAB_ORDER.len()
                }
            }
            None => 0,
        };
        self.focus_btn = Some(TAB_ORDER[next]);
        if !self.main_hwnd.is_null() {
            unsafe { InvalidateRect(self.main_hwnd, ptr::null(), 0) };
        }
    }

    fn poll_telemetry(&mut self) {
        self.poll_ticks = self.poll_ticks.wrapping_add(1);
        let visible = !self.main_hwnd.is_null() && unsafe { IsWindowVisible(self.main_hwnd) != 0 };
        // When hidden in tray, poll IPC every ~130 ms to keep idle CPU near 0%
        if !visible && !self.poll_ticks.is_multiple_of(4) {
            return;
        }

        let mut need_redraw = false;
        if let Some(ext) = LiveControlState::read_from(&self.ipc_dir)
            && ext.seq != self.state.seq
        {
            self.state = ext;
            self.update_tray(false);
            need_redraw = true;
            if !self.hud_hwnd.is_null() {
                update_hud_layered(self);
                unsafe {
                    ShowWindow(self.hud_hwnd, SW_SHOWNOACTIVATE);
                    if !self.state.muted {
                        SetTimer(self.hud_hwnd, TIMER_HUD_HIDE, 1600, None);
                    }
                }
            }
        }

        if self.poll_ticks.is_multiple_of(2) || need_redraw {
            self.telem = LiveTelemetry::read_from(&self.ipc_dir);
        }

        let (target_in, target_out) = if let Some(t) = self.telem
            && t.is_fresh()
        {
            (peak_to_norm(t.in_peak), peak_to_norm(t.out_peak))
        } else {
            (0.0, 0.0)
        };
        let prev_in = self.in_vu;
        let prev_out = self.out_vu;
        self.in_vu = if target_in > self.in_vu {
            self.in_vu * 0.35 + target_in * 0.65
        } else {
            (self.in_vu * 0.86).max(target_in)
        };
        self.out_vu = if target_out > self.out_vu {
            self.out_vu * 0.35 + target_out * 0.65
        } else {
            (self.out_vu * 0.86).max(target_out)
        };
        if (self.in_vu - prev_in).abs() > 0.004 || (self.out_vu - prev_out).abs() > 0.004 {
            need_redraw = true;
        }

        if visible && !self.reduced_motion {
            let speed = if self.state.muted {
                0.015
            } else if self.is_live() {
                0.055 + self.in_vu * 0.075
            } else {
                0.032
            };
            self.anim_phase = (self.anim_phase + speed) % TAU;
            need_redraw = true;
        }

        self.update_tray(false);
        if visible && need_redraw {
            unsafe { InvalidateRect(self.main_hwnd, ptr::null(), 0) };
        }
    }

    fn update_tray(&mut self, add: bool) {
        if self.main_hwnd.is_null() {
            return;
        }
        let (key, r, g, b) = if self.state.muted {
            (0u8, 248, 113, 113)
        } else if !self.state.enabled {
            (1u8, 251, 191, 36)
        } else if self.state.mode == 0 {
            (2u8, 45, 212, 191)
        } else {
            (3u8, 56, 189, 248)
        };

        if add || key != self.tray_color_key {
            let new_icon = create_status_icon(r, g, b);
            if !self.tray_icon.is_null() {
                unsafe { DestroyIcon(self.tray_icon) };
            }
            self.tray_icon = new_icon;
            self.tray_color_key = key;
        }

        let tip_str = if self.state.muted {
            "AudioGuard · MIC MUTED (Ctrl+Alt+M)".to_string()
        } else if !self.state.enabled {
            "AudioGuard · Bypass (Ctrl+Alt+N)".to_string()
        } else {
            format!(
                "AudioGuard · {} · {:.0} dB",
                self.state.mode_name(),
                self.state.att_db()
            )
        };

        let mut nid: NOTIFYICONDATAW = unsafe { std::mem::zeroed() };
        nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
        nid.hWnd = self.main_hwnd;
        nid.uID = 1;
        nid.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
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
        if !self.app_icon.is_null() {
            unsafe { DestroyIcon(self.app_icon) };
            self.app_icon = ptr::null_mut();
        }
    }
}

// ============================================================================
// ClearType Typography Helpers (Segoe UI Variable + Cascadia Mono)
// ============================================================================

unsafe fn make_font(name: &str, px: i32, weight: i32) -> HFONT {
    let face = wide(name);
    unsafe {
        CreateFontW(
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
            face.as_ptr(),
        )
    }
}

unsafe fn draw_text(
    hdc: windows_sys::Win32::Graphics::Gdi::HDC,
    text: &str,
    r: RECT,
    font: HFONT,
    color: Rgb,
    flags: u32,
) {
    let mut rc = r;
    let w = wide(text);
    unsafe {
        let old = SelectObject(hdc, font);
        SetTextColor(hdc, color.to_colorref());
        SetBkMode(hdc, TRANSPARENT as i32);
        DrawTextW(hdc, w.as_ptr(), (w.len() - 1) as i32, &mut rc, flags);
        SelectObject(hdc, old);
    }
}

// ============================================================================
// Main Deck Rendering (Luminous Obsidian Studio — Zero Nested Cards)
// ============================================================================

fn paint_deck_to_surface(
    app: &mut DeckApp,
    hdc: windows_sys::Win32::Graphics::Gdi::HDC,
    px: &mut [u32],
    w: i32,
    h: i32,
) {
    let dpi = app.dpi;
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale(v, dpi);
    app.hits.clear();

    let live = app.is_live();
    let mut surf = Surface { w, h, px };
    surf.clear(BG_OBSIDIAN, 0xFF);

    let pad = sc(24);
    let inner_w = w - pad * 2;

    // ------------------------------------------------------------------
    // 1. Calm Top Bar (compact < 9% height, no box border)
    // ------------------------------------------------------------------
    let badge_w = sc(126);
    let badge_h = sc(28);
    let badge_r = RECT {
        left: w - pad - badge_w,
        top: sc(20),
        right: w - pad,
        bottom: sc(20) + badge_h,
    };
    let (badge_dot, badge_bg, badge_border, badge_txt, badge_fg) = if app.state.muted {
        (
            CRIMSON_BRIGHT,
            CRIMSON_FILL,
            CRIMSON_BRIGHT,
            "MUTED",
            CRIMSON_ICE,
        )
    } else if live && !app.state.enabled {
        (AMBER_BRIGHT, AMBER_FILL, AMBER_BRIGHT, "BYPASS", AMBER_ICE)
    } else if live {
        let sr = app.telem.map_or(48, |t| t.sample_rate / 1000);
        (
            if app.state.mode == 0 {
                TEAL_BRIGHT
            } else {
                SAPPHIRE_BRIGHT
            },
            SAPPHIRE_FILL,
            SAPPHIRE_MID,
            if sr == 44 {
                "LIVE · 44 kHz"
            } else {
                "LIVE · 48 kHz"
            },
            SAPPHIRE_ICE,
        )
    } else {
        (
            INK_MUTED,
            SURFACE_PILL,
            BORDER_HAIR,
            "STANDBY",
            INK_SECONDARY,
        )
    };
    surf.round_rect(
        badge_r,
        badge_h as f32 * 0.5,
        Some((badge_bg, 0.92)),
        Some((badge_border, 1.0 * s, 0.72)),
    );
    surf.fill_circle(
        badge_r.left as f32 + 13.0 * s,
        (badge_r.top + badge_r.bottom) as f32 * 0.5,
        3.5 * s,
        badge_dot,
        1.0,
    );

    // ------------------------------------------------------------------
    // 2. Hero Centerpiece — Bioluminescent Harmonic Orb + Dual Wave Ribbon
    // ------------------------------------------------------------------
    let orb_cx = w as f32 * 0.5;
    let orb_cy = sc(170) as f32;
    draw_harmonic_orb(
        &mut surf,
        orb_cx,
        orb_cy,
        s,
        app.anim_phase,
        app.in_vu,
        app.out_vu,
        app.state,
        live,
    );

    // If muted, draw quiet centered muted-mic emblem inside orb core
    if app.state.muted {
        draw_icon_mic(
            &mut surf,
            orb_cx,
            orb_cy - 4.0 * s,
            1.05 * s,
            CRIMSON_BRIGHT,
            true,
        );
    }

    // ------------------------------------------------------------------
    // 3. Hero Primary Action Trio (Filter · Centered Luminous Mic · Tray)
    // ------------------------------------------------------------------
    let trio_cy = sc(356) as f32;
    let hero_r = 35.0 * s;
    let side_r = 25.0 * s;
    let side_dx = 108.0 * s;

    // 3a. Center Hero: Streamer Mic Live / Muted (Ctrl+Alt+M)
    let mute_rect = RECT {
        left: (orb_cx - hero_r - 4.0 * s).round() as i32,
        top: (trio_cy - hero_r - 4.0 * s).round() as i32,
        right: (orb_cx + hero_r + 4.0 * s).round() as i32,
        bottom: (trio_cy + hero_r + 24.0 * s).round() as i32,
    };
    app.hits.push(HitRect {
        id: BtnId::ToggleMute,
        rect: mute_rect,
    });
    let mute_hover = app.hover_btn == Some(BtnId::ToggleMute);
    let mute_focus = app.focus_btn == Some(BtnId::ToggleMute);
    let (mc_glow, mc_ring, mc_fill, mc_icon) = if app.state.muted {
        (
            CRIMSON_DEEP,
            CRIMSON_BRIGHT,
            if mute_hover {
                Rgb(78, 18, 25)
            } else {
                CRIMSON_FILL
            },
            CRIMSON_ICE,
        )
    } else {
        (
            SAPPHIRE_DEEP,
            SAPPHIRE_BRIGHT,
            if mute_hover {
                Rgb(21, 52, 102)
            } else {
                SAPPHIRE_FILL
            },
            SAPPHIRE_ICE,
        )
    };
    surf.radial_glow(
        orb_cx,
        trio_cy,
        hero_r * 1.85,
        mc_glow,
        if mute_hover { 0.42 } else { 0.30 },
        2.1,
    );
    surf.fill_circle(orb_cx, trio_cy, hero_r, mc_fill, 0.96);
    surf.stroke_circle(orb_cx, trio_cy, hero_r, 2.0 * s, mc_ring, 0.95);
    if mute_focus {
        surf.stroke_circle(orb_cx, trio_cy, hero_r + 4.5 * s, 2.0 * s, FOCUS_RING, 0.95);
    }
    draw_icon_mic(
        &mut surf,
        orb_cx,
        trio_cy,
        1.05 * s,
        mc_icon,
        app.state.muted,
    );

    // 3b. Left Companion: Noise Filter ON / BYPASS (Ctrl+Alt+N)
    let flt_cx = orb_cx - side_dx;
    let flt_rect = RECT {
        left: (flt_cx - side_r - 10.0 * s).round() as i32,
        top: (trio_cy - side_r - 4.0 * s).round() as i32,
        right: (flt_cx + side_r + 10.0 * s).round() as i32,
        bottom: (trio_cy + side_r + 34.0 * s).round() as i32,
    };
    app.hits.push(HitRect {
        id: BtnId::ToggleFilter,
        rect: flt_rect,
    });
    let flt_hover = app.hover_btn == Some(BtnId::ToggleFilter);
    let flt_focus = app.focus_btn == Some(BtnId::ToggleFilter);
    let (fc_fill, fc_ring, fc_icon) = if app.state.enabled {
        (
            if flt_hover {
                Rgb(17, 42, 68)
            } else {
                SURFACE_PILL
            },
            if app.state.mode == 0 {
                TEAL_BRIGHT
            } else {
                SAPPHIRE_BRIGHT
            },
            SAPPHIRE_ICE,
        )
    } else {
        (
            if flt_hover {
                Rgb(66, 36, 12)
            } else {
                AMBER_FILL
            },
            AMBER_BRIGHT,
            AMBER_ICE,
        )
    };
    surf.fill_circle(flt_cx, trio_cy, side_r, fc_fill, 0.96);
    surf.stroke_circle(flt_cx, trio_cy, side_r, 1.5 * s, fc_ring, 0.85);
    if flt_focus {
        surf.stroke_circle(flt_cx, trio_cy, side_r + 4.0 * s, 2.0 * s, FOCUS_RING, 0.95);
    }
    draw_icon_wave(
        &mut surf,
        flt_cx,
        trio_cy,
        0.92 * s,
        fc_icon,
        app.state.enabled,
    );

    // 3c. Right Companion: Hide to Tray (Esc)
    let tray_cx = orb_cx + side_dx;
    let tray_rect = RECT {
        left: (tray_cx - side_r - 10.0 * s).round() as i32,
        top: (trio_cy - side_r - 4.0 * s).round() as i32,
        right: (tray_cx + side_r + 10.0 * s).round() as i32,
        bottom: (trio_cy + side_r + 34.0 * s).round() as i32,
    };
    app.hits.push(HitRect {
        id: BtnId::HideTray,
        rect: tray_rect,
    });
    let tray_hover = app.hover_btn == Some(BtnId::HideTray);
    let tray_focus = app.focus_btn == Some(BtnId::HideTray);
    surf.fill_circle(
        tray_cx,
        trio_cy,
        side_r,
        if tray_hover {
            SURFACE_HOVER
        } else {
            SURFACE_PILL
        },
        0.96,
    );
    surf.stroke_circle(
        tray_cx,
        trio_cy,
        side_r,
        1.2 * s,
        if tray_hover {
            SAPPHIRE_MID
        } else {
            BORDER_HAIR
        },
        0.90,
    );
    if tray_focus {
        surf.stroke_circle(
            tray_cx,
            trio_cy,
            side_r + 4.0 * s,
            2.0 * s,
            FOCUS_RING,
            0.95,
        );
    }
    draw_icon_tray(
        &mut surf,
        tray_cx,
        trio_cy,
        0.92 * s,
        if tray_hover {
            INK_PRIMARY
        } else {
            INK_SECONDARY
        },
    );

    // ------------------------------------------------------------------
    // 4. Segmented Control Rail: Filter Mode (single sleek track, zero nested cards)
    // ------------------------------------------------------------------
    let mode_track_y = sc(456);
    let mode_track_h = sc(52);
    let mode_track = RECT {
        left: pad,
        top: mode_track_y,
        right: w - pad,
        bottom: mode_track_y + mode_track_h,
    };
    surf.round_rect(
        mode_track,
        14.0 * s,
        Some((SURFACE_PILL, 0.96)),
        Some((BORDER_HAIR, 1.0 * s, 0.85)),
    );
    surf.top_specular_rim(mode_track, 14.0 * s, SAPPHIRE_ICE, 0.14);

    let seg_pad = sc(4);
    let seg_w = (inner_w - seg_pad * 2) / 3;
    let modes = [
        (BtnId::ModeSpeech, 0u32, "Speech", "DFN3-LL"),
        (BtnId::ModeUniv, 1u32, "Universal", "Speech + Sing"),
        (BtnId::ModeSing, 2u32, "Singing v6", "Shield v6"),
    ];
    for (i, (id, mval, _, _)) in modes.iter().enumerate() {
        let sx = pad + seg_pad + (i as i32) * seg_w;
        let sr = RECT {
            left: sx,
            top: mode_track_y + seg_pad,
            right: if i == 2 {
                w - pad - seg_pad
            } else {
                sx + seg_w - sc(2)
            },
            bottom: mode_track_y + mode_track_h - seg_pad,
        };
        app.hits.push(HitRect { id: *id, rect: sr });
        let selected = app.state.mode == *mval;
        let active = selected && app.state.enabled;
        let hover = app.hover_btn == Some(*id);
        let focus = app.focus_btn == Some(*id);
        if active {
            let rim = if *mval == 0 {
                TEAL_BRIGHT
            } else {
                SAPPHIRE_BRIGHT
            };
            surf.round_rect(
                sr,
                10.0 * s,
                Some((SAPPHIRE_FILL, 0.98)),
                Some((rim, 1.25 * s, 0.88)),
            );
            surf.top_specular_rim(sr, 10.0 * s, SAPPHIRE_ICE, 0.22);
        } else if selected {
            // Subtle hint during Bypass so the user knows which mode will resume
            surf.round_rect(
                sr,
                10.0 * s,
                Some((SURFACE_HOVER, 0.75)),
                Some((BORDER_HAIR, 1.0 * s, 0.95)),
            );
        } else if hover {
            surf.round_rect(sr, 10.0 * s, Some((SURFACE_HOVER, 0.90)), None);
        }
        if focus {
            surf.round_rect(sr, 10.0 * s, None, Some((FOCUS_RING, 2.0 * s, 0.95)));
        }
    }

    // ------------------------------------------------------------------
    // 5. Two Aligned Compact Rails: Suppression (left) & Wet Mix (right)
    // ------------------------------------------------------------------
    let sub_y = sc(544);
    let sub_h = sc(38);
    let col_gap = sc(12);
    let col_w = (inner_w - col_gap) / 2;

    let att_track = RECT {
        left: pad,
        top: sub_y,
        right: pad + col_w,
        bottom: sub_y + sub_h,
    };
    let mix_track = RECT {
        left: pad + col_w + col_gap,
        top: sub_y,
        right: w - pad,
        bottom: sub_y + sub_h,
    };
    for &tr in &[att_track, mix_track] {
        surf.round_rect(
            tr,
            11.0 * s,
            Some((SURFACE_PILL, 0.96)),
            Some((BORDER_HAIR, 1.0 * s, 0.85)),
        );
    }

    let att_db = app.state.att_db();
    let att_idx = if att_db > 50.0 {
        0
    } else if att_db > 15.0 {
        1
    } else {
        2
    };
    let att_btns = [
        (BtnId::AttMax, "Max"),
        (BtnId::AttNat, "20 dB"),
        (BtnId::AttLight, "12 dB"),
    ];
    let p_in = sc(3);
    let aw = (col_w - p_in * 2) / 3;
    for (i, (id, _)) in att_btns.iter().enumerate() {
        let r = RECT {
            left: att_track.left + p_in + (i as i32) * aw,
            top: att_track.top + p_in,
            right: if i == 2 {
                att_track.right - p_in
            } else {
                att_track.left + p_in + ((i + 1) as i32) * aw - sc(1)
            },
            bottom: att_track.bottom - p_in,
        };
        app.hits.push(HitRect { id: *id, rect: r });
        let active = att_idx == i;
        let hover = app.hover_btn == Some(*id);
        let focus = app.focus_btn == Some(*id);
        if active {
            surf.round_rect(
                r,
                8.0 * s,
                Some((SAPPHIRE_FILL, 0.98)),
                Some((SAPPHIRE_MID, 1.15 * s, 0.85)),
            );
        } else if hover {
            surf.round_rect(r, 8.0 * s, Some((SURFACE_HOVER, 0.88)), None);
        }
        if focus {
            surf.round_rect(r, 8.0 * s, None, Some((FOCUS_RING, 2.0 * s, 0.95)));
        }
    }

    let mix_pct = (app.state.mix * 100.0).round() as i32;
    let mix_idx = if mix_pct >= 93 {
        0
    } else if mix_pct >= 78 {
        1
    } else {
        2
    };
    let mix_btns = [
        (BtnId::Mix100, "100%"),
        (BtnId::Mix85, "85%"),
        (BtnId::Mix70, "70%"),
    ];
    let mw = (mix_track.right - mix_track.left - p_in * 2) / 3;
    for (i, (id, _)) in mix_btns.iter().enumerate() {
        let r = RECT {
            left: mix_track.left + p_in + (i as i32) * mw,
            top: mix_track.top + p_in,
            right: if i == 2 {
                mix_track.right - p_in
            } else {
                mix_track.left + p_in + ((i + 1) as i32) * mw - sc(1)
            },
            bottom: mix_track.bottom - p_in,
        };
        app.hits.push(HitRect { id: *id, rect: r });
        let active = mix_idx == i;
        let hover = app.hover_btn == Some(*id);
        let focus = app.focus_btn == Some(*id);
        if active {
            surf.round_rect(
                r,
                8.0 * s,
                Some((SAPPHIRE_FILL, 0.98)),
                Some((SAPPHIRE_MID, 1.15 * s, 0.85)),
            );
        } else if hover {
            surf.round_rect(r, 8.0 * s, Some((SURFACE_HOVER, 0.88)), None);
        }
        if focus {
            surf.round_rect(r, 8.0 * s, None, Some((FOCUS_RING, 2.0 * s, 0.95)));
        }
    }

    // ------------------------------------------------------------------
    // 6. Quiet Footer Strip (hairline separator, plain status, Quit action)
    // ------------------------------------------------------------------
    surf.hline(pad, w - pad, sc(598), BORDER_SUBTLE, 1.0);
    let quit_r = RECT {
        left: w - pad - sc(56),
        top: sc(606),
        right: w - pad,
        bottom: sc(632),
    };
    app.hits.push(HitRect {
        id: BtnId::Quit,
        rect: quit_r,
    });
    let quit_hover = app.hover_btn == Some(BtnId::Quit);
    let quit_focus = app.focus_btn == Some(BtnId::Quit);
    if quit_hover {
        surf.round_rect(quit_r, 8.0 * s, Some((CRIMSON_FILL, 0.88)), None);
    }
    if quit_focus {
        surf.round_rect(quit_r, 8.0 * s, None, Some((FOCUS_RING, 2.0 * s, 0.95)));
    }

    // ==================================================================
    // Crisp ClearType Typography Pass (Segoe UI Variable Display / Text)
    // ==================================================================
    unsafe {
        let f_title = make_font("Segoe UI Variable Display", sc(21), 600);
        let f_sub = make_font("Segoe UI Variable Text", sc(12), 400);
        let f_badge = make_font("Segoe UI Variable Text", sc(11), 600);
        let f_orb_main = make_font("Segoe UI Variable Display", sc(18), 600);
        let f_orb_sub = make_font("Segoe UI Variable Text", sc(12), 400);
        let f_mono = make_font("Cascadia Mono", sc(12), 500);
        let f_sec = make_font("Segoe UI Variable Text", sc(11), 600);
        let f_btn = make_font("Segoe UI Variable Text", sc(13), 600);
        let f_btn_sub = make_font("Segoe UI Variable Text", sc(11), 400);
        let f_small = make_font("Segoe UI Variable Text", sc(12), 600);

        // Header brand + quiet subtitle
        draw_text(
            hdc,
            "AudioGuard",
            RECT {
                left: pad,
                top: sc(15),
                right: badge_r.left - sc(8),
                bottom: sc(39),
            },
            f_title,
            INK_PRIMARY,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
        );
        draw_text(
            hdc,
            "Physical Mic · VST2 Control",
            RECT {
                left: pad,
                top: sc(39),
                right: badge_r.left - sc(8),
                bottom: sc(55),
            },
            f_sub,
            INK_MUTED,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
        );

        // Status badge text
        draw_text(
            hdc,
            badge_txt,
            RECT {
                left: badge_r.left + sc(22),
                top: badge_r.top,
                right: badge_r.right - sc(8),
                bottom: badge_r.bottom,
            },
            f_badge,
            badge_fg,
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );

        // Centered orb status readout (minimal, reads in <1 second)
        if !app.state.muted {
            let (orb_title, orb_sub, title_col) = if !app.state.enabled {
                ("Bypass", "Mic unfiltered", AMBER_ICE)
            } else {
                let mode_short = match app.state.mode {
                    0 => "Speech",
                    1 => "Universal",
                    _ => "Singing v6",
                };
                (
                    mode_short,
                    if live {
                        "Filtering live"
                    } else {
                        "Ready for host"
                    },
                    INK_PRIMARY,
                )
            };
            draw_text(
                hdc,
                orb_title,
                RECT {
                    left: pad,
                    top: sc(148),
                    right: w - pad,
                    bottom: sc(174),
                },
                f_orb_main,
                title_col,
                DT_CENTER | DT_VCENTER | DT_SINGLELINE,
            );
            draw_text(
                hdc,
                orb_sub,
                RECT {
                    left: pad,
                    top: sc(173),
                    right: w - pad,
                    bottom: sc(193),
                },
                f_orb_sub,
                INK_SECONDARY,
                DT_CENTER | DT_VCENTER | DT_SINGLELINE,
            );
        }

        // Live telemetry line directly beneath the dual acoustic ribbon
        let telem_str = if let Some(t) = app.telem
            && t.is_fresh()
        {
            if app.state.muted {
                format!("Raw {}   ·   Output silenced", peak_to_db_str(t.in_peak))
            } else if !app.state.enabled {
                format!("Direct passthrough   ·   {}", peak_to_db_str(t.in_peak))
            } else {
                format!(
                    "Raw {}   →   Clean {}",
                    peak_to_db_str(t.in_peak),
                    peak_to_db_str(t.out_peak)
                )
            }
        } else if app.state.muted {
            "Microphone muted   ·   Press Ctrl+Alt+M to unmute".into()
        } else {
            "Waiting for Equalizer APO or OBS audio stream".into()
        };
        draw_text(
            hdc,
            &telem_str,
            RECT {
                left: pad,
                top: sc(290),
                right: w - pad,
                bottom: sc(310),
            },
            if live { f_mono } else { f_sub },
            if live { INK_SECONDARY } else { INK_MUTED },
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );

        // Hero action trio labels
        draw_text(
            hdc,
            if app.state.enabled {
                "Filter On"
            } else {
                "Bypass"
            },
            RECT {
                left: flt_rect.left - sc(10),
                top: (trio_cy + side_r + 7.0 * s).round() as i32,
                right: flt_rect.right + sc(10),
                bottom: (trio_cy + side_r + 24.0 * s).round() as i32,
            },
            f_small,
            if app.state.enabled {
                INK_PRIMARY
            } else {
                AMBER_BRIGHT
            },
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );
        draw_text(
            hdc,
            "Ctrl+Alt+N",
            RECT {
                left: flt_rect.left - sc(10),
                top: (trio_cy + side_r + 23.0 * s).round() as i32,
                right: flt_rect.right + sc(10),
                bottom: (trio_cy + side_r + 38.0 * s).round() as i32,
            },
            f_btn_sub,
            INK_MUTED,
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );

        draw_text(
            hdc,
            if app.state.muted { "Muted" } else { "Mic Live" },
            RECT {
                left: (orb_cx - 60.0 * s).round() as i32,
                top: (trio_cy + hero_r + 7.0 * s).round() as i32,
                right: (orb_cx + 60.0 * s).round() as i32,
                bottom: (trio_cy + hero_r + 24.0 * s).round() as i32,
            },
            f_btn,
            if app.state.muted {
                CRIMSON_BRIGHT
            } else {
                INK_PRIMARY
            },
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );
        draw_text(
            hdc,
            "Ctrl+Alt+M",
            RECT {
                left: (orb_cx - 60.0 * s).round() as i32,
                top: (trio_cy + hero_r + 23.0 * s).round() as i32,
                right: (orb_cx + 60.0 * s).round() as i32,
                bottom: (trio_cy + hero_r + 38.0 * s).round() as i32,
            },
            f_btn_sub,
            INK_MUTED,
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );

        draw_text(
            hdc,
            "Tray",
            RECT {
                left: tray_rect.left - sc(10),
                top: (trio_cy + side_r + 7.0 * s).round() as i32,
                right: tray_rect.right + sc(10),
                bottom: (trio_cy + side_r + 24.0 * s).round() as i32,
            },
            f_small,
            INK_SECONDARY,
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );
        draw_text(
            hdc,
            "Esc",
            RECT {
                left: tray_rect.left - sc(10),
                top: (trio_cy + side_r + 23.0 * s).round() as i32,
                right: tray_rect.right + sc(10),
                bottom: (trio_cy + side_r + 38.0 * s).round() as i32,
            },
            f_btn_sub,
            INK_MUTED,
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );

        // Mode section header
        draw_text(
            hdc,
            "Filter Mode",
            RECT {
                left: pad + sc(2),
                top: sc(434),
                right: pad + sc(160),
                bottom: sc(452),
            },
            f_sec,
            INK_SECONDARY,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
        );
        draw_text(
            hdc,
            "Ctrl+Alt+S",
            RECT {
                left: w - pad - sc(110),
                top: sc(434),
                right: w - pad - sc(2),
                bottom: sc(452),
            },
            f_btn_sub,
            INK_MUTED,
            DT_RIGHT | DT_VCENTER | DT_SINGLELINE,
        );

        // Mode segment texts
        for (i, (_, mval, title, sub)) in modes.iter().enumerate() {
            let sx = pad + seg_pad + (i as i32) * seg_w;
            let sr = RECT {
                left: sx,
                top: mode_track_y + seg_pad,
                right: if i == 2 {
                    w - pad - seg_pad
                } else {
                    sx + seg_w - sc(2)
                },
                bottom: mode_track_y + mode_track_h - seg_pad,
            };
            let active = app.state.mode == *mval && app.state.enabled;
            draw_text(
                hdc,
                title,
                RECT {
                    left: sr.left,
                    top: sr.top + sc(5),
                    right: sr.right,
                    bottom: sr.top + sc(23),
                },
                f_btn,
                if active { INK_PRIMARY } else { INK_SECONDARY },
                DT_CENTER | DT_VCENTER | DT_SINGLELINE,
            );
            draw_text(
                hdc,
                sub,
                RECT {
                    left: sr.left,
                    top: sr.top + sc(22),
                    right: sr.right,
                    bottom: sr.bottom - sc(4),
                },
                f_btn_sub,
                if active {
                    if *mval == 0 {
                        TEAL_BRIGHT
                    } else {
                        SAPPHIRE_BRIGHT
                    }
                } else {
                    INK_MUTED
                },
                DT_CENTER | DT_VCENTER | DT_SINGLELINE,
            );
        }

        // Suppression & Wet Mix headers
        draw_text(
            hdc,
            "Suppression · Ctrl+Alt+A",
            RECT {
                left: att_track.left + sc(2),
                top: sc(522),
                right: att_track.right,
                bottom: sc(540),
            },
            f_sec,
            INK_SECONDARY,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
        );
        draw_text(
            hdc,
            "Wet Mix",
            RECT {
                left: mix_track.left + sc(2),
                top: sc(522),
                right: mix_track.right,
                bottom: sc(540),
            },
            f_sec,
            INK_SECONDARY,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
        );

        for (i, (_, label)) in att_btns.iter().enumerate() {
            let r = RECT {
                left: att_track.left + p_in + (i as i32) * aw,
                top: att_track.top + p_in,
                right: if i == 2 {
                    att_track.right - p_in
                } else {
                    att_track.left + p_in + ((i + 1) as i32) * aw - sc(1)
                },
                bottom: att_track.bottom - p_in,
            };
            draw_text(
                hdc,
                label,
                r,
                f_small,
                if att_idx == i {
                    INK_PRIMARY
                } else {
                    INK_SECONDARY
                },
                DT_CENTER | DT_VCENTER | DT_SINGLELINE,
            );
        }

        for (i, (_, label)) in mix_btns.iter().enumerate() {
            let r = RECT {
                left: mix_track.left + p_in + (i as i32) * mw,
                top: mix_track.top + p_in,
                right: if i == 2 {
                    mix_track.right - p_in
                } else {
                    mix_track.left + p_in + ((i + 1) as i32) * mw - sc(1)
                },
                bottom: mix_track.bottom - p_in,
            };
            draw_text(
                hdc,
                label,
                r,
                f_small,
                if mix_idx == i {
                    INK_PRIMARY
                } else {
                    INK_SECONDARY
                },
                DT_CENTER | DT_VCENTER | DT_SINGLELINE,
            );
        }

        // Footer text (plain language)
        let (foot_txt, foot_col) = if app.eq_apo_dll_installed {
            ("Equalizer APO ready", TEAL_BRIGHT)
        } else if app.eq_apo_installed {
            ("Equalizer APO found · run installer", AMBER_BRIGHT)
        } else {
            ("Equalizer APO not installed · OBS ready", INK_MUTED)
        };
        draw_text(
            hdc,
            foot_txt,
            RECT {
                left: pad + sc(2),
                top: sc(606),
                right: quit_r.left - sc(8),
                bottom: sc(632),
            },
            f_sub,
            foot_col,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
        );
        draw_text(
            hdc,
            "Quit",
            quit_r,
            f_small,
            if quit_hover {
                CRIMSON_ICE
            } else {
                INK_SECONDARY
            },
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );

        for f in [
            f_title, f_sub, f_badge, f_orb_main, f_orb_sub, f_mono, f_sec, f_btn, f_btn_sub,
            f_small,
        ] {
            DeleteObject(f);
        }
    }
}

// ============================================================================
// Per-Pixel Anti-Aliased Floating Corner HUD Pill
// ============================================================================

fn paint_hud_surface(
    app: &DeckApp,
    hdc: windows_sys::Win32::Graphics::Gdi::HDC,
    px: &mut [u32],
    w: i32,
    h: i32,
    for_layered_alpha: bool,
) {
    let dpi = app.dpi;
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale(v, dpi);

    let (bg, rim, dot, txt_col, label) = if app.state.muted {
        (
            CRIMSON_FILL,
            CRIMSON_BRIGHT,
            CRIMSON_BRIGHT,
            CRIMSON_ICE,
            "MIC MUTED  ·  Ctrl+Alt+M".to_string(),
        )
    } else if !app.state.enabled {
        (
            AMBER_FILL,
            AMBER_BRIGHT,
            AMBER_BRIGHT,
            AMBER_ICE,
            "AudioGuard  ·  BYPASS".to_string(),
        )
    } else {
        let mode_s = match app.state.mode {
            0 => "Speech",
            1 => "Universal",
            _ => "Singing v6",
        };
        let att_s = if app.state.att_db() > 50.0 {
            "Max".to_string()
        } else {
            format!("{:.0} dB", app.state.att_db())
        };
        let dcol = if app.state.mode == 0 {
            TEAL_BRIGHT
        } else {
            SAPPHIRE_BRIGHT
        };
        (
            Rgb(8, 15, 30),
            SAPPHIRE_MID,
            dcol,
            INK_PRIMARY,
            format!("AudioGuard  ·  {mode_s}  ·  {att_s}"),
        )
    };

    let mut surf = Surface { w, h, px };
    surf.clear(BG_OBSIDIAN, 0xFF);
    let r = RECT {
        left: sc(2),
        top: sc(2),
        right: w - sc(2),
        bottom: h - sc(2),
    };
    let rad = (r.bottom - r.top) as f32 * 0.5;
    surf.round_rect(r, rad, Some((bg, 1.0)), Some((rim, 1.35 * s, 0.92)));
    surf.top_specular_rim(r, rad, SAPPHIRE_ICE, 0.20);
    // Glowing status dot
    let dot_x = sc(22) as f32;
    let dot_y = h as f32 * 0.5;
    surf.radial_glow(dot_x, dot_y, 11.0 * s, dot, 0.36, 2.0);
    surf.fill_circle(dot_x, dot_y, 4.2 * s, dot, 1.0);

    unsafe {
        let font = make_font("Segoe UI Variable Text", sc(13), 600);
        draw_text(
            hdc,
            &label,
            RECT {
                left: sc(36),
                top: r.top,
                right: r.right - sc(14),
                bottom: r.bottom,
            },
            font,
            txt_col,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
        );
        DeleteObject(font);
    }

    // Apply clean anti-aliased pill alpha mask & premultiply for UpdateLayeredWindow
    if for_layered_alpha {
        let cx = (r.left + r.right) as f32 * 0.5;
        let cy = (r.top + r.bottom) as f32 * 0.5;
        let hx = (r.right - r.left) as f32 * 0.5;
        let hy = (r.bottom - r.top) as f32 * 0.5;
        for y in 0..h {
            let py = y as f32 + 0.5;
            for x in 0..w {
                let pxf = x as f32 + 0.5;
                let d = sdf_round_rect(pxf, py, cx, cy, hx, hy, rad);
                let cov = (0.5 - d).clamp(0.0, 1.0);
                let a = (cov * 244.0).round() as u8;
                let idx = (y * w + x) as usize;
                if a == 0 {
                    px[idx] = 0;
                } else {
                    let c = px[idx];
                    let cr = ((c >> 16) & 0xFF) as f32 * (a as f32 / 255.0);
                    let cg = ((c >> 8) & 0xFF) as f32 * (a as f32 / 255.0);
                    let cb = (c & 0xFF) as f32 * (a as f32 / 255.0);
                    px[idx] = pack_bgra(clamp_u8(cr), clamp_u8(cg), clamp_u8(cb), a);
                }
            }
        }
    }
}

fn update_hud_layered(app: &DeckApp) {
    if app.hud_hwnd.is_null() {
        return;
    }
    let w = scale(HUD_W, app.dpi);
    let h = scale(HUD_H, app.dpi);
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
        let screen_dc = GetDC(ptr::null_mut());
        let mem_dc = CreateCompatibleDC(screen_dc);
        let hbm = CreateDIBSection(
            screen_dc,
            &bmi,
            DIB_RGB_COLORS,
            &mut bits,
            ptr::null_mut(),
            0,
        );
        if !hbm.is_null() && !bits.is_null() {
            let old = SelectObject(mem_dc, hbm);
            let px = std::slice::from_raw_parts_mut(bits as *mut u32, (w * h) as usize);
            paint_hud_surface(app, mem_dc, px, w, h, true);
            let sz = SIZE { cx: w, cy: h };
            let src_pt = POINT { x: 0, y: 0 };
            let blend = BLENDFUNCTION {
                BlendOp: AC_SRC_OVER as u8,
                BlendFlags: 0,
                SourceConstantAlpha: 255,
                AlphaFormat: AC_SRC_ALPHA as u8,
            };
            UpdateLayeredWindow(
                app.hud_hwnd,
                screen_dc,
                ptr::null(),
                &sz,
                mem_dc,
                &src_pt,
                0,
                &blend,
                ULW_ALPHA,
            );
            SelectObject(mem_dc, old);
            DeleteObject(hbm);
        }
        DeleteDC(mem_dc);
        ReleaseDC(ptr::null_mut(), screen_dc);
    }
}

fn save_bmp_surface<F>(path: &Path, w: i32, h: i32, draw_fn: F) -> std::io::Result<()>
where
    F: FnOnce(windows_sys::Win32::Graphics::Gdi::HDC, &mut [u32]),
{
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
        let hbm = CreateDIBSection(screen, &bmi, DIB_RGB_COLORS, &mut bits, ptr::null_mut(), 0);
        let old = SelectObject(mem, hbm);
        let px = std::slice::from_raw_parts_mut(bits as *mut u32, (w * h) as usize);
        draw_fn(mem, px);

        let row_bytes = (w as usize) * 3;
        let pad = (4 - (row_bytes % 4)) % 4;
        let img_bytes = (row_bytes + pad) * (h as usize);
        let file_size = 54 + img_bytes;
        let mut f = File::create(path)?;
        f.write_all(b"BM")?;
        f.write_all(&(file_size as u32).to_le_bytes())?;
        f.write_all(&0u32.to_le_bytes())?;
        f.write_all(&54u32.to_le_bytes())?;
        f.write_all(&40u32.to_le_bytes())?;
        f.write_all(&w.to_le_bytes())?;
        f.write_all(&h.to_le_bytes())?;
        f.write_all(&1u16.to_le_bytes())?;
        f.write_all(&24u16.to_le_bytes())?;
        f.write_all(&0u32.to_le_bytes())?;
        f.write_all(&(img_bytes as u32).to_le_bytes())?;
        f.write_all(&2835i32.to_le_bytes())?;
        f.write_all(&2835i32.to_le_bytes())?;
        f.write_all(&0u32.to_le_bytes())?;
        f.write_all(&0u32.to_le_bytes())?;
        let mut row = vec![0u8; row_bytes + pad];
        for y in (0..h as usize).rev() {
            for x in 0..w as usize {
                let c = px[y * w as usize + x];
                row[x * 3] = (c & 0xFF) as u8;
                row[x * 3 + 1] = ((c >> 8) & 0xFF) as u8;
                row[x * 3 + 2] = ((c >> 16) & 0xFF) as u8;
            }
            f.write_all(&row)?;
        }
        SelectObject(mem, old);
        DeleteObject(hbm);
        DeleteDC(mem);
        ReleaseDC(ptr::null_mut(), screen);
    }
    Ok(())
}

// ============================================================================
// Tray Context Menu & Window Procedures
// ============================================================================

fn show_tray_menu(hwnd: HWND) {
    let state = APP.with(|c| c.borrow().as_ref().map(|a| a.state).unwrap_or_default());
    unsafe {
        let menu = CreatePopupMenu();
        let add = |id: usize, txt: &str, checked: bool| {
            let w = wide(txt);
            let fl = MF_STRING | if checked { MF_CHECKED } else { MF_UNCHECKED };
            AppendMenuW(menu, fl, id, w.as_ptr());
        };
        add(MENU_SHOW, "Open AudioGuard Mic Deck", false);
        AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());
        add(MENU_TOGGLE, "Noise Filter ON (Ctrl+Alt+N)", state.enabled);
        add(MENU_MUTE, "Streamer Mic Mute (Ctrl+Alt+M)", state.muted);
        AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());
        add(MENU_MODE_SPEECH, "Mode: Speech (DFN3-LL)", state.mode == 0);
        add(
            MENU_MODE_UNIV,
            "Mode: Universal (Speech + Sing)",
            state.mode == 1,
        );
        add(MENU_MODE_SING, "Mode: Singing v6 (Shield)", state.mode == 2);
        AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());
        add(
            MENU_ATT_MAX,
            "Suppression: Max (100 dB)",
            state.att_db() > 50.0,
        );
        add(
            MENU_ATT_NAT,
            "Suppression: Natural (20 dB)",
            state.att_db() <= 50.0 && state.att_db() > 15.0,
        );
        add(
            MENU_ATT_LIGHT,
            "Suppression: Light (12 dB)",
            state.att_db() <= 15.0,
        );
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
                        ShowWindow(hwnd, SW_RESTORE);
                        SetForegroundWindow(hwnd);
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

fn hit_test(hits: &[HitRect], x: i32, y: i32) -> Option<BtnId> {
    for h in hits {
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
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    let cw = scale(BASE_W, app.dpi);
                    let ch = scale(BASE_H, app.dpi);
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
                            paint_deck_to_surface(app, mem, px, cw, ch);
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
        WM_MOUSEMOVE => {
            let x = (lparam & 0xFFFF) as i16 as i32;
            let y = ((lparam >> 16) & 0xFFFF) as i16 as i32;
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    let h = hit_test(&app.hits, x, y);
                    if h != app.hover_btn {
                        app.hover_btn = h;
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
                    && let Some(btn) = hit_test(&app.hits, x, y)
                {
                    app.focus_btn = None;
                    app.handle_action(btn, false);
                }
            });
            0
        }
        WM_KEYDOWN => {
            let vk = wparam as u16;
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    if vk == VK_TAB {
                        let shift = unsafe { GetKeyState(VK_SHIFT as i32) < 0 };
                        app.step_focus(shift);
                    } else if vk == VK_SPACE || vk == VK_RETURN {
                        if let Some(btn) = app.focus_btn {
                            app.handle_action(btn, false);
                        }
                    } else if vk == VK_ESCAPE {
                        app.handle_action(BtnId::HideTray, false);
                    } else if vk == b'M' as u16 {
                        app.handle_action(BtnId::ToggleMute, true);
                    } else if vk == b'N' as u16 {
                        app.handle_action(BtnId::ToggleFilter, true);
                    }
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

// ============================================================================
// Single-Command Macro CLI (Stream Deck / Gaming Mice / AutoHotkey)
// ============================================================================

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
                "0" | "speech" => st.mode = 0,
                "1" | "universal" | "univ" => st.mode = 1,
                "2" | "singing" | "sing" | "v6" => st.mode = 2,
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

fn apply_obsidian_dwm_chrome(hwnd: HWND) {
    unsafe {
        let dark: i32 = 1;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_USE_IMMERSIVE_DARK_MODE as u32,
            (&dark as *const i32).cast(),
            std::mem::size_of::<i32>() as u32,
        );
        let cap = BG_OBSIDIAN.to_colorref();
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_CAPTION_COLOR as u32,
            (&cap as *const COLORREF).cast(),
            std::mem::size_of::<COLORREF>() as u32,
        );
        let txt = INK_PRIMARY.to_colorref();
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_TEXT_COLOR as u32,
            (&txt as *const COLORREF).cast(),
            std::mem::size_of::<COLORREF>() as u32,
        );
        let border = BORDER_HAIR.to_colorref();
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_BORDER_COLOR as u32,
            (&border as *const COLORREF).cast(),
            std::mem::size_of::<COLORREF>() as u32,
        );
        let round: i32 = 2; // DWMWCP_ROUND
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE as u32,
            (&round as *const i32).cast(),
            std::mem::size_of::<i32>() as u32,
        );
    }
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
        app.in_vu = 0.72;
        app.out_vu = 0.28;
        app.anim_phase = 0.85;
        let _ = save_bmp_surface(
            &out_dir.join("deck_preview.bmp"),
            BASE_W,
            BASE_H,
            |dc, px| {
                paint_deck_to_surface(&mut app, dc, px, BASE_W, BASE_H);
            },
        );
        let _ = save_bmp_surface(&out_dir.join("hud_preview.bmp"), HUD_W, HUD_H, |dc, px| {
            paint_hud_surface(&app, dc, px, HUD_W, HUD_H, false);
        });
        app.state.muted = true;
        let _ = save_bmp_surface(
            &out_dir.join("hud_muted_preview.bmp"),
            HUD_W,
            HUD_H,
            |dc, px| {
                paint_hud_surface(&app, dc, px, HUD_W, HUD_H, false);
            },
        );
        return;
    }

    let start_minimized = args.iter().any(|a| a == "--minimized");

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
    let app_icon = create_status_icon(SAPPHIRE_BRIGHT.0, SAPPHIRE_BRIGHT.1, SAPPHIRE_BRIGHT.2);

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

        let mut app = DeckApp::new(default_ipc_dir());
        app.app_icon = app_icon;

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
        app.dpi = dpi;
        app.main_hwnd = hwnd;

        apply_obsidian_dwm_chrome(hwnd);
        PostMessageW(hwnd, WM_SETICON, ICON_SMALL as usize, app_icon as isize);
        PostMessageW(hwnd, WM_SETICON, ICON_BIG as usize, app_icon as isize);

        // Exact Per-Monitor V2 DPI window bounds via AdjustWindowRectExForDpi
        let mut adj = RECT {
            left: 0,
            top: 0,
            right: scale(BASE_W, dpi),
            bottom: scale(BASE_H, dpi),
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
        app.hud_hwnd = hud_hwnd;
        update_hud_layered(&app);
        app.update_tray(true);

        let mods = MOD_CONTROL | MOD_ALT | MOD_NOREPEAT;
        RegisterHotKey(hwnd, HK_TOGGLE, mods, b'N' as u32);
        RegisterHotKey(hwnd, HK_MODE, mods, b'S' as u32);
        RegisterHotKey(hwnd, HK_MUTE, mods, b'M' as u32);
        RegisterHotKey(hwnd, HK_ATT, mods, b'A' as u32);
        SetTimer(hwnd, TIMER_POLL, 33, None);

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
