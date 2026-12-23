//! AudioGuard Desktop Control: native Win32 Studio Calm UI with Recordly-inspired
//! first-run onboarding/setup checklist, continuous-SDF luminous acoustic waveform,
//! global streamer hotkeys, per-pixel alpha floating HUD, and macro CLI.

#![windows_subsystem = "windows"]

use audioguard_vst::ipc::{LiveControlState, LiveTelemetry, default_ipc_dir};
use std::cell::RefCell;
use std::f32::consts::TAU;
use std::ffi::OsStr;
use std::fs::{self, File};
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
    DT_LEFT, DT_RIGHT, DT_SINGLELINE, DT_VCENTER, DT_WORDBREAK, DeleteDC, DeleteObject, DrawTextW,
    EndPaint, FF_DONTCARE, GetDC, HFONT, InvalidateRect, OUT_DEFAULT_PRECIS, PAINTSTRUCT,
    ReleaseDC, SRCCOPY, SelectObject, SetBkMode, SetTextColor, TRANSPARENT,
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
    Shell_NotifyIconW, ShellExecuteW,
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
const MENU_SETUP: usize = 2004;
const MENU_TOGGLE: usize = 2002;
const MENU_MUTE: usize = 2003;
const MENU_MODE_SPEECH: usize = 2010;
const MENU_MODE_UNIV: usize = 2011;
const MENU_MODE_SING: usize = 2012;
const MENU_ATT_MAX: usize = 2020;
const MENU_ATT_NAT: usize = 2021;
const MENU_ATT_LIGHT: usize = 2022;
const MENU_QUIT: usize = 2099;

// Compact above-the-fold desktop proportions (416x592 DIPs fits 14" laptops at 125%-150% DPI)
const BASE_W: i32 = 416;
const BASE_H: i32 = 592;
const HUD_W: i32 = 276;
const HUD_H: i32 = 44;

const DECK_CLASS: &str = "AudioGuardMicDeckWindow";
const HUD_CLASS: &str = "AudioGuardMicDeckHud";
const EQ_APO_DOWNLOAD_URL: &str = "https://sourceforge.net/projects/equalizerapo/";

#[derive(Clone, Copy)]
struct Rgb(u8, u8, u8);

impl Rgb {
    const fn to_colorref(self) -> COLORREF {
        (self.0 as u32) | ((self.1 as u32) << 8) | ((self.2 as u32) << 16)
    }
}

// Restrained Studio Obsidian palette (WCAG AA >= 4.5:1 text, >= 3:1 UI boundaries)
const BG_OBSIDIAN: Rgb = Rgb(6, 10, 20); // #060A14
const SURFACE_TRACK: Rgb = Rgb(13, 21, 38); // #0D1526
const SURFACE_HOVER: Rgb = Rgb(20, 32, 56); // #142038
const SURFACE_SELECTED: Rgb = Rgb(24, 43, 77); // #182B4D
const BORDER_QUIET: Rgb = Rgb(23, 36, 61); // #17243D
const BORDER_DIVIDER: Rgb = Rgb(16, 26, 46); // #101A2E

const INK_PRIMARY: Rgb = Rgb(244, 248, 255); // #F4F8FF
const INK_SECONDARY: Rgb = Rgb(154, 173, 201); // #9AADC9 (~7.9:1 on obsidian)
const INK_MUTED: Rgb = Rgb(119, 140, 171); // #778CAB (~5.5:1 on obsidian)

const PRIMARY_FILL: Rgb = Rgb(37, 99, 235); // #2563EB (single filled CTA)
const PRIMARY_HOVER: Rgb = Rgb(59, 130, 246); // #3B82F6
const SAPPHIRE_DEEP: Rgb = Rgb(29, 78, 216); // #1D4ED8
const SAPPHIRE_MID: Rgb = Rgb(14, 165, 233); // #0EA5E9
const SAPPHIRE_BRIGHT: Rgb = Rgb(56, 189, 248); // #38BDF8
const SAPPHIRE_ICE: Rgb = Rgb(224, 244, 255); // #E0F4FF

const TEAL_DEEP: Rgb = Rgb(13, 148, 136); // #0D9488
const TEAL_BRIGHT: Rgb = Rgb(52, 211, 153); // #34D399
const TEAL_ICE: Rgb = Rgb(209, 250, 229); // #D1FAE5

const AMBER_DEEP: Rgb = Rgb(180, 83, 9); // #B45309
const AMBER_BRIGHT: Rgb = Rgb(251, 191, 36); // #FBBF24
const AMBER_ICE: Rgb = Rgb(254, 243, 199); // #FEF3C7
const AMBER_FILL: Rgb = Rgb(46, 26, 8); // #2E1A08

const CRIMSON_PRIMARY: Rgb = Rgb(220, 38, 38); // #DC2626
const CRIMSON_HOVER: Rgb = Rgb(239, 68, 68); // #EF4444
const CRIMSON_DEEP: Rgb = Rgb(185, 28, 28); // #B91C1C
const CRIMSON_BRIGHT: Rgb = Rgb(248, 113, 113); // #F87171
const CRIMSON_ICE: Rgb = Rgb(254, 226, 226); // #FEE2E2
const CRIMSON_FILL: Rgb = Rgb(52, 14, 20); // #340E14

const FOCUS_RING: Rgb = Rgb(125, 211, 252); // #7DD3FC

#[derive(Clone, Copy, PartialEq, Eq)]
enum View {
    Welcome,
    Setup,
    Control,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BtnId {
    // Welcome view
    WelcomeStart,
    WelcomeSkip,
    DotWelcome,
    DotSetup,
    // Setup view
    SetupBack,
    SetupRowModels,
    SetupRowDriver,
    SetupRowPlugin,
    SetupDone,
    // Control view
    OpenSetup,
    ToggleFilter,
    ToggleMute,
    HideTray,
    ModeSpeech,
    ModeUniv,
    ModeSing,
    AttMax,
    AttNat,
    AttLight,
    Quit,
}

const CONTROL_TAB_ORDER: &[BtnId] = &[
    BtnId::ToggleFilter,
    BtnId::ToggleMute,
    BtnId::HideTray,
    BtnId::ModeSpeech,
    BtnId::ModeUniv,
    BtnId::ModeSing,
    BtnId::AttMax,
    BtnId::AttNat,
    BtnId::AttLight,
    BtnId::OpenSetup,
    BtnId::Quit,
];

const WELCOME_TAB_ORDER: &[BtnId] = &[
    BtnId::WelcomeStart,
    BtnId::WelcomeSkip,
    BtnId::DotWelcome,
    BtnId::DotSetup,
];

const SETUP_TAB_ORDER: &[BtnId] = &[
    BtnId::SetupBack,
    BtnId::SetupRowModels,
    BtnId::SetupRowDriver,
    BtnId::SetupRowPlugin,
    BtnId::SetupDone,
];

#[derive(Clone, Copy)]
struct HitRect {
    id: BtnId,
    rect: RECT,
}

#[derive(Clone, Copy)]
struct SystemStatus {
    models_ready: bool,
    eq_apo_installed: bool,
    eq_apo_connected: bool,
    obs_connected: bool,
}

impl SystemStatus {
    fn probe(app_dir: &Path) -> Self {
        let eq_base = Path::new(r"C:\Program Files\EqualizerAPO");
        let eq_apo_installed = eq_base.is_dir();
        let eq_apo_connected = eq_base
            .join("VSTPlugins")
            .join("audioguard_vst.dll")
            .is_file()
            && eq_base.join("config").join("audioguard.txt").is_file();
        let obs_connected = Path::new(r"C:\Program Files\VSTPlugins\audioguard_vst.dll").is_file();
        let models_ready = has_ll_models(&eq_base.join("VSTPlugins").join("ll"))
            || has_ll_models(Path::new(r"C:\Program Files\VSTPlugins\ll"))
            || has_ll_models(&app_dir.join("ll"))
            || has_ll_models(&app_dir.join("ll_cache"))
            || exe_dir().is_some_and(|d| {
                has_ll_models(&d.join("ll")) || has_ll_models(&d.join("..\\..\\assets\\ll"))
            });
        Self {
            models_ready,
            eq_apo_installed,
            eq_apo_connected,
            obs_connected,
        }
    }

    fn filter_connected(self) -> bool {
        self.eq_apo_connected || self.obs_connected
    }

    fn all_ready(self) -> bool {
        self.models_ready && self.filter_connected()
    }
}

fn has_ll_models(dir: &Path) -> bool {
    dir.join("enc.onnx").is_file()
        && dir.join("erb_dec.onnx").is_file()
        && dir.join("df_dec.onnx").is_file()
}

fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
}

fn default_app_dir() -> PathBuf {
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
    PathBuf::from(".")
}

fn welcome_stamp_path(app_dir: &Path) -> PathBuf {
    app_dir.join("welcome.done")
}

fn find_installer_script(app_dir: &Path) -> Option<PathBuf> {
    let mut cands = vec![app_dir.join("install_vst.ps1")];
    if let Some(ed) = exe_dir() {
        cands.push(ed.join("install_vst.ps1"));
        cands.push(ed.join("..\\..\\vst\\install_vst.ps1"));
    }
    cands.into_iter().find(|p| p.is_file())
}

fn open_shell_target(hwnd: HWND, verb: &str, file: &str, params: Option<&str>) {
    let v = wide(verb);
    let f = wide(file);
    let p = params.map(wide);
    unsafe {
        ShellExecuteW(
            hwnd,
            v.as_ptr(),
            f.as_ptr(),
            p.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            ptr::null(),
            SW_SHOW,
        );
    }
}

struct DeckApp {
    ipc_dir: PathBuf,
    app_dir: PathBuf,
    view: View,
    state: LiveControlState,
    telem: Option<LiveTelemetry>,
    sys: SystemStatus,
    setup_feedback: Option<String>,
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

fn peak_to_db(peak: f32) -> f32 {
    if peak <= 1e-4 {
        -96.0
    } else {
        20.0 * peak.log10()
    }
}

fn tooltip_for(btn: BtnId, state: LiveControlState) -> &'static str {
    match btn {
        BtnId::ToggleMute => {
            if state.muted {
                "Unmute microphone (Ctrl+Alt+M)"
            } else {
                "Mute microphone everywhere (Ctrl+Alt+M)"
            }
        }
        BtnId::ToggleFilter => {
            if state.enabled {
                "Pause noise removal to hear your raw mic (Ctrl+Alt+N)"
            } else {
                "Resume real-time noise removal (Ctrl+Alt+N)"
            }
        }
        BtnId::HideTray => "Keep running in the taskbar tray (Esc)",
        BtnId::ModeSpeech => "Strongest background noise removal for calls (Ctrl+Alt+S)",
        BtnId::ModeUniv => "Protects speaking and singing naturally (Ctrl+Alt+S)",
        BtnId::ModeSing => "Preserves held vocal notes and harmonics (Ctrl+Alt+S)",
        BtnId::AttMax => "Maximum background noise removal (Ctrl+Alt+A)",
        BtnId::AttNat => "Removes up to 20 dB while keeping natural room tone (Ctrl+Alt+A)",
        BtnId::AttLight => "Gentle 12 dB noise reduction for quiet rooms (Ctrl+Alt+A)",
        BtnId::OpenSetup => "Check microphone driver, model, and plugin status",
        BtnId::Quit => "Close AudioGuard and stop global hotkeys",
        BtnId::WelcomeStart => "Verify driver, noise model, and microphone filter",
        BtnId::WelcomeSkip => "Go straight to live microphone controls",
        BtnId::SetupRowModels => "Download verified 3.6 MB noise suppression model",
        BtnId::SetupRowDriver => "Opens the official Equalizer APO download page",
        BtnId::SetupRowPlugin => "Install AudioGuard plugin cleanly with one click",
        BtnId::SetupDone | BtnId::SetupBack | BtnId::DotWelcome | BtnId::DotSetup => "",
    }
}

// ============================================================================
// Pure-Rust Anti-Aliased 32-bit BGRA Surface + Continuous SDF Liquid Light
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
        self.px.fill(pack_bgra(c.0, c.1, c.2, alpha));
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
        self.px[idx] = pack_bgra(
            clamp_u8(dr * inv + c.0 as f32 * a),
            clamp_u8(dg * inv + c.1 as f32 * a),
            clamp_u8(db * inv + c.2 as f32 * a),
            0xFF,
        );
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
        self.px[idx] = pack_bgra(
            clamp_u8(dr + c.0 as f32 * a),
            clamp_u8(dg + c.1 as f32 * a),
            clamp_u8(db + c.2 as f32 * a),
            0xFF,
        );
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
                    self.add_px(x, y, c, peak_a * (1.0 - d2.sqrt()).powf(power));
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
                let cov = (0.5 - ((dx * dx + dy * dy).sqrt() - radius)).clamp(0.0, 1.0);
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
                    self.blend_px(x, y, c, cov * alpha);
                }
            }
        }
    }

    fn hline(&mut self, x0: i32, x1: i32, y: i32, c: Rgb, alpha: f32) {
        if y < 0 || y >= self.h {
            return;
        }
        for x in x0.max(0)..=x1.min(self.w - 1) {
            self.blend_px(x, y, c, alpha);
        }
    }
}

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

// ============================================================================
// Vector Icons & Continuous-SDF Acoustic Anchor
// ============================================================================

fn draw_icon_mic(
    surf: &mut Surface<'_>,
    cx: f32,
    cy: f32,
    s: f32,
    color: Rgb,
    cut: Rgb,
    muted: bool,
) {
    let cap = RECT {
        left: (cx - 4.2 * s).round() as i32,
        top: (cy - 11.0 * s).round() as i32,
        right: (cx + 4.2 * s).round() as i32,
        bottom: (cy + 1.4 * s).round() as i32,
    };
    surf.round_rect(cap, 4.2 * s, Some((color, 0.98)), None);

    let arc_r = 7.8 * s;
    let arc_cy = cy - 1.8 * s;
    let steps = 20;
    let hw = 1.0 * s;
    for i in 0..steps {
        let a0 = std::f32::consts::PI * (i as f32 / steps as f32);
        let a1 = std::f32::consts::PI * ((i + 1) as f32 / steps as f32);
        surf.stroke_seg(
            cx + arc_r * a0.cos(),
            arc_cy + arc_r * a0.sin(),
            cx + arc_r * a1.cos(),
            arc_cy + arc_r * a1.sin(),
            hw,
            0.9,
            color,
            0.96,
        );
    }
    surf.stroke_seg(cx, arc_cy + arc_r, cx, cy + 10.2 * s, hw, 0.9, color, 0.96);
    surf.stroke_seg(
        cx - 4.8 * s,
        cy + 10.2 * s,
        cx + 4.8 * s,
        cy + 10.2 * s,
        hw,
        0.9,
        color,
        0.96,
    );

    if muted {
        surf.stroke_seg(
            cx - 10.0 * s,
            cy - 10.0 * s,
            cx + 10.0 * s,
            cy + 10.0 * s,
            2.2 * s,
            1.0,
            cut,
            0.96,
        );
        surf.stroke_seg(
            cx - 10.0 * s,
            cy - 10.0 * s,
            cx + 10.0 * s,
            cy + 10.0 * s,
            1.1 * s,
            0.9,
            color,
            0.98,
        );
    }
}

fn draw_icon_wave(surf: &mut Surface<'_>, cx: f32, cy: f32, s: f32, color: Rgb, active: bool) {
    let heights = [3.8f32, 8.0, 10.8, 7.2, 4.2];
    let pitch = 4.0 * s;
    let hw = 1.0 * s;
    for (i, &h) in heights.iter().enumerate() {
        let x = cx + (i as f32 - 2.0) * pitch;
        let hh = h * s * if active { 1.0 } else { 0.72 };
        surf.stroke_seg(x, cy - hh, x, cy + hh, hw, 0.9, color, 0.94);
    }
    if !active {
        surf.stroke_seg(
            cx - 9.0 * s,
            cy + 8.0 * s,
            cx + 9.0 * s,
            cy - 8.0 * s,
            1.1 * s,
            0.9,
            AMBER_ICE,
            0.94,
        );
    }
}

fn draw_icon_tray(surf: &mut Surface<'_>, cx: f32, cy: f32, s: f32, color: Rgb) {
    let hw = 1.0 * s;
    surf.stroke_seg(cx, cy - 7.0 * s, cx, cy + 2.0 * s, hw, 0.9, color, 0.92);
    surf.stroke_seg(
        cx - 4.5 * s,
        cy - 2.0 * s,
        cx,
        cy + 2.6 * s,
        hw,
        0.9,
        color,
        0.92,
    );
    surf.stroke_seg(
        cx + 4.5 * s,
        cy - 2.0 * s,
        cx,
        cy + 2.6 * s,
        hw,
        0.9,
        color,
        0.92,
    );
    surf.stroke_seg(
        cx - 7.0 * s,
        cy + 6.8 * s,
        cx + 7.0 * s,
        cy + 6.8 * s,
        hw,
        0.9,
        color,
        0.92,
    );
}

fn draw_icon_check(surf: &mut Surface<'_>, cx: f32, cy: f32, s: f32, color: Rgb) {
    let hw = 1.15 * s;
    surf.stroke_seg(
        cx - 4.5 * s,
        cy + 0.2 * s,
        cx - 1.2 * s,
        cy + 3.6 * s,
        hw,
        0.85,
        color,
        0.98,
    );
    surf.stroke_seg(
        cx - 1.2 * s,
        cy + 3.6 * s,
        cx + 5.2 * s,
        cy - 3.6 * s,
        hw,
        0.85,
        color,
        0.98,
    );
}

fn draw_icon_circle_dot(surf: &mut Surface<'_>, cx: f32, cy: f32, s: f32, color: Rgb) {
    surf.stroke_circle(cx, cy, 8.5 * s, 1.35 * s, color, 0.85);
    surf.fill_circle(cx, cy, 2.5 * s, color, 0.92);
}

#[allow(clippy::too_many_arguments)]
fn draw_acoustic_orb(
    surf: &mut Surface<'_>,
    cx: f32,
    cy: f32,
    s: f32,
    base_r: f32,
    phase: f32,
    in_vu: f32,
    out_vu: f32,
    state: LiveControlState,
    live: bool,
    with_ribbon: bool,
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
        0.05
    } else if live {
        (0.28 + in_vu * 0.72).clamp(0.24, 1.0)
    } else {
        0.32
    };
    let clean_energy = if state.muted {
        0.02
    } else if live {
        (0.18 + out_vu * 0.75).clamp(0.16, 1.0)
    } else {
        0.22
    };

    // Restrained ambient depth directly behind the acoustic anchor
    surf.radial_glow(cx, cy, base_r * 1.9, deep, 0.16 + 0.10 * energy, 2.3);

    const SEGS: usize = 160;
    let halo_r = 10.5 * s;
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
            (0.98, 2.0, 0.9, 0.0, 0.70, 0.85),
            (0.90, 1.4, 0.8, 2.1, 0.45, 0.60),
            (1.04, 1.8, 0.7, 4.2, 0.32, 0.50),
        ]
    } else {
        [
            (1.02, 9.5 * energy, 4.2 * energy, 0.0, 0.95, 0.95),
            (0.93, 7.8 * energy, 5.2 * clean_energy, 2.09, 0.78, 0.80),
            (1.08, 6.2 * energy, 3.8 * energy, 4.18, 0.56, 0.65),
        ]
    };

    let mut pts = [(0.0f32, 0.0f32); SEGS + 1];
    for (si, &(r_mul, a2, a3, off, intensity, core_mul)) in strand_cfgs.iter().enumerate() {
        let dir = if si % 2 == 0 { 1.0 } else { -1.0 };
        let t = phase * (0.72 + 0.20 * si as f32) * dir + off;
        let l5 = if state.mode == 2 && !state.muted {
            2.6 * energy
        } else {
            1.1 * energy
        };
        for (i, pt) in pts.iter_mut().enumerate() {
            let th = TAU * (i as f32 / SEGS as f32);
            let wobble = a2 * s * (2.0 * th + t).sin()
                + a3 * s * (3.0 * th - t * 1.3 + off).cos()
                + l5 * s * (5.0 * th + t * 0.8).sin();
            let rad = base_r * r_mul + wobble;
            *pt = (cx + rad * 1.04 * th.cos(), cy + rad * 0.96 * th.sin());
        }

        rasterize_polyline_sdf(&pts, bx0, by0, bw, bh, halo_r, &mut dist);

        for ly in 0..bh {
            let y = by0 + ly;
            let row = (ly * bw) as usize;
            for lx in 0..bw {
                let d = dist[row + lx as usize];
                if d >= halo_r {
                    continue;
                }
                let x = bx0 + lx;
                let u_h = (1.0 - d / halo_r).max(0.0);
                let ah = u_h * u_h * u_h * 0.28 * intensity;
                if ah > 0.003 {
                    surf.add_px(x, y, deep, ah);
                }
                let br = 4.0 * s;
                if d < br {
                    let u = 1.0 - d / br;
                    surf.add_px(x, y, mid, u * u * 0.50 * intensity);
                }
                let cr = 1.85 * s;
                if d < cr {
                    let u = 1.0 - d / cr;
                    surf.add_px(x, y, bright, u * u * (3.0 - 2.0 * u) * 0.80 * intensity);
                }
                let ir = 0.85 * s;
                if d < ir && core_mul > 0.65 {
                    let u = 1.0 - d / ir;
                    surf.add_px(x, y, ice, u * 0.64 * core_mul);
                }
            }
        }
    }

    if !with_ribbon {
        return;
    }

    let wave_y = cy + base_r + 28.0 * s;
    let wave_x0 = cx - 148.0 * s;
    let wave_w = 296.0 * s;
    const WSEGS: usize = 96;
    let raw_amp = if live {
        (2.6 + in_vu * 12.0) * s
    } else {
        2.8 * s
    };
    let clean_amp = if state.muted {
        0.3 * s
    } else if live {
        (1.6 + out_vu * 10.5) * s
    } else {
        1.8 * s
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

    let w_halo = 5.5 * s;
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

    rasterize_polyline_sdf(&raw_pts, wx0, wy0, wbw, wbh, 2.5 * s, &mut wdist);
    for ly in 0..wbh {
        let y = wy0 + ly;
        let row = (ly * wbw) as usize;
        for lx in 0..wbw {
            let d = wdist[row + lx as usize];
            if d < 1.6 * s {
                let u = 1.0 - d / (1.6 * s);
                surf.blend_px(wx0 + lx, y, INK_MUTED, u * u * 0.36);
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
            surf.add_px(x, y, mid, uh * uh * uh * 0.38);
            let cr = 1.65 * s;
            if d < cr {
                let u = 1.0 - d / cr;
                surf.add_px(x, y, bright, u * u * (3.0 - 2.0 * u) * 0.88);
            }
            let ir = 0.8 * s;
            if d < ir {
                let u = 1.0 - d / ir;
                surf.add_px(x, y, ice, u * 0.60);
            }
        }
    }
}

// ============================================================================
// Anti-Aliased App & System Tray Icon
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
                        let ring = (1.0 - ((d - 10.6).abs() / 2.2)).clamp(0.0, 1.0);
                        let core = (4.5 - d).clamp(0.0, 1.0);
                        let glow = (ring * 0.95 + core * 0.85).min(1.0);
                        px[idx] = pack_bgra(
                            clamp_u8(BG_OBSIDIAN.0 as f32 * (1.0 - glow) + r as f32 * glow),
                            clamp_u8(BG_OBSIDIAN.1 as f32 * (1.0 - glow) + g as f32 * glow),
                            clamp_u8(BG_OBSIDIAN.2 as f32 * (1.0 - glow) + b as f32 * glow),
                            clamp_u8(outer_cov * 255.0),
                        );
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
// App State, Onboarding Stamp, Live System Check & Hotkeys
// ============================================================================

impl DeckApp {
    fn new(ipc_dir: PathBuf, app_dir: PathBuf, initial_view: Option<View>) -> Self {
        let state = LiveControlState::read_from(&ipc_dir).unwrap_or_default();
        let _ = state.write_to(&ipc_dir);
        let sys = SystemStatus::probe(&app_dir);
        let telem = LiveTelemetry::read_from(&ipc_dir);
        let seen_welcome = welcome_stamp_path(&app_dir).is_file();
        let view = initial_view.unwrap_or(if !seen_welcome {
            View::Welcome
        } else {
            View::Control
        });
        Self {
            ipc_dir,
            app_dir,
            view,
            state,
            telem,
            sys,
            setup_feedback: None,
            in_vu: 0.0,
            out_vu: 0.0,
            anim_phase: 0.75,
            poll_ticks: 0,
            reduced_motion: query_reduced_motion(),
            main_hwnd: ptr::null_mut(),
            hud_hwnd: ptr::null_mut(),
            tray_icon: ptr::null_mut(),
            app_icon: ptr::null_mut(),
            tray_color_key: 255,
            hover_btn: None,
            focus_btn: None,
            dpi: 96,
            hits: Vec::with_capacity(16),
        }
    }

    fn is_live(&self) -> bool {
        self.telem.is_some_and(LiveTelemetry::is_fresh)
    }

    fn mark_welcome_done(&self) {
        let _ = fs::create_dir_all(&self.app_dir);
        let _ = fs::write(welcome_stamp_path(&self.app_dir), "v0.1.0\n");
    }

    fn switch_view(&mut self, view: View) {
        self.view = view;
        self.hover_btn = None;
        self.focus_btn = None;
        if view == View::Setup {
            self.sys = SystemStatus::probe(&self.app_dir);
        }
        if !self.main_hwnd.is_null() {
            unsafe { InvalidateRect(self.main_hwnd, ptr::null(), 0) };
        }
    }

    fn run_installer(&mut self, extra_args: &str, status_msg: &str) {
        if let Some(script) = find_installer_script(&self.app_dir) {
            let src_dir = script
                .parent()
                .map_or_else(|| ".".to_string(), |p| p.display().to_string());
            let args = format!(
                "-NoProfile -ExecutionPolicy Bypass -File \"{}\" -SourceDir \"{}\" -NoLaunch {}",
                script.display(),
                src_dir,
                extra_args
            );
            open_shell_target(self.main_hwnd, "runas", "powershell.exe", Some(&args));
            self.setup_feedback = Some(status_msg.to_string());
        } else {
            self.setup_feedback = Some(
                "Installer script not found beside app. Re-run quick_install.ps1.".to_string(),
            );
        }
        if !self.main_hwnd.is_null() {
            unsafe { InvalidateRect(self.main_hwnd, ptr::null(), 0) };
        }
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
            BtnId::WelcomeStart | BtnId::DotSetup | BtnId::OpenSetup => {
                self.switch_view(View::Setup);
            }
            BtnId::DotWelcome | BtnId::SetupBack => {
                self.switch_view(View::Welcome);
            }
            BtnId::WelcomeSkip | BtnId::SetupDone => {
                self.mark_welcome_done();
                self.switch_view(View::Control);
            }
            BtnId::SetupRowModels => {
                if !self.sys.models_ready {
                    self.run_installer("-ObsOnly", "Downloading verified noise model...");
                }
            }
            BtnId::SetupRowDriver => {
                if !self.sys.eq_apo_installed {
                    open_shell_target(self.main_hwnd, "open", EQ_APO_DOWNLOAD_URL, None);
                    self.setup_feedback = Some(
                        "Opened Equalizer APO download page. Status refreshes automatically."
                            .into(),
                    );
                    if !self.main_hwnd.is_null() {
                        unsafe { InvalidateRect(self.main_hwnd, ptr::null(), 0) };
                    }
                }
            }
            BtnId::SetupRowPlugin => {
                if !self.sys.eq_apo_connected {
                    if self.sys.eq_apo_installed {
                        self.run_installer("", "Enabling AudioGuard on your microphone...");
                    } else {
                        self.run_installer("-ObsOnly", "Installing AudioGuard plugin for OBS...");
                    }
                }
            }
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
        let order = match self.view {
            View::Welcome => WELCOME_TAB_ORDER,
            View::Setup => SETUP_TAB_ORDER,
            View::Control => CONTROL_TAB_ORDER,
        };
        let next = match self
            .focus_btn
            .and_then(|f| order.iter().position(|&b| b == f))
        {
            Some(idx) => {
                if reverse {
                    if idx == 0 { order.len() - 1 } else { idx - 1 }
                } else {
                    (idx + 1) % order.len()
                }
            }
            None => 0,
        };
        self.focus_btn = Some(order[next]);
        if !self.main_hwnd.is_null() {
            unsafe { InvalidateRect(self.main_hwnd, ptr::null(), 0) };
        }
    }

    fn poll_telemetry(&mut self) {
        self.poll_ticks = self.poll_ticks.wrapping_add(1);
        let visible = !self.main_hwnd.is_null() && unsafe { IsWindowVisible(self.main_hwnd) != 0 };
        if !visible && !self.poll_ticks.is_multiple_of(4) {
            return;
        }

        let mut need_redraw = false;

        // Auto-refresh installation readiness every ~1 second on Setup/Control
        if visible && self.poll_ticks.is_multiple_of(30) {
            let fresh = SystemStatus::probe(&self.app_dir);
            if fresh.models_ready != self.sys.models_ready
                || fresh.eq_apo_installed != self.sys.eq_apo_installed
                || fresh.eq_apo_connected != self.sys.eq_apo_connected
                || fresh.obs_connected != self.sys.obs_connected
            {
                self.sys = fresh;
                if fresh.all_ready() {
                    self.setup_feedback = Some("All checks passed. Ready to use.".into());
                }
                need_redraw = true;
            }
        }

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

        if visible && !self.reduced_motion && self.view != View::Setup {
            let speed = if self.state.muted {
                0.012
            } else if self.is_live() {
                0.052 + self.in_vu * 0.070
            } else {
                0.028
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
            (2u8, 52, 211, 153)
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
            "AudioGuard: Microphone muted (Ctrl+Alt+M)".to_string()
        } else if !self.state.enabled {
            "AudioGuard: Filter paused (Ctrl+Alt+N)".to_string()
        } else {
            let mode_s = match self.state.mode {
                0 => "Voice",
                1 => "Balanced",
                _ => "Singing",
            };
            format!("AudioGuard: {mode_s} active")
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
// ClearType Typography Helpers (Zero weight shift on selection)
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
// View 1: Recordly-Inspired First-Run Welcome Screen
// ============================================================================

fn paint_welcome_view(
    app: &mut DeckApp,
    hdc: windows_sys::Win32::Graphics::Gdi::HDC,
    px: &mut [u32],
    w: i32,
    h: i32,
) {
    let dpi = app.dpi;
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale(v, dpi);
    let pad = sc(32);

    let mut surf = Surface { w, h, px };
    surf.clear(BG_OBSIDIAN, 0xFF);

    // One dominant calm visual anchor
    let orb_cx = w as f32 * 0.5;
    let orb_cy = sc(178) as f32;
    draw_acoustic_orb(
        &mut surf,
        orb_cx,
        orb_cy,
        s,
        74.0 * s,
        app.anim_phase,
        0.48,
        0.26,
        LiveControlState::default(),
        false,
        false,
    );
    draw_icon_mic(
        &mut surf,
        orb_cx,
        orb_cy,
        1.15 * s,
        SAPPHIRE_ICE,
        BG_OBSIDIAN,
        false,
    );

    // Single filled primary CTA button
    let cta_r = RECT {
        left: pad,
        top: sc(434),
        right: w - pad,
        bottom: sc(480),
    };
    app.hits.push(HitRect {
        id: BtnId::WelcomeStart,
        rect: cta_r,
    });
    let cta_hover = app.hover_btn == Some(BtnId::WelcomeStart);
    let cta_focus = app.focus_btn == Some(BtnId::WelcomeStart);
    surf.round_rect(
        cta_r,
        12.0 * s,
        Some((
            if cta_hover {
                PRIMARY_HOVER
            } else {
                PRIMARY_FILL
            },
            1.0,
        )),
        None,
    );
    if cta_focus {
        surf.round_rect(
            RECT {
                left: cta_r.left - sc(3),
                top: cta_r.top - sc(3),
                right: cta_r.right + sc(3),
                bottom: cta_r.bottom + sc(3),
            },
            14.0 * s,
            None,
            Some((FOCUS_RING, 2.0 * s, 0.95)),
        );
    }

    // Quiet secondary link
    let skip_r = RECT {
        left: w / 2 - sc(84),
        top: sc(494),
        right: w / 2 + sc(84),
        bottom: sc(524),
    };
    app.hits.push(HitRect {
        id: BtnId::WelcomeSkip,
        rect: skip_r,
    });
    if app.focus_btn == Some(BtnId::WelcomeSkip) {
        surf.round_rect(skip_r, 8.0 * s, None, Some((FOCUS_RING, 2.0 * s, 0.95)));
    }

    // Recordly-style stage navigation dots
    let dot_y = sc(556) as f32;
    let d1_x = orb_cx - 10.0 * s;
    let d2_x = orb_cx + 10.0 * s;
    surf.fill_circle(d1_x, dot_y, 3.8 * s, INK_PRIMARY, 0.95);
    surf.fill_circle(d2_x, dot_y, 3.4 * s, INK_MUTED, 0.45);
    app.hits.push(HitRect {
        id: BtnId::DotWelcome,
        rect: RECT {
            left: (d1_x - 8.0 * s) as i32,
            top: (dot_y - 8.0 * s) as i32,
            right: (d1_x + 8.0 * s) as i32,
            bottom: (dot_y + 8.0 * s) as i32,
        },
    });
    app.hits.push(HitRect {
        id: BtnId::DotSetup,
        rect: RECT {
            left: (d2_x - 8.0 * s) as i32,
            top: (dot_y - 8.0 * s) as i32,
            right: (d2_x + 8.0 * s) as i32,
            bottom: (dot_y + 8.0 * s) as i32,
        },
    });

    unsafe {
        let f_h1 = make_font("Segoe UI Variable Display", sc(26), 600);
        let f_body = make_font("Segoe UI Variable Text", sc(14), 400);
        let f_cta = make_font("Segoe UI Variable Text", sc(14), 600);
        let f_link = make_font("Segoe UI Variable Text", sc(13), 500);

        draw_text(
            hdc,
            "Clear microphone on CPU",
            RECT {
                left: pad,
                top: sc(294),
                right: w - pad,
                bottom: sc(332),
            },
            f_h1,
            INK_PRIMARY,
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );
        draw_text(
            hdc,
            "Removes room noise directly on your Windows microphone while keeping speech and singing natural.",
            RECT {
                left: pad + sc(8),
                top: sc(340),
                right: w - pad - sc(8),
                bottom: sc(404),
            },
            f_body,
            INK_SECONDARY,
            DT_CENTER | DT_WORDBREAK,
        );
        draw_text(
            hdc,
            "Set up microphone",
            cta_r,
            f_cta,
            INK_PRIMARY,
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );
        draw_text(
            hdc,
            "Skip to controls",
            skip_r,
            f_link,
            if app.hover_btn == Some(BtnId::WelcomeSkip) {
                INK_PRIMARY
            } else {
                INK_SECONDARY
            },
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );

        for f in [f_h1, f_body, f_cta, f_link] {
            DeleteObject(f);
        }
    }
}

// ============================================================================
// View 2: Recordly-Inspired Live Setup Checklist (Full-Row Clickable)
// ============================================================================

fn paint_setup_view(
    app: &mut DeckApp,
    hdc: windows_sys::Win32::Graphics::Gdi::HDC,
    px: &mut [u32],
    w: i32,
    h: i32,
) {
    let dpi = app.dpi;
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale(v, dpi);
    let pad = sc(24);

    let mut surf = Surface { w, h, px };
    surf.clear(BG_OBSIDIAN, 0xFF);

    let back_r = RECT {
        left: pad,
        top: sc(20),
        right: pad + sc(66),
        bottom: sc(46),
    };
    app.hits.push(HitRect {
        id: BtnId::SetupBack,
        rect: back_r,
    });
    if app.hover_btn == Some(BtnId::SetupBack) {
        surf.round_rect(back_r, 8.0 * s, Some((SURFACE_TRACK, 0.95)), None);
    }
    if app.focus_btn == Some(BtnId::SetupBack) {
        surf.round_rect(back_r, 8.0 * s, None, Some((FOCUS_RING, 2.0 * s, 0.95)));
    }
    let bcy = (back_r.top + back_r.bottom) as f32 * 0.5;
    let bcx = pad as f32 + 6.0 * s;
    surf.stroke_seg(
        bcx + 4.5 * s,
        bcy - 4.5 * s,
        bcx,
        bcy,
        0.95 * s,
        0.85,
        INK_SECONDARY,
        0.95,
    );
    surf.stroke_seg(
        bcx,
        bcy,
        bcx + 4.5 * s,
        bcy + 4.5 * s,
        0.95 * s,
        0.85,
        INK_SECONDARY,
        0.95,
    );

    let plugin_action = if app.sys.eq_apo_connected {
        "Connected"
    } else if app.sys.eq_apo_installed {
        "Enable now"
    } else if app.sys.obs_connected {
        "OBS ready"
    } else {
        "Install for OBS"
    };

    let rows: [(BtnId, bool, &str, &str); 3] = [
        (
            BtnId::SetupRowModels,
            app.sys.models_ready,
            "Noise suppression model",
            if app.sys.models_ready {
                "Ready"
            } else {
                "Download"
            },
        ),
        (
            BtnId::SetupRowDriver,
            app.sys.eq_apo_installed,
            "Microphone audio driver",
            if app.sys.eq_apo_installed {
                "Installed"
            } else {
                "Get driver"
            },
        ),
        (
            BtnId::SetupRowPlugin,
            app.sys.filter_connected(),
            "Microphone filter",
            plugin_action,
        ),
    ];

    let row_y0 = sc(126);
    let row_h = sc(68);
    let row_gap = sc(12);
    let mut row_rects = [RECT {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    }; 3];

    for (i, &(id, done, _, _)) in rows.iter().enumerate() {
        let y = row_y0 + (i as i32) * (row_h + row_gap);
        let r = RECT {
            left: pad,
            top: y,
            right: w - pad,
            bottom: y + row_h,
        };
        row_rects[i] = r;
        app.hits.push(HitRect { id, rect: r });

        let hover = app.hover_btn == Some(id) && !done;
        let focus = app.focus_btn == Some(id);
        let bg = if hover { SURFACE_HOVER } else { SURFACE_TRACK };
        surf.round_rect(r, 14.0 * s, Some((bg, 1.0)), None);
        if focus {
            surf.round_rect(r, 14.0 * s, None, Some((FOCUS_RING, 2.0 * s, 0.95)));
        }

        let icx = r.left as f32 + 28.0 * s;
        let icy = (r.top + r.bottom) as f32 * 0.5;
        if done {
            surf.fill_circle(icx, icy, 12.0 * s, Rgb(12, 46, 38), 1.0);
            draw_icon_check(&mut surf, icx, icy, 0.92 * s, TEAL_BRIGHT);
        } else {
            draw_icon_circle_dot(&mut surf, icx, icy, 1.0 * s, SAPPHIRE_BRIGHT);
        }
    }

    // Single filled primary CTA at bottom
    let done_r = RECT {
        left: pad,
        top: sc(464),
        right: w - pad,
        bottom: sc(510),
    };
    app.hits.push(HitRect {
        id: BtnId::SetupDone,
        rect: done_r,
    });
    let done_hover = app.hover_btn == Some(BtnId::SetupDone);
    let done_focus = app.focus_btn == Some(BtnId::SetupDone);
    surf.round_rect(
        done_r,
        12.0 * s,
        Some((
            if done_hover {
                PRIMARY_HOVER
            } else {
                PRIMARY_FILL
            },
            1.0,
        )),
        None,
    );
    if done_focus {
        surf.round_rect(
            RECT {
                left: done_r.left - sc(3),
                top: done_r.top - sc(3),
                right: done_r.right + sc(3),
                bottom: done_r.bottom + sc(3),
            },
            14.0 * s,
            None,
            Some((FOCUS_RING, 2.0 * s, 0.95)),
        );
    }

    // Recordly-style stage navigation dots
    let orb_cx = w as f32 * 0.5;
    let dot_y = sc(556) as f32;
    let d1_x = orb_cx - 10.0 * s;
    let d2_x = orb_cx + 10.0 * s;
    surf.fill_circle(d1_x, dot_y, 3.4 * s, INK_MUTED, 0.45);
    surf.fill_circle(d2_x, dot_y, 3.8 * s, INK_PRIMARY, 0.95);
    app.hits.push(HitRect {
        id: BtnId::DotWelcome,
        rect: RECT {
            left: (d1_x - 8.0 * s) as i32,
            top: (dot_y - 8.0 * s) as i32,
            right: (d1_x + 8.0 * s) as i32,
            bottom: (dot_y + 8.0 * s) as i32,
        },
    });
    app.hits.push(HitRect {
        id: BtnId::DotSetup,
        rect: RECT {
            left: (d2_x - 8.0 * s) as i32,
            top: (dot_y - 8.0 * s) as i32,
            right: (d2_x + 8.0 * s) as i32,
            bottom: (dot_y + 8.0 * s) as i32,
        },
    });

    unsafe {
        let f_back = make_font("Segoe UI Variable Text", sc(13), 500);
        let f_title = make_font("Segoe UI Variable Display", sc(23), 600);
        let f_row = make_font("Segoe UI Variable Text", sc(14), 500);
        let f_act = make_font("Segoe UI Variable Text", sc(13), 600);
        let f_note = make_font("Segoe UI Variable Text", sc(12), 400);
        let f_cta = make_font("Segoe UI Variable Text", sc(14), 600);

        draw_text(
            hdc,
            "Back",
            RECT {
                left: back_r.left + sc(18),
                top: back_r.top,
                right: back_r.right,
                bottom: back_r.bottom,
            },
            f_back,
            INK_SECONDARY,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
        );
        draw_text(
            hdc,
            "Set up microphone",
            RECT {
                left: pad,
                top: sc(66),
                right: w - pad,
                bottom: sc(102),
            },
            f_title,
            INK_PRIMARY,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
        );

        for (i, &(_, done, title, action)) in rows.iter().enumerate() {
            let r = row_rects[i];
            draw_text(
                hdc,
                title,
                RECT {
                    left: r.left + sc(52),
                    top: r.top,
                    right: r.right - sc(116),
                    bottom: r.bottom,
                },
                f_row,
                INK_PRIMARY,
                DT_LEFT | DT_VCENTER | DT_SINGLELINE,
            );
            draw_text(
                hdc,
                action,
                RECT {
                    left: r.right - sc(116),
                    top: r.top,
                    right: r.right - sc(18),
                    bottom: r.bottom,
                },
                f_act,
                if done { TEAL_BRIGHT } else { SAPPHIRE_BRIGHT },
                DT_RIGHT | DT_VCENTER | DT_SINGLELINE,
            );
        }

        // Show guidance ONLY when an action is pending or user triggered a step
        let note = if let Some(ref msg) = app.setup_feedback {
            msg.as_str()
        } else if !app.sys.eq_apo_installed && !app.sys.obs_connected {
            "For Discord and Zoom, install Equalizer APO once, pick your mic in Configurator, then click Enable now."
        } else if app.sys.eq_apo_installed && !app.sys.eq_apo_connected {
            "Equalizer APO detected. Click Enable now to attach AudioGuard to your microphone."
        } else {
            ""
        };
        if !note.is_empty() {
            draw_text(
                hdc,
                note,
                RECT {
                    left: pad + sc(4),
                    top: sc(378),
                    right: w - pad - sc(4),
                    bottom: sc(436),
                },
                f_note,
                INK_SECONDARY,
                DT_LEFT | DT_WORDBREAK,
            );
        }

        draw_text(
            hdc,
            if app.sys.all_ready() {
                "Open AudioGuard"
            } else {
                "Continue to controls"
            },
            done_r,
            f_cta,
            INK_PRIMARY,
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );

        for f in [f_back, f_title, f_row, f_act, f_note, f_cta] {
            DeleteObject(f);
        }
    }
}

// ============================================================================
// View 3: Studio Calm Live Control View (Strict Minimalism, Zero Jargon)
// ============================================================================

fn paint_control_view(
    app: &mut DeckApp,
    hdc: windows_sys::Win32::Graphics::Gdi::HDC,
    px: &mut [u32],
    w: i32,
    h: i32,
) {
    let dpi = app.dpi;
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale(v, dpi);
    let pad = sc(24);
    let inner_w = w - pad * 2;
    let live = app.is_live();

    let mut surf = Surface { w, h, px };
    surf.clear(BG_OBSIDIAN, 0xFF);

    // 1. Calm Top Bar: brand left, badge ONLY for exceptions (Muted / Filter paused / Finish setup)
    let mut exception_badge: Option<(Rgb, Rgb, &str, Rgb, bool)> = None;
    if app.state.muted {
        exception_badge = Some((CRIMSON_FILL, CRIMSON_BRIGHT, "Muted", CRIMSON_ICE, false));
    } else if !app.state.enabled {
        exception_badge = Some((AMBER_FILL, AMBER_BRIGHT, "Filter paused", AMBER_ICE, false));
    } else if !app.sys.filter_connected() && !live {
        exception_badge = Some((
            SURFACE_TRACK,
            BORDER_QUIET,
            "Finish setup",
            SAPPHIRE_BRIGHT,
            true,
        ));
    }

    let badge_w = sc(108);
    let badge_h = sc(28);
    let badge_r = RECT {
        left: w - pad - badge_w,
        top: sc(20),
        right: w - pad,
        bottom: sc(20) + badge_h,
    };
    if let Some((bg, stroke, _, _, clickable)) = exception_badge {
        let hover = clickable && app.hover_btn == Some(BtnId::OpenSetup);
        surf.round_rect(
            badge_r,
            badge_h as f32 * 0.5,
            Some((if hover { SURFACE_HOVER } else { bg }, 1.0)),
            Some((stroke, 1.0 * s, 0.78)),
        );
        if clickable {
            app.hits.push(HitRect {
                id: BtnId::OpenSetup,
                rect: badge_r,
            });
        }
    }

    // 2. Dominant Anchor: Bioluminescent Acoustic Orb + Live Wave Ribbon
    let orb_cx = w as f32 * 0.5;
    let orb_cy = sc(142) as f32;
    draw_acoustic_orb(
        &mut surf,
        orb_cx,
        orb_cy,
        s,
        66.0 * s,
        app.anim_phase,
        app.in_vu,
        app.out_vu,
        app.state,
        live,
        true,
    );
    if app.state.muted {
        draw_icon_mic(
            &mut surf,
            orb_cx,
            orb_cy,
            1.05 * s,
            CRIMSON_BRIGHT,
            BG_OBSIDIAN,
            true,
        );
    }

    // 3. Action Trio: ONE filled primary CTA in center (Mute/Unmute), quiet ghost controls flanking
    let trio_cy = sc(320) as f32;
    let hero_r = 33.0 * s;
    let side_r = 23.0 * s;
    let side_dx = 104.0 * s;

    // Center: Single filled primary button
    let mute_rect = RECT {
        left: (orb_cx - hero_r - 8.0 * s).round() as i32,
        top: (trio_cy - hero_r - 4.0 * s).round() as i32,
        right: (orb_cx + hero_r + 8.0 * s).round() as i32,
        bottom: (trio_cy + hero_r + 24.0 * s).round() as i32,
    };
    app.hits.push(HitRect {
        id: BtnId::ToggleMute,
        rect: mute_rect,
    });
    let mute_hover = app.hover_btn == Some(BtnId::ToggleMute);
    let mute_focus = app.focus_btn == Some(BtnId::ToggleMute);
    let mc_fill = if app.state.muted {
        if mute_hover {
            CRIMSON_HOVER
        } else {
            CRIMSON_PRIMARY
        }
    } else if mute_hover {
        PRIMARY_HOVER
    } else {
        PRIMARY_FILL
    };
    surf.fill_circle(orb_cx, trio_cy, hero_r, mc_fill, 1.0);
    if mute_focus {
        surf.stroke_circle(orb_cx, trio_cy, hero_r + 4.0 * s, 2.0 * s, FOCUS_RING, 0.95);
    }
    draw_icon_mic(
        &mut surf,
        orb_cx,
        trio_cy,
        1.0 * s,
        INK_PRIMARY,
        mc_fill,
        app.state.muted,
    );

    // Left: Pause / Resume filter (quiet surface, warm amber tint only when paused)
    let flt_cx = orb_cx - side_dx;
    let flt_rect = RECT {
        left: (flt_cx - side_r - 14.0 * s).round() as i32,
        top: (trio_cy - side_r - 4.0 * s).round() as i32,
        right: (flt_cx + side_r + 14.0 * s).round() as i32,
        bottom: (trio_cy + side_r + 24.0 * s).round() as i32,
    };
    app.hits.push(HitRect {
        id: BtnId::ToggleFilter,
        rect: flt_rect,
    });
    let flt_hover = app.hover_btn == Some(BtnId::ToggleFilter);
    let flt_focus = app.focus_btn == Some(BtnId::ToggleFilter);
    let (fc_fill, fc_icon) = if app.state.enabled {
        (
            if flt_hover {
                SURFACE_HOVER
            } else {
                SURFACE_TRACK
            },
            INK_PRIMARY,
        )
    } else {
        (
            if flt_hover {
                Rgb(66, 36, 12)
            } else {
                AMBER_FILL
            },
            AMBER_BRIGHT,
        )
    };
    surf.fill_circle(flt_cx, trio_cy, side_r, fc_fill, 1.0);
    if flt_focus {
        surf.stroke_circle(flt_cx, trio_cy, side_r + 4.0 * s, 2.0 * s, FOCUS_RING, 0.95);
    }
    draw_icon_wave(
        &mut surf,
        flt_cx,
        trio_cy,
        0.88 * s,
        fc_icon,
        app.state.enabled,
    );

    // Right: Hide to tray (quiet surface)
    let tray_cx = orb_cx + side_dx;
    let tray_rect = RECT {
        left: (tray_cx - side_r - 14.0 * s).round() as i32,
        top: (trio_cy - side_r - 4.0 * s).round() as i32,
        right: (tray_cx + side_r + 14.0 * s).round() as i32,
        bottom: (trio_cy + side_r + 24.0 * s).round() as i32,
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
            SURFACE_TRACK
        },
        1.0,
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
        0.88 * s,
        if tray_hover {
            INK_PRIMARY
        } else {
            INK_SECONDARY
        },
    );

    // 4. Unified 3-Column Segmented Rails (Mode & Noise cut, zero borders, zero sublabels)
    let seg_pad = sc(4);
    let seg_w = (inner_w - seg_pad * 2) / 3;

    let mode_y = sc(416);
    let rail_h = sc(40);
    let mode_track = RECT {
        left: pad,
        top: mode_y,
        right: w - pad,
        bottom: mode_y + rail_h,
    };
    surf.round_rect(mode_track, 12.0 * s, Some((SURFACE_TRACK, 1.0)), None);

    let modes = [
        (BtnId::ModeSpeech, 0u32, "Voice"),
        (BtnId::ModeUniv, 1u32, "Balanced"),
        (BtnId::ModeSing, 2u32, "Singing"),
    ];
    let mut mode_rects = [RECT {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    }; 3];
    for (i, &(id, mval, _)) in modes.iter().enumerate() {
        let sx = pad + seg_pad + (i as i32) * seg_w;
        let sr = RECT {
            left: sx,
            top: mode_y + seg_pad,
            right: if i == 2 {
                w - pad - seg_pad
            } else {
                sx + seg_w - sc(2)
            },
            bottom: mode_y + rail_h - seg_pad,
        };
        mode_rects[i] = sr;
        app.hits.push(HitRect { id, rect: sr });
        let selected = app.state.mode == mval;
        let hover = app.hover_btn == Some(id);
        if selected {
            let fill = if app.state.enabled {
                SURFACE_SELECTED
            } else {
                SURFACE_HOVER
            };
            surf.round_rect(sr, 9.0 * s, Some((fill, 1.0)), None);
        } else if hover {
            surf.round_rect(sr, 9.0 * s, Some((SURFACE_HOVER, 0.85)), None);
        }
        if app.focus_btn == Some(id) {
            surf.round_rect(sr, 9.0 * s, None, Some((FOCUS_RING, 2.0 * s, 0.95)));
        }
    }

    let att_y = sc(490);
    let att_track = RECT {
        left: pad,
        top: att_y,
        right: w - pad,
        bottom: att_y + rail_h,
    };
    surf.round_rect(att_track, 12.0 * s, Some((SURFACE_TRACK, 1.0)), None);

    let att_db = app.state.att_db();
    let att_idx = if att_db > 50.0 {
        0
    } else if att_db > 15.0 {
        1
    } else {
        2
    };
    let att_btns = [
        (BtnId::AttMax, "Full"),
        (BtnId::AttNat, "Natural"),
        (BtnId::AttLight, "Light"),
    ];
    let mut att_rects = [RECT {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    }; 3];
    for (i, &(id, _)) in att_btns.iter().enumerate() {
        let sx = pad + seg_pad + (i as i32) * seg_w;
        let sr = RECT {
            left: sx,
            top: att_y + seg_pad,
            right: if i == 2 {
                w - pad - seg_pad
            } else {
                sx + seg_w - sc(2)
            },
            bottom: att_y + rail_h - seg_pad,
        };
        att_rects[i] = sr;
        app.hits.push(HitRect { id, rect: sr });
        if att_idx == i {
            surf.round_rect(sr, 9.0 * s, Some((SURFACE_SELECTED, 1.0)), None);
        } else if app.hover_btn == Some(id) {
            surf.round_rect(sr, 9.0 * s, Some((SURFACE_HOVER, 0.85)), None);
        }
        if app.focus_btn == Some(id) {
            surf.round_rect(sr, 9.0 * s, None, Some((FOCUS_RING, 2.0 * s, 0.95)));
        }
    }

    // 5. Calm Footer (reserved space for hover/focus tooltips — zero layout shift!)
    surf.hline(pad, w - pad, sc(548), BORDER_DIVIDER, 1.0);
    let setup_link = RECT {
        left: pad,
        top: sc(556),
        right: pad + sc(54),
        bottom: sc(582),
    };
    let quit_link = RECT {
        left: w - pad - sc(46),
        top: sc(556),
        right: w - pad,
        bottom: sc(582),
    };
    let active_tip = app
        .hover_btn
        .or(app.focus_btn)
        .map(|b| tooltip_for(b, app.state))
        .filter(|s| !s.is_empty());

    if active_tip.is_none()
        || app.hover_btn == Some(BtnId::OpenSetup)
        || app.hover_btn == Some(BtnId::Quit)
    {
        app.hits.push(HitRect {
            id: BtnId::OpenSetup,
            rect: setup_link,
        });
        app.hits.push(HitRect {
            id: BtnId::Quit,
            rect: quit_link,
        });
    }
    if app.focus_btn == Some(BtnId::OpenSetup) {
        surf.round_rect(setup_link, 6.0 * s, None, Some((FOCUS_RING, 2.0 * s, 0.95)));
    }
    if app.focus_btn == Some(BtnId::Quit) {
        surf.round_rect(quit_link, 6.0 * s, None, Some((FOCUS_RING, 2.0 * s, 0.95)));
    }

    // Typography pass (no duplicate app name below seamless titlebar; exact shared baseline)
    unsafe {
        let f_badge = make_font("Segoe UI Variable Text", sc(12), 500);
        let f_orb = make_font("Segoe UI Variable Display", sc(18), 600);
        let f_meter = make_font("Segoe UI Variable Text", sc(13), 500);
        let f_act = make_font("Segoe UI Variable Text", sc(12), 500);
        let f_sec = make_font("Segoe UI Variable Text", sc(12), 500);
        let f_seg = make_font("Segoe UI Variable Text", sc(13), 500);
        let f_foot = make_font("Segoe UI Variable Text", sc(12), 400);

        if let Some((_, _, label, fg, _)) = exception_badge {
            draw_text(
                hdc,
                label,
                badge_r,
                f_badge,
                fg,
                DT_CENTER | DT_VCENTER | DT_SINGLELINE,
            );
        }

        // Inside orb: single quiet state word (no sublabel)
        if !app.state.muted {
            let (orb_txt, orb_col) = if !app.state.enabled {
                ("Paused", AMBER_ICE)
            } else {
                let m = match app.state.mode {
                    0 => "Voice",
                    1 => "Balanced",
                    _ => "Singing",
                };
                (m, INK_PRIMARY)
            };
            draw_text(
                hdc,
                orb_txt,
                RECT {
                    left: pad,
                    top: sc(128),
                    right: w - pad,
                    bottom: sc(156),
                },
                f_orb,
                orb_col,
                DT_CENTER | DT_VCENTER | DT_SINGLELINE,
            );
        }

        // Live level readout beneath ribbon ONLY when audio is streaming
        if let Some(t) = app.telem
            && t.is_fresh()
        {
            let in_db = peak_to_db(t.in_peak);
            let out_db = peak_to_db(t.out_peak);
            let readout = if app.state.muted {
                "Microphone muted".to_string()
            } else if !app.state.enabled {
                format!("{:.0} dB unfiltered", in_db)
            } else if in_db > -60.0 && (in_db - out_db) >= 3.0 {
                format!("Noise reduced {:.0} dB", (in_db - out_db).min(60.0))
            } else {
                format!("{:.0} dB", out_db.max(-60.0))
            };
            draw_text(
                hdc,
                &readout,
                RECT {
                    left: pad,
                    top: sc(252),
                    right: w - pad,
                    bottom: sc(272),
                },
                f_meter,
                INK_SECONDARY,
                DT_CENTER | DT_VCENTER | DT_SINGLELINE,
            );
        }

        // Action labels locked on ONE shared horizontal baseline (Swiss grid alignment)
        let lbl_top = (trio_cy + hero_r + 10.0 * s).round() as i32;
        let lbl_bot = (trio_cy + hero_r + 28.0 * s).round() as i32;
        draw_text(
            hdc,
            if app.state.enabled {
                "Pause filter"
            } else {
                "Resume filter"
            },
            RECT {
                left: flt_rect.left - sc(14),
                top: lbl_top,
                right: flt_rect.right + sc(14),
                bottom: lbl_bot,
            },
            f_act,
            if app.state.enabled {
                INK_SECONDARY
            } else {
                AMBER_BRIGHT
            },
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );
        draw_text(
            hdc,
            if app.state.muted { "Unmute" } else { "Mute" },
            RECT {
                left: mute_rect.left - sc(12),
                top: lbl_top,
                right: mute_rect.right + sc(12),
                bottom: lbl_bot,
            },
            f_act,
            if app.state.muted {
                CRIMSON_BRIGHT
            } else {
                INK_PRIMARY
            },
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );
        draw_text(
            hdc,
            "Hide to tray",
            RECT {
                left: tray_rect.left - sc(14),
                top: lbl_top,
                right: tray_rect.right + sc(14),
                bottom: lbl_bot,
            },
            f_act,
            INK_SECONDARY,
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );

        // Mode & Noise cut headers (1 label per control, zero separators)
        draw_text(
            hdc,
            "Mode",
            RECT {
                left: pad + sc(2),
                top: sc(394),
                right: w - pad,
                bottom: sc(412),
            },
            f_sec,
            INK_MUTED,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
        );
        for (i, &(_, mval, label)) in modes.iter().enumerate() {
            let selected = app.state.mode == mval;
            draw_text(
                hdc,
                label,
                mode_rects[i],
                f_seg,
                if selected && app.state.enabled {
                    INK_PRIMARY
                } else {
                    INK_SECONDARY
                },
                DT_CENTER | DT_VCENTER | DT_SINGLELINE,
            );
        }

        draw_text(
            hdc,
            "Noise cut",
            RECT {
                left: pad + sc(2),
                top: sc(468),
                right: w - pad,
                bottom: sc(486),
            },
            f_sec,
            INK_MUTED,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
        );
        for (i, &(_, label)) in att_btns.iter().enumerate() {
            draw_text(
                hdc,
                label,
                att_rects[i],
                f_seg,
                if att_idx == i {
                    INK_PRIMARY
                } else {
                    INK_SECONDARY
                },
                DT_CENTER | DT_VCENTER | DT_SINGLELINE,
            );
        }

        // Footer: dynamic hover/focus tooltip OR quiet Setup + Quit links
        if let Some(tip) = active_tip
            && app.hover_btn != Some(BtnId::OpenSetup)
            && app.hover_btn != Some(BtnId::Quit)
        {
            draw_text(
                hdc,
                tip,
                RECT {
                    left: pad,
                    top: sc(556),
                    right: w - pad,
                    bottom: sc(582),
                },
                f_foot,
                INK_SECONDARY,
                DT_LEFT | DT_VCENTER | DT_SINGLELINE,
            );
        } else {
            draw_text(
                hdc,
                "Setup",
                setup_link,
                f_foot,
                if app.hover_btn == Some(BtnId::OpenSetup) {
                    INK_PRIMARY
                } else {
                    INK_MUTED
                },
                DT_LEFT | DT_VCENTER | DT_SINGLELINE,
            );
            draw_text(
                hdc,
                "Quit",
                quit_link,
                f_foot,
                if app.hover_btn == Some(BtnId::Quit) {
                    CRIMSON_BRIGHT
                } else {
                    INK_MUTED
                },
                DT_RIGHT | DT_VCENTER | DT_SINGLELINE,
            );
        }

        for f in [f_badge, f_orb, f_meter, f_act, f_sec, f_seg, f_foot] {
            DeleteObject(f);
        }
    }
}

fn paint_current_view(
    app: &mut DeckApp,
    hdc: windows_sys::Win32::Graphics::Gdi::HDC,
    px: &mut [u32],
    w: i32,
    h: i32,
) {
    app.hits.clear();
    match app.view {
        View::Welcome => paint_welcome_view(app, hdc, px, w, h),
        View::Setup => paint_setup_view(app, hdc, px, w, h),
        View::Control => paint_control_view(app, hdc, px, w, h),
    }
}

// ============================================================================
// Per-Pixel Anti-Aliased Floating Corner HUD Pill (Zero Separator Clutter)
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

    let (bg, rim, dot, left_txt, right_txt, left_col, right_col) = if app.state.muted {
        (
            CRIMSON_FILL,
            CRIMSON_BRIGHT,
            CRIMSON_BRIGHT,
            "Microphone muted",
            "Ctrl+Alt+M",
            CRIMSON_ICE,
            CRIMSON_BRIGHT,
        )
    } else if !app.state.enabled {
        (
            AMBER_FILL,
            AMBER_BRIGHT,
            AMBER_BRIGHT,
            "Filter paused",
            "Ctrl+Alt+N",
            AMBER_ICE,
            AMBER_BRIGHT,
        )
    } else {
        let mode_s = match app.state.mode {
            0 => "Voice",
            1 => "Balanced",
            _ => "Singing",
        };
        let att_s = if app.state.att_db() > 50.0 {
            "Full"
        } else if app.state.att_db() > 15.0 {
            "Natural"
        } else {
            "Light"
        };
        let dcol = if app.state.mode == 0 {
            TEAL_BRIGHT
        } else {
            SAPPHIRE_BRIGHT
        };
        (
            Rgb(10, 17, 32),
            BORDER_QUIET,
            dcol,
            mode_s,
            att_s,
            INK_PRIMARY,
            INK_SECONDARY,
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
    surf.round_rect(r, rad, Some((bg, 1.0)), Some((rim, 1.2 * s, 0.90)));
    surf.fill_circle(sc(22) as f32, h as f32 * 0.5, 4.0 * s, dot, 1.0);

    unsafe {
        let f_left = make_font("Segoe UI Variable Text", sc(13), 500);
        let f_right = make_font("Segoe UI Variable Text", sc(12), 400);
        draw_text(
            hdc,
            left_txt,
            RECT {
                left: sc(36),
                top: r.top,
                right: w - sc(92),
                bottom: r.bottom,
            },
            f_left,
            left_col,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
        );
        draw_text(
            hdc,
            right_txt,
            RECT {
                left: w - sc(96),
                top: r.top,
                right: r.right - sc(16),
                bottom: r.bottom,
            },
            f_right,
            right_col,
            DT_RIGHT | DT_VCENTER | DT_SINGLELINE,
        );
        DeleteObject(f_left);
        DeleteObject(f_right);
    }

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
                    let k = a as f32 / 255.0;
                    px[idx] = pack_bgra(
                        clamp_u8(((c >> 16) & 0xFF) as f32 * k),
                        clamp_u8(((c >> 8) & 0xFF) as f32 * k),
                        clamp_u8((c & 0xFF) as f32 * k),
                        a,
                    );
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
// Tray Menu & Window Procedures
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
        add(MENU_SHOW, "Open AudioGuard", false);
        add(MENU_SETUP, "Microphone setup...", false);
        AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());
        add(
            MENU_TOGGLE,
            "Noise filter active (Ctrl+Alt+N)",
            state.enabled,
        );
        add(MENU_MUTE, "Mute microphone (Ctrl+Alt+M)", state.muted);
        AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());
        add(MENU_MODE_SPEECH, "Mode: Voice", state.mode == 0);
        add(MENU_MODE_UNIV, "Mode: Balanced", state.mode == 1);
        add(MENU_MODE_SING, "Mode: Singing", state.mode == 2);
        AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());
        add(MENU_ATT_MAX, "Noise cut: Full", state.att_db() > 50.0);
        add(
            MENU_ATT_NAT,
            "Noise cut: Natural (20 dB)",
            state.att_db() <= 50.0 && state.att_db() > 15.0,
        );
        add(
            MENU_ATT_LIGHT,
            "Noise cut: Light (12 dB)",
            state.att_db() <= 15.0,
        );
        AppendMenuW(menu, MF_SEPARATOR, 0, ptr::null());
        add(MENU_QUIT, "Quit AudioGuard", false);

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
                    MENU_SETUP => {
                        app.switch_view(View::Setup);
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
                            paint_current_view(app, mem, px, cw, ch);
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
                        if app.view == View::Setup {
                            app.switch_view(View::Control);
                        } else {
                            app.handle_action(BtnId::HideTray, false);
                        }
                    } else if app.view == View::Control && vk == b'M' as u16 {
                        app.handle_action(BtnId::ToggleMute, true);
                    } else if app.view == View::Control && vk == b'N' as u16 {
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
                "0" | "speech" | "voice" => st.mode = 0,
                "1" | "universal" | "univ" | "balanced" => st.mode = 1,
                "2" | "singing" | "sing" | "v6" => st.mode = 2,
                _ => st.mode = (st.mode + 1) % 3,
            }
            st.enabled = true;
        }
        "att" => match args.get(1).map(String::as_str).unwrap_or("next") {
            "max" | "full" | "100" => st.att_lim = 1.0,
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
        let border = BORDER_QUIET.to_colorref();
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
        let mut app = DeckApp::new(default_ipc_dir(), default_app_dir(), Some(View::Control));
        app.dpi = 96;
        app.in_vu = 0.72;
        app.out_vu = 0.24;
        app.anim_phase = 0.85;
        let _ = save_bmp_surface(
            &out_dir.join("deck_preview.bmp"),
            BASE_W,
            BASE_H,
            |dc, px| {
                paint_current_view(&mut app, dc, px, BASE_W, BASE_H);
            },
        );
        app.view = View::Welcome;
        let _ = save_bmp_surface(
            &out_dir.join("welcome_preview.bmp"),
            BASE_W,
            BASE_H,
            |dc, px| {
                paint_current_view(&mut app, dc, px, BASE_W, BASE_H);
            },
        );
        app.view = View::Setup;
        let _ = save_bmp_surface(
            &out_dir.join("setup_preview.bmp"),
            BASE_W,
            BASE_H,
            |dc, px| {
                paint_current_view(&mut app, dc, px, BASE_W, BASE_H);
            },
        );
        app.view = View::Control;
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
    let forced_view = if args.iter().any(|a| a == "--welcome") {
        Some(View::Welcome)
    } else if args.iter().any(|a| a == "--setup") {
        Some(View::Setup)
    } else if args.iter().any(|a| a == "--control") {
        Some(View::Control)
    } else {
        None
    };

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
    let title_w = wide("AudioGuard");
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

        let mut app = DeckApp::new(default_ipc_dir(), default_app_dir(), forced_view);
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
