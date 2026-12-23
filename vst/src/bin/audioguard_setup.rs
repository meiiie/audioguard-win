//! AudioGuardSetup: zero-checkbox Chrome/NekoHub-style native Win32 GUI installer
//! and self-uninstaller for AudioGuard on Windows x64.
//!
//! Supports:
//! - Self-contained embedded ZIP trailer (`AGBUNDLE` + u64 len + 32-byte SHA-256)
//! - Online fallback downloading verified `AudioGuard-VST-0.1.0-win-x64.zip` + `SHA256SUMS.txt`
//! - Atomic `.tmp` swaps, Windows Installed Apps (`HKCU\...\Uninstall\AudioGuard`) registration,
//!   Start Menu & Desktop shortcuts, User `PATH`, minimized logon autostart, and Equalizer APO
//!   `Stage: capture` auto-wiring (with UAC only when `C:\Program Files\EqualizerAPO` exists)
//! - Clean native `--uninstall` GUI mode registered directly with Windows Settings -> Installed Apps.

#![windows_subsystem = "windows"]

use std::cell::RefCell;
use std::f32::consts::TAU;
use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Dwm::{
    DWMWA_BORDER_COLOR, DWMWA_WINDOW_CORNER_PREFERENCE, DwmSetWindowAttribute,
};
use windows_sys::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BeginPaint, BitBlt, CLEARTYPE_QUALITY,
    CLIP_DEFAULT_PRECIS, CreateCompatibleDC, CreateDIBSection, CreateFontW, DEFAULT_CHARSET,
    DEFAULT_PITCH, DIB_RGB_COLORS, DT_CENTER, DT_NOPREFIX, DT_SINGLELINE, DT_VCENTER, DT_WORDBREAK,
    DeleteDC, DeleteObject, DrawTextW, EndPaint, FF_DONTCARE, HFONT, InvalidateRect,
    OUT_DEFAULT_PRECIS, PAINTSTRUCT, SRCCOPY, SelectObject, SetBkMode, SetTextColor, TRANSPARENT,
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
    SM_CYSCREEN, SPI_GETCLIENTAREAANIMATION, SW_MINIMIZE, SW_SHOW, SendMessageW, SetTimer,
    ShowWindow, SystemParametersInfoW, TranslateMessage, WM_DESTROY, WM_ERASEBKGND, WM_KEYDOWN,
    WM_LBUTTONDOWN, WM_MOUSEMOVE, WM_NCLBUTTONDOWN, WM_PAINT, WM_TIMER, WNDCLASSEXW,
    WS_EX_APPWINDOW, WS_POPUP, WS_VISIBLE,
};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const APP_VERSION: &str = "0.1.0";
const REPO_SLUG: &str = "meiiie/audioguard-win";
const BUNDLE_MAGIC: &[u8; 8] = b"AGBUNDLE";

const LOGICAL_W: i32 = 448;
const LOGICAL_H: i32 = 276;
const TIMER_ID: usize = 1;
const HTCAPTION: usize = 2;

#[derive(Clone, Copy)]
struct Rgb(u8, u8, u8);

impl Rgb {
    const fn to_colorref(self) -> COLORREF {
        (self.0 as u32) | ((self.1 as u32) << 8) | ((self.2 as u32) << 16)
    }
}

const BG_OBSIDIAN: Rgb = Rgb(6, 10, 20); // #060A14
const SURFACE_HOVER: Rgb = Rgb(20, 32, 56); // #142038
const SURFACE_TRACK: Rgb = Rgb(17, 27, 48); // #111B30
const BORDER_QUIET: Rgb = Rgb(26, 42, 72); // #1A2A48
const INK_PRIMARY: Rgb = Rgb(244, 248, 255); // #F4F8FF
const INK_SECONDARY: Rgb = Rgb(154, 173, 201); // #9AADC9
const INK_MUTED: Rgb = Rgb(119, 140, 171); // #778CAB
const SAPPHIRE_DEEP: Rgb = Rgb(29, 78, 216); // #1D4ED8
const SAPPHIRE_MID: Rgb = Rgb(14, 165, 233); // #0EA5E9
const SAPPHIRE_BRIGHT: Rgb = Rgb(56, 189, 248); // #38BDF8
const SAPPHIRE_ICE: Rgb = Rgb(224, 244, 255); // #E0F4FF
const TEAL_BRIGHT: Rgb = Rgb(52, 211, 153); // #34D399
const CRIMSON_DEEP: Rgb = Rgb(185, 28, 28); // #B91C1C
const CRIMSON_BRIGHT: Rgb = Rgb(248, 113, 113); // #F87171
const CRIMSON_FILL: Rgb = Rgb(52, 14, 20); // #340E14

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-256 (zero external crate dependencies)
// ============================================================================

struct Sha256 {
    h: [u32; 8],
    len_bits: u64,
    buf: [u8; 64],
    buf_len: usize,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            len_bits: 0,
            buf: [0; 64],
            buf_len: 0,
        }
    }

    fn compress(h: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for (i, &wi) in w.iter().enumerate() {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.len_bits = self.len_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.h, &block);
                self.buf_len = 0;
            }
        }
        for chunk in data.chunks_exact(64) {
            let mut block = [0u8; 64];
            block.copy_from_slice(chunk);
            Self::compress(&mut self.h, &block);
        }
        let rem = data.chunks_exact(64).remainder();
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            Self::compress(&mut self.h, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&self.len_bits.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.h, &block);
        let mut out = [0u8; 32];
        for (i, word) in self.h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

fn sha256_file(path: &Path) -> Result<[u8; 32], String> {
    let mut f = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("Read error on {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize())
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

// ============================================================================
// Setup Arguments & Progress State
// ============================================================================

#[derive(Debug, Clone)]
struct SetupArgs {
    uninstall: bool,
    silent: bool,
    local_zip: Option<PathBuf>,
    install_dir: Option<PathBuf>,
    eq_apo_dir: PathBuf,
    obs_vst_dir: PathBuf,
    ipc_dir: Option<PathBuf>,
    start_menu_dir: Option<PathBuf>,
    install_obs: bool,
    obs_only: bool,
    no_autostart: bool,
    no_registry: bool,
    no_desktop_shortcut: bool,
    no_path: bool,
    no_launch: bool,
    skip_model_download: bool,
    preview_mode: Option<PreviewMode>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreviewMode {
    Downloading,
    Done,
    Error,
    Uninstall,
}

impl SetupArgs {
    fn parse() -> Self {
        let mut out = Self {
            uninstall: false,
            silent: false,
            local_zip: None,
            install_dir: None,
            eq_apo_dir: PathBuf::from(r"C:\Program Files\EqualizerAPO"),
            obs_vst_dir: PathBuf::from(r"C:\Program Files\VSTPlugins"),
            ipc_dir: None,
            start_menu_dir: None,
            install_obs: false,
            obs_only: false,
            no_autostart: false,
            no_registry: false,
            no_desktop_shortcut: false,
            no_path: false,
            no_launch: false,
            skip_model_download: false,
            preview_mode: None,
        };
        let mut it = std::env::args().skip(1);
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--uninstall" => out.uninstall = true,
                "--silent" | "/S" | "/quiet" => out.silent = true,
                "--install-obs" => out.install_obs = true,
                "--obs-only" => out.obs_only = true,
                "--no-autostart" => out.no_autostart = true,
                "--no-registry" => out.no_registry = true,
                "--no-desktop-shortcut" => out.no_desktop_shortcut = true,
                "--no-path" => out.no_path = true,
                "--no-launch" => out.no_launch = true,
                "--skip-model-download" => out.skip_model_download = true,
                "--preview" => out.preview_mode = Some(PreviewMode::Downloading),
                "--preview-done" => out.preview_mode = Some(PreviewMode::Done),
                "--preview-error" => out.preview_mode = Some(PreviewMode::Error),
                "--preview-uninstall" => out.preview_mode = Some(PreviewMode::Uninstall),
                "--local-zip" => {
                    if let Some(v) = it.next() {
                        out.local_zip = Some(PathBuf::from(v));
                    }
                }
                "--install-dir" => {
                    if let Some(v) = it.next() {
                        out.install_dir = Some(PathBuf::from(v));
                    }
                }
                "--eq-apo-dir" => {
                    if let Some(v) = it.next() {
                        out.eq_apo_dir = PathBuf::from(v);
                    }
                }
                "--obs-vst-dir" => {
                    if let Some(v) = it.next() {
                        out.obs_vst_dir = PathBuf::from(v);
                    }
                }
                "--ipc-dir" => {
                    if let Some(v) = it.next() {
                        out.ipc_dir = Some(PathBuf::from(v));
                    }
                }
                "--start-menu-dir" => {
                    if let Some(v) = it.next() {
                        out.start_menu_dir = Some(PathBuf::from(v));
                    }
                }
                _ => {}
            }
        }
        out
    }

    fn resolved_install_dir(&self) -> PathBuf {
        self.install_dir.clone().unwrap_or_else(|| {
            std::env::var("LOCALAPPDATA")
                .map(|v| PathBuf::from(v).join("AudioGuard"))
                .unwrap_or_else(|_| PathBuf::from(r"C:\AudioGuard"))
        })
    }

    fn resolved_ipc_dir(&self) -> PathBuf {
        self.ipc_dir.clone().unwrap_or_else(|| {
            std::env::var("PUBLIC")
                .map(|v| PathBuf::from(v).join("AudioGuard"))
                .unwrap_or_else(|_| PathBuf::from(r"C:\Users\Public\AudioGuard"))
        })
    }
}

#[derive(Debug, Clone)]
struct UiProgress {
    title: String,
    subtitle: String,
    target_pct: Option<u8>,
    failed: bool,
    finished: bool,
    log_path: Option<PathBuf>,
}

impl Default for UiProgress {
    fn default() -> Self {
        Self {
            title: "Preparing AudioGuard".to_string(),
            subtitle: String::new(),
            target_pct: None,
            failed: false,
            finished: false,
            log_path: None,
        }
    }
}

fn update_ui(state: &Arc<Mutex<UiProgress>>, title: &str, subtitle: &str, pct: Option<u8>) {
    if let Ok(mut g) = state.lock() {
        g.title = title.to_string();
        g.subtitle = subtitle.to_string();
        g.target_pct = match (g.target_pct, pct) {
            (Some(prev), Some(next)) => Some(prev.max(next.min(100))),
            (None, Some(next)) => Some(next.min(100)),
            (prev, None) => prev,
        };
        g.failed = false;
    }
}

fn set_error(state: &Arc<Mutex<UiProgress>>, title: &str, detail: &str, log_path: Option<PathBuf>) {
    if let Ok(mut g) = state.lock() {
        g.title = title.to_string();
        g.subtitle = detail.to_string();
        g.target_pct = Some(0);
        g.failed = true;
        g.log_path = log_path;
    }
}

// ============================================================================
// Hidden PowerShell UTF-16LE Base64 Runner (zero console flash, zero mojibake)
// ============================================================================

fn encode_ps_utf16le_base64(script: &str) -> String {
    let wrapped = format!(
        "[Console]::InputEncoding = [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)\r\n\
         $OutputEncoding = [Console]::OutputEncoding\r\n\
         $ErrorActionPreference = 'Stop'\r\n\
         {script}"
    );
    let mut bytes = Vec::with_capacity(wrapped.len() * 2);
    for unit in wrapped.encode_utf16() {
        bytes.extend_from_slice(&unit.to_le_bytes());
    }
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let t = (b0 << 16) | (b1 << 8) | b2;
        out.push(TBL[((t >> 18) & 0x3F) as usize] as char);
        out.push(TBL[((t >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TBL[((t >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TBL[(t & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn run_hidden_ps(script: &str) -> Result<String, String> {
    let enc = encode_ps_utf16le_base64(script);
    let output = Command::new("powershell.exe")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-EncodedCommand",
            &enc,
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| format!("Could not start PowerShell: {e}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    if output.status.success() {
        Ok(stdout)
    } else if !stderr.is_empty() {
        let line = stderr
            .lines()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("System installer step failed");
        Err(line.to_string())
    } else {
        Err(format!(
            "Installer exited with code {:?}",
            output.status.code()
        ))
    }
}

fn ps_sq(s: &str) -> String {
    s.replace('\'', "''")
}

fn append_log(log_path: &Path, line: &str) {
    if let Some(p) = log_path.parent() {
        let _ = fs::create_dir_all(p);
    }
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(log_path) {
        let _ = writeln!(f, "{line}");
    }
}

/// Checks if this executable carries an embedded `AGBUNDLE` ZIP trailer:
/// `[PE bytes][zip payload][u64 zip_len LE][32-byte sha256][b"AGBUNDLE"]`
fn extract_embedded_zip(dst_zip: &Path) -> Result<bool, String> {
    let exe_path = std::env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    let mut f = File::open(&exe_path).map_err(|e| format!("open self exe failed: {e}"))?;
    let total = f
        .metadata()
        .map_err(|e| format!("stat self exe failed: {e}"))?
        .len();
    const FOOTER_LEN: u64 = 8 + 32 + 8;
    if total <= FOOTER_LEN {
        return Ok(false);
    }
    f.seek(SeekFrom::End(-(FOOTER_LEN as i64)))
        .map_err(|e| format!("seek footer failed: {e}"))?;
    let mut footer = [0u8; 48];
    f.read_exact(&mut footer)
        .map_err(|e| format!("read footer failed: {e}"))?;
    if &footer[40..48] != BUNDLE_MAGIC {
        return Ok(false);
    }
    let payload_len = u64::from_le_bytes(footer[0..8].try_into().unwrap());
    let expected_sha: [u8; 32] = footer[8..40].try_into().unwrap();
    if payload_len == 0 || payload_len + FOOTER_LEN >= total {
        return Err("Embedded installer payload is corrupted.".into());
    }
    let start = total - FOOTER_LEN - payload_len;
    f.seek(SeekFrom::Start(start))
        .map_err(|e| format!("seek payload failed: {e}"))?;
    let mut out = File::create(dst_zip).map_err(|e| format!("create temp zip failed: {e}"))?;
    let mut hasher = Sha256::new();
    let mut rem = payload_len;
    let mut buf = [0u8; 65536];
    while rem > 0 {
        let want = (rem as usize).min(buf.len());
        f.read_exact(&mut buf[..want])
            .map_err(|e| format!("read embedded payload failed: {e}"))?;
        hasher.update(&buf[..want]);
        out.write_all(&buf[..want])
            .map_err(|e| format!("write temp zip failed: {e}"))?;
        rem -= want as u64;
    }
    out.flush()
        .map_err(|e| format!("flush temp zip failed: {e}"))?;
    let actual_sha = hasher.finalize();
    if actual_sha != expected_sha {
        let _ = fs::remove_file(dst_zip);
        return Err("Embedded package SHA-256 verification failed.".into());
    }
    Ok(true)
}

fn find_adjacent_bundle_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    if dir.join("audioguard_vst.dll").is_file()
        && dir.join("audioguard_deck.exe").is_file()
        && dir.join("install_vst.ps1").is_file()
    {
        return Some(dir.to_path_buf());
    }
    None
}

// ============================================================================
// Install & Uninstall Pipelines
// ============================================================================

fn run_pipeline(args: SetupArgs, state: Arc<Mutex<UiProgress>>) -> Result<(), String> {
    if let Some(mode) = args.preview_mode {
        match mode {
            PreviewMode::Downloading => {
                update_ui(
                    &state,
                    "Installing AudioGuard",
                    "Verifying noise suppression model",
                    Some(62),
                );
            }
            PreviewMode::Done => {
                if let Ok(mut g) = state.lock() {
                    g.title = "Ready".into();
                    g.subtitle = "AudioGuard has been installed.".into();
                    g.target_pct = Some(100);
                    g.finished = true;
                }
            }
            PreviewMode::Error => {
                set_error(
                    &state,
                    "Installation failed",
                    "Could not reach GitHub Releases. Check your network connection.",
                    None,
                );
            }
            PreviewMode::Uninstall => {
                update_ui(
                    &state,
                    "Removing AudioGuard",
                    "Restoring audio configuration",
                    Some(58),
                );
            }
        }
        return Ok(());
    }

    if args.uninstall {
        return execute_uninstall(&args, &state);
    }
    execute_install(&args, &state)
}

fn execute_install(args: &SetupArgs, state: &Arc<Mutex<UiProgress>>) -> Result<(), String> {
    let app_dir = args.resolved_install_dir();
    let ipc_dir = args.resolved_ipc_dir();
    let log_path = app_dir.join("setup.log");
    fs::create_dir_all(&app_dir).map_err(|e| format!("Could not create install folder: {e}"))?;
    append_log(&log_path, "=== AudioGuardSetup install start ===");

    update_ui(state, "Preparing AudioGuard", "", None);
    let stage_dir = app_dir.join("setup_stage");
    let _ = fs::remove_dir_all(&stage_dir);

    // 1. Obtain bundle: local_zip -> embedded AGBUNDLE -> adjacent dist/vst -> GitHub Release v0.1.0
    let tmp_zip = app_dir.join(format!("AudioGuard-VST-{APP_VERSION}-win-x64.zip"));
    let mut delete_tmp_zip = false;

    let src_dir = if let Some(ref lz) = args.local_zip {
        if !lz.is_file() {
            return Err(format!("Local package not found: {}", lz.display()));
        }
        update_ui(state, "Extracting AudioGuard", "", Some(38));
        extract_zip_ps(lz, &stage_dir)?;
        stage_dir.clone()
    } else if extract_embedded_zip(&tmp_zip)? {
        delete_tmp_zip = true;
        update_ui(state, "Extracting AudioGuard", "SHA-256 verified", Some(42));
        extract_zip_ps(&tmp_zip, &stage_dir)?;
        stage_dir.clone()
    } else if let Some(adj) = find_adjacent_bundle_dir() {
        update_ui(state, "Installing AudioGuard", "", Some(42));
        adj
    } else {
        delete_tmp_zip = true;
        download_verified_release_zip(args, &app_dir, &tmp_zip, &log_path, state)?;
        update_ui(state, "Extracting AudioGuard", "", Some(58));
        extract_zip_ps(&tmp_zip, &stage_dir)?;
        stage_dir.clone()
    };
    if delete_tmp_zip {
        let _ = fs::remove_file(&tmp_zip);
    }

    let install_ps1 = src_dir.join("install_vst.ps1");
    if !install_ps1.is_file() {
        return Err("Installer bundle is missing install_vst.ps1.".into());
    }

    // 2. Run verified install_vst.ps1 (models + binaries + Start Menu + Equalizer APO / OBS)
    update_ui(
        state,
        "Verifying noise model",
        "Checking SHA-256 checksums",
        Some(68),
    );
    let mut ps_flags = vec![
        format!("-SourceDir '{}'", ps_sq(&src_dir.to_string_lossy())),
        format!("-EqApoDir '{}'", ps_sq(&args.eq_apo_dir.to_string_lossy())),
        format!(
            "-ObsVstDir '{}'",
            ps_sq(&args.obs_vst_dir.to_string_lossy())
        ),
        format!("-AppInstallDir '{}'", ps_sq(&app_dir.to_string_lossy())),
        format!("-IpcDir '{}'", ps_sq(&ipc_dir.to_string_lossy())),
        "-NoLaunch".to_string(),
    ];
    if let Some(ref sm) = args.start_menu_dir {
        ps_flags.push(format!("-StartMenuDir '{}'", ps_sq(&sm.to_string_lossy())));
    }
    if args.install_obs {
        ps_flags.push("-InstallObs".into());
    }
    if args.obs_only {
        ps_flags.push("-ObsOnly".into());
    }
    if args.no_autostart {
        ps_flags.push("-NoAutostart".into());
    }
    if args.no_registry {
        ps_flags.push("-SkipRegistry".into());
    }
    if args.skip_model_download {
        ps_flags.push("-SkipModelDownload".into());
    }

    let eq_needs_admin = !args.obs_only
        && args.eq_apo_dir.is_dir()
        && args
            .eq_apo_dir
            .to_string_lossy()
            .to_ascii_lowercase()
            .starts_with(r"c:\program files");
    let obs_needs_admin = (args.install_obs || args.obs_only)
        && args
            .obs_vst_dir
            .to_string_lossy()
            .to_ascii_lowercase()
            .starts_with(r"c:\program files");

    let inner_cmd = format!(
        "& '{}' {}\nif ($LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}",
        ps_sq(&install_ps1.to_string_lossy()),
        ps_flags.join(" ")
    );
    let run_install_script = if eq_needs_admin || obs_needs_admin {
        let inner_b64 = encode_ps_utf16le_base64(&inner_cmd);
        format!(
            "$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)\n\
             if ($isAdmin) {{\n\
               {inner_cmd}\n\
             }} else {{\n\
               $p = Start-Process -FilePath 'powershell.exe' -Verb RunAs -Wait -PassThru -WindowStyle Hidden -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-EncodedCommand','{inner_b64}')\n\
               if ($p.ExitCode -ne 0) {{ exit $p.ExitCode }}\n\
             }}"
        )
    } else {
        inner_cmd
    };

    update_ui(state, "Installing AudioGuard", "", Some(82));
    if let Err(err) = run_hidden_ps(&run_install_script) {
        append_log(&log_path, &format!("install_vst.ps1 error: {err}"));
        return Err(err);
    }

    // 3. Install self into %LOCALAPPDATA%\AudioGuard\AudioGuardSetup.exe for Windows Settings -> Uninstall
    let installed_setup = app_dir.join("AudioGuardSetup.exe");
    if let Ok(self_exe) = std::env::current_exe()
        && self_exe != installed_setup
    {
        let tmp_self = app_dir.join("AudioGuardSetup.tmp.exe");
        // Copy only the PE binary (strip any embedded AGBUNDLE trailer so installed uninstaller stays ~310 KB)
        if copy_pe_without_bundle(&self_exe, &tmp_self).is_ok() {
            let _ = fs::rename(&tmp_self, &installed_setup);
        } else {
            let _ = fs::copy(&self_exe, &installed_setup);
        }
    }

    // 4. Register Windows Installed Apps (Add/Remove Programs), Desktop shortcut, and User PATH
    update_ui(state, "Finishing setup", "", Some(93));
    let deck_exe = app_dir.join("audioguard_deck.exe");
    let reg_script = build_post_install_ps(
        &app_dir,
        &deck_exe,
        &installed_setup,
        !args.no_registry,
        !args.no_desktop_shortcut,
        !args.no_path,
    );
    if !reg_script.is_empty()
        && let Err(err) = run_hidden_ps(&reg_script)
    {
        append_log(&log_path, &format!("post-install warning: {err}"));
    }

    let _ = fs::remove_dir_all(&stage_dir);
    append_log(&log_path, "=== AudioGuardSetup install complete ===");

    if let Ok(mut g) = state.lock() {
        g.title = "Ready".into();
        g.subtitle = String::new();
        g.target_pct = Some(100);
        g.finished = true;
    }

    // 5. Launch AudioGuard straight into Welcome / Setup screen
    if !args.no_launch && deck_exe.is_file() {
        let _ = Command::new(&deck_exe)
            .arg("--welcome")
            .current_dir(&app_dir)
            .spawn();
    }

    Ok(())
}

fn copy_pe_without_bundle(src: &Path, dst: &Path) -> Result<(), String> {
    let mut f = File::open(src).map_err(|e| e.to_string())?;
    let total = f.metadata().map_err(|e| e.to_string())?.len();
    const FOOTER_LEN: u64 = 48;
    let mut copy_len = total;
    if total > FOOTER_LEN {
        f.seek(SeekFrom::End(-(FOOTER_LEN as i64)))
            .map_err(|e| e.to_string())?;
        let mut footer = [0u8; 48];
        if f.read_exact(&mut footer).is_ok() && &footer[40..48] == BUNDLE_MAGIC {
            let payload_len = u64::from_le_bytes(footer[0..8].try_into().unwrap());
            if payload_len + FOOTER_LEN < total {
                copy_len = total - FOOTER_LEN - payload_len;
            }
        }
    }
    f.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let mut out = File::create(dst).map_err(|e| e.to_string())?;
    let mut rem = copy_len;
    let mut buf = [0u8; 65536];
    while rem > 0 {
        let take = (rem as usize).min(buf.len());
        f.read_exact(&mut buf[..take]).map_err(|e| e.to_string())?;
        out.write_all(&buf[..take]).map_err(|e| e.to_string())?;
        rem -= take as u64;
    }
    Ok(())
}

fn build_post_install_ps(
    app_dir: &Path,
    deck_exe: &Path,
    setup_exe: &Path,
    register_arp: bool,
    desktop_shortcut: bool,
    add_path: bool,
) -> String {
    let mut parts = Vec::new();
    let app_s = ps_sq(&app_dir.to_string_lossy());
    let deck_s = ps_sq(&deck_exe.to_string_lossy());
    let setup_s = ps_sq(&setup_exe.to_string_lossy());

    if add_path {
        parts.push(format!(
            "$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')\n\
             if ($userPath -notlike '*{app_s}*') {{\n\
               $next = if ([string]::IsNullOrWhiteSpace($userPath)) {{ '{app_s}' }} else {{ \"$userPath;{app_s}\" }}\n\
               [Environment]::SetEnvironmentVariable('Path', $next, 'User')\n\
             }}"
        ));
    }
    if desktop_shortcut {
        parts.push(format!(
            "$desk = [Environment]::GetFolderPath('Desktop')\n\
             if (-not [string]::IsNullOrWhiteSpace($desk) -and (Test-Path $desk)) {{\n\
               $ws = New-Object -ComObject WScript.Shell\n\
               $sc = $ws.CreateShortcut((Join-Path $desk 'AudioGuard.lnk'))\n\
               $sc.TargetPath = '{deck_s}'\n\
               $sc.WorkingDirectory = '{app_s}'\n\
               $sc.IconLocation = '{deck_s},0'\n\
               $sc.Description = 'AudioGuard Real-Time Microphone Denoiser'\n\
               $sc.Save()\n\
             }}"
        ));
    }
    if register_arp {
        parts.push(format!(
            "$k = 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\AudioGuard'\n\
             New-Item -Path $k -Force | Out-Null\n\
             Set-ItemProperty -Path $k -Name 'DisplayName' -Value 'AudioGuard'\n\
             Set-ItemProperty -Path $k -Name 'DisplayVersion' -Value '{APP_VERSION}'\n\
             Set-ItemProperty -Path $k -Name 'Publisher' -Value 'The Wiii Lab'\n\
             Set-ItemProperty -Path $k -Name 'DisplayIcon' -Value '{deck_s},0'\n\
             Set-ItemProperty -Path $k -Name 'InstallLocation' -Value '{app_s}'\n\
             Set-ItemProperty -Path $k -Name 'UninstallString' -Value '\"{setup_s}\" --uninstall'\n\
             Set-ItemProperty -Path $k -Name 'QuietUninstallString' -Value '\"{setup_s}\" --uninstall --silent'\n\
             Set-ItemProperty -Path $k -Name 'URLInfoAbout' -Value 'https://github.com/{REPO_SLUG}'\n\
             Set-ItemProperty -Path $k -Name 'EstimatedSize' -Type DWord -Value 6200\n\
             Set-ItemProperty -Path $k -Name 'NoModify' -Type DWord -Value 1\n\
             Set-ItemProperty -Path $k -Name 'NoRepair' -Type DWord -Value 1"
        ));
    }
    parts.join("\n")
}

fn download_verified_release_zip(
    _args: &SetupArgs,
    app_dir: &Path,
    dst_zip: &Path,
    log_path: &Path,
    state: &Arc<Mutex<UiProgress>>,
) -> Result<(), String> {
    let asset = format!("AudioGuard-VST-{APP_VERSION}-win-x64.zip");
    let base_url = format!("https://github.com/{REPO_SLUG}/releases/download/v{APP_VERSION}");
    let zip_url = format!("{base_url}/{asset}");
    let sha_url = format!("{base_url}/SHA256SUMS.txt");
    let tmp_dl = app_dir.join(format!("{asset}.download"));
    let sha_path = app_dir.join("SHA256SUMS.txt.tmp");
    let prog_path = app_dir.join("setup.progress");
    let _ = fs::remove_file(&prog_path);

    update_ui(state, "Downloading AudioGuard", "", Some(12));

    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_c = Arc::clone(&stop);
    let st_c = Arc::clone(state);
    let p_c = prog_path.clone();
    let poller = std::thread::spawn(move || {
        while !stop_c.load(std::sync::atomic::Ordering::Relaxed) {
            if let Ok(raw) = fs::read_to_string(&p_c)
                && let Ok(pct) = raw.trim().parse::<u8>()
            {
                let mapped = 12 + (u16::from(pct.min(100)) * 42 / 100) as u8;
                update_ui(&st_c, "Downloading AudioGuard", "", Some(mapped));
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    });

    let dl_ps = format!(
        r#"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
Invoke-WebRequest -Uri '{sha_url}' -OutFile '{sha_dst}' -UseBasicParsing -TimeoutSec 30
$req = [System.Net.HttpWebRequest]::Create('{zip_url}')
$req.UserAgent = 'AudioGuardSetup/{APP_VERSION}'
$resp = $req.GetResponse()
$total = $resp.ContentLength
$in = $resp.GetResponseStream()
$out = [System.IO.File]::Create('{tmp_dst}')
$buf = New-Object byte[] 65536
$read = 0L
$last = -1
try {{
    while (($n = $in.Read($buf, 0, $buf.Length)) -gt 0) {{
        $out.Write($buf, 0, $n)
        $read += $n
        if ($total -gt 0) {{
            $pct = [int](($read * 100L) / $total)
            if ($pct -ne $last) {{
                $last = $pct
                [System.IO.File]::WriteAllText('{prog}', "$pct")
            }}
        }}
    }}
}} finally {{
    $out.Dispose()
    $in.Dispose()
    $resp.Dispose()
}}
"#,
        sha_url = ps_sq(&sha_url),
        sha_dst = ps_sq(&sha_path.to_string_lossy()),
        zip_url = ps_sq(&zip_url),
        tmp_dst = ps_sq(&tmp_dl.to_string_lossy()),
        prog = ps_sq(&prog_path.to_string_lossy()),
    );

    let res = run_hidden_ps(&dl_ps);
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let _ = poller.join();
    let _ = fs::remove_file(&prog_path);
    if let Err(err) = res {
        append_log(log_path, &format!("download failed: {err}"));
        let _ = fs::remove_file(&tmp_dl);
        let _ = fs::remove_file(&sha_path);
        return Err("Could not download AudioGuard from GitHub Releases.".into());
    }

    let sums = fs::read_to_string(&sha_path)
        .map_err(|_| "Could not read SHA256SUMS.txt from GitHub Release.".to_string())?;
    let _ = fs::remove_file(&sha_path);
    let expected = sums
        .lines()
        .find_map(|line| {
            let mut parts = line.split_whitespace();
            let hash = parts.next()?;
            let name = parts.next()?.trim_start_matches('*');
            if name.eq_ignore_ascii_case(&asset) && hash.len() == 64 {
                Some(hash.to_ascii_lowercase())
            } else {
                None
            }
        })
        .ok_or_else(|| "Checksum entry not found in SHA256SUMS.txt.".to_string())?;

    let actual = hex_encode(&sha256_file(&tmp_dl)?);
    if actual != expected {
        let _ = fs::remove_file(&tmp_dl);
        return Err("Downloaded archive failed SHA-256 verification.".into());
    }
    let _ = fs::remove_file(dst_zip);
    fs::rename(&tmp_dl, dst_zip).map_err(|e| format!("Could not stage archive: {e}"))?;
    Ok(())
}

fn extract_zip_ps(zip_path: &Path, dst_dir: &Path) -> Result<(), String> {
    let ps = format!(
        "New-Item -ItemType Directory -Force -Path '{}' | Out-Null\n\
         Expand-Archive -LiteralPath '{}' -DestinationPath '{}' -Force",
        ps_sq(&dst_dir.to_string_lossy()),
        ps_sq(&zip_path.to_string_lossy()),
        ps_sq(&dst_dir.to_string_lossy()),
    );
    run_hidden_ps(&ps).map(|_| ())
}

fn execute_uninstall(args: &SetupArgs, state: &Arc<Mutex<UiProgress>>) -> Result<(), String> {
    let app_dir = args.resolved_install_dir();
    let ipc_dir = args.resolved_ipc_dir();
    update_ui(state, "Removing AudioGuard", "", Some(25));

    let uninst_ps1 = app_dir.join("uninstall_vst.ps1");
    if uninst_ps1.is_file() {
        let mut flags = vec![
            format!("-EqApoDir '{}'", ps_sq(&args.eq_apo_dir.to_string_lossy())),
            format!(
                "-ObsVstDir '{}'",
                ps_sq(&args.obs_vst_dir.to_string_lossy())
            ),
            format!("-AppInstallDir '{}'", ps_sq(&app_dir.to_string_lossy())),
            format!("-IpcDir '{}'", ps_sq(&ipc_dir.to_string_lossy())),
            "-RemoveObs".to_string(),
        ];
        if let Some(ref sm) = args.start_menu_dir {
            flags.push(format!("-StartMenuDir '{}'", ps_sq(&sm.to_string_lossy())));
        }
        if args.no_registry {
            flags.push("-SkipRegistry".into());
        }
        update_ui(
            state,
            "Removing AudioGuard",
            "Restoring audio settings",
            Some(62),
        );
        let inner_uninst = format!(
            "& '{}' {}",
            ps_sq(&uninst_ps1.to_string_lossy()),
            flags.join(" ")
        );
        let uninst_needs_admin = (args
            .eq_apo_dir
            .join("VSTPlugins")
            .join("audioguard_vst.dll")
            .is_file()
            && args
                .eq_apo_dir
                .to_string_lossy()
                .to_ascii_lowercase()
                .starts_with(r"c:\program files"))
            || (args.obs_vst_dir.join("audioguard_vst.dll").is_file()
                && args
                    .obs_vst_dir
                    .to_string_lossy()
                    .to_ascii_lowercase()
                    .starts_with(r"c:\program files"));
        let script = if uninst_needs_admin {
            let b64 = encode_ps_utf16le_base64(&inner_uninst);
            format!(
                "$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)\n\
                 if ($isAdmin) {{\n\
                   {inner_uninst}\n\
                 }} else {{\n\
                   Start-Process -FilePath 'powershell.exe' -Verb RunAs -Wait -WindowStyle Hidden -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-EncodedCommand','{b64}')\n\
                 }}"
            )
        } else {
            inner_uninst
        };
        let _ = run_hidden_ps(&script);
    }

    // Remove Desktop shortcut, User PATH entry, and Windows Installed Apps entry
    update_ui(state, "Cleaning up shortcuts", "", Some(84));
    let mut cleanup_parts = Vec::new();
    if !args.no_path {
        let app_s = ps_sq(&app_dir.to_string_lossy());
        cleanup_parts.push(format!(
            "$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')\n\
             if (-not [string]::IsNullOrWhiteSpace($userPath)) {{\n\
               $parts = $userPath -split ';' | Where-Object {{ $_ -and ($_.TrimEnd('\\') -ine '{app_s}'.TrimEnd('\\')) }}\n\
               [Environment]::SetEnvironmentVariable('Path', ($parts -join ';'), 'User')\n\
             }}"
        ));
    }
    if !args.no_desktop_shortcut {
        cleanup_parts.push(
            "$d = Join-Path ([Environment]::GetFolderPath('Desktop')) 'AudioGuard.lnk'\n\
             if (Test-Path -LiteralPath $d) { Remove-Item -LiteralPath $d -Force }"
                .to_string(),
        );
    }
    if !args.no_registry {
        cleanup_parts.push(
            "$k = 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\AudioGuard'\n\
             if (Test-Path $k) { Remove-Item -Path $k -Recurse -Force }"
                .to_string(),
        );
    }
    if !cleanup_parts.is_empty() {
        let _ = run_hidden_ps(&cleanup_parts.join("\n"));
    }

    // Schedule silent self-cleanup of install folder after this EXE exits (if running from inside app_dir)
    if let Ok(self_exe) = std::env::current_exe()
        && self_exe.starts_with(&app_dir)
    {
        let _ = Command::new("cmd.exe")
            .args([
                "/C",
                &format!(
                    "ping 127.0.0.1 -n 3 >nul & rmdir /s /q \"{}\"",
                    app_dir.display()
                ),
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn();
    } else if app_dir.is_dir() {
        let _ = fs::remove_dir_all(&app_dir);
    }

    if let Ok(mut g) = state.lock() {
        g.title = "AudioGuard removed".into();
        g.subtitle = String::new();
        g.target_pct = Some(100);
        g.finished = true;
    }
    Ok(())
}

// ============================================================================
// Pure-Rust Frameless Windows 11 Obsidian Installer GUI (Zero Checkboxes!)
// ============================================================================

struct SetupGui {
    progress: Arc<Mutex<UiProgress>>,
    started: Instant,
    displayed_pct: f32,
    anim_phase: f32,
    reduced_motion: bool,
    hover_btn: u8, // 1 = minimize, 2 = close, 3 = open log / retry
    auto_close_at: Option<Instant>,
    dpi: u32,
}

thread_local! {
    static GUI: RefCell<Option<SetupGui>> = const { RefCell::new(None) };
}

fn wide(s: &str) -> Vec<u16> {
    OsStr::new(s).encode_wide().chain(Some(0)).collect()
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

#[inline]
fn pack_bgra(r: u8, g: u8, b: u8, a: u8) -> u32 {
    ((a as u32) << 24) | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
}

#[inline]
fn clamp_u8(v: f32) -> u8 {
    v.clamp(0.0, 255.0) as u8
}

#[inline]
fn sdf_rr(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, r: f32) -> f32 {
    let qx = (px - cx).abs() - (hx - r);
    let qy = (py - cy).abs() - (hy - r);
    let ox = qx.max(0.0);
    let oy = qy.max(0.0);
    (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - r
}

#[inline]
fn dist_seg(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let l2 = dx * dx + dy * dy;
    if l2 <= 1e-6 {
        return ((px - x0) * (px - x0) + (py - y0) * (py - y0)).sqrt();
    }
    let t = (((px - x0) * dx + (py - y0) * dy) / l2).clamp(0.0, 1.0);
    let qx = x0 + t * dx;
    let qy = y0 + t * dy;
    ((px - qx) * (px - qx) + (py - qy) * (py - qy)).sqrt()
}

struct Surf<'a> {
    w: i32,
    h: i32,
    px: &'a mut [u32],
}

impl<'a> Surf<'a> {
    fn clear(&mut self, c: Rgb) {
        self.px.fill(pack_bgra(c.0, c.1, c.2, 0xFF));
    }

    #[inline]
    fn blend(&mut self, x: i32, y: i32, c: Rgb, a: f32) {
        if x < 0 || y < 0 || x >= self.w || y >= self.h || a <= 0.002 {
            return;
        }
        let a = a.min(1.0);
        let idx = (y * self.w + x) as usize;
        let dst = self.px[idx];
        let inv = 1.0 - a;
        self.px[idx] = pack_bgra(
            clamp_u8((((dst >> 16) & 0xFF) as f32) * inv + c.0 as f32 * a),
            clamp_u8((((dst >> 8) & 0xFF) as f32) * inv + c.1 as f32 * a),
            clamp_u8(((dst & 0xFF) as f32) * inv + c.2 as f32 * a),
            0xFF,
        );
    }

    #[inline]
    fn add(&mut self, x: i32, y: i32, c: Rgb, a: f32) {
        if x < 0 || y < 0 || x >= self.w || y >= self.h || a <= 0.002 {
            return;
        }
        let idx = (y * self.w + x) as usize;
        let dst = self.px[idx];
        self.px[idx] = pack_bgra(
            clamp_u8((((dst >> 16) & 0xFF) as f32) + c.0 as f32 * a),
            clamp_u8((((dst >> 8) & 0xFF) as f32) + c.1 as f32 * a),
            clamp_u8(((dst & 0xFF) as f32) + c.2 as f32 * a),
            0xFF,
        );
    }

    fn round_rect(
        &mut self,
        r: RECT,
        rad: f32,
        fill: Option<(Rgb, f32)>,
        stroke: Option<(Rgb, f32, f32)>,
    ) {
        let cx = (r.left + r.right) as f32 * 0.5;
        let cy = (r.top + r.bottom) as f32 * 0.5;
        let hx = ((r.right - r.left) as f32 * 0.5).max(1.0);
        let hy = ((r.bottom - r.top) as f32 * 0.5).max(1.0);
        let rad = rad.min(hx).min(hy);
        let pad = stroke.map_or(1.5, |(_, w, _)| w + 1.5);
        for y in ((r.top as f32 - pad).floor() as i32).max(0)
            ..=((r.bottom as f32 + pad).ceil() as i32).min(self.h - 1)
        {
            let py = y as f32 + 0.5;
            for x in ((r.left as f32 - pad).floor() as i32).max(0)
                ..=((r.right as f32 + pad).ceil() as i32).min(self.w - 1)
            {
                let d = sdf_rr(x as f32 + 0.5, py, cx, cy, hx, hy, rad);
                if let Some((fc, fa)) = fill {
                    let cov = (0.5 - d).clamp(0.0, 1.0);
                    if cov > 0.0 {
                        self.blend(x, y, fc, cov * fa);
                    }
                }
                if let Some((sc, sw, sa)) = stroke {
                    let sd = (d + sw * 0.5).abs() - sw * 0.5;
                    let cov = (0.5 - sd).clamp(0.0, 1.0);
                    if cov > 0.0 {
                        self.blend(x, y, sc, cov * sa);
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, hw: f32, c: Rgb, a: f32) {
        let pad = hw + 1.5;
        for y in (y0.min(y1) - pad).floor().max(0.0) as i32
            ..=(y0.max(y1) + pad).ceil().min((self.h - 1) as f32) as i32
        {
            let py = y as f32 + 0.5;
            for x in (x0.min(x1) - pad).floor().max(0.0) as i32
                ..=(x0.max(x1) + pad).ceil().min((self.w - 1) as f32) as i32
            {
                let d = dist_seg(x as f32 + 0.5, py, x0, y0, x1, y1);
                let cov = (hw + 0.9 - d).clamp(0.0, 1.0);
                if cov > 0.0 {
                    self.blend(x, y, c, cov * a);
                }
            }
        }
    }

    fn fill_circle(&mut self, cx: f32, cy: f32, rad: f32, c: Rgb, a: f32) {
        let pad = rad + 1.5;
        for y in ((cy - pad).floor() as i32).max(0)..=((cy + pad).ceil() as i32).min(self.h - 1) {
            let dy = y as f32 + 0.5 - cy;
            for x in ((cx - pad).floor() as i32).max(0)..=((cx + pad).ceil() as i32).min(self.w - 1)
            {
                let dx = x as f32 + 0.5 - cx;
                let cov = (0.5 - ((dx * dx + dy * dy).sqrt() - rad)).clamp(0.0, 1.0);
                if cov > 0.0 {
                    self.blend(x, y, c, cov * a);
                }
            }
        }
    }
}

fn draw_setup_orb(surf: &mut Surf<'_>, cx: f32, cy: f32, s: f32, phase: f32, snap: &UiProgress) {
    let base_r = 36.0 * s;
    let halo_r = 8.0 * s;
    let (deep, mid, bright, ice) = if snap.failed {
        (CRIMSON_DEEP, CRIMSON_DEEP, CRIMSON_BRIGHT, INK_PRIMARY)
    } else if snap.finished {
        (Rgb(13, 148, 136), TEAL_BRIGHT, TEAL_BRIGHT, INK_PRIMARY)
    } else {
        (SAPPHIRE_DEEP, SAPPHIRE_MID, SAPPHIRE_BRIGHT, SAPPHIRE_ICE)
    };

    const SEGS: usize = 120;
    let pad = (base_r * 1.32 + halo_r).ceil() as i32;
    let bx0 = (cx as i32 - pad).max(0);
    let by0 = (cy as i32 - pad).max(0);
    let bx1 = (cx as i32 + pad).min(surf.w - 1);
    let by1 = (cy as i32 + pad).min(surf.h - 1);
    let bw = (bx1 - bx0 + 1).max(1);
    let bh = (by1 - by0 + 1).max(1);
    let mut dist = vec![0.0f32; (bw * bh) as usize];
    let mut pts = [(0.0f32, 0.0f32); SEGS + 1];

    let loops: [(f32, f32, f32, f32); 2] = if snap.failed || snap.finished {
        [(1.0, 0.0, 0.0, 0.95), (0.91, 0.0, 1.6, 0.45)]
    } else {
        [(1.02, 3.6, 0.0, 0.95), (0.93, 3.0, 2.2, 0.72)]
    };

    for (li, &(rm, amp, off, inten)) in loops.iter().enumerate() {
        let dir = if li == 0 { 1.0 } else { -1.0 };
        for (i, pt) in pts.iter_mut().enumerate() {
            let th = TAU * (i as f32 / SEGS as f32);
            let wob = amp * s * (2.0 * th + phase * dir + off).sin()
                + (amp * 0.5) * s * (3.0 * th - phase * 1.3 + off).cos();
            let rad = base_r * rm + wob;
            *pt = (cx + rad * th.cos(), cy + rad * th.sin());
        }
        dist.fill(halo_r + 2.0);
        for seg in pts.windows(2) {
            let (x0, y0) = seg[0];
            let (x1, y1) = seg[1];
            let p = halo_r + 1.0;
            let lx0 = ((x0.min(x1) - p).floor() as i32 - bx0).max(0);
            let lx1 = ((x0.max(x1) + p).ceil() as i32 - bx0).min(bw - 1);
            let ly0 = ((y0.min(y1) - p).floor() as i32 - by0).max(0);
            let ly1 = ((y0.max(y1) + p).ceil() as i32 - by0).min(bh - 1);
            for ly in ly0..=ly1 {
                let py = (by0 + ly) as f32 + 0.5;
                let row = (ly * bw) as usize;
                for lx in lx0..=lx1 {
                    let d = dist_seg((bx0 + lx) as f32 + 0.5, py, x0, y0, x1, y1);
                    let cell = &mut dist[row + lx as usize];
                    if d < *cell {
                        *cell = d;
                    }
                }
            }
        }
        for ly in 0..bh {
            let y = by0 + ly;
            let row = (ly * bw) as usize;
            for lx in 0..bw {
                let d = dist[row + lx as usize];
                if d >= halo_r {
                    continue;
                }
                let x = bx0 + lx;
                let uh = 1.0 - d / halo_r;
                surf.add(x, y, deep, uh * uh * uh * 0.28 * inten);
                let br = 3.2 * s;
                if d < br {
                    let u = 1.0 - d / br;
                    surf.add(x, y, mid, u * u * 0.50 * inten);
                }
                let cr = 1.5 * s;
                if d < cr {
                    let u = 1.0 - d / cr;
                    surf.add(x, y, bright, u * u * (3.0 - 2.0 * u) * 0.85 * inten);
                }
                let ir = 0.7 * s;
                if d < ir && li == 0 {
                    surf.add(x, y, ice, (1.0 - d / ir) * 0.65);
                }
            }
        }
    }

    // Center glyph: check when finished, X when failed, clean mic when installing
    if snap.finished {
        surf.line(
            cx - 9.0 * s,
            cy + 0.5 * s,
            cx - 2.5 * s,
            cy + 7.5 * s,
            1.45 * s,
            TEAL_BRIGHT,
            0.98,
        );
        surf.line(
            cx - 2.5 * s,
            cy + 7.5 * s,
            cx + 10.5 * s,
            cy - 7.0 * s,
            1.45 * s,
            TEAL_BRIGHT,
            0.98,
        );
    } else if snap.failed {
        surf.line(
            cx - 7.5 * s,
            cy - 7.5 * s,
            cx + 7.5 * s,
            cy + 7.5 * s,
            1.4 * s,
            CRIMSON_BRIGHT,
            0.98,
        );
        surf.line(
            cx + 7.5 * s,
            cy - 7.5 * s,
            cx - 7.5 * s,
            cy + 7.5 * s,
            1.4 * s,
            CRIMSON_BRIGHT,
            0.98,
        );
    } else {
        // Condenser mic silhouette
        let cap = RECT {
            left: (cx - 3.6 * s).round() as i32,
            top: (cy - 9.8 * s).round() as i32,
            right: (cx + 3.6 * s).round() as i32,
            bottom: (cy + 1.2 * s).round() as i32,
        };
        surf.round_rect(cap, 3.6 * s, Some((SAPPHIRE_ICE, 0.95)), None);
        let ar = 6.8 * s;
        let acy = cy - 1.5 * s;
        for i in 0..16 {
            let a0 = std::f32::consts::PI * (i as f32 / 16.0);
            let a1 = std::f32::consts::PI * ((i + 1) as f32 / 16.0);
            surf.line(
                cx + ar * a0.cos(),
                acy + ar * a0.sin(),
                cx + ar * a1.cos(),
                acy + ar * a1.sin(),
                0.9 * s,
                SAPPHIRE_ICE,
                0.94,
            );
        }
        surf.line(cx, acy + ar, cx, cy + 8.8 * s, 0.9 * s, SAPPHIRE_ICE, 0.94);
        surf.line(
            cx - 4.2 * s,
            cy + 8.8 * s,
            cx + 4.2 * s,
            cy + 8.8 * s,
            0.9 * s,
            SAPPHIRE_ICE,
            0.94,
        );
    }
}

fn error_action_rects(w: i32, h: i32, dpi: u32, has_log: bool) -> (RECT, Option<RECT>) {
    let btn_h = scale(32, dpi);
    let btn_y = h - scale(48, dpi);
    if has_log {
        let gap = scale(10, dpi);
        let log_w = scale(96, dpi);
        let close_w = scale(92, dpi);
        let total = log_w + gap + close_w;
        let x0 = (w - total) / 2;
        let log_r = RECT {
            left: x0,
            top: btn_y,
            right: x0 + log_w,
            bottom: btn_y + btn_h,
        };
        let close_r = RECT {
            left: log_r.right + gap,
            top: btn_y,
            right: log_r.right + gap + close_w,
            bottom: btn_y + btn_h,
        };
        (close_r, Some(log_r))
    } else {
        let close_w = scale(104, dpi);
        let x0 = (w - close_w) / 2;
        (
            RECT {
                left: x0,
                top: btn_y,
                right: x0 + close_w,
                bottom: btn_y + btn_h,
            },
            None,
        )
    }
}

fn pt_in(r: RECT, x: i32, y: i32) -> bool {
    x >= r.left && x <= r.right && y >= r.top && y <= r.bottom
}

fn hit_control(x: i32, y: i32, w: i32, h: i32, dpi: u32, failed: bool, has_log: bool) -> u8 {
    let top = scale(10, dpi);
    let bw = scale(30, dpi);
    let bh = scale(26, dpi);
    let rpad = scale(12, dpi);
    let cx0 = w - rpad - bw;
    let mx0 = cx0 - bw - scale(4, dpi);
    if y >= top && y <= top + bh {
        if x >= cx0 && x <= cx0 + bw {
            return 2;
        }
        if x >= mx0 && x <= mx0 + bw {
            return 1;
        }
    }
    if failed {
        let (close_r, log_r) = error_action_rects(w, h, dpi, has_log);
        if pt_in(close_r, x, y) {
            return 3;
        }
        if let Some(lr) = log_r
            && pt_in(lr, x, y)
        {
            return 4;
        }
    }
    0
}

unsafe fn make_font(name: &str, px: i32, weight: i32) -> HFONT {
    let f = wide(name);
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
            f.as_ptr(),
        )
    }
}

fn paint_setup_window(
    gui: &SetupGui,
    hdc: windows_sys::Win32::Graphics::Gdi::HDC,
    px: &mut [u32],
    w: i32,
    h: i32,
) {
    let dpi = gui.dpi;
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale(v, dpi);
    let snap = gui.progress.lock().map(|g| g.clone()).unwrap_or_default();

    let mut surf = Surf { w, h, px };
    surf.clear(BG_OBSIDIAN);

    // Top-right minimal minimize & close controls
    let top = sc(10);
    let bw = sc(30);
    let bh = sc(26);
    let rpad = sc(12);
    let close_r = RECT {
        left: w - rpad - bw,
        top,
        right: w - rpad,
        bottom: top + bh,
    };
    let min_r = RECT {
        left: close_r.left - bw - sc(4),
        top,
        right: close_r.left - sc(4),
        bottom: top + bh,
    };
    if gui.hover_btn == 1 {
        surf.round_rect(min_r, 6.0 * s, Some((SURFACE_HOVER, 1.0)), None);
    }
    if gui.hover_btn == 2 {
        surf.round_rect(close_r, 6.0 * s, Some((CRIMSON_FILL, 1.0)), None);
    }
    let my = (min_r.top + min_r.bottom) as f32 * 0.5;
    surf.line(
        min_r.left as f32 + 10.0 * s,
        my,
        min_r.right as f32 - 10.0 * s,
        my,
        0.75 * s,
        INK_SECONDARY,
        0.9,
    );
    let ccx = (close_r.left + close_r.right) as f32 * 0.5;
    let ccy = (close_r.top + close_r.bottom) as f32 * 0.5;
    let d = 4.2 * s;
    let ccol = if gui.hover_btn == 2 {
        CRIMSON_BRIGHT
    } else {
        INK_SECONDARY
    };
    surf.line(ccx - d, ccy - d, ccx + d, ccy + d, 0.8 * s, ccol, 0.92);
    surf.line(ccx + d, ccy - d, ccx - d, ccy + d, 0.8 * s, ccol, 0.92);

    // Centered acoustic orb emblem
    draw_setup_orb(
        &mut surf,
        w as f32 * 0.5,
        sc(82) as f32,
        s,
        gui.anim_phase,
        &snap,
    );

    // Smooth Chrome-style progress track (hidden on error, replaced by clean Close/Log buttons)
    let bar_x = sc(44);
    let bar_w = w - bar_x * 2;
    let bar_y = sc(196);
    let bar_h = sc(5).max(4);
    if !snap.failed {
        let track_r = RECT {
            left: bar_x,
            top: bar_y,
            right: bar_x + bar_w,
            bottom: bar_y + bar_h,
        };
        surf.round_rect(
            track_r,
            bar_h as f32 * 0.5,
            Some((SURFACE_TRACK, 1.0)),
            None,
        );
        let bar_col = if snap.finished {
            TEAL_BRIGHT
        } else {
            SAPPHIRE_BRIGHT
        };
        if snap.finished {
            surf.round_rect(track_r, bar_h as f32 * 0.5, Some((bar_col, 1.0)), None);
        } else if snap.target_pct.is_some() {
            let fill_w =
                ((bar_w as f32) * (gui.displayed_pct / 100.0).clamp(0.0, 1.0)).round() as i32;
            if fill_w >= bar_h {
                surf.round_rect(
                    RECT {
                        left: bar_x,
                        top: bar_y,
                        right: bar_x + fill_w.min(bar_w),
                        bottom: bar_y + bar_h,
                    },
                    bar_h as f32 * 0.5,
                    Some((bar_col, 1.0)),
                    None,
                );
            }
        } else {
            let t = (gui.started.elapsed().as_secs_f32() * 0.85).fract();
            let seg_w = (bar_w as f32 * 0.32).round() as i32;
            let travel = bar_w + seg_w;
            let x0 = (bar_x - seg_w + (t * travel as f32) as i32).max(bar_x);
            let x1 = (bar_x - seg_w + (t * travel as f32) as i32 + seg_w).min(bar_x + bar_w);
            if x1 > x0 + 2 {
                surf.round_rect(
                    RECT {
                        left: x0,
                        top: bar_y,
                        right: x1,
                        bottom: bar_y + bar_h,
                    },
                    bar_h as f32 * 0.5,
                    Some((bar_col, 1.0)),
                    None,
                );
            }
        }
    } else {
        let (close_r, log_r) = error_action_rects(w, h, dpi, snap.log_path.is_some());
        if let Some(lr) = log_r {
            let lbg = if gui.hover_btn == 4 {
                SURFACE_HOVER
            } else {
                SURFACE_TRACK
            };
            surf.round_rect(
                lr,
                8.0 * s,
                Some((lbg, 1.0)),
                Some((BORDER_QUIET, 1.0 * s, 0.9)),
            );
        }
        let cbg = if gui.hover_btn == 3 {
            SURFACE_HOVER
        } else {
            SURFACE_TRACK
        };
        surf.round_rect(
            close_r,
            8.0 * s,
            Some((cbg, 1.0)),
            Some((BORDER_QUIET, 1.0 * s, 0.95)),
        );
    }

    // Subtle tiny dot left of brand name at top-left, matched to installer state
    let dot_col = if snap.failed {
        CRIMSON_BRIGHT
    } else if snap.finished {
        TEAL_BRIGHT
    } else {
        SAPPHIRE_BRIGHT
    };
    surf.fill_circle(sc(20) as f32, sc(23) as f32, 3.2 * s, dot_col, 0.92);

    unsafe {
        let f_brand = make_font("Segoe UI Variable Text", sc(12), 500);
        let f_title = make_font("Segoe UI Variable Display", sc(20), 600);
        let f_sub = make_font("Segoe UI Variable Text", sc(12), 400);
        let f_btn = make_font("Segoe UI Variable Text", sc(12), 600);

        let draw_txt = |txt: &str, r: RECT, font: HFONT, col: Rgb, fl: u32| {
            let mut rc = r;
            let w_txt = wide(txt);
            let old = SelectObject(hdc, font);
            SetTextColor(hdc, col.to_colorref());
            SetBkMode(hdc, TRANSPARENT as i32);
            DrawTextW(hdc, w_txt.as_ptr(), (w_txt.len() - 1) as i32, &mut rc, fl);
            SelectObject(hdc, old);
        };

        draw_txt(
            "AudioGuard Setup",
            RECT {
                left: sc(30),
                top: sc(12),
                right: sc(200),
                bottom: sc(34),
            },
            f_brand,
            INK_MUTED,
            DT_SINGLELINE | DT_VCENTER,
        );
        draw_txt(
            &snap.title,
            RECT {
                left: sc(24),
                top: if snap.failed { sc(136) } else { sc(142) },
                right: w - sc(24),
                bottom: if snap.failed { sc(170) } else { sc(176) },
            },
            f_title,
            if snap.failed {
                CRIMSON_BRIGHT
            } else {
                INK_PRIMARY
            },
            DT_CENTER | DT_SINGLELINE | DT_VCENTER,
        );
        if !snap.subtitle.is_empty() {
            draw_txt(
                &snap.subtitle,
                RECT {
                    left: sc(34),
                    top: if snap.failed { sc(178) } else { sc(216) },
                    right: w - sc(34),
                    bottom: if snap.failed { h - sc(56) } else { h - sc(16) },
                },
                f_sub,
                INK_SECONDARY,
                DT_CENTER | DT_WORDBREAK | DT_NOPREFIX,
            );
        }
        if snap.failed {
            let (close_r, log_r) = error_action_rects(w, h, dpi, snap.log_path.is_some());
            if let Some(lr) = log_r {
                draw_txt(
                    "Open log",
                    lr,
                    f_btn,
                    INK_SECONDARY,
                    DT_CENTER | DT_SINGLELINE | DT_VCENTER,
                );
            }
            draw_txt(
                "Close",
                close_r,
                f_btn,
                INK_PRIMARY,
                DT_CENTER | DT_SINGLELINE | DT_VCENTER,
            );
        }

        DeleteObject(f_brand);
        DeleteObject(f_title);
        DeleteObject(f_sub);
        DeleteObject(f_btn);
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
            GUI.with(|cell| {
                if let Some(g) = cell.borrow_mut().as_mut() {
                    let snap = g.progress.lock().map(|s| s.clone()).unwrap_or_default();
                    let h = hit_control(
                        x,
                        y,
                        rc.right - rc.left,
                        rc.bottom - rc.top,
                        g.dpi,
                        snap.failed,
                        snap.log_path.is_some(),
                    );
                    if h != g.hover_btn {
                        g.hover_btn = h;
                        unsafe { InvalidateRect(hwnd, ptr::null(), 0) };
                    }
                }
            });
            0
        }
        WM_KEYDOWN => {
            let vk = wparam as u16;
            if vk == VK_ESCAPE || vk == VK_RETURN {
                let can_close = GUI.with(|c| {
                    c.borrow()
                        .as_ref()
                        .and_then(|g| g.progress.lock().ok().map(|s| s.failed || s.finished))
                        .unwrap_or(false)
                });
                if can_close {
                    unsafe { DestroyWindow(hwnd) };
                }
            }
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
            let (hit, log_path) = GUI.with(|c| {
                c.borrow().as_ref().map_or((0, None), |g| {
                    let snap = g.progress.lock().map(|s| s.clone()).unwrap_or_default();
                    (
                        hit_control(
                            x,
                            y,
                            rc.right - rc.left,
                            rc.bottom - rc.top,
                            g.dpi,
                            snap.failed,
                            snap.log_path.is_some(),
                        ),
                        snap.log_path,
                    )
                })
            });
            if hit == 2 || hit == 3 {
                unsafe { DestroyWindow(hwnd) };
            } else if hit == 4 {
                if let Some(lp) = log_path {
                    let _ = Command::new("notepad.exe").arg(lp).spawn();
                }
            } else if hit == 1 {
                unsafe { ShowWindow(hwnd, SW_MINIMIZE) };
            } else {
                // Drag frameless installer smoothly by grabbing anywhere on the surface
                unsafe {
                    ReleaseCapture();
                    SendMessageW(hwnd, WM_NCLBUTTONDOWN, HTCAPTION, 0);
                }
            }
            0
        }
        WM_TIMER => {
            if wparam == TIMER_ID {
                let mut should_close = false;
                GUI.with(|cell| {
                    if let Some(g) = cell.borrow_mut().as_mut() {
                        let snap = g.progress.lock().map(|s| s.clone()).unwrap_or_default();
                        if let Some(target) = snap.target_pct {
                            let t = f32::from(target);
                            g.displayed_pct += (t - g.displayed_pct) * 0.22;
                            if (t - g.displayed_pct).abs() < 0.35 {
                                g.displayed_pct = t;
                            }
                        }
                        if !g.reduced_motion && !snap.failed && !snap.finished {
                            g.anim_phase = (g.anim_phase + 0.045) % TAU;
                        }
                        if snap.finished {
                            let close_at = *g
                                .auto_close_at
                                .get_or_insert_with(|| Instant::now() + Duration::from_millis(800));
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
            GUI.with(|cell| {
                if let Some(g) = cell.borrow().as_ref() {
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
                            paint_setup_window(g, mem, px, cw, ch);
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

fn run_gui_installer(args: SetupArgs) {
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

    let progress = Arc::new(Mutex::new(UiProgress::default()));
    let worker_state = Arc::clone(&progress);
    let preview_active = args.preview_mode.is_some();
    let app_dir_for_err = args.resolved_install_dir();
    std::thread::spawn(move || {
        if let Err(err) = run_pipeline(args, Arc::clone(&worker_state)) {
            set_error(
                &worker_state,
                "Could not complete setup",
                &err,
                Some(app_dir_for_err.join("setup.log")),
            );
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
    let phys_w = scale(LOGICAL_W, dpi);
    let phys_h = scale(LOGICAL_H, dpi);
    let sw = unsafe { GetSystemMetrics(SM_CXSCREEN) };
    let sh = unsafe { GetSystemMetrics(SM_CYSCREEN) };
    let x = (sw - phys_w) / 2;
    let y = (sh - phys_h) / 2;

    unsafe {
        let round: i32 = 2; // DWMWCP_ROUND
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE as u32,
            (&round as *const i32).cast(),
            std::mem::size_of::<i32>() as u32,
        );
        let border = BORDER_QUIET.to_colorref();
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_BORDER_COLOR as u32,
            (&border as *const COLORREF).cast(),
            std::mem::size_of::<COLORREF>() as u32,
        );
        MoveWindow(hwnd, x, y, phys_w, phys_h, 1);
    }

    let gui = SetupGui {
        progress,
        started: Instant::now(),
        displayed_pct: if preview_active { 62.0 } else { 0.0 },
        anim_phase: 0.7,
        reduced_motion: query_reduced_motion(),
        hover_btn: 0,
        auto_close_at: if preview_active {
            // Keep preview open until screenshot script closes it
            Some(Instant::now() + Duration::from_secs(3600))
        } else {
            None
        },
        dpi,
    };
    GUI.with(|cell| *cell.borrow_mut() = Some(gui));

    unsafe {
        SetTimer(hwnd, TIMER_ID, 25, None);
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
        let state = Arc::new(Mutex::new(UiProgress::default()));
        match run_pipeline(args, state) {
            Ok(()) => std::process::exit(0),
            Err(err) => {
                eprintln!("AudioGuardSetup error: {err}");
                std::process::exit(1);
            }
        }
    }
    run_gui_installer(args);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_abc_vector() {
        let mut h = Sha256::new();
        h.update(b"abc");
        assert_eq!(
            hex_encode(&h.finalize()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn progress_stays_strictly_monotonic() {
        let st = Arc::new(Mutex::new(UiProgress::default()));
        update_ui(&st, "Downloading", "", Some(45));
        update_ui(&st, "OutOfOrder", "", Some(12));
        assert_eq!(st.lock().unwrap().target_pct, Some(45));
        update_ui(&st, "Installing", "", Some(82));
        assert_eq!(st.lock().unwrap().target_pct, Some(82));
    }

    #[test]
    fn utf16le_base64_encodes_safely() {
        let enc = encode_ps_utf16le_base64("Write-Output 'AudioGuard OK'");
        assert!(!enc.is_empty() && enc.len().is_multiple_of(4));
    }
}
