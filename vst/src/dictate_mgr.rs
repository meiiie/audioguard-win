//! Lifecycle manager for Bài 18 Voice-to-Keyboard Dictation (`audioguard.exe dictate`).
//!
//! Discovers the local `audioguard.exe` + `assets/vi/` bundle cleanly (supporting both
//! installed `%LOCALAPPDATA%\AudioGuard\dictate` and the developer repository `dist\cpu`),
//! spawns the dictation engine without flashing console windows, tracks live status, and
//! guarantees clean shutdown on toggle-off or app exit (zero orphan background processes).

use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use crate::model_paths::current_module_dir;
use crate::prefs::AppPrefs;

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DictateStatus {
    #[default]
    Stopped,
    Running,
    MissingBundle,
}

#[derive(Debug, Clone)]
pub struct DictateBundle {
    pub exe: PathBuf,
    pub assets_dir: PathBuf,
    pub work_dir: PathBuf,
}

fn has_zipformer_vi(assets: &Path) -> bool {
    let vi = assets.join("vi");
    vi.join("tokens.txt").is_file()
        && (vi.join("encoder-epoch-20-avg-10.int8.onnx").is_file()
            || vi.read_dir().ok().is_some_and(|mut it| {
                it.any(|e| {
                    e.ok()
                        .and_then(|d| d.file_name().into_string().ok())
                        .is_some_and(|n| n.starts_with("encoder") && n.ends_with(".onnx"))
                })
            }))
}

fn check_pair(exe: PathBuf, assets: PathBuf) -> Option<DictateBundle> {
    if !exe.is_file() || !has_zipformer_vi(&assets) {
        return None;
    }
    let work_dir = assets
        .parent()
        .map(Path::to_path_buf)
        .or_else(|| exe.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    Some(DictateBundle {
        exe,
        assets_dir: assets,
        work_dir,
    })
}

/// Discovers the local `audioguard.exe` + Vietnamese ASR assets bundle.
pub fn discover_dictate_bundle(app_dir: &Path) -> Option<DictateBundle> {
    if let (Ok(e), Ok(a)) = (
        std::env::var("AUDIOGUARD_DICTATE_EXE"),
        std::env::var("AUDIOGUARD_ASSETS_DIR"),
    ) && let Some(b) = check_pair(PathBuf::from(e), PathBuf::from(a))
    {
        return Some(b);
    }

    let mut pairs: Vec<(PathBuf, PathBuf)> = vec![
        (
            app_dir.join("dictate").join("audioguard.exe"),
            app_dir.join("dictate").join("assets"),
        ),
        (app_dir.join("audioguard.exe"), app_dir.join("assets")),
    ];

    if let Some(mod_dir) = current_module_dir() {
        pairs.push((mod_dir.join("audioguard.exe"), mod_dir.join("assets")));
        pairs.push((
            mod_dir.join("dictate").join("audioguard.exe"),
            mod_dir.join("dictate").join("assets"),
        ));
        if let Some(p1) = mod_dir.parent() {
            pairs.push((p1.join("cpu").join("audioguard.exe"), p1.join("assets")));
            if let Some(p2) = p1.parent() {
                pairs.push((
                    p2.join("dist").join("cpu").join("audioguard.exe"),
                    p2.join("assets"),
                ));
                pairs.push((p2.join("cpu").join("audioguard.exe"), p2.join("assets")));
            }
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        pairs.push((
            cwd.join("dist").join("cpu").join("audioguard.exe"),
            cwd.join("assets"),
        ));
        pairs.push((cwd.join("audioguard.exe"), cwd.join("assets")));
    }

    // Also support host link file (`dictate_root.txt`) written by installer on repo machines
    if let Ok(root_txt) = std::fs::read_to_string(app_dir.join("dictate_root.txt")) {
        let root = PathBuf::from(root_txt.trim());
        pairs.push((
            root.join("dist").join("cpu").join("audioguard.exe"),
            root.join("assets"),
        ));
    }

    pairs
        .into_iter()
        .find_map(|(exe, assets)| check_pair(exe, assets))
}

pub struct DictateManager {
    app_dir: PathBuf,
    child: Option<Child>,
    bundle_available: bool,
}

impl DictateManager {
    pub fn new(app_dir: PathBuf) -> Self {
        let bundle_available = discover_dictate_bundle(&app_dir).is_some();
        Self {
            app_dir,
            child: None,
            bundle_available,
        }
    }

    pub fn refresh_availability(&mut self) -> bool {
        self.bundle_available = discover_dictate_bundle(&self.app_dir).is_some();
        self.bundle_available
    }

    pub fn status(&mut self) -> DictateStatus {
        if let Some(ch) = self.child.as_mut() {
            match ch.try_wait() {
                Ok(None) => return DictateStatus::Running,
                Ok(Some(_)) | Err(_) => {
                    self.child = None;
                }
            }
        }
        if self.bundle_available {
            DictateStatus::Stopped
        } else {
            DictateStatus::MissingBundle
        }
    }

    pub fn start(&mut self, prefs: &AppPrefs, preview: bool) -> Result<(), String> {
        self.stop();
        let Some(bundle) = discover_dictate_bundle(&self.app_dir) else {
            self.bundle_available = false;
            return Err("missing_bundle".into());
        };
        self.bundle_available = true;
        let mut cmd = Command::new(&bundle.exe);
        cmd.current_dir(&bundle.work_dir)
            .arg("dictate")
            .arg("--assets")
            .arg(&bundle.assets_dir)
            .arg("--lang")
            .arg("vi")
            .arg("--provider")
            .arg(prefs.dictate_engine.cli_arg())
            .arg("--mode")
            .arg(prefs.dictate_gesture.cli_arg())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW);
        if !prefs.dictate_hud {
            cmd.arg("--no-hud");
        }
        if preview {
            cmd.arg("--preview");
        }
        if !prefs.mic_device.trim().is_empty() {
            cmd.arg("--input").arg(prefs.mic_device.trim());
        }
        let child = cmd
            .spawn()
            .map_err(|e| format!("spawn {}: {e}", bundle.exe.display()))?;
        self.child = Some(child);
        Ok(())
    }

    pub fn stop(&mut self) {
        if let Some(mut ch) = self.child.take() {
            let _ = ch.kill();
            let _ = ch.wait();
        }
    }

    pub fn toggle(&mut self, prefs: &AppPrefs) -> Result<bool, String> {
        if self.status() == DictateStatus::Running {
            self.stop();
            Ok(false)
        } else {
            self.start(prefs, false)?;
            Ok(true)
        }
    }
}

impl DictateManager {
    pub fn toggle_with_toast(
        &mut self,
        prefs: &AppPrefs,
        vi: bool,
    ) -> (crate::ui::settings_state::DictateUiState, bool, String, f32) {
        use crate::ui::settings_state::DictateUiState;
        match self.toggle(prefs) {
            Ok(true) => (
                DictateUiState::Running,
                true,
                if vi {
                    "Đã bật Gõ giọng nói · Nhấn hoặc giữ F8 để nói!".into()
                } else {
                    "Voice dictation active · Tap or hold F8 to speak!".into()
                },
                6.0,
            ),
            Ok(false) => (
                DictateUiState::Stopped,
                true,
                if vi {
                    "Đã tắt Gõ bằng giọng nói.".into()
                } else {
                    "Voice dictation stopped.".into()
                },
                4.0,
            ),
            Err(e) => (
                if e == "missing_bundle" {
                    DictateUiState::MissingBundle
                } else {
                    DictateUiState::Stopped
                },
                false,
                if vi {
                    "Chưa tìm thấy gói Gõ giọng nói (audioguard.exe + assets/vi).".into()
                } else {
                    "Dictation bundle (audioguard.exe + assets/vi) not found.".into()
                },
                7.0,
            ),
        }
    }
}

/// Runs the Win32 right-click system tray popup menu and returns the chosen command ID (`0` = none).
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn track_tray_popup_menu(
    hwnd: windows_sys::Win32::Foundation::HWND,
    lang: crate::ui::i18n::Lang,
    enabled: bool,
    muted: bool,
    dic_on: bool,
) -> usize {
    use crate::ui::i18n::{Lang, deck_strings};
    use crate::win_platform::wide;
    use std::ptr;
    use windows_sys::Win32::Foundation::POINT;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        AppendMenuW, CreatePopupMenu, DestroyMenu, GetCursorPos, MF_CHECKED, MF_SEPARATOR,
        MF_STRING, MF_UNCHECKED, SetForegroundWindow, TPM_BOTTOMALIGN, TPM_LEFTALIGN,
        TPM_RETURNCMD, TrackPopupMenu,
    };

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

/// Registers main & HUD Win32 classes and creates both DPI-scaled desktop windows.
///
/// # Safety
/// Must be called on the UI thread with valid Win32 `WNDPROC` callbacks and icon handle.
#[allow(clippy::too_many_arguments)]
pub unsafe fn create_deck_windows(
    deck_cls: &str,
    hud_cls: &str,
    deck_proc: windows_sys::Win32::UI::WindowsAndMessaging::WNDPROC,
    hud_proc: windows_sys::Win32::UI::WindowsAndMessaging::WNDPROC,
    app_icon: windows_sys::Win32::UI::WindowsAndMessaging::HICON,
    model: &crate::ui::state::DeckModel,
) -> (
    windows_sys::Win32::Foundation::HWND,
    windows_sys::Win32::Foundation::HWND,
    u32,
) {
    use crate::ui::deck_view::{BASE_H, BASE_W, HUD_H, HUD_W, scale_px};
    use crate::win_platform::{apply_dwm_window_chrome, wide};
    use std::ptr;
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::HiDpi::{AdjustWindowRectExForDpi, GetDpiForWindow};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, ICON_BIG, ICON_SMALL, IDC_ARROW, LoadCursorW, PostMessageW,
        RegisterClassExW, SPI_GETWORKAREA, SWP_NOMOVE, SWP_NOZORDER, SetWindowPos,
        SystemParametersInfoW, WM_SETICON, WNDCLASSEXW, WS_CAPTION, WS_EX_LAYERED,
        WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_MINIMIZEBOX,
        WS_POPUP, WS_SYSMENU,
    };
    let hinst = unsafe { GetModuleHandleW(ptr::null()) };
    let cls_w = wide(deck_cls);
    let hud_w = wide(hud_cls);
    let title_w = wide("AudioGuard");
    let hud_title_w = wide("AudioGuard HUD");
    let reg = |cls: *const u16, proc, icon| unsafe {
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            style: 0,
            lpfnWndProc: proc,
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: hinst,
            hIcon: icon,
            hCursor: LoadCursorW(ptr::null_mut(), IDC_ARROW),
            hbrBackground: ptr::null_mut(),
            lpszMenuName: ptr::null(),
            lpszClassName: cls,
            hIconSm: icon,
        };
        RegisterClassExW(&wc);
    };
    reg(cls_w.as_ptr(), deck_proc, app_icon);
    reg(hud_w.as_ptr(), hud_proc, ptr::null_mut());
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
    unsafe {
        PostMessageW(hwnd, WM_SETICON, ICON_SMALL as usize, app_icon as isize);
        PostMessageW(hwnd, WM_SETICON, ICON_BIG as usize, app_icon as isize);
    }
    let mut adj = RECT {
        left: 0,
        top: 0,
        right: scale_px(BASE_W, dpi),
        bottom: scale_px(BASE_H, dpi),
    };
    unsafe {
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
    }
    let mut work = RECT {
        left: 0,
        top: 0,
        right: 1920,
        bottom: 1080,
    };
    unsafe { SystemParametersInfoW(SPI_GETWORKAREA, 0, (&mut work as *mut RECT).cast(), 0) };
    let hw = scale_px(HUD_W, dpi);
    let hh = scale_px(HUD_H, dpi);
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

impl Drop for DictateManager {
    fn drop(&mut self) {
        self.stop();
    }
}
