//! Real asynchronous setup & activation actions for AudioGuard Desktop.
//!
//! Never kills the running desktop window, never flashes failing console windows,
//! verifies ONNX model SHA-256 digests directly in Rust, handles Windows UAC
//! (`ShellExecuteExW` `runas`) cleanly including user cancel (`ERROR_CANCELLED`),
//! and returns localized real status messages for the in-app toast banner.

use std::fs;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr;
use std::sync::{Arc, Mutex};

use windows_sys::Win32::Foundation::{CloseHandle, ERROR_CANCELLED, GetLastError, HANDLE, HWND};
use windows_sys::Win32::System::Threading::{GetExitCodeProcess, WaitForSingleObject};
use windows_sys::Win32::UI::Shell::{SEE_MASK_NOCLOSEPROCESS, ShellExecuteW};
use windows_sys::Win32::UI::WindowsAndMessaging::{SW_HIDE, SW_SHOW};

const WAIT_TIMEOUT_RC: u32 = 0x0000_0102;

#[repr(C)]
struct ShellExecuteInfoW {
    cb_size: u32,
    f_mask: u32,
    hwnd: HWND,
    lp_verb: *const u16,
    lp_file: *const u16,
    lp_parameters: *const u16,
    lp_directory: *const u16,
    n_show: i32,
    h_inst_app: isize,
    lp_id_list: *mut std::ffi::c_void,
    lp_class: *const u16,
    hkey_class: isize,
    dw_hot_key: u32,
    h_monitor: HANDLE,
    h_process: HANDLE,
}

#[link(name = "shell32")]
unsafe extern "system" {
    fn ShellExecuteExW(p_exec_info: *mut ShellExecuteInfoW) -> i32;
}

use crate::setup_core::ps_sq;
use crate::setup_crypto::{encode_ps_utf16le_base64, hex_encode, sha256_file};
use crate::ui::i18n::Lang;
use crate::ui::state::SystemStatus;
use crate::win_platform::{probe_system_status, wide};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const EQ_APO_FALLBACK_URL: &str =
    "https://sourceforge.net/projects/equalizerapo/files/latest/download";
const EQ_APO_VER: &str = "1.4.2";
const EQ_APO_FILENAME: &str = "EqualizerAPO-x64-1.4.2.exe";
const EQ_APO_DIRECT_URL: &str =
    "https://downloads.sourceforge.net/project/equalizerapo/1.4.2/EqualizerAPO-x64-1.4.2.exe";
const EQ_APO_SHA256: &str = "7403be7427bbe1936a40dded082829b6e217fc4f5990fee5cba501f0ae055afa";

const MODEL_HASHES: [(&str, &str); 3] = [
    (
        "enc.onnx",
        "c881c5aa9b43c1c1842a323cea1a4ece78cb23f98b856aa3fc743118a93c1ffb",
    ),
    (
        "erb_dec.onnx",
        "b43b7d841cf3df9069fa35063f1b0e42b165e94e4198cbfbf1b0d45c9d9f8e31",
    ),
    (
        "df_dec.onnx",
        "fd5d9e15cbbd66f8ffe995bba8300ff720cb20da9f5b6a962500a6fc38ca226c",
    ),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetupAction {
    AutoSetupAll,
    VerifyOrInstallModels,
    DriverAction,
    ConnectFilter,
}

#[derive(Debug, Clone)]
pub struct ActionOutcome {
    pub ok: bool,
    pub message: String,
    pub sys: SystemStatus,
}

pub fn detect_obs_app_installed() -> bool {
    if Path::new(r"C:\Program Files\obs-studio").is_dir()
        || Path::new(r"C:\Program Files (x86)\obs-studio").is_dir()
        || Path::new(r"C:\Program Files\VSTPlugins").is_dir()
    {
        return true;
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let p = PathBuf::from(profile);
        if p.join("Desktop").join("OBS Studio.lnk").is_file()
            || p.join("AppData")
                .join("Roaming")
                .join("obs-studio")
                .is_dir()
        {
            return true;
        }
    }
    false
}

pub fn find_local_models_dir(app_dir: &Path) -> Option<PathBuf> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let mut candidates = vec![
        app_dir.join("ll"),
        app_dir.join("ll_cache"),
        PathBuf::from(r"C:\Program Files\EqualizerAPO\VSTPlugins\ll"),
        PathBuf::from(r"C:\Program Files\VSTPlugins\ll"),
    ];
    if let Some(d) = exe_dir {
        candidates.push(d.join("ll"));
        candidates.push(d.join(r"..\..\assets\ll"));
    }
    candidates.into_iter().find(|dir| {
        MODEL_HASHES
            .iter()
            .all(|(name, _)| dir.join(name).is_file())
    })
}

fn find_script_file(app_dir: &Path, filename: &str) -> Option<PathBuf> {
    let mut candidates = vec![app_dir.join(filename)];
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join(filename));
        candidates.push(dir.join(r"..\..\vst").join(filename));
    }
    candidates.into_iter().find(|p| p.is_file())
}

fn find_install_script(app_dir: &Path) -> Option<PathBuf> {
    find_script_file(app_dir, "install_vst.ps1")
}

fn find_auto_mic_script(app_dir: &Path) -> Option<PathBuf> {
    find_script_file(app_dir, "auto_eqapo_mic.ps1")
}

fn verify_models_sha256(dir: &Path) -> Result<(), String> {
    for (name, expected) in MODEL_HASHES {
        let p = dir.join(name);
        let digest = sha256_file(&p)?;
        let hex = hex_encode(&digest);
        if hex != expected {
            return Err(format!("{name}: SHA-256 mismatch"));
        }
    }
    Ok(())
}

enum ElevResult {
    Exited(u32),
    Cancelled,
    Failed(String),
}

fn run_elevated_and_wait(
    hwnd: HWND,
    file: &str,
    params: &str,
    work_dir: Option<&Path>,
    show: i32,
    progress_file: Option<&Path>,
    progress: Option<&Arc<Mutex<Option<String>>>>,
) -> ElevResult {
    let verb_w = wide("runas");
    let file_w = wide(file);
    let params_w = wide(params);
    let dir_w = work_dir.map(|p| wide(&p.to_string_lossy()));
    let mut sei: ShellExecuteInfoW = unsafe { std::mem::zeroed() };
    sei.cb_size = std::mem::size_of::<ShellExecuteInfoW>() as u32;
    sei.f_mask = SEE_MASK_NOCLOSEPROCESS;
    sei.hwnd = hwnd;
    sei.lp_verb = verb_w.as_ptr();
    sei.lp_file = file_w.as_ptr();
    sei.lp_parameters = params_w.as_ptr();
    sei.lp_directory = dir_w.as_ref().map_or(ptr::null(), |v| v.as_ptr());
    sei.n_show = show;

    let ok = unsafe { ShellExecuteExW(&mut sei) };
    if ok == 0 {
        let err = unsafe { GetLastError() };
        if err == ERROR_CANCELLED {
            return ElevResult::Cancelled;
        }
        return ElevResult::Failed(format!("Win32 error {err}"));
    }
    if sei.h_process.is_null() {
        return ElevResult::Exited(0);
    }
    let mut last_msg = String::new();
    unsafe {
        loop {
            let wait_rc = WaitForSingleObject(sei.h_process, 200);
            if let (Some(pf), Some(slot)) = (progress_file, progress)
                && let Ok(txt) = fs::read_to_string(pf)
            {
                let trimmed = txt.trim();
                if !trimmed.is_empty() && trimmed != last_msg {
                    last_msg = trimmed.to_string();
                    set_progress(slot, last_msg.clone());
                }
            }
            if wait_rc != WAIT_TIMEOUT_RC {
                break;
            }
        }
        let mut code: u32 = 1;
        GetExitCodeProcess(sei.h_process, &mut code);
        CloseHandle(sei.h_process);
        ElevResult::Exited(code)
    }
}

fn open_url_or_file(hwnd: HWND, target: &str) -> bool {
    let op = wide("open");
    let t = wide(target);
    let rc = unsafe {
        ShellExecuteW(
            hwnd,
            op.as_ptr(),
            t.as_ptr(),
            ptr::null(),
            ptr::null(),
            SW_SHOW,
        )
    };
    (rc as isize) > 32
}

fn find_eqapo_selector_exe() -> Option<PathBuf> {
    [
        PathBuf::from(r"C:\Program Files\EqualizerAPO\DeviceSelector.exe"),
        PathBuf::from(r"C:\Program Files\EqualizerAPO\Configurator.exe"),
    ]
    .into_iter()
    .find(|p| p.is_file())
}

fn verify_sha256_matches(path: &Path, expected_lower: &str) -> bool {
    sha256_file(path)
        .map(|d| hex_encode(&d) == expected_lower)
        .unwrap_or(false)
}

fn set_progress(slot: &Arc<Mutex<Option<String>>>, msg: String) {
    if let Ok(mut g) = slot.lock() {
        *g = Some(msg);
    }
}

/// Locates an already-downloaded verified Equalizer APO 1.4.2 installer or downloads it silently
/// via `curl.exe` with pinned SHA-256 verification (zero browser, zero SourceForge ad pages).
pub fn ensure_eqapo_installer(
    app_dir: &Path,
    vi: bool,
    progress: &Arc<Mutex<Option<String>>>,
) -> Result<PathBuf, String> {
    let cache_dir = app_dir.join("eqapo_cache");
    let cached = cache_dir.join(EQ_APO_FILENAME);
    if cached.is_file() && verify_sha256_matches(&cached, EQ_APO_SHA256) {
        return Ok(cached);
    }

    if let Ok(profile) = std::env::var("USERPROFILE") {
        let dl = PathBuf::from(profile)
            .join("Downloads")
            .join(EQ_APO_FILENAME);
        if dl.is_file() && verify_sha256_matches(&dl, EQ_APO_SHA256) {
            return Ok(dl);
        }
    }

    set_progress(
        progress,
        if vi {
            format!("Đang tự tải Equalizer APO {EQ_APO_VER} (11.4 MB)...")
        } else {
            format!("Downloading Equalizer APO {EQ_APO_VER} (11.4 MB)...")
        },
    );
    fs::create_dir_all(&cache_dir).map_err(|e| format!("create cache dir: {e}"))?;
    let partial = cache_dir.join(format!("{EQ_APO_FILENAME}.partial"));
    let _ = fs::remove_file(&partial);

    let out = Command::new("curl.exe")
        .args([
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--retry",
            "2",
            "--max-time",
            "180",
            "-A",
            "AudioGuardSetup/0.1.0",
            EQ_APO_DIRECT_URL,
            "--output",
        ])
        .arg(&partial)
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| format!("curl.exe failed: {e}"))?;

    if !out.status.success() {
        let _ = fs::remove_file(&partial);
        return Err(if vi {
            "Không tải được Equalizer APO tự động. Đã mở trang dự phòng.".into()
        } else {
            "Could not auto-download Equalizer APO. Opened fallback page.".into()
        });
    }

    set_progress(
        progress,
        if vi {
            "Đang xác thực chữ ký SHA-256 Equalizer APO...".into()
        } else {
            "Verifying Equalizer APO SHA-256 checksum...".into()
        },
    );
    if !verify_sha256_matches(&partial, EQ_APO_SHA256) {
        let _ = fs::remove_file(&partial);
        return Err(if vi {
            "Tệp Equalizer APO sai chữ ký SHA-256 — đã hủy để đảm bảo an toàn.".into()
        } else {
            "Equalizer APO failed SHA-256 check — aborted for safety.".into()
        });
    }
    let _ = fs::remove_file(&cached);
    fs::rename(&partial, &cached).map_err(|e| format!("stage installer: {e}"))?;
    Ok(cached)
}

/// One single UAC prompt installs Equalizer APO silently (`/S`) if missing, wires AudioGuard VST2
/// into Equalizer APO (`Stage: capture`) + OBS (if present), and opens `DeviceSelector.exe` when
/// freshly installed so the user only ticks their microphone once.
fn run_auto_setup_all(
    app_dir: &Path,
    vi: bool,
    progress: &Arc<Mutex<Option<String>>>,
) -> ActionOutcome {
    let sys_before = probe_system_status(app_dir);
    let Some(script) = find_install_script(app_dir) else {
        return ActionOutcome {
            ok: false,
            message: if vi {
                "Thiếu install_vst.ps1. Hãy chạy lại AudioGuardSetup.exe.".into()
            } else {
                "Missing install_vst.ps1. Please re-run AudioGuardSetup.exe.".into()
            },
            sys: sys_before,
        };
    };

    let eq_installer = if !sys_before.eq_apo_installed {
        match ensure_eqapo_installer(app_dir, vi, progress) {
            Ok(p) => Some(p),
            Err(err) => {
                let _ = open_url_or_file(ptr::null_mut(), EQ_APO_FALLBACK_URL);
                return ActionOutcome {
                    ok: false,
                    message: err,
                    sys: probe_system_status(app_dir),
                };
            }
        }
    } else {
        None
    };

    let installed_eq_fresh = eq_installer.is_some();
    let need_mic_hook = installed_eq_fresh || !sys_before.eq_apo_mic_hooked;
    set_progress(
        progress,
        if installed_eq_fresh {
            if vi {
                "Đang cài Equalizer APO, tự gắn micro & nối bộ lọc (xác nhận UAC 1 lần)...".into()
            } else {
                "Installing Equalizer APO, auto-hooking mic & filter (1 admin prompt)...".into()
            }
        } else if need_mic_hook {
            if vi {
                "Đang tự gắn micro mặc định & nối bộ lọc AudioGuard (xác nhận UAC 1 lần)...".into()
            } else {
                "Auto-hooking default mic & connecting AudioGuard filter (1 admin prompt)...".into()
            }
        } else if vi {
            "Đang nối bộ lọc AudioGuard vào micro (xác nhận quyền quản trị)...".into()
        } else {
            "Connecting AudioGuard filter to microphone (admin confirmation)...".into()
        },
    );

    let src_dir = script.parent().unwrap_or(app_dir);
    let obs_flag = if detect_obs_app_installed() {
        "-InstallObs"
    } else {
        ""
    };
    let lang_arg = if vi { "vi" } else { "en" };
    let prog_file = app_dir.join("auto_setup.progress");
    let _ = fs::create_dir_all(app_dir);
    let _ = fs::remove_file(&prog_file);
    let auto_mic = find_auto_mic_script(app_dir);
    let write_stage = |msg: &str| {
        format!(
            "[System.IO.File]::WriteAllText('{}', '{}', (New-Object System.Text.UTF8Encoding($false)))",
            ps_sq(&prog_file.to_string_lossy()),
            ps_sq(msg)
        )
    };

    let mut ps_steps = Vec::new();
    if let Some(ref eq_exe) = eq_installer {
        // EqualizerAPO /S spawns DeviceSelector.exe /i synchronously; drive it via UIA while running.
        ps_steps.push(format!(
            "$eq = Start-Process -FilePath '{}' -ArgumentList '/S' -PassThru",
            ps_sq(&eq_exe.to_string_lossy())
        ));
        if let Some(ref auto_ps) = auto_mic {
            ps_steps.push(format!(
                "& '{}' -WaitForInstallerPid $eq.Id -ProgressFile '{}' -Lang '{}'",
                ps_sq(&auto_ps.to_string_lossy()),
                ps_sq(&prog_file.to_string_lossy()),
                lang_arg
            ));
        }
        ps_steps.push("$eq.WaitForExit()\nif ($eq.ExitCode -ne 0) { exit $eq.ExitCode }".into());
    } else if need_mic_hook {
        let sel_expr = "$sel = 'C:\\Program Files\\EqualizerAPO\\DeviceSelector.exe'\n\
                        if (-not (Test-Path -LiteralPath $sel)) { $sel = 'C:\\Program Files\\EqualizerAPO\\Configurator.exe' }";
        if let Some(ref auto_ps) = auto_mic {
            ps_steps.push(format!(
                "{sel_expr}\n\
                 if (Test-Path -LiteralPath $sel) {{\n\
                   $selDir = Split-Path -Parent $sel\n\
                   $ds = Start-Process -FilePath $sel -WorkingDirectory $selDir -PassThru\n\
                   & '{}' -DeviceSelectorPid $ds.Id -ProgressFile '{}' -Lang '{}'\n\
                   $ds.WaitForExit()\n\
                 }}",
                ps_sq(&auto_ps.to_string_lossy()),
                ps_sq(&prog_file.to_string_lossy()),
                lang_arg
            ));
        } else {
            ps_steps.push(format!(
                "{sel_expr}\nif (Test-Path -LiteralPath $sel) {{ Start-Process -FilePath $sel -WorkingDirectory (Split-Path -Parent $sel) -Wait }}"
            ));
        }
    }

    ps_steps.push(write_stage(if vi {
        "Đang nối bộ lọc AudioGuard vào luồng thu âm micro..."
    } else {
        "Connecting AudioGuard VST2 filter to microphone capture stage..."
    }));
    ps_steps.push(format!(
        "& '{}' -SourceDir '{}' -AppInstallDir '{}' -PreserveDeck -NoLaunch -SkipShortcut -SkipRegistry {}\n\
         if ($LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}",
        ps_sq(&script.to_string_lossy()),
        ps_sq(&src_dir.to_string_lossy()),
        ps_sq(&app_dir.to_string_lossy()),
        obs_flag
    ));

    let encoded = encode_ps_utf16le_base64(&format!(
        "$ErrorActionPreference='Stop'\n{}",
        ps_steps.join("\n")
    ));
    let params =
        format!("-NoProfile -NonInteractive -ExecutionPolicy Bypass -EncodedCommand {encoded}");

    let elev_res = run_elevated_and_wait(
        ptr::null_mut(),
        "powershell.exe",
        &params,
        None,
        SW_HIDE,
        Some(&prog_file),
        Some(progress),
    );
    let _ = fs::remove_file(&prog_file);

    match elev_res {
        ElevResult::Exited(0) => {
            let sys_after = probe_system_status(app_dir);
            let msg = if sys_after.eq_apo_mic_hooked && sys_after.eq_apo_connected {
                if vi {
                    "Hoàn tất! Đã tự cài Equalizer APO, gắn micro mặc định & bật bộ lọc AudioGuard!"
                        .into()
                } else {
                    "Done! Equalizer APO installed, default mic hooked & AudioGuard active!".into()
                }
            } else if sys_after.eq_apo_connected && !sys_after.eq_apo_mic_hooked {
                if vi {
                    "Đã nối bộ lọc nhưng chưa có micro nào được tích — nhấn 'Tự gắn' ở mục 2."
                        .into()
                } else {
                    "Filter installed, but no mic was ticked — click 'Auto-hook' on row 2.".into()
                }
            } else if sys_after.obs_connected {
                if vi {
                    "Đã kích hoạt bộ lọc cho OBS Studio!".into()
                } else {
                    "AudioGuard filter connected to OBS Studio!".into()
                }
            } else if vi {
                "Đã chạy xong nhưng chưa thấy Equalizer APO trong Program Files.".into()
            } else {
                "Finished, but Equalizer APO was not detected in Program Files.".into()
            };
            ActionOutcome {
                ok: sys_after.all_ready(),
                message: msg,
                sys: sys_after,
            }
        }
        ElevResult::Cancelled => ActionOutcome {
            ok: false,
            message: if vi {
                "Bạn đã hủy cấp quyền quản trị (UAC) — nhấn lại khi sẵn sàng.".into()
            } else {
                "Admin permission (UAC) cancelled — click again when ready.".into()
            },
            sys: probe_system_status(app_dir),
        },
        ElevResult::Exited(code) => ActionOutcome {
            ok: false,
            message: if vi {
                format!("Tự động cài thất bại (mã {code}). Hãy thử đóng OBS rồi bấm lại.")
            } else {
                format!("Auto-setup failed (code {code}). Close OBS and try again.")
            },
            sys: probe_system_status(app_dir),
        },
        ElevResult::Failed(e) => ActionOutcome {
            ok: false,
            message: e,
            sys: probe_system_status(app_dir),
        },
    }
}

/// Runs a requested Setup action synchronously (call from a background worker thread!).
pub fn execute_setup_action(
    action: SetupAction,
    app_dir: &Path,
    lang: Lang,
    progress: &Arc<Mutex<Option<String>>>,
) -> ActionOutcome {
    let vi = lang == Lang::Vi;
    let sys_before = probe_system_status(app_dir);

    match action {
        SetupAction::AutoSetupAll => run_auto_setup_all(app_dir, vi, progress),
        SetupAction::VerifyOrInstallModels => {
            if let Some(dir) = find_local_models_dir(app_dir) {
                match verify_models_sha256(&dir) {
                    Ok(()) => {
                        return ActionOutcome {
                            ok: true,
                            message: if vi {
                                "Đã xác thực 3/3 mô hình lọc ồn (SHA-256 khớp 100%).".into()
                            } else {
                                "Verified 3/3 noise-suppression models (SHA-256 matched).".into()
                            },
                            sys: probe_system_status(app_dir),
                        };
                    }
                    Err(e) => {
                        return ActionOutcome {
                            ok: false,
                            message: if vi {
                                format!("Lỗi kiểm tra mô hình: {e}")
                            } else {
                                format!("Model verification error: {e}")
                            },
                            sys: probe_system_status(app_dir),
                        };
                    }
                }
            }

            let Some(script) = find_install_script(app_dir) else {
                return ActionOutcome {
                    ok: false,
                    message: if vi {
                        "Không tìm thấy install_vst.ps1. Hãy chạy lại AudioGuardSetup.exe.".into()
                    } else {
                        "install_vst.ps1 not found. Please re-run AudioGuardSetup.exe.".into()
                    },
                    sys: sys_before,
                };
            };

            let src_dir = script.parent().unwrap_or(app_dir);
            let res = Command::new("powershell.exe")
                .args([
                    "-NoProfile",
                    "-NonInteractive",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    &script.to_string_lossy(),
                    "-SourceDir",
                    &src_dir.to_string_lossy(),
                    "-AppInstallDir",
                    &app_dir.to_string_lossy(),
                    "-PreserveDeck",
                    "-NoLaunch",
                    "-NoAutostart",
                    "-SkipShortcut",
                    "-SkipRegistry",
                ])
                .creation_flags(CREATE_NO_WINDOW)
                .output();
            let sys_after = probe_system_status(app_dir);
            match res {
                Ok(out) if out.status.success() && sys_after.models_ready => ActionOutcome {
                    ok: true,
                    message: if vi {
                        "Đã tải và xác thực xong mô hình lọc ồn (SHA-256 OK).".into()
                    } else {
                        "Downloaded and verified noise-suppression models (SHA-256 OK).".into()
                    },
                    sys: sys_after,
                },
                Ok(out) => {
                    let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
                    ActionOutcome {
                        ok: false,
                        message: if err.is_empty() {
                            if vi {
                                "Không thể tải mô hình. Kiểm tra kết nối mạng.".into()
                            } else {
                                "Could not download models. Check your network connection.".into()
                            }
                        } else {
                            err.lines().next().unwrap_or("Download error").to_string()
                        },
                        sys: sys_after,
                    }
                }
                Err(e) => ActionOutcome {
                    ok: false,
                    message: format!("PowerShell error: {e}"),
                    sys: sys_after,
                },
            }
        }

        SetupAction::DriverAction => {
            if sys_before.eq_apo_installed
                && sys_before.eq_apo_mic_hooked
                && let Some(sel) = find_eqapo_selector_exe()
            {
                set_progress(
                    progress,
                    if vi {
                        "Đang mở bảng chọn micro Equalizer APO...".into()
                    } else {
                        "Opening Equalizer APO Device Selector...".into()
                    },
                );
                return match run_elevated_and_wait(
                    ptr::null_mut(),
                    &sel.to_string_lossy(),
                    "",
                    sel.parent(),
                    SW_SHOW,
                    None,
                    None,
                ) {
                    ElevResult::Exited(_) => ActionOutcome {
                        ok: true,
                        message: if vi {
                            "Đã đóng bảng chọn micro Equalizer APO. Trạng thái đã cập nhật.".into()
                        } else {
                            "Closed Equalizer APO Device Selector. Status refreshed.".into()
                        },
                        sys: probe_system_status(app_dir),
                    },
                    ElevResult::Cancelled => ActionOutcome {
                        ok: false,
                        message: if vi {
                            "Đã hủy mở Equalizer APO Device Selector.".into()
                        } else {
                            "Cancelled launching Equalizer APO Device Selector.".into()
                        },
                        sys: probe_system_status(app_dir),
                    },
                    ElevResult::Failed(e) => ActionOutcome {
                        ok: false,
                        message: e,
                        sys: probe_system_status(app_dir),
                    },
                };
            }

            run_auto_setup_all(app_dir, vi, progress)
        }

        SetupAction::ConnectFilter => run_auto_setup_all(app_dir, vi, progress),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_models_rejects_missing_dir_cleanly() {
        assert!(verify_models_sha256(Path::new("nonexistent_models_dir")).is_err());
    }

    #[test]
    fn eqapo_sha256_pin_is_valid_hex_and_rejects_mismatch() {
        assert_eq!(EQ_APO_SHA256.len(), 64);
        assert!(EQ_APO_SHA256.chars().all(|c| c.is_ascii_hexdigit()));
        let tmp = std::env::temp_dir().join("ag_test_bad_eqapo.bin");
        fs::write(&tmp, b"not-the-real-installer").unwrap();
        assert!(!verify_sha256_matches(&tmp, EQ_APO_SHA256));
        let _ = fs::remove_file(&tmp);
    }
}
