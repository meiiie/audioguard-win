//! Real asynchronous setup & activation actions for AudioGuard Desktop.
//!
//! Never kills the running desktop window, never flashes failing console windows,
//! verifies ONNX model SHA-256 digests directly in Rust, handles Windows UAC
//! (`ShellExecuteExW` `runas`) cleanly including user cancel (`ERROR_CANCELLED`),
//! and returns localized real status messages for the in-app toast banner.

use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr;

use windows_sys::Win32::Foundation::{CloseHandle, ERROR_CANCELLED, GetLastError, HANDLE, HWND};
use windows_sys::Win32::System::Threading::{GetExitCodeProcess, INFINITE, WaitForSingleObject};
use windows_sys::Win32::UI::Shell::{SEE_MASK_NOCLOSEPROCESS, ShellExecuteW};
use windows_sys::Win32::UI::WindowsAndMessaging::{SW_HIDE, SW_SHOW};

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

use crate::setup_crypto::{hex_encode, sha256_file};
use crate::ui::i18n::Lang;
use crate::ui::state::SystemStatus;
use crate::win_platform::{probe_system_status, wide};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const EQ_APO_DOWNLOAD_URL: &str =
    "https://sourceforge.net/projects/equalizerapo/files/latest/download";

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

fn find_install_script(app_dir: &Path) -> Option<PathBuf> {
    let mut candidates = vec![app_dir.join("install_vst.ps1")];
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("install_vst.ps1"));
        candidates.push(dir.join(r"..\..\vst\install_vst.ps1"));
    }
    candidates.into_iter().find(|p| p.is_file())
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

fn run_elevated_and_wait(hwnd: HWND, file: &str, params: &str, show: i32) -> ElevResult {
    let verb_w = wide("runas");
    let file_w = wide(file);
    let params_w = wide(params);
    let mut sei: ShellExecuteInfoW = unsafe { std::mem::zeroed() };
    sei.cb_size = std::mem::size_of::<ShellExecuteInfoW>() as u32;
    sei.f_mask = SEE_MASK_NOCLOSEPROCESS;
    sei.hwnd = hwnd;
    sei.lp_verb = verb_w.as_ptr();
    sei.lp_file = file_w.as_ptr();
    sei.lp_parameters = params_w.as_ptr();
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
    unsafe {
        WaitForSingleObject(sei.h_process, INFINITE);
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

/// Runs a requested Setup action synchronously (call from a background worker thread!).
pub fn execute_setup_action(action: SetupAction, app_dir: &Path, lang: Lang) -> ActionOutcome {
    let vi = lang == Lang::Vi;
    let sys_before = probe_system_status(app_dir);

    match action {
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
            let cfg = Path::new(r"C:\Program Files\EqualizerAPO\Configurator.exe");
            if sys_before.eq_apo_installed && cfg.is_file() {
                return match run_elevated_and_wait(
                    ptr::null_mut(),
                    &cfg.to_string_lossy(),
                    "",
                    SW_SHOW,
                ) {
                    ElevResult::Exited(_) => ActionOutcome {
                        ok: true,
                        message: if vi {
                            "Đã đóng Equalizer APO Configurator. Kiểm tra lại trạng thái bên dưới."
                                .into()
                        } else {
                            "Closed Equalizer APO Configurator. Status refreshed below.".into()
                        },
                        sys: probe_system_status(app_dir),
                    },
                    ElevResult::Cancelled => ActionOutcome {
                        ok: false,
                        message: if vi {
                            "Đã hủy mở Equalizer APO Configurator.".into()
                        } else {
                            "Cancelled launching Equalizer APO Configurator.".into()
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

            let opened = open_url_or_file(ptr::null_mut(), EQ_APO_DOWNLOAD_URL);
            ActionOutcome {
                ok: opened,
                message: if opened {
                    if vi {
                        "Đã mở tải Equalizer APO — cài xong mục này sẽ tự xanh.".into()
                    } else {
                        "Opened Equalizer APO download — this step updates automatically.".into()
                    }
                } else if vi {
                    "Không mở được trình duyệt. Truy cập sourceforge.net/projects/equalizerapo."
                        .into()
                } else {
                    "Could not open browser. Visit sourceforge.net/projects/equalizerapo.".into()
                },
                sys: probe_system_status(app_dir),
            }
        }

        SetupAction::ConnectFilter => {
            let obs_present = detect_obs_app_installed();
            if !sys_before.eq_apo_installed && !obs_present {
                return ActionOutcome {
                    ok: false,
                    message: if vi {
                        "Cần cài Equalizer APO (nhấn 'Tải về' ở mục 2) trước khi kích hoạt.".into()
                    } else {
                        "Install Equalizer APO (step 2) first to enable system-wide filtering."
                            .into()
                    },
                    sys: sys_before,
                };
            }

            let Some(script) = find_install_script(app_dir) else {
                return ActionOutcome {
                    ok: false,
                    message: if vi {
                        "Thiếu install_vst.ps1. Chạy lại AudioGuardSetup.exe để khôi phục.".into()
                    } else {
                        "Missing install_vst.ps1. Re-run AudioGuardSetup.exe to repair.".into()
                    },
                    sys: sys_before,
                };
            };

            let src_dir = script.parent().unwrap_or(app_dir);
            let mode_flag = if sys_before.eq_apo_installed {
                if obs_present { "-InstallObs" } else { "" }
            } else {
                "-ObsOnly"
            };
            let params = format!(
                "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"{}\" -SourceDir \"{}\" -AppInstallDir \"{}\" -PreserveDeck -NoLaunch -SkipShortcut -SkipRegistry {}",
                script.display(),
                src_dir.display(),
                app_dir.display(),
                mode_flag
            );

            match run_elevated_and_wait(ptr::null_mut(), "powershell.exe", &params, SW_HIDE) {
                ElevResult::Exited(0) => {
                    let sys_after = probe_system_status(app_dir);
                    let msg = if sys_after.eq_apo_connected {
                        if vi {
                            "Đã kích hoạt bộ lọc AudioGuard cho micro vật lý!".into()
                        } else {
                            "AudioGuard filter connected to your physical microphone!".into()
                        }
                    } else if sys_after.obs_connected {
                        if vi {
                            "Đã kích hoạt VST2 cho OBS Studio! Cài mục 2 để lọc toàn hệ thống."
                                .into()
                        } else {
                            "OBS Studio VST2 enabled! Install step 2 for all Windows apps.".into()
                        }
                    } else if vi {
                        "Đã chạy xong nhưng chưa phát hiện bộ lọc trong Program Files.".into()
                    } else {
                        "Completed, but filter DLL was not detected in Program Files.".into()
                    };
                    ActionOutcome {
                        ok: sys_after.filter_connected(),
                        message: msg,
                        sys: sys_after,
                    }
                }
                ElevResult::Cancelled => ActionOutcome {
                    ok: false,
                    message: if vi {
                        "Đã hủy cấp quyền quản trị (UAC) — chưa ghi vào Program Files.".into()
                    } else {
                        "Administrator permission (UAC) cancelled.".into()
                    },
                    sys: probe_system_status(app_dir),
                },
                ElevResult::Exited(code) => ActionOutcome {
                    ok: false,
                    message: if vi {
                        format!("Kích hoạt thất bại (mã {code}). Hãy thử đóng OBS rồi thử lại.")
                    } else {
                        format!("Activation failed (code {code}). Close OBS and retry.")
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_models_rejects_missing_dir_cleanly() {
        assert!(verify_models_sha256(Path::new("nonexistent_models_dir")).is_err());
    }
}
