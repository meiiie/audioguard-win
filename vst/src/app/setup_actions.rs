//! Real asynchronous setup & activation actions for AudioGuard Desktop.

use std::fs;
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::process::Command;
use std::ptr;
use std::sync::{Arc, Mutex};

use windows_sys::Win32::UI::WindowsAndMessaging::{SW_HIDE, SW_SHOW};

use super::setup_crypto::encode_ps_utf16le_base64;
use super::setup_elev::{
    CREATE_NO_WINDOW, EQ_APO_FALLBACK_URL, ElevResult, detect_obs_app_installed,
    ensure_eqapo_installer, find_eqapo_selector_exe, find_local_models_dir, find_script_file,
    open_url_or_file, run_elevated_and_wait, set_progress, verify_models_sha256,
};
use super::setup_scripts::ps_sq;
use crate::domain::Lang;
use crate::infra::win_window::probe_system_status;
use crate::ui::state::SystemStatus;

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

fn build_auto_setup_script(
    script: &Path,
    app_dir: &Path,
    eq_installer: Option<&Path>,
    need_mic_hook: bool,
    prog_file: &Path,
    vi: bool,
) -> String {
    let src_dir = script.parent().unwrap_or(app_dir);
    let obs_flag = if detect_obs_app_installed() {
        "-InstallObs"
    } else {
        ""
    };
    let lang_arg = if vi { "vi" } else { "en" };
    let auto_mic = find_script_file(app_dir, "auto_eqapo_mic.ps1");
    let mut ps_steps = Vec::new();
    if let Some(eq_exe) = eq_installer {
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
                "{sel_expr}\nif (Test-Path -LiteralPath $sel) {{\n\
                   $selDir = Split-Path -Parent $sel\n\
                   $ds = Start-Process -FilePath $sel -WorkingDirectory $selDir -PassThru\n\
                   & '{}' -DeviceSelectorPid $ds.Id -ProgressFile '{}' -Lang '{}'\n\
                   $ds.WaitForExit()\n}}",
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
    let stage_msg = if vi {
        "Đang nối bộ lọc AudioGuard vào luồng thu âm micro..."
    } else {
        "Connecting AudioGuard VST2 filter to microphone capture stage..."
    };
    ps_steps.push(format!(
        "[System.IO.File]::WriteAllText('{}', '{}', (New-Object System.Text.UTF8Encoding($false)))",
        ps_sq(&prog_file.to_string_lossy()),
        ps_sq(stage_msg)
    ));
    ps_steps.push(format!(
        "& '{}' -SourceDir '{}' -AppInstallDir '{}' -PreserveDeck -NoLaunch -SkipShortcut -SkipRegistry {}\n\
         if ($LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}",
        ps_sq(&script.to_string_lossy()),
        ps_sq(&src_dir.to_string_lossy()),
        ps_sq(&app_dir.to_string_lossy()),
        obs_flag
    ));
    format!("$ErrorActionPreference='Stop'\n{}", ps_steps.join("\n"))
}

fn format_auto_setup_outcome(elev: ElevResult, app_dir: &Path, vi: bool) -> ActionOutcome {
    let sys_after = probe_system_status(app_dir);
    match elev {
        ElevResult::Exited(0) => {
            let msg = if sys_after.eq_apo_mic_hooked && sys_after.eq_apo_connected {
                if vi {
                    "Hoàn tất! Đã tự cài Equalizer APO, gắn micro mặc định & bật bộ lọc AudioGuard!"
                } else {
                    "Done! Equalizer APO installed, default mic hooked & AudioGuard active!"
                }
            } else if sys_after.eq_apo_connected && !sys_after.eq_apo_mic_hooked {
                if vi {
                    "Đã nối bộ lọc nhưng chưa có micro nào được tích — nhấn 'Tự gắn' ở mục 2."
                } else {
                    "Filter installed, but no mic was ticked — click 'Auto-hook' on row 2."
                }
            } else if sys_after.obs_connected {
                if vi {
                    "Đã kích hoạt bộ lọc cho OBS Studio!"
                } else {
                    "AudioGuard filter connected to OBS Studio!"
                }
            } else if vi {
                "Đã chạy xong nhưng chưa thấy Equalizer APO trong Program Files."
            } else {
                "Finished, but Equalizer APO was not detected in Program Files."
            };
            ActionOutcome {
                ok: sys_after.all_ready(),
                message: msg.into(),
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
            sys: sys_after,
        },
        ElevResult::Exited(code) => ActionOutcome {
            ok: false,
            message: if vi {
                format!("Tự động cài thất bại (mã {code}). Hãy thử đóng OBS rồi bấm lại.")
            } else {
                format!("Auto-setup failed (code {code}). Close OBS and try again.")
            },
            sys: sys_after,
        },
        ElevResult::Failed(e) => ActionOutcome {
            ok: false,
            message: e,
            sys: sys_after,
        },
    }
}

fn run_auto_setup_all(
    app_dir: &Path,
    vi: bool,
    progress: &Arc<Mutex<Option<String>>>,
) -> ActionOutcome {
    let sys_before = probe_system_status(app_dir);
    let Some(script) = find_script_file(app_dir, "install_vst.ps1") else {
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

    let need_mic_hook = eq_installer.is_some() || !sys_before.eq_apo_mic_hooked;
    let prompt_msg = match (eq_installer.is_some(), need_mic_hook, vi) {
        (true, _, true) => {
            "Đang cài Equalizer APO, tự gắn micro & nối bộ lọc (xác nhận UAC 1 lần)..."
        }
        (true, _, false) => {
            "Installing Equalizer APO, auto-hooking mic & filter (1 admin prompt)..."
        }
        (false, true, true) => {
            "Đang tự gắn micro mặc định & nối bộ lọc AudioGuard (xác nhận UAC 1 lần)..."
        }
        (false, true, false) => {
            "Auto-hooking default mic & connecting AudioGuard filter (1 admin prompt)..."
        }
        (false, false, true) => "Đang nối bộ lọc AudioGuard vào micro (xác nhận quyền quản trị)...",
        (false, false, false) => {
            "Connecting AudioGuard filter to microphone (admin confirmation)..."
        }
    };
    set_progress(progress, prompt_msg.into());

    let prog_file = app_dir.join("auto_setup.progress");
    let _ = fs::create_dir_all(app_dir);
    let _ = fs::remove_file(&prog_file);
    let ps_body = build_auto_setup_script(
        &script,
        app_dir,
        eq_installer.as_deref(),
        need_mic_hook,
        &prog_file,
        vi,
    );
    let params = format!(
        "-NoProfile -NonInteractive -ExecutionPolicy Bypass -EncodedCommand {}",
        encode_ps_utf16le_base64(&ps_body)
    );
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
    format_auto_setup_outcome(elev_res, app_dir, vi)
}

fn run_verify_or_install_models(
    app_dir: &Path,
    vi: bool,
    sys_before: SystemStatus,
) -> ActionOutcome {
    if let Some(dir) = find_local_models_dir(app_dir) {
        return match verify_models_sha256(&dir) {
            Ok(()) => ActionOutcome {
                ok: true,
                message: if vi {
                    "Đã xác thực 3/3 mô hình lọc ồn (SHA-256 khớp 100%).".into()
                } else {
                    "Verified 3/3 noise-suppression models (SHA-256 matched).".into()
                },
                sys: probe_system_status(app_dir),
            },
            Err(e) => ActionOutcome {
                ok: false,
                message: if vi {
                    format!("Lỗi kiểm tra mô hình: {e}")
                } else {
                    format!("Model verification error: {e}")
                },
                sys: probe_system_status(app_dir),
            },
        };
    }
    let Some(script) = find_script_file(app_dir, "install_vst.ps1") else {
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

pub fn execute_setup_action(
    action: SetupAction,
    app_dir: &Path,
    lang: Lang,
    progress: &Arc<Mutex<Option<String>>>,
) -> ActionOutcome {
    let vi = lang == Lang::Vi;
    let sys_before = probe_system_status(app_dir);
    match action {
        SetupAction::AutoSetupAll | SetupAction::ConnectFilter => {
            run_auto_setup_all(app_dir, vi, progress)
        }
        SetupAction::VerifyOrInstallModels => run_verify_or_install_models(app_dir, vi, sys_before),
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
    }
}

#[cfg(test)]
mod tests {
    use super::super::setup_elev::{EQ_APO_SHA256, verify_models_sha256, verify_sha256_matches};
    use std::fs;
    use std::path::Path;

    #[test]
    fn verify_models_rejects_missing_dir_cleanly() {
        assert!(verify_models_sha256(Path::new("nonexistent_models_dir")).is_err());
    }

    #[test]
    fn eqapo_sha256_pin_is_valid_hex_and_rejects_mismatch() {
        assert_eq!(EQ_APO_SHA256.len(), 64);
        assert!(EQ_APO_SHA256.chars().all(|c| c.is_ascii_hexdigit()));
        let tmp = std::env::temp_dir().join("ag_test_bad_eqapo.bin");
        assert!(fs::write(&tmp, b"not-the-real-installer").is_ok());
        assert!(!verify_sha256_matches(&tmp, EQ_APO_SHA256));
        let _ = fs::remove_file(&tmp);
    }
}
