//! Elevated process execution, Equalizer APO SHA-256 download cache, and local asset probes.

use std::fs;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr;
use std::sync::{Arc, Mutex};

use windows_sys::Win32::Foundation::{CloseHandle, ERROR_CANCELLED, GetLastError, HANDLE, HWND};
use windows_sys::Win32::System::Threading::{GetExitCodeProcess, WaitForSingleObject};
use windows_sys::Win32::UI::Shell::{SEE_MASK_NOCLOSEPROCESS, ShellExecuteW};
use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOW;

use super::setup_crypto::{hex_encode, sha256_file};
use crate::infra::win_window::wide;

const WAIT_TIMEOUT_RC: u32 = 0x0000_0102;
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;
pub const EQ_APO_FALLBACK_URL: &str =
    "https://sourceforge.net/projects/equalizerapo/files/latest/download";
const EQ_APO_VER: &str = "1.4.2";
const EQ_APO_FILENAME: &str = "EqualizerAPO-x64-1.4.2.exe";
const EQ_APO_DIRECT_URL: &str =
    "https://downloads.sourceforge.net/project/equalizerapo/1.4.2/EqualizerAPO-x64-1.4.2.exe";
pub const EQ_APO_SHA256: &str = "7403be7427bbe1936a40dded082829b6e217fc4f5990fee5cba501f0ae055afa";

pub const MODEL_HASHES: [(&str, &str); 3] = [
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

pub enum ElevResult {
    Exited(u32),
    Cancelled,
    Failed(String),
}

pub fn set_progress(slot: &Arc<Mutex<Option<String>>>, msg: String) {
    if let Ok(mut g) = slot.lock() {
        *g = Some(msg);
    }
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
        return p.join("Desktop").join("OBS Studio.lnk").is_file()
            || p.join("AppData")
                .join("Roaming")
                .join("obs-studio")
                .is_dir();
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

pub fn find_script_file(app_dir: &Path, filename: &str) -> Option<PathBuf> {
    let mut candidates = vec![app_dir.join(filename)];
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join(filename));
        candidates.push(dir.join(r"..\..\vst").join(filename));
    }
    candidates.into_iter().find(|p| p.is_file())
}

pub fn verify_models_sha256(dir: &Path) -> Result<(), String> {
    for (name, expected) in MODEL_HASHES {
        let digest = sha256_file(&dir.join(name))?;
        if hex_encode(&digest) != expected {
            return Err(format!("{name}: SHA-256 mismatch"));
        }
    }
    Ok(())
}

pub fn verify_sha256_matches(path: &Path, expected_lower: &str) -> bool {
    sha256_file(path)
        .map(|d| hex_encode(&d) == expected_lower)
        .unwrap_or(false)
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn open_url_or_file(hwnd: HWND, target: &str) -> bool {
    let (op, t) = (wide("open"), wide(target));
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

pub fn find_eqapo_selector_exe() -> Option<PathBuf> {
    [
        PathBuf::from(r"C:\Program Files\EqualizerAPO\DeviceSelector.exe"),
        PathBuf::from(r"C:\Program Files\EqualizerAPO\Configurator.exe"),
    ]
    .into_iter()
    .find(|p| p.is_file())
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn run_elevated_and_wait(
    hwnd: HWND,
    file: &str,
    params: &str,
    work_dir: Option<&Path>,
    show: i32,
    progress_file: Option<&Path>,
    progress: Option<&Arc<Mutex<Option<String>>>>,
) -> ElevResult {
    let (verb_w, file_w, params_w) = (wide("runas"), wide(file), wide(params));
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

    if unsafe { ShellExecuteExW(&mut sei) } == 0 {
        let err = unsafe { GetLastError() };
        return if err == ERROR_CANCELLED {
            ElevResult::Cancelled
        } else {
            ElevResult::Failed(format!("Win32 error {err}"))
        };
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
