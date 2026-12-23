//! Single-source-of-truth ONNX model path discovery for Stock `DFN3-LL` (`ll/`)
//! and optional commercial-clean `P41_H4 Beta` (`ll_h4/`, 0 ms folded LoRA).

use std::path::{Path, PathBuf};

pub const MODEL_SLOT_STOCK: u8 = 0;
pub const MODEL_SLOT_H4_BETA: u8 = 1;

pub fn has_ll_models(dir: &Path) -> bool {
    dir.join("enc.onnx").is_file()
        && dir.join("erb_dec.onnx").is_file()
        && dir.join("df_dec.onnx").is_file()
}

#[cfg(windows)]
pub fn current_module_dir() -> Option<PathBuf> {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW,
    };
    let mut hmod = std::ptr::null_mut();
    let addr = current_module_dir as *const u16;
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            addr,
            &mut hmod,
        )
    };
    if ok == 0 || hmod.is_null() {
        return None;
    }
    let mut buf = [0u16; 1024];
    let len = unsafe { GetModuleFileNameW(hmod, buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if len == 0 || len >= buf.len() {
        return None;
    }
    let os = std::ffi::OsString::from(String::from_utf16_lossy(&buf[..len]));
    PathBuf::from(os).parent().map(Path::to_path_buf)
}

#[cfg(not(windows))]
pub fn current_module_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()?
        .parent()
        .map(Path::to_path_buf)
}

fn push_slot_roots(candidates: &mut Vec<PathBuf>, sub: &str, app_dir: Option<&Path>) {
    if let Some(a) = app_dir {
        candidates.push(a.join(sub));
    }
    if let Some(dll_dir) = current_module_dir() {
        candidates.push(dll_dir.join(sub));
        candidates.push(dll_dir.join("assets").join(sub));
        if let Some(p1) = dll_dir.parent() {
            candidates.push(p1.join(sub));
            candidates.push(p1.join("assets").join(sub));
            if let Some(p2) = p1.parent() {
                candidates.push(p2.join("assets").join(sub));
                if sub == "ll_h4" {
                    candidates.push(
                        p2.join("runs")
                            .join("phase41")
                            .join("kaggle_out")
                            .join("extracted")
                            .join("P41_H4_sp80_paired")
                            .join("folded_onnx_ep_final"),
                    );
                }
            }
        }
    }
    candidates.push(PathBuf::from(r"C:\Program Files\EqualizerAPO\VSTPlugins").join(sub));
    candidates.push(PathBuf::from(r"C:\Program Files\VSTPlugins").join(sub));
    if let Ok(prog_data) = std::env::var("ProgramData") {
        candidates.push(PathBuf::from(prog_data).join("AudioGuard").join(sub));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("assets").join(sub));
        candidates.push(cwd.join(sub));
        if sub == "ll_h4" {
            candidates.push(
                cwd.join("runs")
                    .join("phase41")
                    .join("kaggle_out")
                    .join("extracted")
                    .join("P41_H4_sp80_paired")
                    .join("folded_onnx_ep_final"),
            );
        }
    }
}

/// Discover the Stock `DFN3-LL` (`ll/`) ONNX model folder safely inside `audiodg.exe` or Desktop.
pub fn discover_models_dir() -> Option<PathBuf> {
    discover_models_dir_for_slot(MODEL_SLOT_STOCK, None)
}

/// Discover models for a given slot (`0 = Stock DFN3-LL`, `1 = P41_H4 Beta`).
/// Falls back to `None` for slot 1 if `ll_h4` is not installed (caller keeps Stock active).
pub fn discover_models_dir_for_slot(slot: u8, app_dir: Option<&Path>) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if slot == MODEL_SLOT_H4_BETA {
        if let Ok(env_dir) = std::env::var("AUDIOGUARD_H4_MODELS_DIR") {
            let p = PathBuf::from(env_dir);
            candidates.push(p.clone());
            candidates.push(p.join("ll_h4"));
        }
        push_slot_roots(&mut candidates, "ll_h4", app_dir);
        return candidates.into_iter().find(|p| has_ll_models(p));
    }
    if let Ok(env_dir) = std::env::var("AUDIOGUARD_MODELS_DIR") {
        let p = PathBuf::from(env_dir);
        candidates.push(p.clone());
        candidates.push(p.join("ll"));
    }
    if let Some(a) = app_dir {
        candidates.push(a.join("ll"));
        candidates.push(a.join("ll_cache"));
    }
    if let Some(dll_dir) = current_module_dir() {
        candidates.push(dll_dir.join("ll"));
        candidates.push(dll_dir.join("audioguard_ll"));
    }
    push_slot_roots(&mut candidates, "ll", app_dir);
    candidates.into_iter().find(|p| has_ll_models(p))
}
