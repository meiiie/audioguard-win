//! Single-source-of-truth ONNX model path discovery for all 4 engine slots:
//! - Slot 0: Stock `DFN3-LL` (`ll/`)
//! - Slot 1: `P41_H4 Beta` (`ll_h4/`, 0 ms Folded LoRA)
//! - Slot 2: Pure-Rust `P47_C1` (`ll_p47_c1/` or `runs/phase47/.../stage1_P47_C1/onnx_ep24`)
//! - Slot 3: Pure-Rust `P47_B1` (`ll_p47_b1/` or `runs/phase47/.../stage1_P47_B1/onnx_ep24`)

use std::path::{Path, PathBuf};

use crate::domain::{MODEL_SLOT_H4_BETA, MODEL_SLOT_P47_B1, MODEL_SLOT_P47_C1, MODEL_SLOT_STOCK};
use crate::dsp::{DenoiserBackend, Dfn3Engine, P47Engine};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModelInventory {
    pub has_h4: bool,
    pub has_p47_c1: bool,
    pub has_p47_b1: bool,
}

pub fn has_ll_models(dir: &Path) -> bool {
    dir.join("enc.onnx").is_file()
        && dir.join("erb_dec.onnx").is_file()
        && dir.join("df_dec.onnx").is_file()
}

pub fn has_p47_bundle(dir: &Path) -> bool {
    dir.join("priv_enc.onnx").is_file()
        && dir.join("priv_erb_dec.onnx").is_file()
        && dir.join("priv_df_dec.onnx").is_file()
        && dir.join("p47_router.onnx").is_file()
        && dir.join("p47_gate.onnx").is_file()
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

fn push_research_rel(candidates: &mut Vec<PathBuf>, root: &Path, sub: &str) {
    match sub {
        "ll_h4" => candidates.push(
            root.join("runs")
                .join("phase41")
                .join("kaggle_out")
                .join("extracted")
                .join("P41_H4_sp80_paired")
                .join("folded_onnx_ep_final"),
        ),
        "ll_p47_c1" => candidates.push(
            root.join("runs")
                .join("phase47")
                .join("modal_out")
                .join("s47c_c1_4701")
                .join("stage1_P47_C1")
                .join("onnx_ep24"),
        ),
        "ll_p47_b1" => candidates.push(
            root.join("runs")
                .join("phase47")
                .join("modal_out")
                .join("s47b_b1_4701")
                .join("stage1_P47_B1")
                .join("onnx_ep24"),
        ),
        _ => {}
    }
}

fn push_slot_roots(candidates: &mut Vec<PathBuf>, sub: &str, app_dir: Option<&Path>) {
    if let Some(a) = app_dir {
        candidates.push(a.join(sub));
        if let Ok(raw) = std::fs::read_to_string(a.join("dictate_root.txt")) {
            let linked = PathBuf::from(raw.trim());
            if !linked.as_os_str().is_empty() {
                push_research_rel(candidates, &linked, sub);
            }
        }
    }
    if let Some(dll_dir) = current_module_dir() {
        candidates.push(dll_dir.join(sub));
        candidates.push(dll_dir.join("assets").join(sub));
        if let Some(p1) = dll_dir.parent() {
            candidates.push(p1.join(sub));
            candidates.push(p1.join("assets").join(sub));
            push_research_rel(candidates, p1, sub);
            if let Some(p2) = p1.parent() {
                candidates.push(p2.join("assets").join(sub));
                push_research_rel(candidates, p2, sub);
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
        push_research_rel(candidates, &cwd, sub);
    }
}

pub fn discover_models_dir() -> Option<PathBuf> {
    discover_models_dir_for_slot(MODEL_SLOT_STOCK, None)
}

pub fn discover_p47_bundle(slot: u8, app_dir: Option<&Path>) -> Option<PathBuf> {
    let (env_key, sub) = match slot {
        MODEL_SLOT_P47_C1 => ("AUDIOGUARD_P47_C1_DIR", "ll_p47_c1"),
        MODEL_SLOT_P47_B1 => ("AUDIOGUARD_P47_B1_DIR", "ll_p47_b1"),
        _ => return None,
    };
    let mut candidates = Vec::new();
    if let Ok(env_dir) = std::env::var(env_key) {
        let p = PathBuf::from(env_dir);
        candidates.push(p.clone());
        candidates.push(p.join(sub));
    }
    push_slot_roots(&mut candidates, sub, app_dir);
    candidates.into_iter().find(|p| has_p47_bundle(p))
}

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
    if slot == MODEL_SLOT_P47_C1 || slot == MODEL_SLOT_P47_B1 {
        return discover_p47_bundle(slot, app_dir);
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

pub fn probe_model_inventory(app_dir: Option<&Path>) -> ModelInventory {
    ModelInventory {
        has_h4: discover_models_dir_for_slot(MODEL_SLOT_H4_BETA, app_dir).is_some(),
        has_p47_c1: discover_p47_bundle(MODEL_SLOT_P47_C1, app_dir).is_some(),
        has_p47_b1: discover_p47_bundle(MODEL_SLOT_P47_B1, app_dir).is_some(),
    }
}

pub fn discover_trained_p47_router(app_dir: Option<&Path>) -> Option<PathBuf> {
    let mut cands = Vec::new();
    if let Ok(env_rt) = std::env::var("AUDIOGUARD_P47_ROUTER") {
        cands.push(PathBuf::from(env_rt));
    }
    let rel = Path::new("runs")
        .join("phase48")
        .join("screen")
        .join("exported_B3_s4701_ep6")
        .join("p47_router.onnx");
    if let Some(a) = app_dir {
        cands.push(a.join("p47_router_trained.onnx"));
        if let Ok(raw) = std::fs::read_to_string(a.join("dictate_root.txt")) {
            let linked = PathBuf::from(raw.trim());
            if !linked.as_os_str().is_empty() {
                cands.push(linked.join(&rel));
            }
        }
    }
    if let Some(dll_dir) = current_module_dir() {
        cands.push(dll_dir.join("p47_router_trained.onnx"));
        if let Some(p1) = dll_dir.parent() {
            cands.push(p1.join(&rel));
            if let Some(p2) = p1.parent() {
                cands.push(p2.join(&rel));
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        cands.push(cwd.join(&rel));
    }
    cands.into_iter().find(|p| p.is_file())
}

/// Load the requested `DenoiserBackend` (`Stock`, `H4 Beta`, `P47_C1`, or `P47_B1`),
/// gracefully falling back to Stock `DFN3-LL` if an optional local bundle is missing.
pub fn load_backend_for_slot(slot: u8, app_dir: Option<&Path>) -> Option<DenoiserBackend> {
    if (slot == MODEL_SLOT_P47_C1 || slot == MODEL_SLOT_P47_B1)
        && let Some(stock_dir) = discover_models_dir_for_slot(MODEL_SLOT_STOCK, app_dir)
        && let Some(p47_dir) = discover_p47_bundle(slot, app_dir)
    {
        let fallback_rt = discover_trained_p47_router(app_dir);
        if let Ok(eng) = P47Engine::load_with_router(&stock_dir, &p47_dir, fallback_rt.as_deref()) {
            return Some(DenoiserBackend::from_p47(slot, eng));
        }
    }
    if slot == MODEL_SLOT_H4_BETA
        && let Some(h4_dir) = discover_models_dir_for_slot(MODEL_SLOT_H4_BETA, app_dir)
        && let Ok(eng) = Dfn3Engine::load(&h4_dir)
    {
        return Some(DenoiserBackend::from_dfn3(MODEL_SLOT_H4_BETA, eng));
    }
    let stock_dir = discover_models_dir_for_slot(MODEL_SLOT_STOCK, app_dir)?;
    Dfn3Engine::load(&stock_dir)
        .ok()
        .map(|eng| DenoiserBackend::from_dfn3(MODEL_SLOT_STOCK, eng))
}
