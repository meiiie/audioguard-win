//! Installer & uninstaller pipeline orchestration decoupled from Win32 GUI rendering.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::setup_crypto::{copy_pe_without_bundle, extract_embedded_zip};
use super::setup_scripts::{
    append_log, build_install_vst_script, build_post_install_ps, download_verified_release_zip,
    extract_zip_ps, ps_sq, run_hidden_ps, run_uninstall_cleanup, wrap_maybe_elevated,
};
use crate::domain::{Lang, ThemePref};
use crate::infra::ipc_store::default_ipc_dir;
use crate::infra::win_window::{
    WM_WAKE_WINDOW, detect_os_lang, is_window_class_open, probe_system_status, refresh_shell_icons,
    signal_existing_window,
};
use crate::ui::state::{InstalledLifecycle, SetupPhase, SetupSnapshot};

pub const APP_VERSION: &str = "0.1.0";
pub const REPO_SLUG: &str = "meiiie/audioguard-win";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewMode {
    Maintenance,
    Installing,
    Done,
    Error,
    Uninstall,
}

#[derive(Debug, Clone)]
pub struct SetupArgs {
    pub uninstall: bool,
    pub maintenance: bool,
    pub force_install: bool,
    pub msi_finish: bool,
    pub silent: bool,
    pub no_launch: bool,
    pub no_autostart: bool,
    pub no_desktop_shortcut: bool,
    pub no_path: bool,
    pub no_registry: bool,
    pub install_obs: bool,
    pub obs_only: bool,
    pub skip_model_download: bool,
    pub local_zip: Option<PathBuf>,
    pub install_dir: Option<PathBuf>,
    pub eq_apo_dir: PathBuf,
    pub obs_vst_dir: PathBuf,
    pub ipc_dir: Option<PathBuf>,
    pub start_menu_dir: Option<PathBuf>,
    pub preview_mode: Option<PreviewMode>,
    pub lang_override: Option<Lang>,
    pub theme_override: Option<ThemePref>,
}

impl SetupArgs {
    pub fn parse() -> Self {
        let mut s = Self {
            uninstall: false,
            maintenance: false,
            force_install: false,
            msi_finish: false,
            silent: false,
            no_launch: false,
            no_autostart: false,
            no_desktop_shortcut: false,
            no_path: false,
            no_registry: false,
            install_obs: false,
            obs_only: false,
            skip_model_download: false,
            local_zip: None,
            install_dir: None,
            eq_apo_dir: PathBuf::from(r"C:\Program Files\EqualizerAPO"),
            obs_vst_dir: PathBuf::from(r"C:\Program Files\VSTPlugins"),
            ipc_dir: None,
            start_menu_dir: None,
            preview_mode: None,
            lang_override: None,
            theme_override: None,
        };
        let mut it = std::env::args().skip(1);
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--uninstall" | "/uninstall" => s.uninstall = true,
                "--maintenance" => s.maintenance = true,
                "--repair" | "--force" | "--reinstall" => s.force_install = true,
                "--msi-finish" => s.msi_finish = true,
                "--silent" | "/S" | "/quiet" | "-q" => s.silent = true,
                "--no-launch" => s.no_launch = true,
                "--no-autostart" => s.no_autostart = true,
                "--no-desktop-shortcut" => s.no_desktop_shortcut = true,
                "--no-path" => s.no_path = true,
                "--no-registry" => s.no_registry = true,
                "--install-obs" => s.install_obs = true,
                "--obs-only" => s.obs_only = true,
                "--skip-model-download" => s.skip_model_download = true,
                "--local-zip" => s.local_zip = it.next().map(PathBuf::from),
                "--install-dir" => s.install_dir = it.next().map(PathBuf::from),
                "--eq-apo-dir" => {
                    if let Some(v) = it.next() {
                        s.eq_apo_dir = PathBuf::from(v);
                    }
                }
                "--obs-vst-dir" => {
                    if let Some(v) = it.next() {
                        s.obs_vst_dir = PathBuf::from(v);
                    }
                }
                "--ipc-dir" => s.ipc_dir = it.next().map(PathBuf::from),
                "--start-menu-dir" => s.start_menu_dir = it.next().map(PathBuf::from),
                "--lang" => s.lang_override = it.next().and_then(|v| Lang::parse(&v)),
                "--theme" => s.theme_override = it.next().and_then(|v| ThemePref::parse(&v)),
                "--preview-maintenance" => s.preview_mode = Some(PreviewMode::Maintenance),
                "--preview" => s.preview_mode = Some(PreviewMode::Installing),
                "--preview-done" => s.preview_mode = Some(PreviewMode::Done),
                "--preview-error" => s.preview_mode = Some(PreviewMode::Error),
                "--preview-uninstall" => s.preview_mode = Some(PreviewMode::Uninstall),
                _ => {}
            }
        }
        s
    }

    pub fn resolved_install_dir(&self) -> PathBuf {
        if let Some(ref p) = self.install_dir {
            return p.clone();
        }
        if let Ok(local) = std::env::var("LOCALAPPDATA")
            && !local.trim().is_empty()
        {
            return PathBuf::from(local).join("AudioGuard");
        }
        PathBuf::from(r"C:\Users\Public\AudioGuardApp")
    }

    pub fn resolved_ipc_dir(&self) -> PathBuf {
        self.ipc_dir.clone().unwrap_or_else(default_ipc_dir)
    }
}

pub fn set_phase(state: &Arc<Mutex<SetupSnapshot>>, phase: SetupPhase, pct: Option<u8>) {
    if let Ok(mut g) = state.lock() {
        g.advance(phase, pct, None);
    }
}

pub fn detect_installed_lifecycle(app_dir: &Path) -> InstalledLifecycle {
    let deck_exists = app_dir.join("audioguard_deck.exe").is_file();
    let version = fs::read_to_string(app_dir.join("version.txt"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| deck_exists.then(|| APP_VERSION.to_string()));
    let sys = probe_system_status(app_dir);
    InstalledLifecycle {
        is_installed: deck_exists,
        version,
        models_ready: sys.models_ready,
        eq_apo_connected: sys.eq_apo_connected,
        obs_connected: sys.obs_connected,
        deck_running: is_window_class_open("AudioGuardMicDeckWindow"),
    }
}

pub fn launch_or_wake_deck(app_dir: &Path, welcome_if_new: bool) -> bool {
    if signal_existing_window("AudioGuardMicDeckWindow", WM_WAKE_WINDOW) {
        return true;
    }
    let deck_exe = app_dir.join("audioguard_deck.exe");
    if !deck_exe.is_file() {
        return false;
    }
    let mut cmd = Command::new(&deck_exe);
    cmd.current_dir(app_dir);
    if welcome_if_new {
        if probe_system_status(app_dir).all_ready() {
            cmd.arg("--control");
        } else {
            cmd.arg("--setup");
        }
    }
    if cmd.spawn().is_err() {
        return false;
    }
    for _ in 0..30 {
        if is_window_class_open("AudioGuardMicDeckWindow") {
            let _ = signal_existing_window("AudioGuardMicDeckWindow", WM_WAKE_WINDOW);
            return true;
        }
        std::thread::sleep(Duration::from_millis(60));
    }
    true
}

fn find_adjacent_bundle_dir() -> Option<PathBuf> {
    let dir = std::env::current_exe().ok()?.parent()?.to_path_buf();
    [dir.clone(), dir.join("vst")].into_iter().find(|cand| {
        cand.join("audioguard_vst.dll").is_file()
            && cand.join("audioguard_deck.exe").is_file()
            && cand.join("install_vst.ps1").is_file()
    })
}

fn stage_install_source(
    args: &SetupArgs,
    app_dir: &Path,
    stage_dir: &Path,
    log_path: &Path,
    state: &Arc<Mutex<SetupSnapshot>>,
) -> Result<PathBuf, String> {
    let tmp_zip = app_dir.join(format!("AudioGuard-VST-{APP_VERSION}-win-x64.zip"));
    let mut delete_tmp = false;
    let src_dir = if args.msi_finish && app_dir.join("install_vst.ps1").is_file() {
        set_phase(state, SetupPhase::Installing, Some(44));
        app_dir.to_path_buf()
    } else if let Some(ref lz) = args.local_zip {
        if !lz.is_file() {
            return Err(format!("Local package not found: {}", lz.display()));
        }
        set_phase(state, SetupPhase::Extracting, Some(38));
        extract_zip_ps(lz, stage_dir)?;
        stage_dir.to_path_buf()
    } else if extract_embedded_zip(&tmp_zip)? {
        delete_tmp = true;
        set_phase(state, SetupPhase::Extracting, Some(44));
        extract_zip_ps(&tmp_zip, stage_dir)?;
        stage_dir.to_path_buf()
    } else if let Some(adj) = find_adjacent_bundle_dir() {
        set_phase(state, SetupPhase::Installing, Some(44));
        adj
    } else {
        delete_tmp = true;
        download_verified_release_zip(app_dir, &tmp_zip, log_path, state)?;
        set_phase(state, SetupPhase::Extracting, Some(58));
        extract_zip_ps(&tmp_zip, stage_dir)?;
        stage_dir.to_path_buf()
    };
    if delete_tmp {
        let _ = fs::remove_file(&tmp_zip);
    }
    Ok(src_dir)
}

pub fn run_pipeline(args: &SetupArgs, state: Arc<Mutex<SetupSnapshot>>) -> Result<(), String> {
    if let Some(pm) = args.preview_mode {
        apply_preview_mode(pm, &state);
        return Ok(());
    }
    if args.uninstall {
        execute_uninstall(args, &state)
    } else {
        execute_install(args, &state)
    }
}

fn apply_preview_mode(pm: PreviewMode, state: &Arc<Mutex<SetupSnapshot>>) {
    match pm {
        PreviewMode::Maintenance => {
            if let Ok(mut g) = state.lock() {
                *g = SetupSnapshot::maintenance(InstalledLifecycle {
                    is_installed: true,
                    version: Some(APP_VERSION.into()),
                    models_ready: true,
                    eq_apo_connected: false,
                    obs_connected: false,
                    deck_running: true,
                });
            }
        }
        PreviewMode::Installing => set_phase(state, SetupPhase::VerifyingModel, Some(64)),
        PreviewMode::Done => set_phase(state, SetupPhase::Ready, Some(100)),
        PreviewMode::Error => {
            if let Ok(mut g) = state.lock() {
                g.phase = SetupPhase::Failed;
                g.custom_subtitle = None;
                g.has_log = true;
            }
        }
        PreviewMode::Uninstall => set_phase(state, SetupPhase::Removing, Some(58)),
    }
}

fn run_install_script_with_progress(
    args: &SetupArgs,
    install_ps1: &Path,
    src_dir: &Path,
    app_dir: &Path,
    ipc_dir: &Path,
    state: &Arc<Mutex<SetupSnapshot>>,
) -> Result<(), String> {
    let prog_file = app_dir.join("install.progress");
    let _ = fs::remove_file(&prog_file);
    let vi = args.lang_override.unwrap_or_else(detect_os_lang) == Lang::Vi;
    let script =
        build_install_vst_script(args, install_ps1, src_dir, app_dir, ipc_dir, &prog_file, vi);
    let stop_poll = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (sp_c, st_c, pf_c) = (Arc::clone(&stop_poll), Arc::clone(state), prog_file.clone());
    let poller = std::thread::spawn(move || {
        while !sp_c.load(std::sync::atomic::Ordering::Relaxed) {
            if let Ok(raw) = fs::read_to_string(&pf_c)
                && let Some((pct_s, sub)) = raw.trim().split_once('|')
            {
                let pct = pct_s.trim().parse::<u8>().ok().map(|p| p.clamp(48, 91));
                let phase = if pct.unwrap_or(50) >= 84 {
                    SetupPhase::Installing
                } else {
                    SetupPhase::DownloadingModels
                };
                let sub_opt = (!sub.trim().is_empty()).then(|| sub.trim().to_string());
                if let Ok(mut g) = st_c.lock() {
                    g.advance(phase, pct, sub_opt);
                }
            }
            std::thread::sleep(Duration::from_millis(120));
        }
    });
    let ps_res = run_hidden_ps(&script);
    stop_poll.store(true, std::sync::atomic::Ordering::Relaxed);
    let _ = poller.join();
    let _ = fs::remove_file(&prog_file);
    ps_res.map(|_| ())
}

fn execute_install(args: &SetupArgs, state: &Arc<Mutex<SetupSnapshot>>) -> Result<(), String> {
    let app_dir = args.resolved_install_dir();
    let ipc_dir = args.resolved_ipc_dir();
    let log_path = app_dir.join("setup.log");
    fs::create_dir_all(&app_dir).map_err(|e| format!("Could not create install folder: {e}"))?;
    append_log(&log_path, "=== AudioGuardSetup install start ===");
    set_phase(state, SetupPhase::Preparing, None);

    let stage_dir = app_dir.join("setup_stage");
    let _ = fs::remove_dir_all(&stage_dir);
    let src_dir = stage_install_source(args, &app_dir, &stage_dir, &log_path, state)?;
    let install_ps1 = src_dir.join("install_vst.ps1");
    if !install_ps1.is_file() {
        return Err("Installer bundle is missing install_vst.ps1.".into());
    }

    let models_exist =
        probe_system_status(&app_dir).models_ready || src_dir.join("ll").join("enc.onnx").is_file();
    set_phase(
        state,
        if models_exist {
            SetupPhase::VerifyingModel
        } else {
            SetupPhase::DownloadingModels
        },
        Some(48),
    );
    if let Err(err) =
        run_install_script_with_progress(args, &install_ps1, &src_dir, &app_dir, &ipc_dir, state)
    {
        append_log(&log_path, &format!("install_vst.ps1 error: {err}"));
        return Err(err);
    }

    let installed_setup = app_dir.join("AudioGuardSetup.exe");
    if let Ok(self_exe) = std::env::current_exe()
        && self_exe != installed_setup
    {
        let tmp_self = app_dir.join("AudioGuardSetup.tmp.exe");
        if copy_pe_without_bundle(&self_exe, &tmp_self).is_ok() {
            let _ = fs::rename(&tmp_self, &installed_setup);
        } else {
            let _ = fs::copy(&self_exe, &installed_setup);
        }
    }

    set_phase(state, SetupPhase::Finishing, Some(93));
    let reg_script = build_post_install_ps(
        &app_dir,
        &app_dir.join("audioguard_deck.exe"),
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
    let _ = fs::write(app_dir.join("version.txt"), format!("{APP_VERSION}\n"));
    let _ = fs::remove_dir_all(&stage_dir);
    refresh_shell_icons();
    append_log(&log_path, "=== AudioGuardSetup install complete ===");
    if let Ok(mut g) = state.lock() {
        g.lifecycle = detect_installed_lifecycle(&app_dir);
        g.advance(SetupPhase::Ready, Some(100), None);
    }
    if !args.no_launch {
        let _ = launch_or_wake_deck(&app_dir, true);
    }
    Ok(())
}

fn execute_uninstall(args: &SetupArgs, state: &Arc<Mutex<SetupSnapshot>>) -> Result<(), String> {
    let app_dir = args.resolved_install_dir();
    let ipc_dir = args.resolved_ipc_dir();
    set_phase(state, SetupPhase::Removing, Some(30));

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
            "-RemoveObs".into(),
        ];
        if let Some(ref sm) = args.start_menu_dir {
            flags.push(format!("-StartMenuDir '{}'", ps_sq(&sm.to_string_lossy())));
        }
        if args.no_registry {
            flags.push("-SkipRegistry".into());
        }
        set_phase(state, SetupPhase::Removing, Some(62));
        let in_prog = |p: &Path| {
            p.to_string_lossy()
                .to_ascii_lowercase()
                .starts_with(r"c:\program files")
        };
        let needs_admin = (args
            .eq_apo_dir
            .join("VSTPlugins")
            .join("audioguard_vst.dll")
            .is_file()
            && in_prog(&args.eq_apo_dir))
            || (args.obs_vst_dir.join("audioguard_vst.dll").is_file()
                && in_prog(&args.obs_vst_dir));
        let inner = format!(
            "& '{}' {}",
            ps_sq(&uninst_ps1.to_string_lossy()),
            flags.join(" ")
        );
        let _ = run_hidden_ps(&wrap_maybe_elevated(&inner, needs_admin));
    }

    set_phase(state, SetupPhase::CleaningShortcuts, Some(84));
    run_uninstall_cleanup(args, &app_dir);
    set_phase(state, SetupPhase::Removed, Some(100));
    Ok(())
}
