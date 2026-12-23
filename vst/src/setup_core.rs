//! Installer & uninstaller pipeline orchestration decoupled from Win32 GUI rendering.

#![forbid(unsafe_code)]

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::setup_crypto::{
    copy_pe_without_bundle, encode_ps_utf16le_base64, extract_embedded_zip, hex_encode, sha256_file,
};
use crate::ui::color::ThemePref;
use crate::ui::i18n::Lang;
use crate::ui::state::{InstalledLifecycle, SetupPhase, SetupSnapshot};
use crate::win_platform::{
    WM_WAKE_WINDOW, is_window_class_open, probe_system_status, refresh_shell_icons,
    signal_existing_window,
};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
pub const APP_VERSION: &str = "0.1.0";
pub const REPO_SLUG: &str = "meiiie/audioguard-win";

pub fn ps_sq(s: &str) -> String {
    s.replace('\'', "''")
}

pub fn run_hidden_ps(script: &str) -> Result<String, String> {
    let encoded = encode_ps_utf16le_base64(&format!("$ErrorActionPreference='Stop'\n{script}"));
    let out = Command::new("powershell.exe")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-EncodedCommand",
            &encoded,
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| format!("Could not launch PowerShell: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    if out.status.success() {
        Ok(stdout)
    } else if !stderr.is_empty() {
        Err(stderr)
    } else if !stdout.is_empty() {
        Err(stdout)
    } else {
        Err(format!("PowerShell exited with {}", out.status))
    }
}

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
        if let Some(ref p) = self.ipc_dir {
            return p.clone();
        }
        crate::ipc::default_ipc_dir()
    }
}

/// Inspects real installed filesystem, model, filter, and running-process lifecycle state.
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

/// Reliably wakes an existing AudioGuard window (even hidden in tray) or spawns a fresh one.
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
        cmd.arg("--welcome");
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

fn append_log(path: &Path, line: &str) {
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(f, "{line}");
    }
}

fn set_phase(state: &Arc<Mutex<SetupSnapshot>>, phase: SetupPhase, pct: Option<u8>) {
    if let Ok(mut g) = state.lock() {
        g.advance(phase, pct, None);
    }
}

fn find_adjacent_bundle_dir() -> Option<PathBuf> {
    let dir = std::env::current_exe().ok()?.parent()?.to_path_buf();
    [dir.clone(), dir.join("vst")].into_iter().find(|cand| {
        cand.join("audioguard_vst.dll").is_file()
            && cand.join("audioguard_deck.exe").is_file()
            && cand.join("install_vst.ps1").is_file()
    })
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

fn download_verified_release_zip(
    app_dir: &Path,
    dst_zip: &Path,
    log_path: &Path,
    state: &Arc<Mutex<SetupSnapshot>>,
) -> Result<(), String> {
    let asset = format!("AudioGuard-VST-{APP_VERSION}-win-x64.zip");
    let base_url = format!("https://github.com/{REPO_SLUG}/releases/download/v{APP_VERSION}");
    let zip_url = format!("{base_url}/{asset}");
    let sha_url = format!("{base_url}/SHA256SUMS.txt");
    let tmp_dl = app_dir.join(format!("{asset}.download"));
    let sha_path = app_dir.join("SHA256SUMS.txt.tmp");
    let prog_path = app_dir.join("setup.progress");
    let _ = fs::remove_file(&prog_path);

    set_phase(state, SetupPhase::Downloading, Some(14));
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_c = Arc::clone(&stop);
    let st_c = Arc::clone(state);
    let p_c = prog_path.clone();
    let poller = std::thread::spawn(move || {
        while !stop_c.load(std::sync::atomic::Ordering::Relaxed) {
            if let Ok(raw) = fs::read_to_string(&p_c)
                && let Ok(pct) = raw.trim().parse::<u8>()
            {
                let mapped = 14 + (u16::from(pct.min(100)) * 40 / 100) as u8;
                set_phase(&st_c, SetupPhase::Downloading, Some(mapped));
            }
            std::thread::sleep(Duration::from_millis(90));
        }
    });

    let dl_ps = format!(
        "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12\n\
         Invoke-WebRequest -Uri '{}' -OutFile '{}' -UseBasicParsing -TimeoutSec 30\n\
         $req = [System.Net.HttpWebRequest]::Create('{}')\n\
         $req.UserAgent = 'AudioGuardSetup/{APP_VERSION}'\n\
         $resp = $req.GetResponse(); $total = $resp.ContentLength\n\
         $in = $resp.GetResponseStream(); $out = [System.IO.File]::Create('{}')\n\
         $buf = New-Object byte[] 65536; $read = 0L; $last = -1\n\
         try {{\n\
           while (($n = $in.Read($buf, 0, $buf.Length)) -gt 0) {{\n\
             $out.Write($buf, 0, $n); $read += $n\n\
             if ($total -gt 0) {{ $p = [int](($read * 100L) / $total); if ($p -ne $last) {{ $last = $p; [System.IO.File]::WriteAllText('{}', \"$p\") }} }}\n\
           }}\n\
         }} finally {{ $out.Dispose(); $in.Dispose(); $resp.Dispose() }}",
        ps_sq(&sha_url),
        ps_sq(&sha_path.to_string_lossy()),
        ps_sq(&zip_url),
        ps_sq(&tmp_dl.to_string_lossy()),
        ps_sq(&prog_path.to_string_lossy()),
    );
    let res = run_hidden_ps(&dl_ps);
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let _ = poller.join();
    let _ = fs::remove_file(&prog_path);
    if let Err(err) = res {
        append_log(log_path, &format!("download failed: {err}"));
        let _ = fs::remove_file(&tmp_dl);
        let _ = fs::remove_file(&sha_path);
        return Err("Could not reach GitHub Releases. Check your network connection.".into());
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
            (name.eq_ignore_ascii_case(&asset) && hash.len() == 64)
                .then(|| hash.to_ascii_lowercase())
        })
        .ok_or_else(|| "Checksum entry missing in SHA256SUMS.txt.".to_string())?;

    if hex_encode(&sha256_file(&tmp_dl)?) != expected {
        let _ = fs::remove_file(&tmp_dl);
        return Err("Downloaded archive failed SHA-256 verification.".into());
    }
    let _ = fs::remove_file(dst_zip);
    fs::rename(&tmp_dl, dst_zip).map_err(|e| format!("Could not stage archive: {e}"))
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
            "$p = [Environment]::GetEnvironmentVariable('Path', 'User')\n\
             if ($p -notlike '*{app_s}*') {{\n\
               $n = if ([string]::IsNullOrWhiteSpace($p)) {{ '{app_s}' }} else {{ \"$p;{app_s}\" }}\n\
               [Environment]::SetEnvironmentVariable('Path', $n, 'User')\n\
             }}"
        ));
    }
    if desktop_shortcut {
        parts.push(format!(
            "$d = [Environment]::GetFolderPath('Desktop')\n\
             if (-not [string]::IsNullOrWhiteSpace($d) -and (Test-Path $d)) {{\n\
               $ws = New-Object -ComObject WScript.Shell\n\
               $sc = $ws.CreateShortcut((Join-Path $d 'AudioGuard.lnk'))\n\
               $sc.TargetPath = '{deck_s}'; $sc.WorkingDirectory = '{app_s}'; $sc.IconLocation = '{deck_s},0'\n\
               $sc.Description = 'AudioGuard Real-Time Microphone Denoiser'; $sc.Save()\n\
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

pub fn run_pipeline(args: &SetupArgs, state: Arc<Mutex<SetupSnapshot>>) -> Result<(), String> {
    if let Some(pm) = args.preview_mode {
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
            PreviewMode::Installing => set_phase(&state, SetupPhase::VerifyingModel, Some(64)),
            PreviewMode::Done => set_phase(&state, SetupPhase::Ready, Some(100)),
            PreviewMode::Error => {
                if let Ok(mut g) = state.lock() {
                    g.phase = SetupPhase::Failed;
                    g.custom_subtitle = None;
                    g.has_log = true;
                }
            }
            PreviewMode::Uninstall => set_phase(&state, SetupPhase::Removing, Some(58)),
        }
        return Ok(());
    }
    if args.uninstall {
        execute_uninstall(args, &state)
    } else {
        execute_install(args, &state)
    }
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
    let tmp_zip = app_dir.join(format!("AudioGuard-VST-{APP_VERSION}-win-x64.zip"));
    let mut delete_tmp = false;

    let src_dir = if args.msi_finish && app_dir.join("install_vst.ps1").is_file() {
        set_phase(state, SetupPhase::Installing, Some(44));
        app_dir.clone()
    } else if let Some(ref lz) = args.local_zip {
        if !lz.is_file() {
            return Err(format!("Local package not found: {}", lz.display()));
        }
        set_phase(state, SetupPhase::Extracting, Some(38));
        extract_zip_ps(lz, &stage_dir)?;
        stage_dir.clone()
    } else if extract_embedded_zip(&tmp_zip)? {
        delete_tmp = true;
        set_phase(state, SetupPhase::Extracting, Some(44));
        extract_zip_ps(&tmp_zip, &stage_dir)?;
        stage_dir.clone()
    } else if let Some(adj) = find_adjacent_bundle_dir() {
        set_phase(state, SetupPhase::Installing, Some(44));
        adj
    } else {
        delete_tmp = true;
        download_verified_release_zip(&app_dir, &tmp_zip, &log_path, state)?;
        set_phase(state, SetupPhase::Extracting, Some(58));
        extract_zip_ps(&tmp_zip, &stage_dir)?;
        stage_dir.clone()
    };
    if delete_tmp {
        let _ = fs::remove_file(&tmp_zip);
    }

    let install_ps1 = src_dir.join("install_vst.ps1");
    if !install_ps1.is_file() {
        return Err("Installer bundle is missing install_vst.ps1.".into());
    }

    let models_exist =
        probe_system_status(&app_dir).models_ready || src_dir.join("ll").join("enc.onnx").is_file();
    if models_exist {
        set_phase(state, SetupPhase::VerifyingModel, Some(68));
    } else {
        set_phase(state, SetupPhase::DownloadingModels, Some(68));
    }
    let mut ps_flags = vec![
        format!("-SourceDir '{}'", ps_sq(&src_dir.to_string_lossy())),
        format!("-EqApoDir '{}'", ps_sq(&args.eq_apo_dir.to_string_lossy())),
        format!(
            "-ObsVstDir '{}'",
            ps_sq(&args.obs_vst_dir.to_string_lossy())
        ),
        format!("-AppInstallDir '{}'", ps_sq(&app_dir.to_string_lossy())),
        format!("-IpcDir '{}'", ps_sq(&ipc_dir.to_string_lossy())),
        "-NoLaunch".into(),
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

    let needs_admin = (!args.obs_only
        && args.eq_apo_dir.is_dir()
        && args
            .eq_apo_dir
            .to_string_lossy()
            .to_ascii_lowercase()
            .starts_with(r"c:\program files"))
        || ((args.install_obs || args.obs_only)
            && args
                .obs_vst_dir
                .to_string_lossy()
                .to_ascii_lowercase()
                .starts_with(r"c:\program files"));

    let inner = format!(
        "& '{}' {}\nif ($LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}",
        ps_sq(&install_ps1.to_string_lossy()),
        ps_flags.join(" ")
    );
    let script = if needs_admin {
        let b64 = encode_ps_utf16le_base64(&inner);
        format!(
            "$a = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)\n\
             if ($a) {{ {inner} }} else {{\n\
               $p = Start-Process -FilePath 'powershell.exe' -Verb RunAs -Wait -PassThru -WindowStyle Hidden -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-EncodedCommand','{b64}')\n\
               if ($p.ExitCode -ne 0) {{ exit $p.ExitCode }}\n\
             }}"
        )
    } else {
        inner
    };

    set_phase(state, SetupPhase::Installing, Some(82));
    if let Err(err) = run_hidden_ps(&script) {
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
        let inner = format!(
            "& '{}' {}",
            ps_sq(&uninst_ps1.to_string_lossy()),
            flags.join(" ")
        );
        let needs_admin = (args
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
        let script = if needs_admin {
            let b64 = encode_ps_utf16le_base64(&inner);
            format!(
                "$a = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)\n\
                 if ($a) {{ {inner} }} else {{ Start-Process -FilePath 'powershell.exe' -Verb RunAs -Wait -PassThru -WindowStyle Hidden -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-EncodedCommand','{b64}') }}"
            )
        } else {
            inner
        };
        let _ = run_hidden_ps(&script);
    }

    set_phase(state, SetupPhase::CleaningShortcuts, Some(84));
    let mut cleanup = Vec::new();
    if !args.no_path {
        let app_s = ps_sq(&app_dir.to_string_lossy());
        cleanup.push(format!(
            "$p = [Environment]::GetEnvironmentVariable('Path', 'User')\n\
             if (-not [string]::IsNullOrWhiteSpace($p)) {{\n\
               $keep = $p -split ';' | Where-Object {{ $_ -and ($_.TrimEnd('\\') -ine '{app_s}'.TrimEnd('\\')) }}\n\
               [Environment]::SetEnvironmentVariable('Path', ($keep -join ';'), 'User')\n\
             }}"
        ));
    }
    if !args.no_desktop_shortcut {
        cleanup.push(
            "$d = Join-Path ([Environment]::GetFolderPath('Desktop')) 'AudioGuard.lnk'\n\
             if (Test-Path -LiteralPath $d) { Remove-Item -LiteralPath $d -Force }"
                .into(),
        );
    }
    if !args.no_registry {
        cleanup.push(
            "$k = 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\AudioGuard'\n\
             if (Test-Path $k) { Remove-Item -Path $k -Recurse -Force }"
                .into(),
        );
    }
    if !cleanup.is_empty() {
        let _ = run_hidden_ps(&cleanup.join("\n"));
    }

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

    set_phase(state, SetupPhase::Removed, Some(100));
    Ok(())
}
