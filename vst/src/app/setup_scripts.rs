//! Hidden PowerShell runner, GitHub Release downloader, and post-install/uninstall scripts.

#![forbid(unsafe_code)]

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::setup_core::{APP_VERSION, REPO_SLUG, SetupArgs, set_phase};
use super::setup_crypto::{encode_ps_utf16le_base64, hex_encode, sha256_file};
use crate::ui::state::{SetupPhase, SetupSnapshot};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub fn ps_sq(s: &str) -> String {
    s.replace('\'', "''")
}

pub fn append_log(path: &Path, line: &str) {
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(f, "{line}");
    }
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

pub fn extract_zip_ps(zip_path: &Path, dst_dir: &Path) -> Result<(), String> {
    let ps = format!(
        "New-Item -ItemType Directory -Force -Path '{}' | Out-Null\n\
         Expand-Archive -LiteralPath '{}' -DestinationPath '{}' -Force",
        ps_sq(&dst_dir.to_string_lossy()),
        ps_sq(&zip_path.to_string_lossy()),
        ps_sq(&dst_dir.to_string_lossy()),
    );
    run_hidden_ps(&ps).map(|_| ())
}

pub fn wrap_maybe_elevated(inner: &str, needs_admin: bool) -> String {
    if !needs_admin {
        return inner.to_string();
    }
    let b64 = encode_ps_utf16le_base64(inner);
    format!(
        "$a = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)\n\
         if ($a) {{ {inner} }} else {{\n\
           $p = Start-Process -FilePath 'powershell.exe' -Verb RunAs -Wait -PassThru -WindowStyle Hidden -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-EncodedCommand','{b64}')\n\
           if ($p.ExitCode -ne 0) {{ exit $p.ExitCode }}\n\
         }}"
    )
}

pub fn download_verified_release_zip(
    app_dir: &Path,
    dst_zip: &Path,
    log_path: &Path,
    state: &Arc<Mutex<SetupSnapshot>>,
) -> Result<(), String> {
    let asset = format!("AudioGuard-VST-{APP_VERSION}-win-x64.zip");
    let base_url = format!("https://github.com/{REPO_SLUG}/releases/download/v{APP_VERSION}");
    let (zip_url, sha_url) = (
        format!("{base_url}/{asset}"),
        format!("{base_url}/SHA256SUMS.txt"),
    );
    let (tmp_dl, sha_path, prog_path) = (
        app_dir.join(format!("{asset}.download")),
        app_dir.join("SHA256SUMS.txt.tmp"),
        app_dir.join("setup.progress"),
    );
    let _ = fs::remove_file(&prog_path);
    set_phase(state, SetupPhase::Downloading, Some(14));

    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (stop_c, st_c, p_c) = (Arc::clone(&stop), Arc::clone(state), prog_path.clone());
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

pub fn build_post_install_ps(
    app_dir: &Path,
    deck_exe: &Path,
    setup_exe: &Path,
    register_arp: bool,
    desktop_shortcut: bool,
    add_path: bool,
) -> String {
    let mut parts = Vec::new();
    let (app_s, deck_s, setup_s) = (
        ps_sq(&app_dir.to_string_lossy()),
        ps_sq(&deck_exe.to_string_lossy()),
        ps_sq(&setup_exe.to_string_lossy()),
    );
    if add_path {
        parts.push(format!(
            "$p = [Environment]::GetEnvironmentVariable('Path', 'User')\n\
             if ($p -notlike '*{app_s}*') {{\n\
               $n = if ([string]::IsNullOrWhiteSpace($p)) {{ '{app_s}' }} else {{ \"$p;{app_s}\" }}\n\
               [Environment]::SetEnvironmentVariable('Path', $n, 'User')\n}}"
        ));
    }
    if desktop_shortcut {
        parts.push(format!(
            "$d = [Environment]::GetFolderPath('Desktop')\n\
             if (-not [string]::IsNullOrWhiteSpace($d) -and (Test-Path $d)) {{\n\
               $ws = New-Object -ComObject WScript.Shell\n\
               $sc = $ws.CreateShortcut((Join-Path $d 'AudioGuard.lnk'))\n\
               $sc.TargetPath = '{deck_s}'; $sc.WorkingDirectory = '{app_s}'; $sc.IconLocation = '{deck_s},0'\n\
               $sc.Description = 'AudioGuard Real-Time Microphone Denoiser'; $sc.Save()\n}}"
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
             Set-ItemProperty -Path $k -Name 'EstimatedSize' -Type DWord -Value 185000\n\
             Set-ItemProperty -Path $k -Name 'NoModify' -Type DWord -Value 1\n\
             Set-ItemProperty -Path $k -Name 'NoRepair' -Type DWord -Value 1"
        ));
    }
    parts.join("\n")
}

pub fn build_install_vst_script(
    args: &SetupArgs,
    install_ps1: &Path,
    src_dir: &Path,
    app_dir: &Path,
    ipc_dir: &Path,
    progress_file: &Path,
    vi: bool,
) -> String {
    let mut flags = vec![
        format!("-SourceDir '{}'", ps_sq(&src_dir.to_string_lossy())),
        format!("-EqApoDir '{}'", ps_sq(&args.eq_apo_dir.to_string_lossy())),
        format!(
            "-ObsVstDir '{}'",
            ps_sq(&args.obs_vst_dir.to_string_lossy())
        ),
        format!("-AppInstallDir '{}'", ps_sq(&app_dir.to_string_lossy())),
        format!("-IpcDir '{}'", ps_sq(&ipc_dir.to_string_lossy())),
        format!(
            "-ProgressFile '{}'",
            ps_sq(&progress_file.to_string_lossy())
        ),
        format!("-Lang '{}'", if vi { "vi" } else { "en" }),
        "-NoLaunch".into(),
    ];
    if let Some(ref sm) = args.start_menu_dir {
        flags.push(format!("-StartMenuDir '{}'", ps_sq(&sm.to_string_lossy())));
    }
    if args.install_obs {
        flags.push("-InstallObs".into());
    }
    if args.obs_only {
        flags.push("-ObsOnly".into());
    }
    if args.no_autostart {
        flags.push("-NoAutostart".into());
    }
    if args.no_registry {
        flags.push("-SkipRegistry".into());
    }
    if args.skip_model_download {
        flags.push("-SkipModelDownload".into());
    }
    let in_prog = |p: &Path| {
        p.to_string_lossy()
            .to_ascii_lowercase()
            .starts_with(r"c:\program files")
    };
    let needs_admin = (!args.obs_only && args.eq_apo_dir.is_dir() && in_prog(&args.eq_apo_dir))
        || ((args.install_obs || args.obs_only) && in_prog(&args.obs_vst_dir));
    let inner = format!(
        "& '{}' {}\nif ($LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}",
        ps_sq(&install_ps1.to_string_lossy()),
        flags.join(" ")
    );
    wrap_maybe_elevated(&inner, needs_admin)
}

pub fn run_uninstall_cleanup(args: &SetupArgs, app_dir: &Path) {
    let mut cleanup = Vec::new();
    if !args.no_path {
        let app_s = ps_sq(&app_dir.to_string_lossy());
        cleanup.push(format!(
            "$p = [Environment]::GetEnvironmentVariable('Path', 'User')\n\
             if (-not [string]::IsNullOrWhiteSpace($p)) {{\n\
               $keep = $p -split ';' | Where-Object {{ $_ -and ($_.TrimEnd('\\') -ine '{app_s}'.TrimEnd('\\')) }}\n\
               [Environment]::SetEnvironmentVariable('Path', ($keep -join ';'), 'User')\n}}"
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
        && self_exe.starts_with(app_dir)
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
        let _ = fs::remove_dir_all(app_dir);
    }
}
