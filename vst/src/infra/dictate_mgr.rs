//! Lifecycle manager for Bài 18 Voice-to-Keyboard Dictation (`audioguard.exe dictate`).

#![forbid(unsafe_code)]

use std::fs::{self, File};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::Duration;

use super::model_paths::current_module_dir;
use crate::domain::AppPrefs;
use crate::ui::settings_state::DictateUiState;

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
                Ok(Some(_)) | Err(_) => self.child = None,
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
        let log_path = self.app_dir.join("dictate.log");
        let stderr_cfg = File::create(&log_path)
            .map(Stdio::from)
            .unwrap_or_else(|_| Stdio::null());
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
            .stderr(stderr_cfg)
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
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("spawn {}: {e}", bundle.exe.display()))?;
        // Briefly verify the dictation daemon did not immediately crash on startup.
        for _ in 0..8 {
            thread::sleep(Duration::from_millis(35));
            if let Ok(Some(status)) = child.try_wait() {
                let err_line = fs::read_to_string(&log_path)
                    .ok()
                    .and_then(|s| {
                        s.lines()
                            .find(|l| !l.trim().is_empty())
                            .map(|l| l.trim().to_string())
                    })
                    .unwrap_or_else(|| format!("exit {status}"));
                return Err(err_line);
            }
        }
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

    pub fn toggle_with_toast(
        &mut self,
        prefs: &AppPrefs,
        vi: bool,
    ) -> (DictateUiState, bool, String, f32) {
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
                if e == "missing_bundle" {
                    if vi {
                        "Chưa tìm thấy gói Gõ giọng nói (audioguard.exe + assets/vi).".into()
                    } else {
                        "Dictation bundle (audioguard.exe + assets/vi) not found.".into()
                    }
                } else if vi {
                    format!("Không bật được Gõ F8: {e}")
                } else {
                    format!("Failed to start F8 dictation: {e}")
                },
                8.0,
            ),
        }
    }
}

impl Drop for DictateManager {
    fn drop(&mut self) {
        self.stop();
    }
}
