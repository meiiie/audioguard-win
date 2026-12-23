//! Pure deterministic lifecycle state machine for AudioGuard Setup (`AudioGuardSetup.exe`).

use super::color::ThemePref;
use super::i18n::{Lang, setup_strings};
use super::physics::{RipplePool, SPRING_ORGANIC, SPRING_SMOOTH, Spring};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SystemStatus {
    pub models_ready: bool,
    pub eq_apo_installed: bool,
    pub eq_apo_mic_hooked: bool,
    pub eq_apo_connected: bool,
    pub obs_connected: bool,
}

impl SystemStatus {
    pub const fn filter_connected(self) -> bool {
        (self.eq_apo_connected && self.eq_apo_mic_hooked) || self.obs_connected
    }

    pub const fn all_ready(self) -> bool {
        self.models_ready && self.filter_connected()
    }
}

pub fn att_index(att_db: f32) -> usize {
    if att_db > 50.0 {
        0
    } else if att_db > 15.0 {
        1
    } else {
        2
    }
}

pub fn peak_to_norm(peak: f32) -> f32 {
    if !peak.is_finite() || peak <= 1e-5 {
        return 0.0;
    }
    let db = 20.0 * peak.log10();
    ((db + 54.0) / 50.0).clamp(0.0, 1.0)
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InstalledLifecycle {
    pub is_installed: bool,
    pub version: Option<String>,
    pub models_ready: bool,
    pub eq_apo_connected: bool,
    pub obs_connected: bool,
    pub deck_running: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetupPhase {
    Maintenance,
    Preparing,
    Downloading,
    Extracting,
    DownloadingModels,
    VerifyingModel,
    Installing,
    Finishing,
    Ready,
    Removing,
    CleaningShortcuts,
    Removed,
    Failed,
}

#[derive(Debug, Clone)]
pub struct SetupSnapshot {
    pub phase: SetupPhase,
    pub custom_subtitle: Option<String>,
    pub target_pct: Option<u8>,
    pub has_log: bool,
    pub lifecycle: InstalledLifecycle,
}

impl Default for SetupSnapshot {
    fn default() -> Self {
        Self {
            phase: SetupPhase::Preparing,
            custom_subtitle: None,
            target_pct: None,
            has_log: false,
            lifecycle: InstalledLifecycle::default(),
        }
    }
}

impl SetupSnapshot {
    pub fn maintenance(lifecycle: InstalledLifecycle) -> Self {
        Self {
            phase: SetupPhase::Maintenance,
            custom_subtitle: None,
            target_pct: Some(100),
            has_log: false,
            lifecycle,
        }
    }

    /// Reset monotonic progress cleanly when starting a Repair, Retry, or Uninstall from Maintenance/Failed.
    pub fn begin_action(&mut self, phase: SetupPhase) {
        self.phase = phase;
        self.custom_subtitle = None;
        self.target_pct = None;
    }

    /// Enforce monotonic progress percentage during active installation/removal.
    pub fn advance(&mut self, phase: SetupPhase, pct: Option<u8>, custom_sub: Option<String>) {
        self.phase = phase;
        self.custom_subtitle = custom_sub;
        if let Some(p) = pct {
            let p = p.min(100);
            self.target_pct = Some(match self.target_pct {
                Some(prev) if prev > p => prev,
                _ => p,
            });
        }
    }

    pub fn fail(&mut self, err_msg: String, has_log: bool) {
        self.phase = SetupPhase::Failed;
        self.custom_subtitle = Some(err_msg);
        self.has_log = has_log;
    }

    pub const fn is_maintenance(&self) -> bool {
        matches!(self.phase, SetupPhase::Maintenance)
    }

    pub const fn is_finished(&self) -> bool {
        matches!(self.phase, SetupPhase::Ready | SetupPhase::Removed)
    }

    pub const fn is_ready(&self) -> bool {
        matches!(self.phase, SetupPhase::Ready)
    }

    pub const fn is_failed(&self) -> bool {
        matches!(self.phase, SetupPhase::Failed)
    }

    pub const fn is_busy(&self) -> bool {
        !self.is_maintenance() && !self.is_finished() && !self.is_failed()
    }

    pub fn localized_title(&self, lang: Lang) -> &'static str {
        let s = setup_strings(lang);
        match self.phase {
            SetupPhase::Maintenance => s.maint_title,
            SetupPhase::Preparing => s.preparing,
            SetupPhase::Downloading => s.downloading,
            SetupPhase::Extracting => s.extracting,
            SetupPhase::DownloadingModels => s.downloading_models,
            SetupPhase::VerifyingModel => s.verifying_model,
            SetupPhase::Installing => s.installing,
            SetupPhase::Finishing => s.finishing,
            SetupPhase::Ready => s.ready_title,
            SetupPhase::Removing => s.removing_title,
            SetupPhase::CleaningShortcuts => s.cleaning_shortcuts,
            SetupPhase::Removed => s.removed_title,
            SetupPhase::Failed => s.failed_title,
        }
    }

    pub fn localized_subtitle(&self, lang: Lang) -> String {
        if let Some(ref c) = self.custom_subtitle {
            return c.clone();
        }
        let s = setup_strings(lang);
        match self.phase {
            SetupPhase::Maintenance => self.maintenance_summary(lang),
            SetupPhase::Extracting => s.extracting_verified.into(),
            SetupPhase::DownloadingModels => s.downloading_models_sub.into(),
            SetupPhase::VerifyingModel => s.verifying_checksums.into(),
            SetupPhase::Ready => s.ready_sub.into(),
            SetupPhase::Removing => s.restoring_audio.into(),
            SetupPhase::Removed => s.removed_sub.into(),
            SetupPhase::Failed => s.preview_err_sub.into(),
            _ => String::new(),
        }
    }

    fn maintenance_summary(&self, lang: Lang) -> String {
        let ver = self.lifecycle.version.as_deref().unwrap_or("0.1.0");
        let vi = lang == Lang::Vi;
        let model_part = if self.lifecycle.models_ready {
            if vi {
                "Mô hình sẵn sàng"
            } else {
                "Models ready"
            }
        } else if vi {
            "Chưa tải mô hình lọc ồn"
        } else {
            "Models not installed yet"
        };
        let state_part = if self.lifecycle.deck_running {
            if vi {
                "Đang chạy nền"
            } else {
                "Running in tray"
            }
        } else if self.lifecycle.eq_apo_connected {
            if vi {
                "Đã nối micro hệ thống"
            } else {
                "System mic connected"
            }
        } else if self.lifecycle.obs_connected {
            if vi { "Đã nối OBS" } else { "OBS ready" }
        } else if vi {
            "Sẵn sàng mở hoặc cập nhật"
        } else {
            "Ready to open or repair"
        };
        if vi {
            format!("Phiên bản {ver} · {model_part} · {state_part}")
        } else {
            format!("Version {ver} · {model_part} · {state_part}")
        }
    }
}

pub struct SetupMotion {
    pub lang: Lang,
    pub theme_pref: ThemePref,
    pub os_light: bool,
    pub theme_blend: Spring,
    pub progress_spring: Spring,
    pub orb_phase: f32,
    pub sweep_t: f32,
    pub ripples: RipplePool,
}

impl SetupMotion {
    pub fn new(lang: Lang, theme_pref: ThemePref, os_light: bool, initial_pct: f32) -> Self {
        let light_t = if theme_pref.resolve_is_light(os_light) {
            1.0
        } else {
            0.0
        };
        Self {
            lang,
            theme_pref,
            os_light,
            theme_blend: Spring::settled(light_t),
            progress_spring: Spring::settled(initial_pct),
            orb_phase: 0.72,
            sweep_t: 0.0,
            ripples: RipplePool::default(),
        }
    }

    pub fn is_light(&self) -> bool {
        self.theme_pref.resolve_is_light(self.os_light)
    }

    pub fn toggle_theme(&mut self) {
        self.theme_pref = self.theme_pref.toggle_from(self.os_light);
        self.theme_blend
            .set_target(if self.is_light() { 1.0 } else { 0.0 });
    }

    pub fn step(&mut self, dt: f32, snap: &SetupSnapshot, reduced_motion: bool) {
        if let Some(pct) = snap.target_pct {
            self.progress_spring.set_target(f32::from(pct));
        } else {
            self.progress_spring.set_target(0.0);
        }
        self.theme_blend.step(dt, SPRING_SMOOTH, reduced_motion);
        self.progress_spring
            .step(dt, SPRING_ORGANIC, reduced_motion);
        self.ripples.step(dt, reduced_motion);
        if !reduced_motion {
            if snap.is_busy() {
                self.sweep_t = (self.sweep_t + dt * 0.85).fract();
            }
            if !snap.is_finished() && !snap.is_failed() {
                let speed = if snap.is_maintenance() { 0.65 } else { 1.35 };
                self.orb_phase = (self.orb_phase + dt * speed) % (std::f32::consts::TAU * 8.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_snapshot_enforces_monotonic_progress_and_maintenance_lifecycle() {
        let mut s = SetupSnapshot::default();
        s.advance(SetupPhase::Downloading, Some(48), None);
        s.advance(SetupPhase::Extracting, Some(18), None);
        assert_eq!(s.target_pct, Some(48));
        assert_eq!(s.localized_title(Lang::Vi), "Đang giải nén gói cài đặt");
        assert_eq!(s.localized_title(Lang::En), "Extracting AudioGuard");

        let m = SetupSnapshot::maintenance(InstalledLifecycle {
            is_installed: true,
            version: Some("0.1.0".into()),
            models_ready: true,
            eq_apo_connected: false,
            obs_connected: false,
            deck_running: true,
        });
        assert!(m.is_maintenance());
        assert!(!m.is_busy());
        assert!(m.localized_subtitle(Lang::Vi).contains("Đang chạy nền"));
        assert!(m.localized_subtitle(Lang::En).contains("Running in tray"));

        let mut r = m;
        r.begin_action(SetupPhase::Preparing);
        assert!(r.is_busy());
        assert_eq!(r.target_pct, None);
    }
}
