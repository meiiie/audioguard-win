//! Pure deterministic state machine for AudioGuard Setup (`AudioGuardSetup.exe`).

use super::color::ThemePref;
use super::i18n::{Lang, setup_strings};
use super::physics::{RipplePool, SPRING_ORGANIC, SPRING_SMOOTH, Spring};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetupPhase {
    Preparing,
    Downloading,
    Extracting,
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
}

impl Default for SetupSnapshot {
    fn default() -> Self {
        Self {
            phase: SetupPhase::Preparing,
            custom_subtitle: None,
            target_pct: None,
            has_log: false,
        }
    }
}

impl SetupSnapshot {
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

    pub const fn is_finished(&self) -> bool {
        matches!(self.phase, SetupPhase::Ready | SetupPhase::Removed)
    }

    pub const fn is_failed(&self) -> bool {
        matches!(self.phase, SetupPhase::Failed)
    }

    pub fn localized_title(&self, lang: Lang) -> &'static str {
        let s = setup_strings(lang);
        match self.phase {
            SetupPhase::Preparing => s.preparing,
            SetupPhase::Downloading => s.downloading,
            SetupPhase::Extracting => s.extracting,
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

    pub fn localized_subtitle(&self, lang: Lang) -> &str {
        if let Some(ref c) = self.custom_subtitle {
            return c.as_str();
        }
        let s = setup_strings(lang);
        match self.phase {
            SetupPhase::Extracting => s.extracting_verified,
            SetupPhase::VerifyingModel => s.verifying_checksums,
            SetupPhase::Ready => s.ready_sub,
            SetupPhase::Removing => s.restoring_audio,
            SetupPhase::Removed => s.removed_sub,
            SetupPhase::Failed => s.preview_err_sub,
            _ => "",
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
        }
        self.theme_blend.step(dt, SPRING_SMOOTH, reduced_motion);
        self.progress_spring
            .step(dt, SPRING_ORGANIC, reduced_motion);
        self.ripples.step(dt, reduced_motion);
        if !reduced_motion && !snap.is_finished() && !snap.is_failed() {
            self.orb_phase = (self.orb_phase + dt * 1.35) % (std::f32::consts::TAU * 8.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_snapshot_enforces_monotonic_progress_and_bilingual_copy() {
        let mut s = SetupSnapshot::default();
        s.advance(SetupPhase::Downloading, Some(48), None);
        s.advance(SetupPhase::Extracting, Some(18), None);
        assert_eq!(s.target_pct, Some(48));
        assert_eq!(s.localized_title(Lang::Vi), "Đang giải nén gói cài đặt");
        assert_eq!(s.localized_title(Lang::En), "Extracting AudioGuard");
    }
}
