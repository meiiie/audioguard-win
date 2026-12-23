//! Pure deterministic finite-state machines for AudioGuard Desktop (`DeckModel`) and
//! AudioGuard Setup (`SetupModel`).
//!
//! Zero Win32, zero filesystem, zero wall-clock reads: callers feed explicit `DeckEvent`s
//! and fixed `dt` ticks, and receive explicit `Vec<DeckEffect>` side effects to execute.

use crate::ipc::LiveControlState;

use super::color::{Palette, ThemePref};
use super::i18n::{Lang, setup_strings};
use super::physics::{
    EnvelopeFollower, RipplePool, SPRING_ORGANIC, SPRING_POINTER, SPRING_SMOOTH, SPRING_SNAPPY,
    Spring,
};
use super::wave::SiriWaveState;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum View {
    Welcome,
    Setup,
    Control,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BtnId {
    // Global header toggles
    ToggleLang,
    ToggleTheme,
    // Welcome
    WelcomeStart,
    WelcomeSkip,
    DotWelcome,
    DotSetup,
    // Setup checklist
    SetupBack,
    SetupRowModels,
    SetupRowDriver,
    SetupRowPlugin,
    SetupDone,
    // Control surface
    OpenSetup,
    ToggleFilter,
    ToggleMute,
    HideTray,
    ModeSpeech,
    ModeUniv,
    ModeSing,
    AttMax,
    AttNat,
    AttLight,
    Quit,
}

pub const WELCOME_TAB_ORDER: &[BtnId] = &[
    BtnId::ToggleLang,
    BtnId::ToggleTheme,
    BtnId::WelcomeStart,
    BtnId::WelcomeSkip,
    BtnId::DotWelcome,
    BtnId::DotSetup,
];

pub const SETUP_TAB_ORDER: &[BtnId] = &[
    BtnId::SetupBack,
    BtnId::ToggleLang,
    BtnId::ToggleTheme,
    BtnId::SetupRowModels,
    BtnId::SetupRowDriver,
    BtnId::SetupRowPlugin,
    BtnId::SetupDone,
];

pub const CONTROL_TAB_ORDER: &[BtnId] = &[
    BtnId::ToggleLang,
    BtnId::ToggleTheme,
    BtnId::OpenSetup,
    BtnId::ToggleFilter,
    BtnId::ToggleMute,
    BtnId::HideTray,
    BtnId::ModeSpeech,
    BtnId::ModeUniv,
    BtnId::ModeSing,
    BtnId::AttMax,
    BtnId::AttNat,
    BtnId::AttLight,
    BtnId::Quit,
];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SystemStatus {
    pub models_ready: bool,
    pub eq_apo_installed: bool,
    pub eq_apo_connected: bool,
    pub obs_connected: bool,
}

impl SystemStatus {
    pub const fn filter_connected(self) -> bool {
        self.eq_apo_connected || self.obs_connected
    }

    pub const fn all_ready(self) -> bool {
        self.models_ready && self.filter_connected()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DeckEvent {
    Click(BtnId, f32, f32), // button + logical (x, y) click point for tactile ripple
    PressDown(Option<BtnId>, f32, f32),
    PressUp,
    Hover(Option<BtnId>, f32, f32),
    KeyTab {
        backward: bool,
    },
    KeyActivate,
    KeyEscape,
    HotkeyToggleFilter,
    HotkeyCycleMode,
    HotkeyToggleMute,
    HotkeyCycleAtt,
    ExternalControl(LiveControlState),
    OsThemeChanged(bool),
    SystemStatusUpdated(SystemStatus),
    Tick {
        dt: f32,
        in_peak: f32,
        out_peak: f32,
        vst_live: bool,
        reduced_motion: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeckEffect {
    PersistControlState,
    PersistPrefs,
    MarkWelcomeDone,
    SyncDwmTheme,
    ShowHud { sticky: bool },
    RefreshTray,
    HideToTray,
    RunInstallHelper,
    OpenEqApoDownload,
    QuitApp,
}

pub struct DeckModel {
    pub view: View,
    pub lang: Lang,
    pub theme_pref: ThemePref,
    pub os_light: bool,
    pub control: LiveControlState,
    pub sys: SystemStatus,
    pub vst_live: bool,

    // Interactive touch states
    pub hover_btn: Option<BtnId>,
    pub pressed_btn: Option<BtnId>,
    pub focus_btn: Option<BtnId>,
    pub pointer_in_window: bool,

    // Deterministic physics springs
    pub theme_blend: Spring, // 0.0 = Dark, 1.0 = Light
    pub mode_pill: Spring,   // 0.0 .. 2.0 sliding indicator
    pub att_pill: Spring,    // 0.0 .. 2.0 sliding indicator
    pub press_spring: Spring,
    pub pointer_x: Spring,
    pub pointer_y: Spring,
    pub in_env: EnvelopeFollower,
    pub out_env: EnvelopeFollower,
    pub wave: SiriWaveState,
    pub ripples: RipplePool,
    pub orb_phase: f32,
}

impl DeckModel {
    pub fn new(
        view: View,
        lang: Lang,
        theme_pref: ThemePref,
        os_light: bool,
        control: LiveControlState,
        sys: SystemStatus,
    ) -> Self {
        let light_target = if theme_pref.resolve_is_light(os_light) {
            1.0
        } else {
            0.0
        };
        Self {
            view,
            lang,
            theme_pref,
            os_light,
            control,
            sys,
            vst_live: false,
            hover_btn: None,
            pressed_btn: None,
            focus_btn: None,
            pointer_in_window: false,
            theme_blend: Spring::settled(light_target),
            mode_pill: Spring::settled(control.mode.min(2) as f32),
            att_pill: Spring::settled(att_index(control.att_db()) as f32),
            press_spring: Spring::settled(0.0),
            pointer_x: Spring::settled(208.0),
            pointer_y: Spring::settled(160.0),
            in_env: EnvelopeFollower::new(0.018, 0.145),
            out_env: EnvelopeFollower::new(0.018, 0.145),
            wave: SiriWaveState::default(),
            ripples: RipplePool::default(),
            orb_phase: 0.72,
        }
    }

    pub fn is_light(&self) -> bool {
        self.theme_pref.resolve_is_light(self.os_light)
    }

    pub fn palette(&self) -> Palette {
        Palette::blended(self.theme_blend.value)
    }

    pub fn tab_order(&self) -> &'static [BtnId] {
        match self.view {
            View::Welcome => WELCOME_TAB_ORDER,
            View::Setup => SETUP_TAB_ORDER,
            View::Control => CONTROL_TAB_ORDER,
        }
    }

    /// Pure deterministic reducer: returns `(needs_redraw, effects)`.
    pub fn handle(&mut self, ev: DeckEvent) -> (bool, Vec<DeckEffect>) {
        let mut effects = Vec::new();
        let mut redraw = false;

        match ev {
            DeckEvent::Hover(btn, lx, ly) => {
                self.pointer_in_window = true;
                self.pointer_x.set_target(lx);
                self.pointer_y.set_target(ly);
                if self.hover_btn != btn {
                    self.hover_btn = btn;
                    redraw = true;
                }
            }
            DeckEvent::PressDown(btn, lx, ly) => {
                self.pressed_btn = btn;
                if btn.is_some() {
                    self.press_spring.set_target(1.0);
                    self.ripples.emit(lx, ly, 44.0);
                    redraw = true;
                }
            }
            DeckEvent::PressUp => {
                if self.pressed_btn.is_some() {
                    self.pressed_btn = None;
                    self.press_spring.set_target(0.0);
                    redraw = true;
                }
            }
            DeckEvent::Click(btn, lx, ly) => {
                self.ripples.emit(lx, ly, 48.0);
                self.press_spring.set_target(0.0);
                self.pressed_btn = None;
                self.apply_button(btn, false, &mut effects);
                redraw = true;
            }
            DeckEvent::KeyTab { backward } => {
                let order = self.tab_order();
                let next = match self
                    .focus_btn
                    .and_then(|f| order.iter().position(|&b| b == f))
                {
                    Some(i) if backward => order[(i + order.len() - 1) % order.len()],
                    Some(i) => order[(i + 1) % order.len()],
                    None if backward => order[order.len() - 1],
                    None => order[0],
                };
                self.focus_btn = Some(next);
                redraw = true;
            }
            DeckEvent::KeyActivate => {
                if let Some(btn) = self.focus_btn {
                    self.apply_button(btn, false, &mut effects);
                    redraw = true;
                }
            }
            DeckEvent::KeyEscape => {
                if self.focus_btn.is_some() {
                    self.focus_btn = None;
                    redraw = true;
                } else if self.view == View::Setup {
                    self.view = View::Control;
                    effects.push(DeckEffect::MarkWelcomeDone);
                    redraw = true;
                }
            }
            DeckEvent::HotkeyToggleFilter => {
                self.apply_button(BtnId::ToggleFilter, true, &mut effects);
                redraw = true;
            }
            DeckEvent::HotkeyToggleMute => {
                self.apply_button(BtnId::ToggleMute, true, &mut effects);
                redraw = true;
            }
            DeckEvent::HotkeyCycleMode => {
                let next_btn = match (self.control.mode + 1) % 3 {
                    0 => BtnId::ModeSpeech,
                    1 => BtnId::ModeUniv,
                    _ => BtnId::ModeSing,
                };
                self.apply_button(next_btn, true, &mut effects);
                redraw = true;
            }
            DeckEvent::HotkeyCycleAtt => {
                let next_btn = match (att_index(self.control.att_db()) + 1) % 3 {
                    0 => BtnId::AttMax,
                    1 => BtnId::AttNat,
                    _ => BtnId::AttLight,
                };
                self.apply_button(next_btn, true, &mut effects);
                redraw = true;
            }
            DeckEvent::ExternalControl(next) => {
                if next.seq != self.control.seq {
                    self.control = next;
                    self.mode_pill.set_target(next.mode.min(2) as f32);
                    self.att_pill.set_target(att_index(next.att_db()) as f32);
                    effects.push(DeckEffect::RefreshTray);
                    effects.push(DeckEffect::ShowHud { sticky: next.muted });
                    redraw = true;
                }
            }
            DeckEvent::OsThemeChanged(os_light) => {
                if self.os_light != os_light {
                    self.os_light = os_light;
                    let target = if self.is_light() { 1.0 } else { 0.0 };
                    self.theme_blend.set_target(target);
                    effects.push(DeckEffect::SyncDwmTheme);
                    redraw = true;
                }
            }
            DeckEvent::SystemStatusUpdated(sys) => {
                if self.sys != sys {
                    self.sys = sys;
                    redraw = true;
                }
            }
            DeckEvent::Tick {
                dt,
                in_peak,
                out_peak,
                vst_live,
                reduced_motion,
            } => {
                if self.vst_live != vst_live {
                    self.vst_live = vst_live;
                    redraw = true;
                }
                redraw |= self.theme_blend.step(dt, SPRING_SMOOTH, reduced_motion);
                redraw |= self.mode_pill.step(dt, SPRING_SNAPPY, reduced_motion);
                redraw |= self.att_pill.step(dt, SPRING_SNAPPY, reduced_motion);
                redraw |= self.press_spring.step(dt, SPRING_SNAPPY, reduced_motion);
                redraw |= self.pointer_x.step(dt, SPRING_POINTER, reduced_motion);
                redraw |= self.pointer_y.step(dt, SPRING_POINTER, reduced_motion);
                redraw |= self.ripples.step(dt, reduced_motion);

                let in_norm = peak_to_norm(in_peak);
                let out_norm = peak_to_norm(out_peak);
                redraw |= self.in_env.step(in_norm, dt);
                redraw |= self.out_env.step(out_norm, dt);

                let voice_drive = if vst_live {
                    self.out_env.value.max(self.in_env.value * 0.72)
                } else {
                    0.22
                };
                let noise_drive = if vst_live { self.in_env.value } else { 0.14 };
                self.wave.step(
                    dt,
                    voice_drive,
                    noise_drive,
                    self.control.muted,
                    reduced_motion,
                );

                if !reduced_motion && self.view != View::Setup {
                    let orb_speed = if self.control.muted {
                        0.28
                    } else if vst_live {
                        1.15 + self.in_env.value * 2.1
                    } else {
                        0.85
                    };
                    self.orb_phase =
                        (self.orb_phase + dt * orb_speed) % (std::f32::consts::TAU * 8.0);
                    redraw = true;
                }
            }
        }

        (redraw, effects)
    }

    fn apply_button(&mut self, btn: BtnId, show_hud: bool, effects: &mut Vec<DeckEffect>) {
        match btn {
            BtnId::ToggleLang => {
                self.lang = self.lang.toggle();
                effects.push(DeckEffect::PersistPrefs);
                effects.push(DeckEffect::RefreshTray);
            }
            BtnId::ToggleTheme => {
                self.theme_pref = self.theme_pref.toggle_from(self.os_light);
                self.theme_blend
                    .set_target(if self.is_light() { 1.0 } else { 0.0 });
                effects.push(DeckEffect::PersistPrefs);
                effects.push(DeckEffect::SyncDwmTheme);
            }
            BtnId::WelcomeStart | BtnId::DotSetup | BtnId::OpenSetup => {
                self.view = View::Setup;
                self.focus_btn = None;
            }
            BtnId::DotWelcome | BtnId::SetupBack => {
                self.view = View::Welcome;
                self.focus_btn = None;
            }
            BtnId::WelcomeSkip | BtnId::SetupDone => {
                self.view = View::Control;
                self.focus_btn = None;
                effects.push(DeckEffect::MarkWelcomeDone);
            }
            BtnId::SetupRowModels | BtnId::SetupRowPlugin => {
                effects.push(DeckEffect::RunInstallHelper);
            }
            BtnId::SetupRowDriver => {
                if !self.sys.eq_apo_installed {
                    effects.push(DeckEffect::OpenEqApoDownload);
                } else {
                    effects.push(DeckEffect::RunInstallHelper);
                }
            }
            BtnId::HideTray => effects.push(DeckEffect::HideToTray),
            BtnId::Quit => effects.push(DeckEffect::QuitApp),
            BtnId::ToggleFilter => {
                self.control.enabled = !self.control.enabled;
                self.commit_control(show_hud, effects);
            }
            BtnId::ToggleMute => {
                self.control.muted = !self.control.muted;
                self.commit_control(true, effects);
            }
            BtnId::ModeSpeech => {
                self.control.mode = 0;
                self.control.enabled = true;
                self.mode_pill.set_target(0.0);
                self.commit_control(show_hud, effects);
            }
            BtnId::ModeUniv => {
                self.control.mode = 1;
                self.control.enabled = true;
                self.mode_pill.set_target(1.0);
                self.commit_control(show_hud, effects);
            }
            BtnId::ModeSing => {
                self.control.mode = 2;
                self.control.enabled = true;
                self.mode_pill.set_target(2.0);
                self.commit_control(show_hud, effects);
            }
            BtnId::AttMax => {
                self.control.att_lim = 1.0;
                self.att_pill.set_target(0.0);
                self.commit_control(show_hud, effects);
            }
            BtnId::AttNat => {
                self.control.att_lim = (20.0 - 6.0) / 94.0;
                self.att_pill.set_target(1.0);
                self.commit_control(show_hud, effects);
            }
            BtnId::AttLight => {
                self.control.att_lim = (12.0 - 6.0) / 94.0;
                self.att_pill.set_target(2.0);
                self.commit_control(show_hud, effects);
            }
        }
    }

    fn commit_control(&mut self, show_hud: bool, effects: &mut Vec<DeckEffect>) {
        self.control.seq = self.control.seq.wrapping_add(1).max(1);
        effects.push(DeckEffect::PersistControlState);
        effects.push(DeckEffect::RefreshTray);
        if show_hud || self.control.muted {
            effects.push(DeckEffect::ShowHud {
                sticky: self.control.muted,
            });
        }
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

// ============================================================================
// Pure Deterministic Setup Installer State Machine
// ============================================================================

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
    fn deck_fsm_handles_bilingual_theme_and_control_transitions() {
        let mut m = DeckModel::new(
            View::Welcome,
            Lang::Vi,
            ThemePref::Dark,
            false,
            LiveControlState::default(),
            SystemStatus::default(),
        );
        assert_eq!(m.lang, Lang::Vi);
        assert!(!m.is_light());

        let (_, fx1) = m.handle(DeckEvent::Click(BtnId::ToggleLang, 340.0, 20.0));
        assert_eq!(m.lang, Lang::En);
        assert!(fx1.contains(&DeckEffect::PersistPrefs));

        let (_, fx2) = m.handle(DeckEvent::Click(BtnId::ToggleTheme, 380.0, 20.0));
        assert!(m.is_light());
        assert!(fx2.contains(&DeckEffect::SyncDwmTheme));

        let (_, fx3) = m.handle(DeckEvent::Click(BtnId::WelcomeSkip, 200.0, 500.0));
        assert_eq!(m.view, View::Control);
        assert!(fx3.contains(&DeckEffect::MarkWelcomeDone));

        let (_, fx4) = m.handle(DeckEvent::HotkeyToggleMute);
        assert!(m.control.muted);
        assert!(fx4.contains(&DeckEffect::ShowHud { sticky: true }));
    }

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
