//! Pure deterministic finite-state machines for AudioGuard Desktop (`DeckModel`) and
//! AudioGuard Setup (`SetupModel`).
//!
//! Zero Win32, zero filesystem, zero wall-clock reads: callers feed explicit `DeckEvent`s
//! and fixed `dt` ticks, and receive explicit `Vec<DeckEffect>` side effects to execute.

use crate::ipc::LiveControlState;

use super::color::{Palette, ThemePref};
use super::i18n::{Lang, deck_strings};
use super::physics::{
    EnvelopeFollower, RipplePool, SPRING_POINTER, SPRING_SMOOTH, SPRING_SNAPPY, Spring,
};
pub use super::setup_state::{
    InstalledLifecycle, SetupMotion, SetupPhase, SetupSnapshot, SystemStatus, att_index,
    peak_to_norm,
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
    SetupAutoAll,
    SetupDone,
    // Control surface
    OpenSetup,
    MicAudition,
    AuditionPlayRaw,
    AuditionPlayClean,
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
    BtnId::SetupAutoAll,
    BtnId::SetupDone,
];

pub const CONTROL_TAB_ORDER: &[BtnId] = &[
    BtnId::ToggleLang,
    BtnId::ToggleTheme,
    BtnId::OpenSetup,
    BtnId::AuditionPlayRaw,
    BtnId::AuditionPlayClean,
    BtnId::MicAudition,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AudioSource {
    #[default]
    Idle,
    LocalMic,
    VstLive,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum AuditionUi {
    #[default]
    Idle,
    Recording {
        elapsed_s: f32,
        max_s: f32,
    },
    Ready {
        duration_s: f32,
        cut_db: f32,
    },
    PlayingRaw {
        duration_s: f32,
        cut_db: f32,
    },
    PlayingClean {
        duration_s: f32,
        cut_db: f32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiveFrame {
    pub dt: f32,
    pub in_peak: f32,
    pub out_peak: f32,
    pub in_db: f32,
    pub out_db: f32,
    pub reduction_db: f32,
    pub proc_ms: f32,
    pub bands: [f32; 37],
    pub has_real_bands: bool,
    pub has_engine: bool,
    pub source: AudioSource,
    pub audition: AuditionUi,
    pub reduced_motion: bool,
}

impl Default for LiveFrame {
    fn default() -> Self {
        Self {
            dt: 0.033,
            in_peak: 0.0,
            out_peak: 0.0,
            in_db: -72.0,
            out_db: -72.0,
            reduction_db: 0.0,
            proc_ms: 0.0,
            bands: [0.0; 37],
            has_real_bands: false,
            has_engine: true,
            source: AudioSource::Idle,
            audition: AuditionUi::Idle,
            reduced_motion: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum DeckEvent {
    Click(BtnId, f32, f32), // button + logical (x, y) click point for tactile ripple
    PressDown(Option<BtnId>, f32, f32),
    PressUp,
    Hover(Option<BtnId>, f32, f32),
    PointerLeave,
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
    MicNameUpdated(String),
    ActionStarted(BtnId),
    ActionProgress(String),
    ActionFinished {
        ok: bool,
        message: String,
        sys: SystemStatus,
    },
    Tick(LiveFrame),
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
    AutoSetupAll,
    VerifyOrInstallModels,
    DriverAction,
    ConnectFilter,
    ToggleMicAudition,
    ToggleAuditionPlayRaw,
    ToggleAuditionPlayClean,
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
    pub audio_source: AudioSource,
    pub mic_name: String,
    pub in_db: f32,
    pub out_db: f32,
    pub reduction_db: f32,
    pub proc_ms: f32,
    pub live_bands: [f32; 37],
    pub has_real_bands: bool,
    pub has_engine: bool,
    pub audition: AuditionUi,
    pub action_busy: Option<BtnId>,
    pub toast_text: String,
    pub toast_ok: bool,
    pub toast_ttl: f32,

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
            audio_source: AudioSource::Idle,
            mic_name: String::new(),
            in_db: -72.0,
            out_db: -72.0,
            reduction_db: 0.0,
            proc_ms: 0.0,
            live_bands: [0.0; 37],
            has_real_bands: false,
            has_engine: true,
            audition: AuditionUi::Idle,
            action_busy: None,
            toast_text: String::new(),
            toast_ok: true,
            toast_ttl: 0.0,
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
            DeckEvent::PointerLeave => {
                if self.pointer_in_window || self.hover_btn.is_some() || self.pressed_btn.is_some()
                {
                    self.pointer_in_window = false;
                    self.hover_btn = None;
                    self.pressed_btn = None;
                    self.press_spring.set_target(0.0);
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
            DeckEvent::MicNameUpdated(name) => {
                if self.mic_name != name {
                    self.mic_name = name;
                    redraw = true;
                }
            }
            DeckEvent::ActionStarted(btn) => {
                self.action_busy = Some(btn);
                redraw = true;
            }
            DeckEvent::ActionProgress(msg) => {
                if self.toast_text != msg {
                    self.toast_ok = true;
                    self.toast_text = msg;
                    self.toast_ttl = 30.0;
                    redraw = true;
                }
            }
            DeckEvent::ActionFinished { ok, message, sys } => {
                self.action_busy = None;
                self.sys = sys;
                self.toast_ok = ok;
                self.toast_text = message;
                self.toast_ttl = 10.0;
                redraw = true;
            }
            DeckEvent::Tick(fr) => {
                let dt = fr.dt;
                let vst_live = fr.source == AudioSource::VstLive;
                if self.vst_live != vst_live
                    || self.audio_source != fr.source
                    || self.audition != fr.audition
                {
                    self.vst_live = vst_live;
                    self.audio_source = fr.source;
                    self.audition = fr.audition;
                    redraw = true;
                }
                if self.toast_ttl > 0.0 && self.action_busy.is_none() {
                    self.toast_ttl = (self.toast_ttl - dt).max(0.0);
                    if self.toast_ttl == 0.0 && !self.toast_text.is_empty() {
                        self.toast_text.clear();
                        redraw = true;
                    }
                }
                self.in_db = fr.in_db;
                self.out_db = fr.out_db;
                self.reduction_db = fr.reduction_db;
                self.proc_ms = fr.proc_ms;
                self.live_bands = fr.bands;
                self.has_real_bands = fr.has_real_bands;
                self.has_engine = fr.has_engine;

                redraw |= self.theme_blend.step(dt, SPRING_SMOOTH, fr.reduced_motion);
                redraw |= self.mode_pill.step(dt, SPRING_SNAPPY, fr.reduced_motion);
                redraw |= self.att_pill.step(dt, SPRING_SNAPPY, fr.reduced_motion);
                redraw |= self.press_spring.step(dt, SPRING_SNAPPY, fr.reduced_motion);
                redraw |= self.pointer_x.step(dt, SPRING_POINTER, fr.reduced_motion);
                redraw |= self.pointer_y.step(dt, SPRING_POINTER, fr.reduced_motion);
                redraw |= self.ripples.step(dt, fr.reduced_motion);

                let in_norm = peak_to_norm(fr.in_peak);
                let out_norm = peak_to_norm(fr.out_peak);
                redraw |= self.in_env.step(in_norm, dt);
                redraw |= self.out_env.step(out_norm, dt);

                let active_aud = matches!(
                    fr.audition,
                    AuditionUi::Recording { .. }
                        | AuditionUi::PlayingRaw { .. }
                        | AuditionUi::PlayingClean { .. }
                );
                let has_live_audio = fr.source != AudioSource::Idle || active_aud;
                let voice_drive = if has_live_audio {
                    self.out_env.value.max(self.in_env.value * 0.65)
                } else {
                    0.06
                };
                let noise_drive = if has_live_audio {
                    self.in_env.value
                } else {
                    0.04
                };
                let mute_wave = self.control.muted && !active_aud;
                self.wave
                    .step(dt, voice_drive, noise_drive, mute_wave, fr.reduced_motion);

                if !fr.reduced_motion && (self.view != View::Setup || self.action_busy.is_some()) {
                    let orb_speed = if mute_wave {
                        0.28
                    } else if has_live_audio {
                        1.05 + self.in_env.value * 2.4
                    } else {
                        0.75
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
            BtnId::SetupAutoAll => {
                if self.action_busy.is_none() {
                    self.action_busy = Some(BtnId::SetupAutoAll);
                    self.toast_ok = true;
                    self.toast_text = deck_strings(self.lang).setup_auto_busy.into();
                    self.toast_ttl = 30.0;
                    effects.push(DeckEffect::AutoSetupAll);
                }
            }
            BtnId::SetupRowModels => {
                if self.action_busy.is_none() {
                    self.action_busy = Some(BtnId::SetupRowModels);
                    effects.push(DeckEffect::VerifyOrInstallModels);
                }
            }
            BtnId::SetupRowDriver => {
                if self.action_busy.is_none() {
                    self.action_busy = Some(BtnId::SetupRowDriver);
                    effects.push(DeckEffect::DriverAction);
                }
            }
            BtnId::SetupRowPlugin => {
                if self.action_busy.is_none() {
                    self.action_busy = Some(BtnId::SetupRowPlugin);
                    effects.push(DeckEffect::ConnectFilter);
                }
            }
            BtnId::MicAudition => effects.push(DeckEffect::ToggleMicAudition),
            BtnId::AuditionPlayRaw => effects.push(DeckEffect::ToggleAuditionPlayRaw),
            BtnId::AuditionPlayClean => effects.push(DeckEffect::ToggleAuditionPlayClean),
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

        assert!(
            m.handle(DeckEvent::Click(BtnId::MicAudition, 320.0, 80.0))
                .1
                .contains(&DeckEffect::ToggleMicAudition)
        );
        assert!(
            m.handle(DeckEvent::Click(BtnId::AuditionPlayRaw, 220.0, 80.0))
                .1
                .contains(&DeckEffect::ToggleAuditionPlayRaw)
        );
        assert!(
            m.handle(DeckEvent::Click(BtnId::AuditionPlayClean, 270.0, 80.0))
                .1
                .contains(&DeckEffect::ToggleAuditionPlayClean)
        );
        let _ = m.handle(DeckEvent::PointerLeave);
        assert!(!m.pointer_in_window);
    }

    #[test]
    fn auto_setup_all_emits_effect_and_pins_progress_until_finished() {
        let mut m = DeckModel::new(
            View::Setup,
            Lang::Vi,
            ThemePref::Light,
            true,
            LiveControlState::default(),
            SystemStatus {
                models_ready: true,
                eq_apo_installed: false,
                eq_apo_mic_hooked: false,
                eq_apo_connected: false,
                obs_connected: false,
            },
        );
        let (_, fx) = m.handle(DeckEvent::Click(BtnId::SetupAutoAll, 200.0, 460.0));
        assert_eq!(m.action_busy, Some(BtnId::SetupAutoAll));
        assert!(fx.contains(&DeckEffect::AutoSetupAll));
        assert!(!m.toast_text.is_empty());

        // Second click while busy is ignored (no duplicate UAC spawn).
        let (_, fx_dup) = m.handle(DeckEvent::Click(BtnId::SetupAutoAll, 200.0, 460.0));
        assert!(fx_dup.is_empty());

        // Progress updates stay pinned across ticks while busy.
        m.handle(DeckEvent::ActionProgress("Đang tải 11.4 MB...".into()));
        m.handle(DeckEvent::Tick(LiveFrame {
            dt: 40.0,
            ..LiveFrame::default()
        }));
        assert_eq!(m.toast_text, "Đang tải 11.4 MB...");

        // Completion clears busy state and updates system status.
        m.handle(DeckEvent::ActionFinished {
            ok: true,
            message: "Hoàn tất!".into(),
            sys: SystemStatus {
                models_ready: true,
                eq_apo_installed: true,
                eq_apo_mic_hooked: true,
                eq_apo_connected: true,
                obs_connected: false,
            },
        });
        assert_eq!(m.action_busy, None);
        assert!(m.sys.all_ready());
        assert!(m.toast_ok);
    }
}
