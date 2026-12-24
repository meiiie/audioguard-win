//! Pure deterministic finite-state machine for AudioGuard Desktop (`DeckModel`).

#![forbid(unsafe_code)]

use crate::domain::{HotkeySpec, Lang, LiveControlState, MeterBallistics, ThemePref};

use super::color::Palette;
use super::physics::{
    EnvelopeFollower, RipplePool, SPRING_POINTER, SPRING_SMOOTH, SPRING_SNAPPY, Spring,
};
pub use super::state_types::{
    AudioSource, AuditionUi, BtnId, CONTROL_TAB_ORDER, DeckEffect, DeckEvent, DictateUiState,
    InstalledLifecycle, LiveFrame, SETTINGS_AUDIO_TAB_ORDER, SETTINGS_DICTATE_TAB_ORDER,
    SETUP_TAB_ORDER, SettingsModel, SettingsTab, SetupMotion, SetupPhase, SetupSnapshot,
    SystemStatus, View, WELCOME_TAB_ORDER, att_index, peak_to_norm,
};
use super::wave::SiriWaveState;

pub struct DeckModel {
    pub view: View,
    pub lang: Lang,
    pub theme_pref: ThemePref,
    pub os_light: bool,
    pub control: LiveControlState,
    pub sys: SystemStatus,
    pub settings: SettingsModel,
    pub vst_live: bool,
    pub audio_source: AudioSource,
    pub mic_name: String,
    pub in_db: f32,
    pub out_db: f32,
    pub reduction_db: f32,
    pub proc_ms: f32,
    pub meter: MeterBallistics,
    pub live_bands: [f32; 37],
    pub has_real_bands: bool,
    pub has_engine: bool,
    pub audition: AuditionUi,
    pub action_busy: Option<BtnId>,
    pub toast_text: String,
    pub toast_ok: bool,
    pub toast_ttl: f32,
    pub hover_btn: Option<BtnId>,
    pub pressed_btn: Option<BtnId>,
    pub focus_btn: Option<BtnId>,
    pub pointer_in_window: bool,
    pub theme_blend: Spring,
    pub mode_pill: Spring,
    pub att_pill: Spring,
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
            settings: SettingsModel::default(),
            vst_live: false,
            audio_source: AudioSource::Idle,
            mic_name: String::new(),
            in_db: -72.0,
            out_db: -72.0,
            reduction_db: 0.0,
            proc_ms: 0.0,
            meter: MeterBallistics::default(),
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
            mode_pill: Spring::settled(control.mode.min(3) as f32),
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
            View::Settings => match self.settings.tab {
                SettingsTab::DictateHotkeys => SETTINGS_DICTATE_TAB_ORDER,
                SettingsTab::AudioModels => SETTINGS_AUDIO_TAB_ORDER,
            },
        }
    }

    /// Pure deterministic reducer: returns `(needs_redraw, effects)`.
    pub fn handle(&mut self, ev: DeckEvent) -> (bool, Vec<DeckEffect>) {
        let mut effects = Vec::new();
        let redraw = match ev {
            DeckEvent::Tick(fr) => self.handle_tick(fr),
            DeckEvent::Hover(..)
            | DeckEvent::PointerLeave
            | DeckEvent::PressDown(..)
            | DeckEvent::PressUp
            | DeckEvent::Click(..)
            | DeckEvent::KeyTab { .. }
            | DeckEvent::KeyActivate
            | DeckEvent::KeyEscape => self.handle_input_event(ev, &mut effects),
            _ => self.handle_system_or_hotkey(ev, &mut effects),
        };
        (redraw, effects)
    }

    fn handle_input_event(&mut self, ev: DeckEvent, effects: &mut Vec<DeckEffect>) -> bool {
        match ev {
            DeckEvent::Hover(btn, lx, ly) => {
                self.pointer_in_window = true;
                self.pointer_x.set_target(lx);
                self.pointer_y.set_target(ly);
                let changed = self.hover_btn != btn;
                self.hover_btn = btn;
                changed
            }
            DeckEvent::PointerLeave => {
                let any = self.pointer_in_window
                    || self.hover_btn.is_some()
                    || self.pressed_btn.is_some();
                if any {
                    self.pointer_in_window = false;
                    self.hover_btn = None;
                    self.pressed_btn = None;
                    self.press_spring.set_target(0.0);
                }
                any
            }
            DeckEvent::PressDown(btn, lx, ly) => {
                self.pressed_btn = btn;
                if btn.is_some() {
                    self.press_spring.set_target(1.0);
                    self.ripples.emit(lx, ly, 44.0);
                    return true;
                }
                false
            }
            DeckEvent::PressUp => {
                if self.pressed_btn.take().is_some() {
                    self.press_spring.set_target(0.0);
                    return true;
                }
                false
            }
            DeckEvent::Click(btn, lx, ly) => {
                self.ripples.emit(lx, ly, 48.0);
                self.press_spring.set_target(0.0);
                self.pressed_btn = None;
                self.apply_button(btn, false, effects);
                true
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
                true
            }
            DeckEvent::KeyActivate => {
                if let Some(btn) = self.focus_btn {
                    self.apply_button(btn, false, effects);
                    return true;
                }
                false
            }
            DeckEvent::KeyEscape => self.handle_escape(effects),
            _ => false,
        }
    }

    fn handle_escape(&mut self, effects: &mut Vec<DeckEffect>) -> bool {
        if self.settings.capturing_hotkey.take().is_some() || self.focus_btn.take().is_some() {
            return true;
        }
        if self.view == View::Setup || self.view == View::Settings {
            self.view = View::Control;
            effects.push(DeckEffect::MarkWelcomeDone);
            return true;
        }
        false
    }

    fn handle_system_or_hotkey(&mut self, ev: DeckEvent, effects: &mut Vec<DeckEffect>) -> bool {
        match ev {
            DeckEvent::HotkeyToggleFilter => self.apply_button(BtnId::ToggleFilter, true, effects),
            DeckEvent::HotkeyToggleMute => self.apply_button(BtnId::ToggleMute, true, effects),
            DeckEvent::HotkeyToggleDictate => {
                self.apply_button(BtnId::ToggleDictate, true, effects)
            }
            DeckEvent::HotkeyCycleMode => {
                let next = [
                    BtnId::ModeSpeech,
                    BtnId::ModeUniv,
                    BtnId::ModeSing,
                    BtnId::ModeSingV7,
                ][((self.control.mode + 1) % 4) as usize];
                self.apply_button(next, true, effects);
            }
            DeckEvent::HotkeyCycleAtt => {
                let next = [BtnId::AttMax, BtnId::AttNat, BtnId::AttLight]
                    [(att_index(self.control.att_db()) + 1) % 3];
                self.apply_button(next, true, effects);
            }
            DeckEvent::CaptureHotkey(spec) => self.handle_capture_hotkey(spec, effects),
            DeckEvent::DictateStateChanged(st) => {
                let changed = self.settings.dictate_state != st;
                self.settings.dictate_state = st;
                return changed;
            }
            DeckEvent::AvailableMicsUpdated {
                mics,
                has_h4,
                has_p47_c1,
                has_p47_b1,
                has_voiceprint,
                has_campp,
                has_campp_enrolled,
            } => {
                let changed = self.settings.available_mics != mics
                    || self.settings.has_h4_models != has_h4
                    || self.settings.has_p47_c1 != has_p47_c1
                    || self.settings.has_p47_b1 != has_p47_b1
                    || self.settings.has_voiceprint != has_voiceprint
                    || self.settings.has_campp != has_campp
                    || self.settings.has_campp_enrolled != has_campp_enrolled;
                self.settings.available_mics = mics;
                self.settings.has_h4_models = has_h4;
                self.settings.has_p47_c1 = has_p47_c1;
                self.settings.has_p47_b1 = has_p47_b1;
                self.settings.has_voiceprint = has_voiceprint;
                self.settings.has_campp = has_campp;
                self.settings.has_campp_enrolled = has_campp_enrolled;
                return changed;
            }
            DeckEvent::VoiceEnrollFinished { ok, voiced_hops } => {
                self.handle_voice_enroll_finished(ok, voiced_hops, effects);
            }
            DeckEvent::ExternalControl(next) => return self.apply_external_control(next, effects),
            DeckEvent::OsThemeChanged(os_light) => {
                if self.os_light == os_light {
                    return false;
                }
                self.os_light = os_light;
                self.theme_blend
                    .set_target(if self.is_light() { 1.0 } else { 0.0 });
                effects.push(DeckEffect::SyncDwmTheme);
            }
            DeckEvent::SystemStatusUpdated(sys) => {
                let changed = self.sys != sys;
                self.sys = sys;
                return changed;
            }
            DeckEvent::MicNameUpdated(name) => {
                let changed = self.mic_name != name;
                self.mic_name = name;
                return changed;
            }
            DeckEvent::ActionStarted(btn) => self.action_busy = Some(btn),
            DeckEvent::ActionProgress(msg) => {
                if self.toast_text == msg {
                    return false;
                }
                self.toast_ok = true;
                self.toast_text = msg;
                self.toast_ttl = 30.0;
            }
            DeckEvent::ActionFinished { ok, message, sys } => {
                self.action_busy = None;
                self.sys = sys;
                self.toast_ok = ok;
                self.toast_text = message;
                self.toast_ttl = 10.0;
            }
            _ => return false,
        }
        true
    }

    fn apply_external_control(
        &mut self,
        next: LiveControlState,
        effects: &mut Vec<DeckEffect>,
    ) -> bool {
        if next.seq == self.control.seq {
            return false;
        }
        let prev = self.control;
        let ui_changed = prev.enabled != next.enabled
            || prev.muted != next.muted
            || prev.mode != next.mode
            || (prev.mix - next.mix).abs() > 1e-4
            || (prev.att_lim - next.att_lim).abs() > 1e-4
            || prev.cough_guard != next.cough_guard
            || prev.strict_gate != next.strict_gate
            || prev.voice_lock != next.voice_lock
            || prev.model_slot != next.model_slot;
        self.control = next;
        if !ui_changed {
            return false;
        }
        self.mode_pill.set_target(next.mode.min(3) as f32);
        self.att_pill.set_target(att_index(next.att_db()) as f32);
        effects.push(DeckEffect::RefreshTray);
        effects.push(DeckEffect::ShowHud { sticky: next.muted });
        true
    }

    fn handle_capture_hotkey(&mut self, spec: HotkeySpec, effects: &mut Vec<DeckEffect>) {
        let vi = self.lang == Lang::Vi;
        match self.settings.assign_captured_hotkey(spec) {
            Ok(_) => {
                self.toast_ok = true;
                self.toast_text = if vi {
                    format!("Đã lưu phím tắt {}", spec.format_label())
                } else {
                    format!("Shortcut saved: {}", spec.format_label())
                };
                self.toast_ttl = 5.0;
                effects.push(DeckEffect::PersistPrefs);
                effects.push(DeckEffect::RebindHotkeys);
                effects.push(DeckEffect::RefreshTray);
            }
            Err("duplicate") => {
                self.toast_ok = false;
                self.toast_text = if vi {
                    "Tổ hợp phím bị trùng với mục khác!".into()
                } else {
                    "Shortcut already assigned to another action!".into()
                };
                self.toast_ttl = 5.0;
            }
            Err(_) => {}
        }
    }

    fn handle_tick(&mut self, fr: LiveFrame) -> bool {
        let dt = fr.dt;
        let vst_live = fr.source == AudioSource::VstLive;
        let mut redraw = self.vst_live != vst_live
            || self.audio_source != fr.source
            || self.audition != fr.audition;
        self.vst_live = vst_live;
        self.audio_source = fr.source;
        self.audition = fr.audition;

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

        let gr_target = if self.control.enabled && !self.control.muted {
            fr.reduction_db
        } else {
            0.0
        };
        let prev_gr = self.meter.level_db;
        let prev_led = self.meter.cough_led + self.meter.limit_led + self.meter.voice_lock_led;
        self.meter.step_gr(
            gr_target,
            fr.cough_active,
            fr.limiter_active,
            dt,
            fr.reduced_motion,
        );
        self.meter.step_voice_lock(fr.voice_lock_active, dt);
        let cur_led = self.meter.cough_led + self.meter.limit_led + self.meter.voice_lock_led;
        if (self.meter.level_db - prev_gr).abs() > 0.05 || (cur_led - prev_led).abs() > 0.02 {
            redraw = true;
        }

        redraw |= self.theme_blend.step(dt, SPRING_SMOOTH, fr.reduced_motion);
        redraw |= self.mode_pill.step(dt, SPRING_SNAPPY, fr.reduced_motion);
        redraw |= self.att_pill.step(dt, SPRING_SNAPPY, fr.reduced_motion);
        redraw |= self.press_spring.step(dt, SPRING_SNAPPY, fr.reduced_motion);
        redraw |= self.pointer_x.step(dt, SPRING_POINTER, fr.reduced_motion);
        redraw |= self.pointer_y.step(dt, SPRING_POINTER, fr.reduced_motion);
        redraw |= self.ripples.step(dt, fr.reduced_motion);

        redraw |= self.in_env.step(peak_to_norm(fr.in_peak), dt);
        redraw |= self.out_env.step(peak_to_norm(fr.out_peak), dt);

        let active_aud = matches!(
            fr.audition,
            AuditionUi::Recording { .. }
                | AuditionUi::EnrollingVoice { .. }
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
            self.orb_phase = (self.orb_phase + dt * orb_speed) % (std::f32::consts::TAU * 8.0);
            redraw = true;
        }
        redraw
    }

    pub(super) fn commit_control(&mut self, show_hud: bool, effects: &mut Vec<DeckEffect>) {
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
        let _ = m.handle(DeckEvent::Click(BtnId::ModeSingV7, 360.0, 340.0));
        assert_eq!(m.control.mode, 3);
        let _ = m.handle(DeckEvent::Click(BtnId::OpenSettings, 160.0, 24.0));
        assert_eq!(m.view, View::Settings);
        let _ = m.handle(DeckEvent::Click(BtnId::HkMute, 320.0, 410.0));
        assert!(m.settings.capturing_hotkey.is_some());
        let Some(hk) = HotkeySpec::parse("Ctrl+Shift+M") else {
            panic!("valid hotkey");
        };
        let (_, fx_hk) = m.handle(DeckEvent::CaptureHotkey(hk));
        assert!(fx_hk.contains(&DeckEffect::RebindHotkeys));
        assert_eq!(m.settings.capturing_hotkey, None);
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
        let (_, fx_dup) = m.handle(DeckEvent::Click(BtnId::SetupAutoAll, 200.0, 460.0));
        assert!(fx_dup.is_empty());
        m.handle(DeckEvent::ActionProgress("Đang tải 11.4 MB...".into()));
        m.handle(DeckEvent::Tick(LiveFrame {
            dt: 40.0,
            ..LiveFrame::default()
        }));
        assert_eq!(m.toast_text, "Đang tải 11.4 MB...");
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
    }
}
