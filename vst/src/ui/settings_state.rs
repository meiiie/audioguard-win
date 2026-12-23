//! Pure deterministic Settings & Dictation state slice for `DeckModel`.

#![forbid(unsafe_code)]

use crate::prefs::{AppPrefs, DictateEnginePref, DictateGesturePref, HotkeySlot, HotkeySpec};

use super::i18n::Lang;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SettingsTab {
    #[default]
    DictateHotkeys = 0,
    AudioModels = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DictateUiState {
    #[default]
    Stopped,
    Running,
    MissingBundle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettingsModel {
    pub tab: SettingsTab,
    pub prefs: AppPrefs,
    pub capturing_hotkey: Option<HotkeySlot>,
    pub dictate_state: DictateUiState,
    pub available_mics: Vec<String>,
    pub has_h4_models: bool,
}

impl Default for SettingsModel {
    fn default() -> Self {
        Self {
            tab: SettingsTab::DictateHotkeys,
            prefs: AppPrefs::default(),
            capturing_hotkey: None,
            dictate_state: DictateUiState::Stopped,
            available_mics: Vec::new(),
            has_h4_models: false,
        }
    }
}

impl SettingsModel {
    pub fn cycle_mic_device(&mut self) {
        if self.available_mics.is_empty() {
            self.prefs.mic_device.clear();
            return;
        }
        if self.prefs.mic_device.is_empty() {
            self.prefs.mic_device = self.available_mics[0].clone();
            return;
        }
        let pos = self
            .available_mics
            .iter()
            .position(|m| m.eq_ignore_ascii_case(&self.prefs.mic_device));
        match pos {
            Some(i) if i + 1 < self.available_mics.len() => {
                self.prefs.mic_device = self.available_mics[i + 1].clone();
            }
            _ => {
                self.prefs.mic_device.clear(); // Back to Windows Default
            }
        }
    }

    pub fn assign_captured_hotkey(&mut self, spec: HotkeySpec) -> Result<HotkeySlot, &'static str> {
        let Some(slot) = self.capturing_hotkey else {
            return Err("not_capturing");
        };
        if !self.prefs.set_hotkey(slot, spec) {
            return Err("duplicate");
        }
        self.capturing_hotkey = None;
        Ok(slot)
    }

    pub fn dictate_engine_label(&self, lang: Lang) -> &'static str {
        match (self.prefs.dictate_engine, lang) {
            (DictateEnginePref::ZipformerVi, Lang::Vi) => "Zipformer-Vi (<0,2s)",
            (DictateEnginePref::ZipformerVi, Lang::En) => "Zipformer-Vi (<0.2s)",
            (DictateEnginePref::AutoVi, Lang::Vi) => "Auto-Vi Song ngữ",
            (DictateEnginePref::AutoVi, Lang::En) => "Auto-Vi Bilingual",
        }
    }

    pub fn dictate_gesture_label(&self, lang: Lang) -> &'static str {
        match (self.prefs.dictate_gesture, lang) {
            (DictateGesturePref::Hybrid, Lang::Vi) => "Rảnh tay + Giữ F8",
            (DictateGesturePref::Hybrid, Lang::En) => "Tap + Hold F8",
            (DictateGesturePref::Toggle, Lang::Vi) => "Ấn bật/tắt F8",
            (DictateGesturePref::Toggle, Lang::En) => "Tap Toggle F8",
            (DictateGesturePref::Hold, Lang::Vi) => "Chỉ giữ F8",
            (DictateGesturePref::Hold, Lang::En) => "Hold-to-Talk F8",
        }
    }
}

impl super::state::DeckModel {
    pub(super) fn apply_button(
        &mut self,
        btn: super::state::BtnId,
        show_hud: bool,
        effects: &mut Vec<super::state::DeckEffect>,
    ) {
        use super::i18n::deck_strings;
        use super::state::{BtnId, DeckEffect, View};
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
                self.settings.capturing_hotkey = None;
                self.view = View::Setup;
                self.focus_btn = None;
            }
            BtnId::OpenSettings => {
                self.settings.capturing_hotkey = None;
                self.view = View::Settings;
                self.focus_btn = None;
            }
            BtnId::SettingsBack => {
                self.settings.capturing_hotkey = None;
                self.view = View::Control;
                self.focus_btn = None;
            }
            BtnId::SettingsTabDictate => {
                self.settings.capturing_hotkey = None;
                self.settings.tab = SettingsTab::DictateHotkeys;
                self.focus_btn = None;
            }
            BtnId::SettingsTabAudio => {
                self.settings.capturing_hotkey = None;
                self.settings.tab = SettingsTab::AudioModels;
                self.focus_btn = None;
            }
            BtnId::ToggleDictate => effects.push(DeckEffect::ToggleDictate),
            BtnId::SetDictateEngine => {
                self.settings.prefs.dictate_engine = self.settings.prefs.dictate_engine.toggle();
                effects.push(DeckEffect::PersistPrefs);
                effects.push(DeckEffect::RestartDictateIfRunning);
            }
            BtnId::SetDictateGesture => {
                self.settings.prefs.dictate_gesture = self.settings.prefs.dictate_gesture.cycle();
                effects.push(DeckEffect::PersistPrefs);
                effects.push(DeckEffect::RestartDictateIfRunning);
            }
            BtnId::SetDictateHud => {
                self.settings.prefs.dictate_hud = !self.settings.prefs.dictate_hud;
                effects.push(DeckEffect::PersistPrefs);
                effects.push(DeckEffect::RestartDictateIfRunning);
            }
            BtnId::HkFilter => self.settings.capturing_hotkey = Some(HotkeySlot::ToggleFilter),
            BtnId::HkMode => self.settings.capturing_hotkey = Some(HotkeySlot::CycleMode),
            BtnId::HkMute => self.settings.capturing_hotkey = Some(HotkeySlot::ToggleMute),
            BtnId::HkAtt => self.settings.capturing_hotkey = Some(HotkeySlot::CycleAtt),
            BtnId::HkDictate => self.settings.capturing_hotkey = Some(HotkeySlot::ToggleDictate),
            BtnId::ResetHotkeys => {
                self.settings.capturing_hotkey = None;
                self.settings.prefs.reset_default_hotkeys();
                self.toast_ok = true;
                self.toast_text = if self.lang == Lang::Vi {
                    "Đã khôi phục phím tắt mặc định.".into()
                } else {
                    "Restored default shortcuts.".into()
                };
                self.toast_ttl = 4.0;
                effects.push(DeckEffect::PersistPrefs);
                effects.push(DeckEffect::RebindHotkeys);
                effects.push(DeckEffect::RefreshTray);
            }
            BtnId::SetMicDevice => {
                self.settings.cycle_mic_device();
                effects.push(DeckEffect::PersistPrefs);
                effects.push(DeckEffect::SyncMicDevice);
                effects.push(DeckEffect::RestartDictateIfRunning);
            }
            BtnId::SetCoughGuard | BtnId::QuickCoughGuard => {
                self.control.cough_guard = !self.control.cough_guard;
                self.settings.prefs.cough_guard = self.control.cough_guard;
                effects.push(DeckEffect::PersistPrefs);
                self.commit_control(show_hud, effects);
            }
            BtnId::SetModelSlot => {
                if self.settings.has_h4_models {
                    let next = u8::from(self.control.model_slot == 0);
                    self.control.model_slot = next;
                    self.settings.prefs.model_slot = next;
                    effects.push(DeckEffect::PersistPrefs);
                    self.commit_control(show_hud, effects);
                } else {
                    self.toast_ok = false;
                    self.toast_text = if self.lang == Lang::Vi {
                        "Chưa có gói trọng số H4 Beta trên máy này.".into()
                    } else {
                        "H4 Beta weights folder (ll_h4) not found on this PC.".into()
                    };
                    self.toast_ttl = 5.0;
                }
            }
            BtnId::SetAutostart => {
                self.settings.prefs.autostart = !self.settings.prefs.autostart;
                effects.push(DeckEffect::PersistPrefs);
                effects.push(DeckEffect::SyncAutostart);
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
            BtnId::ModeSingV7 => {
                self.control.mode = 3;
                self.control.enabled = true;
                self.mode_pill.set_target(3.0);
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
}

pub fn short_mic_name(raw: &str) -> String {
    let mut s = raw.trim();
    for prefix in [
        "Microphone Array (",
        "Microphone (",
        "Headset Microphone (",
        "Micro (",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim_end_matches(')').trim();
            break;
        }
    }
    let clean = if s.ends_with(" Au") || s.ends_with(" Aud") || s.ends_with(" Audi") {
        let base = s.rsplit_once(' ').map_or(s, |(h, _)| h);
        format!("{base} Audio")
    } else {
        s.to_string()
    };
    if clean.chars().count() <= 22 {
        clean
    } else {
        let mut out: String = clean.chars().take(21).collect();
        out.push('…');
        out
    }
}

#[allow(clippy::too_many_arguments)]
pub fn format_live_telemetry_sub(
    audio_source: super::state::AudioSource,
    mic_name: &str,
    in_db: f32,
    out_db: f32,
    reduction_db: f32,
    proc_ms: f32,
    lang: Lang,
    str_t: super::i18n::DeckStrings,
) -> String {
    let vi = lang == Lang::Vi;
    match audio_source {
        super::state::AudioSource::VstLive => {
            if in_db > -68.0 {
                if vi {
                    format!("VST trực tiếp · Vào {:.0} → Ra {:.0} dB", in_db, out_db)
                } else {
                    format!("Live VST · In {:.0} → Out {:.0} dB", in_db, out_db)
                }
            } else {
                str_t.sub_active_live.to_string()
            }
        }
        super::state::AudioSource::LocalMic => {
            let name = if mic_name.is_empty() {
                if vi {
                    "Micro mặc định"
                } else {
                    "Default mic"
                }
                .to_string()
            } else {
                short_mic_name(mic_name)
            };
            if proc_ms > 0.05 {
                if vi {
                    format!("{name} · Giảm {:.0} dB · {:.1} ms", reduction_db, proc_ms)
                } else {
                    format!("{name} · Cut {:.0} dB · {:.1} ms", reduction_db, proc_ms)
                }
            } else {
                format!("{name} · {:.0} dBFS", in_db)
            }
        }
        super::state::AudioSource::Idle => str_t.sub_active_wait.to_string(),
    }
}
