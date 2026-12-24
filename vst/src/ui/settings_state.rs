//! Pure deterministic Settings & Dictation state slice for `DeckModel`.

#![forbid(unsafe_code)]

use crate::domain::{
    AppPrefs, DictateEnginePref, DictateGesturePref, HotkeySlot, HotkeySpec, Lang,
    MODEL_SLOT_H4_BETA, MODEL_SLOT_P47_B1, MODEL_SLOT_P47_C1, MODEL_SLOT_STOCK, ModelSlot,
};

use super::i18n::deck_strings;
use super::state::{AudioSource, BtnId, DeckEffect, DeckModel, View};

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
    pub has_p47_c1: bool,
    pub has_p47_b1: bool,
    pub has_voiceprint: bool,
    pub has_campp: bool,
    pub has_campp_enrolled: bool,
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
            has_p47_c1: false,
            has_p47_b1: false,
            has_voiceprint: false,
            has_campp: false,
            has_campp_enrolled: false,
        }
    }
}

impl SettingsModel {
    pub fn has_model_slot(&self, slot: u8) -> bool {
        match slot {
            MODEL_SLOT_STOCK => true,
            MODEL_SLOT_H4_BETA => self.has_h4_models,
            MODEL_SLOT_P47_C1 => self.has_p47_c1,
            MODEL_SLOT_P47_B1 => self.has_p47_b1,
            _ => false,
        }
    }

    pub fn effective_slot(&self, requested: u8) -> ModelSlot {
        if self.has_model_slot(requested) {
            ModelSlot::from_u8(requested)
        } else {
            ModelSlot::Stock
        }
    }

    pub fn next_installed_slot(&self, current: u8) -> Option<u8> {
        let order = [
            MODEL_SLOT_STOCK,
            MODEL_SLOT_H4_BETA,
            MODEL_SLOT_P47_C1,
            MODEL_SLOT_P47_B1,
        ];
        let avail: Vec<u8> = order
            .into_iter()
            .filter(|&s| self.has_model_slot(s))
            .collect();
        if avail.len() <= 1 {
            return None;
        }
        let pos = avail.iter().position(|&s| s == current).unwrap_or(0);
        Some(avail[(pos + 1) % avail.len()])
    }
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
            _ => self.prefs.mic_device.clear(),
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

impl DeckModel {
    pub(super) fn apply_button(
        &mut self,
        btn: BtnId,
        show_hud: bool,
        effects: &mut Vec<DeckEffect>,
    ) {
        if self.apply_nav_and_setup_btn(btn, effects) {
            return;
        }
        if self.apply_settings_btn(btn, show_hud, effects) {
            return;
        }
        self.apply_audio_control_btn(btn, show_hud, effects);
    }

    fn apply_nav_and_setup_btn(&mut self, btn: BtnId, effects: &mut Vec<DeckEffect>) -> bool {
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
            BtnId::SetupRowModels | BtnId::SetupRowDriver | BtnId::SetupRowPlugin => {
                if self.action_busy.is_none() {
                    self.action_busy = Some(btn);
                    effects.push(match btn {
                        BtnId::SetupRowModels => DeckEffect::VerifyOrInstallModels,
                        BtnId::SetupRowDriver => DeckEffect::DriverAction,
                        _ => DeckEffect::ConnectFilter,
                    });
                }
            }
            BtnId::HideTray => effects.push(DeckEffect::HideToTray),
            BtnId::Quit => effects.push(DeckEffect::QuitApp),
            _ => return false,
        }
        true
    }

    fn apply_settings_btn(
        &mut self,
        btn: BtnId,
        show_hud: bool,
        effects: &mut Vec<DeckEffect>,
    ) -> bool {
        match btn {
            BtnId::SettingsTabDictate | BtnId::SettingsTabAudio => {
                self.settings.capturing_hotkey = None;
                self.settings.tab = if btn == BtnId::SettingsTabAudio {
                    SettingsTab::AudioModels
                } else {
                    SettingsTab::DictateHotkeys
                };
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
            BtnId::SetAutostart => {
                self.settings.prefs.autostart = !self.settings.prefs.autostart;
                effects.push(DeckEffect::PersistPrefs);
                effects.push(DeckEffect::SyncAutostart);
            }
            _ => return self.apply_audio_settings_btn(btn, show_hud, effects),
        }
        true
    }

    fn apply_audio_settings_btn(
        &mut self,
        btn: BtnId,
        show_hud: bool,
        effects: &mut Vec<DeckEffect>,
    ) -> bool {
        match btn {
            BtnId::SetCoughGuard | BtnId::QuickCoughGuard => {
                self.control.cough_guard = !self.control.cough_guard;
                self.settings.prefs.cough_guard = self.control.cough_guard;
                effects.push(DeckEffect::PersistPrefs);
                self.commit_control(show_hud, effects);
            }
            BtnId::SetStrictGate | BtnId::QuickStrictGate => {
                self.control.strict_gate = !self.control.strict_gate;
                if self.control.strict_gate {
                    self.control.cough_guard = true;
                    self.settings.prefs.cough_guard = true;
                }
                self.settings.prefs.strict_gate = self.control.strict_gate;
                effects.push(DeckEffect::PersistPrefs);
                self.commit_control(show_hud, effects);
            }
            BtnId::SetVoiceLock | BtnId::QuickVoiceLock => {
                if !self.control.voice_lock && !self.settings.has_voiceprint {
                    self.toast_ok = true;
                    self.toast_text = if self.lang == Lang::Vi {
                        "Chưa có mẫu giọng — đang thu 5 giây trong RAM, hãy nói bình thường..."
                            .into()
                    } else {
                        "No voiceprint yet — recording 5 s in RAM, speak normally...".into()
                    };
                    self.toast_ttl = 7.0;
                    effects.push(DeckEffect::StartVoiceEnroll);
                } else {
                    self.control.voice_lock = !self.control.voice_lock;
                    self.settings.prefs.voice_lock = self.control.voice_lock;
                    effects.push(DeckEffect::PersistPrefs);
                    self.commit_control(show_hud, effects);
                }
            }
            BtnId::EnrollVoice => {
                self.toast_ok = true;
                self.toast_text = if self.lang == Lang::Vi {
                    "Đang học giọng nói 5 giây (chỉ trong RAM) — hãy nói liên tục...".into()
                } else {
                    "Enrolling voice for 5 s (RAM only) — speak steadily...".into()
                };
                self.toast_ttl = 7.0;
                effects.push(DeckEffect::StartVoiceEnroll);
            }
            BtnId::SetModelSlot => {
                if let Some(next) = self.settings.next_installed_slot(self.control.model_slot) {
                    self.control.model_slot = next;
                    self.settings.prefs.model_slot = next;
                    self.settings.prefs.model_slot_explicit = true;
                    effects.push(DeckEffect::PersistPrefs);
                    self.commit_control(show_hud, effects);
                } else {
                    self.toast_ok = false;
                    self.toast_text = if self.lang == Lang::Vi {
                        "Chưa có gói trọng số nâng cao (H4 / P47) trên máy này.".into()
                    } else {
                        "No optional weights (H4 / P47) found on this PC.".into()
                    };
                    self.toast_ttl = 5.0;
                }
            }
            _ => return false,
        }
        true
    }

    fn apply_audio_control_btn(
        &mut self,
        btn: BtnId,
        show_hud: bool,
        effects: &mut Vec<DeckEffect>,
    ) {
        match btn {
            BtnId::MicAudition => effects.push(DeckEffect::ToggleMicAudition),
            BtnId::AuditionPlayRaw => effects.push(DeckEffect::ToggleAuditionPlayRaw),
            BtnId::AuditionPlayClean => effects.push(DeckEffect::ToggleAuditionPlayClean),
            BtnId::ToggleFilter => {
                self.control.enabled = !self.control.enabled;
                self.commit_control(show_hud, effects);
            }
            BtnId::ToggleMute => {
                self.control.muted = !self.control.muted;
                self.commit_control(true, effects);
            }
            BtnId::ModeSpeech | BtnId::ModeUniv | BtnId::ModeSing | BtnId::ModeSingV7 => {
                let mode = match btn {
                    BtnId::ModeSpeech => 0,
                    BtnId::ModeUniv => 1,
                    BtnId::ModeSing => 2,
                    _ => 3,
                };
                self.control.mode = mode;
                self.control.enabled = true;
                self.mode_pill.set_target(mode as f32);
                self.commit_control(show_hud, effects);
            }
            BtnId::AttMax | BtnId::AttNat | BtnId::AttLight => {
                let (lim, idx) = match btn {
                    BtnId::AttMax => (1.0, 0.0),
                    BtnId::AttNat => ((20.0 - 6.0) / 94.0, 1.0),
                    _ => ((12.0 - 6.0) / 94.0, 2.0),
                };
                self.control.att_lim = lim;
                self.att_pill.set_target(idx);
                self.commit_control(show_hud, effects);
            }
            _ => {}
        }
    }

    pub(super) fn handle_voice_enroll_finished(
        &mut self,
        ok: bool,
        voiced_hops: u32,
        effects: &mut Vec<DeckEffect>,
    ) {
        let vi = self.lang == Lang::Vi;
        if ok {
            self.settings.has_voiceprint = true;
            if self.settings.has_campp {
                self.settings.has_campp_enrolled = true;
            }
            self.control.vp_seq = self.control.vp_seq.wrapping_add(1).max(1);
            self.control.voice_lock = true;
            self.settings.prefs.voice_lock = true;
            self.toast_ok = true;
            self.toast_text = if vi {
                format!(
                    "Đã khóa giọng bạn ({:.1}s thoại, RAM) · Chỉ giọng bạn đã bật!",
                    voiced_hops as f32 * 0.01
                )
            } else {
                format!(
                    "Voice enrolled ({:.1}s voiced, RAM) · Voice Lock active!",
                    voiced_hops as f32 * 0.01
                )
            };
            self.toast_ttl = 6.0;
            effects.push(DeckEffect::PersistPrefs);
            self.commit_control(true, effects);
        } else {
            self.toast_ok = false;
            self.toast_text = if vi {
                "Không nghe rõ giọng nói trong 5 giây — hãy nói gần micro rồi thử lại.".into()
            } else {
                "Voice not loud enough in 5 s — speak near your mic and retry.".into()
            };
            self.toast_ttl = 6.0;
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
    audio_source: AudioSource,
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
        AudioSource::VstLive => {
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
        AudioSource::LocalMic => {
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
        AudioSource::Idle => str_t.sub_active_wait.to_string(),
    }
}
