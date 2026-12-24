//! Application-layer live telemetry frame assembly, background setup action channel,
//! and deterministic `--demo-*` visual QA state overrides.

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;

use super::live_mic::{AuditionState, LiveMicMonitor};
use super::setup_actions::{ActionOutcome, SetupAction, execute_setup_action};
use crate::domain::{Lang, LiveTelemetry, MODEL_SLOT_P47_C1};
use crate::ui::settings_state::{DictateUiState, SettingsTab};
use crate::ui::state::{AudioSource, AuditionUi, BtnId, DeckModel, LiveFrame, View};

#[derive(Default)]
pub struct ActionChannel {
    progress: Arc<Mutex<Option<String>>>,
    outcome: Arc<Mutex<Option<ActionOutcome>>>,
}

impl ActionChannel {
    pub fn spawn(&self, action: SetupAction, app_dir: PathBuf, lang: Lang) {
        let prog = Arc::clone(&self.progress);
        let out = Arc::clone(&self.outcome);
        let _ = thread::Builder::new()
            .name("ag-action".into())
            .spawn(move || {
                let res = execute_setup_action(action, &app_dir, lang, &prog);
                if let Ok(mut g) = prog.lock() {
                    *g = None;
                }
                if let Ok(mut g) = out.lock() {
                    *g = Some(res);
                }
            });
    }

    pub fn take_progress(&self) -> Option<String> {
        self.progress.lock().ok().and_then(|mut g| g.take())
    }

    pub fn take_outcome(&self) -> Option<ActionOutcome> {
        self.outcome.lock().ok().and_then(|mut g| g.take())
    }
}

fn map_audition_ui(state: AuditionState) -> AuditionUi {
    match state {
        AuditionState::Idle => AuditionUi::Idle,
        AuditionState::Recording { elapsed_s, max_s } => AuditionUi::Recording { elapsed_s, max_s },
        AuditionState::EnrollingVoice { elapsed_s, max_s } => {
            AuditionUi::EnrollingVoice { elapsed_s, max_s }
        }
        AuditionState::Ready { duration_s, cut_db } => AuditionUi::Ready { duration_s, cut_db },
        AuditionState::PlayingRaw {
            progress,
            duration_s,
            cut_db,
        } => AuditionUi::PlayingRaw {
            progress,
            duration_s,
            cut_db,
        },
        AuditionState::PlayingClean {
            progress,
            duration_s,
            cut_db,
        } => AuditionUi::PlayingClean {
            progress,
            duration_s,
            cut_db,
        },
    }
}

fn demo_live_frame(dt: f32, poll_count: u32, audition: AuditionUi, rm: bool) -> LiveFrame {
    let t = poll_count as f32 * 0.12;
    let p = (0.46 + 0.36 * t.sin().abs() + 0.14 * (t * 2.3).cos().abs()).min(0.95);
    LiveFrame {
        dt,
        in_peak: p,
        out_peak: p * 0.72,
        in_db: -18.0,
        out_db: -24.0,
        reduction_db: 18.4,
        proc_ms: 3.6,
        cough_active: poll_count % 20 < 4,
        limiter_active: false,
        voice_lock_active: poll_count % 20 >= 10 && poll_count % 20 < 15,
        bands: [0.0; 37],
        has_real_bands: false,
        has_engine: true,
        source: AudioSource::VstLive,
        audition,
        reduced_motion: rm,
    }
}

fn vst_telemetry_frame(dt: f32, t: LiveTelemetry, audition: AuditionUi, rm: bool) -> LiveFrame {
    let to_db = |pk: f32| {
        if pk > 1e-5 {
            (20.0 * pk.log10()).clamp(-72.0, 0.0)
        } else {
            -72.0
        }
    };
    let in_db = to_db(t.in_peak);
    let out_db = to_db(t.out_peak);
    let gr = t.gr_db().max((in_db - out_db).max(0.0));
    LiveFrame {
        dt,
        in_peak: t.in_peak,
        out_peak: t.out_peak,
        in_db,
        out_db,
        reduction_db: gr,
        proc_ms: 0.0,
        cough_active: t.cough_active,
        limiter_active: t.limiter_active,
        voice_lock_active: t.voice_lock_active,
        bands: [0.0; 37],
        has_real_bands: false,
        has_engine: t.has_models,
        source: AudioSource::VstLive,
        audition,
        reduced_motion: rm,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn sample_live_frame(
    dt: f32,
    poll_count: u32,
    demo_live: bool,
    visible: bool,
    reduced_motion: bool,
    telem: Option<LiveTelemetry>,
    live_mic: Option<&LiveMicMonitor>,
    cur_audition: AuditionUi,
) -> (LiveFrame, Option<String>) {
    let rm = reduced_motion || !visible;
    let mic_snap = live_mic.map(LiveMicMonitor::snapshot);
    let mic_aud = mic_snap
        .as_ref()
        .map_or(cur_audition, |s| map_audition_ui(s.audition));
    let aud_active = matches!(
        mic_aud,
        AuditionUi::Recording { .. }
            | AuditionUi::EnrollingVoice { .. }
            | AuditionUi::PlayingRaw { .. }
            | AuditionUi::PlayingClean { .. }
    );
    if demo_live {
        return (demo_live_frame(dt, poll_count, mic_aud, rm), None);
    }
    if !aud_active && let Some(t) = telem {
        return (vst_telemetry_frame(dt, t, mic_aud, rm), None);
    }
    if let Some(snap) = mic_snap {
        let mic_name = (!snap.mic_name.is_empty()).then_some(snap.mic_name);
        let frame = LiveFrame {
            dt,
            in_peak: snap.in_peak,
            out_peak: snap.out_peak,
            in_db: snap.in_db,
            out_db: snap.out_db,
            reduction_db: snap.reduction_db,
            proc_ms: snap.proc_ms,
            cough_active: snap.cough_active,
            limiter_active: snap.limiter_active,
            voice_lock_active: snap.voice_lock_active,
            bands: snap.bands,
            has_real_bands: snap.mic_active || aud_active,
            has_engine: snap.has_engine,
            source: if snap.mic_active {
                AudioSource::LocalMic
            } else {
                AudioSource::Idle
            },
            audition: mic_aud,
            reduced_motion: rm,
        };
        return (frame, mic_name);
    }
    (
        LiveFrame {
            dt,
            audition: cur_audition,
            reduced_motion: rm,
            ..LiveFrame::default()
        },
        None,
    )
}

pub fn apply_demo_flags(model: &mut DeckModel, args: &[String]) {
    let has = |f: &str| args.iter().any(|a| a == f);
    if has("--demo-paused") {
        model.control.enabled = false;
        model.control.muted = false;
    }
    if has("--demo-muted") {
        model.control.muted = true;
    }
    if has("--demo-setup-fresh") || has("--demo-setup-need-mic") || has("--demo-setup-busy") {
        model.sys.models_ready = true;
        model.sys.eq_apo_installed = !has("--demo-setup-fresh");
        model.sys.eq_apo_mic_hooked = false;
        model.sys.eq_apo_connected = false;
        model.sys.obs_connected = false;
    }
    if has("--demo-setup-busy") {
        model.action_busy = Some(BtnId::SetupAutoAll);
        model.toast_ok = true;
        model.toast_text = if model.lang == Lang::Vi {
            "Đang tự động chọn micro mặc định (Microphone Array)...".into()
        } else {
            "Auto-selecting default microphone (Microphone Array)...".into()
        };
    }
    if has("--demo-audition-ready") {
        model.audition = AuditionUi::Ready {
            duration_s: 6.4,
            cut_db: 18.6,
        };
        model.has_engine = true;
        model.wave.voice_amp = 0.56;
        model.wave.noise_amp = 0.24;
    }
    if has("--demo-audition-clean") {
        model.audition = AuditionUi::PlayingClean {
            progress: 0.62,
            duration_s: 6.4,
            cut_db: 18.6,
        };
        model.has_engine = true;
        model.wave.voice_amp = 0.72;
        model.wave.noise_amp = 0.14;
    }
    if has("--demo-live") {
        model.vst_live = true;
        model.wave.voice_amp = 0.78;
        model.wave.noise_amp = 0.42;
        model.meter.step_gr(18.4, true, false, 0.033, false);
    }
    apply_demo_p47_and_settings(model, &has);
}

fn apply_demo_p47_and_settings(model: &mut DeckModel, has: &impl Fn(&str) -> bool) {
    if has("--demo-p47-voicelock") {
        model.vst_live = true;
        model.control.model_slot = MODEL_SLOT_P47_C1;
        model.settings.prefs.model_slot = MODEL_SLOT_P47_C1;
        model.control.strict_gate = true;
        model.settings.prefs.strict_gate = true;
        model.control.voice_lock = true;
        model.settings.prefs.voice_lock = true;
        model.settings.has_h4_models = true;
        model.settings.has_p47_c1 = true;
        model.settings.has_p47_b1 = true;
        model.settings.has_voiceprint = true;
        model.settings.has_campp = true;
        model.settings.has_campp_enrolled = true;
        model.wave.voice_amp = 0.76;
        model.wave.noise_amp = 0.36;
        model.meter.step_gr(22.6, false, false, 0.033, false);
        model.meter.step_voice_lock(true, 0.033);
    }
    if has("--demo-dictate-on") {
        model.settings.dictate_state = DictateUiState::Running;
        model.control.mode = 3;
        model.mode_pill.set_target(3.0);
        model.mode_pill.value = 3.0;
        model.settings.has_h4_models = true;
        model.settings.has_p47_c1 = true;
        model.settings.has_p47_b1 = true;
    }
    if has("--demo-settings-hotkeys") {
        model.view = View::Settings;
        model.settings.tab = SettingsTab::DictateHotkeys;
        model.settings.dictate_state = DictateUiState::Running;
    }
    if has("--demo-settings-audio") {
        model.view = View::Settings;
        model.settings.tab = SettingsTab::AudioModels;
        model.settings.has_h4_models = true;
        model.settings.has_p47_c1 = true;
        model.settings.has_p47_b1 = true;
        model.settings.has_voiceprint = true;
        model.settings.has_campp = true;
        model.settings.has_campp_enrolled = true;
        model.control.model_slot = MODEL_SLOT_P47_C1;
        model.settings.prefs.model_slot = MODEL_SLOT_P47_C1;
        model.control.strict_gate = true;
        model.settings.prefs.strict_gate = true;
        model.control.voice_lock = true;
        model.settings.prefs.voice_lock = true;
        model.mic_name = "Realtek(R) Audio".into();
        model.sys.models_ready = true;
        model.sys.eq_apo_installed = true;
        model.sys.eq_apo_mic_hooked = true;
        model.sys.eq_apo_connected = true;
    }
}
