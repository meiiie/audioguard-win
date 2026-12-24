//! Pure UI event, action, and view-model data types for AudioGuard Desktop (`DeckModel`).

#![forbid(unsafe_code)]

use crate::domain::{HotkeySpec, LiveControlState};

pub use super::settings_state::{DictateUiState, SettingsModel, SettingsTab};
pub use super::setup_state::{
    InstalledLifecycle, SetupMotion, SetupPhase, SetupSnapshot, SystemStatus, att_index,
    peak_to_norm,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum View {
    Welcome,
    Setup,
    Control,
    Settings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BtnId {
    ToggleLang,
    ToggleTheme,
    WelcomeStart,
    WelcomeSkip,
    DotWelcome,
    DotSetup,
    SetupBack,
    SetupRowModels,
    SetupRowDriver,
    SetupRowPlugin,
    SetupAutoAll,
    SetupDone,
    OpenSetup,
    OpenSettings,
    MicAudition,
    AuditionPlayRaw,
    AuditionPlayClean,
    ToggleFilter,
    ToggleMute,
    ToggleDictate,
    HideTray,
    ModeSpeech,
    ModeUniv,
    ModeSing,
    ModeSingV7,
    AttMax,
    AttNat,
    AttLight,
    QuickCoughGuard,
    QuickStrictGate,
    QuickVoiceLock,
    Quit,
    SettingsBack,
    SettingsTabDictate,
    SettingsTabAudio,
    SetDictateEngine,
    SetDictateGesture,
    SetDictateHud,
    HkFilter,
    HkMode,
    HkMute,
    HkAtt,
    HkDictate,
    ResetHotkeys,
    SetMicDevice,
    SetCoughGuard,
    SetStrictGate,
    SetVoiceLock,
    EnrollVoice,
    SetModelSlot,
    SetAutostart,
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
    BtnId::OpenSetup,
    BtnId::OpenSettings,
    BtnId::ToggleLang,
    BtnId::ToggleTheme,
    BtnId::AuditionPlayRaw,
    BtnId::AuditionPlayClean,
    BtnId::MicAudition,
    BtnId::ToggleFilter,
    BtnId::ToggleMute,
    BtnId::ToggleDictate,
    BtnId::ModeSpeech,
    BtnId::ModeUniv,
    BtnId::ModeSing,
    BtnId::ModeSingV7,
    BtnId::AttMax,
    BtnId::AttNat,
    BtnId::AttLight,
    BtnId::QuickStrictGate,
    BtnId::QuickVoiceLock,
    BtnId::SetModelSlot,
    BtnId::HideTray,
    BtnId::Quit,
];

pub const SETTINGS_DICTATE_TAB_ORDER: &[BtnId] = &[
    BtnId::SettingsBack,
    BtnId::ToggleLang,
    BtnId::ToggleTheme,
    BtnId::SettingsTabDictate,
    BtnId::SettingsTabAudio,
    BtnId::ToggleDictate,
    BtnId::SetDictateEngine,
    BtnId::SetDictateGesture,
    BtnId::SetDictateHud,
    BtnId::ResetHotkeys,
    BtnId::HkFilter,
    BtnId::HkMode,
    BtnId::HkMute,
    BtnId::HkAtt,
    BtnId::HkDictate,
];

pub const SETTINGS_AUDIO_TAB_ORDER: &[BtnId] = &[
    BtnId::SettingsBack,
    BtnId::ToggleLang,
    BtnId::ToggleTheme,
    BtnId::SettingsTabDictate,
    BtnId::SettingsTabAudio,
    BtnId::SetMicDevice,
    BtnId::SetModelSlot,
    BtnId::SetCoughGuard,
    BtnId::SetStrictGate,
    BtnId::SetVoiceLock,
    BtnId::EnrollVoice,
    BtnId::SetAutostart,
    BtnId::OpenSetup,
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
    EnrollingVoice {
        elapsed_s: f32,
        max_s: f32,
    },
    Ready {
        duration_s: f32,
        cut_db: f32,
    },
    PlayingRaw {
        progress: f32,
        duration_s: f32,
        cut_db: f32,
    },
    PlayingClean {
        progress: f32,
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
    pub cough_active: bool,
    pub limiter_active: bool,
    pub voice_lock_active: bool,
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
            cough_active: false,
            limiter_active: false,
            voice_lock_active: false,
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
    Click(BtnId, f32, f32),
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
    HotkeyToggleDictate,
    CaptureHotkey(HotkeySpec),
    DictateStateChanged(DictateUiState),
    AvailableMicsUpdated {
        mics: Vec<String>,
        has_h4: bool,
        has_p47_c1: bool,
        has_p47_b1: bool,
        has_voiceprint: bool,
        has_campp: bool,
        has_campp_enrolled: bool,
    },
    VoiceEnrollFinished {
        ok: bool,
        voiced_hops: u32,
    },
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
    RebindHotkeys,
    SyncAutostart,
    SyncMicDevice,
    ToggleDictate,
    RestartDictateIfRunning,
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
    StartVoiceEnroll,
    QuitApp,
}
