//! Pure, deterministic persistent preferences, appearance enums, and global hotkey bindings.
//!
//! Backward compatible with legacy `prefs.ini` files containing only `lang=` and `theme=`.

#![forbid(unsafe_code)]

use super::audio_types::MODEL_SLOT_MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Lang {
    #[default]
    Vi,
    En,
}

impl Lang {
    pub const fn toggle(self) -> Self {
        match self {
            Self::Vi => Self::En,
            Self::En => Self::Vi,
        }
    }

    pub const fn code(self) -> &'static str {
        match self {
            Self::Vi => "VI",
            Self::En => "EN",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "vi" | "vn" | "vi-vn" | "vietnamese" => Some(Self::Vi),
            "en" | "en-us" | "en-gb" | "english" => Some(Self::En),
            _ => None,
        }
    }

    /// Detect Vietnamese from Windows `LANGID` primary language ID (`0x2A` = Vietnamese).
    pub const fn from_win32_langid(lang_id: u16) -> Self {
        if (lang_id & 0x03FF) == 0x002A {
            Self::Vi
        } else {
            Self::En
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThemePref {
    #[default]
    Auto,
    Dark,
    Light,
}

impl ThemePref {
    pub const fn resolve_is_light(self, os_light: bool) -> bool {
        match self {
            Self::Auto => os_light,
            Self::Dark => false,
            Self::Light => true,
        }
    }

    pub const fn toggle_from(self, os_light: bool) -> Self {
        if self.resolve_is_light(os_light) {
            Self::Dark
        } else {
            Self::Light
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Dark => "dark",
            Self::Light => "light",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "system" => Some(Self::Auto),
            "dark" => Some(Self::Dark),
            "light" => Some(Self::Light),
            _ => None,
        }
    }
}

pub const MOD_BIT_ALT: u32 = 0x0001;
pub const MOD_BIT_CTRL: u32 = 0x0002;
pub const MOD_BIT_SHIFT: u32 = 0x0004;

pub const VK_F1: u32 = 0x70;
pub const VK_F12: u32 = 0x7B;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotkeySlot {
    ToggleFilter = 0,
    CycleMode = 1,
    ToggleMute = 2,
    CycleAtt = 3,
    ToggleDictate = 4,
}

impl HotkeySlot {
    pub const ALL: [Self; 5] = [
        Self::ToggleFilter,
        Self::CycleMode,
        Self::ToggleMute,
        Self::CycleAtt,
        Self::ToggleDictate,
    ];

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn key_name(self) -> &'static str {
        match self {
            Self::ToggleFilter => "hk_filter",
            Self::CycleMode => "hk_mode",
            Self::ToggleMute => "hk_mute",
            Self::CycleAtt => "hk_att",
            Self::ToggleDictate => "hk_dictate",
        }
    }

    pub const fn default_spec(self) -> HotkeySpec {
        let ca = MOD_BIT_CTRL | MOD_BIT_ALT;
        match self {
            Self::ToggleFilter => HotkeySpec {
                mods: ca,
                vk: b'N' as u32,
            },
            Self::CycleMode => HotkeySpec {
                mods: ca,
                vk: b'S' as u32,
            },
            Self::ToggleMute => HotkeySpec {
                mods: ca,
                vk: b'M' as u32,
            },
            Self::CycleAtt => HotkeySpec {
                mods: ca,
                vk: b'A' as u32,
            },
            Self::ToggleDictate => HotkeySpec {
                mods: ca,
                vk: b'D' as u32,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HotkeySpec {
    pub mods: u32,
    pub vk: u32,
}

impl HotkeySpec {
    /// Validate & build a hotkey captured from keyboard input.
    /// Allows F1..F12 with or without modifiers, and A..Z / 0..9 with Ctrl or Alt.
    pub const fn from_capture(ctrl: bool, alt: bool, shift: bool, vk: u32) -> Option<Self> {
        let mut mods = 0u32;
        if ctrl {
            mods |= MOD_BIT_CTRL;
        }
        if alt {
            mods |= MOD_BIT_ALT;
        }
        if shift {
            mods |= MOD_BIT_SHIFT;
        }
        let is_fn = vk >= VK_F1 && vk <= VK_F12;
        let is_alnum =
            (vk >= b'A' as u32 && vk <= b'Z' as u32) || (vk >= b'0' as u32 && vk <= b'9' as u32);
        if is_fn || (is_alnum && (ctrl || alt)) {
            return Some(Self { mods, vk });
        }
        None
    }

    /// Returns individual keycap tokens (e.g., `["Ctrl", "Alt", "N"]`) for tactile UI rendering.
    pub fn keycap_tokens(self) -> Vec<String> {
        let mut parts: Vec<String> = Vec::with_capacity(4);
        if (self.mods & MOD_BIT_CTRL) != 0 {
            parts.push("Ctrl".into());
        }
        if (self.mods & MOD_BIT_ALT) != 0 {
            parts.push("Alt".into());
        }
        if (self.mods & MOD_BIT_SHIFT) != 0 {
            parts.push("Shift".into());
        }
        parts.push(vk_to_label(self.vk));
        parts
    }

    pub fn format_label(self) -> String {
        self.keycap_tokens().join("+")
    }

    pub fn parse(raw: &str) -> Option<Self> {
        let mut ctrl = false;
        let mut alt = false;
        let mut shift = false;
        let mut vk = None;
        for tok in raw.split('+').map(str::trim).filter(|t| !t.is_empty()) {
            let up = tok.to_ascii_uppercase();
            match up.as_str() {
                "CTRL" | "CONTROL" => ctrl = true,
                "ALT" => alt = true,
                "SHIFT" => shift = true,
                _ => vk = label_to_vk(&up),
            }
        }
        Self::from_capture(ctrl, alt, shift, vk?)
    }
}

fn vk_to_label(vk: u32) -> String {
    if (VK_F1..=VK_F12).contains(&vk) {
        return format!("F{}", vk - VK_F1 + 1);
    }
    if (b'A' as u32..=b'Z' as u32).contains(&vk) || (b'0' as u32..=b'9' as u32).contains(&vk) {
        return ((vk as u8) as char).to_string();
    }
    format!("0x{vk:02X}")
}

fn label_to_vk(up: &str) -> Option<u32> {
    if let Some(rest) = up.strip_prefix('F')
        && let Ok(n) = rest.parse::<u32>()
        && (1..=12).contains(&n)
    {
        return Some(VK_F1 + n - 1);
    }
    let bytes = up.as_bytes();
    if bytes.len() == 1 && (bytes[0].is_ascii_uppercase() || bytes[0].is_ascii_digit()) {
        return Some(u32::from(bytes[0]));
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DictateEnginePref {
    #[default]
    ZipformerVi,
    AutoVi,
}

impl DictateEnginePref {
    pub const fn cli_arg(self) -> &'static str {
        match self {
            Self::ZipformerVi => "zipformer-vi",
            Self::AutoVi => "auto-vi",
        }
    }

    pub const fn toggle(self) -> Self {
        match self {
            Self::ZipformerVi => Self::AutoVi,
            Self::AutoVi => Self::ZipformerVi,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "zipformer-vi" | "zipformer" | "rust" => Some(Self::ZipformerVi),
            "auto-vi" | "auto" | "bilingual" => Some(Self::AutoVi),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DictateGesturePref {
    #[default]
    Hybrid,
    Toggle,
    Hold,
}

impl DictateGesturePref {
    pub const fn cli_arg(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::Toggle => "toggle",
            Self::Hold => "hold",
        }
    }

    pub const fn cycle(self) -> Self {
        match self {
            Self::Hybrid => Self::Toggle,
            Self::Toggle => Self::Hold,
            Self::Hold => Self::Hybrid,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "hybrid" => Some(Self::Hybrid),
            "toggle" => Some(Self::Toggle),
            "hold" => Some(Self::Hold),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppPrefs {
    pub lang: Option<Lang>,
    pub theme: Option<ThemePref>,
    pub hotkeys: [HotkeySpec; 5],
    pub dictate_engine: DictateEnginePref,
    pub dictate_gesture: DictateGesturePref,
    pub dictate_hud: bool,
    pub cough_guard: bool,
    pub strict_gate: bool,
    pub voice_lock: bool,
    pub model_slot: u8,
    pub model_slot_explicit: bool,
    pub mic_device: String,
    pub autostart: bool,
}

impl Default for AppPrefs {
    fn default() -> Self {
        Self {
            lang: None,
            theme: None,
            hotkeys: [
                HotkeySlot::ToggleFilter.default_spec(),
                HotkeySlot::CycleMode.default_spec(),
                HotkeySlot::ToggleMute.default_spec(),
                HotkeySlot::CycleAtt.default_spec(),
                HotkeySlot::ToggleDictate.default_spec(),
            ],
            dictate_engine: DictateEnginePref::ZipformerVi,
            dictate_gesture: DictateGesturePref::Hybrid,
            dictate_hud: true,
            cough_guard: true,
            strict_gate: true,
            voice_lock: false,
            model_slot: 0,
            model_slot_explicit: false,
            mic_device: String::new(),
            autostart: true,
        }
    }
}

impl AppPrefs {
    pub fn hotkey(&self, slot: HotkeySlot) -> HotkeySpec {
        self.hotkeys[slot.index()]
    }

    /// Assigns a new hotkey to `slot`, rejecting collisions with other slots.
    pub fn set_hotkey(&mut self, slot: HotkeySlot, spec: HotkeySpec) -> bool {
        let idx = slot.index();
        for (i, &existing) in self.hotkeys.iter().enumerate() {
            if i != idx && existing == spec {
                return false;
            }
        }
        self.hotkeys[idx] = spec;
        true
    }

    pub fn reset_default_hotkeys(&mut self) {
        for slot in HotkeySlot::ALL {
            self.hotkeys[slot.index()] = slot.default_spec();
        }
    }

    pub fn encode_ini(&self, lang: Lang, theme: ThemePref) -> String {
        let mut out = String::with_capacity(320);
        out.push_str(&format!("lang={}\n", lang.code()));
        out.push_str(&format!("theme={}\n", theme.as_str()));
        for slot in HotkeySlot::ALL {
            out.push_str(&format!(
                "{}={}\n",
                slot.key_name(),
                self.hotkeys[slot.index()].format_label()
            ));
        }
        out.push_str(&format!(
            "dictate_engine={}\n",
            self.dictate_engine.cli_arg()
        ));
        out.push_str(&format!(
            "dictate_gesture={}\n",
            self.dictate_gesture.cli_arg()
        ));
        out.push_str(&format!("dictate_hud={}\n", u8::from(self.dictate_hud)));
        out.push_str(&format!("cough_guard={}\n", u8::from(self.cough_guard)));
        out.push_str(&format!("strict_gate={}\n", u8::from(self.strict_gate)));
        out.push_str(&format!("voice_lock={}\n", u8::from(self.voice_lock)));
        out.push_str(&format!(
            "model_slot={}\n",
            self.model_slot.min(MODEL_SLOT_MAX)
        ));
        out.push_str(&format!("mic_device={}\n", self.mic_device.trim()));
        out.push_str(&format!("autostart={}\n", u8::from(self.autostart)));
        out
    }

    pub fn decode_ini(txt: &str) -> Self {
        let mut p = Self::default();
        for line in txt.lines() {
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            p.apply_ini_kv(k.trim(), v.trim());
        }
        p
    }

    fn apply_ini_kv(&mut self, key: &str, val: &str) {
        match key {
            "lang" => self.lang = Lang::parse(val),
            "theme" => self.theme = ThemePref::parse(val),
            "hk_filter" | "hk_mode" | "hk_mute" | "hk_att" | "hk_dictate" => {
                if let Some(h) = HotkeySpec::parse(val)
                    && let Some(slot) = HotkeySlot::ALL.into_iter().find(|s| s.key_name() == key)
                {
                    self.hotkeys[slot.index()] = h;
                }
            }
            "dictate_engine" => {
                if let Some(e) = DictateEnginePref::parse(val) {
                    self.dictate_engine = e;
                }
            }
            "dictate_gesture" => {
                if let Some(g) = DictateGesturePref::parse(val) {
                    self.dictate_gesture = g;
                }
            }
            "dictate_hud" => self.dictate_hud = parse_bool(val, true),
            "cough_guard" => self.cough_guard = parse_bool(val, true),
            "strict_gate" => self.strict_gate = parse_bool(val, true),
            "voice_lock" => self.voice_lock = parse_bool(val, false),
            "model_slot" => {
                if let Ok(n) = val.parse::<u8>() {
                    self.model_slot = n.min(MODEL_SLOT_MAX);
                    self.model_slot_explicit = true;
                }
            }
            "mic_device" => self.mic_device = val.to_string(),
            "autostart" => self.autostart = parse_bool(val, true),
            _ => {}
        }
    }
}

fn parse_bool(s: &str, default: bool) -> bool {
    match s.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        _ => default,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hotkey_format_parse_and_collision_guard() {
        let mut prefs = AppPrefs::default();
        assert_eq!(
            prefs.hotkey(HotkeySlot::ToggleDictate).format_label(),
            "Ctrl+Alt+D"
        );
        assert_eq!(
            prefs.hotkey(HotkeySlot::ToggleFilter).keycap_tokens(),
            vec!["Ctrl", "Alt", "N"]
        );
        let f9 = HotkeySpec::parse("F9").expect("F9 valid");
        assert_eq!(f9.format_label(), "F9");
        assert!(prefs.set_hotkey(HotkeySlot::ToggleDictate, f9));
        let dup = prefs.hotkey(HotkeySlot::ToggleMute);
        assert!(!prefs.set_hotkey(HotkeySlot::ToggleDictate, dup));
        assert!(HotkeySpec::from_capture(false, false, false, b'A' as u32).is_none());
    }

    #[test]
    fn ini_roundtrip_and_legacy_compat() {
        let legacy = AppPrefs::decode_ini("lang=EN\ntheme=dark\n");
        assert_eq!(legacy.lang, Some(Lang::En));
        assert_eq!(legacy.theme, Some(ThemePref::Dark));
        assert!(legacy.cough_guard);
        assert!(legacy.strict_gate);
        assert!(!legacy.model_slot_explicit);
        assert_eq!(legacy.dictate_engine, DictateEnginePref::ZipformerVi);

        let mut p = AppPrefs::default();
        let Some(k) = HotkeySpec::parse("Ctrl+Shift+K") else {
            panic!("valid hotkey");
        };
        p.set_hotkey(HotkeySlot::ToggleMute, k);
        p.dictate_engine = DictateEnginePref::AutoVi;
        p.dictate_gesture = DictateGesturePref::Hold;
        p.dictate_hud = false;
        p.cough_guard = false;
        p.strict_gate = true;
        p.voice_lock = true;
        p.model_slot = 2;
        p.mic_device = "Microphone Array (Realtek)".into();
        p.autostart = false;

        let decoded = AppPrefs::decode_ini(&p.encode_ini(Lang::Vi, ThemePref::Light));
        assert_eq!(decoded.lang, Some(Lang::Vi));
        assert_eq!(decoded.theme, Some(ThemePref::Light));
        assert_eq!(decoded.hotkeys, p.hotkeys);
        assert_eq!(decoded.dictate_engine, DictateEnginePref::AutoVi);
        assert_eq!(decoded.dictate_gesture, DictateGesturePref::Hold);
        assert!(!decoded.dictate_hud);
        assert!(!decoded.cough_guard);
        assert!(decoded.strict_gate);
        assert!(decoded.voice_lock);
        assert_eq!(decoded.model_slot, 2);
        assert_eq!(decoded.mic_device, p.mic_device);
        assert!(!decoded.autostart);
    }
}
