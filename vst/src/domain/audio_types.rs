//! Pure audio domain value objects and studio-grade ballistic meter physics.

#![forbid(unsafe_code)]

pub const MODEL_SLOT_STOCK: u8 = 0;
pub const MODEL_SLOT_H4_BETA: u8 = 1;
pub const MODEL_SLOT_P47_C1: u8 = 2;
pub const MODEL_SLOT_P47_B1: u8 = 3;
pub const MODEL_SLOT_MAX: u8 = MODEL_SLOT_P47_B1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModelSlot {
    #[default]
    Stock = 0,
    H4Beta = 1,
    P47C1 = 2,
    P47B1 = 3,
}

impl ModelSlot {
    pub fn from_u8(v: u8) -> Self {
        match v {
            MODEL_SLOT_H4_BETA => Self::H4Beta,
            MODEL_SLOT_P47_C1 => Self::P47C1,
            MODEL_SLOT_P47_B1 => Self::P47B1,
            _ => Self::Stock,
        }
    }

    pub fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn is_p47(self) -> bool {
        matches!(self, Self::P47C1 | Self::P47B1)
    }

    pub const fn short_tag(self) -> &'static str {
        match self {
            Self::Stock => "DFN3-LL",
            Self::H4Beta => "H4 Beta",
            Self::P47C1 => "P47_C1",
            Self::P47B1 => "P47_B1",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShieldMode {
    Speech = 0,
    #[default]
    Universal = 1,
    SingingV6 = 2,
    SingingV7 = 3,
}

impl ShieldMode {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Speech,
            1 => Self::Universal,
            2 => Self::SingingV6,
            _ => Self::SingingV7,
        }
    }

    pub fn from_param(v: f32) -> Self {
        if v < 0.20 {
            Self::Speech
        } else if v < 0.55 {
            Self::Universal
        } else if v < 0.85 {
            Self::SingingV6
        } else {
            Self::SingingV7
        }
    }

    pub fn to_param(self) -> f32 {
        match self {
            Self::Speech => 0.0,
            Self::Universal => 0.35,
            Self::SingingV6 => 0.70,
            Self::SingingV7 => 1.0,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Speech => "Speech",
            Self::Universal => "Univ",
            Self::SingingV6 => "SingV6",
            Self::SingingV7 => "SingV7",
        }
    }

    pub fn full_name(self) -> &'static str {
        match self {
            Self::Speech => "Speech (DFN3-LL)",
            Self::Universal => "Universal (v4.1)",
            Self::SingingV6 => "Singing (v6 SST)",
            Self::SingingV7 => "Singing Max (v7 MR-TSRC)",
        }
    }
}

/// Pure deterministic studio meter ballistics: instantaneous attack, gravity-weighted release,
/// and 1.2 s peak-hold indicator for Gain Reduction & input/output level instrumentation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeterBallistics {
    pub level_db: f32,
    pub peak_hold_db: f32,
    hold_timer_s: f32,
    fall_vel_db_s: f32,
    pub cough_led: f32,
    pub limit_led: f32,
    pub voice_lock_led: f32,
}

impl Default for MeterBallistics {
    fn default() -> Self {
        Self {
            level_db: 0.0,
            peak_hold_db: 0.0,
            hold_timer_s: 0.0,
            fall_vel_db_s: 0.0,
            cough_led: 0.0,
            limit_led: 0.0,
            voice_lock_led: 0.0,
        }
    }
}

impl MeterBallistics {
    /// Step gain-reduction ballistics (`target_gr_db >= 0.0` where higher means stronger noise cut).
    pub fn step_gr(
        &mut self,
        target_gr_db: f32,
        cough_active: bool,
        limit_active: bool,
        dt: f32,
        reduced_motion: bool,
    ) {
        let dt = dt.clamp(0.001, 0.1);
        let gr = if target_gr_db.is_finite() {
            target_gr_db.clamp(0.0, 48.0)
        } else {
            0.0
        };

        if reduced_motion {
            self.level_db = gr;
            self.peak_hold_db = gr;
            self.hold_timer_s = 0.0;
            self.fall_vel_db_s = 0.0;
        } else {
            // Fast studio attack (18 ms), smooth release (210 ms)
            let tau = if gr > self.level_db { 0.018 } else { 0.210 };
            let alpha = 1.0 - (-dt / tau).exp();
            self.level_db += (gr - self.level_db) * alpha;
            if self.level_db < 0.05 && gr < 0.05 {
                self.level_db = 0.0;
            }

            // Gravity-weighted peak-hold indicator (holds 1.15 s, then drops smoothly)
            if gr >= self.peak_hold_db {
                self.peak_hold_db = gr;
                self.hold_timer_s = 1.15;
                self.fall_vel_db_s = 0.0;
            } else if self.hold_timer_s > 0.0 {
                self.hold_timer_s = (self.hold_timer_s - dt).max(0.0);
            } else {
                self.fall_vel_db_s = (self.fall_vel_db_s + 26.0 * dt).min(34.0);
                self.peak_hold_db =
                    (self.peak_hold_db - self.fall_vel_db_s * dt).max(self.level_db);
            }
        }

        // LED phosphor decay (~0.45 s glow when transient guard or limiter engages)
        self.cough_led = if cough_active {
            1.0
        } else {
            (self.cough_led - dt * 2.2).max(0.0)
        };
        self.limit_led = if limit_active {
            1.0
        } else {
            (self.limit_led - dt * 2.6).max(0.0)
        };
    }

    /// Step the CP-TSE Voice Lock rejection phosphor indicator.
    pub fn step_voice_lock(&mut self, voice_lock_active: bool, dt: f32) {
        let dt = dt.clamp(0.001, 0.1);
        self.voice_lock_led = if voice_lock_active {
            1.0
        } else {
            (self.voice_lock_led - dt * 2.2).max(0.0)
        };
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meter_ballistics_holds_peak_then_decays_deterministically() {
        let mut m = MeterBallistics::default();
        m.step_gr(24.0, true, false, 0.033, false);
        assert!((m.peak_hold_db - 24.0).abs() < 1e-4);
        assert!((m.cough_led - 1.0).abs() < 1e-4);
        // During 1.0 s hold, peak remains pinned at 24 dB while instantaneous level decays
        for _ in 0..30 {
            m.step_gr(0.0, false, false, 0.033, false);
        }
        assert!((m.peak_hold_db - 24.0).abs() < 1e-3);
        assert!(m.level_db < 4.0);
        assert!(m.cough_led < 0.05);
        // After hold expires, peak falls smoothly back toward zero
        for _ in 0..60 {
            m.step_gr(0.0, false, false, 0.033, false);
        }
        assert!(m.peak_hold_db < 1.0);
    }
}
