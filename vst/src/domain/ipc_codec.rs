//! Pure 32-byte CRC32-protected binary wire codecs for cross-session VST2 <-> Deck IPC.
//!
//! Zero filesystem, zero env, zero OS calls: persistence lives in `infra::ipc_store`.

#![forbid(unsafe_code)]

use super::audio_types::{MODEL_SLOT_MAX, ShieldMode};

pub const CTRL_MAGIC: u32 = 0x4147_4C56; // "AGLV"
pub const TELEM_MAGIC: u32 = 0x4147_544D; // "AGTM"
pub const PAYLOAD_BYTES: usize = 32;

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiveControlState {
    pub seq: u32,
    pub enabled: bool,
    pub muted: bool,
    pub mode: u32, // 0 = Speech, 1 = Universal v4.1, 2 = Singing v6, 3 = SingingMax v7
    pub mix: f32,
    pub att_lim: f32, // 0.0..=1.0 -> 6..100 dB
    pub cough_guard: bool,
    pub audition_bypass: bool,
    pub strict_gate: bool,
    pub voice_lock: bool,
    pub model_slot: u8, // 0 = Stock DFN3-LL, 1 = P41_H4 Beta, 2 = P47_C1, 3 = P47_B1
    pub vp_seq: u8,     // Incremented when RAM-enrolled voiceprint updates on disk
    /// Optional out-of-process 192-dim CAM++ cosine similarity packed in `1..=255` (`0` = none).
    pub ext_voice_sim_q8: u8,
}

impl Default for LiveControlState {
    fn default() -> Self {
        Self {
            seq: 1,
            enabled: true,
            muted: false,
            mode: 1,
            mix: 1.0,
            att_lim: 1.0,
            cough_guard: true,
            audition_bypass: false,
            strict_gate: false,
            voice_lock: false,
            model_slot: 0,
            vp_seq: 0,
            ext_voice_sim_q8: 0,
        }
    }
}

impl LiveControlState {
    pub fn pack_ext_voice_sim(sim: Option<f32>) -> u8 {
        match sim {
            Some(c) if c.is_finite() => {
                let norm = ((c + 0.20) / 1.20).clamp(0.0, 1.0);
                1 + (norm * 254.0).round() as u8
            }
            _ => 0,
        }
    }

    pub fn unpack_ext_voice_sim(q8: u8) -> Option<f32> {
        if q8 == 0 {
            None
        } else {
            Some(-0.20 + (f32::from(q8 - 1) / 254.0) * 1.20)
        }
    }

    pub fn ext_voice_sim(self) -> Option<f32> {
        Self::unpack_ext_voice_sim(self.ext_voice_sim_q8)
    }

    pub fn mode_param(self) -> f32 {
        ShieldMode::from_u32(self.mode).to_param()
    }

    pub fn mode_name(self) -> &'static str {
        ShieldMode::from_u32(self.mode).full_name()
    }

    pub fn att_db(self) -> f32 {
        6.0 + self.att_lim.clamp(0.0, 1.0) * 94.0
    }

    pub fn encode(self) -> [u8; PAYLOAD_BYTES] {
        let mut buf = [0u8; PAYLOAD_BYTES];
        let flags = u32::from(self.enabled)
            | (u32::from(self.muted) << 1)
            | (u32::from(self.cough_guard) << 2)
            | (u32::from(self.audition_bypass) << 3)
            | (u32::from(self.strict_gate) << 4)
            | (u32::from(self.voice_lock) << 5);
        let extra = u32::from(self.model_slot.min(MODEL_SLOT_MAX))
            | (u32::from(self.vp_seq) << 8)
            | (u32::from(self.ext_voice_sim_q8) << 16);
        buf[0..4].copy_from_slice(&CTRL_MAGIC.to_le_bytes());
        buf[4..8].copy_from_slice(&self.seq.to_le_bytes());
        buf[8..12].copy_from_slice(&flags.to_le_bytes());
        buf[12..16].copy_from_slice(&self.mode.min(3).to_le_bytes());
        buf[16..20].copy_from_slice(&self.mix.clamp(0.0, 1.0).to_bits().to_le_bytes());
        buf[20..24].copy_from_slice(&self.att_lim.clamp(0.0, 1.0).to_bits().to_le_bytes());
        buf[24..28].copy_from_slice(&extra.to_le_bytes());
        let sum = crc32(&buf[0..28]);
        buf[28..32].copy_from_slice(&sum.to_le_bytes());
        buf
    }

    pub fn decode(buf: &[u8]) -> Option<Self> {
        if buf.len() != PAYLOAD_BYTES {
            return None;
        }
        let magic = u32::from_le_bytes(buf[0..4].try_into().ok()?);
        if magic != CTRL_MAGIC {
            return None;
        }
        let expected = u32::from_le_bytes(buf[28..32].try_into().ok()?);
        if crc32(&buf[0..28]) != expected {
            return None;
        }
        let seq = u32::from_le_bytes(buf[4..8].try_into().ok()?);
        let flags = u32::from_le_bytes(buf[8..12].try_into().ok()?);
        let mode = u32::from_le_bytes(buf[12..16].try_into().ok()?).min(3);
        let mix = f32::from_bits(u32::from_le_bytes(buf[16..20].try_into().ok()?));
        let att_lim = f32::from_bits(u32::from_le_bytes(buf[20..24].try_into().ok()?));
        let extra = u32::from_le_bytes(buf[24..28].try_into().ok()?);
        if !mix.is_finite() || !att_lim.is_finite() {
            return None;
        }
        Some(Self {
            seq,
            enabled: (flags & 1) != 0,
            muted: (flags & 2) != 0,
            mode,
            mix: mix.clamp(0.0, 1.0),
            att_lim: att_lim.clamp(0.0, 1.0),
            cough_guard: (flags & 4) != 0,
            audition_bypass: (flags & 8) != 0,
            strict_gate: (flags & 16) != 0,
            voice_lock: (flags & 32) != 0,
            model_slot: (extra & 0xFF).min(u32::from(MODEL_SLOT_MAX)) as u8,
            vp_seq: ((extra >> 8) & 0xFF) as u8,
            ext_voice_sim_q8: ((extra >> 16) & 0xFF) as u8,
        })
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LiveTelemetry {
    pub heartbeat_ms: u64,
    pub in_peak: f32,
    pub out_peak: f32,
    pub sample_rate: u32,
    pub enabled: bool,
    pub muted: bool,
    pub has_models: bool,
    pub mode: u32,
    pub cough_active: bool,
    pub limiter_active: bool,
    pub gr_db_x4: u8, // 0..=255 -> 0.00..=63.75 dB real gain reduction
    pub voice_lock_active: bool,
    pub active_slot: u8, // 0..=3 active engine slot inside VST2
}

impl LiveTelemetry {
    pub fn gr_db(self) -> f32 {
        f32::from(self.gr_db_x4) * 0.25
    }

    pub fn pack_gr_db(db: f32) -> u8 {
        if db.is_finite() {
            (db.clamp(0.0, 63.75) * 4.0).round() as u8
        } else {
            0
        }
    }

    pub fn encode(self) -> [u8; PAYLOAD_BYTES] {
        let mut buf = [0u8; PAYLOAD_BYTES];
        let flags = u32::from(self.enabled)
            | (u32::from(self.muted) << 1)
            | (u32::from(self.has_models) << 2)
            | ((self.mode.min(3)) << 4)
            | (u32::from(self.cough_active) << 6)
            | (u32::from(self.limiter_active) << 7)
            | (u32::from(self.gr_db_x4) << 8)
            | (u32::from(self.voice_lock_active) << 16)
            | (u32::from(self.active_slot.min(MODEL_SLOT_MAX)) << 17);
        buf[0..4].copy_from_slice(&TELEM_MAGIC.to_le_bytes());
        buf[4..12].copy_from_slice(&self.heartbeat_ms.to_le_bytes());
        buf[12..16].copy_from_slice(&self.in_peak.clamp(0.0, 1.0).to_bits().to_le_bytes());
        buf[16..20].copy_from_slice(&self.out_peak.clamp(0.0, 1.0).to_bits().to_le_bytes());
        buf[20..24].copy_from_slice(&self.sample_rate.to_le_bytes());
        buf[24..28].copy_from_slice(&flags.to_le_bytes());
        let sum = crc32(&buf[0..28]);
        buf[28..32].copy_from_slice(&sum.to_le_bytes());
        buf
    }

    pub fn decode(buf: &[u8]) -> Option<Self> {
        if buf.len() != PAYLOAD_BYTES {
            return None;
        }
        if u32::from_le_bytes(buf[0..4].try_into().ok()?) != TELEM_MAGIC {
            return None;
        }
        let expected = u32::from_le_bytes(buf[28..32].try_into().ok()?);
        if crc32(&buf[0..28]) != expected {
            return None;
        }
        let heartbeat_ms = u64::from_le_bytes(buf[4..12].try_into().ok()?);
        let in_peak = f32::from_bits(u32::from_le_bytes(buf[12..16].try_into().ok()?));
        let out_peak = f32::from_bits(u32::from_le_bytes(buf[16..20].try_into().ok()?));
        let sample_rate = u32::from_le_bytes(buf[20..24].try_into().ok()?);
        let flags = u32::from_le_bytes(buf[24..28].try_into().ok()?);
        if !in_peak.is_finite() || !out_peak.is_finite() {
            return None;
        }
        Some(Self {
            heartbeat_ms,
            in_peak: in_peak.clamp(0.0, 1.0),
            out_peak: out_peak.clamp(0.0, 1.0),
            sample_rate,
            enabled: (flags & 1) != 0,
            muted: (flags & 2) != 0,
            has_models: (flags & 4) != 0,
            mode: ((flags >> 4) & 3).min(3),
            cough_active: (flags & 64) != 0,
            limiter_active: (flags & 128) != 0,
            gr_db_x4: ((flags >> 8) & 0xFF) as u8,
            voice_lock_active: (flags & (1 << 16)) != 0,
            active_slot: ((flags >> 17) & 0x7).min(u32::from(MODEL_SLOT_MAX)) as u8,
        })
    }

    pub fn is_fresh_at(self, now_ms: u64) -> bool {
        now_ms.saturating_sub(self.heartbeat_ms) <= 1_200
    }
}
