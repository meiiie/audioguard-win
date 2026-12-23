//! Lock-free cross-session IPC (Session 1 user Deck <-> Session 0 `audiodg.exe` VST2 plugin).
//!
//! Uses `C:\Users\Public\AudioGuard\` (standard Windows ACLs grant both `NT AUTHORITY\INTERACTIVE`
//! and `NT AUTHORITY\SERVICE` read/write access with zero admin privileges at runtime).
//! Every payload is fixed 32 bytes protected by magic bytes + CRC32 so torn writes are rejected.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const CTRL_MAGIC: u32 = 0x4147_4C56; // "AGLV"
pub const TELEM_MAGIC: u32 = 0x4147_544D; // "AGTM"
pub const PAYLOAD_BYTES: usize = 32;

pub fn default_ipc_dir() -> PathBuf {
    if let Ok(override_dir) = std::env::var("AUDIOGUARD_IPC_DIR")
        && !override_dir.trim().is_empty()
    {
        return PathBuf::from(override_dir);
    }
    if let Ok(public_dir) = std::env::var("PUBLIC")
        && !public_dir.trim().is_empty()
    {
        return PathBuf::from(public_dir).join("AudioGuard");
    }
    PathBuf::from(r"C:\Users\Public\AudioGuard")
}

pub fn control_file_path(dir: &Path) -> PathBuf {
    dir.join("live_state.bin")
}

pub fn telemetry_file_path(dir: &Path) -> PathBuf {
    dir.join("live_telemetry.bin")
}

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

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
    pub model_slot: u8, // 0 = Stock DFN3-LL (MIT), 1 = P41_H4 Beta (0 ms Folded LoRA)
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
            model_slot: 0,
        }
    }
}

impl LiveControlState {
    pub fn mode_param(self) -> f32 {
        match self.mode {
            0 => 0.0,
            1 => 0.35,
            2 => 0.70,
            _ => 1.0,
        }
    }

    pub fn mode_name(self) -> &'static str {
        match self.mode {
            0 => "Speech (DFN3-LL)",
            1 => "Universal (v4.1)",
            2 => "Singing (v6 SST)",
            _ => "Singing Max (v7 MR-TSRC)",
        }
    }

    pub fn att_db(self) -> f32 {
        6.0 + self.att_lim.clamp(0.0, 1.0) * 94.0
    }

    pub fn encode(self) -> [u8; PAYLOAD_BYTES] {
        let mut buf = [0u8; PAYLOAD_BYTES];
        let flags = u32::from(self.enabled)
            | (u32::from(self.muted) << 1)
            | (u32::from(self.cough_guard) << 2)
            | (u32::from(self.audition_bypass) << 3);
        let extra = u32::from(self.model_slot.min(1));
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
            model_slot: (extra & 0xFF).min(1) as u8,
        })
    }

    pub fn read_from(dir: &Path) -> Option<Self> {
        let data = fs::read(control_file_path(dir)).ok()?;
        Self::decode(&data)
    }

    pub fn write_to(self, dir: &Path) -> Result<(), String> {
        fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        let target = control_file_path(dir);
        let bytes = self.encode();
        // Direct 32-byte write (atomic on NTFS sector, avoids rename ACL/lock races with LOCAL SERVICE)
        fs::write(&target, bytes).map_err(|e| format!("write {}: {e}", target.display()))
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
}

impl LiveTelemetry {
    pub fn encode(self) -> [u8; PAYLOAD_BYTES] {
        let mut buf = [0u8; PAYLOAD_BYTES];
        let flags = u32::from(self.enabled)
            | (u32::from(self.muted) << 1)
            | (u32::from(self.has_models) << 2)
            | ((self.mode.min(3)) << 4);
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
        })
    }

    pub fn read_from(dir: &Path) -> Option<Self> {
        let data = fs::read(telemetry_file_path(dir)).ok()?;
        Self::decode(&data)
    }

    pub fn write_to(self, dir: &Path) {
        if fs::create_dir_all(dir).is_ok() {
            let _ = fs::write(telemetry_file_path(dir), self.encode());
        }
    }

    pub fn is_fresh(self) -> bool {
        let now = now_unix_ms();
        now.saturating_sub(self.heartbeat_ms) <= 1_200
    }
}
