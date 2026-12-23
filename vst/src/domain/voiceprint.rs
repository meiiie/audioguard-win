//! Pure CRC32-protected binary codec for the RAM-enrolled speaker voiceprint (`CP-TSE`).
//!
//! Zero filesystem, zero OS calls, `Copy` value type (zero heap allocations on the audio thread).

#![forbid(unsafe_code)]

pub const VOICEPRINT_MAGIC: u32 = 0x4147_5650; // "AGVP"
pub const VOICEPRINT_VERSION: u32 = 1;
pub const VOICEPRINT_FEAT_DIM: usize = 32;
pub const VOICEPRINT_BYTES: usize = 4 + 4 + VOICEPRINT_FEAT_DIM * 4 * 2 + 4 * 4 + 4 + 4; // 288 bytes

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
pub struct VoiceprintBlob {
    pub version: u32,
    /// L2-normalized 32-dim speaker vocal-tract timbre vector (16 ERB cepstra + 16 band profile).
    pub feat_mean: [f32; VOICEPRINT_FEAT_DIM],
    /// Per-dimension dispersion across enrolled voiced frames (for whitened similarity).
    pub feat_std: [f32; VOICEPRINT_FEAT_DIM],
    /// Mean `log2(F0_hz)` over enrolled voiced frames.
    pub f0_log2_mean: f32,
    /// Clamped pitch spread in octaves (`>= 0.22` oct so expressive intonation is never clipped).
    pub f0_log2_std: f32,
    /// Conformal rejection threshold (`score <= tau_reject` -> attenuate impostor to `-32 dB`).
    pub tau_reject: f32,
    /// Full-acceptance threshold (`score >= tau_accept` -> unity `1.0` target preservation).
    pub tau_accept: f32,
    /// Number of voiced 10 ms hops used to build this voiceprint.
    pub voiced_hops: u32,
}

impl VoiceprintBlob {
    pub fn is_valid(&self) -> bool {
        self.version == VOICEPRINT_VERSION
            && self.voiced_hops >= 30
            && self.f0_log2_mean.is_finite()
            && self.f0_log2_std.is_finite()
            && self.f0_log2_std > 0.05
            && self.tau_reject.is_finite()
            && self.tau_accept.is_finite()
            && self.tau_accept > self.tau_reject
            && self.feat_mean.iter().all(|v| v.is_finite())
            && self.feat_std.iter().all(|v| v.is_finite() && *v > 0.0)
    }

    pub fn encode(&self) -> [u8; VOICEPRINT_BYTES] {
        let mut buf = [0u8; VOICEPRINT_BYTES];
        let mut off = 0usize;
        let put = |buf: &mut [u8], off: &mut usize, v: u32| {
            buf[*off..*off + 4].copy_from_slice(&v.to_le_bytes());
            *off += 4;
        };
        put(&mut buf, &mut off, VOICEPRINT_MAGIC);
        put(&mut buf, &mut off, self.version);
        for &v in &self.feat_mean {
            put(&mut buf, &mut off, v.to_bits());
        }
        for &v in &self.feat_std {
            put(&mut buf, &mut off, v.to_bits());
        }
        put(&mut buf, &mut off, self.f0_log2_mean.to_bits());
        put(&mut buf, &mut off, self.f0_log2_std.to_bits());
        put(&mut buf, &mut off, self.tau_reject.to_bits());
        put(&mut buf, &mut off, self.tau_accept.to_bits());
        put(&mut buf, &mut off, self.voiced_hops);
        let sum = crc32(&buf[0..off]);
        put(&mut buf, &mut off, sum);
        buf
    }

    pub fn decode(buf: &[u8]) -> Option<Self> {
        if buf.len() != VOICEPRINT_BYTES {
            return None;
        }
        let expected_crc = u32::from_le_bytes(buf[VOICEPRINT_BYTES - 4..].try_into().ok()?);
        if crc32(&buf[..VOICEPRINT_BYTES - 4]) != expected_crc {
            return None;
        }
        let mut off = 0usize;
        let get = |off: &mut usize| -> Option<u32> {
            let v = u32::from_le_bytes(buf[*off..*off + 4].try_into().ok()?);
            *off += 4;
            Some(v)
        };
        if get(&mut off)? != VOICEPRINT_MAGIC {
            return None;
        }
        let version = get(&mut off)?;
        let mut feat_mean = [0.0f32; VOICEPRINT_FEAT_DIM];
        for dst in &mut feat_mean {
            *dst = f32::from_bits(get(&mut off)?);
        }
        let mut feat_std = [1.0f32; VOICEPRINT_FEAT_DIM];
        for dst in &mut feat_std {
            *dst = f32::from_bits(get(&mut off)?);
        }
        let f0_log2_mean = f32::from_bits(get(&mut off)?);
        let f0_log2_std = f32::from_bits(get(&mut off)?);
        let tau_reject = f32::from_bits(get(&mut off)?);
        let tau_accept = f32::from_bits(get(&mut off)?);
        let voiced_hops = get(&mut off)?;
        let vp = Self {
            version,
            feat_mean,
            feat_std,
            f0_log2_mean,
            f0_log2_std,
            tau_reject,
            tau_accept,
            voiced_hops,
        };
        vp.is_valid().then_some(vp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voiceprint_blob_roundtrip_and_crc_rejects_corruption() {
        let vp = VoiceprintBlob {
            version: VOICEPRINT_VERSION,
            feat_mean: std::array::from_fn(|i| (i as f32 + 1.0) * 0.05),
            feat_std: [0.35; VOICEPRINT_FEAT_DIM],
            f0_log2_mean: 7.35, // ~163 Hz
            f0_log2_std: 0.28,
            tau_reject: 0.56,
            tau_accept: 0.74,
            voiced_hops: 180,
        };
        let mut raw = vp.encode();
        assert_eq!(VoiceprintBlob::decode(&raw), Some(vp));
        raw[42] ^= 0x10;
        assert_eq!(VoiceprintBlob::decode(&raw), None);
    }
}
