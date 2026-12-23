//! Pure-Rust FIPS 180-4 SHA-256, UTF-16LE Base64, and `AGBUNDLE` trailer extraction (zero `unwrap`).

#![forbid(unsafe_code)]

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const BUNDLE_MAGIC: &[u8; 8] = b"AGBUNDLE";

pub struct Sha256 {
    h: [u32; 8],
    len_bits: u64,
    buf: [u8; 64],
    buf_len: usize,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            len_bits: 0,
            buf: [0; 64],
            buf_len: 0,
        }
    }

    fn compress(h: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for (i, &wi) in w.iter().enumerate() {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.len_bits = self.len_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.h, &block);
                self.buf_len = 0;
            }
        }
        while let Some((chunk, rest)) = data.split_first_chunk::<64>() {
            Self::compress(&mut self.h, chunk);
            data = rest;
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            Self::compress(&mut self.h, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&self.len_bits.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.h, &block);
        let mut out = [0u8; 32];
        for (i, word) in self.h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

pub fn sha256_file(path: &Path) -> Result<[u8; 32], String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize())
}

pub fn encode_ps_utf16le_base64(script: &str) -> String {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut bytes = Vec::with_capacity(script.len() * 2);
    for u in script.encode_utf16() {
        bytes.extend_from_slice(&u.to_le_bytes());
    }
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TBL[((n >> 18) & 63) as usize] as char);
        out.push(TBL[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TBL[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TBL[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn footer_payload_len(footer: &[u8; 48]) -> u64 {
    u64::from_le_bytes([
        footer[0], footer[1], footer[2], footer[3], footer[4], footer[5], footer[6], footer[7],
    ])
}

pub fn extract_embedded_zip(dst_zip: &Path) -> Result<bool, String> {
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let mut f = File::open(&exe).map_err(|e| format!("open self: {e}"))?;
    let total = f.metadata().map_err(|e| e.to_string())?.len();
    const FOOTER_LEN: u64 = 48;
    if total <= FOOTER_LEN {
        return Ok(false);
    }
    f.seek(SeekFrom::End(-(FOOTER_LEN as i64)))
        .map_err(|e| e.to_string())?;
    let mut footer = [0u8; 48];
    f.read_exact(&mut footer).map_err(|e| e.to_string())?;
    if &footer[40..48] != BUNDLE_MAGIC {
        return Ok(false);
    }
    let payload_len = footer_payload_len(&footer);
    let expected_sha = &footer[8..40];
    if payload_len == 0 || payload_len + FOOTER_LEN >= total {
        return Err("Embedded installer archive header is corrupted.".into());
    }
    let start = total - FOOTER_LEN - payload_len;
    f.seek(SeekFrom::Start(start)).map_err(|e| e.to_string())?;
    let mut out = File::create(dst_zip).map_err(|e| format!("create tmp zip: {e}"))?;
    let mut hasher = Sha256::new();
    let mut rem = payload_len;
    let mut buf = [0u8; 65536];
    while rem > 0 {
        let take = (rem as usize).min(buf.len());
        f.read_exact(&mut buf[..take]).map_err(|e| e.to_string())?;
        hasher.update(&buf[..take]);
        out.write_all(&buf[..take]).map_err(|e| e.to_string())?;
        rem -= take as u64;
    }
    if hasher.finalize().as_slice() != expected_sha {
        let _ = fs::remove_file(dst_zip);
        return Err("Embedded installer package failed SHA-256 verification.".into());
    }
    Ok(true)
}

pub fn copy_pe_without_bundle(src: &Path, dst: &Path) -> Result<(), String> {
    let mut f = File::open(src).map_err(|e| e.to_string())?;
    let total = f.metadata().map_err(|e| e.to_string())?.len();
    const FOOTER_LEN: u64 = 48;
    let mut copy_len = total;
    if total > FOOTER_LEN {
        f.seek(SeekFrom::End(-(FOOTER_LEN as i64)))
            .map_err(|e| e.to_string())?;
        let mut footer = [0u8; 48];
        if f.read_exact(&mut footer).is_ok() && &footer[40..48] == BUNDLE_MAGIC {
            let payload_len = footer_payload_len(&footer);
            if payload_len + FOOTER_LEN < total {
                copy_len = total - FOOTER_LEN - payload_len;
            }
        }
    }
    f.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let mut out = File::create(dst).map_err(|e| e.to_string())?;
    let mut rem = copy_len;
    let mut buf = [0u8; 65536];
    while rem > 0 {
        let take = (rem as usize).min(buf.len());
        f.read_exact(&mut buf[..take]).map_err(|e| e.to_string())?;
        out.write_all(&buf[..take]).map_err(|e| e.to_string())?;
        rem -= take as u64;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_abc_vector() {
        let mut h = Sha256::new();
        h.update(b"abc");
        assert_eq!(
            hex_encode(&h.finalize()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn utf16le_base64_encodes_safely() {
        let enc = encode_ps_utf16le_base64("Write-Output 'AudioGuard OK'");
        assert!(!enc.is_empty() && enc.len().is_multiple_of(4));
    }
}
