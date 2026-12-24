//! Optional out-of-process `3D-Speaker CAM++` 192-dim speaker verification sidecar for
//! `audioguard_deck.exe` (NEVER loaded inside `audioguard_vst.dll` / `audiodg.exe`).
//!
//! Dynamically loads `sherpa-onnx-c-api.dll` via Win32 `LoadLibraryExW` with
//! `LOAD_WITH_ALTERED_SEARCH_PATH` (zero link-time DLL requirement, graceful fallback to
//! 0-DLL Cepstral+F0 when absent) and persists only the 780-byte CRC32 L2-normalized
//! 192-float embedding (`campp_voiceprint.bin`, zero raw microphone audio on disk).

use std::ffi::{CString, c_char, c_float, c_void};
use std::fs;
use std::path::{Path, PathBuf};

use audio_core::{
    Downsampler48To16, Frame, HOP,
    tse::{cosine_similarity, normalize_embedding},
};

use super::ipc_store::{read_control, write_control};
use super::model_paths::current_module_dir;
use crate::domain::LiveControlState;

const CAMPP_MAGIC: u32 = 0x4147_4350; // "AGCP"
const CAMPP_WINDOW_16K: usize = 19_200; // 1.20 s active-speech window @ 16 kHz (M 0.9992 / F 0.9971 AUROC)
const CAMPP_FAST_TAIL_16K: usize = 8_800; // 0.55 s tail for fast target unlock after impostor
const CAMPP_SCORE_STRIDE_HOPS: u32 = 15; // Score every 150 ms active speech (~16 ms CPU 1T)
const CAMPP_MIN_ACTIVE_RMS: f32 = 0.009;
const CAMPP_LOCKED_ACTIVE_RMS: f32 = 0.0010; // Catches -20 dBFS speech even through -32 dB post-APO lock
const CAMPP_SILENCE_RESET_HOPS: u32 = 120; // 1.2 s silence clears stale sidecar score
const CAMPP_REJECT_THRESHOLD: f32 = 0.42;
const CAMPP_FAST_UNLOCK_THRESHOLD: f32 = 0.50;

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

pub fn campp_voiceprint_path(ipc_dir: &Path) -> PathBuf {
    ipc_dir.join("campp_voiceprint.bin")
}

pub fn save_campp_embedding(ipc_dir: &Path, emb: &[f32]) -> Result<(), String> {
    if emb.len() < 64 || emb.len() > 1024 || !emb.iter().all(|v| v.is_finite()) {
        return Err("invalid CAM++ embedding".into());
    }
    fs::create_dir_all(ipc_dir).map_err(|e| e.to_string())?;
    let mut buf = Vec::with_capacity(12 + emb.len() * 4);
    buf.extend_from_slice(&CAMPP_MAGIC.to_le_bytes());
    buf.extend_from_slice(&(emb.len() as u32).to_le_bytes());
    for &v in emb {
        buf.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    let sum = crc32(&buf);
    buf.extend_from_slice(&sum.to_le_bytes());
    fs::write(campp_voiceprint_path(ipc_dir), buf).map_err(|e| e.to_string())
}

pub fn load_campp_embedding(ipc_dir: &Path) -> Option<Vec<f32>> {
    let raw = fs::read(campp_voiceprint_path(ipc_dir)).ok()?;
    if raw.len() < 16 || !(raw.len() - 12).is_multiple_of(4) {
        return None;
    }
    let expected = u32::from_le_bytes(raw[raw.len() - 4..].try_into().ok()?);
    if crc32(&raw[..raw.len() - 4]) != expected {
        return None;
    }
    if u32::from_le_bytes(raw[0..4].try_into().ok()?) != CAMPP_MAGIC {
        return None;
    }
    let dim = u32::from_le_bytes(raw[4..8].try_into().ok()?) as usize;
    if !(64..=1024).contains(&dim) || raw.len() != 12 + dim * 4 {
        return None;
    }
    let mut emb = Vec::with_capacity(dim);
    for i in 0..dim {
        let off = 8 + i * 4;
        let v = f32::from_bits(u32::from_le_bytes(raw[off..off + 4].try_into().ok()?));
        if !v.is_finite() {
            return None;
        }
        emb.push(v);
    }
    normalize_embedding(&mut emb).then_some(emb)
}

#[cfg(windows)]
mod win_ffi {
    use super::*;
    use windows_sys::Win32::Foundation::{FreeLibrary, HMODULE};
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW,
    };

    #[repr(C)]
    struct ExtractorCfg {
        model: *const c_char,
        num_threads: i32,
        debug: i32,
        provider: *const c_char,
    }

    type FnCreate = unsafe extern "C" fn(*const ExtractorCfg) -> *const c_void;
    type FnDestroy = unsafe extern "C" fn(*const c_void);
    type FnDim = unsafe extern "C" fn(*const c_void) -> i32;
    type FnCreateStream = unsafe extern "C" fn(*const c_void) -> *const c_void;
    type FnIsReady = unsafe extern "C" fn(*const c_void, *const c_void) -> i32;
    type FnCompute = unsafe extern "C" fn(*const c_void, *const c_void) -> *const c_float;
    type FnDestroyEmb = unsafe extern "C" fn(*const c_float);
    type FnAccept = unsafe extern "C" fn(*const c_void, i32, *const f32, i32);
    type FnFinish = unsafe extern "C" fn(*const c_void);
    type FnDestroyStream = unsafe extern "C" fn(*const c_void);

    struct Api {
        _lib: HMODULE,
        destroy: FnDestroy,
        create_stream: FnCreateStream,
        is_ready: FnIsReady,
        compute: FnCompute,
        destroy_emb: FnDestroyEmb,
        accept: FnAccept,
        finish: FnFinish,
        destroy_stream: FnDestroyStream,
    }

    impl Drop for Api {
        fn drop(&mut self) {
            if !self._lib.is_null() {
                unsafe {
                    let _ = FreeLibrary(self._lib);
                }
            }
        }
    }

    pub struct CamppSidecar {
        api: Api,
        extractor: *const c_void,
        dim: usize,
    }

    // SAFETY: `CamppSidecar` owns its `SherpaOnnxSpeakerEmbeddingExtractor` exclusively and is
    // accessed from a single worker thread (`LiveMicMonitor`).
    unsafe impl Send for CamppSidecar {}

    impl Drop for CamppSidecar {
        fn drop(&mut self) {
            if !self.extractor.is_null() {
                unsafe { (self.api.destroy)(self.extractor) };
                self.extractor = std::ptr::null();
            }
        }
    }

    unsafe fn sym<T: Copy>(lib: HMODULE, name: &[u8]) -> Option<T> {
        let p = unsafe { GetProcAddress(lib, name.as_ptr()) }?;
        Some(unsafe { std::mem::transmute_copy::<_, T>(&p) })
    }

    fn discover_pair(app_dir: &Path) -> Option<(PathBuf, PathBuf)> {
        let mut roots = vec![app_dir.to_path_buf()];
        if let Ok(raw) = fs::read_to_string(app_dir.join("dictate_root.txt"))
            && !raw.trim().is_empty()
        {
            roots.push(PathBuf::from(raw.trim()));
        }
        if let Some(m) = current_module_dir() {
            roots.extend(m.ancestors().take(3).map(Path::to_path_buf));
        }
        if let Ok(cwd) = std::env::current_dir() {
            roots.push(cwd);
        }
        let dll_path = roots.iter().find_map(|r| {
            [r.clone(), r.join("dist").join("cpu")]
                .into_iter()
                .find_map(|sub| {
                    let c = sub.join("sherpa-onnx-c-api.dll");
                    (c.is_file() && sub.join("onnxruntime.dll").is_file()).then_some(c)
                })
        })?;
        let onnx_path = roots.iter().find_map(|r| {
            [
                r.join("campplus_sv.onnx"),
                r.join("assets").join("sota2026").join("campplus_sv.onnx"),
            ]
            .into_iter()
            .find(|p| p.is_file())
        })?;
        Some((dll_path, onnx_path))
    }

    impl CamppSidecar {
        pub fn is_available(app_dir: &Path) -> bool {
            discover_pair(app_dir).is_some()
        }

        pub fn try_load(app_dir: &Path) -> Option<Self> {
            let (dll, model) = discover_pair(app_dir)?;
            let mut wide: Vec<u16> = dll.to_string_lossy().encode_utf16().collect();
            wide.push(0);
            let lib = unsafe {
                LoadLibraryExW(
                    wide.as_ptr(),
                    std::ptr::null_mut(),
                    LOAD_WITH_ALTERED_SEARCH_PATH,
                )
            };
            if lib.is_null() {
                return None;
            }
            let (create, dim_fn, api) = unsafe {
                let create: FnCreate = sym(lib, b"SherpaOnnxCreateSpeakerEmbeddingExtractor\0")?;
                let destroy: FnDestroy = sym(lib, b"SherpaOnnxDestroySpeakerEmbeddingExtractor\0")?;
                let dim_fn: FnDim = sym(lib, b"SherpaOnnxSpeakerEmbeddingExtractorDim\0")?;
                let create_stream: FnCreateStream =
                    sym(lib, b"SherpaOnnxSpeakerEmbeddingExtractorCreateStream\0")?;
                let is_ready: FnIsReady =
                    sym(lib, b"SherpaOnnxSpeakerEmbeddingExtractorIsReady\0")?;
                let compute: FnCompute = sym(
                    lib,
                    b"SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding\0",
                )?;
                let destroy_emb: FnDestroyEmb = sym(
                    lib,
                    b"SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding\0",
                )?;
                let accept: FnAccept = sym(lib, b"SherpaOnnxOnlineStreamAcceptWaveform\0")?;
                let finish: FnFinish = sym(lib, b"SherpaOnnxOnlineStreamInputFinished\0")?;
                let destroy_stream: FnDestroyStream = sym(lib, b"SherpaOnnxDestroyOnlineStream\0")?;
                (
                    create,
                    dim_fn,
                    Api {
                        _lib: lib,
                        destroy,
                        create_stream,
                        is_ready,
                        compute,
                        destroy_emb,
                        accept,
                        finish,
                        destroy_stream,
                    },
                )
            };
            let model_c = CString::new(model.to_string_lossy().as_bytes()).ok()?;
            let prov_c = CString::new("cpu").ok()?;
            let cfg = ExtractorCfg {
                model: model_c.as_ptr(),
                num_threads: 1,
                debug: 0,
                provider: prov_c.as_ptr(),
            };
            let extractor = unsafe { create(&cfg) };
            if extractor.is_null() {
                return None;
            }
            let dim = unsafe { dim_fn(extractor) };
            if dim < 64 {
                unsafe { (api.destroy)(extractor) };
                return None;
            }
            Some(Self {
                api,
                extractor,
                dim: dim as usize,
            })
        }

        pub fn extract_16k(&self, pcm_16k: &[f32]) -> Option<Vec<f32>> {
            if pcm_16k.len() < 4_800 {
                return None;
            }
            let stream = unsafe { (self.api.create_stream)(self.extractor) };
            if stream.is_null() {
                return None;
            }
            unsafe {
                (self.api.accept)(stream, 16_000, pcm_16k.as_ptr(), pcm_16k.len() as i32);
                (self.api.finish)(stream);
            }
            let ready = unsafe { (self.api.is_ready)(self.extractor, stream) } != 0;
            if !ready {
                unsafe { (self.api.destroy_stream)(stream) };
                return None;
            }
            let ptr = unsafe { (self.api.compute)(self.extractor, stream) };
            let mut out = if ptr.is_null() {
                None
            } else {
                let slice = unsafe { std::slice::from_raw_parts(ptr, self.dim) };
                let mut v = slice.to_vec();
                unsafe { (self.api.destroy_emb)(ptr) };
                normalize_embedding(&mut v).then_some(v)
            };
            unsafe { (self.api.destroy_stream)(stream) };
            out.take()
        }

        pub fn extract_48k(&self, pcm_48k: &[f32]) -> Option<Vec<f32>> {
            let mut ds = Downsampler48To16::new();
            let mut pcm_16k = Vec::with_capacity(pcm_48k.len() / 3 + 16);
            for &x in pcm_48k {
                if let Some(y) = ds.push(x) {
                    pcm_16k.push(y);
                }
            }
            ds.finish(|y| pcm_16k.push(y));
            // Strip silent pauses during 5 s enrollment so pauses never dilute voiceprint embeddings.
            let mut active = Vec::with_capacity(pcm_16k.len());
            for chunk in pcm_16k.chunks_exact(160) {
                let rms = (chunk.iter().map(|v| v * v).sum::<f32>() / 160.0).sqrt();
                if rms >= CAMPP_MIN_ACTIVE_RMS {
                    active.extend_from_slice(chunk);
                }
            }
            if active.len() >= 6_400 {
                self.extract_16k(&active)
            } else {
                self.extract_16k(&pcm_16k)
            }
        }

        pub fn score_16k(&self, pcm_16k: &[f32], target: &[f32]) -> Option<f32> {
            let rms =
                (pcm_16k.iter().map(|v| v * v).sum::<f32>() / pcm_16k.len().max(1) as f32).sqrt();
            let emb = if rms > 1e-4 && rms < 0.015 {
                let gain = (0.08 / rms).min(64.0);
                let norm: Vec<f32> = pcm_16k
                    .iter()
                    .map(|&v| (v * gain).clamp(-1.0, 1.0))
                    .collect();
                self.extract_16k(&norm)?
            } else {
                self.extract_16k(pcm_16k)?
            };
            if emb.len() != target.len() {
                return None;
            }
            Some(cosine_similarity(&emb, target))
        }
    }
}

#[cfg(not(windows))]
mod win_ffi {
    use super::*;

    pub struct CamppSidecar;

    impl CamppSidecar {
        pub fn is_available(_app_dir: &Path) -> bool {
            false
        }
        pub fn try_load(_app_dir: &Path) -> Option<Self> {
            None
        }
        pub fn extract_16k(&self, _pcm_16k: &[f32]) -> Option<Vec<f32>> {
            None
        }
        pub fn extract_48k(&self, _pcm_48k: &[f32]) -> Option<Vec<f32>> {
            None
        }
        pub fn score_16k(&self, _pcm_16k: &[f32], _target: &[f32]) -> Option<f32> {
            None
        }
    }
}

pub use win_ffi::CamppSidecar;

/// Rolling 1.0 s active-speech `CAM++` scorer publishing live `ext_voice_sim_q8` via IPC.
pub struct CamppRollingScorer {
    ds: Downsampler48To16,
    ring_16k: Vec<f32>,
    filled: usize,
    active_hops: u32,
    silence_hops: u32,
    last_sim: Option<f32>,
    published_q8: u8,
}

impl Default for CamppRollingScorer {
    fn default() -> Self {
        Self::new()
    }
}

impl CamppRollingScorer {
    pub fn new() -> Self {
        Self {
            ds: Downsampler48To16::new(),
            ring_16k: vec![0.0; CAMPP_WINDOW_16K],
            filled: 0,
            active_hops: 0,
            silence_hops: 0,
            last_sim: None,
            published_q8: 0,
        }
    }

    pub fn reset(&mut self) {
        self.ds.reset();
        self.ring_16k.fill(0.0);
        self.filled = 0;
        self.active_hops = 0;
        self.silence_hops = 0;
        self.last_sim = None;
    }

    pub fn push_hop_48k(
        &mut self,
        fr: &Frame,
        sidecar: Option<&CamppSidecar>,
        target: Option<&[f32]>,
        ipc_dir: &Path,
        ctrl: LiveControlState,
    ) -> Option<f32> {
        let (Some(sc), Some(tgt)) = (sidecar, target) else {
            self.clear_ipc_if_needed(ipc_dir, ctrl);
            return None;
        };
        if !ctrl.voice_lock || ctrl.muted || !ctrl.enabled {
            self.reset();
            self.clear_ipc_if_needed(ipc_dir, ctrl);
            return None;
        }
        let mut hop16 = [0.0f32; 160];
        let mut n16 = 0usize;
        for &x in fr {
            if let Some(y) = self.ds.push(x)
                && n16 < hop16.len()
            {
                hop16[n16] = y;
                n16 += 1;
            }
        }
        if n16 == 0 {
            return self.last_sim;
        }
        let rms = (hop16[..n16].iter().map(|v| v * v).sum::<f32>() / n16 as f32).sqrt();
        // When locked on an impostor (< 0.42), post-APO capture is attenuated by -32 dB (~0.025x).
        // Lowering the activity floor lets the owner's voice enter the rolling ring and unlock
        // immediately (with automatic gain normalization in `score_16k`) without 1.2 s starvation.
        let is_locked = self
            .last_sim
            .is_some_and(|prev| prev < CAMPP_REJECT_THRESHOLD);
        let min_rms = if is_locked {
            CAMPP_LOCKED_ACTIVE_RMS
        } else {
            CAMPP_MIN_ACTIVE_RMS
        };
        if rms >= min_rms {
            // Apply constant inverse gain (+30 dB = 32x) instead of per-hop AGC when locked
            // post-APO so natural syllable amplitude dynamics stay intact for CAM++ fbank.
            let scale = if is_locked && rms < CAMPP_MIN_ACTIVE_RMS {
                32.0f32
            } else {
                1.0f32
            };
            self.ring_16k.copy_within(n16..CAMPP_WINDOW_16K, 0);
            for (dst, &src) in self.ring_16k[CAMPP_WINDOW_16K - n16..]
                .iter_mut()
                .zip(&hop16[..n16])
            {
                *dst = (src * scale).clamp(-1.0, 1.0);
            }
            self.filled = (self.filled + n16).min(CAMPP_WINDOW_16K);
            self.active_hops = self.active_hops.saturating_add(1);
            self.silence_hops = 0;
            if self.filled >= 4_800 && self.active_hops >= CAMPP_SCORE_STRIDE_HOPS {
                self.active_hops = 0;
                let start = CAMPP_WINDOW_16K - self.filled;
                if let Some(mut sim) = sc.score_16k(&self.ring_16k[start..], tgt) {
                    // Fast target unlock: when previously locked on an impostor (< 0.42), check
                    // the most recent 0.55 s tail so the owner (male or female) unlocks fast.
                    if is_locked
                        && self.filled >= CAMPP_FAST_TAIL_16K
                        && let Some(fast_sim) = sc.score_16k(
                            &self.ring_16k[CAMPP_WINDOW_16K - CAMPP_FAST_TAIL_16K..],
                            tgt,
                        )
                        && fast_sim >= CAMPP_FAST_UNLOCK_THRESHOLD
                    {
                        sim = sim.max((fast_sim + 0.06).min(0.99));
                    }
                    self.last_sim = Some(sim);
                    let q8 = LiveControlState::pack_ext_voice_sim(Some(sim));
                    let changed = q8.abs_diff(self.published_q8) >= 2
                        || (q8 == 0) != (self.published_q8 == 0);
                    if changed {
                        let mut latest = read_control(ipc_dir).unwrap_or(ctrl);
                        latest.ext_voice_sim_q8 = q8;
                        latest.seq = latest.seq.wrapping_add(1).max(1);
                        if write_control(latest, ipc_dir).is_ok() {
                            self.published_q8 = q8;
                        }
                    }
                }
            }
        } else {
            self.silence_hops = self.silence_hops.saturating_add(1);
            if self.silence_hops >= CAMPP_SILENCE_RESET_HOPS {
                self.reset();
                self.clear_ipc_if_needed(ipc_dir, ctrl);
            }
        }
        self.last_sim
    }

    fn clear_ipc_if_needed(&mut self, ipc_dir: &Path, ctrl: LiveControlState) {
        if self.published_q8 != 0 {
            let mut latest = read_control(ipc_dir).unwrap_or(ctrl);
            latest.ext_voice_sim_q8 = 0;
            latest.seq = latest.seq.wrapping_add(1).max(1);
            let _ = write_control(latest, ipc_dir);
            self.published_q8 = 0;
        }
    }
}

/// Precompute per-hop sliding `CAM++` cosine scores for an offline A/B audition take.
pub fn score_audition_take_campp(
    raw_pcm: &[i16],
    sidecar: &CamppSidecar,
    target: &[f32],
) -> Vec<Option<f32>> {
    let n_hops = raw_pcm.len() / HOP;
    let mut scores = vec![None; n_hops];
    if n_hops == 0 {
        return scores;
    }
    let mut ds = Downsampler48To16::new();
    let mut pcm_16k = Vec::with_capacity(n_hops * 160 + 16);
    for &s in &raw_pcm[..n_hops * HOP] {
        if let Some(y) = ds.push(f32::from(s) * (1.0 / 32768.0)) {
            pcm_16k.push(y);
        }
    }
    ds.finish(|y| pcm_16k.push(y));
    let stride = 15usize; // 150 ms stride
    let mut h = 0usize;
    while h < n_hops {
        let end = ((h + stride).min(n_hops)) * 160;
        let start = end.saturating_sub(CAMPP_WINDOW_16K);
        let seg = &pcm_16k[start..end];
        let sim = if seg.len() >= 4_800 {
            sidecar.score_16k(seg, target)
        } else {
            None
        };
        for slot in &mut scores[h..(h + stride).min(n_hops)] {
            *slot = sim;
        }
        h += stride;
    }
    scores
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn campp_embedding_roundtrip_and_crc_rejects_corruption() {
        let dir = std::env::temp_dir().join("ag_campp_codec_test");
        let _ = fs::remove_dir_all(&dir);
        let emb: Vec<f32> = (0..192).map(|i| (i as f32 + 1.0) * 0.01).collect();
        assert!(save_campp_embedding(&dir, &emb).is_ok());
        let loaded = load_campp_embedding(&dir);
        assert!(loaded.is_some());
        if let Some(v) = loaded {
            assert_eq!(v.len(), 192);
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4);
        }
        let p = campp_voiceprint_path(&dir);
        if let Ok(mut b) = fs::read(&p) {
            b[20] ^= 0x55;
            let _ = fs::write(&p, b);
            assert!(load_campp_embedding(&dir).is_none());
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
