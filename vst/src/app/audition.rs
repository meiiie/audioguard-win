//! RAM-only up-to-15 s A/B microphone audition recorder, 5 s RAM voiceprint enrollment,
//! off-thread re-renderer, and speaker player.
//!
//! Keeps raw microphone audio strictly in RAM and wraps capture in `AuditionBypassGuard` so
//! Equalizer APO never double-filters raw recordings or voiceprint enrollment samples.

use std::path::Path;
use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use audio_core::HOP;

use super::live_mic::LiveMicSnapshot;
use crate::domain::{LiveControlState, ShieldMode, VoiceprintBlob};
use crate::dsp::{
    DenoiserBackend, HopOptions, SPECTRUM_BANDS, VoiceLock, compute_37_bands, rms_db,
};
use crate::infra::campp_sidecar::{CamppSidecar, save_campp_embedding, score_audition_take_campp};
use crate::infra::eqapo::resolve_wavein_device_id;
use crate::infra::ipc_store::{AuditionBypassGuard, write_voiceprint};
use crate::infra::win_audio_io::{
    HWaveOut, WHDR_DONE, WaveHdr, WaveInSession, default_wave_out_id, pcm_48k_mono, waveOutClose,
    waveOutOpen, waveOutPrepareHeader, waveOutReset, waveOutUnprepareHeader, waveOutWrite,
};

pub const CMD_NONE: u8 = 0;
pub const CMD_RECORD: u8 = 1;
pub const CMD_PLAY_RAW: u8 = 2;
pub const CMD_PLAY_CLEAN: u8 = 3;
pub const CMD_STOP: u8 = 4;
pub const CMD_ENROLL_VOICE: u8 = 5;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AuditionState {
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

pub const AUDITION_MAX_HOPS: usize = 1_500; // 15.0 s @ 10 ms/hop (~1.44 MB RAM)
pub const ENROLL_HOPS: usize = 500; // 5.0 s @ 10 ms/hop (strictly in RAM, zeroed after enroll)

pub struct AuditionTake {
    pub raw_pcm: Vec<i16>,
    pub clean_pcm: Vec<i16>,
    pub clean_mode: u32,
    pub clean_att_bits: u32,
    pub clean_cough: bool,
    pub clean_strict: bool,
    pub clean_voice_lock: bool,
    pub clean_slot: u8,
    pub clean_vp_seq: u8,
    pub duration_s: f32,
    pub cut_db: f32,
}

impl AuditionTake {
    pub fn ready_state(&self) -> AuditionState {
        AuditionState::Ready {
            duration_s: self.duration_s,
            cut_db: self.cut_db,
        }
    }

    pub fn refresh_clean_if_stale(
        &mut self,
        engine: &mut Option<DenoiserBackend>,
        ctrl: LiveControlState,
        loaded_slot: u8,
        campp: Option<&CamppSidecar>,
        campp_target: Option<&[f32]>,
    ) {
        if ctrl.mode == self.clean_mode
            && ctrl.att_lim.to_bits() == self.clean_att_bits
            && ctrl.cough_guard == self.clean_cough
            && ctrl.strict_gate == self.clean_strict
            && ctrl.voice_lock == self.clean_voice_lock
            && loaded_slot == self.clean_slot
            && ctrl.vp_seq == self.clean_vp_seq
        {
            return;
        }
        let (clean, cut_db) = render_clean_take(engine, &self.raw_pcm, ctrl, campp, campp_target);
        self.clean_pcm = clean;
        self.clean_mode = ctrl.mode;
        self.clean_att_bits = ctrl.att_lim.to_bits();
        self.clean_cough = ctrl.cough_guard;
        self.clean_strict = ctrl.strict_gate;
        self.clean_voice_lock = ctrl.voice_lock;
        self.clean_slot = loaded_slot;
        self.clean_vp_seq = ctrl.vp_seq;
        self.cut_db = cut_db;
    }
}

pub fn render_clean_take(
    engine: &mut Option<DenoiserBackend>,
    raw_pcm: &[i16],
    ctrl: LiveControlState,
    campp: Option<&CamppSidecar>,
    campp_target: Option<&[f32]>,
) -> (Vec<i16>, f32) {
    let n_hops = raw_pcm.len() / HOP;
    if n_hops == 0 {
        return (Vec::new(), 0.0);
    }
    let Some(eng) = engine.as_mut() else {
        return (raw_pcm.to_vec(), 0.0);
    };
    eng.reset();
    let mode = ShieldMode::from_param(ctrl.mode_param());
    let att_db = ctrl.att_db();
    let warmup = n_hops.min(15);
    let mut fr = [0.0f32; HOP];
    for h in 0..warmup {
        for (dst, &s) in fr.iter_mut().zip(&raw_pcm[h * HOP..(h + 1) * HOP]) {
            *dst = f32::from(s) * (1.0 / 32768.0);
        }
        let _ = eng.process_hop(
            &fr,
            HopOptions {
                mode,
                mix: 1.0,
                att_lim_db: att_db,
                cough_guard: false,
                strict_gate: false,
                voice_lock: false,
                ext_voice_sim: None,
            },
        );
    }

    let campp_scores = if ctrl.voice_lock
        && let (Some(sc), Some(tgt)) = (campp, campp_target)
    {
        Some(score_audition_take_campp(raw_pcm, sc, tgt))
    } else {
        None
    };

    let base_opts = HopOptions {
        mode,
        mix: 1.0,
        att_lim_db: att_db,
        cough_guard: ctrl.cough_guard,
        strict_gate: ctrl.strict_gate,
        voice_lock: ctrl.voice_lock,
        ext_voice_sim: None,
    };
    let mut clean = Vec::with_capacity(n_hops * HOP);
    let (mut in_e, mut out_e) = (0.0f64, 0.0f64);
    for h in 0..n_hops {
        for (dst, &s) in fr.iter_mut().zip(&raw_pcm[h * HOP..(h + 1) * HOP]) {
            let v = f32::from(s) * (1.0 / 32768.0);
            *dst = v;
            in_e += f64::from(v) * f64::from(v);
        }
        let mut opts = base_opts;
        opts.ext_voice_sim = campp_scores
            .as_ref()
            .and_then(|v| v.get(h).copied().flatten());
        let rep = eng.process_hop(&fr, opts);
        for &y in &rep.frame {
            out_e += f64::from(y) * f64::from(y);
            clean.push((y.clamp(-1.0, 1.0) * 32767.0).round() as i16);
        }
    }
    let denom = (n_hops * HOP) as f64;
    let in_db = 10.0 * ((in_e / denom) + 1e-12).log10();
    let out_db = 10.0 * ((out_e / denom) + 1e-12).log10();
    (clean, ((in_db - out_db) as f32).clamp(0.0, 48.0))
}

#[allow(clippy::too_many_arguments)]
pub fn record_audition_take(
    ipc_dir: &Path,
    want_mic: &str,
    rec_ctrl: LiveControlState,
    stop: &AtomicBool,
    audition_cmd: &AtomicU8,
    snap: &Mutex<LiveMicSnapshot>,
    engine: &mut Option<DenoiserBackend>,
    loaded_slot: u8,
    campp: Option<&CamppSidecar>,
    campp_target: Option<&[f32]>,
    smooth_bands: &mut [f32; SPECTRUM_BANDS],
) -> Option<AuditionTake> {
    let bypass_guard = AuditionBypassGuard::engage(ipc_dir, rec_ctrl);
    thread::sleep(Duration::from_millis(55));
    let mut cap = WaveInSession::open(resolve_wavein_device_id(want_mic))?;
    let mut raw_pcm = Vec::with_capacity(AUDITION_MAX_HOPS * HOP);
    let mut hops = 0usize;
    let max_s = AUDITION_MAX_HOPS as f32 * 0.01;

    while hops < AUDITION_MAX_HOPS && !stop.load(Ordering::Relaxed) {
        let pending = audition_cmd.load(Ordering::Acquire);
        if pending == CMD_STOP {
            let _ = audition_cmd.swap(CMD_NONE, Ordering::AcqRel);
            break;
        }
        if pending != CMD_NONE {
            break;
        }
        let mut drained = false;
        while hops < AUDITION_MAX_HOPS && !stop.load(Ordering::Relaxed) {
            let Some(fr) = cap.poll_hop() else {
                break;
            };
            drained = true;
            for &s in &fr {
                raw_pcm.push((s.clamp(-1.0, 1.0) * 32767.0).round() as i16);
            }
            hops += 1;
            let (in_pk, in_db) = rms_db(&fr);
            smooth_spectrum_step(smooth_bands, &compute_37_bands(&fr), 0.65, 0.82);
            if let Ok(mut g) = snap.lock() {
                g.mic_active = true;
                g.in_peak = in_pk;
                g.out_peak = in_pk;
                g.in_db = in_db;
                g.out_db = in_db;
                g.bands = *smooth_bands;
                g.audition = AuditionState::Recording {
                    elapsed_s: hops as f32 * 0.01,
                    max_s,
                };
            }
        }
        if !drained {
            thread::sleep(Duration::from_millis(3));
        }
    }

    drop(cap);
    drop(bypass_guard);
    if hops < 30 || stop.load(Ordering::Relaxed) {
        return None;
    }
    let (clean_pcm, cut_db) = render_clean_take(engine, &raw_pcm, rec_ctrl, campp, campp_target);
    Some(AuditionTake {
        raw_pcm,
        clean_pcm,
        clean_mode: rec_ctrl.mode,
        clean_att_bits: rec_ctrl.att_lim.to_bits(),
        clean_cough: rec_ctrl.cough_guard,
        clean_strict: rec_ctrl.strict_gate,
        clean_voice_lock: rec_ctrl.voice_lock,
        clean_slot: loaded_slot,
        clean_vp_seq: rec_ctrl.vp_seq,
        duration_s: hops as f32 * 0.01,
        cut_db,
    })
}

/// Record 5.0 seconds strictly in RAM, extract speaker `VoiceprintBlob`, zero raw PCM in RAM,
/// persist `voiceprint_vst.bin` (288 bytes, zero raw audio), and return the enrolled blob.
#[allow(clippy::too_many_arguments)]
pub fn record_and_enroll_voice(
    ipc_dir: &Path,
    want_mic: &str,
    rec_ctrl: LiveControlState,
    stop: &AtomicBool,
    audition_cmd: &AtomicU8,
    snap: &Mutex<LiveMicSnapshot>,
    campp: Option<&CamppSidecar>,
    smooth_bands: &mut [f32; SPECTRUM_BANDS],
) -> (Option<VoiceprintBlob>, Option<Vec<f32>>) {
    let bypass_guard = AuditionBypassGuard::engage(ipc_dir, rec_ctrl);
    thread::sleep(Duration::from_millis(55));
    let Some(mut cap) = WaveInSession::open(resolve_wavein_device_id(want_mic)) else {
        return (None, None);
    };
    let mut raw_f32 = Vec::with_capacity(ENROLL_HOPS * HOP);
    let mut hops = 0usize;
    let max_s = ENROLL_HOPS as f32 * 0.01;

    while hops < ENROLL_HOPS && !stop.load(Ordering::Relaxed) {
        let pending = audition_cmd.load(Ordering::Acquire);
        if pending == CMD_STOP {
            let _ = audition_cmd.swap(CMD_NONE, Ordering::AcqRel);
            break;
        }
        if pending != CMD_NONE {
            break;
        }
        let mut drained = false;
        while hops < ENROLL_HOPS && !stop.load(Ordering::Relaxed) {
            let Some(fr) = cap.poll_hop() else {
                break;
            };
            drained = true;
            raw_f32.extend_from_slice(&fr);
            hops += 1;
            let (in_pk, in_db) = rms_db(&fr);
            smooth_spectrum_step(smooth_bands, &compute_37_bands(&fr), 0.65, 0.82);
            if let Ok(mut g) = snap.lock() {
                g.mic_active = true;
                g.in_peak = in_pk;
                g.out_peak = in_pk;
                g.in_db = in_db;
                g.out_db = in_db;
                g.bands = *smooth_bands;
                g.audition = AuditionState::EnrollingVoice {
                    elapsed_s: hops as f32 * 0.01,
                    max_s,
                };
            }
        }
        if !drained {
            thread::sleep(Duration::from_millis(3));
        }
    }

    drop(cap);
    drop(bypass_guard);
    let (enrolled, campp_emb) = if !stop.load(Ordering::Relaxed) {
        let vp = VoiceLock::enroll_from_pcm_48k(&raw_f32);
        let ce = campp.and_then(|sc| sc.extract_48k(&raw_f32));
        (vp, ce)
    } else {
        (None, None)
    };
    raw_f32.fill(0.0);
    if let Some(ref vp) = enrolled {
        let _ = write_voiceprint(vp, ipc_dir);
    }
    if let Some(ref ce) = campp_emb {
        let _ = save_campp_embedding(ipc_dir, ce);
    }
    (enrolled, campp_emb)
}

#[allow(clippy::too_many_arguments)]
pub fn play_pcm_blocking(
    stop: &AtomicBool,
    audition_cmd: &AtomicU8,
    snap: &Mutex<LiveMicSnapshot>,
    pcm_samples: &[i16],
    is_clean: bool,
    duration_s: f32,
    cut_db: f32,
    smooth_bands: &mut [f32; SPECTRUM_BANDS],
) {
    if pcm_samples.len() < HOP || stop.load(Ordering::Relaxed) {
        return;
    }
    let fmt = pcm_48k_mono();
    let mut hwo: HWaveOut = ptr::null_mut();
    if unsafe { waveOutOpen(&mut hwo, default_wave_out_id(), &fmt, 0, 0, 0) } != 0 || hwo.is_null()
    {
        return;
    }
    let mut data = pcm_samples.to_vec();
    // Apply a 5 ms (240-sample) cosine fade-in / fade-out to prevent speaker start/stop clicks.
    let fade = 240usize.min(data.len() / 2);
    for i in 0..fade {
        let w = 0.5 * (1.0 - (std::f32::consts::PI * (i as f32 + 0.5) / fade as f32).cos());
        data[i] = (f32::from(data[i]) * w).round() as i16;
        let tail = data.len() - 1 - i;
        data[tail] = (f32::from(data[tail]) * w).round() as i16;
    }
    let mut hdr: WaveHdr = unsafe { std::mem::zeroed() };
    hdr.lp_data = data.as_mut_ptr().cast();
    hdr.dw_buffer_length = (data.len() * 2) as u32;
    let hdr_sz = std::mem::size_of::<WaveHdr>() as u32;
    if unsafe { waveOutPrepareHeader(hwo, &mut hdr, hdr_sz) } != 0
        || unsafe { waveOutWrite(hwo, &mut hdr, hdr_sz) } != 0
    {
        unsafe {
            let _ = waveOutClose(hwo);
        }
        return;
    }

    let total_hops = data.len() / HOP;
    let started = Instant::now();
    let total_s = total_hops as f32 * 0.01;
    while (unsafe { ptr::read_volatile(&hdr.dw_flags) } & WHDR_DONE) == 0 {
        if stop.load(Ordering::Relaxed) || audition_cmd.load(Ordering::Acquire) != CMD_NONE {
            unsafe {
                let _ = waveOutReset(hwo);
            }
            break;
        }
        let elapsed = started.elapsed().as_secs_f32();
        let prog = (elapsed / total_s.max(0.1)).clamp(0.0, 1.0);
        let hop_idx = ((elapsed * 100.0) as usize).min(total_hops.saturating_sub(1));
        let start = hop_idx * HOP;
        let mut fr = [0.0f32; HOP];
        for (dst, &s) in fr.iter_mut().zip(&data[start..start + HOP]) {
            *dst = f32::from(s) * (1.0 / 32768.0);
        }
        let (pk, db) = rms_db(&fr);
        smooth_spectrum_step(smooth_bands, &compute_37_bands(&fr), 0.65, 0.80);
        if let Ok(mut g) = snap.lock() {
            g.in_peak = pk;
            g.out_peak = pk;
            g.in_db = db;
            g.out_db = db;
            g.bands = *smooth_bands;
            g.audition = if is_clean {
                AuditionState::PlayingClean {
                    progress: prog,
                    duration_s,
                    cut_db,
                }
            } else {
                AuditionState::PlayingRaw {
                    progress: prog,
                    duration_s,
                    cut_db,
                }
            };
        }
        thread::sleep(Duration::from_millis(16));
    }
    unsafe {
        let _ = waveOutUnprepareHeader(hwo, &mut hdr, hdr_sz);
        let _ = waveOutClose(hwo);
    }
}

pub fn smooth_spectrum_step(
    smooth: &mut [f32; SPECTRUM_BANDS],
    raw: &[f32; SPECTRUM_BANDS],
    rise: f32,
    fall_keep: f32,
) {
    let fall_new = 1.0 - fall_keep;
    for (s, &r) in smooth.iter_mut().zip(raw) {
        *s = if r > *s {
            *s + (r - *s) * rise
        } else {
            *s * fall_keep + r * fall_new
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_clean_take_without_engine_returns_raw_and_zero_cut() {
        let raw = vec![1000i16; HOP * 4];
        let mut none_eng: Option<DenoiserBackend> = None;
        let (out, cut) =
            render_clean_take(&mut none_eng, &raw, LiveControlState::default(), None, None);
        assert_eq!(out.len(), raw.len());
        assert_eq!(cut, 0.0);
    }
}
