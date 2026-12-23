//! Real-time RAM-only Windows microphone monitor, 37-band Goertzel spectrum analyzer,
//! live DFN3-LL + HarmonicShield preview engine, and 1-click A/B speaker audition.
//!
//! Uses only built-in Windows `winmm.dll` (`waveIn*` / `waveOut*`) with zero extra crates.
//! Microphone audio is strictly kept in RAM, never written to disk, and the capture handle
//! is closed immediately whenever the window is hidden, muted, or playing back A/B audio
//! (eliminating acoustic feedback on laptop speakers).

use std::f32::consts::TAU;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use audio_core::{Frame, HOP};

use crate::dfn3_ll::{Dfn3Engine, ShieldMode};
use crate::ipc::LiveControlState;
use crate::setup_actions::find_local_models_dir;

pub const SPECTRUM_BANDS: usize = 37;
const SAMPLE_RATE: u32 = 48_000;
const AUDITION_HOPS: usize = 350; // 3.5 seconds @ 10 ms/hop
const NUM_BUFS: usize = 4;

const WAVE_FORMAT_PCM: u16 = 1;
const WAVE_MAPPER: u32 = 0xFFFF_FFFF;
const WHDR_DONE: u32 = 0x0000_0001;

type HWaveIn = *mut std::ffi::c_void;
type HWaveOut = *mut std::ffi::c_void;
type MmResult = u32;

#[repr(C)]
#[derive(Clone, Copy)]
struct WaveFormatEx {
    w_format_tag: u16,
    n_channels: u16,
    n_samples_per_sec: u32,
    n_avg_bytes_per_sec: u32,
    n_block_align: u16,
    w_bits_per_sample: u16,
    cb_size: u16,
}

#[repr(C)]
struct WaveHdr {
    lp_data: *mut u8,
    dw_buffer_length: u32,
    dw_bytes_recorded: u32,
    dw_user: usize,
    dw_flags: u32,
    dw_loops: u32,
    lp_next: *mut WaveHdr,
    reserved: usize,
}

#[repr(C)]
struct WaveInCapsW {
    w_mid: u16,
    w_pid: u16,
    v_driver_version: u32,
    sz_pname: [u16; 32],
    dw_formats: u32,
    w_channels: u16,
    w_reserved1: u16,
}

#[link(name = "winmm")]
unsafe extern "system" {
    fn waveInGetNumDevs() -> u32;
    fn waveInGetDevCapsW(u_device_id: usize, pwic: *mut WaveInCapsW, cbwic: u32) -> MmResult;
    fn waveInOpen(
        phwi: *mut HWaveIn,
        u_device_id: u32,
        pwfx: *const WaveFormatEx,
        dw_callback: usize,
        dw_instance: usize,
        fdw_open: u32,
    ) -> MmResult;
    fn waveInPrepareHeader(hwi: HWaveIn, pwh: *mut WaveHdr, cbwh: u32) -> MmResult;
    fn waveInUnprepareHeader(hwi: HWaveIn, pwh: *mut WaveHdr, cbwh: u32) -> MmResult;
    fn waveInAddBuffer(hwi: HWaveIn, pwh: *mut WaveHdr, cbwh: u32) -> MmResult;
    fn waveInStart(hwi: HWaveIn) -> MmResult;
    fn waveInStop(hwi: HWaveIn) -> MmResult;
    fn waveInReset(hwi: HWaveIn) -> MmResult;
    fn waveInClose(hwi: HWaveIn) -> MmResult;

    fn waveOutOpen(
        phwo: *mut HWaveOut,
        u_device_id: u32,
        pwfx: *const WaveFormatEx,
        dw_callback: usize,
        dw_instance: usize,
        fdw_open: u32,
    ) -> MmResult;
    fn waveOutPrepareHeader(hwo: HWaveOut, pwh: *mut WaveHdr, cbwh: u32) -> MmResult;
    fn waveOutUnprepareHeader(hwo: HWaveOut, pwh: *mut WaveHdr, cbwh: u32) -> MmResult;
    fn waveOutWrite(hwo: HWaveOut, pwh: *mut WaveHdr, cbwh: u32) -> MmResult;
    fn waveOutReset(hwo: HWaveOut) -> MmResult;
    fn waveOutClose(hwo: HWaveOut) -> MmResult;
}

fn pcm_48k_mono() -> WaveFormatEx {
    WaveFormatEx {
        w_format_tag: WAVE_FORMAT_PCM,
        n_channels: 1,
        n_samples_per_sec: SAMPLE_RATE,
        n_avg_bytes_per_sec: SAMPLE_RATE * 2,
        n_block_align: 2,
        w_bits_per_sample: 16,
        cb_size: 0,
    }
}

/// Queries the active default Windows capture microphone name (truncated cleanly if needed).
pub fn query_default_mic_name() -> Option<String> {
    unsafe {
        if waveInGetNumDevs() == 0 {
            return None;
        }
        let mut caps: WaveInCapsW = std::mem::zeroed();
        if waveInGetDevCapsW(0, &mut caps, std::mem::size_of::<WaveInCapsW>() as u32) != 0 {
            return None;
        }
        let len = caps
            .sz_pname
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(caps.sz_pname.len());
        let raw = String::from_utf16_lossy(&caps.sz_pname[..len]);
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    }
}

struct SpectrumLut {
    hann: [f32; HOP],
    coeffs: [f32; SPECTRUM_BANDS],
}

static SPEC_LUT: OnceLock<SpectrumLut> = OnceLock::new();

fn spec_lut() -> &'static SpectrumLut {
    SPEC_LUT.get_or_init(|| {
        let mut hann = [0.0f32; HOP];
        for (i, slot) in hann.iter_mut().enumerate() {
            *slot = 0.5 - 0.5 * (TAU * i as f32 / (HOP - 1) as f32).cos();
        }
        let mut coeffs = [0.0f32; SPECTRUM_BANDS];
        let f_min = 85.0f32;
        let f_max = 7_600.0f32;
        let ratio = f_max / f_min;
        for (b, slot) in coeffs.iter_mut().enumerate() {
            let frac = b as f32 / (SPECTRUM_BANDS - 1) as f32;
            let hz = f_min * ratio.powf(frac);
            *slot = 2.0 * (TAU * hz / SAMPLE_RATE as f32).cos();
        }
        SpectrumLut { hann, coeffs }
    })
}

/// Computes 37 real log-spaced acoustic band energies (`85 Hz .. 7.6 kHz`) in `0.0..=1.0`.
pub fn compute_37_bands(frame: &Frame) -> [f32; SPECTRUM_BANDS] {
    let lut = spec_lut();
    let mut win = [0.0f32; HOP];
    for i in 0..HOP {
        win[i] = frame[i] * lut.hann[i];
    }
    let mut out = [0.0f32; SPECTRUM_BANDS];
    let norm = 2.0 / (HOP as f32 * 0.5);
    for (b, &coeff) in lut.coeffs.iter().enumerate() {
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        for &x in &win {
            let s0 = x + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        let mag2 = (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0);
        let amp = mag2.sqrt() * norm;
        let db = 20.0 * (amp + 1e-6).log10();
        out[b] = ((db + 56.0) / 48.0).clamp(0.0, 1.0);
    }
    out
}

#[inline]
fn rms_db(frame: &Frame) -> (f32, f32) {
    let mut peak = 0.0f32;
    let mut sum2 = 0.0f32;
    for &s in frame {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sum2 += s * s;
    }
    let rms = (sum2 / HOP as f32).sqrt();
    let db = if rms <= 1e-5 {
        -72.0
    } else {
        (20.0 * rms.log10()).clamp(-72.0, 0.0)
    };
    (peak, db)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AuditionState {
    Idle,
    Recording { progress: f32, remaining_s: f32 },
    PlayingRaw { progress: f32 },
    PlayingClean { progress: f32 },
}

#[derive(Debug, Clone)]
pub struct LiveMicSnapshot {
    pub mic_active: bool,
    pub mic_name: String,
    pub has_engine: bool,
    pub in_peak: f32,
    pub out_peak: f32,
    pub in_db: f32,
    pub out_db: f32,
    pub reduction_db: f32,
    pub proc_ms: f32,
    pub bands: [f32; SPECTRUM_BANDS],
    pub audition: AuditionState,
}

impl Default for LiveMicSnapshot {
    fn default() -> Self {
        Self {
            mic_active: false,
            mic_name: String::new(),
            has_engine: false,
            in_peak: 0.0,
            out_peak: 0.0,
            in_db: -72.0,
            out_db: -72.0,
            reduction_db: 0.0,
            proc_ms: 0.0,
            bands: [0.0; SPECTRUM_BANDS],
            audition: AuditionState::Idle,
        }
    }
}

struct SharedState {
    stop: AtomicBool,
    want_capture: AtomicBool,
    audition_req: AtomicBool,
    audition_cancel: AtomicBool,
    control: Mutex<LiveControlState>,
    snap: Mutex<LiveMicSnapshot>,
}

pub struct LiveMicMonitor {
    shared: Arc<SharedState>,
    thread: Option<JoinHandle<()>>,
}

impl LiveMicMonitor {
    pub fn start(app_dir: PathBuf, initial_control: LiveControlState) -> Self {
        let mic_name = query_default_mic_name().unwrap_or_default();
        let init_snap = LiveMicSnapshot {
            mic_name,
            ..LiveMicSnapshot::default()
        };
        let shared = Arc::new(SharedState {
            stop: AtomicBool::new(false),
            want_capture: AtomicBool::new(false),
            audition_req: AtomicBool::new(false),
            audition_cancel: AtomicBool::new(false),
            control: Mutex::new(initial_control),
            snap: Mutex::new(init_snap),
        });
        let worker_shared = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name("ag-live-mic".into())
            .spawn(move || mic_worker_loop(worker_shared, app_dir))
            .ok();
        Self {
            shared,
            thread: handle,
        }
    }

    pub fn set_capture_desired(&self, active: bool) {
        self.shared.want_capture.store(active, Ordering::Relaxed);
    }

    pub fn set_control(&self, ctrl: LiveControlState) {
        if let Ok(mut g) = self.shared.control.lock() {
            *g = ctrl;
        }
    }

    pub fn toggle_audition(&self) {
        let is_idle = self
            .shared
            .snap
            .lock()
            .map(|g| matches!(g.audition, AuditionState::Idle))
            .unwrap_or(true);
        if is_idle {
            self.shared.audition_cancel.store(false, Ordering::Relaxed);
            self.shared.audition_req.store(true, Ordering::Relaxed);
        } else {
            self.shared.audition_req.store(false, Ordering::Relaxed);
            self.shared.audition_cancel.store(true, Ordering::Relaxed);
        }
    }

    pub fn snapshot(&self) -> LiveMicSnapshot {
        self.shared
            .snap
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

impl Drop for LiveMicMonitor {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        self.shared.audition_cancel.store(true, Ordering::Relaxed);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

struct WaveInSession {
    handle: HWaveIn,
    bufs: Box<[[i16; HOP]; NUM_BUFS]>,
    hdrs: Box<[WaveHdr; NUM_BUFS]>,
    cursor: usize,
}

impl WaveInSession {
    fn open() -> Option<Self> {
        let fmt = pcm_48k_mono();
        let mut handle: HWaveIn = ptr::null_mut();
        let rc = unsafe { waveInOpen(&mut handle, WAVE_MAPPER, &fmt, 0, 0, 0) };
        if rc != 0 || handle.is_null() {
            return None;
        }
        let mut bufs = Box::new([[0i16; HOP]; NUM_BUFS]);
        let mut hdrs: Box<[WaveHdr; NUM_BUFS]> = Box::new(unsafe { std::mem::zeroed() });
        let hdr_sz = std::mem::size_of::<WaveHdr>() as u32;
        let buf_bytes = (HOP * 2) as u32;
        for i in 0..NUM_BUFS {
            hdrs[i].lp_data = bufs[i].as_mut_ptr().cast();
            hdrs[i].dw_buffer_length = buf_bytes;
            unsafe {
                if waveInPrepareHeader(handle, &mut hdrs[i], hdr_sz) != 0
                    || waveInAddBuffer(handle, &mut hdrs[i], hdr_sz) != 0
                {
                    let _ = waveInClose(handle);
                    return None;
                }
            }
        }
        if unsafe { waveInStart(handle) } != 0 {
            Self::teardown(handle, &mut hdrs);
            return None;
        }
        Some(Self {
            handle,
            bufs,
            hdrs,
            cursor: 0,
        })
    }

    fn poll_hop(&mut self) -> Option<Frame> {
        let idx = self.cursor;
        let flags = unsafe { ptr::read_volatile(&self.hdrs[idx].dw_flags) };
        if (flags & WHDR_DONE) == 0 {
            return None;
        }
        let mut frame = [0.0f32; HOP];
        for (dst, &s) in frame.iter_mut().zip(&self.bufs[idx]) {
            *dst = f32::from(s) * (1.0 / 32768.0);
        }
        unsafe {
            ptr::write_volatile(&mut self.hdrs[idx].dw_flags, flags & !WHDR_DONE);
            let hdr_sz = std::mem::size_of::<WaveHdr>() as u32;
            let _ = waveInAddBuffer(self.handle, &mut self.hdrs[idx], hdr_sz);
        }
        self.cursor = (idx + 1) % NUM_BUFS;
        Some(frame)
    }

    fn teardown(handle: HWaveIn, hdrs: &mut [WaveHdr; NUM_BUFS]) {
        let hdr_sz = std::mem::size_of::<WaveHdr>() as u32;
        unsafe {
            let _ = waveInStop(handle);
            let _ = waveInReset(handle);
            for h in hdrs.iter_mut() {
                let _ = waveInUnprepareHeader(handle, h, hdr_sz);
            }
            let _ = waveInClose(handle);
        }
    }
}

impl Drop for WaveInSession {
    fn drop(&mut self) {
        Self::teardown(self.handle, &mut self.hdrs);
    }
}

fn play_pcm_blocking(
    shared: &SharedState,
    pcm_samples: &[i16],
    is_clean: bool,
    smooth_bands: &mut [f32; SPECTRUM_BANDS],
) {
    if pcm_samples.len() < HOP || shared.stop.load(Ordering::Relaxed) {
        return;
    }
    let fmt = pcm_48k_mono();
    let mut hwo: HWaveOut = ptr::null_mut();
    if unsafe { waveOutOpen(&mut hwo, WAVE_MAPPER, &fmt, 0, 0, 0) } != 0 || hwo.is_null() {
        return;
    }
    let mut data = pcm_samples.to_vec();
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
        if shared.stop.load(Ordering::Relaxed) || shared.audition_cancel.load(Ordering::Relaxed) {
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
        let raw_bands = compute_37_bands(&fr);
        for (s, &r) in smooth_bands.iter_mut().zip(&raw_bands) {
            *s = if r > *s {
                *s + (r - *s) * 0.65
            } else {
                *s * 0.80 + r * 0.20
            };
        }
        if let Ok(mut g) = shared.snap.lock() {
            g.in_peak = pk;
            g.out_peak = pk;
            g.in_db = db;
            g.out_db = db;
            g.bands = *smooth_bands;
            g.audition = if is_clean {
                AuditionState::PlayingClean { progress: prog }
            } else {
                AuditionState::PlayingRaw { progress: prog }
            };
        }
        thread::sleep(Duration::from_millis(16));
    }

    unsafe {
        let _ = waveOutUnprepareHeader(hwo, &mut hdr, hdr_sz);
        let _ = waveOutClose(hwo);
    }
}

fn mic_worker_loop(shared: Arc<SharedState>, app_dir: PathBuf) {
    let mut engine = find_local_models_dir(&app_dir).and_then(|d| Dfn3Engine::load(&d).ok());
    if let Ok(mut g) = shared.snap.lock() {
        g.has_engine = engine.is_some();
    }

    let mut session: Option<WaveInSession> = None;
    let mut smooth_bands = [0.0f32; SPECTRUM_BANDS];
    let mut smooth_red = 0.0f32;
    let mut smooth_ms = 0.0f32;
    let mut last_probe = Instant::now();

    while !shared.stop.load(Ordering::Relaxed) {
        if engine.is_none()
            && last_probe.elapsed() >= Duration::from_secs(3)
            && let Some(dir) = find_local_models_dir(&app_dir)
        {
            last_probe = Instant::now();
            engine = Dfn3Engine::load(&dir).ok();
            if let Ok(mut g) = shared.snap.lock() {
                g.has_engine = engine.is_some();
            }
        }

        // 1. Handle 1-click RAM-only A/B microphone audition
        if shared.audition_req.swap(false, Ordering::Relaxed) {
            if session.is_none() {
                session = WaveInSession::open();
            }
            if let Some(ref mut cap) = session {
                let mut raw_pcm = Vec::with_capacity(AUDITION_HOPS * HOP);
                let mut clean_pcm = Vec::with_capacity(AUDITION_HOPS * HOP);
                let mut hops = 0usize;
                while hops < AUDITION_HOPS
                    && !shared.stop.load(Ordering::Relaxed)
                    && !shared.audition_cancel.load(Ordering::Relaxed)
                {
                    if let Some(fr) = cap.poll_hop() {
                        let ctrl = shared.control.lock().map(|g| *g).unwrap_or_default();
                        let mode = ShieldMode::from_param(ctrl.mode_param());
                        let t0 = Instant::now();
                        let out = if let Some(ref mut eng) = engine {
                            eng.process_hop(&fr, mode, 1.0, ctrl.att_db())
                        } else {
                            fr
                        };
                        let proc_ms = t0.elapsed().as_secs_f32() * 1000.0;
                        for &s in &fr {
                            raw_pcm.push((s.clamp(-1.0, 1.0) * 32767.0).round() as i16);
                        }
                        for &s in &out {
                            clean_pcm.push((s.clamp(-1.0, 1.0) * 32767.0).round() as i16);
                        }
                        hops += 1;
                        let (in_pk, in_db) = rms_db(&fr);
                        let (out_pk, out_db) = rms_db(&out);
                        let b = compute_37_bands(&out);
                        for (s, &r) in smooth_bands.iter_mut().zip(&b) {
                            *s = if r > *s {
                                *s + (r - *s) * 0.65
                            } else {
                                *s * 0.82 + r * 0.18
                            };
                        }
                        if let Ok(mut g) = shared.snap.lock() {
                            g.mic_active = true;
                            g.in_peak = in_pk;
                            g.out_peak = out_pk;
                            g.in_db = in_db;
                            g.out_db = out_db;
                            g.proc_ms = proc_ms;
                            g.bands = smooth_bands;
                            g.audition = AuditionState::Recording {
                                progress: hops as f32 / AUDITION_HOPS as f32,
                                remaining_s: (AUDITION_HOPS - hops) as f32 * 0.01,
                            };
                        }
                    } else {
                        thread::sleep(Duration::from_millis(4));
                    }
                }
                // Close microphone BEFORE playback so speakers never cause acoustic feedback!
                session = None;
                if hops >= 40
                    && !shared.stop.load(Ordering::Relaxed)
                    && !shared.audition_cancel.load(Ordering::Relaxed)
                {
                    play_pcm_blocking(&shared, &raw_pcm, false, &mut smooth_bands);
                    if !shared.stop.load(Ordering::Relaxed)
                        && !shared.audition_cancel.load(Ordering::Relaxed)
                    {
                        thread::sleep(Duration::from_millis(280));
                        play_pcm_blocking(&shared, &clean_pcm, true, &mut smooth_bands);
                    }
                }
            }
            shared.audition_cancel.store(false, Ordering::Relaxed);
            if let Ok(mut g) = shared.snap.lock() {
                g.audition = AuditionState::Idle;
            }
            continue;
        }

        // 2. Live real-time mic monitor when window is visible & unmuted
        let want = shared.want_capture.load(Ordering::Relaxed);
        if !want {
            if session.is_some() {
                session = None;
                smooth_bands = [0.0; SPECTRUM_BANDS];
                if let Ok(mut g) = shared.snap.lock() {
                    g.mic_active = false;
                    g.in_peak = 0.0;
                    g.out_peak = 0.0;
                    g.in_db = -72.0;
                    g.out_db = -72.0;
                    g.reduction_db = 0.0;
                    g.bands = [0.0; SPECTRUM_BANDS];
                }
            }
            thread::sleep(Duration::from_millis(35));
            continue;
        }

        if session.is_none() {
            session = WaveInSession::open();
            if session.is_none() {
                if let Ok(mut g) = shared.snap.lock() {
                    g.mic_active = false;
                }
                thread::sleep(Duration::from_millis(350));
                continue;
            }
            if let Ok(mut g) = shared.snap.lock() {
                g.mic_active = true;
                if g.mic_name.is_empty() {
                    g.mic_name = query_default_mic_name().unwrap_or_default();
                }
            }
        }

        if let Some(ref mut cap) = session {
            if let Some(fr) = cap.poll_hop() {
                let ctrl = shared.control.lock().map(|g| *g).unwrap_or_default();
                let (in_pk, in_db) = rms_db(&fr);
                let (out_fr, proc_ms) = if ctrl.muted {
                    ([0.0f32; HOP], 0.0)
                } else if ctrl.enabled
                    && let Some(ref mut eng) = engine
                {
                    let mode = ShieldMode::from_param(ctrl.mode_param());
                    let t0 = Instant::now();
                    let y = eng.process_hop(&fr, mode, ctrl.mix, ctrl.att_db());
                    (y, t0.elapsed().as_secs_f32() * 1000.0)
                } else {
                    (fr, 0.0)
                };
                let (out_pk, out_db) = rms_db(&out_fr);
                let inst_red = if ctrl.enabled && !ctrl.muted && in_db > -64.0 {
                    (in_db - out_db).clamp(0.0, 48.0)
                } else {
                    0.0
                };
                smooth_red = smooth_red * 0.88 + inst_red * 0.12;
                smooth_ms = if proc_ms > 0.0 {
                    if smooth_ms <= 0.01 {
                        proc_ms
                    } else {
                        smooth_ms * 0.90 + proc_ms * 0.10
                    }
                } else {
                    smooth_ms * 0.85
                };
                let display_fr = if ctrl.enabled { &out_fr } else { &fr };
                let b = compute_37_bands(display_fr);
                for (s, &r) in smooth_bands.iter_mut().zip(&b) {
                    *s = if r > *s {
                        *s + (r - *s) * 0.62
                    } else {
                        *s * 0.84 + r * 0.16
                    };
                }
                if let Ok(mut g) = shared.snap.lock() {
                    g.mic_active = true;
                    g.in_peak = in_pk;
                    g.out_peak = out_pk;
                    g.in_db = in_db;
                    g.out_db = out_db;
                    g.reduction_db = smooth_red;
                    g.proc_ms = smooth_ms;
                    g.bands = smooth_bands;
                }
            } else {
                thread::sleep(Duration::from_millis(4));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn goertzel_37_bands_resolve_pitch_and_silence_accurately() {
        let silence = [0.0f32; HOP];
        let sb = compute_37_bands(&silence);
        assert!(sb.iter().all(|&v| v < 0.01));

        let tone_440: Frame =
            std::array::from_fn(|i| 0.35 * (TAU * 440.0 * i as f32 / SAMPLE_RATE as f32).sin());
        let b440 = compute_37_bands(&tone_440);
        let peak_idx_440 = b440
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();

        let tone_2400: Frame =
            std::array::from_fn(|i| 0.35 * (TAU * 2400.0 * i as f32 / SAMPLE_RATE as f32).sin());
        let b2400 = compute_37_bands(&tone_2400);
        let peak_idx_2400 = b2400
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();

        assert!(b440[peak_idx_440] > 0.70);
        assert!(b2400[peak_idx_2400] > 0.70);
        assert!(
            peak_idx_2400 > peak_idx_440 + 8,
            "2400 Hz bin ({peak_idx_2400}) must sit well above 440 Hz bin ({peak_idx_440})"
        );
    }
}
