//! Real-time RAM-only Windows microphone monitor, 37-band Goertzel spectrum analyzer,
//! live DFN3-LL + HarmonicShield preview engine, and 1-click A/B speaker audition.
//!
//! Uses only built-in Windows `winmm.dll` (`waveIn*` / `waveOut*`) with zero extra crates.
//! Microphone audio is strictly kept in RAM, never written to disk, and the capture handle
//! is closed immediately whenever the window is hidden, muted, or playing back A/B audio
//! (eliminating acoustic feedback on laptop speakers).

use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use audio_core::{Frame, HOP};

use crate::deck_bridge::{SPECTRUM_BANDS, compute_37_bands, query_default_mic_name, rms_db};
use crate::dfn3_ll::{Dfn3Engine, ShieldMode};
use crate::ipc::LiveControlState;
use crate::setup_actions::find_local_models_dir;

const SAMPLE_RATE: u32 = 48_000;
const AUDITION_MAX_HOPS: usize = 1_500; // Up to 15.0 seconds @ 10 ms/hop (RAM-only, ~1.44 MB)
const NUM_BUFS: usize = 4;

const CMD_NONE: u8 = 0;
const CMD_RECORD: u8 = 1;
const CMD_PLAY_RAW: u8 = 2;
const CMD_PLAY_CLEAN: u8 = 3;
const CMD_STOP: u8 = 4;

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

#[link(name = "winmm")]
unsafe extern "system" {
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AuditionState {
    Idle,
    Recording {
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
    audition_cmd: AtomicU8,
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
            audition_cmd: AtomicU8::new(CMD_NONE),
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

    pub fn toggle_record(&self) {
        let cur = self
            .shared
            .snap
            .lock()
            .map(|g| g.audition)
            .unwrap_or(AuditionState::Idle);
        let cmd = if matches!(cur, AuditionState::Recording { .. }) {
            CMD_STOP
        } else {
            CMD_RECORD
        };
        self.shared.audition_cmd.store(cmd, Ordering::Release);
    }

    pub fn toggle_play_raw(&self) {
        let cur = self
            .shared
            .snap
            .lock()
            .map(|g| g.audition)
            .unwrap_or(AuditionState::Idle);
        let cmd = if matches!(cur, AuditionState::PlayingRaw { .. }) {
            CMD_STOP
        } else {
            CMD_PLAY_RAW
        };
        self.shared.audition_cmd.store(cmd, Ordering::Release);
    }

    pub fn toggle_play_clean(&self) {
        let cur = self
            .shared
            .snap
            .lock()
            .map(|g| g.audition)
            .unwrap_or(AuditionState::Idle);
        let cmd = if matches!(cur, AuditionState::PlayingClean { .. }) {
            CMD_STOP
        } else {
            CMD_PLAY_CLEAN
        };
        self.shared.audition_cmd.store(cmd, Ordering::Release);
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
        self.shared.audition_cmd.store(CMD_STOP, Ordering::Release);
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

fn render_clean_take(
    engine: &mut Option<Box<Dfn3Engine>>,
    raw_pcm: &[i16],
    ctrl: LiveControlState,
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
    // Prime DFN3-LL ERB/unit statistics on the recording's own initial 150 ms so hop 0 is converged.
    let warmup = n_hops.min(15);
    let mut fr = [0.0f32; HOP];
    for h in 0..warmup {
        for (dst, &s) in fr.iter_mut().zip(&raw_pcm[h * HOP..(h + 1) * HOP]) {
            *dst = f32::from(s) * (1.0 / 32768.0);
        }
        let _ = eng.process_hop(&fr, mode, 1.0, att_db);
    }

    let mut clean = Vec::with_capacity(n_hops * HOP);
    let mut in_e = 0.0f64;
    let mut out_e = 0.0f64;
    for h in 0..n_hops {
        for (dst, &s) in fr.iter_mut().zip(&raw_pcm[h * HOP..(h + 1) * HOP]) {
            let v = f32::from(s) * (1.0 / 32768.0);
            *dst = v;
            in_e += f64::from(v) * f64::from(v);
        }
        let out = eng.process_hop(&fr, mode, 1.0, att_db);
        for &y in &out {
            out_e += f64::from(y) * f64::from(y);
            clean.push((y.clamp(-1.0, 1.0) * 32767.0).round() as i16);
        }
    }
    let denom = (n_hops * HOP) as f64;
    let in_db = 10.0 * ((in_e / denom) + 1e-12).log10();
    let out_db = 10.0 * ((out_e / denom) + 1e-12).log10();
    let cut_db = ((in_db - out_db) as f32).clamp(0.0, 48.0);
    (clean, cut_db)
}

fn play_pcm_blocking(
    shared: &SharedState,
    pcm_samples: &[i16],
    is_clean: bool,
    duration_s: f32,
    cut_db: f32,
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
        if shared.stop.load(Ordering::Relaxed)
            || shared.audition_cmd.load(Ordering::Acquire) != CMD_NONE
        {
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

struct AuditionTake {
    raw_pcm: Vec<i16>,
    clean_pcm: Vec<i16>,
    clean_mode: u32,
    clean_att_bits: u32,
    duration_s: f32,
    cut_db: f32,
}

fn mic_worker_loop(shared: Arc<SharedState>, app_dir: PathBuf) {
    let mut engine = find_local_models_dir(&app_dir).and_then(|d| Dfn3Engine::load(&d).ok());
    if let Ok(mut g) = shared.snap.lock() {
        g.has_engine = engine.is_some();
    }

    let mut session: Option<WaveInSession> = None;
    let mut saved_take: Option<AuditionTake> = None;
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

        // 1. Handle interactive RAM-only A/B microphone recording & replay commands
        let cmd = shared.audition_cmd.swap(CMD_NONE, Ordering::AcqRel);
        if cmd == CMD_STOP {
            if let Ok(mut g) = shared.snap.lock() {
                g.audition = match saved_take {
                    Some(ref t) => AuditionState::Ready {
                        duration_s: t.duration_s,
                        cut_db: t.cut_db,
                    },
                    None => AuditionState::Idle,
                };
            }
            continue;
        }
        if cmd == CMD_RECORD {
            if session.is_none() {
                session = WaveInSession::open();
            }
            if let Some(ref mut cap) = session {
                let mut raw_pcm = Vec::with_capacity(AUDITION_MAX_HOPS * HOP);
                let mut hops = 0usize;
                let max_s = AUDITION_MAX_HOPS as f32 * 0.01;
                while hops < AUDITION_MAX_HOPS && !shared.stop.load(Ordering::Relaxed) {
                    let pending = shared.audition_cmd.load(Ordering::Acquire);
                    if pending == CMD_STOP {
                        let _ = shared.audition_cmd.swap(CMD_NONE, Ordering::AcqRel);
                        break;
                    }
                    if pending != CMD_NONE {
                        break;
                    }
                    if let Some(fr) = cap.poll_hop() {
                        for &s in &fr {
                            raw_pcm.push((s.clamp(-1.0, 1.0) * 32767.0).round() as i16);
                        }
                        hops += 1;
                        let (in_pk, in_db) = rms_db(&fr);
                        let b = compute_37_bands(&fr);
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
                            g.out_peak = in_pk;
                            g.in_db = in_db;
                            g.out_db = in_db;
                            g.bands = smooth_bands;
                            g.audition = AuditionState::Recording {
                                elapsed_s: hops as f32 * 0.01,
                                max_s,
                            };
                        }
                    } else {
                        thread::sleep(Duration::from_millis(4));
                    }
                }
                // Close microphone immediately after recording so speaker playback never feeds back.
                session = None;
                if hops >= 30 && !shared.stop.load(Ordering::Relaxed) {
                    let ctrl = shared.control.lock().map(|g| *g).unwrap_or_default();
                    let (clean_pcm, cut_db) = render_clean_take(&mut engine, &raw_pcm, ctrl);
                    let duration_s = hops as f32 * 0.01;
                    saved_take = Some(AuditionTake {
                        raw_pcm,
                        clean_pcm,
                        clean_mode: ctrl.mode,
                        clean_att_bits: ctrl.att_lim.to_bits(),
                        duration_s,
                        cut_db,
                    });
                }
            }
            if let Ok(mut g) = shared.snap.lock() {
                g.audition = match saved_take {
                    Some(ref t) => AuditionState::Ready {
                        duration_s: t.duration_s,
                        cut_db: t.cut_db,
                    },
                    None => AuditionState::Idle,
                };
            }
            continue;
        }
        if cmd == CMD_PLAY_RAW || cmd == CMD_PLAY_CLEAN {
            // Always close live capture before speaker playback to prevent feedback.
            session = None;
            if let Some(ref mut take) = saved_take {
                let is_clean = cmd == CMD_PLAY_CLEAN;
                if is_clean {
                    let ctrl = shared.control.lock().map(|g| *g).unwrap_or_default();
                    if ctrl.mode != take.clean_mode || ctrl.att_lim.to_bits() != take.clean_att_bits
                    {
                        let (clean, cut_db) = render_clean_take(&mut engine, &take.raw_pcm, ctrl);
                        take.clean_pcm = clean;
                        take.clean_mode = ctrl.mode;
                        take.clean_att_bits = ctrl.att_lim.to_bits();
                        take.cut_db = cut_db;
                    }
                }
                let buf = if is_clean {
                    &take.clean_pcm
                } else {
                    &take.raw_pcm
                };
                play_pcm_blocking(
                    &shared,
                    buf,
                    is_clean,
                    take.duration_s,
                    take.cut_db,
                    &mut smooth_bands,
                );
                if let Ok(mut g) = shared.snap.lock() {
                    g.audition = AuditionState::Ready {
                        duration_s: take.duration_s,
                        cut_db: take.cut_db,
                    };
                }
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

        let tone_440: Frame = std::array::from_fn(|i| {
            0.35 * (std::f32::consts::TAU * 440.0 * i as f32 / SAMPLE_RATE as f32).sin()
        });
        let b440 = compute_37_bands(&tone_440);
        let peak_idx_440 = b440
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();

        let tone_2400: Frame = std::array::from_fn(|i| {
            0.35 * (std::f32::consts::TAU * 2400.0 * i as f32 / SAMPLE_RATE as f32).sin()
        });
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

    #[test]
    fn render_clean_take_without_engine_returns_raw_and_zero_cut() {
        let raw = vec![1000i16; HOP * 4];
        let mut none_eng: Option<Box<Dfn3Engine>> = None;
        let (out, cut) = render_clean_take(&mut none_eng, &raw, LiveControlState::default());
        assert_eq!(out.len(), raw.len());
        assert_eq!(cut, 0.0);
    }
}
