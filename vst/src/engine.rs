//! Real-time VST audio engine: model path discovery, arbitrary block-size FIFO,
//! 48 kHz native / non-48 kHz linear resample fallback, click-free 10 ms crossfade
//! on Bypass/Mute transitions, and lock-free atomic parameters + telemetry.

use crate::dfn3_ll::{Dfn3Engine, ShieldMode};
use crate::ipc::{LiveControlState, LiveTelemetry, default_ipc_dir, now_unix_ms};
pub use crate::model_paths::{
    MODEL_SLOT_H4_BETA, MODEL_SLOT_STOCK, discover_models_dir, discover_models_dir_for_slot,
};
use audio_core::{Frame, HOP, RATE, pcm};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

const FIFO_CAP: usize = 16_384;
const XFER_STEP: f32 = 1.0 / HOP as f32; // Smooth 10 ms (480-sample) de-click ramp

pub const NUM_PARAMS: usize = 5;
pub const PARAM_ENABLED: usize = 0;
pub const PARAM_MODE: usize = 1;
pub const PARAM_MIX: usize = 2;
pub const PARAM_ATTEN_LIM: usize = 3;
pub const PARAM_MUTE: usize = 4;

struct RingFifo {
    buf: [f32; FIFO_CAP],
    read: usize,
    write: usize,
    len: usize,
}

impl RingFifo {
    fn new() -> Self {
        Self {
            buf: [0.0; FIFO_CAP],
            read: 0,
            write: 0,
            len: 0,
        }
    }

    fn clear(&mut self) {
        self.read = 0;
        self.write = 0;
        self.len = 0;
    }

    fn len(&self) -> usize {
        self.len
    }

    fn push(&mut self, s: f32) {
        if self.len == FIFO_CAP {
            self.read = (self.read + 1) % FIFO_CAP;
            self.len -= 1;
        }
        self.buf[self.write] = s;
        self.write = (self.write + 1) % FIFO_CAP;
        self.len += 1;
    }

    fn pop(&mut self) -> Option<f32> {
        if self.len == 0 {
            return None;
        }
        let v = self.buf[self.read];
        self.read = (self.read + 1) % FIFO_CAP;
        self.len -= 1;
        Some(v)
    }

    fn pop_hop(&mut self, dst: &mut Frame) -> bool {
        if self.len < HOP {
            return false;
        }
        for slot in dst.iter_mut() {
            *slot = self.buf[self.read];
            self.read = (self.read + 1) % FIFO_CAP;
        }
        self.len -= HOP;
        true
    }

    fn push_zeros(&mut self, count: usize) {
        for _ in 0..count {
            self.push(0.0);
        }
    }
}

struct StreamResampler {
    ratio: f64,
    phase: f64,
    prev: f32,
    primed: bool,
}

impl StreamResampler {
    fn new(in_rate: f64, out_rate: f64) -> Self {
        Self {
            ratio: (in_rate / out_rate).clamp(0.125, 8.0),
            phase: 0.0,
            prev: 0.0,
            primed: false,
        }
    }

    fn reset(&mut self, in_rate: f64, out_rate: f64) {
        self.ratio = (in_rate / out_rate).clamp(0.125, 8.0);
        self.phase = 0.0;
        self.prev = 0.0;
        self.primed = false;
    }

    fn push_sample(&mut self, cur: f32, mut emit: impl FnMut(f32)) {
        if !self.primed {
            self.prev = cur;
            self.primed = true;
            self.phase = 0.0;
            return;
        }
        while self.phase < 1.0 {
            let t = self.phase as f32;
            emit(self.prev + (cur - self.prev) * t);
            self.phase += self.ratio;
        }
        self.phase -= 1.0;
        self.prev = cur;
    }
}

/// Shared lock-free atomic bridge between the real-time audio thread and the IPC watcher thread.
struct SharedBridge {
    params: [AtomicU32; NUM_PARAMS],
    cough_guard: AtomicBool,
    audition_bypass: AtomicBool,
    model_slot: AtomicU8,
    pending_engine: Mutex<Option<Box<Dfn3Engine>>>,
    retired_engine: Mutex<Option<Box<Dfn3Engine>>>,
    sample_rate_hz: AtomicU32,
    in_peak_bits: AtomicU32,
    out_peak_bits: AtomicU32,
    audio_frames_tick: AtomicU32,
    has_models: AtomicBool,
    stop: AtomicBool,
}

impl SharedBridge {
    fn new(has_models: bool) -> Self {
        Self {
            params: [
                AtomicU32::new(1.0f32.to_bits()),  // Enable = On
                AtomicU32::new(0.35f32.to_bits()), // Mode = Universal (v4.1)
                AtomicU32::new(1.0f32.to_bits()),  // Mix = 100%
                AtomicU32::new(1.0f32.to_bits()),  // AttLim = 100 dB (Max)
                AtomicU32::new(0.0f32.to_bits()),  // Mute = Off
            ],
            cough_guard: AtomicBool::new(true),
            audition_bypass: AtomicBool::new(false),
            model_slot: AtomicU8::new(MODEL_SLOT_STOCK),
            pending_engine: Mutex::new(None),
            retired_engine: Mutex::new(None),
            sample_rate_hz: AtomicU32::new(RATE as u32),
            in_peak_bits: AtomicU32::new(0.0f32.to_bits()),
            out_peak_bits: AtomicU32::new(0.0f32.to_bits()),
            audio_frames_tick: AtomicU32::new(0),
            has_models: AtomicBool::new(has_models),
            stop: AtomicBool::new(false),
        }
    }

    fn apply_live_control(&self, st: LiveControlState) {
        self.params[PARAM_ENABLED].store(
            if st.enabled { 1.0f32 } else { 0.0f32 }.to_bits(),
            Ordering::Release,
        );
        self.params[PARAM_MODE].store(st.mode_param().to_bits(), Ordering::Release);
        self.params[PARAM_MIX].store(st.mix.clamp(0.0, 1.0).to_bits(), Ordering::Release);
        self.params[PARAM_ATTEN_LIM].store(st.att_lim.clamp(0.0, 1.0).to_bits(), Ordering::Release);
        self.params[PARAM_MUTE].store(
            if st.muted { 1.0f32 } else { 0.0f32 }.to_bits(),
            Ordering::Release,
        );
        self.cough_guard.store(st.cough_guard, Ordering::Release);
        self.audition_bypass
            .store(st.audition_bypass, Ordering::Release);
        self.model_slot
            .store(st.model_slot.min(MODEL_SLOT_H4_BETA), Ordering::Release);
    }

    fn get_param(&self, idx: usize) -> f32 {
        if idx < NUM_PARAMS {
            f32::from_bits(self.params[idx].load(Ordering::Acquire))
        } else {
            0.0
        }
    }

    fn set_param(&self, idx: usize, val: f32) {
        if idx < NUM_PARAMS && val.is_finite() {
            self.params[idx].store(val.clamp(0.0, 1.0).to_bits(), Ordering::Release);
        }
    }
}

pub struct VstProcessor {
    engine: Option<Box<Dfn3Engine>>,
    sample_rate: f32,
    block_size: usize,
    program: usize,
    in_fifo: Box<RingFifo>,
    out_fifo: Box<RingFifo>,
    up_resampler: StreamResampler,
    down_resampler: StreamResampler,
    seen_ch1_nonzero: bool,
    fifo_primed: bool,
    mute_gain: f32,  // 1.0 = unmuted, 0.0 = muted (smooth 10 ms ramp)
    filter_mix: f32, // 1.0 = active, 0.0 = bypassed (smooth 10 ms ramp inside STFT/output)
    shared: Arc<SharedBridge>,
    watcher: Option<JoinHandle<()>>,
}

impl VstProcessor {
    pub fn new() -> Self {
        let ipc_dir = default_ipc_dir();
        let wanted_slot =
            LiveControlState::read_from(&ipc_dir).map_or(MODEL_SLOT_STOCK, |st| st.model_slot);
        let dir = discover_models_dir_for_slot(wanted_slot, None).or_else(discover_models_dir);
        let engine = dir.and_then(|d| Dfn3Engine::load(&d).ok());
        Self::with_engine(engine)
    }

    pub fn with_models_dir(ll_dir: &Path) -> Result<Self, String> {
        let engine = Dfn3Engine::load(ll_dir)?;
        Ok(Self::with_engine(Some(engine)))
    }

    fn with_engine(engine: Option<Box<Dfn3Engine>>) -> Self {
        let shared = Arc::new(SharedBridge::new(engine.is_some()));
        // Load persisted streamer control state if already present on disk
        let ipc_dir = default_ipc_dir();
        if let Some(st) = LiveControlState::read_from(&ipc_dir) {
            shared.apply_live_control(st);
        }
        let init_muted = shared.get_param(PARAM_MUTE) >= 0.5;
        let init_enabled = shared.get_param(PARAM_ENABLED) >= 0.5;
        Self {
            engine,
            sample_rate: RATE as f32,
            block_size: HOP,
            program: 0,
            in_fifo: Box::new(RingFifo::new()),
            out_fifo: Box::new(RingFifo::new()),
            up_resampler: StreamResampler::new(RATE as f64, RATE as f64),
            down_resampler: StreamResampler::new(RATE as f64, RATE as f64),
            seen_ch1_nonzero: false,
            fifo_primed: false,
            mute_gain: if init_muted { 0.0 } else { 1.0 },
            filter_mix: if init_enabled { 1.0 } else { 0.0 },
            shared,
            watcher: None,
        }
    }

    /// Start background IPC watcher + telemetry thread (called from `effOpen`, never `DllMain`).
    pub fn start_ipc_watcher(&mut self) {
        if self.watcher.is_some() {
            return;
        }
        self.shared.stop.store(false, Ordering::Release);
        let shared = Arc::clone(&self.shared);
        let ipc_dir = default_ipc_dir();
        let initial_st = LiveControlState::read_from(&ipc_dir);
        let initial_seq = initial_st.map_or(0, |s| s.seq);
        let initial_slot = initial_st.map_or(MODEL_SLOT_STOCK, |s| s.model_slot);
        if let Ok(handle) = thread::Builder::new()
            .name("audioguard-vst-ipc".into())
            .spawn(move || {
                let mut last_seq = initial_seq;
                let mut loaded_slot = initial_slot;
                let mut last_tick = shared.audio_frames_tick.load(Ordering::Relaxed);
                let mut telem_counter = 0u32;
                while !shared.stop.load(Ordering::Acquire) {
                    // Drop any engine retired by the audio thread off the RT path.
                    if let Ok(mut ret) = shared.retired_engine.try_lock() {
                        let _ = ret.take();
                    }
                    if let Some(st) = LiveControlState::read_from(&ipc_dir)
                        && st.seq != last_seq
                    {
                        last_seq = st.seq;
                        shared.apply_live_control(st);
                        let want_slot = st.model_slot.min(MODEL_SLOT_H4_BETA);
                        if want_slot != loaded_slot {
                            let dir = discover_models_dir_for_slot(want_slot, None)
                                .or_else(discover_models_dir);
                            if let Some(d) = dir
                                && let Ok(new_eng) = Dfn3Engine::load(&d)
                                && let Ok(mut pend) = shared.pending_engine.lock()
                            {
                                *pend = Some(new_eng);
                                loaded_slot = want_slot;
                                shared.has_models.store(true, Ordering::Release);
                            }
                        }
                    }
                    telem_counter = telem_counter.wrapping_add(1);
                    if telem_counter.is_multiple_of(2) {
                        let cur_tick = shared.audio_frames_tick.load(Ordering::Relaxed);
                        if cur_tick != last_tick {
                            last_tick = cur_tick;
                            let in_p = f32::from_bits(
                                shared
                                    .in_peak_bits
                                    .swap(0.0f32.to_bits(), Ordering::Relaxed),
                            );
                            let out_p = f32::from_bits(
                                shared
                                    .out_peak_bits
                                    .swap(0.0f32.to_bits(), Ordering::Relaxed),
                            );
                            let mode_val = shared.get_param(PARAM_MODE);
                            let mode_u32 = ShieldMode::from_param(mode_val) as u32;
                            let telem = LiveTelemetry {
                                heartbeat_ms: now_unix_ms(),
                                in_peak: in_p,
                                out_peak: out_p,
                                sample_rate: shared.sample_rate_hz.load(Ordering::Relaxed),
                                enabled: shared.get_param(PARAM_ENABLED) >= 0.5,
                                muted: shared.get_param(PARAM_MUTE) >= 0.5,
                                has_models: shared.has_models.load(Ordering::Relaxed),
                                mode: mode_u32,
                            };
                            telem.write_to(&ipc_dir);
                        }
                    }
                    thread::sleep(Duration::from_millis(30));
                }
            })
        {
            self.watcher = Some(handle);
        }
    }

    pub fn stop_ipc_watcher(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        if let Some(h) = self.watcher.take() {
            let _ = h.join();
        }
    }

    pub fn has_models(&self) -> bool {
        self.engine.is_some()
    }

    pub fn set_sample_rate(&mut self, sr: f32) {
        if sr.is_finite() && (8_000.0..=192_000.0).contains(&sr) {
            self.sample_rate = sr;
            self.shared
                .sample_rate_hz
                .store(sr.round() as u32, Ordering::Relaxed);
            self.reset_streams();
        }
    }

    pub fn set_block_size(&mut self, block_size: usize) {
        if block_size > 0 && block_size <= 8_192 {
            self.block_size = block_size;
            self.reset_streams();
        }
    }

    pub fn reset_streams(&mut self) {
        self.in_fifo.clear();
        self.out_fifo.clear();
        self.up_resampler
            .reset(self.sample_rate as f64, RATE as f64);
        self.down_resampler
            .reset(RATE as f64, self.sample_rate as f64);
        self.seen_ch1_nonzero = false;
        self.fifo_primed = false;
        if let Some(eng) = &mut self.engine {
            eng.reset();
        }
    }

    pub fn initial_delay_samples(&self) -> i32 {
        if self.engine.is_none() {
            return 0;
        }
        let native_48k = (self.sample_rate - RATE as f32).abs() < 1.0;
        if native_48k {
            let fifo_prime = if self.block_size.is_multiple_of(HOP) {
                0
            } else {
                HOP
            };
            (HOP + fifo_prime) as i32
        } else {
            let scaled = ((2 * HOP) as f64 * (self.sample_rate as f64 / RATE as f64)).round();
            scaled as i32
        }
    }

    pub fn get_param(&self, idx: usize) -> f32 {
        self.shared.get_param(idx)
    }

    pub fn set_param(&self, idx: usize, val: f32) {
        self.shared.set_param(idx, val);
    }

    pub fn program(&self) -> usize {
        self.program
    }

    pub fn set_cough_guard(&self, enabled: bool) {
        self.shared.cough_guard.store(enabled, Ordering::Release);
    }

    pub fn set_audition_bypass(&self, bypass: bool) {
        self.shared.audition_bypass.store(bypass, Ordering::Release);
    }

    pub fn set_program(&mut self, idx: usize) {
        self.program = idx.min(3);
        let mode_val = match self.program {
            0 => 0.35, // Universal (v4.1)
            1 => 0.0,  // Speech (DFN3-LL)
            2 => 0.70, // Singing (v6 SST)
            _ => 1.0,  // Singing Max (v7 MR-TSRC)
        };
        self.set_param(PARAM_ENABLED, 1.0);
        self.set_param(PARAM_MODE, mode_val);
        self.set_param(PARAM_MIX, 1.0);
        self.set_param(PARAM_ATTEN_LIM, 1.0);
        self.set_param(PARAM_MUTE, 0.0);
    }

    pub fn program_name(idx: usize) -> &'static str {
        match idx {
            0 => "Universal (v4.1)",
            1 => "Speech (DFN3-LL)",
            2 => "Singing (v6 SST)",
            3 => "Singing Max (v7)",
            _ => "",
        }
    }

    pub fn param_name(idx: usize) -> &'static str {
        match idx {
            PARAM_ENABLED => "Enable",
            PARAM_MODE => "Mode",
            PARAM_MIX => "Mix",
            PARAM_ATTEN_LIM => "AttLim",
            PARAM_MUTE => "Mute",
            _ => "",
        }
    }

    pub fn param_label(idx: usize) -> &'static str {
        match idx {
            PARAM_ENABLED => "",
            PARAM_MODE => "",
            PARAM_MIX => "%",
            PARAM_ATTEN_LIM => "dB",
            PARAM_MUTE => "",
            _ => "",
        }
    }

    pub fn param_display(&self, idx: usize) -> String {
        let v = self.get_param(idx);
        match idx {
            PARAM_ENABLED => {
                if !self.has_models() {
                    "NoModel".into()
                } else if v >= 0.5 {
                    "On".into()
                } else {
                    "Bypass".into()
                }
            }
            PARAM_MODE => ShieldMode::from_param(v).label().into(),
            PARAM_MIX => format!("{:.0}", v * 100.0),
            PARAM_ATTEN_LIM => {
                let db = 6.0 + v * 94.0;
                if db >= 99.5 {
                    "Max".into()
                } else {
                    format!("{db:.0}")
                }
            }
            PARAM_MUTE => {
                if v >= 0.5 {
                    "Muted".into()
                } else {
                    "Live".into()
                }
            }
            _ => String::new(),
        }
    }

    #[inline]
    fn update_peak(slot: &AtomicU32, peak: f32) {
        let prev = f32::from_bits(slot.load(Ordering::Relaxed));
        if peak > prev {
            slot.store(peak.to_bits(), Ordering::Relaxed);
        }
    }

    /// Process a stereo (or mono-in-ch0) audio block with zero heap allocations and 10 ms de-click ramps.
    pub fn process_stereo(
        &mut self,
        in_l: &[f32],
        in_r: Option<&[f32]>,
        out_l: &mut [f32],
        mut out_r: Option<&mut [f32]>,
        accumulate: bool,
    ) {
        let n = in_l.len().min(out_l.len());
        if n == 0 {
            return;
        }
        // Lock-free hot-swap if watcher thread loaded a new model slot (never drops on RT thread!)
        if let Ok(mut pend) = self.shared.pending_engine.try_lock()
            && let Some(new_eng) = pend.take()
        {
            let old = self.engine.replace(new_eng);
            if let Ok(mut ret) = self.shared.retired_engine.try_lock() {
                *ret = old;
            }
        }

        let target_muted = self.get_param(PARAM_MUTE) >= 0.5;
        let mute_target = if target_muted { 0.0f32 } else { 1.0f32 };

        // Model-less graceful fallback (still honors smooth streamer Mute!)
        if self.engine.is_none() {
            let mut in_pk = 0.0f32;
            let mut out_pk = 0.0f32;
            for i in 0..n {
                self.mute_gain = step_towards(self.mute_gain, mute_target, XFER_STEP);
                let sl = pcm(in_l[i]);
                let sr = in_r.map_or(sl, |r| pcm(r[i]));
                in_pk = in_pk.max(sl.abs()).max(sr.abs());
                let yl = sl * self.mute_gain;
                let yr = sr * self.mute_gain;
                out_pk = out_pk.max(yl.abs()).max(yr.abs());
                if accumulate {
                    out_l[i] += yl;
                    if let Some(or) = out_r.as_deref_mut() {
                        or[i] += yr;
                    }
                } else {
                    out_l[i] = yl;
                    if let Some(or) = out_r.as_deref_mut() {
                        or[i] = yr;
                    }
                }
            }
            Self::update_peak(&self.shared.in_peak_bits, in_pk);
            Self::update_peak(&self.shared.out_peak_bits, out_pk);
            self.shared
                .audio_frames_tick
                .fetch_add(1, Ordering::Relaxed);
            return;
        }

        if !self.seen_ch1_nonzero
            && let Some(r) = in_r
            && r[..n].iter().any(|&v| v.abs() > 1e-7)
        {
            self.seen_ch1_nonzero = true;
        }

        let enabled = self.get_param(PARAM_ENABLED) >= 0.5
            && !self.shared.audition_bypass.load(Ordering::Acquire);
        let filter_target = if enabled { 1.0f32 } else { 0.0f32 };
        let cough_guard = self.shared.cough_guard.load(Ordering::Acquire);
        let mode = ShieldMode::from_param(self.get_param(PARAM_MODE));
        let user_mix = self.get_param(PARAM_MIX);
        let att_lim_db = 6.0 + self.get_param(PARAM_ATTEN_LIM) * 94.0;
        let native_48k = (self.sample_rate - RATE as f32).abs() < 1.0;

        if !self.fifo_primed {
            let prime =
                if native_48k && n.is_multiple_of(HOP) && self.block_size.is_multiple_of(HOP) {
                    0
                } else if native_48k {
                    HOP
                } else {
                    ((HOP as f64 * (self.sample_rate as f64 / RATE as f64)).ceil() as usize)
                        .max(HOP)
                };
            self.out_fifo.push_zeros(prime);
            self.fifo_primed = true;
        }

        // Step 1: Push incoming samples (keeping model & STFT warm even when bypassed for click-free toggle!)
        let mut in_pk = 0.0f32;
        if native_48k {
            for i in 0..n {
                let s = if self.seen_ch1_nonzero {
                    if let Some(r) = in_r {
                        0.5 * (pcm(in_l[i]) + pcm(r[i]))
                    } else {
                        pcm(in_l[i])
                    }
                } else {
                    pcm(in_l[i])
                };
                in_pk = in_pk.max(s.abs());
                self.in_fifo.push(s);
            }
        } else {
            for i in 0..n {
                let s = if self.seen_ch1_nonzero {
                    if let Some(r) = in_r {
                        0.5 * (pcm(in_l[i]) + pcm(r[i]))
                    } else {
                        pcm(in_l[i])
                    }
                } else {
                    pcm(in_l[i])
                };
                in_pk = in_pk.max(s.abs());
                let fifo = &mut self.in_fifo;
                self.up_resampler.push_sample(s, |x| fifo.push(x));
            }
        }

        // Step 2: Run DFN3-LL + HarmonicShield with phase-exact bypass crossfade (0 phase jump on toggle!)
        let mut hop = [0.0f32; HOP];
        if let Some(eng) = &mut self.engine {
            while self.in_fifo.pop_hop(&mut hop) {
                // Smoothly step filter_mix over ~2 hops (20 ms) when toggling Enable <-> Bypass
                self.filter_mix = step_towards(self.filter_mix, filter_target, 0.5);
                let eff_mix = user_mix * self.filter_mix;
                let y = eng.process_hop_ext(&hop, mode, eff_mix, att_lim_db, cough_guard);
                if native_48k {
                    for s in y {
                        self.out_fifo.push(s);
                    }
                } else {
                    let out_fifo = &mut self.out_fifo;
                    for s in y {
                        self.down_resampler
                            .push_sample(s, |v| out_fifo.push(pcm(v)));
                    }
                }
            }
        }

        // Step 3: Drain exact `n` samples with smooth 10 ms sample-by-sample mute ramp (zero click!)
        let mut out_pk = 0.0f32;
        for i in 0..n {
            self.mute_gain = step_towards(self.mute_gain, mute_target, XFER_STEP);
            let y = self.out_fifo.pop().unwrap_or(0.0) * self.mute_gain;
            out_pk = out_pk.max(y.abs());
            if accumulate {
                out_l[i] += y;
                if let Some(or) = out_r.as_deref_mut() {
                    or[i] += y;
                }
            } else {
                out_l[i] = y;
                if let Some(or) = out_r.as_deref_mut() {
                    or[i] = y;
                }
            }
        }

        Self::update_peak(&self.shared.in_peak_bits, in_pk);
        Self::update_peak(&self.shared.out_peak_bits, out_pk);
        self.shared
            .audio_frames_tick
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn out_fifo_len(&self) -> usize {
        self.out_fifo.len()
    }

    /// Safe raw-pointer entry point supporting in-place aliased VST2 buffers (`in0 == out0`).
    ///
    /// # Safety
    /// `in0` and `out0` must be valid for `sample_frames` floats; `in1`/`out1` if non-null
    /// must also be valid for `sample_frames` floats. `out0` and `out1` may alias `in0`/`in1`.
    pub unsafe fn process_raw_ptrs(
        &mut self,
        in0: *const f32,
        in1: *const f32,
        out0: *mut f32,
        out1: *mut f32,
        sample_frames: usize,
        accumulate: bool,
    ) {
        const CHUNK: usize = 1024;
        let mut tmp_l = [0.0f32; CHUNK];
        let mut tmp_r = [0.0f32; CHUNK];
        let has_r = !in1.is_null();
        let mut offset = 0usize;
        while offset < sample_frames {
            let chunk = (sample_frames - offset).min(CHUNK);
            unsafe {
                std::ptr::copy_nonoverlapping(in0.add(offset), tmp_l.as_mut_ptr(), chunk);
                if has_r {
                    std::ptr::copy_nonoverlapping(in1.add(offset), tmp_r.as_mut_ptr(), chunk);
                }
            }
            let out_l = unsafe { std::slice::from_raw_parts_mut(out0.add(offset), chunk) };
            let out_r = if out1.is_null() || out1 == out0 {
                None
            } else {
                Some(unsafe { std::slice::from_raw_parts_mut(out1.add(offset), chunk) })
            };
            self.process_stereo(
                &tmp_l[..chunk],
                has_r.then_some(&tmp_r[..chunk]),
                out_l,
                out_r,
                accumulate,
            );
            offset += chunk;
        }
    }
}

#[inline]
fn step_towards(cur: f32, target: f32, step: f32) -> f32 {
    if cur < target {
        (cur + step).min(target)
    } else if cur > target {
        (cur - step).max(target)
    } else {
        target
    }
}

impl Drop for VstProcessor {
    fn drop(&mut self) {
        self.stop_ipc_watcher();
    }
}

impl Default for VstProcessor {
    fn default() -> Self {
        Self::new()
    }
}
