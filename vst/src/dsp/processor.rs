//! Real-time lock-free VST audio processor with arbitrary block-size FIFO, 48 kHz native /
//! resampled fallback, click-free 10 ms Bypass/Mute crossfades, and zero-I/O atomic bridge.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use audio_core::{HOP, RATE, pcm};

use super::backend::{DenoiserBackend, HopOptions};
pub use super::bridge::{
    NUM_PARAMS, PARAM_ATTEN_LIM, PARAM_ENABLED, PARAM_MIX, PARAM_MODE, PARAM_MUTE, ProcessorBridge,
};
use super::dfn3_engine::Dfn3Engine;
use super::p47_engine::P47Engine;
use super::resampler::{RingFifo, StreamResampler};
use crate::domain::{
    LiveControlState, MODEL_SLOT_P47_C1, MODEL_SLOT_STOCK, ShieldMode, VoiceprintBlob,
};

const XFER_STEP: f32 = 1.0 / HOP as f32;

pub struct VstProcessor {
    engine: Option<DenoiserBackend>,
    voiceprint: Option<VoiceprintBlob>,
    sample_rate: f32,
    block_size: usize,
    program: usize,
    in_fifo: Box<RingFifo>,
    out_fifo: Box<RingFifo>,
    up_resampler: StreamResampler,
    down_resampler: StreamResampler,
    seen_ch1_nonzero: bool,
    fifo_primed: bool,
    last_out: f32,
    mute_gain: f32,
    filter_mix: f32,
    shared: Arc<ProcessorBridge>,
}

impl VstProcessor {
    pub fn with_backend(
        mut engine: Option<DenoiserBackend>,
        initial_ctrl: Option<LiveControlState>,
        initial_vp: Option<VoiceprintBlob>,
    ) -> Self {
        let vp = initial_vp.filter(VoiceprintBlob::is_valid);
        if let Some(eng) = engine.as_mut() {
            eng.set_voiceprint(vp);
        }
        let init_slot = engine
            .as_ref()
            .map_or(MODEL_SLOT_STOCK, DenoiserBackend::slot);
        let shared = Arc::new(ProcessorBridge::new(engine.is_some(), init_slot));
        if let Some(st) = initial_ctrl {
            shared.apply_live_control(st);
        }
        let init_muted = shared.get_param(PARAM_MUTE) >= 0.5;
        let init_enabled = shared.get_param(PARAM_ENABLED) >= 0.5;
        Self {
            engine,
            voiceprint: vp,
            sample_rate: RATE as f32,
            block_size: HOP,
            program: 0,
            in_fifo: Box::new(RingFifo::new()),
            out_fifo: Box::new(RingFifo::new()),
            up_resampler: StreamResampler::new(RATE as f64, RATE as f64),
            down_resampler: StreamResampler::new(RATE as f64, RATE as f64),
            seen_ch1_nonzero: false,
            fifo_primed: false,
            last_out: 0.0,
            mute_gain: if init_muted { 0.0 } else { 1.0 },
            filter_mix: if init_enabled { 1.0 } else { 0.0 },
            shared,
        }
    }

    pub fn with_engine(
        engine: Option<Box<Dfn3Engine>>,
        initial_ctrl: Option<LiveControlState>,
    ) -> Self {
        Self::with_backend(
            engine.map(|e| DenoiserBackend::from_dfn3(MODEL_SLOT_STOCK, e)),
            initial_ctrl,
            None,
        )
    }

    pub fn with_models_dir(ll_dir: &Path) -> Result<Self, String> {
        let engine = Dfn3Engine::load(ll_dir)?;
        Ok(Self::with_engine(Some(engine), None))
    }

    pub fn with_p47_dirs(ll_dir: &Path, p47_dir: &Path) -> Result<Self, String> {
        let engine = P47Engine::load(ll_dir, p47_dir)?;
        Ok(Self::with_backend(
            Some(DenoiserBackend::from_p47(MODEL_SLOT_P47_C1, engine)),
            None,
            None,
        ))
    }

    pub fn bridge(&self) -> Arc<ProcessorBridge> {
        Arc::clone(&self.shared)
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
        self.last_out = 0.0;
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
            let prime = if self.block_size.is_multiple_of(HOP) {
                0
            } else {
                HOP
            };
            (HOP + prime) as i32
        } else {
            ((2 * HOP) as f64 * (self.sample_rate as f64 / RATE as f64)).round() as i32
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

    pub fn set_strict_gate(&self, enabled: bool) {
        self.shared.strict_gate.store(enabled, Ordering::Release);
    }

    pub fn set_voice_lock(&self, enabled: bool) {
        self.shared.voice_lock.store(enabled, Ordering::Release);
    }

    pub fn set_voiceprint(&mut self, vp: Option<VoiceprintBlob>) {
        let valid = vp.filter(VoiceprintBlob::is_valid);
        self.voiceprint = valid;
        if let Some(eng) = self.engine.as_mut() {
            eng.set_voiceprint(valid);
        }
    }

    pub fn set_audition_bypass(&self, bypass: bool) {
        self.shared.audition_bypass.store(bypass, Ordering::Release);
    }

    pub fn set_program(&mut self, idx: usize) {
        self.program = idx.min(3);
        let mode_val = match self.program {
            0 => 0.35,
            1 => 0.0,
            2 => 0.70,
            _ => 1.0,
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
            PARAM_MIX => "%",
            PARAM_ATTEN_LIM => "dB",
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
            PARAM_MUTE => if v >= 0.5 { "Muted" } else { "Live" }.into(),
            _ => String::new(),
        }
    }

    #[inline]
    fn update_max(slot: &AtomicU32, val: f32) {
        let prev = f32::from_bits(slot.load(Ordering::Relaxed));
        if val > prev {
            slot.store(val.to_bits(), Ordering::Relaxed);
        }
    }

    fn try_hot_swap_engine(&mut self) {
        if let Ok(mut pend_vp) = self.shared.pending_voiceprint.try_lock()
            && let Some(new_vp) = pend_vp.take()
        {
            self.voiceprint = new_vp.filter(VoiceprintBlob::is_valid);
            if let Some(eng) = self.engine.as_mut() {
                eng.set_voiceprint(self.voiceprint);
            }
        }
        if let Ok(mut pend) = self.shared.pending_engine.try_lock()
            && let Some(mut new_eng) = pend.take()
        {
            new_eng.set_voiceprint(self.voiceprint);
            let slot = new_eng.slot();
            let old = self.engine.replace(new_eng);
            self.shared.active_slot.store(slot, Ordering::Release);
            if let Ok(mut ret) = self.shared.retired_engine.try_lock() {
                *ret = old;
            }
        }
    }

    fn process_fallback(
        &mut self,
        in_l: &[f32],
        in_r: Option<&[f32]>,
        out_l: &mut [f32],
        mut out_r: Option<&mut [f32]>,
        accumulate: bool,
        mute_target: f32,
    ) {
        let n = in_l.len().min(out_l.len());
        let (mut in_pk, mut out_pk) = (0.0f32, 0.0f32);
        for i in 0..n {
            self.mute_gain = step_towards(self.mute_gain, mute_target, XFER_STEP);
            let sl = pcm(in_l[i]);
            let sr = in_r.map_or(sl, |r| pcm(r[i]));
            in_pk = in_pk.max(sl.abs()).max(sr.abs());
            let (yl, yr) = (sl * self.mute_gain, sr * self.mute_gain);
            out_pk = out_pk.max(yl.abs()).max(yr.abs());
            write_stereo(out_l, out_r.as_deref_mut(), i, yl, yr, accumulate);
        }
        Self::update_max(&self.shared.in_peak_bits, in_pk);
        Self::update_max(&self.shared.out_peak_bits, out_pk);
        self.shared
            .audio_frames_tick
            .fetch_add(1, Ordering::Relaxed);
    }

    fn push_input_block(
        &mut self,
        in_l: &[f32],
        in_r: Option<&[f32]>,
        n: usize,
        native_48k: bool,
    ) -> f32 {
        let mut in_pk = 0.0f32;
        for i in 0..n {
            let s = match (self.seen_ch1_nonzero, in_r) {
                (true, Some(r)) => 0.5 * (pcm(in_l[i]) + pcm(r[i])),
                _ => pcm(in_l[i]),
            };
            in_pk = in_pk.max(s.abs());
            if native_48k {
                self.in_fifo.push(s);
            } else {
                let fifo = &mut self.in_fifo;
                self.up_resampler.push_sample(s, |x| fifo.push(x));
            }
        }
        in_pk
    }

    fn drain_engine_hops(&mut self, native_48k: bool) {
        let enabled = self.get_param(PARAM_ENABLED) >= 0.5
            && !self.shared.audition_bypass.load(Ordering::Acquire);
        let filter_target = if enabled { 1.0f32 } else { 0.0f32 };
        let cough_guard = self.shared.cough_guard.load(Ordering::Acquire);
        let strict_gate = self.shared.strict_gate.load(Ordering::Acquire);
        let voice_lock = self.shared.voice_lock.load(Ordering::Acquire);
        let ext_voice_sim = LiveControlState::unpack_ext_voice_sim(
            self.shared.ext_voice_sim_q8.load(Ordering::Acquire),
        );
        let mode = ShieldMode::from_param(self.get_param(PARAM_MODE));
        let user_mix = self.get_param(PARAM_MIX);
        let att_lim_db = 6.0 + self.get_param(PARAM_ATTEN_LIM) * 94.0;

        let mut hop = [0.0f32; HOP];
        if let Some(eng) = &mut self.engine {
            while self.in_fifo.pop_hop(&mut hop) {
                self.filter_mix = step_towards(self.filter_mix, filter_target, 0.5);
                let rep = eng.process_hop(
                    &hop,
                    HopOptions {
                        mode,
                        mix: user_mix * self.filter_mix,
                        att_lim_db,
                        cough_guard,
                        strict_gate,
                        voice_lock,
                        ext_voice_sim,
                    },
                );
                Self::update_max(&self.shared.gr_db_bits, rep.gr_db);
                if rep.cough_active {
                    self.shared.cough_latched.store(true, Ordering::Relaxed);
                }
                if rep.limiter_active {
                    self.shared.limit_latched.store(true, Ordering::Relaxed);
                }
                if rep.voice_lock_active {
                    self.shared
                        .voice_lock_latched
                        .store(true, Ordering::Relaxed);
                }
                if native_48k {
                    for s in rep.frame {
                        self.out_fifo.push(s);
                    }
                } else {
                    let out_fifo = &mut self.out_fifo;
                    for s in rep.frame {
                        self.down_resampler
                            .push_sample(s, |v| out_fifo.push(pcm(v)));
                    }
                }
            }
        }
    }

    /// Process a stereo (or mono-in-ch0) audio block with zero heap allocations and 10 ms ramps.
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
        self.try_hot_swap_engine();
        let mute_target = if self.get_param(PARAM_MUTE) >= 0.5 {
            0.0
        } else {
            1.0
        };
        if self.engine.is_none() {
            self.process_fallback(in_l, in_r, out_l, out_r, accumulate, mute_target);
            return;
        }
        if !self.seen_ch1_nonzero
            && let Some(r) = in_r
            && r[..n].iter().any(|&v| v.abs() > 1e-7)
        {
            self.seen_ch1_nonzero = true;
        }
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

        let in_pk = self.push_input_block(in_l, in_r, n, native_48k);
        self.drain_engine_hops(native_48k);

        // Self-heal variable-block-size hosts (e.g., Equalizer APO / Intel SST sending 64/448/512
        // after advertising 480) by padding `out_fifo` once with a smooth 32-sample tail so
        // `in_fifo + out_fifo >= HOP` holds permanently with zero recurring silence underruns.
        if self.out_fifo.len() < n {
            let deficit = n - self.out_fifo.len();
            let total_after = (self.in_fifo.len() + self.out_fifo.len()).saturating_sub(n);
            let pad = HOP.saturating_sub(total_after).max(deficit);
            let start_v = self.out_fifo.back_or(self.last_out);
            let ramp = pad.min(32);
            for k in 0..pad {
                let s = if k < ramp {
                    start_v * (1.0 - (k + 1) as f32 / ramp as f32)
                } else {
                    0.0
                };
                self.out_fifo.push(s);
            }
        }

        let mut out_pk = 0.0f32;
        for i in 0..n {
            self.mute_gain = step_towards(self.mute_gain, mute_target, XFER_STEP);
            let y = self.out_fifo.pop().unwrap_or(0.0) * self.mute_gain;
            self.last_out = y;
            out_pk = out_pk.max(y.abs());
            write_stereo(out_l, out_r.as_deref_mut(), i, y, y, accumulate);
        }
        Self::update_max(&self.shared.in_peak_bits, in_pk);
        Self::update_max(&self.shared.out_peak_bits, out_pk);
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
        let (mut tmp_l, mut tmp_r) = ([0.0f32; CHUNK], [0.0f32; CHUNK]);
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
fn write_stereo(
    out_l: &mut [f32],
    out_r: Option<&mut [f32]>,
    i: usize,
    yl: f32,
    yr: f32,
    accumulate: bool,
) {
    if accumulate {
        out_l[i] += yl;
        if let Some(or) = out_r {
            or[i] += yr;
        }
    } else {
        out_l[i] = yl;
        if let Some(or) = out_r {
            or[i] = yr;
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

impl Default for VstProcessor {
    fn default() -> Self {
        Self::with_engine(None, None)
    }
}
