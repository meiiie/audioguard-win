//! Real-time VST audio engine: model path discovery, arbitrary block-size FIFO,
//! 48 kHz native / non-48 kHz linear resample fallback, and atomic parameters.

use crate::dfn3_ll::{Dfn3Engine, ShieldMode};
use audio_core::{Frame, HOP, RATE, pcm};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

const FIFO_CAP: usize = 16_384;

pub const NUM_PARAMS: usize = 4;
pub const PARAM_ENABLED: usize = 0;
pub const PARAM_MODE: usize = 1;
pub const PARAM_MIX: usize = 2;
pub const PARAM_ATTEN_LIM: usize = 3;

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

/// Simple zero-allocation linear stream resampler used only when host sample rate != 48 kHz.
struct StreamResampler {
    ratio: f64, // input samples per 1 output sample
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

fn has_ll_models(dir: &Path) -> bool {
    dir.join("enc.onnx").is_file()
        && dir.join("erb_dec.onnx").is_file()
        && dir.join("df_dec.onnx").is_file()
}

#[cfg(windows)]
fn current_module_dir() -> Option<PathBuf> {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW,
    };
    let mut hmod = std::ptr::null_mut();
    let addr = current_module_dir as *const u16;
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            addr,
            &mut hmod,
        )
    };
    if ok == 0 || hmod.is_null() {
        return None;
    }
    let mut buf = [0u16; 1024];
    let len = unsafe { GetModuleFileNameW(hmod, buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if len == 0 || len >= buf.len() {
        return None;
    }
    let os = std::ffi::OsString::from(String::from_utf16_lossy(&buf[..len]));
    PathBuf::from(os).parent().map(Path::to_path_buf)
}

#[cfg(not(windows))]
fn current_module_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()?
        .parent()
        .map(Path::to_path_buf)
}

/// Locate the `ll/` ONNX model folder safely even inside `audiodg.exe` (`C:\Windows\System32`).
pub fn discover_models_dir() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(env_dir) = std::env::var("AUDIOGUARD_MODELS_DIR") {
        let p = PathBuf::from(env_dir);
        candidates.push(p.clone());
        candidates.push(p.join("ll"));
    }
    if let Some(dll_dir) = current_module_dir() {
        candidates.push(dll_dir.join("ll"));
        candidates.push(dll_dir.join("audioguard_ll"));
        candidates.push(dll_dir.join("assets").join("ll"));
        if let Some(p1) = dll_dir.parent() {
            candidates.push(p1.join("ll"));
            candidates.push(p1.join("assets").join("ll"));
            if let Some(p2) = p1.parent() {
                candidates.push(p2.join("assets").join("ll"));
            }
        }
    }
    if let Ok(prog_data) = std::env::var("ProgramData") {
        candidates.push(PathBuf::from(prog_data).join("AudioGuard").join("ll"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("assets").join("ll"));
        candidates.push(cwd.join("ll"));
    }
    candidates.into_iter().find(|p| has_ll_models(p))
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
    params: [AtomicU32; NUM_PARAMS],
}

impl VstProcessor {
    pub fn new() -> Self {
        let engine = discover_models_dir().and_then(|dir| Dfn3Engine::load(&dir).ok());
        Self::with_engine(engine)
    }

    pub fn with_models_dir(ll_dir: &Path) -> Result<Self, String> {
        let engine = Dfn3Engine::load(ll_dir)?;
        Ok(Self::with_engine(Some(engine)))
    }

    fn with_engine(engine: Option<Box<Dfn3Engine>>) -> Self {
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
            params: [
                AtomicU32::new(1.0f32.to_bits()), // Enabled = On
                AtomicU32::new(0.5f32.to_bits()), // Mode = Universal (HarmonicShield v4.1)
                AtomicU32::new(1.0f32.to_bits()), // Mix = 100% Wet
                AtomicU32::new(1.0f32.to_bits()), // AttenLim = 100 dB (Unlimited)
            ],
        }
    }

    pub fn has_models(&self) -> bool {
        self.engine.is_some()
    }

    pub fn set_sample_rate(&mut self, sr: f32) {
        if sr.is_finite() && (8_000.0..=192_000.0).contains(&sr) {
            self.sample_rate = sr;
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
        if idx < NUM_PARAMS {
            f32::from_bits(self.params[idx].load(Ordering::Relaxed))
        } else {
            0.0
        }
    }

    pub fn set_param(&self, idx: usize, val: f32) {
        if idx < NUM_PARAMS && val.is_finite() {
            self.params[idx].store(val.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
        }
    }

    pub fn program(&self) -> usize {
        self.program
    }

    pub fn set_program(&mut self, idx: usize) {
        self.program = idx.min(2);
        match self.program {
            0 => {
                // Preset 0: Universal (Speech + Singing v4.1)
                self.set_param(PARAM_ENABLED, 1.0);
                self.set_param(PARAM_MODE, 0.5);
                self.set_param(PARAM_MIX, 1.0);
                self.set_param(PARAM_ATTEN_LIM, 1.0);
            }
            1 => {
                // Preset 1: Speech Only (pure DFN3-LL)
                self.set_param(PARAM_ENABLED, 1.0);
                self.set_param(PARAM_MODE, 0.0);
                self.set_param(PARAM_MIX, 1.0);
                self.set_param(PARAM_ATTEN_LIM, 1.0);
            }
            _ => {
                // Preset 2: Singing (HarmonicShield v6 SST)
                self.set_param(PARAM_ENABLED, 1.0);
                self.set_param(PARAM_MODE, 1.0);
                self.set_param(PARAM_MIX, 1.0);
                self.set_param(PARAM_ATTEN_LIM, 1.0);
            }
        }
    }

    pub fn program_name(idx: usize) -> &'static str {
        match idx {
            0 => "Universal (v4.1)",
            1 => "Speech (DFN3-LL)",
            2 => "Singing (v6 SST)",
            _ => "",
        }
    }

    pub fn param_name(idx: usize) -> &'static str {
        match idx {
            PARAM_ENABLED => "Enable",
            PARAM_MODE => "Mode",
            PARAM_MIX => "Mix",
            PARAM_ATTEN_LIM => "AttLim",
            _ => "",
        }
    }

    pub fn param_label(idx: usize) -> &'static str {
        match idx {
            PARAM_ENABLED => "",
            PARAM_MODE => "",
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
            _ => String::new(),
        }
    }

    /// Process a stereo (or mono-in-ch0) audio block. Never allocates on the heap.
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
        let enabled = self.get_param(PARAM_ENABLED) >= 0.5;
        if !enabled || self.engine.is_none() {
            for i in 0..n {
                let sl = pcm(in_l[i]);
                let sr = in_r.map_or(sl, |r| pcm(r[i]));
                if accumulate {
                    out_l[i] += sl;
                    if let Some(or) = out_r.as_deref_mut() {
                        or[i] += sr;
                    }
                } else {
                    out_l[i] = sl;
                    if let Some(or) = out_r.as_deref_mut() {
                        or[i] = sr;
                    }
                }
            }
            return;
        }

        if !self.seen_ch1_nonzero
            && let Some(r) = in_r
            && r[..n].iter().any(|&v| v.abs() > 1e-7)
        {
            self.seen_ch1_nonzero = true;
        }

        let mode = ShieldMode::from_param(self.get_param(PARAM_MODE));
        let mix = self.get_param(PARAM_MIX);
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

        // Step 1: Push incoming samples (downmixing stereo/dual-mono without dropping mono-left gain)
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
                let fifo = &mut self.in_fifo;
                self.up_resampler.push_sample(s, |x| fifo.push(x));
            }
        }

        // Step 2: Run DFN3-LL + HarmonicShield on every complete 480-sample hop
        let mut hop = [0.0f32; HOP];
        if let Some(eng) = &mut self.engine {
            while self.in_fifo.pop_hop(&mut hop) {
                let y = eng.process_hop(&hop, mode, mix, att_lim_db);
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

        // Step 3: Drain exact `n` samples into host output buffers (never underflows after prime)
        for i in 0..n {
            let y = self.out_fifo.pop().unwrap_or(0.0);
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
            // Copy inputs first so `&[f32]` NEVER aliases `&mut [f32]` even when `in0 == out0`.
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

impl Default for VstProcessor {
    fn default() -> Self {
        Self::new()
    }
}
