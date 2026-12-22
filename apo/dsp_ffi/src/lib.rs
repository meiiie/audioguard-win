//! Zero-allocation C-ABI static library bridging `audio-core` (`HP-PBFDAF-AEC`,
//! `TseIdentityGate`, and an asynchronous zero-alloc `ProjectedWolaStage` spectral gain
//! path mirroring Theorem 1) into the native Windows COM Audio Processing Object (`AudioGuardAPO.dll`).
//!
//! All state (`Box<ApoDspState>`) is allocated once during `IAudioProcessingObject::Initialize`
//! and freed during `Release`. Inside `audioguard_apo_process_hop` (called from
//! `IAudioProcessingObjectRT::APOProcess`), ZERO heap allocations, locks, or syscalls occur.

use audio_core::{
    HOP, aec_kalman::KalmanAecFilter, pcm, playout::Playout, tse::TseIdentityGate,
};
use core::{
    slice,
    sync::atomic::{AtomicUsize, Ordering},
};

const WOLA_M: usize = 128; // 128-sample (2.67 ms) overlap-add hop matching fast WaveRT quantum
const WOLA_N: usize = 256; // radix-2 zero-alloc real-time WOLA FFT
const WOLA_BINS: usize = WOLA_N / 2 + 1;

/// Zero-allocation radix-2 256-pt WOLA spectral gain stage (asynchronous projected path).
/// Applies the latest background-observer per-bin gain vector `gains[0..129]` inside `APOProcess`
/// with 0 heap allocations and 2.67 ms algorithmic overlap shift.
struct ProjectedWolaStage {
    bitrev: [u16; WOLA_N],
    cos_tab: [f32; WOLA_N / 2],
    sin_tab: [f32; WOLA_N / 2],
    win: [f32; WOLA_N],
    gains_banks: [[f32; WOLA_BINS]; 2],
    active_bank: AtomicUsize,
    in_ring: [f32; WOLA_N],
    out_acc: [f32; WOLA_N],
    in_pos: usize,
    re: [f32; WOLA_N],
    im: [f32; WOLA_N],
}

impl ProjectedWolaStage {
    fn new() -> Self {
        let mut bitrev = [0u16; WOLA_N];
        let mut j = 0usize;
        for slot in &mut bitrev {
            *slot = j as u16;
            let mut bit = WOLA_N >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
        }
        let mut cos_tab = [0.0f32; WOLA_N / 2];
        let mut sin_tab = [0.0f32; WOLA_N / 2];
        for k in 0..(WOLA_N / 2) {
            let angle = core::f32::consts::TAU * (k as f32) / (WOLA_N as f32);
            let (s, c) = angle.sin_cos();
            cos_tab[k] = c;
            sin_tab[k] = s;
        }
        let mut win = [0.0f32; WOLA_N];
        for (i, w) in win.iter_mut().enumerate() {
            *w = (core::f32::consts::PI * (i as f32 + 0.5) / (WOLA_N as f32)).sin();
        }
        Self {
            bitrev,
            cos_tab,
            sin_tab,
            win,
            gains_banks: [[1.0; WOLA_BINS]; 2],
            active_bank: AtomicUsize::new(0),
            in_ring: [0.0; WOLA_N],
            out_acc: [0.0; WOLA_N],
            in_pos: 0,
            re: [0.0; WOLA_N],
            im: [0.0; WOLA_N],
        }
    }

    fn reset(&mut self) {
        self.in_ring.fill(0.0);
        self.out_acc.fill(0.0);
        self.in_pos = 0;
        self.gains_banks[0].fill(1.0);
        self.gains_banks[1].fill(1.0);
        self.active_bank.store(0, Ordering::Release);
    }

    /// Wait-free double-buffered update of 129 spectral bin gains from the off-thread observer.
    fn update_gains(&mut self, gains: &[f32; WOLA_BINS]) {
        let next = 1 - (self.active_bank.load(Ordering::Relaxed) & 1);
        for (dst, &g) in self.gains_banks[next].iter_mut().zip(gains.iter()) {
            *dst = if g.is_finite() { g.clamp(0.02, 2.0) } else { 1.0 };
        }
        self.active_bank.store(next, Ordering::Release);
    }

    #[inline]
    fn fft(&mut self, inverse: bool) {
        for i in 0..WOLA_N {
            let j = self.bitrev[i] as usize;
            if i < j {
                self.re.swap(i, j);
                self.im.swap(i, j);
            }
        }
        let sign = if inverse { 1.0f32 } else { -1.0f32 };
        let mut len = 2usize;
        while len <= WOLA_N {
            let half = len >> 1;
            let stride = WOLA_N / len;
            let mut start = 0usize;
            while start < WOLA_N {
                for k in 0..half {
                    let tw = k * stride;
                    let wr = self.cos_tab[tw];
                    let wi = sign * self.sin_tab[tw];
                    let u = start + k;
                    let v = u + half;
                    let rv = self.re[v];
                    let iv = self.im[v];
                    let tr = rv * wr - iv * wi;
                    let ti = rv * wi + iv * wr;
                    self.re[v] = self.re[u] - tr;
                    self.im[v] = self.im[u] - ti;
                    self.re[u] += tr;
                    self.im[u] += ti;
                }
                start += len;
            }
            len <<= 1;
        }
        if inverse {
            let inv = 1.0f32 / WOLA_N as f32;
            for i in 0..WOLA_N {
                self.re[i] *= inv;
                self.im[i] *= inv;
            }
        }
    }

    /// Process 480 samples in-place through the zero-alloc 256-pt WOLA spectral gain bank.
    fn process_in_place(&mut self, frame: &mut [f32; HOP]) {
        for sample in frame.iter_mut() {
            self.in_ring[WOLA_M + self.in_pos] = *sample;
            let y = self.out_acc[self.in_pos];
            self.out_acc[self.in_pos] = 0.0;
            *sample = pcm(y);
            self.in_pos += 1;
            if self.in_pos == WOLA_M {
                for i in 0..WOLA_N {
                    self.re[i] = self.in_ring[i] * self.win[i];
                    self.im[i] = 0.0;
                }
                self.fft(false);
                let bank = self.active_bank.load(Ordering::Acquire) & 1;
                for k in 0..WOLA_BINS {
                    let g = self.gains_banks[bank][k];
                    self.re[k] *= g;
                    self.im[k] *= g;
                    if k > 0 && k < WOLA_BINS - 1 {
                        self.re[WOLA_N - k] *= g;
                        self.im[WOLA_N - k] *= g;
                    }
                }
                self.fft(true);
                // Shift overlap-add accumulator and fold newly synthesized block.
                self.out_acc.copy_within(WOLA_M..WOLA_N, 0);
                self.out_acc[WOLA_M..WOLA_N].fill(0.0);
                for i in 0..WOLA_N {
                    self.out_acc[i] += self.re[i] * self.win[i];
                }
                self.in_ring.copy_within(WOLA_M..WOLA_N, 0);
                self.in_pos = 0;
            }
        }
    }
}

pub struct ApoDspState {
    aec: KalmanAecFilter,
    tse: TseIdentityGate,
    wola: ProjectedWolaStage,
    playout: Playout,
    seq: u64,
    tse_enabled: bool,
    scratch_in: [f32; HOP],
    scratch_far: [f32; HOP],
    scratch_out: [f32; HOP],
}

#[unsafe(no_mangle)]
pub extern "C" fn audioguard_apo_hop_samples() -> u32 {
    HOP as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn audioguard_apo_create() -> *mut ApoDspState {
    let state = Box::new(ApoDspState {
        aec: KalmanAecFilter::new(false),
        tse: TseIdentityGate::default(),
        wola: ProjectedWolaStage::new(),
        playout: Playout::guarded(),
        seq: 0,
        tse_enabled: false,
        scratch_in: [0.0; HOP],
        scratch_far: [0.0; HOP],
        scratch_out: [0.0; HOP],
    });
    Box::into_raw(state)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn audioguard_apo_reset(handle: *mut ApoDspState) {
    if let Some(st) = unsafe { handle.as_mut() } {
        st.aec.reset();
        st.tse.reset();
        st.wola.reset();
        st.playout = Playout::guarded();
        st.seq = 0;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn audioguard_apo_update_wola_gains(
    handle: *mut ApoDspState,
    gains_129: *const f32,
) -> i32 {
    let Some(st) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    if gains_129.is_null() {
        return -1;
    }
    let slice = unsafe { slice::from_raw_parts(gains_129, WOLA_BINS) };
    let mut buf = [1.0f32; WOLA_BINS];
    buf.copy_from_slice(slice);
    st.wola.update_gains(&buf);
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn audioguard_apo_set_tse(
    handle: *mut ApoDspState,
    enabled: i32,
    similarity: f32,
    speech_active: i32,
) {
    if let Some(st) = unsafe { handle.as_mut() } {
        st.tse_enabled = enabled != 0;
        if st.tse_enabled {
            st.tse.observe_similarity(similarity, speech_active != 0);
        }
    }
}

/// Process exactly `HOP = 480` mono float32 samples (`10 ms @ 48 kHz`) with zero heap allocations:
///   1. `HP-PBFDAF-AEC` (when `far_opt_480` is non-null)
///   2. Zero-alloc `ProjectedWolaStage` (asynchronous neural-observer spectral gain emitter)
///   3. `Playout::guarded()` transition continuity check
///   4. `TseIdentityGate` (when enabled)
#[unsafe(no_mangle)]
pub unsafe extern "C" fn audioguard_apo_process_hop(
    handle: *mut ApoDspState,
    mic_480: *const f32,
    far_opt_480: *const f32,
    out_480: *mut f32,
) -> i32 {
    let Some(st) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    if mic_480.is_null() || out_480.is_null() {
        return -1;
    }
    let mic = unsafe { slice::from_raw_parts(mic_480, HOP) };
    st.scratch_in.copy_from_slice(mic);

    if !far_opt_480.is_null() {
        let far = unsafe { slice::from_raw_parts(far_opt_480, HOP) };
        st.scratch_far.copy_from_slice(far);
        let _ = st
            .aec
            .process_hop(&st.scratch_in, &st.scratch_far, &mut st.scratch_out);
    } else {
        for (dst, &src) in st.scratch_out.iter_mut().zip(st.scratch_in.iter()) {
            *dst = pcm(src);
        }
    }

    st.wola.process_in_place(&mut st.scratch_out);
    st.seq = st.seq.wrapping_add(1);
    st.scratch_out = st.playout.commit(st.seq, &st.scratch_out, None);

    if st.tse_enabled {
        let _ = st.tse.apply_hop(&mut st.scratch_out);
    }

    let out = unsafe { slice::from_raw_parts_mut(out_480, HOP) };
    out.copy_from_slice(&st.scratch_out);
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn audioguard_apo_destroy(handle: *mut ApoDspState) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}
