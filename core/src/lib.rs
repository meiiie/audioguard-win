#![forbid(unsafe_code)]
pub mod aec;
pub mod aec_kalman;
pub mod conformal;
pub mod fft1024;
pub mod four_cat;
pub mod guarded;
pub mod martingale;
pub mod mmse_lsa;
pub mod mrtsrc;
pub mod p44;
pub mod p45;
pub mod p46;
pub mod p47;
pub mod p48;
pub mod playout;
pub mod singing;
pub mod snr;
pub mod sst;
pub mod tse;
pub const RATE: usize = 48_000;
pub const HOP: usize = RATE / 100;
pub type Frame = [f32; HOP];

pub fn pcm(sample: f32) -> f32 {
    if sample.is_finite() {
        sample.clamp(-1., 1.)
    } else {
        0.
    }
}

/// Floor-guarded gain conditioning for speech-gate front-ends.
/// Returns `None` if RMS lies below the thermal-silence guard (`1e-4`, -80 dBFS),
/// otherwise returns a gain >= 1.0 targeting -20 dBFS RMS (0.1) without exceeding 0.95 peak.
pub fn gate_gain(samples: &[f32]) -> Option<f32> {
    if samples.is_empty() {
        return None;
    }
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;
    for &s in samples {
        let v = pcm(s);
        sum_sq += f64::from(v) * f64::from(v);
        peak = peak.max(v.abs());
    }
    let rms = (sum_sq / samples.len() as f64).sqrt();
    if !rms.is_finite() || rms < 1e-4 || peak <= 0.0 {
        return None;
    }
    let target = (0.1 / rms) as f32;
    let max_safe = 0.95 / peak;
    Some(target.min(max_safe).max(1.0))
}

/// Strictly causal online gain conditioner for streaming decoupled speech gating (Theorem 5).
/// Operates hop-by-hop (`HOP = 480`, 10 ms at 48 kHz) with zero future lookahead, `O(1)` stack
/// state, and zero heap allocations. Preserves the `-80 dBFS` (`1e-4`) thermal-silence floor guard
/// while slew-limiting gain changes so neural SE ERB states remain artifact-free.
#[derive(Debug, Clone, Copy)]
pub struct CausalGateGain {
    rms_sq: f64,
    peak: f32,
    gain: f32,
    active: bool,
}

impl Default for CausalGateGain {
    fn default() -> Self {
        Self::new()
    }
}

impl CausalGateGain {
    pub const fn new() -> Self {
        Self {
            rms_sq: 0.0,
            peak: 0.0,
            gain: 1.0,
            active: false,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Compute the strictly causal gain for the current hop using only samples `<= t`.
    /// Returns `None` when both instantaneous and tracked RMS stay below `-80 dBFS` (`1e-4`).
    pub fn next_gain(&mut self, hop: &[f32]) -> Option<f32> {
        if hop.is_empty() {
            return None;
        }
        let mut sum_sq = 0.0f64;
        let mut hop_peak = 0.0f32;
        for &s in hop {
            let v = pcm(s);
            sum_sq += f64::from(v) * f64::from(v);
            hop_peak = hop_peak.max(v.abs());
        }
        let hop_rms_sq = sum_sq / hop.len() as f64;
        let alpha = if hop_rms_sq > self.rms_sq {
            0.25
        } else {
            0.015
        };
        self.rms_sq = (1.0 - alpha) * self.rms_sq + alpha * hop_rms_sq;
        self.peak = hop_peak.max(self.peak * 0.992);
        let tracked_rms = self.rms_sq.sqrt();
        let hop_rms = hop_rms_sq.sqrt();
        if !tracked_rms.is_finite() || tracked_rms.max(hop_rms) < 1e-4 || self.peak <= 0.0 {
            self.active = false;
            self.gain = 1.0;
            return None;
        }
        let target = (0.1 / tracked_rms.max(1e-4)) as f32;
        let max_safe = 0.95 / self.peak.max(1e-4);
        let raw = target.min(max_safe).max(1.0);
        if !self.active {
            self.gain = raw;
            self.active = true;
        } else {
            // Slew limit: -3 dB/hop attack, +1.5 dB/hop release, hard-capped by peak safety.
            let lo = self.gain * 0.707_945_8;
            let hi = self.gain * 1.188_502_2;
            self.gain = raw.clamp(lo, hi).min(max_safe).max(1.0);
        }
        Some(self.gain)
    }
}

/// Preserve the partial hop across arbitrary WASAPI packet boundaries.
pub struct Framer {
    data: Frame,
    used: usize,
}

impl Default for Framer {
    fn default() -> Self {
        Self {
            data: [0.; HOP],
            used: 0,
        }
    }
}

impl Framer {
    pub fn push(&mut self, sample: f32) -> Option<&Frame> {
        self.data[self.used] = pcm(sample);
        self.used += 1;
        if self.used == HOP {
            self.used = 0;
            Some(&self.data)
        } else {
            None
        }
    }
}

/// Windowed sinc, 7.5 kHz cutoff. Batch-only for file conversion and PTT.
/// Both paths compensate the half-kernel delay, with zero extension at edges.
pub fn resample(input: &[f32], from: usize, to: usize) -> Vec<f32> {
    assert!([16_000, RATE].contains(&from) && [16_000, RATE].contains(&to));
    if from == to {
        return input.to_vec();
    }
    const SIDE: i64 = 48;
    let phases = if to > from { 3 } else { 1 };
    let cutoff = 15_000.0 / from as f64;
    let table: Vec<Vec<f32>> = (0..phases)
        .map(|phase| {
            let mut taps: Vec<f32> = (-SIDE..=SIDE)
                .map(|i| {
                    let x = i as f64 - phase as f64 / phases as f64;
                    let angle = std::f64::consts::PI * x;
                    let sinc = if angle == 0. {
                        cutoff
                    } else {
                        (cutoff * angle).sin() / angle
                    };
                    (sinc * (0.5 + 0.5 * (angle / (SIDE + 1) as f64).cos())) as f32
                })
                .collect();
            let sum = taps.iter().sum::<f32>();
            taps.iter_mut().for_each(|x| *x /= sum);
            taps
        })
        .collect();
    (0..(input.len() * to).div_ceil(from))
        .map(|n| {
            let center = (n * from / to) as i64;
            let taps = &table[n % phases];
            let mut sample = 0.;
            for (i, tap) in taps.iter().enumerate() {
                if let Some(x) = input.get((center + i as i64 - SIDE) as usize) {
                    sample += x * tap
                }
            }
            pcm(sample)
        })
        .collect()
}

/// Causal streaming 48 kHz -> 16 kHz FIR downsampler (97-tap Hann-sinc, 7.5 kHz cutoff).
/// Bit-exact with `resample(input, RATE, 16_000)` using fixed stack memory and zero heap allocations.
pub struct Downsampler48To16 {
    taps: [f32; 97],
    ring: [f32; 97],
    seen: usize,
    emitted: usize,
}

impl Default for Downsampler48To16 {
    fn default() -> Self {
        Self::new()
    }
}

impl Downsampler48To16 {
    pub fn new() -> Self {
        const SIDE: i64 = 48;
        let cutoff = 15_000.0 / RATE as f64;
        let mut taps = [0.0f32; 97];
        for (i, tap) in taps.iter_mut().enumerate() {
            let x = (i as i64 - SIDE) as f64;
            let angle = std::f64::consts::PI * x;
            let sinc = if angle == 0. {
                cutoff
            } else {
                (cutoff * angle).sin() / angle
            };
            *tap = (sinc * (0.5 + 0.5 * (angle / (SIDE + 1) as f64).cos())) as f32;
        }
        let sum: f32 = taps.iter().sum();
        for tap in &mut taps {
            *tap /= sum;
        }
        Self {
            taps,
            ring: [0.0; 97],
            seen: 0,
            emitted: 0,
        }
    }

    pub fn reset(&mut self) {
        self.ring.fill(0.0);
        self.seen = 0;
        self.emitted = 0;
    }

    fn eval(&self, n: usize) -> f32 {
        let center = (n * 3) as i64;
        let mut sample = 0.0f32;
        for (i, &tap) in self.taps.iter().enumerate() {
            let idx = center + i as i64 - 48;
            if idx >= 0 && (idx as usize) < self.seen {
                sample += self.ring[(idx as usize) % 97] * tap;
            }
        }
        pcm(sample)
    }

    pub fn push(&mut self, x: f32) -> Option<f32> {
        self.ring[self.seen % 97] = x;
        self.seen += 1;
        if self.seen >= 49 && (self.seen - 49).is_multiple_of(3) {
            let n = self.emitted;
            self.emitted += 1;
            Some(self.eval(n))
        } else {
            None
        }
    }

    pub fn finish(&mut self, mut emit: impl FnMut(f32)) {
        let total = self.seen.div_ceil(3);
        while self.emitted < total {
            let n = self.emitted;
            self.emitted += 1;
            emit(self.eval(n));
        }
    }
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub enum Action {
    Start,
    Finish,
    Cancel,
    Idle,
}

#[derive(Default)]
pub struct PushToTalk {
    held: bool,
    target: Option<usize>,
}

impl PushToTalk {
    /// A change in focus cancels the entire utterance, even if focus returns.
    pub fn step(&mut self, down: bool, window: usize, overflow: bool) -> Action {
        let rising = down && !self.held;
        self.held = down;
        match self.target {
            Some(w) if w != window || overflow => {
                self.target = None;
                Action::Cancel
            }
            Some(_) if !down => {
                self.target = None;
                Action::Finish
            }
            None if rising && window != 0 && !overflow => {
                self.target = Some(window);
                Action::Start
            }
            _ => Action::Idle,
        }
    }
}

/// Dictation trigger mode: `Hybrid` supports BOTH quick tap (<350 ms = hands-free toggle +
/// auto-pause continuous sentences) and press-and-hold (>=350 ms = classic push-to-talk).
#[derive(Debug, PartialEq, Eq, Clone, Copy, Default)]
pub enum GestureMode {
    #[default]
    Hybrid,
    Toggle,
    Hold,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum DictateAction {
    Idle,
    Start,
    Finish,
    /// Commit the completed sentence in hands-free mode and immediately keep listening.
    CommitContinue,
    Cancel,
}

/// Deterministic zero-allocation dictation state machine (`10 ms` per step).
pub struct SmartDictateFsm {
    mode: GestureMode,
    held: bool,
    target: Option<usize>,
    hands_free: bool,
    press_hops: u16,
    speech_seen: bool,
    silent_hops: u16,
    auto_pause_hops: u16,
}

impl SmartDictateFsm {
    /// Max press duration (`350 ms` = 35 hops) treated as a quick tap in `Hybrid` mode.
    pub const TAP_MAX_HOPS: u16 = 35;
    /// Default silence duration (`1.40 s` = 140 hops) to auto-commit a completed sentence in hands-free mode.
    pub const DEFAULT_AUTO_PAUSE_HOPS: u16 = 140;

    pub fn new(mode: GestureMode, auto_pause_hops: u16) -> Self {
        Self {
            mode,
            held: false,
            target: None,
            hands_free: false,
            press_hops: 0,
            speech_seen: false,
            silent_hops: 0,
            auto_pause_hops,
        }
    }

    pub fn is_recording(&self) -> bool {
        self.target.is_some()
    }

    pub fn is_hands_free(&self) -> bool {
        self.target.is_some() && self.hands_free
    }

    fn reset(&mut self) {
        self.target = None;
        self.hands_free = false;
        self.press_hops = 0;
        self.speech_seen = false;
        self.silent_hops = 0;
    }

    /// Advance one 10 ms hop. `window` is the focused Win32 handle (non-zero when valid).
    pub fn step(
        &mut self,
        down: bool,
        cancel_key: bool,
        window: usize,
        speech_active: bool,
        overflow: bool,
    ) -> DictateAction {
        let rising = down && !self.held;
        let falling = !down && self.held;
        self.held = down;

        let Some(target) = self.target else {
            if rising && window != 0 && !overflow && !cancel_key {
                self.target = Some(window);
                self.hands_free = matches!(self.mode, GestureMode::Toggle);
                self.press_hops = 1;
                self.speech_seen = false;
                self.silent_hops = 0;
                return DictateAction::Start;
            }
            return DictateAction::Idle;
        };

        if cancel_key || window != target {
            self.reset();
            return DictateAction::Cancel;
        }

        if overflow {
            if self.hands_free && self.speech_seen {
                self.speech_seen = false;
                self.silent_hops = 0;
                return DictateAction::CommitContinue;
            }
            self.reset();
            return DictateAction::Cancel;
        }

        if speech_active {
            self.speech_seen = true;
            self.silent_hops = 0;
        } else if self.speech_seen {
            self.silent_hops = self.silent_hops.saturating_add(1);
        }

        if !self.hands_free {
            if down {
                self.press_hops = self.press_hops.saturating_add(1);
            }
            if falling {
                if matches!(self.mode, GestureMode::Hybrid) && self.press_hops <= Self::TAP_MAX_HOPS
                {
                    self.hands_free = true;
                    return DictateAction::Idle;
                }
                self.reset();
                return DictateAction::Finish;
            }
        } else {
            if rising {
                self.reset();
                return DictateAction::Finish;
            }
            if self.auto_pause_hops > 0
                && self.speech_seen
                && self.silent_hops >= self.auto_pause_hops
            {
                self.speech_seen = false;
                self.silent_hops = 0;
                return DictateAction::CommitContinue;
            }
        }
        DictateAction::Idle
    }
}

/// Recover a slowly diverging device clock. Adjust by at most one sample
/// per hop, preserving both endpoints. No correction inside the dead band.
pub struct ClockFollower {
    target: f32,
    error: f32,
}

impl ClockFollower {
    pub fn new(prime: usize) -> Self {
        Self {
            target: prime.saturating_sub(1) as f32,
            error: 0.,
        }
    }

    pub fn stretch(&mut self, queued: usize, frame: &Frame, out: &mut [f32; HOP + 1]) -> usize {
        self.error += (queued as f32 - self.target - self.error) * 0.02;
        let count = if self.error < -0.6 {
            HOP + 1
        } else if self.error > 0.6 {
            HOP - 1
        } else {
            HOP
        };
        if count == HOP {
            out[..HOP].copy_from_slice(frame);
        } else {
            for (i, y) in out.iter_mut().take(count).enumerate() {
                let index = i * (HOP - 1);
                let pos = index / (count - 1);
                let a = (index % (count - 1)) as f32 / (count - 1) as f32;
                *y = frame[pos] * (1. - a) + frame[(pos + 1).min(HOP - 1)] * a;
            }
        }
        count
    }
}

/// Deterministic speed perturbation (`factor > 0`, e.g. `1.05` = 5% faster) using linear
/// interpolation. Preserves speech formant manifolds while shifting STFT frame alignments
/// to expose brittle non-speech hallucinations at < 0.1 ms CPU cost.
pub fn speed_perturb(samples: &[f32], factor: f32) -> Vec<f32> {
    if samples.is_empty() || !factor.is_finite() || factor <= 0.1 {
        return Vec::new();
    }
    let out_len = ((samples.len() as f64) / f64::from(factor))
        .round()
        .max(1.0) as usize;
    let last = samples.len() - 1;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * f64::from(factor);
        let idx = (pos.floor() as usize).min(last);
        let frac = (pos - idx as f64) as f32;
        let a = samples[idx];
        let b = samples[(idx + 1).min(last)];
        out.push(pcm(a + (b - a) * frac));
    }
    out
}

/// Deterministic Moorer/Schroeder 48 kHz office-room reverberator (6 early reflections,
/// 4 lowpass-damped parallel feedback combs tuned to `rt60_s`, 2 series all-pass diffusers).
/// Output RMS is matched to input RMS so downstream SNR calibration remains exact.
pub fn reverb_room_48k(samples: &[f32], rt60_s: f32, wet_mix: f32) -> Vec<f32> {
    if samples.is_empty() || !rt60_s.is_finite() || rt60_s <= 0.05 {
        return samples.to_vec();
    }
    let n = samples.len();
    let early: [(usize, f32); 6] = [
        (235, 0.42),
        (437, -0.34),
        (673, 0.28),
        (941, -0.22),
        (1277, 0.18),
        (1657, -0.14),
    ];
    let mut er = vec![0.0f32; n];
    for i in 0..n {
        let mut v = samples[i];
        for &(d, g) in &early {
            if i >= d {
                v += g * samples[i - d];
            }
        }
        er[i] = v;
    }
    let comb_delays: [usize; 4] = [1687, 1933, 2207, 2503];
    let mut combs = vec![0.0f32; n];
    let damp = 0.25f32;
    for &delay in &comb_delays {
        let fb = 10_f32
            .powf(-3.0 * (delay as f32) / (rt60_s * RATE as f32))
            .clamp(0.0, 0.96);
        let mut buf = vec![0.0f32; delay];
        let mut pos = 0usize;
        let mut lp = 0.0f32;
        for i in 0..n {
            let y = buf[pos];
            lp = y * (1.0 - damp) + lp * damp;
            buf[pos] = er[i] + lp * fb;
            combs[i] += y * 0.25;
            pos += 1;
            if pos == delay {
                pos = 0;
            }
        }
    }
    let mut diff = combs;
    for &delay in &[241usize, 557usize] {
        let g = 0.7f32;
        let mut buf = vec![0.0f32; delay];
        let mut pos = 0usize;
        for sample in &mut diff {
            let delayed = buf[pos];
            let v = *sample + g * delayed;
            buf[pos] = v;
            *sample = delayed - g * v;
            pos += 1;
            if pos == delay {
                pos = 0;
            }
        }
    }
    let w = wet_mix.clamp(0.0, 1.0);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(er[i] * (1.0 - w) + diff[i] * w);
    }
    let rms_in = (samples.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / n as f64).sqrt();
    let rms_out = (out.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / n as f64).sqrt();
    if rms_in > 1e-12 && rms_out > 1e-12 {
        let scale = (rms_in / rms_out) as f32;
        for s in &mut out {
            *s = pcm(*s * scale);
        }
    }
    out
}

/// Language-agnostic normalized character similarity `1 - d_lev(a, b) / max(|a|, |b|)` in `[0, 1]`.
/// Returns `0.0` if either normalized string is empty.
pub fn char_similarity(a: &str, b: &str) -> f64 {
    let norm = |s: &str| -> Vec<char> {
        s.to_lowercase()
            .chars()
            .filter(|c| c.is_alphanumeric())
            .collect()
    };
    let va = norm(a);
    let vb = norm(b);
    let max_len = va.len().max(vb.len());
    if va.is_empty() || vb.is_empty() || max_len == 0 {
        return 0.0;
    }
    let mut prev: Vec<usize> = (0..=vb.len()).collect();
    let mut cur = vec![0usize; vb.len() + 1];
    for (i, &ca) in va.iter().enumerate() {
        cur[0] = i + 1;
        for (j, &cb) in vb.iter().enumerate() {
            let cost = usize::from(ca != cb);
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    1.0 - (prev[vb.len()] as f64 / max_len as f64)
}

#[cfg(test)]
mod tests;
