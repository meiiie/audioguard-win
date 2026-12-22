//! Provisional time-frequency gains inferred from earlier speech/residual pairs.
//! Emission never waits for the estimate of the block being emitted.
use crate::filter::{Filter, Profile};
use anyhow::Result;
use audio_core::{Frame, HOP, pcm};
use rustfft::{Fft, FftPlanner, num_complex::Complex32 as C};
use std::sync::Arc;
const M: usize = audio_core::playout::OVERLAP;
pub const SHIFT: usize = M;
const N: usize = 2 * M;
const K: usize = M + 1;
const EPS: f32 = 1e-12;
type Power = [f32; K];
type Tail = [f32; M];

#[derive(Clone, Copy)]
pub struct Estimate {
    pub at: u64,
    speech: Power,
    noise: Power,
}

struct Bank {
    forward: Arc<dyn Fft<f32>>,
    inverse: Arc<dyn Fft<f32>>,
    window: [f32; N],
    spec: [C; N],
    scratch: Vec<C>,
}

impl Bank {
    fn new() -> Self {
        let mut planner = FftPlanner::new();
        let forward = planner.plan_fft_forward(N);
        let inverse = planner.plan_fft_inverse(N);
        let len = forward
            .get_inplace_scratch_len()
            .max(inverse.get_inplace_scratch_len());
        Self {
            forward,
            inverse,
            window: std::array::from_fn(|i| {
                (std::f32::consts::PI * (i as f32 + 0.5) / N as f32).sin()
            }),
            spec: [C::default(); N],
            scratch: vec![C::default(); len],
        }
    }

    fn analyze(&mut self, tail: &mut Tail, x: &[f32]) -> Power {
        for (k, &sample) in tail.iter().chain(x).enumerate() {
            self.spec[k] = C::new(sample * self.window[k], 0.);
        }
        tail.copy_from_slice(x);
        self.forward
            .process_with_scratch(&mut self.spec, &mut self.scratch);
        let p: Power = std::array::from_fn(|i| self.spec[i].norm_sqr());
        std::array::from_fn(|i| (p[i.saturating_sub(1)] + 2. * p[i] + p[(i + 1).min(M)]) * 0.25)
    }

    fn average(&mut self, tail: &mut Tail, x: &Frame) -> Power {
        let mut sum = [0.; K];
        for hop in x.chunks_exact(M) {
            let p = self.analyze(tail, hop);
            for (s, v) in sum.iter_mut().zip(p) {
                *s += 0.25 * v
            }
        }
        sum
    }
}

fn smooth(old: &mut Power, new: Power, memory: f32) {
    for (prev, v) in old.iter_mut().zip(new) {
        *prev = memory * *prev + (1. - memory) * v
    }
}

/// Align wet and noisy samples using only the known analysis delay.
pub struct Observer {
    bank: Bank,
    history: [Frame; 3],
    frames: usize,
    delay: usize,
    tails: [Tail; 2],
    previous: Option<Estimate>,
}

impl Observer {
    pub fn new() -> Self {
        Self::for_profile(Profile::Dfn3)
    }
    pub fn for_profile(profile: Profile) -> Self {
        let delay = profile.delay() / HOP;
        assert!((1..=3).contains(&delay));
        Self {
            bank: Bank::new(),
            history: [[0.; HOP]; 3],
            frames: 0,
            delay,
            tails: [[0.; M]; 2],
            previous: None,
        }
    }
    pub fn observe(&mut self, x: &Frame, y: &Frame, at: u64) -> Option<Estimate> {
        let original = std::mem::replace(&mut self.history[self.frames % self.delay], *x);
        self.frames += 1;
        if self.frames <= self.delay {
            return None;
        }
        let residual: Frame = std::array::from_fn(|i| original[i] - y[i]);
        let speech = self.bank.average(&mut self.tails[0], y);
        let noise = self.bank.average(&mut self.tails[1], &residual);
        let mut next = Estimate { speech, noise, at };
        if let Some(mut prev) = self.previous {
            smooth(&mut prev.speech, speech, 0.5);
            smooth(&mut prev.noise, noise, 0.85);
            next.speech = prev.speech;
            next.noise = prev.noise;
        }
        self.previous = Some(next);
        self.previous
    }
}

#[derive(Clone, Copy, clap::ValueEnum, serde::Serialize, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Policy {
    Prior,
    Floor,
    Projected,
}

fn gain(policy: Policy, s: f32, n: f32, e: f32) -> f32 {
    let prior = s / (s + n + EPS);
    let floor = (1. - (1.5 * n / (e + EPS)).sqrt()).max(0.);
    match policy {
        Policy::Prior => prior,
        Policy::Floor => floor,
        Policy::Projected => prior.max(floor),
    }
}

pub struct Emitter {
    bank: Bank,
    input: Tail,
    output: Tail,
    current: Option<Power>,
    policy: Policy,
}

impl Emitter {
    pub fn new(policy: Policy) -> Self {
        Self {
            bank: Bank::new(),
            input: [0.; M],
            output: [0.; M],
            current: None,
            policy,
        }
    }
    pub fn apply(&mut self, frame: &Frame, estimate: Option<&Estimate>) -> Frame {
        let mut result = [0.; HOP];
        let bank = &mut self.bank;
        for (x, out) in frame.chunks_exact(M).zip(result.chunks_exact_mut(M)) {
            let power = bank.analyze(&mut self.input, x);
            let now = self.current.get_or_insert(power);
            smooth(now, power, 0.5);
            if let Some(obs) = estimate {
                for (i, e) in now.iter().enumerate() {
                    let g = gain(self.policy, obs.speech[i], obs.noise[i], *e);
                    bank.spec[i] *= g;
                    if i != 0 && i != M {
                        bank.spec[N - i] *= g
                    }
                }
            }
            bank.inverse
                .process_with_scratch(&mut bank.spec, &mut bank.scratch);
            for (i, sample) in out.iter_mut().enumerate() {
                *sample = pcm(self.output[i] + bank.spec[i].re * bank.window[i] / N as f32);
                self.output[i] = bank.spec[i + M].re * bank.window[i + M] / N as f32;
            }
        }
        result
    }
}

use crate::audio::Packet;
use rtrb::{Consumer, Producer};
use std::{
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::Duration,
};

pub fn background(
    mut model: Filter,
    mut input: Consumer<Packet>,
    mut feedback: Producer<Estimate>,
    mut corrections: Option<Producer<Packet>>,
    stop: &AtomicBool,
) -> Result<(u64, u64, u64)> {
    let profile = if corrections.is_some() {
        Profile::Ll
    } else {
        Profile::Dfn3
    };
    let mut observer = Observer::for_profile(profile);
    let mut missed_wet = 0;
    let (mut published, mut lost) = (0, 0);
    let mut last = None;
    while !stop.load(Ordering::Relaxed) {
        let Ok(p) = input.pop() else {
            thread::park_timeout(Duration::from_millis(5));
            continue;
        };
        if last.is_some_and(|s| s + 1 != p.sequence) {
            model.reset()?;
            observer = Observer::for_profile(profile);
        }
        last = Some(p.sequence);
        let y = model.process(&p.samples)?;
        if let Some(obs) = observer.observe(&p.samples, &y, p.sequence) {
            if let Some(queue) = &mut corrections
                && queue
                    .push(Packet {
                        sequence: p.sequence - 1,
                        samples: y,
                        ready: p.ready,
                        origin: None,
                    })
                    .is_err()
            {
                missed_wet += 1;
            }
            if feedback.push(obs).is_ok() {
                published += 1
            } else {
                lost += 1
            }
        }
    }
    Ok((published, lost, missed_wet))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn overlap_add_is_identity_when_no_feedback_arrives() {
        let mut e = Emitter::new(Policy::Projected);
        let x: Frame = std::array::from_fn(|i| 0.4 * (0.11 * i as f32).sin());
        let y = e.apply(&x, None);
        let z = e.apply(&[0.; HOP], None);
        for (actual, expected) in y[M..].iter().chain(&z[..M]).zip(x) {
            assert!((actual - expected).abs() < 1e-5)
        }
        assert!(y[..M].iter().chain(&z[M..]).all(|x| x.abs() < 1e-5));
    }
    #[test]
    fn projection_obeys_bound_and_is_minimal() {
        for s in [0., 1e-7, 1., 100.] {
            for n in [0., 1e-7, 1., 100.] {
                for e in [0., 1e-7, 1., 100.] {
                    let p = gain(Policy::Prior, s, n, e);
                    let g = gain(Policy::Projected, s, n, e);
                    assert!((p..=1.).contains(&g));
                    assert!((1. - g).powi(2) * (e + EPS) <= 1.5 * n + 1e-5);
                    if g > p + 1e-4 {
                        assert!((1. - (g - 1e-4)).powi(2) * (e + EPS) > 1.5 * n)
                    }
                }
            }
        }
    }
    #[test]
    fn observer_aligns_delayed_frames_and_never_uses_clean_labels() {
        let mut obs = Observer::new();
        for i in 1..=3 {
            assert!(obs.observe(&[0.2 * i as f32; HOP], &[0.; HOP], i).is_none())
        }
        let e = obs.observe(&[0.; HOP], &[0.2; HOP], 4).unwrap();
        assert!(e.noise.iter().all(|p| *p == 0.) && e.speech[0] > 0.);
        assert_eq!(e.at, 4);
    }
}
