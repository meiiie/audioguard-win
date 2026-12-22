//! Deterministic single-server replay. The evaluator never supplies a clean
//! target, early teacher output or future availability to a rendering decision.
use crate::{
    comparison::{SEEDS, export_pcm},
    eval::si_sdr,
    filter::{Filter, Profile},
    forecast::{Emitter, Estimate, Observer, Policy, SHIFT},
    speech::SR,
    wav,
};
use anyhow::{Result, ensure};
use audio_core::{Frame, HOP, RATE, playout::Playout, resample};
use serde_json::{Value, json};
use std::{fs, path::Path};

const INTERVAL: u64 = 10_000;
const LIMIT: u64 = 20_000;
const COLUMNS: [&str; 4] = ["preview", "hard", "dry", "smooth"];
const ZERO: Frame = [0.; HOP];

struct Schedule {
    completed: Vec<u64>,
    backlog: usize,
}
impl Schedule {
    fn new(mut seed: u32, blocks: usize) -> Self {
        let mut completed = Vec::with_capacity(blocks + 1);
        let (mut last, mut backlog, mut first) = (0, 0, 0);
        for t in 0..=blocks {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let arrival = t as u64 * INTERVAL;
            while first < t && completed[first] <= arrival {
                first += 1
            }
            backlog = backlog.max(t - first);
            last = arrival.max(last) + 3500 + if seed >> 24 < 13 { 35000 } else { 0 };
            completed.push(last);
        }
        Self { completed, backlog }
    }
    fn ready(&self, k: usize) -> bool {
        self.completed[k + 1] <= k as u64 * INTERVAL + LIMIT
    }
}

struct Recorded {
    wet: Vec<Frame>,
    feedback: Vec<Option<Estimate>>,
    len: usize,
}
fn block(samples: &[f32], t: usize) -> Frame {
    let mut x = ZERO;
    if let Some(rest) = samples.get(t * HOP..) {
        let n = HOP.min(rest.len());
        x[..n].copy_from_slice(&rest[..n])
    }
    x
}
fn align(samples: &[f32], k: usize) -> Frame {
    let mut frame = ZERO;
    let index = k * HOP;
    let from = index.saturating_sub(SHIFT);
    let offset = SHIFT.saturating_sub(index);
    let n = (HOP - offset).min(samples.len().saturating_sub(from));
    if n > 0 {
        frame[offset..offset + n].copy_from_slice(&samples[from..from + n])
    }
    frame
}

impl Recorded {
    fn capture(model: &mut Filter, x: &[f32]) -> Result<Self> {
        model.reset()?;
        let blocks = x.len().div_ceil(HOP);
        let mut observer = Observer::for_profile(Profile::Ll);
        let mut wet = Vec::with_capacity(blocks);
        let mut feedback = Vec::with_capacity(blocks + 1);
        for t in 0..=blocks {
            let frame = block(x, t);
            let y = model.process(&frame)?;
            feedback.push(observer.observe(&frame, &y, t as u64 + 1));
            if t > 0 {
                wet.push(y)
            }
        }
        Ok(Self {
            wet,
            feedback,
            len: x.len(),
        })
    }

    fn simulate(
        &self,
        x: &[f32],
        seed: u32,
        outputs: &mut Vec<Vec<f32>>,
        mut windows: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Value> {
        let blocks = self.wet.len();
        let schedule = Schedule::new(seed, blocks);
        let mut emitter = Emitter::new(Policy::Projected);
        let (mut smooth, mut dry) = (Playout::default(), Playout::default());
        let (mut always, mut never) = (Playout::default(), Playout::default());
        let mut rendered: [Vec<f32>; 4] =
            std::array::from_fn(|_| Vec::with_capacity((blocks + 1) * HOP));
        let (mut finished, mut missed, mut switches) = (0, 0, 0);
        let (mut hard_jump, mut smooth_jump) = (0., 0.);
        let mut was_ready = false;
        let mut committed = Vec::with_capacity((blocks + 1) * HOP);
        for t in 0..=blocks {
            while finished < t && schedule.completed[finished] <= t as u64 * INTERVAL {
                finished += 1
            }
            let estimate = finished
                .checked_sub(1)
                .and_then(|i| self.feedback[i].as_ref());
            let preview = emitter.apply(&block(x, t), estimate);
            let id = t as u64 + 1;
            // At EOF only the stored tail is needed. The zero sentinel adds no data.
            let full = self.wet.get(t).unwrap_or(&ZERO);
            let here = if t == blocks {
                was_ready
            } else {
                schedule.ready(t)
            };
            let candidate = here.then_some((id, full));
            let baseline = always.commit(id, &preview, Some((id, full)));
            ensure!(
                never.commit(id, &preview, None) == preview,
                "All-late invariant"
            );
            committed.extend(baseline);
            let hard = if here { baseline } else { preview };
            let mixed = smooth.commit(id, &preview, candidate);
            let unfiltered = dry.commit(id, &align(x, t), candidate);
            if t < blocks {
                missed += usize::from(!here);
                if t > 0 && here != was_ready {
                    if let Some(export) = &mut windows {
                        // On a miss, only the saved LL tail from the previous
                        // successful decision is known. On recovery skip that tail.
                        let (from, to, begin) = if here {
                            (&preview, &baseline, SHIFT)
                        } else {
                            (&baseline, &preview, 0)
                        };
                        for channel in [from, to, &mixed] {
                            export.push(channel[begin..begin + SHIFT].to_vec());
                        }
                    }
                    switches += 1;
                    hard_jump += f64::from((hard[0] - rendered[1][t * HOP - 1]).abs());
                    smooth_jump += f64::from((mixed[0] - rendered[3][t * HOP - 1]).abs());
                }
            }
            for (dst, frame) in rendered.iter_mut().zip([preview, hard, unfiltered, mixed]) {
                dst.extend(frame)
            }
            was_ready = here;
        }
        ensure!(
            committed[SHIFT..SHIFT + self.len] == self.wet.as_flattened()[..self.len],
            "All-on alignment"
        );
        outputs.extend(
            rendered
                .iter()
                .map(|v| resample(&v[SHIFT..SHIFT + self.len], RATE, SR)),
        );
        Ok(
            json!({"blocks":blocks,"missed":missed,"max_inflight":schedule.backlog,
            "switches":switches,"hard_abs_jump_sum":hard_jump,"smooth_abs_jump_sum":smooth_jump}),
        )
    }
}

pub fn run(root: &Path, export: &Path, canary: bool, transitions: bool) -> Result<Value> {
    let dir = root.join(if canary { "dns" } else { "dns-reverb" });
    let ids = if canary {
        vec![21, 38, 4, 60, 134]
    } else {
        let mut ids = Vec::new();
        for entry in fs::read_dir(&dir)? {
            if let Some(id) = entry?
                .file_name()
                .to_string_lossy()
                .strip_suffix("-noisy.wav")
            {
                ids.push(id.parse::<u32>()?)
            }
        }
        ids.sort_unstable();
        ids.dedup();
        ensure!(ids.len() == 150, "Need 150 DNS reverb pairs");
        ids
    };
    fs::create_dir(export)?;
    let cases = if transitions {
        fs::create_dir(export.join("switches"))?;
        std::thread::scope(|scope| -> Result<Vec<Value>> {
            let jobs: Vec<_> = ids
                .chunks(ids.len().div_ceil(3))
                .map(|part| scope.spawn(|| batch(root, &dir, export, part, true)))
                .collect();
            let mut ordered = Vec::new();
            for job in jobs {
                ordered.extend(job.join().expect("transition replay failed")?);
            }
            Ok(ordered)
        })?
    } else {
        batch(root, &dir, export, &ids, false)?
    };
    Ok(
        json!({"canary":canary,"base":["control","ll"],"per_seed":COLUMNS,"seeds":SEEDS,
      "rate":RATE,"scored_at_hz":SR,"shift_samples":SHIFT,"cases":cases}),
    )
}

fn batch(
    root: &Path,
    dir: &Path,
    export: &Path,
    ids: &[u32],
    transitions: bool,
) -> Result<Vec<Value>> {
    let mut model = Filter::load(root, Profile::Ll)?;
    let mut cases = Vec::new();
    for (index, id) in ids.iter().enumerate() {
        let name = id.to_string();
        let x = wav::read(&dir.join(format!("{name}-noisy.wav")), RATE, 12)?;
        let record = Recorded::capture(&mut model, &x)?;
        let mut outputs = vec![
            resample(&x, RATE, SR),
            resample(&record.wet.as_flattened()[..x.len()], RATE, SR),
        ];
        let mut schedules = Vec::new();
        let mut windows = transitions.then(Vec::new);
        for seed in SEEDS {
            schedules.push(record.simulate(&x, seed, &mut outputs, windows.as_mut())?)
        }
        if let Some(windows) = windows {
            export_pcm(&export.join("switches"), &name, &windows)?;
        }
        export_pcm(export, &name, &outputs)?;
        let clean = wav::read(&dir.join(format!("{name}-clean.wav")), SR, 12)?;
        let scores = outputs
            .iter()
            .map(|v| si_sdr(&clean, v))
            .collect::<Result<Vec<_>>>()?;
        cases.push(
            json!({"id":name,"samples":clean.len(),"scores_db":scores,"schedules":schedules}),
        );
        if (index + 1) % 10 == 0 {
            eprintln!("{}/{} in batch", index + 1, ids.len())
        }
    }
    Ok(cases)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deadline_uses_next_inference_and_includes_exact_boundary() {
        let s = Schedule {
            completed: vec![1, 20_000, 30_001],
            backlog: 0,
        };
        assert!(s.ready(0));
        assert!(!s.ready(1));
    }
    #[test]
    fn zero_padding_is_time_aligned_on_both_edges() {
        let input = vec![0.5; HOP + 1];
        let joined = [align(&input, 0), align(&input, 1)];
        assert_eq!(&joined.as_flattened()[SHIFT..SHIFT + input.len()], input);
        assert_eq!(joined[0][SHIFT - 1], 0.);
        assert_eq!(joined[1][SHIFT + 1], 0.);
    }
}
