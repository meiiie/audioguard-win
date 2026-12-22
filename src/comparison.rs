//! Offline replay at a fixed information boundary. The clean reference only
//! enters scoring after the complete noisy input has been processed.
use crate::{
    eval::{si_sdr, stats},
    filter::{Filter, Profile},
    forecast::{Emitter, Estimate, Observer, Policy, SHIFT},
    speech::SR,
    wav,
};
use anyhow::{Context, Result, ensure};
use audio_core::{Frame, HOP, RATE, resample};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Debug, Clone, Copy, clap::ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Corpus {
    Canary,
    Voicebank,
}

pub(crate) const SEEDS: [u32; 3] = [18, 77, 24601];
const NAMES: [&str; 8] = [
    "control",
    "dfn3",
    "prior",
    "floor",
    "projected",
    "seed18",
    "seed77",
    "seed24601",
];

struct Stream {
    output: Vec<f32>,
    filter: Emitter,
    state: Option<Estimate>,
    random: Option<u32>,
    blocked: usize,
    missed: usize,
}
impl Stream {
    fn new(policy: Policy, random: Option<u32>, size: usize) -> Self {
        Self {
            filter: Emitter::new(policy),
            random,
            blocked: 0,
            state: None,
            output: Vec::with_capacity(size),
            missed: 0,
        }
    }
    fn advance(&mut self, x: &Frame, feedback: Option<Estimate>, index: u64) {
        if let Some(seed) = &mut self.random {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            if *seed >> 24 < 13 {
                self.blocked = 5
            }
        }
        if self.blocked == 0 {
            self.state = feedback;
        } else {
            self.blocked -= 1;
            self.missed += usize::from(feedback.is_some());
        }
        debug_assert!(self.state.is_none_or(|estimate| estimate.at < index));
        self.output
            .extend(self.filter.apply(x, self.state.as_ref()));
    }
}

fn paths(root: &Path, corpus: Corpus) -> Result<(PathBuf, Vec<String>)> {
    match corpus {
        Corpus::Canary => Ok((
            root.join("dns"),
            [21, 38, 4, 60, 134].map(|n| n.to_string()).to_vec(),
        )),
        Corpus::Voicebank => {
            let dir = root.join("voicebank");
            let mut ids = Vec::new();
            for item in fs::read_dir(&dir)? {
                let entry = item?;
                if let Some(id) = entry
                    .file_name()
                    .to_string_lossy()
                    .strip_suffix("-noisy.wav")
                {
                    ensure!(
                        id.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
                            && ids.len() < 824,
                        "Unexpected VoiceBank identifier"
                    );
                    ids.push(id.to_owned())
                }
            }
            ensure!(ids.len() == 824, "Run tools/voicebank.py first");
            ids.sort();
            Ok((dir, ids))
        }
    }
}

struct Predictions {
    outputs: Vec<Vec<f32>>,
    held: [usize; 3],
    timing: Vec<f64>,
}

fn predict(model: &mut Filter, noisy: &[f32]) -> Result<Predictions> {
    model.reset()?;
    let mut observer = Observer::new();
    let samples = resample(noisy, SR, RATE);
    let len = samples.len();
    let delay = Profile::Dfn3.delay();
    let capacity = len + delay + HOP;
    let mut teacher = Vec::with_capacity(capacity);
    let mut streams = vec![
        Stream::new(Policy::Prior, None, capacity),
        Stream::new(Policy::Floor, None, capacity),
        Stream::new(Policy::Projected, None, capacity),
    ];
    streams.extend(SEEDS.map(|seed| Stream::new(Policy::Projected, Some(seed), capacity)));
    let mut pending = None;
    let mut timing = Vec::with_capacity(capacity / HOP);
    for (i, part) in samples
        .chunks(HOP)
        .chain(std::iter::repeat_n(&[][..], delay / HOP))
        .enumerate()
    {
        let mut input = [0.; HOP];
        input[..part.len()].copy_from_slice(part);
        let step = i as u64 + 1;
        // Emit all six candidates before inference on this block.
        if i * HOP < len + SHIFT {
            for stream in &mut streams {
                stream.advance(&input, pending, step)
            }
        }
        let t = Instant::now();
        let wet = model.process(&input)?;
        timing.push(t.elapsed().as_secs_f64() * 1000.);
        pending = observer.observe(&input, &wet, step);
        teacher.extend(wet);
    }
    let mut outputs = vec![
        resample(&samples, RATE, SR),
        resample(&teacher[delay..delay + len], RATE, SR),
    ];
    let held = std::array::from_fn(|i| streams[i + 3].missed);
    outputs.extend(
        streams
            .into_iter()
            .map(|s| resample(&s.output[SHIFT..SHIFT + len], RATE, SR)),
    );
    ensure!(
        outputs
            .iter()
            .all(|x| x.len() == noisy.len() && x.iter().all(|v| v.is_finite())),
        "Nonfinite or misaligned result"
    );
    Ok(Predictions {
        outputs,
        held,
        timing,
    })
}

pub(crate) fn export_pcm(dir: &Path, id: &str, signals: &[Vec<f32>]) -> Result<()> {
    let mut out = BufWriter::new(File::create_new(dir.join(format!("{id}.f32")))?);
    for channel in signals {
        for x in channel {
            out.write_all(&x.to_le_bytes())?
        }
    }
    out.flush()?;
    Ok(())
}

pub fn run(root: &Path, corpus: Corpus, export: Option<&Path>) -> Result<Value> {
    let (dir, ids) = paths(root, corpus)?;
    if let Some(path) = export {
        fs::create_dir(path)
            .context("Choose an unused export directory under an existing parent")?
    }
    let mut model = Filter::load(root, Profile::Dfn3)?;
    let mut cases = Vec::new();
    let mut frames = Vec::new();
    for (idx, id) in ids.iter().enumerate() {
        let noisy = wav::read(&dir.join(format!("{id}-noisy.wav")), SR, 30)?;
        let prediction = predict(&mut model, &noisy)?;
        if let Some(path) = export {
            export_pcm(path, id, &prediction.outputs)?
        }
        let clean = wav::read(&dir.join(format!("{id}-clean.wav")), SR, 30)?;
        let scores = prediction
            .outputs
            .iter()
            .map(|out| si_sdr(&clean, out))
            .collect::<Result<Vec<_>>>()?;
        cases
            .push(json!({"id":id,"samples":noisy.len(),"scores_db":scores,"held":prediction.held}));
        frames.extend(prediction.timing);
        if (idx + 1) % 50 == 0 {
            eprintln!("{}/{}", idx + 1, ids.len())
        }
    }
    Ok(
        json!({"corpus":corpus,"columns":NAMES,"seeds":SEEDS,"teacher":"dfn3","teacher_ms":stats(&frames),
        "shift_samples":SHIFT,"rate":RATE,"scored_at_hz":SR,"cases":cases}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deterministic_drop_schedules_are_distinct() {
        fn counts(seed: u32) -> Vec<usize> {
            let mut stream = Stream::new(Policy::Projected, Some(seed), HOP * 100);
            (1..=100)
                .map(|i| {
                    stream.advance(&[0.; HOP], None, i);
                    stream.blocked
                })
                .collect()
        }
        let a = counts(18);
        assert_eq!(a, counts(18));
        assert_ne!(a, counts(77));
        assert!(a.contains(&4));
    }
}
