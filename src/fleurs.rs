//! Only reads public PCM, never a prompt or text label.
use crate::{
    eval::si_sdr,
    filter::{Filter, Profile, blend},
    keyboard,
    speech::{Provider, SR, Speech},
    wav,
};
use anyhow::{Result, ensure};
use audio_core::{RATE, resample};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};

fn elapsed(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn check_gate(input: &[f32], noise: &[f32], filter: &mut Filter, asr: &Speech) -> Result<Value> {
    let (observed, gain, scale) = keyboard::mix_with_gains(input, noise, 0)?;
    let raw = resample(&observed, RATE, SR);
    if asr.has_speech(&raw)? {
        return Ok(json!({"rejected":false}));
    }
    let forced = asr.recognize(&raw)?;
    let negative: Vec<_> = noise.iter().map(|s| s * gain * scale).collect();
    let control = resample(&negative, RATE, SR);
    let noise_detected = asr.has_speech(&control)?;
    let noise_forced = asr.recognize(&control)?;
    let mut mixed_gate = |x: &[f32]| -> Result<bool> {
        filter.reset()?;
        let (wet, _) = filter.enhance(x)?;
        asr.has_speech(&resample(&blend(x, &wet), RATE, SR))
    };
    let admitted = mixed_gate(&observed)?;
    let false_alarm = mixed_gate(&negative)?;
    Ok(
        json!({"rejected":true,"forced":forced,"mixed_admits":admitted,
        "noise_admits":noise_detected,"noise_mixed_admits":false_alarm,"noise_forced":noise_forced}),
    )
}

fn trial(input: &[f32], model: &mut Filter, asr: &Speech) -> Result<Value> {
    let t = Instant::now();
    model.reset()?;
    let (full, _) = model.enhance(input)?;
    let filter_ms = elapsed(t);
    let mixed = blend(input, &full);
    let mut text = Vec::with_capacity(3);
    let mut ms = Vec::with_capacity(3);
    let mut outputs = Vec::with_capacity(3);
    for samples in [input, &full, &mixed] {
        let start = Instant::now();
        let signal = resample(samples, RATE, SR);
        text.push(asr.decode(&signal)?);
        ms.push(elapsed(start));
        outputs.push(signal);
    }
    // Only measure deviation from the observation here. No clean waveform in the decoder.
    let similarity = si_sdr(&outputs[0], &outputs[1])?;
    Ok(
        json!({"filter_ms":filter_ms,"decode_ms":ms,"text":text,"ll_vs_input_db":similarity,
      "total_ms":elapsed(t)}),
    )
}

fn shard(
    root: &Path,
    ids: &[usize],
    noise: &[f32],
    worker: usize,
    workers: usize,
    gate_audit: bool,
) -> Result<Vec<Value>> {
    let mut filter = Filter::load(root, Profile::Ll)?;
    let asr = Speech::load(root, Provider::ZipformerVi, "vi")?;
    let mut out = Vec::new();
    for index in (worker..ids.len()).step_by(workers) {
        let id = ids[index];
        let source = wav::read(&root.join("fleurs-vi").join(format!("{id}.wav")), RATE, 16)?;
        ensure!(source.len() <= noise.len(), "Utterance too long");
        let offset = index * 47_999 % (noise.len() - source.len() + 1);
        let clip = &noise[offset..offset + source.len()];
        if gate_audit {
            let gate = check_gate(&source, clip, &mut filter, &asr)?;
            out.push(json!({"id":id,"offset":offset,"gate":gate}));
        } else {
            let keyboard = keyboard::mix(&source, clip, 0)?;
            let original = trial(&source, &mut filter, &asr)?;
            let noisy = trial(&keyboard, &mut filter, &asr)?;
            out.push(json!({"id":id,"offset":offset,"samples_48k":source.len(),"original":original,"typing":noisy}));
        }
        if out.len() % 5 == 0 {
            eprintln!(
                "worker {worker}: {}/{}",
                out.len(),
                (ids.len() - worker).div_ceil(workers)
            );
        }
    }
    Ok(out)
}

pub fn run(root: &Path, workers: usize, gate_audit: bool) -> Result<Value> {
    let noise = keyboard::recording(&root.join("keychron.wav"))?;
    let mut ids = Vec::new();
    for entry in std::fs::read_dir(root.join("fleurs-vi"))? {
        let file = entry?.file_name();
        if let Some(name) = file.to_str().and_then(|s| s.strip_suffix(".wav")) {
            ensure!(ids.len() < 298, "Too many recordings");
            ids.push(name.parse::<usize>()?);
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ensure!(
        ids.len() == 298 && (1..=4).contains(&workers),
        "Invalid selection or thread count"
    );
    let mut rows = std::thread::scope(|s| -> Result<Vec<Value>> {
        let jobs = (0..workers)
            .map(|w| {
                let ids = &ids;
                let noise = &noise;
                s.spawn(move || shard(root, ids, noise, w, workers, gate_audit))
            })
            .collect::<Vec<_>>();
        let mut cases = Vec::new();
        for j in jobs {
            cases.extend(j.join().expect("FLEURS worker panic")?);
        }
        Ok(cases)
    })?;
    rows.sort_by_key(|r| r["id"].as_u64());
    if gate_audit {
        return Ok(
            json!({"workers":workers,"provider":"zipformer-vi","snr_db":0,"gate_audit":true,"cases":rows}),
        );
    }
    Ok(
        json!({"workers":workers,"profile":"ll","provider":"zipformer-vi","columns":["raw","ll","mix"],"snr_db":0,"cases":rows}),
    )
}
