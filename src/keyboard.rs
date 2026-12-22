//! Paired speech and mechanical typing. Only the external scorer sees references.
use crate::{
    eval::{si_sdr, vivos_paths},
    filter::{Filter, Profile},
    speech::{MAX_SEC, Provider, SR, Speech},
    wav,
};
use anyhow::{Context, Result, ensure};
use audio_core::{RATE, resample};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};

pub(crate) fn recording(path: &Path) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)?;
    let f = reader.spec();
    ensure!(
        f.channels == 2
            && f.sample_rate as usize == RATE
            && f.bits_per_sample == 16
            && reader.duration() == 850684,
        "Unexpected Keychron source"
    );
    let stereo = reader.samples::<i16>().collect::<hound::Result<Vec<_>>>()?;
    Ok(stereo
        .chunks_exact(2)
        .map(|s| (s[0] as f32 + s[1] as f32) / 65536.)
        .collect())
}

pub(crate) fn mix(speech: &[f32], noise: &[f32], snr: i32) -> Result<Vec<f32>> {
    Ok(mix_with_gains(speech, noise, snr)?.0)
}

/// Keep both gain factors to recreate the exact typing component in isolation.
pub(crate) fn mix_with_gains(
    speech: &[f32],
    noise: &[f32],
    snr: i32,
) -> Result<(Vec<f32>, f32, f32)> {
    ensure!(
        speech.len() == noise.len() && !speech.is_empty(),
        "Invalid mixture lengths"
    );
    let energy = |v: &[f32]| v.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>();
    let (s, n) = (energy(speech), energy(noise));
    ensure!(s > 0. && n > 0., "Silent mixture source");
    let gain = ((s / n).sqrt() * 10_f64.powf(-f64::from(snr) / 20.)) as f32;
    let mut samples: Vec<_> = speech
        .iter()
        .zip(noise)
        .map(|(x, y)| x + y * gain)
        .collect();
    let peak = samples.iter().map(|s| s.abs()).fold(0.95, f32::max);
    for value in &mut samples {
        *value *= 0.95 / peak
    }
    Ok((samples, gain, 0.95 / peak))
}

pub fn compare(root: &Path) -> Result<Value> {
    let noise = recording(&root.join("keychron.wav"))?;
    let mut selected = BTreeMap::new();
    for path in vivos_paths(root)? {
        let id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .context("Bad utterance ID")?;
        let (speaker, _) = id.split_once('_').context("Missing speaker")?;
        selected
            .entry(speaker.to_owned())
            .or_insert((id.to_owned(), path));
    }
    ensure!(selected.len() == 19, "Missing VIVOS speaker");
    let mut filter = Filter::load(root, Profile::Ll)?;
    let asr = Speech::load(root, Provider::ZipformerVi, "vi")?;
    let mut cases = Vec::new();
    for (i, (id, path)) in selected.into_values().enumerate() {
        let clean = wav::read(&path, SR, MAX_SEC)?;
        let speech = resample(&clean, SR, RATE);
        ensure!(speech.len() <= noise.len(), "Keyboard clip too short");
        let offset = i * 47_999 % (noise.len() - speech.len() + 1);
        let typing = &noise[offset..offset + speech.len()];
        for snr in [0, 10] {
            filter.reset()?;
            let input = mix(&speech, typing, snr)?;
            let (y, _) = filter.enhance(&input)?;
            let control = resample(&input, RATE, SR);
            let enhanced = resample(&y, RATE, SR);
            cases.push(json!({"id":id,"offset":offset,"snr_db":snr,
                "control_db":si_sdr(&clean,&control)?,"score_db":si_sdr(&clean,&enhanced)?,
                "control_text":asr.decode(&control)?,"text":asr.decode(&enhanced)?}));
        }
    }
    Ok(json!({"profile":"ll","asr":"zipformer-vi","cases":cases}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mixture_respects_decibels_and_headroom() {
        let (s, n) = ([1., 0., -1., 0.], [0., -0.25, 0., 0.25]);
        let y = mix(&s, &n, 10).unwrap();
        let (full, gain, scale) = mix_with_gains(&s, &n, 10).unwrap();
        assert_eq!(full, y);
        assert_eq!(y[1], n[1] * gain * scale);
        assert_eq!(y[2], s[2] * scale);
        assert!(y.iter().all(|v| v.abs() <= 0.951));
        assert!((20. * (y[0] / y[3]).log10() - 10.).abs() < 1e-4);
        assert!(mix(&s, &[0.; 4], 0).is_err());
    }
}
