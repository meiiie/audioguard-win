//! Blinded Phase 10 generalization runner on unseen FLEURS-vi validation + ESC-50 noises.
//! Reads only public PCM WAVs and numeric IDs; never reads any transcript or reference label.
use crate::{
    eval::peak_mib,
    filter::{Filter, Profile, blend},
    keyboard,
    speech::{Provider, SR, Speech, VadGate},
    wav,
};
use anyhow::{Context, Result, ensure};
use audio_core::{HOP, RATE, resample};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{path::Path, time::Instant};

#[derive(Deserialize)]
struct Manifest {
    validation_selected: Vec<PromptEntry>,
    esc50_selected: Vec<NoiseEntry>,
}

#[derive(Deserialize)]
struct PromptEntry {
    id: usize,
    num_samples: usize,
}

#[derive(Deserialize, Clone)]
struct NoiseEntry {
    family: String,
    category: String,
    filename: String,
    samples_48k: usize,
}

struct LoadedNoise {
    meta: NoiseEntry,
    samples: Vec<f32>,
}

fn elapsed(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// Deterministic crossfaded noise tiling from `offset` to match any utterance length without clicks.
pub(crate) fn tile_noise(noise: &[f32], target_len: usize, offset: usize) -> Result<Vec<f32>> {
    ensure!(
        noise.len() > HOP * 2 && target_len > 0,
        "Invalid noise tiling length"
    );
    let n = noise.len();
    let start = offset % n;
    let mut out = Vec::with_capacity(target_len);
    let mut pos = start;
    while out.len() < target_len {
        let remaining = target_len - out.len();
        let avail = n - pos;
        if avail >= remaining {
            out.extend_from_slice(&noise[pos..pos + remaining]);
            break;
        }
        // Keep HOP samples before wrap to crossfade smoothly into the beginning of the clip.
        if avail > HOP {
            out.extend_from_slice(&noise[pos..n - HOP]);
            pos = n - HOP;
        } else {
            let fade_len = avail.min(HOP).min(target_len - out.len());
            for i in 0..fade_len {
                let w = if fade_len > 1 {
                    (std::f32::consts::FRAC_PI_2 * i as f32 / (fade_len - 1) as f32)
                        .sin()
                        .powi(2)
                } else {
                    0.5
                };
                let tail = noise[pos + i];
                let head = noise[i];
                out.push(tail * (1.0 - w) + head * w);
            }
            pos = fade_len;
        }
    }
    ensure!(out.len() == target_len, "Tiled noise length mismatch");
    Ok(out)
}

/// Normalize a pure non-speech clip to -20 dBFS RMS (0.1), peak-capped at 0.95.
pub(crate) fn normalize_noise_clip(samples: &[f32]) -> Result<Vec<f32>> {
    ensure!(!samples.is_empty(), "Empty noise clip");
    let rms =
        (samples.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / samples.len() as f64).sqrt();
    ensure!(rms > 1e-8, "Near-silent noise clip");
    let gain = (0.1 / rms) as f32;
    let mut out: Vec<f32> = samples.iter().map(|&s| s * gain).collect();
    let peak = out.iter().map(|s| s.abs()).fold(0.95f32, f32::max);
    let scale = 0.95 / peak;
    for s in &mut out {
        *s *= scale;
    }
    Ok(out)
}

fn eval_filter_branch(
    obs_48k: &[f32],
    filter: &mut Filter,
    asr: &Speech,
    decode_f: bool,
) -> Result<Value> {
    let total_hops = obs_48k.len().div_ceil(HOP) + filter.delay() / HOP;
    let t_full = Instant::now();
    filter.reset()?;
    let (wet, _) = filter.enhance(obs_48k)?;
    let full_ms = elapsed(t_full);
    let mixed = blend(obs_48k, &wet);
    let m_16k = resample(&mixed, RATE, SR);
    let m_admits = asr.has_speech(&m_16k)?;
    let t_early = Instant::now();
    let (m_early, early_hops) = asr.early_stop_mixed_gate(filter, obs_48k)?;
    let early_ms = elapsed(t_early);
    let t_mdec = Instant::now();
    let m_text = if m_admits {
        asr.recognize(&m_16k)?
    } else {
        String::new()
    };
    let m_decode_ms = elapsed(t_mdec);
    let (f_admits, f_text) = if decode_f {
        let f_16k = resample(&wet, RATE, SR);
        let fa = asr.has_speech(&f_16k)?;
        let ft = if fa {
            asr.recognize(&f_16k)?
        } else {
            String::new()
        };
        (Some(fa), Some(ft))
    } else {
        (None, None)
    };
    Ok(json!({
        "total_hops": total_hops,
        "full_ms": full_ms,
        "early_ms": early_ms,
        "early_hops": early_hops,
        "m_admits": m_admits,
        "m_early": m_early,
        "early_match": m_admits == m_early,
        "m_decode_ms": m_decode_ms,
        "m_text": m_text,
        "f_admits": f_admits,
        "f_text": f_text,
    }))
}

fn eval_speech_condition(
    obs_48k: &[f32],
    asr: &Speech,
    vad_low: &VadGate,
    dfn3: &mut Filter,
    ll: Option<&mut Filter>,
) -> Result<Value> {
    let raw_16k = resample(obs_48k, RATE, SR);
    let t_vad = Instant::now();
    let raw_admits = asr.has_speech(&raw_16k)?;
    let raw_vad_ms = elapsed(t_vad);
    let (raw_early, raw_early_win) = asr.has_speech_early_stop(&raw_16k)?;
    let raw_low_admits = vad_low.has_speech(&raw_16k)?;
    let t_dec = Instant::now();
    let raw_forced_text = asr.recognize(&raw_16k)?;
    let raw_decode_ms = elapsed(t_dec);
    let dfn3_val = eval_filter_branch(obs_48k, dfn3, asr, true)?;
    let ll_val = match ll {
        Some(f) => Some(eval_filter_branch(obs_48k, f, asr, true)?),
        None => None,
    };
    Ok(json!({
        "raw_admits": raw_admits,
        "raw_early": raw_early,
        "raw_early_match": raw_admits == raw_early,
        "raw_early_windows": raw_early_win,
        "raw_vad_ms": raw_vad_ms,
        "raw_low_admits": raw_low_admits,
        "raw_decode_ms": raw_decode_ms,
        "raw_forced_text": raw_forced_text,
        "dfn3": dfn3_val,
        "ll": ll_val,
    }))
}

fn eval_noise_control(
    neg_48k: &[f32],
    asr: &Speech,
    vad_low: &VadGate,
    dfn3: &mut Filter,
    ll: Option<&mut Filter>,
) -> Result<Value> {
    let raw_16k = resample(neg_48k, RATE, SR);
    let raw_admits = asr.has_speech(&raw_16k)?;
    let (raw_early, _) = asr.has_speech_early_stop(&raw_16k)?;
    let raw_low_admits = vad_low.has_speech(&raw_16k)?;
    let raw_forced_text = asr.recognize(&raw_16k)?;
    let dfn3_val = eval_filter_branch(neg_48k, dfn3, asr, false)?;
    let ll_val = match ll {
        Some(f) => Some(eval_filter_branch(neg_48k, f, asr, false)?),
        None => None,
    };
    Ok(json!({
        "raw_admits": raw_admits,
        "raw_early_match": raw_admits == raw_early,
        "raw_low_admits": raw_low_admits,
        "raw_forced_text": raw_forced_text,
        "dfn3": dfn3_val,
        "ll": ll_val,
    }))
}

#[allow(clippy::too_many_arguments)]
fn prompt_shard(
    root: &Path,
    provider: Provider,
    prompts: &[PromptEntry],
    transient: &[LoadedNoise],
    stationary: &[LoadedNoise],
    worker: usize,
    workers: usize,
    with_ll: bool,
) -> Result<Vec<Value>> {
    let asr = Speech::load(root, provider, "vi")?;
    let vad_low = VadGate::load(root, 0.25)?;
    let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
    let mut ll = with_ll
        .then(|| Filter::load(root, Profile::Ll))
        .transpose()?;
    let mut out = Vec::new();
    for idx in (worker..prompts.len()).step_by(workers) {
        let p = &prompts[idx];
        let source = wav::read(
            &root.join("fleurs-vi-val").join(format!("{}.wav", p.id)),
            RATE,
            16,
        )?;
        ensure!(
            source.len() == p.num_samples * 3,
            "Sample length mismatch for validation prompt {}",
            p.id
        );
        let tr_noise = &transient[idx % transient.len()];
        let tr_offset = (idx * 19_997) % tr_noise.samples.len();
        let tr_tiled = tile_noise(&tr_noise.samples, source.len(), tr_offset)?;
        let (tr_0db, tr_gain, tr_scale) = keyboard::mix_with_gains(&source, &tr_tiled, 0)?;

        let st_noise = &stationary[idx % stationary.len()];
        let st_offset = (idx * 19_997) % st_noise.samples.len();
        let st_tiled = tile_noise(&st_noise.samples, source.len(), st_offset)?;
        let (st_0db, st_gain, st_scale) = keyboard::mix_with_gains(&source, &st_tiled, 0)?;

        let clean = eval_speech_condition(&source, &asr, &vad_low, &mut dfn3, ll.as_mut())?;
        let transient_0db = eval_speech_condition(&tr_0db, &asr, &vad_low, &mut dfn3, ll.as_mut())?;
        let stationary_0db =
            eval_speech_condition(&st_0db, &asr, &vad_low, &mut dfn3, ll.as_mut())?;

        let (transient_5db, matched_tr_noise, matched_st_noise) = if with_ll {
            let tr_5db = keyboard::mix(&source, &tr_tiled, 5)?;
            let tr_5 = eval_speech_condition(&tr_5db, &asr, &vad_low, &mut dfn3, ll.as_mut())?;
            let tr_neg: Vec<f32> = tr_tiled.iter().map(|s| s * tr_gain * tr_scale).collect();
            let st_neg: Vec<f32> = st_tiled.iter().map(|s| s * st_gain * st_scale).collect();
            let mtr = eval_noise_control(&tr_neg, &asr, &vad_low, &mut dfn3, ll.as_mut())?;
            let mst = eval_noise_control(&st_neg, &asr, &vad_low, &mut dfn3, ll.as_mut())?;
            (Some(tr_5), Some(mtr), Some(mst))
        } else {
            (None, None, None)
        };

        out.push(json!({
            "id": p.id,
            "index": idx,
            "samples_48k": source.len(),
            "transient_file": tr_noise.meta.filename,
            "transient_category": tr_noise.meta.category,
            "transient_offset": tr_offset,
            "stationary_file": st_noise.meta.filename,
            "stationary_category": st_noise.meta.category,
            "stationary_offset": st_offset,
            "clean": clean,
            "transient_0db": transient_0db,
            "transient_5db": transient_5db,
            "stationary_0db": stationary_0db,
            "matched_transient_noise": matched_tr_noise,
            "matched_stationary_noise": matched_st_noise,
        }));
        if out.len().is_multiple_of(3) {
            eprintln!(
                "phase10 prompt worker {worker}: {}/{}",
                out.len(),
                (prompts.len() - worker).div_ceil(workers)
            );
        }
    }
    Ok(out)
}

fn standalone_shard(
    root: &Path,
    provider: Provider,
    noises: &[LoadedNoise],
    worker: usize,
    workers: usize,
    with_ll: bool,
) -> Result<Vec<Value>> {
    let asr = Speech::load(root, provider, "vi")?;
    let vad_low = VadGate::load(root, 0.25)?;
    let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
    let mut ll = with_ll
        .then(|| Filter::load(root, Profile::Ll))
        .transpose()?;
    let mut out = Vec::new();
    for idx in (worker..noises.len()).step_by(workers) {
        let item = &noises[idx];
        let norm = normalize_noise_clip(&item.samples)?;
        let res = eval_noise_control(&norm, &asr, &vad_low, &mut dfn3, ll.as_mut())?;
        out.push(json!({
            "index": idx,
            "family": item.meta.family,
            "category": item.meta.category,
            "filename": item.meta.filename,
            "samples_48k": norm.len(),
            "result": res,
        }));
    }
    Ok(out)
}

pub fn run(root: &Path, workers: usize, provider: Provider, limit: usize) -> Result<Value> {
    ensure!((1..=8).contains(&workers), "Workers must be in 1..=8");
    let manifest_text = std::fs::read_to_string(root.join("phase10-manifest.json"))
        .context("Missing assets/phase10-manifest.json (run tools/phase10_prep.py)")?;
    let manifest: Manifest = serde_json::from_str(&manifest_text)?;
    ensure!(
        manifest.validation_selected.len() == 132 && manifest.esc50_selected.len() == 140,
        "Unexpected Phase 10 manifest counts"
    );
    let mut all_noises = Vec::with_capacity(manifest.esc50_selected.len());
    for entry in &manifest.esc50_selected {
        let samples = wav::read(&root.join("esc50").join(&entry.filename), RATE, 10)?;
        ensure!(
            samples.len() == entry.samples_48k,
            "Unexpected ESC-50 sample count for {}",
            entry.filename
        );
        all_noises.push(LoadedNoise {
            meta: entry.clone(),
            samples,
        });
    }
    let transient: Vec<LoadedNoise> = all_noises
        .iter()
        .filter(|n| n.meta.family == "transient")
        .map(|n| LoadedNoise {
            meta: n.meta.clone(),
            samples: n.samples.clone(),
        })
        .collect();
    let stationary: Vec<LoadedNoise> = all_noises
        .iter()
        .filter(|n| n.meta.family == "stationary")
        .map(|n| LoadedNoise {
            meta: n.meta.clone(),
            samples: n.samples.clone(),
        })
        .collect();
    ensure!(
        transient.len() == 40 && stationary.len() == 40,
        "Expected 40 transient and 40 stationary ESC-50 clips"
    );
    let prompts = if limit > 0 {
        &manifest.validation_selected[..limit.min(manifest.validation_selected.len())]
    } else {
        &manifest.validation_selected[..]
    };
    let standalone = if limit > 0 {
        &all_noises[..limit.min(all_noises.len())]
    } else {
        &all_noises[..]
    };
    let with_ll = matches!(provider, Provider::ZipformerVi);
    let t_start = Instant::now();
    let (mut cases, mut controls) = std::thread::scope(|s| -> Result<(Vec<Value>, Vec<Value>)> {
        let p_jobs: Vec<_> = (0..workers)
            .map(|w| {
                let tr = &transient;
                let st = &stationary;
                s.spawn(move || prompt_shard(root, provider, prompts, tr, st, w, workers, with_ll))
            })
            .collect();
        let mut p_rows = Vec::with_capacity(prompts.len());
        for job in p_jobs {
            p_rows.extend(job.join().expect("phase10 prompt worker panicked")?);
        }
        let n_jobs: Vec<_> = (0..workers)
            .map(|w| {
                s.spawn(move || standalone_shard(root, provider, standalone, w, workers, with_ll))
            })
            .collect();
        let mut n_rows = Vec::with_capacity(standalone.len());
        for job in n_jobs {
            n_rows.extend(job.join().expect("phase10 noise worker panicked")?);
        }
        Ok((p_rows, n_rows))
    })?;
    cases.sort_by_key(|r| r["index"].as_u64());
    controls.sort_by_key(|r| r["index"].as_u64());
    Ok(json!({
        "phase": 10,
        "provider": format!("{provider:?}"),
        "workers": workers,
        "with_ll": with_ll,
        "elapsed_ms": elapsed(t_start),
        "peak_mib": peak_mib()?,
        "prompt_count": cases.len(),
        "standalone_count": controls.len(),
        "cases": cases,
        "standalone_controls": controls,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_noise_has_exact_length_and_smooth_wrap() {
        let noise: Vec<f32> = (0..2000)
            .map(|i| (std::f32::consts::TAU * 3.0 * i as f32 / 2000.0).sin())
            .collect();
        let tiled = tile_noise(&noise, 5500, 1700).unwrap();
        assert_eq!(tiled.len(), 5500);
        assert!(tiled.iter().all(|x| x.is_finite() && x.abs() <= 1.0));
        let max_jump = tiled
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_jump < 0.08, "Unexpected step jump: {max_jump}");
    }

    #[test]
    fn normalized_noise_hits_target_rms_and_respects_peak() {
        let tone: Vec<f32> = (0..4800)
            .map(|i| 0.01 * (std::f32::consts::TAU * 440.0 * i as f32 / 48000.0).sin())
            .collect();
        let norm = normalize_noise_clip(&tone).unwrap();
        let rms =
            (norm.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / norm.len() as f64).sqrt();
        assert!((rms - 0.1).abs() < 1e-4, "rms={rms}");
        assert!(norm.iter().all(|s| s.abs() <= 0.9501));
    }
}
