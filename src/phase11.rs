//! Blinded Phase 11 confirmation on 19-speaker VIVOS quiet-mic (-50 dBFS) + unseen ESC-50 noises.
//! Reads only public WAVs; never reads any transcript or reference text.
use crate::{
    eval::{peak_mib, vivos_paths},
    filter::{Filter, Profile, blend},
    keyboard,
    phase10::{normalize_noise_clip, tile_noise},
    speech::{Provider, SR, Speech, VadGate},
    wav,
};
use anyhow::{Context, Result, ensure};
use audio_core::{HOP, RATE, gate_gain, pcm, resample};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Deserialize)]
struct Manifest {
    esc50_selected: Vec<NoiseEntry>,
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

pub(crate) struct VivosItem {
    pub(crate) id: String,
    pub(crate) speaker: String,
    pub(crate) path: PathBuf,
}

fn elapsed(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// Scale speech to target RMS (-50 dBFS = 10^(-50/20)) without clipping.
pub(crate) fn scale_to_dbfs(samples: &[f32], dbfs: f64) -> Result<Vec<f32>> {
    ensure!(!samples.is_empty(), "Empty audio");
    let rms =
        (samples.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / samples.len() as f64).sqrt();
    ensure!(rms > 1e-10, "Silent audio");
    let target = 10_f64.powf(dbfs / 20.0);
    let gain = (target / rms) as f32;
    let out: Vec<f32> = samples.iter().map(|&s| pcm(s * gain)).collect();
    Ok(out)
}

/// Advance offset deterministically in 0.1s steps if a short impulsive clip slice is all-zero.
pub(crate) fn active_tiled_noise(
    noise: &[f32],
    target_len: usize,
    base_offset: usize,
) -> Result<Vec<f32>> {
    let n = noise.len();
    for step in 0..(n / (RATE / 10)).max(1) {
        let off = (base_offset + step * (RATE / 10)) % n;
        let tiled = tile_noise(noise, target_len, off)?;
        let energy: f64 = tiled.iter().map(|&s| f64::from(s).powi(2)).sum();
        if energy > 1e-10 {
            return Ok(tiled);
        }
    }
    anyhow::bail!("No active noise window found")
}
/// Deterministic thermal silence clip at -85 dBFS RMS for 5 seconds at 48 kHz.
pub(crate) fn thermal_silence(seed: u32) -> Vec<f32> {
    let mut rng = seed;
    let mut raw = Vec::with_capacity(5 * RATE);
    for _ in 0..(5 * RATE) {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        let u = (rng as i32 as f32) / (i32::MAX as f32);
        raw.push(u);
    }
    scale_to_dbfs(&raw, -85.0).expect("non-zero LCG thermal noise")
}

pub(crate) fn select_vivos_190(root: &Path) -> Result<Vec<VivosItem>> {
    let mut by_speaker: BTreeMap<String, Vec<VivosItem>> = BTreeMap::new();
    for path in vivos_paths(root)? {
        let id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .context("Invalid VIVOS filename")?
            .to_owned();
        let speaker = id
            .split_once('_')
            .context("Missing VIVOS speaker")?
            .0
            .to_owned();
        let bucket = by_speaker.entry(speaker.clone()).or_default();
        if bucket.len() < 10 {
            bucket.push(VivosItem { id, speaker, path });
        }
    }
    ensure!(by_speaker.len() == 19, "Expected 19 VIVOS speakers");
    let mut out = Vec::with_capacity(190);
    for items in by_speaker.into_values() {
        ensure!(items.len() == 10, "Expected 10 utterances per speaker");
        out.extend(items);
    }
    Ok(out)
}

fn eval_quiet_condition(
    obs_48k: &[f32],
    asr: &Speech,
    vad_low: &VadGate,
    dfn3: &mut Filter,
    ll: &mut Filter,
) -> Result<Value> {
    let raw_16k = resample(obs_48k, RATE, SR);
    let raw_admits = asr.has_speech(&raw_16k)?;
    let raw_low_admits = vad_low.has_speech(&raw_16k)?;

    // R_agc ablation: gain-conditioned raw audio directly into raw Silero (NO DFN3!)
    let agc_gain = gate_gain(obs_48k);
    let scaled_48k: Option<Vec<f32>> =
        agc_gain.map(|g| obs_48k.iter().map(|&s| pcm(s * g)).collect());
    let raw_agc_admits = match &scaled_48k {
        Some(s) => asr.has_speech(&resample(s, RATE, SR))?,
        None => false,
    };

    // Unscaled early-stop DFN3 & LL gates
    let t0 = Instant::now();
    let (dfn3_unscaled_admits, dfn3_unscaled_hops) = asr.early_stop_mixed_gate(dfn3, obs_48k)?;
    let dfn3_unscaled_ms = elapsed(t0);

    let t1 = Instant::now();
    let (ll_unscaled_admits, ll_unscaled_hops) = asr.early_stop_mixed_gate(ll, obs_48k)?;
    let ll_unscaled_ms = elapsed(t1);

    // Gain-conditioned early-stop DFN3 & LL gates + exact batch equivalence check on DFN3!
    let t2 = Instant::now();
    let (dfn3_agc_early, dfn3_agc_hops, applied_gain) =
        asr.early_stop_conditioned_gate(dfn3, obs_48k)?;
    let dfn3_agc_early_ms = elapsed(t2);

    let t3 = Instant::now();
    let (ll_agc_early, ll_agc_hops, _) = asr.early_stop_conditioned_gate(ll, obs_48k)?;
    let ll_agc_early_ms = elapsed(t3);

    // Batch check for DFN3 gain-conditioned path + M_dfn3_agc decode
    let t4 = Instant::now();
    let (dfn3_agc_batch, m_dfn3_agc_text) = match &scaled_48k {
        Some(s) => {
            dfn3.reset()?;
            let (wet, _) = dfn3.enhance(s)?;
            let mixed = blend(s, &wet);
            let m_16k = resample(&mixed, RATE, SR);
            let admits = asr.has_speech(&m_16k)?;
            let text = if admits {
                asr.recognize(&m_16k)?
            } else {
                String::new()
            };
            (admits, text)
        }
        None => (false, String::new()),
    };
    let dfn3_agc_full_ms = elapsed(t4);

    let raw_forced_text = asr.recognize(&raw_16k)?;

    Ok(json!({
        "total_hops": obs_48k.len().div_ceil(HOP) + dfn3.delay() / HOP,
        "agc_gain": applied_gain,
        "raw_admits": raw_admits,
        "raw_low_admits": raw_low_admits,
        "raw_agc_admits": raw_agc_admits,
        "dfn3_unscaled_admits": dfn3_unscaled_admits,
        "dfn3_unscaled_hops": dfn3_unscaled_hops,
        "dfn3_unscaled_ms": dfn3_unscaled_ms,
        "dfn3_agc_admits": dfn3_agc_batch,
        "dfn3_agc_early": dfn3_agc_early,
        "dfn3_agc_match": dfn3_agc_batch == dfn3_agc_early,
        "dfn3_agc_hops": dfn3_agc_hops,
        "dfn3_agc_early_ms": dfn3_agc_early_ms,
        "dfn3_agc_full_ms": dfn3_agc_full_ms,
        "ll_unscaled_admits": ll_unscaled_admits,
        "ll_unscaled_hops": ll_unscaled_hops,
        "ll_unscaled_ms": ll_unscaled_ms,
        "ll_agc_admits": ll_agc_early,
        "ll_agc_hops": ll_agc_hops,
        "ll_agc_early_ms": ll_agc_early_ms,
        "raw_forced_text": raw_forced_text,
        "m_dfn3_agc_text": m_dfn3_agc_text,
    }))
}

fn vivos_shard(
    root: &Path,
    items: &[VivosItem],
    transient: &[LoadedNoise],
    stationary: &[LoadedNoise],
    worker: usize,
    workers: usize,
) -> Result<Vec<Value>> {
    let asr = Speech::load(root, Provider::ZipformerVi, "vi")?;
    let vad_low = VadGate::load(root, 0.25)?;
    let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
    let mut ll = Filter::load(root, Profile::Ll)?;
    let mut out = Vec::new();
    for idx in (worker..items.len()).step_by(workers) {
        let item = &items[idx];
        let src16 = wav::read(&item.path, SR, 16)?;
        let src48 = resample(&src16, SR, RATE);
        let quiet = scale_to_dbfs(&src48, -50.0)?;

        let tr_noise = &transient[idx % transient.len()];
        let tr_off = (idx * 19_997) % tr_noise.samples.len();
        let tr_tiled = active_tiled_noise(&tr_noise.samples, quiet.len(), tr_off)?;
        let (tr_0db, tr_gain, tr_scale) = keyboard::mix_with_gains(&quiet, &tr_tiled, 0)?;

        let st_noise = &stationary[idx % stationary.len()];
        let st_off = (idx * 19_997) % st_noise.samples.len();
        let st_tiled = active_tiled_noise(&st_noise.samples, quiet.len(), st_off)?;
        let (st_0db, st_gain, st_scale) = keyboard::mix_with_gains(&quiet, &st_tiled, 0)?;

        let clean_q = eval_quiet_condition(&quiet, &asr, &vad_low, &mut dfn3, &mut ll)?;
        let tr_q = eval_quiet_condition(&tr_0db, &asr, &vad_low, &mut dfn3, &mut ll)?;
        let st_q = eval_quiet_condition(&st_0db, &asr, &vad_low, &mut dfn3, &mut ll)?;

        // 190 matched quiet pure-noise controls: even idx -> transient, odd idx -> stationary
        let (matched_family, matched_cat, neg) = if idx.is_multiple_of(2) {
            (
                "transient",
                tr_noise.meta.category.as_str(),
                tr_tiled
                    .iter()
                    .map(|s| s * tr_gain * tr_scale)
                    .collect::<Vec<_>>(),
            )
        } else {
            (
                "stationary",
                st_noise.meta.category.as_str(),
                st_tiled
                    .iter()
                    .map(|s| s * st_gain * st_scale)
                    .collect::<Vec<_>>(),
            )
        };
        let matched = eval_quiet_condition(&neg, &asr, &vad_low, &mut dfn3, &mut ll)?;

        out.push(json!({
            "index": idx,
            "id": item.id,
            "speaker": item.speaker,
            "samples_48k": quiet.len(),
            "transient_category": tr_noise.meta.category,
            "stationary_category": st_noise.meta.category,
            "clean_quiet": clean_q,
            "transient_0db_quiet": tr_q,
            "stationary_0db_quiet": st_q,
            "matched_quiet_noise": {
                "family": matched_family,
                "category": matched_cat,
                "result": matched,
            },
        }));
        if out.len().is_multiple_of(5) {
            eprintln!(
                "phase11 worker {worker}: {}/{}",
                out.len(),
                (items.len() - worker).div_ceil(workers)
            );
        }
    }
    Ok(out)
}

/// Clean single-process (1-thread, zero contention) K5 latency benchmark comparing
/// full-clip LL `retry_mixed` vs early-stop LL vs gain-conditioned early-stop DFN3.
fn run_latency_smoke(root: &Path, transient: &[LoadedNoise]) -> Result<Value> {
    let asr = Speech::load(root, Provider::ZipformerVi, "vi")?;
    let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
    let mut ll = Filter::load(root, Profile::Ll)?;
    let keychron = keyboard::recording(&root.join("keychron.wav"))?;

    let mut trials = Vec::new();
    let mut bench_clip = |name: &str, audio: &[f32]| -> Result<()> {
        let raw_16k = resample(audio, RATE, SR);
        let t_raw = Instant::now();
        let raw_admits = asr.has_speech(&raw_16k)?;
        let raw_vad_ms = elapsed(t_raw);

        let t_ll_full = Instant::now();
        let ll_full_text = asr.retry_mixed(&mut ll, audio)?;
        let ll_full_retry_ms = elapsed(t_ll_full);

        let t_ll_early = Instant::now();
        let (ll_early_admit, ll_early_hops) = asr.early_stop_mixed_gate(&mut ll, audio)?;
        let ll_early_gate_ms = elapsed(t_ll_early);
        let t_ll_dec = Instant::now();
        let ll_early_text = if ll_early_admit {
            asr.recognize(&raw_16k)?
        } else {
            String::new()
        };
        let ll_early_total_ms = ll_early_gate_ms + elapsed(t_ll_dec);

        let t_dfn3 = Instant::now();
        let (dfn3_admit, dfn3_hops, dfn3_gain) =
            asr.early_stop_conditioned_gate(&mut dfn3, audio)?;
        let dfn3_gate_ms = elapsed(t_dfn3);
        let t_dfn3_dec = Instant::now();
        let dfn3_text = if dfn3_admit {
            asr.recognize(&raw_16k)?
        } else {
            String::new()
        };
        let dfn3_total_ms = dfn3_gate_ms + elapsed(t_dfn3_dec);

        trials.push(json!({
            "name": name,
            "seconds": audio.len() as f64 / RATE as f64,
            "total_hops_ll": audio.len().div_ceil(HOP) + ll.delay() / HOP,
            "total_hops_dfn3": audio.len().div_ceil(HOP) + dfn3.delay() / HOP,
            "raw_admits": raw_admits,
            "raw_vad_ms": raw_vad_ms,
            "ll_full_retry_ms": ll_full_retry_ms,
            "ll_full_words": ll_full_text.split_whitespace().count(),
            "ll_early_admit": ll_early_admit,
            "ll_early_hops": ll_early_hops,
            "ll_early_gate_ms": ll_early_gate_ms,
            "ll_early_total_ms": ll_early_total_ms,
            "ll_early_words": ll_early_text.split_whitespace().count(),
            "dfn3_agc_admit": dfn3_admit,
            "dfn3_agc_gain": dfn3_gain,
            "dfn3_agc_hops": dfn3_hops,
            "dfn3_agc_gate_ms": dfn3_gate_ms,
            "dfn3_agc_total_ms": dfn3_total_ms,
            "dfn3_agc_words": dfn3_text.split_whitespace().count(),
            "speedup_dfn3_vs_ll_full": ll_full_retry_ms / dfn3_total_ms,
            "speedup_ll_early_vs_ll_full": ll_full_retry_ms / ll_early_total_ms,
        }));
        Ok(())
    };

    // 1. Exact ID 1663 (14.28s) from bench/preview-smoke.json (speech+typing and typing-only)
    // Index of 1663 in sorted 298 FLEURS test IDs = 3 (verify dynamically from assets/fleurs-vi)
    let mut test_ids = Vec::new();
    for e in std::fs::read_dir(root.join("fleurs-vi"))? {
        if let Some(s) = e?.file_name().to_str().and_then(|n| n.strip_suffix(".wav")) {
            test_ids.push(s.parse::<usize>()?);
        }
    }
    test_ids.sort_unstable();
    let idx_1663 = test_ids
        .iter()
        .position(|&x| x == 1663)
        .context("Missing FLEURS test ID 1663")?;
    let src_1663 = wav::read(&root.join("fleurs-vi").join("1663.wav"), RATE, 16)?;
    let off_1663 = idx_1663 * 47_999 % (keychron.len() - src_1663.len() + 1);
    let clip_1663 = &keychron[off_1663..off_1663 + src_1663.len()];
    let (mix_1663, g_1663, s_1663) = keyboard::mix_with_gains(&src_1663, clip_1663, 0)?;
    let neg_1663: Vec<f32> = clip_1663.iter().map(|s| s * g_1663 * s_1663).collect();
    bench_clip("fleurs_1663_14s_speech_typing", &mix_1663)?;
    bench_clip("fleurs_1663_14s_typing_only", &neg_1663)?;

    // 2. First 5 quiet (-50 dBFS) VIVOS transient 0 dB utterances rejected by raw R
    let vivos = select_vivos_190(root)?;
    let mut found = 0usize;
    for (idx, item) in vivos.iter().enumerate() {
        if found >= 5 {
            break;
        }
        let src48 = resample(&wav::read(&item.path, SR, 16)?, SR, RATE);
        let quiet = scale_to_dbfs(&src48, -50.0)?;
        let n = &transient[idx % transient.len()];
        let off = (idx * 19_997) % n.samples.len();
        let tiled = active_tiled_noise(&n.samples, quiet.len(), off)?;
        let mix = keyboard::mix(&quiet, &tiled, 0)?;
        if !asr.has_speech(&resample(&mix, RATE, SR))? {
            bench_clip(&format!("vivos_quiet_{}", item.id), &mix)?;
            found += 1;
        }
    }
    Ok(json!({
        "mode": "single_process_solo",
        "peak_mib": peak_mib()?,
        "trials": trials,
    }))
}

pub fn run(root: &Path, workers: usize, latency_only: bool) -> Result<Value> {
    ensure!((1..=8).contains(&workers), "Workers must be in 1..=8");
    let manifest: Manifest = serde_json::from_str(&std::fs::read_to_string(
        root.join("phase10-manifest.json"),
    )?)?;
    let mut all_noises = Vec::with_capacity(manifest.esc50_selected.len());
    for entry in &manifest.esc50_selected {
        let samples = wav::read(&root.join("esc50").join(&entry.filename), RATE, 10)?;
        ensure!(samples.len() == entry.samples_48k, "ESC-50 length mismatch");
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
    if latency_only {
        return run_latency_smoke(root, &transient);
    }

    let items = select_vivos_190(root)?;
    let t_start = Instant::now();
    let (mut cases, mut thermal, mut standalone) =
        std::thread::scope(|s| -> Result<(Vec<Value>, Vec<Value>, Vec<Value>)> {
            let jobs: Vec<_> = (0..workers)
                .map(|w| {
                    let items = &items;
                    let tr = &transient;
                    let st = &stationary;
                    s.spawn(move || vivos_shard(root, items, tr, st, w, workers))
                })
                .collect();
            let mut rows = Vec::with_capacity(items.len());
            for j in jobs {
                rows.extend(j.join().expect("phase11 worker panic")?);
            }
            let thermal_job = s.spawn(|| -> Result<Vec<Value>> {
                let asr = Speech::load(root, Provider::ZipformerVi, "vi")?;
                let vad_low = VadGate::load(root, 0.25)?;
                let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
                let mut ll = Filter::load(root, Profile::Ll)?;
                let mut out = Vec::with_capacity(20);
                for k in 0..20u32 {
                    let clip = thermal_silence(180_012 + k);
                    let res = eval_quiet_condition(&clip, &asr, &vad_low, &mut dfn3, &mut ll)?;
                    out.push(json!({"index": k, "seed": 180_012 + k, "result": res}));
                }
                Ok(out)
            });
            let sa_jobs: Vec<_> = (0..workers)
                .map(|w| {
                    let noises = &all_noises;
                    s.spawn(move || -> Result<Vec<Value>> {
                        let asr = Speech::load(root, Provider::ZipformerVi, "vi")?;
                        let vad_low = VadGate::load(root, 0.25)?;
                        let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
                        let mut ll = Filter::load(root, Profile::Ll)?;
                        let mut out = Vec::new();
                        for idx in (w..noises.len()).step_by(workers) {
                            let item = &noises[idx];
                            let norm = normalize_noise_clip(&item.samples)?;
                            let res =
                                eval_quiet_condition(&norm, &asr, &vad_low, &mut dfn3, &mut ll)?;
                            out.push(json!({
                                "index": idx,
                                "family": item.meta.family,
                                "category": item.meta.category,
                                "filename": item.meta.filename,
                                "result": res,
                            }));
                        }
                        Ok(out)
                    })
                })
                .collect();
            let t_rows = thermal_job.join().expect("thermal worker panic")?;
            let mut s_rows = Vec::with_capacity(all_noises.len());
            for j in sa_jobs {
                s_rows.extend(j.join().expect("standalone worker panic")?);
            }
            Ok((rows, t_rows, s_rows))
        })?;
    cases.sort_by_key(|r| r["index"].as_u64());
    thermal.sort_by_key(|r| r["index"].as_u64());
    standalone.sort_by_key(|r| r["index"].as_u64());
    Ok(json!({
        "phase": 11,
        "provider": "ZipformerVi",
        "workers": workers,
        "elapsed_ms": elapsed(t_start),
        "peak_mib": peak_mib()?,
        "vivos_count": cases.len(),
        "thermal_count": thermal.len(),
        "standalone_count": standalone.len(),
        "cases": cases,
        "thermal_controls": thermal,
        "standalone_controls": standalone,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_tiled_noise_skips_silent_windows_and_rejects_all_zero() {
        let mut noise = vec![0.0f32; RATE * 2];
        noise[RATE..RATE + 480].fill(0.25);
        let tiled = active_tiled_noise(&noise, RATE / 2, 0).expect("finds active window");
        let energy: f64 = tiled.iter().map(|&s| f64::from(s).powi(2)).sum();
        assert!(energy > 1e-10);
        assert!(active_tiled_noise(&vec![0.0f32; RATE], RATE / 2, 0).is_err());
    }

    #[test]
    fn thermal_silence_stays_below_floor_guard() {
        let clip = thermal_silence(180_012);
        assert_eq!(clip.len(), RATE * 5);
        assert!(audio_core::gate_gain(&clip).is_none());
    }
}
