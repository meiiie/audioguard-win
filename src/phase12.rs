//! Blinded Phase 12 SOTA 2026 verification: TEN VAD and Moonshine-v2-Base-Vi
//! on the exact frozen unseen splits from Phases 10 and 11. Never reads any reference text.
use crate::{
    eval::peak_mib,
    filter::{Filter, Profile, blend},
    keyboard,
    phase10::{normalize_noise_clip, tile_noise},
    phase11::{active_tiled_noise, scale_to_dbfs, select_vivos_190, thermal_silence},
    speech::{Provider, SR, Speech, VadGate},
    wav,
};
use anyhow::{Context, Result, ensure};
use audio_core::{HOP, RATE, gate_gain, pcm, resample};
use clap::ValueEnum;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{path::Path, time::Instant};

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Mode {
    TenFleurs,
    TenVivos,
    MoonshineFleurs,
    Latency,
}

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

struct DatasetAssets {
    prompts: Vec<PromptEntry>,
    all_noises: Vec<LoadedNoise>,
    transient: Vec<LoadedNoise>,
    stationary: Vec<LoadedNoise>,
}

fn elapsed(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn rms_dbfs(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return -120.0;
    }
    let ms = samples.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / samples.len() as f64;
    if ms <= 1e-24 {
        -120.0
    } else {
        10.0 * ms.log10()
    }
}

fn load_manifest_and_noises(root: &Path) -> Result<DatasetAssets> {
    let manifest: Manifest = serde_json::from_str(&std::fs::read_to_string(
        root.join("phase10-manifest.json"),
    )?)?;
    let mut all = Vec::with_capacity(manifest.esc50_selected.len());
    for entry in &manifest.esc50_selected {
        let samples = wav::read(&root.join("esc50").join(&entry.filename), RATE, 10)?;
        ensure!(samples.len() == entry.samples_48k, "ESC-50 length mismatch");
        all.push(LoadedNoise {
            meta: entry.clone(),
            samples,
        });
    }
    let pick = |fam: &str| -> Vec<LoadedNoise> {
        all.iter()
            .filter(|n| n.meta.family == fam)
            .map(|n| LoadedNoise {
                meta: n.meta.clone(),
                samples: n.samples.clone(),
            })
            .collect()
    };
    let transient = pick("transient");
    let stationary = pick("stationary");
    Ok(DatasetAssets {
        prompts: manifest.validation_selected,
        all_noises: all,
        transient,
        stationary,
    })
}

#[allow(clippy::too_many_arguments)]
fn eval_ten_clip(
    audio_48k: &[f32],
    asr: &Speech,
    ten: &VadGate,
    ten_low: &VadGate,
    dfn3: &mut Filter,
) -> Result<Value> {
    let raw_16k = resample(audio_48k, RATE, SR);
    let t_s = Instant::now();
    let s_raw = asr.has_speech(&raw_16k)?;
    let s_raw_ms = elapsed(t_s);
    let t_t = Instant::now();
    let t_raw = ten.has_speech(&raw_16k)?;
    let t_raw_ms = elapsed(t_t);
    let t_low = ten_low.has_speech(&raw_16k)?;
    let raw_text = asr.recognize(&raw_16k)?;

    let (t_dfn3_admit, _) = ten.early_stop_mixed_gate(dfn3, audio_48k)?;
    let t_sa = Instant::now();
    let (s_dfn3_agc_admit, s_dfn3_agc_hops, g_opt) =
        asr.early_stop_conditioned_gate(dfn3, audio_48k)?;
    let s_dfn3_agc_ms = elapsed(t_sa);

    let t_ta = Instant::now();
    let (t_dfn3_agc_admit, t_dfn3_agc_hops, g_ten) =
        ten.early_stop_conditioned_gate(dfn3, audio_48k)?;
    let t_dfn3_agc_ms = elapsed(t_ta);
    ensure!((g_opt - g_ten).abs() < 1e-6, "Gate gain divergence");

    let (s_agc, t_agc, t_dfn3_agc_full) = if let Some(g) = gate_gain(audio_48k) {
        let scaled: Vec<f32> = audio_48k.iter().map(|&s| pcm(s * g)).collect();
        let scaled_16k = resample(&scaled, RATE, SR);
        let sa = asr.has_speech(&scaled_16k)?;
        let ta = ten.has_speech(&scaled_16k)?;
        dfn3.reset()?;
        let (full_wet, _) = dfn3.enhance(&scaled)?;
        let full_mix_16k = resample(&blend(&scaled, &full_wet), RATE, SR);
        let tf = ten.has_speech(&full_mix_16k)?;
        (sa, ta, tf)
    } else {
        (false, false, false)
    };

    Ok(json!({
        "rms_dbfs": rms_dbfs(audio_48k),
        "gate_gain": g_ten,
        "total_hops_dfn3": audio_48k.len().div_ceil(HOP) + dfn3.delay() / HOP,
        "s_raw": s_raw,
        "s_raw_ms": s_raw_ms,
        "s_agc": s_agc,
        "s_dfn3_agc_admit": s_dfn3_agc_admit,
        "s_dfn3_agc_hops": s_dfn3_agc_hops,
        "s_dfn3_agc_ms": s_dfn3_agc_ms,
        "t_raw": t_raw,
        "t_raw_ms": t_raw_ms,
        "t_low": t_low,
        "t_agc": t_agc,
        "t_dfn3_admit": t_dfn3_admit,
        "t_dfn3_agc_admit": t_dfn3_agc_admit,
        "t_dfn3_agc_hops": t_dfn3_agc_hops,
        "t_dfn3_agc_ms": t_dfn3_agc_ms,
        "t_dfn3_agc_full": t_dfn3_agc_full,
        "t_early_exact_match": t_dfn3_agc_admit == t_dfn3_agc_full,
        "raw_text": raw_text,
    }))
}

#[allow(clippy::too_many_arguments)]
fn eval_moonshine_clip(
    audio_48k: &[f32],
    asr: &Speech,
    s_low_vad: &VadGate,
    ten: &VadGate,
    ten_low: &VadGate,
    dfn3: &mut Filter,
    ll: &mut Filter,
) -> Result<Value> {
    let raw_16k = resample(audio_48k, RATE, SR);
    let s_raw = asr.has_speech(&raw_16k)?;
    let s_low = s_low_vad.has_speech(&raw_16k)?;
    let t_raw = ten.has_speech(&raw_16k)?;
    let t_low = ten_low.has_speech(&raw_16k)?;

    let t_asr = Instant::now();
    let raw_text = asr.recognize(&raw_16k)?;
    let asr_raw_ms = elapsed(t_asr);

    let (s_agc, t_agc, s_dfn3_agc_admit, t_dfn3_agc_admit, mix_text, asr_mix_ms) =
        if let Some(g) = gate_gain(audio_48k) {
            let scaled: Vec<f32> = audio_48k.iter().map(|&s| pcm(s * g)).collect();
            let scaled_16k = resample(&scaled, RATE, SR);
            let sa = asr.has_speech(&scaled_16k)?;
            let ta = ten.has_speech(&scaled_16k)?;
            dfn3.reset()?;
            let (full_wet, _) = dfn3.enhance(&scaled)?;
            let mix_scaled = blend(&scaled, &full_wet);
            let mix_scaled_16k = resample(&mix_scaled, RATE, SR);
            let s_m = asr.has_speech(&mix_scaled_16k)?;
            let t_m = ten.has_speech(&mix_scaled_16k)?;
            let inv = 1.0 / g;
            let mix_unscaled_16k: Vec<f32> = mix_scaled_16k.iter().map(|&s| s * inv).collect();
            let t_m_asr = Instant::now();
            let mt = asr.recognize(&mix_unscaled_16k)?;
            (sa, ta, s_m, t_m, mt, elapsed(t_m_asr))
        } else {
            (false, false, false, false, String::new(), 0.0)
        };

    let s_cross_ll = if s_raw {
        true
    } else {
        asr.early_stop_mixed_gate(ll, audio_48k)?.0
    };

    Ok(json!({
        "rms_dbfs": rms_dbfs(audio_48k),
        "s_raw": s_raw,
        "s_low": s_low,
        "s_agc": s_agc,
        "s_dfn3_agc_admit": s_dfn3_agc_admit,
        "s_cross_dfn3_agc": s_raw || s_dfn3_agc_admit,
        "s_cross_ll": s_cross_ll,
        "t_raw": t_raw,
        "t_low": t_low,
        "t_agc": t_agc,
        "t_dfn3_agc_admit": t_dfn3_agc_admit,
        "t_cross_dfn3_agc": t_raw || t_dfn3_agc_admit,
        "raw_text": raw_text,
        "mix_text": mix_text,
        "asr_raw_ms": asr_raw_ms,
        "asr_mix_ms": asr_mix_ms,
    }))
}

fn run_ten_fleurs(root: &Path, workers: usize) -> Result<Value> {
    let DatasetAssets {
        prompts,
        all_noises,
        transient,
        stationary,
    } = load_manifest_and_noises(root)?;
    let t_start = Instant::now();
    let (mut cases, mut standalone) = std::thread::scope(
        |s| -> Result<(Vec<Value>, Vec<Value>)> {
            let p_jobs: Vec<_> = (0..workers)
                .map(|w| {
                    let prompts = &prompts;
                    let tr = &transient;
                    let st = &stationary;
                    s.spawn(move || -> Result<Vec<Value>> {
                        let asr = Speech::load(root, Provider::ZipformerVi, "vi")?;
                        let ten = VadGate::load_ten(root, 0.5)?;
                        let ten_low = VadGate::load_ten(root, 0.25)?;
                        let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
                        let mut out = Vec::new();
                        for idx in (w..prompts.len()).step_by(workers) {
                            let p = &prompts[idx];
                            let src = wav::read(
                                &root.join("fleurs-vi-val").join(format!("{}.wav", p.id)),
                                RATE,
                                16,
                            )?;
                            ensure!(src.len() == p.num_samples * 3, "FLEURS length mismatch");
                            let tr_n = &tr[idx % tr.len()];
                            let tr_tiled = tile_noise(
                                &tr_n.samples,
                                src.len(),
                                (idx * 19_997) % tr_n.samples.len(),
                            )?;
                            let (tr_0db, _, _) = keyboard::mix_with_gains(&src, &tr_tiled, 0)?;
                            let tr_5db = keyboard::mix(&src, &tr_tiled, 5)?;
                            let st_n = &st[idx % st.len()];
                            let st_tiled = tile_noise(
                                &st_n.samples,
                                src.len(),
                                (idx * 19_997) % st_n.samples.len(),
                            )?;
                            let (st_0db, _, _) = keyboard::mix_with_gains(&src, &st_tiled, 0)?;
                            out.push(json!({
                                "id": p.id,
                                "index": idx,
                                "transient_category": tr_n.meta.category,
                                "stationary_category": st_n.meta.category,
                                "clean": eval_ten_clip(&src, &asr, &ten, &ten_low, &mut dfn3)?,
                                "transient_5db": eval_ten_clip(&tr_5db, &asr, &ten, &ten_low, &mut dfn3)?,
                                "transient_0db": eval_ten_clip(&tr_0db, &asr, &ten, &ten_low, &mut dfn3)?,
                                "stationary_0db": eval_ten_clip(&st_0db, &asr, &ten, &ten_low, &mut dfn3)?,
                            }));
                        }
                        Ok(out)
                    })
                })
                .collect();
            let s_jobs: Vec<_> = (0..workers)
                .map(|w| {
                    let noises = &all_noises;
                    s.spawn(move || -> Result<Vec<Value>> {
                        let asr = Speech::load(root, Provider::ZipformerVi, "vi")?;
                        let ten = VadGate::load_ten(root, 0.5)?;
                        let ten_low = VadGate::load_ten(root, 0.25)?;
                        let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
                        let mut out = Vec::new();
                        for idx in (w..noises.len()).step_by(workers) {
                            let item = &noises[idx];
                            let norm = normalize_noise_clip(&item.samples)?;
                            out.push(json!({
                                "index": idx,
                                "family": item.meta.family,
                                "category": item.meta.category,
                                "filename": item.meta.filename,
                                "result": eval_ten_clip(&norm, &asr, &ten, &ten_low, &mut dfn3)?,
                            }));
                        }
                        Ok(out)
                    })
                })
                .collect();
            let mut rows = Vec::with_capacity(prompts.len());
            for j in p_jobs {
                rows.extend(j.join().expect("ten-fleurs worker panic")?);
            }
            let mut s_rows = Vec::with_capacity(all_noises.len());
            for j in s_jobs {
                s_rows.extend(j.join().expect("ten-fleurs standalone panic")?);
            }
            Ok((rows, s_rows))
        },
    )?;
    cases.sort_by_key(|r| r["index"].as_u64());
    standalone.sort_by_key(|r| r["index"].as_u64());
    Ok(json!({
        "phase": 12,
        "mode": "ten_fleurs",
        "provider": "ZipformerVi",
        "workers": workers,
        "elapsed_ms": elapsed(t_start),
        "peak_mib": peak_mib()?,
        "cases": cases,
        "standalone_controls": standalone,
    }))
}

fn run_ten_vivos(root: &Path, workers: usize) -> Result<Value> {
    let DatasetAssets {
        transient,
        stationary,
        ..
    } = load_manifest_and_noises(root)?;
    let items = select_vivos_190(root)?;
    let t_start = Instant::now();
    let (mut cases, mut thermal) = std::thread::scope(|s| -> Result<(Vec<Value>, Vec<Value>)> {
        let jobs: Vec<_> = (0..workers)
            .map(|w| {
                let items = &items;
                let tr = &transient;
                let st = &stationary;
                s.spawn(move || -> Result<Vec<Value>> {
                    let asr = Speech::load(root, Provider::ZipformerVi, "vi")?;
                    let ten = VadGate::load_ten(root, 0.5)?;
                    let ten_low = VadGate::load_ten(root, 0.25)?;
                    let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
                    let mut out = Vec::new();
                    for idx in (w..items.len()).step_by(workers) {
                        let item = &items[idx];
                        let src48 = resample(&wav::read(&item.path, SR, 16)?, SR, RATE);
                        let quiet = scale_to_dbfs(&src48, -50.0)?;
                        let tr_n = &tr[idx % tr.len()];
                        let tr_tiled = active_tiled_noise(
                            &tr_n.samples,
                            quiet.len(),
                            (idx * 19_997) % tr_n.samples.len(),
                        )?;
                        let (tr_0db, tr_g, tr_s) = keyboard::mix_with_gains(&quiet, &tr_tiled, 0)?;
                        let st_n = &st[idx % st.len()];
                        let st_tiled = active_tiled_noise(
                            &st_n.samples,
                            quiet.len(),
                            (idx * 19_997) % st_n.samples.len(),
                        )?;
                        let (st_0db, st_g, st_s) = keyboard::mix_with_gains(&quiet, &st_tiled, 0)?;
                        let matched_family = if idx % 2 == 0 {
                            "transient"
                        } else {
                            "stationary"
                        };
                        let matched_noise: Vec<f32> = if idx % 2 == 0 {
                            tr_tiled.iter().map(|s| s * tr_g * tr_s).collect()
                        } else {
                            st_tiled.iter().map(|s| s * st_g * st_s).collect()
                        };
                        out.push(json!({
                            "index": idx,
                            "id": item.id,
                            "speaker": item.speaker,
                            "matched_noise_family": matched_family,
                            "clean_quiet": eval_ten_clip(&quiet, &asr, &ten, &ten_low, &mut dfn3)?,
                            "transient_0db_quiet": eval_ten_clip(&tr_0db, &asr, &ten, &ten_low, &mut dfn3)?,
                            "stationary_0db_quiet": eval_ten_clip(&st_0db, &asr, &ten, &ten_low, &mut dfn3)?,
                            "matched_quiet_noise": eval_ten_clip(&matched_noise, &asr, &ten, &ten_low, &mut dfn3)?,
                        }));
                    }
                    Ok(out)
                })
            })
            .collect();
        let thermal_job = s.spawn(|| -> Result<Vec<Value>> {
            let asr = Speech::load(root, Provider::ZipformerVi, "vi")?;
            let ten = VadGate::load_ten(root, 0.5)?;
            let ten_low = VadGate::load_ten(root, 0.25)?;
            let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
            let mut out = Vec::with_capacity(20);
            for k in 0..20u32 {
                let clip = thermal_silence(180_012 + k);
                out.push(json!({
                    "index": k,
                    "seed": 180_012 + k,
                    "result": eval_ten_clip(&clip, &asr, &ten, &ten_low, &mut dfn3)?,
                }));
            }
            Ok(out)
        });
        let mut rows = Vec::with_capacity(items.len());
        for j in jobs {
            rows.extend(j.join().expect("ten-vivos worker panic")?);
        }
        let t_rows = thermal_job.join().expect("ten-vivos thermal panic")?;
        Ok((rows, t_rows))
    })?;
    cases.sort_by_key(|r| r["index"].as_u64());
    thermal.sort_by_key(|r| r["index"].as_u64());
    Ok(json!({
        "phase": 12,
        "mode": "ten_vivos",
        "provider": "ZipformerVi",
        "workers": workers,
        "elapsed_ms": elapsed(t_start),
        "peak_mib": peak_mib()?,
        "cases": cases,
        "thermal_controls": thermal,
    }))
}

fn run_moonshine_fleurs(root: &Path, workers: usize) -> Result<Value> {
    let DatasetAssets {
        prompts,
        all_noises,
        transient,
        stationary,
    } = load_manifest_and_noises(root)?;
    let t_start = Instant::now();
    let (mut cases, mut standalone) = std::thread::scope(
        |s| -> Result<(Vec<Value>, Vec<Value>)> {
            let p_jobs: Vec<_> = (0..workers)
                .map(|w| {
                    let prompts = &prompts;
                    let tr = &transient;
                    let st = &stationary;
                    s.spawn(move || -> Result<Vec<Value>> {
                        let asr = Speech::load(root, Provider::MoonshineVi, "vi")?;
                        let s_low = VadGate::load(root, 0.25)?;
                        let ten = VadGate::load_ten(root, 0.5)?;
                        let ten_low = VadGate::load_ten(root, 0.25)?;
                        let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
                        let mut ll = Filter::load(root, Profile::Ll)?;
                        let mut out = Vec::new();
                        for idx in (w..prompts.len()).step_by(workers) {
                            let p = &prompts[idx];
                            let src = wav::read(
                                &root.join("fleurs-vi-val").join(format!("{}.wav", p.id)),
                                RATE,
                                16,
                            )?;
                            ensure!(src.len() == p.num_samples * 3, "FLEURS length mismatch");
                            let tr_n = &tr[idx % tr.len()];
                            let tr_tiled = tile_noise(
                                &tr_n.samples,
                                src.len(),
                                (idx * 19_997) % tr_n.samples.len(),
                            )?;
                            let (tr_0db, _, _) = keyboard::mix_with_gains(&src, &tr_tiled, 0)?;
                            let tr_5db = keyboard::mix(&src, &tr_tiled, 5)?;
                            let st_n = &st[idx % st.len()];
                            let st_tiled = tile_noise(
                                &st_n.samples,
                                src.len(),
                                (idx * 19_997) % st_n.samples.len(),
                            )?;
                            let (st_0db, _, _) = keyboard::mix_with_gains(&src, &st_tiled, 0)?;
                            out.push(json!({
                                "id": p.id,
                                "index": idx,
                                "transient_category": tr_n.meta.category,
                                "stationary_category": st_n.meta.category,
                                "clean": eval_moonshine_clip(&src, &asr, &s_low, &ten, &ten_low, &mut dfn3, &mut ll)?,
                                "transient_5db": eval_moonshine_clip(&tr_5db, &asr, &s_low, &ten, &ten_low, &mut dfn3, &mut ll)?,
                                "transient_0db": eval_moonshine_clip(&tr_0db, &asr, &s_low, &ten, &ten_low, &mut dfn3, &mut ll)?,
                                "stationary_0db": eval_moonshine_clip(&st_0db, &asr, &s_low, &ten, &ten_low, &mut dfn3, &mut ll)?,
                            }));
                        }
                        Ok(out)
                    })
                })
                .collect();
            let s_jobs: Vec<_> = (0..workers)
                .map(|w| {
                    let noises = &all_noises;
                    s.spawn(move || -> Result<Vec<Value>> {
                        let asr = Speech::load(root, Provider::MoonshineVi, "vi")?;
                        let s_low = VadGate::load(root, 0.25)?;
                        let ten = VadGate::load_ten(root, 0.5)?;
                        let ten_low = VadGate::load_ten(root, 0.25)?;
                        let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
                        let mut ll = Filter::load(root, Profile::Ll)?;
                        let mut out = Vec::new();
                        for idx in (w..noises.len()).step_by(workers) {
                            let item = &noises[idx];
                            let norm = normalize_noise_clip(&item.samples)?;
                            out.push(json!({
                                "index": idx,
                                "family": item.meta.family,
                                "category": item.meta.category,
                                "filename": item.meta.filename,
                                "result": eval_moonshine_clip(&norm, &asr, &s_low, &ten, &ten_low, &mut dfn3, &mut ll)?,
                            }));
                        }
                        Ok(out)
                    })
                })
                .collect();
            let mut rows = Vec::with_capacity(prompts.len());
            for j in p_jobs {
                rows.extend(j.join().expect("moonshine worker panic")?);
            }
            let mut s_rows = Vec::with_capacity(all_noises.len());
            for j in s_jobs {
                s_rows.extend(j.join().expect("moonshine standalone panic")?);
            }
            Ok((rows, s_rows))
        },
    )?;
    cases.sort_by_key(|r| r["index"].as_u64());
    standalone.sort_by_key(|r| r["index"].as_u64());
    Ok(json!({
        "phase": 12,
        "mode": "moonshine_fleurs",
        "provider": "MoonshineVi",
        "workers": workers,
        "elapsed_ms": elapsed(t_start),
        "peak_mib": peak_mib()?,
        "cases": cases,
        "standalone_controls": standalone,
    }))
}

fn run_latency(root: &Path) -> Result<Value> {
    let DatasetAssets { transient, .. } = load_manifest_and_noises(root)?;
    let zip = Speech::load(root, Provider::ZipformerVi, "vi")?;
    let moon = Speech::load(root, Provider::MoonshineVi, "vi")?;
    let whisp = Speech::load(root, Provider::Cpu, "vi")?;
    let ten = VadGate::load_ten(root, 0.5)?;
    let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
    let keychron = keyboard::recording(&root.join("keychron.wav"))?;

    // Warm up ONNX + tract sessions once before solo measurements.
    let warm = vec![0.0f32; SR];
    let _ = zip.recognize(&warm)?;
    let _ = moon.recognize(&warm)?;
    let _ = whisp.recognize(&warm)?;
    let _ = ten.has_speech(&warm)?;
    let _ = dfn3.enhance(&vec![0.0f32; RATE / 10])?;

    let mut trials = Vec::new();
    let mut bench_clip = |name: &str, audio: &[f32]| -> Result<()> {
        let raw16 = resample(audio, RATE, SR);
        let t_sv = Instant::now();
        let s_raw = zip.has_speech(&raw16)?;
        let s_vad_ms = elapsed(t_sv);

        let t_tv = Instant::now();
        let t_raw = ten.has_speech(&raw16)?;
        let t_vad_ms = elapsed(t_tv);

        let t_sg = Instant::now();
        let (s_g_admit, s_g_hops, g_s) = zip.early_stop_conditioned_gate(&mut dfn3, audio)?;
        let s_gate_ms = elapsed(t_sg);

        let t_tg = Instant::now();
        let (t_g_admit, t_g_hops, _) = ten.early_stop_conditioned_gate(&mut dfn3, audio)?;
        let t_gate_ms = elapsed(t_tg);

        let t_z = Instant::now();
        let z_text = zip.recognize(&raw16)?;
        let zip_ms = elapsed(t_z);

        let t_m = Instant::now();
        let m_text = moon.recognize(&raw16)?;
        let moon_ms = elapsed(t_m);

        let t_w = Instant::now();
        let w_text = whisp.recognize(&raw16)?;
        let whisp_ms = elapsed(t_w);

        trials.push(json!({
            "name": name,
            "seconds": audio.len() as f64 / RATE as f64,
            "gate_gain": g_s,
            "silero_raw_admit": s_raw,
            "silero_raw_vad_ms": s_vad_ms,
            "ten_raw_admit": t_raw,
            "ten_raw_vad_ms": t_vad_ms,
            "silero_dfn3_agc_admit": s_g_admit,
            "silero_dfn3_agc_hops": s_g_hops,
            "silero_dfn3_agc_gate_ms": s_gate_ms,
            "ten_dfn3_agc_admit": t_g_admit,
            "ten_dfn3_agc_hops": t_g_hops,
            "ten_dfn3_agc_gate_ms": t_gate_ms,
            "zipformer_ms": zip_ms,
            "zipformer_words": z_text.split_whitespace().count(),
            "moonshine_ms": moon_ms,
            "moonshine_words": m_text.split_whitespace().count(),
            "whisper_ms": whisp_ms,
            "whisper_words": w_text.split_whitespace().count(),
        }));
        Ok(())
    };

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

    let vivos = select_vivos_190(root)?;
    let mut found = 0usize;
    for (idx, item) in vivos.iter().enumerate() {
        if found >= 5 {
            break;
        }
        let src48 = resample(&wav::read(&item.path, SR, 16)?, SR, RATE);
        let quiet = scale_to_dbfs(&src48, -50.0)?;
        let n = &transient[idx % transient.len()];
        let tiled = active_tiled_noise(&n.samples, quiet.len(), (idx * 19_997) % n.samples.len())?;
        let mix = keyboard::mix(&quiet, &tiled, 0)?;
        if !zip.has_speech(&resample(&mix, RATE, SR))? {
            bench_clip(&format!("vivos_quiet_{}", item.id), &mix)?;
            found += 1;
        }
    }
    Ok(json!({
        "phase": 12,
        "mode": "single_process_solo",
        "peak_mib": peak_mib()?,
        "trials": trials,
    }))
}

pub fn run(root: &Path, mode: Mode, workers: usize) -> Result<Value> {
    ensure!((1..=8).contains(&workers), "Workers must be in 1..=8");
    match mode {
        Mode::TenFleurs => run_ten_fleurs(root, workers),
        Mode::TenVivos => run_ten_vivos(root, workers),
        Mode::MoonshineFleurs => run_moonshine_fleurs(root, workers),
        Mode::Latency => run_latency(root),
    }
}
