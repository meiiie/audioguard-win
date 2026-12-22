//! Blinded Phase 13-14 runner for Conformal Dual-View Manifold Verification (CDMV),
//! harsh acoustic stress (-5 dB, RT60=0.6s reverb, overlapping vocal distractors, 100 OOD sounds),
//! and cross-lingual English generalization (Moonshine-v2-En, SenseVoice-INT8, Whisper Tiny En).
//! Never reads any reference transcript or ground-truth text.
use crate::{
    eval::peak_mib,
    filter::{Filter, Profile, blend},
    keyboard,
    phase10::{normalize_noise_clip, tile_noise},
    phase11::{active_tiled_noise, scale_to_dbfs, select_vivos_190},
    speech::{Provider, RecognitionDetail, SR, Speech, VadGate},
    wav,
};
use anyhow::{Result, ensure};
use audio_core::{RATE, char_similarity, gate_gain, pcm, resample, reverb_room_48k, speed_perturb};
use clap::ValueEnum;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{path::Path, time::Instant};

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Mode {
    CalVi,
    EvalVi,
    VivosCdmv,
    EvalEn,
    LatencyCdmv,
}

#[derive(Deserialize)]
struct Manifest10 {
    validation_selected: Vec<Prompt10>,
    esc50_selected: Vec<NoiseEntry>,
}

#[derive(Deserialize)]
struct Prompt10 {
    id: usize,
    num_samples: usize,
}

#[derive(Deserialize)]
struct Manifest13 {
    calibration_speech_vi: Vec<CalSpeech>,
    calibration_esc50: Vec<NoiseEntry>,
    ood_esc50: Vec<NoiseEntry>,
    fleurs_en_validation: FleursEnBlock,
}

#[derive(Deserialize)]
struct CalSpeech {
    id: usize,
}

#[derive(Deserialize)]
struct FleursEnBlock {
    selected: Vec<PromptEn>,
}

#[derive(Deserialize)]
struct PromptEn {
    id: usize,
    samples_48k: usize,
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

fn rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    (samples.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / samples.len() as f64).sqrt()
}

fn load_noise_dir(root: &Path, dir: &str, entries: &[NoiseEntry]) -> Result<Vec<LoadedNoise>> {
    let mut out = Vec::with_capacity(entries.len());
    for e in entries {
        let samples = wav::read(&root.join(dir).join(&e.filename), RATE, 10)?;
        ensure!(
            samples.len() == e.samples_48k,
            "Noise length mismatch {}",
            e.filename
        );
        out.push(LoadedNoise {
            meta: e.clone(),
            samples,
        });
    }
    Ok(out)
}

fn pick_family(all: &[LoadedNoise], fam: &str) -> Vec<LoadedNoise> {
    all.iter()
        .filter(|n| n.meta.family == fam)
        .map(|n| LoadedNoise {
            meta: n.meta.clone(),
            samples: n.samples.clone(),
        })
        .collect()
}

fn detail_json(d: &RecognitionDetail, ms: f64) -> Value {
    json!({
        "text": d.text,
        "tokens": d.token_count,
        "mean_lp": d.mean_log_prob,
        "min_lp": d.min_log_prob,
        "q20_lp": d.q20_log_prob,
        "post_conf": d.mean_log_prob.map(f64::exp),
        "ms": ms,
    })
}

/// Evaluate raw decode, 1.05x speed-perturbed counterfactual view, and DFN3-AGC counterfactual view,
/// plus acoustic gate flags and suppression energy ratio.
pub(crate) fn eval_cdmv_clip(
    audio_48k: &[f32],
    asr: &Speech,
    ten: &VadGate,
    dfn3: &mut Filter,
) -> Result<Value> {
    let raw_16k = resample(audio_48k, RATE, SR);
    let s_raw = asr.has_speech(&raw_16k)?;
    let t_raw = ten.has_speech(&raw_16k)?;

    let t_r = Instant::now();
    let raw_det = asr.recognize_detail(&raw_16k)?;
    let raw_ms = elapsed(t_r);

    let sp_16k = speed_perturb(&raw_16k, 1.05);
    let t_sp = Instant::now();
    let sp_det = asr.recognize_detail(&sp_16k)?;
    let sp_ms = elapsed(t_sp);

    let (g_val, s_agc, t_agc, s_dfn3_agc, t_dfn3_agc, suppression_ratio, se_det, se_ms) =
        if let Some(g) = gate_gain(audio_48k) {
            let scaled: Vec<f32> = audio_48k.iter().map(|&s| pcm(s * g)).collect();
            let scaled_16k = resample(&scaled, RATE, SR);
            let sa = asr.has_speech(&scaled_16k)?;
            let ta = ten.has_speech(&scaled_16k)?;
            dfn3.reset()?;
            let (wet, _) = dfn3.enhance(&scaled)?;
            let rms_in = rms(&scaled);
            let rms_wet = rms(&wet);
            let ratio = if rms_in > 1e-12 {
                rms_wet / rms_in
            } else {
                0.0
            };
            let mix_scaled = blend(&scaled, &wet);
            let mix_scaled_16k = resample(&mix_scaled, RATE, SR);
            let sm = asr.has_speech(&mix_scaled_16k)?;
            let tm = ten.has_speech(&mix_scaled_16k)?;
            let inv = 1.0 / g;
            let mix_unscaled_16k: Vec<f32> = mix_scaled_16k.iter().map(|&s| s * inv).collect();
            let t_se = Instant::now();
            let sd = asr.recognize_detail(&mix_unscaled_16k)?;
            (g, sa, ta, sm, tm, ratio, sd, elapsed(t_se))
        } else {
            (
                0.0,
                false,
                false,
                false,
                false,
                0.0,
                RecognitionDetail::default(),
                0.0,
            )
        };

    let sim_sp = char_similarity(&raw_det.text, &sp_det.text);
    let sim_se = char_similarity(&raw_det.text, &se_det.text);
    let sim_sp_se = char_similarity(&sp_det.text, &se_det.text);
    let sim_dual = 0.5 * (sim_sp + sim_se);

    Ok(json!({
        "gate_gain": g_val,
        "suppression_ratio": suppression_ratio,
        "s_raw": s_raw,
        "s_agc": s_agc,
        "s_dfn3_agc": s_dfn3_agc,
        "s_cross_dfn3_agc": s_raw || s_dfn3_agc,
        "t_raw": t_raw,
        "t_agc": t_agc,
        "t_dfn3_agc": t_dfn3_agc,
        "t_cross_dfn3_agc": t_raw || t_dfn3_agc,
        "raw": detail_json(&raw_det, raw_ms),
        "sp": detail_json(&sp_det, sp_ms),
        "se": detail_json(&se_det, se_ms),
        "sim_sp": sim_sp,
        "sim_se": sim_se,
        "sim_sp_se": sim_sp_se,
        "sim_dual": sim_dual,
    }))
}

fn eval_noise_list(
    root: &Path,
    provider: Provider,
    lang: &str,
    noises: &[LoadedNoise],
    workers: usize,
) -> Result<Vec<Value>> {
    let mut rows = std::thread::scope(|s| -> Result<Vec<Value>> {
        let jobs: Vec<_> = (0..workers)
            .map(|w| {
                s.spawn(move || -> Result<Vec<Value>> {
                    let asr = Speech::load(root, provider, lang)?;
                    let ten = VadGate::load_ten(root, 0.5)?;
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
                            "result": eval_cdmv_clip(&norm, &asr, &ten, &mut dfn3)?,
                        }));
                    }
                    Ok(out)
                })
            })
            .collect();
        let mut all = Vec::with_capacity(noises.len());
        for j in jobs {
            all.extend(j.join().expect("phase13 noise worker panic")?);
        }
        Ok(all)
    })?;
    rows.sort_by_key(|r| r["index"].as_u64());
    Ok(rows)
}

fn run_cal_vi(root: &Path, provider: Provider, workers: usize) -> Result<Value> {
    let m13: Manifest13 = serde_json::from_str(&std::fs::read_to_string(
        root.join("phase13-manifest.json"),
    )?)?;
    let cal_noises = load_noise_dir(root, "esc50-cal", &m13.calibration_esc50)?;
    let tr = pick_family(&cal_noises, "transient");
    let st = pick_family(&cal_noises, "stationary");
    let t_start = Instant::now();
    let mut speech_rows = std::thread::scope(|s| -> Result<Vec<Value>> {
        let jobs: Vec<_> = (0..workers)
            .map(|w| {
                let prompts = &m13.calibration_speech_vi;
                let tr = &tr;
                let st = &st;
                s.spawn(move || -> Result<Vec<Value>> {
                    let asr = Speech::load(root, provider, "vi")?;
                    let ten = VadGate::load_ten(root, 0.5)?;
                    let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
                    let mut out = Vec::new();
                    for idx in (w..prompts.len()).step_by(workers) {
                        let p = &prompts[idx];
                        let src = wav::read(
                            &root.join("fleurs-vi").join(format!("{}.wav", p.id)),
                            RATE,
                            16,
                        )?;
                        let tn = &tr[idx % tr.len()];
                        let t_tiled = active_tiled_noise(
                            &tn.samples,
                            src.len(),
                            (idx * 19_997) % tn.samples.len(),
                        )?;
                        let tr_0 = keyboard::mix(&src, &t_tiled, 0)?;
                        let sn = &st[idx % st.len()];
                        let s_tiled = active_tiled_noise(
                            &sn.samples,
                            src.len(),
                            (idx * 19_997) % sn.samples.len(),
                        )?;
                        let st_0 = keyboard::mix(&src, &s_tiled, 0)?;
                        out.push(json!({
                            "id": p.id,
                            "index": idx,
                            "clean": eval_cdmv_clip(&src, &asr, &ten, &mut dfn3)?,
                            "transient_0db": eval_cdmv_clip(&tr_0, &asr, &ten, &mut dfn3)?,
                            "stationary_0db": eval_cdmv_clip(&st_0, &asr, &ten, &mut dfn3)?,
                        }));
                    }
                    Ok(out)
                })
            })
            .collect();
        let mut all = Vec::with_capacity(m13.calibration_speech_vi.len());
        for j in jobs {
            all.extend(j.join().expect("cal-vi worker panic")?);
        }
        Ok(all)
    })?;
    speech_rows.sort_by_key(|r| r["index"].as_u64());
    let noise_rows = eval_noise_list(root, provider, "vi", &cal_noises, workers)?;
    Ok(json!({
        "phase": 13,
        "mode": "cal_vi",
        "provider": format!("{provider:?}"),
        "workers": workers,
        "elapsed_ms": elapsed(t_start),
        "peak_mib": peak_mib()?,
        "cal_speech": speech_rows,
        "cal_esc50": noise_rows,
    }))
}

fn run_eval_vi(root: &Path, provider: Provider, workers: usize) -> Result<Value> {
    let m10: Manifest10 = serde_json::from_str(&std::fs::read_to_string(
        root.join("phase10-manifest.json"),
    )?)?;
    let m13: Manifest13 = serde_json::from_str(&std::fs::read_to_string(
        root.join("phase13-manifest.json"),
    )?)?;
    let held_noises = load_noise_dir(root, "esc50", &m10.esc50_selected)?;
    let ood_noises = load_noise_dir(root, "esc50-ood", &m13.ood_esc50)?;
    let tr = pick_family(&held_noises, "transient");
    let st = pick_family(&held_noises, "stationary");
    let voc = pick_family(&held_noises, "vocal_distractor");
    let t_start = Instant::now();
    let mut speech_rows = std::thread::scope(|s| -> Result<Vec<Value>> {
        let jobs: Vec<_> = (0..workers)
            .map(|w| {
                let prompts = &m10.validation_selected;
                let tr = &tr;
                let st = &st;
                let voc = &voc;
                s.spawn(move || -> Result<Vec<Value>> {
                    let asr = Speech::load(root, provider, "vi")?;
                    let ten = VadGate::load_ten(root, 0.5)?;
                    let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
                    let mut out = Vec::new();
                    for idx in (w..prompts.len()).step_by(workers) {
                        let p = &prompts[idx];
                        let src = wav::read(
                            &root.join("fleurs-vi-val").join(format!("{}.wav", p.id)),
                            RATE,
                            16,
                        )?;
                        ensure!(src.len() == p.num_samples * 3, "FLEURS-vi length mismatch");
                        let tn = &tr[idx % tr.len()];
                        let t_tiled =
                            tile_noise(&tn.samples, src.len(), (idx * 19_997) % tn.samples.len())?;
                        let tr_0 = keyboard::mix(&src, &t_tiled, 0)?;
                        let tr_m5 = keyboard::mix(&src, &t_tiled, -5)?;

                        let sn = &st[idx % st.len()];
                        let s_tiled =
                            tile_noise(&sn.samples, src.len(), (idx * 19_997) % sn.samples.len())?;
                        let st_0 = keyboard::mix(&src, &s_tiled, 0)?;
                        let st_m5 = keyboard::mix(&src, &s_tiled, -5)?;

                        let rev = reverb_room_48k(&src, 0.6, 0.5);
                        let rev_0 = keyboard::mix(&rev, &s_tiled, 0)?;

                        let vn = &voc[idx % voc.len()];
                        let v_tiled = active_tiled_noise(
                            &vn.samples,
                            src.len(),
                            (idx * 19_997) % vn.samples.len(),
                        )?;
                        let sv_0 = keyboard::mix(&src, &v_tiled, 0)?;

                        out.push(json!({
                            "id": p.id,
                            "index": idx,
                            "clean": eval_cdmv_clip(&src, &asr, &ten, &mut dfn3)?,
                            "transient_0db": eval_cdmv_clip(&tr_0, &asr, &ten, &mut dfn3)?,
                            "stationary_0db": eval_cdmv_clip(&st_0, &asr, &ten, &mut dfn3)?,
                            "transient_m5db": eval_cdmv_clip(&tr_m5, &asr, &ten, &mut dfn3)?,
                            "stationary_m5db": eval_cdmv_clip(&st_m5, &asr, &ten, &mut dfn3)?,
                            "reverb_0db": eval_cdmv_clip(&rev_0, &asr, &ten, &mut dfn3)?,
                            "speech_vocal_0db": eval_cdmv_clip(&sv_0, &asr, &ten, &mut dfn3)?,
                        }));
                    }
                    Ok(out)
                })
            })
            .collect();
        let mut all = Vec::with_capacity(m10.validation_selected.len());
        for j in jobs {
            all.extend(j.join().expect("eval-vi worker panic")?);
        }
        Ok(all)
    })?;
    speech_rows.sort_by_key(|r| r["index"].as_u64());
    let held_sa = eval_noise_list(root, provider, "vi", &held_noises, workers)?;
    let ood_sa = eval_noise_list(root, provider, "vi", &ood_noises, workers)?;
    Ok(json!({
        "phase": 13,
        "mode": "eval_vi",
        "provider": format!("{provider:?}"),
        "workers": workers,
        "elapsed_ms": elapsed(t_start),
        "peak_mib": peak_mib()?,
        "cases": speech_rows,
        "held_esc50": held_sa,
        "ood_esc50": ood_sa,
    }))
}

fn run_vivos_cdmv(root: &Path, workers: usize) -> Result<Value> {
    let m10: Manifest10 = serde_json::from_str(&std::fs::read_to_string(
        root.join("phase10-manifest.json"),
    )?)?;
    let held_noises = load_noise_dir(root, "esc50", &m10.esc50_selected)?;
    let tr = pick_family(&held_noises, "transient");
    let st = pick_family(&held_noises, "stationary");
    let items = select_vivos_190(root)?;
    let t_start = Instant::now();
    let mut rows = std::thread::scope(|s| -> Result<Vec<Value>> {
        let jobs: Vec<_> = (0..workers)
            .map(|w| {
                let items = &items;
                let tr = &tr;
                let st = &st;
                s.spawn(move || -> Result<Vec<Value>> {
                    let asr = Speech::load(root, Provider::ZipformerVi, "vi")?;
                    let ten = VadGate::load_ten(root, 0.5)?;
                    let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
                    let mut out = Vec::new();
                    for idx in (w..items.len()).step_by(workers) {
                        let item = &items[idx];
                        let src48 = resample(&wav::read(&item.path, SR, 16)?, SR, RATE);
                        let quiet = scale_to_dbfs(&src48, -50.0)?;
                        let tn = &tr[idx % tr.len()];
                        let t_tiled = active_tiled_noise(
                            &tn.samples,
                            quiet.len(),
                            (idx * 19_997) % tn.samples.len(),
                        )?;
                        let (tr_0, tg, ts) = keyboard::mix_with_gains(&quiet, &t_tiled, 0)?;
                        let sn = &st[idx % st.len()];
                        let s_tiled = active_tiled_noise(
                            &sn.samples,
                            quiet.len(),
                            (idx * 19_997) % sn.samples.len(),
                        )?;
                        let (st_0, sg, ss) = keyboard::mix_with_gains(&quiet, &s_tiled, 0)?;
                        let mq_fam = if idx % 2 == 0 {
                            "transient"
                        } else {
                            "stationary"
                        };
                        let mq: Vec<f32> = if idx % 2 == 0 {
                            t_tiled.iter().map(|v| v * tg * ts).collect()
                        } else {
                            s_tiled.iter().map(|v| v * sg * ss).collect()
                        };
                        out.push(json!({
                            "index": idx,
                            "id": item.id,
                            "speaker": item.speaker,
                            "matched_noise_family": mq_fam,
                            "transient_0db_quiet": eval_cdmv_clip(&tr_0, &asr, &ten, &mut dfn3)?,
                            "stationary_0db_quiet": eval_cdmv_clip(&st_0, &asr, &ten, &mut dfn3)?,
                            "matched_quiet_noise": eval_cdmv_clip(&mq, &asr, &ten, &mut dfn3)?,
                        }));
                    }
                    Ok(out)
                })
            })
            .collect();
        let mut all = Vec::with_capacity(items.len());
        for j in jobs {
            all.extend(j.join().expect("vivos-cdmv worker panic")?);
        }
        Ok(all)
    })?;
    rows.sort_by_key(|r| r["index"].as_u64());
    Ok(json!({
        "phase": 13,
        "mode": "vivos_cdmv",
        "provider": "ZipformerVi",
        "workers": workers,
        "elapsed_ms": elapsed(t_start),
        "peak_mib": peak_mib()?,
        "cases": rows,
    }))
}

fn run_eval_en(root: &Path, provider: Provider, workers: usize) -> Result<Value> {
    let m10: Manifest10 = serde_json::from_str(&std::fs::read_to_string(
        root.join("phase10-manifest.json"),
    )?)?;
    let m13: Manifest13 = serde_json::from_str(&std::fs::read_to_string(
        root.join("phase13-manifest.json"),
    )?)?;
    let cal_noises = load_noise_dir(root, "esc50-cal", &m13.calibration_esc50)?;
    let held_noises = load_noise_dir(root, "esc50", &m10.esc50_selected)?;
    let ood_noises = load_noise_dir(root, "esc50-ood", &m13.ood_esc50)?;
    let tr = pick_family(&held_noises, "transient");
    let st = pick_family(&held_noises, "stationary");
    let t_start = Instant::now();
    let cal_sa = eval_noise_list(root, provider, "en", &cal_noises, workers)?;
    let mut speech_rows = std::thread::scope(|s| -> Result<Vec<Value>> {
        let jobs: Vec<_> = (0..workers)
            .map(|w| {
                let prompts = &m13.fleurs_en_validation.selected;
                let tr = &tr;
                let st = &st;
                s.spawn(move || -> Result<Vec<Value>> {
                    let asr = Speech::load(root, provider, "en")?;
                    let ten = VadGate::load_ten(root, 0.5)?;
                    let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
                    let mut out = Vec::new();
                    for idx in (w..prompts.len()).step_by(workers) {
                        let p = &prompts[idx];
                        let src = wav::read(
                            &root.join("fleurs-en-val").join(format!("{}.wav", p.id)),
                            RATE,
                            16,
                        )?;
                        ensure!(src.len() == p.samples_48k, "FLEURS-en length mismatch");
                        let tn = &tr[idx % tr.len()];
                        let t_tiled = active_tiled_noise(
                            &tn.samples,
                            src.len(),
                            (idx * 19_997) % tn.samples.len(),
                        )?;
                        let tr_0 = keyboard::mix(&src, &t_tiled, 0)?;

                        let sn = &st[idx % st.len()];
                        let s_tiled = active_tiled_noise(
                            &sn.samples,
                            src.len(),
                            (idx * 19_997) % sn.samples.len(),
                        )?;
                        let st_0 = keyboard::mix(&src, &s_tiled, 0)?;
                        let st_m5 = keyboard::mix(&src, &s_tiled, -5)?;

                        let rev = reverb_room_48k(&src, 0.6, 0.5);
                        let rev_0 = keyboard::mix(&rev, &s_tiled, 0)?;

                        out.push(json!({
                            "id": p.id,
                            "index": idx,
                            "clean": eval_cdmv_clip(&src, &asr, &ten, &mut dfn3)?,
                            "transient_0db": eval_cdmv_clip(&tr_0, &asr, &ten, &mut dfn3)?,
                            "stationary_0db": eval_cdmv_clip(&st_0, &asr, &ten, &mut dfn3)?,
                            "stationary_m5db": eval_cdmv_clip(&st_m5, &asr, &ten, &mut dfn3)?,
                            "reverb_0db": eval_cdmv_clip(&rev_0, &asr, &ten, &mut dfn3)?,
                        }));
                    }
                    Ok(out)
                })
            })
            .collect();
        let mut all = Vec::with_capacity(m13.fleurs_en_validation.selected.len());
        for j in jobs {
            all.extend(j.join().expect("eval-en worker panic")?);
        }
        Ok(all)
    })?;
    speech_rows.sort_by_key(|r| r["index"].as_u64());
    let held_sa = eval_noise_list(root, provider, "en", &held_noises, workers)?;
    let ood_sa = eval_noise_list(root, provider, "en", &ood_noises, workers)?;
    Ok(json!({
        "phase": 14,
        "mode": "eval_en",
        "provider": format!("{provider:?}"),
        "workers": workers,
        "elapsed_ms": elapsed(t_start),
        "peak_mib": peak_mib()?,
        "cal_esc50": cal_sa,
        "cases": speech_rows,
        "held_esc50": held_sa,
        "ood_esc50": ood_sa,
    }))
}

fn run_latency_cdmv(root: &Path) -> Result<Value> {
    let m10: Manifest10 = serde_json::from_str(&std::fs::read_to_string(
        root.join("phase10-manifest.json"),
    )?)?;
    let held_noises = load_noise_dir(root, "esc50", &m10.esc50_selected)?;
    let voc = pick_family(&held_noises, "vocal_distractor");
    let zip = Speech::load(root, Provider::ZipformerVi, "vi")?;
    let moon_en = Speech::load(root, Provider::MoonshineEn, "en")?;
    let sv_en = Speech::load(root, Provider::SenseVoiceEn, "en")?;
    let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
    let warm = vec![0.0f32; SR];
    let _ = zip.recognize_detail(&warm)?;
    let _ = moon_en.recognize_detail(&warm)?;
    let _ = sv_en.recognize_detail(&warm)?;
    let _ = dfn3.enhance(&vec![0.0f32; RATE / 10])?;

    let mut trials = Vec::new();
    let sample_vi = wav::read(&root.join("vi").join("test_wavs").join("0.wav"), RATE, 16)?;
    let sample_en = wav::read(
        &root
            .join("sota2026")
            .join("sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17")
            .join("test_wavs")
            .join("en.wav"),
        RATE,
        16,
    )?;
    let cough = normalize_noise_clip(&voc[0].samples)?;

    let mut bench = |name: &str, audio: &[f32], asr: &Speech| -> Result<()> {
        let raw16 = resample(audio, RATE, SR);
        let mut raw_runs = Vec::with_capacity(5);
        let mut sp_prep_runs = Vec::with_capacity(5);
        let mut sp_total_runs = Vec::with_capacity(5);
        let mut se_total_runs = Vec::with_capacity(5);
        let mut last_post = None;
        let mut last_sim_sp = 0.0;
        let mut last_sim_se = 0.0;
        for _ in 0..5 {
            let t0 = Instant::now();
            let d0 = asr.recognize_detail(&raw16)?;
            raw_runs.push(elapsed(t0));

            let t1 = Instant::now();
            let sp16 = speed_perturb(&raw16, 1.05);
            sp_prep_runs.push(elapsed(t1));
            let d_sp = asr.recognize_detail(&sp16)?;
            sp_total_runs.push(elapsed(t1));

            let t2 = Instant::now();
            let g = gate_gain(audio).unwrap_or(1.0);
            let scaled: Vec<f32> = audio.iter().map(|&s| pcm(s * g)).collect();
            dfn3.reset()?;
            let (wet, _) = dfn3.enhance(&scaled)?;
            let mix16: Vec<f32> = resample(&blend(&scaled, &wet), RATE, SR)
                .into_iter()
                .map(|s| s / g)
                .collect();
            let d_se = asr.recognize_detail(&mix16)?;
            se_total_runs.push(elapsed(t2));

            last_post = d0.mean_log_prob.map(f64::exp);
            last_sim_sp = char_similarity(&d0.text, &d_sp.text);
            last_sim_se = char_similarity(&d0.text, &d_se.text);
        }
        let med = |mut v: Vec<f64>| -> f64 {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        trials.push(json!({
            "name": name,
            "seconds": audio.len() as f64 / RATE as f64,
            "repeats": 5,
            "raw_ms_p50": med(raw_runs.clone()),
            "raw_ms_runs": raw_runs,
            "raw_post_conf": last_post,
            "sp_prep_ms_p50": med(sp_prep_runs),
            "sp_total_ms_p50": med(sp_total_runs.clone()),
            "sp_total_ms_runs": sp_total_runs,
            "se_total_ms_p50": med(se_total_runs.clone()),
            "se_total_ms_runs": se_total_runs,
            "sim_sp": last_sim_sp,
            "sim_se": last_sim_se,
        }));
        Ok(())
    };

    bench("vi_speech_zipformer", &sample_vi, &zip)?;
    bench("vi_cough_zipformer", &cough, &zip)?;
    bench("en_speech_moonshine", &sample_en, &moon_en)?;
    bench("en_cough_moonshine", &cough, &moon_en)?;
    bench("en_speech_sensevoice", &sample_en, &sv_en)?;
    bench("en_cough_sensevoice", &cough, &sv_en)?;

    Ok(json!({
        "phase": 13,
        "mode": "latency_cdmv_solo",
        "peak_mib": peak_mib()?,
        "trials": trials,
    }))
}

pub fn run(root: &Path, mode: Mode, provider: Provider, workers: usize) -> Result<Value> {
    ensure!((1..=8).contains(&workers), "Workers must be in 1..=8");
    match mode {
        Mode::CalVi => run_cal_vi(root, provider, workers),
        Mode::EvalVi => run_eval_vi(root, provider, workers),
        Mode::VivosCdmv => run_vivos_cdmv(root, workers),
        Mode::EvalEn => run_eval_en(root, provider, workers),
        Mode::LatencyCdmv => run_latency_cdmv(root),
    }
}
