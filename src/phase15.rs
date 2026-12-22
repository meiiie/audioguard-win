//! Blinded Phase 15 runner for Major Revision audits:
//! - Real human Google Speech Commands v0.02 (100 two-char + 150 3-5-char commands) + 20 verbatim-basin probes
//! - Shortest 74 real human Vietnamese VIVOS utterances (<= 5 words) at clean, 0 dB, and quiet -50 dBFS
//! - Factored post-release latency isolation (LL-full vs LL-early vs DFN3-AGC-full vs DFN3-AGC-early)
//!   and 30-clip post-release p50/p95 turnaround across S_cross/+BoH, +CDMV-Post, and +CDMV-Speed-Ground.
//!
//! Strictly blinded: never reads any ground-truth label for scoring.
use crate::{
    eval::peak_mib,
    filter::{Filter, Profile, blend},
    keyboard,
    phase10::tile_noise,
    phase11::{active_tiled_noise, scale_to_dbfs, select_vivos_190},
    phase13::eval_cdmv_clip,
    speech::{Provider, SR, Speech, VadGate},
    wav,
};
use anyhow::{Result, ensure};
use audio_core::{HOP, RATE, gate_gain, pcm, resample, speed_perturb};
use clap::ValueEnum;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{path::Path, time::Instant};

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Mode {
    ShortEn,
    ShortVi,
    LatencyFactored,
}

#[derive(Deserialize)]
struct Manifest10 {
    esc50_selected: Vec<NoiseEntry>,
}

#[derive(Deserialize)]
struct Manifest13 {
    calibration_speech_vi: Vec<CalSpeech>,
    calibration_esc50: Vec<NoiseEntry>,
}

#[derive(Deserialize)]
struct CalSpeech {
    id: usize,
}

#[derive(Deserialize, Clone)]
struct NoiseEntry {
    family: String,
    filename: String,
    samples_48k: usize,
}

#[derive(Deserialize)]
struct Manifest15 {
    speech_commands: Vec<ScItem>,
    vivos_short: Vec<VivosShortItem>,
    verbatim_probes_en_synthetic: Vec<ProbeItem>,
}

#[derive(Deserialize)]
struct ScItem {
    id: String,
    group: String,
    rel_path: String,
}

#[derive(Deserialize)]
struct VivosShortItem {
    id: String,
    speaker: String,
    word_count: usize,
    char_count: usize,
    rel_path: String,
}

#[derive(Deserialize)]
struct ProbeItem {
    id: String,
    voice: String,
    rel_path: String,
}

fn elapsed(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn load_stationary_48k(root: &Path) -> Result<Vec<Vec<f32>>> {
    let m10: Manifest10 = serde_json::from_str(&std::fs::read_to_string(
        root.join("phase10-manifest.json"),
    )?)?;
    let mut out = Vec::new();
    for e in m10.esc50_selected {
        if e.family == "stationary" {
            let s = wav::read(&root.join("esc50").join(&e.filename), RATE, 10)?;
            ensure!(s.len() == e.samples_48k, "Noise length mismatch");
            out.push(s);
        }
    }
    ensure!(!out.is_empty(), "No stationary noise clips found");
    Ok(out)
}

fn run_short_en(root: &Path, provider: Provider, workers: usize) -> Result<Value> {
    let m15: Manifest15 = serde_json::from_str(&std::fs::read_to_string(
        root.join("phase15-manifest.json"),
    )?)?;
    let st = load_stationary_48k(root)?;
    let t0 = Instant::now();

    let mut sc_rows = std::thread::scope(|s| -> Result<Vec<Value>> {
        let jobs: Vec<_> = (0..workers)
            .map(|w| {
                let items = &m15.speech_commands;
                let st = &st;
                s.spawn(move || -> Result<Vec<Value>> {
                    let asr = Speech::load(root, provider, "en")?;
                    let ten = VadGate::load_ten(root, 0.5)?;
                    let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
                    let mut out = Vec::new();
                    for idx in (w..items.len()).step_by(workers) {
                        let it = &items[idx];
                        let s16 = wav::read(&root.join(&it.rel_path), SR, 10)?;
                        let s48 = resample(&s16, SR, RATE);
                        let noise = &st[idx % st.len()];
                        let tiled =
                            active_tiled_noise(noise, s48.len(), (idx * 19_997) % noise.len())?;
                        let st0 = keyboard::mix(&s48, &tiled, 0)?;
                        out.push(json!({
                            "index": idx,
                            "id": it.id,
                            "group": it.group,
                            "clean": eval_cdmv_clip(&s48, &asr, &ten, &mut dfn3)?,
                            "stationary_0db": eval_cdmv_clip(&st0, &asr, &ten, &mut dfn3)?,
                        }));
                    }
                    Ok(out)
                })
            })
            .collect();
        let mut all = Vec::with_capacity(m15.speech_commands.len());
        for j in jobs {
            all.extend(j.join().expect("short-en worker panic")?);
        }
        Ok(all)
    })?;
    sc_rows.sort_by_key(|r| r["index"].as_u64());

    let asr = Speech::load(root, provider, "en")?;
    let ten = VadGate::load_ten(root, 0.5)?;
    let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
    let mut probe_rows = Vec::with_capacity(m15.verbatim_probes_en_synthetic.len());
    for (idx, p) in m15.verbatim_probes_en_synthetic.iter().enumerate() {
        let s16 = wav::read(&root.join(&p.rel_path), SR, 10)?;
        let s48 = resample(&s16, SR, RATE);
        probe_rows.push(json!({
            "index": idx,
            "id": p.id,
            "voice": p.voice,
            "clean": eval_cdmv_clip(&s48, &asr, &ten, &mut dfn3)?,
        }));
    }

    Ok(json!({
        "phase": 15,
        "mode": "short_en",
        "provider": format!("{provider:?}"),
        "workers": workers,
        "elapsed_ms": elapsed(t0),
        "peak_mib": peak_mib()?,
        "speech_commands": sc_rows,
        "verbatim_probes": probe_rows,
    }))
}

fn run_short_vi(root: &Path, provider: Provider, workers: usize) -> Result<Value> {
    let m15: Manifest15 = serde_json::from_str(&std::fs::read_to_string(
        root.join("phase15-manifest.json"),
    )?)?;
    let st = load_stationary_48k(root)?;
    let t0 = Instant::now();

    let mut rows = std::thread::scope(|s| -> Result<Vec<Value>> {
        let jobs: Vec<_> = (0..workers)
            .map(|w| {
                let items = &m15.vivos_short;
                let st = &st;
                s.spawn(move || -> Result<Vec<Value>> {
                    let asr = Speech::load(root, provider, "vi")?;
                    let ten = VadGate::load_ten(root, 0.5)?;
                    let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
                    let mut out = Vec::new();
                    for idx in (w..items.len()).step_by(workers) {
                        let it = &items[idx];
                        let s16 = wav::read(&root.join(&it.rel_path), SR, 16)?;
                        let s48 = resample(&s16, SR, RATE);
                        let noise = &st[idx % st.len()];
                        let tiled =
                            active_tiled_noise(noise, s48.len(), (idx * 19_997) % noise.len())?;
                        let st0 = keyboard::mix(&s48, &tiled, 0)?;
                        let quiet = scale_to_dbfs(&s48, -50.0)?;
                        let q_st0 = keyboard::mix(&quiet, &tiled, 0)?;
                        out.push(json!({
                            "index": idx,
                            "id": it.id,
                            "speaker": it.speaker,
                            "word_count": it.word_count,
                            "char_count": it.char_count,
                            "clean": eval_cdmv_clip(&s48, &asr, &ten, &mut dfn3)?,
                            "stationary_0db": eval_cdmv_clip(&st0, &asr, &ten, &mut dfn3)?,
                            "quiet_stationary_0db": eval_cdmv_clip(&q_st0, &asr, &ten, &mut dfn3)?,
                        }));
                    }
                    Ok(out)
                })
            })
            .collect();
        let mut all = Vec::with_capacity(m15.vivos_short.len());
        for j in jobs {
            all.extend(j.join().expect("short-vi worker panic")?);
        }
        Ok(all)
    })?;
    rows.sort_by_key(|r| r["index"].as_u64());

    Ok(json!({
        "phase": 15,
        "mode": "short_vi",
        "provider": format!("{provider:?}"),
        "workers": workers,
        "elapsed_ms": elapsed(t0),
        "peak_mib": peak_mib()?,
        "cases": rows,
    }))
}

fn full_conditioned_gate(asr: &Speech, filter: &mut Filter, audio: &[f32]) -> Result<bool> {
    let Some(g) = gate_gain(audio) else {
        return Ok(false);
    };
    let scaled: Vec<f32> = audio.iter().map(|&s| pcm(s * g)).collect();
    filter.reset()?;
    let (wet, _) = filter.enhance(&scaled)?;
    let mix16 = resample(&blend(&scaled, &wet), RATE, SR);
    asr.has_speech(&mix16)
}

fn percentile(vals: &[f64], p: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(f64::total_cmp);
    let idx = (((s.len() - 1) as f64) * p).ceil() as usize;
    s[idx.min(s.len() - 1)]
}

fn run_latency_factored(root: &Path) -> Result<Value> {
    let m10: Manifest10 = serde_json::from_str(&std::fs::read_to_string(
        root.join("phase10-manifest.json"),
    )?)?;
    let m13: Manifest13 = serde_json::from_str(&std::fs::read_to_string(
        root.join("phase13-manifest.json"),
    )?)?;
    let st = load_stationary_48k(root)?;
    let mut tr_clips = Vec::new();
    for e in &m10.esc50_selected {
        if e.family == "transient" {
            tr_clips.push(wav::read(&root.join("esc50").join(&e.filename), RATE, 10)?);
        }
    }
    let keychron = keyboard::recording(&root.join("keychron.wav"))?;

    let zip = Speech::load(root, Provider::ZipformerVi, "vi")?;
    let moon_en = Speech::load(root, Provider::MoonshineEn, "en")?;
    let sv_en = Speech::load(root, Provider::SenseVoiceEn, "en")?;
    let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
    let mut ll = Filter::load(root, Profile::Ll)?;

    // Warmup all models so no cold-init enters post-release measurements
    let warm16 = vec![0.0f32; SR];
    let warm48 = vec![0.0f32; RATE / 5];
    let _ = zip.recognize_detail(&warm16)?;
    let _ = moon_en.recognize_detail(&warm16)?;
    let _ = sv_en.recognize_detail(&warm16)?;
    let _ = dfn3.enhance(&warm48)?;
    let _ = ll.enhance(&warm48)?;

    // Part A: Exact factored isolation on ID 1663 (14.28s) + 5 VIVOS quiet clips (3 repeats median)
    let mut test_ids = Vec::new();
    for e in std::fs::read_dir(root.join("fleurs-vi"))? {
        if let Some(s) = e?.file_name().to_str().and_then(|n| n.strip_suffix(".wav")) {
            test_ids.push(s.parse::<usize>()?);
        }
    }
    test_ids.sort_unstable();
    let id1663_48 = wav::read(&root.join("fleurs-vi").join("1663.wav"), RATE, 16)?;
    let idx1663 = test_ids.iter().position(|&id| id == 1663).unwrap_or(3);
    let off_1663 = idx1663 * 47_999 % (keychron.len() - id1663_48.len() + 1);
    let key_slice = &keychron[off_1663..off_1663 + id1663_48.len()];
    let (id1663_mix, g_key, sc_key) = keyboard::mix_with_gains(&id1663_48, key_slice, 0)?;
    let id1663_typing: Vec<f32> = key_slice.iter().map(|&s| s * g_key * sc_key).collect();

    let mut factored_clips: Vec<(String, Vec<f32>)> = vec![
        ("id1663_speech_14.3s".into(), id1663_mix),
        ("id1663_typing_14.3s".into(), id1663_typing),
    ];
    let vivos = select_vivos_190(root)?;
    let mut found = 0usize;
    for (k, v) in vivos.iter().enumerate() {
        if found >= 5 {
            break;
        }
        let s48 = resample(&wav::read(&v.path, SR, 16)?, SR, RATE);
        let q = scale_to_dbfs(&s48, -50.0)?;
        let n = &tr_clips[k % tr_clips.len()];
        let tiled = active_tiled_noise(n, q.len(), (k * 19_997) % n.len())?;
        let mix = keyboard::mix(&q, &tiled, 0)?;
        if !zip.has_speech(&resample(&mix, RATE, SR))? {
            factored_clips.push((format!("vivos_{}", v.id), mix));
            found += 1;
        }
    }

    let mut factored = Vec::new();
    for (name, audio) in &factored_clips {
        let mut ll_full_v = Vec::new();
        let mut ll_early_v = Vec::new();
        let mut dfn_full_v = Vec::new();
        let mut dfn_early_v = Vec::new();
        let mut early_hops = 0usize;
        for _ in 0..3 {
            let r16 = resample(audio, RATE, SR);

            let t = Instant::now();
            let _ = zip.retry_mixed(&mut ll, audio)?;
            ll_full_v.push(elapsed(t));

            let t = Instant::now();
            let (ad, _) = zip.early_stop_mixed_gate(&mut ll, audio)?;
            if ad {
                let _ = zip.recognize(&r16)?;
            }
            ll_early_v.push(elapsed(t));

            let t = Instant::now();
            let ad = full_conditioned_gate(&zip, &mut dfn3, audio)?;
            if ad {
                let _ = zip.recognize(&r16)?;
            }
            dfn_full_v.push(elapsed(t));

            let t = Instant::now();
            let (ad, hops, _) = zip.early_stop_conditioned_gate(&mut dfn3, audio)?;
            if ad {
                let _ = zip.recognize(&r16)?;
            }
            dfn_early_v.push(elapsed(t));
            early_hops = hops;
        }
        let ll_f = percentile(&ll_full_v, 0.5);
        let ll_e = percentile(&ll_early_v, 0.5);
        let df_f = percentile(&dfn_full_v, 0.5);
        let df_e = percentile(&dfn_early_v, 0.5);
        factored.push(json!({
            "name": name,
            "seconds": audio.len() as f64 / RATE as f64,
            "total_hops_dfn3": audio.len().div_ceil(HOP) + dfn3.delay() / HOP,
            "early_hops_dfn3": early_hops,
            "ll_full_ms_p50": ll_f,
            "ll_early_ms_p50": ll_e,
            "dfn3_agc_full_ms_p50": df_f,
            "dfn3_agc_early_ms_p50": df_e,
            "pure_early_stop_speedup_ll": ll_f / ll_e,
            "pure_early_stop_speedup_dfn3": df_f / df_e,
            "pure_model_switch_speedup": ll_f / df_f,
            "combined_pipeline_speedup": ll_f / df_e,
        }));
    }

    // Part B: 30-clip post-release p50 & p95 turnaround (10 FLEURS-cal 0dB + 10 VIVOS quiet 0dB + 10 ESC50-cal vocal)
    let mut suite30: Vec<(String, String, Vec<f32>)> = Vec::with_capacity(30);
    for (i, p) in m13.calibration_speech_vi.iter().take(10).enumerate() {
        let s48 = wav::read(
            &root.join("fleurs-vi").join(format!("{}.wav", p.id)),
            RATE,
            16,
        )?;
        let n = &st[i % st.len()];
        let tiled = tile_noise(n, s48.len(), (i * 19_997) % n.len())?;
        suite30.push((
            "fleurs_0db".into(),
            format!("f{}", p.id),
            keyboard::mix(&s48, &tiled, 0)?,
        ));
    }
    for (i, v) in vivos.iter().skip(5).take(10).enumerate() {
        let s48 = resample(&wav::read(&v.path, SR, 16)?, SR, RATE);
        let q = scale_to_dbfs(&s48, -50.0)?;
        let n = &st[i % st.len()];
        let tiled = active_tiled_noise(n, q.len(), (i * 19_997) % n.len())?;
        suite30.push((
            "vivos_quiet_0db".into(),
            v.id.clone(),
            keyboard::mix(&q, &tiled, 0)?,
        ));
    }
    let voc_cal: Vec<_> = m13
        .calibration_esc50
        .iter()
        .filter(|e| e.family == "vocal_distractor")
        .take(10)
        .collect();
    for e in voc_cal {
        let s48 = wav::read(&root.join("esc50-cal").join(&e.filename), RATE, 10)?;
        suite30.push(("esc50_vocal".into(), e.filename.clone(), s48));
    }

    let mut measure_suite = |label: &str, asr: &Speech| -> Result<Value> {
        let mut cross_ms = Vec::with_capacity(suite30.len());
        let mut sp_gnd_ms = Vec::with_capacity(suite30.len());
        let mut sp_extra_ms = Vec::with_capacity(suite30.len());
        let mut triggered_fallback = 0usize;
        for (_, _, audio) in &suite30 {
            let t0 = Instant::now();
            let raw16 = resample(audio, RATE, SR);
            let mut admit = asr.has_speech(&raw16)?;
            if !admit {
                triggered_fallback += 1;
                let (a2, _, _) = asr.early_stop_conditioned_gate(&mut dfn3, audio)?;
                admit = a2;
            }
            let d0 = if admit {
                asr.recognize_detail(&raw16)?
            } else {
                Default::default()
            };
            let t_cross = elapsed(t0);
            cross_ms.push(t_cross);

            let t1 = Instant::now();
            if admit && !d0.text.trim().is_empty() {
                let sp16 = speed_perturb(&raw16, 1.05);
                let _ = asr.recognize_detail(&sp16)?;
            }
            let extra = elapsed(t1);
            sp_extra_ms.push(extra);
            sp_gnd_ms.push(t_cross + extra);
        }
        Ok(json!({
            "model": label,
            "n_clips": suite30.len(),
            "fallback_triggered": triggered_fallback,
            "post_release_cross_or_boh_p50_ms": percentile(&cross_ms, 0.50),
            "post_release_cross_or_boh_p95_ms": percentile(&cross_ms, 0.95),
            "post_release_sp_gnd_p50_ms": percentile(&sp_gnd_ms, 0.50),
            "post_release_sp_gnd_p95_ms": percentile(&sp_gnd_ms, 0.95),
            "sp_extra_p50_ms": percentile(&sp_extra_ms, 0.50),
            "sp_extra_p95_ms": percentile(&sp_extra_ms, 0.95),
        }))
    };

    let p95_summary = vec![
        measure_suite("ZipformerVi", &zip)?,
        measure_suite("MoonshineEn", &moon_en)?,
        measure_suite("SenseVoiceEn", &sv_en)?,
    ];

    Ok(json!({
        "phase": 15,
        "mode": "latency_factored",
        "peak_mib": peak_mib()?,
        "factored_early_stop": factored,
        "post_release_30clip_p95": p95_summary,
    }))
}

pub fn run(root: &Path, mode: Mode, provider: Provider, workers: usize) -> Result<Value> {
    ensure!((1..=8).contains(&workers), "Workers must be in 1..=8");
    match mode {
        Mode::ShortEn => run_short_en(root, provider, workers),
        Mode::ShortVi => run_short_vi(root, provider, workers),
        Mode::LatencyFactored => run_latency_factored(root),
    }
}
