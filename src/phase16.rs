//! Blinded Phase 16 runner:
//! - `causal-audit`: Evaluates Theorem 5 strictly causal online decoupled gating (`CausalGateGain`)
//!   against post-release batch `gate_gain(x)` across FLEURS-vi (5 regimes), 19-speaker VIVOS quiet
//!   (-50 dBFS, 190 speech + 190 quiet noise + 20 -85 dBFS thermal silence), and 140 ID + 100 OOD
//!   ESC-50 across both Silero (W=512) and TEN VAD (W=256).
//! - `export-mixtures`: Writes bit-exact deterministic 16 kHz WAV mixtures into `runs/phase16/wavs/`
//!   so single-pass ONNX (`SPG`) and Cohere Transcribe 2.0 Nano evaluate the exact same waveforms
//!   as Phases 10–15. Never reads any transcript or reference text.
use crate::{
    eval::peak_mib,
    filter::{Filter, Profile},
    keyboard,
    phase10::{normalize_noise_clip, tile_noise},
    phase11::{active_tiled_noise, scale_to_dbfs, select_vivos_190, thermal_silence},
    speech::{SR, VadGate},
    wav,
};
use anyhow::{Result, ensure};
use audio_core::{RATE, resample, reverb_room_48k};
use clap::ValueEnum;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{path::Path, time::Instant};

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Mode {
    CausalAudit,
    ExportMixtures,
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
    calibration_esc50: Vec<NoiseEntry>,
    ood_esc50: Vec<NoiseEntry>,
    fleurs_en_validation: FleursEnBlock,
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

#[derive(Deserialize)]
struct Manifest15 {
    speech_commands: Vec<ScItem>,
    vivos_short: Vec<VivosShortItem>,
    verbatim_probes_en_synthetic: Vec<ProbeItem>,
}

#[derive(Deserialize)]
struct ProbeItem {
    id: String,
    rel_path: String,
}

#[derive(Deserialize)]
struct ScItem {
    id: String,
    rel_path: String,
}

#[derive(Deserialize)]
struct VivosShortItem {
    id: String,
    rel_path: String,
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

fn eval_gate_pair(
    audio_48k: &[f32],
    silero: &VadGate,
    ten: &VadGate,
    dfn3: &mut Filter,
) -> Result<Value> {
    let raw_16k = resample(audio_48k, RATE, SR);
    let s_raw = silero.has_speech(&raw_16k)?;
    let t_raw = ten.has_speech(&raw_16k)?;

    let t0 = Instant::now();
    let (s_batch_fb, s_batch_hops, _) = if s_raw {
        (true, 0, 1.0)
    } else {
        silero.early_stop_conditioned_gate(dfn3, audio_48k)?
    };
    let s_batch_ms = elapsed(t0);

    let t1 = Instant::now();
    let (s_causal_fb, s_causal_hops) = if s_raw {
        (true, 0)
    } else {
        silero.causal_online_gate(dfn3, audio_48k)?
    };
    let s_causal_ms = elapsed(t1);

    let (t_batch_fb, _, _) = if t_raw {
        (true, 0, 1.0)
    } else {
        ten.early_stop_conditioned_gate(dfn3, audio_48k)?
    };
    let (t_causal_fb, t_causal_hops) = if t_raw {
        (true, 0)
    } else {
        ten.causal_online_gate(dfn3, audio_48k)?
    };

    Ok(json!({
        "s_raw": s_raw,
        "s_cross_batch": s_raw || s_batch_fb,
        "s_cross_causal": s_raw || s_causal_fb,
        "s_batch_hops": s_batch_hops,
        "s_causal_hops": s_causal_hops,
        "s_batch_ms": s_batch_ms,
        "s_causal_ms": s_causal_ms,
        "t_raw": t_raw,
        "t_cross_batch": t_raw || t_batch_fb,
        "t_cross_causal": t_raw || t_causal_fb,
        "t_causal_hops": t_causal_hops,
    }))
}

fn eval_noise_set(root: &Path, items: &[LoadedNoise], workers: usize) -> Result<Vec<Value>> {
    let mut rows = std::thread::scope(|s| -> Result<Vec<Value>> {
        let jobs: Vec<_> = (0..workers)
            .map(|w| {
                s.spawn(move || -> Result<Vec<Value>> {
                    let silero = VadGate::load(root, 0.5)?;
                    let ten = VadGate::load_ten(root, 0.5)?;
                    let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
                    let mut out = Vec::new();
                    for idx in (w..items.len()).step_by(workers) {
                        let n = &items[idx];
                        let clip = normalize_noise_clip(&n.samples)?;
                        let g = eval_gate_pair(&clip, &silero, &ten, &mut dfn3)?;
                        out.push(json!({
                            "index": idx,
                            "family": n.meta.family,
                            "category": n.meta.category,
                            "filename": n.meta.filename,
                            "gate": g,
                        }));
                    }
                    Ok(out)
                })
            })
            .collect();
        let mut all = Vec::with_capacity(items.len());
        for j in jobs {
            all.extend(j.join().expect("phase16 noise panic")?);
        }
        Ok(all)
    })?;
    rows.sort_by_key(|r| r["index"].as_u64());
    Ok(rows)
}

fn run_causal_audit(root: &Path, workers: usize) -> Result<Value> {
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
    let vivos = select_vivos_190(root)?;
    let t_start = Instant::now();

    // 1. Unseen FLEURS-vi (132 turns x 5 regimes)
    let mut fleurs_rows = std::thread::scope(|s| -> Result<Vec<Value>> {
        let jobs: Vec<_> = (0..workers)
            .map(|w| {
                let prompts = &m10.validation_selected;
                let tr = &tr;
                let st = &st;
                s.spawn(move || -> Result<Vec<Value>> {
                    let silero = VadGate::load(root, 0.5)?;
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
                        let sn = &st[idx % st.len()];
                        let s_tiled =
                            tile_noise(&sn.samples, src.len(), (idx * 19_997) % sn.samples.len())?;
                        let st_0 = keyboard::mix(&src, &s_tiled, 0)?;
                        let st_m5 = keyboard::mix(&src, &s_tiled, -5)?;
                        let rev_0 = keyboard::mix(&reverb_room_48k(&src, 0.6, 0.5), &s_tiled, 0)?;
                        out.push(json!({
                            "id": p.id,
                            "index": idx,
                            "clean": eval_gate_pair(&src, &silero, &ten, &mut dfn3)?,
                            "transient_0db": eval_gate_pair(&tr_0, &silero, &ten, &mut dfn3)?,
                            "stationary_0db": eval_gate_pair(&st_0, &silero, &ten, &mut dfn3)?,
                            "stationary_m5db": eval_gate_pair(&st_m5, &silero, &ten, &mut dfn3)?,
                            "reverb_0db": eval_gate_pair(&rev_0, &silero, &ten, &mut dfn3)?,
                        }));
                    }
                    Ok(out)
                })
            })
            .collect();
        let mut all = Vec::with_capacity(m10.validation_selected.len());
        for j in jobs {
            all.extend(j.join().expect("phase16 fleurs panic")?);
        }
        Ok(all)
    })?;
    fleurs_rows.sort_by_key(|r| r["index"].as_u64());

    // 2. 19-speaker VIVOS quiet-mic (-50 dBFS: 190 speech + 190 matched quiet noise)
    let mut vivos_rows = std::thread::scope(|s| -> Result<Vec<Value>> {
        let jobs: Vec<_> = (0..workers)
            .map(|w| {
                let vivos = &vivos;
                let tr = &tr;
                let st = &st;
                s.spawn(move || -> Result<Vec<Value>> {
                    let silero = VadGate::load(root, 0.5)?;
                    let ten = VadGate::load_ten(root, 0.5)?;
                    let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
                    let mut out = Vec::new();
                    for idx in (w..vivos.len()).step_by(workers) {
                        let item = &vivos[idx];
                        let src16 = wav::read(&item.path, SR, 16)?;
                        let quiet = scale_to_dbfs(&resample(&src16, SR, RATE), -50.0)?;
                        let tn = &tr[idx % tr.len()];
                        let t_tiled = active_tiled_noise(
                            &tn.samples,
                            quiet.len(),
                            (idx * 19_997) % tn.samples.len(),
                        )?;
                        let (tr_0, tr_g, tr_sc) = keyboard::mix_with_gains(&quiet, &t_tiled, 0)?;
                        let sn = &st[idx % st.len()];
                        let s_tiled = active_tiled_noise(
                            &sn.samples,
                            quiet.len(),
                            (idx * 19_997) % sn.samples.len(),
                        )?;
                        let (st_0, st_g, st_sc) = keyboard::mix_with_gains(&quiet, &s_tiled, 0)?;
                        let neg: Vec<f32> = if idx.is_multiple_of(2) {
                            t_tiled.iter().map(|s| s * tr_g * tr_sc).collect()
                        } else {
                            s_tiled.iter().map(|s| s * st_g * st_sc).collect()
                        };
                        out.push(json!({
                            "index": idx,
                            "id": item.id,
                            "speaker": item.speaker,
                            "clean": eval_gate_pair(&quiet, &silero, &ten, &mut dfn3)?,
                            "transient_0db": eval_gate_pair(&tr_0, &silero, &ten, &mut dfn3)?,
                            "stationary_0db": eval_gate_pair(&st_0, &silero, &ten, &mut dfn3)?,
                            "quiet_noise": eval_gate_pair(&neg, &silero, &ten, &mut dfn3)?,
                        }));
                    }
                    Ok(out)
                })
            })
            .collect();
        let mut all = Vec::with_capacity(vivos.len());
        for j in jobs {
            all.extend(j.join().expect("phase16 vivos panic")?);
        }
        Ok(all)
    })?;
    vivos_rows.sort_by_key(|r| r["index"].as_u64());

    // 3. 20 -85 dBFS thermal silence controls
    let silero = VadGate::load(root, 0.5)?;
    let ten = VadGate::load_ten(root, 0.5)?;
    let mut dfn3 = Filter::load(root, Profile::Dfn3)?;
    let mut thermal_rows = Vec::with_capacity(20);
    for i in 0..20u32 {
        let clip = thermal_silence(16_001 + i * 7919);
        thermal_rows.push(json!({
            "index": i,
            "gate": eval_gate_pair(&clip, &silero, &ten, &mut dfn3)?,
        }));
    }

    // 4. 140 held-out ESC-50 & 100 OOD ESC-50
    let held_rows = eval_noise_set(root, &held_noises, workers)?;
    let ood_rows = eval_noise_set(root, &ood_noises, workers)?;

    Ok(json!({
        "phase": 16,
        "mode": "causal_audit",
        "workers": workers,
        "elapsed_ms": elapsed(t_start),
        "peak_mib": peak_mib()?,
        "fleurs_vi": fleurs_rows,
        "vivos_quiet": vivos_rows,
        "thermal_silence": thermal_rows,
        "held_esc50": held_rows,
        "ood_esc50": ood_rows,
    }))
}

fn write_wav_16k(path: &Path, samples_48k: &[f32]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let s16 = resample(samples_48k, RATE, SR);
    wav::write_f32_at_rate(path, SR as u32, &s16)
}

fn run_export_mixtures(root: &Path) -> Result<Value> {
    let out_root = Path::new("runs/phase16/wavs");
    let m10: Manifest10 = serde_json::from_str(&std::fs::read_to_string(
        root.join("phase10-manifest.json"),
    )?)?;
    let m13: Manifest13 = serde_json::from_str(&std::fs::read_to_string(
        root.join("phase13-manifest.json"),
    )?)?;
    let m15: Manifest15 = serde_json::from_str(&std::fs::read_to_string(
        root.join("phase15-manifest.json"),
    )?)?;
    let cal_noises = load_noise_dir(root, "esc50-cal", &m13.calibration_esc50)?;
    let held_noises = load_noise_dir(root, "esc50", &m10.esc50_selected)?;
    let ood_noises = load_noise_dir(root, "esc50-ood", &m13.ood_esc50)?;
    let st = pick_family(&held_noises, "stationary");
    let vivos = select_vivos_190(root)?;
    let t_start = Instant::now();
    let mut count = 0usize;

    for (tag, list) in [
        ("cal_esc50", &cal_noises),
        ("held_esc50", &held_noises),
        ("ood_esc50", &ood_noises),
    ] {
        for (i, n) in list.iter().enumerate() {
            let clip = normalize_noise_clip(&n.samples)?;
            write_wav_16k(&out_root.join(tag).join(format!("{i:03}.wav")), &clip)?;
            count += 1;
        }
    }
    for (idx, p) in m10.validation_selected.iter().enumerate() {
        let src = wav::read(
            &root.join("fleurs-vi-val").join(format!("{}.wav", p.id)),
            RATE,
            16,
        )?;
        let sn = &st[idx % st.len()];
        let s_tiled = tile_noise(&sn.samples, src.len(), (idx * 19_997) % sn.samples.len())?;
        write_wav_16k(
            &out_root
                .join("fleurs_vi/clean")
                .join(format!("{}.wav", p.id)),
            &src,
        )?;
        write_wav_16k(
            &out_root
                .join("fleurs_vi/stationary_0db")
                .join(format!("{}.wav", p.id)),
            &keyboard::mix(&src, &s_tiled, 0)?,
        )?;
        write_wav_16k(
            &out_root
                .join("fleurs_vi/stationary_m5db")
                .join(format!("{}.wav", p.id)),
            &keyboard::mix(&src, &s_tiled, -5)?,
        )?;
        write_wav_16k(
            &out_root
                .join("fleurs_vi/reverb_0db")
                .join(format!("{}.wav", p.id)),
            &keyboard::mix(&reverb_room_48k(&src, 0.6, 0.5), &s_tiled, 0)?,
        )?;
        count += 4;
    }
    for (idx, p) in m13.fleurs_en_validation.selected.iter().enumerate() {
        let src = wav::read(
            &root.join("fleurs-en-val").join(format!("{}.wav", p.id)),
            RATE,
            16,
        )?;
        ensure!(src.len() == p.samples_48k, "FLEURS-en length mismatch");
        let sn = &st[idx % st.len()];
        let s_tiled = tile_noise(&sn.samples, src.len(), (idx * 19_997) % sn.samples.len())?;
        write_wav_16k(
            &out_root
                .join("fleurs_en/clean")
                .join(format!("{}.wav", p.id)),
            &src,
        )?;
        write_wav_16k(
            &out_root
                .join("fleurs_en/stationary_0db")
                .join(format!("{}.wav", p.id)),
            &keyboard::mix(&src, &s_tiled, 0)?,
        )?;
        count += 2;
    }
    for (idx, item) in vivos.iter().enumerate() {
        let src16 = wav::read(&item.path, SR, 16)?;
        let quiet = scale_to_dbfs(&resample(&src16, SR, RATE), -50.0)?;
        let sn = &st[idx % st.len()];
        let s_tiled =
            active_tiled_noise(&sn.samples, quiet.len(), (idx * 19_997) % sn.samples.len())?;
        let (st_0, _, _) = keyboard::mix_with_gains(&quiet, &s_tiled, 0)?;
        write_wav_16k(
            &out_root
                .join("vivos_quiet/stationary_0db")
                .join(format!("{}.wav", item.id)),
            &st_0,
        )?;
        count += 1;
    }
    for (idx, item) in m15.speech_commands.iter().enumerate() {
        let src16 = wav::read(&root.join(&item.rel_path), SR, 10)?;
        let src48 = resample(&src16, SR, RATE);
        let sn = &st[idx % st.len()];
        let s_tiled =
            active_tiled_noise(&sn.samples, src48.len(), (idx * 19_997) % sn.samples.len())?;
        write_wav_16k(
            &out_root.join("sc/clean").join(format!("{}.wav", item.id)),
            &src48,
        )?;
        write_wav_16k(
            &out_root
                .join("sc/stationary_0db")
                .join(format!("{}.wav", item.id)),
            &keyboard::mix(&src48, &s_tiled, 0)?,
        )?;
        count += 2;
    }
    for (idx, item) in m15.vivos_short.iter().enumerate() {
        let src16 = wav::read(&root.join(&item.rel_path), SR, 16)?;
        let src48 = resample(&src16, SR, RATE);
        let sn = &st[idx % st.len()];
        let s_tiled =
            active_tiled_noise(&sn.samples, src48.len(), (idx * 19_997) % sn.samples.len())?;
        write_wav_16k(
            &out_root
                .join("vivos_short/clean")
                .join(format!("{}.wav", item.id)),
            &src48,
        )?;
        write_wav_16k(
            &out_root
                .join("vivos_short/stationary_0db")
                .join(format!("{}.wav", item.id)),
            &keyboard::mix(&src48, &s_tiled, 0)?,
        )?;
        count += 2;
    }
    for item in &m15.verbatim_probes_en_synthetic {
        let src16 = wav::read(&root.join(&item.rel_path), SR, 10)?;
        write_wav_16k(
            &out_root.join("probes").join(format!("{}.wav", item.id)),
            &resample(&src16, SR, RATE),
        )?;
        count += 1;
    }

    Ok(json!({
        "phase": 16,
        "mode": "export_mixtures",
        "exported_wavs": count,
        "elapsed_ms": elapsed(t_start),
    }))
}

pub fn run(root: &Path, mode: Mode, workers: usize) -> Result<Value> {
    match mode {
        Mode::CausalAudit => run_causal_audit(root, workers),
        Mode::ExportMixtures => run_export_mixtures(root),
    }
}
