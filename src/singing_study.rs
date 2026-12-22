//! Deterministic real-human singing denoising benchmark (`VocalSet` + disjoint `vocalset_holdout`, CC-BY-4.0)
//! comparing vanilla `DeepFilterNet3-LL` vs `DeepFilterNet3-LL + HarmonicShield` across SI-SDR,
//! psychoacoustic Log-Spectral Distance (LSD), level retention, 240-clip unseen ESC-50/OOD noise leakage,
//! and dynamic Talk <-> Sing <-> Noise-Pause transition streams.
use crate::{
    eval::{si_sdr, stats},
    filter::{Filter, Profile},
    wav,
};
use anyhow::{Context, Result, ensure};
use audio_core::{HOP, RATE, pcm, reverb_room_48k};
use df::{Complex32 as C, DFState};
use serde_json::{Value, json};
use std::{fs, path::Path};

fn rms(x: &[f32]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>() / x.len() as f64).sqrt()
}

/// Mix clean 48 kHz singing with tiled noise at exact target `snr_db` without clipping.
fn mix_at_snr(clean: &[f32], noise: &[f32], snr_db: f64) -> Vec<f32> {
    let rc = rms(clean);
    let rn = rms(noise).max(1e-9);
    let target_rn = rc / 10_f64.powf(snr_db / 20.0);
    let scale = (target_rn / rn) as f32;
    let mut out = Vec::with_capacity(clean.len());
    let mut peak = 0.0f32;
    for (i, &c) in clean.iter().enumerate() {
        let v = c + noise[i % noise.len()] * scale;
        peak = peak.max(v.abs());
        out.push(v);
    }
    if peak > 0.95 {
        let att = 0.95 / peak;
        for v in &mut out {
            *v = pcm(*v * att);
        }
    }
    out
}

/// RMS retention ratio in dB (`20 log10(rms_est / rms_clean)`).
fn level_retention_db(clean: &[f32], est: &[f32]) -> f64 {
    let rc = rms(clean).max(1e-9);
    let re = rms(est).max(1e-9);
    20.0 * (re / rc).log10()
}

/// Psychoacoustic Log-Spectral Distance (LSD, dB, lower is better) across 100 Hz..10 kHz (`bins 2..200`).
fn lsd_db(clean: &[f32], est: &[f32]) -> f64 {
    let n = clean.len().min(est.len());
    let hops = n / HOP;
    if hops < 2 {
        return 0.0;
    }
    let mut fft_c = DFState::default();
    let mut fft_e = DFState::default();
    let mut sc = [C::default(); HOP + 1];
    let mut se = [C::default(); HOP + 1];
    let mut sum_lsd = 0.0f64;
    let mut active = 0usize;
    for h in 0..hops {
        let fc = &clean[h * HOP..(h + 1) * HOP];
        let fe = &est[h * HOP..(h + 1) * HOP];
        fft_c.analysis(fc, &mut sc);
        fft_e.analysis(fe, &mut se);
        let energy: f64 = sc[2..200]
            .iter()
            .map(|z| f64::from(z.re) * f64::from(z.re) + f64::from(z.im) * f64::from(z.im))
            .sum();
        if energy < 1e-10 {
            continue;
        }
        let mut sq = 0.0f64;
        for k in 2..200 {
            let pc = (f64::from(sc[k].re).powi(2) + f64::from(sc[k].im).powi(2)).max(1e-12);
            let pe = (f64::from(se[k].re).powi(2) + f64::from(se[k].im).powi(2)).max(1e-12);
            let d = 10.0 * (pc / pe).log10();
            sq += d * d;
        }
        sum_lsd += (sq / 198.0).sqrt();
        active += 1;
    }
    if active == 0 {
        0.0
    } else {
        sum_lsd / active as f64
    }
}

/// Harmonic-to-Noise Ratio proxy (HNR, dB, higher is better) across active vocal frames.
/// Measures ratio of harmonic-comb spectral peak power vs local flanking-median valley floor
/// strictly on frames where the clean reference voice is active.
fn vocal_hnr_db(clean: &[f32], est: &[f32]) -> f64 {
    let n = clean.len().min(est.len());
    let hops = n / HOP;
    if hops < 2 {
        return 0.0;
    }
    let mut fft_c = DFState::default();
    let mut fft_e = DFState::default();
    let mut sc = [C::default(); HOP + 1];
    let mut se = [C::default(); HOP + 1];
    let mut sum_hnr = 0.0f64;
    let mut active = 0usize;
    for h in 0..hops {
        let fc = &clean[h * HOP..(h + 1) * HOP];
        let fe = &est[h * HOP..(h + 1) * HOP];
        fft_c.analysis(fc, &mut sc);
        fft_e.analysis(fe, &mut se);
        let mut pc = [0.0f64; 100];
        let mut pe = [0.0f64; 100];
        let mut ec = 0.0f64;
        for k in 2..100 {
            pc[k] = f64::from(sc[k].re).powi(2) + f64::from(sc[k].im).powi(2);
            pe[k] = f64::from(se[k].re).powi(2) + f64::from(se[k].im).powi(2);
            ec += pc[k];
        }
        if ec < 1e-10 {
            continue;
        }
        // Identify top harmonic peaks from clean reference (bins exceeding 4x local median),
        // then evaluate their peak-to-valley clarity in `est` (in dB).
        let mut p_harm = 0.0f64;
        let mut p_val = 0.0f64;
        for k in 3..97 {
            let mut nb = [pc[k - 3], pc[k - 2], pc[k + 2], pc[k + 3]];
            nb.sort_by(f64::total_cmp);
            let med_c = 0.5 * (nb[1] + nb[2]);
            if pc[k] > med_c * 4.0 {
                p_harm += pe[k];
                let mut nbe = [pe[k - 3], pe[k - 2], pe[k + 2], pe[k + 3]];
                nbe.sort_by(f64::total_cmp);
                p_val += 0.5 * (nbe[1] + nbe[2]);
            }
        }
        if p_harm > 1e-14 || p_val > 1e-14 {
            let ratio = (p_harm + 1e-14) / (p_val + 1e-14);
            sum_hnr += 10.0 * ratio.log10().clamp(-20.0, 40.0);
            active += 1;
        }
    }
    if active == 0 {
        0.0
    } else {
        sum_hnr / active as f64
    }
}

/// Generate a deterministic polyphonic karaoke accompaniment pad (I-V-vi-IV triad progression)
/// at 48 kHz to stress-test singing preservation under musical background interference.
fn karaoke_pad_48k(len: usize) -> Vec<f32> {
    let chords: [[f64; 3]; 4] = [
        [261.63, 329.63, 392.00], // C major
        [196.00, 246.94, 293.66], // G major
        [220.00, 261.63, 329.63], // A minor
        [174.61, 220.00, 261.63], // F major
    ];
    let chord_len = (RATE * 3) / 2; // 1.5s per chord
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let t = i as f64 / RATE as f64;
        let ch = chords[(i / chord_len) % chords.len()];
        let mut s = 0.0f64;
        for &f in &ch {
            // Warm Rhodes/organ-like timbre: fundamental + soft 2nd & 3rd partials
            let w = 2.0 * std::f64::consts::PI * f * t;
            s += 0.55 * w.sin() + 0.25 * (2.0 * w).sin() + 0.12 * (3.0 * w).sin();
        }
        out.push(pcm((s * 0.12) as f32));
    }
    out
}

/// Audit real singing under background karaoke chord accompaniment + ambient noise (`+5 dB` & `0 dB`).
fn run_karaoke_stress(
    vanilla: &mut Filter,
    shielded: &mut Filter,
    singing_clips: &[(String, String, Vec<f32>)],
    ambient_noise: &[f32],
) -> Result<Vec<Value>> {
    let mut rows = Vec::new();
    for (fname, label, clean) in singing_clips.iter().take(8) {
        let pad = karaoke_pad_48k(clean.len());
        // Accompaniment bed = 80% harmonic chord pad + 20% ambient room noise
        let bed = mix_at_snr(&pad, ambient_noise, 12.0);
        for (tag, snr_db) in [("karaoke_5db", 5.0), ("karaoke_0db", 0.0)] {
            let inp = mix_at_snr(clean, &bed, snr_db);
            vanilla.reset()?;
            let (out_v, _) = vanilla.enhance(&inp)?;
            shielded.reset()?;
            let (out_s, _) = shielded.enhance(&inp)?;
            rows.push(json!({
                "file": fname,
                "label": label,
                "regime": tag,
                "noisy_sdr_db": si_sdr(clean, &inp)?,
                "vanilla_sdr_db": si_sdr(clean, &out_v)?,
                "shielded_sdr_db": si_sdr(clean, &out_s)?,
                "delta_sdr_db": si_sdr(clean, &out_s)? - si_sdr(clean, &out_v)?,
                "vanilla_lsd_db": lsd_db(clean, &out_v),
                "shielded_lsd_db": lsd_db(clean, &out_s),
                "vanilla_hnr_db": vocal_hnr_db(clean, &out_v),
                "shielded_hnr_db": vocal_hnr_db(clean, &out_s),
            }));
        }
    }
    Ok(rows)
}

fn max_second_diff(x: &[f32]) -> f64 {
    if x.len() < 3 {
        return 0.0;
    }
    x.windows(3)
        .map(|w| f64::from((w[2] - 2.0 * w[1] + w[0]).abs()))
        .fold(0.0f64, f64::max)
}

fn load_noise_set(
    manifest_path: &Path,
    array_key: &str,
    wav_dir: &Path,
    per_family_cap: Option<usize>,
) -> Result<Vec<(String, String, Vec<f32>)>> {
    let mut out = Vec::new();
    if !manifest_path.is_file() {
        return Ok(out);
    }
    let m: Value = serde_json::from_str(&fs::read_to_string(manifest_path)?)?;
    let Some(arr) = m[array_key].as_array() else {
        return Ok(out);
    };
    let mut fam_counts = std::collections::BTreeMap::<String, usize>::new();
    for (idx, it) in arr.iter().enumerate() {
        let fam = it["family"].as_str().unwrap_or("ood").to_owned();
        let cat = it["category"].as_str().unwrap_or("noise").to_owned();
        if let Some(cap) = per_family_cap
            && *fam_counts.get(&fam).unwrap_or(&0) >= cap
        {
            continue;
        }
        let p = wav_dir.join(format!("{idx:03}.wav"));
        if !p.is_file() {
            continue;
        }
        let Ok(n) = wav::read(&p, RATE, 10) else {
            continue;
        };
        if rms(&n) <= 1e-4 {
            continue;
        }
        *fam_counts.entry(fam.clone()).or_insert(0) += 1;
        out.push((fam, cat, n));
    }
    Ok(out)
}

fn run_leakage_audit(
    vanilla: &mut Filter,
    shielded: &mut Filter,
    clips: Vec<(String, String, Vec<f32>)>,
) -> Result<Vec<Value>> {
    let mut rows = Vec::with_capacity(clips.len());
    for (fam, cat, mut n) in clips {
        if n.len() > 5 * RATE {
            n.truncate(5 * RATE);
        }
        let r_in = rms(&n).max(1e-9);
        vanilla.reset()?;
        let (out_v, _) = vanilla.enhance(&n)?;
        shielded.reset()?;
        let (out_s, _) = shielded.enhance(&n)?;
        let att_v = 20.0 * (r_in / rms(&out_v).max(1e-9)).log10();
        let att_s = 20.0 * (r_in / rms(&out_s).max(1e-9)).log10();
        rows.push(json!({
            "family": fam,
            "category": cat,
            "vanilla_atten_db": att_v,
            "shielded_atten_db": att_s,
            "leakage_loss_db": att_v - att_s,
        }));
    }
    Ok(rows)
}

/// Dynamic composite Talk (3s) -> Sing (4s) -> Pure Noise Pause (3s) -> Sing (3s) stream audit.
fn run_dynamic_streams(
    vanilla: &mut Filter,
    shielded: &mut Filter,
    spoken: &[f32],
    singing: &[f32],
    noises: &[(String, Vec<f32>)],
) -> Result<Vec<Value>> {
    let seg_talk = &spoken[..spoken.len().min(3 * RATE)];
    let seg_sing = &singing[..singing.len().min(4 * RATE)];
    let seg_sing2 = &singing[..singing.len().min(3 * RATE)];
    let mut streams = Vec::new();
    for (ncat, npcm) in noises.iter().take(4) {
        let n_talk = mix_at_snr(seg_talk, npcm, 5.0);
        let n_sing1 = mix_at_snr(seg_sing, npcm, 5.0);
        // Scale pause noise to match the exact noise floor of the singing segment.
        let target_n_rms = rms(seg_sing) / 10_f64.powf(5.0 / 20.0);
        let n_scale = (target_n_rms / rms(npcm).max(1e-9)) as f32;
        let pause_len = 3 * RATE;
        let n_pause: Vec<f32> = (0..pause_len)
            .map(|i| pcm(npcm[i % npcm.len()] * n_scale))
            .collect();
        let n_sing2 = mix_at_snr(seg_sing2, npcm, 0.0);

        let mut composite =
            Vec::with_capacity(n_talk.len() + n_sing1.len() + n_pause.len() + n_sing2.len());
        composite.extend_from_slice(&n_talk);
        composite.extend_from_slice(&n_sing1);
        composite.extend_from_slice(&n_pause);
        composite.extend_from_slice(&n_sing2);

        vanilla.reset()?;
        let (ov, _) = vanilla.enhance(&composite)?;
        shielded.reset()?;
        let (os, _) = shielded.enhance(&composite)?;

        let i1 = n_talk.len();
        let i2 = i1 + n_sing1.len();
        let i3 = i2 + n_pause.len();

        let talk_v = si_sdr(seg_talk, &ov[..i1])?;
        let talk_s = si_sdr(seg_talk, &os[..i1])?;
        let sing1_v = si_sdr(seg_sing, &ov[i1..i2])?;
        let sing1_s = si_sdr(seg_sing, &os[i1..i2])?;
        let sing2_v = si_sdr(seg_sing2, &ov[i3..])?;
        let sing2_s = si_sdr(seg_sing2, &os[i3..])?;
        let pause_in = rms(&n_pause).max(1e-9);
        let pause_att_v = 20.0 * (pause_in / rms(&ov[i2..i3]).max(1e-9)).log10();
        let pause_att_s = 20.0 * (pause_in / rms(&os[i2..i3]).max(1e-9)).log10();
        // Check 100 ms boundary windows around all 3 transitions for click artifacts.
        let click_v = [i1, i2, i3]
            .into_iter()
            .map(|b| max_second_diff(&ov[b.saturating_sub(2400)..(b + 2400).min(ov.len())]))
            .fold(0.0f64, f64::max);
        let click_s = [i1, i2, i3]
            .into_iter()
            .map(|b| max_second_diff(&os[b.saturating_sub(2400)..(b + 2400).min(os.len())]))
            .fold(0.0f64, f64::max);

        streams.push(json!({
            "noise": ncat,
            "talk_5db_delta_sdr": talk_s - talk_v,
            "sing1_5db_vanilla_sdr": sing1_v,
            "sing1_5db_shield_sdr": sing1_s,
            "sing2_0db_vanilla_sdr": sing2_v,
            "sing2_0db_shield_sdr": sing2_s,
            "pause_vanilla_atten_db": pause_att_v,
            "pause_shield_atten_db": pause_att_s,
            "pause_leak_loss_db": pause_att_v - pause_att_s,
            "transition_max_d2_vanilla": click_v,
            "transition_max_d2_shield": click_s,
        }));
    }
    Ok(streams)
}

/// Causal 0-lookahead Multi-Band Harmonic Wiener / Comb singing-preserving spectral baseline
/// (classic Ephraim-Malah decision-directed Wiener with harmonic peak floor protection, 10 ms hop).
fn causal_harmonic_wiener_48k(inp: &[f32]) -> Vec<f32> {
    let n = inp.len();
    let hops = n / HOP;
    if hops < 2 {
        return inp.to_vec();
    }
    let mut fft_a = DFState::default();
    let mut fft_s = DFState::default();
    let mut spec = [C::default(); HOP + 1];
    let mut noise_psd = [1e-6f64; HOP + 1];
    let mut prev_post = [1.0f64; HOP + 1];
    let mut prev_gain = [1.0f64; HOP + 1];
    let mut out = vec![0.0f32; n];
    let mut synth = [0.0f32; HOP];
    let mut mag2 = [0.0f64; HOP + 1];

    for h in 0..hops {
        fft_a.analysis(&inp[h * HOP..(h + 1) * HOP], &mut spec);
        for k in 0..=HOP {
            mag2[k] = f64::from(spec[k].re).powi(2) + f64::from(spec[k].im).powi(2);
        }
        if h == 0 {
            for k in 0..=HOP {
                noise_psd[k] = (mag2[k] * 0.5).max(1e-10);
            }
        }
        // Causal local-peak harmonic comb detector (80 Hz .. 4.8 kHz -> bins 2..96 at 50 Hz/bin).
        for k in 0..=HOP {
            let is_harm_peak = (3..95).contains(&k)
                && mag2[k] > 3.2 * (0.25 * (mag2[k - 2] + mag2[k - 1] + mag2[k + 1] + mag2[k + 2]));
            let p = mag2[k].max(1e-12);
            // Causal MCRA-style noise PSD update (freeze on harmonic vocal peaks).
            let alpha_n = if is_harm_peak {
                0.996
            } else if p < noise_psd[k] {
                0.82
            } else {
                0.96
            };
            noise_psd[k] = (alpha_n * noise_psd[k] + (1.0 - alpha_n) * p).max(1e-10);
            let gamma = (p / noise_psd[k]).clamp(0.01, 1e4);
            let xi = (0.92 * prev_gain[k] * prev_gain[k] * prev_post[k]
                + 0.08 * (gamma - 1.0).max(0.0))
            .max(1e-4);
            let g_floor = if is_harm_peak { 0.35 } else { 0.08 };
            let g = (xi / (1.0 + xi)).clamp(g_floor, 1.0);
            spec[k] = C::new(spec[k].re * g as f32, spec[k].im * g as f32);
            prev_post[k] = gamma;
            prev_gain[k] = g;
        }
        fft_s.synthesis(&mut spec, &mut synth);
        // Compensate 1-hop STFT overlap-add latency (480 samples) for exact sample alignment.
        if h >= 1 {
            out[(h - 1) * HOP..h * HOP].copy_from_slice(&synth);
        }
    }
    // Flush final hop into tail.
    let mut zeros = [C::default(); HOP + 1];
    fft_s.synthesis(&mut zeros, &mut synth);
    if hops >= 1 {
        let start = (hops - 1) * HOP;
        let end = (start + HOP).min(n);
        out[start..end].copy_from_slice(&synth[..end - start]);
    }
    out
}

pub struct StudyOptions<'a> {
    pub hard: bool,
    pub holdout: bool,
    pub full_leakage: bool,
    pub dir_override: Option<&'a Path>,
    pub use_sst: bool,
    pub use_v6: bool,
    pub use_v7: bool,
    pub regular_profile: bool,
    pub export_dir: Option<&'a Path>,
}

pub fn run(assets: &Path, opts: StudyOptions<'_>) -> Result<Value> {
    let StudyOptions {
        hard,
        holdout,
        full_leakage,
        dir_override,
        use_sst,
        use_v6,
        use_v7,
        regular_profile,
        export_dir,
    } = opts;
    let vs_dir = match dir_override {
        Some(p) => p.to_path_buf(),
        None => assets.join("sota2026").join(if holdout {
            "vocalset_holdout"
        } else {
            "vocalset"
        }),
    };
    let manifest_path = vs_dir.join("manifest.json");
    let manifest: Value = serde_json::from_str(
        &fs::read_to_string(&manifest_path)
            .with_context(|| format!("Missing {}", manifest_path.display()))?,
    )?;
    let clips = manifest["clips"]
        .as_array()
        .context("Missing clips array in VocalSet manifest")?;
    ensure!(!clips.is_empty(), "No VocalSet clips found");

    let held_manifest = assets.join("phase10-manifest.json");
    let ood_manifest = assets.join("phase13-manifest.json");
    let mut noises: Vec<(String, Vec<f32>)> = Vec::new();
    for (fam, cat, n) in load_noise_set(
        &held_manifest,
        "esc50_selected",
        Path::new("runs/phase16/wavs/held_esc50"),
        None,
    )? {
        if (fam == "stationary" || fam == "transient") && noises.len() < 8 {
            noises.push((cat, n));
        }
    }
    let keychron = crate::keyboard::recording(&assets.join("keychron.wav"))?;
    if noises.is_empty() {
        noises.push(("keychron".to_owned(), keychron.clone()));
    }

    let prof = if regular_profile {
        Profile::Dfn3
    } else {
        Profile::Ll
    };
    let mut vanilla = Filter::load(assets, prof)?;
    let mut shielded = Filter::load(assets, prof)?;
    if use_v7 {
        shielded.set_singing_v7_mode(true);
    } else if use_v6 {
        shielded.set_singing_v6_mode(true);
    } else if use_sst {
        shielded.set_singing_sst_mode(true);
    } else {
        shielded.set_singing_mode(true);
    }
    if let Some(ed) = export_dir {
        fs::create_dir_all(ed)?;
    }

    let mut cases = Vec::new();
    let mut vanilla_ms = Vec::new();
    let mut shielded_ms = Vec::new();
    let mut sample_spoken: Option<Vec<f32>> = None;
    let mut sample_singing: Option<Vec<f32>> = None;
    let mut karaoke_pool: Vec<(String, String, Vec<f32>)> = Vec::new();

    for (ci, clip) in clips.iter().enumerate() {
        let fname = clip["file"].as_str().context("Missing file")?;
        let label = clip["label"].as_str().unwrap_or("unknown");
        let mut clean = wav::read(&vs_dir.join(fname), RATE, 60)?;
        if clean.len() > 6 * RATE {
            clean.truncate(6 * RATE);
        }
        if rms(&clean) < 1e-4 {
            continue;
        }
        if label == "spoken" && sample_spoken.is_none() {
            sample_spoken = Some(clean.clone());
        } else if label != "spoken" {
            if label == "belt" && sample_singing.is_none() {
                sample_singing = Some(clean.clone());
            }
            if karaoke_pool.len() < 8 {
                karaoke_pool.push((fname.to_owned(), label.to_owned(), clean.clone()));
            }
        }
        let (noise_cat, noise_pcm) = &noises[ci % noises.len()];
        let mut regimes = serde_json::Map::new();
        let regime_inputs: Vec<(&str, Vec<f32>, Vec<f32>, bool)> = if hard {
            let rev_clean = reverb_room_48k(&clean, 0.6, 0.5);
            vec![
                (
                    "snr_m5db",
                    clean.clone(),
                    mix_at_snr(&clean, noise_pcm, -5.0),
                    true,
                ),
                (
                    "reverb_0db",
                    rev_clean.clone(),
                    mix_at_snr(&rev_clean, noise_pcm, 0.0),
                    true,
                ),
                (
                    "keychron_0db",
                    clean.clone(),
                    mix_at_snr(&clean, &keychron, 0.0),
                    true,
                ),
            ]
        } else {
            vec![
                ("clean", clean.clone(), clean.clone(), false),
                (
                    "snr_5db",
                    clean.clone(),
                    mix_at_snr(&clean, noise_pcm, 5.0),
                    true,
                ),
                (
                    "snr_0db",
                    clean.clone(),
                    mix_at_snr(&clean, noise_pcm, 0.0),
                    true,
                ),
            ]
        };
        for (reg_name, target, inp, is_noisy) in regime_inputs {
            vanilla.reset()?;
            let (out_v, t_v) = vanilla.enhance(&inp)?;
            shielded.reset()?;
            let (out_s, t_s) = shielded.enhance(&inp)?;
            let out_w = causal_harmonic_wiener_48k(&inp);
            if let Some(ed) = export_dir {
                let stem = Path::new(fname)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("clip");
                let sub = ed.join(reg_name);
                fs::create_dir_all(&sub)?;
                wav::write(&sub.join(format!("{stem}_target.wav")), &target)?;
                wav::write(&sub.join(format!("{stem}_noisy.wav")), &inp)?;
                wav::write(&sub.join(format!("{stem}_vanilla.wav")), &out_v)?;
                wav::write(&sub.join(format!("{stem}_shielded.wav")), &out_s)?;
                wav::write(&sub.join(format!("{stem}_wiener.wav")), &out_w)?;
            }
            vanilla_ms.extend_from_slice(&t_v);
            shielded_ms.extend_from_slice(&t_s);

            let raw_sdr = if is_noisy {
                Some(si_sdr(&target, &inp)?)
            } else {
                None
            };
            let van_sdr = si_sdr(&target, &out_v)?;
            let wie_sdr = si_sdr(&target, &out_w)?;
            let shd_sdr = si_sdr(&target, &out_s)?;
            let van_lsd = lsd_db(&target, &out_v);
            let wie_lsd = lsd_db(&target, &out_w);
            let shd_lsd = lsd_db(&target, &out_s);
            let van_hnr = vocal_hnr_db(&target, &out_v);
            let wie_hnr = vocal_hnr_db(&target, &out_w);
            let shd_hnr = vocal_hnr_db(&target, &out_s);
            regimes.insert(
                reg_name.to_owned(),
                json!({
                    "noisy_sdr_db": raw_sdr,
                    "vanilla_sdr_db": van_sdr,
                    "wiener_sdr_db": wie_sdr,
                    "shielded_sdr_db": shd_sdr,
                    "delta_sdr_db": shd_sdr - van_sdr,
                    "delta_vs_wiener_sdr_db": shd_sdr - wie_sdr,
                    "vanilla_lsd_db": van_lsd,
                    "wiener_lsd_db": wie_lsd,
                    "shielded_lsd_db": shd_lsd,
                    "delta_lsd_db": shd_lsd - van_lsd,
                    "vanilla_hnr_db": van_hnr,
                    "wiener_hnr_db": wie_hnr,
                    "shielded_hnr_db": shd_hnr,
                    "delta_hnr_db": shd_hnr - van_hnr,
                    "vanilla_level_db": level_retention_db(&target, &out_v),
                    "shielded_level_db": level_retention_db(&target, &out_s),
                }),
            );
        }
        let singer_id = clip
            .get("singer_id")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        cases.push(json!({
            "file": fname,
            "singer_id": singer_id,
            "label": label,
            "noise": noise_cat,
            "seconds": clean.len() as f64 / RATE as f64,
            "regimes": regimes,
        }));
    }

    let noise_leakage = if full_leakage {
        run_leakage_audit(
            &mut vanilla,
            &mut shielded,
            load_noise_set(
                &held_manifest,
                "esc50_selected",
                Path::new("runs/phase16/wavs/held_esc50"),
                None,
            )?,
        )?
    } else if hard {
        run_leakage_audit(
            &mut vanilla,
            &mut shielded,
            load_noise_set(
                &held_manifest,
                "esc50_selected",
                Path::new("runs/phase16/wavs/held_esc50"),
                Some(10),
            )?,
        )?
    } else {
        Vec::new()
    };

    let ood_leakage = if full_leakage {
        run_leakage_audit(
            &mut vanilla,
            &mut shielded,
            load_noise_set(
                &ood_manifest,
                "ood_esc50",
                Path::new("runs/phase16/wavs/ood_esc50"),
                None,
            )?,
        )?
    } else {
        Vec::new()
    };

    let dynamic_streams =
        if full_leakage && let (Some(sp), Some(sg)) = (&sample_spoken, &sample_singing) {
            run_dynamic_streams(&mut vanilla, &mut shielded, sp, sg, &noises)?
        } else {
            Vec::new()
        };

    let karaoke_stress = if full_leakage && !karaoke_pool.is_empty() {
        run_karaoke_stress(&mut vanilla, &mut shielded, &karaoke_pool, &noises[0].1)?
    } else {
        Vec::new()
    };

    Ok(json!({
        "dataset": format!(
            "{} | hard={} full_leakage={}",
            if holdout { "VocalSet-Holdout (32 disjoint unseen singers, CC-BY-4.0)" } else { "VocalSet (CC-BY-4.0)" },
            hard,
            full_leakage
        ),
        "hard": hard,
        "holdout": holdout,
        "full_leakage": full_leakage,
        "n_clips": cases.len(),
        "fft_microbench_us": sst_fft_microbench(),
        "vanilla_frame_ms": stats(&vanilla_ms),
        "shielded_frame_ms": stats(&shielded_ms),
        "cases": cases,
        "noise_leakage": noise_leakage,
        "ood_leakage": ood_leakage,
        "dynamic_streams": dynamic_streams,
        "karaoke_stress": karaoke_stress,
    }))
}

/// Microbenchmark comparing 3 exact FFT routes for first-order 1024-pt SST (`5,000` hops):
/// (1) Two 1024-pt real FFTs, (2) Hermitian 1024-pt complex packing, and (3) Single-Real-FFT 3-tap.
pub fn sst_fft_microbench() -> Value {
    use audio_core::fft1024::{FFT_BINS, FFT_HALF, FFT_N, FftPlan1024};
    let plan = FftPlan1024::new();
    let inv_n = 1.0f32 / FFT_N as f32;
    let (mut x, mut h, mut dh) = ([0.0f32; FFT_N], [0.0f32; FFT_N], [0.0f32; FFT_N]);
    for n in 0..FFT_N {
        let th = std::f32::consts::TAU * n as f32 * inv_n;
        x[n] = 0.3 * (6.2 * th).sin() + 0.1 * (13.7 * th).cos();
        h[n] = 0.5 * (1.0 - th.cos());
        dh[n] = std::f32::consts::PI * inv_n * th.sin();
    }
    let iters = 5_000usize;
    let (mut re, mut im) = ([0.0f32; FFT_N], [0.0f32; FFT_N]);
    let (mut re_h, mut im_h) = ([0.0f32; FFT_HALF], [0.0f32; FFT_HALF]);
    let (mut xh, mut xdh, mut xr) = (
        [[0.0f32; 2]; FFT_BINS],
        [[0.0f32; 2]; FFT_BINS],
        [[0.0f32; 2]; FFT_BINS],
    );
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        for n in 0..FFT_N {
            re[n] = x[n] * h[n];
            im[n] = x[n] * dh[n];
        }
        plan.real_fft_1024(&re, &mut re_h, &mut im_h, &mut xh);
        plan.real_fft_1024(&im, &mut re_h, &mut im_h, &mut xdh);
        std::hint::black_box((xh[6][0], xdh[6][0]));
    }
    let two_real_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    let t1 = std::time::Instant::now();
    for _ in 0..iters {
        for n in 0..FFT_N {
            re[n] = x[n] * h[n];
            im[n] = x[n] * dh[n];
        }
        plan.dual_real_fft(&mut re, &mut im, &mut xh, &mut xdh);
        std::hint::black_box((xh[6][0], xdh[6][0]));
    }
    let herm_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
    let d_scale = std::f32::consts::PI / (2.0 * FFT_N as f32);
    let t2 = std::time::Instant::now();
    for _ in 0..iters {
        plan.real_fft_1024(&x, &mut re_h, &mut im_h, &mut xr);
        for k in 0..214 {
            let p = if k == 0 {
                [xr[1][0], -xr[1][1]]
            } else {
                xr[k - 1]
            };
            let q = xr[k + 1];
            xh[k] = [
                0.5 * xr[k][0] - 0.25 * (p[0] + q[0]),
                0.5 * xr[k][1] - 0.25 * (p[1] + q[1]),
            ];
            xdh[k] = [d_scale * (p[1] - q[1]), -d_scale * (p[0] - q[0])];
        }
        std::hint::black_box((xh[6][0], xdh[6][0]));
    }
    let single_3tap_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;
    json!({
        "iters": iters, "two_real_fft_us": two_real_us, "hermitian_complex_us": herm_us,
        "single_real_3tap_us": single_3tap_us,
        "speedup_vs_two_fft": two_real_us / single_3tap_us.max(1e-6),
        "speedup_vs_hermitian": herm_us / single_3tap_us.max(1e-6),
    })
}
