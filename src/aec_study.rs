//! Deterministic Phase 26 benchmark (`P26-1`) for Speaker-Reference Acoustic Echo Cancellation
//! (`HP-PBFDAF-AEC`, Theorem 7) coupled with `DeepFilterNet3-LL + HarmonicShield v4.1 Universal`.
//!
//! Evaluates three realistic open-speaker regimes with multi-tap room impulse responses
//! (`RT60 = 0.25 s` & `0.50 s`, 20 ms propagation delay, and soft nonlinear speaker saturation):
//!   1. Far-End Single-Talk (`20` real DNS clean clips played via speaker) -> Linear ERLE & Full ERLE.
//!   2. Double-Talk Speech (`20` disjoint real DNS speaker pairs @ 0 dB SER) -> SI-SDR (+ WAV export for STOI & DNSMOS).
//!   3. Open-Speaker Karaoke Singing (`28` unseen `VocalSet Holdout` singers + karaoke playback @ 0 dB SER)
//!      -> compares `Noisy`, `DFN3-LL`, `AEC + DFN3-LL`, and `HP-PBFDAF-AEC + DFN3-LL + HarmonicShield v4.1 Universal`
//!      across SI-SDR, LSD, HNR, and real-time `frame_ms (p50/p95)`.
use crate::{
    eval::{si_sdr, stats},
    filter::{Filter, Profile},
    wav,
};
use anyhow::{Context, Result, ensure};
use audio_core::{HOP, RATE, aec::AecFilter, aec_kalman::KalmanAecFilter, pcm};
use df::{Complex32 as C, DFState};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

fn rms(x: &[f32]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>() / x.len() as f64).sqrt()
}

/// Deterministic acoustic room echo path at 48 kHz:
/// - `delay_samples` propagation delay (default 960 = 20 ms)
/// - multi-tap exponentially decaying reflections up to 85 ms (`RT60` controlled)
/// - soft speaker nonlinearity (`tanh(drive * x) / drive`) modeling real laptop speaker distortion.
fn simulate_speaker_echo(far: &[f32], rt60_s: f64, delay_samples: usize, seed: u64) -> Vec<f32> {
    let taps_len = delay_samples + (RATE * 65) / 1000; // delay + 65 ms room impulse response tail
    let mut rir = vec![0.0f32; taps_len];
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_f = || -> f64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        u * 2.0 - 1.0
    };
    let decay = -6.907755278982137 / (rt60_s * RATE as f64);
    if delay_samples < taps_len {
        rir[delay_samples] = 0.72;
        for (i, amp) in [(140usize, 0.34f32), (310, -0.22), (590, 0.16), (920, -0.11)] {
            if delay_samples + i < taps_len {
                rir[delay_samples + i] = amp;
            }
        }
        for (idx, h) in rir.iter_mut().enumerate().skip(delay_samples + 40) {
            let dt = (idx - delay_samples) as f64;
            let env = (decay * dt).exp();
            if idx % 17 == 0 {
                *h += (next_f() * 0.08 * env) as f32;
            }
        }
    }
    // Mild laptop-speaker soft clipping nonlinearity (keeps realistic harmonic residual for DFN3).
    let nl_far: Vec<f32> = far.iter().map(|&x| (1.15 * x).tanh() / 1.15).collect();
    // Sparse convolution using non-zero taps for speed and determinism.
    let sparse: Vec<(usize, f32)> = rir
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v.abs() > 1e-6)
        .map(|(i, &v)| (i, v))
        .collect();
    let mut out = vec![0.0f32; far.len()];
    for (i, y) in out.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for &(lag, g) in &sparse {
            if i >= lag {
                acc += g * nl_far[i - lag];
            }
        }
        *y = acc;
    }
    out
}

fn mix_at_ser(near: &[f32], echo: &[f32], ser_db: f64) -> (Vec<f32>, Vec<f32>, f32) {
    let rn = rms(near).max(1e-9);
    let re = rms(echo).max(1e-9);
    let target_re = rn / 10_f64.powf(ser_db / 20.0);
    let echo_scale = (target_re / re) as f32;
    let mut mic = Vec::with_capacity(near.len());
    let mut peak = 0.0f32;
    for (&n, &e) in near.iter().zip(echo.iter()) {
        let v = n + e * echo_scale;
        peak = peak.max(v.abs());
        mic.push(v);
    }
    let att = if peak > 0.94 { 0.94 / peak } else { 1.0 };
    if att < 1.0 {
        for v in &mut mic {
            *v = pcm(*v * att);
        }
    }
    let scaled_near: Vec<f32> = near.iter().map(|&x| x * att).collect();
    (mic, scaled_near, echo_scale * att)
}

fn karaoke_pad_48k(len: usize) -> Vec<f32> {
    let chords: [[f64; 3]; 4] = [
        [261.63, 329.63, 392.00],
        [196.00, 246.94, 293.66],
        [220.00, 261.63, 329.63],
        [174.61, 220.00, 261.63],
    ];
    let mut out = vec![0.0f32; len];
    let chord_len = RATE * 2;
    for (i, slot) in out.iter_mut().enumerate() {
        let t = i as f64 / RATE as f64;
        let ch = chords[(i / chord_len) % chords.len()];
        let mut v = 0.0f64;
        for &f in &ch {
            let w = 2.0 * std::f64::consts::PI * f * t;
            v += 0.24 * w.sin() + 0.10 * (2.0 * w).sin() + 0.05 * (3.0 * w).sin();
        }
        let bass = 2.0 * std::f64::consts::PI * (ch[0] * 0.5) * t;
        let beat_phase = (t * 2.0).fract();
        let kick = (-beat_phase * 18.0).exp() * (2.0 * std::f64::consts::PI * 65.0 * t).sin();
        v += 0.22 * bass.sin() + 0.28 * kick;
        *slot = (v * 0.30) as f32;
    }
    out
}

#[derive(Debug, Clone, Copy)]
pub enum AecEngine {
    Nlms,
    KalmanLinear,
    KalmanLsa,
}

fn run_aec_offline(mic: &[f32], far: &[f32], engine: AecEngine) -> (Vec<f32>, Vec<f64>) {
    let mut nlms = AecFilter::new();
    let mut kalman = KalmanAecFilter::new(matches!(engine, AecEngine::KalmanLsa));
    let n = mic.len().min(far.len());
    let hops = n / HOP;
    let mut out = Vec::with_capacity(n);
    let mut timings = Vec::with_capacity(hops);
    let mut m_frame = [0.0f32; HOP];
    let mut f_frame = [0.0f32; HOP];
    let mut e_frame = [0.0f32; HOP];
    for h in 0..hops {
        m_frame.copy_from_slice(&mic[h * HOP..(h + 1) * HOP]);
        f_frame.copy_from_slice(&far[h * HOP..(h + 1) * HOP]);
        let t = Instant::now();
        match engine {
            AecEngine::Nlms => {
                nlms.process_hop(&m_frame, &f_frame, &mut e_frame);
            }
            AecEngine::KalmanLinear | AecEngine::KalmanLsa => {
                kalman.process_hop(&m_frame, &f_frame, &mut e_frame);
            }
        }
        timings.push(t.elapsed().as_secs_f64() * 1000.0);
        out.extend_from_slice(&e_frame);
    }
    if out.len() < n {
        out.extend_from_slice(&mic[out.len()..n]);
    }
    (out, timings)
}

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
    let mut sum = 0.0f64;
    let mut active = 0usize;
    for h in 0..hops {
        fft_c.analysis(&clean[h * HOP..(h + 1) * HOP], &mut sc);
        fft_e.analysis(&est[h * HOP..(h + 1) * HOP], &mut se);
        let ec: f64 = sc[2..200]
            .iter()
            .map(|z| f64::from(z.re).powi(2) + f64::from(z.im).powi(2))
            .sum();
        if ec < 1e-10 {
            continue;
        }
        let mut sq = 0.0f64;
        for k in 2..200 {
            let pc = (f64::from(sc[k].re).powi(2) + f64::from(sc[k].im).powi(2)).max(1e-12);
            let pe = (f64::from(se[k].re).powi(2) + f64::from(se[k].im).powi(2)).max(1e-12);
            let d = 10.0 * (pc / pe).log10();
            sq += d * d;
        }
        sum += (sq / 198.0).sqrt();
        active += 1;
    }
    if active == 0 {
        0.0
    } else {
        sum / active as f64
    }
}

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
    let mut sum = 0.0f64;
    let mut active = 0usize;
    for h in 0..hops {
        fft_c.analysis(&clean[h * HOP..(h + 1) * HOP], &mut sc);
        fft_e.analysis(&est[h * HOP..(h + 1) * HOP], &mut se);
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
        let mut p_harm = 0.0f64;
        let mut p_val = 0.0f64;
        for k in 3..97 {
            let mut nb = [pc[k - 3], pc[k - 2], pc[k + 2], pc[k + 3]];
            nb.sort_by(f64::total_cmp);
            if pc[k] > 0.5 * (nb[1] + nb[2]) * 4.0 {
                p_harm += pe[k];
                let mut nbe = [pe[k - 3], pe[k - 2], pe[k + 2], pe[k + 3]];
                nbe.sort_by(f64::total_cmp);
                p_val += 0.5 * (nbe[1] + nbe[2]);
            }
        }
        if p_harm > 1e-14 || p_val > 1e-14 {
            sum += 10.0
                * ((p_harm + 1e-14) / (p_val + 1e-14))
                    .log10()
                    .clamp(-20.0, 40.0);
            active += 1;
        }
    }
    if active == 0 {
        0.0
    } else {
        sum / active as f64
    }
}

fn sorted_wavs(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("Read directory {}", dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav")))
        .collect();
    files.sort();
    Ok(files)
}

fn trim_or_pad(x: &[f32], len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; len];
    let n = x.len().min(len);
    out[..n].copy_from_slice(&x[..n]);
    out
}

pub fn run(assets: &Path, export_dir: Option<&Path>, engine: AecEngine) -> Result<Value> {
    let dns_dir = assets.join("dns");
    let dns_files: Vec<PathBuf> = sorted_wavs(&dns_dir)?
        .into_iter()
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with("-clean.wav"))
        })
        .collect();
    ensure!(dns_files.len() >= 40, "Need at least 40 DNS clean WAVs");
    let holdout_dir = assets.join("sota2026").join("vocalset_holdout");
    let vocal_files = sorted_wavs(&holdout_dir)?;
    ensure!(
        vocal_files.len() >= 28,
        "Need at least 28 VocalSet holdout WAVs in {}",
        holdout_dir.display()
    );

    if let Some(dir) = export_dir {
        fs::create_dir_all(dir.join("speech_dt"))?;
        fs::create_dir_all(dir.join("karaoke_dt"))?;
    }

    let mut dfn_plain = Filter::load(assets, Profile::Ll)?;
    dfn_plain.set_singing_mode(false);
    let mut dfn_univ = Filter::load(assets, Profile::Ll)?;
    dfn_univ.set_singing_mode(true);

    // 1. Far-End Single-Talk (n = 20, alternating RT60 = 0.25s and 0.50s)
    let mut linear_erle = Vec::with_capacity(20);
    let mut full_erle = Vec::with_capacity(20);
    let mut aec_frame_ms = Vec::new();
    for (idx, path) in dns_files.iter().take(20).enumerate() {
        let far = trim_or_pad(&wav::read(path, RATE, 60)?, RATE * 5);
        let rt60 = if idx % 2 == 0 { 0.25 } else { 0.50 };
        let mic = simulate_speaker_echo(&far, rt60, 960, 1000 + idx as u64);
        let (lin, tm) = run_aec_offline(&mic, &far, engine);
        aec_frame_ms.extend_from_slice(&tm);
        dfn_univ.reset()?;
        let (full, _) = dfn_univ.enhance(&lin)?;
        // Measure steady-state ERLE over [1.5s..5.0s] after initial convergence.
        let s0 = (RATE * 3) / 2;
        let e_mic = rms(&mic[s0..]).powi(2).max(1e-12);
        let e_lin = rms(&lin[s0..]).powi(2).max(1e-12);
        let e_full = rms(&full[s0..]).powi(2).max(1e-12);
        linear_erle.push(10.0 * (e_mic / e_lin).log10());
        full_erle.push(10.0 * (e_mic / e_full).log10());
    }

    // 1b. Long-Delay Real-Laptop / USB-Audio Single-Talk Stress (`n = 10`, `130 ms = 6240 samples` delay,
    //     beyond the 120 ms PBFDAF tail -> strictly tests zero-alloc causal bulk-delay alignment!).
    let mut long130_lin_erle = Vec::with_capacity(10);
    let mut long130_full_erle = Vec::with_capacity(10);
    for (idx, path) in dns_files.iter().take(10).enumerate() {
        let far = trim_or_pad(&wav::read(path, RATE, 60)?, RATE * 5);
        let rt60 = if idx % 2 == 0 { 0.25 } else { 0.50 };
        let mic = simulate_speaker_echo(&far, rt60, 6240, 4000 + idx as u64);
        let (lin, _) = run_aec_offline(&mic, &far, engine);
        dfn_univ.reset()?;
        let (full, _) = dfn_univ.enhance(&lin)?;
        // Measure converged steady-state ERLE over [2.2s..5.0s] after bulk-delay lock + PBFDAF converge.
        let s0 = (RATE * 22) / 10;
        let e_mic = rms(&mic[s0..]).powi(2).max(1e-12);
        let e_lin = rms(&lin[s0..]).powi(2).max(1e-12);
        let e_full = rms(&full[s0..]).powi(2).max(1e-12);
        long130_lin_erle.push(10.0 * (e_mic / e_lin).log10());
        long130_full_erle.push(10.0 * (e_mic / e_full).log10());
    }

    // 2. Double-Talk Speech (n = 20 disjoint pairs @ 0 dB SER; far plays 1.5s lead-in for realistic
    //    room identification, followed by simultaneous near+far double-talk over [1.5s..5.5s]).
    let mut dt_noisy_sdr = Vec::with_capacity(20);
    let mut dt_dfn_sdr = Vec::with_capacity(20);
    let mut dt_aec_dfn_sdr = Vec::with_capacity(20);
    let mut dt_aec_univ_sdr = Vec::with_capacity(20);
    for idx in 0..20 {
        let near_raw = trim_or_pad(&wav::read(&dns_files[idx], RATE, 60)?, RATE * 4);
        let far_raw = trim_or_pad(&wav::read(&dns_files[20 + idx], RATE, 60)?, RATE * 6);
        let lead = (RATE * 3) / 2;
        let total = lead + near_raw.len();
        let mut near = vec![0.0f32; total];
        near[lead..].copy_from_slice(&near_raw);
        let far = &far_raw[..total];
        let rt60 = if idx % 2 == 0 { 0.25 } else { 0.50 };
        let echo = simulate_speaker_echo(far, rt60, 960, 2000 + idx as u64);
        // Scale echo relative to active near segment at 0 dB SER
        let rn = rms(&near[lead..]).max(1e-9);
        let re = rms(&echo[lead..]).max(1e-9);
        let scale = (rn / re) as f32;
        let mut mic = vec![0.0f32; total];
        let mut peak = 0.0f32;
        for i in 0..total {
            mic[i] = near[i] + echo[i] * scale;
            peak = peak.max(mic[i].abs());
        }
        let att = if peak > 0.94 { 0.94 / peak } else { 1.0 };
        for v in &mut mic {
            *v = pcm(*v * att);
        }
        let near_s: Vec<f32> = near.iter().map(|&x| x * att).collect();

        dfn_plain.reset()?;
        let (y_dfn, _) = dfn_plain.enhance(&mic)?;
        let (lin, _) = run_aec_offline(&mic, far, engine);
        dfn_plain.reset()?;
        let (y_aec_dfn, _) = dfn_plain.enhance(&lin)?;
        dfn_univ.reset()?;
        let (y_aec_univ, _) = dfn_univ.enhance(&lin)?;

        dt_noisy_sdr.push(si_sdr(&near_s[lead..], &mic[lead..])?);
        dt_dfn_sdr.push(si_sdr(&near_s[lead..], &y_dfn[lead..])?);
        dt_aec_dfn_sdr.push(si_sdr(&near_s[lead..], &y_aec_dfn[lead..])?);
        dt_aec_univ_sdr.push(si_sdr(&near_s[lead..], &y_aec_univ[lead..])?);

        if let Some(dir) = export_dir {
            let sub = dir.join("speech_dt");
            let tag = format!("pair_{idx:02}");
            wav::write_f32_at_rate(
                &sub.join(format!("{tag}_clean.wav")),
                RATE as u32,
                &near_s[lead..],
            )?;
            wav::write_f32_at_rate(
                &sub.join(format!("{tag}_noisy.wav")),
                RATE as u32,
                &mic[lead..],
            )?;
            wav::write_f32_at_rate(
                &sub.join(format!("{tag}_dfn3.wav")),
                RATE as u32,
                &y_dfn[lead..],
            )?;
            wav::write_f32_at_rate(
                &sub.join(format!("{tag}_aec_univ.wav")),
                RATE as u32,
                &y_aec_univ[lead..],
            )?;
        }
    }

    // 3. Open-Speaker Karaoke Double-Talk Singing (28 unseen VocalSet Holdout singers @ 0 dB SER)
    let mut k_noisy_sdr = Vec::with_capacity(28);
    let mut k_dfn_sdr = Vec::with_capacity(28);
    let mut k_aec_dfn_sdr = Vec::with_capacity(28);
    let mut k_aec_univ_sdr = Vec::with_capacity(28);
    let mut k_dfn_lsd = Vec::with_capacity(28);
    let mut k_aec_dfn_lsd = Vec::with_capacity(28);
    let mut k_aec_univ_lsd = Vec::with_capacity(28);
    let mut k_dfn_hnr = Vec::with_capacity(28);
    let mut k_aec_univ_hnr = Vec::with_capacity(28);
    let mut k_wins_vs_dfn = 0usize;
    let mut k_wins_vs_aec_dfn = 0usize;

    let karaoke_master = karaoke_pad_48k(RATE * 10);
    for (idx, path) in vocal_files.iter().take(28).enumerate() {
        let vocal = wav::read(path, RATE, 60)?;
        let vlen = vocal.len().min(RATE * 5);
        let lead = (RATE * 3) / 2;
        let total = lead + vlen;
        let mut near = vec![0.0f32; total];
        near[lead..].copy_from_slice(&vocal[..vlen]);
        let far = &karaoke_master[..total];
        let rt60 = if idx % 2 == 0 { 0.25 } else { 0.50 };
        let echo = simulate_speaker_echo(far, rt60, 960, 3000 + idx as u64);
        let (mic, near_s, _) = {
            let (m, n, sc) = mix_at_ser(&near[lead..], &echo[lead..], 0.0);
            let mut full_m = vec![0.0f32; total];
            let mut full_n = vec![0.0f32; total];
            for i in 0..lead {
                full_m[i] = pcm(echo[i] * sc);
            }
            full_m[lead..].copy_from_slice(&m);
            full_n[lead..].copy_from_slice(&n);
            (full_m, full_n, sc)
        };

        dfn_plain.reset()?;
        let (y_dfn, _) = dfn_plain.enhance(&mic)?;
        let (lin, _) = run_aec_offline(&mic, far, engine);
        dfn_plain.reset()?;
        let (y_aec_dfn, _) = dfn_plain.enhance(&lin)?;
        dfn_univ.reset()?;
        let (y_aec_univ, _) = dfn_univ.enhance(&lin)?;

        let s_noisy = si_sdr(&near_s[lead..], &mic[lead..])?;
        let s_dfn = si_sdr(&near_s[lead..], &y_dfn[lead..])?;
        let s_aec_dfn = si_sdr(&near_s[lead..], &y_aec_dfn[lead..])?;
        let s_aec_univ = si_sdr(&near_s[lead..], &y_aec_univ[lead..])?;

        k_noisy_sdr.push(s_noisy);
        k_dfn_sdr.push(s_dfn);
        k_aec_dfn_sdr.push(s_aec_dfn);
        k_aec_univ_sdr.push(s_aec_univ);
        k_dfn_lsd.push(lsd_db(&near_s[lead..], &y_dfn[lead..]));
        k_aec_dfn_lsd.push(lsd_db(&near_s[lead..], &y_aec_dfn[lead..]));
        k_aec_univ_lsd.push(lsd_db(&near_s[lead..], &y_aec_univ[lead..]));
        k_dfn_hnr.push(vocal_hnr_db(&near_s[lead..], &y_dfn[lead..]));
        k_aec_univ_hnr.push(vocal_hnr_db(&near_s[lead..], &y_aec_univ[lead..]));
        if s_aec_univ > s_dfn {
            k_wins_vs_dfn += 1;
        }
        if s_aec_univ > s_aec_dfn {
            k_wins_vs_aec_dfn += 1;
        }

        if let Some(dir) = export_dir
            && idx < 12
        {
            let sub = dir.join("karaoke_dt");
            let tag = format!("singer_{idx:02}");
            wav::write_f32_at_rate(
                &sub.join(format!("{tag}_clean.wav")),
                RATE as u32,
                &near_s[lead..],
            )?;
            wav::write_f32_at_rate(
                &sub.join(format!("{tag}_noisy.wav")),
                RATE as u32,
                &mic[lead..],
            )?;
            wav::write_f32_at_rate(
                &sub.join(format!("{tag}_dfn3.wav")),
                RATE as u32,
                &y_dfn[lead..],
            )?;
            wav::write_f32_at_rate(
                &sub.join(format!("{tag}_aec_dfn3.wav")),
                RATE as u32,
                &y_aec_dfn[lead..],
            )?;
            wav::write_f32_at_rate(
                &sub.join(format!("{tag}_aec_univ.wav")),
                RATE as u32,
                &y_aec_univ[lead..],
            )?;
        }
    }

    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    Ok(json!({
        "single_talk_far_end": {
            "n": linear_erle.len(),
            "linear_erle_db": stats(&linear_erle),
            "full_aec_dfn3_erle_db": stats(&full_erle),
            "mean_linear_erle_db": mean(&linear_erle),
            "mean_full_erle_db": mean(&full_erle),
        },
        "long_delay_130ms_stress": {
            "n": long130_lin_erle.len(),
            "delay_ms": 130.0,
            "mean_linear_erle_db": mean(&long130_lin_erle),
            "mean_full_erle_db": mean(&long130_full_erle),
            "linear_erle_db": stats(&long130_lin_erle),
            "full_erle_db": stats(&long130_full_erle),
        },
        "double_talk_speech_0db": {
            "n": dt_noisy_sdr.len(),
            "noisy_si_sdr_db": mean(&dt_noisy_sdr),
            "dfn3_only_si_sdr_db": mean(&dt_dfn_sdr),
            "aec_dfn3_si_sdr_db": mean(&dt_aec_dfn_sdr),
            "aec_universal_si_sdr_db": mean(&dt_aec_univ_sdr),
            "gain_vs_noisy_db": mean(&dt_aec_univ_sdr) - mean(&dt_noisy_sdr),
            "gain_vs_dfn3_db": mean(&dt_aec_univ_sdr) - mean(&dt_dfn_sdr),
        },
        "karaoke_double_talk_holdout_0db": {
            "n": k_noisy_sdr.len(),
            "noisy_si_sdr_db": mean(&k_noisy_sdr),
            "dfn3_only_si_sdr_db": mean(&k_dfn_sdr),
            "aec_dfn3_no_shield_si_sdr_db": mean(&k_aec_dfn_sdr),
            "aec_universal_si_sdr_db": mean(&k_aec_univ_sdr),
            "gain_vs_dfn3_db": mean(&k_aec_univ_sdr) - mean(&k_dfn_sdr),
            "gain_vs_aec_dfn3_db": mean(&k_aec_univ_sdr) - mean(&k_aec_dfn_sdr),
            "wins_vs_dfn3": format!("{k_wins_vs_dfn}/{}", k_noisy_sdr.len()),
            "wins_vs_aec_dfn3": format!("{k_wins_vs_aec_dfn}/{}", k_noisy_sdr.len()),
            "dfn3_lsd_db": mean(&k_dfn_lsd),
            "aec_dfn3_lsd_db": mean(&k_aec_dfn_lsd),
            "aec_universal_lsd_db": mean(&k_aec_univ_lsd),
            "dfn3_hnr_db": mean(&k_dfn_hnr),
            "aec_universal_hnr_db": mean(&k_aec_univ_hnr),
        },
        "aec_frame_ms": stats(&aec_frame_ms),
    }))
}

/// Phase 30 (`P30-2a`): Evaluate frozen `HP-PBFDAF-AEC` (`core/src/aec.rs`) on genuine
/// real-room hardware recordings from Microsoft ICASSP 2023 AEC Challenge (`blind_test_set_icassp2023`).
pub fn run_real_aec(
    assets: &Path,
    real_dir: &Path,
    export_dir: Option<&Path>,
    engine: AecEngine,
) -> Result<Value> {
    let manifest_p = real_dir.join("manifest.json");
    let manifest: Value = serde_json::from_str(
        &fs::read_to_string(&manifest_p)
            .with_context(|| format!("Missing {}", manifest_p.display()))?,
    )?;
    let pairs = manifest["pairs"]
        .as_array()
        .context("Missing pairs array in real AEC manifest")?;
    ensure!(!pairs.is_empty(), "Empty real AEC manifest");

    if let Some(dir) = export_dir {
        for sub in ["farend-singletalk", "doubletalk", "nearend-singletalk"] {
            fs::create_dir_all(dir.join(sub))?;
        }
    }

    let mut dfn3 = Filter::load(assets, Profile::Ll)?;
    let mut univ = Filter::load(assets, Profile::Ll)?;
    univ.set_singing_mode(true);

    let mut frame_ms = Vec::new();
    let mut fe_rows = Vec::new();
    let mut dt_rows = Vec::new();
    let mut ne_rows = Vec::new();

    for pair in pairs {
        let id = pair["id"].as_str().unwrap_or("unknown");
        let cat = pair["category"].as_str().unwrap_or("unknown");
        let lpb_rel = pair["lpb_rel"].as_str().context("Missing lpb_rel")?;
        let mic_rel = pair["mic_rel"].as_str().context("Missing mic_rel")?;
        let has_mv = pair["has_movement"].as_bool().unwrap_or(false);

        let lpb = wav::read(&real_dir.join(lpb_rel), RATE, 120)?;
        let mic = wav::read(&real_dir.join(mic_rel), RATE, 120)?;
        let n = lpb.len().min(mic.len()).min(15 * RATE);
        let lpb = &lpb[..n];
        let mic = &mic[..n];

        let (aec_out, t_aec) = run_aec_offline(mic, lpb, engine);
        frame_ms.extend_from_slice(&t_aec);
        dfn3.reset()?;
        let (y_dfn, _) = dfn3.enhance(mic)?;
        dfn3.reset()?;
        let (y_aec_dfn, _) = dfn3.enhance(&aec_out)?;
        univ.reset()?;
        let (y_aec_univ, _) = univ.enhance(&aec_out)?;

        // Measure converged steady-state window after initial 1.0 s bulk-delay & NLMS acquisition.
        let lead = (RATE).min(n / 4);
        let m_rms = rms(&mic[lead..]).max(1e-9);
        let a_rms = rms(&aec_out[lead..]).max(1e-9);
        let d_rms = rms(&y_dfn[lead..]).max(1e-9);
        let ad_rms = rms(&y_aec_dfn[lead..]).max(1e-9);
        let au_rms = rms(&y_aec_univ[lead..]).max(1e-9);

        if let Some(dir) = export_dir {
            let sub = dir.join(cat);
            wav::write_f32_at_rate(
                &sub.join(format!("{id}_mic.wav")),
                RATE as u32,
                &mic[lead..],
            )?;
            wav::write_f32_at_rate(
                &sub.join(format!("{id}_aec.wav")),
                RATE as u32,
                &aec_out[lead..],
            )?;
            wav::write_f32_at_rate(
                &sub.join(format!("{id}_dfn3.wav")),
                RATE as u32,
                &y_dfn[lead..],
            )?;
            wav::write_f32_at_rate(
                &sub.join(format!("{id}_aec_dfn3.wav")),
                RATE as u32,
                &y_aec_dfn[lead..],
            )?;
            wav::write_f32_at_rate(
                &sub.join(format!("{id}_aec_univ.wav")),
                RATE as u32,
                &y_aec_univ[lead..],
            )?;
        }

        match cat {
            "farend-singletalk" => {
                // Compute ERLE over active far-end echo frames (mic hop RMS > 10% of clip RMS).
                let mut e_in = 0.0f64;
                let mut e_aec = 0.0f64;
                let mut e_dfn = 0.0f64;
                let mut e_ad = 0.0f64;
                let mut e_au = 0.0f64;
                let thr = 0.10 * m_rms;
                for off in (lead..n.saturating_sub(HOP)).step_by(HOP) {
                    if rms(&mic[off..off + HOP]) >= thr {
                        for j in off..off + HOP {
                            e_in += f64::from(mic[j]).powi(2);
                            e_aec += f64::from(aec_out[j]).powi(2);
                            e_dfn += f64::from(y_dfn[j]).powi(2);
                            e_ad += f64::from(y_aec_dfn[j]).powi(2);
                            e_au += f64::from(y_aec_univ[j]).powi(2);
                        }
                    }
                }
                let erle_lin = 10.0 * (e_in.max(1e-12) / e_aec.max(1e-12)).log10();
                let erle_dfn = 10.0 * (e_in.max(1e-12) / e_dfn.max(1e-12)).log10();
                let erle_ad = 10.0 * (e_in.max(1e-12) / e_ad.max(1e-12)).log10();
                let erle_au = 10.0 * (e_in.max(1e-12) / e_au.max(1e-12)).log10();
                fe_rows.push(json!({
                    "id": id,
                    "seconds": n as f64 / RATE as f64,
                    "linear_erle_db": erle_lin,
                    "dfn3_only_erle_db": erle_dfn,
                    "aec_dfn3_erle_db": erle_ad,
                    "aec_univ_erle_db": erle_au,
                }));
            }
            "nearend-singletalk" => {
                // When far-end loopback is digitally silent, `AecFilter` passes near-end mic
                // bit-identically (zero error -> cap finite SI-SDR at 60.0 dB for JSON/stats).
                let diff_e: f64 = mic[lead..]
                    .iter()
                    .zip(&aec_out[lead..])
                    .map(|(&a, &b)| f64::from(a - b).powi(2))
                    .sum();
                let sdr_aec = if diff_e < 1e-12 {
                    60.0
                } else {
                    si_sdr(&mic[lead..], &aec_out[lead..])
                        .unwrap_or(60.0)
                        .min(60.0)
                };
                let level_diff_db = 20.0 * (a_rms / m_rms).log10();
                ne_rows.push(json!({
                    "id": id,
                    "seconds": n as f64 / RATE as f64,
                    "aec_preservation_si_sdr_db": sdr_aec,
                    "aec_level_delta_db": level_diff_db,
                }));
            }
            _ => {
                dt_rows.push(json!({
                    "id": id,
                    "has_movement": has_mv,
                    "seconds": n as f64 / RATE as f64,
                    "rms_reduction_aec_db": 20.0 * (m_rms / a_rms).log10(),
                    "rms_reduction_dfn3_db": 20.0 * (m_rms / d_rms).log10(),
                    "rms_reduction_aec_dfn3_db": 20.0 * (m_rms / ad_rms).log10(),
                    "rms_reduction_aec_univ_db": 20.0 * (m_rms / au_rms).log10(),
                }));
            }
        }
    }

    let col = |rows: &[Value], key: &str| -> Vec<f64> {
        rows.iter().filter_map(|r| r[key].as_f64()).collect()
    };
    Ok(json!({
        "dataset": manifest["dataset"],
        "n_pairs": pairs.len(),
        "aec_frame_ms": stats(&frame_ms),
        "farend_singletalk": {
            "n": fe_rows.len(),
            "linear_erle_db": stats(&col(&fe_rows, "linear_erle_db")),
            "dfn3_only_erle_db": stats(&col(&fe_rows, "dfn3_only_erle_db")),
            "aec_dfn3_erle_db": stats(&col(&fe_rows, "aec_dfn3_erle_db")),
            "aec_univ_erle_db": stats(&col(&fe_rows, "aec_univ_erle_db")),
            "cases": fe_rows,
        },
        "nearend_singletalk": {
            "n": ne_rows.len(),
            "aec_preservation_si_sdr_db": stats(&col(&ne_rows, "aec_preservation_si_sdr_db")),
            "aec_level_delta_db": stats(&col(&ne_rows, "aec_level_delta_db")),
            "cases": ne_rows,
        },
        "doubletalk": {
            "n": dt_rows.len(),
            "rms_reduction_aec_db": stats(&col(&dt_rows, "rms_reduction_aec_db")),
            "rms_reduction_aec_dfn3_db": stats(&col(&dt_rows, "rms_reduction_aec_dfn3_db")),
            "cases": dt_rows,
        },
    }))
}
