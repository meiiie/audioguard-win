use crate::{
    filter::{Filter, Profile},
    speech::{MAX_SEC, Provider, SR, Speech},
    streaming_gate::{StreamingCausalGate, decode_with_conformal_guard},
    wav,
};
use anyhow::{Result, ensure};
use audio_core::{HOP, RATE, resample};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};

pub fn peak_mib() -> Result<f64> {
    use windows_sys::Win32::System::{
        ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS},
        Threading::GetCurrentProcess,
    };
    let mut counters = PROCESS_MEMORY_COUNTERS::default();
    let size = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    // SAFETY: current-process pseudo handle, exclusive output buffer of given size.
    if unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) } == 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(counters.PeakWorkingSetSize as f64 / 1048576.)
}

fn elapsed(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}

pub fn stats(values: &[f64]) -> Value {
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    let n = ordered.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let sd = (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n).sqrt();
    let q = |p: f64| ordered[(p * n).ceil() as usize - 1];
    json!({"n":values.len(),"mean":mean,"std":sd,"min":ordered[0],"p50":q(0.5),"p95":q(0.95),"p99":q(0.99),"p999":q(0.999),"max":q(1.)})
}

pub fn file(
    assets: &Path,
    profile: Profile,
    source: &Path,
    out: &Path,
    singing: bool,
) -> Result<Value> {
    let input = wav::read(source, RATE, 300)?;
    let mut filter = Filter::load(assets, profile)?;
    filter.set_singing_mode(singing);
    let (output, times) = filter.enhance(&input)?;
    wav::write(out, &output)?;
    Ok(
        json!({"sample_rate":RATE,"samples":output.len(),"profile":profile,"singing":singing,
        "compensated_samples":profile.delay(),"frame_ms":stats(&times),"peak_mib":peak_mib()?}),
    )
}

/// Multi-threaded batch `DFN3` enhancer reading a JSON array of `[src, dst]` WAV pairs.
pub fn enhance_batch(
    assets: &Path,
    profile: Profile,
    pairs_json: &Path,
    workers: usize,
    use_v6: bool,
    use_v7: bool,
    rate48: bool,
) -> Result<Value> {
    let raw = std::fs::read_to_string(pairs_json)?;
    let pairs: Vec<[String; 2]> = serde_json::from_str(&raw)?;
    let total = pairs.len();
    let n_threads = workers.clamp(1, 8).min(total.max(1));
    let chunk_size = total.div_ceil(n_threads);
    let t0 = Instant::now();
    let mut all_ms: Vec<f64> = Vec::with_capacity(total);
    let mut all_hop_ms: Vec<f64> = Vec::new();
    let results: Result<Vec<(Vec<f64>, Vec<f64>)>> = std::thread::scope(|s| {
        let handles: Vec<_> = pairs
            .chunks(chunk_size)
            .map(|chunk| {
                s.spawn(move || -> Result<(Vec<f64>, Vec<f64>)> {
                    let mut filter = Filter::load(assets, profile)?;
                    if use_v7 {
                        filter.set_singing_v7_mode(true);
                    } else if use_v6 {
                        filter.set_singing_v6_mode(true);
                    }
                    let mut local_ms = Vec::with_capacity(chunk.len());
                    let mut local_hops = Vec::new();
                    for pair in chunk {
                        let dst = Path::new(&pair[1]);
                        if dst.is_file() {
                            local_ms.push(0.0);
                            continue;
                        }
                        if let Some(parent) = dst.parent() {
                            std::fs::create_dir_all(parent)?;
                        }
                        let input = wav::read(Path::new(&pair[0]), RATE, 60)?;
                        filter.reset()?;
                        let ts = Instant::now();
                        let (out48, hop_ms) = filter.enhance(&input)?;
                        local_ms.push(elapsed(ts));
                        local_hops.extend_from_slice(&hop_ms);
                        if rate48 {
                            wav::write(dst, &out48)?;
                        } else {
                            let out16 = resample(&out48, RATE, SR);
                            wav::write_f32_at_rate(dst, SR as u32, &out16)?;
                        }
                    }
                    Ok((local_ms, local_hops))
                })
            })
            .collect();
        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            out.push(h.join().map_err(|_| anyhow::anyhow!("worker panicked"))??);
        }
        Ok(out)
    });
    for (v, h) in results? {
        all_ms.extend(v);
        all_hop_ms.extend(h);
    }
    let nonzero: Vec<f64> = all_ms.into_iter().filter(|&m| m > 0.0).collect();
    let ms_stats = if nonzero.is_empty() {
        json!({"n": 0})
    } else {
        stats(&nonzero)
    };
    let hop_stats = if all_hop_ms.is_empty() {
        json!({"n": 0})
    } else {
        stats(&all_hop_ms)
    };
    Ok(json!({
        "total": total,
        "processed": nonzero.len(),
        "wall_s": t0.elapsed().as_secs_f64(),
        "clip_ms": ms_stats,
        "frame_ms": hop_stats,
        "fft_microbench_us": crate::singing_study::sst_fft_microbench(),
        "v7_microbench_us": audio_core::mrtsrc::benchmark_v7_us_per_hop(5_000),
    }))
}

/// Model-agnostic pure-Rust `HarmonicShield v7` post-plugin batch runner for ANY external causal
/// 48 kHz denoiser (e.g., Xiph `RNNoise 48 kHz`). Input JSON is an array of `[noisy, enh, out]`
/// WAV paths. Reuses `DFState` exact-PR Vorbis-960 analysis/synthesis and frozen `HarmonicShieldV7`.
pub fn v7_plugin_batch(triples_json: &Path, workers: usize) -> Result<Value> {
    use audio_core::mrtsrc::{HarmonicShieldV7, MR_BINS};
    use df::{Complex32 as C, DFState};
    let raw = std::fs::read_to_string(triples_json)?;
    let triples: Vec<[String; 3]> = serde_json::from_str(&raw)?;
    let total = triples.len();
    let n_threads = workers.clamp(1, 8).min(total.max(1));
    let chunk_size = total.div_ceil(n_threads);
    let t0 = Instant::now();
    let processed_counts: Result<Vec<usize>> = std::thread::scope(|s| {
        let handles: Vec<_> = triples
            .chunks(chunk_size)
            .map(|chunk| {
                s.spawn(move || -> Result<usize> {
                    let mut v7 = HarmonicShieldV7::new_vorbis();
                    let mut fft_in = DFState::default();
                    let mut fft_en = DFState::default();
                    let mut fft_out = DFState::default();
                    let mut spec_in = [C::default(); MR_BINS];
                    let mut spec_en = [C::default(); MR_BINS];
                    let mut done = 0usize;
                    for triple in chunk {
                        let dst = Path::new(&triple[2]);
                        if dst.is_file() {
                            continue;
                        }
                        if let Some(parent) = dst.parent() {
                            std::fs::create_dir_all(parent)?;
                        }
                        let noisy = wav::read(Path::new(&triple[0]), RATE, 60)?;
                        let enh = wav::read(Path::new(&triple[1]), RATE, 60)?;
                        let n = noisy.len().min(enh.len());
                        let n_hops = n.div_ceil(HOP);
                        v7.reset();
                        fft_in.reset();
                        fft_en.reset();
                        fft_out.reset();
                        let mut out = Vec::with_capacity((n_hops + 1) * HOP);
                        let mut hop_n = [0.0f32; HOP];
                        let mut hop_e = [0.0f32; HOP];
                        let mut synth = [0.0f32; HOP];
                        for h in 0..n_hops {
                            hop_n.fill(0.0);
                            hop_e.fill(0.0);
                            let st = h * HOP;
                            let end = (st + HOP).min(n);
                            hop_n[..end - st].copy_from_slice(&noisy[st..end]);
                            hop_e[..end - st].copy_from_slice(&enh[st..end]);
                            fft_in.analysis(&hop_n, &mut spec_in);
                            fft_en.analysis(&hop_e, &mut spec_en);
                            let raw_pairs: [[f32; 2]; MR_BINS] =
                                std::array::from_fn(|i| [spec_in[i].re, spec_in[i].im]);
                            let mut enh_pairs: [[f32; 2]; MR_BINS] =
                                std::array::from_fn(|i| [spec_en[i].re, spec_en[i].im]);
                            let _ = v7.process_frame(&hop_n, &raw_pairs, &mut enh_pairs);
                            for (d, src) in spec_en.iter_mut().zip(&enh_pairs) {
                                *d = C::new(src[0], src[1]);
                            }
                            spec_en[0].im = 0.0;
                            spec_en[HOP].im = 0.0;
                            fft_out.synthesis(&mut spec_en, &mut synth);
                            out.extend_from_slice(&synth);
                        }
                        // Flush exact 1-hop Vorbis OLA tail
                        spec_en.fill(C::default());
                        fft_out.synthesis(&mut spec_en, &mut synth);
                        out.extend_from_slice(&synth);
                        let aligned: Vec<f32> = out[HOP..HOP + n]
                            .iter()
                            .map(|&v| audio_core::pcm(v))
                            .collect();
                        wav::write(dst, &aligned)?;
                        done += 1;
                    }
                    Ok(done)
                })
            })
            .collect();
        let mut counts = Vec::with_capacity(handles.len());
        for h in handles {
            counts.push(h.join().map_err(|_| anyhow::anyhow!("worker panicked"))??);
        }
        Ok(counts)
    });
    let processed: usize = processed_counts?.into_iter().sum();
    Ok(json!({
        "total": total,
        "processed": processed,
        "wall_s": t0.elapsed().as_secs_f64(),
        "v7_microbench_us": audio_core::mrtsrc::benchmark_v7_us_per_hop(5_000),
    }))
}

pub fn transcribe(
    assets: &Path,
    provider: Provider,
    lang: &str,
    path: &Path,
    runs: u16,
    retry_mix: bool,
    smart_gate: bool,
) -> Result<Value> {
    if matches!(
        provider,
        Provider::CohereNano | Provider::ChunkformerVi | Provider::AutoVi
    ) {
        let original = smart_gate
            .then(|| wav::read(path, RATE, MAX_SEC))
            .transpose()?;
        let samples = match &original {
            Some(audio) => resample(audio, RATE, SR),
            None => wav::read(path, SR, MAX_SEC)?,
        };
        let t = Instant::now();
        let mut bridge = match provider {
            Provider::ChunkformerVi => {
                crate::cohere_bridge::CohereBridge::spawn_chunkformer(lang, !smart_gate)?
            }
            Provider::AutoVi => {
                crate::cohere_bridge::CohereBridge::spawn_auto_vi(lang, !smart_gate)?
            }
            _ => crate::cohere_bridge::CohereBridge::spawn(lang, !smart_gate)?,
        };
        let mut gate = smart_gate
            .then(|| StreamingCausalGate::load(assets))
            .transpose()?;
        let init = elapsed(t);
        let mut times = Vec::new();
        let mut texts = Vec::new();
        let mut causal_rescues = 0usize;
        let mut guard_blocked = 0usize;
        for _ in 0..runs {
            let t = Instant::now();
            let admitted = if let (Some(g), Some(input)) = (&mut gate, &original) {
                let out = g.evaluate_clip(input)?;
                causal_rescues += usize::from(out.causal_rescued);
                out.admitted
            } else {
                true
            };
            let text = if admitted {
                let rep = bridge.decode(&samples)?;
                guard_blocked += usize::from(rep.blocked_hallucination);
                rep.text
            } else {
                String::new()
            };
            texts.push(text);
            times.push(elapsed(t));
        }
        return Ok(json!({
            "provider_requested": format!("{provider:?}"),
            "lang": lang,
            "smart_gate": smart_gate,
            "spg_subspace": bridge.spg_subspace,
            "init_ms": init,
            "audio_seconds": samples.len() as f64 / SR as f64,
            "causal_rescues": causal_rescues,
            "guard_blocked": guard_blocked,
            "decode_ms": stats(&times),
            "ms": times,
            "texts": texts,
            "peak_mib": peak_mib()?
        }));
    }
    let original = (retry_mix || smart_gate)
        .then(|| wav::read(path, RATE, MAX_SEC))
        .transpose()?;
    let samples = match &original {
        Some(audio) => resample(audio, RATE, SR),
        None => wav::read(path, SR, MAX_SEC)?,
    };
    let t = Instant::now();
    let speech = Speech::load(assets, provider, lang)?;
    let mut retry = crate::speech::retry_filter(assets, provider, retry_mix && !smart_gate)?;
    let mut gate = smart_gate
        .then(|| StreamingCausalGate::load(assets))
        .transpose()?;
    let mut retries = 0;
    let mut causal_rescues = 0;
    let mut guard_blocked = 0;
    let init = elapsed(t);
    let mut times = Vec::new();
    let mut texts = Vec::new();
    for _ in 0..runs {
        let t = Instant::now();
        let mut text = if let (Some(g), Some(input)) = (&mut gate, &original) {
            let gate_out = g.evaluate_clip(input)?;
            let smart = decode_with_conformal_guard(&speech, provider, input, gate_out, None)?;
            causal_rescues += usize::from(smart.gate.causal_rescued);
            guard_blocked += usize::from(smart.blocked_hallucination);
            smart.text
        } else {
            speech.decode(&samples)?
        };
        if text.is_empty()
            && let (Some(filter), Some(input)) = (&mut retry, &original)
        {
            retries += 1;
            text = speech.retry_mixed(filter, input)?;
        }
        texts.push(text);
        times.push(elapsed(t));
    }
    Ok(
        json!({"provider_requested":format!("{provider:?}"),"lang":lang,"smart_gate":smart_gate,
        "init_ms":init,"audio_seconds":samples.len() as f64/SR as f64,"mix_retries":retries,
        "causal_rescues":causal_rescues,"guard_blocked":guard_blocked,
        "decode_ms":stats(&times),"ms":times,"texts":texts,"peak_mib":peak_mib()?}),
    )
}

/// Exercise the same computation as releasing F8 without interacting with a window.
pub fn turn_study(
    assets: &Path,
    provider: Provider,
    token_study: bool,
    smart_gate: bool,
) -> Result<Value> {
    ensure!(
        !token_study
            || !matches!(
                provider,
                Provider::ZipformerVi
                    | Provider::NghiAsr
                    | Provider::MoonshineVi
                    | Provider::MoonshineEn
                    | Provider::SenseVoiceEn
            ),
        "Token study requires a Whisper provider"
    );
    let mut fixtures = Vec::new();
    for entry in std::fs::read_dir(assets)? {
        let path = entry?.path();
        let Some(id) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if path.extension().is_some_and(|ext| ext == "wav")
            && id.starts_with("VIVOSDEV")
            && id.ends_with("-5s")
        {
            ensure!(fixtures.len() < 4, "Expected four timing fixtures");
            let samples = wav::read(&path, RATE, 5)?;
            ensure!(samples.len() == 5 * RATE, "Need five seconds");
            fixtures.push((id.to_owned(), samples));
        }
    }
    ensure!(
        fixtures.len() == 4,
        "Prepare four five-second timing fixtures"
    );
    fixtures.sort_by(|a, b| a.0.cmp(&b.0));
    let loaded = Instant::now();
    let mut speech = Speech::load(assets, provider, "vi")?;
    let mut gate = smart_gate
        .then(|| StreamingCausalGate::load(assets))
        .transpose()?;
    let init_ms = elapsed(loaded);
    let mut cases = Vec::with_capacity(80);
    let mut times = Vec::with_capacity(80);
    let mut post_release_times = Vec::with_capacity(80);
    let rounds = if token_study { 2 } else { 20 };
    for round in 0..rounds {
        for offset in 0..fixtures.len() {
            let (id, samples) = &fixtures[(round + offset) % fixtures.len()];
            let rates: &[Option<u8>] = match (token_study, round) {
                (false, _) => &[None],
                (true, 0) => &[Some(6), Some(12)],
                (true, _) => &[Some(12), Some(6)],
            };
            for &rate in rates {
                if let Some(value) = rate {
                    speech.set_whisper_rate(value);
                    eprintln!("limit trial {round} {id} {value}");
                }
                if let Some(g) = &mut gate {
                    // Simulate real F8 hold: causal hops run while the user speaks,
                    // then measure post-release latency strictly from key release to UTF-16 events.
                    g.reset()?;
                    let now_total = Instant::now();
                    for chunk in samples.chunks(HOP) {
                        if g.push_hop(chunk)? {
                            break;
                        }
                    }
                    let now_rel = Instant::now();
                    let gate_out = g.finish()?;
                    let (turn, smart) = crate::desktop::prepare_turn_from_gate(
                        &speech, provider, samples, gate_out, None,
                    )?;
                    let rel_ms = elapsed(now_rel);
                    let ms = elapsed(now_total);
                    times.push(ms);
                    post_release_times.push(rel_ms);
                    cases.push(json!({
                        "id": id,
                        "round": round,
                        "ms": ms,
                        "post_release_ms": rel_ms,
                        "events": turn.events.len(),
                        "text": turn.text,
                        "rate": rate,
                        "raw_admitted": smart.gate.raw_admitted,
                        "causal_rescued": smart.gate.causal_rescued,
                        "blocked_hallucination": smart.blocked_hallucination,
                        "dfn3_hops": smart.gate.dfn3_hops
                    }));
                } else {
                    let now = Instant::now();
                    let turn = crate::desktop::prepare_turn(&speech, samples)?;
                    let ms = elapsed(now);
                    times.push(ms);
                    cases.push(
                        json!({"id":id,"round":round,"ms":ms,"events":turn.events.len(),"text":turn.text,"rate":rate}),
                    );
                }
            }
        }
    }
    Ok(json!({
        "provider_requested": format!("{provider:?}"),
        "smart_gate": smart_gate,
        "init_ms": init_ms,
        "cases": cases,
        "milliseconds": stats(&times),
        "post_release_ms": if post_release_times.is_empty() { Value::Null } else { stats(&post_release_times) },
        "peak_mib": peak_mib()?,
        "input_samples": 5 * RATE,
        "boundary": if smart_gate {
            "streaming causal gate during hold + post-release decode + AM-CRC guard to UTF16 events"
        } else {
            "mono48 PCM to prepared UTF16 events"
        },
        "injected": false
    }))
}

pub fn vivos_paths(assets: &Path) -> Result<Vec<std::path::PathBuf>> {
    let mut files = Vec::with_capacity(760);
    for entry in std::fs::read_dir(assets.join("vivos"))? {
        let path = entry?.path();
        if path.extension().is_some_and(|ext| ext == "wav") {
            ensure!(files.len() < 760, "VIVOS split contains extra files");
            files.push(path);
        }
    }
    ensure!(
        files.len() == 760,
        "Prepare the 760 VIVOS utterances with tools/vivos.py"
    );
    files.sort();
    Ok(files)
}

pub fn vivos(assets: &Path, provider: Provider) -> Result<Value> {
    let files = vivos_paths(assets)?;
    let start = Instant::now();
    let speech = Speech::load(assets, provider, "vi")?;
    let init = elapsed(start);
    let mut cases = Vec::with_capacity(files.len());
    let mut times = Vec::with_capacity(files.len());
    for path in &files {
        let samples = wav::read(path, SR, MAX_SEC)?;
        let t = Instant::now();
        let text = speech.decode(&samples)?;
        let ms = elapsed(t);
        times.push(ms);
        let id = path.file_stem().unwrap().to_string_lossy();
        cases.push(json!({"id":id,"samples":samples.len(),"text":text,"ms":ms}));
    }
    Ok(
        json!({"provider_requested":format!("{provider:?}"),"init_ms":init,"peak_mib":peak_mib()?,
        "decode_ms":stats(&times),"cases":cases}),
    )
}

pub(crate) fn si_sdr(reference: &[f32], estimate: &[f32]) -> Result<f64> {
    ensure!(
        !reference.is_empty() && reference.len() == estimate.len(),
        "Unaligned pair"
    );
    let mean = |x: &[f32]| x.iter().map(|&v| f64::from(v)).sum::<f64>() / x.len() as f64;
    let (mr, me) = (mean(reference), mean(estimate));
    let (mut rr, mut ee, mut re) = (0., 0., 0.);
    for (&r, &e) in reference.iter().zip(estimate) {
        let r = f64::from(r) - mr;
        let e = f64::from(e) - me;
        rr += r * r;
        ee += e * e;
        re += r * e;
    }
    ensure!(rr > 1e-12, "Silent reference");
    ensure!(ee > 1e-12, "Collapsed, silent estimate");
    let target = re * re / rr;
    Ok(10. * ((target + 1e-12) / ((ee - target).max(0.) + 1e-12)).log10())
}

/// Frozen exploratory experiment, see bench/protocol.md. Never used for live inference.
fn mixes(input: &[f32], wet: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut fixed = Vec::with_capacity(wet.len());
    let mut adaptive = Vec::with_capacity(wet.len());
    let (mut power, mut residual) = (0., 0.);
    for (xs, ys) in input.chunks(HOP).zip(wet.chunks(HOP)) {
        let (mut p, mut r) = (0., 0.);
        for (&x, &y) in xs.iter().zip(ys) {
            p += y * y;
            r += (x - y) * (x - y);
        }
        power = 0.98 * power + 0.02 * p;
        residual = 0.98 * residual + 0.02 * r;
        let a = 0.5 * power / (power + 100. * residual + 1e-12);
        for (&x, &y) in xs.iter().zip(ys) {
            fixed.push(y + (x - y) * 0.125);
            adaptive.push(y + a * (x - y));
        }
    }
    (fixed, adaptive)
}

pub fn dns(
    assets: &Path,
    profile: Profile,
    limit: usize,
    study: bool,
    singing: bool,
    sst: bool,
) -> Result<Value> {
    let data = assets.join("dns");
    let mut ids = Vec::new();
    for file in std::fs::read_dir(&data)? {
        let name = file?.file_name();
        if let Some(id) = name.to_string_lossy().strip_suffix("-clean.wav") {
            ids.push(id.parse::<u32>()?)
        }
    }
    ids.sort_unstable();
    ensure!(ids.len() == 150, "Need 150 DNS pairs from tools/dns.ps1");
    let mut filter = Filter::load(assets, profile)?;
    if singing && sst {
        filter.set_singing_sst_mode(true);
    } else {
        filter.set_singing_mode(singing);
    }
    let mut cases = Vec::new();
    let mut improvements = Vec::new();
    let mut times = Vec::new();
    for &id in ids.iter().take(limit) {
        filter.reset()?;
        let clean = wav::read(&data.join(format!("{id}-clean.wav")), SR, 12)?;
        let noisy = wav::read(&data.join(format!("{id}-noisy.wav")), SR, 12)?;
        let input = resample(&noisy, SR, RATE);
        let (y, ms) = filter.enhance(&input)?;
        let raw = si_sdr(&clean, &noisy)?;
        let control = si_sdr(&clean, &resample(&input, RATE, SR))?;
        let score = si_sdr(&clean, &resample(&y, RATE, SR))?;
        improvements.push(score - control);
        times.extend_from_slice(&ms);
        let comparison = if study {
            let (fixed, adaptive) = mixes(&input, &y);
            json!({"fixed_db":si_sdr(&clean,&resample(&fixed,RATE,SR))?,
                "adaptive_db":si_sdr(&clean,&resample(&adaptive,RATE,SR))?})
        } else {
            Value::Null
        };
        cases.push(json!({"id":id,"mixes":comparison,"raw_db":raw,"control_db":control,"score_db":score,"delta_db":score-control,
            "frame_ms":stats(&ms),"us":ms.iter().map(|x|(x*1000.).round() as u64).collect::<Vec<_>>()}));
    }
    Ok(
        json!({"profile":profile,"dataset":"DNS 2020 synthetic no_reverb","delay_samples":profile.delay(),
        "frame_ms":stats(&times),"over_10ms":times.iter().filter(|&&x|x>=10.).count(),"peak_mib":peak_mib()?,
        "improvement_db":stats(&improvements),"regressions":improvements.iter().filter(|&&x|x<0.).count(),"cases":cases}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn detects_noise_and_bad_alignment() {
        let r = [1., 0., -1., 0.];
        assert!(si_sdr(&r, &[0.5, 0., -0.5, 0.]).unwrap() > 100.);
        assert!(si_sdr(&r, &[1., 1., -1., -1.]).unwrap().abs() < 1e-8);
        assert!(si_sdr(&r, &[0., 1., 0., -1.]).unwrap() < -100.);
        assert!(si_sdr(&r, &r[..3]).is_err());
        assert!(si_sdr(&r, &[0.; 4]).is_err());
    }
    #[test]
    fn residual_mix_is_bounded_and_uses_no_future_hops() {
        let wet = vec![0.25; 2 * HOP];
        let mut dry = vec![0.125; 2 * HOP];
        let (fixed, adaptive) = mixes(&dry, &wet);
        assert_eq!(fixed[0], 0.25 - 0.125 / 8.);
        for (&x, &y) in dry.iter().zip(&adaptive) {
            assert!((y - 0.25).abs() <= (x - 0.25).abs() / 2.)
        }
        dry[HOP..].fill(-1.);
        let (_, changed) = mixes(&dry, &wet);
        assert_eq!(&adaptive[..HOP], &changed[..HOP]);
        assert_ne!(adaptive[HOP], changed[HOP]);
    }
    #[test]
    fn tail_includes_deadline_miss() {
        let mut ms = vec![0.1; 999];
        ms.push(13.);
        let s = stats(&ms);
        assert_eq!(s["p999"], 0.1);
        assert_eq!(s["max"], 13.);
    }
}
