use crate::{
    audio, eval,
    filter::{Filter, Profile},
    forecast,
    p47_filter::P47Filter,
    tse_engine,
};
use anyhow::{Result, ensure};
use audio_core::{Frame, HOP, aec_kalman::KalmanAecFilter, p44::P44ForceMode};
use rtrb::RingBuffer;
use serde_json::{Value, json};
use std::{
    io::{Write, stderr},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    thread,
    time::{Duration, Instant},
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_ESCAPE};

#[derive(Clone, Copy, Debug, Default, clap::ValueEnum)]
pub enum P47LiveMode {
    /// Phase 47 neural singing + speech denoiser with CleanGate (`VocalExpert`).
    #[default]
    Vocal,
    /// Immutable stock DeepFilterNet3-LL speech branch (`Base`).
    Base,
    /// Full automatic router (`Auto`, requires Stage 2 trained router).
    Auto,
}

impl P47LiveMode {
    fn to_force(self) -> P44ForceMode {
        match self {
            Self::Vocal => P44ForceMode::VocalExpert,
            Self::Base => P44ForceMode::Base,
            Self::Auto => P44ForceMode::Auto,
        }
    }
}

fn live_key_down(vk: u16) -> bool {
    // SAFETY: documented Win32 key-state query taking one integer virtual-key code.
    unsafe { GetAsyncKeyState(i32::from(vk)) < 0 }
}

pub struct StopOnDrop<'a>(pub &'a AtomicBool);
impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[derive(clap::Args)]
pub struct Options {
    #[arg(long)]
    input: Option<String>,
    #[arg(long, default_value = "CABLE Input")]
    output: String,
    #[arg(long,value_enum,default_value_t=Profile::Ll)]
    profile: Profile,
    #[arg(long,default_value_t=28800,value_parser=clap::value_parser!(u32).range(1..=86400))]
    seconds: u32,
    /// Request the smallest WASAPI engine period, subject to device support.
    #[arg(long)]
    fast: bool,
    /// Send only to a local energy meter on a separate thread, never to a device.
    #[arg(long,conflicts_with_all=["output","prime","deadline","steady_capture"])]
    local_meter: bool,
    /// Use the default microphone period alongside fast virtual rendering.
    #[arg(long, requires = "fast")]
    steady_capture: bool,
    /// Control experiment only. Pass the physical mic through unchanged.
    #[arg(long, conflicts_with = "profile")]
    bypass: bool,
    /// Experimental WOLA path controlled by earlier DFN3 results.
    #[arg(long,value_enum,conflicts_with_all=["profile","bypass"])]
    forecast: Option<forecast::Policy>,
    /// Choose full LL at the render deadline, backed by a time-aligned projected signal.
    #[arg(long,conflicts_with_all=["profile","bypass","forecast"])]
    deadline: bool,
    /// Preserve singing voice harmonics (`HarmonicShield`) while suppressing inter-harmonic noise.
    #[arg(long)]
    singing: bool,
    /// Enable speaker-reference Acoustic Echo Cancellation (`HP-PBFDAF-AEC`) via WASAPI loopback.
    #[arg(long)]
    aec: bool,
    /// Optional speaker endpoint substring for `--aec` loopback reference (defaults to default speaker).
    #[arg(long, requires = "aec")]
    speaker: Option<String>,
    /// Enable 5s-enrolled Personalized Target Speaker Extraction (`CP-TSE` via `3D-Speaker CAM++`).
    #[arg(long)]
    tse: bool,
    /// Run real-time Phase 47 neural singing+speech ONNX bundle (`P47_B1/C1/D1`, 2-core parallel CPU).
    #[arg(long, conflicts_with_all=["bypass","forecast","deadline","profile"])]
    p47_bundle: Option<PathBuf>,
    /// Initial mode for `--p47-bundle` (`vocal` default, `base` stock DFN3-LL, or `auto`).
    #[arg(long, value_enum, default_value_t = P47LiveMode::Vocal, requires = "p47_bundle")]
    p47_mode: P47LiveMode,
    #[arg(long,default_value_t=3,value_parser=clap::value_parser!(u16).range(1..=4))]
    prime: u16,
}

pub fn run(assets: &Path, options: Options) -> Result<Value> {
    let Options {
        input,
        output,
        profile,
        seconds,
        prime,
        fast,
        steady_capture,
        local_meter,
        bypass,
        forecast,
        deadline,
        singing,
        aec,
        speaker,
        tse,
        p47_bundle,
        p47_mode,
    } = options;
    let profile = if forecast.is_some() {
        Profile::Dfn3
    } else {
        profile
    };
    let forecast = if deadline {
        Some(forecast::Policy::Projected)
    } else {
        forecast
    };
    let prime = usize::from(prime);
    let input = input.as_deref();
    let output = output.as_str();
    let speaker = speaker.as_deref();
    let tray = crate::desktop::Tray::new(if local_meter {
        "AudioGuard • Đo tại máy, không phát • Chuột phải để dừng"
    } else if p47_bundle.is_some() {
        "AudioGuard P47 Neural • Lọc Hát + Nói Real-Time → VB-CABLE • Chuột phải để dừng"
    } else if bypass {
        "AudioGuard • Mic gốc → VB-CABLE • Chuột phải để dừng"
    } else if aec && tse {
        "AudioGuard Pro • Lọc + Khử Vang Loa (AEC) + Chỉ Giọng Bạn (TSE) • Chuột phải để dừng"
    } else if aec {
        "AudioGuard AEC • Lọc + Khử Vang Loa Ngoài → VB-CABLE • Chuột phải để dừng"
    } else if tse {
        "AudioGuard TSE • Chỉ Giữ Giọng Đã Đăng Ký → VB-CABLE • Chuột phải để dừng"
    } else if singing {
        "AudioGuard Universal • Lọc Nói & Hát 1 Chế Độ → VB-CABLE • Chuột phải để dừng"
    } else {
        "AudioGuard • Đang lọc mic → VB-CABLE • Chuột phải để dừng"
    })?;
    let mut p47_filter = if let Some(bundle) = p47_bundle.as_deref() {
        let mut f = P47Filter::load(assets, bundle, true, true, false, true)?;
        let _ = f.process_hop(&[0.0; HOP], p47_mode.to_force())?;
        f.reset()?;
        eprintln!(
            "\n=== AUDIOGUARD P47 NEURAL LIVE ({}) -> {} ===",
            f.arm, output
        );
        eprintln!(
            "  • Phím tắt LIVE: [1] P47 Hát+Nói | [2] Stock DFN3-LL (chỉ nói) | [3] Mic gốc | [Q/Esc] Dừng\n"
        );
        Some(f)
    } else {
        None
    };
    let mut model = if bypass || p47_filter.is_some() {
        None
    } else {
        let mut model = Filter::load(assets, profile)?;
        model.set_singing_sst_mode(singing);
        model.process(&[0.; HOP])?;
        model.reset()?;
        Some(model)
    };
    let mut aec_filter = aec.then(|| KalmanAecFilter::new(false));
    let (mut tse_setup, mut tse_gate) = if tse {
        let vp = tse_engine::Voiceprint::load(assets)?;
        let verifier = tse_engine::SpeakerVerifier::load(assets, 2)?;
        let gate = vp.gate();
        (Some((verifier, vp.embedding)), Some(gate))
    } else {
        (None, None)
    };
    let tse_sim_bits = Arc::new(AtomicU32::new(1.0f32.to_bits()));
    let (mic, mut incoming) = RingBuffer::new(8);
    let (mut outgoing, sink) = RingBuffer::new(8);
    let (far_tx, mut far_rx) = if aec {
        let (tx, rx) = RingBuffer::<Frame>::new(16);
        (Some(tx), Some(rx))
    } else {
        (None, None)
    };
    let (mut tse_tx, tse_rx) = if tse {
        let (tx, rx) = RingBuffer::<Frame>::new(32);
        (Some(tx), Some(rx))
    } else {
        (None, None)
    };
    let stop = AtomicBool::new(false);
    let wake = thread::current();
    let mut frame_ms = Vec::with_capacity((seconds as usize + 1) * 100);
    let mut drops = 0u64;
    let mut max_queue = 0;
    let mut active = 0u64;
    let mut emitter = forecast.map(forecast::Emitter::new);
    let (mut submitted, work) = RingBuffer::new(8);
    let (feedback, mut updates) = RingBuffer::new(8);
    let mut estimate = None;
    let mut max_age = 0;
    let mut aged = 0;
    let mut unconditioned = 0;
    let mut missed_requests = 0;
    let mut side_counts = (0u64, 0u64, 0u64);
    let mut tse_summary: Option<(u64, f64)> = None;
    let (corrections, ready) = if deadline {
        let (tx, rx) = RingBuffer::new(8);
        (Some(tx), Some(rx))
    } else {
        (None, None)
    };
    let shift = if bypass {
        0
    } else if emitter.is_some() {
        forecast::SHIFT
    } else {
        profile.delay()
    };
    let offset = (HOP - shift % HOP) % HOP;
    let (capture, loopback_stats, (render, local), elapsed) = thread::scope(|s| -> Result<_> {
        let worker = emitter.as_ref().map(|_| {
            let observer = model.take().expect("forecast model initialized");
            let flag = &stop;
            s.spawn(move || forecast::background(observer, work, feedback, corrections, flag))
        });
        let loopback = far_tx.map(|tx| s.spawn(|| audio::capture_loopback(speaker, tx, &stop)));
        let tse_worker = tse_setup.take().zip(tse_rx).map(|((verifier, emb), rx)| {
            let bits = Arc::clone(&tse_sim_bits);
            let flag = &stop;
            s.spawn(move || tse_engine::run_live_worker(verifier, emb, rx, bits, flag))
        });
        let renderer = s.spawn(|| -> Result<_> {
            if local_meter {
                Ok((
                    None,
                    Some(crate::meter::consume(sink, &stop, seconds, shift)?),
                ))
            } else {
                Ok((
                    Some(audio::render(output, sink, &stop, prime, fast, ready)?),
                    None,
                ))
            }
        });
        let recorder =
            s.spawn(|| audio::capture(input, mic, wake, &stop, fast && !steady_capture, offset));
        let guard = StopOnDrop(&stop);
        let _priority = audio::Priority::audio();
        let mut start = None;
        let mut aec_out = [0.0f32; HOP];
        let mut p47_sel = match p47_mode {
            P47LiveMode::Vocal => 1u8,
            P47LiveMode::Base => 2u8,
            P47LiveMode::Auto => 0u8,
        };
        let mut last_hud = Instant::now();
        let mut p47_misses = 0u64;
        while !renderer.is_finished() && !recorder.is_finished() && !tray.poll_exit() {
            if p47_filter.is_some() {
                if live_key_down(VK_ESCAPE) || live_key_down(b'Q' as u16) {
                    break;
                }
                if live_key_down(b'1' as u16) {
                    p47_sel = 1;
                } else if live_key_down(b'2' as u16) {
                    p47_sel = 2;
                } else if live_key_down(b'3' as u16) {
                    p47_sel = 3;
                }
            }
            let Ok(mut packet) = incoming.pop() else {
                thread::park_timeout(Duration::from_millis(50));
                continue;
            };
            let t = Instant::now();
            if start.get_or_insert(t).elapsed() >= Duration::from_secs(seconds as u64) {
                break;
            }
            max_queue = max_queue.max(incoming.slots());
            active += u64::from(packet.samples.iter().any(|x| x.abs() > 1.0e-5));
            if let Some(aec_f) = aec_filter.as_mut() {
                let mut far = [0.0f32; HOP];
                if let Some(rx) = far_rx.as_mut() {
                    while rx.slots() > 2 {
                        let _ = rx.pop();
                    }
                    if let Ok(f) = rx.pop() {
                        far = f;
                    }
                }
                aec_f.process_hop(&packet.samples, &far, &mut aec_out);
                packet.samples = aec_out;
            }
            if let (Some(path), Some(side)) = (&mut emitter, &worker) {
                ensure!(!side.is_finished(), "Background estimator exited");
                while let Ok(new) = updates.pop() {
                    estimate = Some(new)
                }
                if let Some(obs) = estimate {
                    ensure!(obs.at < packet.sequence, "Noncausal estimate");
                    let age = packet.sequence - obs.at;
                    max_age = max_age.max(age);
                    aged += u64::from(age > 1);
                } else {
                    unconditioned += 1
                }
                if submitted.push(packet).is_ok() {
                    side.thread().unpark()
                } else {
                    missed_requests += 1
                }
                packet.samples = path.apply(&packet.samples, estimate.as_ref());
            } else if let Some(p47) = p47_filter.as_mut() {
                let fmode = match p47_sel {
                    0 => P44ForceMode::Auto,
                    2 => P44ForceMode::Base,
                    _ => P44ForceMode::VocalExpert,
                };
                let (out_f, rw, bd) = p47.process_hop(&packet.samples, fmode)?;
                if bd.total_ms >= 10.0 {
                    p47_misses += 1;
                }
                if p47_sel != 3 {
                    packet.samples = out_f;
                }
                if last_hud.elapsed() >= Duration::from_millis(90) {
                    last_hud = Instant::now();
                    let rms =
                        (packet.samples.iter().map(|&x| x * x).sum::<f32>() / HOP as f32).sqrt();
                    let db = if rms > 1e-5 {
                        20.0 * rms.log10()
                    } else {
                        -80.0
                    };
                    let lvl = ((db + 55.0) / 50.0).clamp(0.0, 1.0);
                    let filled = (lvl * 18.0).round() as usize;
                    let bar: String = (0..18)
                        .map(|i| if i < filled { '#' } else { '-' })
                        .collect();
                    let tag = match p47_sel {
                        0 => "P47 AUTO   ",
                        2 => "STOCK NÓI  ",
                        3 => "GỐC BYPASS ",
                        _ => "P47 HÁT+NÓI",
                    };
                    let _ = write!(
                        stderr(),
                        "\r  [{tag}] [{bar}] {db:5.1} dBFS | {:4.2} ms/hop | Gate d={:.2} | miss={p47_misses}  ",
                        bd.total_ms,
                        rw.d_proc
                    );
                    let _ = stderr().flush();
                }
            } else if let Some(filter) = model.as_mut() {
                packet.samples = filter.process(&packet.samples)?;
            }
            if let Some(gate) = tse_gate.as_mut() {
                if let Some(tx) = tse_tx.as_mut() {
                    let _ = tx.push(packet.samples);
                }
                let rms = (packet.samples.iter().map(|&x| x * x).sum::<f32>() / HOP as f32).sqrt();
                let sim = f32::from_bits(tse_sim_bits.load(Ordering::Acquire));
                gate.observe_similarity(sim, rms > 0.008);
                let _ = gate.apply_hop(&mut packet.samples);
            }
            frame_ms.push(t.elapsed().as_secs_f64() * 1000.);
            if outgoing.push(packet).is_err() {
                drops += 1;
            } else if local_meter {
                renderer.thread().unpark();
            }
        }
        let elapsed = start.map(|t| t.elapsed().as_secs_f64());
        drop(guard);
        let r = recorder.join().expect("WASAPI capture thread panicked");
        let w = renderer.join().expect("WASAPI render thread panicked");
        let lb = loopback
            .map(|h| h.join().expect("WASAPI loopback thread panicked"))
            .transpose()?;
        if let Some(side) = worker {
            side_counts = side.join().expect("background panicked")?
        }
        if let Some(tw) = tse_worker {
            tse_summary = Some(tw.join().expect("TSE worker panicked"));
        }
        Ok((r?, lb, w?, elapsed))
    })?;
    ensure!(!frame_ms.is_empty(), "No microphone packets");
    let worst =
        frame_ms
            .iter()
            .copied()
            .enumerate()
            .fold(Vec::<(usize, f64)>::new(), |mut v, entry| {
                if v.len() < 5 || v[4].1 < entry.1 {
                    v.push(entry);
                    v.sort_by(|a, b| b.1.total_cmp(&a.1));
                    v.truncate(5);
                }
                v
            });
    let feedback = forecast.map(|policy| {
        json!({"policy":policy,"published":side_counts.0,
        "lost_updates":side_counts.1,"lost_wet":side_counts.2,"deadline":deadline,"missed_requests":missed_requests,"max_age_hops":max_age,
        "stale_hops":aged,"unconditioned_hops":unconditioned})
    });
    let tse_info =
        tse_summary.map(|(evals, last_sim)| json!({"evals": evals, "last_similarity": last_sim}));
    Ok(
        json!({"profile":(!bypass).then_some(profile),"singing":singing,"aec":aec,"loopback":loopback_stats,"tse":tse_info,"forecast":feedback,"bypass":bypass,"seconds":elapsed,"requested_seconds":seconds,"prime":(!local_meter).then_some(prime),"fast":fast,"steady_capture":steady_capture,"capture":capture,"render":render,"local":local,
        "active_input_hops":active,"output_overruns":drops,"max_input_queue":max_queue,"frame_ms":eval::stats(&frame_ms),
        "worst_5_hop_ms":worst,"deadline_misses":frame_ms.iter().filter(|&&x|x>=10.).count(),
        "peak_mib":eval::peak_mib()?,"algorithmic_shift_samples":shift}),
    )
}
