//! Discord-style real-time Mic Test (`audioguard mic-test`).
//!
//! Two RAM-only self-monitoring workflows (zero disk writes, zero network):
//! 1. **Live Headphone Monitor (`mic-test`)**: streams real mic -> `DeepFilterNet3-LL +
//!    HarmonicShield v4.1 Universal` -> default physical headphones/speakers with a live VU bar,
//!    `[NÓI]` / `[♫ HÁT]` detector badge, and instant `Space` toggle (`Lọc Universal` <-> `Gốc`).
//! 2. **Feedback-Free Speaker A/B Test (`mic-test --ab`)**: records 6 seconds into RAM with live VU
//!    meter, closes the microphone completely (preventing acoustic howling on laptop speakers),
//!    enhances in RAM, plays `[1/2] GỐC` then `[2/2] ĐÃ LỌC`, and immediately zeroes RAM.

use crate::{
    audio,
    filter::{Filter, Profile},
    live::StopOnDrop,
    p47_filter::P47Filter,
};
use anyhow::{Result, ensure};
use audio_core::{HOP, RATE, p44::P44ForceMode};
use rtrb::RingBuffer;
use serde_json::{Value, json};
use std::{
    io::{Write, stderr},
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
    thread,
    time::{Duration, Instant},
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_ESCAPE, VK_SPACE};

#[derive(clap::Args)]
pub struct Options {
    /// Physical microphone substring (optional; uses default input).
    #[arg(long)]
    pub input: Option<String>,
    /// Playback device substring (optional; uses default headphones/speakers).
    #[arg(long)]
    pub output: Option<String>,
    /// Safe feedback-free mode for laptop speakers: record into RAM, close mic, play Raw vs Filtered.
    #[arg(long)]
    pub ab: bool,
    /// Duration in seconds (default: 6s for `--ab`, 120s max for live headphone monitor).
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=600))]
    pub seconds: Option<u32>,
    /// Disable HarmonicShield (pure spoken DFN3-LL only, for research comparison).
    #[arg(long)]
    pub no_singing: bool,
    /// Test real-time Phase 47 neural singing+speech ONNX bundle (`P47_B1/C1/D1`) with 3-way A/B.
    #[arg(long)]
    pub p47_bundle: Option<PathBuf>,
}

fn key_down(vk: u16) -> bool {
    // SAFETY: documented Win32 key-state query taking one integer virtual-key code.
    unsafe { GetAsyncKeyState(i32::from(vk)) < 0 }
}

fn frame_rms_db(samples: &[f32]) -> (f32, f32) {
    if samples.is_empty() {
        return (0.0, -80.0);
    }
    let rms = (samples.iter().map(|&s| s * s).sum::<f32>() / samples.len() as f32).sqrt();
    let db = if rms > 1e-5 {
        20.0 * rms.log10()
    } else {
        -80.0
    };
    let level = ((db + 55.0) / 50.0).clamp(0.0, 1.0);
    (level, db)
}

fn vu_bar(level: f32, width: usize) -> String {
    let filled = ((level.clamp(0.0, 1.0) * width as f32).round() as usize).min(width);
    let mut s = String::with_capacity(width * 3);
    for i in 0..width {
        s.push(if i < filled { '#' } else { '-' });
    }
    s
}

pub fn run(assets: &Path, options: Options) -> Result<Value> {
    if options.ab {
        run_safe_ab(assets, options)
    } else {
        run_live_monitor(assets, options)
    }
}

fn run_safe_ab(assets: &Path, options: Options) -> Result<Value> {
    let secs = options.seconds.unwrap_or(6).clamp(2, 15);
    let singing = !options.no_singing;
    let mut p47_filter = if let Some(bundle) = options.p47_bundle.as_deref() {
        let mut f = P47Filter::load(assets, bundle, true, true, false, true)?;
        let _ = f.process_hop(&[0.0; HOP], P44ForceMode::VocalExpert)?;
        f.reset()?;
        Some(f)
    } else {
        None
    };
    let mut filter = if p47_filter.is_none() {
        let mut f = Filter::load(assets, Profile::Ll)?;
        f.set_singing_mode(singing);
        f.process(&[0.0; HOP])?;
        f.reset()?;
        Some(f)
    } else {
        None
    };

    eprintln!("\n=== THỬ MIC AN TOÀN CHO LOA NGOÀI (KHÔNG HÚ RÍT · 100% RAM) ===");
    eprintln!("  Bước 1/3: Nói, gõ phím hoặc hát thử trong {secs} giây... (nhấn Esc để dừng sớm)");

    let (tx, mut rx) = RingBuffer::new(32);
    let stop = AtomicBool::new(false);
    let wake = thread::current();
    let target_samples = secs as usize * RATE;
    let mut raw_buf = Vec::with_capacity(target_samples + HOP);

    let capture_stats = thread::scope(|s| -> Result<_> {
        let rec = s.spawn(|| audio::capture(options.input.as_deref(), tx, wake, &stop, false, 0));
        let guard = StopOnDrop(&stop);
        let t0 = Instant::now();
        let mut last_draw = Instant::now();
        while raw_buf.len() < target_samples && !rec.is_finished() && !key_down(VK_ESCAPE) {
            let Ok(pkt) = rx.pop() else {
                thread::park_timeout(Duration::from_millis(20));
                continue;
            };
            raw_buf.extend_from_slice(&pkt.samples);
            if last_draw.elapsed() >= Duration::from_millis(60) {
                last_draw = Instant::now();
                let (lvl, db) = frame_rms_db(&pkt.samples);
                let rem = (secs as f64 - t0.elapsed().as_secs_f64()).max(0.0);
                let _ = write!(
                    stderr(),
                    "\r  [● ĐANG THU {:3.1}s] [{}] {:5.1} dBFS   ",
                    rem,
                    vu_bar(lvl, 24),
                    db
                );
                let _ = stderr().flush();
            }
        }
        drop(guard);
        rec.join().expect("Capture thread panicked")
    })?;
    eprintln!(
        "\r  [✓ Đã đóng micro an toàn] Thu được {:.2} s trong RAM.                  ",
        raw_buf.len() as f64 / RATE as f64
    );
    ensure!(!raw_buf.is_empty(), "Không thu được mẫu âm thanh từ micro");

    let (mut cleaned, mut stock_ab, enh_ms) = if let Some(p47) = p47_filter.as_mut() {
        eprintln!(
            "  Bước 2/3: Đang chạy so sánh 3 chiều (Gốc vs Stock DFN3-LL vs P47 Neural {})...",
            p47.arm
        );
        let t_enh = Instant::now();
        let n_hops = raw_buf.len() / HOP;
        let mut p47_out = Vec::with_capacity(n_hops * HOP);
        let mut base_out = Vec::with_capacity(n_hops * HOP);
        p47.reset()?;
        for h in 0..n_hops {
            let mut fr = [0.0f32; HOP];
            fr.copy_from_slice(&raw_buf[h * HOP..(h + 1) * HOP]);
            let (out_f, _, _) = p47.process_hop(&fr, P44ForceMode::Base)?;
            base_out.extend_from_slice(&out_f);
        }
        p47.reset()?;
        for h in 0..n_hops {
            let mut fr = [0.0f32; HOP];
            fr.copy_from_slice(&raw_buf[h * HOP..(h + 1) * HOP]);
            let (out_f, _, _) = p47.process_hop(&fr, P44ForceMode::VocalExpert)?;
            p47_out.extend_from_slice(&out_f);
        }
        (
            p47_out,
            Some(base_out),
            t_enh.elapsed().as_secs_f64() * 1000.0,
        )
    } else {
        eprintln!("  Bước 2/3: Đang lọc bằng DeepFilterNet3-LL + HarmonicShield v4.1 Universal...");
        let t_enh = Instant::now();
        let (cleaned, _) = filter.as_mut().expect("legacy filter").enhance(&raw_buf)?;
        (cleaned, None, t_enh.elapsed().as_secs_f64() * 1000.0)
    };
    eprintln!("  Hoàn tất lọc trong {enh_ms:.1} ms. Bắt đầu phát lại A/B qua loa/tai nghe:");

    let play_stop = AtomicBool::new(false);
    let out_dev = if let Some(mut base_buf) = stock_ab.take() {
        eprintln!("\n  [1/3] ▶ ĐANG PHÁT: Âm GỐC chưa lọc (nhiễu thật từ micro)...");
        let dev = audio::play_mono_48k(options.output.as_deref(), &raw_buf, &play_stop)?;
        thread::sleep(Duration::from_millis(450));
        eprintln!(
            "  [2/3] ▶ ĐANG PHÁT: Stock DFN3-LL gốc (chỉ lọc nói — thường bóp/cắt giọng hát)..."
        );
        let _ = audio::play_mono_48k(options.output.as_deref(), &base_buf, &play_stop)?;
        thread::sleep(Duration::from_millis(450));
        eprintln!("  [3/3] ▶ ĐANG PHÁT: AudioGuard P47 NEURAL (Hát + Nói + CleanGate)...");
        let _ = audio::play_mono_48k(options.output.as_deref(), &cleaned, &play_stop)?;
        base_buf.fill(0.0);
        dev
    } else {
        eprintln!("\n  [1/2] ▶ ĐANG PHÁT: Âm GỐC chưa lọc (nhiễu thật từ micro)...");
        let dev = audio::play_mono_48k(options.output.as_deref(), &raw_buf, &play_stop)?;
        thread::sleep(Duration::from_millis(450));
        eprintln!("  [2/2] ▶ ĐANG PHÁT: Sau khi LỌC AudioGuard Universal (Nói + Hát)...");
        let _ = audio::play_mono_48k(options.output.as_deref(), &cleaned, &play_stop)?;
        dev
    };

    // Zero RAM buffers explicitly before dropping (strict RAM-only privacy hygiene).
    let raw_rms = frame_rms_db(&raw_buf).1;
    let clean_rms = frame_rms_db(&cleaned).1;
    raw_buf.fill(0.0);
    cleaned.fill(0.0);
    eprintln!("  [✓ Hoàn tất] Đã xóa sạch toàn bộ âm thanh khỏi RAM (0 byte ghi ra ổ đĩa).\n");

    Ok(json!({
        "mode": "safe_ab",
        "universal_singing": singing,
        "input_device": capture_stats.device,
        "output_device": out_dev,
        "recorded_seconds": (raw_buf.len() as f64) / RATE as f64,
        "enhance_ms": enh_ms,
        "raw_dbfs": raw_rms,
        "filtered_dbfs": clean_rms,
    }))
}

fn run_live_monitor(assets: &Path, options: Options) -> Result<Value> {
    let secs = options.seconds.unwrap_or(120);
    let singing = !options.no_singing;
    let mut p47_filter = if let Some(bundle) = options.p47_bundle.as_deref() {
        let mut f = P47Filter::load(assets, bundle, true, true, false, true)?;
        let _ = f.process_hop(&[0.0; HOP], P44ForceMode::VocalExpert)?;
        f.reset()?;
        Some(f)
    } else {
        None
    };
    let mut filter = if p47_filter.is_none() {
        let mut f = Filter::load(assets, Profile::Ll)?;
        f.set_singing_mode(singing);
        f.process(&[0.0; HOP])?;
        f.reset()?;
        Some(f)
    } else {
        None
    };

    let tray = crate::desktop::Tray::new(
        "AudioGuard Mic Test • Space: Đổi chế độ • Q/Esc hoặc chuột phải để thoát",
    )?;
    if let Some(p47) = &p47_filter {
        eprintln!(
            "\n=== THỬ MIC TRỰC TIẾP P47 NEURAL ({}) · KHUYÊN ĐEO TAI NGHE ===",
            p47.arm
        );
        eprintln!(
            "  • Nhấn [Space] xoay tức thì 3 chế độ: P47 HÁT+NÓI -> Stock DFN3-LL (chỉ nói) -> Âm GỐC"
        );
    } else {
        eprintln!("\n=== THỬ MIC TRỰC TIẾP (GIỐNG DISCORD · KHUYÊN ĐEO TAI NGHE) ===");
        eprintln!("  • Nhấn [Space] để BẬT / TẮT lọc ồn tức thì (AudioGuard Universal <-> Âm gốc)");
    }
    eprintln!("  • Nhấn [Q] hoặc [Esc] (hoặc chuột phải biểu tượng khay hệ thống) để dừng.\n");

    let (mic, mut incoming) = RingBuffer::new(8);
    let (mut outgoing, sink) = RingBuffer::new(8);
    let stop = AtomicBool::new(false);
    let wake = thread::current();
    let mut mode_idx = 0u8; // legacy: 0=filtered,1=raw | p47: 0=P47 Vocal,1=Stock Base,2=Raw
    let mut prev_space = false;
    let mut hops = 0u64;
    let mut singing_hops = 0u64;

    let (cap_stats, ren_stats, elapsed) = thread::scope(|s| -> Result<_> {
        let renderer =
            s.spawn(|| audio::render_monitor(options.output.as_deref(), sink, &stop, 3, false));
        let recorder =
            s.spawn(|| audio::capture(options.input.as_deref(), mic, wake, &stop, false, 0));
        let guard = StopOnDrop(&stop);
        let _prio = audio::Priority::audio();
        let t0 = Instant::now();
        let mut last_draw = Instant::now();

        while !renderer.is_finished() && !recorder.is_finished() && !tray.poll_exit() {
            if key_down(VK_ESCAPE) || key_down(b'Q' as u16) {
                break;
            }
            let space = key_down(VK_SPACE);
            if space && !prev_space {
                let n_modes = if p47_filter.is_some() { 3 } else { 2 };
                mode_idx = (mode_idx + 1) % n_modes;
            }
            prev_space = space;

            let Ok(mut pkt) = incoming.pop() else {
                thread::park_timeout(Duration::from_millis(20));
                continue;
            };
            if t0.elapsed() >= Duration::from_secs(u64::from(secs)) {
                break;
            }
            if let Some(p47) = p47_filter.as_mut() {
                let fmode = if mode_idx == 1 {
                    P44ForceMode::Base
                } else {
                    P44ForceMode::VocalExpert
                };
                let (processed, rw, bd) = p47.process_hop(&pkt.samples, fmode)?;
                if mode_idx != 2 {
                    pkt.samples = processed;
                }
                hops += 1;
                if last_draw.elapsed() >= Duration::from_millis(65) {
                    last_draw = Instant::now();
                    let (lvl, db) = frame_rms_db(&pkt.samples);
                    let mode_tag = match mode_idx {
                        0 => "P47 HÁT + NÓI      ",
                        1 => "STOCK DFN3-LL (NÓI)",
                        _ => "GỐC (CHƯA LỌC)     ",
                    };
                    let _ = write!(
                        stderr(),
                        "\r  [{mode_tag}] [{}] {:5.1} dBFS | {:4.2}ms | Gate d={:.2} (Space: Đổi | Q: Thoát)  ",
                        vu_bar(lvl, 18),
                        db,
                        bd.total_ms,
                        rw.d_proc
                    );
                    let _ = stderr().flush();
                }
            } else {
                let f = filter.as_mut().expect("legacy filter");
                let processed = f.process(&pkt.samples)?;
                let sing_st = f.last_singing_state();
                if sing_st.sing_prob > 0.25 {
                    singing_hops += 1;
                }
                let bypass = mode_idx != 0;
                if !bypass {
                    pkt.samples = processed;
                }
                hops += 1;

                if last_draw.elapsed() >= Duration::from_millis(65) {
                    last_draw = Instant::now();
                    let (lvl, db) = frame_rms_db(&pkt.samples);
                    let mode_tag = if bypass {
                        "GỐC (CHƯA LỌC)      "
                    } else {
                        "ĐANG LỌC (UNIVERSAL)"
                    };
                    let voice_tag = if bypass {
                        "Bypass      ".to_owned()
                    } else if sing_st.sing_prob > 0.25 {
                        format!("♫ HÁT {:3.0}Hz ", sing_st.f0_hz)
                    } else if db > -45.0 {
                        "NÓI         ".to_owned()
                    } else {
                        "Im lặng     ".to_owned()
                    };
                    let _ = write!(
                        stderr(),
                        "\r  [{mode_tag}] [{}] {:5.1} dBFS | {voice_tag} (Space: Đổi | Q: Thoát)  ",
                        vu_bar(lvl, 20),
                        db
                    );
                    let _ = stderr().flush();
                }
            }
            let _ = outgoing.push(pkt);
        }
        let elapsed = t0.elapsed().as_secs_f64();
        drop(guard);
        let r = recorder.join().expect("Mic test capture panicked")?;
        let w = renderer.join().expect("Mic test render panicked")?;
        Ok((r, w, elapsed))
    })?;
    eprintln!("\n  [✓ Đã thoát Mic Test]\n");

    Ok(json!({
        "mode": "live_monitor",
        "universal_singing": singing,
        "seconds": elapsed,
        "hops": hops,
        "singing_hops": singing_hops,
        "capture": cap_stats,
        "render": ren_stats,
    }))
}
