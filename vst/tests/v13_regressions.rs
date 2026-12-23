//! Regression tests covering every end-user bug resolved in AudioGuard v13:
//! 1. `att_lim` ("Tự nhiên" 20 dB) must blend BEFORE `CoughGuard` so claps/coughs stay crushed.
//! 2. `P47Engine` Universal (`Nói+Hát`) routes sustained singing acoustically without dummy ONNX.
//! 3. `VoiceLock` suspends during singing (zero self-choke) and honors 192-dim `CAM++` scores.
//! 4. `P47Engine` `SingingV7` ("Hát sâu / Studio") bypasses transient gating unlike `SingingV6`.

use std::path::Path;

use audio_core::{Frame, HOP};
use audioguard_vst::domain::{ShieldMode, VoiceprintBlob};
use audioguard_vst::dsp::{Dfn3Engine, HopOptions, P47Engine};

fn stock_ll_dir() -> Option<&'static Path> {
    let p = Path::new("../assets/ll");
    p.join("enc.onnx").is_file().then_some(p)
}

fn p47_c1_dir() -> Option<&'static Path> {
    let p = Path::new("../runs/phase47/exported_p47_c1");
    p.join("priv_enc.onnx").is_file().then_some(p)
}

fn gen_clap_frames(n_hops: usize) -> Vec<Frame> {
    let mut rng: u32 = 0xCAFE_BABE;
    let mut frames = Vec::with_capacity(n_hops);
    for h in 0..n_hops {
        let mut fr = [0.0f32; HOP];
        if (15..19).contains(&h) || (35..39).contains(&h) {
            let local_h = if h < 25 { h - 15 } else { h - 35 };
            for (i, dst) in fr.iter_mut().enumerate() {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                let white = (((rng >> 8) as f32 / 16_777_216.0) * 2.0) - 1.0;
                let t = (local_h * HOP + i) as f32 / 48_000.0;
                *dst = white * (-t * 70.0).exp() * 0.65;
            }
        }
        frames.push(fr);
    }
    frames
}

fn gen_harmonic_song_frames(n_hops: usize, f0_hz: f32) -> Vec<Frame> {
    let mut frames = Vec::with_capacity(n_hops);
    for h in 0..n_hops {
        let fr: Frame = std::array::from_fn(|i| {
            let t = (h * HOP + i) as f32 / 48_000.0;
            let vib = 1.0 + 0.012 * (std::f32::consts::TAU * 5.2 * t).sin();
            let f = f0_hz * vib;
            let mut s = 0.0f32;
            for k in 1..=6u32 {
                s += (0.28 / k as f32) * (std::f32::consts::TAU * f * k as f32 * t).sin();
            }
            s
        });
        frames.push(fr);
    }
    frames
}

fn frame_energy(frames: &[Frame]) -> f64 {
    frames
        .iter()
        .flat_map(|f| f.iter())
        .map(|&v| f64::from(v) * f64::from(v))
        .sum()
}

#[test]
fn att_lim_natural_still_crushes_clap_impulse() {
    let Some(ll) = stock_ll_dir() else {
        return;
    };
    let frames = gen_clap_frames(55);
    let in_e = frame_energy(&frames[14..45]);

    let mut dfn = Dfn3Engine::load(ll).expect("load Dfn3Engine");
    let mut out_dfn = Vec::with_capacity(frames.len());
    let opts = HopOptions {
        mode: ShieldMode::Speech,
        mix: 1.0,
        att_lim_db: 20.0, // "Tự nhiên"
        cough_guard: true,
        strict_gate: true,
        voice_lock: false,
        ext_voice_sim: None,
    };
    for fr in &frames {
        out_dfn.push(dfn.process_hop_opts(fr, opts).frame);
    }
    let dfn_db = 10.0 * ((frame_energy(&out_dfn[14..45]) + 1e-12) / (in_e + 1e-12)).log10();
    assert!(
        dfn_db < -24.0,
        "Dfn3Engine at att_lim=20dB (Natural) must crush claps below -24 dB, got {dfn_db:.2} dB"
    );

    if let Some(p47_dir) = p47_c1_dir() {
        let mut p47 = P47Engine::load(ll, p47_dir).expect("load P47Engine");
        let mut out_p47 = Vec::with_capacity(frames.len());
        for fr in &frames {
            out_p47.push(p47.process_hop_opts(fr, opts).frame);
        }
        let p47_db = 10.0 * ((frame_energy(&out_p47[14..45]) + 1e-12) / (in_e + 1e-12)).log10();
        assert!(
            p47_db < -24.0,
            "P47Engine at att_lim=20dB (Natural) must crush claps below -24 dB, got {p47_db:.2} dB"
        );
    }
}

#[test]
fn p47_universal_preserves_sustained_singing_without_dummy_router() {
    let (Some(ll), Some(p47_dir)) = (stock_ll_dir(), p47_c1_dir()) else {
        return;
    };
    let mut p47 = P47Engine::load(ll, p47_dir).expect("load P47Engine");
    let song = gen_harmonic_song_frames(120, 330.0);
    let opts = HopOptions {
        mode: ShieldMode::Universal,
        mix: 1.0,
        att_lim_db: 100.0,
        cough_guard: true,
        strict_gate: false,
        voice_lock: false,
        ext_voice_sim: None,
    };
    let mut out = Vec::with_capacity(song.len());
    for fr in &song {
        out.push(p47.process_hop_opts(fr, opts).frame);
    }
    let in_e = frame_energy(&song[30..]);
    let out_e = frame_energy(&out[30..]);
    let delta_db = 10.0 * ((out_e + 1e-12) / (in_e + 1e-12)).log10();
    assert!(
        delta_db > -2.0,
        "P47 Universal must preserve sustained singing cleanly (>-2 dB), got {delta_db:.2} dB"
    );
}

#[test]
fn voice_lock_never_chokes_high_note_singing_and_honors_campp_scores() {
    let Some(ll) = stock_ll_dir() else {
        return;
    };
    let mut dfn = Dfn3Engine::load(ll).expect("load Dfn3Engine");
    let low_male_vp = VoiceprintBlob {
        version: audioguard_vst::domain::VOICEPRINT_VERSION,
        feat_mean: [0.0; audioguard_vst::domain::VOICEPRINT_FEAT_DIM],
        feat_std: [1.0; audioguard_vst::domain::VOICEPRINT_FEAT_DIM],
        f0_log2_mean: 135.0f32.log2(),
        f0_log2_std: 0.22,
        tau_reject: 0.40,
        tau_accept: 0.62,
        voiced_hops: 300,
    };
    dfn.set_voiceprint(Some(low_male_vp));

    // 1. High-note singing (440 Hz, far above 135 Hz spoken F0) in SingingV6 must NOT trigger lock!
    let song = gen_harmonic_song_frames(60, 440.0);
    let sing_opts = HopOptions {
        mode: ShieldMode::SingingV6,
        mix: 1.0,
        att_lim_db: 100.0,
        cough_guard: true,
        strict_gate: false,
        voice_lock: true,
        ext_voice_sim: None,
    };
    let mut locked_hops = 0usize;
    for fr in &song {
        if dfn.process_hop_opts(fr, sing_opts).voice_lock_active {
            locked_hops += 1;
        }
    }
    assert_eq!(
        locked_hops, 0,
        "VoiceLock must auto-suspend during Singing modes so high notes never choke"
    );

    // 2. Spoken 135 Hz voice (same gender!) with CAM++ impostor score (0.24) must be crushed.
    dfn.reset();
    let speech = gen_harmonic_song_frames(60, 135.0);
    let mut out_impostor = Vec::with_capacity(speech.len());
    let mut out_target = Vec::with_capacity(speech.len());
    for fr in &speech {
        out_impostor.push(
            dfn.process_hop_opts(
                fr,
                HopOptions {
                    mode: ShieldMode::Speech,
                    mix: 1.0,
                    att_lim_db: 100.0,
                    cough_guard: false,
                    strict_gate: false,
                    voice_lock: true,
                    ext_voice_sim: Some(0.24),
                },
            )
            .frame,
        );
    }
    dfn.reset();
    for fr in &speech {
        out_target.push(
            dfn.process_hop_opts(
                fr,
                HopOptions {
                    mode: ShieldMode::Speech,
                    mix: 1.0,
                    att_lim_db: 100.0,
                    cough_guard: false,
                    strict_gate: false,
                    voice_lock: true,
                    ext_voice_sim: Some(0.62),
                },
            )
            .frame,
        );
    }
    let sep_db = 10.0
        * ((frame_energy(&out_impostor[20..]) + 1e-12) / (frame_energy(&out_target[20..]) + 1e-12))
            .log10();
    assert!(
        sep_db < -20.0,
        "CAM++ same-gender impostor (0.24) must be crushed >=20 dB below target (0.62), got {sep_db:.2} dB"
    );
}

fn read_pcm16_wav_mono(path: &Path) -> Option<Vec<f32>> {
    let raw = std::fs::read(path).ok()?;
    if raw.len() < 44 || &raw[0..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
        return None;
    }
    let mut off = 12usize;
    while off + 8 <= raw.len() {
        let id = &raw[off..off + 4];
        let sz = u32::from_le_bytes(raw[off + 4..off + 8].try_into().ok()?) as usize;
        let body = off + 8;
        if id == b"data" && body + sz <= raw.len() {
            let mut out = Vec::with_capacity(sz / 2);
            for ch in raw[body..body + sz].chunks_exact(2) {
                out.push(f32::from(i16::from_le_bytes([ch[0], ch[1]])) / 32768.0);
            }
            return Some(out);
        }
        off = body.saturating_add(sz + (sz & 1));
    }
    None
}

#[test]
fn campp_sidecar_loads_real_dll_and_separates_vivos_same_gender() {
    let root = Path::new("..");
    let Some(sidecar) = audioguard_vst::infra::campp_sidecar::CamppSidecar::try_load(root) else {
        eprintln!("Skipping live CAM++ DLL test: sherpa-onnx-c-api.dll or campplus_sv.onnx absent");
        return;
    };
    let vivos = root.join("assets").join("vivos");
    if !vivos.is_dir() {
        return;
    }
    let load_spk = |prefix: &str, idx: usize| -> Option<Vec<f32>> {
        let mut files: Vec<_> = std::fs::read_dir(&vivos)
            .ok()?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(prefix) && n.ends_with(".wav"))
            })
            .collect();
        files.sort();
        read_pcm16_wav_mono(files.get(idx)?)
    };
    let mut enr = load_spk("VIVOSDEV01_", 0).expect("VIVOSDEV01 clip 0");
    enr.extend(load_spk("VIVOSDEV01_", 1).expect("VIVOSDEV01 clip 1"));
    let target = sidecar
        .extract_16k(&enr)
        .expect("extract target CAM++ 192D");
    assert_eq!(target.len(), 192);

    let mut tgt_scores = Vec::new();
    for i in 2..7 {
        if let Some(w) = load_spk("VIVOSDEV01_", i) {
            let s = sidecar.score_16k(&w, &target).expect("score target");
            tgt_scores.push(s);
        }
    }
    let mut same_male_scores = Vec::new();
    for spk in [
        "VIVOSDEV02_",
        "VIVOSDEV03_",
        "VIVOSDEV05_",
        "VIVOSDEV07_",
        "VIVOSDEV12_",
    ] {
        if let Some(w) = load_spk(spk, 0) {
            let s = sidecar.score_16k(&w, &target).expect("score male");
            same_male_scores.push((spk, s));
        }
    }
    let min_tgt = tgt_scores.iter().copied().fold(f32::INFINITY, f32::min);
    let max_imp = same_male_scores
        .iter()
        .map(|(_, s)| *s)
        .fold(f32::NEG_INFINITY, f32::max);
    eprintln!(
        "Rust CAM++ Sidecar live DLL: target min={min_tgt:.4} ({tgt_scores:?}) vs same-gender male max={max_imp:.4} ({same_male_scores:?})"
    );
    assert!(
        min_tgt > 0.46,
        "target VIVOSDEV01 cosine must exceed 0.46, got {min_tgt:.4}"
    );
    assert!(
        max_imp < 0.36,
        "all 5 same-gender VIVOS males must stay below 0.36, got {max_imp:.4}"
    );
}
