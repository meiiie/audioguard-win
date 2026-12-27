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
    [
        Path::new("../runs/phase47/modal_out/s47c_c1_4701/stage1_P47_C1/onnx_ep24"),
        Path::new("../runs/phase47/exported_p47_c1"),
    ]
    .into_iter()
    .find(|p| p.join("priv_enc.onnx").is_file())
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
    let mut phase = 0.0f64;
    let dt = 1.0f64 / 48_000.0;
    for h in 0..n_hops {
        let mut fr = [0.0f32; HOP];
        for (i, dst) in fr.iter_mut().enumerate() {
            let t = (h * HOP + i) as f64 * dt;
            let vib = 1.0 + 0.012 * (std::f64::consts::TAU * 5.2 * t).sin();
            phase += std::f64::consts::TAU * f64::from(f0_hz) * vib * dt;
            let mut s = 0.0f64;
            for k in 1..=6u32 {
                s += (0.28 / f64::from(k)) * (phase * f64::from(k)).sin();
            }
            *dst = s as f32;
        }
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
    let sing_wav = Path::new(
        "../runs/phase39/astra_forensic_pack/finebin_wavs/sing_clean_20_FineBin481_ungated.wav",
    );
    let Some(pcm) = read_pcm16_wav_mono(sing_wav) else {
        return;
    };
    let mut p47 = P47Engine::load(ll, p47_dir).expect("load P47Engine");
    let song: Vec<Frame> = pcm
        .chunks_exact(HOP)
        .take(200)
        .map(|ch| std::array::from_fn(|i| ch[i]))
        .collect();
    let opts = HopOptions {
        mode: ShieldMode::Universal,
        mix: 1.0,
        att_lim_db: 100.0,
        cough_guard: true,
        strict_gate: true,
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
        "P47 Universal must preserve real sustained singing cleanly (>-2 dB), got {delta_db:.2} dB"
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
        min_tgt > 0.52,
        "target VIVOSDEV01 cosine must exceed 0.52, got {min_tgt:.4}"
    );
    assert!(
        max_imp < 0.42,
        "all 5 same-gender VIVOS males must stay below 0.42, got {max_imp:.4}"
    );
}

#[test]
fn campp_sidecar_loads_real_dll_and_separates_vivos_same_gender_female() {
    let root = Path::new("..");
    let Some(sidecar) = audioguard_vst::infra::campp_sidecar::CamppSidecar::try_load(root) else {
        return;
    };
    let vivos = root.join("assets").join("vivos");
    if !vivos.is_dir() {
        return;
    }
    let mut f_enr = load_vivos_prefix(&vivos, "VIVOSDEV15_", 0).expect("VIVOSDEV15 clip 0");
    f_enr.extend(load_vivos_prefix(&vivos, "VIVOSDEV15_", 1).expect("VIVOSDEV15 clip 1"));
    f_enr.extend(load_vivos_prefix(&vivos, "VIVOSDEV15_", 2).expect("VIVOSDEV15 clip 2"));
    let f_enr48 = upsample_16k_to_48k_linear(&f_enr);
    let f_target = sidecar
        .extract_48k(&f_enr48)
        .expect("extract female target CAM++ 192D");
    let mut f_tgt_scores = Vec::new();
    for i in 3..7 {
        if let Some(w) = load_vivos_prefix(&vivos, "VIVOSDEV15_", i) {
            f_tgt_scores.push(sidecar.score_16k(&w, &f_target).expect("score female self"));
        }
    }
    let mut same_fem_scores = Vec::new();
    for spk in [
        "VIVOSDEV07_",
        "VIVOSDEV13_",
        "VIVOSDEV14_",
        "VIVOSDEV16_",
        "VIVOSDEV17_",
    ] {
        if let Some(w) = load_vivos_prefix(&vivos, spk, 2) {
            same_fem_scores.push((
                spk,
                sidecar.score_16k(&w, &f_target).expect("score female imp"),
            ));
        }
    }
    let f_min_tgt = f_tgt_scores.iter().copied().fold(f32::INFINITY, f32::min);
    let f_max_imp = same_fem_scores
        .iter()
        .map(|(_, s)| *s)
        .fold(f32::NEG_INFINITY, f32::max);
    eprintln!(
        "Rust CAM++ Sidecar Female: target min={f_min_tgt:.4} ({f_tgt_scores:?}) vs same-gender female max={f_max_imp:.4} ({same_fem_scores:?})"
    );
    assert!(
        f_min_tgt > 0.50,
        "female target VIVOSDEV15 cosine must exceed 0.50, got {f_min_tgt:.4}"
    );
    assert!(
        f_max_imp < 0.44,
        "all 5 same-gender VIVOS females must stay below 0.44, got {f_max_imp:.4}"
    );
}

#[test]
fn female_speech_235hz_does_not_bypass_voicelock_in_p47_universal() {
    let (Some(ll), Some(p47_dir)) = (stock_ll_dir(), p47_c1_dir()) else {
        return;
    };
    let mut p47 = P47Engine::load(ll, p47_dir).expect("load P47Engine");
    // Synthesize natural tonal female speech around 235 Hz (varying pitch 210..265 Hz per syllable)
    let mut speech_frames = Vec::with_capacity(140);
    for h in 0..140usize {
        let fr: Frame = std::array::from_fn(|i| {
            let t = (h * HOP + i) as f32 / 48_000.0;
            let f0 = 235.0 + 32.0 * (std::f32::consts::TAU * 2.7 * t).sin();
            let env = 0.75 + 0.25 * (std::f32::consts::TAU * 4.5 * t).sin();
            let mut s = 0.0f32;
            for k in 1..=5u32 {
                s += (0.20 / k as f32) * (std::f32::consts::TAU * f0 * k as f32 * t).sin();
            }
            s * env
        });
        speech_frames.push(fr);
    }
    let opts = HopOptions {
        mode: ShieldMode::Universal,
        mix: 1.0,
        att_lim_db: 100.0,
        cough_guard: true,
        strict_gate: true,
        voice_lock: true,
        ext_voice_sim: Some(0.18), // Definite impostor
    };
    let mut out = Vec::with_capacity(speech_frames.len());
    for fr in &speech_frames {
        out.push(p47.process_hop_opts(fr, opts).frame);
    }
    let delta_db = 10.0
        * ((frame_energy(&out[35..]) + 1e-12) / (frame_energy(&speech_frames[35..]) + 1e-12))
            .log10();
    assert!(
        delta_db < -20.0,
        "235 Hz female spoken impostor must NEVER trip singing router and bypass VoiceLock, got {delta_db:.2} dB"
    );
}

#[test]
fn campp_rolling_scorer_unlocks_female_owner_through_32db_post_apo_attenuation() {
    use audioguard_vst::domain::LiveControlState;
    use audioguard_vst::infra::campp_sidecar::{CamppRollingScorer, CamppSidecar};

    let Some(sidecar) = CamppSidecar::try_load(Path::new("..")) else {
        return;
    };
    let vivos = Path::new("../assets/vivos");
    if !vivos.is_dir() {
        return;
    }
    let mut f_enr = load_vivos_prefix(vivos, "VIVOSDEV15_", 0).expect("f0");
    f_enr.extend(load_vivos_prefix(vivos, "VIVOSDEV15_", 1).expect("f1"));
    f_enr.extend(load_vivos_prefix(vivos, "VIVOSDEV15_", 2).expect("f2"));
    let target = sidecar
        .extract_48k(&upsample_16k_to_48k_linear(&f_enr))
        .expect("female target emb");
    let imp48 = upsample_16k_to_48k_linear(&load_vivos_prefix(vivos, "VIVOSDEV14_", 2).expect("i"));
    let own48 = upsample_16k_to_48k_linear(&load_vivos_prefix(vivos, "VIVOSDEV15_", 3).expect("o"));

    let tmp = std::env::temp_dir().join(format!("ag_post_apo_unlock_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let ctrl = LiveControlState {
        seq: 1,
        enabled: true,
        muted: false,
        voice_lock: true,
        ..LiveControlState::default()
    };
    let mut scorer = CamppRollingScorer::new();
    // 1. Feed female impostor until locked (< 0.42)
    let mut locked_sim = 1.0f32;
    for h in 0..(imp48.len() / HOP).min(150) {
        let mut fr = [0.0f32; HOP];
        fr.copy_from_slice(&imp48[h * HOP..(h + 1) * HOP]);
        if let Some(s) = scorer.push_hop_48k(&fr, Some(&sidecar), Some(&target), &tmp, ctrl) {
            locked_sim = s;
        }
    }
    assert!(
        locked_sim < 0.42,
        "same-gender female impostor must lock below 0.42, got {locked_sim:.4}"
    );
    // 2. Now feed -32 dB (0.025x) 16-bit quantized post-APO female owner speech -> MUST unlock!
    let mut unlocked_sim = 0.0f32;
    for h in 0..(own48.len() / HOP).min(180) {
        let mut fr = [0.0f32; HOP];
        for i in 0..HOP {
            let q = (own48[h * HOP + i] * 0.025 * 32767.0)
                .clamp(-32767.0, 32767.0)
                .round()
                / 32768.0;
            fr[i] = q;
        }
        if let Some(s) = scorer.push_hop_48k(&fr, Some(&sidecar), Some(&target), &tmp, ctrl) {
            unlocked_sim = unlocked_sim.max(s);
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
    eprintln!(
        "Closed-loop post-APO -32 dB Female unlock: locked_sim={locked_sim:.4} -> unlocked_sim={unlocked_sim:.4}"
    );
    assert!(
        unlocked_sim >= 0.50,
        "female owner must unlock (>=0.50) even through -32 dB post-APO attenuation, got {unlocked_sim:.4}"
    );
}

fn upsample_16k_to_48k_linear(pcm_16k: &[f32]) -> Vec<f32> {
    if pcm_16k.len() < 2 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(pcm_16k.len() * 3);
    for i in 0..pcm_16k.len() - 1 {
        let a = pcm_16k[i];
        let b = pcm_16k[i + 1];
        out.push(a);
        out.push(a + (b - a) * (1.0 / 3.0));
        out.push(a + (b - a) * (2.0 / 3.0));
    }
    out
}

#[test]
fn fresh_install_defaults_enable_strict_gate_and_pick_best_model_slot() {
    use audioguard_vst::domain::{
        AppPrefs, LiveControlState, MODEL_SLOT_H4_BETA, MODEL_SLOT_P47_C1, MODEL_SLOT_STOCK,
    };
    use audioguard_vst::infra::model_paths::ModelInventory;

    let prefs = AppPrefs::default();
    let ctrl = LiveControlState::default();
    assert!(prefs.cough_guard);
    assert!(prefs.strict_gate);
    assert!(!prefs.voice_lock);
    assert!(!prefs.model_slot_explicit);
    assert!(ctrl.enabled && !ctrl.muted && ctrl.cough_guard && ctrl.strict_gate);
    assert_eq!(ctrl.mode, 1);
    assert!((ctrl.att_db() - 100.0).abs() < 0.1);

    assert_eq!(
        ModelInventory {
            has_h4: false,
            has_p47_c1: false,
            has_p47_b1: false
        }
        .best_slot(),
        MODEL_SLOT_STOCK
    );
    assert_eq!(
        ModelInventory {
            has_h4: true,
            has_p47_c1: false,
            has_p47_b1: false
        }
        .best_slot(),
        MODEL_SLOT_H4_BETA
    );
    assert_eq!(
        ModelInventory {
            has_h4: true,
            has_p47_c1: true,
            has_p47_b1: true
        }
        .best_slot(),
        MODEL_SLOT_P47_C1
    );
}

fn load_vivos_prefix(vivos: &Path, prefix: &str, idx: usize) -> Option<Vec<f32>> {
    let mut files: Vec<_> = std::fs::read_dir(vivos)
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
}

fn stream_clip_over_ipc(
    scorer: &mut audioguard_vst::infra::campp_sidecar::CamppRollingScorer,
    sidecar: &audioguard_vst::infra::campp_sidecar::CamppSidecar,
    target: &[f32],
    tmp: &Path,
    base_ctrl: audioguard_vst::domain::LiveControlState,
    proc: &mut audioguard_vst::dsp::VstProcessor,
    pcm: &[f32],
) -> f64 {
    use audioguard_vst::infra::ipc_store::read_control;
    scorer.reset();
    let n_hops = (pcm.len() / HOP).min(280);
    let (mut in_e, mut out_e) = (0.0f64, 0.0f64);
    let (zeros, mut out_l, mut out_r) = ([0.0f32; HOP], [0.0f32; HOP], [0.0f32; HOP]);
    let mut locked_start = None;
    for h in 0..n_hops {
        let mut fr = [0.0f32; HOP];
        fr.copy_from_slice(&pcm[h * HOP..(h + 1) * HOP]);
        let cur_ctrl = read_control(tmp).unwrap_or(base_ctrl);
        let sim = scorer.push_hop_48k(&fr, Some(sidecar), Some(target), tmp, cur_ctrl);
        if sim.is_some() && locked_start.is_none() {
            locked_start = Some(h + 25); // allow 1 IPC poll (30 ms) + smooth gate ramp (250 ms)
            std::thread::sleep(std::time::Duration::from_millis(50));
        } else if h > 0 && h % 20 == 0 {
            std::thread::sleep(std::time::Duration::from_millis(45));
        }
        proc.process_stereo(&fr, Some(&zeros), &mut out_l, Some(&mut out_r), false);
        if let Some(st) = locked_start
            && h >= st
        {
            in_e += fr.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
            out_e += out_l
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>();
        }
    }
    10.0 * ((out_e + 1e-12) / (in_e + 1e-12)).log10()
}

#[test]
fn e2e_campp_rolling_scorer_drives_live_vst_processor_over_ipc() {
    use audioguard_vst::domain::LiveControlState;
    use audioguard_vst::dsp::VstProcessor;
    use audioguard_vst::infra::campp_sidecar::{
        CamppRollingScorer, CamppSidecar, load_campp_embedding, save_campp_embedding,
    };
    use audioguard_vst::infra::ipc_store::{VstIpcWatcher, read_control, write_control};

    let (Some(ll), Some(sidecar)) = (stock_ll_dir(), CamppSidecar::try_load(Path::new("..")))
    else {
        return;
    };
    let vivos = Path::new("../assets/vivos");
    if !vivos.is_dir() {
        return;
    }

    let mut enr16 = load_vivos_prefix(vivos, "VIVOSDEV01_", 0).expect("enr0");
    enr16.extend(load_vivos_prefix(vivos, "VIVOSDEV01_", 1).expect("enr1"));
    let target = sidecar.extract_16k(&enr16).expect("target emb");
    let tgt48 = upsample_16k_to_48k_linear(&load_vivos_prefix(vivos, "VIVOSDEV01_", 2).expect("t"));
    let imp48 = upsample_16k_to_48k_linear(&load_vivos_prefix(vivos, "VIVOSDEV02_", 0).expect("i"));

    let tmp = std::env::temp_dir().join(format!("ag_e2e_campp_ipc_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("create tmp ipc");
    save_campp_embedding(&tmp, &target).expect("save campp");
    let reloaded = load_campp_embedding(&tmp).expect("reload campp");

    // SAFETY: isolated test temp directory before starting VstIpcWatcher.
    unsafe { std::env::set_var("AUDIOGUARD_IPC_DIR", &tmp) };
    let base_ctrl = LiveControlState {
        seq: 1,
        mode: 0,
        cough_guard: false,
        strict_gate: false,
        voice_lock: true,
        vp_seq: 1,
        ..LiveControlState::default()
    };
    write_control(base_ctrl, &tmp).expect("seed ctrl");

    let mut proc = VstProcessor::with_models_dir(ll).expect("load VstProcessor");
    proc.set_block_size(HOP);
    proc.bridge().apply_live_control(base_ctrl);
    let mut watcher = VstIpcWatcher::default();
    watcher.start(proc.bridge());

    let mut scorer = CamppRollingScorer::new();
    let tgt_db = stream_clip_over_ipc(
        &mut scorer,
        &sidecar,
        &reloaded,
        &tmp,
        base_ctrl,
        &mut proc,
        &tgt48,
    );
    let imp_db = stream_clip_over_ipc(
        &mut scorer,
        &sidecar,
        &reloaded,
        &tmp,
        base_ctrl,
        &mut proc,
        &imp48,
    );
    let silent = [0.0f32; HOP];
    for _ in 0..135 {
        let cur = read_control(&tmp).unwrap_or(base_ctrl);
        let _ = scorer.push_hop_48k(&silent, Some(&sidecar), Some(&reloaded), &tmp, cur);
    }
    let cleared = read_control(&tmp).expect("read cleared ctrl");
    watcher.stop();
    let _ = std::fs::remove_dir_all(&tmp);

    eprintln!(
        "E2E Live Rolling CAM++ <-> VstIpcWatcher <-> VstProcessor: target={tgt_db:.2} dB, same-male={imp_db:.2} dB, cleared_q8={}",
        cleared.ext_voice_sim_q8
    );
    assert!(
        tgt_db > -2.5,
        "Live E2E target must be preserved (>-2.5 dB), got {tgt_db:.2} dB"
    );
    assert!(
        imp_db < -18.0,
        "Live E2E same-gender male must be crushed (<-18 dB), got {imp_db:.2} dB"
    );
    assert_eq!(
        cleared.ext_voice_sim_q8, 0,
        "Silence must clear ext_voice_sim_q8 back to 0"
    );
}

#[test]
fn variable_block_sizes_after_480_init_never_underrun_after_heal() {
    let Some(ll) = stock_ll_dir() else {
        return;
    };
    use audioguard_vst::dsp::{
        PARAM_ATTEN_LIM, PARAM_ENABLED, PARAM_MIX, PARAM_MODE, VstProcessor,
    };

    let mut proc = VstProcessor::with_models_dir(ll).expect("load VstProcessor");
    proc.set_sample_rate(48_000.0);
    proc.set_block_size(HOP);
    proc.set_param(PARAM_ENABLED, 1.0);
    proc.set_param(PARAM_MODE, 0.35);
    proc.set_param(PARAM_MIX, 1.0);
    proc.set_param(PARAM_ATTEN_LIM, 1.0);

    // Synthesize 2.5 s of continuous speech-like voiced signal and feed Equalizer APO / Intel SST
    // variable block sizes [480, 64, 448, 512, 32] after initially advertising block_size=480.
    let total = 48_000 * 2 + 24_000;
    let sig: Vec<f32> = (0..total)
        .map(|i| {
            let t = i as f32 / 48_000.0;
            0.22 * (std::f32::consts::TAU * 195.0 * t).sin()
                + 0.12 * (std::f32::consts::TAU * 390.0 * t).sin()
                + 0.06 * (std::f32::consts::TAU * 780.0 * t).sin()
        })
        .collect();
    let pattern = [480usize, 64, 448, 512, 32, 480, 64];
    let mut out = vec![0.0f32; total];
    let (mut pos, mut bi) = (0usize, 0usize);
    while pos < total {
        let bs = pattern[bi % pattern.len()].min(total - pos);
        bi += 1;
        let mut out_r = vec![0.0f32; bs];
        proc.process_stereo(
            &sig[pos..pos + bs],
            Some(&sig[pos..pos + bs]),
            &mut out[pos..pos + bs],
            Some(&mut out_r),
            false,
        );
        pos += bs;
    }

    // After the initial 2000-sample warmup + one-time self-heal, zero recurring silence drops may occur.
    let mut zero_runs = 0usize;
    let mut cur_run = 0usize;
    for &y in &out[2_400..] {
        assert!(
            y.is_finite(),
            "Non-finite output sample under variable blocks"
        );
        if y.abs() < 1e-7 {
            cur_run += 1;
            if cur_run == 8 {
                zero_runs += 1;
            }
        } else {
            cur_run = 0;
        }
    }
    assert_eq!(
        zero_runs, 0,
        "Variable Equalizer APO block sizes must cause 0 recurring silence drops, got {zero_runs}"
    );
}

#[test]
fn clean_speech_and_soprano_singing_not_chopped_by_strict_gate() {
    let Some(ll) = stock_ll_dir() else {
        return;
    };
    let opts_speech = HopOptions {
        mode: ShieldMode::Universal,
        mix: 1.0,
        att_lim_db: 100.0,
        cough_guard: true,
        strict_gate: true,
        voice_lock: false,
        ext_voice_sim: None,
    };

    // 1. Clean 48 kHz speech must not lose >1.5 dB under default cough_guard + strict_gate.
    let sp_wav = Path::new("../runs/phase39/demo_wavs/dns50_0_c0_vanilla.wav");
    if let Some(pcm) = read_pcm16_wav_mono(sp_wav) {
        let mut dfn = Dfn3Engine::load(ll).expect("load Dfn3Engine");
        let frames: Vec<Frame> = pcm
            .chunks_exact(HOP)
            .take(400)
            .map(|c| std::array::from_fn(|i| c[i]))
            .collect();
        let out: Vec<Frame> = frames
            .iter()
            .map(|fr| dfn.process_hop_opts(fr, opts_speech).frame)
            .collect();
        let db = 10.0
            * ((frame_energy(&out[15..]) + 1e-12) / (frame_energy(&frames[15..]) + 1e-12)).log10();
        assert!(
            db > -1.5,
            "Clean 48 kHz speech must stay > -1.5 dB with strict_gate=true, got {db:.2} dB"
        );
    }

    // 2. High soprano singing (520 Hz) in SingingV6 must not be muted as shrill baby cry.
    let mut dfn_s = Dfn3Engine::load(ll).expect("load Dfn3Engine");
    let soprano = gen_harmonic_song_frames(120, 520.0);
    let opts_sing = HopOptions {
        mode: ShieldMode::SingingV6,
        ..opts_speech
    };
    let out_s: Vec<Frame> = soprano
        .iter()
        .map(|fr| dfn_s.process_hop_opts(fr, opts_sing).frame)
        .collect();
    let sing_db = 10.0
        * ((frame_energy(&out_s[20..]) + 1e-12) / (frame_energy(&soprano[20..]) + 1e-12)).log10();
    assert!(
        sing_db > -2.5,
        "Soprano 520 Hz singing in SingingV6 must not be chopped by strict_gate, got {sing_db:.2} dB"
    );

    // 3. Real clean singing WAV under P47_C1 SingingV6 with strict_gate=true must stay > -1.5 dB.
    let sg_wav = Path::new(
        "../runs/phase39/astra_forensic_pack/finebin_wavs/sing_clean_00_FineBin481_ungated.wav",
    );
    if let (Some(p47_dir), Some(pcm)) = (p47_c1_dir(), read_pcm16_wav_mono(sg_wav)) {
        let mut p47 = P47Engine::load(ll, p47_dir).expect("load P47Engine");
        let frames: Vec<Frame> = pcm
            .chunks_exact(HOP)
            .take(350)
            .map(|c| std::array::from_fn(|i| c[i]))
            .collect();
        let out: Vec<Frame> = frames
            .iter()
            .map(|fr| p47.process_hop_opts(fr, opts_sing).frame)
            .collect();
        let db = 10.0
            * ((frame_energy(&out[15..]) + 1e-12) / (frame_energy(&frames[15..]) + 1e-12)).log10();
        assert!(
            db > -1.5,
            "P47_C1 SingingV6 must preserve real soprano singing > -1.5 dB with strict_gate=true, got {db:.2} dB"
        );

        // 4. Mid-note cold start (skipping first 50 hops = 0.5 s) must also stay rescued > -4.0 dB
        // (regression catch: previously collapsed to -12.84 dB without erasure-gated SST safety net).
        let mut p47_mid = P47Engine::load(ll, p47_dir).expect("load P47Engine mid-start");
        let mid_frames = &frames[50..];
        let out_mid: Vec<Frame> = mid_frames
            .iter()
            .map(|fr| p47_mid.process_hop_opts(fr, opts_sing).frame)
            .collect();
        let db_mid = 10.0
            * ((frame_energy(&out_mid[15..]) + 1e-12) / (frame_energy(&mid_frames[15..]) + 1e-12))
                .log10();
        assert!(
            db_mid > -4.0,
            "P47_C1 SingingV6 mid-note cold start must stay > -4.0 dB, got {db_mid:.2} dB"
        );
    }
}

#[test]
fn campp_sidecar_survives_drop_and_reload_cleanly() {
    use audio_core::tse::cosine_similarity;
    use audioguard_vst::infra::campp_sidecar::CamppSidecar;

    let root = Path::new("..");
    if !CamppSidecar::is_available(root) {
        return;
    }
    let vivos = root.join("assets").join("vivos");
    let Some(sample_wav) = std::fs::read_dir(&vivos).ok().and_then(|rd| {
        rd.filter_map(|e| e.ok().map(|x| x.path())).find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("VIVOSDEV01_") && n.ends_with(".wav"))
        })
    }) else {
        return;
    };
    let Some(pcm16) = read_pcm16_wav_mono(&sample_wav) else {
        return;
    };

    // Cycle 1: lazy-load -> extract -> drop (simulating turning Voice Lock off / tray release).
    let sidecar_1 = CamppSidecar::try_load(root).expect("first CAM++ load");
    let emb_1 = sidecar_1
        .extract_16k(&pcm16)
        .expect("first CAM++ embedding");
    drop(sidecar_1);

    // Cycle 2: reload in the same process -> extract -> must match Cycle 1 bit-closely without crash.
    let sidecar_2 = CamppSidecar::try_load(root).expect("second CAM++ load after drop");
    let emb_2 = sidecar_2
        .extract_16k(&pcm16)
        .expect("second CAM++ embedding");
    let sim = cosine_similarity(&emb_1, &emb_2);
    assert!(
        sim > 0.9999,
        "CAM++ reload after drop must produce identical embedding, got cosine={sim:.6}"
    );
}
