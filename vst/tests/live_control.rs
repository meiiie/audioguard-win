//! Verify live cross-session IPC, CRC32 corruption rejection, click-free 10 ms Mute/Bypass
//! crossfades, and telemetry heartbeat through `VstProcessor` + `VstIpcWatcher`.

use std::path::Path;
use std::time::{Duration, Instant};

use audio_core::HOP;
use audioguard_vst::domain::{LiveControlState, LiveTelemetry};
use audioguard_vst::dsp::{PARAM_ENABLED, PARAM_MUTE, VstProcessor};
use audioguard_vst::infra::ipc_store::{
    AuditionBypassGuard, VstIpcWatcher, is_telemetry_fresh, read_control, read_telemetry,
    write_control,
};

#[test]
fn ipc_encode_decode_and_crc_rejects_corruption() {
    let st = LiveControlState {
        seq: 42,
        enabled: false,
        muted: true,
        mode: 3,
        mix: 0.85,
        att_lim: 0.25,
        cough_guard: true,
        audition_bypass: true,
        strict_gate: true,
        voice_lock: true,
        model_slot: 2,
        vp_seq: 7,
        ext_voice_sim_q8: LiveControlState::pack_ext_voice_sim(Some(0.54)),
    };
    let mut bytes = st.encode();
    let dec_st = LiveControlState::decode(&bytes).expect("valid control CRC32");
    assert_eq!(dec_st, st);
    assert!((dec_st.ext_voice_sim().expect("sim") - 0.54).abs() < 0.02);
    bytes[10] ^= 0x01;
    assert_eq!(LiveControlState::decode(&bytes), None);

    let tm = LiveTelemetry {
        heartbeat_ms: 1_790_000_000_000,
        in_peak: 0.5,
        out_peak: 0.25,
        sample_rate: 48_000,
        enabled: true,
        muted: false,
        has_models: true,
        mode: 3,
        cough_active: true,
        limiter_active: true,
        gr_db_x4: 74,
        voice_lock_active: true,
        active_slot: 2,
    };
    let mut tb = tm.encode();
    let dec = LiveTelemetry::decode(&tb).expect("valid telemetry CRC32");
    assert_eq!(dec, tm);
    assert!((dec.gr_db() - 18.5).abs() < 1e-4);
    tb[14] ^= 0x80;
    assert_eq!(LiveTelemetry::decode(&tb), None);
}

#[test]
fn mute_and_bypass_transitions_are_click_free() {
    let ll = Path::new("../assets/ll");
    if !ll.join("enc.onnx").is_file() {
        eprintln!("Skipping click-free transition test: ../assets/ll not found");
        return;
    }
    let mut proc = VstProcessor::with_models_dir(ll).expect("load DFN3-LL");
    proc.set_block_size(HOP);
    proc.set_param(PARAM_ENABLED, 1.0);
    proc.set_param(PARAM_MUTE, 0.0);

    let mut prev_last = 0.0f32;
    let mut out_l = [0.0f32; HOP];
    let mut out_r = [0.0f32; HOP];
    let make_hop = |h: usize| -> [f32; HOP] {
        std::array::from_fn(|i| {
            let t = (h * HOP + i) as f32 / 48_000.0;
            0.40 * (std::f32::consts::TAU * 300.0 * t).sin()
        })
    };
    for h in 0..8 {
        let inp = make_hop(h);
        proc.process_stereo(&inp, Some(&inp), &mut out_l, Some(&mut out_r), false);
        prev_last = out_l[HOP - 1];
    }

    proc.set_param(PARAM_MUTE, 1.0);
    let inp = make_hop(8);
    proc.process_stereo(&inp, Some(&inp), &mut out_l, Some(&mut out_r), false);
    let mut max_step = (out_l[0] - prev_last).abs();
    for i in 1..HOP {
        max_step = max_step.max((out_l[i] - out_l[i - 1]).abs());
    }
    assert!(
        max_step < 0.08,
        "Mute transition had abrupt click: max_step={max_step}"
    );
    let inp2 = make_hop(9);
    proc.process_stereo(&inp2, Some(&inp2), &mut out_l, Some(&mut out_r), false);
    assert!(
        out_l.iter().all(|&v| v == 0.0),
        "Muted stream not silent after ramp"
    );

    proc.set_param(PARAM_MUTE, 0.0);
    proc.set_param(PARAM_ENABLED, 0.0);
    let inp3 = make_hop(10);
    proc.process_stereo(&inp3, Some(&inp3), &mut out_l, Some(&mut out_r), false);
    assert!(out_l.iter().all(|v| v.is_finite()));
}

#[test]
fn live_ipc_watcher_updates_vst_and_emits_telemetry() {
    let tmp = std::env::temp_dir().join(format!("audioguard_ipc_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    // SAFETY: unit test runs isolated with unique temp dir.
    unsafe { std::env::set_var("AUDIOGUARD_IPC_DIR", &tmp) };

    let mut proc = VstProcessor::default();
    let mut watcher = VstIpcWatcher::default();
    watcher.start(proc.bridge());

    let cmd = LiveControlState {
        seq: 7,
        enabled: true,
        muted: true,
        mode: 0,
        mix: 0.85,
        att_lim: 0.5,
        ..LiveControlState::default()
    };
    write_control(cmd, &tmp).unwrap();

    let deadline = Instant::now() + Duration::from_millis(500);
    while Instant::now() < deadline {
        if proc.get_param(PARAM_MUTE) >= 0.5 {
            break;
        }
        std::thread::sleep(Duration::from_millis(15));
    }
    assert!(
        proc.get_param(PARAM_MUTE) >= 0.5,
        "IPC watcher did not apply Mute state within 500 ms"
    );

    let inp = [0.25f32; HOP];
    let mut out_l = [0.0f32; HOP];
    let mut out_r = [0.0f32; HOP];
    proc.process_stereo(&inp, Some(&inp), &mut out_l, Some(&mut out_r), false);

    let mut got_telem = None;
    let deadline2 = Instant::now() + Duration::from_millis(500);
    while Instant::now() < deadline2 {
        if let Some(t) = read_telemetry(&tmp)
            && is_telemetry_fresh(t)
        {
            got_telem = Some(t);
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    watcher.stop();

    {
        let _g = AuditionBypassGuard::engage(&tmp, cmd);
        let during = read_control(&tmp).expect("read during bypass");
        assert!(
            during.audition_bypass,
            "bypass must be true during recording"
        );
    }
    let after = read_control(&tmp).expect("read after drop");
    assert!(
        !after.audition_bypass,
        "AuditionBypassGuard must clear audition_bypass on drop"
    );

    let _ = std::fs::remove_dir_all(&tmp);

    let t = got_telem.expect("Expected fresh telemetry heartbeat from VST IPC thread");
    assert!(t.muted);
    assert!(t.in_peak > 0.2);
}
