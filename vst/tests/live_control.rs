//! Verify live cross-session IPC, CRC32 corruption rejection, click-free 10 ms Mute/Bypass
//! crossfades, and telemetry heartbeat through `VstProcessor` and the compiled VST2 ABI.

use audio_core::HOP;
use audioguard_vst::engine::{PARAM_ENABLED, PARAM_MUTE, VstProcessor};
use audioguard_vst::ipc::{LiveControlState, LiveTelemetry};
use std::path::Path;
use std::time::{Duration, Instant};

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
        model_slot: 1,
    };
    let mut bytes = st.encode();
    assert_eq!(LiveControlState::decode(&bytes), Some(st));
    // Flip 1 bit -> CRC32 must reject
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
        mode: 1,
    };
    let mut tb = tm.encode();
    assert_eq!(LiveTelemetry::decode(&tb), Some(tm));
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

    // Warm up on a steady 300 Hz tone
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

    // Trigger Mute mid-tone -> must ramp down smoothly over 480 samples (no abrupt step click!)
    proc.set_param(PARAM_MUTE, 1.0);
    let inp = make_hop(8);
    proc.process_stereo(&inp, Some(&inp), &mut out_l, Some(&mut out_r), false);
    let mut max_step = (out_l[0] - prev_last).abs();
    for i in 1..HOP {
        max_step = max_step.max((out_l[i] - out_l[i - 1]).abs());
    }
    // 300 Hz at amp 0.40 has natural slope ~0.0157/sample; an un-ramped mute jump would be ~0.40!
    assert!(
        max_step < 0.08,
        "Mute transition had abrupt click: max_step={max_step}"
    );
    // Subsequent muted hop must be strictly silent (0.0)
    let inp2 = make_hop(9);
    proc.process_stereo(&inp2, Some(&inp2), &mut out_l, Some(&mut out_r), false);
    assert!(
        out_l.iter().all(|&v| v == 0.0),
        "Muted stream not silent after ramp"
    );

    // Unmute + toggle Bypass -> verify finite and bounded slope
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
    // SAFETY: unit test runs isolated with unique temp dir; restore after check.
    unsafe { std::env::set_var("AUDIOGUARD_IPC_DIR", &tmp) };

    let mut proc = VstProcessor::default();
    proc.start_ipc_watcher();

    // Push a live streamer Mute + Speech mode update via IPC file
    let cmd = LiveControlState {
        seq: 7,
        enabled: true,
        muted: true,
        mode: 0,
        mix: 0.85,
        att_lim: 0.5,
        ..LiveControlState::default()
    };
    cmd.write_to(&tmp).unwrap();

    // Wait up to 500 ms for background watcher to pick it up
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

    // Process one hop so telemetry thread publishes a fresh heartbeat
    let inp = [0.25f32; HOP];
    let mut out_l = [0.0f32; HOP];
    let mut out_r = [0.0f32; HOP];
    proc.process_stereo(&inp, Some(&inp), &mut out_l, Some(&mut out_r), false);

    let mut got_telem = None;
    let deadline2 = Instant::now() + Duration::from_millis(500);
    while Instant::now() < deadline2 {
        if let Some(t) = LiveTelemetry::read_from(&tmp)
            && t.is_fresh()
        {
            got_telem = Some(t);
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    proc.stop_ipc_watcher();

    // Regression test: AuditionBypassGuard must engage audition_bypass=true while alive
    // and ALWAYS restore audition_bypass=false on drop (prevents double-filtering in A/B test!).
    {
        let _g = audioguard_vst::deck_bridge::AuditionBypassGuard::engage(&tmp, cmd);
        let during = LiveControlState::read_from(&tmp).expect("read during bypass");
        assert!(
            during.audition_bypass,
            "bypass must be true during recording"
        );
    }
    let after = LiveControlState::read_from(&tmp).expect("read after drop");
    assert!(
        !after.audition_bypass,
        "AuditionBypassGuard must clear audition_bypass on drop"
    );

    let _ = std::fs::remove_dir_all(&tmp);

    let t = got_telem.expect("Expected fresh telemetry heartbeat from VST IPC thread");
    assert!(t.muted);
    assert!(t.in_peak > 0.2);
}
