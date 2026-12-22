use super::*;

#[test]
fn drift_corrections_preserve_edges_and_point_toward_target() {
    let input = std::array::from_fn(|i| i as f32 / 480.);
    for (fill, expected) in [(0, 481), (2, 480), (5, 479)] {
        let mut clock = ClockFollower::new(3);
        let mut output = [0.; 481];
        for _ in 0..200 {
            clock.stretch(fill, &input, &mut output);
        }
        let n = clock.stretch(fill, &input, &mut output);
        assert_eq!(n, expected);
        assert_eq!(output[0], input[0]);
        assert_eq!(output[n - 1], input[HOP - 1]);
        assert!(output[..n].windows(2).all(|p| p[0] < p[1]));
    }
}

#[test]
fn packet_boundaries_preserve_audio() {
    for seed in [1u32, 73, 9001] {
        let mut rng = seed;
        let mut input = Vec::new();
        for _ in 0..HOP * 101 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            input.push(rng as i32 as f32 / i32::MAX as f32);
        }
        for size in [1, 7, 127, 480, 961, 1920, 3840, 7680] {
            let mut framer = Framer::default();
            let mut actual = Vec::new();
            for chunk in input.chunks(size) {
                for &x in chunk {
                    if let Some(frame) = framer.push(x) {
                        actual.extend_from_slice(frame)
                    }
                }
            }
            assert_eq!(actual, input);
        }
    }
}

#[test]
fn finite_clipping() {
    assert_eq!(
        [f32::NAN, f32::INFINITY, -2., 0.5, 1.2].map(pcm),
        [0., 0., -1., 0.5, 1.]
    );
}

#[test]
fn gate_gain_guards_silence_and_respects_peak_headroom() {
    assert_eq!(gate_gain(&[]), None);
    assert_eq!(gate_gain(&[0.0; 480]), None);
    // -85 dBFS thermal noise (~5.6e-5 RMS) must be rejected immediately.
    assert_eq!(gate_gain(&[5.6e-5; 480]), None);
    // -50 dBFS quiet signal (RMS ~0.00316) is lifted to -20 dBFS (0.1 RMS).
    let quiet = [0.003_162_277_7f32; 480];
    let g = gate_gain(&quiet).unwrap();
    assert!((g * 0.003_162_277_7 - 0.1).abs() < 1e-4);
    // Spike prevents clipping above 0.95 peak.
    let mut spiky = [0.003f32; 480];
    spiky[10] = 0.5;
    let gs = gate_gain(&spiky).unwrap();
    assert!((gs * 0.5) <= 0.9501 && gs >= 1.0);
    // Nominal -14 dBFS signal stays at unity gain (never attenuated).
    assert_eq!(gate_gain(&[0.2; 480]), Some(1.0));
}

#[test]
fn causal_gate_gain_is_strictly_causal_guards_silence_and_caps_peaks() {
    let mut cg = CausalGateGain::new();
    assert_eq!(cg.next_gain(&[]), None);
    // -85 dBFS thermal silence stays rejected across 500 hops.
    for _ in 0..500 {
        assert_eq!(cg.next_gain(&[5.6e-5; HOP]), None);
    }
    // Strict causality: modifying hop k+1 must produce bit-identical gains for hops 0..=k.
    let mut a = CausalGateGain::new();
    let mut b = CausalGateGain::new();
    let hop0 = [0.003_162_277_7f32; HOP];
    let hop1 = [0.004_0f32; HOP];
    let hop2_a = [0.004_0f32; HOP];
    let hop2_b = [0.90f32; HOP];
    let g0a = a.next_gain(&hop0).unwrap();
    let g0b = b.next_gain(&hop0).unwrap();
    let g1a = a.next_gain(&hop1).unwrap();
    let g1b = b.next_gain(&hop1).unwrap();
    assert_eq!(g0a.to_bits(), g0b.to_bits());
    assert_eq!(g1a.to_bits(), g1b.to_bits());
    // Quiet -50 dBFS signal is lifted toward -20 dBFS without exceeding 0.95 peak.
    assert!(g1a > 10.0 && g1a * 0.004_0 <= 0.9501);
    // Sudden loud spike on hop 2 is immediately clamped to prevent clipping above 0.95.
    let g2a = a.next_gain(&hop2_a).unwrap();
    let g2b = b.next_gain(&hop2_b).unwrap();
    assert!(g2a > 10.0);
    assert!(g2b * 0.90 <= 0.9501 && g2b >= 1.0);
}

#[test]
fn resampling_preserves_passband_and_rejects_aliases() {
    let tone = |hz: f32| {
        (0..4800)
            .map(|i| 0.6 * (std::f32::consts::TAU * hz * i as f32 / 48000.).sin())
            .collect::<Vec<_>>()
    };
    let x = tone(440.);
    let y = resample(&resample(&x, RATE, 16000), 16000, RATE);
    assert_eq!(x.len(), y.len());
    for i in 120..4680 {
        assert!((x[i] - y[i]).abs() < 0.001);
    }
    let ultrasonic = resample(&tone(12000.), RATE, 16000);
    assert!(ultrasonic[32..1568].iter().all(|x| x.abs() < 0.001));
}

#[test]
fn streaming_downsampler_is_bit_exact_across_arbitrary_lengths() {
    let mut rng = 180012u32;
    let mut next = || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        (rng as i32 as f32) / (i32::MAX as f32)
    };
    for len in [
        0usize, 1, 2, 3, 4, 47, 48, 49, 50, 51, 96, 97, 98, 120, 479, 480, 481, 999, 1000, 1001,
        1536, 4805,
    ] {
        let input: Vec<f32> = (0..len).map(|_| next()).collect();
        let expected = resample(&input, RATE, 16_000);
        let mut ds = Downsampler48To16::new();
        let mut actual = Vec::with_capacity(expected.len());
        for &x in &input {
            if let Some(y) = ds.push(x) {
                actual.push(y);
            }
        }
        ds.finish(|y| actual.push(y));
        assert_eq!(actual.len(), expected.len(), "length mismatch at {len}");
        for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "bit mismatch at len={len}, i={i}: {a} vs {b}"
            );
        }
    }
}

#[test]
fn focus_and_overflow_cancel_until_key_release() {
    for (id, full) in [(2, false), (0, false), (1, true)] {
        let mut key = PushToTalk::default();
        assert_eq!(key.step(true, 1, false), Action::Start);
        assert_eq!(key.step(true, id, full), Action::Cancel);
        assert_eq!(key.step(true, 1, false), Action::Idle);
        assert_eq!(key.step(false, 1, false), Action::Idle);
        assert_eq!(key.step(true, 1, false), Action::Start);
        assert_eq!(key.step(false, 1, false), Action::Finish);
    }
}

#[test]
fn exhaustive_short_gestures_only_commit_uninterrupted_speech() {
    for mut bits in 0..8usize.pow(5) {
        let mut key = PushToTalk::default();
        let mut armed = None;
        let mut previous = false;
        for _ in 0..5 {
            let down = bits & 1 != 0;
            let window = (bits >> 1 & 1) + 1;
            let lost = bits & 4 != 0;
            bits >>= 3;
            if !previous && down {
                armed = Some(window);
            }
            if lost || armed != Some(window) {
                armed = None;
            }
            let result = key.step(down, window, lost);
            assert_eq!(result == Action::Finish, !down && armed.is_some());
            if !down {
                armed = None
            }
            previous = down;
        }
    }
}

#[test]
fn speed_perturb_scales_length_and_preserves_dc() {
    let sig = vec![0.25f32; 1600];
    let faster = speed_perturb(&sig, 1.05);
    assert_eq!(faster.len(), 1524);
    assert!(faster.iter().all(|&x| (x - 0.25).abs() < 1e-5));
}

#[test]
fn reverb_room_preserves_rms_and_creates_decaying_tail() {
    let mut imp = vec![0.0f32; RATE];
    imp[0] = 0.5;
    let wet = reverb_room_48k(&imp, 0.6, 0.5);
    assert_eq!(wet.len(), RATE);
    let rms_in = (imp.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / RATE as f64).sqrt();
    let rms_out = (wet.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / RATE as f64).sqrt();
    assert!((rms_in - rms_out).abs() < 1e-4);
    let early_e: f64 = wet[200..4000].iter().map(|&s| f64::from(s).powi(2)).sum();
    let late_e: f64 = wet[RATE / 2..].iter().map(|&s| f64::from(s).powi(2)).sum();
    assert!(early_e > late_e && late_e > 1e-9);
}

#[test]
fn char_similarity_is_symmetric_and_bounded() {
    assert_eq!(char_similarity("", "hello"), 0.0);
    assert_eq!(char_similarity("Xin chào!", "xin chao"), 0.8571428571428572);
    assert!((char_similarity("abc def", "abcdef") - 1.0).abs() < 1e-12);
    assert!(
        (char_similarity("việt nam", "viết năm") - char_similarity("viết năm", "việt nam")).abs()
            < 1e-12
    );
}

#[test]
fn smart_dictate_fsm_supports_hybrid_tap_hold_autopause_and_safety_cancels() {
    // 1. Hybrid quick tap (<350 ms) latches hands-free, auto-commits on 1.4s pause, stops on 2nd tap.
    let mut fsm = SmartDictateFsm::new(
        GestureMode::Hybrid,
        SmartDictateFsm::DEFAULT_AUTO_PAUSE_HOPS,
    );
    assert_eq!(
        fsm.step(true, false, 42, false, false),
        DictateAction::Start
    );
    for _ in 0..10 {
        assert_eq!(fsm.step(true, false, 42, false, false), DictateAction::Idle);
    }
    assert_eq!(
        fsm.step(false, false, 42, false, false),
        DictateAction::Idle
    );
    assert!(fsm.is_hands_free());
    for _ in 0..20 {
        assert_eq!(fsm.step(false, false, 42, true, false), DictateAction::Idle);
    }
    for _ in 0..139 {
        assert_eq!(
            fsm.step(false, false, 42, false, false),
            DictateAction::Idle
        );
    }
    assert_eq!(
        fsm.step(false, false, 42, false, false),
        DictateAction::CommitContinue
    );
    assert!(fsm.is_hands_free());
    assert_eq!(
        fsm.step(true, false, 42, false, false),
        DictateAction::Finish
    );
    assert!(!fsm.is_recording());
    assert_eq!(
        fsm.step(false, false, 42, false, false),
        DictateAction::Idle
    );

    // 2. Hybrid press-and-hold (>=350 ms) behaves as classic hold-to-talk.
    assert_eq!(
        fsm.step(true, false, 42, false, false),
        DictateAction::Start
    );
    for _ in 0..40 {
        assert_eq!(fsm.step(true, false, 42, true, false), DictateAction::Idle);
    }
    assert!(!fsm.is_hands_free());
    assert_eq!(
        fsm.step(false, false, 42, false, false),
        DictateAction::Finish
    );

    // 3. Esc key or focus switch immediately cancels hands-free recording.
    assert_eq!(
        fsm.step(true, false, 42, false, false),
        DictateAction::Start
    );
    assert_eq!(
        fsm.step(false, false, 42, false, false),
        DictateAction::Idle
    );
    assert!(fsm.is_hands_free());
    assert_eq!(
        fsm.step(false, true, 42, true, false),
        DictateAction::Cancel
    );
    assert!(!fsm.is_recording());

    assert_eq!(
        fsm.step(true, false, 42, false, false),
        DictateAction::Start
    );
    assert_eq!(
        fsm.step(false, false, 42, false, false),
        DictateAction::Idle
    );
    assert_eq!(
        fsm.step(false, false, 99, true, false),
        DictateAction::Cancel
    );
    assert!(!fsm.is_recording());

    // 4. Toggle mode latches even on long initial press; Hold mode never latches.
    let mut tog = SmartDictateFsm::new(GestureMode::Toggle, 0);
    assert_eq!(tog.step(true, false, 7, false, false), DictateAction::Start);
    for _ in 0..50 {
        assert_eq!(tog.step(true, false, 7, false, false), DictateAction::Idle);
    }
    assert_eq!(tog.step(false, false, 7, false, false), DictateAction::Idle);
    assert!(tog.is_hands_free());

    let mut hold = SmartDictateFsm::new(GestureMode::Hold, 0);
    assert_eq!(
        hold.step(true, false, 7, false, false),
        DictateAction::Start
    );
    assert_eq!(
        hold.step(false, false, 7, false, false),
        DictateAction::Finish
    );
    assert!(!hold.is_recording());
}
