//! Test-only allocator counts allocations made on the calling test thread.
use audio_core::{ClockFollower, Framer, HOP};
use rtrb::RingBuffer;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

struct Audit;
thread_local! {static ALLOCS:Cell<usize>=const{Cell::new(0)};}
#[global_allocator]
static ALLOCATOR: Audit = Audit;

// SAFETY: identical layout and pointer contract to System. No heap-backed
// state or formatting in the counter, including during TLS teardown.
unsafe impl GlobalAlloc for Audit {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|n| n.set(n.get().wrapping_add(1)));
        // SAFETY: forward caller's valid allocation layout unchanged.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: only System allocates these pointers.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn packetization_ring_and_drift_processing_do_not_allocate() {
    let (mut tx, mut rx) = RingBuffer::new(8);
    let mut framer = Framer::default();
    let mut clock = ClockFollower::new(3);
    let mut adjusted = [0.; HOP + 1];
    let mut position = 0;
    let before = ALLOCS.get();
    for _ in 0..1000 {
        for _ in 0..HOP {
            if let Some(frame) = framer.push(0.5) {
                assert!(tx.push(*frame).is_ok());
            }
        }
        position += clock.stretch(rx.slots(), &rx.pop().unwrap(), &mut adjusted);
    }
    assert_eq!(before, ALLOCS.get());
    assert!((HOP * 1000..=(HOP + 1) * 1000).contains(&position));
    let sentinel = std::hint::black_box(Box::new(position));
    assert!(ALLOCS.get() > before);
    drop(sentinel);
}

#[test]
fn seeded_stalls_account_for_every_packet() {
    for mut seed in [18u32, 77, 24601] {
        let (mut tx, mut rx) = RingBuffer::new(8);
        let (mut rejected, mut received, mut previous) = (0, 0, 0);
        for seq in 1..=180_000 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            if tx.push(seq).is_err() {
                rejected += 1;
            }
            if seed % 10 >= 3
                && let Ok(n) = rx.pop()
            {
                assert!(n > previous);
                previous = n;
                received += 1;
            }
            assert!(rx.slots() <= 8);
        }
        assert!(rejected > 0);
        assert_eq!(rejected + received + rx.slots(), 180_000);
    }
}

#[test]
fn every_deadline_transition_uses_only_reserved_memory() {
    let mut path = audio_core::playout::Playout::default();
    let (mut send, mut receive) = RingBuffer::new(8);
    let before = ALLOCS.get();
    for id in 1..=180_000 {
        if id % 7 > 1 {
            assert!(send.push((id, [0.3; HOP])).is_ok())
        }
        let available = receive.pop().ok();
        std::hint::black_box(path.commit(
            id,
            &[-0.2; HOP],
            available.as_ref().map(|(k, w)| (*k, w)),
        ));
    }
    assert_eq!(before, ALLOCS.get());
}
#[test]
fn offline_candidate_and_guard_do_not_allocate() {
    use audio_core::{guarded::propose, playout::OVERLAP};
    let a = std::array::from_fn(|i| (i as f32 * 0.13).sin());
    let b = [0.; OVERLAP];
    let baseline = std::array::from_fn(|i| a[i] * (1. - i as f32 / (OVERLAP - 1) as f32));
    let before = ALLOCS.get();
    std::hint::black_box(propose(&a, &b, &baseline));
    assert_eq!(before, ALLOCS.get());
}

#[test]
fn streaming_downsampler_does_not_allocate() {
    let mut ds = audio_core::Downsampler48To16::new();
    let frame = [0.25f32; HOP];
    let mut count = 0usize;
    let before = ALLOCS.get();
    for _ in 0..500 {
        for &x in &frame {
            if let Some(y) = ds.push(x) {
                std::hint::black_box(y);
                count += 1;
            }
        }
    }
    ds.finish(|y| {
        std::hint::black_box(y);
        count += 1;
    });
    assert_eq!(before, ALLOCS.get());
    assert_eq!(count, (500 * HOP).div_ceil(3));
}

#[test]
fn causal_gate_gain_does_not_allocate() {
    let mut cg = audio_core::CausalGateGain::new();
    let quiet = [0.003_16f32; HOP];
    let mut loud = [0.003_16f32; HOP];
    loud[17] = 0.7;
    let before = ALLOCS.get();
    let mut sum = 0.0f32;
    for i in 0..1000 {
        let hop = if i % 97 == 0 { &loud } else { &quiet };
        if let Some(g) = cg.next_gain(hop) {
            sum += g;
        }
    }
    std::hint::black_box(sum);
    assert_eq!(before, ALLOCS.get());
    assert!(sum > 1000.0);
}

#[test]
fn guarded_playout_and_conformal_harmonicity_do_not_allocate() {
    let mut path = audio_core::playout::Playout::guarded();
    let guard = audio_core::conformal::ConformalPostGuard::zipformer_vi();
    let tone: Vec<f32> = (0..1600)
        .map(|i| 0.3 * (std::f32::consts::TAU * 220.0 * i as f32 / 16_000.0).sin())
        .collect();
    let mut aci = audio_core::conformal::OnlineAciTracker::new(0.05, 0.05, &[0.1; 50]);
    let before = ALLOCS.get();
    for id in 1..=2_000 {
        let avail = (id % 5 != 0).then_some((id, &[0.4f32; HOP]));
        std::hint::black_box(path.commit(id, &[-0.3; HOP], avail));
    }
    let verdict = guard.verify(&tone, "xin chào", Some(-0.1));
    assert!(verdict.accepted);
    for _ in 0..100 {
        std::hint::black_box(aci.observe_non_speech(0.2));
    }
    assert_eq!(before, ALLOCS.get());
    assert!(path.guarded_accepted() > 0);
}

#[test]
fn harmonic_shield_does_not_allocate() {
    use audio_core::singing::{BINS, HarmonicShield};
    let mut shield = HarmonicShield::default();
    let mut input = [[0.002f32, 0.0]; BINS];
    for m in 1..=8 {
        input[m * 6] = [0.3 / m as f32, 0.0];
    }
    let mut enhanced = [[0.0005f32, 0.0]; BINS];
    let before = ALLOCS.get();
    for _ in 0..500 {
        std::hint::black_box(shield.apply(&input, &mut enhanced));
    }
    assert_eq!(before, ALLOCS.get());
    assert!(enhanced[6][0] > 0.1);

    let mut snr = audio_core::snr::CausalSnrMeter::new();
    let frame_a = [0.2f32; HOP];
    let frame_b = [0.002f32; HOP];
    let before_snr = ALLOCS.get();
    for i in 0..200 {
        snr.push_frame(if i % 3 == 0 { &frame_b } else { &frame_a });
    }
    let est = std::hint::black_box(snr.estimate_snr_db());
    assert_eq!(before_snr, ALLOCS.get());
    assert!(est.is_some_and(|v| v > 20.0));
}

#[test]
fn pbfdaf_aec_and_tse_gate_do_not_allocate() {
    let mut aec = audio_core::aec::AecFilter::new();
    let mut kalman = audio_core::aec_kalman::KalmanAecFilter::new(true);
    let mut sst = audio_core::sst::CausalSstAnalyzer::new();
    let mut sst_v6 = audio_core::sst::SstHarmonicShieldV6::default();
    let mut mart = audio_core::martingale::ConformalEProcess::new(&[0.1; 50], 0.05, 42);
    let mut pac_huber = audio_core::martingale::PacHuberEProcess::from_rejected_stratum(
        &[0.1; 50], 0.05, 0.03, 0.02, 0.03,
    );
    let mut four_cat = audio_core::four_cat::FourCategoryEProcess::new(
        audio_core::four_cat::FourCategoryBounds {
            l0: 0.918,
            v: 0.435,
            u: 0.561,
            u_h: 0.0088,
        },
        0.030,
    );
    let mut tse = audio_core::tse::TseIdentityGate::default();
    let mic = [0.1f32; HOP];
    let far = [0.2f32; HOP];
    let mut out = [0.0f32; HOP];
    let spec_in = [[0.01f32, 0.0]; audio_core::singing::BINS];
    let mut spec_en = [[0.001f32, 0.0]; audio_core::singing::BINS];
    let before = ALLOCS.get();
    for i in 0..100 {
        let _ = std::hint::black_box(aec.process_hop(&mic, &far, &mut out));
        let _ = std::hint::black_box(kalman.process_hop(&mic, &far, &mut out));
        let _ = std::hint::black_box(sst.analyze_hop(&mic));
        let _ = std::hint::black_box(sst_v6.process_frame(&mic, &spec_in, &mut spec_en));
        let _ = std::hint::black_box(mart.observe(0.15 + (i as f64) * 1e-4));
        let _ = std::hint::black_box(pac_huber.observe_self_gated(0.15 + (i as f64) * 1e-4));
        let cat = match i % 4 {
            0 => audio_core::four_cat::ClipCategory::L,
            1 => audio_core::four_cat::ClipCategory::B,
            2 => audio_core::four_cat::ClipCategory::D,
            _ => audio_core::four_cat::ClipCategory::H,
        };
        let _ = std::hint::black_box(four_cat.observe(cat));
        tse.observe_similarity(if i < 50 { 0.8 } else { 0.1 }, true);
        let _ = std::hint::black_box(tse.apply_hop(&mut out));
    }
    assert_eq!(before, ALLOCS.get());
}

#[test]
fn harmonic_shield_v7_does_not_allocate() {
    use audio_core::mrtsrc::{HarmonicShieldV7, MR_BINS, MR_HOP};
    let mut v7_vorbis = HarmonicShieldV7::new_vorbis();
    let mut v7_hann = HarmonicShieldV7::new_hann();
    let mut hop = [0.0f32; MR_HOP];
    for (i, s) in hop.iter_mut().enumerate() {
        let t = (i as f32) / 48_000.0;
        *s = 0.25 * (std::f32::consts::TAU * 220.0 * t).sin()
            + 0.15 * (std::f32::consts::TAU * 440.0 * t).sin()
            + 0.10 * (std::f32::consts::TAU * 660.0 * t).sin();
    }
    let mut raw = [[0.0f32; 2]; MR_BINS];
    for m in 1..=6 {
        let k = ((m as f32) * 220.0 / 50.0).round() as usize;
        raw[k] = [60.0 / (m as f32), 0.0];
    }
    let mut enh_v = [[0.0f32; 2]; MR_BINS];
    let mut enh_h = [[0.0f32; 2]; MR_BINS];
    let before = ALLOCS.get();
    let mut ph = 0.0f64;
    for fr in 0..80 {
        let f_mod = 220.0 * (1.0 + 0.015 * ((fr as f64) * 0.35).sin());
        for s in &mut hop {
            *s = (0.25 * ph.sin() + 0.15 * (2.0 * ph).sin() + 0.10 * (3.0 * ph).sin()) as f32;
            ph += std::f64::consts::TAU * f_mod / 48_000.0;
        }
        enh_v.fill([0.0, 0.0]);
        enh_h.fill([0.0, 0.0]);
        std::hint::black_box(v7_vorbis.process_frame(&hop, &raw, &mut enh_v));
        std::hint::black_box(v7_hann.process_frame(&hop, &raw, &mut enh_h));
    }
    assert_eq!(before, ALLOCS.get());
    assert!(v7_vorbis.last_f0_hz() > 180.0 && v7_vorbis.last_f0_hz() < 260.0);
    assert!(v7_hann.last_f0_hz() > 180.0 && v7_hann.last_f0_hz() < 260.0);
}

#[test]
fn phase44_features_and_routing_do_not_allocate() {
    use audio_core::p44::{
        P44_ACOUSTIC_DIM, P44_BINS, P44_DF, P44_ERB, P44_TAPS, P44AcousticExtractor, P44ForceMode,
        fill_raw_5tap_norm_history, route_and_mix_hop,
    };
    let mut ext = P44AcousticExtractor::new();
    let erb_widths = [
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 12, 14, 16, 19, 22, 26,
        31, 36, 43, 176,
    ];
    let hop: [f32; HOP] =
        std::array::from_fn(|i| 0.2 * (std::f32::consts::TAU * 220.0 * i as f32 / 48_000.0).sin());
    let spec_hist = [[[0.02f32, -0.01f32]; P44_BINS]; P44_TAPS];
    let mut ac_out = [0.0f32; P44_ACOUSTIC_DIM];
    let mut rh_out = [0.0f32; P44_DF * P44_TAPS * 2];
    let m0 = [0.7f32; P44_ERB];
    let c0 = [0.05f32; P44_DF * P44_TAPS * 2];
    let rp = [0.1f32, 1.5, -2.0, 0.3];
    let a_erb = [0.5f32; P44_ERB];
    let df_out = [0.2f32; P44_DF * 11];
    let mut m_out = [0.0f32; P44_ERB];
    let mut c_out = [0.0f32; P44_DF * P44_TAPS * 2];

    let before = ALLOCS.get();
    for _ in 0..200 {
        ext.extract_hop(&hop, &spec_hist[P44_TAPS - 1], &erb_widths, &mut ac_out);
        fill_raw_5tap_norm_history(&spec_hist, &mut rh_out);
        let rw = route_and_mix_hop(
            &m0,
            &c0,
            &rp,
            &a_erb,
            &df_out,
            true,
            P44ForceMode::Auto,
            &mut m_out,
            &mut c_out,
        );
        std::hint::black_box(rw);
    }
    assert_eq!(before, ALLOCS.get());
    assert!(ac_out[165] > 0.9);
}

#[test]
fn phase45_clean_identity_and_calibrated_routing_do_not_allocate() {
    use audio_core::p44::{P44_DF, P44_ERB, P44_TAPS, P44ForceMode};
    use audio_core::p45::{P45Thresholds, p45_route_and_mix_hop};

    let m0 = [0.7f32; P44_ERB];
    let c0 = [0.05f32; P44_DF * P44_TAPS * 2];
    let m_v = [0.85f32; P44_ERB];
    let c_v = [-0.03f32; P44_DF * P44_TAPS * 2];
    let mut m_out = [0.0f32; P44_ERB];
    let mut c_out = [0.0f32; P44_DF * P44_TAPS * 2];
    let thr = P45Thresholds::default();

    let before = ALLOCS.get();
    for i in 0..200 {
        let z_r = [0.2, (i as f32) * 0.02 - 1.5, -2.0];
        let rw = p45_route_and_mix_hop(
            &m0,
            &c0,
            &m_v,
            &c_v,
            0.3,
            &z_r,
            &thr,
            true,
            P44ForceMode::Auto,
            &mut m_out,
            &mut c_out,
        );
        std::hint::black_box(rw);
    }
    assert_eq!(before, ALLOCS.get());
}

#[test]
fn phase46_logit_hold_and_single_graph_blend_do_not_allocate() {
    use audio_core::p44::{P44_DF, P44_ERB, P44_TAPS, P44ForceMode};
    use audio_core::p45::P45Thresholds;
    use audio_core::p46::{P46CleanHoldConfig, P46CleanHoldState, p46_route_and_mix_hop};

    let m_e = [0.65f32; P44_ERB];
    let c_e = [0.04f32; P44_DF * P44_TAPS * 2];
    let mut m_out = [0.0f32; P44_ERB];
    let mut c_out = [0.0f32; P44_DF * P44_TAPS * 2];
    let cfg = P46CleanHoldConfig::default();
    let mut st = P46CleanHoldState::new();
    let thr = P45Thresholds::default();

    let before = ALLOCS.get();
    for i in 0..300 {
        let z_d = if i < 60 {
            -3.0
        } else if i < 120 {
            3.5
        } else {
            -3.5
        };
        let z_r = [0.2, (i as f32) * 0.015 - 1.5, -2.0];
        let rw = p46_route_and_mix_hop(
            &m_e,
            &c_e,
            z_d,
            &z_r,
            &cfg,
            &mut st,
            &thr,
            true,
            P44ForceMode::Auto,
            &mut m_out,
            &mut c_out,
        );
        std::hint::black_box(rw);
    }
    assert_eq!(before, ALLOCS.get());
}

#[test]
fn phase47_acoustic176_dual_gate_and_isolated_mix_do_not_allocate() {
    use audio_core::p44::{P44_BINS, P44_DF, P44_ERB, P44_TAPS, P44ForceMode};
    use audio_core::p45::P45Thresholds;
    use audio_core::p47::{
        P47_ACOUSTIC_DIM, P47AcousticExtractor, P47DualGateConfig, P47DualGateState,
        p47_apply_clean_identity_filters, p47_compute_route_weights, p47_mix_isolated_waveforms,
    };

    let mut ext = P47AcousticExtractor::new();
    let erb = [
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 12, 14, 16, 19, 22, 26, 30,
        36, 42, 50, 60, 71,
    ];
    let hop = [0.05f32; HOP];
    let spec = [[0.01f32, -0.02f32]; P44_BINS];
    let mut ac = [0.0f32; P47_ACOUSTIC_DIM];

    let m_v = [0.65f32; P44_ERB];
    let c_v = [0.04f32; P44_DF * P44_TAPS * 2];
    let mut m_out = [0.0f32; P44_ERB];
    let mut c_out = [0.0f32; P44_DF * P44_TAPS * 2];
    let y_stock_raw = [0.12f32; HOP];
    let y_stock_pcm = [0.12f32; HOP];
    let y_sing_raw = [-0.08f32; HOP];
    let mut y_out = [0.0f32; HOP];
    let cfg = P47DualGateConfig::default();
    let mut st = P47DualGateState::new();
    let thr = P45Thresholds::default();

    let before = ALLOCS.get();
    for i in 0..300 {
        ext.extract_hop(&hop, &spec, &erb, &mut ac);
        let z_p = if i < 100 { -3.0 } else { 2.5 };
        let z_f = if i % 40 == 7 { 3.0 } else { -3.0 };
        let z_r = [0.2, (i as f32) * 0.01 - 1.2, -2.0];
        let rw = p47_compute_route_weights(
            z_p,
            z_f,
            &z_r,
            &cfg,
            &mut st,
            &thr,
            true,
            P44ForceMode::Auto,
        );
        p47_apply_clean_identity_filters(&m_v, &c_v, rw.d_proc, &mut m_out, &mut c_out);
        p47_mix_isolated_waveforms(&y_stock_raw, &y_stock_pcm, &y_sing_raw, &rw, &mut y_out);
        std::hint::black_box((ac[175], rw, y_out[0]));
    }
    assert_eq!(before, ALLOCS.get());
}

#[test]
fn phase48_dual_head_correction_does_not_allocate() {
    use audio_core::p48::{
        P48_BINS, P48_CANONICAL_ERB_WIDTHS, P48_DF, P48_ERB, P48_TAPS, P48CorrectionMode,
        P48ErbMap, p48_apply_dual_head_correction,
    };

    let map = P48ErbMap::from_widths(&P48_CANONICAL_ERB_WIDTHS);
    let m_in = [0.25f32; P48_ERB];
    let c_in = [0.02f32; P48_DF * P48_TAPS * 2];
    let spec_hist = [[[0.03f32, -0.02f32]; P48_BINS]; P48_TAPS];
    let mut presence = [0.96f32; P48_ERB];
    let mut interference = [0.08f32; P48_ERB];
    presence[0] = 0.05;
    interference[0] = 0.95;
    let mut m_out = [0.0f32; P48_ERB];
    let mut c_out = [0.0f32; P48_DF * P48_TAPS * 2];

    let before = ALLOCS.get();
    for i in 0..300 {
        let mode = match i % 5 {
            0 => P48CorrectionMode::Bypass,
            1 => P48CorrectionMode::SuppOnly,
            2 => P48CorrectionMode::FloorOnly,
            3 => P48CorrectionMode::Both,
            _ => P48CorrectionMode::BothFixedFloor,
        };
        let ctrl = p48_apply_dual_head_correction(
            &m_in,
            &c_in,
            &spec_hist,
            &presence,
            &interference,
            &map,
            mode,
            &mut m_out,
            &mut c_out,
        );
        std::hint::black_box((ctrl.a[0], ctrl.f[10], m_out[25], c_out[100]));
    }
    assert_eq!(before, ALLOCS.get());
}
