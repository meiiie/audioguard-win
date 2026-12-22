use super::dsp::{BINS_L, DF_STFT, HALF_L, N_LONG};
use super::*;

#[test]
fn real_fft_512_matches_direct_dft_all_257_bins() {
    let plan = RealFft512::new();
    let mut x = [0.0f32; N_LONG];
    for (n, s) in x.iter_mut().enumerate() {
        let t = n as f32;
        *s = 0.6 * (std::f32::consts::TAU * 13.0 * t / (N_LONG as f32)).sin()
            + 0.35 * (std::f32::consts::TAU * 57.5 * t / (N_LONG as f32)).cos()
            - 0.2 * (std::f32::consts::TAU * 141.0 * t / (N_LONG as f32)).sin();
    }
    let mut re = [0.0f32; HALF_L];
    let mut im = [0.0f32; HALF_L];
    let mut out = [[0.0f32; 2]; BINS_L];
    plan.forward(&x, &mut re, &mut im, &mut out);

    let mut max_err = 0.0f64;
    for (k, bin) in out.iter().enumerate() {
        let (mut rr, mut ri) = (0.0f64, 0.0f64);
        for (n, &xn) in x.iter().enumerate() {
            let ang = -std::f64::consts::TAU * (k as f64) * (n as f64) / (N_LONG as f64);
            rr += (xn as f64) * ang.cos();
            ri += (xn as f64) * ang.sin();
        }
        max_err = max_err.max((bin[0] as f64 - rr).abs().max((bin[1] as f64 - ri).abs()));
    }
    assert!(
        max_err < 2e-3,
        "Max 512-pt f32 DFT error across all 257 bins exceeded 2e-3: {max_err:.6}"
    );
}

#[test]
fn mrtsrc_v7_rescues_low_baritone_and_soprano_formant_while_rejecting_noise_and_crystal() {
    let mut shield = HarmonicShieldV7::new_hann();

    // 1. Pure white noise must NEVER trigger restoration (exact 0.0 modification!)
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u = || -> f32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f32 / ((1u64 << 24) as f32)) * 2.0 - 1.0
    };
    for _ in 0..40 {
        let mut hop = [0.0f32; MR_HOP];
        for s in &mut hop {
            *s = 0.05 * next_u();
        }
        let raw = [[0.05f32, 0.03f32]; MR_BINS];
        let mut enh = [[0.0f32; 2]; MR_BINS];
        let auth = shield.process_frame(&hop, &raw, &mut enh);
        assert_eq!(auth, 0.0, "White noise must never arm HarmonicShieldV7");
    }

    // 2. Mechanical crystal oscillator alarm at 841 Hz (zero pitch jitter -> vetoed!)
    shield.reset();
    let mut phase = 0.0f64;
    let mut alarm_armed_late = 0usize;
    for fr in 0..30 {
        let mut hop = [0.0f32; MR_HOP];
        for s in &mut hop {
            *s = 0.3 * (phase).sin() as f32
                + 0.2 * (2.0 * phase).sin() as f32
                + 0.1 * (3.0 * phase).sin() as f32;
            phase += std::f64::consts::TAU * 841.0 / 48_000.0;
        }
        let mut raw = [[0.0f32; 2]; MR_BINS];
        for m in 1..=3 {
            let k = ((m as f32) * 841.0 / DF_STFT).round() as usize;
            raw[k] = [50.0 / (m as f32), 0.0];
        }
        let mut enh = [[0.0f32; 2]; MR_BINS];
        let auth = shield.process_frame(&hop, &raw, &mut enh);
        if fr >= 10 && auth > 0.0 {
            alarm_armed_late += 1;
        }
    }
    assert_eq!(
        alarm_armed_late, 0,
        "841 Hz crystal alarm must be vetoed by f0_max / crystal guard"
    );

    // 3. Low baritone 128 Hz with natural vibrato (+-25 cents) erased by denoiser -> rescued!
    shield.reset();
    let mut ph_bar = 0.0f64;
    let mut bar_hits = 0usize;
    for fr in 0..30 {
        let mut hop = [0.0f32; MR_HOP];
        let f0_now = 128.0 * (1.0 + 0.015 * ((fr as f64) * 0.35).sin());
        for s in &mut hop {
            let mut v = 0.0f64;
            for m in 1..=8 {
                v += (0.25 / (m as f64).powf(0.6)) * ((m as f64) * ph_bar).sin();
            }
            *s = v as f32;
            ph_bar += std::f64::consts::TAU * f0_now / 48_000.0;
        }
        let mut raw = [[0.0f32; 2]; MR_BINS];
        for m in 1..=8 {
            let k = ((m as f64) * f0_now / (DF_STFT as f64)).round() as usize;
            raw[k] = [(80.0 / (m as f32).powf(0.6)), 0.0];
        }
        let mut enh = [[0.0f32; 2]; MR_BINS];
        let auth = shield.process_frame(&hop, &raw, &mut enh);
        if auth > 0.5 {
            bar_hits += 1;
        }
    }
    assert!(
        bar_hits >= 15 && (shield.last_f0_hz() - 128.0).abs() < 8.0,
        "128 Hz baritone must be rescued with accurate F0: hits={bar_hits}, f0={}",
        shield.last_f0_hz()
    );

    // 4. Soprano /o/ belt at 533 Hz where m=2 (1066 Hz formant) is 20x stronger than m=1!
    shield.reset();
    let mut ph_sop = 0.0f64;
    let mut sop_hits = 0usize;
    for fr in 0..30 {
        let mut hop = [0.0f32; MR_HOP];
        let f0_now = 533.0 * (1.0 + 0.018 * ((fr as f64) * 0.38).sin());
        for s in &mut hop {
            *s = (0.06 * ph_sop.sin()
                + 0.45 * (2.0 * ph_sop).sin()
                + 0.04 * (3.0 * ph_sop).sin()
                + 0.02 * (4.0 * ph_sop).sin()) as f32;
            ph_sop += std::f64::consts::TAU * f0_now / 48_000.0;
        }
        let mut raw = [[0.0f32; 2]; MR_BINS];
        for (m, amp) in [(1usize, 18.0f32), (2, 120.0), (3, 12.0), (4, 6.0)] {
            let k = ((m as f64) * f0_now / (DF_STFT as f64)).round() as usize;
            raw[k] = [amp, 0.0];
        }
        let mut enh = [[0.0f32; 2]; MR_BINS];
        let auth = shield.process_frame(&hop, &raw, &mut enh);
        if auth > 0.5 {
            sop_hits += 1;
        }
    }
    assert!(
        sop_hits >= 15 && (shield.last_f0_hz() - 533.0).abs() < 20.0,
        "Soprano /o/ belt (m=2 dominant) must lock onto 533 Hz and rescue: hits={sop_hits}, f0={}",
        shield.last_f0_hz()
    );
}

#[test]
fn silence_expires_pitch_and_nonfinite_inputs_cannot_poison_state() {
    let mut shield = HarmonicShieldV7::new_vorbis();
    // Arm on valid 220 Hz singing
    let mut ph = 0.0f64;
    for fr in 0..25 {
        let mut hop = [0.0f32; MR_HOP];
        let f0 = 220.0 * (1.0 + 0.015 * ((fr as f64) * 0.35).sin());
        for s in &mut hop {
            *s = (0.25 * ph.sin() + 0.15 * (2.0 * ph).sin() + 0.10 * (3.0 * ph).sin()) as f32;
            ph += std::f64::consts::TAU * f0 / 48_000.0;
        }
        let mut raw = [[0.0f32; 2]; MR_BINS];
        for m in 1..=4 {
            let k = ((m as f64) * f0 / (DF_STFT as f64)).round() as usize;
            raw[k] = [80.0 / (m as f32), 0.0];
        }
        let mut enh = [[0.0f32; 2]; MR_BINS];
        shield.process_frame(&hop, &raw, &mut enh);
    }
    assert!(
        shield.last_f0_hz() > 190.0,
        "Expected tracked F0 before silence"
    );

    // 15 silent hops (> PHRASE_TTL_MAX=10) must expire stale F0 and invalidate coherent history!
    let zero_hop = [0.0f32; MR_HOP];
    let zero_spec = [[0.0f32; 2]; MR_BINS];
    for _ in 0..15 {
        let mut enh = zero_spec;
        let auth = shield.process_frame(&zero_hop, &zero_spec, &mut enh);
        assert!(auth.is_finite());
    }
    assert_eq!(
        shield.last_f0_hz(),
        0.0,
        "Stale F0 must expire after prolonged silence"
    );
    assert!(
        shield.coh.coh_len.iter().all(|&l| l == 0),
        "Coherent ring must clear after silence"
    );

    // Non-finite PCM & spectrum values must never poison outputs or persistent state!
    let mut bad_hop = [0.0f32; MR_HOP];
    bad_hop[10] = f32::NAN;
    bad_hop[20] = f32::INFINITY;
    let mut bad_raw = [[0.0f32; 2]; MR_BINS];
    bad_raw[5] = [f32::NAN, f32::NEG_INFINITY];
    let mut bad_enh = [[f32::NAN, 0.0]; MR_BINS];
    let auth = shield.process_frame(&bad_hop, &bad_raw, &mut bad_enh);
    assert!(auth.is_finite());
    for pair in &bad_enh[2..160] {
        assert!(pair[0].is_finite() && pair[1].is_finite());
    }
}

#[test]
fn coherent_history_invalidates_across_bypass_reentry() {
    let mut shield = HarmonicShieldV7::new_vorbis();
    let mut ph = 0.0f64;
    // Run clean high-IVR singing -> enters clean_bypass -> coherent history must stay invalidated
    for fr in 0..20 {
        let mut hop = [0.0f32; MR_HOP];
        let f0 = 220.0 * (1.0 + 0.015 * ((fr as f64) * 0.35).sin());
        for s in &mut hop {
            *s = (0.25 * ph.sin() + 0.15 * (2.0 * ph).sin() + 0.10 * (3.0 * ph).sin()) as f32;
            ph += std::f64::consts::TAU * f0 / 48_000.0;
        }
        let mut raw = [[0.0f32; 2]; MR_BINS];
        for m in 1..=5 {
            let k = ((m as f64) * f0 / (DF_STFT as f64)).round() as usize;
            raw[k] = [80.0 / (m as f32), 0.0];
        }
        let mut enh = [[0.0f32; 2]; MR_BINS];
        shield.process_frame(&hop, &raw, &mut enh);
    }
    assert!(
        shield.coh.coh_len.iter().all(|&l| l == 0),
        "Coherent ring must stay empty during clean bypass so re-entry never blends stale frames"
    );
}
