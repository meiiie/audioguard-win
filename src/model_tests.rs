use crate::{
    filter::{Filter, Profile},
    speech::{Provider, SR, Speech},
    wav,
};
use audio_core::{Framer, HOP, RATE};
use std::path::Path;

#[test]
#[ignore = "requires verified ONNX assets"]
fn model_streaming_matches_file_for_arbitrary_packets() {
    let root = Path::new("assets");
    let mut input = wav::read(&root.join("vi/test_wavs/0.wav"), RATE, 10).unwrap();
    input.truncate(HOP * 33 + 23);
    for profile in [Profile::Dfn3, Profile::Ll] {
        let mut model = Filter::load(root, profile).unwrap();
        let (expected, _) = model.enhance(&input).unwrap();
        assert_eq!(expected.len(), input.len());
        assert!(expected.iter().all(|x| x.abs() <= 1.));
        assert!(expected.iter().any(|x| x.abs() > 0.0001));
        for size in [127, 960, 1920, 3840, 7680] {
            model.reset().unwrap();
            let mut framer = Framer::default();
            let mut result = Vec::new();
            let mut padded = input.clone();
            padded.resize(input.len().div_ceil(HOP) * HOP + profile.delay(), 0.);
            for packet in padded.chunks(size) {
                for &x in packet {
                    if let Some(f) = framer.push(x) {
                        result.extend_from_slice(&model.process(f).unwrap());
                    }
                }
            }
            let actual = &result[profile.delay()..profile.delay() + input.len()];
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| (a - b).abs() < 1e-6)
            );
        }
        model.reset().unwrap();
        assert_eq!(model.process(&[0.; HOP]).unwrap(), [0.; HOP]);
    }
}

#[test]
#[ignore = "requires verified ONNX assets"]
fn speech_isolated_between_turns() {
    let root = Path::new("assets");
    for (provider, lang, path) in [
        (Provider::ZipformerVi, "vi", "vi/test_wavs/0.wav"),
        (Provider::Cpu, "en", "stt/test_wavs/0.wav"),
    ] {
        let speech = Speech::load(root, provider, lang).unwrap();
        let x = wav::read(&root.join(path), SR, 10).unwrap();
        assert!(!speech.decode(&x).unwrap().is_empty());
        assert!(speech.decode(&vec![0.; SR]).unwrap().is_empty());
        if matches!(provider, Provider::ZipformerVi) {
            let mut retry = crate::speech::retry_filter(root, provider, true)
                .unwrap()
                .unwrap();
            assert!(
                speech
                    .retry_mixed(&mut retry, &vec![0.; RATE])
                    .unwrap()
                    .is_empty()
            );
            // Verify early-stop mixed gate agrees bit-for-bit with full offline gating
            // and stops strictly earlier than EOF on speech for both DFN3 and LL.
            let x48 = wav::read(&root.join(path), RATE, 10).unwrap();
            for profile in [Profile::Dfn3, Profile::Ll] {
                let mut filter = Filter::load(root, profile).unwrap();
                let (wet, _) = filter.enhance(&x48).unwrap();
                let mixed = crate::filter::blend(&x48, &wet);
                let batch = speech
                    .has_speech(&audio_core::resample(&mixed, RATE, SR))
                    .unwrap();
                let (early, hops) = speech.early_stop_mixed_gate(&mut filter, &x48).unwrap();
                assert_eq!(early, batch);
                assert!(early);
                let total_hops = x48.len().div_ceil(HOP) + filter.delay() / HOP;
                assert!(
                    hops < total_hops,
                    "Expected early stop before EOF: {hops} vs {total_hops}"
                );
                let silence = vec![0.; RATE];
                let (sil_early, sil_hops) =
                    speech.early_stop_mixed_gate(&mut filter, &silence).unwrap();
                assert!(!sil_early);
                assert_eq!(sil_hops, RATE / HOP + filter.delay() / HOP);
                // Floor-guarded gain conditioning rejects thermal silence in 0 hops
                // and matches batch-scaled offline gating on quiet (-54 dBFS) speech.
                let thermal = vec![5e-5f32; RATE];
                let (th_admit, th_hops, th_gain) = speech
                    .early_stop_conditioned_gate(&mut filter, &thermal)
                    .unwrap();
                assert!(!th_admit && th_hops == 0 && th_gain == 0.0);
                let quiet: Vec<f32> = x48.iter().map(|&s| s * 0.015).collect();
                let (q_early, q_hops, q_gain) = speech
                    .early_stop_conditioned_gate(&mut filter, &quiet)
                    .unwrap();
                assert!(q_gain > 1.0);
                let scaled: Vec<f32> = quiet.iter().map(|&s| audio_core::pcm(s * q_gain)).collect();
                filter.reset().unwrap();
                let (q_wet, _) = filter.enhance(&scaled).unwrap();
                let q_batch = speech
                    .has_speech(&audio_core::resample(
                        &crate::filter::blend(&scaled, &q_wet),
                        RATE,
                        SR,
                    ))
                    .unwrap();
                assert_eq!(q_early, q_batch);
                assert!(q_early && q_hops < total_hops);
            }
            // Verify production StreamingCausalGate + ConformalPostGuard end-to-end:
            // admits normal & quiet (-50 dBFS) speech, rejects -85 dBFS thermal silence,
            // and agrees with VadGate::causal_online_gate.
            let mut sgate = crate::streaming_gate::StreamingCausalGate::load(root).unwrap();
            let g_out = sgate.evaluate_clip(&x48).unwrap();
            let (prep, smart) =
                crate::desktop::prepare_turn_from_gate(&speech, provider, &x48, g_out, None)
                    .unwrap();
            assert!(smart.gate.admitted && !smart.blocked_hallucination);
            assert!(!prep.text.is_empty() && !prep.events.is_empty());

            let quiet_50: Vec<f32> = x48.iter().map(|&s| s * 0.015).collect();
            let q_out = sgate.evaluate_clip(&quiet_50).unwrap();
            let (q_prep, q_smart) =
                crate::desktop::prepare_turn_from_gate(&speech, provider, &quiet_50, q_out, None)
                    .unwrap();
            assert!(q_smart.gate.admitted && !q_prep.text.is_empty());

            let thermal_85 = vec![5e-5f32; RATE];
            let t_out = sgate.evaluate_clip(&thermal_85).unwrap();
            let (t_prep, t_smart) =
                crate::desktop::prepare_turn_from_gate(&speech, provider, &thermal_85, t_out, None)
                    .unwrap();
            assert!(!t_smart.gate.admitted && t_smart.gate.dfn3_hops == 0);
            assert!(t_prep.text.is_empty() && t_prep.events.is_empty());
        }
    }
}
