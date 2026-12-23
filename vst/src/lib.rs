//! AudioGuard-Win 64-bit VST2 plugin & desktop audio instrument.
//!
//! Organized as a strict 5-layer DDD Modular Monolith:
//! - `domain`: pure value objects, state machines, CRC32 wire codecs (`#![forbid(unsafe_code)]`, 0 I/O)
//! - `dsp`: real-time zero-allocation audio processing kernel (0 Win32/UI/IPC I/O)
//! - `app`: application use cases, live microphone audition, and setup orchestration
//! - `infra`: Win32, Registry, Filesystem IPC, WinMM, and VST2 C-ABI adapters
//! - `ui`: pure deterministic vector & pixel renderer (`#![forbid(unsafe_code)]`, 0 I/O)

pub mod app;
pub mod domain;
pub mod dsp;
pub mod infra;
pub mod ui;

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use audio_core::{Frame, HOP};

    use crate::domain::{LiveControlState, ShieldMode};
    use crate::dsp::{
        Dfn3Engine, PARAM_ATTEN_LIM, PARAM_ENABLED, PARAM_MIX, PARAM_MODE, VstProcessor,
    };
    use crate::infra::model_paths::discover_models_dir;

    fn test_ll_dir() -> Option<PathBuf> {
        let local = Path::new("../assets/ll");
        if local.join("enc.onnx").is_file() {
            return Some(local.to_path_buf());
        }
        discover_models_dir()
    }

    #[test]
    fn processor_falls_back_cleanly_without_models() {
        let mut proc = VstProcessor::with_models_dir(Path::new("nonexistent_dir"))
            .err()
            .map(|_| VstProcessor::default());
        if let Some(ref mut p) = proc {
            p.set_param(PARAM_ENABLED, 0.0);
            let inp = [0.25f32; 128];
            let mut out_l = [0.0f32; 128];
            let mut out_r = [0.0f32; 128];
            p.process_stereo(&inp, Some(&inp), &mut out_l, Some(&mut out_r), false);
            assert!((out_l[0] - 0.25).abs() < 1e-6);
            assert!((out_r[127] - 0.25).abs() < 1e-6);
        }
    }

    #[test]
    fn onnx_reader_and_dfn3_block_sizes_are_finite_and_consistent() {
        let Some(ll_dir) = test_ll_dir() else {
            eprintln!("Skipping ONNX test: assets/ll not found");
            return;
        };
        let mut eng = Dfn3Engine::load(&ll_dir).expect("load DFN3-LL via clean-room ONNX reader");
        let mut ref_out = Vec::new();
        for h in 0..16usize {
            let fr: Frame = std::array::from_fn(|i| {
                let t = (h * HOP + i) as f32 / 48_000.0;
                0.22 * (std::f32::consts::TAU * 220.0 * t).sin()
                    + 0.06 * ((h * 97 + i * 13) as f32 * 0.13).sin()
            });
            let y = eng.process_hop(&fr, ShieldMode::Speech, 1.0, 100.0);
            assert!(y.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
            ref_out.extend_from_slice(&y);
        }

        let mut proc = VstProcessor::with_models_dir(&ll_dir).unwrap();
        proc.set_param(PARAM_MODE, 0.0);
        proc.set_param(PARAM_MIX, 1.0);
        proc.set_param(PARAM_ATTEN_LIM, 1.0);
        proc.set_block_size(480);
        assert_eq!(proc.initial_delay_samples(), 480);

        let mut max_diff = 0.0f32;
        for h in 0..16usize {
            let inp: Frame = std::array::from_fn(|i| {
                let t = (h * HOP + i) as f32 / 48_000.0;
                0.22 * (std::f32::consts::TAU * 220.0 * t).sin()
                    + 0.06 * ((h * 97 + i * 13) as f32 * 0.13).sin()
            });
            let mut out_l = [0.0f32; HOP];
            let mut out_r = [0.0f32; HOP];
            let zeros = [0.0f32; HOP];
            proc.process_stereo(&inp, Some(&zeros), &mut out_l, Some(&mut out_r), false);
            for i in 0..HOP {
                assert_eq!(out_l[i], out_r[i]);
                max_diff = max_diff.max((out_l[i] - ref_out[h * HOP + i]).abs());
            }
        }
        assert!(max_diff < 1e-6, "480-sample VST path diverged: {max_diff}");

        for &bs in &[128usize, 256, 441, 512, 1024] {
            for &mode_val in &[0.0f32, 0.35, 0.70, 1.0] {
                proc.set_sample_rate(48_000.0);
                proc.set_block_size(bs);
                proc.set_param(PARAM_MODE, mode_val);
                let mut out_l = vec![0.0f32; bs];
                let mut out_r = vec![0.0f32; bs];
                for blk in 0..10 {
                    let inp: Vec<f32> = (0..bs)
                        .map(|i| {
                            let t = (blk * bs + i) as f32 / 48_000.0;
                            0.25 * (std::f32::consts::TAU * 240.0 * t).sin()
                        })
                        .collect();
                    proc.process_stereo(&inp, Some(&inp), &mut out_l, Some(&mut out_r), false);
                    assert!(out_l.iter().all(|v| v.is_finite()));
                    assert!(out_r.iter().all(|v| v.is_finite()));
                }
            }
        }

        proc.set_sample_rate(44_100.0);
        proc.set_block_size(256);
        proc.set_param(PARAM_MODE, 0.5);
        let mut energy = 0.0f64;
        let mut out_l = [0.0f32; 256];
        let mut out_r = [0.0f32; 256];
        for blk in 0..20 {
            let inp: [f32; 256] = std::array::from_fn(|i| {
                let t = (blk * 256 + i) as f32 / 44_100.0;
                0.25 * (std::f32::consts::TAU * 220.0 * t).sin()
            });
            proc.process_stereo(&inp, Some(&inp), &mut out_l, Some(&mut out_r), false);
            assert!(out_l.iter().all(|v| v.is_finite()));
            energy += out_l
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>();
        }
        assert!(
            energy > 1.0,
            "44.1 kHz fallback output was silent: {energy}"
        );
    }

    #[test]
    fn ipc_roundtrip_preserves_v7_cough_guard_bypass_and_h4_slot() {
        let st = LiveControlState {
            seq: 42,
            enabled: true,
            muted: false,
            mode: 3,
            mix: 0.9,
            att_lim: 0.75,
            cough_guard: true,
            audition_bypass: true,
            strict_gate: true,
            voice_lock: true,
            model_slot: 2,
            vp_seq: 3,
            ext_voice_sim_q8: LiveControlState::pack_ext_voice_sim(Some(0.62)),
        };
        let dec = LiveControlState::decode(&st.encode()).expect("valid CRC32 payload");
        assert_eq!(dec, st);
    }

    #[test]
    fn audition_bypass_passes_raw_audio_transparently() {
        let Some(ll_dir) = test_ll_dir() else {
            return;
        };
        let mut proc = VstProcessor::with_models_dir(&ll_dir).unwrap();
        proc.set_param(PARAM_ENABLED, 1.0);
        proc.set_param(PARAM_MODE, 0.35);
        proc.set_param(PARAM_MIX, 1.0);
        proc.set_param(PARAM_ATTEN_LIM, 1.0);
        proc.set_audition_bypass(true);
        proc.set_block_size(HOP);
        let mut rng: u32 = 0x55AA_1234;
        let mut in_e = 0.0f64;
        let mut out_e = 0.0f64;
        let zeros = [0.0f32; HOP];
        for h in 0..12usize {
            let inp: Frame = std::array::from_fn(|_| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                (((rng >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0) * 0.12
            });
            let mut out_l = [0.0f32; HOP];
            let mut out_r = [0.0f32; HOP];
            proc.process_stereo(&inp, Some(&zeros), &mut out_l, Some(&mut out_r), false);
            if h >= 4 {
                in_e += inp
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>();
                out_e += out_l
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>();
            }
        }
        let ratio_db = 10.0 * ((out_e + 1e-12) / (in_e + 1e-12)).log10();
        assert!(
            ratio_db.abs() < 1.5,
            "audition_bypass must pass raw audio transparently, got {ratio_db:.2} dB"
        );
    }
}
