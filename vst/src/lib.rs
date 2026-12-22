pub mod dfn3_ll;
pub mod engine;
pub mod ipc;
pub mod onnx_pb;
pub mod vst2;

#[cfg(test)]
mod tests {
    use super::dfn3_ll::{Dfn3Engine, ShieldMode};
    use super::engine::{
        PARAM_ATTEN_LIM, PARAM_ENABLED, PARAM_MIX, PARAM_MODE, VstProcessor, discover_models_dir,
    };
    use audio_core::{Frame, HOP};
    use std::path::Path;

    fn test_ll_dir() -> Option<std::path::PathBuf> {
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
        // Construct an explicit model-less instance via pass-through test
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

        // Verify exact bit-level invariance on 480-sample blocks (0 FIFO delay)
        let mut proc = VstProcessor::with_models_dir(&ll_dir).unwrap();
        proc.set_param(PARAM_MODE, 0.0); // Speech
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
            // Mono mic on ch0 with zeros on ch1 must NOT lose -6 dB!
            proc.process_stereo(&inp, Some(&zeros), &mut out_l, Some(&mut out_r), false);
            for i in 0..HOP {
                assert_eq!(out_l[i], out_r[i]);
                max_diff = max_diff.max((out_l[i] - ref_out[h * HOP + i]).abs());
            }
        }
        assert!(max_diff < 1e-6, "480-sample VST path diverged: {max_diff}");

        // Verify arbitrary non-multiple block sizes (128, 256, 441, 512) + 44.1 kHz + all 3 modes
        for &bs in &[128usize, 256, 441, 512, 1024] {
            for &mode_val in &[0.0f32, 0.5, 1.0] {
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

        // Verify 44.1 kHz resample fallback produces finite non-silent signal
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
}
