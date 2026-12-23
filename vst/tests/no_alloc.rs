//! Measure actual heap allocations inside `VstProcessor::process_stereo` after initialization
//! across all 4 DSP modes (Speech, Universal, Singing v6, Singing v7).

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use audio_core::HOP;
use audioguard_vst::domain::{VOICEPRINT_FEAT_DIM, VOICEPRINT_VERSION, VoiceprintBlob};
use audioguard_vst::dsp::{PARAM_ENABLED, PARAM_MODE, PARAM_MUTE, VstProcessor};

struct CountingAlloc;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn hot_path_process_stereo_allocations() {
    let ll = Path::new("../assets/ll");
    if !ll.join("enc.onnx").is_file() {
        eprintln!("Skipping no_alloc test: ../assets/ll not found");
        return;
    }
    let mut proc = VstProcessor::with_models_dir(ll).expect("load models");
    proc.set_block_size(HOP);
    let inp = [0.15f32; HOP];
    let mut out_l = [0.0f32; HOP];
    let mut out_r = [0.0f32; HOP];

    let modes = [0.0f32, 0.35, 0.70, 1.0];
    for &mode in &modes {
        proc.set_param(PARAM_MODE, mode);
        proc.process_stereo(&inp, Some(&inp), &mut out_l, Some(&mut out_r), false);
    }

    for &mode in &modes {
        proc.set_param(PARAM_MODE, mode);
        ALLOC_COUNT.store(0, Ordering::SeqCst);
        COUNTING.store(true, Ordering::SeqCst);
        for step in 0..20 {
            if step == 5 {
                proc.set_param(PARAM_MUTE, 1.0);
            } else if step == 10 {
                proc.set_param(PARAM_MUTE, 0.0);
                proc.set_param(PARAM_ENABLED, 0.0);
            } else if step == 15 {
                proc.set_param(PARAM_ENABLED, 1.0);
            }
            proc.process_stereo(&inp, Some(&inp), &mut out_l, Some(&mut out_r), false);
        }
        COUNTING.store(false, Ordering::SeqCst);
        let n = ALLOC_COUNT.load(Ordering::SeqCst);
        assert_eq!(
            n, 0,
            "Expected 0 heap allocations in hot path for mode={mode}, saw {n}"
        );
    }

    // Verify P47_C1 + Strict Non-Speech Gate + CP-TSE Voice Lock also perform 0 heap allocations.
    let p47_c1 = Path::new("../runs/phase47/modal_out/s47c_c1_4701/stage1_P47_C1/onnx_ep24");
    if p47_c1.join("priv_enc.onnx").is_file() {
        let mut p47_proc = VstProcessor::with_p47_dirs(ll, p47_c1).expect("load P47_C1");
        p47_proc.set_block_size(HOP);
        p47_proc.set_cough_guard(true);
        p47_proc.set_strict_gate(true);
        p47_proc.set_voice_lock(true);
        p47_proc.set_voiceprint(Some(VoiceprintBlob {
            version: VOICEPRINT_VERSION,
            feat_mean: std::array::from_fn(|i| if i == 0 { 1.0 } else { 0.0 }),
            feat_std: [0.3; VOICEPRINT_FEAT_DIM],
            f0_log2_mean: 7.3,
            f0_log2_std: 0.25,
            tau_reject: 0.56,
            tau_accept: 0.72,
            voiced_hops: 100,
        }));
        for &mode in &[0.0f32, 0.35, 0.70] {
            p47_proc.set_param(PARAM_MODE, mode);
            p47_proc.process_stereo(&inp, Some(&inp), &mut out_l, Some(&mut out_r), false);
            ALLOC_COUNT.store(0, Ordering::SeqCst);
            COUNTING.store(true, Ordering::SeqCst);
            for _ in 0..10 {
                p47_proc.process_stereo(&inp, Some(&inp), &mut out_l, Some(&mut out_r), false);
            }
            COUNTING.store(false, Ordering::SeqCst);
            let n = ALLOC_COUNT.load(Ordering::SeqCst);
            assert_eq!(
                n, 0,
                "Expected 0 heap allocations in P47_C1 hot path for mode={mode}, saw {n}"
            );
        }
    }
}
