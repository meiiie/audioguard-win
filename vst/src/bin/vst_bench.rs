//! Real Windows C-ABI VST 2.4 host benchmark & validator for `audioguard_vst.dll`.
//!
//! Dynamically loads `audioguard_vst.dll` via Win32 `LoadLibraryW` + `GetProcAddress("VSTPluginMain")`
//! exactly as Equalizer APO and OBS Studio do, verifies all VST 2.4 opcodes, block sizes,
//! parameters, and benchmarks consecutive 10 ms hops at 48 kHz.

use audioguard_vst::infra::vst2::{
    AEffect, AudioMasterCallback, EFF_CLOSE, EFF_GET_EFFECT_NAME, EFF_GET_PARAM_DISPLAY,
    EFF_GET_PARAM_LABEL, EFF_GET_PARAM_NAME, EFF_GET_PLUG_CATEGORY, EFF_GET_PRODUCT_STRING,
    EFF_GET_PROGRAM_NAME_INDEXED, EFF_GET_VENDOR_STRING, EFF_GET_VST_VERSION, EFF_MAINS_CHANGED,
    EFF_OPEN, EFF_SET_BLOCK_SIZE, EFF_SET_PROGRAM, EFF_SET_SAMPLE_RATE, EFF_START_PROCESS,
    EFF_STOP_PROCESS, K_EFFECT_MAGIC,
};
use std::ffi::{CStr, OsStr, c_char, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;
use std::time::Instant;
use windows_sys::Win32::Foundation::FreeLibrary;
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

type VstMainFn = unsafe extern "C" fn(AudioMasterCallback) -> *mut AEffect;

unsafe extern "C" fn host_callback(
    _effect: *mut AEffect,
    opcode: i32,
    _index: i32,
    _value: isize,
    _ptr: *mut c_void,
    _opt: f32,
) -> isize {
    match opcode {
        1 => 2400, // audioMasterVersion
        _ => 0,
    }
}

unsafe fn query_str(eff: *mut AEffect, opcode: i32, index: i32) -> String {
    let mut buf = [0u8; 128];
    unsafe {
        ((*eff).dispatcher)(eff, opcode, index, 0, buf.as_mut_ptr() as *mut c_void, 0.0);
        CStr::from_ptr(buf.as_ptr() as *const c_char)
            .to_string_lossy()
            .into_owned()
    }
}

fn check(cond: bool, msg: &str) -> Result<(), String> {
    if cond { Ok(()) } else { Err(msg.to_string()) }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 * p).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[idx]
}

unsafe fn inspect_meta_and_params(eff: *mut AEffect, mode_idx: usize) -> Result<(), String> {
    unsafe {
        check((*eff).magic == K_EFFECT_MAGIC, "Bad VST magic")?;
        check((*eff).num_inputs == 2, "Expected 2 inputs")?;
        check((*eff).num_outputs == 2, "Expected 2 outputs")?;
        check((*eff).num_params == 5, "Expected 5 params")?;
        check(
            ((*eff).dispatcher)(eff, EFF_OPEN, 0, 0, ptr::null_mut(), 0.0) == 1,
            "EFF_OPEN did not return 1",
        )?;

        let vst_ver = ((*eff).dispatcher)(eff, EFF_GET_VST_VERSION, 0, 0, ptr::null_mut(), 0.0);
        let cat = ((*eff).dispatcher)(eff, EFF_GET_PLUG_CATEGORY, 0, 0, ptr::null_mut(), 0.0);
        let name = query_str(eff, EFF_GET_EFFECT_NAME, 0);
        let vendor = query_str(eff, EFF_GET_VENDOR_STRING, 0);
        let product = query_str(eff, EFF_GET_PRODUCT_STRING, 0);
        println!("Loaded VST2: {name} | {product} | {vendor} | vst_ver={vst_ver} | cat={cat}");

        for p in 0..(*eff).num_programs {
            println!(
                "  Preset[{p}]: {}",
                query_str(eff, EFF_GET_PROGRAM_NAME_INDEXED, p)
            );
        }
        ((*eff).dispatcher)(
            eff,
            EFF_SET_PROGRAM,
            0,
            mode_idx as isize,
            ptr::null_mut(),
            0.0,
        );
        for i in 0..(*eff).num_params {
            let pname = query_str(eff, EFF_GET_PARAM_NAME, i);
            let pdisp = query_str(eff, EFF_GET_PARAM_DISPLAY, i);
            let plab = query_str(eff, EFF_GET_PARAM_LABEL, i);
            let pval = ((*eff).get_parameter)(eff, i);
            check(pname.len() <= 7, &format!("Param name too long: {pname}"))?;
            check(
                pdisp.len() <= 7,
                &format!("Param display too long: {pdisp}"),
            )?;
            check(plab.len() <= 7, &format!("Param label too long: {plab}"))?;
            println!("  Param[{i}]: {pname} = {pval:.2} ({pdisp} {plab})");
        }
        check(
            query_str(eff, EFF_GET_PARAM_DISPLAY, 0) != "NoModel",
            "ONNX models not discovered beside DLL!",
        )
    }
}

unsafe fn verify_block_sizes(eff: *mut AEffect) -> Result<(), String> {
    unsafe {
        // In-place aliased buffer test (inputs == outputs, as Equalizer APO does)
        const BS: usize = 480;
        ((*eff).dispatcher)(eff, EFF_MAINS_CHANGED, 0, 0, ptr::null_mut(), 0.0);
        ((*eff).dispatcher)(eff, EFF_SET_SAMPLE_RATE, 0, 0, ptr::null_mut(), 48_000.0);
        ((*eff).dispatcher)(
            eff,
            EFF_SET_BLOCK_SIZE,
            0,
            BS as isize,
            ptr::null_mut(),
            0.0,
        );
        ((*eff).dispatcher)(eff, EFF_MAINS_CHANGED, 0, 1, ptr::null_mut(), 0.0);
        let mut buf_l: Vec<f32> = (0..BS).map(|i| 0.25 * (i as f32 * 0.04).sin()).collect();
        let mut buf_r = buf_l.clone();
        let in_ptrs = [buf_l.as_ptr(), buf_r.as_ptr()];
        let mut out_ptrs = [buf_l.as_mut_ptr(), buf_r.as_mut_ptr()];
        ((*eff).process_replacing)(eff, in_ptrs.as_ptr(), out_ptrs.as_mut_ptr(), BS as i32);
        check(
            buf_l.iter().all(|v| v.is_finite()) && buf_r.iter().all(|v| v.is_finite()),
            "Non-finite sample in aliased in-place buffer",
        )?;
        println!("  In-place aliased buffer (in==out) OK");

        for &bs in &[128usize, 256, 441, 480, 512, 1024] {
            ((*eff).dispatcher)(eff, EFF_MAINS_CHANGED, 0, 0, ptr::null_mut(), 0.0);
            ((*eff).dispatcher)(eff, EFF_SET_SAMPLE_RATE, 0, 0, ptr::null_mut(), 48_000.0);
            ((*eff).dispatcher)(
                eff,
                EFF_SET_BLOCK_SIZE,
                0,
                bs as isize,
                ptr::null_mut(),
                0.0,
            );
            ((*eff).dispatcher)(eff, EFF_MAINS_CHANGED, 0, 1, ptr::null_mut(), 0.0);
            ((*eff).dispatcher)(eff, EFF_START_PROCESS, 0, 0, ptr::null_mut(), 0.0);
            let in_l: Vec<f32> = (0..bs).map(|i| 0.2 * (i as f32 * 0.03).sin()).collect();
            let in_r = in_l.clone();
            let mut out_l = vec![0.0f32; bs];
            let mut out_r = vec![0.0f32; bs];
            let in_ptrs = [in_l.as_ptr(), in_r.as_ptr()];
            let mut out_ptrs = [out_l.as_mut_ptr(), out_r.as_mut_ptr()];
            for _ in 0..4 {
                ((*eff).process_replacing)(eff, in_ptrs.as_ptr(), out_ptrs.as_mut_ptr(), bs as i32);
                check(
                    out_l.iter().all(|v| v.is_finite()) && out_r.iter().all(|v| v.is_finite()),
                    &format!("NaN on block={bs}"),
                )?;
            }
            ((*eff).dispatcher)(eff, EFF_STOP_PROCESS, 0, 0, ptr::null_mut(), 0.0);
            println!(
                "  BlockSize={bs:4} OK | initialDelay={} samples ({:.2} ms)",
                (*eff).initial_delay,
                (*eff).initial_delay as f64 / 48.0
            );
        }
        Ok(())
    }
}

unsafe fn run_hop_benchmark(eff: *mut AEffect, hops: usize, mode_idx: usize) -> Result<(), String> {
    const HOP: usize = 480;
    unsafe {
        ((*eff).dispatcher)(eff, EFF_MAINS_CHANGED, 0, 0, ptr::null_mut(), 0.0);
        ((*eff).dispatcher)(eff, EFF_SET_SAMPLE_RATE, 0, 0, ptr::null_mut(), 48_000.0);
        ((*eff).dispatcher)(
            eff,
            EFF_SET_BLOCK_SIZE,
            0,
            HOP as isize,
            ptr::null_mut(),
            0.0,
        );
        ((*eff).dispatcher)(eff, EFF_MAINS_CHANGED, 0, 1, ptr::null_mut(), 0.0);
        ((*eff).dispatcher)(eff, EFF_START_PROCESS, 0, 0, ptr::null_mut(), 0.0);

        let mut in_l = [0.0f32; HOP];
        let mut in_r = [0.0f32; HOP];
        let mut out_l = [0.0f32; HOP];
        let mut out_r = [0.0f32; HOP];
        let mut times = Vec::with_capacity(hops);
        let mut non_finite = 0usize;
        let mut over_10ms = 0usize;

        for h in 0..20usize {
            for i in 0..HOP {
                let t = (h * HOP + i) as f32 / 48_000.0;
                in_l[i] = 0.20 * (std::f32::consts::TAU * 220.0 * t).sin();
                in_r[i] = in_l[i];
            }
            let in_ptrs = [in_l.as_ptr(), in_r.as_ptr()];
            let mut out_ptrs = [out_l.as_mut_ptr(), out_r.as_mut_ptr()];
            ((*eff).process_replacing)(eff, in_ptrs.as_ptr(), out_ptrs.as_mut_ptr(), HOP as i32);
        }

        for h in 0..hops {
            for i in 0..HOP {
                let t = (h * HOP + i) as f32 / 48_000.0;
                in_l[i] = 0.22 * (std::f32::consts::TAU * 210.0 * t).sin()
                    + 0.08 * (std::f32::consts::TAU * 420.0 * t).sin()
                    + 0.03 * ((h * 313 + i * 17) as f32 * 0.17).sin();
                in_r[i] = in_l[i];
            }
            let in_ptrs = [in_l.as_ptr(), in_r.as_ptr()];
            let mut out_ptrs = [out_l.as_mut_ptr(), out_r.as_mut_ptr()];
            let t0 = Instant::now();
            ((*eff).process_replacing)(eff, in_ptrs.as_ptr(), out_ptrs.as_mut_ptr(), HOP as i32);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            times.push(ms);
            if ms >= 10.0 {
                over_10ms += 1;
            }
            if !out_l.iter().all(|v| v.is_finite()) || !out_r.iter().all(|v| v.is_finite()) {
                non_finite += 1;
            }
        }

        ((*eff).dispatcher)(eff, EFF_STOP_PROCESS, 0, 0, ptr::null_mut(), 0.0);
        ((*eff).dispatcher)(eff, EFF_MAINS_CHANGED, 0, 0, ptr::null_mut(), 0.0);

        let mean = if times.is_empty() {
            0.0
        } else {
            times.iter().sum::<f64>() / times.len() as f64
        };
        times.sort_by(f64::total_cmp);
        let max_ms = times.last().copied().unwrap_or(0.0);
        println!(
            "BENCH preset={mode_idx} hops={hops} | mean={mean:.3} ms | p50={:.3} ms | p95={:.3} ms | p99={:.3} ms | max={max_ms:.3} ms | over10ms={over_10ms} | non_finite={non_finite}",
            percentile(&times, 0.50),
            percentile(&times, 0.95),
            percentile(&times, 0.99),
        );
        check(non_finite == 0, "Non-finite samples detected!")
    }
}

fn run_dll(dll_path: &Path, hops: usize, mode_idx: usize) -> Result<(), String> {
    let wide: Vec<u16> = OsStr::new(dll_path)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let hmod = unsafe { LoadLibraryW(wide.as_ptr()) };
    if hmod.is_null() {
        return Err(format!("LoadLibraryW failed for {}", dll_path.display()));
    }
    let proc = unsafe { GetProcAddress(hmod, c"VSTPluginMain".as_ptr().cast::<u8>()) };
    let proc_legacy = unsafe { GetProcAddress(hmod, c"main".as_ptr().cast::<u8>()) };
    if proc_legacy.is_none() {
        unsafe { FreeLibrary(hmod) };
        return Err("Legacy `main` VST2 export missing!".into());
    }
    let Some(sym) = proc else {
        unsafe { FreeLibrary(hmod) };
        return Err("GetProcAddress(VSTPluginMain) failed".into());
    };
    let vst_main: VstMainFn = unsafe { std::mem::transmute(sym) };
    let eff = unsafe { vst_main(Some(host_callback)) };
    if eff.is_null() {
        unsafe { FreeLibrary(hmod) };
        return Err("VSTPluginMain returned null".into());
    }
    let res = unsafe {
        inspect_meta_and_params(eff, mode_idx)
            .and_then(|()| verify_block_sizes(eff))
            .and_then(|()| run_hop_benchmark(eff, hops, mode_idx))
    };
    unsafe {
        ((*eff).dispatcher)(eff, EFF_CLOSE, 0, 0, ptr::null_mut(), 0.0);
        FreeLibrary(hmod);
    }
    res
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: vst_bench <path-to-audioguard_vst.dll> [hops=3000] [mode=0]");
        std::process::exit(2);
    }
    let dll_path = PathBuf::from(&args[1]);
    let hops: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(3000);
    let mode_idx: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0);
    if let Err(err) = run_dll(&dll_path, hops, mode_idx) {
        eprintln!("vst_bench failed: {err}");
        std::process::exit(1);
    }
}
