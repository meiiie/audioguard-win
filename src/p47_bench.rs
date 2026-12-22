//! Phase 47 Stage 0 / Stage D Real-Time CPU Qualification Benchmark (Audit #16a Hardened).

use anyhow::{Result, bail, ensure};
use audio_core::{Frame, HOP, p44::P44ForceMode};
use std::{
    path::Path,
    thread,
    time::{Duration, Instant},
};

use crate::{
    filter::{Filter, Profile},
    p47_b1_worker::{
        build_stage0_probe_frames, build_stage0_provenance_json, evaluate_b1_2core_stage0,
        render_stage0_wav, run_per_run_func_check,
    },
    p47_filter::P47Filter,
    p47_sys::{ProAudioGuard, percentile_ms, r3, validate_workload_name},
    p47_worker::P47Arch,
    wav,
};

fn parse_force_mode(name: &str) -> Result<P44ForceMode> {
    match name {
        "auto" => Ok(P44ForceMode::Auto),
        "base" | "speech" => Ok(P44ForceMode::Base),
        "vocal" | "singing" => Ok(P44ForceMode::VocalExpert),
        "clean_identity" | "identity" => Ok(P44ForceMode::CleanIdentity),
        "mute" => Ok(P44ForceMode::Mute),
        other => bail!("Unknown wav_mode '{other}'"),
    }
}

struct WorkloadOutcome {
    json: serde_json::Value,
    strict_pass: bool,
    zero_deadline_miss: bool,
    router_z_span: f32,
    distinct_routes: usize,
}

#[allow(clippy::too_many_arguments)]
fn bench_workload(
    p47: &mut P47Filter,
    stock_ref: &mut Filter,
    func_frames: &[Frame],
    two_mode: bool,
    label: &str,
    frames: &[Frame],
    runs: usize,
    hops: usize,
    warmup: usize,
    paced_10ms: bool,
    mode_fn: impl Fn(usize) -> P44ForceMode,
) -> Result<WorkloadOutcome> {
    ensure!(runs > 0 && hops > 0, "Workload requires runs>0 and hops>0");
    let mut run_reports = Vec::with_capacity(runs);
    let mut strict_pass = true;
    let mut zero_deadline_miss = true;
    let mut min_run_z_span = f32::INFINITY;
    let mut min_run_routes = usize::MAX;

    for r in 0..runs {
        let mut r_z_min = [f32::INFINITY; 3];
        let mut r_z_max = [f32::NEG_INFINITY; 3];
        let mut r_seen_routes = [false; 4]; // 0=base, 1=vocal, 2=mute, 3=fractional
        p47.reset()?;
        for h in 0..warmup {
            let _ = p47.process_hop(&frames[h % frames.len()], mode_fn(h))?;
        }
        let mut dts = Vec::with_capacity(hops);
        let mut comp_dts = Vec::with_capacity(hops);
        let mut b_senc = Vec::with_capacity(hops);
        let mut b_sdec = Vec::with_capacity(hops);
        let mut b_serb = Vec::with_capacity(hops);
        let mut b_sing = Vec::with_capacity(hops);
        let mut b_rt = Vec::with_capacity(hops);
        let mut b_dsp = Vec::with_capacity(hops);
        let mut miss_4p5 = 0usize;
        let mut miss_5 = 0usize;
        let mut miss_10 = 0usize;
        let mut deadline_miss_10 = 0usize;
        let mut nonfinite = 0usize;
        let mut raw_nonfinite = 0usize;
        let run_start = Instant::now();
        for h in 0..hops {
            let sched_ms = (h as f64) * 10.0;
            if paced_10ms {
                let target = Duration::from_millis((h as u64) * 10);
                let elapsed = run_start.elapsed();
                if target > elapsed {
                    let rem = target - elapsed;
                    if rem > Duration::from_millis(2) {
                        thread::sleep(rem - Duration::from_millis(1));
                    }
                    while run_start.elapsed() < target {
                        std::hint::spin_loop();
                    }
                }
            }
            let (yp, rw, br) = p47.process_hop(&frames[h % frames.len()], mode_fn(h))?;
            let comp_ms = if paced_10ms {
                (run_start.elapsed().as_secs_f64() * 1000.0) - sched_ms
            } else {
                br.total_ms
            };
            if br.total_ms >= 4.5 {
                miss_4p5 += 1;
            }
            if br.total_ms >= 5.0 {
                miss_5 += 1;
            }
            if br.total_ms >= 10.0 {
                miss_10 += 1;
            }
            if paced_10ms && comp_ms >= 10.0 {
                deadline_miss_10 += 1;
            }
            if !yp.iter().all(|x| x.is_finite()) {
                nonfinite += 1;
            }
            if br.raw_nonfinite {
                raw_nonfinite += 1;
            }
            for c in 0..3 {
                r_z_min[c] = r_z_min[c].min(br.z_route[c]);
                r_z_max[c] = r_z_max[c].max(br.z_route[c]);
            }
            if rw.w_b == 1.0 && rw.w_v == 0.0 && rw.w_m == 0.0 {
                r_seen_routes[0] = true;
            } else if rw.w_v >= 0.999 {
                r_seen_routes[1] = true;
            } else if rw.w_m >= 0.999 {
                r_seen_routes[2] = true;
            } else {
                r_seen_routes[3] = true;
            }

            dts.push(br.total_ms);
            comp_dts.push(comp_ms);
            b_senc.push(br.stock_enc_ms);
            b_sdec.push(br.stock_dec_ms);
            b_serb.push(br.stock_erb_ms);
            b_sing.push(br.sing_ms);
            b_rt.push(br.router_ms);
            b_dsp.push(br.dsp_ms);
        }
        for v in [
            &mut dts,
            &mut comp_dts,
            &mut b_senc,
            &mut b_sdec,
            &mut b_serb,
            &mut b_sing,
            &mut b_rt,
            &mut b_dsp,
        ] {
            v.sort_by(f64::total_cmp);
        }
        let p50 = percentile_ms(&dts, 50.0);
        let p95 = percentile_ms(&dts, 95.0);
        let p99 = percentile_ms(&dts, 99.0);
        let p999 = percentile_ms(&dts, 99.9);
        let max_ms = *dts.last().unwrap_or(&0.0);
        let comp_p50 = percentile_ms(&comp_dts, 50.0);
        let comp_p99 = percentile_ms(&comp_dts, 99.0);
        let comp_max = *comp_dts.last().unwrap_or(&0.0);
        if p99 >= 4.50
            || p999 >= 8.00
            || miss_10 > 0
            || deadline_miss_10 > 0
            || nonfinite > 0
            || raw_nonfinite > 0
        {
            strict_pass = false;
        }
        if miss_10 > 0 || deadline_miss_10 > 0 || nonfinite > 0 || raw_nonfinite > 0 {
            zero_deadline_miss = false;
        }
        let r_z_span = (0..3)
            .map(|c| (r_z_max[c] - r_z_min[c]).max(0.0))
            .fold(0.0f32, f32::max);
        let r_distinct_routes = r_seen_routes.iter().filter(|&&b| b).count();
        min_run_z_span = min_run_z_span.min(r_z_span);
        min_run_routes = min_run_routes.min(r_distinct_routes);
        let run_func = run_per_run_func_check(p47, stock_ref, func_frames, two_mode)?;
        let run_func_ok = run_func["pass"].as_bool().unwrap_or(false);
        if !run_func_ok {
            strict_pass = false;
            zero_deadline_miss = false;
        }
        run_reports.push(serde_json::json!({
            "run": r + 1,
            "hops": hops,
            "warmup": warmup,
            "paced_10ms": paced_10ms,
            "router_z_span": r_z_span,
            "distinct_routes": r_distinct_routes,
            "functional": run_func,
            "p50_ms": r3(p50),
            "p95_ms": r3(p95),
            "p99_ms": r3(p99),
            "p999_ms": r3(p999),
            "max_ms": r3(max_ms),
            "completion_p50_ms": r3(comp_p50),
            "completion_p99_ms": r3(comp_p99),
            "completion_max_ms": r3(comp_max),
            "miss_ge_4p5ms": miss_4p5,
            "miss_ge_5ms": miss_5,
            "miss_ge_10ms": miss_10,
            "deadline_miss_ge_10ms": deadline_miss_10,
            "nonfinite_hops": nonfinite,
            "raw_nonfinite_hops": raw_nonfinite,
            "breakdown_p50_ms": {
                "stock_enc": r3(percentile_ms(&b_senc, 50.0)),
                "stock_df": r3(percentile_ms(&b_sdec, 50.0)),
                "stock_erb": r3(percentile_ms(&b_serb, 50.0)),
                "p47_sing": r3(percentile_ms(&b_sing, 50.0)),
                "p47_router": r3(percentile_ms(&b_rt, 50.0)),
                "dsp": r3(percentile_ms(&b_dsp, 50.0)),
            },
            "breakdown_p99_ms": {
                "stock_enc": r3(percentile_ms(&b_senc, 99.0)),
                "stock_df": r3(percentile_ms(&b_sdec, 99.0)),
                "stock_erb": r3(percentile_ms(&b_serb, 99.0)),
                "p47_sing": r3(percentile_ms(&b_sing, 99.0)),
                "p47_router": r3(percentile_ms(&b_rt, 99.0)),
                "dsp": r3(percentile_ms(&b_dsp, 99.0)),
            },
        }));
    }
    let router_z_span = if min_run_z_span.is_finite() {
        min_run_z_span
    } else {
        0.0
    };
    let distinct_routes = if min_run_routes == usize::MAX {
        0
    } else {
        min_run_routes
    };
    Ok(WorkloadOutcome {
        json: serde_json::json!({
            "workload": label,
            "strict_p99_lt_4p5_pass": strict_pass,
            "zero_deadline_miss_pass": zero_deadline_miss,
            "min_run_router_z_span": router_z_span,
            "min_run_distinct_routes": distinct_routes,
            "router_z_span": router_z_span,
            "distinct_routes": distinct_routes,
            "runs": run_reports,
        }),
        strict_pass,
        zero_deadline_miss,
        router_z_span,
        distinct_routes,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn run_stage0_bench(
    assets_dir: &Path,
    bundle_dir: &Path,
    runs: usize,
    hops: usize,
    warmup: usize,
    enable_mute: bool,
    high_priority: bool,
    paced_10ms: bool,
    parallel_branch: bool,
    two_mode: bool,
    workload: &str,
    real_wav: Option<&Path>,
    wav_in: Option<&Path>,
    wav_out: Option<&Path>,
    wav_mode: &str,
) -> Result<serde_json::Value> {
    let wav_only = wav_in.is_some() && wav_out.is_some() && (runs == 0 || hops == 0);
    if !wav_only {
        validate_workload_name(workload)?;
        ensure!(
            runs >= 1 && hops >= 1,
            "Benchmark requires --runs >= 1 and --hops >= 1 (got runs={runs}, hops={hops})"
        );
    }

    let prio_guard = ProAudioGuard::enter(high_priority);
    let mut p47 = P47Filter::load(
        assets_dir,
        bundle_dir,
        enable_mute,
        parallel_branch,
        two_mode,
        high_priority,
    )?;

    if let (Some(in_p), Some(out_p)) = (wav_in, wav_out) {
        let fmode = parse_force_mode(wav_mode)?;
        let wav_rep = render_stage0_wav(&mut p47, in_p, out_p, wav_mode, fmode)?;
        if wav_only {
            return Ok(wav_rep);
        }
        p47.reset()?;
    }

    // Diverse synthetic probe with quiet, tonal, broadband, and silence transitions to exercise nonzero router!
    let probe_frames = build_stage0_probe_frames();

    // 1. Exact functional verification: BIT-EXACT forced stock speech (`f32::to_bits()`!),
    //    CleanIdentity, Mute, Unsanitized Finiteness, Nonzero Router, and Adversarial Transitions
    let mut stock_ref = Filter::load(assets_dir, Profile::Ll)?;
    p47.reset()?;
    let mut stock_bit_mismatches = 0usize;
    let mut stock_max_abs_diff = 0.0f32;
    let mut func_raw_nonfinite = 0usize;
    for fr in &probe_frames {
        let y_ref = stock_ref.process(fr)?;
        let (y_p47, _, br) = p47.process_hop(fr, P44ForceMode::Base)?;
        if br.raw_nonfinite {
            func_raw_nonfinite += 1;
        }
        for (&a, &b) in y_ref.iter().zip(&y_p47) {
            if a.to_bits() != b.to_bits() {
                stock_bit_mismatches += 1;
            }
            stock_max_abs_diff = stock_max_abs_diff.max((a - b).abs());
        }
    }

    stock_ref.reset()?;
    p47.reset()?;
    let mut stock_post_switch_bit_mismatches = 0usize;
    for (h, fr) in probe_frames.iter().enumerate() {
        let y_ref = stock_ref.process(fr)?;
        let mode = if h < 20 {
            P44ForceMode::VocalExpert
        } else {
            P44ForceMode::Base
        };
        let (y_p47, _, br) = p47.process_hop(fr, mode)?;
        if br.raw_nonfinite {
            func_raw_nonfinite += 1;
        }
        if h >= 20 {
            for (&a, &b) in y_ref.iter().zip(&y_p47) {
                if a.to_bits() != b.to_bits() {
                    stock_post_switch_bit_mismatches += 1;
                }
            }
        }
    }

    p47.reset()?;
    let mut clean_id_max_err = 0.0f32;
    for (h, fr) in probe_frames.iter().enumerate() {
        let (yp, _, br) = p47.process_hop(fr, P44ForceMode::CleanIdentity)?;
        if br.raw_nonfinite {
            func_raw_nonfinite += 1;
        }
        if h >= 2 {
            let prev = &probe_frames[h - 1];
            for (&a, &b) in prev.iter().zip(&yp) {
                clean_id_max_err = clean_id_max_err.max((a - b).abs());
            }
        }
    }

    p47.reset()?;
    let mut mute_max_abs = 0.0f32;
    for fr in &probe_frames {
        let (yp, _, br) = p47.process_hop(fr, P44ForceMode::Mute)?;
        if br.raw_nonfinite {
            func_raw_nonfinite += 1;
        }
        for &v in &yp {
            mute_max_abs = mute_max_abs.max(v.abs());
        }
    }

    p47.reset()?;
    let mut trans_ok = true;
    let mut auto_z_min = [f32::INFINITY; 3];
    let mut auto_z_max = [f32::NEG_INFINITY; 3];
    let mut auto_non_stock_hops = 0usize;
    for (h, fr) in probe_frames.iter().enumerate() {
        let mode = match (h / 5) % 5 {
            0 => P44ForceMode::Base,
            1 => P44ForceMode::VocalExpert,
            2 => P44ForceMode::CleanIdentity,
            3 => P44ForceMode::Mute,
            _ => P44ForceMode::Auto,
        };
        let (yp, _, br) = p47.process_hop(fr, mode)?;
        if br.raw_nonfinite || !yp.iter().all(|x| x.is_finite() && x.abs() <= 1.0) {
            trans_ok = false;
        }
    }
    if !two_mode {
        p47.reset()?;
        for fr in &probe_frames {
            let (_, rw, br) = p47.process_hop(fr, P44ForceMode::Auto)?;
            for c in 0..3 {
                auto_z_min[c] = auto_z_min[c].min(br.z_route[c]);
                auto_z_max[c] = auto_z_max[c].max(br.z_route[c]);
            }
            if rw.w_v > 0.0 || rw.w_m > 0.0 {
                auto_non_stock_hops += 1;
            }
        }
    }
    let func_router_z_span = if two_mode {
        0.0
    } else {
        (0..3)
            .map(|c| (auto_z_max[c] - auto_z_min[c]).max(0.0))
            .fold(0.0f32, f32::max)
    };
    let nonzero_router_ok = two_mode || func_router_z_span > 1e-3;

    // 2. Paired Stock reference timing (matched pacing + scheduled deadline completion!)
    stock_ref.reset()?;
    for h in 0..warmup {
        let _ = stock_ref.process(&probe_frames[h % probe_frames.len()])?;
    }
    let mut base_dts = Vec::with_capacity(hops);
    let mut base_comp = Vec::with_capacity(hops);
    let mut base_miss5 = 0usize;
    let mut base_miss10 = 0usize;
    let mut base_dl_miss10 = 0usize;
    let base_start = Instant::now();
    for h in 0..hops {
        let sched_ms = (h as f64) * 10.0;
        if paced_10ms {
            let target = Duration::from_millis((h as u64) * 10);
            let elapsed = base_start.elapsed();
            if target > elapsed {
                let rem = target - elapsed;
                if rem > Duration::from_millis(2) {
                    thread::sleep(rem - Duration::from_millis(1));
                }
                while base_start.elapsed() < target {
                    std::hint::spin_loop();
                }
            }
        }
        let t0 = Instant::now();
        let _ = stock_ref.process(&probe_frames[h % probe_frames.len()])?;
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        let comp = if paced_10ms {
            (base_start.elapsed().as_secs_f64() * 1000.0) - sched_ms
        } else {
            dt
        };
        if dt >= 5.0 {
            base_miss5 += 1;
        }
        if dt >= 10.0 {
            base_miss10 += 1;
        }
        if paced_10ms && comp >= 10.0 {
            base_dl_miss10 += 1;
        }
        base_dts.push(dt);
        base_comp.push(comp);
    }
    base_dts.sort_by(f64::total_cmp);
    base_comp.sort_by(f64::total_cmp);

    // 3. Stage 0 Workloads (strict matrix tracking — NEVER passes on empty workloads!)
    let mut workload_reports = Vec::new();
    let mut workload_names = Vec::new();
    let mut all_strict_pass = true;
    let mut all_zero_dl_pass = true;
    let mut auto_wl_router_ok = true;
    let run_all = workload == "all";

    let mut push_out = |name: &str, out: WorkloadOutcome| {
        all_strict_pass &= out.strict_pass;
        all_zero_dl_pass &= out.zero_deadline_miss;
        if name == "simultaneous_mixed_auto"
            || name == "adversarial_transitions"
            || name == "real_dev_audio_auto"
        {
            auto_wl_router_ok &= out.router_z_span > 1.0 && out.distinct_routes >= 3;
        }
        workload_names.push(name.to_string());
        workload_reports.push(out.json);
    };

    if run_all || workload == "speech" {
        let out = bench_workload(
            &mut p47,
            &mut stock_ref,
            &probe_frames,
            two_mode,
            "stock_speech_only",
            &probe_frames,
            runs,
            hops,
            warmup,
            paced_10ms,
            |_| P44ForceMode::Base,
        )?;
        push_out("stock_speech_only", out);
    }
    if run_all || workload == "singing" {
        let out = bench_workload(
            &mut p47,
            &mut stock_ref,
            &probe_frames,
            two_mode,
            "singing_only",
            &probe_frames,
            runs,
            hops,
            warmup,
            paced_10ms,
            |_| P44ForceMode::VocalExpert,
        )?;
        push_out("singing_only", out);
    }
    if (!two_mode) && (run_all || workload == "mixed") {
        let out = bench_workload(
            &mut p47,
            &mut stock_ref,
            &probe_frames,
            two_mode,
            "simultaneous_mixed_auto",
            &probe_frames,
            runs,
            hops,
            warmup,
            paced_10ms,
            |_| P44ForceMode::Auto,
        )?;
        push_out("simultaneous_mixed_auto", out);
    }
    if run_all || workload == "transitions" {
        let out = bench_workload(
            &mut p47,
            &mut stock_ref,
            &probe_frames,
            two_mode,
            "adversarial_transitions",
            &probe_frames,
            runs,
            hops,
            warmup,
            paced_10ms,
            |h| {
                if two_mode {
                    if (h / 50) % 2 == 0 {
                        P44ForceMode::Base
                    } else {
                        P44ForceMode::VocalExpert
                    }
                } else {
                    match (h / 5) % 5 {
                        0 => P44ForceMode::Base,
                        1 => P44ForceMode::VocalExpert,
                        2 => P44ForceMode::CleanIdentity,
                        3 => P44ForceMode::Mute,
                        _ => P44ForceMode::Auto,
                    }
                }
            },
        )?;
        push_out("adversarial_transitions", out);
    }
    if let Some(rw_p) = real_wav {
        let samples = wav::read(rw_p, 48_000, 60)?;
        let n_fr = (samples.len() / HOP).max(1);
        let mut real_frames = Vec::with_capacity(n_fr);
        for k in 0..n_fr {
            let mut fr = [0.0f32; HOP];
            let s0 = k * HOP;
            let take = (samples.len() - s0).min(HOP);
            fr[..take].copy_from_slice(&samples[s0..s0 + take]);
            real_frames.push(fr);
        }
        let rw_label = if two_mode {
            "real_dev_audio_singing"
        } else {
            "real_dev_audio_auto"
        };
        let out = bench_workload(
            &mut p47,
            &mut stock_ref,
            &probe_frames,
            two_mode,
            rw_label,
            &real_frames,
            runs,
            hops,
            warmup,
            paced_10ms,
            |_| {
                if two_mode {
                    P44ForceMode::VocalExpert
                } else {
                    P44ForceMode::Auto
                }
            },
        )?;
        push_out(rw_label, out);
    }

    let post_switch_ok = two_mode || stock_post_switch_bit_mismatches == 0;
    let functional_pass = stock_bit_mismatches == 0
        && post_switch_ok
        && clean_id_max_err <= 1e-5
        && mute_max_abs == 0.0
        && func_raw_nonfinite == 0
        && nonzero_router_ok
        && trans_ok;

    // Complete matrix certification guard: NEVER certifies partial runs, wrong priority, or missing workloads!
    let prio_ok = prio_guard.high_prio && prio_guard.thread_prio && prio_guard.mmcss_pro_audio;
    let full_length_ok = if paced_10ms {
        runs >= 3 && hops >= 3_000 && warmup >= 1_000
    } else {
        runs >= 3 && hops >= 10_000 && warmup >= 1_000
    };
    let has_wl = |name: &str| workload_names.iter().any(|w| w == name);
    let full_matrix_ok = if two_mode {
        has_wl("stock_speech_only")
            && has_wl("singing_only")
            && has_wl("adversarial_transitions")
            && has_wl("real_dev_audio_singing")
    } else {
        has_wl("stock_speech_only")
            && has_wl("singing_only")
            && has_wl("simultaneous_mixed_auto")
            && has_wl("adversarial_transitions")
            && has_wl("real_dev_audio_auto")
    };
    let non_empty_ok = !workload_reports.is_empty();
    let strict_stage0_certified = non_empty_ok
        && functional_pass
        && auto_wl_router_ok
        && prio_ok
        && full_length_ok
        && full_matrix_ok
        && all_strict_pass;
    let paired_base_p50 = percentile_ms(&base_dts, 50.0);
    let paired_base_p99 = percentile_ms(&base_dts, 99.0);
    let mut all_parallel_v2_pass = true;
    for wl in &workload_reports {
        if let Some(runs_arr) = wl["runs"].as_array() {
            for r in runs_arr {
                let rp50 = r["p50_ms"].as_f64().unwrap_or(999.0);
                let rp99 = r["p99_ms"].as_f64().unwrap_or(999.0);
                let rp999 = r["p999_ms"].as_f64().unwrap_or(999.0);
                let rcp99 = r["completion_p99_ms"].as_f64().unwrap_or(999.0);
                let m10 = r["miss_ge_10ms"].as_u64().unwrap_or(1);
                let dm10 = r["deadline_miss_ge_10ms"].as_u64().unwrap_or(1);
                let nf = r["nonfinite_hops"].as_u64().unwrap_or(1)
                    + r["raw_nonfinite_hops"].as_u64().unwrap_or(1);
                if paced_10ms {
                    if rp50 > paired_base_p50
                        || rp99 > paired_base_p99
                        || rcp99 >= 8.50
                        || m10 > 0
                        || dm10 > 0
                        || nf > 0
                    {
                        all_parallel_v2_pass = false;
                    }
                } else if rp99 > 4.50f64.max(paired_base_p99) || rp999 >= 8.00 || m10 > 0 || nf > 0
                {
                    all_parallel_v2_pass = false;
                }
            }
        }
    }
    let parallel_v2_certified = non_empty_ok
        && !two_mode
        && p47.sing_worker.is_some()
        && functional_pass
        && auto_wl_router_ok
        && prio_ok
        && full_length_ok
        && full_matrix_ok
        && all_parallel_v2_pass;

    let mut twomode_sing_strict_pass = true;
    for wl in &workload_reports {
        let name = wl["workload"].as_str().unwrap_or("");
        if (name == "singing_only" || name == "real_dev_audio_singing")
            && !wl["strict_p99_lt_4p5_pass"].as_bool().unwrap_or(false)
        {
            twomode_sing_strict_pass = false;
        }
    }
    let twomode_v2_certified = non_empty_ok
        && two_mode
        && functional_pass
        && prio_ok
        && full_length_ok
        && full_matrix_ok
        && twomode_sing_strict_pass
        && all_zero_dl_pass;

    let worker_aff = p47
        .b1_worker
        .as_ref()
        .map(|w| (w.affinity_applied, w.affinity_mask))
        .unwrap_or((false, 0));
    let two_core_affinity_ok = p47.main_affinity.applied
        && worker_aff.0
        && p47.main_affinity.mask != 0
        && worker_aff.1 != 0
        && p47.main_affinity.mask != worker_aff.1;
    let b1_2core_stage0_certified = evaluate_b1_2core_stage0(
        &workload_reports,
        p47.arch == P47Arch::B1,
        two_mode,
        p47.worker_thread_count(),
        two_core_affinity_ok,
        functional_pass,
        auto_wl_router_ok,
        prio_ok,
        full_length_ok,
        full_matrix_ok,
    );
    let provenance_json = build_stage0_provenance_json(bundle_dir, assets_dir, real_wav);

    Ok(serde_json::json!({
        "phase": "47",
        "arm": p47.arm,
        "arch": match p47.arch { P47Arch::A1 => "A1", P47Arch::A2 => "A2", P47Arch::B1 => "B1" },
        "bundle_dir": bundle_dir.display().to_string(),
        "enable_mute": enable_mute,
        "high_priority_requested": high_priority,
        "high_priority_applied": prio_guard.high_prio,
        "thread_priority_applied": prio_guard.thread_prio,
        "mmcss_pro_audio_applied": prio_guard.mmcss_pro_audio,
        "paced_10ms": paced_10ms,
        "parallel_branch_active": p47.parallel_active(),
        "worker_threads": p47.worker_thread_count(),
        "two_mode_exclusive": p47.two_mode_exclusive,
        "cpu_topology": {
            "physical_cores": p47.topology.physical_cores,
            "logical_processors": p47.topology.logical_processors,
            "core_masks_hex": p47.topology.core_masks.iter().map(|m| format!("0x{m:x}")).collect::<Vec<_>>(),
            "main_affinity_applied": p47.main_affinity.applied,
            "main_affinity_mask_hex": format!("0x{:x}", p47.main_affinity.mask),
            "worker_affinity_applied": worker_aff.0,
            "worker_affinity_mask_hex": format!("0x{:x}", worker_aff.1),
            "two_core_distinct_affinity_ok": two_core_affinity_ok,
        },
        "provenance": provenance_json,
        "functional": {
            "stock_bit_exact_mismatches": stock_bit_mismatches,
            "stock_post_switch_applicable": !two_mode,
            "stock_post_switch_bit_exact_mismatches": stock_post_switch_bit_mismatches,
            "stock_max_abs_diff": stock_max_abs_diff,
            "clean_identity_max_err": clean_id_max_err,
            "mute_max_abs": mute_max_abs,
            "raw_nonfinite_hops": func_raw_nonfinite,
            "router_z_span": func_router_z_span,
            "auto_non_stock_hops": auto_non_stock_hops,
            "nonzero_router_ok": nonzero_router_ok,
            "transitions_finite_bounded": trans_ok,
            "pass": functional_pass,
        },
        "paired_stock_base": {
            "hops": hops,
            "p50_ms": r3(percentile_ms(&base_dts, 50.0)),
            "p95_ms": r3(percentile_ms(&base_dts, 95.0)),
            "p99_ms": r3(percentile_ms(&base_dts, 99.0)),
            "p999_ms": r3(percentile_ms(&base_dts, 99.9)),
            "max_ms": r3(*base_dts.last().unwrap_or(&0.0)),
            "completion_p99_ms": r3(percentile_ms(&base_comp, 99.0)),
            "completion_max_ms": r3(*base_comp.last().unwrap_or(&0.0)),
            "miss_ge_5ms": base_miss5,
            "miss_ge_10ms": base_miss10,
            "deadline_miss_ge_10ms": base_dl_miss10,
        },
        "workloads": workload_reports,
        "full_matrix_ok": full_matrix_ok,
        "full_length_ok": full_length_ok,
        "selected_workloads_strict_pass": non_empty_ok && functional_pass && all_strict_pass,
        "selected_workloads_zero_deadline_pass": non_empty_ok && functional_pass && all_zero_dl_pass,
        "strict_stage0_certified": strict_stage0_certified,
        "parallel_v2_certified": parallel_v2_certified,
        "twomode_v2_certified": twomode_v2_certified,
        "b1_2core_stage0_certified": b1_2core_stage0_certified,
    }))
}
