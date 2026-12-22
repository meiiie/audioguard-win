//! Phase 48 Stage 0 Real-Time 2-Core `<= 4.500 ms` CPU Qualification Benchmark (Audit #16i §10.3).

use anyhow::{Result, bail, ensure};
use audio_core::{Frame, HOP, p44::P44ForceMode, p48::P48CorrectionMode};
use std::{
    path::Path,
    thread,
    time::{Duration, Instant},
};

use crate::{
    filter::{Filter, Profile},
    p47_b1_worker::build_stage0_probe_frames,
    p47_sys::{
        AcMonitor, ProAudioGuard, percentile_ms, query_cpu_model, query_git_rev,
        query_power_scheme, query_power_telemetry, r3, sha256_file, validate_workload_name,
    },
    p48_dfn3_fast::StockFastRef,
    p48_filter::{P48Filter, render_p48_wav, run_per_run_func_check_p48},
    wav,
};

fn write_f64_le_vec(path: &Path, vals: &[f64]) -> Result<String> {
    ensure!(
        !path.exists(),
        "Refusing to overwrite existing raw timing vector: {}",
        path.display()
    );
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, &bytes)?;
    sha256_file(path)
}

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
    ac_confirmed_all: bool,
    router_z_span: f32,
    distinct_routes: usize,
}

#[allow(clippy::too_many_arguments)]
fn bench_workload(
    p48: &mut P48Filter,
    stock_fast: &mut StockFastRef,
    legacy_tract: &mut Filter,
    func_frames: &[Frame],
    label: &str,
    frames: &[Frame],
    runs: usize,
    hops: usize,
    warmup: usize,
    paced_10ms: bool,
    dump_raw_dir: Option<&Path>,
    mode_fn: impl Fn(usize) -> P44ForceMode,
) -> Result<WorkloadOutcome> {
    ensure!(runs > 0 && hops > 0, "Workload requires runs>0 and hops>0");
    let mut run_reports = Vec::with_capacity(runs);
    let mut strict_pass = true;
    let mut ac_confirmed_all = true;
    let mut min_run_z_span = f32::INFINITY;
    let mut min_run_routes = usize::MAX;

    for r in 0..runs {
        let power_before = query_power_telemetry();
        let ac_mon = AcMonitor::start(100);
        ac_confirmed_all &= power_before.ac_online;
        let mut r_z_min = [f32::INFINITY; 3];
        let mut r_z_max = [f32::NEG_INFINITY; 3];
        let mut r_seen_routes = [false; 4];
        p48.reset()?;
        for h in 0..warmup {
            let _ = p48.process_hop(&frames[h % frames.len()], mode_fn(h))?;
        }
        let mut dts = Vec::with_capacity(hops);
        let mut comp_dts = Vec::with_capacity(hops);
        let mut b_stock = Vec::with_capacity(hops);
        let mut b_sing = Vec::with_capacity(hops);
        let mut b_gh = Vec::with_capacity(hops);
        let mut b_rt = Vec::with_capacity(hops);
        let mut b_corr = Vec::with_capacity(hops);
        let mut b_dsp = Vec::with_capacity(hops);
        let mut miss_4p5 = 0usize;
        let mut miss_5 = 0usize;
        let mut miss_10 = 0usize;
        let mut deadline_miss_10 = 0usize;
        let mut nonfinite = 0usize;
        let mut raw_nonfinite = 0usize;
        let mut me_viol = 0usize;
        let mut rescue_total = 0u64;
        let mut supp_total = 0u64;
        let mut neutral_total = 0u64;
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
            let (yp, rw, br) = p48.process_hop(&frames[h % frames.len()], mode_fn(h))?;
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
            if br.mutual_excl_violation {
                me_viol += 1;
            }
            rescue_total += u64::from(br.rescue_bands);
            supp_total += u64::from(br.supp_bands);
            neutral_total += u64::from(br.neutral_bands);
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
            b_stock.push(br.stock_ms);
            b_sing.push(br.sing_ms);
            b_gh.push(br.gate_heads_ms);
            b_rt.push(br.router_ms);
            b_corr.push(br.corr_ms);
            b_dsp.push(br.dsp_ms);
        }
        let ac_mon_rep = ac_mon.stop();
        let power_after = query_power_telemetry();
        ac_confirmed_all &= power_after.ac_online && ac_mon_rep.ac_online_all;
        let mode_tag = if paced_10ms { "paced" } else { "unpaced" };
        let raw_vectors_meta = if let Some(dir) = dump_raw_dir {
            let p_comp = dir.join(format!(
                "{label}_{mode_tag}_run{}_compute_ms.f64.bin",
                r + 1
            ));
            let p_sched = dir.join(format!(
                "{label}_{mode_tag}_run{}_completion_ms.f64.bin",
                r + 1
            ));
            let sha_comp = write_f64_le_vec(&p_comp, &dts)?;
            let sha_sched = write_f64_le_vec(&p_sched, &comp_dts)?;
            serde_json::json!({
                "compute_ms_f64_path": p_comp.display().to_string(),
                "compute_ms_f64_sha256": sha_comp,
                "completion_ms_f64_path": p_sched.display().to_string(),
                "completion_ms_f64_sha256": sha_sched,
                "count": dts.len(),
            })
        } else {
            serde_json::Value::Null
        };
        for v in [
            &mut dts,
            &mut comp_dts,
            &mut b_stock,
            &mut b_sing,
            &mut b_gh,
            &mut b_rt,
            &mut b_corr,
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
        let run_func = run_per_run_func_check_p48(p48, stock_fast, legacy_tract, func_frames)?;
        let run_func_ok = run_func["pass"].as_bool().unwrap_or(false);
        if p99 > 4.500
            || comp_p99 > 4.500
            || p999 >= 8.000
            || miss_10 > 0
            || deadline_miss_10 > 0
            || nonfinite > 0
            || raw_nonfinite > 0
            || me_viol > 0
            || !run_func_ok
        {
            strict_pass = false;
        }
        let r_z_span = (0..3)
            .map(|c| (r_z_max[c] - r_z_min[c]).max(0.0))
            .fold(0.0f32, f32::max);
        let r_distinct_routes = r_seen_routes.iter().filter(|&&b| b).count();
        min_run_z_span = min_run_z_span.min(r_z_span);
        min_run_routes = min_run_routes.min(r_distinct_routes);

        run_reports.push(serde_json::json!({
            "run": r + 1,
            "hops": hops,
            "warmup": warmup,
            "paced_10ms": paced_10ms,
            "power_before": power_before.to_json(),
            "power_after": power_after.to_json(),
            "ac_monitor": ac_mon_rep.to_json(),
            "raw_vectors": raw_vectors_meta,
            "router_z_span": r_z_span,
            "distinct_routes": r_distinct_routes,
            "rescue_band_hops": rescue_total,
            "supp_band_hops": supp_total,
            "neutral_band_hops": neutral_total,
            "mutual_excl_violations": me_viol,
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
                "stock_fast": r3(percentile_ms(&b_stock, 50.0)),
                "priv_sing": r3(percentile_ms(&b_sing, 50.0)),
                "p48_gate_heads": r3(percentile_ms(&b_gh, 50.0)),
                "p47_router": r3(percentile_ms(&b_rt, 50.0)),
                "p48_corr": r3(percentile_ms(&b_corr, 50.0)),
                "dsp": r3(percentile_ms(&b_dsp, 50.0)),
            },
            "breakdown_p99_ms": {
                "stock_fast": r3(percentile_ms(&b_stock, 99.0)),
                "priv_sing": r3(percentile_ms(&b_sing, 99.0)),
                "p48_gate_heads": r3(percentile_ms(&b_gh, 99.0)),
                "p47_router": r3(percentile_ms(&b_rt, 99.0)),
                "p48_corr": r3(percentile_ms(&b_corr, 99.0)),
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
            "strict_p99_le_4p5_pass": strict_pass,
            "ac_confirmed_all": ac_confirmed_all,
            "min_run_router_z_span": router_z_span,
            "min_run_distinct_routes": distinct_routes,
            "runs": run_reports,
        }),
        strict_pass,
        ac_confirmed_all,
        router_z_span,
        distinct_routes,
    })
}

fn time_stock_ref<F>(
    frames: &[Frame],
    hops: usize,
    warmup: usize,
    paced_10ms: bool,
    mut step: F,
) -> Result<serde_json::Value>
where
    F: FnMut(&Frame) -> Result<Frame>,
{
    for h in 0..warmup {
        let _ = step(&frames[h % frames.len()])?;
    }
    let mut dts = Vec::with_capacity(hops);
    let mut comp = Vec::with_capacity(hops);
    let mut m4p5 = 0usize;
    let mut m10 = 0usize;
    let mut dm10 = 0usize;
    let start = Instant::now();
    for h in 0..hops {
        let sched_ms = (h as f64) * 10.0;
        if paced_10ms {
            let target = Duration::from_millis((h as u64) * 10);
            let elapsed = start.elapsed();
            if target > elapsed {
                let rem = target - elapsed;
                if rem > Duration::from_millis(2) {
                    thread::sleep(rem - Duration::from_millis(1));
                }
                while start.elapsed() < target {
                    std::hint::spin_loop();
                }
            }
        }
        let t0 = Instant::now();
        let _ = step(&frames[h % frames.len()])?;
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        let c_ms = if paced_10ms {
            (start.elapsed().as_secs_f64() * 1000.0) - sched_ms
        } else {
            dt
        };
        if dt >= 4.5 {
            m4p5 += 1;
        }
        if dt >= 10.0 {
            m10 += 1;
        }
        if paced_10ms && c_ms >= 10.0 {
            dm10 += 1;
        }
        dts.push(dt);
        comp.push(c_ms);
    }
    dts.sort_by(f64::total_cmp);
    comp.sort_by(f64::total_cmp);
    Ok(serde_json::json!({
        "hops": hops,
        "p50_ms": r3(percentile_ms(&dts, 50.0)),
        "p95_ms": r3(percentile_ms(&dts, 95.0)),
        "p99_ms": r3(percentile_ms(&dts, 99.0)),
        "p999_ms": r3(percentile_ms(&dts, 99.9)),
        "max_ms": r3(*dts.last().unwrap_or(&0.0)),
        "completion_p99_ms": r3(percentile_ms(&comp, 99.0)),
        "completion_max_ms": r3(*comp.last().unwrap_or(&0.0)),
        "miss_ge_4p5ms": m4p5,
        "miss_ge_10ms": m10,
        "deadline_miss_ge_10ms": dm10,
    }))
}

#[allow(clippy::too_many_arguments)]
pub fn run_p48_stage0_bench(
    assets_dir: &Path,
    bundle_dir: &Path,
    runs: usize,
    hops: usize,
    warmup: usize,
    enable_mute: bool,
    high_priority: bool,
    paced_10ms: bool,
    parallel_branch: bool,
    workload: &str,
    real_wav: Option<&Path>,
    wav_in: Option<&Path>,
    wav_out: Option<&Path>,
    wav_mode: &str,
    dump_raw_dir: Option<&Path>,
) -> Result<serde_json::Value> {
    let power_start = query_power_telemetry();
    let wav_only = wav_in.is_some() && wav_out.is_some() && (runs == 0 || hops == 0);
    if !wav_only {
        validate_workload_name(workload)?;
        ensure!(
            runs >= 1 && hops >= 1,
            "Benchmark requires --runs >= 1 and --hops >= 1"
        );
    }

    let prio_guard = ProAudioGuard::enter(high_priority);
    let mut p48 = P48Filter::load(
        assets_dir,
        bundle_dir,
        enable_mute,
        parallel_branch,
        high_priority,
    )?;

    if let (Some(in_p), Some(out_p)) = (wav_in, wav_out) {
        let fmode = parse_force_mode(wav_mode)?;
        let wav_rep = render_p48_wav(&mut p48, in_p, out_p, wav_mode, fmode)?;
        if wav_only {
            return Ok(wav_rep);
        }
        p48.reset()?;
    }

    let probe_frames = build_stage0_probe_frames();
    let mut stock_fast = StockFastRef::load(assets_dir)?;
    let mut legacy_tract = Filter::load(assets_dir, Profile::Ll)?;

    // 1. Full functional & active-dual-head verification
    let func_core =
        run_per_run_func_check_p48(&mut p48, &mut stock_fast, &mut legacy_tract, &probe_frames)?;
    p48.reset()?;
    let mut trans_ok = true;
    let mut auto_z_min = [f32::INFINITY; 3];
    let mut auto_z_max = [f32::NEG_INFINITY; 3];
    let mut auto_non_stock_hops = 0usize;
    let mut func_rescue = 0u64;
    let mut func_supp = 0u64;
    let mut func_neutral = 0u64;
    let mut func_me_viol = 0u64;
    for (h, fr) in probe_frames.iter().enumerate() {
        let mode = match (h / 5) % 5 {
            0 => P44ForceMode::Base,
            1 => P44ForceMode::VocalExpert,
            2 => P44ForceMode::CleanIdentity,
            3 => P44ForceMode::Mute,
            _ => P44ForceMode::Auto,
        };
        let (yp, _, br) = p48.process_hop(fr, mode)?;
        func_rescue += u64::from(br.rescue_bands);
        func_supp += u64::from(br.supp_bands);
        func_neutral += u64::from(br.neutral_bands);
        if br.mutual_excl_violation {
            func_me_viol += 1;
        }
        if br.raw_nonfinite || !yp.iter().all(|x| x.is_finite() && x.abs() <= 1.0) {
            trans_ok = false;
        }
    }
    p48.reset()?;
    for fr in &probe_frames {
        let (_, rw, br) = p48.process_hop(fr, P44ForceMode::Auto)?;
        for c in 0..3 {
            auto_z_min[c] = auto_z_min[c].min(br.z_route[c]);
            auto_z_max[c] = auto_z_max[c].max(br.z_route[c]);
        }
        if rw.w_v > 0.0 || rw.w_m > 0.0 {
            auto_non_stock_hops += 1;
        }
    }
    let func_router_z_span = (0..3)
        .map(|c| (auto_z_max[c] - auto_z_min[c]).max(0.0))
        .fold(0.0f32, f32::max);
    let nonzero_router_ok = func_router_z_span > 1e-3;
    let active_paths_ok = match p48.correction_mode {
        P48CorrectionMode::Both | P48CorrectionMode::BothFixedFloor => {
            func_rescue > 0 && func_supp > 0 && func_neutral > 0 && func_me_viol == 0
        }
        P48CorrectionMode::SuppOnly => func_supp > 0 && func_me_viol == 0,
        P48CorrectionMode::FloorOnly => func_rescue > 0 && func_me_viol == 0,
        P48CorrectionMode::Bypass => func_me_viol == 0,
    };
    let functional_pass = func_core["pass"].as_bool().unwrap_or(false)
        && nonzero_router_ok
        && trans_ok
        && active_paths_ok;

    // 2. Paired Stock reference timings (both fast zero-alloc & untouched legacy tract!)
    stock_fast.reset();
    let paired_stock_fast = time_stock_ref(&probe_frames, hops, warmup, paced_10ms, |fr| {
        Ok(stock_fast.process(fr))
    })?;
    legacy_tract.reset()?;
    let legacy_hops = hops.min(1000);
    let legacy_warm = warmup.min(200);
    let paired_legacy_tract =
        time_stock_ref(&probe_frames, legacy_hops, legacy_warm, paced_10ms, |fr| {
            legacy_tract.process(fr)
        })?;

    // 3. Stage 0 Workloads
    let mut workload_reports = Vec::new();
    let mut workload_names = Vec::new();
    let mut all_strict_pass = true;
    let mut ac_confirmed_throughout = power_start.ac_online;
    let mut auto_wl_router_ok = true;
    let run_all = workload == "all";

    let mut push_out = |name: &str, out: WorkloadOutcome| {
        all_strict_pass &= out.strict_pass;
        ac_confirmed_throughout &= out.ac_confirmed_all;
        if matches!(
            name,
            "simultaneous_mixed_auto" | "adversarial_transitions" | "real_diag_audio_auto"
        ) {
            auto_wl_router_ok &= out.router_z_span > 1.0 && out.distinct_routes >= 3;
        }
        workload_names.push(name.to_string());
        workload_reports.push(out.json);
    };

    if run_all || workload == "speech" {
        let out = bench_workload(
            &mut p48,
            &mut stock_fast,
            &mut legacy_tract,
            &probe_frames,
            "stock_speech_only",
            &probe_frames,
            runs,
            hops,
            warmup,
            paced_10ms,
            dump_raw_dir,
            |_| P44ForceMode::Base,
        )?;
        push_out("stock_speech_only", out);
    }
    if run_all || workload == "singing" {
        let out = bench_workload(
            &mut p48,
            &mut stock_fast,
            &mut legacy_tract,
            &probe_frames,
            "singing_only",
            &probe_frames,
            runs,
            hops,
            warmup,
            paced_10ms,
            dump_raw_dir,
            |_| P44ForceMode::VocalExpert,
        )?;
        push_out("singing_only", out);
    }
    if run_all || workload == "mixed" {
        let out = bench_workload(
            &mut p48,
            &mut stock_fast,
            &mut legacy_tract,
            &probe_frames,
            "simultaneous_mixed_auto",
            &probe_frames,
            runs,
            hops,
            warmup,
            paced_10ms,
            dump_raw_dir,
            |_| P44ForceMode::Auto,
        )?;
        push_out("simultaneous_mixed_auto", out);
    }
    if run_all || workload == "transitions" {
        let out = bench_workload(
            &mut p48,
            &mut stock_fast,
            &mut legacy_tract,
            &probe_frames,
            "adversarial_transitions",
            &probe_frames,
            runs,
            hops,
            warmup,
            paced_10ms,
            dump_raw_dir,
            |h| match (h / 5) % 5 {
                0 => P44ForceMode::Base,
                1 => P44ForceMode::VocalExpert,
                2 => P44ForceMode::CleanIdentity,
                3 => P44ForceMode::Mute,
                _ => P44ForceMode::Auto,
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
        let out = bench_workload(
            &mut p48,
            &mut stock_fast,
            &mut legacy_tract,
            &probe_frames,
            "real_diag_audio_auto",
            &real_frames,
            runs,
            hops,
            warmup,
            paced_10ms,
            dump_raw_dir,
            |_| P44ForceMode::Auto,
        )?;
        push_out("real_diag_audio_auto", out);
    }
    let power_end = query_power_telemetry();
    ac_confirmed_throughout &= power_end.ac_online;

    let prio_ok = prio_guard.high_prio && prio_guard.thread_prio && prio_guard.mmcss_pro_audio;
    let full_length_ok = if paced_10ms {
        runs >= 3 && hops >= 3_000 && warmup >= 1_000
    } else {
        runs >= 3 && hops >= 10_000 && warmup >= 1_000
    };
    let has_wl = |name: &str| workload_names.iter().any(|w| w == name);
    let full_matrix_ok = has_wl("stock_speech_only")
        && has_wl("singing_only")
        && has_wl("simultaneous_mixed_auto")
        && has_wl("adversarial_transitions")
        && has_wl("real_diag_audio_auto");
    let worker_aff = p48.dual.worker_affinity();
    let two_core_affinity_ok = p48.main_affinity.applied
        && worker_aff.0
        && p48.main_affinity.mask != 0
        && worker_aff.1 != 0
        && p48.main_affinity.mask != worker_aff.1;
    let p48_stage0_certified = !workload_reports.is_empty()
        && p48.worker_thread_count() == 1
        && two_core_affinity_ok
        && functional_pass
        && auto_wl_router_ok
        && prio_ok
        && full_length_ok
        && full_matrix_ok
        && ac_confirmed_throughout
        && all_strict_pass;

    let exe_sha = std::env::current_exe()
        .ok()
        .and_then(|p| sha256_file(&p).ok())
        .unwrap_or_else(|| "unknown".to_string());
    let ll_dir = assets_dir.join("ll");

    Ok(serde_json::json!({
        "phase": "48",
        "arm": p48.arm,
        "correction_mode": p48.correction_mode.as_str(),
        "bundle_dir": bundle_dir.display().to_string(),
        "enable_mute": enable_mute,
        "high_priority_requested": high_priority,
        "high_priority_applied": prio_guard.high_prio,
        "thread_priority_applied": prio_guard.thread_prio,
        "mmcss_pro_audio_applied": prio_guard.mmcss_pro_audio,
        "paced_10ms": paced_10ms,
        "parallel_branch_active": p48.parallel_active(),
        "worker_threads": p48.worker_thread_count(),
        "cpu_topology": {
            "physical_cores": p48.topology.physical_cores,
            "logical_processors": p48.topology.logical_processors,
            "core_masks_hex": p48.topology.core_masks.iter().map(|m| format!("0x{m:x}")).collect::<Vec<_>>(),
            "main_affinity_applied": p48.main_affinity.applied,
            "main_affinity_mask_hex": format!("0x{:x}", p48.main_affinity.mask),
            "worker_affinity_applied": worker_aff.0,
            "worker_affinity_mask_hex": format!("0x{:x}", worker_aff.1),
            "two_core_distinct_affinity_ok": two_core_affinity_ok,
        },
        "provenance": {
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "cpu_model": query_cpu_model(),
            "git_rev": query_git_rev(),
            "power_scheme": query_power_scheme(),
            "power_start": power_start.to_json(),
            "power_end": power_end.to_json(),
            "ac_confirmed_throughout": ac_confirmed_throughout,
            "exe_sha256": exe_sha,
            "priv_enc_onnx_sha256": sha256_file(&bundle_dir.join("priv_enc.onnx")).unwrap_or_default(),
            "priv_erb_onnx_sha256": sha256_file(&bundle_dir.join("priv_erb_dec.onnx")).unwrap_or_default(),
            "priv_df_onnx_sha256": sha256_file(&bundle_dir.join("priv_df_dec.onnx")).unwrap_or_default(),
            "gate_heads_onnx_sha256": sha256_file(&bundle_dir.join("p48_gate_heads.onnx")).unwrap_or_default(),
            "router_onnx_sha256": sha256_file(&bundle_dir.join("p47_router.onnx")).unwrap_or_default(),
            "stock_enc_sha256": sha256_file(&ll_dir.join("enc.onnx")).unwrap_or_default(),
            "stock_erb_sha256": sha256_file(&ll_dir.join("erb_dec.onnx")).unwrap_or_default(),
            "stock_df_sha256": sha256_file(&ll_dir.join("df_dec.onnx")).unwrap_or_default(),
            "real_wav_sha256": real_wav.and_then(|p| sha256_file(p).ok()),
        },
        "functional": {
            "core": func_core,
            "router_z_span": func_router_z_span,
            "auto_non_stock_hops": auto_non_stock_hops,
            "nonzero_router_ok": nonzero_router_ok,
            "transitions_finite_bounded": trans_ok,
            "rescue_band_hops": func_rescue,
            "supp_band_hops": func_supp,
            "neutral_band_hops": func_neutral,
            "mutual_excl_violations": func_me_viol,
            "active_paths_ok": active_paths_ok,
            "pass": functional_pass,
        },
        "paired_stock_fast": paired_stock_fast,
        "paired_legacy_tract": paired_legacy_tract,
        "workloads": workload_reports,
        "full_matrix_ok": full_matrix_ok,
        "full_length_ok": full_length_ok,
        "ac_confirmed_throughout": ac_confirmed_throughout,
        "all_runs_p99_le_4p5_pass": !workload_reports.is_empty() && all_strict_pass,
        "p48_stage0_certified": p48_stage0_certified,
    }))
}
