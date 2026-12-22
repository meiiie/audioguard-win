//! Windows ProAudio MMCSS / timer guard and pure-Rust FIPS 180-4 SHA-256 provenance helper.

use anyhow::{Context, Result, bail};
use std::{
    fs,
    path::Path,
    process::Command,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// Instantaneous host power & processor performance snapshot (native Win32, `<0.1 ms`, zero subprocesses).
#[derive(Debug, Clone, Default)]
pub(crate) struct PowerTelemetry {
    pub timestamp_utc_ms: u64,
    /// `Some(1)` = AC online, `Some(0)` = Battery, `None` = unknown.
    pub ac_line_status: Option<u8>,
    pub ac_online: bool,
    pub battery_life_pct: Option<u8>,
    pub battery_saver_active: Option<bool>,
    pub cpu_current_mhz_min: Option<u32>,
    pub cpu_current_mhz_median: Option<u32>,
    pub cpu_current_mhz_max: Option<u32>,
    pub cpu_max_mhz: Option<u32>,
    pub processor_perf_pct: Option<f64>,
}

impl PowerTelemetry {
    pub(crate) fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "timestamp_utc_ms": self.timestamp_utc_ms,
            "ac_line_status": self.ac_line_status,
            "ac_online": self.ac_online,
            "battery_life_pct": self.battery_life_pct,
            "battery_saver_active": self.battery_saver_active,
            "cpu_current_mhz_min": self.cpu_current_mhz_min,
            "cpu_current_mhz_median": self.cpu_current_mhz_median,
            "cpu_current_mhz_max": self.cpu_current_mhz_max,
            "cpu_max_mhz": self.cpu_max_mhz,
            "processor_perf_pct": self.processor_perf_pct.map(r3),
        })
    }
}

#[cfg(windows)]
#[repr(C)]
struct WinSystemPowerStatus {
    ac_line_status: u8,
    battery_flag: u8,
    battery_life_percent: u8,
    system_status_flag: u8,
    battery_life_time: u32,
    battery_full_life_time: u32,
}

#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WinProcessorPowerInformation {
    number: u32,
    max_mhz: u32,
    current_mhz: u32,
    mhz_limit: u32,
    max_idle_state: u32,
    current_idle_state: u32,
}

#[cfg(windows)]
type GetSystemPowerStatusFn = unsafe extern "system" fn(*mut WinSystemPowerStatus) -> i32;
#[cfg(windows)]
type GetActiveProcessorCountFn = unsafe extern "system" fn(u16) -> u32;
#[cfg(windows)]
type CallNtPowerInformationFn =
    unsafe extern "system" fn(i32, *const std::ffi::c_void, u32, *mut std::ffi::c_void, u32) -> i32;

#[cfg(windows)]
struct CachedPowerApis {
    get_power_status: Option<GetSystemPowerStatusFn>,
    get_active_procs: Option<GetActiveProcessorCountFn>,
    call_nt_power: Option<CallNtPowerInformationFn>,
}

#[cfg(windows)]
type FarProcFn = unsafe extern "system" fn() -> isize;

#[cfg(windows)]
fn power_apis() -> &'static CachedPowerApis {
    static APIS: OnceLock<CachedPowerApis> = OnceLock::new();
    APIS.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        let (mut get_power_status, mut get_active_procs, mut call_nt_power) = (None, None, None);

        let k32_name: Vec<u16> = "kernel32.dll\0".encode_utf16().collect();
        // SAFETY: Null-terminated UTF-16 DLL name; cached once per process (zero refcount leak).
        let k32 = unsafe { LoadLibraryW(k32_name.as_ptr()) };
        if !k32.is_null() {
            // SAFETY: Validated kernel32.dll handle and null-terminated ASCII symbol name.
            let f1 = unsafe { GetProcAddress(k32, c"GetSystemPowerStatus".as_ptr().cast()) };
            if let Some(f) = f1 {
                // SAFETY: Validated FARPROC matching Win32 GetSystemPowerStatus signature.
                get_power_status =
                    Some(unsafe { std::mem::transmute::<FarProcFn, GetSystemPowerStatusFn>(f) });
            }
            // SAFETY: Validated kernel32.dll handle and null-terminated ASCII symbol name.
            let f2 = unsafe { GetProcAddress(k32, c"GetActiveProcessorCount".as_ptr().cast()) };
            if let Some(f) = f2 {
                // SAFETY: Validated FARPROC matching Win32 GetActiveProcessorCount signature.
                get_active_procs =
                    Some(unsafe { std::mem::transmute::<FarProcFn, GetActiveProcessorCountFn>(f) });
            }
        }

        let pp_name: Vec<u16> = "powrprof.dll\0".encode_utf16().collect();
        // SAFETY: Null-terminated UTF-16 DLL name; cached once per process (zero refcount leak).
        let pp = unsafe { LoadLibraryW(pp_name.as_ptr()) };
        if !pp.is_null() {
            // SAFETY: Validated powrprof.dll handle and null-terminated ASCII symbol name.
            let f3 = unsafe { GetProcAddress(pp, c"CallNtPowerInformation".as_ptr().cast()) };
            if let Some(f) = f3 {
                // SAFETY: Validated FARPROC matching Win32 CallNtPowerInformation signature.
                call_nt_power =
                    Some(unsafe { std::mem::transmute::<FarProcFn, CallNtPowerInformationFn>(f) });
            }
        }
        CachedPowerApis {
            get_power_status,
            get_active_procs,
            call_nt_power,
        }
    })
}

pub(crate) fn query_power_telemetry() -> PowerTelemetry {
    let timestamp_utc_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    #[cfg(windows)]
    {
        let apis = power_apis();
        let mut ac_line_status = None;
        let mut battery_life_pct = None;
        let mut battery_saver_active = None;
        if let Some(func) = apis.get_power_status {
            let mut st = WinSystemPowerStatus {
                ac_line_status: 255,
                battery_flag: 255,
                battery_life_percent: 255,
                system_status_flag: 0,
                battery_life_time: u32::MAX,
                battery_full_life_time: u32::MAX,
            };
            // SAFETY: Valid mutable pointer to initialized WinSystemPowerStatus struct.
            if unsafe { func(&mut st) != 0 } {
                if st.ac_line_status != 255 {
                    ac_line_status = Some(st.ac_line_status);
                }
                if st.battery_life_percent <= 100 {
                    battery_life_pct = Some(st.battery_life_percent);
                }
                battery_saver_active = Some(st.system_status_flag != 0);
            }
        }

        let mut cpu_current_mhz_min = None;
        let mut cpu_current_mhz_median = None;
        let mut cpu_current_mhz_max = None;
        let mut cpu_max_mhz = None;
        let mut processor_perf_pct = None;
        // Exact active logical processor count across ALL_PROCESSOR_GROUPS (0xFFFF).
        let mut n_cpu = apis
            .get_active_procs
            .map(|f| {
                // SAFETY: ALL_PROCESSOR_GROUPS = 0xFFFF is the documented Win32 constant.
                unsafe { f(0xFFFF) as usize }
            })
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .max(1)
            });
        if let Some(func) = apis.call_nt_power {
            const STATUS_BUFFER_TOO_SMALL: i32 = -1073741789; // 0xC0000023
            for _ in 0..3 {
                let mut info = vec![WinProcessorPowerInformation::default(); n_cpu];
                let out_bytes =
                    (info.len() * std::mem::size_of::<WinProcessorPowerInformation>()) as u32;
                // SAFETY: Output buffer is properly aligned and sized for `n_cpu` entries.
                let status =
                    unsafe { func(11, std::ptr::null(), 0, info.as_mut_ptr().cast(), out_bytes) };
                if status == STATUS_BUFFER_TOO_SMALL {
                    n_cpu = n_cpu.saturating_mul(2).min(1024);
                    continue;
                }
                if status == 0 {
                    let mut cur: Vec<u32> = info
                        .iter()
                        .map(|x| x.current_mhz)
                        .filter(|&v| v > 0)
                        .collect();
                    let max_m = info.iter().map(|x| x.max_mhz).max().filter(|&v| v > 0);
                    if !cur.is_empty() {
                        cur.sort_unstable();
                        let med = cur[cur.len() / 2];
                        cpu_current_mhz_min = Some(cur[0]);
                        cpu_current_mhz_median = Some(med);
                        cpu_current_mhz_max = cur.last().copied();
                        cpu_max_mhz = max_m;
                        if let Some(mm) = max_m {
                            processor_perf_pct = Some(100.0 * (med as f64) / (mm as f64));
                        }
                    }
                }
                break;
            }
        }

        PowerTelemetry {
            timestamp_utc_ms,
            ac_line_status,
            ac_online: ac_line_status == Some(1),
            battery_life_pct,
            battery_saver_active,
            cpu_current_mhz_min,
            cpu_current_mhz_median,
            cpu_current_mhz_max,
            cpu_max_mhz,
            processor_perf_pct,
        }
    }
    #[cfg(not(windows))]
    {
        PowerTelemetry {
            timestamp_utc_ms,
            ..PowerTelemetry::default()
        }
    }
}

/// Continuous background AC-status monitor running strictly outside the audio thread (Audit #19 §3.4).
#[derive(Debug, Clone, Default)]
pub(crate) struct AcMonitorReport {
    pub poll_interval_ms: u64,
    pub poll_count: u64,
    pub ac_online_all: bool,
    pub ac_drop_events: u64,
    pub min_ac_line_status: Option<u8>,
    pub min_battery_pct: Option<u8>,
    pub max_battery_pct: Option<u8>,
}

impl AcMonitorReport {
    pub(crate) fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "poll_interval_ms": self.poll_interval_ms,
            "poll_count": self.poll_count,
            "ac_online_all": self.ac_online_all,
            "ac_drop_events": self.ac_drop_events,
            "min_ac_line_status": self.min_ac_line_status,
            "min_battery_pct": self.min_battery_pct,
            "max_battery_pct": self.max_battery_pct,
        })
    }
}

pub(crate) struct AcMonitor {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<AcMonitorReport>>,
}

impl AcMonitor {
    pub(crate) fn start(poll_interval_ms: u64) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_c = Arc::clone(&stop);
        let iv = poll_interval_ms.max(25);
        let handle = thread::spawn(move || {
            let mut polls = 0u64;
            let mut ac_all = true;
            let mut drops = 0u64;
            let mut min_ac: Option<u8> = None;
            let mut min_bat: Option<u8> = None;
            let mut max_bat: Option<u8> = None;
            loop {
                let snap = query_power_telemetry();
                polls += 1;
                if !snap.ac_online {
                    ac_all = false;
                    drops += 1;
                }
                if let Some(a) = snap.ac_line_status {
                    min_ac = Some(min_ac.map_or(a, |m| m.min(a)));
                }
                if let Some(b) = snap.battery_life_pct {
                    min_bat = Some(min_bat.map_or(b, |m| m.min(b)));
                    max_bat = Some(max_bat.map_or(b, |m| m.max(b)));
                }
                if stop_c.load(Ordering::Acquire) {
                    break;
                }
                thread::sleep(Duration::from_millis(iv));
            }
            AcMonitorReport {
                poll_interval_ms: iv,
                poll_count: polls,
                ac_online_all: ac_all && polls > 0,
                ac_drop_events: drops,
                min_ac_line_status: min_ac,
                min_battery_pct: min_bat,
                max_battery_pct: max_bat,
            }
        });
        Self {
            stop,
            handle: Some(handle),
        }
    }

    pub(crate) fn stop(mut self) -> AcMonitorReport {
        self.stop.store(true, Ordering::Release);
        self.handle
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or(AcMonitorReport {
                poll_interval_ms: 100,
                ..AcMonitorReport::default()
            })
    }
}

pub(crate) fn percentile_ms(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

pub(crate) fn r3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

pub(crate) fn validate_workload_name(name: &str) -> Result<()> {
    match name {
        "all" | "speech" | "singing" | "mixed" | "transitions" => Ok(()),
        other => bail!(
            "Invalid --workload '{other}' (expected one of: all, speech, singing, mixed, transitions)"
        ),
    }
}

pub(crate) fn query_power_scheme() -> String {
    #[cfg(windows)]
    {
        if let Ok(out) = Command::new("powercfg").arg("/getactivescheme").output()
            && out.status.success()
        {
            return String::from_utf8_lossy(&out.stdout).trim().to_string();
        }
    }
    "unknown".to_string()
}

pub(crate) fn query_cpu_model() -> String {
    #[cfg(windows)]
    {
        if let Ok(out) = Command::new("reg")
            .args([
                "query",
                r"HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                "/v",
                "ProcessorNameString",
            ])
            .output()
            && out.status.success()
        {
            let text = String::from_utf8_lossy(&out.stdout);
            for line in text.lines() {
                if let Some((_, rhs)) = line.split_once("REG_SZ") {
                    let s = rhs.trim();
                    if !s.is_empty() {
                        return s.to_string();
                    }
                }
            }
        }
    }
    std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "unknown".to_string())
}

pub(crate) fn query_git_rev() -> String {
    if let Ok(out) = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        && out.status.success()
    {
        let head = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let dirty = Command::new("git")
            .args(["status", "--porcelain"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .is_some_and(|o| !o.stdout.is_empty());
        if !head.is_empty() {
            return if dirty { format!("{head}-dirty") } else { head };
        }
    }
    "unknown".to_string()
}

/// Discovered host physical-core topology and chosen distinct-core affinity masks.
#[derive(Debug, Clone)]
pub(crate) struct PhysicalCoreTopology {
    pub physical_cores: usize,
    pub logical_processors: usize,
    /// Full logical-processor bitmask of each distinct physical core (e.g. `0x3`, `0xC`, ...).
    pub core_masks: Vec<usize>,
    /// Single-logical-processor bitmask chosen for Stream 1 (immutable stock + router).
    pub main_core_mask: Option<usize>,
    /// Single-logical-processor bitmask chosen for Stream 2 (private singing + CleanGate).
    pub worker_core_mask: Option<usize>,
}

/// Query distinct Windows physical cores via `GetLogicalProcessorInformationEx(RelationProcessorCore=0)`.
pub(crate) fn query_physical_topology() -> PhysicalCoreTopology {
    let logical_processors = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        let mut core_masks: Vec<usize> = Vec::new();
        let k32_name: Vec<u16> = "kernel32.dll\0".encode_utf16().collect();
        // SAFETY: Null-terminated UTF-16 DLL name passed to LoadLibraryW.
        let k32 = unsafe { LoadLibraryW(k32_name.as_ptr()) };
        if !k32.is_null() {
            // SAFETY: Null-terminated ASCII symbol name passed to GetProcAddress.
            let sym =
                unsafe { GetProcAddress(k32, c"GetLogicalProcessorInformationEx".as_ptr().cast()) };
            if let Some(f) = sym {
                type GetLpiExFn = unsafe extern "system" fn(u32, *mut u8, *mut u32) -> i32;
                // SAFETY: Validated FARPROC matching Win32 GetLogicalProcessorInformationEx signature.
                let func: GetLpiExFn = unsafe { std::mem::transmute(f) };
                let mut len: u32 = 0;
                // SAFETY: First probe with null buffer queries required byte length for RelationProcessorCore (0).
                let _ = unsafe { func(0, std::ptr::null_mut(), &mut len) };
                if len >= 48 {
                    let mut buf = vec![0u8; len as usize];
                    // SAFETY: Buffer has exact queried byte length `len` for RelationProcessorCore records.
                    let ok = unsafe { func(0, buf.as_mut_ptr(), &mut len) != 0 };
                    if ok {
                        let mut off = 0usize;
                        let total = (len as usize).min(buf.len());
                        while off + 48 <= total {
                            let rel =
                                u32::from_ne_bytes(buf[off..off + 4].try_into().unwrap_or([0; 4]));
                            let sz = u32::from_ne_bytes(
                                buf[off + 4..off + 8].try_into().unwrap_or([0; 4]),
                            ) as usize;
                            if sz < 48 || off + sz > total {
                                break;
                            }
                            if rel == 0 {
                                // SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX (x64):
                                //   0..4: Relationship (0), 4..8: Size
                                //   8..32: PROCESSOR_RELATIONSHIP header (Flags, EfficiencyClass, Reserved[20], GroupCount[u16])
                                //   32..48: GROUP_AFFINITY[0] -> Mask (usize @ +32..+40), Group (u16 @ +40..+42)
                                let group_count = u16::from_ne_bytes(
                                    buf[off + 30..off + 32].try_into().unwrap_or([0; 2]),
                                );
                                if group_count >= 1 && off + 40 <= total {
                                    let mask = usize::from_ne_bytes(
                                        buf[off + 32..off + 32 + std::mem::size_of::<usize>()]
                                            .try_into()
                                            .unwrap_or([0; std::mem::size_of::<usize>()]),
                                    );
                                    if mask != 0 {
                                        core_masks.push(mask);
                                    }
                                }
                            }
                            off += sz;
                        }
                    }
                }
            }
        }
        // Choose two distinct physical cores (prefer cores 2 & 3 away from OS DPC core 0 when >=4 cores)
        let (main_core_mask, worker_core_mask) = if core_masks.len() >= 4 {
            let m1 = 1usize << core_masks[2].trailing_zeros();
            let m2 = 1usize << core_masks[3].trailing_zeros();
            (Some(m1), Some(m2))
        } else if core_masks.len() >= 2 {
            let m1 = 1usize << core_masks[0].trailing_zeros();
            let m2 = 1usize << core_masks[1].trailing_zeros();
            (Some(m1), Some(m2))
        } else {
            (None, None)
        };
        let physical_cores = core_masks.len();
        PhysicalCoreTopology {
            physical_cores,
            logical_processors,
            core_masks,
            main_core_mask,
            worker_core_mask,
        }
    }
    #[cfg(not(windows))]
    {
        PhysicalCoreTopology {
            physical_cores: 0,
            logical_processors,
            core_masks: Vec::new(),
            main_core_mask: None,
            worker_core_mask: None,
        }
    }
}

/// RAII thread-affinity pin restoring the previous mask on Drop.
pub(crate) struct ThreadAffinityGuard {
    #[cfg(windows)]
    prev_mask: usize,
    pub applied: bool,
    pub mask: usize,
}

impl ThreadAffinityGuard {
    pub(crate) fn pin(mask: Option<usize>) -> Self {
        let Some(m) = mask.filter(|&v| v != 0) else {
            return Self {
                #[cfg(windows)]
                prev_mask: 0,
                applied: false,
                mask: 0,
            };
        };
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadAffinityMask};
            // SAFETY: SetThreadAffinityMask accepts pseudo-handle from GetCurrentThread and valid non-zero mask.
            let prev = unsafe { SetThreadAffinityMask(GetCurrentThread(), m) };
            Self {
                prev_mask: prev,
                applied: prev != 0,
                mask: if prev != 0 { m } else { 0 },
            }
        }
        #[cfg(not(windows))]
        {
            let _ = m;
            Self {
                applied: false,
                mask: 0,
            }
        }
    }
}

impl Drop for ThreadAffinityGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.prev_mask != 0 {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadAffinityMask};
            // SAFETY: Restoring previous valid thread affinity mask returned by SetThreadAffinityMask.
            unsafe {
                let _ = SetThreadAffinityMask(GetCurrentThread(), self.prev_mask);
            }
        }
    }
}

pub(crate) struct ProAudioGuard {
    #[cfg(windows)]
    mmcss_handle: isize,
    #[cfg(windows)]
    timer_set: bool,
    pub high_prio: bool,
    pub thread_prio: bool,
    pub mmcss_pro_audio: bool,
}

impl ProAudioGuard {
    pub(crate) fn enter(enable: bool) -> Self {
        if !enable {
            return Self {
                #[cfg(windows)]
                mmcss_handle: 0,
                #[cfg(windows)]
                timer_set: false,
                high_prio: false,
                thread_prio: false,
                mmcss_pro_audio: false,
            };
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
            use windows_sys::Win32::System::Threading::{
                GetCurrentProcess, GetCurrentThread, HIGH_PRIORITY_CLASS, SetPriorityClass,
                SetThreadPriority, THREAD_PRIORITY_HIGHEST,
            };
            // SAFETY: Win32 process/thread priority APIs accept pseudo-handles from GetCurrentProcess/Thread.
            let high_prio =
                unsafe { SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS) != 0 };
            // SAFETY: Setting thread priority on the current thread is valid for the benchmark worker.
            let thread_prio =
                unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) != 0 };

            let mut mmcss_handle = 0isize;
            let avrt_name: Vec<u16> = "avrt.dll\0".encode_utf16().collect();
            // SAFETY: Null-terminated UTF-16 DLL name passed to LoadLibraryW.
            let avrt = unsafe { LoadLibraryW(avrt_name.as_ptr()) };
            if !avrt.is_null() {
                // SAFETY: Null-terminated ASCII symbol name passed to GetProcAddress.
                let sym = unsafe {
                    GetProcAddress(avrt, c"AvSetMmThreadCharacteristicsW".as_ptr().cast())
                };
                if let Some(f) = sym {
                    type AvSetFn = unsafe extern "system" fn(*const u16, *mut u32) -> isize;
                    // SAFETY: Transmuting validated FARPROC matching Microsoft Docs signature for AvSetMmThreadCharacteristicsW.
                    let func: AvSetFn = unsafe { std::mem::transmute(f) };
                    let task: Vec<u16> = "Pro Audio\0".encode_utf16().collect();
                    let mut idx: u32 = 0;
                    // SAFETY: Valid UTF-16 task name and mutable u32 pointer.
                    mmcss_handle = unsafe { func(task.as_ptr(), &mut idx) };
                }
            }

            let mut timer_set = false;
            let winmm_name: Vec<u16> = "winmm.dll\0".encode_utf16().collect();
            // SAFETY: Null-terminated UTF-16 DLL name passed to LoadLibraryW.
            let winmm = unsafe { LoadLibraryW(winmm_name.as_ptr()) };
            if !winmm.is_null() {
                // SAFETY: Null-terminated ASCII symbol name passed to GetProcAddress.
                let sym = unsafe { GetProcAddress(winmm, c"timeBeginPeriod".as_ptr().cast()) };
                if let Some(f) = sym {
                    type TimeBeginFn = unsafe extern "system" fn(u32) -> u32;
                    // SAFETY: Transmuting validated FARPROC matching Microsoft Docs signature for timeBeginPeriod.
                    let func: TimeBeginFn = unsafe { std::mem::transmute(f) };
                    // SAFETY: Requesting 1 ms timer resolution is paired with timeEndPeriod(1) on Drop.
                    timer_set = unsafe { func(1) == 0 };
                }
            }
            Self {
                mmcss_handle,
                timer_set,
                high_prio,
                thread_prio,
                mmcss_pro_audio: mmcss_handle != 0,
            }
        }
        #[cfg(not(windows))]
        {
            Self {
                high_prio: false,
                thread_prio: false,
                mmcss_pro_audio: false,
            }
        }
    }
}

impl Drop for ProAudioGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
            if self.mmcss_handle != 0 {
                let avrt_name: Vec<u16> = "avrt.dll\0".encode_utf16().collect();
                // SAFETY: Null-terminated UTF-16 DLL name.
                let avrt = unsafe { LoadLibraryW(avrt_name.as_ptr()) };
                if !avrt.is_null() {
                    // SAFETY: Null-terminated ASCII symbol name.
                    let sym = unsafe {
                        GetProcAddress(avrt, c"AvRevertMmThreadCharacteristics".as_ptr().cast())
                    };
                    if let Some(f) = sym {
                        type AvRevFn = unsafe extern "system" fn(isize) -> i32;
                        // SAFETY: Validated FARPROC signature for AvRevertMmThreadCharacteristics.
                        let func: AvRevFn = unsafe { std::mem::transmute(f) };
                        // SAFETY: Reverting handle obtained from AvSetMmThreadCharacteristicsW.
                        unsafe {
                            let _ = func(self.mmcss_handle);
                        }
                    }
                }
            }
            if self.timer_set {
                let winmm_name: Vec<u16> = "winmm.dll\0".encode_utf16().collect();
                // SAFETY: Null-terminated UTF-16 DLL name.
                let winmm = unsafe { LoadLibraryW(winmm_name.as_ptr()) };
                if !winmm.is_null() {
                    // SAFETY: Null-terminated ASCII symbol name.
                    let sym = unsafe { GetProcAddress(winmm, c"timeEndPeriod".as_ptr().cast()) };
                    if let Some(f) = sym {
                        type TimeEndFn = unsafe extern "system" fn(u32) -> u32;
                        // SAFETY: Validated FARPROC signature for timeEndPeriod.
                        let func: TimeEndFn = unsafe { std::mem::transmute(f) };
                        // SAFETY: Matching previous timeBeginPeriod(1) call.
                        unsafe {
                            let _ = func(1);
                        }
                    }
                }
            }
        }
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 hex digest of a file (zero external dependencies).
pub(crate) fn sha256_file(path: &Path) -> Result<String> {
    let data = fs::read(path).with_context(|| format!("Read {} for sha256", path.display()))?;
    Ok(sha256_bytes(&data))
}

pub(crate) fn sha256_bytes(input: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut data = input.to_vec();
    let bit_len = (data.len() as u64) * 8;
    data.push(0x80);
    while (data.len() % 64) != 56 {
        data.push(0);
    }
    data.extend_from_slice(&bit_len.to_be_bytes());
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    for chunk in data.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut hex = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{word:08x}");
    }
    hex
}
