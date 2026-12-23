//! Headless `--cmd` CLI dispatcher for Stream Deck, scripts, and live IPC verification.

use windows_sys::Win32::System::Console::{ATTACH_PARENT_PROCESS, AttachConsole};
use windows_sys::Win32::UI::WindowsAndMessaging::{FindWindowW, PostMessageW};

use super::ipc_store::{
    default_ipc_dir, is_telemetry_fresh, read_control, read_telemetry, write_control,
};
use super::win_window::wide;
use crate::domain::LiveControlState;

fn apply_cli_command(st: &mut LiveControlState, args: &[String]) -> Result<bool, String> {
    let cmd = args.first().map(String::as_str).unwrap_or("status");
    let arg1 = args.get(1).map(String::as_str);
    match cmd {
        "toggle" => st.enabled = !st.enabled,
        "on" => st.enabled = true,
        "off" | "bypass" => st.enabled = false,
        "mute" => st.muted = true,
        "unmute" => st.muted = false,
        "mute-toggle" => st.muted = !st.muted,
        "mode" => {
            st.mode = match arg1.unwrap_or("next") {
                "0" | "speech" | "voice" => 0,
                "1" | "universal" | "univ" | "balanced" => 1,
                "2" | "singing" | "sing" | "v6" => 2,
                "3" | "v7" | "sing7" | "mrtsrc" => 3,
                _ => (st.mode + 1) % 4,
            };
            st.enabled = true;
        }
        "cough" => {
            st.cough_guard = match arg1.unwrap_or("toggle") {
                "on" | "1" | "true" => true,
                "off" | "0" | "false" => false,
                _ => !st.cough_guard,
            };
        }
        "model" => {
            st.model_slot = match arg1.unwrap_or("stock") {
                "1" | "h4" | "beta" => 1,
                _ => 0,
            };
        }
        "att" => {
            st.att_lim = match arg1.unwrap_or("next") {
                "max" | "full" | "100" => 1.0,
                "natural" | "20" => (20.0 - 6.0) / 94.0,
                "light" | "12" => (12.0 - 6.0) / 94.0,
                _ if st.att_db() > 50.0 => (20.0 - 6.0) / 94.0,
                _ if st.att_db() > 15.0 => (12.0 - 6.0) / 94.0,
                _ => 1.0,
            };
        }
        "mix" => {
            if let Some(pct) = arg1.and_then(|s| s.parse::<f32>().ok()) {
                st.mix = (pct / 100.0).clamp(0.0, 1.0);
            }
        }
        "status" => return Ok(false),
        other => return Err(format!("Unknown --cmd '{other}'.")),
    }
    Ok(true)
}

pub fn run_deck_cli_cmd(args: &[String], deck_class: &str, wm_sync: u32) -> i32 {
    unsafe { AttachConsole(ATTACH_PARENT_PROCESS) };
    let ipc_dir = default_ipc_dir();
    let mut st = read_control(&ipc_dir).unwrap_or_default();
    let changed = match apply_cli_command(&mut st, args) {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            return 2;
        }
    };
    if changed {
        st.seq = st.seq.wrapping_add(1).max(1);
        if let Err(e) = write_control(st, &ipc_dir) {
            eprintln!("Failed to update live state: {e}");
            return 1;
        }
        let cls = wide(deck_class);
        let existing = unsafe { FindWindowW(cls.as_ptr(), std::ptr::null()) };
        if !existing.is_null() {
            unsafe { PostMessageW(existing, wm_sync, 0, 0) };
        }
    }
    let live = read_telemetry(&ipc_dir).is_some_and(is_telemetry_fresh);
    println!(
        "seq={} enabled={} muted={} mode={} cough={} model={} mix={:.0}% att_db={:.0} vst_live={}",
        st.seq,
        st.enabled,
        st.muted,
        st.mode_name(),
        st.cough_guard,
        st.model_slot,
        st.mix * 100.0,
        st.att_db(),
        live
    );
    0
}
