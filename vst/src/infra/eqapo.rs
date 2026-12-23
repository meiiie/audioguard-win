//! Read-only Windows Equalizer APO HKLM capture-hook probe & WinMM microphone enumeration.

use std::ptr;

use super::win_window::wide;

#[repr(C)]
struct WaveInCapsW {
    w_mid: u16,
    w_pid: u16,
    v_driver_version: u32,
    sz_pname: [u16; 32],
    dw_formats: u32,
    w_channels: u16,
    w_reserved1: u16,
}

#[link(name = "winmm")]
unsafe extern "system" {
    fn waveInGetNumDevs() -> u32;
    fn waveInGetDevCapsW(u_device_id: usize, pwic: *mut WaveInCapsW, cbwic: u32) -> u32;
}

#[link(name = "advapi32")]
unsafe extern "system" {
    fn RegOpenKeyExW(
        hkey: isize,
        subkey: *const u16,
        options: u32,
        sam: u32,
        result: *mut isize,
    ) -> i32;
    fn RegEnumKeyExW(
        hkey: isize,
        index: u32,
        name: *mut u16,
        name_len: *mut u32,
        reserved: *mut u32,
        class: *mut u16,
        class_len: *mut u32,
        last_write: *mut std::ffi::c_void,
    ) -> i32;
    fn RegCloseKey(hkey: isize) -> i32;
}

const HKEY_LOCAL_MACHINE: isize = 0x8000_0002u32 as isize;
const KEY_READ_64: u32 = 0x0002_0119;

pub fn enumerate_input_mics() -> Vec<String> {
    let mut out = Vec::new();
    unsafe {
        let count = waveInGetNumDevs();
        for id in 0..count {
            let mut caps: WaveInCapsW = std::mem::zeroed();
            if waveInGetDevCapsW(
                id as usize,
                &mut caps,
                std::mem::size_of::<WaveInCapsW>() as u32,
            ) == 0
            {
                let len = caps
                    .sz_pname
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(caps.sz_pname.len());
                let raw = String::from_utf16_lossy(&caps.sz_pname[..len]);
                let trimmed = raw.trim();
                if !trimmed.is_empty() && !out.iter().any(|s| s == trimmed) {
                    out.push(trimmed.to_string());
                }
            }
        }
    }
    out
}

pub fn resolve_wavein_device_id(selected: &str) -> u32 {
    const WAVE_MAPPER: u32 = 0xFFFF_FFFF;
    let target = selected.trim();
    if target.is_empty() {
        return WAVE_MAPPER;
    }
    unsafe {
        let count = waveInGetNumDevs();
        for id in 0..count {
            let mut caps: WaveInCapsW = std::mem::zeroed();
            if waveInGetDevCapsW(
                id as usize,
                &mut caps,
                std::mem::size_of::<WaveInCapsW>() as u32,
            ) == 0
            {
                let len = caps
                    .sz_pname
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(caps.sz_pname.len());
                let raw = String::from_utf16_lossy(&caps.sz_pname[..len]);
                if raw.trim().eq_ignore_ascii_case(target) {
                    return id;
                }
            }
        }
    }
    WAVE_MAPPER
}

pub fn query_default_mic_name() -> Option<String> {
    enumerate_input_mics().into_iter().next()
}

fn reg_open_hklm_ro(subkey: &str) -> Option<isize> {
    let w = wide(subkey);
    let mut h: isize = 0;
    let rc = unsafe { RegOpenKeyExW(HKEY_LOCAL_MACHINE, w.as_ptr(), 0, KEY_READ_64, &mut h) };
    (rc == 0).then_some(h)
}

/// Returns `true` iff at least one Windows Capture (microphone) endpoint GUID is registered
/// under `HKLM\SOFTWARE\EqualizerAPO\Child APOs` (pure read-only HKLM query, zero Admin).
pub fn has_eqapo_capture_hook() -> bool {
    let Some(h_child) = reg_open_hklm_ro(r"SOFTWARE\EqualizerAPO\Child APOs") else {
        return false;
    };
    let mut hooked = false;
    let mut idx = 0u32;
    let mut name_buf = [0u16; 128];
    loop {
        let mut len = name_buf.len() as u32;
        let rc = unsafe {
            RegEnumKeyExW(
                h_child,
                idx,
                name_buf.as_mut_ptr(),
                &mut len,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        if rc != 0 {
            break;
        }
        let guid = String::from_utf16_lossy(&name_buf[..len as usize]);
        let cap_sub =
            format!(r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Capture\{guid}");
        if let Some(h_cap) = reg_open_hklm_ro(&cap_sub) {
            unsafe { RegCloseKey(h_cap) };
            hooked = true;
            break;
        }
        idx += 1;
    }
    unsafe { RegCloseKey(h_child) };
    hooked
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eqapo_capture_hook_probe_is_safe_without_admin() {
        let _ = has_eqapo_capture_hook();
    }
}
