//! Win32 global hotkey registration, `HKCU\Run` autostart registry sync, and `prefs.ini` I/O.

use std::fs;
use std::path::Path;

use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    MOD_NOREPEAT, RegisterHotKey, UnregisterHotKey,
};

use super::win_window::wide;
use crate::domain::{AppPrefs, HotkeySlot, Lang, ThemePref};

#[link(name = "advapi32")]
unsafe extern "system" {
    fn RegOpenKeyExW(
        hkey: isize,
        subkey: *const u16,
        options: u32,
        sam: u32,
        result: *mut isize,
    ) -> i32;
    fn RegSetValueExW(
        hkey: isize,
        value_name: *const u16,
        reserved: u32,
        dw_type: u32,
        data: *const u8,
        cb_data: u32,
    ) -> i32;
    fn RegDeleteValueW(hkey: isize, value_name: *const u16) -> i32;
    fn RegCloseKey(hkey: isize) -> i32;
}

const HKEY_CURRENT_USER: isize = 0x8000_0001u32 as isize;
const KEY_SET_VALUE: u32 = 0x0002;
const REG_SZ: u32 = 1;

pub fn load_app_prefs(app_dir: &Path) -> AppPrefs {
    fs::read_to_string(app_dir.join("prefs.ini"))
        .map(|s| AppPrefs::decode_ini(&s))
        .unwrap_or_default()
}

pub fn save_app_prefs(app_dir: &Path, prefs: &AppPrefs, lang: Lang, theme: ThemePref) {
    let _ = fs::create_dir_all(app_dir);
    let _ = fs::write(app_dir.join("prefs.ini"), prefs.encode_ini(lang, theme));
}

pub fn load_prefs(app_dir: &Path) -> (Option<Lang>, Option<ThemePref>) {
    let p = load_app_prefs(app_dir);
    (p.lang, p.theme)
}

pub fn save_prefs(app_dir: &Path, lang: Lang, theme: ThemePref) {
    let p = load_app_prefs(app_dir);
    save_app_prefs(app_dir, &p, lang, theme);
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn unregister_deck_hotkeys(hwnd: HWND, base_id: i32) {
    if hwnd.is_null() {
        return;
    }
    for slot in HotkeySlot::ALL {
        unsafe { UnregisterHotKey(hwnd, base_id + slot.index() as i32) };
    }
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn register_deck_hotkeys(hwnd: HWND, base_id: i32, prefs: &AppPrefs) {
    if hwnd.is_null() {
        return;
    }
    unregister_deck_hotkeys(hwnd, base_id);
    for slot in HotkeySlot::ALL {
        let spec = prefs.hotkey(slot);
        unsafe {
            RegisterHotKey(
                hwnd,
                base_id + slot.index() as i32,
                spec.mods | MOD_NOREPEAT,
                spec.vk,
            );
        }
    }
}

/// Synchronizes `HKCU\Software\Microsoft\Windows\CurrentVersion\Run\AudioGuardMicDeck`.
pub fn sync_windows_autostart(enabled: bool) {
    let sub = wide(r"Software\Microsoft\Windows\CurrentVersion\Run");
    let mut hkey: isize = 0;
    let rc = unsafe { RegOpenKeyExW(HKEY_CURRENT_USER, sub.as_ptr(), 0, KEY_SET_VALUE, &mut hkey) };
    if rc != 0 {
        return;
    }
    let val_name = wide("AudioGuardMicDeck");
    if enabled {
        if let Ok(exe) = std::env::current_exe() {
            let cmd = format!("\"{}\" --minimized", exe.display());
            let wcmd = wide(&cmd);
            let bytes = (wcmd.len() * 2) as u32;
            unsafe {
                RegSetValueExW(
                    hkey,
                    val_name.as_ptr(),
                    0,
                    REG_SZ,
                    wcmd.as_ptr().cast(),
                    bytes,
                );
            }
        }
    } else {
        unsafe { RegDeleteValueW(hkey, val_name.as_ptr()) };
    }
    unsafe { RegCloseKey(hkey) };
}
