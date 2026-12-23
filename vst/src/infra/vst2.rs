//! Clean-room 64-bit VST 2.4 C-ABI (`AEffect`, `VSTPluginMain`, `main`) compatible with
//! Equalizer APO, OBS Studio, Reaper, and standard Windows x64 VST2 hosts.

use std::ffi::{CStr, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use crate::dsp::{NUM_PARAMS, VstProcessor};
use crate::infra::ipc_store::{VstIpcWatcher, build_default_vst_processor};

pub const K_EFFECT_MAGIC: i32 = 0x5673_7450; // 'VstP'
pub const UNIQUE_ID: i32 = 0x4147_444E; // 'AGDN'
pub const PLUGIN_VERSION: i32 = 1000;
pub const EFF_FLAGS_CAN_REPLACING: i32 = 1 << 4;
pub const K_PLUG_CATEG_EFFECT: isize = 1;

pub const EFF_OPEN: i32 = 0;
pub const EFF_CLOSE: i32 = 1;
pub const EFF_SET_PROGRAM: i32 = 2;
pub const EFF_GET_PROGRAM: i32 = 3;
pub const EFF_SET_PROGRAM_NAME: i32 = 4;
pub const EFF_GET_PROGRAM_NAME: i32 = 5;
pub const EFF_GET_PARAM_LABEL: i32 = 6;
pub const EFF_GET_PARAM_DISPLAY: i32 = 7;
pub const EFF_GET_PARAM_NAME: i32 = 8;
pub const EFF_SET_SAMPLE_RATE: i32 = 10;
pub const EFF_SET_BLOCK_SIZE: i32 = 11;
pub const EFF_MAINS_CHANGED: i32 = 12;
pub const EFF_EDIT_GET_RECT: i32 = 13;
pub const EFF_EDIT_OPEN: i32 = 14;
pub const EFF_EDIT_CLOSE: i32 = 15;
pub const EFF_CAN_BE_AUTOMATED: i32 = 26;
pub const EFF_GET_PROGRAM_NAME_INDEXED: i32 = 29;
pub const EFF_GET_PLUG_CATEGORY: i32 = 35;
pub const EFF_GET_EFFECT_NAME: i32 = 45;
pub const EFF_GET_VENDOR_STRING: i32 = 47;
pub const EFF_GET_PRODUCT_STRING: i32 = 48;
pub const EFF_GET_VENDOR_VERSION: i32 = 49;
pub const EFF_CAN_DO: i32 = 51;
pub const EFF_GET_TAIL_SIZE: i32 = 52;
pub const EFF_GET_VST_VERSION: i32 = 58;
pub const EFF_START_PROCESS: i32 = 71;
pub const EFF_STOP_PROCESS: i32 = 72;
pub const EFF_SET_PROCESS_PRECISION: i32 = 77;

pub type AudioMasterCallback = Option<
    unsafe extern "C" fn(
        effect: *mut AEffect,
        opcode: i32,
        index: i32,
        value: isize,
        ptr: *mut c_void,
        opt: f32,
    ) -> isize,
>;
pub type DispatcherProc = unsafe extern "C" fn(
    effect: *mut AEffect,
    opcode: i32,
    index: i32,
    value: isize,
    ptr: *mut c_void,
    opt: f32,
) -> isize;
pub type ProcessProc = unsafe extern "C" fn(
    effect: *mut AEffect,
    inputs: *const *const f32,
    outputs: *mut *mut f32,
    sample_frames: i32,
);
pub type ProcessDoubleProc = Option<
    unsafe extern "C" fn(
        effect: *mut AEffect,
        inputs: *const *const f64,
        outputs: *mut *mut f64,
        sample_frames: i32,
    ),
>;
pub type SetParameterProc = unsafe extern "C" fn(effect: *mut AEffect, index: i32, value: f32);
pub type GetParameterProc = unsafe extern "C" fn(effect: *mut AEffect, index: i32) -> f32;

#[repr(C)]
pub struct AEffect {
    pub magic: i32,
    pub dispatcher: DispatcherProc,
    pub process: ProcessProc,
    pub set_parameter: SetParameterProc,
    pub get_parameter: GetParameterProc,
    pub num_programs: i32,
    pub num_params: i32,
    pub num_inputs: i32,
    pub num_outputs: i32,
    pub flags: i32,
    pub reserved1: isize,
    pub reserved2: isize,
    pub initial_delay: i32,
    pub real_qualities: i32,
    pub off_qualities: i32,
    pub io_ratio: f32,
    pub object: *mut c_void,
    pub user: *mut c_void,
    pub unique_id: i32,
    pub version: i32,
    pub process_replacing: ProcessProc,
    pub process_double_replacing: ProcessDoubleProc,
    pub future: [u8; 56],
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<AEffect>() == 192);
    assert!(std::mem::offset_of!(AEffect, magic) == 0);
    assert!(std::mem::offset_of!(AEffect, dispatcher) == 8);
    assert!(std::mem::offset_of!(AEffect, num_programs) == 40);
    assert!(std::mem::offset_of!(AEffect, num_inputs) == 48);
    assert!(std::mem::offset_of!(AEffect, flags) == 56);
    assert!(std::mem::offset_of!(AEffect, reserved1) == 64);
    assert!(std::mem::offset_of!(AEffect, initial_delay) == 80);
    assert!(std::mem::offset_of!(AEffect, object) == 96);
    assert!(std::mem::offset_of!(AEffect, unique_id) == 112);
    assert!(std::mem::offset_of!(AEffect, process_replacing) == 120);
};

struct VstSession {
    proc: VstProcessor,
    watcher: VstIpcWatcher,
}

unsafe fn write_cstr(dst: *mut c_void, text: &str, max_bytes: usize) {
    if dst.is_null() || max_bytes == 0 {
        return;
    }
    let bytes = text.as_bytes();
    let copy_len = bytes.len().min(max_bytes - 1);
    let out = dst as *mut u8;
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), out, copy_len);
        *out.add(copy_len) = 0;
    }
}

unsafe fn session_mut<'a>(effect: *mut AEffect) -> Option<&'a mut VstSession> {
    if effect.is_null() {
        return None;
    }
    let obj = unsafe { (*effect).object };
    if obj.is_null() {
        return None;
    }
    Some(unsafe { &mut *(obj as *mut VstSession) })
}

unsafe fn dispatch_meta_opcode(
    session: &mut VstSession,
    opcode: i32,
    index: i32,
    ptr_arg: *mut c_void,
) -> Option<isize> {
    let res = match opcode {
        EFF_GET_PROGRAM_NAME => {
            unsafe {
                write_cstr(
                    ptr_arg,
                    VstProcessor::program_name(session.proc.program()),
                    24,
                )
            };
            1
        }
        EFF_GET_PROGRAM_NAME_INDEXED => {
            if (0..4).contains(&index) {
                unsafe { write_cstr(ptr_arg, VstProcessor::program_name(index as usize), 24) };
                1
            } else {
                0
            }
        }
        EFF_GET_PARAM_LABEL => {
            if index >= 0 {
                unsafe { write_cstr(ptr_arg, VstProcessor::param_label(index as usize), 8) };
            }
            1
        }
        EFF_GET_PARAM_DISPLAY => {
            if index >= 0 {
                let s = session.proc.param_display(index as usize);
                unsafe { write_cstr(ptr_arg, &s, 8) };
            }
            1
        }
        EFF_GET_PARAM_NAME => {
            if index >= 0 {
                unsafe { write_cstr(ptr_arg, VstProcessor::param_name(index as usize), 8) };
            }
            1
        }
        EFF_GET_PLUG_CATEGORY => K_PLUG_CATEG_EFFECT,
        EFF_GET_EFFECT_NAME => {
            unsafe { write_cstr(ptr_arg, "AudioGuard-Win", 32) };
            1
        }
        EFF_GET_VENDOR_STRING => {
            unsafe { write_cstr(ptr_arg, "The Wiii Lab", 64) };
            1
        }
        EFF_GET_PRODUCT_STRING => {
            unsafe { write_cstr(ptr_arg, "AudioGuard-Win Denoiser", 64) };
            1
        }
        EFF_GET_VENDOR_VERSION => PLUGIN_VERSION as isize,
        EFF_CAN_DO => dispatch_can_do(ptr_arg),
        _ => return None,
    };
    Some(res)
}

fn dispatch_can_do(ptr_arg: *mut c_void) -> isize {
    if ptr_arg.is_null() {
        return 0;
    }
    let query = unsafe { CStr::from_ptr(ptr_arg as *const c_char) }.to_bytes();
    if query == b"bypass" || query == b"receiveVstTimeInfo" {
        1
    } else {
        0
    }
}

unsafe fn dispatch_opcode(
    effect: *mut AEffect,
    session: &mut VstSession,
    opcode: i32,
    index: i32,
    value: isize,
    ptr_arg: *mut c_void,
    opt: f32,
) -> isize {
    if let Some(meta) = unsafe { dispatch_meta_opcode(session, opcode, index, ptr_arg) } {
        return meta;
    }
    match opcode {
        EFF_OPEN => {
            let bridge = session.proc.bridge();
            session.watcher.start(bridge);
            1
        }
        EFF_SET_PROGRAM => {
            if value >= 0 {
                session.proc.set_program(value as usize);
            }
            1
        }
        EFF_GET_PROGRAM => session.proc.program() as isize,
        EFF_SET_SAMPLE_RATE => {
            session.proc.set_sample_rate(opt);
            unsafe { (*effect).initial_delay = session.proc.initial_delay_samples() };
            1
        }
        EFF_SET_BLOCK_SIZE => {
            if value > 0 {
                session.proc.set_block_size(value as usize);
                unsafe { (*effect).initial_delay = session.proc.initial_delay_samples() };
            }
            1
        }
        EFF_MAINS_CHANGED => {
            if value == 0 {
                session.proc.reset_streams();
            } else {
                unsafe { (*effect).initial_delay = session.proc.initial_delay_samples() };
            }
            1
        }
        EFF_CAN_BE_AUTOMATED => isize::from((0..NUM_PARAMS as i32).contains(&index)),
        EFF_GET_TAIL_SIZE => session.proc.initial_delay_samples() as isize,
        EFF_GET_VST_VERSION => 2400,
        EFF_START_PROCESS | EFF_STOP_PROCESS => 1,
        EFF_SET_PROCESS_PRECISION => isize::from(value == 0),
        EFF_SET_PROGRAM_NAME | EFF_EDIT_GET_RECT | EFF_EDIT_OPEN | EFF_EDIT_CLOSE => 0,
        _ => 0,
    }
}

unsafe extern "C" fn dispatcher_fn(
    effect: *mut AEffect,
    opcode: i32,
    index: i32,
    value: isize,
    ptr_arg: *mut c_void,
    opt: f32,
) -> isize {
    catch_unwind(AssertUnwindSafe(|| {
        if opcode == EFF_CLOSE {
            if !effect.is_null() {
                unsafe {
                    let obj = (*effect).object;
                    if !obj.is_null() {
                        (*effect).object = ptr::null_mut();
                        let mut bx = Box::from_raw(obj as *mut VstSession);
                        bx.watcher.stop();
                        drop(bx);
                    }
                    drop(Box::from_raw(effect));
                }
            }
            return 1;
        }
        let Some(session) = (unsafe { session_mut(effect) }) else {
            return 0;
        };
        unsafe { dispatch_opcode(effect, session, opcode, index, value, ptr_arg, opt) }
    }))
    .unwrap_or(0)
}

unsafe extern "C" fn set_parameter_fn(effect: *mut AEffect, index: i32, value: f32) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if index >= 0
            && let Some(s) = unsafe { session_mut(effect) }
        {
            s.proc.set_param(index as usize, value);
        }
    }));
}

unsafe extern "C" fn get_parameter_fn(effect: *mut AEffect, index: i32) -> f32 {
    catch_unwind(AssertUnwindSafe(|| {
        if index >= 0
            && let Some(s) = unsafe { session_mut(effect) }
        {
            return s.proc.get_param(index as usize);
        }
        0.0
    }))
    .unwrap_or(0.0)
}

unsafe fn run_process(
    effect: *mut AEffect,
    inputs: *const *const f32,
    outputs: *mut *mut f32,
    sample_frames: i32,
    accumulate: bool,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if sample_frames <= 0 || inputs.is_null() || outputs.is_null() {
            return;
        }
        let Some(s) = (unsafe { session_mut(effect) }) else {
            return;
        };
        let in0 = unsafe { *inputs };
        let out0 = unsafe { *outputs };
        if in0.is_null() || out0.is_null() {
            return;
        }
        let in1 = unsafe { *inputs.add(1) };
        let out1 = unsafe { *outputs.add(1) };
        unsafe {
            s.proc
                .process_raw_ptrs(in0, in1, out0, out1, sample_frames as usize, accumulate)
        };
    }));
}

unsafe extern "C" fn process_replacing_fn(
    effect: *mut AEffect,
    inputs: *const *const f32,
    outputs: *mut *mut f32,
    sample_frames: i32,
) {
    unsafe { run_process(effect, inputs, outputs, sample_frames, false) };
}

unsafe extern "C" fn process_accum_fn(
    effect: *mut AEffect,
    inputs: *const *const f32,
    outputs: *mut *mut f32,
    sample_frames: i32,
) {
    unsafe { run_process(effect, inputs, outputs, sample_frames, true) };
}

fn create_effect() -> *mut AEffect {
    let proc = build_default_vst_processor();
    let delay = proc.initial_delay_samples();
    let session = Box::new(VstSession {
        proc,
        watcher: VstIpcWatcher::default(),
    });
    let eff = Box::new(AEffect {
        magic: K_EFFECT_MAGIC,
        dispatcher: dispatcher_fn,
        process: process_accum_fn,
        set_parameter: set_parameter_fn,
        get_parameter: get_parameter_fn,
        num_programs: 4,
        num_params: NUM_PARAMS as i32,
        num_inputs: 2,
        num_outputs: 2,
        flags: EFF_FLAGS_CAN_REPLACING,
        reserved1: 0,
        reserved2: 0,
        initial_delay: delay,
        real_qualities: 0,
        off_qualities: 0,
        io_ratio: 1.0,
        object: Box::into_raw(session) as *mut c_void,
        user: ptr::null_mut(),
        unique_id: UNIQUE_ID,
        version: PLUGIN_VERSION,
        process_replacing: process_replacing_fn,
        process_double_replacing: None,
        future: [0; 56],
    });
    Box::into_raw(eff)
}

#[unsafe(no_mangle)]
pub extern "C" fn VSTPluginMain(_audio_master: AudioMasterCallback) -> *mut AEffect {
    catch_unwind(create_effect).unwrap_or(ptr::null_mut())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn vst2_exposes_all_four_indexed_program_names() {
        let eff = VSTPluginMain(None);
        assert!(!eff.is_null());
        unsafe {
            assert_eq!((*eff).num_programs, 4);
            let disp = (*eff).dispatcher;
            for (idx, expected) in [
                (0, "Universal (v4.1)"),
                (1, "Speech (DFN3-LL)"),
                (2, "Singing (v6 SST)"),
                (3, "Singing Max (v7)"),
            ] {
                let mut buf = [0u8; 32];
                let ok = disp(
                    eff,
                    EFF_GET_PROGRAM_NAME_INDEXED,
                    idx,
                    0,
                    buf.as_mut_ptr() as *mut c_void,
                    0.0,
                );
                assert_eq!(ok, 1, "preset {idx} must succeed");
                let name = CStr::from_ptr(buf.as_ptr() as *const i8)
                    .to_str()
                    .unwrap_or("");
                assert_eq!(name, expected);
            }
            let mut oob = [0u8; 32];
            assert_eq!(
                disp(
                    eff,
                    EFF_GET_PROGRAM_NAME_INDEXED,
                    4,
                    0,
                    oob.as_mut_ptr() as *mut c_void,
                    0.0
                ),
                0
            );
            disp(eff, EFF_CLOSE, 0, 0, ptr::null_mut(), 0.0);
        }
    }
}
