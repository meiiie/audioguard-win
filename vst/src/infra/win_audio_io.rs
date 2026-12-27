//! Low-level `winmm.dll` 48 kHz mono RAM capture (`WaveInSession`) & playback helpers.

use std::ptr;

use audio_core::{Frame, HOP};

pub const SAMPLE_RATE: u32 = 48_000;
const NUM_BUFS: usize = 16;
const WAVE_FORMAT_PCM: u16 = 1;
const WAVE_MAPPER: u32 = 0xFFFF_FFFF;
pub const WHDR_DONE: u32 = 0x0000_0001;

pub type HWaveIn = *mut std::ffi::c_void;
pub type HWaveOut = *mut std::ffi::c_void;
pub type MmResult = u32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct WaveFormatEx {
    pub w_format_tag: u16,
    pub n_channels: u16,
    pub n_samples_per_sec: u32,
    pub n_avg_bytes_per_sec: u32,
    pub n_block_align: u16,
    pub w_bits_per_sample: u16,
    pub cb_size: u16,
}

#[repr(C)]
pub struct WaveHdr {
    pub lp_data: *mut u8,
    pub dw_buffer_length: u32,
    pub dw_bytes_recorded: u32,
    pub dw_user: usize,
    pub dw_flags: u32,
    pub dw_loops: u32,
    pub lp_next: *mut WaveHdr,
    pub reserved: usize,
}

#[link(name = "winmm")]
unsafe extern "system" {
    fn waveInOpen(
        phwi: *mut HWaveIn,
        u_device_id: u32,
        pwfx: *const WaveFormatEx,
        dw_callback: usize,
        dw_instance: usize,
        fdw_open: u32,
    ) -> MmResult;
    fn waveInPrepareHeader(hwi: HWaveIn, pwh: *mut WaveHdr, cbwh: u32) -> MmResult;
    fn waveInUnprepareHeader(hwi: HWaveIn, pwh: *mut WaveHdr, cbwh: u32) -> MmResult;
    fn waveInAddBuffer(hwi: HWaveIn, pwh: *mut WaveHdr, cbwh: u32) -> MmResult;
    fn waveInStart(hwi: HWaveIn) -> MmResult;
    fn waveInStop(hwi: HWaveIn) -> MmResult;
    fn waveInReset(hwi: HWaveIn) -> MmResult;
    fn waveInClose(hwi: HWaveIn) -> MmResult;

    pub fn waveOutOpen(
        phwo: *mut HWaveOut,
        u_device_id: u32,
        pwfx: *const WaveFormatEx,
        dw_callback: usize,
        dw_instance: usize,
        fdw_open: u32,
    ) -> MmResult;
    pub fn waveOutPrepareHeader(hwo: HWaveOut, pwh: *mut WaveHdr, cbwh: u32) -> MmResult;
    pub fn waveOutUnprepareHeader(hwo: HWaveOut, pwh: *mut WaveHdr, cbwh: u32) -> MmResult;
    pub fn waveOutWrite(hwo: HWaveOut, pwh: *mut WaveHdr, cbwh: u32) -> MmResult;
    pub fn waveOutReset(hwo: HWaveOut) -> MmResult;
    pub fn waveOutClose(hwo: HWaveOut) -> MmResult;
}

pub fn pcm_48k_mono() -> WaveFormatEx {
    WaveFormatEx {
        w_format_tag: WAVE_FORMAT_PCM,
        n_channels: 1,
        n_samples_per_sec: SAMPLE_RATE,
        n_avg_bytes_per_sec: SAMPLE_RATE * 2,
        n_block_align: 2,
        w_bits_per_sample: 16,
        cb_size: 0,
    }
}

pub fn default_wave_out_id() -> u32 {
    WAVE_MAPPER
}

pub struct WaveInSession {
    handle: HWaveIn,
    bufs: Box<[[i16; HOP]; NUM_BUFS]>,
    hdrs: Box<[WaveHdr; NUM_BUFS]>,
    cursor: usize,
}

impl WaveInSession {
    pub fn open(device_id: u32) -> Option<Self> {
        let fmt = pcm_48k_mono();
        let mut handle: HWaveIn = ptr::null_mut();
        let rc = unsafe { waveInOpen(&mut handle, device_id, &fmt, 0, 0, 0) };
        if rc != 0 || handle.is_null() {
            return None;
        }
        let mut bufs = Box::new([[0i16; HOP]; NUM_BUFS]);
        let mut hdrs: Box<[WaveHdr; NUM_BUFS]> = Box::new(unsafe { std::mem::zeroed() });
        let hdr_sz = std::mem::size_of::<WaveHdr>() as u32;
        let buf_bytes = (HOP * 2) as u32;
        for i in 0..NUM_BUFS {
            hdrs[i].lp_data = bufs[i].as_mut_ptr().cast();
            hdrs[i].dw_buffer_length = buf_bytes;
            unsafe {
                if waveInPrepareHeader(handle, &mut hdrs[i], hdr_sz) != 0
                    || waveInAddBuffer(handle, &mut hdrs[i], hdr_sz) != 0
                {
                    let _ = waveInClose(handle);
                    return None;
                }
            }
        }
        if unsafe { waveInStart(handle) } != 0 {
            Self::teardown(handle, &mut hdrs);
            return None;
        }
        Some(Self {
            handle,
            bufs,
            hdrs,
            cursor: 0,
        })
    }

    pub fn poll_hop(&mut self) -> Option<Frame> {
        let idx = self.cursor;
        let flags = unsafe { ptr::read_volatile(&self.hdrs[idx].dw_flags) };
        if (flags & WHDR_DONE) == 0 {
            return None;
        }
        let mut frame = [0.0f32; HOP];
        for (dst, &s) in frame.iter_mut().zip(&self.bufs[idx]) {
            *dst = f32::from(s) * (1.0 / 32768.0);
        }
        unsafe {
            ptr::write_volatile(&mut self.hdrs[idx].dw_flags, flags & !WHDR_DONE);
            let hdr_sz = std::mem::size_of::<WaveHdr>() as u32;
            let _ = waveInAddBuffer(self.handle, &mut self.hdrs[idx], hdr_sz);
        }
        self.cursor = (idx + 1) % NUM_BUFS;
        Some(frame)
    }

    fn teardown(handle: HWaveIn, hdrs: &mut [WaveHdr; NUM_BUFS]) {
        let hdr_sz = std::mem::size_of::<WaveHdr>() as u32;
        unsafe {
            let _ = waveInStop(handle);
            let _ = waveInReset(handle);
            for h in hdrs.iter_mut() {
                let _ = waveInUnprepareHeader(handle, h, hdr_sz);
            }
            let _ = waveInClose(handle);
        }
    }
}

impl Drop for WaveInSession {
    fn drop(&mut self) {
        Self::teardown(self.handle, &mut self.hdrs);
    }
}
