//! Retained GDI 32-bit DIB backbuffer, ClearType HFONT cache (including tabular monospace
//! for precision audio meters & keycaps), and dynamic Neko Peek status icon generator.

use std::ptr;

use windows_sys::Win32::Foundation::RECT;
use windows_sys::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CLEARTYPE_QUALITY, CLIP_DEFAULT_PRECIS,
    CreateCompatibleBitmap, CreateCompatibleDC, CreateDIBSection, CreateFontW, DEFAULT_CHARSET,
    DEFAULT_PITCH, DIB_RGB_COLORS, DT_CENTER, DT_LEFT, DT_NOPREFIX, DT_RIGHT, DT_SINGLELINE,
    DT_VCENTER, DT_WORDBREAK, DeleteDC, DeleteObject, DrawTextW, FF_DONTCARE, GdiFlush, GetDC,
    HBITMAP, HDC, HFONT, HGDIOBJ, OUT_DEFAULT_PRECIS, ReleaseDC, SelectObject, SetBkMode,
    SetTextColor, TRANSPARENT,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{CreateIconIndirect, HICON, ICONINFO};

use super::win_window::wide;
use crate::ui::brand::{NekoPose, draw_neko_mark};
use crate::ui::color::Rgb;
use crate::ui::deck_view::{TextAlign, TextSink, TextStyle, scale_px};
use crate::ui::surface::{RectI, Surface};

pub fn make_topdown_dib(w: i32, h: i32) -> BITMAPINFO {
    BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: w,
            biHeight: -h,
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB,
            biSizeImage: 0,
            biXPelsPerMeter: 0,
            biYPelsPerMeter: 0,
            biClrUsed: 0,
            biClrImportant: 0,
        },
        bmiColors: [unsafe { std::mem::zeroed() }],
    }
}

/// Persistent 32-bit DIB section + memory DC avoiding per-frame GDI allocations.
pub struct RetainedDib {
    pub dc: HDC,
    pub bmp: HBITMAP,
    old_obj: HGDIOBJ,
    pub bits: *mut u32,
    pub w: i32,
    pub h: i32,
}

impl Default for RetainedDib {
    fn default() -> Self {
        Self {
            dc: ptr::null_mut(),
            bmp: ptr::null_mut(),
            old_obj: ptr::null_mut(),
            bits: ptr::null_mut(),
            w: 0,
            h: 0,
        }
    }
}

impl RetainedDib {
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn ensure(&mut self, target_dc: HDC, w: i32, h: i32) -> bool {
        let (w, h) = (w.max(1), h.max(1));
        if self.w == w && self.h == h && !self.dc.is_null() && !self.bits.is_null() {
            return true;
        }
        self.destroy();
        unsafe {
            let dc = CreateCompatibleDC(target_dc);
            if dc.is_null() {
                return false;
            }
            let bmi = make_topdown_dib(w, h);
            let mut bits: *mut std::ffi::c_void = ptr::null_mut();
            let bmp = CreateDIBSection(
                target_dc,
                &bmi,
                DIB_RGB_COLORS,
                &mut bits,
                ptr::null_mut(),
                0,
            );
            if bmp.is_null() || bits.is_null() {
                DeleteDC(dc);
                return false;
            }
            let old = SelectObject(dc, bmp);
            self.dc = dc;
            self.bmp = bmp;
            self.old_obj = old;
            self.bits = bits as *mut u32;
            self.w = w;
            self.h = h;
            true
        }
    }

    pub fn flush_gdi(&self) {
        unsafe { GdiFlush() };
    }

    pub fn pixels_mut(&mut self) -> Option<&mut [u32]> {
        if self.bits.is_null() || self.w <= 0 || self.h <= 0 {
            return None;
        }
        self.flush_gdi();
        Some(unsafe { std::slice::from_raw_parts_mut(self.bits, (self.w * self.h) as usize) })
    }

    pub fn destroy(&mut self) {
        unsafe {
            if !self.dc.is_null() {
                if !self.old_obj.is_null() {
                    SelectObject(self.dc, self.old_obj);
                }
                if !self.bmp.is_null() {
                    DeleteObject(self.bmp);
                }
                DeleteDC(self.dc);
            }
        }
        self.dc = ptr::null_mut();
        self.bmp = ptr::null_mut();
        self.old_obj = ptr::null_mut();
        self.bits = ptr::null_mut();
        self.w = 0;
        self.h = 0;
    }
}

impl Drop for RetainedDib {
    fn drop(&mut self) {
        self.destroy();
    }
}

/// Pre-created ClearType HFONT set per DPI — zero `CreateFontW` calls during painting.
pub struct FontCache {
    dpi: u32,
    fonts: [HFONT; 8],
}

impl FontCache {
    pub fn new(dpi: u32) -> Self {
        let specs = [
            ("Segoe UI Variable Display", 23, 600), // DisplayLg
            ("Segoe UI Variable Display", 17, 600), // TitleMd
            ("Segoe UI Variable Text", 13, 400),    // Body
            ("Segoe UI Variable Text", 12, 600),    // LabelSm
            ("Segoe UI Variable Text", 13, 600),    // Control
            ("Segoe UI Variable Text", 11, 400),    // Micro
            ("Segoe UI Variable Text", 11, 600),    // MicroBold
            ("Consolas", 10, 700),                  // Mono (tabular audio readouts & keycaps)
        ];
        let mut fonts = [ptr::null_mut(); 8];
        for (i, &(face, pt, weight)) in specs.iter().enumerate() {
            let face_w = wide(face);
            fonts[i] = unsafe {
                CreateFontW(
                    -scale_px(pt, dpi),
                    0,
                    0,
                    0,
                    weight,
                    0,
                    0,
                    0,
                    u32::from(DEFAULT_CHARSET),
                    u32::from(OUT_DEFAULT_PRECIS),
                    u32::from(CLIP_DEFAULT_PRECIS),
                    u32::from(CLEARTYPE_QUALITY),
                    u32::from(DEFAULT_PITCH | FF_DONTCARE),
                    face_w.as_ptr(),
                )
            };
        }
        Self { dpi, fonts }
    }

    pub fn ensure_dpi(&mut self, dpi: u32) {
        if self.dpi != dpi {
            *self = Self::new(dpi);
        }
    }

    pub fn get(&self, style: TextStyle) -> HFONT {
        match style {
            TextStyle::DisplayLg => self.fonts[0],
            TextStyle::TitleMd => self.fonts[1],
            TextStyle::Body => self.fonts[2],
            TextStyle::LabelSm => self.fonts[3],
            TextStyle::Control => self.fonts[4],
            TextStyle::Micro => self.fonts[5],
            TextStyle::MicroBold => self.fonts[6],
            TextStyle::Mono => self.fonts[7],
        }
    }
}

impl Drop for FontCache {
    fn drop(&mut self) {
        for f in &mut self.fonts {
            if !f.is_null() {
                unsafe { DeleteObject(*f) };
                *f = ptr::null_mut();
            }
        }
    }
}

pub struct GdiTextSink<'a> {
    pub hdc: HDC,
    pub fonts: &'a FontCache,
}

impl<'a> TextSink for GdiTextSink<'a> {
    fn draw_text(
        &mut self,
        text: &str,
        rect: RectI,
        style: TextStyle,
        color: Rgb,
        align: TextAlign,
        wrap: bool,
    ) {
        draw_with_hfont(
            self.hdc,
            text,
            rect,
            self.fonts.get(style),
            color,
            align,
            wrap,
        );
    }
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn draw_with_hfont(
    hdc: HDC,
    text: &str,
    rect: RectI,
    font: HFONT,
    color: Rgb,
    align: TextAlign,
    wrap: bool,
) {
    let txt_w = wide(text);
    let mut rc = RECT {
        left: rect.left,
        top: rect.top,
        right: rect.right,
        bottom: rect.bottom,
    };
    let mut flags = DT_NOPREFIX
        | match align {
            TextAlign::Left => DT_LEFT,
            TextAlign::Center => DT_CENTER,
            TextAlign::Right => DT_RIGHT,
        };
    flags |= if wrap {
        DT_WORDBREAK
    } else {
        DT_SINGLELINE | DT_VCENTER
    };
    unsafe {
        let old = SelectObject(hdc, font);
        SetTextColor(hdc, color.to_colorref());
        SetBkMode(hdc, TRANSPARENT as i32);
        DrawTextW(
            hdc,
            txt_w.as_ptr(),
            (txt_w.len() - 1) as i32,
            &mut rc,
            flags,
        );
        SelectObject(hdc, old);
    }
}

/// Renders a crisp 32x32 The Wiii Lab Neko Peek icon framed by a state-colored acoustic ring.
pub fn create_status_icon(ring_col: Rgb) -> HICON {
    let sz = 32i32;
    let mut px = vec![0u32; (sz * sz) as usize];
    for y in 0..sz {
        for x in 0..sz {
            let nx = (x as f32 + 0.5 - 16.0) / 14.5;
            let ny = (y as f32 + 0.5 - 16.0) / 14.5;
            let sq = (nx.abs().powi(4) + ny.abs().powi(4)).powf(0.25);
            let cov = ((1.0 - sq) * 14.5 + 0.5).clamp(0.0, 1.0);
            if cov > 0.01 {
                let base = if (sq - 0.91).abs() < 0.095 {
                    Rgb(36, 36, 36).lerp_srgb(ring_col, 0.85)
                } else {
                    Rgb(36, 36, 36)
                };
                px[(y * sz + x) as usize] = base.pack_bgra((cov * 255.0).round() as u8);
            }
        }
    }
    let mut tmp = vec![Rgb(36, 36, 36).pack_bgra(0xFF); (sz * sz) as usize];
    {
        let mut s = Surface {
            w: sz,
            h: sz,
            px: &mut tmp,
        };
        draw_neko_mark(&mut s, 16.0, 16.0, 23.0, true, NekoPose::Peek, 0.0, 1.0);
    }
    for i in 0..px.len() {
        let a = px[i] >> 24;
        if a > 0 && tmp[i] != Rgb(36, 36, 36).pack_bgra(0xFF) {
            px[i] = (tmp[i] & 0x00FF_FFFF) | (a << 24);
        }
    }
    unsafe {
        let hdc = GetDC(ptr::null_mut());
        let bmi = make_topdown_dib(sz, sz);
        let mut bits: *mut std::ffi::c_void = ptr::null_mut();
        let hbm = CreateDIBSection(hdc, &bmi, DIB_RGB_COLORS, &mut bits, ptr::null_mut(), 0);
        if !bits.is_null() {
            ptr::copy_nonoverlapping(px.as_ptr(), bits as *mut u32, px.len());
        }
        let hmask = CreateCompatibleBitmap(hdc, sz, sz);
        let ii = ICONINFO {
            fIcon: 1,
            xHotspot: 0,
            yHotspot: 0,
            hbmMask: hmask,
            hbmColor: hbm,
        };
        let icon = CreateIconIndirect(&ii);
        DeleteObject(hbm);
        DeleteObject(hmask);
        ReleaseDC(ptr::null_mut(), hdc);
        icon
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_dib_ensure_resize_and_destroy_do_not_recurse() {
        let mut dib = RetainedDib::default();
        dib.destroy();
        let hdc = unsafe { GetDC(ptr::null_mut()) };
        assert!(dib.ensure(hdc, 64, 48));
        assert_eq!(dib.pixels_mut().as_deref().map(<[u32]>::len), Some(64 * 48));
        assert!(dib.ensure(hdc, 96, 72));
        assert_eq!(dib.pixels_mut().as_deref().map(<[u32]>::len), Some(96 * 72));
        dib.destroy();
        unsafe { ReleaseDC(ptr::null_mut(), hdc) };
    }
}
