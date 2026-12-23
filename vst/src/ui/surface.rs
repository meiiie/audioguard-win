//! Atomic-pixel 32-bit BGRA surface renderer (`#![forbid(unsafe_code)]`).
//!
//! Features:
//! - Exact linear-light gamma-2.2 LUT compositing (`blend_linear`) eliminating sRGB dark edge fringes.
//! - Ordered 4x4 Bayer sub-pixel dithering eliminating 8-bit shadow & gradient banding.
//! - Fast-path interior scanline fill (`slice::fill` -> AVX2) skipping SDF math on flat opaque interiors.
//! - Two-layer optical studio elevation shadows (tight AO contact shadow + soft key-light shadow).

use std::sync::OnceLock;

use super::color::{Palette, Rgb};
use super::physics::RipplePool;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RectI {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl RectI {
    pub const fn new(left: i32, top: i32, right: i32, bottom: i32) -> Self {
        Self {
            left,
            top,
            right,
            bottom,
        }
    }

    pub const fn width(self) -> i32 {
        self.right - self.left
    }

    pub const fn height(self) -> i32 {
        self.bottom - self.top
    }

    pub const fn contains(self, x: i32, y: i32) -> bool {
        x >= self.left && x <= self.right && y >= self.top && y <= self.bottom
    }
}

struct GammaLuts {
    to_lin: [u16; 256],  // 0..=4095 linear light
    to_srgb: [u8; 4096], // 0..=255 encoded sRGB
}

static GAMMA: OnceLock<GammaLuts> = OnceLock::new();

#[inline]
fn gamma() -> &'static GammaLuts {
    GAMMA.get_or_init(|| {
        let mut to_lin = [0u16; 256];
        for (i, slot) in to_lin.iter_mut().enumerate() {
            let s = i as f32 / 255.0;
            let lin = if s <= 0.040_45 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            };
            *slot = (lin.clamp(0.0, 1.0) * 4095.0).round() as u16;
        }
        let mut to_srgb = [0u8; 4096];
        for (i, slot) in to_srgb.iter_mut().enumerate() {
            let lin = i as f32 / 4095.0;
            let s = if lin <= 0.003_130_8 {
                12.92 * lin
            } else {
                1.055 * lin.powf(1.0 / 2.4) - 0.055
            };
            *slot = (s.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        GammaLuts { to_lin, to_srgb }
    })
}

/// 4x4 ordered Bayer dithering offset in `[-0.5, +0.5)` LSB to eliminate 8-bit gradient banding.
#[inline]
pub fn bayer_dither(x: i32, y: i32) -> f32 {
    const M: [u8; 16] = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
    let idx = (((y & 3) << 2) | (x & 3)) as usize;
    (M[idx] as f32 + 0.5) * (1.0 / 16.0) - 0.5
}

#[inline]
fn clamp_u8(v: f32) -> u8 {
    v.clamp(0.0, 255.0) as u8
}

#[inline]
pub fn sdf_round_rect(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, r: f32) -> f32 {
    let qx = (px - cx).abs() - (hx - r);
    let qy = (py - cy).abs() - (hy - r);
    let ox = qx.max(0.0);
    let oy = qy.max(0.0);
    (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - r
}

pub struct Surface<'a> {
    pub w: i32,
    pub h: i32,
    pub px: &'a mut [u32],
}

impl<'a> Surface<'a> {
    pub fn clear(&mut self, c: Rgb, a: u8) {
        self.px.fill(c.pack_bgra(a));
    }

    /// Physical linear-light gamma-2.2 alpha blend (zero dark fringing on anti-aliased edges).
    #[inline]
    pub fn blend_linear(&mut self, x: i32, y: i32, c: Rgb, a: f32) {
        if x < 0 || y < 0 || x >= self.w || y >= self.h || a <= 0.002 {
            return;
        }
        if a >= 0.998 {
            self.px[(y * self.w + x) as usize] = c.pack_bgra(0xFF);
            return;
        }
        let lut = gamma();
        let idx = (y * self.w + x) as usize;
        let dst = self.px[idx];
        let dr = lut.to_lin[((dst >> 16) & 0xFF) as usize] as f32;
        let dg = lut.to_lin[((dst >> 8) & 0xFF) as usize] as f32;
        let db = lut.to_lin[(dst & 0xFF) as usize] as f32;
        let sr = lut.to_lin[c.0 as usize] as f32;
        let sg = lut.to_lin[c.1 as usize] as f32;
        let sb = lut.to_lin[c.2 as usize] as f32;
        let inv = 1.0 - a;
        let or = (dr * inv + sr * a).round().clamp(0.0, 4095.0) as usize;
        let og = (dg * inv + sg * a).round().clamp(0.0, 4095.0) as usize;
        let ob = (db * inv + sb * a).round().clamp(0.0, 4095.0) as usize;
        self.px[idx] = Rgb(lut.to_srgb[or], lut.to_srgb[og], lut.to_srgb[ob]).pack_bgra(0xFF);
    }

    /// Fast sRGB alpha blend with subtle Bayer sub-pixel dithering for smooth shadows & ribbons.
    #[inline]
    pub fn blend(&mut self, x: i32, y: i32, c: Rgb, a: f32) {
        if x < 0 || y < 0 || x >= self.w || y >= self.h || a <= 0.002 {
            return;
        }
        if a >= 0.998 {
            self.px[(y * self.w + x) as usize] = c.pack_bgra(0xFF);
            return;
        }
        let idx = (y * self.w + x) as usize;
        let dst = self.px[idx];
        let inv = 1.0 - a;
        let d = bayer_dither(x, y);
        let r = (((dst >> 16) & 0xFF) as f32) * inv + c.0 as f32 * a + d;
        let g = (((dst >> 8) & 0xFF) as f32) * inv + c.1 as f32 * a + d;
        let b = ((dst & 0xFF) as f32) * inv + c.2 as f32 * a + d;
        self.px[idx] = Rgb(clamp_u8(r), clamp_u8(g), clamp_u8(b)).pack_bgra(0xFF);
    }

    #[inline]
    pub fn blend_layered(&mut self, x: i32, y: i32, c: Rgb, a: f32) {
        if x < 0 || y < 0 || x >= self.w || y >= self.h || a <= 0.002 {
            return;
        }
        let sa = a.min(1.0);
        let idx = (y * self.w + x) as usize;
        let dst = self.px[idx];
        let da = ((dst >> 24) & 0xFF) as f32 / 255.0;
        let dr = ((dst >> 16) & 0xFF) as f32 / 255.0;
        let dg = ((dst >> 8) & 0xFF) as f32 / 255.0;
        let db = (dst & 0xFF) as f32 / 255.0;
        let inv = 1.0 - sa;
        let oa = (sa + da * inv).clamp(0.0, 1.0);
        let or = ((c.0 as f32 / 255.0) * sa + dr * inv).clamp(0.0, 1.0);
        let og = ((c.1 as f32 / 255.0) * sa + dg * inv).clamp(0.0, 1.0);
        let ob = ((c.2 as f32 / 255.0) * sa + db * inv).clamp(0.0, 1.0);
        self.px[idx] = Rgb(
            clamp_u8(or * 255.0),
            clamp_u8(og * 255.0),
            clamp_u8(ob * 255.0),
        )
        .pack_bgra(clamp_u8(oa * 255.0));
    }

    #[inline]
    pub fn screen(&mut self, x: i32, y: i32, c: Rgb, a: f32) {
        if x < 0 || y < 0 || x >= self.w || y >= self.h || a <= 0.002 {
            return;
        }
        let a = a.min(1.0);
        let idx = (y * self.w + x) as usize;
        let dst = self.px[idx];
        let dr = ((dst >> 16) & 0xFF) as f32 * (1.0 / 255.0);
        let dg = ((dst >> 8) & 0xFF) as f32 * (1.0 / 255.0);
        let db = (dst & 0xFF) as f32 * (1.0 / 255.0);
        let d = bayer_dither(x, y);
        let or = (1.0 - (1.0 - dr) * (1.0 - c.0 as f32 * (1.0 / 255.0) * a)) * 255.0 + d;
        let og = (1.0 - (1.0 - dg) * (1.0 - c.1 as f32 * (1.0 / 255.0) * a)) * 255.0 + d;
        let ob = (1.0 - (1.0 - db) * (1.0 - c.2 as f32 * (1.0 / 255.0) * a)) * 255.0 + d;
        self.px[idx] = Rgb(clamp_u8(or), clamp_u8(og), clamp_u8(ob)).pack_bgra(0xFF);
    }

    #[inline]
    pub fn optical_blend(&mut self, x: i32, y: i32, c: Rgb, a: f32, light_factor: f32) {
        if light_factor < 0.5 {
            self.screen(x, y, c, a);
        } else {
            self.blend(x, y, c, (a * 0.84).min(0.95));
        }
    }

    /// Rounded rectangle with fast-path AVX2 interior scanline fill + linear-light AA corners.
    pub fn round_rect(
        &mut self,
        r: RectI,
        rad: f32,
        fill: Option<(Rgb, f32)>,
        stroke: Option<(Rgb, f32, f32)>,
    ) {
        let cx = (r.left + r.right) as f32 * 0.5;
        let cy = (r.top + r.bottom) as f32 * 0.5;
        let hx = ((r.right - r.left) as f32 * 0.5).max(1.0);
        let hy = ((r.bottom - r.top) as f32 * 0.5).max(1.0);
        let rad = rad.min(hx).min(hy);
        let pad = stroke.map_or(1.5, |(_, w, _)| w + 1.5);
        let y0 = ((r.top as f32 - pad).floor() as i32).max(0);
        let y1 = ((r.bottom as f32 + pad).ceil() as i32).min(self.h - 1);
        let x0 = ((r.left as f32 - pad).floor() as i32).max(0);
        let x1 = ((r.right as f32 + pad).ceil() as i32).min(self.w - 1);

        // Interior safe horizontal span where SDF is strictly deep inside the flat rectangle.
        // Between `r.left + rad + 2` and `r.right - rad - 2`, corners never intrude so every row
        // strictly inside `[r.top + stroke_m, r.bottom - stroke_m]` is 100% opaque flat fill.
        let stroke_m = (stroke.map_or(0.0, |(_, sw, _)| sw) + 1.5).ceil() as i32;
        let rad_m = (rad.max(stroke.map_or(0.0, |(_, sw, _)| sw)) + 2.0).ceil() as i32;
        let inner_y0 = r.top + stroke_m;
        let inner_y1 = r.bottom - stroke_m;
        let inner_x0 = (r.left + rad_m).max(x0);
        let inner_x1 = (r.right - rad_m).min(x1);
        let fast_opaque_fill = fill.and_then(|(fc, fa)| (fa >= 0.998).then(|| fc.pack_bgra(0xFF)));

        for y in y0..=y1 {
            let py = y as f32 + 0.5;
            let row_mid = y >= inner_y0 && y <= inner_y1 && inner_x0 < inner_x1;
            if row_mid {
                for x in x0..inner_x0 {
                    self.round_rect_px(x, y, py, cx, cy, hx, hy, rad, fill, stroke);
                }
                if let Some(packed) = fast_opaque_fill {
                    let row_start = (y * self.w) as usize;
                    self.px[row_start + inner_x0 as usize..row_start + inner_x1 as usize]
                        .fill(packed);
                } else if let Some((fc, fa)) = fill {
                    for x in inner_x0..inner_x1 {
                        self.blend(x, y, fc, fa);
                    }
                }
                for x in inner_x1..=x1 {
                    self.round_rect_px(x, y, py, cx, cy, hx, hy, rad, fill, stroke);
                }
            } else {
                for x in x0..=x1 {
                    self.round_rect_px(x, y, py, cx, cy, hx, hy, rad, fill, stroke);
                }
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn round_rect_px(
        &mut self,
        x: i32,
        y: i32,
        py: f32,
        cx: f32,
        cy: f32,
        hx: f32,
        hy: f32,
        rad: f32,
        fill: Option<(Rgb, f32)>,
        stroke: Option<(Rgb, f32, f32)>,
    ) {
        let d = sdf_round_rect(x as f32 + 0.5, py, cx, cy, hx, hy, rad);
        if let Some((fc, fa)) = fill {
            let cov = (0.5 - d).clamp(0.0, 1.0);
            if cov > 0.002 {
                if cov >= 0.998 && fa >= 0.998 {
                    self.px[(y * self.w + x) as usize] = fc.pack_bgra(0xFF);
                } else {
                    self.blend_linear(x, y, fc, cov * fa);
                }
            }
        }
        if let Some((sc, sw, sa)) = stroke {
            let sd = (d + sw * 0.5).abs() - sw * 0.5;
            let cov = (0.5 - sd).clamp(0.0, 1.0);
            if cov > 0.002 {
                self.blend_linear(x, y, sc, cov * sa);
            }
        }
    }

    pub fn round_rect_layered(
        &mut self,
        r: RectI,
        rad: f32,
        fill: Option<(Rgb, f32)>,
        stroke: Option<(Rgb, f32, f32)>,
    ) {
        let cx = (r.left + r.right) as f32 * 0.5;
        let cy = (r.top + r.bottom) as f32 * 0.5;
        let hx = ((r.right - r.left) as f32 * 0.5).max(1.0);
        let hy = ((r.bottom - r.top) as f32 * 0.5).max(1.0);
        let rad = rad.min(hx).min(hy);
        let pad = stroke.map_or(1.5, |(_, w, _)| w + 1.5);
        for y in ((r.top as f32 - pad).floor() as i32).max(0)
            ..=((r.bottom as f32 + pad).ceil() as i32).min(self.h - 1)
        {
            let py = y as f32 + 0.5;
            for x in ((r.left as f32 - pad).floor() as i32).max(0)
                ..=((r.right as f32 + pad).ceil() as i32).min(self.w - 1)
            {
                let d = sdf_round_rect(x as f32 + 0.5, py, cx, cy, hx, hy, rad);
                if let Some((fc, fa)) = fill {
                    let cov = (0.5 - d).clamp(0.0, 1.0);
                    if cov > 0.002 {
                        self.blend_layered(x, y, fc, cov * fa);
                    }
                }
                if let Some((sc, sw, sa)) = stroke {
                    let sd = (d + sw * 0.5).abs() - sw * 0.5;
                    let cov = (0.5 - sd).clamp(0.0, 1.0);
                    if cov > 0.002 {
                        self.blend_layered(x, y, sc, cov * sa);
                    }
                }
            }
        }
    }

    /// Physical two-layer optical studio shadow (AO contact + soft key-light) skipping opaque interior.
    #[allow(clippy::too_many_arguments)]
    pub fn elevated_pill(
        &mut self,
        r: RectI,
        rad: f32,
        fill: Rgb,
        border: Option<(Rgb, f32)>,
        pal: &Palette,
        shadow_blur: f32,
        scale: f32,
    ) {
        if shadow_blur > 0.5 {
            let cx = (r.left + r.right) as f32 * 0.5;
            let cy = (r.top + r.bottom) as f32 * 0.5 + 2.0 * scale;
            let hx = ((r.right - r.left) as f32 * 0.5).max(1.0);
            let hy = ((r.bottom - r.top) as f32 * 0.5).max(1.0);
            let rr = rad.min(hx).min(hy);
            let pad = shadow_blur + 1.5 * scale;
            let y0 = ((r.top as f32 - pad * 0.5).floor() as i32).max(0);
            let y1 = ((r.bottom as f32 + pad + 2.5 * scale).ceil() as i32).min(self.h - 1);
            let x0 = ((r.left as f32 - pad).floor() as i32).max(0);
            let x1 = ((r.right as f32 + pad).ceil() as i32).min(self.w - 1);
            let skip_xm = (rr + 2.0).ceil() as i32;
            let skip_x0 = (r.left + skip_xm).max(x0);
            let skip_x1 = (r.right - skip_xm).min(x1);
            let skip_y0 = r.top + 2;
            let skip_y1 = r.bottom - 2;
            let (ao_a, key_a) = if pal.light_factor > 0.5 {
                (0.075, 0.068)
            } else {
                (0.24, 0.18)
            };
            let ao_r = (shadow_blur * 0.36).max(2.5 * scale);
            let inv_ao = 1.0 / ao_r;
            let inv_key = 1.0 / shadow_blur;

            for y in y0..=y1 {
                let py = y as f32 + 0.5;
                let can_skip = y >= skip_y0 && y <= skip_y1 && skip_x0 < skip_x1;
                let mut draw_x = |x: i32| {
                    let d = sdf_round_rect(x as f32 + 0.5, py, cx, cy, hx, hy, rr);
                    if d > -0.5 && d < shadow_blur {
                        let dm = d.max(0.0);
                        let uk = (1.0 - dm * inv_key).max(0.0);
                        let ua = (1.0 - dm * inv_ao).max(0.0);
                        let a = uk * uk * key_a + ua * ua * ao_a;
                        if a > 0.002 {
                            self.blend(x, y, pal.shadow_rgb, a);
                        }
                    }
                };
                if can_skip {
                    for x in x0..skip_x0 {
                        draw_x(x);
                    }
                    for x in skip_x1..=x1 {
                        draw_x(x);
                    }
                } else {
                    for x in x0..=x1 {
                        draw_x(x);
                    }
                }
            }
        }
        self.round_rect(
            r,
            rad,
            Some((fill, 1.0)),
            border.map(|(bc, ba)| (bc, 1.0 * scale, ba)),
        );
        let top_a = if pal.light_factor > 0.5 { 0.48 } else { 0.10 };
        let y_top = r.top + (1.0 * scale).round() as i32;
        let inset = (rad * 0.65).ceil() as i32;
        if r.right - r.left > inset * 2 + 4 {
            for x in (r.left + inset)..(r.right - inset) {
                self.blend(x, y_top, pal.specular_edge, top_a);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pointer_spotlight(
        &mut self,
        r: RectI,
        rad: f32,
        mx: f32,
        my: f32,
        spot_radius: f32,
        color: Rgb,
        intensity: f32,
    ) {
        if intensity <= 0.002 || spot_radius <= 2.0 {
            return;
        }
        let cx = (r.left + r.right) as f32 * 0.5;
        let cy = (r.top + r.bottom) as f32 * 0.5;
        let hx = ((r.right - r.left) as f32 * 0.5).max(1.0);
        let hy = ((r.bottom - r.top) as f32 * 0.5).max(1.0);
        let rr = rad.min(hx).min(hy);
        let x0 = ((mx - spot_radius).floor() as i32).max(r.left).max(0);
        let x1 = ((mx + spot_radius).ceil() as i32)
            .min(r.right)
            .min(self.w - 1);
        let y0 = ((my - spot_radius).floor() as i32).max(r.top).max(0);
        let y1 = ((my + spot_radius).ceil() as i32)
            .min(r.bottom)
            .min(self.h - 1);
        let inv_r = 1.0 / spot_radius;
        for y in y0..=y1 {
            let py = y as f32 + 0.5;
            let dy = py - my;
            for x in x0..=x1 {
                let px = x as f32 + 0.5;
                let d = (px - mx).hypot(dy);
                if d >= spot_radius {
                    continue;
                }
                let inside = (0.5 - sdf_round_rect(px, py, cx, cy, hx, hy, rr)).clamp(0.0, 1.0);
                if inside > 0.002 {
                    let u = 1.0 - d * inv_r;
                    self.blend(x, y, color, u * u * intensity * inside);
                }
            }
        }
    }

    pub fn fill_circle(&mut self, cx: f32, cy: f32, rad: f32, c: Rgb, a: f32) {
        let pad = rad + 1.5;
        for y in ((cy - pad).floor() as i32).max(0)..=((cy + pad).ceil() as i32).min(self.h - 1) {
            let dy = y as f32 + 0.5 - cy;
            let dy2 = dy * dy;
            for x in ((cx - pad).floor() as i32).max(0)..=((cx + pad).ceil() as i32).min(self.w - 1)
            {
                let dx = x as f32 + 0.5 - cx;
                let cov = (0.5 - ((dx * dx + dy2).sqrt() - rad)).clamp(0.0, 1.0);
                if cov > 0.002 {
                    self.blend_linear(x, y, c, cov * a);
                }
            }
        }
    }

    pub fn fill_circle_layered(&mut self, cx: f32, cy: f32, rad: f32, c: Rgb, a: f32) {
        let pad = rad + 1.5;
        for y in ((cy - pad).floor() as i32).max(0)..=((cy + pad).ceil() as i32).min(self.h - 1) {
            let dy = y as f32 + 0.5 - cy;
            let dy2 = dy * dy;
            for x in ((cx - pad).floor() as i32).max(0)..=((cx + pad).ceil() as i32).min(self.w - 1)
            {
                let dx = x as f32 + 0.5 - cx;
                let cov = (0.5 - ((dx * dx + dy2).sqrt() - rad)).clamp(0.0, 1.0);
                if cov > 0.002 {
                    self.blend_layered(x, y, c, cov * a);
                }
            }
        }
    }

    pub fn draw_ripples(&mut self, pool: &RipplePool, scale: f32, color: Rgb) {
        for rip in pool.active() {
            let cx = rip.x * scale;
            let cy = rip.y * scale;
            let r = (4.0 + rip.progress() * rip.max_radius) * scale;
            let a = rip.alpha() * 0.28;
            let stroke = 1.4 * scale;
            let pad = r + stroke + 2.0;
            for y in ((cy - pad).floor() as i32).max(0)..=((cy + pad).ceil() as i32).min(self.h - 1)
            {
                let dy = y as f32 + 0.5 - cy;
                let dy2 = dy * dy;
                for x in
                    ((cx - pad).floor() as i32).max(0)..=((cx + pad).ceil() as i32).min(self.w - 1)
                {
                    let dx = x as f32 + 0.5 - cx;
                    let d = ((dx * dx + dy2).sqrt() - r).abs();
                    let cov = (stroke - d).clamp(0.0, 1.0);
                    if cov > 0.002 {
                        self.blend_linear(x, y, color, cov * a);
                    }
                }
            }
        }
    }
}
