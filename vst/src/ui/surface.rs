//! Shared 32-bit BGRA vector & elevation surface primitives (`#![forbid(unsafe_code)]`).
//!
//! Supports standard alpha blending, premultiplied layered alpha (`UpdateLayeredWindow`),
//! Screen luminous blending (Dark mode), optical ink blending (Light mode), physical
//! elevated pills with ambient drop shadows & top specular bevels, pointer reveal
//! spotlights, and tactile click ripples.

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

    #[inline]
    pub fn blend(&mut self, x: i32, y: i32, c: Rgb, a: f32) {
        if x < 0 || y < 0 || x >= self.w || y >= self.h || a <= 0.002 {
            return;
        }
        let a = a.min(1.0);
        let idx = (y * self.w + x) as usize;
        let dst = self.px[idx];
        let inv = 1.0 - a;
        let r = (((dst >> 16) & 0xFF) as f32) * inv + c.0 as f32 * a;
        let g = (((dst >> 8) & 0xFF) as f32) * inv + c.1 as f32 * a;
        let b = ((dst & 0xFF) as f32) * inv + c.2 as f32 * a;
        self.px[idx] = Rgb(clamp_u8(r), clamp_u8(g), clamp_u8(b)).pack_bgra(0xFF);
    }

    /// Premultiplied RGBA alpha-over for layered per-pixel translucent HUD surfaces.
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
        let sr = (c.0 as f32 / 255.0) * sa;
        let sg = (c.1 as f32 / 255.0) * sa;
        let sb = (c.2 as f32 / 255.0) * sa;
        let inv = 1.0 - sa;
        let oa = (sa + da * inv).clamp(0.0, 1.0);
        let or = (sr + dr * inv).clamp(0.0, 1.0);
        let og = (sg + dg * inv).clamp(0.0, 1.0);
        let ob = (sb + db * inv).clamp(0.0, 1.0);
        self.px[idx] = Rgb(
            clamp_u8(or * 255.0),
            clamp_u8(og * 255.0),
            clamp_u8(ob * 255.0),
        )
        .pack_bgra(clamp_u8(oa * 255.0));
    }

    /// Optical Screen blend (`1 - (1 - dst)*(1 - src*a)`): luminous caustics on Dark canvas.
    #[inline]
    pub fn screen(&mut self, x: i32, y: i32, c: Rgb, a: f32) {
        if x < 0 || y < 0 || x >= self.w || y >= self.h || a <= 0.002 {
            return;
        }
        let a = a.min(1.0);
        let idx = (y * self.w + x) as usize;
        let dst = self.px[idx];
        let dr = ((dst >> 16) & 0xFF) as f32 / 255.0;
        let dg = ((dst >> 8) & 0xFF) as f32 / 255.0;
        let db = (dst & 0xFF) as f32 / 255.0;
        let sr = (c.0 as f32 / 255.0) * a;
        let sg = (c.1 as f32 / 255.0) * a;
        let sb = (c.2 as f32 / 255.0) * a;
        let or = 1.0 - (1.0 - dr) * (1.0 - sr);
        let og = 1.0 - (1.0 - dg) * (1.0 - sg);
        let ob = 1.0 - (1.0 - db) * (1.0 - sb);
        self.px[idx] = Rgb(
            clamp_u8(or * 255.0),
            clamp_u8(og * 255.0),
            clamp_u8(ob * 255.0),
        )
        .pack_bgra(0xFF);
    }

    /// Adaptive blend: Screen bloom on Dark Mode, deep optical translucent ink on Light Mode.
    #[inline]
    pub fn optical_blend(&mut self, x: i32, y: i32, c: Rgb, a: f32, light_factor: f32) {
        if light_factor < 0.5 {
            self.screen(x, y, c, a);
        } else {
            self.blend(x, y, c, (a * 0.84).min(0.95));
        }
    }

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
                    if cov > 0.0 {
                        self.blend(x, y, fc, cov * fa);
                    }
                }
                if let Some((sc, sw, sa)) = stroke {
                    let sd = (d + sw * 0.5).abs() - sw * 0.5;
                    let cov = (0.5 - sd).clamp(0.0, 1.0);
                    if cov > 0.0 {
                        self.blend(x, y, sc, cov * sa);
                    }
                }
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
                    if cov > 0.0 {
                        self.blend_layered(x, y, fc, cov * fa);
                    }
                }
                if let Some((sc, sw, sa)) = stroke {
                    let sd = (d + sw * 0.5).abs() - sw * 0.5;
                    let cov = (0.5 - sd).clamp(0.0, 1.0);
                    if cov > 0.0 {
                        self.blend_layered(x, y, sc, cov * sa);
                    }
                }
            }
        }
    }

    /// Elevated studio card/pill with subtle ambient drop shadow + 1px physical top bevel.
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
            let cy = (r.top + r.bottom) as f32 * 0.5 + 1.8 * scale;
            let hx = ((r.right - r.left) as f32 * 0.5).max(1.0);
            let hy = ((r.bottom - r.top) as f32 * 0.5).max(1.0);
            let rr = rad.min(hx).min(hy);
            let pad = shadow_blur + 2.0 * scale;
            let peak_a = if pal.light_factor > 0.5 { 0.11 } else { 0.28 };
            for y in ((r.top as f32 - pad).floor() as i32).max(0)
                ..=((r.bottom as f32 + pad + 2.5 * scale).ceil() as i32).min(self.h - 1)
            {
                let py = y as f32 + 0.5;
                for x in ((r.left as f32 - pad).floor() as i32).max(0)
                    ..=((r.right as f32 + pad).ceil() as i32).min(self.w - 1)
                {
                    let d = sdf_round_rect(x as f32 + 0.5, py, cx, cy, hx, hy, rr);
                    if d > -1.0 && d < shadow_blur {
                        let u = (1.0 - (d.max(0.0) / shadow_blur)).clamp(0.0, 1.0);
                        self.blend(x, y, pal.shadow_rgb, u * u * peak_a);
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
        let top_a = if pal.light_factor > 0.5 { 0.45 } else { 0.09 };
        let y_top = r.top + (1.0 * scale).round() as i32;
        let inset = (rad * 0.65).ceil() as i32;
        if r.right - r.left > inset * 2 + 4 {
            for x in (r.left + inset)..(r.right - inset) {
                self.blend(x, y_top, pal.specular_edge, top_a);
            }
        }
    }

    /// Subtle Fluent/Linear magnetic pointer reveal spotlight clipped inside `r`.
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
        for y in y0..=y1 {
            let py = y as f32 + 0.5;
            for x in x0..=x1 {
                let px = x as f32 + 0.5;
                let inside = (0.5 - sdf_round_rect(px, py, cx, cy, hx, hy, rr)).clamp(0.0, 1.0);
                if inside <= 0.0 {
                    continue;
                }
                let d = (px - mx).hypot(py - my);
                if d < spot_radius {
                    let u = 1.0 - d / spot_radius;
                    self.blend(x, y, color, u * u * intensity * inside);
                }
            }
        }
    }

    pub fn fill_circle(&mut self, cx: f32, cy: f32, rad: f32, c: Rgb, a: f32) {
        let pad = rad + 1.5;
        for y in ((cy - pad).floor() as i32).max(0)..=((cy + pad).ceil() as i32).min(self.h - 1) {
            let dy = y as f32 + 0.5 - cy;
            for x in ((cx - pad).floor() as i32).max(0)..=((cx + pad).ceil() as i32).min(self.w - 1)
            {
                let dx = x as f32 + 0.5 - cx;
                let cov = (0.5 - ((dx * dx + dy * dy).sqrt() - rad)).clamp(0.0, 1.0);
                if cov > 0.0 {
                    self.blend(x, y, c, cov * a);
                }
            }
        }
    }

    pub fn fill_circle_layered(&mut self, cx: f32, cy: f32, rad: f32, c: Rgb, a: f32) {
        let pad = rad + 1.5;
        for y in ((cy - pad).floor() as i32).max(0)..=((cy + pad).ceil() as i32).min(self.h - 1) {
            let dy = y as f32 + 0.5 - cy;
            for x in ((cx - pad).floor() as i32).max(0)..=((cx + pad).ceil() as i32).min(self.w - 1)
            {
                let dx = x as f32 + 0.5 - cx;
                let cov = (0.5 - ((dx * dx + dy * dy).sqrt() - rad)).clamp(0.0, 1.0);
                if cov > 0.0 {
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
                for x in
                    ((cx - pad).floor() as i32).max(0)..=((cx + pad).ceil() as i32).min(self.w - 1)
                {
                    let dx = x as f32 + 0.5 - cx;
                    let d = ((dx * dx + dy * dy).sqrt() - r).abs();
                    let cov = (stroke - d).clamp(0.0, 1.0);
                    if cov > 0.0 {
                        self.blend(x, y, color, cov * a);
                    }
                }
            }
        }
    }
}
