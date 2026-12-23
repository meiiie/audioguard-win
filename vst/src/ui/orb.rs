//! Zero-allocation O(1)-per-pixel Liquid Glass Acoustic Shield Medallion with exact
//! analytical polar harmonic SDF rings framing The Wiii Lab's canonical Neko Peek.

#![forbid(unsafe_code)]

use super::brand::{NekoPose, draw_neko_mark};
use super::color::{Palette, Rgb};
use super::surface::Surface;
use super::svg::{self, Icon};

#[inline]
fn hash2(ix: i32, iy: i32) -> f32 {
    let mut n = (ix.wrapping_mul(374_761_393)).wrapping_add(iy.wrapping_mul(668_265_263));
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    ((n ^ (n >> 16)) as u32 & 0x00FF_FFFF) as f32 * (1.0 / 16_777_215.0)
}

#[inline]
fn noise2(x: f32, y: f32) -> f32 {
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - ix as f32, y - iy as f32);
    let (ux, uy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let (a, b) = (hash2(ix, iy), hash2(ix + 1, iy));
    let (c, d) = (hash2(ix, iy + 1), hash2(ix + 1, iy + 1));
    (a + (b - a) * ux) + ((c - a) + (a - b - c + d) * ux) * uy
}

#[inline]
fn fluid_noise2(x: f32, y: f32) -> f32 {
    0.72 * noise2(x, y) + 0.28 * noise2(x * 1.95 + 11.7, y * 1.95 - 7.3)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrbMood {
    Acoustic,
    Success,
    Paused,
    Error,
}

#[derive(Debug, Clone, Copy)]
pub enum OrbCenter {
    None,
    Icon(Icon),
    Neko { pose: NekoPose, blink: f32 },
}

struct OrbParams {
    radius: f32,
    wob_amp: f32,
    halo_r: f32,
    inv_halo: f32,
    core_r: f32,
    inv_core: f32,
    ice_r: f32,
    inv_ice: f32,
    t_x: f32,
    t_y: f32,
    phase: f32,
    energy: f32,
    light_mode: bool,
    light_factor: f32,
    has_neko: bool,
    c_primary: Rgb,
    c_tertiary: Rgb,
    c_core: Rgb,
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    sf: [f32; 3],
    cc: [f32; 3],
    sc1: (f32, f32),
    sc13: (f32, f32),
    sc2: (f32, f32),
    sc12: (f32, f32),
}

impl OrbParams {
    fn build(
        radius: f32,
        scale: f32,
        phase: f32,
        energy: f32,
        mood: OrbMood,
        center: OrbCenter,
        pal: &Palette,
    ) -> Self {
        let energy = energy.clamp(0.0, 1.0);
        let (c_primary, c_secondary, c_tertiary, c_core) = match mood {
            OrbMood::Acoustic => (
                pal.wave_cobalt,
                pal.wave_indigo,
                pal.wave_teal,
                pal.wave_highlight,
            ),
            OrbMood::Success => (
                pal.ok_accent,
                pal.wave_teal,
                pal.ok_accent,
                pal.ink_on_accent,
            ),
            OrbMood::Paused => (
                pal.warn_accent,
                pal.warn_ink,
                pal.warn_accent,
                pal.ink_on_accent,
            ),
            OrbMood::Error => (
                pal.danger_accent,
                pal.danger_fill,
                pal.danger_accent,
                pal.ink_on_accent,
            ),
        };
        let wob_amp = if matches!(mood, OrbMood::Success | OrbMood::Error) {
            0.0
        } else {
            (2.1 + 3.2 * energy) * scale
        };
        let halo_r = 5.5 * scale;
        let core_r = 1.45 * scale;
        let ice_r = 0.65 * scale;
        let light_mode = pal.light_factor > 0.5;
        let has_neko = matches!(center, OrbCenter::Neko { .. });
        let orb_base = if light_mode && has_neko {
            pal.bg_track.lerp_srgb(c_primary, 0.14)
        } else {
            pal.bg_surface
        };
        let to_f = |c: Rgb| [c.0 as f32, c.1 as f32, c.2 as f32];
        Self {
            radius,
            wob_amp,
            halo_r,
            inv_halo: 1.0 / halo_r.max(1.0),
            core_r,
            inv_core: 1.0 / core_r,
            ice_r,
            inv_ice: 1.0 / ice_r,
            t_x: phase.cos() * 0.36,
            t_y: phase.sin() * 0.36,
            phase,
            energy,
            light_mode,
            light_factor: pal.light_factor,
            has_neko,
            c_primary,
            c_tertiary,
            c_core,
            p1: to_f(c_primary),
            p2: to_f(c_secondary),
            p3: to_f(c_tertiary),
            sf: to_f(orb_base),
            cc: to_f(c_core),
            sc1: phase.sin_cos(),
            sc13: (phase * 1.3).sin_cos(),
            sc2: (2.1 - phase).sin_cos(),
            sc12: (phase * 1.2 + 2.1).sin_cos(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn shade_orb_interior(
    surf: &mut Surface<'_>,
    row_off: usize,
    x: i32,
    y: i32,
    dx: f32,
    dy: f32,
    r: f32,
    r2: f32,
    p: &OrbParams,
) {
    let edge_aa = ((1.01 - r) * p.radius * 0.95).clamp(0.0, 1.0);
    if edge_aa <= 0.002 {
        return;
    }
    let z = (1.0 - r2.min(1.0)).sqrt();
    let (u, v) = (
        dx * (1.16 - 0.20 * z) + p.t_x,
        dy * (1.16 - 0.20 * z) + p.t_y,
    );
    let f1 = fluid_noise2(u * 1.25 + p.phase * 0.18, v * 1.25 - p.phase * 0.15);
    let f2 = noise2(u * 1.65 - p.phase * 0.16, v * 1.65 + p.phase * 0.19);
    let f2w = f2 * 0.75;
    let fr = (p.p1[0] + (p.p2[0] - p.p1[0]) * f1) * (1.0 - f2w) + p.p3[0] * f2w;
    let fg = (p.p1[1] + (p.p2[1] - p.p1[1]) * f1) * (1.0 - f2w) + p.p3[1] * f2w;
    let fb = (p.p1[2] + (p.p2[2] - p.p1[2]) * f1) * (1.0 - f2w) + p.p3[2] * f2w;
    let fresnel = (1.0 - z) * (1.0 - z);
    let sp = 1.0 - (((dx + 0.32).hypot(dy + 0.36)) * (1.0 / 0.62)).min(1.0);
    let spec = sp * sp * sp;
    let fluid_gain = if p.has_neko { 0.56 } else { 0.90 };

    let dst = surf.px[row_off + x as usize];
    let (mut dr, mut dg, mut db) = (
        ((dst >> 16) & 0xFF) as f32,
        ((dst >> 8) & 0xFF) as f32,
        (dst & 0xFF) as f32,
    );
    if p.light_mode {
        let a_bg = edge_aa * if p.has_neko { 0.92 } else { 0.86 };
        dr = dr * (1.0 - a_bg) + p.sf[0] * a_bg;
        dg = dg * (1.0 - a_bg) + p.sf[1] * a_bg;
        db = db * (1.0 - a_bg) + p.sf[2] * a_bg;
        let a_fl =
            edge_aa * (0.10 + 0.24 * f2 + 0.42 * fresnel) * fluid_gain * (0.82 + 0.18 * p.energy);
        dr = dr * (1.0 - a_fl) + fr * a_fl;
        dg = dg * (1.0 - a_fl) + fg * a_fl;
        db = db * (1.0 - a_fl) + fb * a_fl;
        if spec > 0.01 {
            let a_sp = edge_aa * spec * if p.has_neko { 0.24 } else { 0.58 };
            dr = dr * (1.0 - a_sp) + 255.0 * a_sp;
            dg = dg * (1.0 - a_sp) + 255.0 * a_sp;
            db = db * (1.0 - a_sp) + 255.0 * a_sp;
        }
    } else {
        let a_bg = edge_aa * 0.72;
        dr = dr * (1.0 - a_bg) + p.sf[0] * a_bg;
        dg = dg * (1.0 - a_bg) + p.sf[1] * a_bg;
        db = db * (1.0 - a_bg) + p.sf[2] * a_bg;
        let a_fl =
            (edge_aa * (0.12 + 0.24 * f2 + 0.44 * fresnel) * fluid_gain * (0.82 + 0.18 * p.energy))
                .min(1.0);
        dr = 255.0 - (255.0 - dr) * (1.0 - fr * (1.0 / 255.0) * a_fl);
        dg = 255.0 - (255.0 - dg) * (1.0 - fg * (1.0 / 255.0) * a_fl);
        db = 255.0 - (255.0 - db) * (1.0 - fb * (1.0 / 255.0) * a_fl);
        if spec > 0.01 {
            let a_sp = (edge_aa * spec * 0.38).min(1.0);
            dr = 255.0 - (255.0 - dr) * (1.0 - p.cc[0] * (1.0 / 255.0) * a_sp);
            dg = 255.0 - (255.0 - dg) * (1.0 - p.cc[1] * (1.0 / 255.0) * a_sp);
            db = 255.0 - (255.0 - db) * (1.0 - p.cc[2] * (1.0 / 255.0) * a_sp);
        }
    }
    let d = super::surface::bayer_dither(x, y);
    surf.px[row_off + x as usize] = Rgb(
        (dr + d).clamp(0.0, 255.0) as u8,
        (dg + d).clamp(0.0, 255.0) as u8,
        (db + d).clamp(0.0, 255.0) as u8,
    )
    .pack_bgra(0xFF);
}

#[allow(clippy::too_many_arguments)]
fn shade_orb_rings(
    surf: &mut Surface<'_>,
    x: i32,
    y: i32,
    dx: f32,
    dy: f32,
    r: f32,
    r_px: f32,
    p: &OrbParams,
) {
    let inv_r = 1.0 / r;
    let (c, s) = (dx * inv_r, dy * inv_r);
    let (c2, s2) = (c * c - s * s, 2.0 * c * s);
    let (c3, s3) = (c * c2 - s * s2, s * c2 + c * s2);

    let (sp1, cp1) = p.sc1;
    let (sp13, cp13) = p.sc13;
    let r1 = p.radius * 1.01 + p.wob_amp * ((s2 * cp1 + c2 * sp1) + 0.42 * (c3 * cp13 + s3 * sp13));
    let dr1 = p.wob_amp * (2.0 * (c2 * cp1 - s2 * sp1) - 1.26 * (s3 * cp13 - c3 * sp13));
    let d1 = (r_px - r1).abs() / (1.0 + (dr1 / r1.max(1.0)).powi(2)).sqrt();
    if d1 < p.halo_r {
        let uh = 1.0 - d1 * p.inv_halo;
        surf.optical_blend(x, y, p.c_primary, uh * uh * 0.26, p.light_factor);
        if d1 < p.core_r {
            let u = 1.0 - d1 * p.inv_core;
            surf.optical_blend(
                x,
                y,
                p.c_primary,
                u * u * (3.0 - 2.0 * u) * 0.86,
                p.light_factor,
            );
        }
        if d1 < p.ice_r && !p.light_mode {
            surf.screen(x, y, p.c_core, (1.0 - d1 * p.inv_ice) * 0.56);
        }
    }

    let (sp2, cp2) = p.sc2;
    let (sp12, cp12) = p.sc12;
    let r2 = p.radius * 0.96
        + p.wob_amp * 0.85 * ((s2 * cp2 + c2 * sp2) + 0.40 * (c3 * cp12 - s3 * sp12));
    let dr2 = p.wob_amp * 0.85 * (2.0 * (c2 * cp2 - s2 * sp2) - 1.20 * (s3 * cp12 + c3 * sp12));
    let d2 = (r_px - r2).abs() / (1.0 + (dr2 / r2.max(1.0)).powi(2)).sqrt();
    if d2 < p.halo_r {
        let uh = 1.0 - d2 * p.inv_halo;
        surf.optical_blend(x, y, p.c_tertiary, uh * uh * 0.18, p.light_factor);
        if d2 < p.core_r {
            let u = 1.0 - d2 * p.inv_core;
            surf.optical_blend(
                x,
                y,
                p.c_tertiary,
                u * u * (3.0 - 2.0 * u) * 0.54,
                p.light_factor,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn draw_aura_orb(
    surf: &mut Surface<'_>,
    cx: f32,
    cy: f32,
    radius: f32,
    scale: f32,
    phase: f32,
    energy: f32,
    mood: OrbMood,
    center: OrbCenter,
    pal: &Palette,
) {
    let p = OrbParams::build(radius, scale, phase, energy, mood, center, pal);
    let outer_r = (radius * 1.38 + p.wob_amp + p.halo_r).max(radius * 1.40);
    let x0 = ((cx - outer_r).floor() as i32).max(0);
    let x1 = ((cx + outer_r).ceil() as i32).min(surf.w - 1);
    let y0 = ((cy - outer_r).floor() as i32).max(0);
    let y1 = ((cy + outer_r).ceil() as i32).min(surf.h - 1);
    let inv_rad = 1.0 / radius.max(1.0);
    let rim_lo = radius * 0.92 - p.wob_amp - p.halo_r;
    let rim_hi = radius * 1.04 + p.wob_amp + p.halo_r;

    for y in y0..=y1 {
        let dy = (y as f32 + 0.5 - cy) * inv_rad;
        let dy2 = dy * dy;
        let row_off = (y * surf.w) as usize;
        for x in x0..=x1 {
            let dx = (x as f32 + 0.5 - cx) * inv_rad;
            let r2 = dx * dx + dy2;
            if r2 > 2.02 {
                continue;
            }
            let r = r2.sqrt();
            let r_px = r * radius;
            if (0.96..1.42).contains(&r) {
                let fall = (1.0 - (r - 0.96) * (1.0 / 0.46)).max(0.0);
                let a = fall * fall * fall * (0.20 + 0.12 * p.energy);
                if p.light_mode {
                    surf.blend(x, y, p.c_primary, a * 0.45);
                } else {
                    surf.screen(x, y, p.c_primary, a * 0.80);
                }
            }
            if r <= 1.015 {
                shade_orb_interior(surf, row_off, x, y, dx, dy, r, r2, &p);
            }
            if r_px >= rim_lo && r_px <= rim_hi && r > 1e-4 {
                shade_orb_rings(surf, x, y, dx, dy, r, r_px, &p);
            }
        }
    }

    match center {
        OrbCenter::None => {}
        OrbCenter::Neko { pose, blink } => {
            draw_neko_mark(surf, cx, cy, radius * 1.24, !p.light_mode, pose, blink, 1.0);
        }
        OrbCenter::Icon(ic) => {
            let icon_col = match (p.light_mode, mood) {
                (true, OrbMood::Acoustic) => pal.wave_cobalt,
                (false, OrbMood::Acoustic) => pal.ink_primary,
                (_, OrbMood::Success) => pal.ok_ink,
                (_, OrbMood::Paused) => pal.warn_ink,
                (_, OrbMood::Error) => pal.danger_ink,
            };
            svg::draw_icon(
                surf,
                ic,
                cx,
                cy,
                radius * 0.68,
                2.15 * scale,
                icon_col,
                0.96,
            );
        }
    }
}
