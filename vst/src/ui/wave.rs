//! SOTA Zero-Allocation Acoustic Physics Renderers (`#![forbid(unsafe_code)]`):
//! - O(1)-per-pixel Analytical Polar Harmonic SDF + Liquid Glass Acoustic Shield Medallion
//!   framing The Wiii Lab's canonical Neko Peek (or Lucide SVG glyph).
//! - Hybrid The Wiii Lab calibrated vertical spectrum bars + Kopiro/Apple SiriWave-9
//!   volumetric mirrored ribbons with linear-light & optical-ink dual-theme rendering.

use std::f32::consts::TAU;

use super::brand::{NekoPose, draw_neko_mark};
use super::color::{Palette, Rgb};
pub use super::surface::{RectI, Surface};
use super::svg::{self, Icon};

#[inline]
fn hash2(ix: i32, iy: i32) -> f32 {
    let mut n = (ix.wrapping_mul(374_761_393)).wrapping_add(iy.wrapping_mul(668_265_263));
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    ((n ^ (n >> 16)) as u32 & 0x00FF_FFFF) as f32 * (1.0 / 16_777_215.0)
}

#[inline]
fn noise2(x: f32, y: f32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash2(ix, iy);
    let b = hash2(ix + 1, iy);
    let c = hash2(ix, iy + 1);
    let d = hash2(ix + 1, iy + 1);
    (a + (b - a) * ux) + ((c - a) + (a - b - c + d) * ux) * uy
}

/// Fast 2-octave smooth optical fluid noise (zero powf, zero banding with Bayer dither).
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

/// Zero-allocation O(1)-per-pixel Liquid Glass Acoustic Shield Medallion with exact
/// analytical polar harmonic rings (`d = |r - R(theta)| / sqrt(1 + (R'/R)^2)`).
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
    let outer_r = (radius * 1.38 + wob_amp + halo_r).max(radius * 1.40);
    let x0 = ((cx - outer_r).floor() as i32).max(0);
    let x1 = ((cx + outer_r).ceil() as i32).min(surf.w - 1);
    let y0 = ((cy - outer_r).floor() as i32).max(0);
    let y1 = ((cy + outer_r).ceil() as i32).min(surf.h - 1);

    let inv_rad = 1.0 / radius.max(1.0);
    let inv_halo = 1.0 / halo_r.max(1.0);
    let core_r = 1.45 * scale;
    let inv_core = 1.0 / core_r;
    let ice_r = 0.65 * scale;
    let inv_ice = 1.0 / ice_r;
    let t_x = phase.cos() * 0.36;
    let t_y = phase.sin() * 0.36;
    let light_mode = pal.light_factor > 0.5;
    let has_neko = matches!(center, OrbCenter::Neko { .. });
    // Precompute harmonic phase rotations ONCE outside pixel loop (eliminates ~120k trig ops/frame!)
    let (sp1, cp1) = phase.sin_cos();
    let (sp13, cp13) = (phase * 1.3).sin_cos();
    let (sp2, cp2) = (2.1 - phase).sin_cos();
    let (sp12, cp12) = (phase * 1.2 + 2.1).sin_cos();
    let rim_lo = radius * 0.92 - wob_amp - halo_r;
    let rim_hi = radius * 1.04 + wob_amp + halo_r;
    let (p1r, p1g, p1b) = (c_primary.0 as f32, c_primary.1 as f32, c_primary.2 as f32);
    let (p2r, p2g, p2b) = (
        c_secondary.0 as f32,
        c_secondary.1 as f32,
        c_secondary.2 as f32,
    );
    let (p3r, p3g, p3b) = (
        c_tertiary.0 as f32,
        c_tertiary.1 as f32,
        c_tertiary.2 as f32,
    );
    let orb_base = if light_mode && has_neko {
        // Gentle cool-mist porcelain base so Neko's warm Milk (#F5F0E6) ears pop crisply on Light mode
        pal.bg_track.lerp_srgb(c_primary, 0.14)
    } else {
        pal.bg_surface
    };
    let (sfr, sfg, sfb) = (orb_base.0 as f32, orb_base.1 as f32, orb_base.2 as f32);
    let (cr_c, cg_c, cb_c) = (c_core.0 as f32, c_core.1 as f32, c_core.2 as f32);

    // Single pass over bounding box: interior liquid glass + outer aura + twin exact polar SDF rings!
    for y in y0..=y1 {
        let dy_px = y as f32 + 0.5 - cy;
        let dy = dy_px * inv_rad;
        let dy2 = dy * dy;
        let row_off = (y * surf.w) as usize;
        for x in x0..=x1 {
            let dx_px = x as f32 + 0.5 - cx;
            let dx = dx_px * inv_rad;
            let r2 = dx * dx + dy2;
            if r2 > 2.02 {
                continue;
            }
            let r = r2.sqrt();
            let r_px = r * radius;

            // 1. Soft outer atmospheric glow / ambient shadow
            if (0.96..1.42).contains(&r) {
                let fall = (1.0 - (r - 0.96) * (1.0 / 0.46)).max(0.0);
                let f3 = fall * fall * fall;
                let a = f3 * (0.20 + 0.12 * energy);
                if light_mode {
                    surf.blend(x, y, c_primary, a * 0.45);
                } else {
                    surf.screen(x, y, c_primary, a * 0.80);
                }
            }

            // 2. Sculpted Liquid Glass interior (fused single pixel RMW, calmer behind Neko)
            if r <= 1.015 {
                let edge_aa = ((1.01 - r) * radius * 0.95).clamp(0.0, 1.0);
                if edge_aa > 0.002 {
                    let z = (1.0 - r2.min(1.0)).sqrt();
                    let u = dx * (1.16 - 0.20 * z) + t_x;
                    let v = dy * (1.16 - 0.20 * z) + t_y;
                    let f1 = fluid_noise2(u * 1.25 + phase * 0.18, v * 1.25 - phase * 0.15);
                    let f2 = noise2(u * 1.65 - phase * 0.16, v * 1.65 + phase * 0.19);
                    let f2w = f2 * 0.75;
                    let fr = (p1r + (p2r - p1r) * f1) * (1.0 - f2w) + p3r * f2w;
                    let fg = (p1g + (p2g - p1g) * f1) * (1.0 - f2w) + p3g * f2w;
                    let fb = (p1b + (p2b - p1b) * f1) * (1.0 - f2w) + p3b * f2w;
                    let one_mz = 1.0 - z;
                    let fresnel = one_mz * one_mz;
                    let sdx = dx + 0.32;
                    let sdy = dy + 0.36;
                    let spec_d = ((sdx * sdx + sdy * sdy).sqrt() * (1.0 / 0.62)).min(1.0);
                    let sp = 1.0 - spec_d;
                    let spec = sp * sp * sp;

                    let fluid_gain = if has_neko { 0.56 } else { 0.90 };
                    let dst = surf.px[row_off + x as usize];
                    let mut dr = ((dst >> 16) & 0xFF) as f32;
                    let mut dg = ((dst >> 8) & 0xFF) as f32;
                    let mut db = (dst & 0xFF) as f32;

                    if light_mode {
                        let a_bg = edge_aa * if has_neko { 0.92 } else { 0.86 };
                        dr = dr * (1.0 - a_bg) + sfr * a_bg;
                        dg = dg * (1.0 - a_bg) + sfg * a_bg;
                        db = db * (1.0 - a_bg) + sfb * a_bg;
                        let a_fl = edge_aa
                            * (0.10 + 0.24 * f2 + 0.42 * fresnel)
                            * fluid_gain
                            * (0.82 + 0.18 * energy);
                        dr = dr * (1.0 - a_fl) + fr * a_fl;
                        dg = dg * (1.0 - a_fl) + fg * a_fl;
                        db = db * (1.0 - a_fl) + fb * a_fl;
                        if spec > 0.01 {
                            let a_sp = edge_aa * spec * if has_neko { 0.24 } else { 0.58 };
                            dr = dr * (1.0 - a_sp) + 255.0 * a_sp;
                            dg = dg * (1.0 - a_sp) + 255.0 * a_sp;
                            db = db * (1.0 - a_sp) + 255.0 * a_sp;
                        }
                    } else {
                        let a_bg = edge_aa * 0.72;
                        dr = dr * (1.0 - a_bg) + sfr * a_bg;
                        dg = dg * (1.0 - a_bg) + sfg * a_bg;
                        db = db * (1.0 - a_bg) + sfb * a_bg;
                        let a_fl = (edge_aa
                            * (0.12 + 0.24 * f2 + 0.44 * fresnel)
                            * fluid_gain
                            * (0.82 + 0.18 * energy))
                            .min(1.0);
                        dr = 255.0 - (255.0 - dr) * (1.0 - fr * (1.0 / 255.0) * a_fl);
                        dg = 255.0 - (255.0 - dg) * (1.0 - fg * (1.0 / 255.0) * a_fl);
                        db = 255.0 - (255.0 - db) * (1.0 - fb * (1.0 / 255.0) * a_fl);
                        if spec > 0.01 {
                            let a_sp = (edge_aa * spec * 0.38).min(1.0);
                            dr = 255.0 - (255.0 - dr) * (1.0 - cr_c * (1.0 / 255.0) * a_sp);
                            dg = 255.0 - (255.0 - dg) * (1.0 - cg_c * (1.0 / 255.0) * a_sp);
                            db = 255.0 - (255.0 - db) * (1.0 - cb_c * (1.0 / 255.0) * a_sp);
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
            }

            // 3. Exact Algebraic Chebyshev O(1) Polar Harmonic Orbital Rings (ZERO atan2 / sin_cos!)
            if r_px >= rim_lo && r_px <= rim_hi && r > 1e-4 {
                let inv_r = 1.0 / r;
                let c = dx * inv_r;
                let s = dy * inv_r;
                let c2 = c * c - s * s;
                let s2 = 2.0 * c * s;
                let c3 = c * c2 - s * s2;
                let s3 = s * c2 + c * s2;

                // Ring 1: primary acoustic shield filament
                let s2p = s2 * cp1 + c2 * sp1;
                let c2p = c2 * cp1 - s2 * sp1;
                let c3p = c3 * cp13 + s3 * sp13;
                let s3p = s3 * cp13 - c3 * sp13;
                let r1 = radius * 1.01 + wob_amp * (s2p + 0.42 * c3p);
                let dr1 = wob_amp * (2.0 * c2p - 1.26 * s3p);
                let inv_g1 = 1.0 / (1.0 + (dr1 / r1.max(1.0)).powi(2)).sqrt();
                let d1 = (r_px - r1).abs() * inv_g1;
                if d1 < halo_r {
                    let uh = 1.0 - d1 * inv_halo;
                    surf.optical_blend(x, y, c_primary, uh * uh * 0.26, pal.light_factor);
                    if d1 < core_r {
                        let u = 1.0 - d1 * inv_core;
                        let aa = u * u * (3.0 - 2.0 * u);
                        surf.optical_blend(x, y, c_primary, aa * 0.86, pal.light_factor);
                    }
                    if d1 < ice_r && !light_mode {
                        surf.screen(x, y, c_core, (1.0 - d1 * inv_ice) * 0.56);
                    }
                }

                // Ring 2: counter-rotating harmonic filament
                let s2b = s2 * cp2 + c2 * sp2;
                let c2b = c2 * cp2 - s2 * sp2;
                let c3b = c3 * cp12 - s3 * sp12;
                let s3b = s3 * cp12 + c3 * sp12;
                let r2_ring = radius * 0.96 + wob_amp * 0.85 * (s2b + 0.40 * c3b);
                let dr2 = wob_amp * 0.85 * (2.0 * c2b - 1.20 * s3b);
                let inv_g2 = 1.0 / (1.0 + (dr2 / r2_ring.max(1.0)).powi(2)).sqrt();
                let d2 = (r_px - r2_ring).abs() * inv_g2;
                if d2 < halo_r {
                    let uh = 1.0 - d2 * inv_halo;
                    surf.optical_blend(x, y, c_tertiary, uh * uh * 0.18, pal.light_factor);
                    if d2 < core_r {
                        let u = 1.0 - d2 * inv_core;
                        let aa = u * u * (3.0 - 2.0 * u);
                        surf.optical_blend(x, y, c_tertiary, aa * 0.54, pal.light_factor);
                    }
                }
            }
        }
    }

    // 4. Center emblem: either official The Wiii Lab Neko Peek or Lucide 24x24 SVG icon
    match center {
        OrbCenter::None => {}
        OrbCenter::Neko { pose, blink } => {
            // Respect clear space >= 1 eye-width around Neko (`BRAND_SYSTEM.md` §5)
            draw_neko_mark(surf, cx, cy, radius * 1.24, !light_mode, pose, blink, 1.0);
        }
        OrbCenter::Icon(ic) => {
            let icon_col = if light_mode {
                match mood {
                    OrbMood::Acoustic => pal.wave_cobalt,
                    OrbMood::Success => pal.ok_ink,
                    OrbMood::Paused => pal.warn_ink,
                    OrbMood::Error => pal.danger_ink,
                }
            } else {
                match mood {
                    OrbMood::Acoustic => pal.ink_primary,
                    OrbMood::Success => pal.ok_ink,
                    OrbMood::Paused => pal.warn_ink,
                    OrbMood::Error => pal.danger_ink,
                }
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

#[derive(Debug, Clone, Copy)]
pub struct SiriWaveState {
    pub phase: f32,
    pub voice_amp: f32,
    pub noise_amp: f32,
}

impl Default for SiriWaveState {
    fn default() -> Self {
        Self {
            phase: 0.72,
            voice_amp: 0.24,
            noise_amp: 0.14,
        }
    }
}

impl SiriWaveState {
    pub fn step(
        &mut self,
        dt: f32,
        target_voice: f32,
        target_noise: f32,
        muted: bool,
        reduced: bool,
    ) {
        let dt = dt.clamp(0.0, 0.1);
        let tv = if muted {
            0.0
        } else {
            target_voice.clamp(0.0, 1.0)
        };
        let tn = if muted {
            0.0
        } else {
            target_noise.clamp(0.0, 1.0)
        };
        let k_up = 1.0 - (-dt / 0.045).exp();
        let k_dn = 1.0 - (-dt / 0.160).exp();
        self.voice_amp += (tv - self.voice_amp) * if tv > self.voice_amp { k_up } else { k_dn };
        self.noise_amp += (tn - self.noise_amp) * if tn > self.noise_amp { k_up } else { k_dn };
        if !reduced {
            let speed = if muted {
                0.35
            } else {
                1.45 + self.voice_amp * 3.1
            };
            self.phase = (self.phase + dt * speed) % (TAU * 16.0);
        }
    }
}

#[inline]
fn siri_att(x: f32) -> f32 {
    let q = 4.0 / (4.0 + x * x);
    let q2 = q * q;
    q2 * q2
}

struct SiriLobeSpec {
    color: Rgb,
    gain: f32,
    freqs: [f32; 3],
    offsets: [f32; 3],
    speeds: [f32; 3],
    alpha_peak: f32,
}

#[inline]
fn eval_siri_lobe(u: f32, phase: f32, spec: &SiriLobeSpec) -> f32 {
    let mut sum = 0.0f32;
    for k in 0..3 {
        let x = u * spec.freqs[k] - spec.offsets[k];
        sum += (x - phase * spec.speeds[k]).sin().abs() * siri_att(x * 0.78);
    }
    (sum / 1.95) * siri_att(u * 0.80)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveVisualMode {
    ActiveVoice,
    ActiveBalanced,
    ActiveSinging,
    Paused,
    Muted,
}

/// Hybrid The Wiii Lab calibrated symmetric bar spectrum + SiriWave-9 volumetric ribbons.
/// When `real_bands` is `Some`, each of the 37 vertical bars is driven directly by real-time
/// Goertzel acoustic band energies from the live microphone or A/B audition stream.
pub fn draw_siri_ribbon(
    surf: &mut Surface<'_>,
    r: RectI,
    wave: &SiriWaveState,
    real_bands: Option<&[f32; 37]>,
    mode: WaveVisualMode,
    pal: &Palette,
) {
    let w = r.width().max(8);
    let h = r.height().max(8);
    let mid_y = (r.top + r.bottom) as f32 * 0.5;
    let max_amp = (h as f32 * 0.52).max(8.0);

    let horiz_col = match mode {
        WaveVisualMode::Muted => pal.danger_accent,
        WaveVisualMode::Paused => pal.warn_accent,
        _ => pal.wave_horizon,
    };
    let y_h = mid_y.round() as i32;
    for dx in 0..w {
        let t = dx as f32 / (w - 1).max(1) as f32;
        let fade = (t * 4.5).min(1.0).min(((1.0 - t) * 4.5).min(1.0));
        let a = fade
            * fade
            * if mode == WaveVisualMode::Muted {
                0.45
            } else {
                0.28
            };
        surf.blend(r.left + dx, y_h, horiz_col, a);
    }
    if mode == WaveVisualMode::Muted && wave.voice_amp < 0.01 {
        return;
    }

    let (c0, c1, c2) = match mode {
        WaveVisualMode::ActiveVoice => (pal.wave_teal, pal.wave_cobalt, pal.wave_indigo),
        WaveVisualMode::ActiveBalanced => (pal.wave_cobalt, pal.wave_indigo, pal.wave_teal),
        WaveVisualMode::ActiveSinging => (pal.wave_indigo, pal.wave_cobalt, pal.wave_teal),
        WaveVisualMode::Paused => (pal.warn_accent, pal.warn_ink, pal.warn_accent),
        WaveVisualMode::Muted => (pal.danger_accent, pal.danger_fill, pal.danger_accent),
    };

    let base_level = match mode {
        WaveVisualMode::Paused => (0.08 + wave.noise_amp * 0.90).min(1.0),
        WaveVisualMode::Muted => wave.voice_amp * 0.35,
        _ => (0.08 + wave.voice_amp * 0.92).min(1.0),
    };

    // 1. Fast subtle The Wiii Lab vertical studio spectrum bars (driven by real 37-band audio!)
    let bar_count = 37i32;
    let step_x = (w as f32) / (bar_count as f32 + 1.0);
    let bar_hw = (step_x * 0.17).clamp(1.0, 1.9);
    for bi in 0..bar_count {
        let u = -1.78 + 3.56 * ((bi as f32 + 0.5) / bar_count as f32);
        let env = siri_att(u * 0.85);
        let (bar_level, bar_col, bar_a) = if let Some(bands) = real_bands {
            // Mirror real 37-band acoustic energy symmetrically from center bass/mids outward
            let dist_center = ((bi - 18).unsigned_abs() as usize).min(18);
            let idx = (dist_center * 2).min(36);
            let e = bands[idx].clamp(0.0, 1.0);
            let col = if e > 0.16 {
                pal.ink_muted.lerp_srgb(c0, (e * 1.15).min(0.85))
            } else {
                pal.ink_muted
            };
            (e * (0.45 + 0.55 * env), col, (0.10 + 0.42 * e).min(0.50))
        } else {
            let mod_h = (0.35
                + 0.42 * (u * 3.1 - wave.phase * 1.15).sin().abs()
                + 0.23 * (u * 5.7 + wave.phase * 0.85).cos().abs())
                * env
                * base_level;
            (
                mod_h,
                pal.ink_muted,
                (0.06 + 0.14 * env * base_level).min(0.20),
            )
        };
        let bh = (bar_level * max_amp * 0.92).max(1.5);
        let bx = r.left as f32 + (bi as f32 + 1.0) * step_x;
        let bx0 = ((bx - bar_hw).floor() as i32).max(r.left).max(0);
        let bx1 = ((bx + bar_hw).ceil() as i32).min(r.right).min(surf.w - 1);
        let by0 = ((mid_y - bh).floor() as i32).max(r.top).max(0);
        let by1 = ((mid_y + bh).ceil() as i32).min(r.bottom).min(surf.h - 1);
        for y in by0..=by1 {
            let cap_y = (bh + 0.5 - (y as f32 + 0.5 - mid_y).abs()).clamp(0.0, 1.0);
            for x in bx0..=bx1 {
                let cap_x = (bar_hw + 0.5 - (x as f32 + 0.5 - bx).abs()).clamp(0.0, 1.0);
                let cov = cap_x * cap_y;
                if cov > 0.01 {
                    surf.blend(x, y, bar_col, cov * bar_a);
                }
            }
        }
    }

    // 2. Three chromatically dispersed mirrored volumetric SiriWave-9 ribbons (row-major L1-friendly!)
    let lobes = [
        SiriLobeSpec {
            color: c0,
            gain: 1.00,
            freqs: [1.55, 2.25, 3.05],
            offsets: [-0.85, 0.12, 0.92],
            speeds: [1.00, -1.28, 0.74],
            alpha_peak: 0.52,
        },
        SiriLobeSpec {
            color: c1,
            gain: 0.86,
            freqs: [1.85, 2.60, 3.45],
            offsets: [-0.42, 0.55, -1.10],
            speeds: [-0.92, 1.18, -0.68],
            alpha_peak: 0.46,
        },
        SiriLobeSpec {
            color: c2,
            gain: 0.72,
            freqs: [2.15, 2.95, 3.80],
            offsets: [0.28, -0.76, 1.05],
            speeds: [1.32, -0.86, 1.12],
            alpha_peak: 0.42,
        },
    ];

    let inv_w = 1.0 / (w - 1).max(1) as f32;
    let max_cols = (w as usize).min(1024);
    let mut half_hs = [0.0f32; 1024];
    let mut inv_hhs = [0.0f32; 1024];
    let mut h_norms = [0.0f32; 1024];
    for spec in &lobes {
        let mut lobe_max_h = 0.0f32;
        for dx in 0..max_cols {
            let u = -1.78 + 3.56 * (dx as f32 * inv_w);
            let hn = eval_siri_lobe(u, wave.phase, spec);
            let hh = (hn * base_level * spec.gain * max_amp).max(0.0);
            h_norms[dx] = hn;
            half_hs[dx] = hh;
            inv_hhs[dx] = if hh >= 0.35 { 1.0 / hh.max(1.0) } else { 0.0 };
            lobe_max_h = lobe_max_h.max(hh);
        }
        if lobe_max_h < 0.35 {
            continue;
        }
        let y_min = ((mid_y - lobe_max_h).floor() as i32).max(r.top).max(0);
        let y_max = ((mid_y + lobe_max_h).ceil() as i32)
            .min(r.bottom)
            .min(surf.h - 1);
        for y in y_min..=y_max {
            let dist_center = (y as f32 + 0.5 - mid_y).abs();
            for dx in 0..max_cols {
                let hh = half_hs[dx];
                let edge_cov = (hh + 0.65 - dist_center).clamp(0.0, 1.0);
                if hh < 0.35 || edge_cov <= 0.002 {
                    continue;
                }
                let norm_r = (dist_center * inv_hhs[dx]).min(1.0);
                let rim = (1.0 - (1.0 - norm_r) * 5.0).clamp(0.0, 1.0);
                let body = 0.28 + 0.42 * (1.0 - norm_r * norm_r);
                let a = edge_cov * (body * spec.alpha_peak + rim * 0.30);
                surf.optical_blend(r.left + dx as i32, y, spec.color, a, pal.light_factor);
            }
        }
        if pal.light_factor < 0.5 {
            for dx in 1..max_cols {
                if half_hs[dx] < 0.35 {
                    continue;
                }
                let y_top = (mid_y - half_hs[dx]).max(r.top as f32);
                let prev_y_top = (mid_y - half_hs[dx - 1]).max(r.top as f32);
                let crest_y = ((prev_y_top + y_top) * 0.5).round() as i32;
                let crest_b = (2.0 * mid_y - crest_y as f32).round() as i32;
                let ca = (h_norms[dx] * base_level * 0.52).min(0.45);
                let x = r.left + dx as i32;
                surf.screen(x, crest_y, pal.wave_highlight, ca);
                surf.screen(x, crest_b, pal.wave_highlight, ca * 0.72);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn siri_ribbon_and_neko_aura_orb_are_bit_deterministic_in_dark_and_light() {
        for pal in [Palette::dark(), Palette::light()] {
            let mut buf_a = vec![0u32; 220 * 140];
            let mut buf_b = vec![0u32; 220 * 140];
            let mut wave = SiriWaveState::default();
            wave.step(0.033, 0.72, 0.35, false, false);
            for buf in [&mut buf_a, &mut buf_b] {
                let mut s = Surface {
                    w: 220,
                    h: 140,
                    px: buf,
                };
                s.clear(pal.bg_canvas, 0xFF);
                draw_aura_orb(
                    &mut s,
                    60.0,
                    70.0,
                    38.0,
                    1.0,
                    wave.phase,
                    0.6,
                    OrbMood::Acoustic,
                    OrbCenter::Neko {
                        pose: NekoPose::Peek,
                        blink: 0.0,
                    },
                    &pal,
                );
                draw_siri_ribbon(
                    &mut s,
                    RectI::new(108, 28, 212, 112),
                    &wave,
                    None,
                    WaveVisualMode::ActiveBalanced,
                    &pal,
                );
            }
            assert_eq!(buf_a, buf_b);
            assert!(buf_a.iter().any(|&p| p != pal.bg_canvas.pack_bgra(0xFF)));
        }
    }

    #[test]
    fn muted_siri_ribbon_decays_cleanly_to_zero_energy() {
        let mut w = SiriWaveState {
            phase: 1.0,
            voice_amp: 0.9,
            noise_amp: 0.8,
        };
        for _ in 0..80 {
            w.step(0.033, 0.9, 0.8, true, false);
        }
        assert!(w.voice_amp < 0.005 && w.noise_amp < 0.005);
    }
}
