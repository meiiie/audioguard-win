//! SOTA Acoustic Physics Renderers:
//! - ElevenLabs / LiveKit-inspired 2D fBm volumetric iridescent acoustic aura orb
//! - Kopiro / Apple SiriWave-9 deterministic multi-lobe volumetric mirrored ribbon

use std::f32::consts::TAU;

use super::color::{Palette, Rgb};
pub use super::surface::{RectI, Surface};
use super::svg::{self, Icon};

#[inline]
fn dist_seg(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let l2 = dx * dx + dy * dy;
    if l2 <= 1e-6 {
        return (px - x0).hypot(py - y0);
    }
    let t = (((px - x0) * dx + (py - y0) * dy) / l2).clamp(0.0, 1.0);
    (px - (x0 + t * dx)).hypot(py - (y0 + t * dy))
}

#[inline]
fn hash2(ix: i32, iy: i32) -> f32 {
    let mut n = (ix.wrapping_mul(374_761_393)).wrapping_add(iy.wrapping_mul(668_265_263));
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    ((n ^ (n >> 16)) as u32 & 0x00FF_FFFF) as f32 / 16_777_215.0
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

/// Smooth 3-octave deterministic fBm field (liquid optical glass, zero cloudy speckle).
#[inline]
fn fbm2(x: f32, y: f32) -> f32 {
    0.68 * noise2(x, y)
        + 0.24 * noise2(x * 1.92 + 11.7, y * 1.92 - 7.3)
        + 0.08 * noise2(x * 3.65 - 4.1, y * 3.65 + 19.2)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrbMood {
    Acoustic,
    Success,
    Paused,
    Error,
}

/// Volumetric iridescent fluid acoustic sphere with Fresnel rim, continuous-SDF orbital
/// rings, and centered Lucide 24x24 vector SVG glyph.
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
    center_icon: Option<Icon>,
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

    let outer_pad = radius * 0.42 + 6.0 * scale;
    let x0 = ((cx - radius - outer_pad).floor() as i32).max(0);
    let x1 = ((cx + radius + outer_pad).ceil() as i32).min(surf.w - 1);
    let y0 = ((cy - radius - outer_pad).floor() as i32).max(0);
    let y1 = ((cy + radius + outer_pad).ceil() as i32).min(surf.h - 1);

    let t_x = phase.cos() * 0.85;
    let t_y = phase.sin() * 0.85;
    let light_mode = pal.light_factor > 0.5;

    for y in y0..=y1 {
        let dy = (y as f32 + 0.5 - cy) / radius;
        for x in x0..=x1 {
            let dx = (x as f32 + 0.5 - cx) / radius;
            let r = dx.hypot(dy);
            if r > 1.44 {
                continue;
            }
            if r >= 0.96 {
                let fall = (1.0 - (r - 0.96) / 0.48).clamp(0.0, 1.0);
                let halo_a = fall * fall * fall * (0.24 + 0.14 * energy);
                if light_mode {
                    surf.blend(x, y, c_primary, halo_a * 0.52);
                } else {
                    surf.screen(x, y, c_primary, halo_a * 0.85);
                }
            }
            if r <= 1.02 {
                let edge_aa = ((1.01 - r) * radius * 0.9).clamp(0.0, 1.0);
                if edge_aa <= 0.002 {
                    continue;
                }
                let z = (1.0 - (r * r).min(1.0)).sqrt();
                let u = dx * (1.18 - 0.22 * z) + t_x * 0.42;
                let v = dy * (1.18 - 0.22 * z) + t_y * 0.42;
                let f1 = fbm2(u * 1.25 + phase * 0.20, v * 1.25 - phase * 0.16);
                let f2 = fbm2(
                    u * 1.65 - phase * 0.18 + f1 * 0.85,
                    v * 1.65 + phase * 0.21 - f1 * 0.75,
                );
                let blend12 = c_primary.lerp_srgb(c_secondary, f1);
                let fluid_col = blend12.lerp_srgb(c_tertiary, (f2 * 0.82).clamp(0.0, 1.0));
                let fresnel = (1.0 - z).powf(2.4);
                let spec_d = (dx + 0.32).hypot(dy + 0.36);
                let spec = (1.0 - spec_d / 0.62).clamp(0.0, 1.0).powf(2.8);

                if light_mode {
                    let depth = 0.14 + 0.34 * f2 + 0.42 * fresnel;
                    surf.blend(x, y, pal.bg_surface, edge_aa * 0.78);
                    surf.blend(x, y, fluid_col, edge_aa * depth * (0.76 + 0.20 * energy));
                    if spec > 0.01 {
                        surf.blend(x, y, Rgb(255, 255, 255), edge_aa * spec * 0.64);
                    }
                } else {
                    let depth = 0.18 + 0.30 * f2 + 0.48 * fresnel;
                    surf.blend(x, y, pal.bg_surface, edge_aa * 0.60);
                    surf.screen(x, y, fluid_col, edge_aa * depth * (0.80 + 0.20 * energy));
                    if spec > 0.01 {
                        surf.screen(x, y, c_core, edge_aa * spec * 0.46);
                    }
                }
            }
        }
    }

    let wob_amp = if matches!(mood, OrbMood::Success | OrbMood::Error) {
        0.0
    } else {
        (2.4 + 3.8 * energy) * scale
    };
    let loops = [
        (1.01f32, 1.0f32, 0.0f32, c_primary, 0.90f32),
        (0.95, -1.0, 2.1, c_tertiary, 0.56),
    ];
    const SEGS: usize = 96;
    let mut pts = [(0.0f32, 0.0f32); SEGS + 1];
    let halo_r = 5.5 * scale;
    let bpad = (radius * 1.15 + wob_amp + halo_r).ceil() as i32;
    let bx0 = (cx as i32 - bpad).max(0);
    let by0 = (cy as i32 - bpad).max(0);
    let bx1 = (cx as i32 + bpad).min(surf.w - 1);
    let by1 = (cy as i32 + bpad).min(surf.h - 1);
    let bw = (bx1 - bx0 + 1).max(1);
    let bh = (by1 - by0 + 1).max(1);
    let mut dist = vec![halo_r + 2.0; (bw * bh) as usize];

    for (rm, dir, off, col, inten) in loops {
        for (i, pt) in pts.iter_mut().enumerate() {
            let th = TAU * (i as f32 / SEGS as f32);
            let w = wob_amp * (2.0 * th + phase * dir + off).sin()
                + wob_amp * 0.45 * (3.0 * th - phase * 1.3 + off).cos();
            let rr = radius * rm + w;
            *pt = (cx + rr * th.cos(), cy + rr * th.sin());
        }
        dist.fill(halo_r + 2.0);
        for seg in pts.windows(2) {
            let (sx0, sy0) = seg[0];
            let (sx1, sy1) = seg[1];
            let p = halo_r + 1.0;
            let lx0 = ((sx0.min(sx1) - p).floor() as i32 - bx0).max(0);
            let lx1 = ((sx0.max(sx1) + p).ceil() as i32 - bx0).min(bw - 1);
            let ly0 = ((sy0.min(sy1) - p).floor() as i32 - by0).max(0);
            let ly1 = ((sy0.max(sy1) + p).ceil() as i32 - by0).min(bh - 1);
            for ly in ly0..=ly1 {
                let py = (by0 + ly) as f32 + 0.5;
                let row = (ly * bw) as usize;
                for lx in lx0..=lx1 {
                    let d = dist_seg((bx0 + lx) as f32 + 0.5, py, sx0, sy0, sx1, sy1);
                    let cell = &mut dist[row + lx as usize];
                    if d < *cell {
                        *cell = d;
                    }
                }
            }
        }
        for ly in 0..bh {
            let y = by0 + ly;
            let row = (ly * bw) as usize;
            for lx in 0..bw {
                let d = dist[row + lx as usize];
                if d >= halo_r {
                    continue;
                }
                let x = bx0 + lx;
                let uh = 1.0 - d / halo_r;
                surf.optical_blend(x, y, col, uh * uh * 0.28 * inten, pal.light_factor);
                let cr = 1.45 * scale;
                if d < cr {
                    let u = 1.0 - d / cr;
                    let aa = u * u * (3.0 - 2.0 * u);
                    surf.optical_blend(x, y, col, aa * 0.85 * inten, pal.light_factor);
                }
                let ir = 0.65 * scale;
                if d < ir && !light_mode {
                    surf.screen(x, y, c_core, (1.0 - d / ir) * 0.58 * inten);
                }
            }
        }
    }

    if let Some(ic) = center_icon {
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

pub fn draw_siri_ribbon(
    surf: &mut Surface<'_>,
    r: RectI,
    wave: &SiriWaveState,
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
                0.30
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
        WaveVisualMode::Paused => 0.24 + wave.noise_amp * 0.48,
        WaveVisualMode::Muted => wave.voice_amp * 0.35,
        _ => (0.20 + wave.voice_amp * 0.80).min(1.0),
    };

    let lobes = [
        SiriLobeSpec {
            color: c0,
            gain: 1.00,
            freqs: [1.55, 2.25, 3.05],
            offsets: [-0.85, 0.12, 0.92],
            speeds: [1.00, -1.28, 0.74],
            alpha_peak: 0.54,
        },
        SiriLobeSpec {
            color: c1,
            gain: 0.86,
            freqs: [1.85, 2.60, 3.45],
            offsets: [-0.42, 0.55, -1.10],
            speeds: [-0.92, 1.18, -0.68],
            alpha_peak: 0.48,
        },
        SiriLobeSpec {
            color: c2,
            gain: 0.72,
            freqs: [2.15, 2.95, 3.80],
            offsets: [0.28, -0.76, 1.05],
            speeds: [1.32, -0.86, 1.12],
            alpha_peak: 0.44,
        },
    ];

    for spec in &lobes {
        let mut prev_y_top = mid_y;
        for dx in 0..w {
            let x = r.left + dx;
            let u = -1.78 + 3.56 * (dx as f32 / (w - 1).max(1) as f32);
            let h_norm = eval_siri_lobe(u, wave.phase, spec);
            let half_h = (h_norm * base_level * spec.gain * max_amp).max(0.0);
            if half_h < 0.35 {
                prev_y_top = mid_y;
                continue;
            }
            let y_top = (mid_y - half_h).max(r.top as f32);
            let y_bot = (mid_y + half_h).min(r.bottom as f32);
            for y in (y_top.floor() as i32)..=(y_bot.ceil() as i32) {
                let dist_center = (y as f32 + 0.5 - mid_y).abs();
                let edge_cov = (half_h + 0.65 - dist_center).clamp(0.0, 1.0);
                if edge_cov <= 0.002 {
                    continue;
                }
                let norm_r = (dist_center / half_h.max(1.0)).clamp(0.0, 1.0);
                let rim = (1.0 - (1.0 - norm_r) * 5.0).clamp(0.0, 1.0);
                let body = 0.28 + 0.42 * (1.0 - norm_r * norm_r);
                let a = edge_cov * (body * spec.alpha_peak + rim * 0.32);
                surf.optical_blend(x, y, spec.color, a, pal.light_factor);
            }
            if dx > 0 && pal.light_factor < 0.5 {
                let crest_y = ((prev_y_top + y_top) * 0.5).round() as i32;
                let crest_b = (2.0 * mid_y - crest_y as f32).round() as i32;
                let ca = (h_norm * base_level * 0.52).min(0.45);
                surf.screen(x, crest_y, pal.wave_highlight, ca);
                surf.screen(x, crest_b, pal.wave_highlight, ca * 0.72);
            }
            prev_y_top = y_top;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn siri_ribbon_and_aura_orb_are_bit_deterministic_in_dark_and_light() {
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
                    Some(Icon::Mic),
                    &pal,
                );
                draw_siri_ribbon(
                    &mut s,
                    RectI::new(108, 28, 212, 112),
                    &wave,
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
