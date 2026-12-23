//! Hybrid The Wiii Lab calibrated vertical spectrum bars + SiriWave-9 volumetric ribbons.

#![forbid(unsafe_code)]

use std::f32::consts::TAU;

use super::color::{Palette, Rgb};
pub use super::orb::{OrbCenter, OrbMood, draw_aura_orb};
pub use super::surface::{RectI, Surface};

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

#[allow(clippy::too_many_arguments)]
fn paint_spectrum_bars(
    surf: &mut Surface<'_>,
    r: RectI,
    w: i32,
    mid_y: f32,
    max_amp: f32,
    base_level: f32,
    phase: f32,
    c0: Rgb,
    real_bands: Option<&[f32; 37]>,
    pal: &Palette,
) {
    let bar_count = 37i32;
    let step_x = (w as f32) / (bar_count as f32 + 1.0);
    let bar_hw = (step_x * 0.17).clamp(1.0, 1.9);
    for bi in 0..bar_count {
        let u = -1.78 + 3.56 * ((bi as f32 + 0.5) / bar_count as f32);
        let env = siri_att(u * 0.85);
        let (bar_level, bar_col, bar_a) = if let Some(bands) = real_bands {
            let idx = (((bi - 18).unsigned_abs() as usize).min(18) * 2).min(36);
            let e = bands[idx].clamp(0.0, 1.0);
            let col = if e > 0.16 {
                pal.ink_muted.lerp_srgb(c0, (e * 1.15).min(0.85))
            } else {
                pal.ink_muted
            };
            (e * (0.45 + 0.55 * env), col, (0.10 + 0.42 * e).min(0.50))
        } else {
            let mod_h = (0.35
                + 0.42 * (u * 3.1 - phase * 1.15).sin().abs()
                + 0.23 * (u * 5.7 + phase * 0.85).cos().abs())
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
                let cov = (bar_hw + 0.5 - (x as f32 + 0.5 - bx).abs()).clamp(0.0, 1.0) * cap_y;
                if cov > 0.01 {
                    surf.blend(x, y, bar_col, cov * bar_a);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_siri_lobe(
    surf: &mut Surface<'_>,
    r: RectI,
    max_cols: usize,
    inv_w: f32,
    mid_y: f32,
    max_amp: f32,
    base_level: f32,
    phase: f32,
    spec: &SiriLobeSpec,
    pal: &Palette,
) {
    let (mut half_hs, mut inv_hhs, mut h_norms) = ([0.0f32; 1024], [0.0f32; 1024], [0.0f32; 1024]);
    let mut lobe_max_h = 0.0f32;
    for dx in 0..max_cols {
        let u = -1.78 + 3.56 * (dx as f32 * inv_w);
        let hn = eval_siri_lobe(u, phase, spec);
        let hh = (hn * base_level * spec.gain * max_amp).max(0.0);
        h_norms[dx] = hn;
        half_hs[dx] = hh;
        inv_hhs[dx] = if hh >= 0.35 { 1.0 / hh.max(1.0) } else { 0.0 };
        lobe_max_h = lobe_max_h.max(hh);
    }
    if lobe_max_h < 0.35 {
        return;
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
            let a =
                edge_cov * ((0.28 + 0.42 * (1.0 - norm_r * norm_r)) * spec.alpha_peak + rim * 0.30);
            surf.optical_blend(r.left + dx as i32, y, spec.color, a, pal.light_factor);
        }
    }
    if pal.light_factor < 0.5 {
        for dx in 1..max_cols {
            if half_hs[dx] < 0.35 {
                continue;
            }
            let y_top = (mid_y - half_hs[dx]).max(r.top as f32);
            let prev_top = (mid_y - half_hs[dx - 1]).max(r.top as f32);
            let crest_y = ((prev_top + y_top) * 0.5).round() as i32;
            let crest_b = (2.0 * mid_y - crest_y as f32).round() as i32;
            let ca = (h_norms[dx] * base_level * 0.52).min(0.45);
            let x = r.left + dx as i32;
            surf.screen(x, crest_y, pal.wave_highlight, ca);
            surf.screen(x, crest_b, pal.wave_highlight, ca * 0.72);
        }
    }
}

pub fn draw_siri_ribbon(
    surf: &mut Surface<'_>,
    r: RectI,
    wave: &SiriWaveState,
    real_bands: Option<&[f32; 37]>,
    mode: WaveVisualMode,
    pal: &Palette,
) {
    let (w, h) = (r.width().max(8), r.height().max(8));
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
        surf.blend(
            r.left + dx,
            y_h,
            horiz_col,
            fade * fade
                * if mode == WaveVisualMode::Muted {
                    0.45
                } else {
                    0.28
                },
        );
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
    paint_spectrum_bars(
        surf, r, w, mid_y, max_amp, base_level, wave.phase, c0, real_bands, pal,
    );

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
    for spec in &lobes {
        paint_siri_lobe(
            surf, r, max_cols, inv_w, mid_y, max_amp, base_level, wave.phase, spec, pal,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::brand::NekoPose;

    #[test]
    fn siri_ribbon_and_neko_aura_orb_are_bit_deterministic_in_dark_and_light() {
        for pal in [Palette::dark(), Palette::light()] {
            let (mut buf_a, mut buf_b) = (vec![0u32; 220 * 140], vec![0u32; 220 * 140]);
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
