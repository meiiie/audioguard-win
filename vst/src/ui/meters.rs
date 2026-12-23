//! Pure `#![forbid(unsafe_code)]` Studio Audio Instrumentation & Hardware Keycap Renderers.
//!
//! Draws:
//! - Segmented Gain Reduction (GR) precision strip with gravity-weighted Peak-Hold cursor
//! - Micro-LED phosphor indicators (`COUGH` / `HO` & `LIMIT` / `ĐỈNH`)
//! - Smooth A/B audition playback progress bar with live delta label
//! - Tactile physical keycap chips (`Ctrl` `Alt` `N`) in Linear / Teenage Engineering craft

#![forbid(unsafe_code)]

use crate::domain::{HotkeySpec, Lang, MeterBallistics};

use super::color::{Palette, Rgb};
use super::deck_view::{TextAlign, TextSink, TextStyle, scale_px};
use super::surface::{RectI, Surface};

const GR_SEGMENTS: usize = 24;
const GR_MAX_DB: f32 = 36.0;

#[allow(clippy::too_many_arguments)]
fn paint_gr_led_bar(
    surf: &mut Surface<'_>,
    bar_r: RectI,
    meter: &MeterBallistics,
    active: bool,
    s: f32,
    pal: &Palette,
) {
    let bar_w = (bar_r.right - bar_r.left).max(24);
    let gap = (1.5 * s).round().max(1.0) as i32;
    let seg_w = ((bar_w - gap * (GR_SEGMENTS as i32 - 1)) / GR_SEGMENTS as i32).max(2);
    let lit_norm = if active {
        (meter.level_db / GR_MAX_DB).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let peak_norm = if active {
        (meter.peak_hold_db / GR_MAX_DB).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let lit_count = (lit_norm * GR_SEGMENTS as f32).round() as usize;
    let peak_idx = (peak_norm > 0.02)
        .then(|| ((peak_norm * (GR_SEGMENTS - 1) as f32).round() as usize).min(GR_SEGMENTS - 1));
    for i in 0..GR_SEGMENTS {
        let sx = bar_r.left + i as i32 * (seg_w + gap);
        let sr = RectI::new(sx, bar_r.top, sx + seg_w, bar_r.bottom);
        let col = if i >= 18 {
            pal.warn_accent
        } else if i >= 11 {
            pal.wave_cobalt
        } else {
            pal.ok_accent
        };
        let (fill, alpha) = if i < lit_count {
            (col, 0.92)
        } else if peak_idx == Some(i) {
            (col, 1.0)
        } else {
            (pal.border_subtle, 0.45)
        };
        surf.round_rect(sr, 1.5 * s, Some((fill, alpha)), None);
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_status_micro_led(
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    led_r: RectI,
    meter: &MeterBallistics,
    active: bool,
    cough_guard_on: bool,
    voice_lock_on: bool,
    vi: bool,
    dpi: u32,
    pal: &Palette,
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let (led_label, led_glow, led_col, led_fill) = if meter.limit_led > 0.05 {
        (
            if vi { "ĐỈNH" } else { "LIM" },
            meter.limit_led,
            pal.danger_accent,
            pal.danger_soft,
        )
    } else if meter.voice_lock_led > 0.05 {
        (
            if vi { "KHÓA" } else { "LCK" },
            meter.voice_lock_led,
            pal.wave_cobalt,
            pal.accent_soft,
        )
    } else if meter.cough_led > 0.05 || !voice_lock_on {
        (
            if vi { "HO" } else { "CGH" },
            meter.cough_led,
            pal.warn_accent,
            pal.warn_fill,
        )
    } else {
        (
            if vi { "KHÓA" } else { "LCK" },
            0.0,
            pal.wave_cobalt,
            pal.accent_soft,
        )
    };
    let lit = led_glow > 0.08;
    surf.round_rect(
        led_r,
        5.0 * s,
        Some((
            if lit { led_fill } else { pal.bg_surface },
            if lit { 0.72 + 0.28 * led_glow } else { 0.55 },
        )),
        Some((
            if lit { led_col } else { pal.border_subtle },
            1.0 * s,
            if lit { 0.85 } else { 0.45 },
        )),
    );
    let dot_col = if lit {
        led_col
    } else if (cough_guard_on || voice_lock_on) && active {
        if voice_lock_on {
            pal.wave_cobalt
        } else {
            pal.ok_accent
        }
    } else {
        pal.ink_muted
    };
    surf.fill_circle(
        led_r.left as f32 + 7.5 * s,
        (led_r.top + led_r.bottom) as f32 * 0.5,
        2.6 * s,
        dot_col,
        if lit { 1.0 } else { 0.65 },
    );
    txt.draw_text(
        led_label,
        RectI::new(
            led_r.left + sc(12),
            led_r.top,
            led_r.right - sc(2),
            led_r.bottom,
        ),
        TextStyle::Mono,
        if lit { pal.ink_primary } else { pal.ink_muted },
        TextAlign::Center,
        false,
    );
}

/// Paints a sleek studio Gain Reduction segmented LED bar + gravity Peak-Hold pip +
/// `COUGH` / `LIMIT` phosphor micro-LEDs inside the bottom precision deck of the Acoustic Bay.
#[allow(clippy::too_many_arguments)]
pub fn paint_gr_instrument_strip(
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    rect: RectI,
    meter: &MeterBallistics,
    active: bool,
    cough_guard_on: bool,
    voice_lock_on: bool,
    lang: Lang,
    dpi: u32,
    pal: &Palette,
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    surf.round_rect(
        rect,
        7.0 * s,
        Some((pal.bg_track, 0.85)),
        Some((pal.border_subtle, 1.0 * s, 0.55)),
    );
    let pad_x = sc(8);
    let label_r = RectI::new(
        rect.left + pad_x,
        rect.top,
        rect.left + pad_x + sc(30),
        rect.bottom,
    );
    let led_r = RectI::new(
        rect.right - pad_x - sc(48),
        rect.top + sc(3),
        rect.right - pad_x,
        rect.bottom - sc(3),
    );
    let read_r = RectI::new(
        led_r.left - sc(56),
        rect.top,
        led_r.left - sc(4),
        rect.bottom,
    );
    let bar_r = RectI::new(
        label_r.right + sc(4),
        rect.top + sc(6),
        read_r.left - sc(6),
        rect.bottom - sc(6),
    );

    txt.draw_text(
        "GR",
        label_r,
        TextStyle::Mono,
        pal.ink_muted,
        TextAlign::Left,
        false,
    );
    paint_gr_led_bar(surf, bar_r, meter, active, s, pal);

    let gr_txt = if active && meter.level_db >= 0.4 {
        format!("-{:04.1}dB", meter.level_db)
    } else if active {
        " 0.0dB".into()
    } else {
        " --.- ".into()
    };
    txt.draw_text(
        &gr_txt,
        read_r,
        TextStyle::Mono,
        if active && meter.level_db >= 2.0 {
            pal.ink_primary
        } else {
            pal.ink_muted
        },
        TextAlign::Right,
        false,
    );
    paint_status_micro_led(
        surf,
        txt,
        led_r,
        meter,
        active,
        cough_guard_on,
        voice_lock_on,
        lang == Lang::Vi,
        dpi,
        pal,
    );
}

/// Paints a sleek A/B audition playback progress rail inside the bottom strip when playing back.
pub fn paint_audition_playhead_strip(
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    rect: RectI,
    progress: f32,
    is_clean: bool,
    cut_db: f32,
    lang: Lang,
    dpi: u32,
    pal: &Palette,
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let vi = lang == Lang::Vi;
    let accent = if is_clean {
        pal.ok_accent
    } else {
        pal.warn_accent
    };

    surf.round_rect(
        rect,
        7.0 * s,
        Some((pal.bg_track, 0.88)),
        Some((accent, 1.0 * s, 0.45)),
    );
    let tag_r = RectI::new(rect.left + sc(8), rect.top, rect.left + sc(52), rect.bottom);
    let val_r = RectI::new(
        rect.right - sc(62),
        rect.top,
        rect.right - sc(8),
        rect.bottom,
    );
    let track_r = RectI::new(
        tag_r.right + sc(4),
        rect.top + sc(7),
        val_r.left - sc(6),
        rect.bottom - sc(7),
    );

    txt.draw_text(
        if is_clean {
            if vi { "LỌC" } else { "CLN" }
        } else if vi {
            "GỐC"
        } else {
            "RAW"
        },
        tag_r,
        TextStyle::Mono,
        if is_clean { pal.ok_ink } else { pal.warn_ink },
        TextAlign::Left,
        false,
    );

    surf.round_rect(track_r, 3.0 * s, Some((pal.border_subtle, 0.55)), None);
    let fill_w = ((track_r.right - track_r.left) as f32 * progress.clamp(0.0, 1.0)).round() as i32;
    if fill_w > 2 {
        surf.round_rect(
            RectI::new(
                track_r.left,
                track_r.top,
                track_r.left + fill_w,
                track_r.bottom,
            ),
            3.0 * s,
            Some((accent, 0.94)),
            None,
        );
    }
    let badge = if is_clean {
        format!("-{cut_db:04.1}dB")
    } else {
        format!("{:3.0}%", progress.clamp(0.0, 1.0) * 100.0)
    };
    txt.draw_text(
        &badge,
        val_r,
        TextStyle::Mono,
        pal.ink_primary,
        TextAlign::Right,
        false,
    );
}

/// Paints tactile physical hardware keycaps (`Ctrl` `Alt` `N`) right-aligned inside `rect`.
#[allow(clippy::too_many_arguments)]
pub fn paint_hotkey_keycaps(
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    rect: RectI,
    spec: HotkeySpec,
    hovered: bool,
    dpi: u32,
    pal: &Palette,
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let tokens = spec.keycap_tokens();
    let gap = sc(4);
    let cap_h = (rect.bottom - rect.top).min(sc(24));
    let cy_top = rect.top + ((rect.bottom - rect.top - cap_h) / 2);

    let widths: Vec<i32> = tokens
        .iter()
        .map(|tok| {
            let chars = tok.chars().count() as i32;
            sc((chars * 7 + 12).max(22))
        })
        .collect();
    let total_w: i32 = widths.iter().sum::<i32>() + gap * (tokens.len().saturating_sub(1) as i32);
    let mut x = (rect.right - total_w).max(rect.left);

    for (tok, cw) in tokens.iter().zip(widths) {
        let cap_r = RectI::new(x, cy_top, (x + cw).min(rect.right), cy_top + cap_h);
        // Subtle 1px bottom keycap thickness shadow (Teenage Engineering / Linear hardware feel)
        let shadow_r = RectI::new(
            cap_r.left,
            cap_r.top + sc(1),
            cap_r.right,
            cap_r.bottom + sc(1),
        );
        surf.round_rect(shadow_r, 5.5 * s, Some((pal.border_strong, 0.45)), None);
        surf.round_rect(
            cap_r,
            5.5 * s,
            Some((
                if hovered {
                    pal.bg_hover
                } else {
                    pal.bg_surface
                },
                0.98,
            )),
            Some((
                if hovered {
                    pal.accent_fill
                } else {
                    pal.border_strong
                },
                1.0 * s,
                if hovered { 0.85 } else { 0.72 },
            )),
        );
        txt.draw_text(
            tok,
            cap_r,
            TextStyle::Mono,
            if hovered {
                pal.ink_primary
            } else {
                pal.ink_secondary
            },
            TextAlign::Center,
            false,
        );
        x += cw + gap;
    }
}

/// Paints a small solid color dot (used for status indicators).
pub fn paint_status_dot(surf: &mut Surface<'_>, cx: f32, cy: f32, r: f32, col: Rgb) {
    surf.fill_circle(cx, cy, r, col, 0.95);
}
