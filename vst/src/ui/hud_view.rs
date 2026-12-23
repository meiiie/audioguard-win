//! Per-pixel alpha floating corner HUD compositor (`#![forbid(unsafe_code)]`).

use super::deck_view::{TextAlign, TextSink, TextStyle, scale_px};
use super::i18n::deck_strings;
use super::state::DeckModel;
use super::surface::{RectI, Surface};

pub const HUD_W: i32 = 286;
pub const HUD_H: i32 = 46;

pub fn paint_hud(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    dpi: u32,
    layered_alpha: bool,
) {
    let pal = m.palette();
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let str_t = deck_strings(m.lang);

    if layered_alpha {
        surf.px.fill(0);
    } else {
        surf.clear(pal.bg_canvas, 0xFF);
    }

    let r = RectI::new(sc(2), sc(2), surf.w - sc(2), surf.h - sc(2));
    let (dot_col, border_col, label) = if m.control.muted {
        (pal.danger_accent, pal.danger_accent, str_t.hud_muted)
    } else if !m.control.enabled {
        (pal.warn_accent, pal.warn_accent, str_t.hud_paused)
    } else {
        let mode_lbl = match m.control.mode {
            0 => str_t.status_voice,
            1 => str_t.status_balanced,
            2 => str_t.status_singing,
            _ => str_t.status_singing_v7,
        };
        (pal.ok_accent, pal.border_strong, mode_lbl)
    };

    let bg = if m.control.muted {
        pal.danger_soft
    } else {
        pal.bg_surface
    };
    let rad = (r.height() as f32) * 0.5;
    if layered_alpha {
        surf.round_rect_layered(r, rad, Some((bg, 0.94)), Some((border_col, 1.1 * s, 0.72)));
        surf.fill_circle_layered(
            r.left as f32 + 20.0 * s,
            (r.top + r.bottom) as f32 * 0.5,
            4.5 * s,
            dot_col,
            0.96,
        );
    } else {
        surf.round_rect(r, rad, Some((bg, 1.0)), Some((border_col, 1.1 * s, 0.78)));
        surf.fill_circle(
            r.left as f32 + 20.0 * s,
            (r.top + r.bottom) as f32 * 0.5,
            4.5 * s,
            dot_col,
            0.96,
        );
    }

    txt.draw_text(
        label,
        RectI::new(r.left + sc(34), r.top, r.right - sc(16), r.bottom),
        TextStyle::Control,
        if m.control.muted {
            pal.danger_ink
        } else {
            pal.ink_primary
        },
        TextAlign::Left,
        false,
    );
}
