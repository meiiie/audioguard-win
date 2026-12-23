//! Pure `#![forbid(unsafe_code)]` reusable control primitives for Deck & Settings views.

use crate::domain::HotkeySlot;

use super::color::Palette;
use super::deck_view::{HitTarget, TextAlign, TextSink, TextStyle, draw_focus_ring, scale_px};
use super::state::{BtnId, DeckModel};
use super::surface::{RectI, Surface};

#[allow(clippy::too_many_arguments)]
pub fn paint_pill_btn(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    id: BtnId,
    rect: RectI,
    label: &str,
    active: bool,
    warn: bool,
    dpi: u32,
    pal: &Palette,
) {
    let s = dpi as f32 / 96.0;
    hits.push(HitTarget { id, rect });
    let hov = m.hover_btn == Some(id);
    let (bg, fg, border) = if active {
        (
            if hov {
                pal.accent_hover
            } else {
                pal.accent_fill
            },
            pal.ink_on_accent,
            None,
        )
    } else if warn {
        (
            pal.warn_fill,
            pal.warn_ink,
            Some((pal.warn_accent, 1.0 * s, 0.5)),
        )
    } else {
        (
            if hov { pal.bg_hover } else { pal.bg_track },
            pal.ink_primary,
            Some((
                if hov {
                    pal.border_strong
                } else {
                    pal.border_subtle
                },
                1.0 * s,
                0.85,
            )),
        )
    };
    surf.round_rect(rect, 9.0 * s, Some((bg, 1.0)), border);
    if m.focus_btn == Some(id) {
        draw_focus_ring(surf, rect, 9.0 * s, s, pal);
    }
    txt.draw_text(
        label,
        rect,
        TextStyle::MicroBold,
        fg,
        TextAlign::Center,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn paint_compact_choice(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    id: BtnId,
    rect: RectI,
    label: &str,
    dpi: u32,
    pal: &Palette,
) {
    let s = dpi as f32 / 96.0;
    hits.push(HitTarget { id, rect });
    let hov = m.hover_btn == Some(id);
    surf.round_rect(
        rect,
        9.0 * s,
        Some((if hov { pal.bg_hover } else { pal.bg_track }, 1.0)),
        Some((
            if hov {
                pal.border_strong
            } else {
                pal.border_subtle
            },
            1.0 * s,
            0.85,
        )),
    );
    if m.focus_btn == Some(id) {
        draw_focus_ring(surf, rect, 9.0 * s, s, pal);
    }
    txt.draw_text(
        label,
        rect,
        TextStyle::MicroBold,
        if hov {
            pal.ink_primary
        } else {
            pal.ink_secondary
        },
        TextAlign::Center,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn paint_segmented_row(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    top_y: i32,
    pad: i32,
    w: i32,
    dpi: u32,
    pal: &Palette,
    section_label: &str,
    spring_pos: f32,
    active_idx: usize,
    items: &[(BtnId, &str)],
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let count = items.len().max(1);

    txt.draw_text(
        section_label,
        RectI::new(pad + sc(2), top_y, w - pad, top_y + sc(22)),
        TextStyle::LabelSm,
        pal.ink_secondary,
        TextAlign::Left,
        false,
    );

    let track_r = RectI::new(pad, top_y + sc(26), w - pad, top_y + sc(72));
    surf.round_rect(
        track_r,
        13.0 * s,
        Some((pal.bg_track, 1.0)),
        Some((pal.border_subtle, 1.0 * s, 0.85)),
    );

    let inset = sc(4);
    let inner_w = track_r.width() - inset * 2;
    let seg_w = inner_w as f32 / count as f32;
    let max_idx = (count - 1) as f32;
    let thumb_left = track_r.left as f32 + inset as f32 + spring_pos.clamp(0.0, max_idx) * seg_w;
    let thumb_r = RectI::new(
        thumb_left.round() as i32,
        track_r.top + inset,
        (thumb_left + seg_w).round() as i32,
        track_r.bottom - inset,
    );
    surf.elevated_pill(
        thumb_r,
        9.5 * s,
        pal.bg_selected,
        Some((pal.border_strong, 0.7)),
        pal,
        5.0 * s,
        s,
    );

    let text_style = if count >= 4 {
        TextStyle::MicroBold
    } else {
        TextStyle::Control
    };
    for (idx, &(id, label)) in items.iter().enumerate() {
        let sx0 = track_r.left + inset + (idx as f32 * seg_w).round() as i32;
        let sx1 = track_r.left + inset + ((idx + 1) as f32 * seg_w).round() as i32;
        let seg_r = RectI::new(sx0, track_r.top + inset, sx1, track_r.bottom - inset);
        hits.push(HitTarget { id, rect: seg_r });

        let hov = m.hover_btn == Some(id);
        if hov && idx != active_idx {
            surf.round_rect(seg_r, 9.0 * s, Some((pal.bg_hover, 0.48)), None);
        }
        if m.focus_btn == Some(id) {
            draw_focus_ring(surf, seg_r, 9.5 * s, s, pal);
        }
        let col = if idx == active_idx || hov {
            pal.ink_primary
        } else {
            pal.ink_secondary
        };
        txt.draw_text(label, seg_r, text_style, col, TextAlign::Center, false);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn paint_feature_bar(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    top_y: i32,
    pad: i32,
    w: i32,
    dpi: u32,
    pal: &Palette,
    vi: bool,
    dic_on: bool,
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let bar_r = RectI::new(pad, top_y, w - pad, top_y + sc(50));
    surf.round_rect(
        bar_r,
        12.0 * s,
        Some((pal.bg_surface, 0.96)),
        Some((pal.border_subtle, 1.0 * s, 0.85)),
    );
    let cg_r = RectI::new(
        bar_r.left + sc(8),
        bar_r.top + sc(9),
        bar_r.left + sc(136),
        bar_r.bottom - sc(9),
    );
    hits.push(HitTarget {
        id: BtnId::QuickCoughGuard,
        rect: cg_r,
    });
    let hov_cg = m.hover_btn == Some(BtnId::QuickCoughGuard);
    let (cg_bg, cg_fg) = if m.control.cough_guard {
        (pal.ok_fill, pal.ok_ink)
    } else {
        (
            if hov_cg { pal.bg_hover } else { pal.bg_track },
            pal.ink_secondary,
        )
    };
    surf.round_rect(cg_r, 8.0 * s, Some((cg_bg, 1.0)), None);
    if m.focus_btn == Some(BtnId::QuickCoughGuard) {
        draw_focus_ring(surf, cg_r, 8.0 * s, s, pal);
    }
    let cg_lbl = match (vi, m.control.cough_guard) {
        (true, true) => "Chặn ho: Bật",
        (true, false) => "Chặn ho: Tắt",
        (false, true) => "Cough: On",
        (false, false) => "Cough: Off",
    };
    txt.draw_text(
        cg_lbl,
        cg_r,
        TextStyle::MicroBold,
        cg_fg,
        TextAlign::Center,
        false,
    );

    let model_tag = if m.control.model_slot == 1 && m.settings.has_h4_models {
        "H4 Beta"
    } else {
        "DFN3-LL"
    };
    let right_info = if dic_on {
        if vi {
            format!("{model_tag} · Ấn/giữ F8 để gõ")
        } else {
            format!("{model_tag} · Tap/hold F8 to type")
        }
    } else if vi {
        format!(
            "{model_tag} · {} bật F8",
            m.settings
                .prefs
                .hotkey(HotkeySlot::ToggleDictate)
                .format_label()
        )
    } else {
        format!(
            "{model_tag} · {} voice F8",
            m.settings
                .prefs
                .hotkey(HotkeySlot::ToggleDictate)
                .format_label()
        )
    };
    txt.draw_text(
        &right_info,
        RectI::new(
            cg_r.right + sc(8),
            bar_r.top,
            bar_r.right - sc(10),
            bar_r.bottom,
        ),
        TextStyle::Micro,
        pal.ink_muted,
        TextAlign::Right,
        false,
    );
}
