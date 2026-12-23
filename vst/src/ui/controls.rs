//! Pure `#![forbid(unsafe_code)]` reusable control primitives for Deck & Settings views.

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
    _dic_on: bool,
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

    let gap = sc(6);
    let inner_l = bar_r.left + sc(8);
    let inner_r = bar_r.right - sc(8);
    let cy0 = bar_r.top + sc(9);
    let cy1 = bar_r.bottom - sc(9);
    let strict_w = sc(100);
    let model_w = sc(114);
    let r_strict = RectI::new(inner_l, cy0, inner_l + strict_w, cy1);
    let r_model = RectI::new(inner_r - model_w, cy0, inner_r, cy1);
    let r_vlock = RectI::new(r_strict.right + gap, cy0, r_model.left - gap, cy1);

    // 1. Strict Non-Speech Gate chip
    let strict_lbl = match (vi, m.control.strict_gate) {
        (true, true) => "Lọc gắt: Bật",
        (true, false) => "Lọc gắt",
        (false, true) => "Strict: On",
        (false, false) => "Strict Gate",
    };
    paint_chip(
        m,
        surf,
        txt,
        hits,
        BtnId::QuickStrictGate,
        r_strict,
        strict_lbl,
        m.control.strict_gate,
        false,
        dpi,
        pal,
    );

    // 2. CP-TSE Voice Lock chip ("Chỉ giọng bạn")
    let vlock_lbl = match (vi, m.control.voice_lock, m.settings.has_voiceprint) {
        (true, true, _) => "Chỉ giọng bạn ✓",
        (true, false, true) => "Chỉ giọng bạn",
        (true, false, false) => "Khóa giọng (5s)",
        (false, true, _) => "Voice Lock ✓",
        (false, false, true) => "Voice Lock",
        (false, false, false) => "Voice Lock (5s)",
    };
    paint_chip(
        m,
        surf,
        txt,
        hits,
        BtnId::QuickVoiceLock,
        r_vlock,
        vlock_lbl,
        m.control.voice_lock,
        !m.settings.has_voiceprint && m.hover_btn == Some(BtnId::QuickVoiceLock),
        dpi,
        pal,
    );

    // 3. Active Engine Core badge (cycles installed Stock / H4 / P47_C1 / P47_B1)
    let slot = m.settings.effective_slot(m.control.model_slot);
    let model_lbl = if vi {
        format!("Lõi: {}", slot.short_tag())
    } else {
        format!("Core: {}", slot.short_tag())
    };
    paint_chip(
        m,
        surf,
        txt,
        hits,
        BtnId::SetModelSlot,
        r_model,
        &model_lbl,
        slot.is_p47(),
        false,
        dpi,
        pal,
    );
}

#[allow(clippy::too_many_arguments)]
fn paint_chip(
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
            pal.ok_fill,
            pal.ok_ink,
            Some((pal.ok_accent, 1.0 * s, 0.55)),
        )
    } else if warn {
        (
            pal.warn_fill,
            pal.warn_ink,
            Some((pal.warn_accent, 1.0 * s, 0.45)),
        )
    } else {
        (
            if hov { pal.bg_hover } else { pal.bg_track },
            if hov {
                pal.ink_primary
            } else {
                pal.ink_secondary
            },
            Some((
                if hov {
                    pal.border_strong
                } else {
                    pal.border_subtle
                },
                1.0 * s,
                0.75,
            )),
        )
    };
    surf.round_rect(rect, 8.0 * s, Some((bg, 1.0)), border);
    if m.focus_btn == Some(id) {
        draw_focus_ring(surf, rect, 8.0 * s, s, pal);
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
