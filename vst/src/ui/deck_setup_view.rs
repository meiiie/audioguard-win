//! Pure `#![forbid(unsafe_code)]` Guided Setup Checklist view renderer.

#![forbid(unsafe_code)]

use super::color::Palette;
use super::deck_onboarding::{paint_step_dots, paint_utility_header};
use super::deck_view::{HitTarget, TextAlign, TextSink, TextStyle, draw_focus_ring, scale_px};
use super::i18n::{DeckStrings, deck_strings};
use super::state::{BtnId, DeckModel};
use super::surface::{RectI, Surface};
use super::svg::{self, Icon};

struct SetupRowSpec {
    id: BtnId,
    icon: Icon,
    title: &'static str,
    sub: &'static str,
    ok: bool,
    badge: &'static str,
}

fn build_setup_rows(m: &DeckModel, str_t: DeckStrings) -> [SetupRowSpec; 3] {
    let (plug_sub, plug_badge) = if m.sys.eq_apo_connected {
        (str_t.row_plugin_ok, str_t.badge_connected)
    } else if m.sys.obs_connected {
        (str_t.row_plugin_obs, str_t.badge_obs_ready)
    } else {
        (str_t.row_plugin_need, str_t.badge_connect)
    };
    [
        SetupRowSpec {
            id: BtnId::SetupRowModels,
            icon: Icon::Sparkles,
            title: str_t.row_model_title,
            sub: if m.sys.models_ready {
                str_t.row_model_ok
            } else {
                str_t.row_model_need
            },
            ok: m.sys.models_ready,
            badge: if m.sys.models_ready {
                str_t.badge_ready
            } else {
                str_t.badge_install
            },
        },
        SetupRowSpec {
            id: BtnId::SetupRowDriver,
            icon: Icon::Sliders,
            title: str_t.row_driver_title,
            sub: if m.sys.eq_apo_installed && m.sys.eq_apo_mic_hooked {
                str_t.row_driver_ok
            } else if m.sys.eq_apo_installed {
                str_t.row_driver_need_mic
            } else {
                str_t.row_driver_need
            },
            ok: m.sys.eq_apo_installed && m.sys.eq_apo_mic_hooked,
            badge: if m.sys.eq_apo_installed && m.sys.eq_apo_mic_hooked {
                str_t.badge_configure
            } else if m.sys.eq_apo_installed {
                str_t.badge_hook_mic
            } else {
                str_t.badge_download
            },
        },
        SetupRowSpec {
            id: BtnId::SetupRowPlugin,
            icon: Icon::ShieldCheck,
            title: str_t.row_plugin_title,
            sub: plug_sub,
            ok: m.sys.eq_apo_connected || m.sys.obs_connected,
            badge: plug_badge,
        },
    ]
}

#[allow(clippy::too_many_arguments)]
fn paint_setup_header(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    pad: i32,
    w: i32,
    dpi: u32,
    pal: &Palette,
    str_t: DeckStrings,
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let back_r = RectI::new(pad - sc(4), sc(14), pad + sc(84), sc(42));
    hits.push(HitTarget {
        id: BtnId::SetupBack,
        rect: back_r,
    });
    if m.hover_btn == Some(BtnId::SetupBack) {
        surf.round_rect(back_r, 8.0 * s, Some((pal.bg_hover, 0.9)), None);
    }
    if m.focus_btn == Some(BtnId::SetupBack) {
        draw_focus_ring(surf, back_r, 8.0 * s, s, pal);
    }
    svg::draw_icon(
        surf,
        Icon::ChevronLeft,
        back_r.left as f32 + 12.0 * s,
        (back_r.top + back_r.bottom) as f32 * 0.5,
        14.0 * s,
        1.7 * s,
        pal.ink_secondary,
        0.92,
    );
    txt.draw_text(
        str_t.back,
        RectI::new(
            back_r.left + sc(22),
            back_r.top,
            back_r.right,
            back_r.bottom,
        ),
        TextStyle::Body,
        if m.hover_btn == Some(BtnId::SetupBack) {
            pal.ink_primary
        } else {
            pal.ink_secondary
        },
        TextAlign::Left,
        false,
    );
    txt.draw_text(
        str_t.setup_title,
        RectI::new(pad, sc(56), w - pad, sc(92)),
        TextStyle::DisplayLg,
        pal.ink_primary,
        TextAlign::Left,
        false,
    );
    txt.draw_text(
        str_t.setup_sub,
        RectI::new(pad, sc(96), w - pad, sc(140)),
        TextStyle::Body,
        pal.ink_secondary,
        TextAlign::Left,
        true,
    );
}

#[allow(clippy::too_many_arguments)]
fn paint_setup_row(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    row: &SetupRowSpec,
    rr: RectI,
    dpi: u32,
    pal: &Palette,
    working_lbl: &str,
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    hits.push(HitTarget {
        id: row.id,
        rect: rr,
    });
    let hov = m.hover_btn == Some(row.id);
    surf.elevated_pill(
        rr,
        14.0 * s,
        if hov { pal.bg_hover } else { pal.bg_surface },
        Some((
            if hov {
                pal.border_strong
            } else {
                pal.border_subtle
            },
            0.9,
        )),
        pal,
        6.0 * s,
        s,
    );
    if hov && m.pointer_in_window {
        surf.pointer_spotlight(
            rr,
            14.0 * s,
            m.pointer_x.value * s,
            m.pointer_y.value * s,
            84.0 * s,
            pal.wave_cobalt,
            0.10,
        );
    }
    if m.focus_btn == Some(row.id) {
        draw_focus_ring(surf, rr, 14.0 * s, s, pal);
    }
    let (ic_cx, ic_cy) = (rr.left as f32 + 28.0 * s, (rr.top + rr.bottom) as f32 * 0.5);
    let (med_bg, med_fg, med_ic) = if row.ok {
        (pal.ok_fill, pal.ok_ink, Icon::Check)
    } else {
        (pal.accent_soft, pal.wave_cobalt, row.icon)
    };
    surf.fill_circle(ic_cx, ic_cy, 15.0 * s, med_bg, 0.95);
    svg::draw_icon(surf, med_ic, ic_cx, ic_cy, 15.0 * s, 1.85 * s, med_fg, 0.96);

    let busy =
        m.action_busy == Some(row.id) || (m.action_busy == Some(BtnId::SetupAutoAll) && !row.ok);
    let badge_r = RectI::new(
        rr.right - sc(92),
        rr.top + sc(28),
        rr.right - sc(14),
        rr.bottom - sc(28),
    );
    let (bbg, bfg, lbl) = if busy {
        (pal.warn_fill, pal.warn_ink, working_lbl)
    } else if row.ok {
        (pal.ok_fill, pal.ok_ink, row.badge)
    } else {
        (pal.accent_soft, pal.wave_cobalt, row.badge)
    };
    surf.round_rect(badge_r, 12.0 * s, Some((bbg, 0.95)), None);
    txt.draw_text(
        lbl,
        badge_r,
        TextStyle::MicroBold,
        bfg,
        TextAlign::Center,
        false,
    );
    txt.draw_text(
        row.title,
        RectI::new(
            rr.left + sc(54),
            rr.top + sc(13),
            badge_r.left - sc(8),
            rr.top + sc(38),
        ),
        TextStyle::Control,
        pal.ink_primary,
        TextAlign::Left,
        false,
    );
    txt.draw_text(
        row.sub,
        RectI::new(
            rr.left + sc(54),
            rr.top + sc(39),
            badge_r.left - sc(8),
            rr.bottom - sc(6),
        ),
        TextStyle::Micro,
        pal.ink_secondary,
        TextAlign::Left,
        true,
    );
}

#[allow(clippy::too_many_arguments)]
fn paint_setup_cta_and_footer(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    pad: i32,
    w: i32,
    dpi: u32,
    pal: &Palette,
    str_t: DeckStrings,
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let busy_any = m.action_busy.is_some();
    let cta_r = RectI::new(pad, sc(436), w - pad, sc(482));
    let cta_id = if m.sys.all_ready() {
        BtnId::SetupDone
    } else {
        BtnId::SetupAutoAll
    };
    hits.push(HitTarget {
        id: cta_id,
        rect: cta_r,
    });
    let (cta_col, cta_border, cta_elev) = if busy_any {
        (pal.bg_hover, Some((pal.border_subtle, 0.95)), 0.0)
    } else if m.hover_btn == Some(cta_id) {
        (pal.accent_hover, None, 10.0 * s)
    } else {
        (pal.accent_fill, None, 10.0 * s)
    };
    surf.elevated_pill(cta_r, 12.0 * s, cta_col, cta_border, pal, cta_elev, s);
    if m.focus_btn == Some(cta_id) {
        draw_focus_ring(surf, cta_r, 12.0 * s, s, pal);
    }
    let cta_lbl = if busy_any {
        str_t.setup_auto_busy
    } else if m.sys.all_ready() {
        str_t.setup_done_ready
    } else {
        str_t.setup_auto_cta
    };
    txt.draw_text(
        cta_lbl,
        cta_r,
        TextStyle::Control,
        if busy_any {
            pal.ink_secondary
        } else {
            pal.ink_on_accent
        },
        TextAlign::Center,
        false,
    );
    paint_setup_toast_or_skip(m, surf, txt, hits, pad, w, dpi, pal, str_t, busy_any);
}

#[allow(clippy::too_many_arguments)]
fn paint_setup_toast_or_skip(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    pad: i32,
    w: i32,
    dpi: u32,
    pal: &Palette,
    str_t: DeckStrings,
    busy_any: bool,
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    if !m.toast_text.is_empty() {
        let toast_r = RectI::new(pad, sc(494), w - pad, sc(536));
        let (tbg, tborder, tink) = if busy_any {
            (pal.accent_soft, pal.wave_cobalt, pal.ink_primary)
        } else if m.toast_ok {
            (pal.ok_fill, pal.ok_accent, pal.ok_ink)
        } else {
            (pal.warn_fill, pal.warn_accent, pal.warn_ink)
        };
        surf.round_rect(
            toast_r,
            10.0 * s,
            Some((tbg, 0.96)),
            Some((tborder, 1.0 * s, 0.55)),
        );
        let wrap = m.toast_text.chars().count() > 50;
        let dy = if wrap { sc(4) } else { 0 };
        txt.draw_text(
            &m.toast_text,
            RectI::new(
                toast_r.left + sc(10),
                toast_r.top + dy,
                toast_r.right - sc(10),
                toast_r.bottom - dy,
            ),
            TextStyle::Micro,
            tink,
            TextAlign::Center,
            wrap,
        );
    } else if !m.sys.all_ready() {
        let skip_r = RectI::new(w / 2 - sc(112), sc(494), w / 2 + sc(112), sc(524));
        hits.push(HitTarget {
            id: BtnId::SetupDone,
            rect: skip_r,
        });
        if m.focus_btn == Some(BtnId::SetupDone) {
            draw_focus_ring(surf, skip_r, 8.0 * s, s, pal);
        }
        txt.draw_text(
            str_t.setup_done_later,
            skip_r,
            TextStyle::Body,
            if m.hover_btn == Some(BtnId::SetupDone) {
                pal.ink_primary
            } else {
                pal.ink_secondary
            },
            TextAlign::Center,
            false,
        );
    } else {
        paint_step_dots(surf, hits, w as f32 * 0.5, sc(520) as f32, s, false, pal);
    }
}

pub fn paint_setup(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    dpi: u32,
    pal: &Palette,
) {
    let w = surf.w;
    let sc = |v: i32| scale_px(v, dpi);
    let pad = sc(24);
    let str_t = deck_strings(m.lang);

    paint_utility_header(m, surf, txt, hits, w, dpi, pal);
    paint_setup_header(m, surf, txt, hits, pad, w, dpi, pal, str_t);

    let rows = build_setup_rows(m, str_t);
    let row_h = sc(82);
    for (i, row) in rows.iter().enumerate() {
        let y = sc(150) + i as i32 * (row_h + sc(11));
        paint_setup_row(
            m,
            surf,
            txt,
            hits,
            row,
            RectI::new(pad, y, w - pad, y + row_h),
            dpi,
            pal,
            str_t.badge_working,
        );
    }
    paint_setup_cta_and_footer(m, surf, txt, hits, pad, w, dpi, pal, str_t);
}
