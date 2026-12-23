//! Pure `#![forbid(unsafe_code)]` onboarding views (Welcome + utility header + A/B audition bar).

#![forbid(unsafe_code)]

use super::brand::{NekoPose, natural_blink_envelope};
use super::color::{Palette, Rgb};
pub use super::deck_setup_view::paint_setup;
use super::deck_view::{HitTarget, TextAlign, TextSink, TextStyle, draw_focus_ring, scale_px};
use super::i18n::deck_strings;
use super::state::{AuditionUi, BtnId, DeckModel};
use super::surface::{RectI, Surface};
use super::svg::{self, Icon};
use super::wave::{OrbCenter, OrbMood, draw_aura_orb};

/// Top utility pill cluster (`VI/EN` + `Sun/Moon`) shared quietly across all views.
pub fn paint_utility_header(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    w: i32,
    dpi: u32,
    pal: &Palette,
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let top = sc(14);
    let bh = sc(28);
    let r_pad = sc(20);

    let theme_r = RectI::new(w - r_pad - sc(30), top, w - r_pad, top + bh);
    let lang_r = RectI::new(
        theme_r.left - sc(6) - sc(36),
        top,
        theme_r.left - sc(6),
        top + bh,
    );
    hits.push(HitTarget {
        id: BtnId::ToggleLang,
        rect: lang_r,
    });
    hits.push(HitTarget {
        id: BtnId::ToggleTheme,
        rect: theme_r,
    });

    for (id, rect) in [(BtnId::ToggleLang, lang_r), (BtnId::ToggleTheme, theme_r)] {
        let hovered = m.hover_btn == Some(id);
        let fill = if hovered {
            Some((pal.bg_hover, 0.95))
        } else {
            Some((pal.bg_track, 0.65))
        };
        surf.round_rect(
            rect,
            8.0 * s,
            fill,
            Some((
                pal.border_subtle,
                1.0 * s,
                if hovered { 0.95 } else { 0.65 },
            )),
        );
        if m.focus_btn == Some(id) {
            draw_focus_ring(surf, rect, 8.0 * s, s, pal);
        }
    }

    txt.draw_text(
        m.lang.code(),
        lang_r,
        TextStyle::MicroBold,
        if m.hover_btn == Some(BtnId::ToggleLang) {
            pal.ink_primary
        } else {
            pal.ink_secondary
        },
        TextAlign::Center,
        false,
    );
    let icon = if m.is_light() { Icon::Moon } else { Icon::Sun };
    svg::draw_icon(
        surf,
        icon,
        (theme_r.left + theme_r.right) as f32 * 0.5,
        (theme_r.top + theme_r.bottom) as f32 * 0.5,
        14.5 * s,
        1.65 * s,
        if m.hover_btn == Some(BtnId::ToggleTheme) {
            pal.ink_primary
        } else {
            pal.ink_secondary
        },
        0.94,
    );
}

pub fn paint_welcome(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    dpi: u32,
    pal: &Palette,
) {
    let w = surf.w;
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let pad = sc(30);
    let str_t = deck_strings(m.lang);
    let cx = w as f32 * 0.5;

    paint_utility_header(m, surf, txt, hits, w, dpi, pal);
    draw_aura_orb(
        surf,
        cx,
        sc(168) as f32,
        72.0 * s,
        s,
        m.orb_phase,
        0.52,
        OrbMood::Acoustic,
        OrbCenter::Neko {
            pose: NekoPose::Peek,
            blink: natural_blink_envelope(m.orb_phase),
        },
        pal,
    );

    let press_dy = if m.pressed_btn == Some(BtnId::WelcomeStart) {
        (m.press_spring.value * 1.5 * s).round() as i32
    } else {
        0
    };
    let cta_r = RectI::new(pad, sc(404) + press_dy, w - pad, sc(452) + press_dy);
    hits.push(HitTarget {
        id: BtnId::WelcomeStart,
        rect: cta_r,
    });
    let cta_col = if m.hover_btn == Some(BtnId::WelcomeStart) {
        pal.accent_hover
    } else {
        pal.accent_fill
    };
    surf.elevated_pill(cta_r, 12.0 * s, cta_col, None, pal, 10.0 * s, s);
    if m.hover_btn == Some(BtnId::WelcomeStart) && m.pointer_in_window {
        surf.pointer_spotlight(
            cta_r,
            12.0 * s,
            m.pointer_x.value * s,
            m.pointer_y.value * s,
            78.0 * s,
            Rgb(255, 255, 255),
            0.16,
        );
    }
    if m.focus_btn == Some(BtnId::WelcomeStart) {
        draw_focus_ring(surf, cta_r, 12.0 * s, s, pal);
    }

    let skip_r = RectI::new(w / 2 - sc(98), sc(468), w / 2 + sc(98), sc(498));
    hits.push(HitTarget {
        id: BtnId::WelcomeSkip,
        rect: skip_r,
    });
    if m.focus_btn == Some(BtnId::WelcomeSkip) {
        draw_focus_ring(surf, skip_r, 8.0 * s, s, pal);
    }
    paint_step_dots(surf, hits, cx, sc(528) as f32, s, true, pal);

    txt.draw_text(
        str_t.welcome_title,
        RectI::new(pad, sc(274), w - pad, sc(318)),
        TextStyle::DisplayLg,
        pal.ink_primary,
        TextAlign::Center,
        false,
    );
    txt.draw_text(
        str_t.welcome_body,
        RectI::new(pad + sc(4), sc(324), w - pad - sc(4), sc(388)),
        TextStyle::Body,
        pal.ink_secondary,
        TextAlign::Center,
        true,
    );
    txt.draw_text(
        str_t.welcome_cta,
        cta_r,
        TextStyle::Control,
        pal.ink_on_accent,
        TextAlign::Center,
        false,
    );
    txt.draw_text(
        str_t.welcome_skip,
        skip_r,
        TextStyle::Body,
        if m.hover_btn == Some(BtnId::WelcomeSkip) {
            pal.ink_primary
        } else {
            pal.ink_secondary
        },
        TextAlign::Center,
        false,
    );
}

pub(super) fn paint_step_dots(
    surf: &mut Surface<'_>,
    hits: &mut Vec<HitTarget>,
    cx: f32,
    dot_y: f32,
    s: f32,
    on_welcome: bool,
    pal: &Palette,
) {
    let (d1, d2) = (cx - 9.0 * s, cx + 9.0 * s);
    surf.fill_circle(
        d1,
        dot_y,
        if on_welcome { 3.8 * s } else { 3.2 * s },
        if on_welcome {
            pal.ink_primary
        } else {
            pal.ink_muted
        },
        if on_welcome { 0.92 } else { 0.45 },
    );
    surf.fill_circle(
        d2,
        dot_y,
        if on_welcome { 3.2 * s } else { 3.8 * s },
        if on_welcome {
            pal.ink_muted
        } else {
            pal.ink_primary
        },
        if on_welcome { 0.45 } else { 0.92 },
    );
    if on_welcome {
        for (id, dx) in [(BtnId::DotWelcome, d1), (BtnId::DotSetup, d2)] {
            hits.push(HitTarget {
                id,
                rect: RectI::new(
                    (dx - 8.0 * s) as i32,
                    (dot_y - 8.0 * s) as i32,
                    (dx + 8.0 * s) as i32,
                    (dot_y + 8.0 * s) as i32,
                ),
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_audition_pill(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    id: BtnId,
    rect: RectI,
    label: &str,
    active: bool,
    dot_col: Rgb,
    active_bg: Rgb,
    dpi: u32,
    pal: &Palette,
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    hits.push(HitTarget { id, rect });
    let hov = m.hover_btn == Some(id);
    let (bg, border, fg) = if active {
        (active_bg, dot_col, pal.ink_primary)
    } else if hov {
        (pal.bg_hover, pal.border_strong, pal.ink_primary)
    } else {
        (pal.bg_track, pal.border_subtle, pal.ink_secondary)
    };
    surf.round_rect(
        rect,
        11.0 * s,
        Some((bg, 0.94)),
        Some((border, 1.0 * s, if active || hov { 0.85 } else { 0.55 })),
    );
    surf.fill_circle(
        rect.left as f32 + 10.5 * s,
        (rect.top + rect.bottom) as f32 * 0.5,
        3.1 * s,
        dot_col,
        0.95,
    );
    if m.focus_btn == Some(id) {
        draw_focus_ring(surf, rect, 11.0 * s, s, pal);
    }
    txt.draw_text(
        label,
        RectI::new(
            rect.left + sc(15),
            rect.top,
            rect.right - sc(4),
            rect.bottom,
        ),
        TextStyle::MicroBold,
        fg,
        TextAlign::Center,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
fn paint_audition_ready_pills(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    right: i32,
    top: i32,
    bot: i32,
    dpi: u32,
    pal: &Palette,
) {
    let sc = |v: i32| scale_px(v, dpi);
    let str_t = deck_strings(m.lang);
    let playing_raw = matches!(m.audition, AuditionUi::PlayingRaw { .. });
    let playing_clean = matches!(m.audition, AuditionUi::PlayingClean { .. });
    let gap = sc(6);
    let r_rec = RectI::new(right - sc(72), top, right, bot);
    let r_clean = RectI::new(r_rec.left - gap - sc(78), top, r_rec.left - gap, bot);
    let r_raw = RectI::new(r_clean.left - gap - sc(66), top, r_clean.left - gap, bot);
    draw_audition_pill(
        m,
        surf,
        txt,
        hits,
        BtnId::AuditionPlayRaw,
        r_raw,
        if playing_raw {
            str_t.act_stop_test
        } else {
            str_t.act_play_raw
        },
        playing_raw,
        pal.warn_accent,
        pal.warn_fill,
        dpi,
        pal,
    );
    draw_audition_pill(
        m,
        surf,
        txt,
        hits,
        BtnId::AuditionPlayClean,
        r_clean,
        if playing_clean {
            str_t.act_stop_test
        } else {
            str_t.act_play_clean
        },
        playing_clean,
        pal.ok_accent,
        pal.ok_fill,
        dpi,
        pal,
    );
    draw_audition_pill(
        m,
        surf,
        txt,
        hits,
        BtnId::MicAudition,
        r_rec,
        str_t.act_re_record,
        false,
        pal.wave_cobalt,
        pal.accent_soft,
        dpi,
        pal,
    );
}

/// Renders the upper-right RAM A/B audition pill(s) inside the Control acoustic bay.
pub fn paint_audition_bar(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    stage_r: RectI,
    dpi: u32,
    pal: &Palette,
) {
    let sc = |v: i32| scale_px(v, dpi);
    let str_t = deck_strings(m.lang);
    let top = stage_r.top + sc(12);
    let bot = stage_r.top + sc(36);
    let right = stage_r.right - sc(12);

    match m.audition {
        AuditionUi::Idle => draw_audition_pill(
            m,
            surf,
            txt,
            hits,
            BtnId::MicAudition,
            RectI::new(right - sc(86), top, right, bot),
            str_t.act_test_mic,
            false,
            pal.wave_cobalt,
            pal.accent_soft,
            dpi,
            pal,
        ),
        AuditionUi::Recording { .. } => draw_audition_pill(
            m,
            surf,
            txt,
            hits,
            BtnId::MicAudition,
            RectI::new(right - sc(78), top, right, bot),
            str_t.act_done_rec,
            true,
            pal.danger_accent,
            pal.danger_soft,
            dpi,
            pal,
        ),
        AuditionUi::EnrollingVoice { .. } => draw_audition_pill(
            m,
            surf,
            txt,
            hits,
            BtnId::EnrollVoice,
            RectI::new(right - sc(82), top, right, bot),
            str_t.act_stop_test,
            true,
            pal.accent_fill,
            pal.accent_soft,
            dpi,
            pal,
        ),
        AuditionUi::Ready { .. }
        | AuditionUi::PlayingRaw { .. }
        | AuditionUi::PlayingClean { .. } => {
            paint_audition_ready_pills(m, surf, txt, hits, right, top, bot, dpi, pal);
        }
    }
}
