//! Pure onboarding views (Welcome & Guided Setup Checklist) + shared utility header.

use super::brand::{NekoPose, natural_blink_envelope};
use super::color::{Palette, Rgb};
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

    paint_utility_header(m, surf, txt, hits, w, dpi, pal);

    let cx = w as f32 * 0.5;
    let cy = sc(168) as f32;
    draw_aura_orb(
        surf,
        cx,
        cy,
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

    let dot_y = sc(528) as f32;
    let d1 = cx - 9.0 * s;
    let d2 = cx + 9.0 * s;
    surf.fill_circle(d1, dot_y, 3.8 * s, pal.ink_primary, 0.92);
    surf.fill_circle(d2, dot_y, 3.2 * s, pal.ink_muted, 0.45);
    hits.push(HitTarget {
        id: BtnId::DotWelcome,
        rect: RectI::new(
            (d1 - 8.0 * s) as i32,
            (dot_y - 8.0 * s) as i32,
            (d1 + 8.0 * s) as i32,
            (dot_y + 8.0 * s) as i32,
        ),
    });
    hits.push(HitTarget {
        id: BtnId::DotSetup,
        rect: RectI::new(
            (d2 - 8.0 * s) as i32,
            (dot_y - 8.0 * s) as i32,
            (d2 + 8.0 * s) as i32,
            (dot_y + 8.0 * s) as i32,
        ),
    });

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

pub fn paint_setup(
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
    let pad = sc(24);
    let str_t = deck_strings(m.lang);

    paint_utility_header(m, surf, txt, hits, w, dpi, pal);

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

    let (plug_sub, plug_badge) = if m.sys.eq_apo_connected {
        (str_t.row_plugin_ok, str_t.badge_connected)
    } else if m.sys.obs_connected {
        (str_t.row_plugin_obs, str_t.badge_obs_ready)
    } else {
        (str_t.row_plugin_need, str_t.badge_connect)
    };

    let rows = [
        (
            BtnId::SetupRowModels,
            Icon::Sparkles,
            str_t.row_model_title,
            if m.sys.models_ready {
                str_t.row_model_ok
            } else {
                str_t.row_model_need
            },
            m.sys.models_ready,
            if m.sys.models_ready {
                str_t.badge_ready
            } else {
                str_t.badge_install
            },
        ),
        (
            BtnId::SetupRowDriver,
            Icon::Sliders,
            str_t.row_driver_title,
            if m.sys.eq_apo_installed && m.sys.eq_apo_mic_hooked {
                str_t.row_driver_ok
            } else if m.sys.eq_apo_installed {
                str_t.row_driver_need_mic
            } else {
                str_t.row_driver_need
            },
            m.sys.eq_apo_installed && m.sys.eq_apo_mic_hooked,
            if m.sys.eq_apo_installed && m.sys.eq_apo_mic_hooked {
                str_t.badge_configure
            } else if m.sys.eq_apo_installed {
                str_t.badge_hook_mic
            } else {
                str_t.badge_download
            },
        ),
        (
            BtnId::SetupRowPlugin,
            Icon::ShieldCheck,
            str_t.row_plugin_title,
            plug_sub,
            m.sys.eq_apo_connected || m.sys.obs_connected,
            plug_badge,
        ),
    ];

    let mut y = sc(150);
    let row_h = sc(82);
    for (id, icon, title, sub, ok, badge) in rows {
        let rr = RectI::new(pad, y, w - pad, y + row_h);
        hits.push(HitTarget { id, rect: rr });
        let hov = m.hover_btn == Some(id);
        let bg = if hov { pal.bg_hover } else { pal.bg_surface };
        let bcol = if hov {
            pal.border_strong
        } else {
            pal.border_subtle
        };
        surf.elevated_pill(rr, 14.0 * s, bg, Some((bcol, 0.9)), pal, 6.0 * s, s);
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
        if m.focus_btn == Some(id) {
            draw_focus_ring(surf, rr, 14.0 * s, s, pal);
        }

        let ic_cx = rr.left as f32 + 28.0 * s;
        let ic_cy = (rr.top + rr.bottom) as f32 * 0.5;
        let (med_bg, med_fg, med_ic) = if ok {
            (pal.ok_fill, pal.ok_ink, Icon::Check)
        } else {
            (pal.accent_soft, pal.wave_cobalt, icon)
        };
        surf.fill_circle(ic_cx, ic_cy, 15.0 * s, med_bg, 0.95);
        svg::draw_icon(surf, med_ic, ic_cx, ic_cy, 15.0 * s, 1.85 * s, med_fg, 0.96);

        let busy = m.action_busy == Some(id) || (m.action_busy == Some(BtnId::SetupAutoAll) && !ok);
        let badge_r = RectI::new(
            rr.right - sc(92),
            rr.top + sc(28),
            rr.right - sc(14),
            rr.bottom - sc(28),
        );
        let (bbg, bfg, badge_lbl) = if busy {
            (pal.warn_fill, pal.warn_ink, str_t.badge_working)
        } else if ok {
            (pal.ok_fill, pal.ok_ink, badge)
        } else {
            (pal.accent_soft, pal.wave_cobalt, badge)
        };
        surf.round_rect(badge_r, 12.0 * s, Some((bbg, 0.95)), None);
        txt.draw_text(
            badge_lbl,
            badge_r,
            TextStyle::MicroBold,
            bfg,
            TextAlign::Center,
            false,
        );

        txt.draw_text(
            title,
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
            sub,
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
        y += row_h + sc(11);
    }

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
        let wrap_toast = m.toast_text.chars().count() > 50;
        txt.draw_text(
            &m.toast_text,
            RectI::new(
                toast_r.left + sc(10),
                toast_r.top + if wrap_toast { sc(4) } else { 0 },
                toast_r.right - sc(10),
                toast_r.bottom - if wrap_toast { sc(4) } else { 0 },
            ),
            TextStyle::Micro,
            tink,
            TextAlign::Center,
            wrap_toast,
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
        let cx = w as f32 * 0.5;
        let dot_y = sc(520) as f32;
        surf.fill_circle(cx - 9.0 * s, dot_y, 3.2 * s, pal.ink_muted, 0.45);
        surf.fill_circle(cx + 9.0 * s, dot_y, 3.8 * s, pal.ink_primary, 0.92);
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
        AuditionUi::Idle => {
            draw_audition_pill(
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
            );
        }
        AuditionUi::Recording { .. } => {
            draw_audition_pill(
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
            );
        }
        AuditionUi::Ready { .. }
        | AuditionUi::PlayingRaw { .. }
        | AuditionUi::PlayingClean { .. } => {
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
    }
}
