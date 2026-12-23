//! Pure `#![forbid(unsafe_code)]` Control surface & Layered Corner HUD compositor.

#![forbid(unsafe_code)]

use crate::domain::Lang;

use super::color::{Palette, Rgb};
use super::control_stage::{paint_acoustic_bay, paint_control_nav_links};
use super::controls::{paint_feature_bar, paint_segmented_row};
use super::deck_onboarding::{paint_setup, paint_utility_header, paint_welcome};
use super::i18n::{DeckStrings, deck_strings};
use super::settings_state::DictateUiState;
use super::settings_view::paint_settings;
use super::state::{BtnId, DeckModel, View, att_index};
use super::surface::{RectI, Surface};
use super::svg::{self, Icon};

pub use super::hud_view::{HUD_H, HUD_W, paint_hud};

pub const BASE_W: i32 = 420;
pub const BASE_H: i32 = 628;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextStyle {
    DisplayLg,
    TitleMd,
    Body,
    LabelSm,
    Control,
    Micro,
    MicroBold,
    Mono,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextAlign {
    Left,
    Center,
    Right,
}

pub trait TextSink {
    fn draw_text(
        &mut self,
        text: &str,
        rect: RectI,
        style: TextStyle,
        color: Rgb,
        align: TextAlign,
        wrap: bool,
    );
}

#[derive(Debug, Clone, Copy)]
pub struct HitTarget {
    pub id: BtnId,
    pub rect: RectI,
}

#[inline]
pub fn scale_px(v: i32, dpi: u32) -> i32 {
    (v * dpi as i32 + 48) / 96
}

pub fn draw_focus_ring(surf: &mut Surface<'_>, r: RectI, rad: f32, s: f32, pal: &Palette) {
    let out = RectI::new(
        r.left - (2.5 * s).round() as i32,
        r.top - (2.5 * s).round() as i32,
        r.right + (2.5 * s).round() as i32,
        r.bottom + (2.5 * s).round() as i32,
    );
    surf.round_rect(
        out,
        rad + 2.5 * s,
        None,
        Some((pal.focus_ring, 1.8 * s, 0.92)),
    );
}

pub fn paint_deck(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    dpi: u32,
) {
    hits.clear();
    let pal = m.palette();
    surf.clear(pal.bg_canvas, 0xFF);
    match m.view {
        View::Welcome => paint_welcome(m, surf, txt, hits, dpi, &pal),
        View::Setup => paint_setup(m, surf, txt, hits, dpi, &pal),
        View::Control => paint_control(m, surf, txt, hits, dpi, &pal),
        View::Settings => paint_settings(m, surf, txt, hits, dpi, &pal),
    }
    let s = dpi as f32 / 96.0;
    let rip_col = if m.control.muted {
        pal.danger_accent
    } else {
        pal.wave_cobalt
    };
    surf.draw_ripples(&m.ripples, s, rip_col);
}

fn paint_control(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    dpi: u32,
    pal: &Palette,
) {
    let (w, h) = (surf.w, surf.h);
    let sc = |v: i32| scale_px(v, dpi);
    let pad = sc(24);
    let str_t = deck_strings(m.lang);
    let vi = m.lang == Lang::Vi;
    let dic_on = m.settings.dictate_state == DictateUiState::Running;

    paint_utility_header(m, surf, txt, hits, w, dpi, pal);
    paint_control_nav_links(m, surf, txt, hits, pad, dpi, pal, str_t);
    paint_acoustic_bay(m, surf, txt, hits, pad, w, dpi, pal, str_t);
    paint_action_triad(m, surf, txt, hits, pad, w, dpi, pal, str_t, dic_on);

    paint_segmented_row(
        m,
        surf,
        txt,
        hits,
        sc(328),
        pad,
        w,
        dpi,
        pal,
        str_t.sec_mode,
        m.mode_pill.value,
        m.control.mode.min(3) as usize,
        &[
            (BtnId::ModeSpeech, str_t.mode_voice),
            (BtnId::ModeUniv, str_t.mode_balanced),
            (BtnId::ModeSing, str_t.mode_singing),
            (BtnId::ModeSingV7, str_t.mode_singing_v7),
        ],
    );
    paint_segmented_row(
        m,
        surf,
        txt,
        hits,
        sc(418),
        pad,
        w,
        dpi,
        pal,
        str_t.sec_cut,
        m.att_pill.value,
        att_index(m.control.att_db()),
        &[
            (BtnId::AttMax, str_t.cut_max),
            (BtnId::AttNat, str_t.cut_natural),
            (BtnId::AttLight, str_t.cut_light),
        ],
    );
    paint_feature_bar(m, surf, txt, hits, sc(510), pad, w, dpi, pal, vi, dic_on);
    paint_control_footer(m, surf, txt, hits, pad, w, h, dpi, pal, str_t);
}

fn triad_tile_colors(
    is_primary: bool,
    is_danger: bool,
    hov: bool,
    pal: &Palette,
) -> (Rgb, Rgb, Option<(Rgb, f32)>) {
    if is_danger {
        (
            if hov {
                pal.danger_hover
            } else {
                pal.danger_fill
            },
            pal.ink_on_accent,
            None,
        )
    } else if is_primary {
        (
            if hov {
                pal.accent_hover
            } else {
                pal.accent_fill
            },
            pal.ink_on_accent,
            None,
        )
    } else {
        (
            if hov { pal.bg_hover } else { pal.bg_surface },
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
                0.9,
            )),
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_triad_tile(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    id: BtnId,
    base_r: RectI,
    icon: Icon,
    label: &str,
    is_primary: bool,
    is_danger: bool,
    dpi: u32,
    pal: &Palette,
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let dy = if m.pressed_btn == Some(id) {
        (m.press_spring.value * 1.5 * s).round() as i32
    } else {
        0
    };
    let rr = RectI::new(
        base_r.left,
        base_r.top + dy,
        base_r.right,
        base_r.bottom + dy,
    );
    hits.push(HitTarget { id, rect: rr });
    let hov = m.hover_btn == Some(id);
    let (bg, fg, border) = triad_tile_colors(is_primary, is_danger, hov, pal);
    let elev = if is_primary || is_danger {
        10.0 * s
    } else {
        5.0 * s
    };
    surf.elevated_pill(rr, 14.0 * s, bg, border, pal, elev, s);
    if hov && m.pointer_in_window {
        let spot_col = if is_primary || is_danger {
            Rgb(255, 255, 255)
        } else {
            pal.wave_cobalt
        };
        surf.pointer_spotlight(
            rr,
            14.0 * s,
            m.pointer_x.value * s,
            m.pointer_y.value * s,
            64.0 * s,
            spot_col,
            if is_primary || is_danger { 0.16 } else { 0.10 },
        );
    }
    if m.focus_btn == Some(id) {
        draw_focus_ring(surf, rr, 14.0 * s, s, pal);
    }
    svg::draw_icon(
        surf,
        icon,
        (rr.left + rr.right) as f32 * 0.5,
        rr.top as f32 + 23.0 * s,
        18.5 * s,
        1.85 * s,
        fg,
        0.96,
    );
    txt.draw_text(
        label,
        RectI::new(
            rr.left + sc(4),
            rr.top + sc(39),
            rr.right - sc(4),
            rr.bottom - sc(6),
        ),
        TextStyle::MicroBold,
        fg,
        TextAlign::Center,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
fn paint_action_triad(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    pad: i32,
    w: i32,
    dpi: u32,
    pal: &Palette,
    str_t: DeckStrings,
    dic_on: bool,
) {
    let sc = |v: i32| scale_px(v, dpi);
    let (act_top, act_h, gap) = (sc(248), sc(64), sc(10));
    let btn_w = (w - pad * 2 - gap * 2) / 3;
    let r_filt = RectI::new(pad, act_top, pad + btn_w, act_top + act_h);
    let r_mute = RectI::new(
        r_filt.right + gap,
        act_top,
        r_filt.right + gap + btn_w,
        act_top + act_h,
    );
    let r_dict = RectI::new(r_mute.right + gap, act_top, w - pad, act_top + act_h);
    let triad = [
        (
            BtnId::ToggleFilter,
            r_filt,
            Icon::AudioWaveform,
            if m.control.enabled {
                str_t.act_pause_filter
            } else {
                str_t.act_resume_filter
            },
            !m.control.enabled && !m.control.muted,
            false,
        ),
        (
            BtnId::ToggleMute,
            r_mute,
            if m.control.muted {
                Icon::MicOff
            } else {
                Icon::Mic
            },
            if m.control.muted {
                str_t.act_unmute
            } else {
                str_t.act_mute
            },
            !m.control.muted && m.control.enabled && !dic_on,
            m.control.muted,
        ),
        (
            BtnId::ToggleDictate,
            r_dict,
            Icon::Keyboard,
            if dic_on {
                str_t.act_dictate_on
            } else {
                str_t.act_dictate_off
            },
            dic_on,
            false,
        ),
    ];
    for (id, base_r, icon, label, is_primary, is_danger) in triad {
        paint_triad_tile(
            m, surf, txt, hits, id, base_r, icon, label, is_primary, is_danger, dpi, pal,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_control_footer(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    pad: i32,
    w: i32,
    h: i32,
    dpi: u32,
    pal: &Palette,
    str_t: DeckStrings,
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let foot_y = h - sc(42);
    let hint = if !m.toast_text.is_empty() {
        m.toast_text.as_str()
    } else {
        match m.hover_btn.or(m.focus_btn) {
            Some(BtnId::ToggleTheme) => str_t.toggle_theme_tip,
            Some(BtnId::ToggleLang) => str_t.toggle_lang_tip,
            Some(BtnId::MicAudition) => str_t.hint_test_mic,
            Some(BtnId::AuditionPlayRaw) => str_t.hint_play_raw,
            Some(BtnId::AuditionPlayClean) => str_t.hint_play_clean,
            Some(BtnId::ToggleFilter) => str_t.hint_filter,
            Some(BtnId::ToggleMute) => str_t.hint_mute,
            Some(BtnId::ToggleDictate) => str_t.hint_dictate,
            Some(BtnId::QuickCoughGuard) => str_t.hint_cough_guard,
            Some(BtnId::QuickStrictGate) => str_t.hint_strict_gate,
            Some(BtnId::QuickVoiceLock | BtnId::EnrollVoice) => str_t.hint_voice_lock,
            Some(BtnId::SetModelSlot) => str_t.hint_model_slot,
            Some(BtnId::HideTray) => str_t.hint_hide,
            Some(BtnId::ModeSpeech | BtnId::ModeUniv | BtnId::ModeSing | BtnId::ModeSingV7) => {
                str_t.hint_mode
            }
            Some(BtnId::AttMax | BtnId::AttNat | BtnId::AttLight) => str_t.hint_cut,
            Some(BtnId::OpenSetup) => str_t.hint_setup,
            Some(BtnId::OpenSettings) => str_t.hint_settings,
            _ => str_t.hint_default,
        }
    };

    let quit_r = RectI::new(w - pad - sc(50), foot_y, w - pad, foot_y + sc(30));
    let hide_r = RectI::new(
        quit_r.left - sc(64),
        foot_y,
        quit_r.left - sc(4),
        foot_y + sc(30),
    );
    hits.push(HitTarget {
        id: BtnId::HideTray,
        rect: hide_r,
    });
    hits.push(HitTarget {
        id: BtnId::Quit,
        rect: quit_r,
    });
    if m.hover_btn == Some(BtnId::HideTray) {
        surf.round_rect(hide_r, 7.0 * s, Some((pal.bg_hover, 0.9)), None);
    }
    if m.focus_btn == Some(BtnId::HideTray) {
        draw_focus_ring(surf, hide_r, 7.0 * s, s, pal);
    }
    if m.hover_btn == Some(BtnId::Quit) {
        surf.round_rect(quit_r, 7.0 * s, Some((pal.danger_soft, 0.9)), None);
    }
    if m.focus_btn == Some(BtnId::Quit) {
        draw_focus_ring(surf, quit_r, 7.0 * s, s, pal);
    }
    txt.draw_text(
        hint,
        RectI::new(pad, foot_y, hide_r.left - sc(6), foot_y + sc(30)),
        TextStyle::Micro,
        pal.ink_muted,
        TextAlign::Left,
        false,
    );
    txt.draw_text(
        str_t.act_hide_tray,
        hide_r,
        TextStyle::MicroBold,
        if m.hover_btn == Some(BtnId::HideTray) {
            pal.ink_primary
        } else {
            pal.ink_muted
        },
        TextAlign::Center,
        false,
    );
    txt.draw_text(
        str_t.quit,
        quit_r,
        TextStyle::MicroBold,
        if m.hover_btn == Some(BtnId::Quit) {
            pal.danger_ink
        } else {
            pal.ink_muted
        },
        TextAlign::Center,
        false,
    );
}
