//! Pure `#![forbid(unsafe_code)]` Control surface & Layered Corner HUD compositor.

use super::brand::{NekoPose, draw_neko_mark, natural_blink_envelope};
use super::color::{Palette, Rgb};
use super::deck_onboarding::{
    paint_audition_bar, paint_setup, paint_utility_header, paint_welcome,
};
use super::i18n::deck_strings;
use super::state::{AudioSource, AuditionUi, BtnId, DeckModel, View, att_index};
use super::surface::{RectI, Surface};
use super::svg::{self, Icon};
use super::wave::{WaveVisualMode, draw_siri_ribbon};

pub use super::hud_view::{HUD_H, HUD_W, paint_hud};

pub const BASE_W: i32 = 420;
pub const BASE_H: i32 = 564;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextStyle {
    DisplayLg,
    TitleMd,
    Body,
    LabelSm,
    Control,
    Micro,
    MicroBold,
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
    let w = surf.w;
    let h = surf.h;
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let pad = sc(24);
    let str_t = deck_strings(m.lang);

    paint_utility_header(m, surf, txt, hits, w, dpi, pal);

    let setup_r = RectI::new(pad, sc(14), pad + sc(136), sc(42));
    hits.push(HitTarget {
        id: BtnId::OpenSetup,
        rect: setup_r,
    });
    if !m.sys.all_ready() {
        let hov = m.hover_btn == Some(BtnId::OpenSetup);
        surf.round_rect(
            setup_r,
            10.0 * s,
            Some((pal.warn_fill, if hov { 1.0 } else { 0.88 })),
            Some((pal.warn_accent, 1.0 * s, 0.45)),
        );
        txt.draw_text(
            str_t.finish_setup_badge,
            setup_r,
            TextStyle::MicroBold,
            pal.warn_ink,
            TextAlign::Center,
            false,
        );
    } else {
        let hov = m.hover_btn == Some(BtnId::OpenSetup);
        if hov {
            surf.round_rect(setup_r, 8.0 * s, Some((pal.bg_hover, 0.85)), None);
        }
        svg::draw_icon(
            surf,
            Icon::Sliders,
            setup_r.left as f32 + 12.0 * s,
            (setup_r.top + setup_r.bottom) as f32 * 0.5,
            13.5 * s,
            1.65 * s,
            if hov { pal.ink_primary } else { pal.ink_muted },
            0.9,
        );
        txt.draw_text(
            str_t.setup_link,
            RectI::new(
                setup_r.left + sc(24),
                setup_r.top,
                setup_r.right,
                setup_r.bottom,
            ),
            TextStyle::Micro,
            if hov { pal.ink_primary } else { pal.ink_muted },
            TextAlign::Left,
            false,
        );
    }
    if m.focus_btn == Some(BtnId::OpenSetup) {
        draw_focus_ring(surf, setup_r, 8.0 * s, s, pal);
    }

    // Elevated Studio Acoustic Bay housing SiriWave-9 Volumetric Ribbon
    let stage_r = RectI::new(pad, sc(54), w - pad, sc(212));
    surf.elevated_pill(
        stage_r,
        18.0 * s,
        pal.bg_surface,
        Some((pal.border_subtle, 0.85)),
        pal,
        8.0 * s,
        s,
    );

    let wave_mode = match m.audition {
        AuditionUi::Recording { .. } => WaveVisualMode::ActiveBalanced,
        AuditionUi::PlayingRaw { .. } => WaveVisualMode::Paused,
        AuditionUi::PlayingClean { .. } => WaveVisualMode::ActiveVoice,
        AuditionUi::Idle | AuditionUi::Ready { .. } => {
            if m.control.muted {
                WaveVisualMode::Muted
            } else if !m.control.enabled {
                WaveVisualMode::Paused
            } else {
                match m.control.mode {
                    0 => WaveVisualMode::ActiveVoice,
                    1 => WaveVisualMode::ActiveBalanced,
                    _ => WaveVisualMode::ActiveSinging,
                }
            }
        }
    };
    draw_siri_ribbon(
        surf,
        RectI::new(
            stage_r.left + sc(14),
            stage_r.top + sc(16),
            stage_r.right - sc(14),
            stage_r.bottom - sc(46),
        ),
        &m.wave,
        m.has_real_bands.then_some(&m.live_bands),
        wave_mode,
        pal,
    );

    // Signature The Wiii Lab Charcoal Atelier micro-Neko medallion (AAA contrast on BOTH Dark & Light!)
    let aud_busy = matches!(
        m.audition,
        AuditionUi::Recording { .. }
            | AuditionUi::PlayingRaw { .. }
            | AuditionUi::PlayingClean { .. }
    );
    let neko_pose = if !aud_busy && (m.control.muted || !m.control.enabled) {
        NekoPose::Nap
    } else {
        NekoPose::Peek
    };
    let neko_cx = stage_r.left as f32 + 25.0 * s;
    let neko_cy = stage_r.top as f32 + 24.0 * s;
    let neko_ring = match m.audition {
        AuditionUi::Recording { .. } => pal.danger_accent,
        AuditionUi::PlayingRaw { .. } => pal.warn_accent,
        AuditionUi::PlayingClean { .. } => pal.ok_accent,
        AuditionUi::Idle | AuditionUi::Ready { .. } => {
            if m.control.muted {
                pal.danger_accent
            } else if !m.control.enabled {
                pal.warn_accent
            } else {
                pal.wave_cobalt
            }
        }
    };
    surf.fill_circle(neko_cx, neko_cy, 14.5 * s, neko_ring, 0.55);
    surf.fill_circle(neko_cx, neko_cy, 13.2 * s, Rgb(36, 36, 36), 0.98);
    draw_neko_mark(
        surf,
        neko_cx,
        neko_cy,
        22.0 * s,
        true,
        neko_pose,
        natural_blink_envelope(m.orb_phase),
        0.98,
    );

    paint_audition_bar(m, surf, txt, hits, stage_r, dpi, pal);

    let vi = m.lang == super::i18n::Lang::Vi;
    let (status_title, status_col, status_sub_owned): (&str, Rgb, String) = match m.audition {
        AuditionUi::Recording { elapsed_s, max_s } => {
            let sub = if vi {
                format!(
                    "Nói thoải mái · {:.1}s / {:.0}s · Nhấn 'Xong' khi thu xong",
                    elapsed_s, max_s
                )
            } else {
                format!(
                    "Speak freely · {:.1}s / {:.0}s · Click 'Done' when finished",
                    elapsed_s, max_s
                )
            };
            (str_t.audition_rec_title, pal.danger_ink, sub)
        }
        AuditionUi::Ready { duration_s, cut_db } => {
            if !m.has_engine {
                (
                    str_t.audition_no_model_title,
                    pal.warn_ink,
                    str_t.audition_no_model_sub.to_string(),
                )
            } else {
                let sub = if vi {
                    format!(
                        "Đã thu {:.1}s · Giảm {:.1} dB · Bấm 'Gốc' hoặc 'Đã lọc' ở trên",
                        duration_s, cut_db
                    )
                } else {
                    format!(
                        "Recorded {:.1}s · Cut {:.1} dB · Click 'Raw' or 'Filtered' above",
                        duration_s, cut_db
                    )
                };
                (str_t.audition_ready_title, pal.ink_primary, sub)
            }
        }
        AuditionUi::PlayingRaw { .. } => (
            str_t.audition_raw_title,
            pal.warn_ink,
            str_t.audition_raw_sub.to_string(),
        ),
        AuditionUi::PlayingClean { cut_db, .. } => {
            let sub = if !m.has_engine {
                str_t.audition_no_model_sub.to_string()
            } else if vi {
                format!(
                    "Đã lọc giảm {:.1} dB so với bản gốc (đổi chế độ để so sánh)",
                    cut_db
                )
            } else {
                format!(
                    "Reduced {:.1} dB vs raw (switch mode & replay to compare)",
                    cut_db
                )
            };
            (str_t.audition_clean_title, pal.ok_ink, sub)
        }
        AuditionUi::Idle => {
            if !m.has_engine && !m.control.muted {
                (
                    str_t.audition_no_model_title,
                    pal.warn_ink,
                    str_t.audition_no_model_sub.to_string(),
                )
            } else if m.control.muted {
                (
                    str_t.status_muted,
                    pal.danger_ink,
                    str_t.sub_muted.to_string(),
                )
            } else if !m.control.enabled {
                let sub = if m.audio_source == AudioSource::LocalMic && !m.mic_name.is_empty() {
                    format!("{} · {:.0} dBFS", short_mic_name(&m.mic_name), m.in_db)
                } else {
                    str_t.sub_paused.to_string()
                };
                (str_t.status_paused, pal.warn_ink, sub)
            } else {
                let sub = format_live_telemetry_sub(m, str_t);
                (str_t.status_active, pal.ink_primary, sub)
            }
        }
    };
    txt.draw_text(
        status_title,
        RectI::new(
            stage_r.left + sc(16),
            stage_r.bottom - sc(46),
            stage_r.right - sc(16),
            stage_r.bottom - sc(22),
        ),
        TextStyle::TitleMd,
        status_col,
        TextAlign::Center,
        false,
    );
    txt.draw_text(
        &status_sub_owned,
        RectI::new(
            stage_r.left + sc(14),
            stage_r.bottom - sc(24),
            stage_r.right - sc(14),
            stage_r.bottom - sc(4),
        ),
        TextStyle::Micro,
        pal.ink_muted,
        TextAlign::Center,
        false,
    );

    // Primary Action Triad on ONE horizontal baseline
    let act_top = sc(228);
    let act_h = sc(66);
    let gap = sc(10);
    let btn_w = (w - pad * 2 - gap * 2) / 3;
    let r_filt = RectI::new(pad, act_top, pad + btn_w, act_top + act_h);
    let r_mute = RectI::new(
        r_filt.right + gap,
        act_top,
        r_filt.right + gap + btn_w,
        act_top + act_h,
    );
    let r_hide = RectI::new(r_mute.right + gap, act_top, w - pad, act_top + act_h);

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
            !m.control.muted && m.control.enabled,
            m.control.muted,
        ),
        (
            BtnId::HideTray,
            r_hide,
            Icon::Minus,
            str_t.act_hide_tray,
            false,
            false,
        ),
    ];

    for (id, base_r, icon, label, is_primary, is_danger) in triad {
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
        let (bg, fg, border) = if is_danger {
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
        };
        surf.elevated_pill(
            rr,
            14.0 * s,
            bg,
            border,
            pal,
            if is_primary || is_danger {
                10.0 * s
            } else {
                5.0 * s
            },
            s,
        );
        if hov && m.pointer_in_window {
            surf.pointer_spotlight(
                rr,
                14.0 * s,
                m.pointer_x.value * s,
                m.pointer_y.value * s,
                64.0 * s,
                if is_primary || is_danger {
                    Rgb(255, 255, 255)
                } else {
                    pal.wave_cobalt
                },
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

    paint_segmented_row(
        m,
        surf,
        txt,
        hits,
        sc(314),
        pad,
        w,
        dpi,
        pal,
        str_t.sec_mode,
        m.mode_pill.value,
        m.control.mode.min(2) as usize,
        [
            (BtnId::ModeSpeech, str_t.mode_voice),
            (BtnId::ModeUniv, str_t.mode_balanced),
            (BtnId::ModeSing, str_t.mode_singing),
        ],
    );

    paint_segmented_row(
        m,
        surf,
        txt,
        hits,
        sc(412),
        pad,
        w,
        dpi,
        pal,
        str_t.sec_cut,
        m.att_pill.value,
        att_index(m.control.att_db()),
        [
            (BtnId::AttMax, str_t.cut_max),
            (BtnId::AttNat, str_t.cut_natural),
            (BtnId::AttLight, str_t.cut_light),
        ],
    );

    let foot_y = h - sc(44);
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
            Some(BtnId::HideTray) => str_t.hint_hide,
            Some(BtnId::ModeSpeech | BtnId::ModeUniv | BtnId::ModeSing) => str_t.hint_mode,
            Some(BtnId::AttMax | BtnId::AttNat | BtnId::AttLight) => str_t.hint_cut,
            Some(BtnId::OpenSetup) => str_t.hint_setup,
            _ => str_t.hint_default,
        }
    };

    let quit_r = RectI::new(w - pad - sc(54), foot_y, w - pad, foot_y + sc(30));
    hits.push(HitTarget {
        id: BtnId::Quit,
        rect: quit_r,
    });
    if m.hover_btn == Some(BtnId::Quit) {
        surf.round_rect(quit_r, 7.0 * s, Some((pal.danger_soft, 0.9)), None);
    }
    if m.focus_btn == Some(BtnId::Quit) {
        draw_focus_ring(surf, quit_r, 7.0 * s, s, pal);
    }

    txt.draw_text(
        hint,
        RectI::new(pad, foot_y, quit_r.left - sc(8), foot_y + sc(30)),
        TextStyle::Micro,
        pal.ink_muted,
        TextAlign::Left,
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

#[allow(clippy::too_many_arguments)]
fn paint_segmented_row(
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
    items: [(BtnId, &str); 3],
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);

    txt.draw_text(
        section_label,
        RectI::new(pad + sc(2), top_y, w - pad, top_y + sc(22)),
        TextStyle::LabelSm,
        pal.ink_secondary,
        TextAlign::Left,
        false,
    );

    let track_r = RectI::new(pad, top_y + sc(26), w - pad, top_y + sc(74));
    surf.round_rect(
        track_r,
        13.0 * s,
        Some((pal.bg_track, 1.0)),
        Some((pal.border_subtle, 1.0 * s, 0.85)),
    );

    let inset = sc(4);
    let inner_w = track_r.width() - inset * 2;
    let seg_w = inner_w as f32 / 3.0;
    let thumb_left = track_r.left as f32 + inset as f32 + spring_pos.clamp(0.0, 2.0) * seg_w;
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

    for (idx, (id, label)) in items.into_iter().enumerate() {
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
        txt.draw_text(
            label,
            seg_r,
            TextStyle::Control,
            col,
            TextAlign::Center,
            false,
        );
    }
}

fn short_mic_name(raw: &str) -> String {
    let mut s = raw.trim();
    for prefix in [
        "Microphone Array (",
        "Microphone (",
        "Headset Microphone (",
        "Micro (",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim_end_matches(')').trim();
            break;
        }
    }
    // `WAVEINCAPSW` truncates at 31 UTF-16 chars (e.g. "Realtek(R) Au"), normalize cleanly
    let clean = if s.ends_with(" Au") || s.ends_with(" Aud") || s.ends_with(" Audi") {
        let base = s.rsplit_once(' ').map_or(s, |(h, _)| h);
        format!("{base} Audio")
    } else {
        s.to_string()
    };
    if clean.chars().count() <= 22 {
        clean
    } else {
        let mut out: String = clean.chars().take(21).collect();
        out.push('…');
        out
    }
}

fn format_live_telemetry_sub(m: &DeckModel, str_t: super::i18n::DeckStrings) -> String {
    let vi = m.lang == super::i18n::Lang::Vi;
    match m.audio_source {
        AudioSource::VstLive => {
            if m.in_db > -68.0 {
                if vi {
                    format!("VST trực tiếp · Vào {:.0} → Ra {:.0} dB", m.in_db, m.out_db)
                } else {
                    format!("Live VST · In {:.0} → Out {:.0} dB", m.in_db, m.out_db)
                }
            } else {
                str_t.sub_active_live.to_string()
            }
        }
        AudioSource::LocalMic => {
            let name = if m.mic_name.is_empty() {
                if vi {
                    "Micro mặc định"
                } else {
                    "Default mic"
                }
                .to_string()
            } else {
                short_mic_name(&m.mic_name)
            };
            if m.proc_ms > 0.05 {
                if vi {
                    format!(
                        "{name} · Giảm {:.0} dB · {:.1} ms",
                        m.reduction_db, m.proc_ms
                    )
                } else {
                    format!(
                        "{name} · Cut {:.0} dB · {:.1} ms",
                        m.reduction_db, m.proc_ms
                    )
                }
            } else {
                format!("{name} · {:.0} dBFS", m.in_db)
            }
        }
        AudioSource::Idle => str_t.sub_active_wait.to_string(),
    }
}
