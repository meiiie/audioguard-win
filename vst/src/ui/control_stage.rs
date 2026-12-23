//! Pure `#![forbid(unsafe_code)]` Control Header & Studio Acoustic Bay sub-renderer.

#![forbid(unsafe_code)]

use crate::domain::Lang;

use super::brand::{NekoPose, draw_neko_mark, natural_blink_envelope};
use super::color::{Palette, Rgb};
use super::deck_onboarding::paint_audition_bar;
use super::deck_view::{HitTarget, TextAlign, TextSink, TextStyle, draw_focus_ring, scale_px};
use super::i18n::DeckStrings;
use super::meters::{paint_audition_playhead_strip, paint_gr_instrument_strip};
use super::settings_state::{format_live_telemetry_sub, short_mic_name};
use super::state::{AudioSource, AuditionUi, BtnId, DeckModel};
use super::surface::{RectI, Surface};
use super::svg::{self, Icon};
use super::wave::{WaveVisualMode, draw_siri_ribbon};

pub fn paint_control_nav_links(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    pad: i32,
    dpi: u32,
    pal: &Palette,
    str_t: DeckStrings,
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let setup_w = if !m.sys.all_ready() { sc(126) } else { sc(92) };
    let setup_r = RectI::new(pad, sc(14), pad + setup_w, sc(42));
    hits.push(HitTarget {
        id: BtnId::OpenSetup,
        rect: setup_r,
    });
    let hov = m.hover_btn == Some(BtnId::OpenSetup);
    if !m.sys.all_ready() {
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
        if hov {
            surf.round_rect(setup_r, 8.0 * s, Some((pal.bg_hover, 0.85)), None);
        }
        let col = if hov { pal.ink_primary } else { pal.ink_muted };
        svg::draw_icon(
            surf,
            Icon::Sliders,
            setup_r.left as f32 + 11.0 * s,
            (setup_r.top + setup_r.bottom) as f32 * 0.5,
            13.0 * s,
            1.65 * s,
            col,
            0.9,
        );
        txt.draw_text(
            str_t.setup_link,
            RectI::new(
                setup_r.left + sc(22),
                setup_r.top,
                setup_r.right,
                setup_r.bottom,
            ),
            TextStyle::Micro,
            col,
            TextAlign::Left,
            false,
        );
    }
    if m.focus_btn == Some(BtnId::OpenSetup) {
        draw_focus_ring(surf, setup_r, 8.0 * s, s, pal);
    }

    let set_r = RectI::new(
        setup_r.right + sc(6),
        sc(14),
        setup_r.right + sc(94),
        sc(42),
    );
    hits.push(HitTarget {
        id: BtnId::OpenSettings,
        rect: set_r,
    });
    let hov_set = m.hover_btn == Some(BtnId::OpenSettings);
    if hov_set {
        surf.round_rect(set_r, 8.0 * s, Some((pal.bg_hover, 0.85)), None);
    }
    if m.focus_btn == Some(BtnId::OpenSettings) {
        draw_focus_ring(surf, set_r, 8.0 * s, s, pal);
    }
    let set_col = if hov_set {
        pal.ink_primary
    } else {
        pal.ink_muted
    };
    svg::draw_icon(
        surf,
        Icon::Settings,
        set_r.left as f32 + 12.0 * s,
        (set_r.top + set_r.bottom) as f32 * 0.5,
        13.5 * s,
        1.65 * s,
        set_col,
        0.9,
    );
    txt.draw_text(
        str_t.settings_link,
        RectI::new(set_r.left + sc(24), set_r.top, set_r.right, set_r.bottom),
        TextStyle::Micro,
        set_col,
        TextAlign::Left,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn paint_acoustic_bay(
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
    let stage_r = RectI::new(pad, sc(54), w - pad, sc(236));
    surf.elevated_pill(
        stage_r,
        18.0 * s,
        pal.bg_surface,
        Some((pal.border_subtle, 0.85)),
        pal,
        8.0 * s,
        s,
    );

    let wave_mode = resolve_wave_mode(m);
    draw_siri_ribbon(
        surf,
        RectI::new(
            stage_r.left + sc(14),
            stage_r.top + sc(14),
            stage_r.right - sc(14),
            stage_r.bottom - sc(72),
        ),
        &m.wave,
        m.has_real_bands.then_some(&m.live_bands),
        wave_mode,
        pal,
    );

    paint_neko_medallion(m, surf, stage_r, s, pal);
    paint_audition_bar(m, surf, txt, hits, stage_r, dpi, pal);

    let (title, title_col, sub) = resolve_status_copy(m, pal, str_t);
    txt.draw_text(
        title,
        RectI::new(
            stage_r.left + sc(16),
            stage_r.bottom - sc(72),
            stage_r.right - sc(16),
            stage_r.bottom - sc(48),
        ),
        TextStyle::TitleMd,
        title_col,
        TextAlign::Center,
        false,
    );
    txt.draw_text(
        &sub,
        RectI::new(
            stage_r.left + sc(14),
            stage_r.bottom - sc(50),
            stage_r.right - sc(14),
            stage_r.bottom - sc(31),
        ),
        TextStyle::Micro,
        pal.ink_muted,
        TextAlign::Center,
        false,
    );

    // Bottom Studio Instrumentation Strip (Gain Reduction Peak-Hold LEDs OR A/B Playhead Rail)
    let strip_r = RectI::new(
        stage_r.left + sc(12),
        stage_r.bottom - sc(28),
        stage_r.right - sc(12),
        stage_r.bottom - sc(8),
    );
    match m.audition {
        AuditionUi::PlayingRaw {
            progress, cut_db, ..
        } => {
            paint_audition_playhead_strip(
                surf, txt, strip_r, progress, false, cut_db, m.lang, dpi, pal,
            );
        }
        AuditionUi::PlayingClean {
            progress, cut_db, ..
        } => {
            paint_audition_playhead_strip(
                surf, txt, strip_r, progress, true, cut_db, m.lang, dpi, pal,
            );
        }
        _ => {
            let active = m.control.enabled && !m.control.muted && m.has_engine;
            paint_gr_instrument_strip(
                surf,
                txt,
                strip_r,
                &m.meter,
                active,
                m.control.cough_guard || m.control.strict_gate,
                m.control.voice_lock && m.settings.has_voiceprint,
                m.lang,
                dpi,
                pal,
            );
        }
    }
}

fn resolve_wave_mode(m: &DeckModel) -> WaveVisualMode {
    match m.audition {
        AuditionUi::Recording { .. } | AuditionUi::EnrollingVoice { .. } => {
            WaveVisualMode::ActiveBalanced
        }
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
    }
}

fn paint_neko_medallion(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    stage_r: RectI,
    s: f32,
    pal: &Palette,
) {
    let aud_busy = matches!(
        m.audition,
        AuditionUi::Recording { .. }
            | AuditionUi::EnrollingVoice { .. }
            | AuditionUi::PlayingRaw { .. }
            | AuditionUi::PlayingClean { .. }
    );
    let pose = if !aud_busy && (m.control.muted || !m.control.enabled) {
        NekoPose::Nap
    } else {
        NekoPose::Peek
    };
    let ring = match m.audition {
        AuditionUi::Recording { .. } => pal.danger_accent,
        AuditionUi::EnrollingVoice { .. } => pal.accent_fill,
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
    let (cx, cy) = (
        stage_r.left as f32 + 25.0 * s,
        stage_r.top as f32 + 24.0 * s,
    );
    surf.fill_circle(cx, cy, 14.5 * s, ring, 0.55);
    surf.fill_circle(cx, cy, 13.2 * s, Rgb(36, 36, 36), 0.98);
    draw_neko_mark(
        surf,
        cx,
        cy,
        22.0 * s,
        true,
        pose,
        natural_blink_envelope(m.orb_phase),
        0.98,
    );
}

fn resolve_status_copy(
    m: &DeckModel,
    pal: &Palette,
    str_t: DeckStrings,
) -> (&'static str, Rgb, String) {
    let vi = m.lang == Lang::Vi;
    match m.audition {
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
        AuditionUi::EnrollingVoice { elapsed_s, max_s } => {
            let title = if vi {
                "Đang học giọng nói của bạn..."
            } else {
                "Enrolling your voice..."
            };
            let sub = if vi {
                format!(
                    "Chỉ lưu trong RAM · {:.1}s / {:.0}s · Nói một câu tự nhiên",
                    elapsed_s, max_s
                )
            } else {
                format!(
                    "RAM only · {:.1}s / {:.0}s · Speak a natural sentence",
                    elapsed_s, max_s
                )
            };
            (title, pal.accent_fill, sub)
        }
        AuditionUi::Ready { duration_s, cut_db } => {
            if !m.has_engine {
                return (
                    str_t.audition_no_model_title,
                    pal.warn_ink,
                    str_t.audition_no_model_sub.to_string(),
                );
            }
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
        AuditionUi::Idle => resolve_idle_status_copy(m, pal, str_t),
    }
}

fn resolve_idle_status_copy(
    m: &DeckModel,
    pal: &Palette,
    str_t: DeckStrings,
) -> (&'static str, Rgb, String) {
    if !m.has_engine && !m.control.muted {
        return (
            str_t.audition_no_model_title,
            pal.warn_ink,
            str_t.audition_no_model_sub.to_string(),
        );
    }
    if m.control.muted {
        return (
            str_t.status_muted,
            pal.danger_ink,
            str_t.sub_muted.to_string(),
        );
    }
    if !m.control.enabled {
        let sub = if m.audio_source == AudioSource::LocalMic && !m.mic_name.is_empty() {
            format!("{} · {:.0} dBFS", short_mic_name(&m.mic_name), m.in_db)
        } else {
            str_t.sub_paused.to_string()
        };
        return (str_t.status_paused, pal.warn_ink, sub);
    }
    let sub = format_live_telemetry_sub(
        m.audio_source,
        &m.mic_name,
        m.in_db,
        m.out_db,
        m.reduction_db,
        m.proc_ms,
        m.lang,
        str_t,
    );
    (str_t.status_active, pal.ink_primary, sub)
}
