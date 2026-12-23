//! Pure `#![forbid(unsafe_code)]` Settings view renderer (`Gõ F8 & Phím tắt` | `Âm thanh & Mô hình`)
//! featuring tactile physical keycaps (`Ctrl` `Alt` `N`) for live global hotkey rebinding.

#![forbid(unsafe_code)]

use crate::domain::{HotkeySlot, Lang};

use super::color::Palette;
use super::controls::{paint_compact_choice, paint_pill_btn};
use super::deck_onboarding::paint_utility_header;
use super::deck_view::{HitTarget, TextAlign, TextSink, TextStyle, draw_focus_ring, scale_px};
use super::meters::paint_hotkey_keycaps;
use super::settings_audio_view::paint_tab_audio_models;
use super::settings_state::{DictateUiState, SettingsTab};
use super::state::{BtnId, DeckModel};
use super::surface::{RectI, Surface};
use super::svg::{self, Icon};

pub fn paint_settings(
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
    let vi = m.lang == Lang::Vi;

    paint_utility_header(m, surf, txt, hits, w, dpi, pal);
    paint_settings_header(m, surf, txt, hits, pad, w, dpi, pal, vi);
    paint_settings_tabs(m, surf, txt, hits, pad, w, dpi, pal, vi);

    match m.settings.tab {
        SettingsTab::DictateHotkeys => {
            paint_dictate_card(m, surf, txt, hits, pad, w, dpi, pal, vi);
            paint_hotkeys_card(m, surf, txt, hits, pad, w, dpi, pal, vi);
        }
        SettingsTab::AudioModels => {
            paint_tab_audio_models(m, surf, txt, hits, pad, w, dpi, pal, vi)
        }
    }
    paint_settings_footer(m, txt, pad, w, h, dpi, pal, vi);
}

#[allow(clippy::too_many_arguments)]
fn paint_settings_header(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    pad: i32,
    w: i32,
    dpi: u32,
    pal: &Palette,
    vi: bool,
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let back_r = RectI::new(pad, sc(14), pad + sc(106), sc(42));
    hits.push(HitTarget {
        id: BtnId::SettingsBack,
        rect: back_r,
    });
    let hov = m.hover_btn == Some(BtnId::SettingsBack);
    if hov {
        surf.round_rect(back_r, 8.0 * s, Some((pal.bg_hover, 0.85)), None);
    }
    if m.focus_btn == Some(BtnId::SettingsBack) {
        draw_focus_ring(surf, back_r, 8.0 * s, s, pal);
    }
    let col = if hov { pal.ink_primary } else { pal.ink_muted };
    svg::draw_icon(
        surf,
        Icon::ChevronLeft,
        back_r.left as f32 + 12.0 * s,
        (back_r.top + back_r.bottom) as f32 * 0.5,
        15.0 * s,
        1.7 * s,
        col,
        0.95,
    );
    txt.draw_text(
        if vi { "Quay lại" } else { "Back" },
        RectI::new(
            back_r.left + sc(24),
            back_r.top,
            back_r.right,
            back_r.bottom,
        ),
        TextStyle::Micro,
        col,
        TextAlign::Left,
        false,
    );
    txt.draw_text(
        if vi { "Cài đặt" } else { "Settings" },
        RectI::new(pad, sc(48), w - pad, sc(78)),
        TextStyle::DisplayLg,
        pal.ink_primary,
        TextAlign::Left,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
fn paint_settings_tabs(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    pad: i32,
    w: i32,
    dpi: u32,
    pal: &Palette,
    vi: bool,
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let track = RectI::new(pad, sc(84), w - pad, sc(122));
    surf.round_rect(
        track,
        12.0 * s,
        Some((pal.bg_track, 1.0)),
        Some((pal.border_subtle, 1.0 * s, 0.85)),
    );
    let inset = sc(4);
    let half_w = (track.width() - inset * 2) / 2;
    let active_idx = usize::from(m.settings.tab == SettingsTab::AudioModels);
    let thumb_x = track.left + inset + active_idx as i32 * half_w;
    surf.elevated_pill(
        RectI::new(
            thumb_x,
            track.top + inset,
            thumb_x + half_w,
            track.bottom - inset,
        ),
        8.5 * s,
        pal.bg_selected,
        Some((pal.border_strong, 0.7)),
        pal,
        4.0 * s,
        s,
    );
    let tabs = [
        (
            BtnId::SettingsTabDictate,
            if vi {
                "Gõ F8 & Phím tắt"
            } else {
                "Dictate & Keys"
            },
            0usize,
        ),
        (
            BtnId::SettingsTabAudio,
            if vi {
                "Âm thanh & Mô hình"
            } else {
                "Audio & Models"
            },
            1usize,
        ),
    ];
    for (id, label, idx) in tabs {
        let tx0 = track.left + inset + idx as i32 * half_w;
        let r = RectI::new(tx0, track.top + inset, tx0 + half_w, track.bottom - inset);
        hits.push(HitTarget { id, rect: r });
        if m.focus_btn == Some(id) {
            draw_focus_ring(surf, r, 8.5 * s, s, pal);
        }
        let col = if idx == active_idx || m.hover_btn == Some(id) {
            pal.ink_primary
        } else {
            pal.ink_secondary
        };
        txt.draw_text(
            label,
            r,
            TextStyle::MicroBold,
            col,
            TextAlign::Center,
            false,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_dictate_card(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    pad: i32,
    w: i32,
    dpi: u32,
    pal: &Palette,
    vi: bool,
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let card1 = RectI::new(pad, sc(136), w - pad, sc(270));
    surf.elevated_pill(
        card1,
        15.0 * s,
        pal.bg_surface,
        Some((pal.border_subtle, 0.9)),
        pal,
        5.0 * s,
        s,
    );
    txt.draw_text(
        if vi {
            "Gõ bàn phím bằng giọng nói (F8)"
        } else {
            "Voice-to-Keyboard Dictation (F8)"
        },
        RectI::new(
            card1.left + sc(14),
            card1.top + sc(10),
            card1.right - sc(104),
            card1.top + sc(32),
        ),
        TextStyle::Control,
        pal.ink_primary,
        TextAlign::Left,
        false,
    );
    let dic_running = m.settings.dictate_state == DictateUiState::Running;
    let dic_missing = m.settings.dictate_state == DictateUiState::MissingBundle;
    let dic_lbl = match (dic_running, dic_missing, vi) {
        (true, _, true) => "Đang bật",
        (true, _, false) => "Running",
        (false, true, true) => "Chưa có",
        (false, true, false) => "Missing",
        (false, false, true) => "Bật F8",
        (false, false, false) => "Start F8",
    };
    paint_pill_btn(
        m,
        surf,
        txt,
        hits,
        BtnId::ToggleDictate,
        RectI::new(
            card1.right - sc(98),
            card1.top + sc(10),
            card1.right - sc(12),
            card1.top + sc(36),
        ),
        dic_lbl,
        dic_running,
        dic_missing,
        dpi,
        pal,
    );
    paint_dictate_card_rows(m, surf, txt, hits, card1, dpi, pal, vi);
}

#[allow(clippy::too_many_arguments)]
fn paint_dictate_card_rows(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    card1: RectI,
    dpi: u32,
    pal: &Palette,
    vi: bool,
) {
    let sc = |v: i32| scale_px(v, dpi);
    let row1_y = card1.top + sc(48);
    let half_inner = (card1.width() - sc(36)) / 2;
    let eng_r = RectI::new(
        card1.left + sc(14),
        row1_y,
        card1.left + sc(14) + half_inner,
        row1_y + sc(34),
    );
    let ges_r = RectI::new(
        eng_r.right + sc(8),
        row1_y,
        card1.right - sc(14),
        row1_y + sc(34),
    );
    paint_compact_choice(
        m,
        surf,
        txt,
        hits,
        BtnId::SetDictateEngine,
        eng_r,
        m.settings.dictate_engine_label(m.lang),
        dpi,
        pal,
    );
    paint_compact_choice(
        m,
        surf,
        txt,
        hits,
        BtnId::SetDictateGesture,
        ges_r,
        m.settings.dictate_gesture_label(m.lang),
        dpi,
        pal,
    );

    let row2_y = card1.top + sc(92);
    txt.draw_text(
        if vi {
            "Thanh phụ đề nổi trực tiếp khi nói"
        } else {
            "Floating live-caption HUD while speaking"
        },
        RectI::new(
            card1.left + sc(14),
            row2_y,
            card1.right - sc(92),
            row2_y + sc(28),
        ),
        TextStyle::Micro,
        pal.ink_secondary,
        TextAlign::Left,
        false,
    );
    let hud_lbl = match (m.settings.prefs.dictate_hud, vi) {
        (true, true) => "Bật",
        (true, false) => "On",
        (false, true) => "Tắt",
        (false, false) => "Off",
    };
    paint_pill_btn(
        m,
        surf,
        txt,
        hits,
        BtnId::SetDictateHud,
        RectI::new(
            card1.right - sc(82),
            row2_y + sc(1),
            card1.right - sc(14),
            row2_y + sc(27),
        ),
        hud_lbl,
        m.settings.prefs.dictate_hud,
        false,
        dpi,
        pal,
    );
}

#[allow(clippy::too_many_arguments)]
fn paint_hotkey_row(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    card2: RectI,
    idx: usize,
    slot: HotkeySlot,
    btn_id: BtnId,
    title: &str,
    dpi: u32,
    pal: &Palette,
    vi: bool,
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let ry = card2.top + sc(44) + idx as i32 * sc(43);
    if idx > 0 {
        surf.round_rect(
            RectI::new(
                card2.left + sc(14),
                ry - sc(3),
                card2.right - sc(14),
                ry - sc(2),
            ),
            0.0,
            Some((pal.border_subtle, 0.55)),
            None,
        );
    }
    txt.draw_text(
        title,
        RectI::new(
            card2.left + sc(14),
            ry + sc(4),
            card2.right - sc(146),
            ry + sc(32),
        ),
        TextStyle::Micro,
        pal.ink_primary,
        TextAlign::Left,
        false,
    );
    let cap_zone = RectI::new(
        card2.right - sc(142),
        ry + sc(3),
        card2.right - sc(12),
        ry + sc(33),
    );
    if m.settings.capturing_hotkey == Some(slot) {
        paint_pill_btn(
            m,
            surf,
            txt,
            hits,
            btn_id,
            cap_zone,
            if vi {
                "Nhấn phím..."
            } else {
                "Press key..."
            },
            true,
            false,
            dpi,
            pal,
        );
    } else {
        hits.push(HitTarget {
            id: btn_id,
            rect: cap_zone,
        });
        if m.focus_btn == Some(btn_id) {
            draw_focus_ring(surf, cap_zone, 7.0 * s, s, pal);
        }
        paint_hotkey_keycaps(
            surf,
            txt,
            cap_zone,
            m.settings.prefs.hotkey(slot),
            m.hover_btn == Some(btn_id),
            dpi,
            pal,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_hotkeys_card(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    pad: i32,
    w: i32,
    dpi: u32,
    pal: &Palette,
    vi: bool,
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let card2 = RectI::new(pad, sc(282), w - pad, sc(552));
    surf.elevated_pill(
        card2,
        15.0 * s,
        pal.bg_surface,
        Some((pal.border_subtle, 0.9)),
        pal,
        5.0 * s,
        s,
    );
    txt.draw_text(
        if vi {
            "Phím tắt toàn cục (nhấn để đổi)"
        } else {
            "Global shortcuts (click to rebind)"
        },
        RectI::new(
            card2.left + sc(14),
            card2.top + sc(10),
            card2.right - sc(92),
            card2.top + sc(32),
        ),
        TextStyle::LabelSm,
        pal.ink_secondary,
        TextAlign::Left,
        false,
    );
    paint_compact_choice(
        m,
        surf,
        txt,
        hits,
        BtnId::ResetHotkeys,
        RectI::new(
            card2.right - sc(84),
            card2.top + sc(9),
            card2.right - sc(12),
            card2.top + sc(33),
        ),
        if vi { "Mặc định" } else { "Defaults" },
        dpi,
        pal,
    );
    let hk_rows = [
        (
            HotkeySlot::ToggleFilter,
            BtnId::HkFilter,
            if vi {
                "Bật / tạm dừng lọc"
            } else {
                "Toggle noise filter"
            },
        ),
        (
            HotkeySlot::CycleMode,
            BtnId::HkMode,
            if vi {
                "Đổi chế độ lọc"
            } else {
                "Cycle filter mode"
            },
        ),
        (
            HotkeySlot::ToggleMute,
            BtnId::HkMute,
            if vi {
                "Tắt / mở tiếng mic"
            } else {
                "Toggle mic mute"
            },
        ),
        (
            HotkeySlot::CycleAtt,
            BtnId::HkAtt,
            if vi {
                "Đổi mức khử ồn"
            } else {
                "Cycle noise cut"
            },
        ),
        (
            HotkeySlot::ToggleDictate,
            BtnId::HkDictate,
            if vi {
                "Bật / tắt Gõ F8"
            } else {
                "Toggle F8 dictation"
            },
        ),
    ];
    for (i, (slot, btn_id, title)) in hk_rows.into_iter().enumerate() {
        paint_hotkey_row(
            m, surf, txt, hits, card2, i, slot, btn_id, title, dpi, pal, vi,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_settings_footer(
    m: &DeckModel,
    txt: &mut dyn TextSink,
    pad: i32,
    w: i32,
    h: i32,
    dpi: u32,
    pal: &Palette,
    vi: bool,
) {
    let sc = |v: i32| scale_px(v, dpi);
    let foot_y = h - sc(40);
    let foot_msg = if !m.toast_text.is_empty() {
        m.toast_text.as_str()
    } else if m.settings.capturing_hotkey.is_some() {
        if vi {
            "Nhấn tổ hợp phím mới (vd Ctrl+Shift+M hoặc F9) · Esc để hủy"
        } else {
            "Press a new shortcut (e.g. Ctrl+Shift+M or F9) · Esc cancels"
        }
    } else if vi {
        "Mọi thay đổi được lưu và áp dụng tức thì."
    } else {
        "All changes are saved and applied immediately."
    };
    let foot_col = if !m.toast_text.is_empty() {
        if m.toast_ok { pal.ok_ink } else { pal.warn_ink }
    } else if m.settings.capturing_hotkey.is_some() {
        pal.accent_fill
    } else {
        pal.ink_muted
    };
    txt.draw_text(
        foot_msg,
        RectI::new(pad, foot_y, w - pad, foot_y + sc(26)),
        TextStyle::Micro,
        foot_col,
        TextAlign::Left,
        false,
    );
}
