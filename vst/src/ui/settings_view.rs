//! Pure `#![forbid(unsafe_code)]` Settings view renderer (`Gõ F8 & Phím tắt` | `Âm thanh & Mô hình`).

use crate::prefs::HotkeySlot;

use super::color::Palette;
use super::controls::{paint_compact_choice, paint_pill_btn};
use super::deck_onboarding::paint_utility_header;
use super::deck_view::{HitTarget, TextAlign, TextSink, TextStyle, draw_focus_ring, scale_px};
use super::i18n::Lang;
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
    let w = surf.w;
    let h = surf.h;
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let pad = sc(24);
    let vi = m.lang == Lang::Vi;

    paint_utility_header(m, surf, txt, hits, w, dpi, pal);

    // Back to Control
    let back_r = RectI::new(pad, sc(14), pad + sc(106), sc(42));
    hits.push(HitTarget {
        id: BtnId::SettingsBack,
        rect: back_r,
    });
    let hov_back = m.hover_btn == Some(BtnId::SettingsBack);
    if hov_back {
        surf.round_rect(back_r, 8.0 * s, Some((pal.bg_hover, 0.85)), None);
    }
    if m.focus_btn == Some(BtnId::SettingsBack) {
        draw_focus_ring(surf, back_r, 8.0 * s, s, pal);
    }
    svg::draw_icon(
        surf,
        Icon::ChevronLeft,
        back_r.left as f32 + 12.0 * s,
        (back_r.top + back_r.bottom) as f32 * 0.5,
        15.0 * s,
        1.7 * s,
        if hov_back {
            pal.ink_primary
        } else {
            pal.ink_muted
        },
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
        if hov_back {
            pal.ink_primary
        } else {
            pal.ink_muted
        },
        TextAlign::Left,
        false,
    );

    // Title
    txt.draw_text(
        if vi { "Cài đặt" } else { "Settings" },
        RectI::new(pad, sc(48), w - pad, sc(78)),
        TextStyle::DisplayLg,
        pal.ink_primary,
        TextAlign::Left,
        false,
    );

    // Two-tab segmented bar
    let tab_track = RectI::new(pad, sc(84), w - pad, sc(122));
    surf.round_rect(
        tab_track,
        12.0 * s,
        Some((pal.bg_track, 1.0)),
        Some((pal.border_subtle, 1.0 * s, 0.85)),
    );
    let inset = sc(4);
    let half_w = (tab_track.width() - inset * 2) / 2;
    let active_tab_idx = usize::from(m.settings.tab == SettingsTab::AudioModels);
    let thumb_x = tab_track.left + inset + active_tab_idx as i32 * half_w;
    surf.elevated_pill(
        RectI::new(
            thumb_x,
            tab_track.top + inset,
            thumb_x + half_w,
            tab_track.bottom - inset,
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
        let tx0 = tab_track.left + inset + idx as i32 * half_w;
        let r = RectI::new(
            tx0,
            tab_track.top + inset,
            tx0 + half_w,
            tab_track.bottom - inset,
        );
        hits.push(HitTarget { id, rect: r });
        let hov = m.hover_btn == Some(id);
        if m.focus_btn == Some(id) {
            draw_focus_ring(surf, r, 8.5 * s, s, pal);
        }
        txt.draw_text(
            label,
            r,
            TextStyle::MicroBold,
            if idx == active_tab_idx || hov {
                pal.ink_primary
            } else {
                pal.ink_secondary
            },
            TextAlign::Center,
            false,
        );
    }

    match m.settings.tab {
        SettingsTab::DictateHotkeys => paint_tab_dictate_hotkeys(m, surf, txt, hits, dpi, pal, vi),
        SettingsTab::AudioModels => paint_tab_audio_models(m, surf, txt, hits, dpi, pal, vi),
    }

    // Footer status / hint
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

fn paint_tab_dictate_hotkeys(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    dpi: u32,
    pal: &Palette,
    vi: bool,
) {
    let w = surf.w;
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let pad = sc(24);

    // Card 1: Bài 18 Voice-to-Keyboard Dictation settings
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
    let dic_btn = RectI::new(
        card1.right - sc(98),
        card1.top + sc(10),
        card1.right - sc(12),
        card1.top + sc(36),
    );
    paint_pill_btn(
        m,
        surf,
        txt,
        hits,
        BtnId::ToggleDictate,
        dic_btn,
        if dic_running {
            if vi { "Đang bật" } else { "Running" }
        } else if dic_missing {
            if vi { "Chưa có" } else { "Missing" }
        } else if vi {
            "Bật F8"
        } else {
            "Start F8"
        },
        dic_running,
        dic_missing,
        dpi,
        pal,
    );

    // Sub-row 1: Engine & Gesture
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

    // Sub-row 2: Floating live caption bar toggle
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
    let hud_r = RectI::new(
        card1.right - sc(82),
        row2_y + sc(1),
        card1.right - sc(14),
        row2_y + sc(27),
    );
    paint_pill_btn(
        m,
        surf,
        txt,
        hits,
        BtnId::SetDictateHud,
        hud_r,
        if m.settings.prefs.dictate_hud {
            if vi { "Bật" } else { "On" }
        } else if vi {
            "Tắt"
        } else {
            "Off"
        },
        m.settings.prefs.dictate_hud,
        false,
        dpi,
        pal,
    );

    // Card 2: Customizable global hotkeys
    let card2 = RectI::new(pad, sc(282), w - pad, sc(548));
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
    let rst_r = RectI::new(
        card2.right - sc(84),
        card2.top + sc(9),
        card2.right - sc(12),
        card2.top + sc(33),
    );
    paint_compact_choice(
        m,
        surf,
        txt,
        hits,
        BtnId::ResetHotkeys,
        rst_r,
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
        let ry = card2.top + sc(42) + i as i32 * sc(43);
        if i > 0 {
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
                card2.right - sc(128),
                ry + sc(32),
            ),
            TextStyle::Micro,
            pal.ink_primary,
            TextAlign::Left,
            false,
        );
        let pill_r = RectI::new(
            card2.right - sc(124),
            ry + sc(4),
            card2.right - sc(12),
            ry + sc(34),
        );
        let capturing = m.settings.capturing_hotkey == Some(slot);
        let label = if capturing {
            if vi {
                "Nhấn phím...".to_string()
            } else {
                "Press key...".to_string()
            }
        } else {
            m.settings.prefs.hotkey(slot).format_label()
        };
        paint_pill_btn(
            m, surf, txt, hits, btn_id, pill_r, &label, capturing, false, dpi, pal,
        );
    }
}

fn paint_tab_audio_models(
    m: &DeckModel,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    dpi: u32,
    pal: &Palette,
    vi: bool,
) {
    let w = surf.w;
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let pad = sc(24);

    let mic_sub = if m.settings.prefs.mic_device.is_empty() {
        if m.mic_name.is_empty() {
            if vi {
                "Mặc định Windows"
            } else {
                "Windows Default"
            }
            .to_string()
        } else {
            if vi {
                format!("Mặc định ({})", m.mic_name)
            } else {
                format!("Default ({})", m.mic_name)
            }
        }
    } else {
        m.settings.prefs.mic_device.clone()
    };

    let h4_on = m.settings.prefs.model_slot == 1 && m.settings.has_h4_models;
    let model_sub = if h4_on {
        if vi {
            "P41_H4 Beta · 0 ms trễ thêm, bảo toàn hát nâng cao"
        } else {
            "P41_H4 Beta · 0 ms extra latency, enhanced singing"
        }
    } else if m.settings.has_h4_models {
        if vi {
            "DFN3-LL Chuẩn · Nhấn để chuyển sang H4 Beta"
        } else {
            "Stock DFN3-LL · Click to switch to H4 Beta"
        }
    } else if vi {
        "DFN3-LL Chuẩn (MIT) · Chưa cài gói trọng số H4"
    } else {
        "Stock DFN3-LL (MIT) · H4 Beta weights not installed"
    };

    let rows = [
        (
            BtnId::SetMicDevice,
            if vi {
                "Micro đầu vào"
            } else {
                "Input microphone"
            },
            mic_sub,
            if vi { "Đổi mic" } else { "Switch" },
            false,
            false,
        ),
        (
            BtnId::SetCoughGuard,
            if vi {
                "Chặn tiếng ho & hắt hơi"
            } else {
                "Cough & sneeze guard"
            },
            if vi {
                "0 ms trễ · Dìm xung ho, giữ trọn giọng nói"
            } else {
                "0 ms latency · Cuts cough bursts, keeps voice"
            }
            .to_string(),
            if m.control.cough_guard {
                if vi { "Đang bật" } else { "On" }
            } else if vi {
                "Đã tắt"
            } else {
                "Off"
            },
            m.control.cough_guard,
            false,
        ),
        (
            BtnId::SetModelSlot,
            if vi {
                "Trọng số mô hình lọc"
            } else {
                "Denoiser weights"
            },
            model_sub.to_string(),
            if h4_on {
                "H4 Beta"
            } else if vi {
                "Chuẩn"
            } else {
                "Stock"
            },
            h4_on,
            !m.settings.has_h4_models,
        ),
        (
            BtnId::SetAutostart,
            if vi {
                "Khởi động cùng Windows"
            } else {
                "Start with Windows"
            },
            if vi {
                "Tự mở ngầm trong khay hệ thống khi bật máy"
            } else {
                "Launch quietly in system tray at sign-in"
            }
            .to_string(),
            if m.settings.prefs.autostart {
                if vi { "Đang bật" } else { "On" }
            } else if vi {
                "Đã tắt"
            } else {
                "Off"
            },
            m.settings.prefs.autostart,
            false,
        ),
        (
            BtnId::OpenSetup,
            "Equalizer APO & OBS",
            if m.sys.all_ready() {
                if vi {
                    "Đã gắn micro · Nhấn để kiểm tra hoặc đổi mic"
                } else {
                    "Mic hooked · Click to inspect or switch mic"
                }
            } else if vi {
                "Chưa hoàn tất gắn bộ lọc vào micro hệ thống"
            } else {
                "System microphone hook is not finished yet"
            }
            .to_string(),
            if vi { "Mở →" } else { "Open →" },
            false,
            !m.sys.all_ready(),
        ),
    ];

    for (i, (btn_id, title, sub, badge, is_on, is_warn)) in rows.into_iter().enumerate() {
        let top = sc(138) + i as i32 * sc(80);
        let row_r = RectI::new(pad, top, w - pad, top + sc(70));
        hits.push(HitTarget {
            id: btn_id,
            rect: row_r,
        });
        let hov = m.hover_btn == Some(btn_id);
        surf.elevated_pill(
            row_r,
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
            5.0 * s,
            s,
        );
        if m.focus_btn == Some(btn_id) {
            draw_focus_ring(surf, row_r, 14.0 * s, s, pal);
        }
        txt.draw_text(
            title,
            RectI::new(
                row_r.left + sc(14),
                row_r.top + sc(11),
                row_r.right - sc(98),
                row_r.top + sc(35),
            ),
            TextStyle::Control,
            pal.ink_primary,
            TextAlign::Left,
            false,
        );
        txt.draw_text(
            &sub,
            RectI::new(
                row_r.left + sc(14),
                row_r.top + sc(37),
                row_r.right - sc(98),
                row_r.bottom - sc(8),
            ),
            TextStyle::Micro,
            pal.ink_muted,
            TextAlign::Left,
            false,
        );
        let b_r = RectI::new(
            row_r.right - sc(88),
            row_r.top + sc(20),
            row_r.right - sc(12),
            row_r.top + sc(50),
        );
        let (bg, fg) = if is_on {
            (pal.ok_fill, pal.ok_ink)
        } else if is_warn {
            (pal.warn_fill, pal.warn_ink)
        } else {
            (pal.accent_soft, pal.accent_fill)
        };
        surf.round_rect(b_r, 9.0 * s, Some((bg, 1.0)), None);
        txt.draw_text(
            badge,
            b_r,
            TextStyle::MicroBold,
            fg,
            TextAlign::Center,
            false,
        );
    }
}
