//! Pure `#![forbid(unsafe_code)]` Settings Tab 2 (`Âm thanh & Mô hình`) renderer.

#![forbid(unsafe_code)]

use super::color::Palette;
use super::deck_view::{HitTarget, TextAlign, TextSink, TextStyle, draw_focus_ring, scale_px};
use super::state::{BtnId, DeckModel};
use super::surface::{RectI, Surface};

struct AudioSettingRow {
    id: BtnId,
    title: &'static str,
    sub: String,
    badge: &'static str,
    is_on: bool,
    is_warn: bool,
}

fn mic_subtitle(m: &DeckModel, vi: bool) -> String {
    if !m.settings.prefs.mic_device.is_empty() {
        return m.settings.prefs.mic_device.clone();
    }
    if m.mic_name.is_empty() {
        return if vi {
            "Mặc định Windows"
        } else {
            "Windows Default"
        }
        .to_string();
    }
    if vi {
        format!("Mặc định ({})", m.mic_name)
    } else {
        format!("Default ({})", m.mic_name)
    }
}

fn on_off_badge(on: bool, vi: bool) -> &'static str {
    match (on, vi) {
        (true, true) => "Đang bật",
        (true, false) => "On",
        (false, true) => "Đã tắt",
        (false, false) => "Off",
    }
}

fn build_audio_rows(m: &DeckModel, vi: bool) -> [AudioSettingRow; 5] {
    let h4_on = m.settings.prefs.model_slot == 1 && m.settings.has_h4_models;
    let model_sub = match (h4_on, m.settings.has_h4_models, vi) {
        (true, _, true) => "P41_H4 Beta · 0 ms trễ thêm, bảo toàn hát nâng cao",
        (true, _, false) => "P41_H4 Beta · 0 ms extra latency, enhanced singing",
        (false, true, true) => "DFN3-LL Chuẩn · Nhấn để chuyển sang H4 Beta",
        (false, true, false) => "Stock DFN3-LL · Click to switch to H4 Beta",
        (false, false, true) => "DFN3-LL Chuẩn (MIT) · Chưa cài gói trọng số H4",
        (false, false, false) => "Stock DFN3-LL (MIT) · H4 Beta weights not installed",
    };
    let eq_sub = match (m.sys.all_ready(), vi) {
        (true, true) => "Đã gắn micro · Nhấn để kiểm tra hoặc đổi mic",
        (true, false) => "Mic hooked · Click to inspect or switch mic",
        (false, true) => "Chưa hoàn tất gắn bộ lọc vào micro hệ thống",
        (false, false) => "System microphone hook is not finished yet",
    };
    [
        AudioSettingRow {
            id: BtnId::SetMicDevice,
            title: if vi {
                "Micro đầu vào"
            } else {
                "Input microphone"
            },
            sub: mic_subtitle(m, vi),
            badge: if vi { "Đổi mic" } else { "Switch" },
            is_on: false,
            is_warn: false,
        },
        AudioSettingRow {
            id: BtnId::SetCoughGuard,
            title: if vi {
                "Chặn tiếng ho & hắt hơi"
            } else {
                "Cough & sneeze guard"
            },
            sub: if vi {
                "0 ms trễ · Dìm xung ho, giữ trọn giọng nói"
            } else {
                "0 ms latency · Cuts cough/sneeze, keeps voice"
            }
            .into(),
            badge: on_off_badge(m.control.cough_guard, vi),
            is_on: m.control.cough_guard,
            is_warn: false,
        },
        AudioSettingRow {
            id: BtnId::SetModelSlot,
            title: if vi {
                "Trọng số mô hình lọc"
            } else {
                "Denoiser weights"
            },
            sub: model_sub.into(),
            badge: if h4_on {
                "H4 Beta"
            } else if vi {
                "Chuẩn"
            } else {
                "Stock"
            },
            is_on: h4_on,
            is_warn: !m.settings.has_h4_models,
        },
        AudioSettingRow {
            id: BtnId::SetAutostart,
            title: if vi {
                "Khởi động cùng Windows"
            } else {
                "Start with Windows"
            },
            sub: if vi {
                "Tự mở ngầm trong khay hệ thống khi bật máy"
            } else {
                "Launch quietly in system tray at sign-in"
            }
            .into(),
            badge: on_off_badge(m.settings.prefs.autostart, vi),
            is_on: m.settings.prefs.autostart,
            is_warn: false,
        },
        AudioSettingRow {
            id: BtnId::OpenSetup,
            title: "Equalizer APO & OBS",
            sub: eq_sub.into(),
            badge: if vi { "Mở →" } else { "Open →" },
            is_on: false,
            is_warn: !m.sys.all_ready(),
        },
    ]
}

#[allow(clippy::too_many_arguments)]
pub fn paint_tab_audio_models(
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
    for (i, row) in build_audio_rows(m, vi).into_iter().enumerate() {
        let top = sc(138) + i as i32 * sc(82);
        let row_r = RectI::new(pad, top, w - pad, top + sc(72));
        hits.push(HitTarget {
            id: row.id,
            rect: row_r,
        });
        let hov = m.hover_btn == Some(row.id);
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
        if m.focus_btn == Some(row.id) {
            draw_focus_ring(surf, row_r, 14.0 * s, s, pal);
        }
        txt.draw_text(
            row.title,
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
            &row.sub,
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
            row_r.top + sc(21),
            row_r.right - sc(12),
            row_r.top + sc(51),
        );
        let (bg, fg) = if row.is_on {
            (pal.ok_fill, pal.ok_ink)
        } else if row.is_warn {
            (pal.warn_fill, pal.warn_ink)
        } else {
            (pal.accent_soft, pal.accent_fill)
        };
        surf.round_rect(b_r, 9.0 * s, Some((bg, 1.0)), None);
        txt.draw_text(
            row.badge,
            b_r,
            TextStyle::MicroBold,
            fg,
            TextAlign::Center,
            false,
        );
    }
}
