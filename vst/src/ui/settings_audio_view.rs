//! Pure `#![forbid(unsafe_code)]` Settings Tab 2 (`Âm thanh & Mô hình`) renderer.
//!
//! Exposes all 4 pure-Rust model cores (`DFN3-LL` / `H4 Beta` / `P47_C1` / `P47_B1`),
//! `TransientGuard v2`, `Strict Non-Speech Gate`, and `CP-TSE Voice Lock` (5 s RAM enrollment).

#![forbid(unsafe_code)]

use crate::domain::ModelSlot;

use super::color::Palette;
use super::deck_view::{HitTarget, TextAlign, TextSink, TextStyle, draw_focus_ring, scale_px};
use super::state::{AuditionUi, BtnId, DeckModel};
use super::surface::{RectI, Surface};

struct AudioSettingRow {
    id: BtnId,
    title: &'static str,
    sub: String,
    badge: String,
    is_on: bool,
    is_warn: bool,
    aux_btn: Option<(BtnId, String, bool)>,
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

fn on_off_badge(on: bool, vi: bool) -> String {
    match (on, vi) {
        (true, true) => "Đang bật",
        (true, false) => "On",
        (false, true) => "Đã tắt",
        (false, false) => "Off",
    }
    .to_string()
}

fn model_row_copy(m: &DeckModel, vi: bool) -> (String, String, bool, bool) {
    let slot = m.settings.effective_slot(m.control.model_slot);
    let any_extra = m.settings.has_h4_models || m.settings.has_p47_c1 || m.settings.has_p47_b1;
    let sub = match (slot, vi) {
        (ModelSlot::P47C1, true) => "Thuần Rust · Nói gốc + Hát riêng + HPF 68 Hz",
        (ModelSlot::P47C1, false) => "Pure Rust · Speech + Singing + 68 Hz HPF",
        (ModelSlot::P47B1, true) => "Thuần Rust · P47_B1 CleanGate + HPF 68 Hz",
        (ModelSlot::P47B1, false) => "Pure Rust · P47_B1 CleanGate + 68 Hz HPF",
        (ModelSlot::H4Beta, true) => "0 ms Folded LoRA · Bảo toàn hát + HPF",
        (ModelSlot::H4Beta, false) => "0 ms Folded LoRA · Singing + 68 Hz HPF",
        (ModelSlot::Stock, true) if any_extra => "DFN3-LL Chuẩn · Nhấn đổi H4 / P47_C1 / B1",
        (ModelSlot::Stock, false) if any_extra => "Stock DFN3-LL · Switch H4 / P47_C1 / B1",
        (ModelSlot::Stock, true) => "DFN3-LL Chuẩn (MIT) + HPF 68 Hz + Limiter",
        (ModelSlot::Stock, false) => "Stock DFN3-LL (MIT) + 68 Hz HPF + Limiter",
    };
    (
        sub.to_string(),
        slot.short_tag().to_string(),
        slot != ModelSlot::Stock,
        !any_extra,
    )
}

fn voice_lock_row(m: &DeckModel, vi: bool) -> AudioSettingRow {
    let enrolling = match m.audition {
        AuditionUi::EnrollingVoice { elapsed_s, max_s } => Some((elapsed_s, max_s)),
        _ => None,
    };
    let sub = if let Some((el, mx)) = enrolling {
        if vi {
            format!("Đang học {el:.1}s/{mx:.0}s (RAM)...")
        } else {
            format!("Enrolling {el:.1}s/{mx:.0}s (RAM)...")
        }
    } else if m.settings.has_voiceprint {
        match (m.settings.has_campp, m.settings.has_campp_enrolled, vi) {
            (true, true, true) => "CAM++ 192D · Tách Nam/Nữ cùng giới",
            (true, true, false) => "CAM++ 192D · Male & Female safe",
            (true, false, true) => "Bấm 'Học lại' để bật CAM++ 192D",
            (true, false, false) => "Click 'Re-enroll' for CAM++ 192D",
            (false, _, true) => "0-DLL · Dìm giọng lạ -32 dB",
            (false, _, false) => "0-DLL · Cuts others -32 dB",
        }
        .to_string()
    } else if m.settings.has_campp {
        if vi {
            "CAM++ 192D · Bấm 'Học 5s' (RAM)"
        } else {
            "CAM++ 192D · Click 'Enroll 5s'"
        }
        .to_string()
    } else if vi {
        "Nhấn 'Học 5s' (chỉ lưu RAM)".to_string()
    } else {
        "Click 'Enroll 5s' (RAM only)".to_string()
    };
    let aux_label = if let Some((el, _)) = enrolling {
        format!("{el:.1}s")
    } else if m.settings.has_voiceprint {
        if vi { "Học lại" } else { "Re-enroll" }.to_string()
    } else if vi {
        "Học 5s".to_string()
    } else {
        "Enroll 5s".to_string()
    };
    AudioSettingRow {
        id: BtnId::SetVoiceLock,
        title: if vi {
            "Chỉ giọng bạn (CP-TSE)"
        } else {
            "Voice Lock (CP-TSE)"
        },
        sub,
        badge: on_off_badge(m.control.voice_lock && m.settings.has_voiceprint, vi),
        is_on: m.control.voice_lock && m.settings.has_voiceprint,
        is_warn: !m.settings.has_voiceprint,
        aux_btn: Some((BtnId::EnrollVoice, aux_label, enrolling.is_some())),
    }
}

fn build_audio_rows(m: &DeckModel, vi: bool) -> [AudioSettingRow; 7] {
    let (model_sub, model_badge, model_on, model_warn) = model_row_copy(m, vi);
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
            badge: if vi { "Đổi mic" } else { "Switch" }.into(),
            is_on: false,
            is_warn: false,
            aux_btn: None,
        },
        AudioSettingRow {
            id: BtnId::SetModelSlot,
            title: if vi {
                "Lõi mô hình lọc"
            } else {
                "Denoiser engine"
            },
            sub: model_sub,
            badge: model_badge,
            is_on: model_on,
            is_warn: model_warn,
            aux_btn: None,
        },
        AudioSettingRow {
            id: BtnId::SetCoughGuard,
            title: if vi {
                "Chặn tiếng ho & hắt hơi"
            } else {
                "Cough & sneeze guard"
            },
            sub: if vi {
                "0 ms · Dìm xung ho & hắt hơi, giữ giọng"
            } else {
                "0 ms · Cuts cough/sneeze, keeps voice"
            }
            .into(),
            badge: on_off_badge(m.control.cough_guard, vi),
            is_on: m.control.cough_guard,
            is_warn: false,
            aux_btn: None,
        },
        AudioSettingRow {
            id: BtnId::SetStrictGate,
            title: if vi {
                "Lọc gắt phi-ngôn-ngữ"
            } else {
                "Strict non-speech gate"
            },
            sub: if vi {
                "Cắt tiếng cười hahaha, ngáy, thở & khóc"
            } else {
                "Cuts laughter, snoring, breath & crying"
            }
            .into(),
            badge: on_off_badge(m.control.strict_gate, vi),
            is_on: m.control.strict_gate,
            is_warn: false,
            aux_btn: None,
        },
        voice_lock_row(m, vi),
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
            aux_btn: None,
        },
        AudioSettingRow {
            id: BtnId::OpenSetup,
            title: "Equalizer APO & OBS",
            sub: eq_sub.into(),
            badge: if vi { "Mở →" } else { "Open →" }.into(),
            is_on: false,
            is_warn: !m.sys.all_ready(),
            aux_btn: None,
        },
    ]
}

#[allow(clippy::too_many_arguments)]
fn paint_row_aux_pill(
    m: &DeckModel,
    aux_id: BtnId,
    aux_lbl: &str,
    aux_busy: bool,
    aux_r: RectI,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    dpi: u32,
    pal: &Palette,
) {
    let s = dpi as f32 / 96.0;
    hits.push(HitTarget {
        id: aux_id,
        rect: aux_r,
    });
    let hov_aux = m.hover_btn == Some(aux_id);
    let (abg, afg) = if aux_busy {
        (pal.danger_soft, pal.danger_ink)
    } else if hov_aux {
        (pal.accent_fill, pal.ink_on_accent)
    } else {
        (pal.accent_soft, pal.accent_fill)
    };
    surf.round_rect(aux_r, 8.0 * s, Some((abg, 1.0)), None);
    if m.focus_btn == Some(aux_id) {
        draw_focus_ring(surf, aux_r, 8.0 * s, s, pal);
    }
    txt.draw_text(
        aux_lbl,
        aux_r,
        TextStyle::MicroBold,
        afg,
        TextAlign::Center,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
fn paint_audio_row_card(
    m: &DeckModel,
    row: AudioSettingRow,
    row_r: RectI,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    hits: &mut Vec<HitTarget>,
    dpi: u32,
    pal: &Palette,
) {
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    hits.push(HitTarget {
        id: row.id,
        rect: row_r,
    });
    let hov = m.hover_btn == Some(row.id);
    surf.elevated_pill(
        row_r,
        13.0 * s,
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
        4.5 * s,
        s,
    );
    if m.focus_btn == Some(row.id) {
        draw_focus_ring(surf, row_r, 13.0 * s, s, pal);
    }

    let b_r = RectI::new(
        row_r.right - sc(82),
        row_r.top + sc(16),
        row_r.right - sc(10),
        row_r.top + sc(44),
    );
    let text_right = if let Some((aux_id, aux_lbl, aux_busy)) = row.aux_btn {
        let aux_r = RectI::new(b_r.left - sc(74), b_r.top, b_r.left - sc(6), b_r.bottom);
        paint_row_aux_pill(
            m, aux_id, &aux_lbl, aux_busy, aux_r, surf, txt, hits, dpi, pal,
        );
        aux_r.left - sc(8)
    } else {
        b_r.left - sc(8)
    };

    txt.draw_text(
        row.title,
        RectI::new(
            row_r.left + sc(12),
            row_r.top + sc(7),
            text_right,
            row_r.top + sc(30),
        ),
        TextStyle::Control,
        pal.ink_primary,
        TextAlign::Left,
        false,
    );
    txt.draw_text(
        &row.sub,
        RectI::new(
            row_r.left + sc(12),
            row_r.top + sc(31),
            text_right,
            row_r.bottom - sc(6),
        ),
        TextStyle::Micro,
        pal.ink_muted,
        TextAlign::Left,
        false,
    );

    let (bg, fg) = if row.is_on {
        (pal.ok_fill, pal.ok_ink)
    } else if row.is_warn {
        (pal.warn_fill, pal.warn_ink)
    } else {
        (pal.accent_soft, pal.accent_fill)
    };
    surf.round_rect(b_r, 8.0 * s, Some((bg, 1.0)), None);
    txt.draw_text(
        &row.badge,
        b_r,
        TextStyle::MicroBold,
        fg,
        TextAlign::Center,
        false,
    );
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
    let sc = |v: i32| scale_px(v, dpi);
    for (i, row) in build_audio_rows(m, vi).into_iter().enumerate() {
        let top = sc(132) + i as i32 * sc(66);
        let row_r = RectI::new(pad, top, w - pad, top + sc(60));
        paint_audio_row_card(m, row, row_r, surf, txt, hits, dpi, pal);
    }
}
