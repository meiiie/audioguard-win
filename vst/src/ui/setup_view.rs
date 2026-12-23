//! Pure `#![forbid(unsafe_code)]` AudioGuardSetup renderer & hit-tester supporting the full
//! installer lifecycle: Fresh Install, Already-Installed Maintenance Hub (Launch / Repair /
//! Uninstall), Ready Launch/Close, Removed, and Failed (Retry / Open Log / Close).

use super::brand::{NekoPose, natural_blink_envelope};
use super::color::Palette;
use super::deck_view::{TextAlign, TextSink, TextStyle, scale_px};
use super::i18n::setup_strings;
use super::setup_state::{SetupMotion, SetupSnapshot};
use super::surface::{RectI, Surface};
use super::svg::{self, Icon};
use super::wave::{OrbCenter, OrbMood, draw_aura_orb};

pub const SETUP_LOGICAL_W: i32 = 468;
pub const SETUP_LOGICAL_H: i32 = 318;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetupBtn {
    Lang,
    Theme,
    Min,
    CloseWin,
    MaintLaunch,
    MaintRepair,
    MaintUninstall,
    ReadyLaunch,
    ReadyClose,
    Retry,
    ErrorLog,
    ErrorClose,
}

#[derive(Debug, Clone, Copy)]
pub struct SetupHit {
    pub btn: SetupBtn,
    pub rect: RectI,
}

pub fn header_rects(w: i32, dpi: u32) -> (RectI, RectI, RectI, RectI) {
    let sc = |v: i32| scale_px(v, dpi);
    let top = sc(12);
    let bh = sc(26);
    let rpad = sc(12);
    let bw = sc(28);
    let close_r = RectI::new(w - rpad - bw, top, w - rpad, top + bh);
    let min_r = RectI::new(
        close_r.left - sc(4) - bw,
        top,
        close_r.left - sc(4),
        top + bh,
    );
    let theme_r = RectI::new(min_r.left - sc(8) - bw, top, min_r.left - sc(8), top + bh);
    let lang_r = RectI::new(
        theme_r.left - sc(4) - sc(32),
        top,
        theme_r.left - sc(4),
        top + bh,
    );
    (lang_r, theme_r, min_r, close_r)
}

pub fn setup_action_buttons(w: i32, h: i32, dpi: u32, snap: &SetupSnapshot) -> Vec<SetupHit> {
    let sc = |v: i32| scale_px(v, dpi);
    let (lang_r, theme_r, min_r, close_r) = header_rects(w, dpi);
    let mut out = vec![
        SetupHit {
            btn: SetupBtn::Lang,
            rect: lang_r,
        },
        SetupHit {
            btn: SetupBtn::Theme,
            rect: theme_r,
        },
        SetupHit {
            btn: SetupBtn::Min,
            rect: min_r,
        },
        SetupHit {
            btn: SetupBtn::CloseWin,
            rect: close_r,
        },
    ];

    let by = h - sc(54);
    let bh = sc(36);
    let pad = sc(26);
    let gap = sc(10);

    if snap.is_maintenance() {
        let bw = (w - pad * 2 - gap * 2) / 3;
        let r0 = RectI::new(pad, by, pad + bw, by + bh);
        let r1 = RectI::new(r0.right + gap, by, r0.right + gap + bw, by + bh);
        let r2 = RectI::new(r1.right + gap, by, w - pad, by + bh);
        out.push(SetupHit {
            btn: SetupBtn::MaintLaunch,
            rect: r0,
        });
        out.push(SetupHit {
            btn: SetupBtn::MaintRepair,
            rect: r1,
        });
        out.push(SetupHit {
            btn: SetupBtn::MaintUninstall,
            rect: r2,
        });
    } else if snap.is_ready() {
        let lw = sc(148);
        let cw = sc(96);
        let x0 = (w - (lw + gap + cw)) / 2;
        out.push(SetupHit {
            btn: SetupBtn::ReadyLaunch,
            rect: RectI::new(x0, by, x0 + lw, by + bh),
        });
        out.push(SetupHit {
            btn: SetupBtn::ReadyClose,
            rect: RectI::new(x0 + lw + gap, by, x0 + lw + gap + cw, by + bh),
        });
    } else if snap.is_finished() {
        let cw = sc(116);
        let x0 = (w - cw) / 2;
        out.push(SetupHit {
            btn: SetupBtn::ReadyClose,
            rect: RectI::new(x0, by, x0 + cw, by + bh),
        });
    } else if snap.is_failed() {
        if snap.has_log {
            let rw = sc(104);
            let lw = sc(108);
            let cw = sc(88);
            let total = rw + lw + cw + gap * 2;
            let x0 = (w - total) / 2;
            out.push(SetupHit {
                btn: SetupBtn::Retry,
                rect: RectI::new(x0, by, x0 + rw, by + bh),
            });
            out.push(SetupHit {
                btn: SetupBtn::ErrorLog,
                rect: RectI::new(x0 + rw + gap, by, x0 + rw + gap + lw, by + bh),
            });
            out.push(SetupHit {
                btn: SetupBtn::ErrorClose,
                rect: RectI::new(
                    x0 + rw + lw + gap * 2,
                    by,
                    x0 + rw + lw + gap * 2 + cw,
                    by + bh,
                ),
            });
        } else {
            let rw = sc(116);
            let cw = sc(104);
            let x0 = (w - (rw + gap + cw)) / 2;
            out.push(SetupHit {
                btn: SetupBtn::Retry,
                rect: RectI::new(x0, by, x0 + rw, by + bh),
            });
            out.push(SetupHit {
                btn: SetupBtn::ErrorClose,
                rect: RectI::new(x0 + rw + gap, by, x0 + rw + gap + cw, by + bh),
            });
        }
    }
    out
}

pub fn hit_test_setup(
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    dpi: u32,
    snap: &SetupSnapshot,
) -> Option<SetupBtn> {
    setup_action_buttons(w, h, dpi, snap)
        .into_iter()
        .rev()
        .find(|hit| hit.rect.contains(x, y))
        .map(|hit| hit.btn)
}

#[allow(clippy::too_many_arguments)]
fn paint_setup_header(
    snap: &SetupSnapshot,
    motion: &SetupMotion,
    hover: Option<SetupBtn>,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    dpi: u32,
    pal: &Palette,
    strs: super::i18n::SetupStrings,
) {
    let w = surf.w;
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let (lang_r, theme_r, min_r, close_r) = header_rects(w, dpi);
    for (btn, rect, is_close) in [
        (SetupBtn::Lang, lang_r, false),
        (SetupBtn::Theme, theme_r, false),
        (SetupBtn::Min, min_r, false),
        (SetupBtn::CloseWin, close_r, true),
    ] {
        if hover == Some(btn) {
            let bg = if is_close {
                pal.danger_soft
            } else {
                pal.bg_hover
            };
            surf.round_rect(rect, 7.0 * s, Some((bg, 1.0)), None);
        } else if matches!(btn, SetupBtn::Lang | SetupBtn::Theme) {
            surf.round_rect(
                rect,
                7.0 * s,
                Some((pal.bg_track, 0.65)),
                Some((pal.border_subtle, 1.0 * s, 0.65)),
            );
        }
    }
    let ic_col = |b: SetupBtn, danger: bool| {
        if hover == Some(b) {
            if danger {
                pal.danger_ink
            } else {
                pal.ink_primary
            }
        } else {
            pal.ink_secondary
        }
    };
    let theme_ic = if motion.is_light() {
        Icon::Moon
    } else {
        Icon::Sun
    };
    for (ic, r, btn, danger) in [
        (theme_ic, theme_r, SetupBtn::Theme, false),
        (Icon::Minus, min_r, SetupBtn::Min, false),
        (Icon::X, close_r, SetupBtn::CloseWin, true),
    ] {
        svg::draw_icon(
            surf,
            ic,
            (r.left + r.right) as f32 * 0.5,
            (r.top + r.bottom) as f32 * 0.5,
            13.5 * s,
            1.7 * s,
            ic_col(btn, danger),
            0.93,
        );
    }
    let healthy_maint = snap.is_maintenance() && snap.lifecycle.models_ready;
    let dot_col = if snap.is_failed() {
        pal.danger_accent
    } else if snap.is_finished() || healthy_maint {
        pal.ok_accent
    } else {
        pal.wave_cobalt
    };
    surf.fill_circle(sc(20) as f32, sc(25) as f32, 3.4 * s, dot_col, 0.94);
    txt.draw_text(
        strs.brand,
        RectI::new(sc(30), sc(12), sc(240), sc(38)),
        TextStyle::MicroBold,
        pal.ink_muted,
        TextAlign::Left,
        false,
    );
    txt.draw_text(
        motion.lang.code(),
        lang_r,
        TextStyle::MicroBold,
        ic_col(SetupBtn::Lang, false),
        TextAlign::Center,
        false,
    );
}

fn paint_setup_progress(
    snap: &SetupSnapshot,
    motion: &SetupMotion,
    surf: &mut Surface<'_>,
    dpi: u32,
    pal: &Palette,
) {
    let w = surf.w;
    let sc = |v: i32| scale_px(v, dpi);
    let bar_x = sc(46);
    let bar_w = w - bar_x * 2;
    let bar_y = sc(218);
    let bar_h = sc(6).max(4);
    let rad = bar_h as f32 * 0.5;
    surf.round_rect(
        RectI::new(bar_x, bar_y, bar_x + bar_w, bar_y + bar_h),
        rad,
        Some((pal.bg_track, 1.0)),
        None,
    );
    if snap.target_pct.is_some() {
        let pct = (motion.progress_spring.value / 100.0).clamp(0.0, 1.0);
        let fw = ((bar_w as f32) * pct).round() as i32;
        if fw >= bar_h {
            surf.round_rect(
                RectI::new(bar_x, bar_y, bar_x + fw.min(bar_w), bar_y + bar_h),
                rad,
                Some((pal.wave_cobalt, 1.0)),
                None,
            );
        }
    } else {
        let sw = (bar_w as f32 * 0.30).round() as i32;
        let offset = (motion.sweep_t * (bar_w + sw) as f32) as i32;
        let x0 = (bar_x - sw + offset).max(bar_x);
        let x1 = (bar_x - sw + offset + sw).min(bar_x + bar_w);
        if x1 > x0 + 2 {
            surf.round_rect(
                RectI::new(x0, bar_y, x1, bar_y + bar_h),
                rad,
                Some((pal.wave_cobalt, 1.0)),
                None,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_setup_buttons(
    snap: &SetupSnapshot,
    hover: Option<SetupBtn>,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    dpi: u32,
    pal: &Palette,
    strs: super::i18n::SetupStrings,
) {
    let s = dpi as f32 / 96.0;
    for hit in setup_action_buttons(surf.w, surf.h, dpi, snap) {
        if matches!(
            hit.btn,
            SetupBtn::Lang | SetupBtn::Theme | SetupBtn::Min | SetupBtn::CloseWin
        ) {
            continue;
        }
        let hov = hover == Some(hit.btn);
        let is_primary = match hit.btn {
            SetupBtn::MaintLaunch => snap.lifecycle.models_ready,
            SetupBtn::MaintRepair => !snap.lifecycle.models_ready,
            SetupBtn::ReadyLaunch | SetupBtn::Retry => true,
            _ => false,
        };
        let (bg, border, fg) = if is_primary {
            (
                if hov {
                    pal.accent_hover
                } else {
                    pal.accent_fill
                },
                None,
                pal.ink_on_accent,
            )
        } else if hit.btn == SetupBtn::MaintUninstall && hov {
            (
                pal.danger_soft,
                Some((pal.danger_accent, 0.85)),
                pal.danger_ink,
            )
        } else {
            (
                if hov { pal.bg_hover } else { pal.bg_surface },
                Some((pal.border_strong, 0.90)),
                if hov {
                    pal.ink_primary
                } else {
                    pal.ink_secondary
                },
            )
        };
        surf.elevated_pill(hit.rect, 10.0 * s, bg, border, pal, 5.0 * s, s);
        let lbl = match hit.btn {
            SetupBtn::MaintLaunch | SetupBtn::ReadyLaunch => strs.btn_launch,
            SetupBtn::MaintRepair => {
                if snap.lifecycle.models_ready {
                    strs.btn_repair
                } else {
                    strs.btn_finish
                }
            }
            SetupBtn::MaintUninstall => strs.btn_uninstall,
            SetupBtn::Retry => strs.btn_retry,
            SetupBtn::ErrorLog => strs.btn_open_log,
            SetupBtn::ReadyClose | SetupBtn::ErrorClose => strs.btn_close,
            _ => "",
        };
        txt.draw_text(
            lbl,
            hit.rect,
            TextStyle::Control,
            fg,
            TextAlign::Center,
            false,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn paint_setup_surface(
    snap: &SetupSnapshot,
    motion: &SetupMotion,
    hover: Option<SetupBtn>,
    surf: &mut Surface<'_>,
    txt: &mut dyn TextSink,
    dpi: u32,
) {
    let (w, h) = (surf.w, surf.h);
    let s = dpi as f32 / 96.0;
    let sc = |v: i32| scale_px(v, dpi);
    let pal = Palette::blended(motion.theme_blend.value);
    let strs = setup_strings(motion.lang);

    surf.clear(pal.bg_canvas, 0xFF);
    paint_setup_header(snap, motion, hover, surf, txt, dpi, &pal, strs);

    let healthy_maint = snap.is_maintenance() && snap.lifecycle.models_ready;
    let (mood, pose) = if snap.is_failed() {
        (OrbMood::Error, NekoPose::Peek)
    } else if snap.is_finished() || healthy_maint {
        (OrbMood::Success, NekoPose::Mochi)
    } else {
        (OrbMood::Acoustic, NekoPose::Peek)
    };
    draw_aura_orb(
        surf,
        w as f32 * 0.5,
        sc(94) as f32,
        42.0 * s,
        s,
        motion.orb_phase,
        if snap.is_maintenance() { 0.38 } else { 0.55 },
        mood,
        OrbCenter::Neko {
            pose,
            blink: natural_blink_envelope(motion.orb_phase),
        },
        &pal,
    );

    if snap.is_busy() {
        paint_setup_progress(snap, motion, surf, dpi, &pal);
    } else {
        paint_setup_buttons(snap, hover, surf, txt, dpi, &pal, strs);
    }

    surf.draw_ripples(&motion.ripples, s, pal.wave_cobalt);
    let title_y = if snap.is_busy() { sc(158) } else { sc(154) };
    txt.draw_text(
        snap.localized_title(motion.lang),
        RectI::new(sc(24), title_y, w - sc(24), title_y + sc(34)),
        TextStyle::TitleMd,
        if snap.is_failed() {
            pal.danger_ink
        } else {
            pal.ink_primary
        },
        TextAlign::Center,
        false,
    );

    let sub = snap.localized_subtitle(motion.lang);
    if !sub.is_empty() {
        let sub_top = if snap.is_busy() { sc(238) } else { sc(194) };
        let sub_bot = if snap.is_busy() {
            h - sc(16)
        } else {
            h - sc(64)
        };
        txt.draw_text(
            &sub,
            RectI::new(sc(28), sub_top, w - sc(28), sub_bot),
            TextStyle::Body,
            pal.ink_secondary,
            TextAlign::Center,
            true,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::color::{Rgb, ThemePref};
    use crate::ui::i18n::Lang;
    use crate::ui::setup_state::{InstalledLifecycle, SetupPhase};

    struct NullSink;
    impl TextSink for NullSink {
        fn draw_text(&mut self, _: &str, _: RectI, _: TextStyle, _: Rgb, _: TextAlign, _: bool) {}
    }

    #[test]
    fn setup_view_maintenance_hit_tests_and_renders_deterministically() {
        let snap = SetupSnapshot::maintenance(InstalledLifecycle {
            is_installed: true,
            version: Some("0.1.0".into()),
            models_ready: true,
            eq_apo_connected: false,
            obs_connected: false,
            deck_running: false,
        });
        let w = SETUP_LOGICAL_W;
        let h = SETUP_LOGICAL_H;
        let btns = setup_action_buttons(w, h, 96, &snap);
        let launch = btns
            .iter()
            .find(|b| b.btn == SetupBtn::MaintLaunch)
            .expect("MaintLaunch button");
        assert_eq!(
            hit_test_setup(
                (launch.rect.left + launch.rect.right) / 2,
                (launch.rect.top + launch.rect.bottom) / 2,
                w,
                h,
                96,
                &snap
            ),
            Some(SetupBtn::MaintLaunch)
        );

        let motion = SetupMotion::new(Lang::Vi, ThemePref::Dark, false, 100.0);
        let mut a = vec![0u32; (w * h) as usize];
        let mut b = vec![0u32; (w * h) as usize];
        let mut sink = NullSink;
        for buf in [&mut a, &mut b] {
            let mut s = Surface { w, h, px: buf };
            paint_setup_surface(
                &snap,
                &motion,
                Some(SetupBtn::MaintLaunch),
                &mut s,
                &mut sink,
                96,
            );
        }
        assert_eq!(a, b);
        let mut failed = SetupSnapshot::default();
        failed.fail("err".into(), true);
        let fbtns = setup_action_buttons(w, h, 96, &failed);
        assert!(fbtns.iter().any(|b| b.btn == SetupBtn::Retry));
        assert!(fbtns.iter().any(|b| b.btn == SetupBtn::ErrorLog));
        assert!(fbtns.iter().any(|b| b.btn == SetupBtn::ErrorClose));
        assert_eq!(failed.phase, SetupPhase::Failed);
    }
}
