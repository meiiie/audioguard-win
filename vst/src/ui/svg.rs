//! Pure-Rust deterministic 24x24 SVG icon catalog & single-pass SDF rasterizer.
//!
//! Geometry parsing lives in `svg_path`; this module caches flattened segments per icon
//! once via `OnceLock` and evaluates an AABB-culled single-pass distance field per pixel
//! with zero heap allocations per frame.

use std::sync::OnceLock;

use super::color::Rgb;
use super::surface::Surface;
use super::svg_path::{Seg, parse_path, push_circle, push_round_rect};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Icon {
    Mic,
    MicOff,
    AudioWaveform,
    Sun,
    Moon,
    Languages,
    Check,
    X,
    Minus,
    Sliders,
    ShieldCheck,
    ArrowRight,
    ChevronLeft,
    ChevronRight,
    Sparkles,
    Keyboard,
    Settings,
}

const ALL_ICONS: [Icon; 17] = [
    Icon::Mic,
    Icon::MicOff,
    Icon::AudioWaveform,
    Icon::Sun,
    Icon::Moon,
    Icon::Languages,
    Icon::Check,
    Icon::X,
    Icon::Minus,
    Icon::Sliders,
    Icon::ShieldCheck,
    Icon::ArrowRight,
    Icon::ChevronLeft,
    Icon::ChevronRight,
    Icon::Sparkles,
    Icon::Keyboard,
    Icon::Settings,
];

fn icon_index(icon: Icon) -> usize {
    match icon {
        Icon::Mic => 0,
        Icon::MicOff => 1,
        Icon::AudioWaveform => 2,
        Icon::Sun => 3,
        Icon::Moon => 4,
        Icon::Languages => 5,
        Icon::Check => 6,
        Icon::X => 7,
        Icon::Minus => 8,
        Icon::Sliders => 9,
        Icon::ShieldCheck => 10,
        Icon::ArrowRight => 11,
        Icon::ChevronLeft => 12,
        Icon::ChevronRight => 13,
        Icon::Sparkles => 14,
        Icon::Keyboard => 15,
        Icon::Settings => 16,
    }
}

static ICON_CACHE: OnceLock<[Vec<Seg>; 17]> = OnceLock::new();

fn cached_segments(icon: Icon) -> &'static [Seg] {
    let tbl = ICON_CACHE.get_or_init(|| {
        std::array::from_fn(|i| {
            let mut v = Vec::with_capacity(48);
            collect_icon_segments(ALL_ICONS[i], &mut v);
            v
        })
    });
    &tbl[icon_index(icon)]
}

/// Draw any cached 24x24 optical SVG icon centered at `(cx, cy)` with zero heap allocation
/// per frame and linear-light gamma-correct SDF anti-aliasing.
#[allow(clippy::too_many_arguments)]
pub fn draw_icon(
    surf: &mut Surface<'_>,
    icon: Icon,
    cx: f32,
    cy: f32,
    size_px: f32,
    stroke_px: f32,
    color: Rgb,
    alpha: f32,
) {
    let segs = cached_segments(icon);
    if segs.is_empty() || size_px <= 1.0 || alpha <= 0.002 {
        return;
    }

    let scale = size_px / 24.0;
    let inv_scale = 24.0 / size_px;
    let ox = cx - 12.0 * scale;
    let oy = cy - 12.0 * scale;
    let hw_local = ((stroke_px * 0.5).max(0.55)) * inv_scale;
    let max_d = hw_local + 0.70 * inv_scale;
    let max_d2 = max_d * max_d;

    let pad = (stroke_px * 0.5).max(0.55) + 1.5;
    let x_min = ((cx - size_px * 0.55 - pad).floor() as i32).max(0);
    let y_min = ((cy - size_px * 0.55 - pad).floor() as i32).max(0);
    let x_max = ((cx + size_px * 0.55 + pad).ceil() as i32).min(surf.w - 1);
    let y_max = ((cy + size_px * 0.55 + pad).ceil() as i32).min(surf.h - 1);
    if x_min > x_max || y_min > y_max {
        return;
    }

    for y in y_min..=y_max {
        let py = (y as f32 + 0.5 - oy) * inv_scale;
        for x in x_min..=x_max {
            let px = (x as f32 + 0.5 - ox) * inv_scale;
            let min_d2 = min_dist_sq(px, py, max_d, max_d2, segs);
            if min_d2 < max_d2 {
                let d_px = min_d2.sqrt() * scale;
                let cov = ((stroke_px * 0.5).max(0.55) + 0.65 - d_px).clamp(0.0, 1.0);
                if cov > 0.002 {
                    let aa = cov * cov * (3.0 - 2.0 * cov);
                    surf.blend_linear(x, y, color, aa * alpha);
                }
            }
        }
    }
}

#[inline]
fn min_dist_sq(px: f32, py: f32, max_d: f32, max_d2: f32, segs: &[Seg]) -> f32 {
    let mut best = max_d2;
    for seg in segs {
        if py < seg.y0.min(seg.y1) - max_d || py > seg.y0.max(seg.y1) + max_d {
            continue;
        }
        if px < seg.x0.min(seg.x1) - max_d || px > seg.x0.max(seg.x1) + max_d {
            continue;
        }
        let d2 = dist_seg_sq(px, py, seg.x0, seg.y0, seg.x1, seg.y1);
        if d2 < best {
            best = d2;
        }
    }
    best
}

#[inline]
fn dist_seg_sq(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let l2 = dx * dx + dy * dy;
    if l2 <= 1e-8 {
        let ex = px - x0;
        let ey = py - y0;
        return ex * ex + ey * ey;
    }
    let t = (((px - x0) * dx + (py - y0) * dy) / l2).clamp(0.0, 1.0);
    let ex = px - (x0 + t * dx);
    let ey = py - (y0 + t * dy);
    ex * ex + ey * ey
}

fn collect_icon_segments(icon: Icon, out: &mut Vec<Seg>) {
    // Verified Lucide 24x24 optical path geometry (ISC License, credited in THIRD_PARTY_NOTICES.md)
    match icon {
        Icon::Mic => {
            parse_path("M12 19v3", out);
            parse_path("M19 10v2a7 7 0 0 1-14 0v-2", out);
            push_round_rect(9.0, 2.0, 6.0, 13.0, 3.0, out);
        }
        Icon::MicOff => {
            parse_path("M12 19v3", out);
            parse_path("M15 9.34V5a3 3 0 0 0-5.68-1.33", out);
            parse_path("M16.95 16.95A7 7 0 0 1 5 12v-2", out);
            parse_path("M18.89 13.23A7 7 0 0 0 19 12v-2", out);
            parse_path("m2 2 20 20", out);
            parse_path("M9 9v3a3 3 0 0 0 5.12 2.12", out);
        }
        Icon::AudioWaveform => {
            parse_path(
                "M2 13a2 2 0 0 0 2-2V7a2 2 0 0 1 4 0v13a2 2 0 0 0 4 0V4a2 2 0 0 1 4 0v13a2 2 0 0 0 4 0v-4a2 2 0 0 1 2-2",
                out,
            );
        }
        Icon::Sun => {
            push_circle(12.0, 12.0, 4.0, 20, out);
            parse_path(
                "M12 2v2 M12 20v2 M4.93 4.93l1.41 1.41 M17.66 17.66l1.41 1.41 M2 12h2 M20 12h2 M6.34 17.66l-1.41 1.41 M19.07 4.93l-1.41 1.41",
                out,
            );
        }
        Icon::Moon => {
            parse_path("M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z", out);
        }
        Icon::Languages => {
            parse_path(
                "m5 8 6 6 M4 14l6-6 2-3 M2 5h12 M7 2h1 M22 22l-5-10-5 10 M14 18h6",
                out,
            );
        }
        Icon::Check => parse_path("M20 6 9 17l-5-5", out),
        Icon::X => parse_path("M18 6 6 18 M6 6l12 12", out),
        Icon::Minus => parse_path("M5 12h14", out),
        Icon::Sliders => {
            parse_path(
                "M10 5H3 M12 19H3 M14 3v4 M16 17v4 M21 12h-9 M21 19h-5 M21 5h-7 M8 10v4 M8 12H3",
                out,
            );
        }
        Icon::ShieldCheck => {
            parse_path(
                "M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z",
                out,
            );
            parse_path("m9 12 2 2 4-4", out);
        }
        Icon::ArrowRight => parse_path("M5 12h14 M12 5l7 7-7 7", out),
        Icon::ChevronLeft => parse_path("m15 18-6-6 6-6", out),
        Icon::ChevronRight => parse_path("m9 18 6-6-6-6", out),
        Icon::Sparkles => {
            parse_path(
                "M11.017 2.814a1 1 0 0 1 1.966 0l1.051 5.558a2 2 0 0 0 1.594 1.594l5.558 1.051a1 1 0 0 1 0 1.966l-5.558 1.051a2 2 0 0 0-1.594 1.594l-1.051 5.558a1 1 0 0 1-1.966 0l-1.051-5.558a2 2 0 0 0-1.594-1.594l-5.558-1.051a1 1 0 0 1 0-1.966l5.558-1.051a2 2 0 0 0 1.594-1.594z",
                out,
            );
            parse_path("M20 2v4 M22 4h-4", out);
            push_circle(4.0, 20.0, 1.8, 12, out);
        }
        Icon::Keyboard => {
            push_round_rect(2.0, 4.0, 20.0, 16.0, 2.0, out);
            parse_path(
                "M6 8h.01 M10 8h.01 M14 8h.01 M18 8h.01 M8 12h.01 M12 12h.01 M16 12h.01 M7 16h10",
                out,
            );
        }
        Icon::Settings => {
            push_circle(12.0, 12.0, 3.2, 18, out);
            parse_path(
                "M12 2.5v2.2 M12 19.3v2.2 M4.9 4.9l1.6 1.6 M17.5 17.5l1.6 1.6 M2.5 12h2.2 M19.3 12h2.2 M4.9 19.1l1.6-1.6 M17.5 6.5l1.6-1.6",
                out,
            );
            push_circle(12.0, 12.0, 6.8, 24, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_builtin_svg_icons_parse_into_bounded_24x24_segments() {
        for ic in ALL_ICONS {
            let mut segs = Vec::new();
            collect_icon_segments(ic, &mut segs);
            assert!(!segs.is_empty(), "icon {ic:?} produced 0 segments");
            for s in segs {
                assert!(
                    s.x0.is_finite() && s.y0.is_finite() && s.x1.is_finite() && s.y1.is_finite(),
                    "non-finite segment in {ic:?}"
                );
                assert!(
                    s.x0 >= -1.0 && s.x0 <= 25.0 && s.y0 >= -1.0 && s.y0 <= 25.0,
                    "out-of-bounds segment in {ic:?}: ({}, {})",
                    s.x0,
                    s.y0
                );
            }
        }
    }
}
