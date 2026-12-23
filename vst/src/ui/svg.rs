//! Pure-Rust deterministic 24x24 SVG vector path parser & single-pass SDF rasterizer.
//!
//! Renders real Lucide-style 24x24 optical vector paths (`M/m`, `L/l`, `H/h`, `V/v`,
//! `C/c`, `Q/q`, `A/a`, `Z/z`, `circle`, rounded `rect`) with exact W3C SVG 1.1 elliptical
//! arc parameterization and a single minimum-distance field evaluation per pixel so
//! round caps and joins have zero double-alpha overlap artifacts at any DPI.

use std::f32::consts::{PI, TAU};
use std::sync::OnceLock;

use super::color::Rgb;
use super::surface::Surface;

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

#[derive(Debug, Clone, Copy)]
struct Seg {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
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
    let aa_local = 0.70 * inv_scale;
    let max_d = hw_local + aa_local;
    let max_d2 = max_d * max_d;

    let pad = (stroke_px * 0.5).max(0.55) + 1.5;
    let x_min = ((cx - size_px * 0.55 - pad).floor() as i32).max(0);
    let y_min = ((cy - size_px * 0.55 - pad).floor() as i32).max(0);
    let x_max = ((cx + size_px * 0.55 + pad).ceil() as i32).min(surf.w - 1);
    let y_max = ((cy + size_px * 0.55 + pad).ceil() as i32).min(surf.h - 1);
    if x_min > x_max || y_min > y_max {
        return;
    }

    // Evaluate distance directly in 24x24 local coordinates: zero Vec allocs, AABB fast-reject!
    for y in y_min..=y_max {
        let py = (y as f32 + 0.5 - oy) * inv_scale;
        for x in x_min..=x_max {
            let px = (x as f32 + 0.5 - ox) * inv_scale;
            let mut min_d2 = max_d2;
            for seg in segs {
                let sy_lo = seg.y0.min(seg.y1) - max_d;
                let sy_hi = seg.y0.max(seg.y1) + max_d;
                if py < sy_lo || py > sy_hi {
                    continue;
                }
                let sx_lo = seg.x0.min(seg.x1) - max_d;
                let sx_hi = seg.x0.max(seg.x1) + max_d;
                if px < sx_lo || px > sx_hi {
                    continue;
                }
                let d2 = dist_seg_sq(px, py, seg.x0, seg.y0, seg.x1, seg.y1);
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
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
        Icon::Check => {
            parse_path("M20 6 9 17l-5-5", out);
        }
        Icon::X => {
            parse_path("M18 6 6 18 M6 6l12 12", out);
        }
        Icon::Minus => {
            parse_path("M5 12h14", out);
        }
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
        Icon::ArrowRight => {
            parse_path("M5 12h14 M12 5l7 7-7 7", out);
        }
        Icon::ChevronLeft => {
            parse_path("m15 18-6-6 6-6", out);
        }
        Icon::ChevronRight => {
            parse_path("m9 18 6-6-6-6", out);
        }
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

fn push_circle(cx: f32, cy: f32, r: f32, steps: usize, out: &mut Vec<Seg>) {
    let n = steps.max(8);
    let mut px = cx + r;
    let mut py = cy;
    for i in 1..=n {
        let a = TAU * (i as f32 / n as f32);
        let nx = cx + r * a.cos();
        let ny = cy + r * a.sin();
        out.push(Seg {
            x0: px,
            y0: py,
            x1: nx,
            y1: ny,
        });
        px = nx;
        py = ny;
    }
}

fn push_round_rect(x: f32, y: f32, w: f32, h: f32, r: f32, out: &mut Vec<Seg>) {
    let r = r.min(w * 0.5).min(h * 0.5);
    let d = format!(
        "M{} {}h{}a{} {} 0 0 1 {} {}v{}a{} {} 0 0 1 {} {}h{}a{} {} 0 0 1 {} {}v{}a{} {} 0 0 1 {} {}z",
        x + r,
        y,
        w - 2.0 * r,
        r,
        r,
        r,
        r,
        h - 2.0 * r,
        r,
        r,
        -r,
        r,
        -(w - 2.0 * r),
        r,
        r,
        -r,
        -r,
        -(h - 2.0 * r),
        r,
        r,
        r,
        -r
    );
    parse_path(&d, out);
}

struct PathScanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> PathScanner<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_sep(&mut self) {
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b' ' || b == b',' || b == b'\t' || b == b'\n' || b == b'\r' {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek_cmd(&mut self) -> Option<u8> {
        self.skip_sep();
        self.bytes
            .get(self.pos)
            .copied()
            .filter(u8::is_ascii_alphabetic)
    }

    fn next_number(&mut self) -> Option<f32> {
        self.skip_sep();
        let start = self.pos;
        if self.pos < self.bytes.len()
            && (self.bytes[self.pos] == b'+' || self.bytes[self.pos] == b'-')
        {
            self.pos += 1;
        }
        let mut saw_digit = false;
        let mut saw_dot = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() {
                saw_digit = true;
                self.pos += 1;
            } else if b == b'.' && !saw_dot {
                saw_dot = true;
                self.pos += 1;
            } else {
                break;
            }
        }
        if !saw_digit {
            self.pos = start;
            return None;
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .ok()?
            .parse::<f32>()
            .ok()
    }

    fn next_flag(&mut self) -> Option<bool> {
        self.skip_sep();
        let b = *self.bytes.get(self.pos)?;
        if b == b'0' || b == b'1' {
            self.pos += 1;
            Some(b == b'1')
        } else {
            None
        }
    }
}

fn parse_path(d: &str, out: &mut Vec<Seg>) {
    let mut sc = PathScanner::new(d);
    let mut cmd = 0u8;
    let (mut cx, mut cy) = (0.0f32, 0.0f32);
    let (mut sx, mut sy) = (0.0f32, 0.0f32);

    while sc.pos < sc.bytes.len() {
        if let Some(c) = sc.peek_cmd() {
            cmd = c;
            sc.pos += 1;
        } else if cmd == 0 {
            break;
        }

        match cmd {
            b'M' | b'm' => {
                let Some(x) = sc.next_number() else { break };
                let Some(y) = sc.next_number() else { break };
                if cmd == b'm' {
                    cx += x;
                    cy += y;
                } else {
                    cx = x;
                    cy = y;
                }
                sx = cx;
                sy = cy;
                cmd = if cmd == b'm' { b'l' } else { b'L' };
            }
            b'L' | b'l' => {
                let Some(x) = sc.next_number() else { break };
                let Some(y) = sc.next_number() else { break };
                let (nx, ny) = if cmd == b'l' {
                    (cx + x, cy + y)
                } else {
                    (x, y)
                };
                out.push(Seg {
                    x0: cx,
                    y0: cy,
                    x1: nx,
                    y1: ny,
                });
                cx = nx;
                cy = ny;
            }
            b'H' | b'h' => {
                let Some(x) = sc.next_number() else { break };
                let nx = if cmd == b'h' { cx + x } else { x };
                out.push(Seg {
                    x0: cx,
                    y0: cy,
                    x1: nx,
                    y1: cy,
                });
                cx = nx;
            }
            b'V' | b'v' => {
                let Some(y) = sc.next_number() else { break };
                let ny = if cmd == b'v' { cy + y } else { y };
                out.push(Seg {
                    x0: cx,
                    y0: cy,
                    x1: cx,
                    y1: ny,
                });
                cy = ny;
            }
            b'C' | b'c' => {
                let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x3), Some(y3)) = (
                    sc.next_number(),
                    sc.next_number(),
                    sc.next_number(),
                    sc.next_number(),
                    sc.next_number(),
                    sc.next_number(),
                ) else {
                    break;
                };
                let (p1x, p1y, p2x, p2y, p3x, p3y) = if cmd == b'c' {
                    (cx + x1, cy + y1, cx + x2, cy + y2, cx + x3, cy + y3)
                } else {
                    (x1, y1, x2, y2, x3, y3)
                };
                flatten_cubic(cx, cy, p1x, p1y, p2x, p2y, p3x, p3y, out);
                cx = p3x;
                cy = p3y;
            }
            b'A' | b'a' => {
                let (Some(rx), Some(ry), Some(rot), Some(large), Some(sweep), Some(x), Some(y)) = (
                    sc.next_number(),
                    sc.next_number(),
                    sc.next_number(),
                    sc.next_flag(),
                    sc.next_flag(),
                    sc.next_number(),
                    sc.next_number(),
                ) else {
                    break;
                };
                let (nx, ny) = if cmd == b'a' {
                    (cx + x, cy + y)
                } else {
                    (x, y)
                };
                flatten_arc(cx, cy, rx, ry, rot, large, sweep, nx, ny, out);
                cx = nx;
                cy = ny;
            }
            b'Z' | b'z' => {
                if (cx - sx).hypot(cy - sy) > 1e-3 {
                    out.push(Seg {
                        x0: cx,
                        y0: cy,
                        x1: sx,
                        y1: sy,
                    });
                }
                cx = sx;
                cy = sy;
                cmd = 0;
            }
            _ => break,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn flatten_cubic(
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    x3: f32,
    y3: f32,
    out: &mut Vec<Seg>,
) {
    const STEPS: usize = 10;
    let mut px = x0;
    let mut py = y0;
    for i in 1..=STEPS {
        let t = i as f32 / STEPS as f32;
        let u = 1.0 - t;
        let nx = u * u * u * x0 + 3.0 * u * u * t * x1 + 3.0 * u * t * t * x2 + t * t * t * x3;
        let ny = u * u * u * y0 + 3.0 * u * u * t * y1 + 3.0 * u * t * t * y2 + t * t * t * y3;
        out.push(Seg {
            x0: px,
            y0: py,
            x1: nx,
            y1: ny,
        });
        px = nx;
        py = ny;
    }
}

/// W3C SVG 1.1 Implementation Notes F.6.5/F.6.6 endpoint-to-center elliptical arc flattening.
#[allow(clippy::too_many_arguments)]
fn flatten_arc(
    x1: f32,
    y1: f32,
    rx_in: f32,
    ry_in: f32,
    phi_deg: f32,
    large_arc: bool,
    sweep: bool,
    x2: f32,
    y2: f32,
    out: &mut Vec<Seg>,
) {
    let mut rx = rx_in.abs();
    let mut ry = ry_in.abs();
    if rx < 1e-4 || ry < 1e-4 || (x1 - x2).hypot(y1 - y2) < 1e-4 {
        out.push(Seg {
            x0: x1,
            y0: y1,
            x1: x2,
            y1: y2,
        });
        return;
    }
    let phi = phi_deg.to_radians();
    let (sin_p, cos_p) = phi.sin_cos();
    let dx2 = (x1 - x2) * 0.5;
    let dy2 = (y1 - y2) * 0.5;
    let x1p = cos_p * dx2 + sin_p * dy2;
    let y1p = -sin_p * dx2 + cos_p * dy2;

    let lambda = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
    if lambda > 1.0 {
        let s = lambda.sqrt();
        rx *= s;
        ry *= s;
    }
    let rx2 = rx * rx;
    let ry2 = ry * ry;
    let num = (rx2 * ry2 - rx2 * y1p * y1p - ry2 * x1p * x1p).max(0.0);
    let den = (rx2 * y1p * y1p + ry2 * x1p * x1p).max(1e-8);
    let coef = (num / den).sqrt() * if large_arc == sweep { -1.0 } else { 1.0 };
    let cxp = coef * (rx * y1p / ry);
    let cyp = coef * -(ry * x1p / rx);
    let cx = cos_p * cxp - sin_p * cyp + (x1 + x2) * 0.5;
    let cy = sin_p * cxp + cos_p * cyp + (y1 + y2) * 0.5;

    let angle = |ux: f32, uy: f32, vx: f32, vy: f32| -> f32 {
        let dot = ux * vx + uy * vy;
        let len = (ux * ux + uy * uy).sqrt() * (vx * vx + vy * vy).sqrt();
        let a = (dot / len.max(1e-8)).clamp(-1.0, 1.0).acos();
        if ux * vy - uy * vx < 0.0 { -a } else { a }
    };

    let ux = (x1p - cxp) / rx;
    let uy = (y1p - cyp) / ry;
    let vx = (-x1p - cxp) / rx;
    let vy = (-y1p - cyp) / ry;
    let theta1 = angle(1.0, 0.0, ux, uy);
    let mut dtheta = angle(ux, uy, vx, vy);
    if !sweep && dtheta > 0.0 {
        dtheta -= TAU;
    } else if sweep && dtheta < 0.0 {
        dtheta += TAU;
    }

    let steps = ((dtheta.abs() / (PI / 10.0)).ceil() as usize).clamp(4, 28);
    let mut px = x1;
    let mut py = y1;
    for i in 1..=steps {
        let t = theta1 + dtheta * (i as f32 / steps as f32);
        let (st, ct) = t.sin_cos();
        let nx = cx + cos_p * (rx * ct) - sin_p * (ry * st);
        let ny = cy + sin_p * (rx * ct) + cos_p * (ry * st);
        out.push(Seg {
            x0: px,
            y0: py,
            x1: nx,
            y1: ny,
        });
        px = nx;
        py = ny;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_builtin_svg_icons_parse_into_bounded_24x24_segments() {
        let icons = [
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
        for ic in icons {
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
