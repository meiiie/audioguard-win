//! Canonical The Wiii Lab "Neko Peek" vector brand renderer (`#![forbid(unsafe_code)]`).
//!
//! Renders the exact 256x256 cubic Bezier SVG paths from `the-wiii-lab/.github` and
//! `meiiie/wiii/docs/assets/brand/neko-family-v1` using 4x4 supersampled scanline
//! coverage + linear-light compositing, obeying every rule of `BRAND_SYSTEM.md`:
//! - Preserves Milk (#F5F0E6) ivory body, Cocoa (#2A2928) eyes, and protective tail sweep
//!   (#2A2928/#454241 on light, lifted #666363/#858080 on dark so the tail never vanishes).
//! - Behavioral pose states (`Peek`, `Mochi`, `Nap`) without adding forbidden accessories,
//!   mouths, noses, whiskers, or sad/angry faces on errors.

use std::sync::OnceLock;

use super::color::Rgb;
use super::surface::Surface;

/// Canonical The Wiii Lab brand pigments (`BRAND_SYSTEM.md` §4).
pub const WIII_MILK: Rgb = Rgb(0xF5, 0xF0, 0xE6);
pub const WIII_COCOA: Rgb = Rgb(0x2A, 0x29, 0x28);
pub const WIII_COCOA_LIFT: Rgb = Rgb(0x45, 0x42, 0x41);
pub const WIII_TAIL_DARK_BACK: Rgb = Rgb(0x66, 0x63, 0x63);
pub const WIII_TAIL_DARK_FRONT: Rgb = Rgb(0x85, 0x80, 0x80);
pub const WIII_SKY: Rgb = Rgb(0xBB, 0xDD, 0xF2);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NekoPose {
    /// Present, listening, ready (optional gentle blink phase in 0..1 where 1 = closed).
    Peek,
    /// Task complete / ready: calm warm lift.
    Mochi,
    /// Paused / muted / resting: quiet closed eye arcs, zero continuous motion.
    Nap,
}

#[derive(Clone, Copy)]
struct Pt {
    x: f32,
    y: f32,
}

struct NekoPolys {
    tail_back: Vec<Pt>,
    body: Vec<Pt>,
    tail_front: Vec<Pt>,
}

static NEKO_POLYS: OnceLock<NekoPolys> = OnceLock::new();

fn polys() -> &'static NekoPolys {
    NEKO_POLYS.get_or_init(|| NekoPolys {
        tail_back: parse_closed_cubic_svg(
            "M28 148C20 104 43 70 82 57c38-13 91-10 125 16 28 22 37 60 25 94-14 42-53 62-105 61-54-1-91-30-99-80Z",
        ),
        body: parse_closed_cubic_svg(
            "M61 133c-7-22-6-53 1-77 5-18 18-25 34-15 21-11 49-14 76-8 10-18 28-18 37 1 10 21 12 52 4 78-8 26-36 42-72 43-36 1-70-7-80-22Z",
        ),
        tail_front: parse_closed_cubic_svg(
            "M31 136c31 23 72 38 117 41 33 2 61-7 84-29 3 24-7 47-29 62-23 16-59 22-100 16-43-6-71-31-77-63-2-10 0-19 5-27Z",
        ),
    })
}

/// Draw canonical Neko Peek mark centered at `(cx, cy)` inside a square box of `size_px`
/// (preserving clear-space margin matching `avatar.svg` scale 0.90).
#[allow(clippy::too_many_arguments)]
pub fn draw_neko_mark(
    surf: &mut Surface<'_>,
    cx: f32,
    cy: f32,
    size_px: f32,
    on_dark: bool,
    pose: NekoPose,
    blink_amount: f32, // 0.0 = open, 1.0 = blinked closed
    alpha: f32,
) {
    if size_px < 4.0 || alpha <= 0.002 {
        return;
    }
    let p = polys();
    let lift_y = match pose {
        NekoPose::Mochi => -0.022 * size_px,
        NekoPose::Nap => 0.014 * size_px,
        NekoPose::Peek => 0.0,
    };
    let s = size_px / 256.0;
    let ox = cx - 128.0 * s;
    let oy = cy - 128.0 * s + lift_y;

    let (tail_back_col, tail_front_col) = if on_dark {
        (WIII_TAIL_DARK_BACK, WIII_TAIL_DARK_FRONT)
    } else {
        (WIII_COCOA, WIII_COCOA_LIFT)
    };

    fill_polygon_ssaa4(surf, &p.tail_back, ox, oy, s, tail_back_col, alpha);
    if !on_dark {
        // Subtle 1px warm-cocoa silhouette definition so Milk (#F5F0E6) ears never wash out on bright porcelain
        stroke_polygon_aa(
            surf,
            &p.body,
            ox,
            oy,
            s,
            1.05 * (size_px / 96.0).clamp(0.75, 1.35),
            WIII_COCOA,
            alpha * 0.24,
        );
    }
    fill_polygon_ssaa4(surf, &p.body, ox, oy, s, WIII_MILK, alpha);
    fill_polygon_ssaa4(surf, &p.tail_front, ox, oy, s, tail_front_col, alpha);

    // Eyes: exact canonical positions (111, 103) and (157, 100), rx=10, ry=15
    let blink = if pose == NekoPose::Nap {
        1.0
    } else {
        blink_amount.clamp(0.0, 1.0)
    };
    if blink > 0.82 {
        // Calm resting horizontal/curved capsule line for Nap / peak of natural blink
        draw_closed_eye_arc(
            surf,
            ox + 111.0 * s,
            oy + 105.0 * s,
            10.2 * s,
            2.2 * s,
            WIII_COCOA,
            alpha,
        );
        draw_closed_eye_arc(
            surf,
            ox + 157.0 * s,
            oy + 102.0 * s,
            10.2 * s,
            2.2 * s,
            WIII_COCOA,
            alpha,
        );
    } else {
        let ry_scale = (1.0 - blink * 0.84).max(0.18);
        fill_ellipse_aa(
            surf,
            ox + 111.0 * s,
            oy + 103.0 * s,
            10.0 * s,
            15.0 * s * ry_scale,
            WIII_COCOA,
            alpha,
        );
        fill_ellipse_aa(
            surf,
            ox + 157.0 * s,
            oy + 100.0 * s,
            10.0 * s,
            15.0 * s * ry_scale,
            WIII_COCOA,
            alpha,
        );
    }
}

/// Deterministic natural slow blink envelope: brief soft blink once every ~5.6 seconds.
pub fn natural_blink_envelope(phase: f32) -> f32 {
    let cycle = phase.rem_euclid(5.6);
    if !(4.95..=5.21).contains(&cycle) {
        return 0.0;
    }
    let u = (cycle - 4.95) / 0.26; // 0..1
    let tri = 1.0 - (2.0 * u - 1.0).abs();
    tri * tri * (3.0 - 2.0 * tri)
}

fn fill_ellipse_aa(
    surf: &mut Surface<'_>,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    color: Rgb,
    alpha: f32,
) {
    let rx = rx.max(0.6);
    let ry = ry.max(0.6);
    let x0 = ((cx - rx - 1.5).floor() as i32).max(0);
    let x1 = ((cx + rx + 1.5).ceil() as i32).min(surf.w - 1);
    let y0 = ((cy - ry - 1.5).floor() as i32).max(0);
    let y1 = ((cy + ry + 1.5).ceil() as i32).min(surf.h - 1);
    let inv_rx = 1.0 / rx;
    let inv_ry = 1.0 / ry;
    let aa_scale = rx.min(ry);
    for y in y0..=y1 {
        let ny = (y as f32 + 0.5 - cy) * inv_ry;
        let ny2 = ny * ny;
        for x in x0..=x1 {
            let nx = (x as f32 + 0.5 - cx) * inv_rx;
            let r = (nx * nx + ny2).sqrt();
            let cov = ((1.0 - r) * aa_scale + 0.5).clamp(0.0, 1.0);
            if cov > 0.002 {
                surf.blend_linear(x, y, color, cov * alpha);
            }
        }
    }
}

fn draw_closed_eye_arc(
    surf: &mut Surface<'_>,
    cx: f32,
    cy: f32,
    rx: f32,
    thickness: f32,
    color: Rgb,
    alpha: f32,
) {
    let hw = (thickness * 0.5).max(0.65);
    let x0 = ((cx - rx - hw - 1.5).floor() as i32).max(0);
    let x1 = ((cx + rx + hw + 1.5).ceil() as i32).min(surf.w - 1);
    let y0 = ((cy - rx * 0.45 - hw - 1.5).floor() as i32).max(0);
    let y1 = ((cy + rx * 0.45 + hw + 1.5).ceil() as i32).min(surf.h - 1);
    for y in y0..=y1 {
        let py = y as f32 + 0.5;
        for x in x0..=x1 {
            let px = x as f32 + 0.5;
            let dx = (px - cx).clamp(-rx, rx);
            let u = dx / rx.max(0.5);
            // Gentle downward smile-arc of sleeping eyelid
            let arc_y = cy + (1.0 - u * u) * (rx * 0.22);
            let d = (px - (cx + dx)).hypot(py - arc_y);
            let cov = (hw + 0.65 - d).clamp(0.0, 1.0);
            if cov > 0.002 {
                let aa = cov * cov * (3.0 - 2.0 * cov);
                surf.blend_linear(x, y, color, aa * alpha);
            }
        }
    }
}

/// 4x4 sub-pixel rotated-grid scanline polygon rasterizer (zero heap alloc per scanline).
fn fill_polygon_ssaa4(
    surf: &mut Surface<'_>,
    poly: &[Pt],
    ox: f32,
    oy: f32,
    scale: f32,
    color: Rgb,
    alpha: f32,
) {
    if poly.len() < 3 {
        return;
    }
    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
    for pt in poly {
        let tx = ox + pt.x * scale;
        let ty = oy + pt.y * scale;
        min_x = min_x.min(tx);
        max_x = max_x.max(tx);
        min_y = min_y.min(ty);
        max_y = max_y.max(ty);
    }
    let y0 = (min_y.floor() as i32).max(0);
    let y1 = (max_y.ceil() as i32).min(surf.h - 1);
    let x0 = (min_x.floor() as i32).max(0);
    let x1 = (max_x.ceil() as i32).min(surf.w - 1);
    if x0 > x1 || y0 > y1 {
        return;
    }

    let row_w = (x1 - x0 + 1) as usize;
    let mut cov_row = [0u8; 512];
    let use_stack = row_w <= cov_row.len();
    let mut cov_heap = if use_stack {
        Vec::new()
    } else {
        vec![0u8; row_w]
    };

    const SUB_Y: [f32; 4] = [0.125, 0.375, 0.625, 0.875];
    const SUB_X: [f32; 4] = [0.375, 0.875, 0.125, 0.625];
    let mut xs = [0.0f32; 32];
    let n = poly.len();
    let inv_s = 1.0 / scale.max(1e-6);

    for y in y0..=y1 {
        let cov: &mut [u8] = if use_stack {
            cov_row[..row_w].fill(0);
            &mut cov_row[..row_w]
        } else {
            cov_heap.fill(0);
            &mut cov_heap
        };

        for sy_idx in 0..4 {
            let py_local = (y as f32 + SUB_Y[sy_idx] - oy) * inv_s;
            let mut count = 0usize;
            let mut prev = poly[n - 1];
            for &curr in poly {
                let (y_a, y_b) = (prev.y, curr.y);
                if ((y_a <= py_local && y_b > py_local) || (y_b <= py_local && y_a > py_local))
                    && count < xs.len()
                {
                    let t = (py_local - y_a) / (y_b - y_a);
                    xs[count] = ox + (prev.x + t * (curr.x - prev.x)) * scale;
                    count += 1;
                }
                prev = curr;
            }
            if count < 2 {
                continue;
            }
            xs[..count].sort_unstable_by(f32::total_cmp);
            let sx_off = SUB_X[sy_idx];
            for pair in xs[..count].chunks_exact(2) {
                let left = pair[0];
                let right = pair[1];
                let ix0 = ((left - sx_off).ceil() as i32).max(x0);
                let ix1 = ((right - sx_off).floor() as i32).min(x1);
                if ix0 <= ix1 {
                    let s_i = (ix0 - x0) as usize;
                    let e_i = (ix1 - x0) as usize;
                    for slot in &mut cov[s_i..=e_i] {
                        *slot += 4;
                    }
                }
                // Extra 3 sub-x taps on left/right boundary pixels for full 16-level AA
                for edge_x in [left.floor() as i32, right.floor() as i32] {
                    if edge_x >= x0 && edge_x <= x1 {
                        let idx = (edge_x - x0) as usize;
                        // Replace rough 4-tap count with exact 4 horizontal sub-taps on boundary
                        let base_x = edge_x as f32;
                        let mut exact = 0u8;
                        for &ox_sub in &[0.125, 0.375, 0.625, 0.875] {
                            let sx = base_x + ox_sub;
                            if sx >= left && sx <= right {
                                exact += 1;
                            }
                        }
                        if edge_x >= ix0 && edge_x <= ix1 {
                            cov[idx] = cov[idx].saturating_sub(4).saturating_add(exact);
                        } else {
                            cov[idx] = cov[idx].saturating_add(exact);
                        }
                    }
                }
            }
        }

        for (i, &c) in cov.iter().enumerate() {
            if c == 0 {
                continue;
            }
            let x = x0 + i as i32;
            if c >= 16 && alpha >= 0.998 {
                surf.px[(y * surf.w + x) as usize] = color.pack_bgra(0xFF);
            } else {
                surf.blend_linear(x, y, color, (c.min(16) as f32 / 16.0) * alpha);
            }
        }
    }
}

/// Delicate anti-aliased hairline contour around a closed polygon (used gently on light porcelain).
#[allow(clippy::too_many_arguments)]
fn stroke_polygon_aa(
    surf: &mut Surface<'_>,
    poly: &[Pt],
    ox: f32,
    oy: f32,
    scale: f32,
    width_px: f32,
    color: Rgb,
    alpha: f32,
) {
    if poly.len() < 3 || alpha <= 0.002 {
        return;
    }
    let hw = (width_px * 0.5).max(0.5);
    let pad = hw + 1.2;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let (ax, ay) = (ox + a.x * scale, oy + a.y * scale);
        let (bx, by) = (ox + b.x * scale, oy + b.y * scale);
        let x0 = (ax.min(bx) - pad).floor().max(0.0) as i32;
        let x1 = (ax.max(bx) + pad).ceil().min((surf.w - 1) as f32) as i32;
        let y0 = (ay.min(by) - pad).floor().max(0.0) as i32;
        let y1 = (ay.max(by) + pad).ceil().min((surf.h - 1) as f32) as i32;
        let (abx, aby) = (bx - ax, by - ay);
        let len2 = (abx * abx + aby * aby).max(1e-6);
        for y in y0..=y1 {
            let py = y as f32 + 0.5;
            for x in x0..=x1 {
                let px = x as f32 + 0.5;
                let t = (((px - ax) * abx + (py - ay) * aby) / len2).clamp(0.0, 1.0);
                let dx = px - (ax + t * abx);
                let dy = py - (ay + t * aby);
                let d = (dx * dx + dy * dy).sqrt();
                let cov = (hw + 0.7 - d).clamp(0.0, 1.0);
                if cov > 0.01 {
                    surf.blend_linear(x, y, color, cov * alpha);
                }
            }
        }
    }
}

fn parse_closed_cubic_svg(d: &str) -> Vec<Pt> {
    let bytes = d.as_bytes();
    let mut pos = 0usize;
    let skip_sep = |p: &mut usize| {
        while *p < bytes.len() && matches!(bytes[*p], b' ' | b',' | b'\t' | b'\n' | b'\r') {
            *p += 1;
        }
    };
    let next_num = |p: &mut usize| -> Option<f32> {
        skip_sep(p);
        let start = *p;
        if *p < bytes.len() && matches!(bytes[*p], b'+' | b'-') {
            *p += 1;
        }
        let mut saw_d = false;
        let mut saw_dot = false;
        while *p < bytes.len() {
            let b = bytes[*p];
            if b.is_ascii_digit() {
                saw_d = true;
                *p += 1;
            } else if b == b'.' && !saw_dot {
                saw_dot = true;
                *p += 1;
            } else {
                break;
            }
        }
        if !saw_d {
            *p = start;
            return None;
        }
        std::str::from_utf8(&bytes[start..*p]).ok()?.parse().ok()
    };

    let mut pts = Vec::with_capacity(96);
    let mut cmd = 0u8;
    let (mut cx, mut cy) = (0.0f32, 0.0f32);
    while pos < bytes.len() {
        skip_sep(&mut pos);
        if pos < bytes.len() && bytes[pos].is_ascii_alphabetic() {
            cmd = bytes[pos];
            pos += 1;
        }
        match cmd {
            b'M' | b'm' => {
                let (Some(x), Some(y)) = (next_num(&mut pos), next_num(&mut pos)) else {
                    break;
                };
                if cmd == b'm' {
                    cx += x;
                    cy += y;
                } else {
                    cx = x;
                    cy = y;
                }
                pts.push(Pt { x: cx, y: cy });
                cmd = if cmd == b'm' { b'l' } else { b'L' };
            }
            b'C' | b'c' => {
                let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x3), Some(y3)) = (
                    next_num(&mut pos),
                    next_num(&mut pos),
                    next_num(&mut pos),
                    next_num(&mut pos),
                    next_num(&mut pos),
                    next_num(&mut pos),
                ) else {
                    break;
                };
                let (p1x, p1y, p2x, p2y, p3x, p3y) = if cmd == b'c' {
                    (cx + x1, cy + y1, cx + x2, cy + y2, cx + x3, cy + y3)
                } else {
                    (x1, y1, x2, y2, x3, y3)
                };
                const STEPS: usize = 12;
                for i in 1..=STEPS {
                    let t = i as f32 / STEPS as f32;
                    let u = 1.0 - t;
                    pts.push(Pt {
                        x: u * u * u * cx
                            + 3.0 * u * u * t * p1x
                            + 3.0 * u * t * t * p2x
                            + t * t * t * p3x,
                        y: u * u * u * cy
                            + 3.0 * u * u * t * p1y
                            + 3.0 * u * t * t * p2y
                            + t * t * t * p3y,
                    });
                }
                cx = p3x;
                cy = p3y;
            }
            b'Z' | b'z' => break,
            _ => break,
        }
    }
    pts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_neko_mark_parses_and_renders_cleanly_on_dark_and_light() {
        let p = polys();
        assert!(p.tail_back.len() >= 48);
        assert!(p.body.len() >= 60);
        assert!(p.tail_front.len() >= 48);

        for (on_dark, bg) in [(true, Rgb(22, 22, 21)), (false, Rgb(242, 239, 233))] {
            let mut buf_a = vec![0u32; 96 * 96];
            let mut buf_b = vec![0u32; 96 * 96];
            for buf in [&mut buf_a, &mut buf_b] {
                let mut s = Surface {
                    w: 96,
                    h: 96,
                    px: buf,
                };
                s.clear(bg, 0xFF);
                draw_neko_mark(&mut s, 48.0, 48.0, 72.0, on_dark, NekoPose::Peek, 0.0, 1.0);
            }
            assert_eq!(buf_a, buf_b);
            assert!(buf_a.iter().any(|&px| px == WIII_MILK.pack_bgra(0xFF)));
            assert!(buf_a.iter().any(|&px| px == WIII_COCOA.pack_bgra(0xFF)));
        }
    }
}
