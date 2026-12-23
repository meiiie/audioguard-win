//! Pure SVG 1.1 path scanner, cubic Bézier flattener, and W3C F.6.5/F.6.6 elliptical arc flattener.

#![forbid(unsafe_code)]

use std::f32::consts::{PI, TAU};

#[derive(Debug, Clone, Copy)]
pub struct Seg {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

pub fn push_circle(cx: f32, cy: f32, r: f32, steps: usize, out: &mut Vec<Seg>) {
    let n = steps.max(8);
    let (mut px, mut py) = (cx + r, cy);
    for i in 1..=n {
        let a = TAU * (i as f32 / n as f32);
        let (nx, ny) = (cx + r * a.cos(), cy + r * a.sin());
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

pub fn push_round_rect(x: f32, y: f32, w: f32, h: f32, r: f32, out: &mut Vec<Seg>) {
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
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b',' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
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
        if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'+' | b'-') {
            self.pos += 1;
        }
        let (mut saw_digit, mut saw_dot) = (false, false);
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

struct PathCursor {
    cx: f32,
    cy: f32,
    sx: f32,
    sy: f32,
    cmd: u8,
}

impl PathCursor {
    fn step_cubic(&mut self, sc: &mut PathScanner<'_>, out: &mut Vec<Seg>) -> bool {
        let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x3), Some(y3)) = (
            sc.next_number(),
            sc.next_number(),
            sc.next_number(),
            sc.next_number(),
            sc.next_number(),
            sc.next_number(),
        ) else {
            return false;
        };
        let (p1x, p1y, p2x, p2y, p3x, p3y) = if self.cmd == b'c' {
            (
                self.cx + x1,
                self.cy + y1,
                self.cx + x2,
                self.cy + y2,
                self.cx + x3,
                self.cy + y3,
            )
        } else {
            (x1, y1, x2, y2, x3, y3)
        };
        flatten_cubic(self.cx, self.cy, p1x, p1y, p2x, p2y, p3x, p3y, out);
        self.cx = p3x;
        self.cy = p3y;
        true
    }

    fn step_arc(&mut self, sc: &mut PathScanner<'_>, out: &mut Vec<Seg>) -> bool {
        let (Some(rx), Some(ry), Some(rot), Some(large), Some(sweep), Some(x), Some(y)) = (
            sc.next_number(),
            sc.next_number(),
            sc.next_number(),
            sc.next_flag(),
            sc.next_flag(),
            sc.next_number(),
            sc.next_number(),
        ) else {
            return false;
        };
        let (nx, ny) = if self.cmd == b'a' {
            (self.cx + x, self.cy + y)
        } else {
            (x, y)
        };
        flatten_arc(self.cx, self.cy, rx, ry, rot, large, sweep, nx, ny, out);
        self.cx = nx;
        self.cy = ny;
        true
    }

    fn step(&mut self, sc: &mut PathScanner<'_>, out: &mut Vec<Seg>) -> bool {
        match self.cmd {
            b'M' | b'm' => {
                let (Some(x), Some(y)) = (sc.next_number(), sc.next_number()) else {
                    return false;
                };
                if self.cmd == b'm' {
                    self.cx += x;
                    self.cy += y;
                } else {
                    self.cx = x;
                    self.cy = y;
                }
                self.sx = self.cx;
                self.sy = self.cy;
                self.cmd = if self.cmd == b'm' { b'l' } else { b'L' };
            }
            b'L' | b'l' => {
                let (Some(x), Some(y)) = (sc.next_number(), sc.next_number()) else {
                    return false;
                };
                let (nx, ny) = if self.cmd == b'l' {
                    (self.cx + x, self.cy + y)
                } else {
                    (x, y)
                };
                out.push(Seg {
                    x0: self.cx,
                    y0: self.cy,
                    x1: nx,
                    y1: ny,
                });
                self.cx = nx;
                self.cy = ny;
            }
            b'H' | b'h' => {
                let Some(x) = sc.next_number() else {
                    return false;
                };
                let nx = if self.cmd == b'h' { self.cx + x } else { x };
                out.push(Seg {
                    x0: self.cx,
                    y0: self.cy,
                    x1: nx,
                    y1: self.cy,
                });
                self.cx = nx;
            }
            b'V' | b'v' => {
                let Some(y) = sc.next_number() else {
                    return false;
                };
                let ny = if self.cmd == b'v' { self.cy + y } else { y };
                out.push(Seg {
                    x0: self.cx,
                    y0: self.cy,
                    x1: self.cx,
                    y1: ny,
                });
                self.cy = ny;
            }
            b'C' | b'c' => return self.step_cubic(sc, out),
            b'A' | b'a' => return self.step_arc(sc, out),
            b'Z' | b'z' => {
                if (self.cx - self.sx).hypot(self.cy - self.sy) > 1e-3 {
                    out.push(Seg {
                        x0: self.cx,
                        y0: self.cy,
                        x1: self.sx,
                        y1: self.sy,
                    });
                }
                self.cx = self.sx;
                self.cy = self.sy;
                self.cmd = 0;
            }
            _ => return false,
        }
        true
    }
}

pub fn parse_path(d: &str, out: &mut Vec<Seg>) {
    let mut sc = PathScanner::new(d);
    let mut cur = PathCursor {
        cx: 0.0,
        cy: 0.0,
        sx: 0.0,
        sy: 0.0,
        cmd: 0,
    };
    while sc.pos < sc.bytes.len() {
        if let Some(c) = sc.peek_cmd() {
            cur.cmd = c;
            sc.pos += 1;
        } else if cur.cmd == 0 {
            break;
        }
        if !cur.step(&mut sc, out) {
            break;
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
    let (mut px, mut py) = (x0, y0);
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
    let (mut rx, mut ry) = (rx_in.abs(), ry_in.abs());
    if rx < 1e-4 || ry < 1e-4 || (x1 - x2).hypot(y1 - y2) < 1e-4 {
        out.push(Seg {
            x0: x1,
            y0: y1,
            x1: x2,
            y1: y2,
        });
        return;
    }
    let (sin_p, cos_p) = phi_deg.to_radians().sin_cos();
    let (dx2, dy2) = ((x1 - x2) * 0.5, (y1 - y2) * 0.5);
    let (x1p, y1p) = (cos_p * dx2 + sin_p * dy2, -sin_p * dx2 + cos_p * dy2);
    let lambda = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
    if lambda > 1.0 {
        let s = lambda.sqrt();
        rx *= s;
        ry *= s;
    }
    let (rx2, ry2) = (rx * rx, ry * ry);
    let num = (rx2 * ry2 - rx2 * y1p * y1p - ry2 * x1p * x1p).max(0.0);
    let den = (rx2 * y1p * y1p + ry2 * x1p * x1p).max(1e-8);
    let coef = (num / den).sqrt() * if large_arc == sweep { -1.0 } else { 1.0 };
    let (cxp, cyp) = (coef * (rx * y1p / ry), coef * -(ry * x1p / rx));
    let cx = cos_p * cxp - sin_p * cyp + (x1 + x2) * 0.5;
    let cy = sin_p * cxp + cos_p * cyp + (y1 + y2) * 0.5;

    let angle = |ux: f32, uy: f32, vx: f32, vy: f32| -> f32 {
        let a = ((ux * vx + uy * vy)
            / ((ux * ux + uy * uy).sqrt() * (vx * vx + vy * vy).sqrt()).max(1e-8))
        .clamp(-1.0, 1.0)
        .acos();
        if ux * vy - uy * vx < 0.0 { -a } else { a }
    };
    let (ux, uy) = ((x1p - cxp) / rx, (y1p - cyp) / ry);
    let (vx, vy) = ((-x1p - cxp) / rx, (-y1p - cyp) / ry);
    let theta1 = angle(1.0, 0.0, ux, uy);
    let mut dtheta = angle(ux, uy, vx, vy);
    if !sweep && dtheta > 0.0 {
        dtheta -= TAU;
    } else if sweep && dtheta < 0.0 {
        dtheta += TAU;
    }

    let steps = ((dtheta.abs() / (PI / 10.0)).ceil() as usize).clamp(4, 28);
    let (mut px, mut py) = (x1, y1);
    for i in 1..=steps {
        let (st, ct) = (theta1 + dtheta * (i as f32 / steps as f32)).sin_cos();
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
