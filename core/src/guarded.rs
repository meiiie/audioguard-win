//! Offline handoff design. Preserve both endpoints of the deployed curve,
//! so accepting a window cannot change the adjacent exterior differences.
use crate::playout::OVERLAP;
pub type Window = [f32; OVERLAP];
const N: usize = OVERLAP - 1;
const CAP: f64 = std::f64::consts::FRAC_PI_2 / N as f64;

fn candidate(a: &Window, b: &Window, baseline: &Window) -> Window {
    let gap = |i: usize| (f64::from(a[i]) - f64::from(b[i])).abs();
    let costs: [f64; N] = std::array::from_fn(|i| gap(i).min(gap(i + 1)));
    let capacity = |d: f64, t: f64| if d == 0.0 { CAP } else { (t / d).min(CAP) };
    let mut hi = costs.iter().copied().fold(0.0, f64::max) / N as f64;
    let mut lo = 0.0;
    if (costs.iter().filter(|&&d| d == 0.).count() as f64) * CAP >= 1.0 {
        hi = 0.0;
    } else {
        for _ in 0..32 {
            let mid = (lo + hi) / 2.;
            if costs.iter().map(|&d| capacity(d, mid)).sum::<f64>() >= 1.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
    }
    let steps = costs.map(|d| capacity(d, hi));
    let total = steps.iter().sum::<f64>();
    let mut out = *baseline;
    let mut prefix = 0.0;
    for i in 1..N {
        prefix += steps[i - 1];
        let x = f64::from(a[i]);
        out[i] = (x + (prefix / total) * (f64::from(b[i]) - x)) as f32;
    }
    out
}

#[derive(Default)]
struct Risk {
    excess: f64,
    peak: f64,
    energy: f64,
}
fn risk(a: &Window, b: &Window, z: &Window) -> Risk {
    let mut r = Risk::default();
    for i in 1..OVERLAP {
        let change = |x: &Window| (f64::from(x[i]) - f64::from(x[i - 1])).abs();
        let jump = change(z);
        let extra = (jump - change(a).max(change(b))).max(0.);
        r.excess = r.excess.max(extra);
        r.peak = r.peak.max(jump);
        r.energy += extra * extra;
    }
    r
}

/// Returns the proposed waveform and whether it can replace the reference.
/// Inputs are finite, time-aligned PCM at the same gain.
pub fn propose(a: &Window, b: &Window, baseline: &Window) -> (Window, bool) {
    let y = candidate(a, b, baseline);
    let prev = risk(a, b, baseline);
    let next = risk(a, b, &y);
    (
        y,
        next.excess < prev.excess && next.peak <= prev.peak && next.energy <= prev.energy,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_tie_preserves_the_original() {
        let x = [0.2; OVERLAP];
        assert_eq!(propose(&x, &x, &x), (x, false));
    }
    #[test]
    fn constant_gap_recovers_the_uniform_ramp() {
        let w = std::array::from_fn(|i| {
            (i as f32 * std::f32::consts::FRAC_PI_2 / N as f32)
                .sin()
                .powi(2)
        });
        let (y, ok) = propose(&[0.; OVERLAP], &[1.; OVERLAP], &w);
        assert!(ok);
        for (i, x) in y.iter().enumerate() {
            assert!((*x - i as f32 / N as f32).abs() < 1e-6);
        }
    }
}
