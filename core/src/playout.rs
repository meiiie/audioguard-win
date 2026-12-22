//! A decision is final at dequeue. The last M samples of a completed
//! enhancement belong to the *next* playout interval, leaving room to exit.
use crate::{Frame, HOP};
pub const OVERLAP: usize = HOP / 4;
const BODY: usize = HOP - OVERLAP;

pub struct Playout {
    tail: Option<[f32; OVERLAP]>,
    sequence: u64,
    ramp: [f32; OVERLAP],
    guarded: bool,
    guarded_accepted: u64,
}

impl Default for Playout {
    fn default() -> Self {
        Self {
            tail: None,
            sequence: 0,
            ramp: std::array::from_fn(|i| {
                (std::f32::consts::FRAC_PI_2 * i as f32 / (OVERLAP - 1) as f32)
                    .sin()
                    .powi(2)
            }),
            guarded: false,
            guarded_accepted: 0,
        }
    }
}

impl Playout {
    /// Playout variant that applies the minimax guarded handoff curve
    /// (`crate::guarded::propose`) strictly on backup/full transitions.
    pub fn guarded() -> Self {
        Self {
            guarded: true,
            ..Self::default()
        }
    }

    pub fn guarded_accepted(&self) -> u64 {
        self.guarded_accepted
    }

    /// Sequence numbers start at one. A missing or wrongly tagged replacement
    /// is never substituted for another interval. No lookahead on the renderer.
    pub fn commit(&mut self, id: u64, backup: &Frame, wet: Option<(u64, &Frame)>) -> Frame {
        let current = wet.filter(|(tag, _)| *tag == id).map(|(_, x)| x);
        let previous = self
            .tail
            .take()
            .filter(|_| self.sequence.checked_add(1) == Some(id));
        let first = self.sequence == 0 && id == 1;
        self.sequence = id;
        let mut out = *backup;
        if let Some(old) = previous {
            if current.is_some() {
                out[..OVERLAP].copy_from_slice(&old);
            } else {
                for i in 0..OVERLAP {
                    out[i] = old[i] + self.ramp[i] * (backup[i] - old[i]);
                }
                if self.guarded {
                    let b: [f32; OVERLAP] = std::array::from_fn(|i| backup[i]);
                    let base: [f32; OVERLAP] = std::array::from_fn(|i| out[i]);
                    let (cand, ok) = crate::guarded::propose(&old, &b, &base);
                    if ok {
                        out[..OVERLAP].copy_from_slice(&cand);
                        self.guarded_accepted += 1;
                    }
                }
            }
        }
        if let Some(now) = current {
            if first {
                out[..OVERLAP].fill(0.);
            }
            out[OVERLAP..].copy_from_slice(&now[..BODY]);
            if previous.is_none() && !first {
                for (i, &a) in self.ramp.iter().enumerate() {
                    let b = backup[OVERLAP + i];
                    out[OVERLAP + i] = b + a * (now[i] - b);
                }
                if self.guarded {
                    let a_win: [f32; OVERLAP] = std::array::from_fn(|i| backup[OVERLAP + i]);
                    let b_win: [f32; OVERLAP] = std::array::from_fn(|i| now[i]);
                    let base: [f32; OVERLAP] = std::array::from_fn(|i| out[OVERLAP + i]);
                    let (cand, ok) = crate::guarded::propose(&a_win, &b_win, &base);
                    if ok {
                        out[OVERLAP..2 * OVERLAP].copy_from_slice(&cand);
                        self.guarded_accepted += 1;
                    }
                }
            }
            self.tail = Some(std::array::from_fn(|i| now[BODY + i]));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_ten_block_schedules_preserve_time_and_bound_crossfades() {
        for pattern in 0..1024 {
            let mut playout = Playout::default();
            let mut last = false;
            for k in 0..10 {
                let available = pattern & (1 << k) != 0;
                let tag = k as u64 + 1;
                let sample = |i: usize| ((k * HOP + i) as f32) / 8192.;
                let frame = std::array::from_fn(sample);
                let output = playout.commit(tag, &[-0.4; HOP], available.then_some((tag, &frame)));
                for (i, &value) in output.iter().enumerate() {
                    let dry = -0.4;
                    let wet = if k == 0 && i < OVERLAP {
                        0.
                    } else {
                        (k * HOP + i - OVERLAP) as f32 / 8192.
                    };
                    if (k == 0 && available) || last == available || i >= 2 * OVERLAP {
                        assert_eq!(value, if available { wet } else { dry })
                    } else {
                        assert!((dry - 1e-6..=wet + 1e-6).contains(&value));
                        if i == 0 {
                            assert_eq!(value, if last { wet } else { dry })
                        }
                    }
                }
                last = available;
            }
        }
    }
    #[test]
    fn stale_future_and_discontinuous_frames_cannot_replace_present_audio() {
        let mut p = Playout::default();
        let dry = [-0.5; HOP];
        let wet = [0.9; HOP];
        assert_eq!(p.commit(1, &dry, Some((2, &wet))), dry);
        assert_eq!(p.commit(2, &dry, Some((1, &wet))), dry);
        p.commit(3, &dry, Some((3, &wet)));
        assert_eq!(p.commit(5, &dry, None), dry);
        for w in p.ramp.windows(2) {
            assert!(
                w[1] >= w[0]
                    && w[1] - w[0] <= std::f32::consts::FRAC_PI_2 / (OVERLAP - 1) as f32 + 1e-6
            )
        }
    }

    #[test]
    fn guarded_playout_improves_or_matches_baseline_transitions_with_identical_edges() {
        let mut base = Playout::default();
        let mut guard = Playout::guarded();
        let dry = [0.0f32; HOP];
        let wet = [1.0f32; HOP];
        // Hop 1: full wet; Hop 2: miss (fallback to dry); Hop 3: recover to full wet.
        assert_eq!(
            base.commit(1, &dry, Some((1, &wet))),
            guard.commit(1, &dry, Some((1, &wet)))
        );
        let b_leave = base.commit(2, &dry, None);
        let g_leave = guard.commit(2, &dry, None);
        assert_eq!(b_leave[0], g_leave[0]);
        assert_eq!(b_leave[OVERLAP - 1], g_leave[OVERLAP - 1]);
        assert_eq!(b_leave[OVERLAP..], g_leave[OVERLAP..]);
        let b_enter = base.commit(3, &dry, Some((3, &wet)));
        let g_enter = guard.commit(3, &dry, Some((3, &wet)));
        assert_eq!(b_enter[OVERLAP], g_enter[OVERLAP]);
        assert_eq!(b_enter[2 * OVERLAP - 1], g_enter[2 * OVERLAP - 1]);
        assert!(guard.guarded_accepted() >= 2);
    }
}
