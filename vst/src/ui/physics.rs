//! Deterministic analytical motion physics for studio-grade desktop interactions.
//!
//! Solves the second-order damped harmonic oscillator
//! `x'' + 2 * zeta * omega * x' + omega^2 * (x - target) = 0` in exact closed form
//! (underdamped, critically damped, and overdamped branches), guaranteeing unconditional
//! stability for arbitrary frame steps `dt` and zero hidden randomness.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpringConfig {
    pub omega: f32, // Natural angular frequency (rad/s)
    pub zeta: f32,  // Damping ratio (1.0 = critical, <1 = bouncy, >1 = overdamped)
}

/// Crisp segmented pill slider, button tactile press/release, switches.
pub const SPRING_SNAPPY: SpringConfig = SpringConfig {
    omega: 26.0,
    zeta: 0.90,
};

/// Calm screen fade, theme Dark <-> Light morph, installer progress.
pub const SPRING_SMOOTH: SpringConfig = SpringConfig {
    omega: 14.5,
    zeta: 0.98,
};

/// Organic acoustic orb & voice energy breath.
pub const SPRING_ORGANIC: SpringConfig = SpringConfig {
    omega: 11.0,
    zeta: 0.74,
};

/// Pointer magnetic spotlight tracking.
pub const SPRING_POINTER: SpringConfig = SpringConfig {
    omega: 22.0,
    zeta: 1.0,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spring {
    pub value: f32,
    pub velocity: f32,
    pub target: f32,
}

impl Spring {
    pub const fn settled(initial: f32) -> Self {
        Self {
            value: initial,
            velocity: 0.0,
            target: initial,
        }
    }

    pub fn set_target(&mut self, target: f32) {
        if target.is_finite() {
            self.target = target;
        }
    }

    pub fn snap(&mut self, value: f32) {
        if value.is_finite() {
            self.value = value;
            self.target = value;
            self.velocity = 0.0;
        }
    }

    pub fn is_active(&self) -> bool {
        (self.value - self.target).abs() > 1e-3 || self.velocity.abs() > 1e-3
    }

    /// Exact closed-form advance over `dt` seconds. Returns true if the spring moved.
    pub fn step(&mut self, dt: f32, cfg: SpringConfig, reduced_motion: bool) -> bool {
        if !dt.is_finite() || dt <= 0.0 {
            return false;
        }
        if reduced_motion {
            let moved = (self.value - self.target).abs() > 1e-4;
            self.snap(self.target);
            return moved;
        }
        if !self.is_active() {
            self.value = self.target;
            self.velocity = 0.0;
            return false;
        }

        let dt = dt.min(0.1);
        let w = cfg.omega.max(0.1);
        let z = cfg.zeta.max(0.05);
        let x0 = self.value - self.target;
        let v0 = self.velocity;

        let (x, v) = if (z - 1.0).abs() < 1e-3 {
            // Critically damped: x(t) = (x0 + (v0 + w*x0)*t) * exp(-w*t)
            let e = (-w * dt).exp();
            let c2 = v0 + w * x0;
            let x_next = (x0 + c2 * dt) * e;
            let v_next = (c2 - w * (x0 + c2 * dt)) * e;
            (x_next, v_next)
        } else if z < 1.0 {
            // Underdamped harmonic settle
            let wd = w * (1.0 - z * z).sqrt();
            let e = (-z * w * dt).exp();
            let a = x0;
            let b = (v0 + z * w * x0) / wd;
            let (s, c) = (wd * dt).sin_cos();
            let x_next = e * (a * c + b * s);
            let v_next = e * ((-z * w * a + wd * b) * c + (-z * w * b - wd * a) * s);
            (x_next, v_next)
        } else {
            // Overdamped dual exponential decay
            let s = (z * z - 1.0).sqrt();
            let r1 = -w * (z - s);
            let r2 = -w * (z + s);
            let c2 = (v0 - r1 * x0) / (r2 - r1);
            let c1 = x0 - c2;
            let e1 = (r1 * dt).exp();
            let e2 = (r2 * dt).exp();
            let x_next = c1 * e1 + c2 * e2;
            let v_next = c1 * r1 * e1 + c2 * r2 * e2;
            (x_next, v_next)
        };

        self.value = self.target + x;
        self.velocity = v;
        if !self.is_active() {
            self.value = self.target;
            self.velocity = 0.0;
        }
        true
    }
}

/// Dual-rate acoustic attack/release envelope follower (exponential time constants).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnvelopeFollower {
    pub value: f32,
    pub attack_s: f32,
    pub release_s: f32,
}

impl EnvelopeFollower {
    pub const fn new(attack_s: f32, release_s: f32) -> Self {
        Self {
            value: 0.0,
            attack_s,
            release_s,
        }
    }

    pub fn step(&mut self, target: f32, dt: f32) -> bool {
        let target = if target.is_finite() {
            target.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if dt <= 0.0 {
            return false;
        }
        let tau = if target > self.value {
            self.attack_s.max(1e-4)
        } else {
            self.release_s.max(1e-4)
        };
        let coeff = 1.0 - (-dt / tau).exp();
        let next = self.value + (target - self.value) * coeff;
        let moved = (next - self.value).abs() > 5e-4;
        self.value = if next < 1e-4 && target == 0.0 {
            0.0
        } else {
            next
        };
        moved
    }
}

/// Expanding tactile ripple emitted on pointer press inside interactive controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TouchRipple {
    pub x: f32, // Logical DIP coordinate
    pub y: f32,
    pub age: f32,
    pub duration: f32,
    pub max_radius: f32,
}

impl TouchRipple {
    pub const fn spawn(x: f32, y: f32, max_radius: f32) -> Self {
        Self {
            x,
            y,
            age: 0.0,
            duration: 0.42,
            max_radius,
        }
    }

    /// Cubic ease-out progress `[0..1]`.
    pub fn progress(&self) -> f32 {
        let u = (self.age / self.duration.max(0.05)).clamp(0.0, 1.0);
        let inv = 1.0 - u;
        1.0 - inv * inv * inv
    }

    /// Smooth bell fade-out alpha `[0..1]`.
    pub fn alpha(&self) -> f32 {
        let u = (self.age / self.duration.max(0.05)).clamp(0.0, 1.0);
        (1.0 - u) * (1.0 - u)
    }

    pub fn is_alive(&self) -> bool {
        self.age < self.duration
    }
}

/// Fixed-capacity ring of active tactile ripples (zero heap allocations).
#[derive(Debug, Clone, Copy, Default)]
pub struct RipplePool {
    slots: [Option<TouchRipple>; 4],
    cursor: usize,
}

impl RipplePool {
    pub fn emit(&mut self, x: f32, y: f32, max_radius: f32) {
        self.slots[self.cursor % 4] = Some(TouchRipple::spawn(x, y, max_radius));
        self.cursor = self.cursor.wrapping_add(1);
    }

    pub fn step(&mut self, dt: f32, reduced_motion: bool) -> bool {
        if reduced_motion {
            let had = self.slots.iter().any(Option::is_some);
            self.slots = [None; 4];
            return had;
        }
        let mut active = false;
        for slot in &mut self.slots {
            if let Some(rip) = slot {
                rip.age += dt;
                if rip.is_alive() {
                    active = true;
                } else {
                    *slot = None;
                }
            }
        }
        active
    }

    pub fn active(&self) -> impl Iterator<Item = &TouchRipple> {
        self.slots.iter().flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn critically_damped_spring_converges_without_overshoot() {
        let cfg = SpringConfig {
            omega: 20.0,
            zeta: 1.0,
        };
        let mut s = Spring::settled(0.0);
        s.set_target(1.0);
        for _ in 0..120 {
            s.step(1.0 / 60.0, cfg, false);
            assert!(s.value >= -1e-5 && s.value <= 1.0 + 1e-4);
        }
        assert!((s.value - 1.0).abs() < 1e-3);
    }

    #[test]
    fn analytical_spring_is_stable_across_large_dt_and_deterministic() {
        let mut a = Spring::settled(0.0);
        let mut b = Spring::settled(0.0);
        a.set_target(2.0);
        b.set_target(2.0);
        for _ in 0..40 {
            a.step(0.05, SPRING_ORGANIC, false);
            b.step(0.05, SPRING_ORGANIC, false);
            assert_eq!(a.value.to_bits(), b.value.to_bits());
            assert!(a.value.is_finite() && a.velocity.is_finite());
        }
        assert!((a.value - 2.0).abs() < 0.02);
    }

    #[test]
    fn reduced_motion_snaps_springs_and_clears_ripples() {
        let mut s = Spring::settled(0.0);
        s.set_target(1.0);
        s.step(0.016, SPRING_SNAPPY, true);
        assert_eq!(s.value, 1.0);

        let mut pool = RipplePool::default();
        pool.emit(50.0, 50.0, 48.0);
        assert_eq!(pool.active().count(), 1);
        pool.step(0.016, true);
        assert_eq!(pool.active().count(), 0);
    }
}
