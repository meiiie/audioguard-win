//! Phase 36 Hardened Theorem 3: Exact Four-Category Speech-Noise Mixture Characterization
//! and Five-Witness Prevalence-Free Anytime E-Process (`IEEE Signal Processing Letters 2027`).
//!
//! Partitions every incoming clip into four exhaustive observable categories:
//! - `L`: rejected, score below monitor split (`Z < h`)
//! - `B`: rejected, score at or above monitor split (`h <= Z < g`)
//! - `D`: admitted, weak speech evidence (`Z >= g` and outside strong speech anchor `H`)
//! - `H`: admitted, strong speech anchor (`Z >= g` and inside `H`)
//!
//! Under finite-sample calibrated bounds `P_0(R) >= L_0`, `v * P_0(R) <= P_0(B) <= u * P_0(R)`,
//! and `P_s(H) >= 1 - U_H` (with `c = (1 - L_0) / L_0`, `a = U_H / (1 - U_H)`), a probability
//! vector `(l, b, d, h)` on the 3-simplex belongs to the composite null family of ALL speech-noise
//! mixtures `{(1 - pi) P_0 + pi P_s : pi in [0, 1]}` **if and only if**:
//!   `e + max(0, d - c * (rho - e)) <= a * h`,
//! where `rho = l + b` and `e = max(0, (b - u * rho)/(1 - u), (v * rho - b)/v)`.
//!
//! Expanding this closed-form polytopal boundary yields five exact linear betting witnesses
//! `G_1 .. G_5` satisfying `E[G_{j,t} | F_{t-1}] <= 0` whenever the conditional next-step
//! category law `L(C_t | F_{t-1})` belongs to the calibrated polytope (permitting arbitrary
//! predictable speech prevalences `pi_t in [0, 1]` with zero `pi_max` assumption). Normalizing
//! each witness by its exact worst-case negative excursion `N_j = max_{cat} (-G_j(cat))_+`
//! guarantees `X_{j,t} >= -1` and `1 + lambda * X_{j,t} >= 0.15 > 0` for all `lambda in [0, 0.85]`,
//! yielding unconditional per-epoch anytime control `<= delta_q + delta_u+ + delta_u- + delta_H + delta_V`.
//!
//! Pure Rust, `#![forbid(unsafe_code)]`, 0 external deps, 0 heap allocations.

const ONS_ETA: f64 = 2.0 / (2.0 - 1.098_612_288_668_109_8);
const N_WITNESS: usize = 5;
const N_STARTS: usize = 8;
/// Fixed delayed-start schedule (0-indexed stream steps where each sub-process activates).
const DELAYED_STARTS: [u64; N_STARTS] = [0, 15, 30, 50, 80, 120, 200, 320];
/// Convex prior weights summing to 1.0 over `DELAYED_STARTS`.
const DELAYED_WEIGHTS: [f64; N_STARTS] = [0.30, 0.14, 0.14, 0.12, 0.10, 0.08, 0.06, 0.06];

/// Exhaustive four-category partition of every clip on the original stream clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipCategory {
    /// Rejected, lower stratum (`Z < h`).
    L = 0,
    /// Rejected, upper stratum (`h <= Z < g`).
    B = 1,
    /// Admitted, weak speech evidence (`Z >= g`, outside `H`).
    D = 2,
    /// Admitted, strong speech anchor (`Z >= g`, inside `H`).
    H = 3,
}

/// Validation errors preventing silent distortion of finite-sample risk guarantees.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FourCategoryError {
    /// Calibrated bounds violate `0 < l0 < 1`, `0 < v < u < 1`, or `0 <= u_h < 1`.
    InvalidBounds,
    /// Ville crossing budget violates `0 < delta_v <= 0.5` (never silently clamped upward!).
    InvalidDeltaV,
    /// Input probability vector is non-finite, negative, or does not sum to 1 within tolerance.
    InvalidProbabilities,
}

/// Calibrated finite-sample polytope bounds for Theorem 3.
#[derive(Debug, Clone, Copy)]
pub struct FourCategoryBounds {
    /// Beta lower confidence bound on `P_0(R)` (`delta_q`).
    pub l0: f64,
    /// Beta lower confidence bound on `P_0(B | R)` (`delta_u-`).
    pub v: f64,
    /// Beta upper confidence bound on `P_0(B | R)` (`delta_u+`).
    pub u: f64,
    /// Poisson-binomial / Clopper-Pearson upper confidence bound on `P_s(H^c)` (`delta_H`).
    pub u_h: f64,
}

impl FourCategoryBounds {
    /// Strictly validate non-degenerate Theorem 3 calibration bounds (rejects `u_h == 1.0`,
    /// `l0 <= 0` or `>= 1`, `v >= u`, NaN/Inf).
    pub fn validate(&self) -> Result<(), FourCategoryError> {
        let ok = self.l0.is_finite()
            && self.v.is_finite()
            && self.u.is_finite()
            && self.u_h.is_finite()
            && self.l0 > 0.0
            && self.l0 < 1.0
            && self.v > 0.0
            && self.v < self.u
            && self.u < 1.0
            && self.u_h >= 0.0
            && self.u_h < 1.0;
        if ok {
            Ok(())
        } else {
            Err(FourCategoryError::InvalidBounds)
        }
    }

    /// Checked Theorem 3 necessary-and-sufficient feasibility check validating both bounds
    /// and that `(l, b, d, h)` lies on the probability 3-simplex.
    pub fn is_feasible_checked(
        &self,
        l: f64,
        b: f64,
        d: f64,
        h: f64,
    ) -> Result<bool, FourCategoryError> {
        self.validate()?;
        let sum = l + b + d + h;
        if !(l.is_finite()
            && b.is_finite()
            && d.is_finite()
            && h.is_finite()
            && l >= -1e-12
            && b >= -1e-12
            && d >= -1e-12
            && h >= -1e-12
            && (sum - 1.0).abs() <= 1e-6)
        {
            return Err(FourCategoryError::InvalidProbabilities);
        }
        let rho = l + b;
        let c = (1.0 - self.l0) / self.l0;
        let a = self.u_h / (1.0 - self.u_h);
        let zp = (b - self.u * rho) / (1.0 - self.u);
        let zm = (self.v * rho - b) / self.v;
        let e = 0.0f64.max(zp).max(zm);
        Ok(e + (d - c * (rho - e)).max(0.0) <= a * h + 1e-12)
    }

    /// Exact Theorem 3 necessary-and-sufficient feasibility check (`false` on invalid inputs).
    pub fn is_feasible(&self, l: f64, b: f64, d: f64, h: f64) -> bool {
        self.is_feasible_checked(l, b, d, h).unwrap_or(false)
    }

    /// Evaluate the five linear witness increments `(G_1 .. G_5)` on a single category vertex.
    /// Caller must ensure `self.validate().is_ok()`.
    pub fn raw_increments(&self, cat: ClipCategory) -> [f64; N_WITNESS] {
        debug_assert!(self.validate().is_ok());
        let r = if matches!(cat, ClipCategory::L | ClipCategory::B) {
            1.0
        } else {
            0.0
        };
        let b = if matches!(cat, ClipCategory::B) {
            1.0
        } else {
            0.0
        };
        let d = if matches!(cat, ClipCategory::D) {
            1.0
        } else {
            0.0
        };
        let h = if matches!(cat, ClipCategory::H) {
            1.0
        } else {
            0.0
        };

        let c = (1.0 - self.l0) / self.l0;
        let a = self.u_h / (1.0 - self.u_h);
        let zp = (b - self.u * r) / (1.0 - self.u);
        let zm = (self.v * r - b) / self.v;

        [
            zp - a * h,
            zm - a * h,
            d - c * r - a * h,
            d - c * r + (1.0 + c) * zp - a * h,
            d - c * r + (1.0 + c) * zm - a * h,
        ]
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FourCategoryStep {
    pub step: u64,
    pub log_wealth_mix: f64,
    /// True strictly on the first step that crosses `1 / delta_v` within this epoch.
    pub crossed_now: bool,
    /// Cumulative latched alarm state within the current monitoring epoch.
    pub alarm_ville: bool,
    pub witness_log_wealth: [f64; N_WITNESS],
}

/// Zero-allocation prevalence-free five-witness ONS + Fixed Delayed-Start E-Process.
///
/// The unconditional `<= 0.050` Ville guarantee holds for a **single monitoring epoch** under
/// conditional next-step category-law validity `L(C_t | F_{t-1}) in P_cal`. Calling `reset()`
/// starts a new epoch; repeated restarts require summable per-epoch budgets (`sum_e delta_e <= 0.05`).
pub struct FourCategoryEProcess {
    /// Precomputed normalized increments `[cat_idx][witness_idx]`, guaranteed `>= -1.0`.
    table: [[f64; N_WITNESS]; 4],
    log_w: [[f64; N_WITNESS]; N_STARTS],
    lam: [[f64; N_WITNESS]; N_STARTS],
    hess: [[f64; N_WITNESS]; N_STARTS],
    log_thr: f64,
    step: u64,
    alarmed: bool,
}

impl FourCategoryEProcess {
    /// Fallibly build a strictly Ville-valid five-witness e-process, rejecting degenerate
    /// bounds (`u_h == 1.0`, `l0 == 1.0`) or invalid `delta_v` rather than clamping silently.
    pub fn try_new(bounds: FourCategoryBounds, delta_v: f64) -> Result<Self, FourCategoryError> {
        bounds.validate()?;
        if !delta_v.is_finite() || delta_v <= 0.0 || delta_v > 0.5 {
            return Err(FourCategoryError::InvalidDeltaV);
        }
        let cats = [
            ClipCategory::L,
            ClipCategory::B,
            ClipCategory::D,
            ClipCategory::H,
        ];
        let mut raw = [[0.0f64; N_WITNESS]; 4];
        let mut neg_max = [0.0f64; N_WITNESS];
        for (ci, &cat) in cats.iter().enumerate() {
            raw[ci] = bounds.raw_increments(cat);
            for j in 0..N_WITNESS {
                neg_max[j] = neg_max[j].max((-raw[ci][j]).max(0.0));
            }
        }
        let mut table = [[0.0f64; N_WITNESS]; 4];
        for ci in 0..4 {
            for j in 0..N_WITNESS {
                if !neg_max[j].is_finite() || neg_max[j] <= 0.0 {
                    return Err(FourCategoryError::InvalidBounds);
                }
                let val = raw[ci][j] / neg_max[j];
                if !val.is_finite() {
                    return Err(FourCategoryError::InvalidBounds);
                }
                table[ci][j] = val;
            }
        }
        let log_thr = -delta_v.ln();
        if !log_thr.is_finite() {
            return Err(FourCategoryError::InvalidDeltaV);
        }
        Ok(Self {
            table,
            log_w: [[0.0; N_WITNESS]; N_STARTS],
            lam: [[0.06; N_WITNESS]; N_STARTS],
            hess: [[1.0; N_WITNESS]; N_STARTS],
            log_thr,
            step: 0,
            alarmed: false,
        })
    }

    /// Convenience constructor panicking on invalid calibration bounds or `delta_v`.
    pub fn new(bounds: FourCategoryBounds, delta_v: f64) -> Self {
        Self::try_new(bounds, delta_v).expect("valid Theorem 3 bounds and delta_v in (0, 0.5]")
    }

    /// Reset wealth for a new monitoring epoch (see struct-level multi-epoch budget note).
    pub fn reset(&mut self) {
        self.log_w = [[0.0; N_WITNESS]; N_STARTS];
        self.lam = [[0.06; N_WITNESS]; N_STARTS];
        self.hess = [[1.0; N_WITNESS]; N_STARTS];
        self.step = 0;
        self.alarmed = false;
    }

    /// Observe one clip category on the original stream clock (0 heap allocations).
    pub fn observe(&mut self, cat: ClipCategory) -> FourCategoryStep {
        let x = self.table[cat as usize];
        let t = self.step;
        let mut max_lw = f64::NEG_INFINITY;
        for (s, &start_t) in DELAYED_STARTS.iter().enumerate() {
            if t >= start_t {
                for (j, &xj) in x.iter().enumerate() {
                    let la = self.lam[s][j];
                    let ef = (1.0 + la * xj).max(1e-9);
                    self.log_w[s][j] += ef.ln();
                    let grad = xj / ef;
                    self.hess[s][j] += grad * grad;
                    self.lam[s][j] = (la + ONS_ETA * grad / self.hess[s][j]).clamp(0.0, 0.85);
                }
            }
            for &lw in &self.log_w[s] {
                max_lw = max_lw.max(lw);
            }
        }

        // Exact logsumexp across N_STARTS x N_WITNESS fixed convex mixture weights (sum = 1.0)
        let inv_w = 1.0 / (N_WITNESS as f64);
        let mut sum_exp = 0.0f64;
        let mut witness_lw = [0.0f64; N_WITNESS];
        for (j, slot) in witness_lw.iter_mut().enumerate() {
            let mut w_max = f64::NEG_INFINITY;
            for row in &self.log_w {
                w_max = w_max.max(row[j]);
            }
            let mut w_sum = 0.0f64;
            for (row, &dw) in self.log_w.iter().zip(&DELAYED_WEIGHTS) {
                w_sum += dw * (row[j] - w_max).exp();
                sum_exp += (dw * inv_w) * (row[j] - max_lw).exp();
            }
            *slot = w_max + w_sum.max(1e-300).ln();
        }
        let log_mix = max_lw + sum_exp.max(1e-300).ln();
        self.step += 1;
        let crossed_now = !self.alarmed && log_mix >= self.log_thr;
        if crossed_now {
            self.alarmed = true;
        }
        FourCategoryStep {
            step: self.step,
            log_wealth_mix: log_mix,
            crossed_now,
            alarm_ville: self.alarmed,
            witness_log_wealth: witness_lw,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64) / ((1u64 << 53) as f64)
    }

    #[test]
    fn rejects_invalid_bounds_degenerate_anchor_and_out_of_range_delta_v() {
        let valid = FourCategoryBounds {
            l0: 0.92,
            v: 0.43,
            u: 0.57,
            u_h: 0.02,
        };
        assert_eq!(
            FourCategoryEProcess::try_new(valid, 0.0).err(),
            Some(FourCategoryError::InvalidDeltaV)
        );
        assert_eq!(
            FourCategoryEProcess::try_new(valid, 0.75).err(),
            Some(FourCategoryError::InvalidDeltaV)
        );
        assert_eq!(
            FourCategoryEProcess::try_new(valid, f64::NAN).err(),
            Some(FourCategoryError::InvalidDeltaV)
        );
        // Degenerate anchor u_h = 1.0 or degenerate gate l0 = 1.0 (r = m_2 + 1)
        assert_eq!(
            FourCategoryEProcess::try_new(FourCategoryBounds { u_h: 1.0, ..valid }, 0.03).err(),
            Some(FourCategoryError::InvalidBounds)
        );
        assert_eq!(
            FourCategoryEProcess::try_new(FourCategoryBounds { l0: 1.0, ..valid }, 0.03).err(),
            Some(FourCategoryError::InvalidBounds)
        );
        assert_eq!(
            FourCategoryEProcess::try_new(
                FourCategoryBounds {
                    l0: 1e-320,
                    ..valid
                },
                0.03
            )
            .err(),
            Some(FourCategoryError::InvalidBounds)
        );
        assert_eq!(
            valid.is_feasible_checked(0.5, 0.5, 0.5, 0.0),
            Err(FourCategoryError::InvalidProbabilities)
        );
        assert_eq!(
            valid.is_feasible_checked(-0.1, 0.5, 0.3, 0.3),
            Err(FourCategoryError::InvalidProbabilities)
        );
        assert!(!valid.is_feasible(0.5, 0.5, 0.5, 0.0));
    }

    #[test]
    fn theorem3_iff_holds_across_2000_random_valid_mixtures_and_detects_joint_only_violation() {
        let mut rng = 0x3535_ABCD_1234_5678u64;
        for _ in 0..2000 {
            let l0 = 0.75 + 0.23 * lcg(&mut rng);
            let v = 0.15 + 0.30 * lcg(&mut rng);
            let u = (v + 0.05 + 0.35 * lcg(&mut rng)).min(0.88);
            let u_h = 0.25 * lcg(&mut rng);
            let bounds = FourCategoryBounds { l0, v, u, u_h };

            let q0 = l0 + (1.0 - l0) * lcg(&mut rng);
            let u0 = v + (u - v) * lcg(&mut rng);
            let p0_b = q0 * u0;
            let p0_l = q0 - p0_b;
            let p0_d = (1.0 - q0) * lcg(&mut rng);
            let p0_h = (1.0 - q0) - p0_d;

            let ps_h = (1.0 - u_h) + u_h * lcg(&mut rng);
            let rem = 1.0 - ps_h;
            let w1 = lcg(&mut rng);
            let w2 = lcg(&mut rng);
            let w3 = lcg(&mut rng);
            let ws = (w1 + w2 + w3).max(1e-12);
            let pi = lcg(&mut rng);

            let l = (1.0 - pi) * p0_l + pi * rem * (w1 / ws);
            let b = (1.0 - pi) * p0_b + pi * rem * (w2 / ws);
            let d = (1.0 - pi) * p0_d + pi * rem * (w3 / ws);
            let h = (1.0 - pi) * p0_h + pi * ps_h;
            assert!(
                bounds.is_feasible(l, b, d, h),
                "Valid mixture must satisfy Theorem 3: ({l}, {b}, {d}, {h})"
            );
            let probs = [l, b, d, h];
            let cats = [
                ClipCategory::L,
                ClipCategory::B,
                ClipCategory::D,
                ClipCategory::H,
            ];
            for j in 0..N_WITNESS {
                let mut ex = 0.0;
                for ci in 0..4 {
                    ex += probs[ci] * bounds.raw_increments(cats[ci])[j];
                }
                assert!(
                    ex <= 1e-10,
                    "Witness {j} violated supermartingale expectation: E[G_{j}] = {ex}"
                );
            }
        }

        // Exact A5 joint-only violation: G1/G2/G3 all strictly negative, G4 strictly positive!
        let b_a5 = FourCategoryBounds {
            l0: 0.90,
            v: 0.40,
            u: 0.60,
            u_h: 0.20,
        };
        let p_a5 = [0.104, 0.256, 0.140, 0.500];
        assert!(!b_a5.is_feasible(p_a5[0], p_a5[1], p_a5[2], p_a5[3]));
        let cats = [
            ClipCategory::L,
            ClipCategory::B,
            ClipCategory::D,
            ClipCategory::H,
        ];
        let mut ex = [0.0; N_WITNESS];
        for ci in 0..4 {
            let inc = b_a5.raw_increments(cats[ci]);
            for j in 0..N_WITNESS {
                ex[j] += p_a5[ci] * inc[j];
            }
        }
        assert!(ex[0] < -0.02 && ex[1] < -0.02 && ex[2] < -0.02);
        assert!(
            ex[3] > 0.08,
            "Joint witness G4 must detect A5: E[G4]={}",
            ex[3]
        );
    }

    #[test]
    fn eprocess_holds_under_history_dependent_predictable_prevalence_and_tracks_first_crossing() {
        let bounds = FourCategoryBounds {
            l0: 0.918,
            v: 0.435,
            u: 0.561,
            u_h: 0.0088,
        };
        let mut rng = 0xCAFE_BABE_3600u64;
        // 1) Genuinely history-dependent predictable prevalence pi_t = f(F_{t-1})!
        let mut proc_null = FourCategoryEProcess::new(bounds, 0.030);
        let p0 = [0.475, 0.475, 0.035, 0.015];
        let ps = [0.002, 0.002, 0.002, 0.994];
        let mut prev_cat = ClipCategory::L;
        let mut h_ema = 0.5f64;
        for _ in 0..500usize {
            // Predictable given F_{t-1}: depends on last observed category and running H EMA
            let pi = match prev_cat {
                ClipCategory::H => (0.95 - 0.50 * h_ema).clamp(0.05, 0.98),
                ClipCategory::B => 0.05,
                ClipCategory::D => 1.0,
                ClipCategory::L => (0.20 + 0.70 * h_ema).clamp(0.05, 0.95),
            };
            let u = lcg(&mut rng);
            let mut cdf = 0.0;
            let mut chosen = ClipCategory::H;
            for (ci, &cat) in [
                ClipCategory::L,
                ClipCategory::B,
                ClipCategory::D,
                ClipCategory::H,
            ]
            .iter()
            .enumerate()
            {
                cdf += (1.0 - pi) * p0[ci] + pi * ps[ci];
                if u <= cdf {
                    chosen = cat;
                    break;
                }
            }
            let st = proc_null.observe(chosen);
            assert!(!st.alarm_ville && !st.crossed_now);
            prev_cat = chosen;
            h_ema = 0.9 * h_ema + 0.1 * if chosen == ClipCategory::H { 1.0 } else { 0.0 };
        }

        // 2) Pure censoring shift A1 -> crossed_now fires strictly ONCE while alarm_ville latches!
        let mut proc_a1 = FourCategoryEProcess::new(bounds, 0.030);
        let p1 = [0.35, 0.35, 0.28, 0.02];
        let mut crosses = 0u32;
        for _ in 0..400 {
            let u = lcg(&mut rng);
            let mut cdf = 0.0;
            let mut chosen = ClipCategory::H;
            for (ci, &cat) in [
                ClipCategory::L,
                ClipCategory::B,
                ClipCategory::D,
                ClipCategory::H,
            ]
            .iter()
            .enumerate()
            {
                cdf += 0.5 * p1[ci] + 0.5 * ps[ci];
                if u <= cdf {
                    chosen = cat;
                    break;
                }
            }
            let st = proc_a1.observe(chosen);
            if st.crossed_now {
                crosses += 1;
            }
        }
        assert_eq!(
            crosses, 1,
            "crossed_now must fire exactly once on A1 crossing"
        );
    }
}
