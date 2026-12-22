//! Anytime-Valid Sequential Conformal E-Process (`Kelly-ONS` Test Martingale, Theorem 13).
//!
//! Combines:
//! 1. **Vovk's Exact Sequential Rank P-Value** over an expanding calibration+null pool,
//!    guaranteeing strictly i.i.d. `Uniform(0, 1)` p-values under exchangeability even with
//!    finite calibration reuse (Vovk, Gammerman & Shafer 2005).
//! 2. **Online Newton Step (`Kelly-ONS`) Log-Optimal Betting** (Cutkosky & Orabona 2018;
//!    Waudby-Smith & Ramdas JRSS-B 2024) over a convex mixture of linear jumper `2(1 - p)`
//!    and truncated tail-power calibrator `min(0.5 / sqrt(p), 5.0)`.
//! 3. **Ville's Inequality (1939):** `P_{H0}(exists t >= 1 : M_t >= 1/delta) <= delta`
//!    simultaneously at every stopping time `t = 1, 2, ...` with ZERO human labels.
//! 4. **Shiryaev-Roberts E-Detector** (Shin, Ramdas & Rinaldo 2024) `R_t = (1 + R_{t-1}) * e_t`
//!    for rapid delayed changepoint detection (`ARL_0 >= 1/delta`).
//!
//! Pure Rust, `#![forbid(unsafe_code)]`, 0 external deps, 0 heap allocs on hot path.

/// Fixed maximum pool size kept entirely in stack/inline array (`0` heap allocations).
pub const MAX_POOL: usize = 512;

/// Exact theoretical ONS step-size constant `2 / (2 - ln 3)` (Hazan et al. 2007).
const ONS_ETA: f64 = 2.0 / (2.0 - 1.098_612_288_668_109_8);

#[derive(Debug, Clone, Copy)]
pub struct MartingaleStep {
    pub p_value: f64,
    pub wealth_linear: f64,
    pub wealth_tail: f64,
    pub wealth_mix: f64,
    pub sr_detector: f64,
    pub alarm_ville: bool,
    pub alarm_sr: bool,
}

/// Zero-allocation causal sequential conformal test martingale & E-detector.
pub struct ConformalEProcess {
    pool: [f64; MAX_POOL],
    pool_len: usize,
    cal_len: usize,
    rng: u64,
    delta: f64,
    // Expert 1: Linear jumper psi_1(p) = 2 * (1 - p), g_1 = 1 - 2p in [-1, 1]
    wealth_lin: f64,
    lambda_lin: f64,
    hess_lin: f64,
    // Expert 2: Truncated tail-power calibrator psi_2(p) = min(0.5 / sqrt(p), 5.0), E[psi_2] = 0.95 <= 1
    wealth_tail: f64,
    lambda_tail: f64,
    hess_tail: f64,
    // Shiryaev-Roberts delayed changepoint E-detector over convex mixture e-factor
    sr_stat: f64,
    steps: u64,
}

impl ConformalEProcess {
    /// Initialize with a held-out calibration score slice (e.g., `m_2 = 50` disjoint null scores),
    /// alarm level `delta` (e.g., `0.05` -> Ville threshold `1/delta = 20.0`), and deterministic seed.
    pub fn new(cal_scores: &[f64], delta: f64, seed: u64) -> Self {
        let mut pool = [0.0f64; MAX_POOL];
        let n = cal_scores.len().min(MAX_POOL);
        for (dst, &s) in pool.iter_mut().take(n).zip(cal_scores.iter()) {
            *dst = if s.is_finite() { s } else { 0.0 };
        }
        Self {
            pool,
            pool_len: n,
            cal_len: n,
            rng: seed ^ 0x9E37_79B9_7F4A_7C15,
            delta: delta.clamp(1.0e-6, 0.5),
            wealth_lin: 1.0,
            lambda_lin: 0.25,
            hess_lin: 1.0,
            wealth_tail: 1.0,
            lambda_tail: 0.25,
            hess_tail: 1.0,
            sr_stat: 0.0,
            steps: 0,
        }
    }

    #[inline]
    fn next_unit(&mut self) -> f64 {
        // Deterministic SplitMix64 uniform in `(0, 1]` for exact smoothed conformal tie-breaking.
        self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }

    pub fn ville_threshold(&self) -> f64 {
        1.0 / self.delta
    }

    pub fn wealth(&self) -> f64 {
        0.5 * (self.wealth_lin + self.wealth_tail)
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Observe one new unlabeled nonconformity score `score` (higher = more anomalous / OOD).
    /// Updates both the exact anytime-valid Ville test martingale and the Shiryaev-Roberts E-detector.
    /// Zero heap allocations.
    pub fn observe(&mut self, score: f64) -> MartingaleStep {
        let s = if score.is_finite() { score } else { 0.0 };
        // Compute Vovk's smoothed sequential rank p-value over `pool U {s}`.
        let mut strictly_greater = 0usize;
        let mut equal_count = 1usize; // includes `s` itself
        for &x in &self.pool[..self.pool_len] {
            if x > s {
                strictly_greater += 1;
            } else if (x - s).abs() <= 1.0e-12 {
                equal_count += 1;
            }
        }
        let u = self.next_unit();
        let denom = (self.pool_len + 1) as f64;
        let p_val = ((strictly_greater as f64) + u * (equal_count as f64)) / denom;
        let p = p_val.clamp(1.0e-9, 1.0);

        // Append `s` into the expanding pool if capacity permits (maintains exact Vovk exchangeability).
        if self.pool_len < MAX_POOL {
            self.pool[self.pool_len] = s;
            self.pool_len += 1;
        }

        // Expert 1: Linear jumper excess g_1 = 2(1 - p) - 1 = 1 - 2p in [-1, 1], E[g_1] = 0.
        let g1 = 1.0 - 2.0 * p;
        let factor1 = (1.0 + self.lambda_lin * g1).max(1.0e-9);
        self.wealth_lin = (self.wealth_lin * factor1).min(1.0e30);
        let grad1 = g1 / factor1;
        self.hess_lin += grad1 * grad1;
        self.lambda_lin = (self.lambda_lin + ONS_ETA * grad1 / self.hess_lin).clamp(0.0, 0.75);

        // Expert 2: Exact unit-mean truncated tail-power calibrator:
        // integral_0^1 min(0.5/sqrt(p), 5.0) dp = 0.01*5 + (1 - 0.1) = 0.95 -> dividing by 0.95 gives E[psi_2] = 1.000!
        let psi2 = (0.5 / p.sqrt()).min(5.0) / 0.95;
        let g2 = psi2 - 1.0;
        let factor2 = (1.0 + self.lambda_tail * g2).max(1.0e-9);
        self.wealth_tail = (self.wealth_tail * factor2).min(1.0e30);
        let grad2 = g2 / factor2;
        self.hess_tail += grad2 * grad2;
        self.lambda_tail = (self.lambda_tail + ONS_ETA * grad2 / self.hess_tail).clamp(0.0, 0.75);

        // Shiryaev-Roberts E-Detector using predictable convex e-factor `0.5*(factor1 + factor2)`:
        // Under H0, E[e_t | F_{t-1}] <= 1, so ARL_0(threshold B) >= B (Shin, Ramdas & Rinaldo 2024).
        let e_t = 0.5 * (factor1 + factor2);
        self.sr_stat = ((1.0 + self.sr_stat) * e_t).min(1.0e30);

        self.steps = self.steps.saturating_add(1);
        let w_mix = 0.5 * (self.wealth_lin + self.wealth_tail);
        let thr = self.ville_threshold();
        MartingaleStep {
            p_value: p,
            wealth_linear: self.wealth_lin,
            wealth_tail: self.wealth_tail,
            wealth_mix: w_mix,
            sr_detector: self.sr_stat,
            alarm_ville: w_mix >= thr,
            alarm_sr: self.sr_stat >= thr * 5.0,
        }
    }

    /// Reset wealth & stream back to the original calibration pool (preserving `cal_scores`).
    pub fn reset(&mut self) {
        self.pool_len = self.cal_len;
        self.wealth_lin = 1.0;
        self.lambda_lin = 0.25;
        self.hess_lin = 1.0;
        self.wealth_tail = 1.0;
        self.lambda_tail = 0.25;
        self.hess_tail = 1.0;
        self.sr_stat = 0.0;
        self.steps = 0;
    }
}

/// Exact regularized incomplete Beta CDF `I_x(a, b)` for integer `a >= 1, b >= 1`
/// via the exact Binomial tail identity `I_x(a, b) = P(Binomial(a + b - 1, x) >= a)`.
/// Zero external deps, zero heap allocations.
pub fn beta_cdf_int(x: f64, a: usize, b: usize) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let n = a + b - 1;
    let ln_x = x.ln();
    let ln_1mx = (1.0 - x).ln();
    // Compute ln(n!) once and sum Binomial PMFs for j = a..=n in log-space.
    let mut ln_fact_n = 0.0f64;
    for i in 2..=n {
        ln_fact_n += (i as f64).ln();
    }
    let mut ln_fact_j = 0.0f64;
    for i in 2..=a {
        ln_fact_j += (i as f64).ln();
    }
    let mut ln_fact_nmj = 0.0f64;
    for i in 2..=(n - a) {
        ln_fact_nmj += (i as f64).ln();
    }
    let mut sum = 0.0f64;
    for j in a..=n {
        if j > a {
            ln_fact_j += (j as f64).ln();
            ln_fact_nmj -= ((n - j + 1) as f64).ln();
        }
        let ln_pmf =
            ln_fact_n - ln_fact_j - ln_fact_nmj + (j as f64) * ln_x + ((n - j) as f64) * ln_1mx;
        sum += ln_pmf.exp();
    }
    sum.clamp(0.0, 1.0)
}

/// Exact quantile `BetaInv(q; a, b)` for integer `a >= 1, b >= 1` via 64-step bisection.
pub fn beta_inv_int(q: f64, a: usize, b: usize) -> f64 {
    let q = q.clamp(0.0, 1.0);
    if q <= 0.0 {
        return 0.0;
    }
    if q >= 1.0 {
        return 1.0;
    }
    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if beta_cdf_int(mid, a, b) < q {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Deterministic staggered restart checkpoints (`s_j`) for anytime-valid delayed changepoint
/// mixture supermartingale `M_t^mix = sum_j w_j M_{s_j:t}` (zero Shiryaev-Roberts Ville loophole).
pub const DYADIC_EXPERTS: usize = 8;
const DYADIC_STARTS: [u64; DYADIC_EXPERTS] = [0, 15, 30, 50, 80, 120, 200, 320];
const DYADIC_WEIGHTS: [f64; DYADIC_EXPERTS] = [0.30, 0.14, 0.14, 0.12, 0.10, 0.08, 0.06, 0.06];

/// Proposition 2: Exact Bayes rejected-stratum speech contamination fraction
/// `eps_s(pi_s, frr_s, alpha_gate) = (pi_s * frr_s) / (pi_s * frr_s + (1 - pi_s) * (1 - alpha_gate))`.
pub fn contamination_envelope(pi_s: f64, frr_s: f64, alpha_gate: f64) -> f64 {
    let pi = pi_s.clamp(0.0, 0.999);
    let frr = frr_s.clamp(0.0, 1.0);
    let ag = alpha_gate.clamp(0.0, 0.99);
    let num = pi * frr;
    let den = num + (1.0 - pi) * (1.0 - ag);
    if den <= 1.0e-15 {
        0.0
    } else {
        (num / den).clamp(0.0, 1.0)
    }
}

/// Exact one-sided `(1 - delta)` Clopper-Pearson upper bound on a Binomial rate `k / n`.
pub fn clopper_pearson_upper(k: usize, n: usize, delta: f64) -> f64 {
    if n == 0 || k >= n {
        return 1.0;
    }
    let d = delta.clamp(1.0e-9, 0.5);
    beta_inv_int(1.0 - d, k + 1, n - k)
}

#[derive(Debug, Clone, Copy)]
pub struct PacHuberStep {
    pub exceeded: bool,
    pub e_factor: f64,
    /// Single-start (`s=0`) exact supermartingale wealth.
    pub wealth: f64,
    /// Strict Ville-valid Dyadic Delayed-Start Mixture supermartingale `M_t^mix = sum w_j M_{s_j:t}`.
    pub wealth_mix: f64,
    /// Separate non-Ville ARL diagnostic (never OR-combined into `alarm_ville`).
    pub sr_detector: f64,
    /// STRICT anytime-valid Ville alarm (`wealth_mix >= 1 / delta_2`), guaranteed `<= delta_1 + delta_2`.
    pub alarm_ville: bool,
    pub alarm_sr: bool,
}

/// Self-Gated Rejected-Stratum PAC + Huber `epsilon`-Contaminated Anytime-Valid Conformal E-Process
/// with Strict Ville-Valid Dyadic Delayed-Start Mixture (Phase 33 Theorem 2).
///
/// Zero Shiryaev-Roberts OR-trigger loophole: `M_t^mix = sum_{j=1}^K w_j M_{s_j:t}` is a convex
/// combination of deterministic-start nonnegative supermartingales (`sum w_j = 1`), hence an EXACT
/// nonnegative supermartingale obeying Ville's inequality simultaneously at every stopping time `t`
/// while recovering rapid delayed changepoint detection without sacrificing anytime validity.
pub struct PacHuberEProcess {
    tau_gate: f64,
    tau_mon: f64,
    u_max: f64,
    epsilon: f64,
    p_max: f64,
    delta_1: f64,
    delta_2: f64,
    wealth_exp: [f64; DYADIC_EXPERTS],
    lambda_exp: [f64; DYADIC_EXPERTS],
    hess_exp: [f64; DYADIC_EXPERTS],
    sr_stat: f64,
    steps: u64,
}

impl PacHuberEProcess {
    /// Construct directly from a calibration slice `cal_scores` (size `m_2 <= MAX_POOL`),
    /// 1-indexed order statistic `k`, contamination ceiling `epsilon`, and split error budget
    /// `(delta_1, delta_2)` (`delta_1 + delta_2 = delta`). Zero heap allocations.
    pub fn from_calibration(
        cal_scores: &[f64],
        k_one_indexed: usize,
        epsilon: f64,
        delta_1: f64,
        delta_2: f64,
    ) -> Self {
        let mut buf = [0.0f64; MAX_POOL];
        let m2 = cal_scores.len().clamp(1, MAX_POOL);
        for (dst, &s) in buf.iter_mut().take(m2).zip(cal_scores.iter()) {
            *dst = if s.is_finite() { s } else { 0.0 };
        }
        buf[..m2].sort_by(|a, b| a.total_cmp(b));
        let k = k_one_indexed.clamp(1, m2);
        let tau_mon = buf[k - 1];
        let a = m2 - k + 1;
        let b = k;
        let d1 = delta_1.clamp(1.0e-6, 0.49);
        let d2 = delta_2.clamp(1.0e-6, 0.49);
        let eps = epsilon.clamp(0.0, 0.5);
        let u_max = beta_inv_int(1.0 - d1, a, b);
        let p_max = ((1.0 - eps) * u_max + eps).clamp(1.0e-4, 0.99);
        let lam_init = (0.45 / p_max).min(0.90 / p_max);
        let hess_init = 0.5 / (p_max * p_max);
        Self {
            tau_gate: f64::INFINITY,
            tau_mon,
            u_max,
            epsilon: eps,
            p_max,
            delta_1: d1,
            delta_2: d2,
            wealth_exp: [1.0; DYADIC_EXPERTS],
            lambda_exp: [lam_init; DYADIC_EXPERTS],
            hess_exp: [hess_init; DYADIC_EXPERTS],
            sr_stat: 0.0,
            steps: 0,
        }
    }

    /// Construct the **Self-Gated Rejected-Stratum PAC-Huber E-Process** (Theorem 2):
    /// Fixes `tau_gate = S_{(r)}` where `r = ceil((1 - alpha_gate) * (m_2 + 1))`.
    /// By the exact order-statistic truncation Lemma (Renyi-Sukhatme), conditional on `tau_gate`,
    /// the `m_R = r - 1` strictly smaller calibration scores are i.i.d. from `P_0(. | S < tau_gate)`.
    /// Monitors exceedances above the rejected-stratum median `k_R = m_R / 2` ONLY on incoming
    /// clips with `score < tau_gate`, requiring ZERO external VAD and ZERO oracle labels.
    pub fn from_rejected_stratum(
        cal_scores: &[f64],
        alpha_gate: f64,
        epsilon: f64,
        delta_1: f64,
        delta_2: f64,
    ) -> Self {
        let mut buf = [0.0f64; MAX_POOL];
        let m2 = cal_scores.len().clamp(3, MAX_POOL);
        for (dst, &s) in buf.iter_mut().take(m2).zip(cal_scores.iter()) {
            *dst = if s.is_finite() { s } else { 0.0 };
        }
        buf[..m2].sort_by(|a, b| a.total_cmp(b));
        let r = (((m2 + 1) as f64) * (1.0 - alpha_gate.clamp(0.001, 0.5)))
            .ceil()
            .clamp(3.0, m2 as f64) as usize;
        let tau_gate = buf[r - 1];
        let m_r = r - 1;
        let k_r = (m_r / 2).max(1);
        let mut proc = Self::from_calibration(&buf[..m_r], k_r, epsilon, delta_1, delta_2);
        proc.tau_gate = tau_gate;
        proc
    }

    pub fn tau_gate(&self) -> f64 {
        self.tau_gate
    }

    /// Observe an UNLABELED live clip `(score)` using the deployed self-gate `R = {S < tau_gate}`.
    /// High-scoring real speech (`score >= tau_gate`) is skipped automatically; only rejected
    /// clips update the PAC-Huber supermartingale. Zero heap allocations.
    pub fn observe_self_gated(&mut self, score: f64) -> Option<PacHuberStep> {
        let s = if score.is_finite() { score } else { 0.0 };
        if s >= self.tau_gate {
            None
        } else {
            Some(self.observe_selected(s))
        }
    }

    pub fn tau_mon(&self) -> f64 {
        self.tau_mon
    }

    pub fn u_max(&self) -> f64 {
        self.u_max
    }

    pub fn p_max(&self) -> f64 {
        self.p_max
    }

    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    pub fn total_delta(&self) -> f64 {
        self.delta_1 + self.delta_2
    }

    pub fn ville_threshold(&self) -> f64 {
        1.0 / self.delta_2
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Observe one segment ALREADY selected into the monitored stratum (`R = {S < tau_gate}`).
    /// Updates all active dyadic staggered-start Kelly-ONS supermartingales and returns the exact
    /// anytime-valid Ville mixture `M_t^mix = sum_j w_j M_{s_j:t}`. Zero heap allocations.
    pub fn observe_selected(&mut self, score: f64) -> PacHuberStep {
        let s = if score.is_finite() { score } else { 0.0 };
        let exceeded = s > self.tau_mon;
        let y = if exceeded { 1.0 } else { 0.0 };
        let g = y - self.p_max;
        let lam_cap = 0.90 / self.p_max;
        let mut e0 = 1.0f64;
        let mut w_mix = 0.0f64;
        for j in 0..DYADIC_EXPERTS {
            if self.steps >= DYADIC_STARTS[j] {
                let ef = (1.0 + self.lambda_exp[j] * g).max(1.0e-9);
                if j == 0 {
                    e0 = ef;
                }
                self.wealth_exp[j] = (self.wealth_exp[j] * ef).min(1.0e30);
                let grad = g / ef;
                self.hess_exp[j] += grad * grad;
                self.lambda_exp[j] =
                    (self.lambda_exp[j] + ONS_ETA * grad / self.hess_exp[j]).clamp(0.0, lam_cap);
            }
            w_mix += DYADIC_WEIGHTS[j] * self.wealth_exp[j];
        }
        self.sr_stat = ((1.0 + self.sr_stat) * e0).min(1.0e30);
        self.steps = self.steps.saturating_add(1);

        let thr = self.ville_threshold();
        PacHuberStep {
            exceeded,
            e_factor: e0,
            wealth: self.wealth_exp[0],
            wealth_mix: w_mix,
            sr_detector: self.sr_stat,
            alarm_ville: w_mix >= thr,
            alarm_sr: self.sr_stat >= thr * 5.0,
        }
    }

    /// Observe an UNLABELED live segment `(score, vad_prob)`: skips segments with
    /// `vad_prob >= vad_sel_thresh` (likely speech), updating only on acoustically selected
    /// candidate non-speech segments. Zero heap allocations.
    pub fn observe_unlabeled(
        &mut self,
        score: f64,
        vad_prob: f64,
        vad_sel_thresh: f64,
    ) -> Option<PacHuberStep> {
        if vad_prob >= vad_sel_thresh {
            None
        } else {
            Some(self.observe_selected(score))
        }
    }

    pub fn reset(&mut self) {
        let lam_init = (0.45 / self.p_max).min(0.90 / self.p_max);
        let hess_init = 0.5 / (self.p_max * self.p_max);
        self.wealth_exp = [1.0; DYADIC_EXPERTS];
        self.lambda_exp = [lam_init; DYADIC_EXPERTS];
        self.hess_exp = [hess_init; DYADIC_EXPERTS];
        self.sr_stat = 0.0;
        self.steps = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prng_norm(seed: &mut u64) -> f64 {
        let mut next_u = || {
            *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
        };
        let u1 = next_u().max(1e-12);
        let u2 = next_u();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    #[test]
    fn ville_inequality_holds_under_exchangeability_and_detects_ood_shift_fast() {
        let mut seed = 0x31E0_2026_1214u64;
        let trials = 400usize;
        let mut false_alarms = 0usize;
        for tr in 0..trials {
            let mut cal = [0.0f64; 50];
            for s in &mut cal {
                *s = prng_norm(&mut seed);
            }
            let mut proc = ConformalEProcess::new(&cal, 0.05, tr as u64 + 1);
            let mut tripped = false;
            for _ in 0..140 {
                let st = proc.observe(prng_norm(&mut seed));
                if st.alarm_ville {
                    tripped = true;
                }
            }
            if tripped {
                false_alarms += 1;
            }
        }
        let far = false_alarms as f64 / trials as f64;
        assert!(
            far <= 0.065,
            "Expected empirical anytime Ville FAR <= 0.05 (allow MC slack 0.065), got {far:.4}"
        );

        // Now verify strong zero-label OOD shift (+1.0 sigma upward shift -> detects rapidly!)
        let mut det = 0usize;
        let mut sum_delay = 0usize;
        for tr in 0..100usize {
            let mut cal = [0.0f64; 50];
            for s in &mut cal {
                *s = prng_norm(&mut seed);
            }
            let mut proc = ConformalEProcess::new(&cal, 0.05, 9000 + tr as u64);
            for t in 1..=80usize {
                let st = proc.observe(prng_norm(&mut seed) + 1.0);
                if st.alarm_ville {
                    det += 1;
                    sum_delay += t;
                    break;
                }
            }
        }
        assert!(det >= 95, "Expected >=95% OOD detection, got {det}%");
        let mean_delay = sum_delay as f64 / det as f64;
        assert!(
            mean_delay <= 20.0,
            "Expected fast detection <=20 steps, got {mean_delay:.1}"
        );
    }

    #[test]
    fn pac_huber_eprocess_obeys_ville_under_adversarial_speech_contamination() {
        // Exact BetaInv verification against scipy.stats.beta.ppf(0.98, 6, 45) = 0.223996...
        let u45 = beta_inv_int(0.98, 6, 45);
        assert!(
            (u45 - 0.2240).abs() < 1e-3,
            "Expected BetaInv(0.98; 6, 45) ~ 0.2240, got {u45:.6}"
        );
        let u40 = beta_inv_int(0.98, 11, 40);
        assert!(
            (u40 - 0.3437).abs() < 1e-3,
            "Expected BetaInv(0.98; 11, 40) ~ 0.3437, got {u40:.6}"
        );

        // Under 3% worst-case adversarial speech contamination (score = +99.0 always exceeds tau!)
        // interleaved inside a 200-step unlabeled stream, empirical anytime Type-I FAR <= 0.05.
        let mut seed = 0x32E0_2026_1214u64;
        let trials = 500usize;
        let mut false_alarms = 0usize;
        for _ in 0..trials {
            let mut cal = [0.0f64; 50];
            for s in &mut cal {
                *s = prng_norm(&mut seed);
            }
            let mut proc = PacHuberEProcess::from_calibration(&cal, 45, 0.03, 0.02, 0.03);
            let mut tripped = false;
            for step in 0..200usize {
                // Simulate 3% adversarial contamination leaking into VAD-selected non-speech
                let is_contam = (step % 33) == 10;
                let s = if is_contam {
                    99.0
                } else {
                    prng_norm(&mut seed)
                };
                let st = proc.observe_selected(s);
                if st.alarm_ville {
                    tripped = true;
                }
            }
            if tripped {
                false_alarms += 1;
            }
        }
        let far = false_alarms as f64 / trials as f64;
        assert!(
            far <= 0.055,
            "Expected PacHuberEProcess anytime FAR <= 0.05 under 3% adversarial spikes, got {far:.4}"
        );

        // Under strong OOD shift (+1.5 sigma upward shift -> exceeds tau_mon ~80%+ of time)
        let mut det = 0usize;
        for _ in 0..100usize {
            let mut cal = [0.0f64; 50];
            for s in &mut cal {
                *s = prng_norm(&mut seed);
            }
            let mut proc = PacHuberEProcess::from_calibration(&cal, 45, 0.03, 0.02, 0.03);
            for _ in 0..80usize {
                if proc
                    .observe_selected(prng_norm(&mut seed) + 1.5)
                    .alarm_ville
                {
                    det += 1;
                    break;
                }
            }
        }
        assert!(det >= 95, "Expected >=95% OOD detection, got {det}%");

        // Verify STRICT Ville-valid delayed changepoint detection (50 ID -> 120 OOD) via M_t^mix
        // WITHOUT any Shiryaev-Roberts OR-trigger, plus joint delta_1+delta_2 Type-I verification!
        let mut delayed_det = 0usize;
        let mut delayed_fa = 0usize;
        for _ in 0..100usize {
            let mut cal = [0.0f64; 200];
            for s in &mut cal {
                *s = prng_norm(&mut seed);
            }
            let mut proc = PacHuberEProcess::from_rejected_stratum(&cal, 0.05, 0.02, 0.02, 0.03);
            for t in 0..170usize {
                let shift = if t >= 50 { 1.2 } else { 0.0 };
                let x = prng_norm(&mut seed) + shift;
                if let Some(st) = proc.observe_self_gated(x)
                    && st.alarm_ville
                {
                    if t < 50 {
                        delayed_fa += 1;
                    } else {
                        delayed_det += 1;
                    }
                    break;
                }
            }
        }
        assert!(
            delayed_fa <= 6,
            "Expected <=5% pre-change Ville false alarms, got {delayed_fa}%"
        );
        assert!(
            delayed_det >= 90,
            "Expected >=90% strict-Ville dyadic delayed detection (no SR loophole), got {delayed_det}%"
        );

        // Verify Proposition 2 contamination envelope identity
        assert_eq!(contamination_envelope(0.90, 0.0, 0.02), 0.0);
        let env = contamination_envelope(0.50, 0.08, 0.05);
        assert!((env - (0.04 / 0.515)).abs() < 1e-9);
    }
}
