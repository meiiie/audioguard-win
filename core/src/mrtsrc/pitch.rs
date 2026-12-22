//! Subharmonic-free long-window (`23.4375 Hz` spacing) pitch & IVR detector for `HarmonicShield v7`.
use super::dsp::{DF_LONG, EPS, INV_Q25_EXP, MAX_CANDS, MAX_M, MAX_PEAKS, SCAN_L, quickselect_f32};

pub(super) const F0_MAX: f32 = 840.0;
const GX_MIN: f32 = 0.66;
const FILL_MIN: f32 = 0.62;
const SNR_LONG_MIN: f32 = 13.0;
const IVR_MIN_DB: f32 = 18.0;

#[derive(Clone, Copy)]
pub(super) struct PitchEstimate {
    pub best_f0: f32,
    pub best_locks: usize,
    pub ivr_db: f32,
    pub strong_pitch: bool,
    pub pitch_ok: bool,
}

#[derive(Clone, Copy, Default)]
struct Peak {
    pn3: f32,
    pabs: f32,
    freq: f32,
    kb: usize,
    snr: f32,
}

/// Detect harmonic pitch, formant-safe subharmonic veto, and Inter-Harmonic Valley Ratio (IVR)
/// directly from the 4x-decimated 512-pt power spectrum `pl`.
pub(super) fn detect_pitch_long(pl: &[f32; SCAN_L], prev_f0: f32, phrase_ttl: u8) -> PitchEstimate {
    // 33-bin lower-quartile floor Q_long on 23.4375 Hz grid
    let mut ql = [0.0f32; 182];
    let mut w33 = [0.0f32; 33];
    for (k, slot) in ql.iter_mut().enumerate() {
        for (j, ws) in w33.iter_mut().enumerate() {
            let idx = (k as isize + j as isize - 16).clamp(0, (SCAN_L - 1) as isize) as usize;
            *ws = pl[idx];
        }
        *slot = quickselect_f32(&mut w33, 8) * INV_Q25_EXP;
    }

    let mut pex = [0.0f32; 182];
    let mut ex_tot = EPS;
    for k in 0..182 {
        let v = (pl[k] - 2.0 * ql[k]).max(0.0);
        pex[k] = v;
        if (3..180).contains(&k) {
            ex_tot += v;
        }
    }

    let mut peaks = [Peak::default(); MAX_PEAKS];
    let mut n_peaks = 0usize;
    for k in 3..180 {
        if pex[k] > 0.0 && pl[k] > 3.8 * (ql[k] + EPS) && pl[k] >= pl[k - 1] && pl[k] >= pl[k + 1] {
            let pn3 = (pex[k - 1] + pex[k] + pex[k + 1]) / ex_tot;
            if pn3 > 0.0025 {
                let l0 = (pl[k - 1] + 1e-30).ln();
                let l1 = (pl[k] + 1e-30).ln();
                let l2 = (pl[k + 1] + 1e-30).ln();
                let den = l0 - 2.0 * l1 + l2;
                let delta = if den.abs() > 1e-12 {
                    (0.5 * (l0 - l2) / den).clamp(-0.5, 0.5)
                } else {
                    0.0
                };
                let pk = Peak {
                    pn3,
                    pabs: pl[k],
                    freq: (k as f32 + delta) * DF_LONG,
                    kb: k,
                    snr: pl[k] / (ql[k] + EPS),
                };
                if n_peaks < MAX_PEAKS {
                    peaks[n_peaks] = pk;
                    n_peaks += 1;
                } else {
                    let mut min_i = 0usize;
                    for i in 1..MAX_PEAKS {
                        if peaks[i].pn3 < peaks[min_i].pn3 {
                            min_i = i;
                        }
                    }
                    if pk.pn3 > peaks[min_i].pn3 {
                        peaks[min_i] = pk;
                    }
                }
            }
        }
    }
    for i in 1..n_peaks {
        let mut j = i;
        while j > 0 && peaks[j].pn3 > peaks[j - 1].pn3 {
            peaks.swap(j, j - 1);
            j -= 1;
        }
    }

    let mut cands = [0.0f32; MAX_CANDS];
    let mut n_cands = 0usize;
    if (85.0..=F0_MAX).contains(&prev_f0) {
        cands[n_cands] = prev_f0;
        n_cands += 1;
    }
    for pk in peaks.iter().take(n_peaks.min(6)) {
        for div in 1..=6 {
            let q = pk.freq / (div as f32);
            if (85.0..=F0_MAX).contains(&q) && n_cands < MAX_CANDS {
                cands[n_cands] = q;
                n_cands += 1;
            }
        }
    }

    let mut best_j = 0.0f32;
    let mut best_f0 = 0.0f32;
    let mut best_gx = 0.0f32;
    let mut best_gsec = 0.0f32;
    let mut best_fill = 0.0f32;
    let mut best_snr = 0.0f32;
    let mut best_locks = 0usize;
    let mut best_has_m1 = false;
    let mut best_has_m2 = false;
    let mut best_kb = [0usize; MAX_M + 1];
    let mut best_pabs = [0.0f32; MAX_M + 1];
    let mut best_used = [false; MAX_M + 1];

    for &q in cands.iter().take(n_cands) {
        let mut used = [false; MAX_M + 1];
        let mut u_pn3 = [0.0f32; MAX_M + 1];
        let mut u_pabs = [0.0f32; MAX_M + 1];
        let mut u_freq = [0.0f32; MAX_M + 1];
        let mut u_kb = [0usize; MAX_M + 1];
        let mut u_snr = [0.0f32; MAX_M + 1];
        let mut locks = 0usize;

        for pk in peaks.iter().take(n_peaks) {
            let m_f = (pk.freq / q).round();
            if !(1.0..=(MAX_M as f32)).contains(&m_f) {
                continue;
            }
            let m = m_f as usize;
            let tol = (0.18 * q).min(10.0 + 0.008 * pk.freq);
            if (pk.freq - (m as f32) * q).abs() <= tol && (!used[m] || pk.pn3 > u_pn3[m]) {
                if !used[m] {
                    locks += 1;
                }
                used[m] = true;
                u_pn3[m] = pk.pn3;
                u_pabs[m] = pk.pabs;
                u_freq[m] = pk.freq;
                u_kb[m] = pk.kb;
                u_snr[m] = pk.snr;
            }
        }
        if locks < 2 || !(used[1] || (used[2] && used[3])) {
            continue;
        }

        let strong_f0_h3 = used[1] && used[3] && u_snr[1] >= 20.0 && u_snr[3] >= 12.0;
        if !strong_f0_h3 {
            let (mut odd_e, mut even_e, mut m3_e, mut nm3_e) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for m in 1..=MAX_M {
                if !used[m] {
                    continue;
                }
                if m % 2 == 1 {
                    odd_e += u_pn3[m];
                } else {
                    even_e += u_pn3[m];
                }
                if m % 3 == 0 {
                    m3_e += u_pn3[m];
                } else {
                    nm3_e += u_pn3[m];
                }
            }
            if even_e > 0.0 && odd_e / (even_e + 1e-12) < 0.12 {
                continue;
            }
            if m3_e > 0.0 && nm3_e / (m3_e + 1e-12) < 0.12 {
                continue;
            }
        }

        let mut top_m_low = 0usize;
        for (m, &is_u) in used.iter().enumerate().take(7).skip(1) {
            if is_u {
                top_m_low = m;
            }
        }
        let m_span = if top_m_low == 0 {
            6
        } else {
            top_m_low.clamp(2, 6)
        };
        let low_hits = used[1..=m_span].iter().filter(|&&u| u).count();
        let fill = (low_hits as f32) / (m_span as f32);

        let (mut sum_sq, mut r_num, mut gx, mut max_p, mut p_s, mut q_s) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for m in 1..=MAX_M {
            if !used[m] {
                continue;
            }
            let sq = u_pn3[m].sqrt();
            sum_sq += sq;
            r_num += sq * (u_freq[m] / (m as f32));
            gx += u_pn3[m];
            if u_pn3[m] > max_p {
                max_p = u_pn3[m];
            }
            p_s += u_pabs[m];
            q_s += ql[u_kb[m]];
        }
        let cont_b = if prev_f0 > 0.0 && ((q / prev_f0) - 1.0).abs() < 0.05 {
            0.10
        } else {
            0.0
        };
        let f0_b = if used[1] { 0.12 } else { 0.0 };
        let sc = sum_sq * fill.powf(0.55) * (1.0 + cont_b + f0_b);
        let f0_ref = r_num / sum_sq.max(1e-12);
        if sc > best_j && (85.0..=F0_MAX).contains(&f0_ref) {
            best_j = sc;
            best_f0 = f0_ref;
            best_gx = gx.min(1.0);
            best_gsec = gx - max_p;
            best_fill = fill;
            best_locks = locks;
            best_has_m1 = used[1];
            best_has_m2 = used[2];
            best_snr = p_s / (q_s + EPS);
            best_used = used;
            best_kb = u_kb;
            best_pabs = u_pabs;
        }
    }

    let mut ivr_db = 0.0f32;
    if best_locks >= 2 && best_f0 >= 85.0 {
        let (mut p_sum, mut v_sum) = (0.0f32, 0.0f32);
        for m in 1..=MAX_M {
            if !best_used[m] {
                continue;
            }
            p_sum += best_pabs[m];
            let kv1 = (((m as f32) - 0.5) * best_f0 / DF_LONG).round() as isize;
            let kv2 = (((m as f32) + 0.5) * best_f0 / DF_LONG).round() as isize;
            let mut vmin = f32::INFINITY;
            for kv in [kv1, kv2] {
                if (2..180).contains(&kv) {
                    let lo = (kv - 1).max(2) as usize;
                    let hi = (kv + 1).min(180) as usize;
                    for &pv in &pl[lo..=hi] {
                        if pv < vmin {
                            vmin = pv;
                        }
                    }
                }
            }
            v_sum += if vmin.is_finite() {
                vmin
            } else {
                ql[best_kb[m]]
            };
        }
        ivr_db = 10.0 * (p_sum / (v_sum + EPS) + 1e-12).log10();
    }

    let cont_ok = prev_f0 > 0.0 && best_f0 > 0.0 && ((best_f0 / prev_f0) - 1.0).abs() < 0.08;
    let strong_pitch = best_locks >= 3
        && best_gx >= GX_MIN
        && best_gsec > 0.015
        && best_fill >= FILL_MIN
        && best_snr >= SNR_LONG_MIN
        && ivr_db >= IVR_MIN_DB;
    let weak_breathy = best_has_m1
        && best_has_m2
        && best_gx >= GX_MIN + 0.06
        && best_gsec > 0.004
        && best_snr >= SNR_LONG_MIN * 1.4
        && ivr_db >= IVR_MIN_DB + 3.0
        && (cont_ok || phrase_ttl > 0);

    PitchEstimate {
        best_f0,
        best_locks,
        ivr_db,
        strong_pitch,
        pitch_ok: strong_pitch || weak_breathy,
    }
}
