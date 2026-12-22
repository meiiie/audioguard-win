//! Phase-Aligned 4-Frame Coherent Harmonic Refinement stage (`E5`) for `HarmonicShield v7`.
use super::dsp::{DF_STFT, EPS, MAX_M, SB};
use std::f32::consts::TAU;

pub(super) const COH_LAM_MAX: f32 = 0.46;

pub(super) struct CoherentState {
    pub z_demod_re: [[f32; MAX_M + 1]; 4],
    pub z_demod_im: [[f32; MAX_M + 1]; 4],
    pub r_demod: [[f32; MAX_M + 1]; 4],
    pub c_demod: [[f32; MAX_M + 1]; 4],
    pub coh_len: [u8; MAX_M + 1],
    pub last_hop: [u64; MAX_M + 1],
}

impl CoherentState {
    pub fn new() -> Self {
        Self {
            z_demod_re: [[0.0; MAX_M + 1]; 4],
            z_demod_im: [[0.0; MAX_M + 1]; 4],
            r_demod: [[1e12; MAX_M + 1]; 4],
            c_demod: [[0.0; MAX_M + 1]; 4],
            coh_len: [0; MAX_M + 1],
            last_hop: [0; MAX_M + 1],
        }
    }

    pub fn reset(&mut self) {
        for r in 0..4 {
            self.z_demod_re[r].fill(0.0);
            self.z_demod_im[r].fill(0.0);
            self.r_demod[r].fill(1e12);
            self.c_demod[r].fill(0.0);
        }
        self.coh_len.fill(0);
        self.last_hop.fill(0);
    }

    pub fn invalidate(&mut self) {
        self.coh_len.fill(0);
        self.last_hop.fill(0);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn refine_frame(
        &mut self,
        hop_idx: u64,
        best_f0: f32,
        strong_pitch: bool,
        auth_smooth: f32,
        phi_clock: f64,
        raw_spec: &[[f32; 2]],
        n_eff: &[f32; SB],
        w_k: &[f32; SB],
        r_k: &[f32; SB],
        phase_re: &[f32; SB + 4],
        phase_im: &[f32; SB + 4],
        lut_fn: impl Fn(f32) -> f32,
        yb_re: &mut [f32; SB],
        yb_im: &mut [f32; SB],
    ) {
        let max_m_c = ((7800.0 / best_f0) as usize).min(MAX_M);
        let mut owner = [0u8; SB];
        let mut bdist = [1.55f32; SB];
        for m in 1..=max_m_c {
            let bm = (m as f32) * best_f0 / DF_STFT;
            let c = bm.round() as isize;
            let lo = (c - 1).max(2) as usize;
            let hi = (c + 1).min((SB - 1) as isize) as usize;
            for k in lo..=hi {
                let dd = (bm - (k as f32)).abs();
                if dd < bdist[k] {
                    bdist[k] = dd;
                    owner[k] = m as u8;
                }
            }
        }
        let mut dc_re = [0.0f32; SB];
        let mut dc_im = [0.0f32; SB];
        let sigma_f = if strong_pitch { 1.1f32 } else { 2.2f32 };
        for m in 1..=max_m_c {
            let bm = (m as f32) * best_f0 / DF_STFT;
            let c = bm.round() as isize;
            if !(2..(SB as isize - 1)).contains(&c) {
                continue;
            }
            let lo = (c - 1).max(2) as usize;
            let hi = (c + 1).min((SB - 1) as isize) as usize;
            let (mut su, mut zr, mut zi, mut br, mut bi) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut ur_a = [0.0f32; 3];
            let mut ui_a = [0.0f32; 3];
            let mut k_a = [0usize; 3];
            let mut nk = 0usize;
            for k in lo..=hi {
                if owner[k] != m as u8 {
                    continue;
                }
                let w = lut_fn(bm - (k as f32));
                let ur = phase_re[k] * w;
                let ui = phase_im[k] * w;
                su += ur * ur + ui * ui;
                let [xr, xi] = raw_spec[k];
                zr += ur * xr + ui * xi;
                zi += ur * xi - ui * xr;
                br += ur * yb_re[k] + ui * yb_im[k];
                bi += ur * yb_im[k] - ui * yb_re[k];
                ur_a[nk] = ur;
                ui_a[nk] = ui;
                k_a[nk] = k;
                nk += 1;
            }
            if nk == 0 || su < 1e-6 {
                continue;
            }
            let inv_s = 1.0 / su;
            zr *= inv_s;
            zi *= inv_s;
            br *= inv_s;
            bi *= inv_s;
            let rm = n_eff[c as usize] * inv_s + EPS;
            let ang = -(m as f64) * phi_clock;
            let (s_inv, c_inv) = ang.sin_cos();
            let (ci, si) = (c_inv as f32, s_inv as f32);

            // Invalidate harmonic m if it skipped >= 1 hop (never blend stale observations!)
            if self.coh_len[m] > 0 && self.last_hop[m].saturating_add(1) != hop_idx {
                self.coh_len[m] = 0;
            }
            self.last_hop[m] = hop_idx;

            for r in (1..4).rev() {
                self.z_demod_re[r][m] = self.z_demod_re[r - 1][m];
                self.z_demod_im[r][m] = self.z_demod_im[r - 1][m];
                self.r_demod[r][m] = self.r_demod[r - 1][m];
                self.c_demod[r][m] = self.c_demod[r - 1][m];
            }
            self.z_demod_re[0][m] = zr * ci - zi * si;
            self.z_demod_im[0][m] = zr * si + zi * ci;
            self.r_demod[0][m] = rm;
            self.c_demod[0][m] = w_k[c as usize] * r_k[c as usize];
            self.coh_len[m] = (self.coh_len[m] + 1).min(4);

            if self.coh_len[m] >= 2 {
                let (mut w_sum, mut v_num, mut hr, mut hi_a) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let base_sig2 = (TAU * (m as f32) * 0.01 * sigma_f).powi(2);
                let mut rho_p = 1.0f32;
                for r in 0..(self.coh_len[m] as usize) {
                    let sig_phi2 = base_sig2 * (r as f32);
                    let wr = rho_p * self.c_demod[r][m].max(0.15) * (-0.5 * sig_phi2).exp()
                        / (self.r_demod[r][m] + EPS);
                    hr += wr * self.z_demod_re[r][m];
                    hi_a += wr * self.z_demod_im[r][m];
                    w_sum += wr;
                    v_num += wr * wr * self.r_demod[r][m];
                    rho_p *= 0.80;
                }
                if w_sum > 1e-18 {
                    let dr_avg = hr / w_sum;
                    let di_avg = hi_a / w_sum;
                    let h_re = dr_avg * ci + di_avg * si;
                    let h_im = -dr_avg * si + di_avg * ci;
                    let v_m = v_num / (w_sum * w_sum + EPS);
                    if v_m < 0.85 * rm {
                        let h2 = h_re * h_re + h_im * h_im;
                        let g_m = (1.0 - 1.15 * v_m / (h2 + EPS)).clamp(0.0, 1.0);
                        let lam = (auth_smooth * (1.0 - v_m / (rm + EPS))).min(COH_LAM_MAX);
                        let diff_r = g_m * h_re - br;
                        let diff_i = g_m * h_im - bi;
                        for j in 0..nk {
                            let k = k_a[j];
                            dc_re[k] += lam * (ur_a[j] * diff_r - ui_a[j] * diff_i);
                            dc_im[k] += lam * (ur_a[j] * diff_i + ui_a[j] * diff_r);
                        }
                    }
                }
            }
        }
        for k in 2..SB {
            yb_re[k] += dc_re[k];
            yb_im[k] += dc_im[k];
        }
    }
}
