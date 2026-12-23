//! Spectral STFT feature extraction, DF/ERB filtering, attenuation blending, and OLA synthesis
//! helpers shared by `P47Engine`. Zero per-hop heap allocations.

#![forbid(unsafe_code)]

use audio_core::{
    Frame, HOP,
    p44::P44_BINS,
    p47::{P47_ACOUSTIC_DIM, P47AcousticExtractor},
};
use df::{Complex32 as C, DFState};

use super::dfn3_conv::{DF_BINS, DF_TAPS, ERB_BANDS};

pub const SPEC_BINS: usize = P44_BINS;

pub struct P47Frontend {
    pub fft: DFState,
    pub analysis_mem: [f32; HOP],
    pub stock_syn_mem: [f32; HOP],
    pub sing_syn_mem: [f32; HOP],
    pub analysis_scratch: Vec<C>,
    pub synthesis_scratch: Vec<C>,
    pub mean: [f32; ERB_BANDS],
    pub unit: [f32; DF_BINS],
    pub history: [[C; SPEC_BINS]; DF_TAPS],
    pub ac_ext: P47AcousticExtractor,
    pub ac_buf: [f32; P47_ACOUSTIC_DIM],
}

impl Default for P47Frontend {
    fn default() -> Self {
        Self::new()
    }
}

impl P47Frontend {
    pub fn new() -> Self {
        let fft = DFState::default();
        let analysis_scratch = fft.fft_forward.make_scratch_vec();
        let synthesis_scratch = fft.fft_inverse.make_scratch_vec();
        Self {
            fft,
            analysis_mem: [0.0; HOP],
            stock_syn_mem: [0.0; HOP],
            sing_syn_mem: [0.0; HOP],
            analysis_scratch,
            synthesis_scratch,
            mean: std::array::from_fn(|i| -60.0 - 30.0 * i as f32 / 31.0),
            unit: std::array::from_fn(|i| 0.001 - 0.0009 * i as f32 / 95.0),
            history: [[C::default(); SPEC_BINS]; DF_TAPS],
            ac_ext: P47AcousticExtractor::new(),
            ac_buf: [0.0; P47_ACOUSTIC_DIM],
        }
    }

    pub fn reset(&mut self) {
        self.fft.reset();
        self.analysis_mem.fill(0.0);
        self.stock_syn_mem.fill(0.0);
        self.sing_syn_mem.fill(0.0);
        self.mean = std::array::from_fn(|i| -60.0 - 30.0 * i as f32 / 31.0);
        self.unit = std::array::from_fn(|i| 0.001 - 0.0009 * i as f32 / 95.0);
        self.history.fill([C::default(); SPEC_BINS]);
        self.ac_ext.reset();
        self.ac_buf.fill(0.0);
    }

    pub fn analyze_hop(&mut self, input: &Frame) -> ([f32; ERB_BANDS], [f32; DF_BINS * 2]) {
        self.history.rotate_left(1);
        let mut buf = [0.0f32; HOP * 2];
        for i in 0..HOP {
            buf[i] = self.analysis_mem[i] * self.fft.window[i];
            buf[HOP + i] = input[i] * self.fft.window[HOP + i];
        }
        self.analysis_mem = *input;
        let mut spec = [C::default(); SPEC_BINS];
        let _ = self.fft.fft_forward.process_with_scratch(
            &mut buf,
            &mut spec,
            &mut self.analysis_scratch,
        );
        let norm = self.fft.wnorm;
        for x in &mut spec {
            *x *= norm;
        }
        self.history[DF_TAPS - 1] = spec;

        let spec_pairs: [[f32; 2]; SPEC_BINS] = std::array::from_fn(|i| [spec[i].re, spec[i].im]);
        self.ac_ext
            .extract_hop(input, &spec_pairs, &self.fft.erb, &mut self.ac_buf);

        let mut bands = [0.0f32; ERB_BANDS];
        df::compute_band_corr(&mut bands, &spec, &spec, &self.fft.erb);
        for x in &mut bands {
            *x = 10.0 * (*x + 1e-10).log10();
        }
        df::band_mean_norm_erb(&mut bands, &mut self.mean, 0.99);

        let mut feat_spec = [0.0f32; DF_BINS * 2];
        let mut cspec: [C; DF_BINS] = std::array::from_fn(|i| spec[i]);
        df::band_unit_norm(&mut cspec, &mut self.unit, 0.99);
        for i in 0..DF_BINS {
            feat_spec[i] = cspec[i].re;
            feat_spec[DF_BINS + i] = cspec[i].im;
        }
        (bands, feat_spec)
    }

    pub fn build_filtered_spec(
        &self,
        gains: &[f32; ERB_BANDS],
        weights: &[f32; DF_BINS * DF_TAPS * 2],
    ) -> [C; SPEC_BINS] {
        let mut out = self.history[DF_TAPS - 1];
        let mut offset = 0usize;
        for (&width, &gain) in self.fft.erb.iter().zip(gains) {
            for x in &mut out[offset..offset + width] {
                *x *= gain;
            }
            offset += width;
        }
        for (bin, dst) in out[..DF_BINS].iter_mut().enumerate() {
            *dst = C::default();
            for (tap, prev) in self.history.iter().enumerate() {
                let idx = 2 * (bin * DF_TAPS + tap);
                *dst += prev[bin] * C::new(weights[idx], weights[idx + 1]);
            }
        }
        out
    }

    pub fn synthesize_stock(&mut self, spec: &mut [C; SPEC_BINS], out: &mut Frame) {
        synthesize_into(
            &self.fft,
            &mut self.synthesis_scratch,
            &mut self.stock_syn_mem,
            spec,
            out,
        );
    }

    pub fn synthesize_sing(&mut self, spec: &mut [C; SPEC_BINS], out: &mut Frame) {
        synthesize_into(
            &self.fft,
            &mut self.synthesis_scratch,
            &mut self.sing_syn_mem,
            spec,
            out,
        );
    }
}

#[inline]
pub fn blend_att_limit(spec: &mut [C; SPEC_BINS], raw: &[C; SPEC_BINS], att_alpha: f32) {
    if att_alpha > 1e-6 {
        let wet = 1.0 - att_alpha;
        for (e, r) in spec.iter_mut().zip(raw) {
            *e = C::new(wet * e.re + att_alpha * r.re, wet * e.im + att_alpha * r.im);
        }
    }
}

pub fn synthesize_into(
    fft: &DFState,
    scratch: &mut [C],
    syn_mem: &mut [f32; HOP],
    spec: &mut [C; SPEC_BINS],
    out: &mut Frame,
) {
    spec[0].im = 0.0;
    spec[HOP].im = 0.0;
    let mut x = [0.0f32; HOP * 2];
    let _ = fft.fft_inverse.process_with_scratch(spec, &mut x, scratch);
    for (xi, &wi) in x.iter_mut().zip(&fft.window) {
        *xi *= wi;
    }
    for i in 0..HOP {
        out[i] = x[i] + syn_mem[i];
        syn_mem[i] = x[HOP + i];
    }
}
