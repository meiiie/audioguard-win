//! Production strictly causal online decoupled speech gate (Theorem 5) paired with
//! zero-extra-decode Acoustic-Stratified Mondrian Conformal Risk Control (Theorem 3).
//!
//! During push-to-talk (F8 held), hops arrive every 10 ms (480 samples at 48 kHz) and are
//! screened causally as they arrive. Once either the raw Silero stream or the floor-guarded
//! `CausalGateGain -> DFN3 -> 0.25/0.75 mix -> Silero` stream confirms speech, gating
//! short-circuits immediately (`0.0 ms` post-release wait on speech). After a single ASR pass,
//! `ConformalPostGuard` rejects low-confidence non-speech/vocal-distractor hallucinations at
//! `< 0.5 ms` overhead and zero extra decodes.
use crate::{
    filter::{Filter, Profile},
    speech::{Provider, SR, Speech, VadGate},
};
use anyhow::{Result, ensure};
use audio_core::{
    CausalGateGain, Downsampler48To16, HOP, RATE,
    conformal::{ConformalPostGuard, GuardVerdict, format_dictation_text},
    pcm, resample,
};
use std::path::Path;

#[derive(Debug, Clone, Copy, Default)]
pub struct GateOutcome {
    pub admitted: bool,
    pub raw_admitted: bool,
    pub causal_rescued: bool,
    pub dfn3_hops: usize,
}

#[derive(Debug, Clone)]
pub struct SmartDecodeOutcome {
    pub text: String,
    pub raw_text: String,
    pub gate: GateOutcome,
    pub verdict: Option<GuardVerdict>,
    pub blocked_hallucination: bool,
}

pub struct StreamingCausalGate {
    filter: Filter,
    raw_vad: VadGate,
    cond_vad: VadGate,
    cg: CausalGateGain,
    raw_ds: Downsampler48To16,
    cond_ds: Downsampler48To16,
    dry_ring: [[f32; HOP]; 4],
    valid_ring: [usize; 4],
    raw_buf: [f32; 512],
    raw_len: usize,
    cond_buf: [f32; 512],
    cond_len: usize,
    delay_hops: usize,
    step: usize,
    ever_active: bool,
    raw_admitted: bool,
    cond_admitted: bool,
    dfn3_hops: usize,
}

fn resolve_gate_filter(assets: &Path) -> (&Path, Profile) {
    // Prefer full DFN3 (`assets/dfn3`) when present; fall back seamlessly to DFN3-LL
    // (`assets/ll` or sibling `../ll`) so standalone end-user installs work out of the box.
    if assets.join("dfn3").join("enc.onnx").is_file() {
        (assets, Profile::Dfn3)
    } else if assets.join("ll").join("enc.onnx").is_file() {
        (assets, Profile::Ll)
    } else if let Some(parent) = assets.parent()
        && parent.join("ll").join("enc.onnx").is_file()
    {
        (parent, Profile::Ll)
    } else {
        (assets, Profile::Dfn3)
    }
}

impl StreamingCausalGate {
    pub fn load(assets: &Path) -> Result<Self> {
        let (filter_root, profile) = resolve_gate_filter(assets);
        let mut filter = Filter::load(filter_root, profile)?;
        let delay_hops = filter.delay() / HOP;
        ensure!(delay_hops < 4, "Filter delay exceeds stack ring");
        // Warm up tract-pulse graphs once outside interactive latency.
        filter.process(&[0.0; HOP])?;
        filter.reset()?;
        let raw_vad = VadGate::load(assets, 0.5)?;
        let cond_vad = VadGate::load(assets, 0.5)?;
        Ok(Self {
            filter,
            raw_vad,
            cond_vad,
            cg: CausalGateGain::new(),
            raw_ds: Downsampler48To16::new(),
            cond_ds: Downsampler48To16::new(),
            dry_ring: [[0.0; HOP]; 4],
            valid_ring: [0; 4],
            raw_buf: [0.0; 512],
            raw_len: 0,
            cond_buf: [0.0; 512],
            cond_len: 0,
            delay_hops,
            step: 0,
            ever_active: false,
            raw_admitted: false,
            cond_admitted: false,
            dfn3_hops: 0,
        })
    }

    pub fn reset(&mut self) -> Result<()> {
        self.filter.reset()?;
        self.raw_vad.reset();
        self.cond_vad.reset();
        self.cg.reset();
        self.raw_ds.reset();
        self.cond_ds.reset();
        self.dry_ring = [[0.0; HOP]; 4];
        self.valid_ring = [0; 4];
        self.raw_len = 0;
        self.cond_len = 0;
        self.step = 0;
        self.ever_active = false;
        self.raw_admitted = false;
        self.cond_admitted = false;
        self.dfn3_hops = 0;
        Ok(())
    }

    pub fn admitted(&self) -> bool {
        self.raw_admitted || self.cond_admitted
    }

    fn feed_raw_sample(&mut self, s: f32) -> bool {
        self.raw_buf[self.raw_len] = s;
        self.raw_len += 1;
        if self.raw_len == 512 {
            self.raw_vad.accept_window(&self.raw_buf);
            self.raw_len = 0;
            if self.raw_vad.detected_or_queued() {
                self.raw_admitted = true;
                return true;
            }
        }
        false
    }

    fn feed_cond_sample(&mut self, s: f32) -> bool {
        self.cond_buf[self.cond_len] = s;
        self.cond_len += 1;
        if self.cond_len == 512 {
            self.cond_vad.accept_window(&self.cond_buf);
            self.cond_len = 0;
            if self.cond_vad.detected_or_queued() {
                self.cond_admitted = true;
                return true;
            }
        }
        false
    }

    /// Process one causal 48 kHz hop (`<= 480` samples) as it arrives.
    /// Short-circuits in 0 ops once speech is already confirmed.
    pub fn push_hop(&mut self, hop: &[f32]) -> Result<bool> {
        ensure!(hop.len() <= HOP, "Hop exceeds {HOP} samples");
        if self.admitted() || hop.is_empty() {
            return Ok(self.admitted());
        }
        for &x in hop {
            if let Some(s) = self.raw_ds.push(pcm(x))
                && self.feed_raw_sample(s)
            {
                return Ok(true);
            }
        }
        let mut frame = [0.0f32; HOP];
        if let Some(gain) = self.cg.next_gain(hop) {
            self.ever_active = true;
            for (dst, &src) in frame[..hop.len()].iter_mut().zip(hop) {
                *dst = pcm(src * gain);
            }
        }
        let slot = self.step % 4;
        self.dry_ring[slot] = frame;
        self.valid_ring[slot] = hop.len();
        if self.ever_active {
            let wet = self.filter.process(&frame)?;
            self.dfn3_hops += 1;
            if self.step >= self.delay_hops {
                let out_slot = (self.step - self.delay_hops) % 4;
                let valid = self.valid_ring[out_slot];
                let dry = self.dry_ring[out_slot];
                for i in 0..valid {
                    let mixed = 0.25 * dry[i] + 0.75 * wet[i];
                    if let Some(s) = self.cond_ds.push(mixed)
                        && self.feed_cond_sample(s)
                    {
                        self.step += 1;
                        return Ok(true);
                    }
                }
            }
        }
        self.step += 1;
        Ok(self.admitted())
    }

    /// Finalize the causal gate on key release (`0.0 ms` when speech already fired during hold).
    pub fn finish(&mut self) -> Result<GateOutcome> {
        if !self.admitted() {
            let mut raw_rem = [0.0f32; 32];
            let mut raw_n = 0usize;
            self.raw_ds.finish(|s| {
                raw_rem[raw_n] = s;
                raw_n += 1;
            });
            for &s in &raw_rem[..raw_n] {
                if self.feed_raw_sample(s) {
                    break;
                }
            }
            if !self.raw_admitted && self.raw_len > 0 {
                self.raw_buf[self.raw_len..512].fill(0.0);
                self.raw_vad.accept_window(&self.raw_buf);
                self.raw_len = 0;
                if self.raw_vad.detected_or_queued() {
                    self.raw_admitted = true;
                }
            }
            if !self.raw_admitted {
                self.raw_vad.flush();
                if self.raw_vad.detected_or_queued() {
                    self.raw_admitted = true;
                }
            }
        }
        if !self.admitted() && self.ever_active {
            let zero = [0.0f32; HOP];
            for _ in 0..self.delay_hops {
                let slot = self.step % 4;
                self.dry_ring[slot] = zero;
                self.valid_ring[slot] = 0;
                let wet = self.filter.process(&zero)?;
                self.dfn3_hops += 1;
                if self.step >= self.delay_hops {
                    let out_slot = (self.step - self.delay_hops) % 4;
                    let valid = self.valid_ring[out_slot];
                    let dry = self.dry_ring[out_slot];
                    for i in 0..valid {
                        let mixed = 0.25 * dry[i] + 0.75 * wet[i];
                        if let Some(s) = self.cond_ds.push(mixed)
                            && self.feed_cond_sample(s)
                        {
                            break;
                        }
                    }
                }
                self.step += 1;
                if self.cond_admitted {
                    break;
                }
            }
            if !self.cond_admitted {
                let mut cond_rem = [0.0f32; 32];
                let mut cond_n = 0usize;
                self.cond_ds.finish(|s| {
                    cond_rem[cond_n] = s;
                    cond_n += 1;
                });
                for &s in &cond_rem[..cond_n] {
                    if self.feed_cond_sample(s) {
                        break;
                    }
                }
            }
            if !self.cond_admitted && self.cond_len > 0 {
                self.cond_buf[self.cond_len..512].fill(0.0);
                self.cond_vad.accept_window(&self.cond_buf);
                self.cond_len = 0;
                if self.cond_vad.detected_or_queued() {
                    self.cond_admitted = true;
                }
            }
            if !self.cond_admitted {
                self.cond_vad.flush();
                if self.cond_vad.detected_or_queued() {
                    self.cond_admitted = true;
                }
            }
        }
        Ok(GateOutcome {
            admitted: self.admitted(),
            raw_admitted: self.raw_admitted,
            causal_rescued: !self.raw_admitted && self.cond_admitted,
            dfn3_hops: self.dfn3_hops,
        })
    }

    /// Convenience offline runner for WAV benchmarking (bit-identical to live hop streaming).
    pub fn evaluate_clip(&mut self, input_48k: &[f32]) -> Result<GateOutcome> {
        self.reset()?;
        for chunk in input_48k.chunks(HOP) {
            if self.push_hop(chunk)? {
                break;
            }
        }
        self.finish()
    }
}

/// Complete single-pass smart decoding after `StreamingCausalGate` has finished:
/// decodes the original uncorrupted 16 kHz audio once, applies calibrated `AM-CRC` + optional
/// `Online-ACI` threshold floor on `Zipformer-Vi` (`0` extra decodes, `< 0.5 ms`), and formats
/// ALL-CAPS vocabularies into natural sentence case while leaving mixed-case models untouched.
pub fn decode_with_conformal_guard(
    speech: &Speech,
    provider: Provider,
    input_48k: &[f32],
    gate: GateOutcome,
    aci_tau_floor: Option<f64>,
) -> Result<SmartDecodeOutcome> {
    if !gate.admitted || input_48k.is_empty() {
        return Ok(SmartDecodeOutcome {
            text: String::new(),
            raw_text: String::new(),
            gate,
            verdict: None,
            blocked_hallucination: false,
        });
    }
    let samples_16k = resample(input_48k, RATE, SR);
    let detail = speech.recognize_detail(&samples_16k)?;
    if detail.text.is_empty() {
        return Ok(SmartDecodeOutcome {
            text: String::new(),
            raw_text: String::new(),
            gate,
            verdict: None,
            blocked_hallucination: false,
        });
    }
    let formatted = format_dictation_text(&detail.text);
    if matches!(provider, Provider::ZipformerVi | Provider::NghiAsr) {
        let guard = ConformalPostGuard::zipformer_vi();
        let mut verdict = guard.verify(&samples_16k, &detail.text, detail.mean_log_prob);
        if let Some(floor) = aci_tau_floor.filter(|v| v.is_finite())
            && floor > verdict.threshold
        {
            verdict.threshold = floor;
            verdict.accepted = verdict.score > verdict.threshold;
        }
        if !verdict.accepted {
            return Ok(SmartDecodeOutcome {
                text: String::new(),
                raw_text: formatted,
                gate,
                verdict: Some(verdict),
                blocked_hallucination: true,
            });
        }
        return Ok(SmartDecodeOutcome {
            text: formatted.clone(),
            raw_text: formatted,
            gate,
            verdict: Some(verdict),
            blocked_hallucination: false,
        });
    }
    Ok(SmartDecodeOutcome {
        text: formatted.clone(),
        raw_text: formatted,
        gate,
        verdict: None,
        blocked_hallucination: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn resolve_gate_filter_prefers_dfn3_and_falls_back_to_sibling_ll() {
        let tmp = std::env::temp_dir().join(format!("ag_sg_resolve_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let assets = tmp.join("assets");
        let sibling_ll = tmp.join("ll");
        fs::create_dir_all(&assets).unwrap();
        fs::create_dir_all(&sibling_ll).unwrap();
        fs::write(sibling_ll.join("enc.onnx"), b"stub").unwrap();

        let (root, prof) = resolve_gate_filter(&assets);
        assert_eq!(root, tmp.as_path());
        assert!(matches!(prof, Profile::Ll));

        let nested_ll = assets.join("ll");
        fs::create_dir_all(&nested_ll).unwrap();
        fs::write(nested_ll.join("enc.onnx"), b"stub").unwrap();
        let (root2, prof2) = resolve_gate_filter(&assets);
        assert_eq!(root2, assets.as_path());
        assert!(matches!(prof2, Profile::Ll));

        let dfn3 = assets.join("dfn3");
        fs::create_dir_all(&dfn3).unwrap();
        fs::write(dfn3.join("enc.onnx"), b"stub").unwrap();
        let (root3, prof3) = resolve_gate_filter(&assets);
        assert_eq!(root3, assets.as_path());
        assert!(matches!(prof3, Profile::Dfn3));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    #[ignore = "requires verified ONNX assets"]
    fn load_falls_back_to_sibling_ll_without_dfn3_folder() {
        let src_ll = Path::new("assets/ll");
        let src_vad = Path::new("assets/stt/silero_vad.onnx");
        if !src_ll.join("enc.onnx").is_file() || !src_vad.is_file() {
            return;
        }
        let tmp = std::env::temp_dir().join(format!("ag_sg_fallback_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let assets = tmp.join("assets");
        let ll_dir = tmp.join("ll");
        let stt_dir = assets.join("stt");
        fs::create_dir_all(&ll_dir).unwrap();
        fs::create_dir_all(&stt_dir).unwrap();
        for f in ["enc.onnx", "erb_dec.onnx", "df_dec.onnx"] {
            fs::copy(src_ll.join(f), ll_dir.join(f)).unwrap();
        }
        fs::copy(src_vad, stt_dir.join("silero_vad.onnx")).unwrap();

        let gate = StreamingCausalGate::load(&assets);
        let _ = fs::remove_dir_all(&tmp);
        assert!(
            gate.is_ok(),
            "StreamingCausalGate must fall back to sibling ../ll when assets/dfn3 is absent: {:?}",
            gate.err()
        );
    }
}
