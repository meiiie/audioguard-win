use anyhow::{Result, ensure};
use audio_core::{RATE, resample};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use std::path::Path;

pub fn read(path: &Path, rate: usize, max_seconds: usize) -> Result<Vec<f32>> {
    let mut reader = WavReader::open(path)?;
    let spec = reader.spec();
    let sr = spec.sample_rate as usize;
    ensure!(
        [16_000, RATE].contains(&sr) && spec.channels == 1,
        "Expected mono 16 or 48 kHz WAV"
    );
    ensure!(
        reader.duration() != 0 && reader.duration() as usize <= sr * max_seconds,
        "WAV must be 0 < duration <= {max_seconds} s"
    );
    let samples = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|v| v.map(|x| x as f32 / 32768.))
            .collect::<hound::Result<Vec<_>>>()?,
        (SampleFormat::Float, 32) => reader.samples::<f32>().collect::<hound::Result<Vec<_>>>()?,
        _ => anyhow::bail!("Use PCM16 or float32 WAV"),
    };
    ensure!(samples.iter().all(|s| s.abs() <= 1.), "Invalid PCM");
    Ok(resample(&samples, sr, rate))
}

pub fn write(path: &Path, samples: &[f32]) -> Result<()> {
    let file = std::fs::File::create_new(path)?;
    let mut writer = WavWriter::new(
        std::io::BufWriter::new(file),
        WavSpec {
            channels: 1,
            sample_rate: RATE as u32,
            bits_per_sample: 32,
            sample_format: SampleFormat::Float,
        },
    )?;
    for &x in samples {
        writer.write_sample(x)?;
    }
    writer.finalize()?;
    Ok(())
}

/// Write exact IEEE-754 float32 mono WAV at the specified sample rate (for local runs/ exports).
pub fn write_f32_at_rate(path: &Path, sample_rate: u32, samples: &[f32]) -> Result<()> {
    let file = std::fs::File::create(path)?;
    let mut writer = WavWriter::new(
        std::io::BufWriter::new(file),
        WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 32,
            sample_format: SampleFormat::Float,
        },
    )?;
    for &x in samples {
        writer.write_sample(x)?;
    }
    writer.finalize()?;
    Ok(())
}
