//! WASAPI loopback measurement. QPC timestamps identify sample time,
//! independent of when each thread happened to be scheduled.
use crate::{audio, eval};
use anyhow::{Result, ensure};
use audio_core::RATE;
use serde_json::{Value, json};
use wasapi::{AudioClient, Direction, SampleType, StreamMode};

const STRIDE: usize = 6;
const FS: usize = RATE / STRIDE;
const WINDOW: usize = FS / 2;
const MAX_LAG: usize = FS * 400 / 1000;

struct Tap {
    pcm: Vec<f32>,
    stamps: Vec<(usize, u64)>,
    gaps: usize,
    bad: usize,
}

enum Endpoint<'a> {
    Mic(Option<&'a str>, bool),
    PlaybackLoopback,
    Output,
}

impl Endpoint<'_> {
    fn open(self) -> Result<(AudioClient, usize)> {
        use Direction::{Capture, Render};
        match self {
            Self::Mic(pattern, fast) => {
                let device = audio::device(Capture, pattern)?;
                ensure!(
                    !device
                        .get_friendlyname()?
                        .to_lowercase()
                        .contains("cable output"),
                    "Choose a physical mic"
                );
                audio::open(device, Capture, fast)
            }
            Self::Output => {
                let device = audio::device(Capture, Some("CABLE Output (VB-Audio Virtual Cable)"))?;
                audio::open(device, Capture, false)
            }
            Self::PlaybackLoopback => {
                let device = audio::device(Render, Some("CABLE Input (VB-Audio Virtual Cable)"))?;
                let mut client = device.get_iaudioclient()?;
                let fmt = client.get_mixformat()?;
                let channels = fmt.get_nchannels() as usize;
                ensure!(
                    fmt.get_samplespersec() == RATE as u32
                        && fmt.get_bitspersample() == 32
                        && fmt.get_subformat()? == SampleType::Float
                        && (1..=16).contains(&channels),
                    "Use a 48 kHz float mix on CABLE Input for this probe"
                );
                // Capture on a render endpoint asks WASAPI for its shared-mode loopback.
                client.initialize_client(
                    &fmt,
                    Capture,
                    StreamMode::EventsShared {
                        autoconvert: false,
                        buffer_duration_hns: 0,
                    },
                    None,
                )?;
                Ok((client, channels))
            }
        }
    }
}

fn tap(endpoint: Endpoint<'_>, seconds: usize) -> Result<Tap> {
    let _com = audio::Com::init()?;
    let _priority = audio::Priority::audio();
    let (client, ch) = endpoint.open()?;
    let event = client.set_get_eventhandle()?;
    let reader = client.get_audiocaptureclient()?;
    let mut buf = audio::buffer(&client, ch)?;
    let mut tap = Tap {
        pcm: Vec::with_capacity(seconds * RATE),
        stamps: Vec::with_capacity(seconds * 2000),
        gaps: 0,
        bad: 0,
    };
    client.start_stream()?;
    while tap.pcm.len() < seconds * RATE {
        event.wait_for_event(1500)?;
        while reader.get_next_packet_size()?.unwrap_or(0) > 0 {
            let (n, info) = reader.read_from_device(&mut buf)?;
            if n == 0 {
                break;
            }
            if !tap.stamps.is_empty() && info.flags.data_discontinuity {
                tap.gaps += 1;
            }
            if info.flags.timestamp_error || info.timestamp == 0 {
                tap.bad += 1;
            }
            ensure!(
                tap.stamps.len() < tap.stamps.capacity(),
                "Abnormal WASAPI packet count"
            );
            tap.stamps.push((tap.pcm.len(), info.timestamp));
            for sample in buf[..n as usize * 4 * ch].chunks_exact(4 * ch) {
                let v = sample
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .sum::<f32>()
                    / ch as f32;
                tap.pcm.push(v);
                if tap.pcm.len() == seconds * RATE {
                    break;
                }
            }
            if tap.pcm.len() == seconds * RATE {
                break;
            }
        }
    }
    client.stop_stream()?;
    Ok(tap)
}

impl Tap {
    fn timestamp(&self, index: usize) -> f64 {
        let i = self.stamps.partition_point(|&(sample, _)| sample <= index) - 1;
        let (offset, t) = self.stamps[i];
        t as f64 / 10000. + (index - offset) as f64 * 1000. / RATE as f64
    }

    fn features(&self) -> Vec<f32> {
        // Identical short averaging and differencing to suppress DC and fan hum.
        let mut prev = 0.;
        self.pcm
            .chunks_exact(STRIDE)
            .map(|chunk| {
                let x = chunk.iter().sum::<f32>() / STRIDE as f32;
                let y = x - prev;
                prev = x;
                y
            })
            .collect()
    }
}

fn correlate(x: &[f32], candidates: &[f32]) -> (usize, f64, f64) {
    let energy = |v: &[f32]| v.iter().map(|&a| f64::from(a).powi(2)).sum::<f64>();
    let ex = energy(x);
    let mut ey = energy(&candidates[..x.len()]);
    let mut values = Vec::with_capacity(candidates.len() - x.len() + 1);
    for (lag, segment) in candidates.windows(x.len()).enumerate() {
        if lag > 0 {
            ey += f64::from(segment[x.len() - 1]).powi(2) - f64::from(candidates[lag - 1]).powi(2);
        }
        let dot = x
            .iter()
            .zip(segment)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum::<f64>();
        values.push(if ex < 1e-12 || ey < 1e-12 {
            0.
        } else {
            dot / (ex * ey).sqrt()
        });
    }
    let (lag, &r) = values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let other = values
        .iter()
        .enumerate()
        .filter(|(i, _)| lag.abs_diff(*i) > FS / 200)
        .map(|(_, v)| *v)
        .fold(0., f64::max);
    (lag, r, r - other)
}

pub fn observe(input: Option<&str>, seconds: usize, fast: bool, cable_only: bool) -> Result<Value> {
    let (mic, cable) = std::thread::scope(|s| -> Result<_> {
        let output = s.spawn(|| tap(Endpoint::Output, seconds));
        let source = if cable_only {
            Endpoint::PlaybackLoopback
        } else {
            Endpoint::Mic(input, fast)
        };
        let mic = tap(source, seconds)?;
        Ok((mic, output.join().expect("Cable tap panicked")?))
    })?;
    measure(&mic, &cable, cable_only, false)
}

fn measure(mic: &Tap, cable: &Tap, cable_only: bool, generated: bool) -> Result<Value> {
    let x = mic.features();
    let y = cable.features();
    let start_delta = cable.timestamp(0) - mic.timestamp(0);
    ensure!(start_delta.abs() < 500., "Endpoints opened too far apart");
    let mut evidence = Vec::new();
    let mut accepted = Vec::new();
    for i in (FS..x.len() - WINDOW).step_by(WINDOW) {
        let j = (i as isize - (start_delta * FS as f64 / 1000.).round() as isize) as usize;
        if j + WINDOW + MAX_LAG > y.len() {
            break;
        }
        let (lag, r, gap) = correlate(&x[i..i + WINDOW], &y[j..j + WINDOW + MAX_LAG]);
        // Synthetic samples use the actual write-call time for their entire packet.
        let source_ms = if generated {
            let packet = mic
                .stamps
                .partition_point(|&(start, _)| start <= i * STRIDE)
                - 1;
            mic.stamps[packet].1 as f64 / 10000.
        } else {
            mic.timestamp(i * STRIDE)
        };
        let delay = cable.timestamp((j + lag) * STRIDE) - source_ms;
        let ok = mic.bad + cable.bad + mic.gaps + cable.gaps == 0
            && r >= 0.25
            && gap >= 0.04
            && (0.0..400.).contains(&delay);
        if ok {
            accepted.push(delay);
        }
        evidence.push(
            json!({"offset_s":i as f64/FS as f64,"r":r,"gap":gap,"delay_ms":delay,"accepted":ok}),
        );
    }
    let summary = if accepted.len() >= 3 {
        eval::stats(&accepted)
    } else {
        Value::Null
    };
    Ok(
        json!({"cable_only":cable_only,"method":"WASAPI QPC / normalized cross-correlation, 8 kHz, 500 ms windows",
        "delay_ms":summary,"windows":evidence,"gaps":[mic.gaps,cable.gaps],"bad_timestamps":[mic.bad,cable.bad]}),
    )
}

const SEED: u32 = 180012;
fn signal(len: usize) -> Vec<f32> {
    let mut state = SEED;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            if state >> 31 == 0 { -0.001 } else { 0.001 }
        })
        .collect()
}

pub struct Qpc(u64);
impl Qpc {
    pub fn new() -> Result<Self> {
        let mut frequency = 0;
        // SAFETY: the frequency is written to a valid local i64.
        let ok = unsafe {
            windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut frequency)
        };
        ensure!(ok != 0 && frequency > 0, "QPC unavailable");
        Ok(Self(frequency as u64))
    }
    pub fn now(&self) -> Result<u64> {
        let mut ticks = 0;
        // SAFETY: ticks points to a live, aligned i64 for the duration of the call.
        let valid =
            unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut ticks) };
        ensure!(valid != 0 && ticks > 0, "Missing QPC measurement");
        Ok((ticks as u128 * 10_000_000 / u128::from(self.0)) as u64)
    }
}

fn transmit(seconds: usize, fast: bool) -> Result<Tap> {
    let _com = audio::Com::init()?;
    let _priority = audio::Priority::audio();
    let d = audio::device(
        Direction::Render,
        Some("CABLE Input (VB-Audio Virtual Cable)"),
    )?;
    ensure!(
        d.get_friendlyname()? == "CABLE Input (VB-Audio Virtual Cable)",
        "A standard virtual cable is required"
    );
    let (c, ch) = audio::open(d, Direction::Render, fast)?;
    let mut buffer = audio::buffer(&c, ch)?;
    let event = c.set_get_eventhandle()?;
    let writer = c.get_audiorenderclient()?;
    let clock = Qpc::new()?;
    let mut reference = Tap {
        pcm: signal(RATE * seconds),
        stamps: Vec::with_capacity(seconds * 2000),
        gaps: 0,
        bad: 0,
    };
    let mut pos = 0;
    c.start_stream()?;
    while pos < reference.pcm.len() {
        event.wait_for_event(1500)?;
        let count = (c.get_available_space_in_frames()? as usize).min(reference.pcm.len() - pos);
        if count == 0 {
            continue;
        }
        let bytes = &mut buffer[..count * ch * 4];
        for (&x, frame) in reference.pcm[pos..pos + count]
            .iter()
            .zip(bytes.chunks_exact_mut(ch * 4))
        {
            for slot in frame.chunks_exact_mut(4) {
                slot.copy_from_slice(&x.to_le_bytes())
            }
        }
        ensure!(
            reference.stamps.len() < reference.stamps.capacity(),
            "Too many packets"
        );
        let stamp = clock.now()?;
        writer.write_to_device(bytes, None)?;
        reference.stamps.push((pos, stamp));
        pos += count;
    }
    c.stop_stream()?;
    Ok(reference)
}

/// Evaluate a known reference without opening a physical mic or speaker.
pub fn probe(fast: bool) -> Result<Value> {
    const SECONDS: usize = 7;
    let (reference, cable) = std::thread::scope(|s| -> Result<_> {
        let capture = s.spawn(|| tap(Endpoint::Output, SECONDS));
        let sent = transmit(SECONDS, fast)?;
        Ok((sent, capture.join().expect("Cable capture panicked")?))
    })?;
    let mut data = measure(&reference, &cable, true, true)?;
    data["probe"] = json!({"seed":SEED,"level_dbfs":-60,"fast_render":fast,"seconds":SECONDS,
        "start":"QPC before WASAPI write containing the window's first sample","end":"CABLE Output sample QPC"});
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn probe_maps_packet_timestamps_and_rejects_gaps() {
        let mut tap = Tap {
            pcm: signal(4 * RATE),
            stamps: vec![(0, 10_000_000)],
            bad: 0,
            gaps: 0,
        };
        let reference = Tap {
            pcm: tap.pcm.clone(),
            stamps: (0..400)
                .map(|i| (i * 480, 9_300_000 + (i as u64) * 100_000))
                .collect(),
            bad: 0,
            gaps: 0,
        };
        // Validate per-packet clock mapping without physical endpoints.
        assert_eq!(tap.timestamp(2 * RATE) - reference.timestamp(2 * RATE), 70.);
        tap.pcm.truncate(3 * RATE);
        let measured = measure(&reference, &tap, true, true).unwrap();
        assert_eq!(measured["delay_ms"]["p50"], 70.);
        assert_eq!(measured["delay_ms"]["n"], 3);
        tap.gaps = 1;
        assert!(measure(&reference, &tap, true, true).unwrap()["delay_ms"].is_null());
    }

    #[test]
    fn known_delay_attenuation_and_silence() {
        let mut seed = 1234u32;
        let x: Vec<f32> = (0..WINDOW)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as i32 as f32 / i32::MAX as f32
            })
            .collect();
        let mut y = vec![0.; WINDOW + 600];
        assert_eq!(correlate(&x, &y).1, 0.);
        for (a, b) in y[405..].iter_mut().zip(&x) {
            *a = *b * 0.1;
        }
        let (lag, r, gap) = correlate(&x, &y);
        assert_eq!(lag, 405);
        assert!(r > 0.999 && gap > 0.8);
    }
}
