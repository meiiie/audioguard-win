//! Event-driven WASAPI. No disk I/O, logging, lock acquisition or heap growth in
//! the packet loops. All inference runs on a separate thread.
use anyhow::{Context, Result, bail, ensure};
use audio_core::{Frame, Framer, HOP, RATE};
use rtrb::{Consumer, Producer};
use serde_json::{Value, json};
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};
use wasapi::*;

pub struct Priority(windows_sys::Win32::Foundation::HANDLE);
impl Priority {
    pub fn audio() -> Self {
        // SAFETY: valid task name and a writable task index for this thread.
        Self(unsafe {
            windows_sys::Win32::System::Threading::AvSetMmThreadCharacteristicsW(
                windows_sys::core::w!("Audio"),
                &mut 0,
            )
        })
    }
}
impl Drop for Priority {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: handle was acquired once on this thread and is not Send.
            unsafe {
                windows_sys::Win32::System::Threading::AvRevertMmThreadCharacteristics(self.0);
            }
        }
    }
}
pub struct Com(std::marker::PhantomData<*mut ()>);
impl Com {
    pub fn init() -> Result<Self> {
        initialize_mta().ok()?;
        Ok(Self(std::marker::PhantomData))
    }
}
impl Drop for Com {
    fn drop(&mut self) {
        // SAFETY: balance one successful initialize_mta on the same thread.
        unsafe { windows_sys::Win32::System::Com::CoUninitialize() }
    }
}

pub fn devices() -> Result<Value> {
    let _com = Com::init()?;
    let en = DeviceEnumerator::new()?;
    let mut info = Vec::new();
    for dir in [Direction::Capture, Direction::Render] {
        let list = en.get_device_collection(dir)?;
        let default = en.get_default_device(dir).and_then(|d| d.get_id()).ok();
        for i in 0..list.get_nbr_devices()? {
            let d = list.get_device_at_index(i)?;
            let mut row = json!({"kind":format!("{dir:?}"),"name":d.get_friendlyname()?,"default":Some(d.get_id()?)==default});
            if let Ok(c) = d.get_iaudioclient()
                && let Ok(fmt) = c.get_mixformat()
            {
                row["rate"] = json!(fmt.get_samplespersec());
                row["channels"] = json!(fmt.get_nchannels());
                if let Ok(period) = c.get_shared_mode_engine_period(&fmt) {
                    row["min_frames"] = json!(period.min);
                    row["default_frames"] = json!(period.default);
                    row["granularity"] = json!(period.fundamental);
                }
            }
            info.push(row);
        }
    }
    Ok(json!(info))
}

pub(crate) fn device(dir: Direction, pattern: Option<&str>) -> Result<Device> {
    let en = DeviceEnumerator::new()?;
    let Some(pattern) = pattern else {
        return Ok(en.get_default_device(dir)?);
    };
    ensure!(!pattern.trim().is_empty(), "Empty device selector");
    let list = en.get_device_collection(dir)?;
    let mut selected = None;
    for i in 0..list.get_nbr_devices()? {
        let dev = list.get_device_at_index(i)?;
        if dev
            .get_friendlyname()?
            .to_lowercase()
            .contains(&pattern.to_lowercase())
        {
            ensure!(selected.is_none(), "Ambiguous {dir:?} selector: {pattern}");
            selected = Some(dev);
        }
    }
    selected
        .with_context(|| format!("No {dir:?} device matches '{pattern}'. Run audioguard devices"))
}

pub(crate) fn open(dev: Device, dir: Direction, fast: bool) -> Result<(AudioClient, usize)> {
    let mut c = dev.get_iaudioclient()?;
    let fmt = c.get_mixformat()?;
    let channels = fmt.get_nchannels() as usize;
    if fmt.get_samplespersec() == RATE as u32
        && fmt.get_bitspersample() == 32
        && fmt.get_subformat()? == SampleType::Float
        && (1..=16).contains(&channels)
        && let Ok(period) = c.get_shared_mode_engine_period(&fmt)
        && c.initialize_shared_audio_stream(
            &fmt,
            TimingMode::Events,
            if fast { period.min } else { period.default },
        )
        .is_ok()
    {
        return Ok((c, channels));
    }
    let mut c = dev.get_iaudioclient()?;
    let mono = WaveFormat::new(32, 32, SampleType::Float, RATE, 1, None);
    c.initialize_client(
        &mono,
        dir,
        StreamMode::EventsShared {
            autoconvert: true,
            buffer_duration_hns: 0,
        },
        None,
    )?;
    Ok((c, 1))
}

pub(crate) fn buffer(c: &AudioClient, channels: usize) -> Result<Vec<u8>> {
    let frames = c.get_buffer_size()? as usize;
    ensure!(
        (1..=RATE).contains(&frames),
        "WASAPI buffer size out of range"
    );
    Ok(vec![0; frames * channels * 4])
}

#[derive(Clone, Copy)]
pub struct Packet {
    pub samples: Frame,
    pub sequence: u64,
    pub ready: Instant,
    /// Timestamp at the designated offset within this *input* hop, in 100 ns.
    pub origin: Option<u64>,
}

#[derive(Default)]
struct HopClock {
    position: usize,
    stamp: Option<u64>,
    invalid: bool,
}

impl HopClock {
    fn advance(&mut self, offset: usize, packet_index: usize, stamp: u64, invalid: bool) {
        if self.position == offset {
            self.stamp = stamp.checked_add((packet_index as u64 * 10_000_000) / RATE as u64);
        }
        self.invalid |= invalid || stamp == 0;
        self.position += 1;
    }

    fn finish(&mut self) -> Option<u64> {
        debug_assert_eq!(self.position, HOP);
        let done = std::mem::take(self);
        if done.invalid { None } else { done.stamp }
    }
}

#[derive(Default, Debug, serde::Serialize)]
struct PacketClock {
    packets: u64,
    samples: u64,
    silent_samples: u64,
    forward_samples: u64,
    backward_samples: u64,
    largest_packet: u32,
    timestamp_regressions: u64,
    #[serde(skip)]
    previous: Option<(u64, u64)>,
}

impl PacketClock {
    fn observe(&mut self, count: u32, info: BufferInfo) {
        if let Some((next, stamp)) = self.previous {
            self.forward_samples += info.index.saturating_sub(next);
            self.backward_samples += next.saturating_sub(info.index);
            self.timestamp_regressions += u64::from(info.timestamp <= stamp);
        }
        self.previous = Some((info.index.saturating_add(u64::from(count)), info.timestamp));
        self.packets += 1;
        self.samples += u64::from(count);
        self.silent_samples += u64::from(info.flags.silent) * u64::from(count);
        self.largest_packet = self.largest_packet.max(count);
    }
}

#[derive(Default, Debug, serde::Serialize)]
pub struct CaptureStats {
    frames: u64,
    overruns: u64,
    discontinuities: u64,
    bad_timestamps: u64,
    clock: PacketClock,
    pub device: String,
    pub buffer_frames: usize,
}

pub fn capture(
    input: Option<&str>,
    mut tx: Producer<Packet>,
    wake: std::thread::Thread,
    stop: &AtomicBool,
    fast: bool,
    origin_offset: usize,
) -> Result<CaptureStats> {
    let _priority = Priority::audio();
    let _com = Com::init()?;
    let d = device(Direction::Capture, input)?;
    let name = d.get_friendlyname()?;
    ensure!(
        !name.to_lowercase().contains("cable output"),
        "Select a physical mic via --input to prevent feedback"
    );
    let (c, ch) = open(d, Direction::Capture, fast)?;
    let evt = c.set_get_eventhandle()?;
    let reader = c.get_audiocaptureclient()?;
    let mut data = buffer(&c, ch)?;
    let mut stats = CaptureStats {
        device: name,
        buffer_frames: data.len() / (4 * ch),
        ..Default::default()
    };
    let mut framer = Framer::default();
    let mut timing = HopClock::default();
    c.start_stream()?;
    while !stop.load(Ordering::Relaxed) {
        evt.wait_for_event(1500)?;
        while reader.get_next_packet_size()?.unwrap_or(0) > 0 {
            let (count, info) = reader.read_from_device(&mut data)?;
            if count == 0 {
                break;
            }
            if info.flags.data_discontinuity && stats.clock.packets > 0 {
                stats.discontinuities += 1;
            }
            stats.clock.observe(count, info);
            stats.bad_timestamps += u64::from(info.flags.timestamp_error || info.timestamp == 0);
            let invalid = info.flags.timestamp_error || info.flags.data_discontinuity;
            for (index, frame) in data[..count as usize * 4 * ch]
                .chunks_exact(ch * 4)
                .enumerate()
            {
                timing.advance(origin_offset, index, info.timestamp, invalid);
                let x = if info.flags.silent {
                    0.
                } else {
                    frame
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                        .sum::<f32>()
                        / ch as f32
                };
                if let Some(samples) = framer.push(x) {
                    stats.frames += 1;
                    if tx
                        .push(Packet {
                            samples: *samples,
                            sequence: stats.frames,
                            ready: Instant::now(),
                            origin: timing.finish(),
                        })
                        .is_err()
                    {
                        stats.overruns += 1;
                    } else {
                        wake.unpark();
                    }
                }
            }
        }
    }
    c.stop_stream()?;
    Ok(stats)
}

/// Capture system playback audio via WASAPI shared-mode loopback (`AUDCLNT_STREAMFLAGS_LOOPBACK`)
/// for acoustic echo cancellation. Never requires admin privileges, never allocates or locks in
/// the packet loop, and tolerates silent/idle render periods gracefully.
pub fn capture_loopback(
    speaker: Option<&str>,
    mut tx: Producer<Frame>,
    stop: &AtomicBool,
) -> Result<CaptureStats> {
    let _priority = Priority::audio();
    let _com = Com::init()?;
    let d = device(Direction::Render, speaker)?;
    let name = d.get_friendlyname()?;
    let mut c = d.get_iaudioclient()?;
    let fmt = c.get_mixformat()?;
    let ch = if fmt.get_samplespersec() == RATE as u32
        && fmt.get_bitspersample() == 32
        && fmt.get_subformat()? == SampleType::Float
        && (1..=16).contains(&(fmt.get_nchannels() as usize))
        && c.initialize_client(
            &fmt,
            Direction::Capture,
            StreamMode::EventsShared {
                autoconvert: false,
                buffer_duration_hns: 0,
            },
            None,
        )
        .is_ok()
    {
        fmt.get_nchannels() as usize
    } else {
        c = d.get_iaudioclient()?;
        let mono = WaveFormat::new(32, 32, SampleType::Float, RATE, 1, None);
        c.initialize_client(
            &mono,
            Direction::Capture,
            StreamMode::EventsShared {
                autoconvert: true,
                buffer_duration_hns: 0,
            },
            None,
        )?;
        1
    };
    let evt = c.set_get_eventhandle()?;
    let reader = c.get_audiocaptureclient()?;
    let mut data = buffer(&c, ch)?;
    let mut stats = CaptureStats {
        device: name,
        buffer_frames: data.len() / (4 * ch),
        ..Default::default()
    };
    let mut framer = Framer::default();
    c.start_stream()?;
    while !stop.load(Ordering::Relaxed) {
        match evt.wait_for_event(50) {
            Ok(()) => {}
            Err(WasapiError::EventTimeout) => continue,
            Err(e) => return Err(e.into()),
        }
        while reader.get_next_packet_size()?.unwrap_or(0) > 0 {
            let (count, info) = reader.read_from_device(&mut data)?;
            if count == 0 {
                break;
            }
            stats.clock.observe(count, info);
            for frame in data[..count as usize * 4 * ch].chunks_exact(ch * 4) {
                let x = if info.flags.silent {
                    0.0
                } else {
                    frame
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                        .sum::<f32>()
                        / ch as f32
                };
                if let Some(samples) = framer.push(x) {
                    stats.frames += 1;
                    if tx.push(*samples).is_err() {
                        stats.overruns += 1;
                    }
                }
            }
        }
    }
    c.stop_stream()?;
    Ok(stats)
}

#[derive(Default, serde::Serialize)]
pub struct RenderStats {
    device: String,
    buffer_frames: usize,
    frames: u64,
    underruns: u64,
    silence_samples: u64,
    dropped_stale: u64,
    max_ready_to_write_ms: f64,
    expanded: u64,
    contracted: u64,
    full_hops: u64,
    backup_hops: u64,
    late_full: u64,
    guarded_transitions: u64,
}

fn matching(
    queue: &mut Consumer<Packet>,
    sequence: u64,
    stats: &mut RenderStats,
) -> Option<Packet> {
    // Bound work to one queue snapshot even if the producer is catching up.
    for _ in 0..queue.slots() {
        if queue.peek().ok()?.sequence > sequence {
            return None;
        }
        let candidate = queue.pop().ok()?;
        if candidate.sequence == sequence {
            return Some(candidate);
        }
        stats.late_full += 1;
    }
    None
}

pub fn render(
    output: &str,
    rx: Consumer<Packet>,
    stop: &AtomicBool,
    prime: usize,
    fast: bool,
    ready: Option<Consumer<Packet>>,
) -> Result<RenderStats> {
    render_impl(Some(output), false, rx, stop, prime, fast, ready)
}

/// Render live processed audio to the user's default speakers/headphones strictly for `mic-test`.
pub fn render_monitor(
    output: Option<&str>,
    rx: Consumer<Packet>,
    stop: &AtomicBool,
    prime: usize,
    fast: bool,
) -> Result<RenderStats> {
    render_impl(output, true, rx, stop, prime, fast, None)
}

fn render_impl(
    output: Option<&str>,
    allow_speakers: bool,
    mut rx: Consumer<Packet>,
    stop: &AtomicBool,
    prime: usize,
    fast: bool,
    mut ready: Option<Consumer<Packet>>,
) -> Result<RenderStats> {
    let _com = Com::init()?;
    let _priority = Priority::audio();
    let d = device(Direction::Render, output)?;
    let name = d.get_friendlyname()?;
    if !allow_speakers && !name.to_ascii_lowercase().contains("vb-audio virtual cable") {
        bail!("Only VB-Audio Virtual Cable is accepted to avoid speaker feedback")
    }
    let (c, ch) = open(d, Direction::Render, fast)?;
    let evt = c.set_get_eventhandle()?;
    let writer = c.get_audiorenderclient()?;
    let mut buf = buffer(&c, ch)?;
    let mut stats = RenderStats {
        device: name,
        buffer_frames: buf.len() / (4 * ch),
        ..Default::default()
    };
    let mut current = [0.; HOP + 1];
    let mut pos = HOP;
    let mut length = HOP;
    let mut clock = audio_core::ClockFollower::new(prime);
    let mut playout = audio_core::playout::Playout::guarded();
    let mut primed = false;
    c.start_stream()?;
    while !stop.load(Ordering::Relaxed) {
        evt.wait_for_event(1500)?;
        let space = c.get_available_space_in_frames()? as usize;
        if space == 0 {
            continue;
        }
        let data = &mut buf[..space * ch * 4];
        data.fill(0);
        if !primed && rx.slots() >= prime {
            primed = true;
        }
        if primed {
            for (index, frame) in data.chunks_exact_mut(ch * 4).enumerate() {
                if pos == length {
                    while rx.slots() > prime + 2 {
                        let _ = rx.pop();
                        stats.dropped_stale += 1;
                    }
                    let Ok(mut packet) = rx.pop() else {
                        stats.underruns += 1;
                        stats.silence_samples += (space - index) as u64;
                        primed = false;
                        break;
                    };
                    if let Some(queue) = &mut ready {
                        let full = matching(queue, packet.sequence, &mut stats);
                        stats.full_hops += u64::from(full.is_some());
                        stats.backup_hops += u64::from(full.is_none());
                        packet.samples = playout.commit(
                            packet.sequence,
                            &packet.samples,
                            full.as_ref().map(|p| (p.sequence, &p.samples)),
                        );
                        stats.guarded_transitions = playout.guarded_accepted();
                    }
                    length = clock.stretch(rx.slots(), &packet.samples, &mut current);
                    stats.expanded += u64::from(length > HOP);
                    stats.contracted += u64::from(length < HOP);
                    stats.frames += 1;
                    stats.max_ready_to_write_ms = stats
                        .max_ready_to_write_ms
                        .max(packet.ready.elapsed().as_secs_f64() * 1000.);
                    pos = 0;
                }
                for sample in frame.chunks_exact_mut(4) {
                    sample.copy_from_slice(&current[pos].to_le_bytes());
                }
                pos += 1;
            }
        }
        writer.write_to_device(data, None)?;
    }
    c.stop_stream()?;
    ensure!(stats.frames > 0, "No frames reached output");
    Ok(stats)
}

/// Play a mono 48 kHz RAM buffer once to the default speakers/headphones (used by feedback-free
/// speaker A/B mic test after the microphone stream is closed).
pub fn play_mono_48k(output: Option<&str>, samples: &[f32], stop: &AtomicBool) -> Result<String> {
    let _com = Com::init()?;
    let _priority = Priority::audio();
    let d = device(Direction::Render, output)?;
    let name = d.get_friendlyname()?;
    let (c, ch) = open(d, Direction::Render, false)?;
    let evt = c.set_get_eventhandle()?;
    let writer = c.get_audiorenderclient()?;
    let mut buf = buffer(&c, ch)?;
    let mut pos = 0usize;
    let mut tail_zero = 0usize;
    c.start_stream()?;
    while !stop.load(Ordering::Relaxed) && (pos < samples.len() || tail_zero < RATE / 5) {
        evt.wait_for_event(1500)?;
        let space = c.get_available_space_in_frames()? as usize;
        if space == 0 {
            continue;
        }
        let data = &mut buf[..space * ch * 4];
        data.fill(0);
        for frame in data.chunks_exact_mut(ch * 4) {
            let s = if pos < samples.len() {
                let v = audio_core::pcm(samples[pos]);
                pos += 1;
                v
            } else {
                tail_zero += 1;
                0.0
            };
            for slot in frame.chunks_exact_mut(4) {
                slot.copy_from_slice(&s.to_le_bytes());
            }
        }
        writer.write_to_device(data, None)?;
    }
    c.stop_stream()?;
    Ok(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn origin_uses_the_containing_packet_and_rejects_damaged_hops() {
        let mut timing = HopClock::default();
        for bad in [false, true, false] {
            for i in 0..HOP {
                timing.advance(
                    360,
                    i % 64,
                    100_000 + (i / 64) as u64 * 13_334,
                    bad && i == 400,
                );
            }
            assert_eq!(
                timing.finish(),
                (!bad).then_some(100_000 + 5 * 13_334 + 8_333)
            );
        }
    }
    #[test]
    fn packet_positions_distinguish_gaps_from_repeated_audio() {
        let mut c = PacketClock::default();
        for (index, time) in [(10, 100), (74, 200), (140, 300), (202, 299)] {
            c.observe(64, BufferInfo::new(0, index, time));
        }
        assert_eq!((c.packets, c.samples), (4, 256));
        assert_eq!((c.forward_samples, c.backward_samples), (2, 2));
        assert_eq!(c.timestamp_regressions, 1);
    }
    #[test]
    fn deadline_skips_old_results_and_keeps_future_results() {
        let (mut tx, mut rx) = rtrb::RingBuffer::new(8);
        let mut stats = RenderStats::default();
        for sequence in [2, 3, 5, 8] {
            assert!(
                tx.push(Packet {
                    samples: [sequence as f32; HOP],
                    sequence,
                    origin: None,
                    ready: Instant::now()
                })
                .is_ok()
            )
        }
        assert!(matching(&mut rx, 4, &mut stats).is_none());
        assert_eq!(stats.late_full, 2);
        assert_eq!(matching(&mut rx, 5, &mut stats).unwrap().samples[0], 5.);
        assert!(matching(&mut rx, 6, &mut stats).is_none());
        assert_eq!(matching(&mut rx, 8, &mut stats).unwrap().sequence, 8);
        assert!(matching(&mut rx, 9, &mut stats).is_none());
    }
}
