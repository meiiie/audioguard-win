//! Volatile local consumer. This boundary never includes a render device.
use crate::{
    audio::{Packet, Priority},
    eval,
    latency::Qpc,
};
use anyhow::{Result, ensure};
use audio_core::HOP;
use rtrb::Consumer;
use serde_json::{Value, json};
use std::{
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::Duration,
};

/// Output hop k begins at input sample k * HOP - shift. The adapter stamps
/// the exact position within that earlier hop, even across packet boundaries.
pub struct Alignment {
    lag: usize,
    previous: Option<u64>,
    stamps: [Option<u64>; 4],
}

impl Alignment {
    pub fn new(shift: usize) -> Self {
        let lag = shift.div_ceil(HOP);
        assert!(lag < 4);
        Self {
            lag,
            previous: None,
            stamps: [None; 4],
        }
    }
    fn next(&mut self, seq: u64, stamp: Option<u64>) -> Option<u64> {
        if self.previous.is_some_and(|last| last + 1 != seq) || stamp.is_none() {
            self.stamps.fill(None);
        }
        self.previous = Some(seq);
        self.stamps.rotate_right(1);
        self.stamps[0] = stamp;
        self.stamps[self.lag]
    }
}

pub fn consume(
    mut rx: Consumer<Packet>,
    stop: &AtomicBool,
    seconds: u32,
    shift: usize,
) -> Result<Value> {
    let _priority = Priority::audio();
    let clock = Qpc::new()?;
    let mut alignment = Alignment::new(shift);
    let mut values = Vec::with_capacity((seconds as usize + 1) * 100);
    let mut worst = Vec::<(u64, f64)>::with_capacity(6);
    let (mut count, mut active, mut prefix, mut invalid, mut noncausal) =
        (0u64, 0u64, 0u64, 0u64, 0u64);
    loop {
        let Ok(packet) = rx.pop() else {
            if stop.load(Ordering::Acquire) && rx.slots() == 0 {
                break;
            }
            thread::park_timeout(Duration::from_millis(20));
            continue;
        };
        let start = alignment.next(packet.sequence, packet.origin);
        let energy = packet.samples.iter().map(|x| x * x).sum::<f32>();
        ensure!(energy.is_finite(), "Nonfinite signal");
        active += u64::from(energy > HOP as f32 * 1e-10);
        let end = clock.now()?;
        count += 1;
        if packet.sequence <= alignment.lag as u64 {
            prefix += 1;
        } else if let Some(start) = start {
            if end < start {
                noncausal += 1;
                continue;
            }
            let elapsed = (end - start) as f64 / 10_000.;
            values.push(elapsed);
            if worst.len() < 5 || elapsed > worst[4].1 {
                worst.push((packet.sequence, elapsed));
                worst.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                worst.truncate(5);
            }
        } else {
            invalid += 1;
        }
    }
    ensure!(!values.is_empty(), "No sample-aligned observations");
    Ok(
        json!({"boundary":"mic sample QPC to local energy consumer","hops":count,
        "active":active,"prefix":prefix,"invalid":invalid,"noncausal":noncausal,
        "delay_ms":eval::stats(&values),"ge_25ms":values.iter().filter(|&&v|v>=25.).count(),
        "worst":worst}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_hop_and_subhop_alignment() {
        for shift in [0, 120, 480, 1440] {
            let mut a = Alignment::new(shift);
            let offset = (HOP - shift % HOP) % HOP;
            for i in 0..8 {
                let stamp = Some((i * HOP + offset) as u64);
                assert_eq!(
                    a.next(i as u64 + 1, stamp),
                    (i * HOP).checked_sub(shift).map(|t| t as u64)
                );
            }
        }
    }
    #[test]
    fn never_bridge_a_missing_hop_or_broken_clock() {
        let mut a = Alignment::new(120);
        assert_eq!(a.next(1, Some(100)), None);
        assert_eq!(a.next(3, Some(300)), None);
        assert_eq!(a.next(4, Some(400)), Some(300));
        assert_eq!(a.next(5, None), None);
        assert_eq!(a.next(6, Some(600)), None);
        assert_eq!(a.next(7, Some(700)), Some(600));
    }
}
