//! Lock-free fixed-capacity ring FIFO and streaming linear resampler for arbitrary VST2 block sizes.

#![forbid(unsafe_code)]

use audio_core::{Frame, HOP};

const FIFO_CAP: usize = 16_384;

pub struct RingFifo {
    buf: [f32; FIFO_CAP],
    read: usize,
    write: usize,
    len: usize,
}

impl Default for RingFifo {
    fn default() -> Self {
        Self::new()
    }
}

impl RingFifo {
    pub fn new() -> Self {
        Self {
            buf: [0.0; FIFO_CAP],
            read: 0,
            write: 0,
            len: 0,
        }
    }

    pub fn clear(&mut self) {
        self.read = 0;
        self.write = 0;
        self.len = 0;
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn push(&mut self, s: f32) {
        if self.len == FIFO_CAP {
            self.read = (self.read + 1) % FIFO_CAP;
            self.len -= 1;
        }
        self.buf[self.write] = s;
        self.write = (self.write + 1) % FIFO_CAP;
        self.len += 1;
    }

    pub fn pop(&mut self) -> Option<f32> {
        if self.len == 0 {
            return None;
        }
        let v = self.buf[self.read];
        self.read = (self.read + 1) % FIFO_CAP;
        self.len -= 1;
        Some(v)
    }

    pub fn pop_hop(&mut self, dst: &mut Frame) -> bool {
        if self.len < HOP {
            return false;
        }
        for slot in dst.iter_mut() {
            *slot = self.buf[self.read];
            self.read = (self.read + 1) % FIFO_CAP;
        }
        self.len -= HOP;
        true
    }

    pub fn push_zeros(&mut self, count: usize) {
        for _ in 0..count {
            self.push(0.0);
        }
    }

    pub fn back_or(&self, fallback: f32) -> f32 {
        if self.len == 0 {
            fallback
        } else {
            let idx = (self.write + FIFO_CAP - 1) % FIFO_CAP;
            self.buf[idx]
        }
    }
}

pub struct StreamResampler {
    ratio: f64,
    phase: f64,
    prev: f32,
    primed: bool,
}

impl StreamResampler {
    pub fn new(in_rate: f64, out_rate: f64) -> Self {
        Self {
            ratio: (in_rate / out_rate).clamp(0.125, 8.0),
            phase: 0.0,
            prev: 0.0,
            primed: false,
        }
    }

    pub fn reset(&mut self, in_rate: f64, out_rate: f64) {
        self.ratio = (in_rate / out_rate).clamp(0.125, 8.0);
        self.phase = 0.0;
        self.prev = 0.0;
        self.primed = false;
    }

    pub fn push_sample(&mut self, cur: f32, mut emit: impl FnMut(f32)) {
        if !self.primed {
            self.prev = cur;
            self.primed = true;
            self.phase = 0.0;
            return;
        }
        while self.phase < 1.0 {
            let t = self.phase as f32;
            emit(self.prev + (cur - self.prev) * t);
            self.phase += self.ratio;
        }
        self.phase -= 1.0;
        self.prev = cur;
    }
}
