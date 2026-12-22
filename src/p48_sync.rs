//! Per-payload synchronization bus for `P48DualEngine` (Audit #17 P0-1 soundness repair).
//!
//! Every independently published payload (`pre_x`, `dec_x`, `gru[0..6]`) lives in its own
//! cache-line-aligned `PayloadCell<T>` (`UnsafeCell<T>`) written at most once per hop by its
//! sole owner core before Release-storing its monotonic sequence tag and read strictly after
//! Acquire-loading that tag, eliminating all whole-struct reference aliasing.

use crate::p48_gru::{H256, H512};
use std::{
    array,
    cell::UnsafeCell,
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    thread,
    time::{Duration, Instant},
};

pub(super) const WORKER_WAIT_TIMEOUT: Duration = Duration::from_secs(5);

#[repr(align(64))]
pub(super) struct PayloadCell<T>(UnsafeCell<T>);

// SAFETY: Single-writer-per-hop / post-Acquire-reader protocol guarantees disjoint access in time
// for every individual cell; no two references to the same `PayloadCell` ever overlap.
unsafe impl<T: Send> Sync for PayloadCell<T> {}

impl<T: Copy> PayloadCell<T> {
    pub(super) fn new(v: T) -> Self {
        Self(UnsafeCell::new(v))
    }

    #[inline]
    pub(super) unsafe fn write(&self, v: T) {
        // SAFETY: Caller has exclusive write ownership of this single payload cell for this hop.
        unsafe { *self.0.get() = v };
    }

    #[inline]
    pub(super) unsafe fn read(&self) -> T {
        // SAFETY: Caller performed Acquire load of owner's matching Release sequence tag.
        unsafe { *self.0.get() }
    }
}

pub(super) struct SyncBus {
    pub(super) c1_pre_x: PayloadCell<[f32; H512]>,
    pub(super) c1_dec_x: PayloadCell<([f32; H512], [f32; H512])>,
    pub(super) c1_gru_lo: [PayloadCell<([f32; H256], [f32; H256])>; 6],
    pub(super) c2_pre_x: PayloadCell<[f32; H512]>,
    pub(super) c2_dec_x: PayloadCell<([f32; H512], [f32; H512])>,
    pub(super) c2_gru_hi: [PayloadCell<([f32; H256], [f32; H256])>; 6],
    pub(super) c1_seq: AtomicU64,
    pub(super) c2_seq: AtomicU64,
}

impl SyncBus {
    pub(super) fn new() -> Self {
        Self {
            c1_pre_x: PayloadCell::new([0.0; H512]),
            c1_dec_x: PayloadCell::new(([0.0; H512], [0.0; H512])),
            c1_gru_lo: array::from_fn(|_| PayloadCell::new(([0.0; H256], [0.0; H256]))),
            c2_pre_x: PayloadCell::new([0.0; H512]),
            c2_dec_x: PayloadCell::new(([0.0; H512], [0.0; H512])),
            c2_gru_hi: array::from_fn(|_| PayloadCell::new(([0.0; H256], [0.0; H256]))),
            c1_seq: AtomicU64::new(0),
            c2_seq: AtomicU64::new(0),
        }
    }

    /// Bounded peer synchronization: zero `Instant::now()` overhead on the normal `< 65_536`-spin
    /// real-time path, transitioning to deadline-bounded yielding if a peer stalls while alive.
    #[inline]
    pub(super) fn wait_peer(
        peer_seq: &AtomicU64,
        target: u64,
        abort: &AtomicBool,
        timeout: Duration,
    ) -> bool {
        let mut spins = 0u32;
        let mut deadline: Option<Instant> = None;
        while peer_seq.load(Ordering::Acquire) < target {
            if abort.load(Ordering::Acquire) {
                return false;
            }
            spins = spins.wrapping_add(1);
            if spins < 65_536 {
                std::hint::spin_loop();
            } else {
                let dl = *deadline.get_or_insert_with(|| Instant::now() + timeout);
                if Instant::now() >= dl {
                    return false;
                }
                thread::yield_now();
            }
        }
        true
    }

    #[inline]
    unsafe fn exchange<T: Copy>(
        own_cell: &PayloadCell<T>,
        peer_cell: &PayloadCell<T>,
        own_seq: &AtomicU64,
        peer_seq: &AtomicU64,
        tag: u64,
        val: T,
        abort: &AtomicBool,
    ) -> Option<T> {
        // SAFETY: Caller proves sole-owner single-write-per-hop access to `own_cell`.
        unsafe { own_cell.write(val) };
        own_seq.store(tag, Ordering::Release);
        if !Self::wait_peer(peer_seq, tag, abort, WORKER_WAIT_TIMEOUT) {
            return None;
        }
        // SAFETY: Acquire load of `peer_seq >= tag` happened-after peer's Release write.
        Some(unsafe { peer_cell.read() })
    }

    #[inline]
    pub(super) unsafe fn c1_pre(
        &self,
        tag: u64,
        v: [f32; H512],
        ab: &AtomicBool,
    ) -> Option<[f32; H512]> {
        // SAFETY: Forwarded single-write-per-hop invariant on `c1_pre_x`.
        unsafe {
            Self::exchange(
                &self.c1_pre_x,
                &self.c2_pre_x,
                &self.c1_seq,
                &self.c2_seq,
                tag,
                v,
                ab,
            )
        }
    }

    #[inline]
    pub(super) unsafe fn c2_pre(
        &self,
        tag: u64,
        v: [f32; H512],
        ab: &AtomicBool,
    ) -> Option<[f32; H512]> {
        // SAFETY: Forwarded single-write-per-hop invariant on `c2_pre_x`.
        unsafe {
            Self::exchange(
                &self.c2_pre_x,
                &self.c1_pre_x,
                &self.c2_seq,
                &self.c1_seq,
                tag,
                v,
                ab,
            )
        }
    }

    #[inline]
    pub(super) unsafe fn c1_dec(
        &self,
        tag: u64,
        v: ([f32; H512], [f32; H512]),
        ab: &AtomicBool,
    ) -> Option<([f32; H512], [f32; H512])> {
        // SAFETY: Forwarded single-write-per-hop invariant on `c1_dec_x`.
        unsafe {
            Self::exchange(
                &self.c1_dec_x,
                &self.c2_dec_x,
                &self.c1_seq,
                &self.c2_seq,
                tag,
                v,
                ab,
            )
        }
    }

    #[inline]
    pub(super) unsafe fn c2_dec(
        &self,
        tag: u64,
        v: ([f32; H512], [f32; H512]),
        ab: &AtomicBool,
    ) -> Option<([f32; H512], [f32; H512])> {
        // SAFETY: Forwarded single-write-per-hop invariant on `c2_dec_x`.
        unsafe {
            Self::exchange(
                &self.c2_dec_x,
                &self.c1_dec_x,
                &self.c2_seq,
                &self.c1_seq,
                tag,
                v,
                ab,
            )
        }
    }

    #[inline]
    pub(super) unsafe fn c1_gru(
        &self,
        g: usize,
        tag: u64,
        v: ([f32; H256], [f32; H256]),
        ab: &AtomicBool,
    ) -> Option<([f32; H256], [f32; H256])> {
        // SAFETY: Forwarded single-write-per-hop invariant on `c1_gru_lo[g]`.
        unsafe {
            Self::exchange(
                &self.c1_gru_lo[g],
                &self.c2_gru_hi[g],
                &self.c1_seq,
                &self.c2_seq,
                tag,
                v,
                ab,
            )
        }
    }

    #[inline]
    pub(super) unsafe fn c2_gru(
        &self,
        g: usize,
        tag: u64,
        v: ([f32; H256], [f32; H256]),
        ab: &AtomicBool,
    ) -> Option<([f32; H256], [f32; H256])> {
        // SAFETY: Forwarded single-write-per-hop invariant on `c2_gru_hi[g]`.
        unsafe {
            Self::exchange(
                &self.c2_gru_hi[g],
                &self.c1_gru_lo[g],
                &self.c2_seq,
                &self.c1_seq,
                tag,
                v,
                ab,
            )
        }
    }
}

#[inline]
pub(super) fn join_halves(
    hs: &mut [f32; H512],
    hp: &mut [f32; H512],
    lo: ([f32; H256], [f32; H256]),
    hi: ([f32; H256], [f32; H256]),
) {
    hs[..H256].copy_from_slice(&lo.0);
    hs[H256..].copy_from_slice(&hi.0);
    hp[..H256].copy_from_slice(&lo.1);
    hp[H256..].copy_from_slice(&hi.1);
}
