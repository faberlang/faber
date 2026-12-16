//! The device buffer pool: released device buffers parked for reuse, so a
//! steady kernel loop allocates nothing after warm-up.
//!
//! THE PROMISE (see `docs/design/allocation-and-memory-lifecycle.md`): after its
//! first iteration, a steady kernel loop — the same kernels called with the
//! same shapes — performs zero device buffer allocations and zero device
//! buffer releases. The pool is how the device runtimes keep it: a released
//! buffer is parked under its exact byte length (a size class of one: the
//! steady loop's shapes repeat exactly, and an exact match never wastes
//! device memory) and handed back out for the next allocation of that
//! length, so the driver sees neither an allocation nor a free.
//!
//! Laws the pool keeps:
//!
//! - A buffer reaches the pool only through the runtime's `release`, after
//!   the session handle that named it is gone: the pool can never hand out
//!   memory a live handle (or the host tensor behind it) still references.
//! - A buffer leaves the pool reading exactly like a fresh allocation:
//!   zeros until a kernel or a host write fills it. The runtime may clear
//!   it when it is parked or when it is taken — a take-time clear keeps the
//!   release itself free of device work. Either way the
//!   fault rules stay intact (a fault-truncated kernel output still reads
//!   zeros past the last written lane).
//! - Parked bytes still hold device memory, so they count against the
//!   partition budget: an allocation that does not fit evicts parked buffers
//!   (largest first, through a real driver release) before it fails, and a
//!   working set that fits is never evicted.

use std::collections::BTreeMap;

/// Released device buffers parked for reuse, keyed by exact byte length.
///
/// The pool is a runtime-adapter facility: the payload is whatever the
/// adapter's driver names a buffer by (a driver handle, a host `Vec`), and
/// eviction hands the payload back to the adapter so the driver frees it for
/// real. See the module docs for the laws.
#[derive(Debug)]
pub struct BufferPool<T> {
    parked: BTreeMap<u64, Vec<T>>,
    parked_buffers: u64,
    parked_bytes: u64,
    hits: u64,
}

impl<T> Default for BufferPool<T> {
    fn default() -> Self {
        Self {
            parked: BTreeMap::new(),
            parked_buffers: 0,
            parked_bytes: 0,
            hits: 0,
        }
    }
}

impl<T> BufferPool<T> {
    /// Hand out a parked buffer of exactly `len_bytes`, if one is parked.
    /// A served request is a reuse: the driver sees no allocation.
    pub fn take(&mut self, len_bytes: u64) -> Option<T> {
        let payload = self.parked.get_mut(&len_bytes)?.pop()?;
        self.parked_buffers -= 1;
        self.parked_bytes -= len_bytes;
        self.drop_empty(len_bytes);
        self.hits += 1;
        Some(payload)
    }

    /// Park a released buffer of `len_bytes` for reuse. The runtime clears a
    /// buffer when it is parked or when it is taken: one way or the other, a
    /// buffer leaves the pool reading like a fresh allocation.
    pub fn park(&mut self, len_bytes: u64, payload: T) {
        self.parked.entry(len_bytes).or_default().push(payload);
        self.parked_buffers += 1;
        self.parked_bytes += len_bytes;
    }

    /// Evict parked buffers — largest first — through `release` (a real
    /// driver release, counted by the adapter's release counter) until
    /// `live_plus_need` bytes plus everything still parked fit `budget`, or
    /// the pool is empty. A demand that already fits evicts nothing.
    ///
    /// # Errors
    ///
    /// The first driver release failure, with the pool left consistent
    /// (every evicted buffer is gone from it).
    pub fn evict_for<F>(
        &mut self,
        live_plus_need: u64,
        budget: u64,
        release: &mut F,
    ) -> Result<(), crate::error::HostError>
    where
        F: FnMut(u64, T) -> Result<(), crate::error::HostError>,
    {
        while (live_plus_need > budget || self.parked_bytes > budget - live_plus_need)
            && self.parked_buffers > 0
        {
            let Some((len_bytes, payload)) = self.pop_largest() else {
                break;
            };
            release(len_bytes, payload)?;
        }
        Ok(())
    }

    /// Remove and return the largest parked buffer, with its byte length.
    fn pop_largest(&mut self) -> Option<(u64, T)> {
        let len_bytes = *self.parked.keys().next_back()?;
        let payload = self.parked.get_mut(&len_bytes)?.pop()?;
        self.parked_buffers -= 1;
        self.parked_bytes -= len_bytes;
        self.drop_empty(len_bytes);
        Some((len_bytes, payload))
    }

    /// Drop the list at `len_bytes` once it holds nothing.
    fn drop_empty(&mut self, len_bytes: u64) {
        if self.parked.get(&len_bytes).is_some_and(Vec::is_empty) {
            self.parked.remove(&len_bytes);
        }
    }

    /// Drop every parked buffer without releasing anything — for a context
    /// whose memory is already gone. The reuse counter survives.
    pub fn drain(&mut self) {
        self.parked.clear();
        self.parked_buffers = 0;
        self.parked_bytes = 0;
    }

    /// Allocations served from the pool so far: no driver call was made.
    #[must_use]
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Buffers parked in the pool now.
    #[must_use]
    pub fn parked_buffers(&self) -> u64 {
        self.parked_buffers
    }

    /// Bytes parked in the pool now. They hold device memory — they count
    /// against the partition budget until evicted — but they back no live
    /// buffer.
    #[must_use]
    pub fn parked_bytes(&self) -> u64 {
        self.parked_bytes
    }
}

#[cfg(test)]
#[path = "buffer_pool_test.rs"]
mod tests;
