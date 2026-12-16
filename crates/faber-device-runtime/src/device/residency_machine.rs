//! Explicit buffer residency and relayout-forwarding state machine for
//! [`super::session_dispatch::SessionKernelDispatcher`].
//!
//! Generic over entry payload and free of session FFI so its invariants can be
//! verified by bounded model checking across multi-view aliasing, chained
//! relayouts, failed relayout allocations, sweeps, host reads, and teardown.
//!
//! ## Invariants enforced by construction + bounded model check
//! 1. **1-hop canonical forwarding:** Every `(old, target)` in `forwarded` points
//!    directly to a live key in `buffers` (`buffers.contains_key(&target)` and
//!    `!forwarded.contains_key(&target)`). Multi-hop relayout chains (`T1 -> T2 -> T3`)
//!    are path-compressed eagerly on every relayout, and a failed relayout prunes
//!    aliases pointing to the released buffer, so no dangling forwarding edge can
//!    be created through the public API.
//! 2. **Resolved reads:** `get_resolved` always follows forwarding before looking up
//!    `buffers`, so host reads (`make_host_current` / `download`) cannot fail with
//!    `E_DEVICE_INVALID_HANDLE` on a view carrying a pre-relayout token of a live buffer.

use std::collections::BTreeMap;

/// Live buffer residency table with eager 1-hop relayout forwarding.
#[derive(Debug)]
pub struct ResidencyTable<T> {
    buffers: BTreeMap<u64, T>,
    forwarded: BTreeMap<u64, u64>,
}

impl<T> Default for ResidencyTable<T> {
    fn default() -> Self {
        Self {
            buffers: BTreeMap::new(),
            forwarded: BTreeMap::new(),
        }
    }
}

impl<T> ResidencyTable<T> {
    /// Register a freshly allocated live buffer under `token`.
    pub fn insert(&mut self, token: u64, state: T) {
        self.forwarded.remove(&token);
        self.buffers.insert(token, state);
    }

    /// Resolve a possibly pre-relayout token to its canonical live token.
    /// Because `relayout` maintains 1-hop canonical targets, this is a single
    /// O(1) lookup with no cycle risk.
    #[must_use]
    pub fn resolve(&self, token: u64) -> u64 {
        self.forwarded.get(&token).copied().unwrap_or(token)
    }

    #[must_use]
    pub fn contains_key(&self, token: u64) -> bool {
        self.buffers.contains_key(&token)
    }

    #[must_use]
    pub fn get(&self, token: u64) -> Option<&T> {
        self.buffers.get(&token)
    }

    /// Remove and return the live entry under `token`, dropping any forwarding
    /// alias to it. A caller that releases the entry's own resource uses this
    /// instead of waiting for a host-drop sweep.
    pub fn remove(&mut self, token: u64) -> Option<T> {
        let canonical = self.resolve(token);
        self.forwarded.retain(|_, target| *target != canonical);
        self.buffers.remove(&canonical)
    }

    /// Resolve `token` through any relayout forwarding and return `(canonical, &T)`
    /// if the logical buffer is still live.
    #[must_use]
    pub fn get_resolved(&self, token: u64) -> Option<(u64, &T)> {
        let canonical = self.resolve(token);
        self.buffers.get(&canonical).map(|state| (canonical, state))
    }

    /// Atomically replace `old` (whose device handle has just been released) with
    /// a newly allocated replacement buffer produced by `alloc_new`.
    ///
    /// If `alloc_new` succeeds, `moved` is inserted and every existing alias
    /// targeting `old` is eagerly path-compressed to point directly to `moved`.
    /// If `alloc_new` fails, `old` and every forwarding entry targeting `old` are
    /// pruned so no dangling forwarding edge can survive.
    pub fn relayout<E>(
        &mut self,
        old: u64,
        alloc_new: impl FnOnce() -> Result<(u64, T), E>,
    ) -> Result<u64, E> {
        self.buffers.remove(&old);
        match alloc_new() {
            Ok((moved, state)) => {
                self.forwarded.remove(&moved);
                self.buffers.insert(moved, state);
                if old != moved {
                    for target in self.forwarded.values_mut() {
                        if *target == old {
                            *target = moved;
                        }
                    }
                    self.forwarded.insert(old, moved);
                }
                Ok(moved)
            }
            Err(error) => {
                self.forwarded.retain(|_, target| *target != old);
                Err(error)
            }
        }
    }

    /// Consume and replace a live entry, preserving its old value if the
    /// transition fails. Successful moves eagerly redirect every alias to the
    /// new canonical token, as `relayout` does after replacing a released handle.
    pub fn transition<E>(
        &mut self,
        old: u64,
        transition: impl FnOnce(T) -> Result<(u64, T), (T, E)>,
    ) -> Result<Option<u64>, E> {
        let Some(state) = self.buffers.remove(&old) else {
            return Ok(None);
        };
        match transition(state) {
            Ok((moved, state)) => {
                self.forwarded.remove(&moved);
                self.buffers.insert(moved, state);
                if old != moved {
                    for target in self.forwarded.values_mut() {
                        if *target == old {
                            *target = moved;
                        }
                    }
                    self.forwarded.insert(old, moved);
                }
                Ok(Some(moved))
            }
            Err((state, error)) => {
                self.buffers.insert(old, state);
                Err(error)
            }
        }
    }

    /// Sweep dead buffer tokens reported by dropped host backings, returning
    /// the removed entries so the caller can release their device handles.
    ///
    /// Because forwarding is eagerly path-compressed to 1-hop canonical targets,
    /// `forwarded.retain(|_, target| live.contains_key(target))` preserves every
    /// forwarding entry whose logical buffer is still live and reclaims all
    /// aliases together once the canonical buffer dies.
    pub fn sweep<I, F>(&mut self, released: I, is_dead: F) -> Vec<T>
    where
        I: IntoIterator<Item = u64>,
        F: Fn(&T) -> bool,
    {
        let mut removed = Vec::new();
        for token in released {
            let canonical = self.resolve(token);
            if self.buffers.get(&canonical).is_some_and(&is_dead) {
                if let Some(state) = self.buffers.remove(&canonical) {
                    removed.push(state);
                }
            }
        }
        let live = &self.buffers;
        self.forwarded.retain(|_, target| live.contains_key(target));
        removed
    }

    /// Clear all live buffers and forwarding entries (used at `finish` teardown).
    pub fn clear(&mut self) {
        self.buffers.clear();
        self.forwarded.clear();
    }

    #[cfg(test)]
    pub fn live_len(&self) -> usize {
        self.buffers.len()
    }

    #[cfg(test)]
    pub fn forwarded_iter(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.forwarded.iter().map(|(&k, &v)| (k, v))
    }
}

#[cfg(test)]
#[path = "residency_machine_proof_test.rs"]
mod proof_tests;
