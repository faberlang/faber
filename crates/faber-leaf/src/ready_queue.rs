//! Owner-local generational registration table with an intrusive, deduplicated FIFO ready queue.
//!
//! Each live registration occupies one slot in a dense [`Vec`], so notify, cancel, pop, and
//! tail-requeue operations run in O(1) time without per-entry heap allocations or locks. Ready
//! entries form an intrusive doubly-linked FIFO list through slot indices:
//!
//! - Duplicate notifications for an already-queued token coalesce in O(1) time.
//! - Canceling a live token unlinks it from the ready list immediately in O(1) time and bumps the
//!   slot's generation counter, preventing retired or reused-slot tokens from matching.
//! - Popping removes the head entry before returning it, allowing self-wake during processing
//!   and bounded-turn tail requeue via [`ReadyQueue::finish_turn`].
//! - Protocol state remains with the owner (stored as `T` or in owner-local tables keyed by
//!   [`ReadyToken`]).

// Staged internal primitive landing ahead of channel, mesh, HTTP, and pool migrations.
#![allow(dead_code)]

#[cfg(test)]
#[path = "ready_queue_test.rs"]
mod ready_queue_test;

/// Sentinel slot index marking the absence of a free-list or ready-list link.
const NO_SLOT: u32 = u32::MAX;

/// Compact generational identity for a live registration inside a [`ReadyQueue`].
///
/// The index and generation pack losslessly into a `u64` for OS readiness tokens such as
/// `kqueue` `udata` or `epoll` `data.u64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ReadyToken {
    /// Dense slot index inside the owning queue (`< u32::MAX`).
    pub(crate) index: u32,
    /// Generation counter incremented on every removal from this slot.
    pub(crate) generation: u32,
}

impl ReadyToken {
    /// Construct a token from a slot index and generation counter.
    pub(crate) const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    /// Pack this token into a single `u64` suitable for OS poller user data.
    pub(crate) const fn pack_token(self) -> u64 {
        ((self.generation as u64) << 32) | (self.index as u64)
    }

    /// Unpack a `u64` OS poller token back into a [`ReadyToken`].
    pub(crate) const fn unpack_token(token: u64) -> Self {
        let bytes = token.to_le_bytes();
        let index = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let generation = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        Self { index, generation }
    }
}

/// Work counters recorded by a [`ReadyQueue`] across owner operations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct QueueStats {
    /// Ready-list entries inspected while popping or draining.
    pub(crate) visited: u64,
    /// Live tokens dequeued for service.
    pub(crate) popped: u64,
    /// Stale, retired, or out-of-range tokens rejected by queue operations.
    pub(crate) rejected: u64,
    /// Duplicate ready notifications coalesced without adding another queue entry.
    pub(crate) coalesced: u64,
    /// Entries newly requeued at the tail by [`ReadyQueue::finish_turn`].
    pub(crate) requeued: u64,
}

enum SlotState<T> {
    Occupied {
        value: T,
        queued: bool,
        prev_ready: u32,
        next_ready: u32,
    },
    Vacant {
        next_free: u32,
    },
}

struct Slot<T> {
    generation: u32,
    state: SlotState<T>,
}

/// Owner-local generational table with an embedded O(1) deduplicated FIFO ready queue.
pub(crate) struct ReadyQueue<T> {
    slots: Vec<Slot<T>>,
    free_head: u32,
    ready_head: u32,
    ready_tail: u32,
    live_len: usize,
    ready_len: usize,
    stats: QueueStats,
}

impl<T> Default for ReadyQueue<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> ReadyQueue<T> {
    /// Create an empty ready queue without allocating slot storage.
    pub(crate) const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_head: NO_SLOT,
            ready_head: NO_SLOT,
            ready_tail: NO_SLOT,
            live_len: 0,
            ready_len: 0,
            stats: QueueStats {
                visited: 0,
                popped: 0,
                rejected: 0,
                coalesced: 0,
                requeued: 0,
            },
        }
    }

    /// Create an empty ready queue with pre-allocated slot capacity.
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
            free_head: NO_SLOT,
            ready_head: NO_SLOT,
            ready_tail: NO_SLOT,
            live_len: 0,
            ready_len: 0,
            stats: QueueStats::default(),
        }
    }

    /// Number of currently live registrations.
    pub(crate) const fn len(&self) -> usize {
        self.live_len
    }

    /// Whether there are zero live registrations.
    pub(crate) const fn is_empty(&self) -> bool {
        self.live_len == 0
    }

    /// Number of distinct live entries currently queued as ready.
    pub(crate) const fn ready_len(&self) -> usize {
        self.ready_len
    }

    /// Whether at least one live entry is queued as ready.
    pub(crate) const fn has_ready(&self) -> bool {
        self.ready_len != 0
    }

    /// Current capacity of the backing slot vector.
    pub(crate) const fn capacity(&self) -> usize {
        self.slots.capacity()
    }

    /// Snapshot of work counters accumulated since creation or the last [`Self::reset_stats`].
    pub(crate) const fn stats(&self) -> QueueStats {
        self.stats
    }

    /// Reset all accumulated work counters to zero.
    pub(crate) const fn reset_stats(&mut self) {
        self.stats = QueueStats {
            visited: 0,
            popped: 0,
            rejected: 0,
            coalesced: 0,
            requeued: 0,
        };
    }

    /// Register a new entry in an idle (non-queued) state and return its generational token.
    ///
    /// Returns `None` only when the backing slab has reached `u32::MAX` slots.
    pub(crate) fn register(&mut self, value: T) -> Option<ReadyToken> {
        if self.free_head != NO_SLOT {
            let index = self.free_head;
            let slot = self.slots.get_mut(index as usize)?;
            let SlotState::Vacant { next_free } = slot.state else {
                return None;
            };
            self.free_head = next_free;
            let generation = slot.generation;
            slot.state = SlotState::Occupied {
                value,
                queued: false,
                prev_ready: NO_SLOT,
                next_ready: NO_SLOT,
            };
            self.live_len += 1;
            return Some(ReadyToken { index, generation });
        }

        let index = u32::try_from(self.slots.len()).ok()?;
        if index == NO_SLOT {
            return None;
        }
        let generation = 0;
        self.slots.push(Slot {
            generation,
            state: SlotState::Occupied {
                value,
                queued: false,
                prev_ready: NO_SLOT,
                next_ready: NO_SLOT,
            },
        });
        self.live_len += 1;
        Some(ReadyToken { index, generation })
    }

    /// Remove a live registration, unlinking it from the ready queue if currently queued.
    ///
    /// The slot's generation counter advances with wrapping addition so retired tokens are
    /// rejected even after the slot is reused. Returns `None` if `token` is stale or absent.
    pub(crate) fn unregister(&mut self, token: ReadyToken) -> Option<T> {
        let (was_queued, prev, next) = {
            let Some(slot) = self.slots.get(token.index as usize) else {
                self.stats.rejected += 1;
                return None;
            };
            if slot.generation != token.generation {
                self.stats.rejected += 1;
                return None;
            }
            match slot.state {
                SlotState::Occupied {
                    queued,
                    prev_ready,
                    next_ready,
                    ..
                } => (queued, prev_ready, next_ready),
                SlotState::Vacant { .. } => {
                    self.stats.rejected += 1;
                    return None;
                }
            }
        };

        if was_queued {
            self.unlink_ready(prev, next);
        }

        let slot = self.slots.get_mut(token.index as usize)?;
        slot.generation = slot.generation.wrapping_add(1);
        let prev_state = std::mem::replace(
            &mut slot.state,
            SlotState::Vacant {
                next_free: self.free_head,
            },
        );
        self.free_head = token.index;
        self.live_len -= 1;

        match prev_state {
            SlotState::Occupied { value, .. } => Some(value),
            SlotState::Vacant { .. } => None,
        }
    }

    /// Borrow the owner value associated with `token`, or `None` if stale or absent.
    pub(crate) fn get(&self, token: ReadyToken) -> Option<&T> {
        let slot = self.slots.get(token.index as usize)?;
        if slot.generation != token.generation {
            return None;
        }
        match &slot.state {
            SlotState::Occupied { value, .. } => Some(value),
            SlotState::Vacant { .. } => None,
        }
    }

    /// Mutably borrow the owner value associated with `token`, or `None` if stale or absent.
    pub(crate) fn get_mut(&mut self, token: ReadyToken) -> Option<&mut T> {
        let slot = self.slots.get_mut(token.index as usize)?;
        if slot.generation != token.generation {
            return None;
        }
        match &mut slot.state {
            SlotState::Occupied { value, .. } => Some(value),
            SlotState::Vacant { .. } => None,
        }
    }

    /// Whether `token` currently names a live registration.
    pub(crate) fn is_live(&self, token: ReadyToken) -> bool {
        self.slots.get(token.index as usize).is_some_and(|slot| {
            slot.generation == token.generation && matches!(slot.state, SlotState::Occupied { .. })
        })
    }

    /// Whether `token` names a live registration currently queued as ready.
    pub(crate) fn is_queued(&self, token: ReadyToken) -> bool {
        self.slots.get(token.index as usize).is_some_and(|slot| {
            slot.generation == token.generation
                && matches!(slot.state, SlotState::Occupied { queued: true, .. })
        })
    }

    /// Enqueue `token` at the FIFO tail if it is live and not already queued.
    ///
    /// Returns `true` when `token` transitioned from idle to queued. Duplicate notifications for
    /// an already-queued token coalesce (`stats.coalesced += 1`) and return `false`. Stale or
    /// retired tokens are rejected (`stats.rejected += 1`) and return `false`.
    pub(crate) fn mark_ready(&mut self, token: ReadyToken) -> bool {
        let Some(slot) = self.slots.get(token.index as usize) else {
            self.stats.rejected += 1;
            return false;
        };
        if slot.generation != token.generation {
            self.stats.rejected += 1;
            return false;
        }
        match slot.state {
            SlotState::Occupied { queued: false, .. } => self.push_tail(token.index),
            SlotState::Occupied { queued: true, .. } => {
                self.stats.coalesced += 1;
                false
            }
            SlotState::Vacant { .. } => {
                self.stats.rejected += 1;
                false
            }
        }
    }

    /// Pop the oldest queued ready token without inspecting idle registrations.
    ///
    /// Clearing the queued bit on pop allows the owner to self-wake during its turn or requeue
    /// at the tail via [`Self::finish_turn`] once its bounded turn ends.
    pub(crate) fn pop_ready(&mut self) -> Option<ReadyToken> {
        let index = self.ready_head;
        if index == NO_SLOT {
            return None;
        }
        self.stats.visited += 1;

        let (generation, next) = {
            let slot = self.slots.get_mut(index as usize)?;
            let SlotState::Occupied {
                queued,
                prev_ready,
                next_ready,
                ..
            } = &mut slot.state
            else {
                return None;
            };
            let next = *next_ready;
            *queued = false;
            *prev_ready = NO_SLOT;
            *next_ready = NO_SLOT;
            (slot.generation, next)
        };

        self.ready_head = next;
        if next == NO_SLOT {
            self.ready_tail = NO_SLOT;
        } else if let Some(Slot {
            state: SlotState::Occupied { prev_ready, .. },
            ..
        }) = self.slots.get_mut(next as usize)
        {
            *prev_ready = NO_SLOT;
        }
        self.ready_len -= 1;
        self.stats.popped += 1;

        Some(ReadyToken { index, generation })
    }

    /// Conclude a popped entry's bounded turn, optionally requeueing it at the FIFO tail.
    ///
    /// When `still_ready` is `false`, returns `false` without altering the queue (preserving any
    /// self-wake recorded during the turn, and tolerating cancellation during the turn). When
    /// `still_ready` is `true`, delegates to [`Self::mark_ready`] and increments `stats.requeued`
    /// if the entry is newly queued at the tail.
    pub(crate) fn finish_turn(&mut self, token: ReadyToken, still_ready: bool) -> bool {
        if !still_ready {
            return false;
        }
        let queued = self.mark_ready(token);
        if queued {
            self.stats.requeued += 1;
        }
        queued
    }

    /// Pop up to `max_items` queued tokens in FIFO order into `out`, returning the count popped.
    ///
    /// Reusing a caller-owned `out` buffer keeps draining allocation-free.
    pub(crate) fn drain_ready(&mut self, max_items: usize, out: &mut Vec<ReadyToken>) -> usize {
        let mut count = 0;
        while count < max_items {
            let Some(token) = self.pop_ready() else {
                break;
            };
            out.push(token);
            count += 1;
        }
        count
    }

    fn push_tail(&mut self, index: u32) -> bool {
        let old_tail = self.ready_tail;
        let Some(slot) = self.slots.get_mut(index as usize) else {
            return false;
        };
        let SlotState::Occupied {
            queued,
            prev_ready,
            next_ready,
            ..
        } = &mut slot.state
        else {
            return false;
        };
        *queued = true;
        *prev_ready = old_tail;
        *next_ready = NO_SLOT;

        if old_tail == NO_SLOT {
            self.ready_head = index;
        } else if let Some(Slot {
            state: SlotState::Occupied { next_ready, .. },
            ..
        }) = self.slots.get_mut(old_tail as usize)
        {
            *next_ready = index;
        }
        self.ready_tail = index;
        self.ready_len += 1;
        true
    }

    fn unlink_ready(&mut self, prev: u32, next: u32) {
        if prev == NO_SLOT {
            self.ready_head = next;
        } else if let Some(Slot {
            state: SlotState::Occupied { next_ready, .. },
            ..
        }) = self.slots.get_mut(prev as usize)
        {
            *next_ready = next;
        }

        if next == NO_SLOT {
            self.ready_tail = prev;
        } else if let Some(Slot {
            state: SlotState::Occupied { prev_ready, .. },
            ..
        }) = self.slots.get_mut(next as usize)
        {
            *prev_ready = prev;
        }

        self.ready_len -= 1;
    }

    #[cfg(test)]
    pub(crate) fn set_slot_generation(&mut self, token: ReadyToken, generation: u32) -> bool {
        if let Some(slot) = self.slots.get_mut(token.index as usize)
            && matches!(slot.state, SlotState::Occupied { .. })
        {
            slot.generation = generation;
            true
        } else {
            false
        }
    }
}
