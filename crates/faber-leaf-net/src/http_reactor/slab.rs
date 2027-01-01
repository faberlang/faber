//! Dense O(1) generational slab, HTTP deadline-heap type alias over
//! [`crate::deadline_heap::DeadlineHeap`], and shrink-on-drain byte buffer queue.

#[cfg(test)]
#[path = "slab_test.rs"]
mod tests;

/// Capacity threshold above which empty/idle buffers release their heap allocation.
pub(crate) const IDLE_SHRINK_THRESHOLD: usize = 64 * 1024;
/// Minimum consumed prefix before [`ByteQueue`] compacts live bytes in place.
const COMPACT_MIN_HEAD: usize = 4096;

/// O(1) generational key identifying a live slot inside a [`Slab`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SlabKey {
    /// Dense slot index.
    pub index: u32,
    /// Generation counter incremented on every removal.
    pub generation: u32,
}

impl SlabKey {
    /// Pack this key into a single `u64` suitable for `kqueue` `udata` or `epoll` `data.u64`.
    pub(crate) const fn pack_token(self) -> u64 {
        ((self.generation as u64) << 32) | (self.index as u64)
    }

    /// Unpack a `u64` reactor token back into a [`SlabKey`].
    pub(crate) const fn unpack_token(token: u64) -> Self {
        let bytes = token.to_le_bytes();
        let index = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let generation = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        Self { index, generation }
    }
}

enum Slot<T> {
    Occupied {
        value: T,
        generation: u32,
    },
    Vacant {
        next_free: Option<u32>,
        generation: u32,
    },
}

/// Dense O(1) generational slab with free-list slot reuse.
pub(crate) struct Slab<T> {
    slots: Vec<Slot<T>>,
    free_head: Option<u32>,
    len: usize,
}

impl<T> Default for Slab<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Slab<T> {
    /// Create an empty slab without pre-allocating slots.
    pub(crate) const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_head: None,
            len: 0,
        }
    }

    /// Create an empty slab with pre-allocated capacity.
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
            free_head: None,
            len: 0,
        }
    }

    /// Number of currently occupied entries.
    #[cfg(test)]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    /// Whether the slab contains zero live entries.
    #[cfg(test)]
    pub(crate) const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Insert `value` and return its generational [`SlabKey`].
    ///
    /// Returns `None` if the slab has already reached `u32::MAX` slots.
    pub(crate) fn insert(&mut self, value: T) -> Option<SlabKey> {
        if let Some(index) = self.free_head {
            let slot = self.slots.get_mut(index as usize)?;
            let Slot::Vacant {
                next_free,
                generation,
            } = *slot
            else {
                return None;
            };
            self.free_head = next_free;
            *slot = Slot::Occupied { value, generation };
            self.len += 1;
            return Some(SlabKey { index, generation });
        }
        let index = u32::try_from(self.slots.len()).ok()?;
        let generation = 0;
        self.slots.push(Slot::Occupied { value, generation });
        self.len += 1;
        Some(SlabKey { index, generation })
    }

    /// Borrow the value associated with `key`, or `None` if absent or stale.
    pub(crate) fn get(&self, key: SlabKey) -> Option<&T> {
        match self.slots.get(key.index as usize)? {
            Slot::Occupied { value, generation } if *generation == key.generation => Some(value),
            Slot::Occupied { .. } | Slot::Vacant { .. } => None,
        }
    }

    /// Mutably borrow the value associated with `key`, or `None` if absent or stale.
    pub(crate) fn get_mut(&mut self, key: SlabKey) -> Option<&mut T> {
        match self.slots.get_mut(key.index as usize)? {
            Slot::Occupied { value, generation } if *generation == key.generation => Some(value),
            Slot::Occupied { .. } | Slot::Vacant { .. } => None,
        }
    }

    /// Remove and return the value associated with `key`, incrementing its slot generation.
    pub(crate) fn remove(&mut self, key: SlabKey) -> Option<T> {
        let slot = self.slots.get_mut(key.index as usize)?;
        let generation = match slot {
            Slot::Occupied { generation, .. } if *generation == key.generation => *generation,
            Slot::Occupied { .. } | Slot::Vacant { .. } => return None,
        };
        let next_gen = generation.wrapping_add(1);
        let prev = std::mem::replace(
            slot,
            Slot::Vacant {
                next_free: self.free_head,
                generation: next_gen,
            },
        );
        self.free_head = Some(key.index);
        self.len -= 1;
        match prev {
            Slot::Occupied { value, .. } => Some(value),
            Slot::Vacant { .. } => None,
        }
    }

    /// Iterate mutably over all live `(SlabKey, &mut T)` pairs.
    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = (SlabKey, &mut T)> {
        self.slots
            .iter_mut()
            .enumerate()
            .filter_map(|(idx, slot)| match slot {
                Slot::Occupied { value, generation } => {
                    let index = u32::try_from(idx).ok()?;
                    Some((
                        SlabKey {
                            index,
                            generation: *generation,
                        },
                        value,
                    ))
                }
                Slot::Vacant { .. } => None,
            })
    }

    #[cfg(test)]
    pub(crate) fn set_slot_generation(&mut self, key: SlabKey, generation: u32) -> bool {
        if let Some(Slot::Occupied {
            generation: slot_gen,
            ..
        }) = self.slots.get_mut(key.index as usize)
        {
            *slot_gen = generation;
            true
        } else {
            false
        }
    }
}

/// Timer category tracked by [`DeadlineHeap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum TimerKind {
    Handshake,
    ReadHeader,
    ReadBody,
    Write,
    Idle,
    Close,
}

/// Per-shard HTTP deadline heap keyed by reactor token and [`TimerKind`].
pub(crate) type DeadlineHeap = crate::deadline_heap::DeadlineHeap<u64, TimerKind>;

/// Release heap backing memory when `buf` is empty and its capacity exceeds `threshold`.
pub(crate) fn shrink_idle_buf(buf: &mut Vec<u8>, threshold: usize) {
    if buf.is_empty() && buf.capacity() > threshold {
        buf.shrink_to_fit();
    }
}

/// FIFO byte queue with amortized O(1) prefix consumption and shrink-on-drain semantics.
#[derive(Clone, Debug, Default)]
pub(crate) struct ByteQueue {
    buf: Vec<u8>,
    head: usize,
}

impl ByteQueue {
    /// Create an empty byte queue.
    pub(crate) const fn new() -> Self {
        Self {
            buf: Vec::new(),
            head: 0,
        }
    }

    /// Number of unread bytes currently buffered.
    pub(crate) const fn len(&self) -> usize {
        self.buf.len().saturating_sub(self.head)
    }

    /// Whether zero unread bytes remain buffered.
    pub(crate) const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Current underlying vector allocation capacity.
    #[cfg(test)]
    pub(crate) const fn capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// View the contiguous slice of unread bytes.
    pub(crate) fn readable(&self) -> &[u8] {
        &self.buf[self.head..]
    }

    /// Append raw bytes to the back of the queue.
    pub(crate) fn push_slice(&mut self, data: &[u8]) {
        if !data.is_empty() {
            self.buf.extend_from_slice(data);
        }
    }

    /// Provide direct mutable access to the underlying buffer for zero-copy serialization.
    pub(crate) fn back_mut(&mut self) -> &mut Vec<u8> {
        &mut self.buf
    }

    /// Advance the read cursor by `n` bytes (clamped to `len()`), compacting or shrinking
    /// oversized allocations when drained.
    pub(crate) fn consume(&mut self, n: usize) {
        let take = n.min(self.len());
        self.head += take;
        if self.head == self.buf.len() {
            self.head = 0;
            self.buf.clear();
            shrink_idle_buf(&mut self.buf, IDLE_SHRINK_THRESHOLD);
        } else if self.head >= COMPACT_MIN_HEAD && self.head >= self.buf.len() / 2 {
            let rem = self.buf.len() - self.head;
            self.buf.copy_within(self.head.., 0);
            self.buf.truncate(rem);
            self.head = 0;
        }
    }

    /// Clear all buffered bytes and shrink if capacity exceeds `IDLE_SHRINK_THRESHOLD`.
    pub(crate) fn clear(&mut self) {
        self.head = 0;
        self.buf.clear();
        shrink_idle_buf(&mut self.buf, IDLE_SHRINK_THRESHOLD);
    }

    /// Shrink an empty queue whose capacity exceeds `threshold`.
    pub(crate) fn shrink_if_idle(&mut self, threshold: usize) {
        if self.is_empty() {
            self.head = 0;
            self.buf.clear();
            shrink_idle_buf(&mut self.buf, threshold);
        }
    }
}
