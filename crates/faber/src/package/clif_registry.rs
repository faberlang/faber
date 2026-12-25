//! The tensor registry behind the device bridge, with the root frames that keep it honest.
//!
//! Generated code names a tensor by a nonzero `i64` handle held in a variable. Nothing in the JIT
//! image releases a handle, so the registry collects them itself: a handle stays registered while
//! some generated frame still holds it, or while it is pinned, and every other handle is freed
//! when a collection runs. Freeing drops the registry's reference to the host tensor, which lets
//! the device session release the buffers behind it at its next dispatch, so the session's work
//! follows the live tensors and not every tensor ever created.
//!
//! A handle packs a slot index with that slot's generation, so a handle that outlives its tensor
//! is never mistaken for the tensor that later reuses the slot: the lookup fails and the run ends
//! loudly instead of computing on the wrong data.
//!
//! The roots are published by generated code (see `radix_mir_clif::abi::device::FRAME_ENTER`):
//! each function that holds a tensor opens a frame of words on the root stack, stores the handles
//! it holds there before any call that can collect, and closes the frame when it returns. A handle
//! stored into a runtime aggregate is pinned instead, because the aggregate lives in the run's
//! arena, which nothing frees, and the collector does not scan it.

use std::cell::RefCell;
use std::ptr;
use std::rc::Rc;
use std::sync::Arc;

use radix_mir_values::dense::DenseKind;
use radix_mir_values::value::TensorValue;

/// A host tensor shared with the runner's own value cells.
pub(super) type Tensor = Rc<RefCell<TensorValue>>;

/// Registrations that must pass between collections, however few tensors are live.
const COLLECT_FLOOR: usize = 64;

/// New tensor bytes registered since the last collection that trigger one even before the
/// handle-count threshold is reached.
///
/// PERF: Bounds unreachable host and device staging buffers when many resident model weights
/// keep `survivors` high, while still amortizing a collection over hundreds of megabytes of
/// new allocations.
const COLLECT_BYTES_FLOOR: u64 = 256 * 1024 * 1024;

/// Highest generation whose signed high word stays nonnegative and can be decoded by `unpack`.
const MAX_HANDLE_GENERATION: u32 = i32::MAX as u32;

/// Words on the root stack: eight megabytes of address space, committed only as frames use it.
const ROOT_WORDS: usize = 1 << 20;

/// One registry slot.
struct Entry {
    /// The registered tensor; `None` once freed.
    tensor: Option<Tensor>,
    /// Shared dense backing address accounted for in `backing_counts`, when its footprint is
    /// nonzero. Stored at registration so freeing decrements the exact key that was incremented.
    backing: Option<usize>,
    /// Bumped each time the slot is freed, so an old handle to it stops resolving.
    generation: u32,
    /// Live for the rest of the run.
    pinned: bool,
    /// Reached from a root during the collection in progress.
    marked: bool,
}

/// What a run did with the registry, reported under `--debug`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RegistryStats {
    /// Tensors registered.
    pub(super) created: u64,
    /// Tensors freed by a collection.
    pub(super) freed: u64,
    /// The most tensors registered at once.
    pub(super) peak: usize,
    /// Collections run.
    pub(super) collections: u64,
    /// Tensors registered now.
    pub(super) live: usize,
}

/// Handle-to-tensor registry with generation-checked handles and root-driven collection.
pub(super) struct TensorRegistry {
    entries: Vec<Entry>,
    /// Indexes of freed entries, reused before the table grows.
    free: Vec<usize>,
    /// The handle of each registered tensor by allocation address, so a tensor that crosses the
    /// bridge again keeps its handle. An entry is removed when its tensor is freed, so a reused
    /// address never finds a stale handle.
    handles: handroll::FxHashMap<usize, i64>,
    /// Live handle counts per nonzero dense backing address, so zero-copy views sharing an
    /// already-registered backing do not repeatedly charge its full byte footprint.
    backing_counts: handroll::FxHashMap<usize, usize>,
    /// Tensors registered after the last collection.
    registered_since_collection: usize,
    /// Approximate bytes of distinct tensor backings registered after the last collection.
    registered_bytes_since_collection: u64,
    /// Tensors that survived the last collection.
    survivors: usize,
    stats: RegistryStats,
}

impl TensorRegistry {
    pub(super) fn new() -> Self {
        Self {
            entries: Vec::new(),
            free: Vec::new(),
            handles: handroll::FxHashMap::default(),
            backing_counts: handroll::FxHashMap::default(),
            registered_since_collection: 0,
            registered_bytes_since_collection: 0,
            survivors: 0,
            stats: RegistryStats::default(),
        }
    }

    /// The handle for a tensor, registering it the first time it crosses the bridge.
    pub(super) fn handle(&mut self, tensor: &Tensor) -> i64 {
        let address = Rc::as_ptr(tensor) as usize;
        if let Some(handle) = self.handles.get(&address) {
            return *handle;
        }
        let (backing, footprint) = tensor_backing_and_footprint(tensor);
        let index = if let Some(index) = self.free.pop() {
            self.entries[index].tensor = Some(Rc::clone(tensor));
            self.entries[index].backing = backing;
            self.entries[index].pinned = false;
            index
        } else {
            self.entries.push(Entry {
                tensor: Some(Rc::clone(tensor)),
                backing,
                generation: 1,
                pinned: false,
                marked: false,
            });
            self.entries.len() - 1
        };
        let handle = pack(index, self.entries[index].generation);
        self.handles.insert(address, handle);
        if let Some(backing) = backing {
            let count = self.backing_counts.entry(backing).or_insert(0);
            if *count == 0 {
                self.registered_bytes_since_collection = self
                    .registered_bytes_since_collection
                    .saturating_add(footprint);
            }
            *count += 1;
        }
        self.registered_since_collection += 1;
        self.stats.created += 1;
        self.stats.live += 1;
        self.stats.peak = self.stats.peak.max(self.stats.live);
        handle
    }

    /// The tensor a handle names, or `None` for a handle that was never issued or has been freed.
    pub(super) fn get(&self, handle: i64) -> Option<Tensor> {
        self.entry_index(handle)
            .and_then(|index| self.entries[index].tensor.clone())
    }

    /// Keep a tensor for the rest of the run; the zero handle (no tensor) is accepted and ignored.
    /// Returns whether the handle was acceptable.
    pub(super) fn pin(&mut self, handle: i64) -> bool {
        if handle == 0 {
            return true;
        }
        match self.entry_index(handle) {
            Some(index) if self.entries[index].tensor.is_some() => {
                self.entries[index].pinned = true;
                true
            }
            _ => false,
        }
    }

    /// Whether enough tensors or bytes were registered since the last collection to make one
    /// worthwhile: either as many handles as survived it (and at least [`COLLECT_FLOOR`]), or at
    /// least [`COLLECT_BYTES_FLOOR`] of new distinct tensor backings.
    pub(super) fn collection_due(&self) -> bool {
        self.registered_since_collection >= COLLECT_FLOOR.max(self.survivors)
            || (self.registered_since_collection >= 1
                && self.registered_bytes_since_collection >= COLLECT_BYTES_FLOOR)
    }

    /// Free every unpinned tensor that no root names.
    ///
    /// Roots that are not live handles (zero, stale words in a frame, handles of freed tensors)
    /// name nothing and are skipped.
    pub(super) fn collect(&mut self, roots: impl IntoIterator<Item = i64>) {
        for root in roots {
            if let Some(index) = self.entry_index(root) {
                self.entries[index].marked = true;
            }
        }
        for (index, entry) in self.entries.iter_mut().enumerate() {
            let reachable = std::mem::take(&mut entry.marked);
            let Some(tensor) = entry.tensor.as_ref() else {
                continue;
            };
            if reachable || entry.pinned {
                continue;
            }
            self.handles.remove(&(Rc::as_ptr(tensor) as usize));
            entry.tensor = None;
            if let Some(backing) = entry.backing.take()
                && let Some(count) = self.backing_counts.get_mut(&backing)
            {
                *count -= 1;
                if *count == 0 {
                    self.backing_counts.remove(&backing);
                }
            }
            if let Some(generation) = entry
                .generation
                .checked_add(1)
                .filter(|generation| *generation <= MAX_HANDLE_GENERATION)
            {
                entry.generation = generation;
                self.free.push(index);
            }
            self.stats.freed += 1;
            self.stats.live -= 1;
        }
        self.registered_since_collection = 0;
        self.registered_bytes_since_collection = 0;
        self.survivors = self.stats.live;
        self.stats.collections += 1;
    }

    pub(super) fn stats(&self) -> RegistryStats {
        self.stats
    }

    fn entry_index(&self, handle: i64) -> Option<usize> {
        let (index, generation) = unpack(handle)?;
        self.entries
            .get(index)
            .filter(|entry| entry.generation == generation)
            .map(|_| index)
    }
}

/// Estimate a tensor's shared backing address and memory footprint in bytes.
///
/// Accounts for both materialized host storage (`backing_bytes`) and deferred-zero storage
/// (`FreshZeros` and `FreshRecordZeros`), which holds zero host bytes yet can back a large device
/// buffer. Returns `(None, 0)` when the cell is already mutably borrowed.
fn tensor_backing_and_footprint(tensor: &Tensor) -> (Option<usize>, u64) {
    let Ok(value) = tensor.try_borrow() else {
        return (None, 0);
    };
    let data = &value.data;
    let bytes = if data.is_deferred_zeros() {
        let elem_bytes = data
            .kind()
            .map(DenseKind::width)
            .or_else(|| data.record_size())
            .unwrap_or(0);
        u64::try_from(data.len().saturating_mul(elem_bytes)).unwrap_or(u64::MAX)
    } else {
        u64::try_from(data.backing_bytes()).unwrap_or(u64::MAX)
    };
    let backing = (bytes > 0).then_some(Arc::as_ptr(data) as usize);
    (backing, bytes)
}

/// A handle: the slot's generation above, its one-based index below, so zero is never issued.
fn pack(index: usize, generation: u32) -> i64 {
    (i64::from(generation) << 32) | (index as i64 + 1)
}

fn unpack(handle: i64) -> Option<(usize, u32)> {
    let index = usize::try_from(handle & 0xFFFF_FFFF).ok()?.checked_sub(1)?;
    let generation = u32::try_from(handle >> 32).ok()?;
    Some((index, generation))
}

/// The words generated code publishes its tensor handles in, one frame per live function.
///
/// Generated code writes the words through the addresses `enter` returned, so the storage is held
/// as a raw allocation and every access goes through its pointer.
pub(super) struct RootStack {
    base: *mut i64,
    top: usize,
    frames: Vec<usize>,
}

impl RootStack {
    pub(super) fn new() -> Self {
        let words = vec![0i64; ROOT_WORDS].into_boxed_slice();
        Self {
            base: Box::into_raw(words).cast::<i64>(),
            top: 0,
            frames: Vec::new(),
        }
    }

    /// Open a zeroed frame of `count` words and return its address, or `None` when the stack is
    /// exhausted.
    pub(super) fn enter(&mut self, count: usize) -> Option<*mut i64> {
        let end = self
            .top
            .checked_add(count)
            .filter(|end| *end <= ROOT_WORDS)?;
        // SAFETY: `top..end` is inside the allocation, checked above.
        let frame_start = self.top;
        let frame = unsafe {
            let frame = self.base.add(frame_start);
            ptr::write_bytes(frame, 0, count);
            frame
        };
        self.top = end;
        self.frames.push(frame_start);
        Some(frame)
    }

    /// Close the frame returned at `base` and every frame above it. An address that is not an
    /// open frame base closes nothing.
    pub(super) fn leave(&mut self, base: *mut i64) {
        let start = self.base as usize;
        let address = base as usize;
        let Some(offset) = address
            .checked_sub(start)
            .filter(|offset| offset % size_of::<i64>() == 0)
            .map(|offset| offset / size_of::<i64>())
        else {
            return;
        };
        let Some(frame) = self.frames.iter().rposition(|&frame| frame == offset) else {
            return;
        };
        self.top = offset;
        self.frames.truncate(frame);
    }

    /// Every published word.
    pub(super) fn words(&self) -> impl Iterator<Item = i64> + '_ {
        // SAFETY: `index < top <= ROOT_WORDS`, inside the allocation; the volatile read keeps the
        // compiler from assuming that no generated code wrote the word since this stack did.
        (0..self.top).map(|index| unsafe { self.base.add(index).read_volatile() })
    }
}

impl Drop for RootStack {
    fn drop(&mut self) {
        // SAFETY: `base` is the allocation `new` leaked, of exactly `ROOT_WORDS` words.
        drop(unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(self.base, ROOT_WORDS)) });
    }
}

#[cfg(test)]
#[path = "clif_registry_test.rs"]
mod tests;
