//! The root arena: one bump allocator owned by the program entry.
//!
//! `main` owns the root arena for the whole program (operator ruling, the
//! hir-c C5 shape): the entry creates it before the incipit runs and releases
//! it after, and every runtime symbol receives it as the hidden first
//! argument, and the entry shim passes it down from the root owner through
//! `faber_clif_incipit`; the arena is reached through what `main` passes,
//! never through a global that functions switch. There is no configuration and no allocator selector. When the
//! later `arena` function regions arrive, a function passes a child arena
//! pointer down instead of the root and nothing else changes.
//!
//! The physical design is the C route's `faber_arena` (`runtime/c/faber.h`):
//! chunks from the system allocator, bump allocation aligned to the chunk
//! alignment, nothing freed while the program runs. Text handles, lists,
//! maps, records, option boxes and every other runtime object live here, so
//! their addresses are stable for the program's life and the release is one
//! sweep at exit.

use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_runtime_contract::trap::TrapKind;
use radix_runtime_contract::trap::text as trap_text;
use std::alloc::{Layout, alloc, dealloc};
use std::cell::{Cell, RefCell, UnsafeCell};
use std::collections::HashMap;

/// One arena chunk: a fixed header followed by `capacity` bump bytes.
struct Chunk {
    previous: *mut Chunk,
    next: *mut Chunk,
    capacity: usize,
    used: usize,
}

/// Arena-resident destructor record for an object with heap-owning fields.
struct DropNode {
    previous: *mut DropNode,
    value: *mut u8,
    drop_value: unsafe fn(*mut u8),
}

/// Header size rounded to the chunk alignment, so the bump base keeps the
/// allocation alignment of the chunk itself.
pub(crate) const HEADER: usize = size_of::<Chunk>().next_multiple_of(CHUNK_ALIGN);
pub(crate) const CHUNK_ALIGN: usize = 16;
/// Fresh-chunk capacity (data bytes), the C route's 64 KiB.
pub(crate) const CHUNK_DATA: usize = 1 << 16;
/// Ceiling for geometric chunk growth on allocation-heavy workloads (4 MiB).
pub(crate) const CHUNK_DATA_MAX: usize = 4 << 20;
/// Maximum number of reusable child arenas cached on a root arena.
pub(crate) const CHILD_POOL_CAP: usize = 8;
/// Maximum retained chunk data capacity (1 MiB) per pooled child arena after reset.
pub(crate) const CHILD_WARM_CAP_BYTES: usize = 1024 * 1024;

/// Smallest recyclable integer-list backing buffer capacity (matches `ArenaBuf::grow`).
pub(crate) const LIST_BUF_MIN_CAP: usize = 4;
/// Largest recyclable integer-list backing buffer capacity (4 MiB at 16 B/cell).
pub(crate) const LIST_BUF_MAX_CAP: usize = CHUNK_DATA_MAX / size_of::<(i32, i64)>();
/// Power-of-two size classes covering `LIST_BUF_MIN_CAP..=LIST_BUF_MAX_CAP`.
pub(crate) const LIST_BUF_CLASSES: usize =
    (LIST_BUF_MAX_CAP.trailing_zeros() - LIST_BUF_MIN_CAP.trailing_zeros() + 1) as usize;
/// Alignment used for pool-managed integer-list buffers (covers cell and free-list link pointer).
pub(crate) const LIST_BUF_ALIGN: usize = CHUNK_ALIGN;

/// Map an exact power-of-two integer-list element capacity to its pool class index.
pub(crate) fn list_buf_class(cap: usize) -> Option<usize> {
    if cap < LIST_BUF_MIN_CAP || cap > LIST_BUF_MAX_CAP || !cap.is_power_of_two() {
        return None;
    }
    Some((cap.trailing_zeros() - LIST_BUF_MIN_CAP.trailing_zeros()) as usize)
}

/// End the run when an allocation cannot be satisfied: the C route's trap
/// text and the program-logic exit class.
#[cold]
pub(crate) fn out_of_memory() -> ! {
    crate::exit_trap(trap_text::OUT_OF_MEMORY, TrapKind::ProgramLogic)
}

/// The layout of one chunk holding `capacity` data bytes: `None` when the
/// header addition overflows, so an impossible arena request lands in the
/// honest out-of-memory trap instead of a wrapped, undersized allocation.
pub(crate) fn chunk_layout(capacity: usize) -> Option<Layout> {
    Layout::from_size_align(HEADER.checked_add(capacity)?, CHUNK_ALIGN).ok()
}

/// Snapshot of test-only [`Arena`] allocation counters.
///
/// Available only under `#[cfg(test)]` or the non-default `test-counters`
/// Cargo feature so production builds carry zero instrumentation.
#[cfg(any(test, feature = "test-counters"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaAllocStats {
    /// Number of `alloc_raw` calls served by this arena.
    pub allocations: usize,
    /// Sum of requested `size` bytes passed to `alloc_raw` (excludes alignment padding).
    pub requested_bytes: usize,
    /// Total bump bytes committed across all chunks (includes alignment padding).
    pub committed_bytes: usize,
    /// Number of backing chunks allocated from the system allocator.
    pub chunk_count: usize,
    /// Sum of data capacities across all allocated chunks (excludes `HEADER`).
    pub chunk_capacity_bytes: usize,
    /// Number of `ArenaBuf` growth reallocations (when previous capacity was nonzero).
    pub buf_reallocations: usize,
    /// Total bytes of initial non-empty `ArenaBuf` allocations (capacity `0 -> N`).
    pub buf_initial_bytes: usize,
    /// Total bytes of superseded `ArenaBuf` backing buffers abandoned on growth
    /// (excludes displaced integer-list buffers returned to the recycling pool).
    pub buf_superseded_bytes: usize,
    /// Total bytes allocated for replacement `ArenaBuf` buffers on growth.
    pub buf_growth_bytes: usize,
    /// Number of displaced integer-list buffers returned to the arena free pool.
    pub list_buf_recycled_count: usize,
    /// Total bytes of displaced integer-list buffers returned to the arena free pool.
    pub list_buf_recycled_bytes: usize,
    /// Number of integer-list buffer requests served from the arena free pool.
    pub list_buf_reused_count: usize,
    /// Total bytes of integer-list buffer requests served from the arena free pool.
    pub list_buf_reused_bytes: usize,
    /// Number of live pool-tracked final integer-list buffers currently retained.
    pub list_buf_live_count: usize,
    /// Total bytes of live pool-tracked final integer-list buffers currently retained.
    pub list_buf_live_bytes: usize,
    /// Number of child-arena scope entries (`arena_enter_child`) on this root.
    pub child_arena_enters: usize,
    /// Number of child-arena scope entries served from `child_pool`.
    pub child_arena_pool_hits: usize,
    /// Number of overflow child chunks freed back to the OS on child reset.
    pub child_overflow_chunks_freed: usize,
    /// Cumulative `alloc_raw` calls served across released child activations.
    pub child_allocations: usize,
    /// Cumulative requested bytes passed to `alloc_raw` across released child activations.
    pub child_requested_bytes: usize,
    /// Peak committed bump bytes observed across released child activations.
    pub child_peak_committed_bytes: usize,
}

#[cfg(any(test, feature = "test-counters"))]
impl ArenaAllocStats {
    /// Field-wise saturating delta from an earlier snapshot `before` to `self`.
    #[must_use]
    pub fn delta_since(self, before: Self) -> Self {
        Self {
            allocations: self.allocations.saturating_sub(before.allocations),
            requested_bytes: self.requested_bytes.saturating_sub(before.requested_bytes),
            committed_bytes: self.committed_bytes.saturating_sub(before.committed_bytes),
            chunk_count: self.chunk_count.saturating_sub(before.chunk_count),
            chunk_capacity_bytes: self
                .chunk_capacity_bytes
                .saturating_sub(before.chunk_capacity_bytes),
            buf_reallocations: self
                .buf_reallocations
                .saturating_sub(before.buf_reallocations),
            buf_initial_bytes: self
                .buf_initial_bytes
                .saturating_sub(before.buf_initial_bytes),
            buf_superseded_bytes: self
                .buf_superseded_bytes
                .saturating_sub(before.buf_superseded_bytes),
            buf_growth_bytes: self
                .buf_growth_bytes
                .saturating_sub(before.buf_growth_bytes),
            list_buf_recycled_count: self
                .list_buf_recycled_count
                .saturating_sub(before.list_buf_recycled_count),
            list_buf_recycled_bytes: self
                .list_buf_recycled_bytes
                .saturating_sub(before.list_buf_recycled_bytes),
            list_buf_reused_count: self
                .list_buf_reused_count
                .saturating_sub(before.list_buf_reused_count),
            list_buf_reused_bytes: self
                .list_buf_reused_bytes
                .saturating_sub(before.list_buf_reused_bytes),
            list_buf_live_count: self
                .list_buf_live_count
                .saturating_sub(before.list_buf_live_count),
            list_buf_live_bytes: self
                .list_buf_live_bytes
                .saturating_sub(before.list_buf_live_bytes),
            child_arena_enters: self
                .child_arena_enters
                .saturating_sub(before.child_arena_enters),
            child_arena_pool_hits: self
                .child_arena_pool_hits
                .saturating_sub(before.child_arena_pool_hits),
            child_overflow_chunks_freed: self
                .child_overflow_chunks_freed
                .saturating_sub(before.child_overflow_chunks_freed),
            child_allocations: self
                .child_allocations
                .saturating_sub(before.child_allocations),
            child_requested_bytes: self
                .child_requested_bytes
                .saturating_sub(before.child_requested_bytes),
            child_peak_committed_bytes: self
                .child_peak_committed_bytes
                .saturating_sub(before.child_peak_committed_bytes),
        }
    }

    /// Total `ArenaBuf` backing bytes allocated (initial plus growth).
    #[must_use]
    pub fn buf_allocated_bytes(self) -> usize {
        self.buf_initial_bytes.saturating_add(self.buf_growth_bytes)
    }

    /// Live `ArenaBuf` backing bytes remaining after subtracting abandoned buffers
    /// (includes idle recycled integer-list pool bytes when recycling is active).
    #[must_use]
    pub fn buf_live_bytes(self) -> usize {
        self.buf_allocated_bytes()
            .saturating_sub(self.buf_superseded_bytes)
    }

    /// Net idle bytes sitting in the recyclable integer-list free lists.
    #[must_use]
    pub fn list_buf_idle_bytes(self) -> usize {
        self.list_buf_recycled_bytes
            .saturating_sub(self.list_buf_reused_bytes)
    }

    /// Non-`ArenaBuf` requested bytes (object headers, text payloads, drop nodes, etc.).
    #[must_use]
    pub fn non_buf_requested_bytes(self) -> usize {
        self.requested_bytes
            .saturating_sub(self.buf_allocated_bytes())
    }
}

/// One program-lifetime bump arena. `UnsafeCell` keeps the bump cursor behind
/// a shared reference; Faber programs on this target are single-threaded
/// (device steps are declined), so no locking is needed.
#[repr(C)]
pub struct Arena {
    pub(crate) call_depth: Cell<usize>,
    current: UnsafeCell<*mut Chunk>,
    drops: UnsafeCell<*mut DropNode>,
    /// Recyclable bump blocks for the collectible tensor host.
    pub(crate) tensor_region: crate::arena_region::Region,
    /// Lazily created in bump storage, with arena-registered drop glue.
    pub(crate) tensors: UnsafeCell<*mut crate::tensor::TensorHost>,
    /// Immutable text-to-character-list snapshots used by text cursor lowering.
    pub(crate) text_char_lists: RefCell<HashMap<usize, *mut crate::List>>,
    /// Cached `TextView` metadata for large (`> 64` B) inline text handles such
    /// as static `.rodata` literals, giving them O(1) `text_len` and shared
    /// lazy `ChunkIndex` without changing the literal layout.
    pub(crate) text_meta: RefCell<HashMap<usize, *const crate::text::TextView>>,
    /// Recycled `inf` slots: a released handle keeps its arena slot and drop
    /// node, holding `Magnus` zero, and the next pooled `inf` reuses both. The
    /// list grows with the largest simultaneously live pooled set, never with
    /// the number of released handles.
    pub(crate) inf_free: RefCell<Vec<*mut crate::magnus::Magnus>>,
    /// Live reference counts of pooled `inf` handles: one per handle the
    /// lowering retains (a copy into a tracked local) on top of the count the
    /// producing call holds. A root handle has no entry, so retaining or
    /// releasing it is a no-op. Entries leave when the count reaches zero.
    pub(crate) inf_refs: RefCell<HashMap<usize, u32>>,
    pub(crate) rational_free: RefCell<Vec<*mut Option<crate::rational_core::Rational>>>,
    pub(crate) rational_refs: RefCell<HashMap<usize, u32>>,
    /// Active display tokens (true, false, none, tuple) installed for this arena's run.
    pub(crate) display_tokens: RefCell<Option<DisplayTokens>>,
    /// Dedicated intrusive free lists for displaced, proven-owned integer-list
    /// backing buffers (`4 << class` elements, 16 B/cell, `LIST_BUF_ALIGN`).
    /// Kept strictly separate from `tensor_region` and unrelated `ArenaBuf` owners.
    list_buf_free: UnsafeCell<[*mut u8; LIST_BUF_CLASSES]>,
    /// Exact provenance map (`ptr -> elem_cap`) for live integer-list buffers
    /// issued by this arena's dedicated pool.
    list_buf_live: RefCell<HashMap<usize, usize>>,
    /// Currently active child arena pointer on root, or null when root itself is active.
    active: Cell<*const Arena>,
    /// Owning stack of live child arenas (active and detached-for-promotion) on root
    /// so `Arena::drop` reclaims them and runs their `DropNode`s on unwind.
    active_stack: RefCell<Vec<Box<Arena>>>,
    /// Capped pool of stable-address reusable child arenas owned by root.
    child_pool: RefCell<Vec<Box<Arena>>>,
    /// Test-only counters for `alloc_raw` and `ArenaBuf` growth; gated behind
    /// `#[cfg(test)]` or the non-default `test-counters` feature.
    #[cfg(any(test, feature = "test-counters"))]
    allocations: Cell<usize>,
    #[cfg(any(test, feature = "test-counters"))]
    requested_bytes: Cell<usize>,
    #[cfg(any(test, feature = "test-counters"))]
    buf_reallocations: Cell<usize>,
    #[cfg(any(test, feature = "test-counters"))]
    buf_initial_bytes: Cell<usize>,
    #[cfg(any(test, feature = "test-counters"))]
    buf_superseded_bytes: Cell<usize>,
    #[cfg(any(test, feature = "test-counters"))]
    buf_growth_bytes: Cell<usize>,
    #[cfg(any(test, feature = "test-counters"))]
    list_buf_recycled_count: Cell<usize>,
    #[cfg(any(test, feature = "test-counters"))]
    list_buf_recycled_bytes: Cell<usize>,
    #[cfg(any(test, feature = "test-counters"))]
    list_buf_reused_count: Cell<usize>,
    #[cfg(any(test, feature = "test-counters"))]
    list_buf_reused_bytes: Cell<usize>,
    #[cfg(any(test, feature = "test-counters"))]
    child_arena_enters: Cell<usize>,
    #[cfg(any(test, feature = "test-counters"))]
    child_arena_pool_hits: Cell<usize>,
    #[cfg(any(test, feature = "test-counters"))]
    child_overflow_chunks_freed: Cell<usize>,
    #[cfg(any(test, feature = "test-counters"))]
    child_allocations: Cell<usize>,
    #[cfg(any(test, feature = "test-counters"))]
    child_requested_bytes: Cell<usize>,
    #[cfg(any(test, feature = "test-counters"))]
    child_peak_committed_bytes: Cell<usize>,
}

#[cfg(test)]
thread_local! {
    static TEST_ARENA: Arena = Arena::new();
}

#[cfg(test)]
pub(crate) fn test_arena_ptr() -> *const Arena {
    TEST_ARENA.with(std::ptr::from_ref)
}

impl Arena {
    pub(crate) fn new() -> Self {
        Self {
            call_depth: Cell::new(0),
            current: UnsafeCell::new(std::ptr::null_mut()),
            drops: UnsafeCell::new(std::ptr::null_mut()),
            tensor_region: crate::arena_region::Region::new(),
            tensors: UnsafeCell::new(std::ptr::null_mut()),
            text_char_lists: RefCell::new(HashMap::new()),
            text_meta: RefCell::new(HashMap::new()),
            inf_free: RefCell::new(Vec::new()),
            inf_refs: RefCell::new(HashMap::new()),
            rational_free: RefCell::new(Vec::new()),
            rational_refs: RefCell::new(HashMap::new()),
            display_tokens: RefCell::new(None),
            list_buf_free: UnsafeCell::new([std::ptr::null_mut(); LIST_BUF_CLASSES]),
            list_buf_live: RefCell::new(HashMap::new()),
            active: Cell::new(std::ptr::null()),
            active_stack: RefCell::new(Vec::new()),
            child_pool: RefCell::new(Vec::new()),
            #[cfg(any(test, feature = "test-counters"))]
            allocations: Cell::new(0),
            #[cfg(any(test, feature = "test-counters"))]
            requested_bytes: Cell::new(0),
            #[cfg(any(test, feature = "test-counters"))]
            buf_reallocations: Cell::new(0),
            #[cfg(any(test, feature = "test-counters"))]
            buf_initial_bytes: Cell::new(0),
            #[cfg(any(test, feature = "test-counters"))]
            buf_superseded_bytes: Cell::new(0),
            #[cfg(any(test, feature = "test-counters"))]
            buf_growth_bytes: Cell::new(0),
            #[cfg(any(test, feature = "test-counters"))]
            list_buf_recycled_count: Cell::new(0),
            #[cfg(any(test, feature = "test-counters"))]
            list_buf_recycled_bytes: Cell::new(0),
            #[cfg(any(test, feature = "test-counters"))]
            list_buf_reused_count: Cell::new(0),
            #[cfg(any(test, feature = "test-counters"))]
            list_buf_reused_bytes: Cell::new(0),
            #[cfg(any(test, feature = "test-counters"))]
            child_arena_enters: Cell::new(0),
            #[cfg(any(test, feature = "test-counters"))]
            child_arena_pool_hits: Cell::new(0),
            #[cfg(any(test, feature = "test-counters"))]
            child_overflow_chunks_freed: Cell::new(0),
            #[cfg(any(test, feature = "test-counters"))]
            child_allocations: Cell::new(0),
            #[cfg(any(test, feature = "test-counters"))]
            child_requested_bytes: Cell::new(0),
            #[cfg(any(test, feature = "test-counters"))]
            child_peak_committed_bytes: Cell::new(0),
        }
    }

    /// Return the currently active allocation arena for this context: the
    /// active child arena when one is installed on root, or `self` otherwise.
    #[inline]
    pub(crate) fn active_arena(&self) -> &Arena {
        let active = self.active.get();
        if active.is_null() {
            self
        } else {
            // SAFETY: `active` is installed only by `arena_enter_child` from a live
            // heap-allocated `Box<Arena>` owned until `arena_release_child` restores `prev`.
            unsafe { &*active }
        }
    }

    /// Return whether `ptr` lies within the live committed bump bytes of one of
    /// `self`'s own chunks (never consults `active_arena()`).
    #[allow(dead_code)] // consumed by TextView.index (#513) and promotion (#515)
    pub(crate) fn owns_ptr(&self, ptr: *const u8) -> bool {
        if ptr.is_null() {
            return false;
        }
        let addr = ptr as usize;
        // SAFETY: single-threaded runtime; chunks at or before `current` via
        // `previous` hold all live committed bytes (`used > 0`).
        let mut chunk = unsafe { *self.current.get() };
        while let Some(found) = unsafe { chunk.as_ref() } {
            let base = chunk as usize + HEADER;
            let end = base.saturating_add(found.used);
            if addr >= base && addr < end {
                return true;
            }
            chunk = found.previous;
        }
        false
    }

    /// Reset a detached child arena for reuse in `root.child_pool`.
    ///
    /// Runs `DropNode`s LIFO, clears all address-keyed caches and free lists,
    /// rolls up test counters into `root`, trims overflow chunks past
    /// `CHILD_WARM_CAP_BYTES`, and rewinds retained warm chunks to `used = 0`.
    fn reset_for_pool(
        &mut self,
        #[cfg_attr(not(any(test, feature = "test-counters")), allow(unused_variables))]
        root: &Arena,
    ) {
        // SAFETY: `self` is detached and exclusively owned; run destructors
        // newest-first while all child chunks remain live.
        let mut node = unsafe { *self.drops.get() };
        unsafe { *self.drops.get() = std::ptr::null_mut() };
        while let Some(found) = unsafe { node.as_mut() } {
            let previous = found.previous;
            unsafe { (found.drop_value)(found.value) };
            node = previous;
        }

        self.text_char_lists.borrow_mut().clear();
        self.text_meta.borrow_mut().clear();
        self.inf_free.borrow_mut().clear();
        self.inf_refs.borrow_mut().clear();
        self.rational_free.borrow_mut().clear();
        self.rational_refs.borrow_mut().clear();
        // SAFETY: exclusive ownership during reset.
        unsafe { *self.list_buf_free.get() = [std::ptr::null_mut(); LIST_BUF_CLASSES] };
        self.list_buf_live.borrow_mut().clear();

        #[cfg(any(test, feature = "test-counters"))]
        {
            let (_, committed_bytes, _) = self.chunk_totals();
            root.child_allocations.set(
                root.child_allocations
                    .get()
                    .saturating_add(self.allocations.get()),
            );
            root.child_requested_bytes.set(
                root.child_requested_bytes
                    .get()
                    .saturating_add(self.requested_bytes.get()),
            );
            root.child_peak_committed_bytes
                .set(root.child_peak_committed_bytes.get().max(committed_bytes));
            self.allocations.set(0);
            self.requested_bytes.set(0);
            self.buf_reallocations.set(0);
            self.buf_initial_bytes.set(0);
            self.buf_superseded_bytes.set(0);
            self.buf_growth_bytes.set(0);
            self.list_buf_recycled_count.set(0);
            self.list_buf_recycled_bytes.set(0);
            self.list_buf_reused_count.set(0);
            self.list_buf_reused_bytes.set(0);
        }

        #[cfg_attr(not(any(test, feature = "test-counters")), allow(unused_variables))]
        let freed = self.reset_and_trim_chunks(CHILD_WARM_CAP_BYTES);
        #[cfg(any(test, feature = "test-counters"))]
        {
            root.child_overflow_chunks_freed
                .set(root.child_overflow_chunks_freed.get().saturating_add(freed));
        }
    }

    /// Rewind chunks from oldest to newest, keeping the oldest prefix whose
    /// total data capacity fits within `warm_cap_bytes` and freeing the rest.
    /// Returns the number of overflow chunks freed back to the OS.
    fn reset_and_trim_chunks(&mut self, warm_cap_bytes: usize) -> usize {
        // SAFETY: exclusive ownership during child reset.
        let mut cursor = unsafe { *self.current.get() };
        if cursor.is_null() {
            return 0;
        }
        while let Some(found) = unsafe { cursor.as_ref() } {
            if found.previous.is_null() {
                break;
            }
            cursor = found.previous;
        }
        let mut first_kept: *mut Chunk = std::ptr::null_mut();
        let mut last_kept: *mut Chunk = std::ptr::null_mut();
        let mut retained = 0_usize;
        let mut freed = 0_usize;
        let mut keeping = true;
        while let Some(found) = unsafe { cursor.as_mut() } {
            let next = found.next;
            if keeping {
                if let Some(new_total) = retained.checked_add(found.capacity)
                    && new_total <= warm_cap_bytes
                {
                    found.used = 0;
                    retained = new_total;
                    if first_kept.is_null() {
                        first_kept = cursor;
                    }
                    last_kept = cursor;
                    cursor = next;
                    continue;
                }
                keeping = false;
            }
            let capacity = found.capacity;
            unsafe {
                dealloc(
                    cursor.cast(),
                    Layout::from_size_align_unchecked(HEADER + capacity, CHUNK_ALIGN),
                );
            }
            freed += 1;
            cursor = next;
        }
        if let Some(last) = unsafe { last_kept.as_mut() } {
            last.next = std::ptr::null_mut();
        }
        unsafe { *self.current.get() = first_kept };
        freed
    }

    /// Test-only: snapshot all arena allocation and `ArenaBuf` growth counters.
    #[cfg(any(test, feature = "test-counters"))]
    #[must_use]
    pub fn alloc_stats(&self) -> ArenaAllocStats {
        let (chunk_count, committed_bytes, chunk_capacity_bytes) = self.chunk_totals();
        let (list_buf_live_count, list_buf_live_bytes) = {
            let live = self.list_buf_live.borrow();
            let count = live.len();
            let bytes = live.values().fold(0_usize, |acc, &cap| {
                acc.saturating_add(cap * size_of::<(i32, i64)>())
            });
            (count, bytes)
        };
        ArenaAllocStats {
            allocations: self.allocations.get(),
            requested_bytes: self.requested_bytes.get(),
            committed_bytes,
            chunk_count,
            chunk_capacity_bytes,
            buf_reallocations: self.buf_reallocations.get(),
            buf_initial_bytes: self.buf_initial_bytes.get(),
            buf_superseded_bytes: self.buf_superseded_bytes.get(),
            buf_growth_bytes: self.buf_growth_bytes.get(),
            list_buf_recycled_count: self.list_buf_recycled_count.get(),
            list_buf_recycled_bytes: self.list_buf_recycled_bytes.get(),
            list_buf_reused_count: self.list_buf_reused_count.get(),
            list_buf_reused_bytes: self.list_buf_reused_bytes.get(),
            list_buf_live_count,
            list_buf_live_bytes,
            child_arena_enters: self.child_arena_enters.get(),
            child_arena_pool_hits: self.child_arena_pool_hits.get(),
            child_overflow_chunks_freed: self.child_overflow_chunks_freed.get(),
            child_allocations: self.child_allocations.get(),
            child_requested_bytes: self.child_requested_bytes.get(),
            child_peak_committed_bytes: self.child_peak_committed_bytes.get(),
        }
    }

    #[cfg(any(test, feature = "test-counters"))]
    fn chunk_totals(&self) -> (usize, usize, usize) {
        let mut count = 0;
        let mut used = 0;
        let mut capacity = 0;
        // SAFETY: single-threaded runtime; walk the live chunk chain in both directions.
        let current = unsafe { *self.current.get() };
        let mut chunk = current;
        while let Some(found) = unsafe { chunk.as_ref() } {
            count += 1;
            used += found.used;
            capacity += found.capacity;
            chunk = found.previous;
        }
        let mut next = unsafe { current.as_ref() }.map_or(std::ptr::null_mut(), |c| c.next);
        while let Some(found) = unsafe { next.as_ref() } {
            count += 1;
            used += found.used;
            capacity += found.capacity;
            next = found.next;
        }
        (count, used, capacity)
    }

    #[cfg(any(test, feature = "test-counters"))]
    pub(crate) fn record_buf_initial(&self, bytes: usize) {
        let target = self.active_arena();
        target
            .buf_initial_bytes
            .set(target.buf_initial_bytes.get().saturating_add(bytes));
    }

    #[cfg(any(test, feature = "test-counters"))]
    fn record_buf_growth(&self, superseded_bytes: usize, growth_bytes: usize) {
        let target = self.active_arena();
        target
            .buf_reallocations
            .set(target.buf_reallocations.get().saturating_add(1));
        target.buf_superseded_bytes.set(
            target
                .buf_superseded_bytes
                .get()
                .saturating_add(superseded_bytes),
        );
        target
            .buf_growth_bytes
            .set(target.buf_growth_bytes.get().saturating_add(growth_bytes));
    }

    #[cfg(any(test, feature = "test-counters"))]
    pub(crate) fn record_buf_growth_recycled(&self, growth_bytes: usize) {
        let target = self.active_arena();
        target
            .buf_reallocations
            .set(target.buf_reallocations.get().saturating_add(1));
        target
            .buf_growth_bytes
            .set(target.buf_growth_bytes.get().saturating_add(growth_bytes));
    }

    #[cfg(any(test, feature = "test-counters"))]
    pub(crate) fn record_buf_reallocation_only(&self) {
        let target = self.active_arena();
        target
            .buf_reallocations
            .set(target.buf_reallocations.get().saturating_add(1));
    }

    #[cfg(any(test, feature = "test-counters"))]
    fn record_list_buf_recycled(&self, bytes: usize) {
        self.list_buf_recycled_count
            .set(self.list_buf_recycled_count.get().saturating_add(1));
        self.list_buf_recycled_bytes
            .set(self.list_buf_recycled_bytes.get().saturating_add(bytes));
    }

    #[cfg(any(test, feature = "test-counters"))]
    fn record_list_buf_reused(&self, bytes: usize) {
        self.list_buf_reused_count
            .set(self.list_buf_reused_count.get().saturating_add(1));
        self.list_buf_reused_bytes
            .set(self.list_buf_reused_bytes.get().saturating_add(bytes));
    }

    /// Pop a recycled `List::items` buffer for power-of-two `cap` or bump-allocate
    /// a fresh slot from the active arena. The caller registers provenance only after all
    /// eligibility checks pass. Returns `(ptr, reused_from_pool)`.
    pub(crate) fn alloc_list_buf_slot(&self, cap: usize) -> (*mut (i32, i64), bool) {
        self.active_arena().alloc_list_buf_slot_local(cap)
    }

    fn alloc_list_buf_slot_local(&self, cap: usize) -> (*mut (i32, i64), bool) {
        let class = list_buf_class(cap).unwrap_or_else(|| out_of_memory());
        let bytes = cap
            .checked_mul(size_of::<(i32, i64)>())
            .unwrap_or_else(|| out_of_memory());
        // SAFETY: single-threaded runtime; free lists hold only blocks allocated
        // by this arena with size `cap * 16 >= 64` and alignment `LIST_BUF_ALIGN`.
        let block = unsafe {
            let head = &mut (*self.list_buf_free.get())[class];
            if head.is_null() {
                std::ptr::null_mut()
            } else {
                let recycled = *head;
                #[allow(clippy::cast_ptr_alignment)] // LIST_BUF_ALIGN >= align_of::<*mut u8>()
                let next = recycled.cast::<*mut u8>().read();
                *head = next;
                recycled
            }
        };
        if !block.is_null() {
            #[cfg(any(test, feature = "test-counters"))]
            self.record_list_buf_reused(bytes);
            #[allow(clippy::cast_ptr_alignment)] // LIST_BUF_ALIGN >= align_of::<(i32, i64)>()
            return (block.cast::<(i32, i64)>(), true);
        }
        let fresh = self.alloc_raw_local(bytes, LIST_BUF_ALIGN);
        #[allow(clippy::cast_ptr_alignment)] // LIST_BUF_ALIGN >= align_of::<(i32, i64)>()
        (fresh.cast::<(i32, i64)>(), false)
    }

    /// Record `(ptr, cap)` as a live recyclable integer-list buffer owned by the active arena.
    pub(crate) fn register_list_buf(&self, ptr: *mut u8, cap: usize) {
        debug_assert!(list_buf_class(cap).is_some());
        self.active_arena()
            .list_buf_live
            .borrow_mut()
            .insert(ptr as usize, cap);
    }

    /// Consume and return the recorded exact capacity for `ptr` if it was issued
    /// by the active arena's pool and has not been invalidated or recycled.
    pub(crate) fn take_list_buf_provenance(&self, ptr: *mut u8) -> Option<usize> {
        if ptr.is_null() {
            return None;
        }
        self.active_arena()
            .list_buf_live
            .borrow_mut()
            .remove(&(ptr as usize))
    }

    /// Remove `ptr` from the live recyclable list-buffer set of the owning arena
    /// (checking active child, `self`, then any outer active children on unwind/nesting)
    /// without returning it to a free list. Safe for untracked pointers.
    pub(crate) fn disqualify_list_buf(&self, ptr: *mut u8) {
        if ptr.is_null() {
            return;
        }
        let addr = ptr as usize;
        let active = self.active.get();
        if !active.is_null() {
            // SAFETY: `active` points to a live child `Box<Arena>` owned by `self.active_stack`.
            if unsafe { &*active }
                .list_buf_live
                .borrow_mut()
                .remove(&addr)
                .is_some()
            {
                return;
            }
        }
        if self.list_buf_live.borrow_mut().remove(&addr).is_some() {
            return;
        }
        if !active.is_null() {
            for child in self.active_stack.borrow().iter().rev() {
                if std::ptr::from_ref(child.as_ref()) != active
                    && child.list_buf_live.borrow_mut().remove(&addr).is_some()
                {
                    return;
                }
            }
        }
    }

    /// Return a proven-owned displaced buffer `(old_ptr, old_cap)` to the active arena's
    /// free list for its exact size class.
    ///
    /// # Safety
    ///
    /// `old_ptr` must have been removed from the active arena's `list_buf_live` with matching
    /// exact capacity `old_cap`, and no live reference or raw backing pointer may
    /// access it after this call.
    pub(crate) unsafe fn push_list_buf_free(&self, old_ptr: *mut u8, old_cap: usize) {
        unsafe {
            self.active_arena()
                .push_list_buf_free_local(old_ptr, old_cap);
        }
    }

    unsafe fn push_list_buf_free_local(&self, old_ptr: *mut u8, old_cap: usize) {
        let Some(class) = list_buf_class(old_cap) else {
            return;
        };
        // SAFETY: single-threaded runtime; `old_ptr` covers `old_cap * 16 >= 64` bytes
        // at alignment `LIST_BUF_ALIGN >= align_of::<*mut u8>()`.
        unsafe {
            let head = &mut (*self.list_buf_free.get())[class];
            #[allow(clippy::cast_ptr_alignment)] // LIST_BUF_ALIGN >= align_of::<*mut u8>()
            old_ptr.cast::<*mut u8>().write(*head);
            *head = old_ptr;
        }
        #[cfg(any(test, feature = "test-counters"))]
        self.record_list_buf_recycled(old_cap * size_of::<(i32, i64)>());
    }

    /// Test-only: how many `alloc_raw` calls this arena has served. A buffer
    /// growth run is exactly one call, so the count bounds reallocations.
    #[cfg(test)]
    pub(crate) fn allocations(&self) -> usize {
        self.allocations.get()
    }

    /// Test-only: how many chunks the arena has allocated.
    #[cfg(test)]
    pub(crate) fn chunk_count(&self) -> usize {
        self.chunk_totals().0
    }

    /// Test-only: total bump bytes currently committed across all chunks.
    #[cfg(test)]
    pub(crate) fn used_bytes(&self) -> usize {
        self.chunk_totals().1
    }

    /// Bump-allocate `len` uninitialized `T` elements aligned to `align_of::<T>()`.
    pub(crate) fn alloc_array<T>(&self, len: usize) -> *mut T {
        let bytes = len
            .checked_mul(size_of::<T>())
            .unwrap_or_else(|| out_of_memory());
        #[allow(clippy::cast_ptr_alignment)] // alloc_raw honors align_of::<T>()
        self.alloc_raw(bytes, align_of::<T>()).cast::<T>()
    }

    /// Borrow a [`crate::text::TextView`] from an arena-allocated text handle.
    ///
    /// # Safety
    ///
    /// `handle` must point to an aligned, live `TextView`.
    #[allow(clippy::cast_ptr_alignment)] // TextView handles are allocated at align_of::<TextView>()
    pub(crate) unsafe fn text_view_ref<'a>(handle: *const u8) -> &'a crate::text::TextView {
        unsafe { &*handle.cast::<crate::text::TextView>() }
    }

    /// Bump-allocate `size` bytes at `align` from the active arena; a new chunk
    /// when the current one cannot serve the request.
    pub(crate) fn alloc_raw(&self, size: usize, align: usize) -> *mut u8 {
        self.active_arena().alloc_raw_local(size, align)
    }

    /// Bump-allocate `size` bytes at `align` directly from `self` (root-owned
    /// storage such as `tensor_region`), bypassing `active_arena()`.
    pub(crate) fn alloc_raw_root(&self, size: usize, align: usize) -> *mut u8 {
        self.alloc_raw_local(size, align)
    }

    fn alloc_raw_local(&self, size: usize, align: usize) -> *mut u8 {
        #[cfg(any(test, feature = "test-counters"))]
        {
            self.allocations.set(self.allocations.get() + 1);
            self.requested_bytes
                .set(self.requested_bytes.get().saturating_add(size));
        }
        debug_assert!(
            align.is_power_of_two(),
            "arena alignment must be a power of two"
        );
        // SAFETY: single-threaded runtime; the cursor is only touched here.
        let current = unsafe { *self.current.get() };
        if let Some(found) = unsafe { bump(current, size, align) } {
            return found;
        }
        // Walk any pre-warmed chunks sitting ahead of `current` (all have `used == 0`).
        let mut tail = current;
        let mut next = unsafe { current.as_ref() }.map_or(std::ptr::null_mut(), |c| c.next);
        while let Some(candidate) = unsafe { next.as_mut() } {
            if let Some(found) = unsafe { bump(next, size, align) } {
                unsafe { *self.current.get() = next };
                return found;
            }
            tail = next;
            next = candidate.next;
        }
        let wanted = size.checked_add(align).unwrap_or_else(|| out_of_memory());
        let base_capacity = unsafe { tail.as_ref() }.map_or(CHUNK_DATA, |chunk| {
            chunk
                .capacity
                .saturating_mul(2)
                .clamp(CHUNK_DATA, CHUNK_DATA_MAX)
        });
        let capacity = base_capacity.max(wanted);
        let layout = chunk_layout(capacity).unwrap_or_else(|| out_of_memory());
        // SAFETY: `layout` has non-zero size. The cast is aligned: the
        // allocation is `CHUNK_ALIGN`, above `align_of::<Chunk>()`.
        #[allow(clippy::cast_ptr_alignment)]
        let chunk = unsafe { alloc(layout) }.cast::<Chunk>();
        if chunk.is_null() {
            out_of_memory();
        }
        // SAFETY: `chunk` addresses one fresh `HEADER + capacity` layout.
        unsafe {
            (*chunk).previous = tail;
            (*chunk).next = std::ptr::null_mut();
            (*chunk).capacity = capacity;
            (*chunk).used = 0;
            if let Some(prev) = tail.as_mut() {
                prev.next = chunk;
            }
            *self.current.get() = chunk;
        }
        // The fresh chunk always serves the request: its base is chunk
        // aligned and its data capacity covers `size + align` of padding.
        unsafe { bump(chunk, size, align) }.unwrap_or_else(|| out_of_memory())
    }

    /// Store one value in the active arena and return its stable address. Values
    /// with drop glue are destroyed exactly once, newest first, while the arena
    /// chunks remain live.
    pub(crate) fn put<T>(&self, value: T) -> *mut T {
        self.active_arena().put_local(value)
    }

    fn put_local<T>(&self, value: T) -> *mut T {
        let slot = self
            .alloc_raw_local(size_of::<T>(), align_of::<T>())
            .cast::<T>();
        // SAFETY: `slot` is freshly allocated for one `T`.
        unsafe { slot.write(value) };
        if std::mem::needs_drop::<T>() {
            #[allow(clippy::cast_ptr_alignment)] // alloc_raw_local honors the requested alignment
            let node = self
                .alloc_raw_local(size_of::<DropNode>(), align_of::<DropNode>())
                .cast::<DropNode>();
            // SAFETY: `node` is fresh and the recorded payload remains live
            // until the arena is dropped or reset. The linked list is arena-resident.
            unsafe {
                node.write(DropNode {
                    previous: *self.drops.get(),
                    value: slot.cast(),
                    drop_value: drop_arena_value::<T>,
                });
                *self.drops.get() = node;
            }
        }
        slot
    }

    /// Store a heap-owning value in the active arena and run its destructor when
    /// that arena drops or resets.
    pub(crate) fn put_drop<T>(&self, value: T) -> *mut T {
        self.put(value)
    }

    /// Store a heap-owning value directly in `self` (root-owned objects such as
    /// `TensorHost`), bypassing `active_arena()`.
    pub(crate) fn put_drop_root<T>(&self, value: T) -> *mut T {
        self.put_local(value)
    }

    /// Store one pooled `inf`: a released slot when one is idle, else a fresh
    /// active-arena slot with its drop obligation. Only the lowering releases
    /// handles whose copies and last uses it has accounted for.
    pub(crate) fn put_inf(&self, value: crate::magnus::Magnus) -> *mut crate::magnus::Magnus {
        self.active_arena().put_inf_local(value)
    }

    fn put_inf_local(&self, value: crate::magnus::Magnus) -> *mut crate::magnus::Magnus {
        match self.inf_free.borrow_mut().pop() {
            Some(slot) => {
                // SAFETY: `slot` is a live arena slot holding a `Magnus` zero
                // left by `release_inf`; the old value is overwritten here.
                unsafe { slot.write(value) };
                slot
            }
            None => self.put_local(value),
        }
    }

    /// Release a pooled `inf` handle: destroy its limbs now and keep the slot
    /// and drop node for reuse. The caller guarantees the handle is pooled and
    /// that no copy of it is read afterwards.
    ///
    /// # Safety
    ///
    /// `handle` came from `put_inf` on the active arena and is not read again after this call.
    pub(crate) unsafe fn release_inf(&self, handle: *mut crate::magnus::Magnus) {
        unsafe { self.active_arena().release_inf_local(handle) };
    }

    unsafe fn release_inf_local(&self, handle: *mut crate::magnus::Magnus) {
        // SAFETY: `handle` addresses a live `Magnus` written by `put_inf`.
        unsafe { handle.drop_in_place() };
        // The linked drop node still points here, so the slot must hold a
        // valid value until the arena drops or resets.
        // SAFETY: as above.
        unsafe { handle.write(crate::magnus::Magnus::zero()) };
        self.inf_free.borrow_mut().push(handle);
    }

    /// Test-only: how many released `inf` slots are idle for reuse.
    #[cfg(test)]
    pub(crate) fn idle_inf_slots(&self) -> usize {
        self.inf_free.borrow().len()
    }

    /// Store a small inline UTF-8 text handle as `[native i64 length][bytes]` in the arena.
    pub(crate) fn put_inline_text(&self, bytes: &[u8]) -> *const u8 {
        let length = i64::try_from(bytes.len()).unwrap_or_else(|_| out_of_memory());
        let size = size_of::<i64>()
            .checked_add(bytes.len())
            .unwrap_or_else(|| out_of_memory());
        let slot = self.alloc_raw(size, align_of::<i64>());
        // SAFETY: `slot` is aligned for the length header and spans the
        // checked header-plus-bytes extent.
        unsafe {
            #[allow(clippy::cast_ptr_alignment)] // alloc_raw honors i64 alignment
            slot.cast::<i64>().write(length);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), slot.add(size_of::<i64>()), bytes.len());
        }
        slot.cast_const()
    }

    /// Allocate a text handle of `total` bytes using `write_bytes` to populate
    /// the contiguous UTF-8 payload.
    ///
    /// Empty and 1-byte ASCII payloads return static handles with zero arena
    /// allocations; `<= 64` B payloads use the compact inline `[len][bytes]`
    /// layout; larger payloads allocate a `TextView` + payload in one arena
    /// block with cached `char_len` and `is_ascii`.
    pub(crate) fn alloc_text_with<F>(&self, total: usize, write_bytes: F) -> *const u8
    where
        F: FnOnce(*mut u8),
    {
        if total == 0 {
            return crate::text::empty_text_handle();
        }
        if total == 1 {
            let mut single = [0_u8; 1];
            write_bytes(single.as_mut_ptr());
            if single[0] < 128 {
                return crate::text::ascii_single_handle(single[0]);
            }
            return self.put_inline_text(&single);
        }
        if total <= crate::text::SMALL_INLINE_TEXT_MAX {
            let length = i64::try_from(total).unwrap_or_else(|_| out_of_memory());
            let size = size_of::<i64>()
                .checked_add(total)
                .unwrap_or_else(|| out_of_memory());
            let slot = self.alloc_raw(size, align_of::<i64>());
            // SAFETY: `slot` is aligned for the length header and spans the
            // checked header-plus-bytes extent.
            unsafe {
                #[allow(clippy::cast_ptr_alignment)] // alloc_raw honors i64 alignment
                slot.cast::<i64>().write(length);
                write_bytes(slot.add(size_of::<i64>()));
            }
            return slot.cast_const();
        }
        let header_size = size_of::<crate::text::TextView>();
        let size = header_size
            .checked_add(total)
            .unwrap_or_else(|| out_of_memory());
        let slot = self.alloc_raw(size, align_of::<crate::text::TextView>());
        // SAFETY: `slot` is aligned for `TextView` and covers `header_size + total` bytes.
        let bytes_ptr = unsafe { slot.add(header_size) };
        write_bytes(bytes_ptr);
        // SAFETY: `write_bytes` initialized all `total` payload bytes at `bytes_ptr`.
        let slice = unsafe { std::slice::from_raw_parts(bytes_ptr, total) };
        let (char_len, is_ascii) = crate::text::count_text_scalars(slice);
        let flags_and_len = crate::text::make_view_flags(total, is_ascii);
        let char_len_i64 = i64::try_from(char_len).unwrap_or_else(|_| out_of_memory());
        // SAFETY: `slot` is aligned for `TextView` and freshly allocated.
        unsafe {
            #[allow(clippy::cast_ptr_alignment)] // alloc_raw honors TextView alignment
            slot.cast::<crate::text::TextView>()
                .write(crate::text::TextView {
                    flags_and_len,
                    ptr: bytes_ptr.cast_const(),
                    char_len: char_len_i64,
                    index: Cell::new(std::ptr::null()),
                    base_scalar: 0,
                    base_byte: 0,
                });
        }
        slot.cast_const()
    }

    /// Store a UTF-8 text handle in the arena (static for empty / 1-byte ASCII,
    /// inline `[len][bytes]` for `<= 64` B, single-allocation `TextView` + bytes
    /// for `> 64` B).
    pub(crate) fn put_text(&self, bytes: &[u8]) -> *const u8 {
        self.alloc_text_with(bytes.len(), |dst| {
            // SAFETY: `dst` covers `bytes.len()` writable bytes and does not alias `bytes`.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
        })
    }

    /// Store a text handle assembled from `parts` as at most one arena allocation.
    ///
    /// WHY: a caller that already holds its pieces writes them straight into
    /// their final arena slot, so the joined bytes are copied once instead of
    /// being staged through a heap buffer first.
    pub(crate) fn put_text_parts(&self, parts: &[&[u8]]) -> *const u8 {
        let mut total = 0_usize;
        for part in parts {
            total = total
                .checked_add(part.len())
                .unwrap_or_else(|| out_of_memory());
        }
        self.alloc_text_with(total, |mut cursor| {
            // SAFETY: `cursor` spans `total` writable bytes and `parts` do not alias it.
            unsafe {
                for part in parts {
                    std::ptr::copy_nonoverlapping(part.as_ptr(), cursor, part.len());
                    cursor = cursor.add(part.len());
                }
            }
        })
    }

    /// Store one `Copy` slice and return its stable address as a fat pointer.
    /// WHY: the text renderers write their buffers straight into arena slots
    /// now, so non-test code no longer stages through `put_slice`; the
    /// chunk-fill tests reach it through `ArenaPointer`.
    #[allow(dead_code)]
    pub(crate) fn put_slice<T: Copy>(&self, items: &[T]) -> *mut [T] {
        if items.is_empty() {
            return std::ptr::slice_from_raw_parts_mut(
                std::ptr::NonNull::<T>::dangling().as_ptr(),
                0,
            );
        }
        let bytes = size_of::<T>()
            .checked_mul(items.len())
            .unwrap_or_else(|| out_of_memory());
        let slot = self.alloc_raw(bytes, align_of::<T>()).cast::<T>();
        // SAFETY: `slot` covers `items.len()` elements and does not alias.
        unsafe { std::ptr::copy_nonoverlapping(items.as_ptr(), slot, items.len()) };
        std::ptr::slice_from_raw_parts_mut(slot, items.len())
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        // Reclaim any un-detached active or detached-for-promotion child arenas
        // LIFO so their `DropNode`s (including `sermo::Slot::drop`) run on unwind
        // before pooled children, root destructors, and root chunks are destroyed.
        self.active.set(std::ptr::null());
        while let Some(child) = self.active_stack.get_mut().pop() {
            drop(child);
        }
        self.child_pool.borrow_mut().clear();
        // SAFETY: single-threaded runtime; destroy heap-owning payloads while
        // their arena storage is live, then release the chunk chain.
        let mut node = unsafe { *self.drops.get() };
        while let Some(found) = unsafe { node.as_mut() } {
            let previous = found.previous;
            unsafe { (found.drop_value)(found.value) };
            node = previous;
        }
        let current = unsafe { *self.current.get() };
        if let Some(found) = unsafe { current.as_mut() } {
            let mut next = found.next;
            while let Some(next_chunk) = unsafe { next.as_mut() } {
                let after = next_chunk.next;
                let capacity = next_chunk.capacity;
                unsafe {
                    dealloc(
                        next.cast(),
                        Layout::from_size_align_unchecked(HEADER + capacity, CHUNK_ALIGN),
                    );
                };
                next = after;
            }
        }
        let mut chunk = current;
        while let Some(found) = unsafe { chunk.as_mut() } {
            let previous = found.previous;
            let capacity = found.capacity;
            unsafe {
                dealloc(
                    chunk.cast(),
                    Layout::from_size_align_unchecked(HEADER + capacity, CHUNK_ALIGN),
                );
            };
            chunk = previous;
        }
    }
}

/// Destroy one arena-resident payload of the concrete type recorded by `put`.
unsafe fn drop_arena_value<T>(value: *mut u8) {
    // SAFETY: `put::<T>` recorded this exact pointer and type.
    unsafe { value.cast::<T>().drop_in_place() };
}

/// Serve one request from `chunk` when its free tail fits, advancing the
/// bump cursor. `None` sends the caller hunting for a new chunk.
///
/// # Safety
///
/// `chunk` must be null or a live chunk of this arena.
unsafe fn bump(chunk: *mut Chunk, size: usize, align: usize) -> Option<*mut u8> {
    let found = (unsafe { chunk.as_mut() })?;
    let base = chunk as usize + HEADER;
    let aligned = base
        .checked_add(found.used)
        .and_then(|cursor| cursor.checked_next_multiple_of(align))?;
    let end = aligned.checked_add(size)?;
    if end > base + found.capacity {
        return None;
    }
    found.used = end - base;
    Some(aligned as *mut u8)
}

/// A growable element buffer backed by the arena: the list, map and record
/// storage. Growth allocates a fresh run of the next capacity and copies, and
/// the abandoned run stays in the arena until release — the C route's list
/// growth (`runtime/c/faber.h`) with the same never-free law.
///
/// The element type is `Copy` because the runtime's buffers hold only scalar
/// and pointer cells; nothing here runs destructors.
#[repr(C)]
pub(crate) struct ArenaBuf<T: Copy> {
    pub(crate) items: *mut T,
    pub(crate) length: usize,
    pub(crate) capacity: usize,
}

impl<T: Copy> ArenaBuf<T> {
    /// The empty buffer; the first push allocates.
    pub(crate) fn new() -> Self {
        Self {
            items: std::ptr::NonNull::<T>::dangling().as_ptr(),
            length: 0,
            capacity: 0,
        }
    }

    /// A buffer of `count` copies of `value`.
    pub(crate) fn filled(arena: *const Arena, count: usize, value: T) -> Self {
        let mut buffer = Self::with_capacity(arena, count);
        // SAFETY: `buffer.items` covers `count` initialized elements after the
        // fill.
        unsafe {
            for slot in 0..count {
                buffer.items.add(slot).write(value);
            }
        }
        buffer.length = count;
        buffer
    }

    /// A buffer holding a copy of `items`, sized exactly.
    pub(crate) fn from_slice(arena: *const Arena, items: &[T]) -> Self {
        let mut buffer = Self::with_capacity(arena, items.len());
        // SAFETY: `buffer.items` covers `items.len()` elements.
        unsafe {
            std::ptr::copy_nonoverlapping(items.as_ptr(), buffer.items, items.len());
        }
        buffer.length = items.len();
        buffer
    }

    /// An uninitialized-capacity buffer; `length` is zero.
    pub(crate) fn with_capacity(arena: *const Arena, capacity: usize) -> Self {
        let buffer = Self::with_capacity_raw(arena, capacity);
        #[cfg(any(test, feature = "test-counters"))]
        if buffer.capacity > 0 {
            arena_ref(arena).record_buf_initial(buffer.capacity * size_of::<T>());
        }
        buffer
    }

    /// Allocate backing storage for `capacity` elements without updating
    /// `ArenaBuf` initial-vs-growth counters (callers record the transition).
    fn with_capacity_raw(arena: *const Arena, capacity: usize) -> Self {
        if capacity == 0 {
            return Self::new();
        }
        let bytes = size_of::<T>()
            .checked_mul(capacity)
            .unwrap_or_else(|| out_of_memory());
        let items = arena_ref(arena)
            .alloc_raw(bytes, align_of::<T>())
            .cast::<T>();
        Self {
            items,
            length: 0,
            capacity,
        }
    }

    /// The live elements.
    pub(crate) fn as_slice(&self) -> &[T] {
        // SAFETY: `items` covers `length` initialized elements.
        unsafe { std::slice::from_raw_parts(self.items, self.length) }
    }

    /// The live elements, mutably.
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: `items` covers `length` initialized elements and no other
        // reference is live.
        unsafe { std::slice::from_raw_parts_mut(self.items, self.length) }
    }

    pub(crate) fn len(&self) -> usize {
        self.length
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// The element capacity of the current run.
    #[cfg(test)]
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(crate) fn clear(&mut self) {
        self.length = 0;
    }

    /// Element at `index`.
    pub(crate) fn get(&self, index: usize) -> Option<T> {
        self.as_slice().get(index).copied()
    }

    /// Overwrite the element at `index`.
    pub(crate) fn set(&mut self, index: usize, value: T) {
        self.as_mut_slice()[index] = value;
    }

    /// Append one element, growing by the C route's doubling (4 first).
    pub(crate) fn push(&mut self, arena: *const Arena, value: T) {
        if self.length == self.capacity {
            self.grow(arena);
        }
        // SAFETY: `items` covers `length + 1` elements after the growth.
        unsafe { self.items.add(self.length).write(value) };
        self.length += 1;
    }

    /// Remove and return the last element.
    pub(crate) fn pop(&mut self) -> Option<T> {
        if self.length == 0 {
            return None;
        }
        self.length -= 1;
        // SAFETY: `length` was a live element and stays within the buffer.
        Some(unsafe { self.items.add(self.length).read() })
    }

    /// Remove and return the element at `index`, shifting the tail left.
    pub(crate) fn remove(&mut self, index: usize) -> T {
        let slice = self.as_mut_slice();
        let value = slice[index];
        slice.copy_within(index + 1.., index);
        self.length -= 1;
        value
    }

    /// Resize: shorter truncates, longer fills with `value`.
    pub(crate) fn resize(&mut self, arena: *const Arena, length: usize, value: T) {
        if length <= self.length {
            self.length = length;
            return;
        }
        if length > self.capacity {
            self.reserve(arena, length);
        }
        // SAFETY: `items` covers `length` elements; the tail is filled here.
        unsafe {
            for slot in self.length..length {
                self.items.add(slot).write(value);
            }
        }
        self.length = length;
    }

    /// Append every element of `items`.
    #[cfg(test)]
    pub(crate) fn extend_from_slice(&mut self, arena: *const Arena, items: &[T]) {
        if items.is_empty() {
            return;
        }
        let wanted = self
            .length
            .checked_add(items.len())
            .unwrap_or_else(|| out_of_memory());
        if wanted > self.capacity {
            self.reserve(arena, wanted);
        }
        // SAFETY: the buffer covers `wanted` elements after the reserve.
        unsafe {
            std::ptr::copy_nonoverlapping(items.as_ptr(), self.items.add(self.length), items.len());
        }
        self.length = wanted;
    }

    /// Reverse the elements in place.
    pub(crate) fn reverse(&mut self) {
        self.as_mut_slice().reverse();
    }

    /// The next capacity: the C route's `faber_collection_next_capacity`.
    fn grow(&mut self, arena: *const Arena) {
        let next = match self.capacity {
            0 => 4,
            capacity if capacity > usize::MAX / 2 => out_of_memory(),
            capacity => capacity * 2,
        };
        self.reserve_exact(arena, next);
    }

    /// Ensure room for `wanted` elements: a fresh run of at least `wanted`,
    /// and of twice the current capacity when that is larger, so repeated
    /// small grows need only logarithmically many runs and copy each live
    /// element a bounded number of times. Overflowed doubling falls back to
    /// the exact demand; the run itself is still checked when allocated.
    pub(crate) fn reserve(&mut self, arena: *const Arena, wanted: usize) {
        let doubled = match self.capacity.checked_mul(2) {
            Some(doubled) if doubled > wanted => doubled,
            _ => wanted,
        };
        self.reserve_exact(arena, doubled);
    }

    /// Move the elements into a fresh run of at least `capacity`.
    fn reserve_exact(&mut self, arena: *const Arena, capacity: usize) {
        let mut fresh = Self::with_capacity_raw(arena, capacity);
        #[cfg(any(test, feature = "test-counters"))]
        if fresh.capacity > 0 {
            let new_bytes = fresh.capacity * size_of::<T>();
            if self.capacity == 0 {
                arena_ref(arena).record_buf_initial(new_bytes);
            } else {
                let old_bytes = self.capacity * size_of::<T>();
                arena_ref(arena).record_buf_growth(old_bytes, new_bytes);
            }
        }
        // SAFETY: both runs cover `length` live elements and do not alias.
        unsafe {
            std::ptr::copy_nonoverlapping(self.items, fresh.items, self.length);
        }
        fresh.length = self.length;
        *self = fresh;
    }
}

fn root_ref(arena: *const Arena) -> &'static Arena {
    // SAFETY: all arena pointers are supplied by the owning program entry and
    // remain live until that entry returns.
    unsafe { arena.as_ref() }.expect("clif runtime: null arena pointer")
}

/// Return the currently active allocation arena for `arena` (active child when
/// one is installed on root, or root itself otherwise).
#[inline]
pub(crate) fn arena_ref(arena: *const Arena) -> &'static Arena {
    root_ref(arena).active_arena()
}

/// Enter a pooled child arena scope on `root`, making the child the active
/// allocation arena. Returns the previous `root.active` pointer (null when
/// root itself was active) to pass back to [`arena_detach_active`].
pub(crate) fn arena_enter_child(root: *const Arena) -> *const Arena {
    let root = root_ref(root);
    let popped = root.child_pool.borrow_mut().pop();
    #[cfg(any(test, feature = "test-counters"))]
    {
        root.child_arena_enters
            .set(root.child_arena_enters.get().saturating_add(1));
        if popped.is_some() {
            root.child_arena_pool_hits
                .set(root.child_arena_pool_hits.get().saturating_add(1));
        }
    }
    let child_box = popped.unwrap_or_else(|| Box::new(Arena::new()));
    let child: *const Arena = {
        let mut stack = root.active_stack.borrow_mut();
        stack.push(child_box);
        match stack.last() {
            Some(entry) => std::ptr::from_ref(entry.as_ref()),
            None => std::ptr::null(),
        }
    };
    root.active.replace(child)
}

/// Restore `root.active` to `prev` and return the detached child arena pointer.
///
/// Split from [`arena_release_child`] so escape promotion can allocate into
/// `prev` while the detached child's storage remains live. Ownership stays in
/// `root.active_stack` until [`arena_release_child`] runs so an unwind during
/// promotion still reclaims the child and executes its `DropNode`s.
pub(crate) fn arena_detach_active(root: *const Arena, prev: *const Arena) -> *const Arena {
    let root = root_ref(root);
    let child = root.active.replace(prev);
    debug_assert!(
        !child.is_null(),
        "arena_detach_active called with no active child arena"
    );
    child
}

/// Reset a detached child arena (LIFO drops, clear address-keyed caches and
/// free lists, roll up test counters, trim overflow chunks past 1 MiB) and
/// return it to `root.child_pool`, or drop it when the pool is full.
pub(crate) fn arena_release_child(root: *const Arena, child: *const Arena) {
    let root_ptr = root;
    let root = root_ref(root);
    debug_assert!(!child.is_null());
    debug_assert_ne!(child, root_ptr, "cannot release root arena to child pool");
    debug_assert_ne!(
        root.active.get(),
        child,
        "child arena must be detached before release"
    );
    let mut child_box = {
        let mut stack = root.active_stack.borrow_mut();
        let idx = stack
            .iter()
            .rposition(|entry| std::ptr::from_ref(entry.as_ref()) == child);
        debug_assert!(
            idx.is_some(),
            "child arena must be owned by root active_stack"
        );
        let Some(idx) = idx else {
            return;
        };
        stack.remove(idx)
    };
    child_box.reset_for_pool(root);
    let mut pool = root.child_pool.borrow_mut();
    if pool.len() < CHILD_POOL_CAP {
        pool.push(child_box);
    }
}

/// Pointer-shaped counterpart of the arena's safe Rust methods for ABI
/// entrypoints, whose hidden context travels as an opaque C pointer.
pub(crate) trait ArenaPointer {
    fn put<T>(self, value: T) -> *mut T;
    fn put_drop<T>(self, value: T) -> *mut T;
    #[allow(dead_code)] // reached by the chunk-fill tests through the trait
    fn put_slice<T: Copy>(self, value: &[T]) -> *mut [T];
    fn put_text(self, value: &[u8]) -> *const u8;
}

impl ArenaPointer for *const Arena {
    fn put<T>(self, value: T) -> *mut T {
        arena_ref(self).put(value)
    }

    fn put_drop<T>(self, value: T) -> *mut T {
        arena_ref(self).put_drop(value)
    }

    fn put_slice<T: Copy>(self, value: &[T]) -> *mut [T] {
        arena_ref(self).put_slice(value)
    }

    fn put_text(self, value: &[u8]) -> *const u8 {
        arena_ref(self).put_text(value)
    }
}

impl<T: Copy + PartialEq> PartialEq for ArenaBuf<T> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Copy + PartialEq> PartialEq<Vec<T>> for ArenaBuf<T> {
    fn eq(&self, other: &Vec<T>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Copy + std::fmt::Debug> std::fmt::Debug for ArenaBuf<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(formatter)
    }
}

impl<T: Copy> std::ops::Deref for ArenaBuf<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy> std::ops::DerefMut for ArenaBuf<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<'a, T: Copy> IntoIterator for &'a ArenaBuf<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a, T: Copy> IntoIterator for &'a mut ArenaBuf<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_mut_slice().iter_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::Arena;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static DROPS: AtomicUsize = AtomicUsize::new(0);

    struct Counted;

    impl Drop for Counted {
        fn drop(&mut self) {
            DROPS.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn arena_drops_owned_values_once() {
        DROPS.store(0, Ordering::SeqCst);
        let arena = Arena::new();
        arena.put(Counted);
        drop(arena);
        assert_eq!(DROPS.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn arena_copy_values_add_no_drop_obligation() {
        let arena = Arena::new();
        arena.put(42_u64);
        // SAFETY: test uses the arena exclusively and observes its drop list.
        assert!(unsafe { *arena.drops.get() }.is_null());
    }

    #[test]
    fn arena_drops_inf_bignum_payload() {
        let arena = Arena::new();
        let handle = crate::inf::__faber_clif_v1_inf_wide(&raw const arena, 0, 1);
        // This value requires Magnus' owned digit storage, released by the
        // arena's registered drop obligation.
        assert_eq!(unsafe { crate::inf::text(handle) }, "18446744073709551616");
        drop(arena);
    }
}

#[cfg(test)]
#[path = "arena_child_test.rs"]
mod arena_child_test;
#[cfg(test)]
#[path = "arena_stats_test.rs"]
mod arena_stats_test;

// Generated AOT code accesses this prefix directly; fail compilation if it moves.
const _: () = assert!(
    std::mem::offset_of!(Arena, call_depth)
        == radix_runtime_contract::clif_shapes::ARENA_CALL_DEPTH_OFFSET as usize
);
