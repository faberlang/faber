//! The interface between the host and native CPU kernels: the packed chunk ABI,
//! its status record, and the one publication path from a native chunk
//! result into a launch's pending writes.
//!
//! A native chunk executor — compiled machine code from the callable-JIT
//! unit on; a mock executor over the same descriptor until then — is called
//! once per chunk with a [`ChunkCall`] and returns a [`ChunkStatus`]. The
//! contract it must keep, which the tests of this module and the runtime
//! pin, is:
//!
//! - **Reads** observe only the launch snapshot bytes each argument's read
//!   view exposes. Writes of other chunks are never visible, whatever the
//!   worker count.
//! - **Direct write targets are the one exception**: when the launch lent a
//!   slot its live buffer (the engine proved the slot's stores disjoint
//!   across chunks and the kernel non-failable), the descriptor's `read`
//!   and `scratch` are the same pointer into the runtime's memory. The body
//!   reads and writes it in place: no snapshot exists, another chunk's
//!   direct stores may be observed, publication records nothing, and a
//!   fatal or refused-recoverable status leaves the direct targets
//!   partially written — the launch fails, but its direct bytes stay.
//! - **Writes** land only in the private scratch of a snapshot write target,
//!   never through a pointer into a live runtime buffer. After the call,
//!   [`run_native_chunk`] publishes, per write target, the element-sized
//!   byte ranges whose bytes differ from the launch snapshot
//!   ([`changed_element_ranges`]), through `LaunchContext::write`. An
//!   unchanged store records nothing; a changed element publishes whole. A
//!   write target whose view is not a whole number of its elements is
//!   refused by name before the body runs: publication is element-sized, so
//!   a trailing partial element has no whole form to publish.
//! - A chunk's cost is proportional to what it can write, not to the size of
//!   the buffers it is bound to. A caller that holds the compiler's lane-write
//!   proof passes the element ranges the chunk's lanes may write
//!   ([`WriteExtents`]); the scratch of such a target is a lazily zeroed
//!   allocation whose pages are touched only where the body stores, only the
//!   proven ranges are seeded from the snapshot, and only they are diffed. A
//!   target with no proven extent is seeded and diffed whole, in one copy
//!   pass and one block-skipping compare pass. A store outside the proven
//!   ranges lands in scratch the wrapper never publishes — the same reliance
//!   on the proof the interpreted engine's mapped capture has. A direct
//!   target needs none of this: its bytes are already where the launch wants
//!   them.
//! - An **access the body cannot prove** is refused before the address is
//!   calculated or dereferenced, as a fatal status. A hardware trap, a
//!   process abort or an unwind is not a CPU launch error channel.
//! - A **recoverable** status names the linear lane and the fault-record
//!   slot. The wrapper publishes the chunk's pre-status writes, stores
//!   `lane + 1` (little-endian `u64` for KIR, `u32` for legacy MIR) into the
//!   record, 0 meaning no fault, for the session to deliver, and marks
//!   the chunk as its launch's last to commit
//!   (`LaunchContext::stop_launch`). A stage that binds a fault record is
//!   never lent a direct target: its recoverable-stop contract relies on
//!   dropping later chunks' recorded writes, which an in-place write cannot
//!   do.
//! - A **fatal** status publishes nothing; the wrapper records nothing and
//!   returns the fault text, so the launch's snapshot writes are dropped and
//!   the buffers stay as they were — direct targets stay as the body left
//!   them, partially written.
//!
//! [`ChunkStatus`] carries a 64-bit lane. [`PackedArg`] is the machine-level
//! argument row (read pointer, scratch pointer, byte length, element width).
//! Nothing else crosses the boundary —
//! no host calls, no runner frames, no process-aborting imports. The lane
//! loop is inside the executor; it receives the chunk's lane interval, not
//! one lane per host call.
//!
//! Recoverable chunk commit order (the prefix rule: chunks after the first
//! throwing chunk record nothing) is applied by the runtime, which commits a
//! launch's chunks in chunk order and drops every chunk after the one that
//! stopped. This module publishes one chunk's result and marks a stopping
//! chunk; it never reorders launches and never retries a faulting call.

use crate::engine::{KernelResult, LaunchContext};
use std::alloc::{Layout, alloc_zeroed};
use std::collections::BTreeMap;
use std::ops::Range;
use std::time::Instant;

/// The element ranges each write target's chunk may write, by launch binding
/// index: the compiler's lane-write proof resolved to this chunk's lanes. A
/// write target with no entry is seeded and diffed whole.
pub type WriteExtents = BTreeMap<usize, Vec<Range<usize>>>;

/// The chunk ended cleanly: every lane of its interval ran.
pub const STATUS_OK: u32 = 0;

/// The chunk stopped at a recoverable site: `detail` names the fault-record
/// slot, `lane` the throwing lane.
pub const STATUS_RECOVERABLE: u32 = 1;

/// The chunk failed: `detail` names the reason, `lane` the lane when one
/// applies.
pub const STATUS_FATAL: u32 = 2;

/// No lane identity applies to a status (an empty or whole-call chunk).
pub const LANE_NONE: u64 = u64::MAX;

/// Fatal reason: an access was refused before it dereferenced anything (a
/// negative or out-of-range element index, a bad vector component).
pub const FATAL_BOUNDS: u32 = 1;

/// Fatal reason: checked integer arithmetic failed, or a division or
/// remainder had a zero divisor.
pub const FATAL_ARITHMETIC: u32 = 2;

/// Fatal reason: the body threw constant text that is no recoverable site's.
pub const FATAL_THROW: u32 = 3;

/// Fatal reason: a gather id was at or past the table's leading-axis extent.
pub const FATAL_GATHER_BOUNDS: u32 = 4;

/// Fatal reason: integer cross-entropy has no positive row weight.
pub const FATAL_CROSS_ENTROPY_ZERO_WEIGHT: u32 = 5;

/// What one native chunk execution concluded, decoded from its status words.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkStatus {
    /// How the chunk ended: `STATUS_OK`, `STATUS_RECOVERABLE` or
    /// `STATUS_FATAL`. Any other word is fatal — this wrapper never
    /// publishes for a record it cannot read.
    pub kind: u32,
    /// The linear lane that raised the status; `LANE_NONE` when no lane
    /// identity applies.
    pub lane: u64,
    /// A recoverable status's fault-record slot, or a fatal status's
    /// `FATAL_*` reason; 0 for `STATUS_OK`.
    pub detail: u32,
}

impl ChunkStatus {
    /// Every lane of the chunk ran.
    #[must_use]
    pub const fn ok() -> Self {
        Self {
            kind: STATUS_OK,
            lane: LANE_NONE,
            detail: 0,
        }
    }

    /// Lane `lane` threw the text of recoverable site `slot`.
    #[must_use]
    pub const fn recoverable(lane: u64, slot: u32) -> Self {
        Self {
            kind: STATUS_RECOVERABLE,
            lane,
            detail: slot,
        }
    }

    /// The chunk failed at `lane` for `reason`.
    #[must_use]
    pub const fn fatal(lane: u64, reason: u32) -> Self {
        Self {
            kind: STATUS_FATAL,
            lane,
            detail: reason,
        }
    }
}

/// How a chunk ended, as the wrapper reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StatusKind {
    Ok,
    Recoverable,
    Fatal,
}

/// An unknown word is fatal: a record this wrapper cannot read must never
/// publish.
fn status_kind(kind: u32) -> StatusKind {
    match kind {
        STATUS_OK => StatusKind::Ok,
        STATUS_RECOVERABLE => StatusKind::Recoverable,
        _ => StatusKind::Fatal,
    }
}

/// One packed argument of a native chunk call — the frozen machine-level
/// descriptor (`#[repr(C)]`: read pointer, scratch pointer, byte length,
/// element width).
///
/// `read` exposes what the body reads: the launch snapshot's bytes.
/// `scratch`, for a write target only, is the private writable copy the
/// body's stores land in; it starts as a copy of `read` and is diffed
/// against it after the call, so an unchanged store records nothing and a
/// changed element publishes whole. A snapshot write target never receives
/// a pointer into a live runtime buffer. The one exception is a direct
/// write target ([`PackedArg::direct`]): the launch lent the slot the live
/// buffer itself, `read` and `scratch` are the same pointer, and nothing is
/// published after the call.
///
/// The fields are the frozen ABI itself and their layout is shared with
/// `radix_mir_clif::kernel::abi::PackedArgRepr` — equal size, alignment and
/// field offsets, pinned by a layout test in `crates/faber` — so a call's
/// rows cross to an entry through a pointer cast, no per-call conversion.
/// Build them through the constructors, which keep the invariants the
/// publication path relies on.
#[repr(C)]
pub struct PackedArg {
    /// What reads observe, `len` bytes.
    pub read: *const u8,
    /// The private scratch of a write target; null for a read-only
    /// argument.
    pub scratch: *mut u8,
    /// The byte length of both views (a write target's scratch has exactly
    /// this length).
    pub len: usize,
    /// The element width of a write target — the unit of publication; 0
    /// marks a read-only argument.
    pub element: u32,
}

impl PackedArg {
    /// A read-only argument over `bytes`.
    #[must_use]
    pub fn read_only(bytes: &[u8]) -> Self {
        Self {
            read: bytes.as_ptr(),
            scratch: std::ptr::null_mut(),
            len: bytes.len(),
            element: 0,
        }
    }

    /// A write target: `scratch` must have `read`'s length, `element` must be
    /// nonzero, and the view must be a whole number of elements.
    ///
    /// # Errors
    /// A scratch length or element width the publication cannot diff
    /// element-wise: a scratch of another length, a zero width, or a view
    /// whose length is not a whole number of `element`-byte elements. The
    /// last is refused rather than truncated: publication is element-sized,
    /// so a trailing partial element has no whole form to publish, and
    /// diffing it would leave the view.
    pub fn target(read: &[u8], scratch: &mut [u8], element: u32) -> Result<Self, String> {
        if scratch.len() != read.len() {
            return Err(format!(
                "scratch is {} B for a {} B view",
                scratch.len(),
                read.len()
            ));
        }
        if element == 0 {
            return Err("element width is zero".to_owned());
        }
        let width =
            usize::try_from(element).map_err(|_| format!("element width {element} overflows"))?;
        if !read.len().is_multiple_of(width) {
            return Err(format!(
                "a {} B view is not a whole number of {width} B elements",
                read.len()
            ));
        }
        Ok(Self {
            read: read.as_ptr(),
            scratch: scratch.as_mut_ptr(),
            len: read.len(),
            element,
        })
    }

    /// A direct write target: the launch lent the slot the live buffer
    /// itself, so `read` and `scratch` are the same pointer into the
    /// runtime's memory and the body writes it in place — no snapshot
    /// exists and nothing is published after the call. A fatal or refused
    /// status leaves the target partially written; the disjoint-store proof
    /// the launch was lent under is what keeps concurrent chunks from
    /// racing.
    ///
    /// # Errors
    /// An element width the publication cannot align to: a zero width, or a
    /// view whose length is not a whole number of `element`-byte elements.
    pub fn direct(target: *mut u8, len: usize, element: u32) -> Result<Self, String> {
        if element == 0 {
            return Err("element width is zero".to_owned());
        }
        let width =
            usize::try_from(element).map_err(|_| format!("element width {element} overflows"))?;
        if !len.is_multiple_of(width) {
            return Err(format!(
                "a {len} B view is not a whole number of {width} B elements"
            ));
        }
        Ok(Self {
            read: target,
            scratch: target,
            len,
            element,
        })
    }

    /// Whether this argument carries a write target's scratch.
    #[must_use]
    pub const fn is_target(&self) -> bool {
        self.element != 0
    }

    /// The bytes reads observe.
    ///
    /// # Safety
    /// The `read` view must still be live: a descriptor is call-scoped and
    /// must not outlive the launch that built it.
    #[must_use]
    pub unsafe fn read_bytes(&self) -> &[u8] {
        // SAFETY: the caller guarantees the read view is live for the call.
        unsafe { std::slice::from_raw_parts(self.read, self.len) }
    }

    /// The write target's private scratch; `None` for a read-only argument.
    ///
    /// # Safety
    /// The same liveness as [`PackedArg::read_bytes`], plus unique access
    /// to the scratch for the duration of the returned borrow.
    #[must_use]
    pub unsafe fn scratch_bytes(&mut self) -> Option<&mut [u8]> {
        if self.scratch.is_null() {
            None
        } else {
            // SAFETY: the caller guarantees the scratch is live and uniquely
            // accessed for the duration of the borrow.
            Some(unsafe { std::slice::from_raw_parts_mut(self.scratch, self.len) })
        }
    }
}

impl std::fmt::Debug for PackedArg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PackedArg")
            .field("read", &self.read)
            .field("scratch", &self.scratch)
            .field("len", &self.len)
            .field("element", &self.element)
            .field("target", &self.is_target())
            .finish()
    }
}

/// One native chunk call: the lane interval the chunk owns and its packed
/// arguments, in launch binding order. The machine-level call passes the
/// lane interval as two u64 words and the arguments as a pointer and count.
/// A call is scoped to one execution: its pointers are valid only while the
/// launch's views are.
pub struct ChunkCall {
    lanes: Range<u64>,
    /// The packed arguments, in launch binding order, over a per-worker
    /// buffer reused across chunks and cleared per call.
    args: Vec<PackedArg>,
}

impl ChunkCall {
    /// The linear lane interval this chunk runs (x fastest), never empty:
    /// the wrapper does not call an executor for an empty chunk.
    #[must_use]
    pub fn lanes(&self) -> Range<u64> {
        self.lanes.clone()
    }

    /// The packed arguments, in launch binding order.
    #[must_use]
    pub fn args(&self) -> &[PackedArg] {
        &self.args
    }

    /// The packed arguments, mutably: an executor reaches its write
    /// targets' scratch through this.
    #[must_use]
    pub fn args_mut(&mut self) -> &mut [PackedArg] {
        &mut self.args
    }

    /// The packed arguments as a raw pointer and count over `PackedArg`
    /// rows, for an executor that passes them to an entry whose row type
    /// shares this frozen `#[repr(C)]` layout through a pointer cast. The
    /// pointer is valid only for the entry call this feeds: the caller must
    /// hold the call exclusively (hence `&mut self`) and keep every view the
    /// rows point at live until the entry returns.
    #[must_use]
    pub fn as_raw_parts(&mut self) -> (*const PackedArg, usize) {
        (self.args.as_ptr(), self.args.len())
    }
}

/// Where one gather site keeps the row extent a gather-bounds fault names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GatherRows {
    /// The launch binding of the table's leading-axis (row) extent scalar.
    Binding(usize),
    /// A row extent at a byte offset in a constants block.
    Constants { binding: usize, offset: usize },
    /// A literal row extent the body compares against.
    Literal(u32),
}

/// Where one gather site keeps the bindings a gather-bounds fault names: the
/// ids vector and the table's leading-axis extent. Host-side metadata, not
/// part of the frozen chunk ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatherSite {
    /// The launch binding of the gather's ids vector.
    pub ids: usize,
    /// The table's leading-axis (row) extent.
    pub rows: GatherRows,
    /// The byte width of one id cell.
    pub id_width: u32,
    /// Whether an id cell is signed, so a negative id is out of range too.
    pub id_signed: bool,
}

/// The ABI facts of one native entry, fixed when the entry is compiled:
/// which launch bindings are write targets, which is the recoverable fault
/// record, and where its gather sites keep their ids and row extent. Nothing
/// else about the launch crosses the boundary; the entry's own code knows its
/// parameter layout.
#[derive(Debug, Clone)]
pub struct NativeSignature {
    /// Per launch binding, in launch order: the element width of a write
    /// target, or `None` for a read-only argument.
    pub element_of: Vec<Option<u32>>,
    /// The launch binding of the recoverable fault record, when the entry
    /// has recoverable sites.
    pub fault_record: Option<usize>,
    /// Whether that record is a KIR fault record (`radix_kir::fault_record_layout`: the
    /// site code, the lane plus one, and two detail words) rather than one `lane + 1` word
    /// per site. A KIR stage binds the first kind; a MIR-compiled body the second.
    pub kir_record: bool,
    /// The entry's gather sites, in lowering order. A gather-bounds fault reads
    /// them to name the id and row extent the host message gives.
    pub gather: Vec<GatherSite>,
}

/// The byte ranges of the `width`-byte elements whose bytes differ between
/// the launch snapshot and the executed bytes, coalesced over adjacent
/// elements only (never spanning an unchanged element). An unchanged
/// element records nothing: a store that lands on the snapshot bytes must
/// not collide with another chunk's identical store, and a vector element's
/// change publishes every component byte, never one component alone.
///
/// Only whole elements count, so the function is total over any two slices: a
/// zero `width`, a view shorter than one element, and a trailing partial
/// element of a view whose length is not a multiple of `width` all record
/// nothing. The native boundary refuses such a write target by name before
/// its body runs ([`PackedArg::target`]); this guard keeps a stray view from
/// panicking as it publishes.
///
/// Shared with the interpreted lane engine, which must keep recording
/// exactly these ranges.
#[must_use]
pub fn changed_element_ranges(before: &[u8], after: &[u8], width: usize) -> Vec<Range<usize>> {
    let mut ranges: Vec<Range<usize>> = Vec::new();
    let Some(whole) = before.len().checked_div(width) else {
        // A zero width names no element.
        return ranges;
    };
    // The elements with a whole counterpart on both sides are compared; an
    // `after` that ends inside a `before` element makes that one element
    // differ (the partial tail cannot equal a whole element).
    let compared = whole.min(after.len() / width);
    match width {
        1 => scan_changed::<1>(before, after, compared, &mut ranges),
        2 => scan_changed::<2>(before, after, compared, &mut ranges),
        4 => scan_changed::<4>(before, after, compared, &mut ranges),
        8 => scan_changed::<8>(before, after, compared, &mut ranges),
        16 => scan_changed::<16>(before, after, compared, &mut ranges),
        _ => scan_changed_dynamic(before, after, width, compared, &mut ranges),
    }
    if compared < whole && after.len() > compared * width {
        push_changed(&mut ranges, compared * width, width);
    }
    ranges
}

/// Bytes compared as one block before elements are looked at one by one: an
/// unchanged block (the common case for a window the body did not write)
/// costs one `memcmp`, not an element loop.
const DIFF_BLOCK_BYTES: usize = 1024;

/// Record the `width`-byte element at `start` as changed, coalescing it with
/// an immediately preceding changed element only.
fn push_changed(ranges: &mut Vec<Range<usize>>, start: usize, width: usize) {
    match ranges.last_mut() {
        Some(last) if last.end == start => last.end = start + width,
        _ => ranges.push(start..start + width),
    }
}

/// `changed_element_ranges` for a fixed element width: the first `elements`
/// elements, block by block, with the per-element compare inlined.
fn scan_changed<const W: usize>(
    before: &[u8],
    after: &[u8],
    elements: usize,
    ranges: &mut Vec<Range<usize>>,
) {
    let block = (DIFF_BLOCK_BYTES / W).max(1);
    let mut element = 0;
    while element < elements {
        let end = (element + block).min(elements);
        let (old, new) = (&before[element * W..end * W], &after[element * W..end * W]);
        if old != new {
            let (old, new) = (old.as_chunks::<W>().0, new.as_chunks::<W>().0);
            for (offset, (old, new)) in old.iter().zip(new).enumerate() {
                if old != new {
                    push_changed(ranges, (element + offset) * W, W);
                }
            }
        }
        element = end;
    }
}

/// The same scan for an element width with no inlined form.
fn scan_changed_dynamic(
    before: &[u8],
    after: &[u8],
    width: usize,
    elements: usize,
    ranges: &mut Vec<Range<usize>>,
) {
    let block = (DIFF_BLOCK_BYTES / width).max(1);
    let mut element = 0;
    while element < elements {
        let end = (element + block).min(elements);
        let (old, new) = (
            &before[element * width..end * width],
            &after[element * width..end * width],
        );
        if old != new {
            for (offset, (old, new)) in old
                .chunks_exact(width)
                .zip(new.chunks_exact(width))
                .enumerate()
            {
                if old != new {
                    push_changed(ranges, (element + offset) * width, width);
                }
            }
        }
        element = end;
    }
}

/// Run one native chunk of `entry` and publish its result into `context`.
///
/// `lanes` is the chunk's lane interval, derived by the caller the same way
/// the interpreted engine derives it: the chunk's workgroups times the
/// block size, clamped to the lane domain. `signature` fixes the entry's
/// ABI at compile time: which launch bindings are write targets (with the
/// element width that publication is aligned to) and which binding is the
/// recoverable fault record. `execute` is the native executor: it receives
/// the packed call, touches only the descriptor's views, and returns a
/// status.
///
/// The order of the checks is part of the contract: the signature is
/// validated against the launch even for an empty chunk; an empty lane
/// interval runs nothing and publishes nothing, like the interpreted
/// engine's idle chunk; then the call is built, refusing data errors before
/// any code runs.
///
/// A status the wrapper cannot honour is refused before it publishes
/// anything: a recoverable status with no fault record, or a lane that does
/// not fit the fault word, leaves the chunk's writes unpublished. A
/// recoverable status that is honoured publishes the chunk's pre-status
/// writes, stores the lane in the fault record, and marks the chunk as its
/// launch's last to commit ([`LaunchContext::stop_launch`]), so the runtime
/// drops every later chunk's writes.
///
/// # Errors
/// The text the runtime records for a fatal status (the executor supplies
/// no text — the entry, lane and reason words are named host-side), and the
/// reasons this wrapper refuses to build or publish a call: a signature
/// that does not match the launch's bindings, a write target on an inline
/// binding or with a zero or unusable width (including a view that is not a
/// whole number of elements), scratch that cannot be reserved, a direct
/// binding on an entry that also has a fault record (a store that already
/// landed cannot be dropped on a fault), a direct view with a zero or
/// unusable width, a recoverable status with no fault record, or a lane
/// that exceeds its record's lane word.
pub fn run_native_chunk(
    context: &mut LaunchContext,
    entry: &str,
    signature: &NativeSignature,
    lanes: Range<u64>,
    execute: impl FnOnce(&mut ChunkCall) -> ChunkStatus,
) -> KernelResult {
    run_native_chunk_within(context, entry, signature, lanes, None, execute)
}

/// [`run_native_chunk`] for a caller that holds the lane-write proof: a write
/// target named in `extents` is seeded, and diffed, only over its proven
/// element ranges, so the chunk's cost follows its own lanes rather than the
/// size of the buffers it is bound to. A target `extents` does not name, and
/// every target when `extents` is `None`, is seeded and diffed whole.
///
/// A range that leaves its target's view, or overflows, is not a proof: that
/// target falls back to its whole view rather than failing the launch.
///
/// # Errors
/// The same refusals as [`run_native_chunk`].
pub fn run_native_chunk_within(
    context: &mut LaunchContext,
    entry: &str,
    signature: &NativeSignature,
    lanes: Range<u64>,
    extents: Option<&WriteExtents>,
    execute: impl FnOnce(&mut ChunkCall) -> ChunkStatus,
) -> KernelResult {
    if signature.element_of.len() != context.arg_count() {
        return Err(format!(
            "kernel `{entry}` binds {} arguments but its native signature names {}",
            context.arg_count(),
            signature.element_of.len()
        ));
    }
    if lanes.is_empty() {
        return Ok(());
    }
    let started = Instant::now();
    // The worker's reusable call buffers, taken out for this call and given
    // back with their capacity after it: a chunk costs no allocator traffic
    // for its argument rows or scratch records. A nested call — none today —
    // takes its own buffer; an error path drops what it took instead.
    let mut scratch = CHUNK_SCRATCH.with(std::cell::Cell::take);
    scratch.clear();
    let mut args = CHUNK_ARGS.with(std::cell::Cell::take);
    args.clear();
    args.reserve(context.arg_count());
    for index in 0..context.arg_count() {
        let width = signature.element_of[index];
        // A lent direct target first: it has no snapshot view, so it takes
        // no Scratch and publishes nothing. An empty placeholder keeps the
        // publication cursor aligned with the write-target order.
        if context.is_direct(index) {
            let Some(width) = width else {
                return Err(format!(
                    "kernel `{entry}` direct write target {index} is a read-only binding"
                ));
            };
            if signature.fault_record.is_some() {
                return Err(format!(
                    "kernel `{entry}` direct write target {index} is on a stage that binds a fault record"
                ));
            }
            // SAFETY: the pointer is live and exclusively this launch's for
            // the whole call, and it is dereferenced only inside the chunk.
            let (base, len) = unsafe { context.direct_target(index) }.ok_or_else(|| {
                format!("kernel `{entry}` direct write target {index} has no live view")
            })?;
            args.push(
                PackedArg::direct(base, len, width)
                    .map_err(|reason| format!("kernel `{entry}` write target {index}: {reason}"))?,
            );
            scratch.push(Scratch {
                bytes: Vec::new(),
                windows: Vec::new(),
            });
            continue;
        }
        // Buffers first: a write target is always a buffer binding; extents
        // and other uniforms arrive as inline bytes.
        let read = if let Ok(read) = context.buffer(index) {
            read
        } else {
            let inline = context.bytes(index)?;
            if width.is_some() {
                return Err(format!(
                    "kernel `{entry}` write target {index} is an inline binding"
                ));
            }
            inline
        };
        match width {
            None => args.push(PackedArg::read_only(read)),
            Some(width) => {
                // A view that is not whole elements is refused by
                // `PackedArg::target`; the windows only matter after it.
                let windows = extents
                    .and_then(|extents| extents.get(&index))
                    .and_then(|ranges| {
                        byte_windows(ranges, usize::try_from(width).ok()?, read.len())
                    });
                let mut owned = Scratch::seeded(read, windows).map_err(|()| {
                    format!(
                        "kernel `{entry}` write target {index} cannot reserve its {} B scratch",
                        read.len()
                    )
                })?;
                args.push(
                    PackedArg::target(read, &mut owned.bytes, width).map_err(|reason| {
                        format!("kernel `{entry}` write target {index}: {reason}")
                    })?,
                );
                scratch.push(owned);
            }
        }
    }
    let first_lane = lanes.start;
    let lane_count = lanes.end - lanes.start;
    let mut call = ChunkCall { lanes, args };
    let run_started = Instant::now();
    context.record_cpu_workspace_setup(elapsed_ns(run_started - started));
    let status = execute(&mut call);
    let published_from = Instant::now();
    let run_ns = elapsed_ns(published_from - run_started);
    // The lanes the body ran: all of them, or those up to the lane that
    // stopped the chunk. The body's own time is what a lane of this entry
    // costs; the seeding and publication around it are per-chunk overhead.
    let ran = match status_kind(status.kind) {
        StatusKind::Recoverable | StatusKind::Fatal if status.lane != LANE_NONE => status
            .lane
            .saturating_sub(first_lane)
            .saturating_add(1)
            .min(lane_count),
        _ => lane_count,
    };
    context.record_cpu_evaluation(ran, run_ns);
    context.record_cpu_native_lanes(ran);
    let published = publish(context, entry, signature, &scratch, status);
    context.record_cpu_write_encode(elapsed_ns(published_from.elapsed()));
    // The buffers return to the worker before the result. Each scratch
    // record's bytes return to [`SCRATCH_POOL`] here, inside the call's
    // scope: a `Scratch` must never drop during thread-local destruction,
    // where its own `drop` could not reach the pool. Only the empty, still
    // capacious Vec is stored.
    scratch.drain(..);
    CHUNK_SCRATCH.with(|slots| slots.set(scratch));
    CHUNK_ARGS.with(|slots| slots.set(std::mem::take(&mut call.args)));
    published
}

fn elapsed_ns(elapsed: std::time::Duration) -> u64 {
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
}

/// Publish what `status` lets the chunk publish.
fn publish(
    context: &mut LaunchContext,
    entry: &str,
    signature: &NativeSignature,
    scratch: &[Scratch],
    status: ChunkStatus,
) -> KernelResult {
    match status_kind(status.kind) {
        StatusKind::Ok => publish_scratch(context, signature, scratch),
        StatusKind::Recoverable => {
            // Everything the status needs is proven before the chunk
            // publishes: a status the launch cannot deliver records nothing.
            let (record, offset, word) = fault_word(context, entry, signature, status)?;
            publish_scratch(context, signature, scratch)?;
            if !word.is_empty() {
                context.write(record, offset, &word)?;
            }
            context.stop_launch();
            Ok(())
        }
        StatusKind::Fatal => {
            // The message names the entry, lane and reason words in prose;
            // the same facts ride the context as named args so the host
            // error carries them structurally, the way `MirLlvmTextProbeError`
            // carries category + args. A gather-bounds fault also names the
            // id and row extent the signature's gather sites record.
            let gather = if status.detail == FATAL_GATHER_BOUNDS {
                gather_fault(context, signature)
            } else {
                None
            };
            record_fatal_facts(context, entry, status);
            if let Some((id, rows)) = gather {
                context.record_fault_fact("id", id.to_string());
                context.record_fault_fact("rows", rows.to_string());
            }
            Err(fatal_message(entry, status, gather))
        }
    }
}

/// One write target's private scratch and the byte windows of it that are
/// seeded from the snapshot and diffed after the call.
struct Scratch {
    /// A full-length buffer: the body addresses it by view offset.
    bytes: Vec<u8>,
    /// The element-aligned byte ranges of `bytes` the wrapper seeded and will
    /// diff, sorted and disjoint. Empty is a proven chunk that writes nothing.
    windows: Vec<Range<usize>>,
}

impl Scratch {
    /// Scratch for `read`. With `windows` only the windows are copied from
    /// the snapshot, and the bytes between them are whatever the worker's
    /// previous chunk left (never read: loads come from the snapshot, and
    /// only the windows are diffed); without, the whole view is copied in one
    /// pass.
    ///
    /// # Errors
    /// The scratch cannot be reserved.
    fn seeded(read: &[u8], windows: Option<Vec<Range<usize>>>) -> Result<Self, ()> {
        let mut bytes = SCRATCH_POOL.with(|pool| pool.borrow_mut().take(read.len()))?;
        let windows = windows.unwrap_or_else(|| std::iter::once(0..read.len()).collect());
        for window in &windows {
            bytes[window.clone()].copy_from_slice(&read[window.clone()]);
        }
        Ok(Self { bytes, windows })
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let bytes = std::mem::take(&mut self.bytes);
        SCRATCH_POOL.with(|pool| pool.borrow_mut().give(bytes));
    }
}

/// The most scratch bytes a worker keeps between chunks.
const SCRATCH_POOL_BYTES: usize = 256 << 20;

/// Scratch buffers a worker thread keeps for its next chunk, so a chunk costs
/// no allocator or page-table traffic per write target. A parked buffer is
/// initialized memory whose contents mean nothing: a user seeds the windows it
/// reads back and nothing else.
#[derive(Default)]
struct ScratchPool {
    parked: Vec<Vec<u8>>,
    bytes: usize,
}

impl ScratchPool {
    /// A buffer of exactly `len` bytes: the smallest parked one that fits, or
    /// a fresh zeroed allocation.
    fn take(&mut self, len: usize) -> Result<Vec<u8>, ()> {
        let fit = self
            .parked
            .iter()
            .enumerate()
            .filter(|(_, parked)| parked.capacity() >= len)
            .min_by_key(|(_, parked)| parked.capacity())
            .map(|(index, _)| index);
        if let Some(index) = fit {
            let mut bytes = self.parked.swap_remove(index);
            self.bytes -= bytes.capacity();
            // Growth within capacity zero-fills only the added tail.
            bytes.resize(len, 0);
            return Ok(bytes);
        }
        zeroed_bytes(len)
    }

    /// Park `bytes` for the next chunk unless the worker already holds its
    /// share.
    fn give(&mut self, bytes: Vec<u8>) {
        if bytes.capacity() == 0 || self.bytes + bytes.capacity() > SCRATCH_POOL_BYTES {
            return;
        }
        self.bytes += bytes.capacity();
        self.parked.push(bytes);
    }
}

thread_local! {
    static SCRATCH_POOL: std::cell::RefCell<ScratchPool> = std::cell::RefCell::new(ScratchPool::default());
    /// A worker's packed-argument rows, reused across chunks and cleared per
    /// call: building a [`ChunkCall`] costs no allocation on the steady
    /// path. Taken out for one call and given back after it.
    static CHUNK_ARGS: std::cell::Cell<Vec<PackedArg>> =
        const { std::cell::Cell::new(Vec::new()) };
    /// A worker's per-write-target scratch records, reused across chunks and
    /// cleared per call; each record's bytes still come from
    /// [`SCRATCH_POOL`].
    static CHUNK_SCRATCH: std::cell::Cell<Vec<Scratch>> =
        const { std::cell::Cell::new(Vec::new()) };
}

/// `len` zero bytes from the allocator's zeroed path, which hands large
/// blocks out as untouched pages instead of writing every byte.
fn zeroed_bytes(len: usize) -> Result<Vec<u8>, ()> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let layout = Layout::array::<u8>(len).map_err(|_| ())?;
    // SAFETY: `layout` has a nonzero size.
    let pointer = unsafe { alloc_zeroed(layout) };
    if pointer.is_null() {
        return Err(());
    }
    // SAFETY: `pointer` is a live allocation of `len` initialized (zero)
    // bytes from the global allocator with `Layout::array::<u8>(len)`, which
    // is the layout a `Box<[u8]>` of `len` bytes frees it with.
    let boxed = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(pointer, len)) };
    Ok(boxed.into_vec())
}

/// The byte windows of a target's proven element ranges, sorted and merged;
/// `None` when a range overflows or leaves the view (not a proof).
fn byte_windows(ranges: &[Range<usize>], width: usize, len: usize) -> Option<Vec<Range<usize>>> {
    let mut windows: Vec<Range<usize>> = Vec::with_capacity(ranges.len());
    for range in ranges.iter().filter(|range| range.start < range.end) {
        let start = range.start.checked_mul(width)?;
        let end = range.end.checked_mul(width)?;
        if end > len {
            return None;
        }
        windows.push(start..end);
    }
    windows.sort_unstable_by_key(|window| window.start);
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(windows.len());
    for window in windows {
        match merged.last_mut() {
            Some(last) if window.start <= last.end => last.end = last.end.max(window.end),
            _ => merged.push(window),
        }
    }
    Some(merged)
}

/// Diff every write target's seeded scratch windows against its launch
/// snapshot and record the changed element-sized ranges as pending writes, in
/// binding order.
fn publish_scratch(
    context: &mut LaunchContext,
    signature: &NativeSignature,
    scratch: &[Scratch],
) -> KernelResult {
    let mut built = 0;
    for (index, width) in signature.element_of.iter().enumerate() {
        let Some(width) = width else {
            continue;
        };
        let owned = &scratch[built];
        built += 1;
        if context.is_direct(index) {
            // The body wrote the live buffer in place; nothing to publish.
            continue;
        }
        let before = context.buffer(index)?;
        let width =
            usize::try_from(*width).map_err(|_| format!("write target {index} width overflows"))?;
        let mut changed: Vec<Range<usize>> = Vec::new();
        for window in &owned.windows {
            let found = changed_element_ranges(
                &before[window.clone()],
                &owned.bytes[window.clone()],
                width,
            );
            changed.extend(
                found
                    .into_iter()
                    .map(|range| window.start + range.start..window.start + range.end),
            );
        }
        for range in changed {
            context.write(index, range.start, &owned.bytes[range])?;
        }
    }
    Ok(())
}

/// The fault record binding, byte offset and word a recoverable status stores:
/// `lane + 1` (the word a device lane stores, 0 meaning no fault) at its
/// site's slot. Read before anything is published, so a status the launch
/// cannot deliver leaves the chunk's writes unpublished.
fn fault_word(
    context: &LaunchContext,
    entry: &str,
    signature: &NativeSignature,
    status: ChunkStatus,
) -> Result<(usize, usize, Vec<u8>), String> {
    let Some(record) = signature.fault_record else {
        return Err(format!(
            "kernel `{entry}` reported a recoverable site but has no fault record"
        ));
    };
    let lane_error = |bits| {
        format!(
            "kernel `{entry}` lane {} exceeds the {bits}-bit fault word",
            status.lane
        )
    };
    let word = status
        .lane
        .checked_add(1)
        .ok_or_else(|| lane_error(if signature.kir_record { 63 } else { 32 }))?;
    let record_bytes = context
        .buffer(record)
        .map_err(|_| format!("kernel `{entry}` fault record {record} is not a buffer binding"))?;
    if signature.kir_record {
        use radix_device_core::runtime::{FAULT_RECORD_BYTES, fault_lane_word};
        const KIR_RECORD_BYTES: usize = FAULT_RECORD_BYTES as usize;
        // The high bit is reserved by the device ABI for arbitration.
        if word > i64::MAX as u64 {
            return Err(lane_error(63));
        }
        if record_bytes.len() < KIR_RECORD_BYTES {
            return Err(format!(
                "kernel `{entry}` fault record {record} holds {} B, fewer than the {KIR_RECORD_BYTES} B of a KIR record",
                record_bytes.len()
            ));
        }
        // Shared-memory shares execute against the same record. A later
        // share still stops at its own first fault, without replacing a
        // smaller lane that already published its site.
        if fault_lane_word(record_bytes).is_some_and(|prior| prior != 0 && prior <= word) {
            return Ok((record, 0, Vec::new()));
        }
        let mut bytes = vec![0; KIR_RECORD_BYTES];
        bytes[..4].copy_from_slice(&status.detail.to_le_bytes());
        bytes[8..16].copy_from_slice(&word.to_le_bytes());
        return Ok((record, 0, bytes));
    }
    let word = u32::try_from(word).map_err(|_| lane_error(32))?;
    let offset = usize::try_from(status.detail)
        .map_err(|_| format!("kernel `{entry}` fault site {} overflows", status.detail))?
        .checked_mul(4)
        .ok_or_else(|| format!("kernel `{entry}` fault site {} overflows", status.detail))?;
    if offset
        .checked_add(4)
        .is_none_or(|end| end > record_bytes.len())
    {
        return Err(format!(
            "kernel `{entry}` fault site {} leaves the {} B fault record {record}",
            status.detail,
            record_bytes.len()
        ));
    }
    Ok((record, offset, word.to_le_bytes().to_vec()))
}

/// The stable reason word of a fatal status's `FATAL_*` detail: the arg a
/// test or tool matches on, where the message renders prose.
#[must_use]
pub fn fatal_reason_word(detail: u32) -> &'static str {
    match detail {
        FATAL_BOUNDS => "out_of_bounds",
        FATAL_ARITHMETIC => "checked_arithmetic",
        FATAL_THROW => "throw_without_recoverable_site",
        FATAL_GATHER_BOUNDS => "gather_out_of_range",
        FATAL_CROSS_ENTROPY_ZERO_WEIGHT => "cross_entropy_zero_weight",
        _ => "unknown",
    }
}

/// The first gather id at or past `rows`, with the row extent beside it.
#[must_use]
pub fn first_out_of_range_gather_id(ids: &[u32], rows: u32) -> Option<(u32, u32)> {
    ids.iter()
        .copied()
        .find(|id| *id >= rows)
        .map(|id| (id, rows))
}

/// The id and row extent a gather-bounds fault names, read from the first
/// gather site whose ids hold an out-of-range value. `None` when no site's
/// facts can be read or every recorded site is in range: the message then
/// keeps its generic text.
fn gather_fault(context: &LaunchContext, signature: &NativeSignature) -> Option<(i128, u32)> {
    for site in &signature.gather {
        let rows = match site.rows {
            GatherRows::Literal(rows) => rows,
            GatherRows::Binding(binding) | GatherRows::Constants { binding, offset: 0 } => {
                let Some(rows) = context
                    .bytes(binding)
                    .ok()
                    .and_then(|bytes| bytes.get(..4))
                    .and_then(|bytes| <[u8; 4]>::try_from(bytes).ok())
                    .map(u32::from_le_bytes)
                else {
                    continue;
                };
                rows
            }
            GatherRows::Constants { binding, offset } => {
                let Some(rows) = context
                    .bytes(binding)
                    .ok()
                    .and_then(|bytes| offset.checked_add(4).and_then(|end| bytes.get(offset..end)))
                    .and_then(|bytes| <[u8; 4]>::try_from(bytes).ok())
                    .map(u32::from_le_bytes)
                else {
                    continue;
                };
                rows
            }
        };
        let Some(ids) = context
            .buffer(site.ids)
            .ok()
            .and_then(|bytes| decode_gather_ids(bytes, site.id_width, site.id_signed))
        else {
            continue;
        };
        if let Some(id) = ids
            .into_iter()
            .find(|id| *id < 0 || *id >= i128::from(rows))
        {
            return Some((id, rows));
        }
    }
    None
}

/// Decode little-endian ids cells into signed-preserving wide values. A cell
/// wider than the supported u32/i32 id domain remains outside every u32 row
/// extent, while negative signed ids keep their negative value for diagnostics.
fn decode_gather_ids(bytes: &[u8], width: u32, signed: bool) -> Option<Vec<i128>> {
    let width = usize::try_from(width).ok()?;
    if width == 0 || !bytes.len().is_multiple_of(width) {
        return None;
    }
    let mut ids = Vec::with_capacity(bytes.len() / width);
    for cell in bytes.chunks_exact(width) {
        let id = match width {
            1 => {
                if signed {
                    i128::from(cell[0] as i8)
                } else {
                    i128::from(cell[0])
                }
            }
            2 => {
                if signed {
                    i128::from(i16::from_le_bytes([cell[0], cell[1]]))
                } else {
                    i128::from(u16::from_le_bytes([cell[0], cell[1]]))
                }
            }
            4 => {
                let raw = <[u8; 4]>::try_from(cell).ok()?;
                if signed {
                    i128::from(i32::from_le_bytes(raw))
                } else {
                    i128::from(u32::from_le_bytes(raw))
                }
            }
            8 => {
                let raw = <[u8; 8]>::try_from(cell).ok()?;
                if signed {
                    i128::from(i64::from_le_bytes(raw))
                } else {
                    i128::from(u64::from_le_bytes(raw))
                }
            }
            _ => return None,
        };
        ids.push(id);
    }
    Some(ids)
}

/// Record a fatal status's structured facts on the chunk's launch context:
/// the entry, the lane when one applies, the stable reason word, and the raw
/// reason detail when the word is `unknown` (the message renders it as
/// `reason {detail}`).
fn record_fatal_facts(context: &mut LaunchContext, entry: &str, status: ChunkStatus) {
    context.record_fault_fact("entry", entry.to_owned());
    if status.lane != LANE_NONE {
        context.record_fault_fact("lane", status.lane.to_string());
    }
    context.record_fault_fact("reason", fatal_reason_word(status.detail));
    if fatal_reason_word(status.detail) == "unknown" {
        context.record_fault_fact("reason_detail", status.detail.to_string());
    }
}

/// The fault text of a fatal status: the executor supplies no text, so the
/// entry, lane and reason words are named here. A gather fault names its id
/// and row extent when `gather` carries them.
///
/// A bounds fault keeps the words of the reflected index sites
/// (`radix_mir::INDEX_FAULT_TEXT`), so the same out-of-range read reads the
/// same on this device as on the interpreter and through a kernel fault
/// record. This crate depends on neither, so the shared words are cited here.
fn fatal_message(entry: &str, status: ChunkStatus, gather: Option<(i128, u32)>) -> String {
    let reason = match status.detail {
        FATAL_BOUNDS => "index out of range".to_owned(),
        FATAL_ARITHMETIC => "checked arithmetic failed".to_owned(),
        FATAL_THROW => "threw without a recoverable site".to_owned(),
        FATAL_CROSS_ENTROPY_ZERO_WEIGHT => "integer cross-entropy has zero total weight".to_owned(),
        FATAL_GATHER_BOUNDS => match gather {
            Some((id, rows)) => {
                format!("tensor gather id {id} is out of range for table rows {rows}")
            }
            None => "tensor gather id is out of range for table rows".to_owned(),
        },
        other => format!("faulted (reason {other})"),
    };
    if status.lane == LANE_NONE {
        format!("kernel `{entry}`: {reason}")
    } else {
        format!("kernel `{entry}` lane {}: {reason}", status.lane)
    }
}

#[cfg(test)]
#[path = "native_test.rs"]
mod tests;
