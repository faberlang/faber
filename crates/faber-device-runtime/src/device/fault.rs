//! Device fault records and deferred delivery for `session_dispatch`.
//!
//! The dispatcher installs per-entry `FaultSite` reflection before launching.
//! Each faultable launch binds an aligned record in a lazily allocated arena;
//! site IDs are word indices and holes remain zero. Producers use zero-aware
//! minimum recording of nonzero `lane + 1` words: zero means no fault, not
//! lane zero. This module reads those words; it does not implement the device
//! atomics or choose when execution must synchronize.
//!
//! The caller delivers before a new record would exhaust the arena, reserves
//! and binds a record, then enqueues it only after encoding succeeds. Site
//! tables must stay consistent until queued launches are delivered. Delivery
//! selects the earliest enqueued faulting launch, then its lowest recorded
//! lane (lowest slot breaks a tie). Unrecognized sites fail as fatal faults;
//! recoverable text and owner tags are returned for the runner to route.
//!
//! A launch whose kernel KIR prints binds a KIR fault record instead
//! ([`radix_kir::fault_record_layout`]): a `u32` code, the lowest faulting lane
//! plus one (zero means no fault) and the detail as `u64`s. A code with the top bit set is a fatal class (`FAULT_FATAL_BOUNDS`,
//! `FAULT_FATAL_ARITHMETIC`, `FAULT_FATAL_GATHER_BOUNDS` and
//! `FAULT_FATAL_GATHER_SIGNED_BOUNDS`) delivered with the
//! fixed texts below; any other code is a site number of the entry's reflected
//! table, delivered as that site.
//!
//! Delivery reads the used arena range through the session and attempts to
//! zero it for reuse, without submitting a separate explicit launch. Session
//! allocation/read/write failures propagate as host errors; fatal records are
//! converted to structured runner errors without printing diagnostics here.
//! The pending queue is consumed even on read/write failure, so delivery is
//! not retryable. `take_arena` transfers the handle for dispatcher cleanup;
//! this module neither releases it itself nor accesses files or processes.

use super::device_error;
use radix::module::lexer::Span;
use radix_device_core::error::{E_DEVICE_OUT_OF_MEMORY, HostError, HostResult};
use radix_device_core::runtime::{
    BUFFER_BINDING_ALIGNMENT_BYTES, FAULT_RECORD_BYTES, LaunchId, fault_lane_word,
};
use radix_device_core::session::{DeviceSession, SessionHandle};
use radix_mir::MirFunctionId;
use radix_mir_values::RunnerError;
use std::collections::BTreeMap;

/// Preferred maximum bytes of the fault arena (4 MiB). With 16-byte records
/// for up to four slots each, this holds 262 144 launches between delivery
/// points (131 072 launches for 32-byte KIR records), avoiding mid-decode
/// pipeline drains on 100k+ launch sequences. A recoverable allocation OOM
/// causes aligned halvings until a size large enough for one record succeeds
/// or no such size remains. The successful size is the delivery limit: at
/// capacity the dispatcher delivers early rather than wrapping onto records
/// that have not yet been consumed.
pub const FAULT_ARENA_BYTES: u64 = 4 << 20;

/// What a fault site does when it fires.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FaultKind {
    /// A fatal result that the dispatcher uses to fail the run with
    /// `E_DEVICE_KERNEL_FAULT`; constructing this value alone does not exit.
    Fatal,
    /// Delivers the text as a value the caller can route (a `fac omnia` handler).
    Recoverable(String),
}

/// One fault site of a kernel, as the artifact's reflection reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FaultSite {
    /// Slot index of the site in its kernel's launch record: the number the
    /// device code uses for recording. IDs must be unique within the entry
    /// and less than `u32::MAX`; the channel does not validate reflection.
    pub id: u32,
    /// What the site does when it fires.
    pub kind: FaultKind,
    /// The constant message used for fatal delivery. Recoverable delivery
    /// instead uses the string inside `kind`; this separate field is not
    /// consulted on that path.
    pub text: String,
}

/// One queued launch of a kernel that has fault sites: everything needed to
/// read its record back at a delivery point and attribute a fault.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchRecord {
    /// Launch order within the dispatcher; enqueue assigns increasing values.
    /// Delivery walks queue order rather than sorting on this field.
    pub seq: u64,
    /// MIR function of the kernel that launched (identity for the caller).
    pub function: MirFunctionId,
    /// Entry name of the kernel; the key of its site table.
    pub entry: String,
    /// Source span of the call that made the launch; the span of any fault
    /// it delivers.
    pub call_span: Span,
    /// First byte of this launch's record inside the fault arena.
    pub record_offset: u64,
    /// `u32` slots in this launch's record, including unused site-ID holes;
    /// alignment padding after these slots is not inspected.
    pub n_sites: u32,
    /// Whether the record is a KIR fault record (see the module docs) rather
    /// than one slot per reflected site.
    pub kir: bool,
    /// The device launch ids the record covers; carried on a fatal fault so
    /// the error names the launches that faulted.
    pub launch_ids: Vec<LaunchId>,
    /// The runner's open handled block when the launch was made: the block a
    /// recoverable fault routes back to. `None` when no handler was open, so
    /// a recoverable fault has no owner to receive it.
    pub owner: Option<u64>,
    /// One-based source-level call ordinal of the dispatch that enqueued this
    /// launch. `None` for a launch made by a bridge that dispatches directly
    /// rather than through the runner; a fatal fault then carries no `call`
    /// fact instead of a fabricated one.
    pub call: Option<u64>,
}

/// The first fault found at a delivery point.
#[derive(Debug, Clone)]
pub enum Delivered {
    /// A fatal site fired: the error to fail the run with.
    Fatal(RunnerError),
    /// A recoverable site fired: its `text`, and the `launch` that fired it
    /// (the launch carries the owner block the fault routes to), for the
    /// caller to hand to the program's handler. `text` is the recoverable
    /// kind's payload, not necessarily the separate `FaultSite::text` field;
    /// `launch` is an owned copy of the queue record. `owner = None` is
    /// preserved here and must be handled by the caller's routing policy.
    Recoverable {
        text: String,
        launch: LaunchRecord,
        /// Zero-based logical lane that selected this fault.
        lane: u64,
    },
}

/// Where one launch's record sits in the arena: the outcome of
/// `FaultChannel::reserve`, handed back to `FaultChannel::enqueue` once the
/// launch is encoded. Non-`Copy` so one reservation cannot be accidentally
/// enqueued twice.
#[derive(Debug)]
pub(super) struct Reservation {
    /// Session handle of the fault arena.
    pub arena: SessionHandle,
    /// First byte of the record inside the arena.
    pub offset: u64,
    /// Length of the record in bytes.
    pub size: u64,
    /// `u32` slots in the record.
    pub n_sites: u32,
    /// Whether the record is a KIR fault record.
    pub kir: bool,
}

/// The KIR record's size in `u32` words, including padding.
const KIR_RECORD_WORDS: u32 = (FAULT_RECORD_BYTES / 4) as u32;

/// The text of a fatal bounds fault (the same words the reflected index
/// sites carry).
const BOUNDS_TEXT: &str = radix_mir::INDEX_FAULT_TEXT;

/// The text of a fatal arithmetic fault: a trapping store whose value does
/// not fit its cell, a zero divisor, or a domain error of a math function.
const ARITHMETIC_TEXT: &str =
    "arithmetic fault (a value outside its range, a zero divisor or a math domain error)";

/// The text of a fatal gather bounds fault with no facts in the record (the
/// generic words the host's gather refusal carries).
const GATHER_TEXT: &str = "tensor gather id is out of range for table rows";

/// The text and named facts of a fatal gather bounds fault, from the record's
/// 64-bit detail: the gather lowering packs the table's row extent biased by
/// one into the high half and the offending id into the low half, so a zero
/// high half stays a record without facts and keeps the generic text. The
/// signed fault class interprets the low word as `i32`; the original class
/// preserves its `u32` interpretation. The fact names match the CPU device's
/// gather fault (`id`, `rows`).
fn gather_bounds_text(detail: u64, signed_id: bool) -> (String, Vec<(&'static str, String)>) {
    let biased = detail >> 32;
    if biased == 0 {
        return (GATHER_TEXT.to_owned(), Vec::new());
    }
    let id_word = u32::try_from(detail & 0xffff_ffff).unwrap_or_default();
    let id = if signed_id {
        (id_word as i32).to_string()
    } else {
        id_word.to_string()
    };
    let rows = u32::try_from(biased - 1).unwrap_or_default().to_string();
    (
        format!("tensor gather id {id} is out of range for table rows {rows}"),
        vec![("id", id), ("rows", rows)],
    )
}

/// Bytes of one record: one `u32` per site, rounded up to the binding alignment.
fn record_size(n_sites: u32) -> u64 {
    (u64::from(n_sites) * 4).div_ceil(BUFFER_BINDING_ALIGNMENT_BYTES)
        * BUFFER_BINDING_ALIGNMENT_BYTES
}

/// The lowest lane that faulted in one launch's record, as `(site, word)`,
/// or `None` when no slot fired. A lane stores `lane + 1`, so the smallest
/// nonzero word wins regardless of which site wrote it: when several sites
/// of one launch fired, its lowest lane is the one reported — a
/// deterministic choice among sites the device records independently. Equal
/// words choose the lower slot. Slots outside `bytes` are skipped, so the
/// caller must supply the full arena read rather than a record-local slice.
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Eq)]
enum LaunchIds {
    Empty,
    One(LaunchId),
    Many(Vec<LaunchId>),
}

impl LaunchIds {
    fn from_vec(mut ids: Vec<LaunchId>) -> Self {
        if ids.is_empty() {
            Self::Empty
        } else if ids.len() == 1 {
            match ids.pop() {
                Some(id) => Self::One(id),
                None => Self::Empty,
            }
        } else {
            Self::Many(ids)
        }
    }

    fn to_vec(&self) -> Vec<LaunchId> {
        match self {
            Self::Empty => Vec::new(),
            Self::One(id) => vec![*id],
            Self::Many(ids) => ids.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PendingLaunch {
    seq: u64,
    function: MirFunctionId,
    entry: Arc<str>,
    call_span: Span,
    record_offset: u64,
    n_sites: u32,
    kir: bool,
    launch_ids: LaunchIds,
    owner: Option<u64>,
    call: Option<u64>,
}

impl PendingLaunch {
    fn to_record(&self) -> LaunchRecord {
        LaunchRecord {
            seq: self.seq,
            function: self.function,
            entry: self.entry.as_ref().to_owned(),
            call_span: self.call_span,
            record_offset: self.record_offset,
            n_sites: self.n_sites,
            kir: self.kir,
            launch_ids: self.launch_ids.to_vec(),
            owner: self.owner,
            call: self.call,
        }
    }
}

fn lowest_fault_slot(record: &PendingLaunch, bytes: &[u8]) -> Option<(u32, u32)> {
    (0..record.n_sites)
        .filter_map(|slot| {
            let at = usize::try_from(record.record_offset + u64::from(slot) * 4).ok()?;
            let word = u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().unwrap_or_default());
            (word != 0).then_some((slot, word))
        })
        .min_by_key(|(_, word)| *word)
}

/// Site table, arena and launch queue of one dispatcher: which entries have
/// fault sites, the one arena every faultable launch bump-allocates from
/// (`used` is its bump pointer, `capacity` its size), and the launches
/// awaiting delivery, ordered by `next_seq`.
pub(super) struct FaultChannel {
    /// Installed reflection, retained across deliveries; absent entry means no sites.
    sites: BTreeMap<String, Vec<FaultSite>>,
    /// Interned entry names shared by queued records so steady-state enqueues allocate nothing.
    entry_names: BTreeMap<String, Arc<str>>,
    /// Lazily allocated session buffer; `None` before first use or after transfer.
    arena: Option<SessionHandle>,
    /// Maximum bytes available between deliveries, including record padding.
    capacity: u64,
    /// Next free byte offset; only enqueue advances it and delivery resets it.
    used: u64,
    /// Monotonic enqueue sequence; not reset when the arena is recycled.
    next_seq: u64,
    /// Enqueued launch records in delivery priority order.
    pending: Vec<PendingLaunch>,
    /// Swapped with `pending` during delivery so `pending` keeps its capacity.
    pending_scratch: Vec<PendingLaunch>,
    /// Owner tag for the launches enqueued next (set by the runner).
    owner: Option<u64>,
    /// One-shot source-level call ordinal for launches enqueued next.
    call: Option<u64>,
}

impl FaultChannel {
    pub(super) fn owner(&self) -> Option<u64> {
        self.owner
    }
    pub(super) fn arena_for_replay(&self, id: u64) -> Option<SessionHandle> {
        self.arena.filter(|arena| arena.id() == id)
    }

    /// Whether this entry has any reflected fault site and therefore needs a record.
    pub(super) fn has_sites(&self, entry: &str) -> bool {
        self.sites.get(entry).is_some_and(|sites| !sites.is_empty())
    }

    /// Whether installed reflection for `entry` contains a recoverable kind.
    /// Unknown entries and empty tables return false without allocating an arena.
    pub(super) fn has_recoverable_sites(&self, entry: &str) -> bool {
        self.sites.get(entry).is_some_and(|sites| {
            sites
                .iter()
                .any(|site| matches!(site.kind, FaultKind::Recoverable(_)))
        })
    }
    /// An empty channel: no sites, no arena, nothing queued. The arena waits
    /// for the first launch of a kernel that has sites.
    pub(super) const fn new() -> Self {
        Self {
            sites: BTreeMap::new(),
            entry_names: BTreeMap::new(),
            arena: None,
            capacity: FAULT_ARENA_BYTES,
            used: 0,
            next_seq: 0,
            pending: Vec::new(),
            pending_scratch: Vec::new(),
            owner: None,
            call: None,
        }
    }

    /// Replace `entry`'s site table. An empty list removes the entry: a
    /// kernel with no sites gets no record, no extra binding and never
    /// touches the arena. Call only with unique, representable IDs and keep
    /// the table unchanged while launches for this entry await delivery;
    /// delivery resolves kind/text from this table, not an enqueue-time copy.
    pub(super) fn set_sites(&mut self, entry: &str, sites: Vec<FaultSite>) {
        if sites.is_empty() {
            self.sites.remove(entry);
        } else {
            self.sites.insert(entry.to_owned(), sites);
        }
    }

    /// Shrink the preferred arena capacity before it is allocated (tests
    /// only; the product maximum is `FAULT_ARENA_BYTES`). A recoverable OOM
    /// may shrink it further by aligned halvings, but never below one record.
    /// After allocation the arena's actual size is fixed; only the delivery
    /// threshold shrinks.
    #[cfg(test)]
    pub(super) fn set_capacity(&mut self, capacity: u64) {
        self.capacity = capacity;
    }

    /// Slots of `entry`'s record: the largest site id plus one; 0 = no sites.
    fn slots_for(&self, entry: &str) -> u32 {
        self.sites
            .get(entry)
            .and_then(|sites| sites.iter().map(|site| site.id).max())
            .map_or(0, |max| max + 1)
    }

    /// The arena bytes one launch of `entry` can always reserve: one record's
    /// size, the floor the lazy allocation halves to under a recoverable OOM.
    /// The placement accumulator adds this before any buffer binds — the arena
    /// itself allocates only at launch time, and its settled size is whatever
    /// the halving then leaves, so only this floor is a per-launch fact a
    /// placement verdict may read.
    pub(super) fn reserved_arena_floor(&self, entry: &str) -> u64 {
        record_size(self.slots_for(entry))
    }

    /// Whether a record for `entry` does not fit in the rest of the arena.
    /// The caller must deliver pending faults before launching, or the
    /// record would be cut short by the arena's end.
    pub(super) fn needs_delivery_first(&self, entry: &str) -> bool {
        let slots = self.slots_for(entry);
        slots != 0 && self.used + record_size(slots) > self.capacity
    }

    /// Reserve a record for a launch of `entry`, allocating and zeroing the
    /// arena on first use. `None` when the kernel has no sites (no binding,
    /// no record, no arena). Reserving does not advance the bump pointer:
    /// `enqueue` does once the launch is encoded, so an encode that fails
    /// leaves the same record offset available for the next launch. First-use
    /// allocation and zeroing are side effects even if encoding later fails.
    /// The caller must deliver first when `needs_delivery_first` is true;
    /// this method checks record size, not remaining capacity. Reservations
    /// are used serially: reserve, encode, then enqueue before reserving again.
    ///
    /// # Errors
    /// Returns `E_INVALID_ARGS` when one record exceeds the arena capacity
    /// or the capacity cannot be addressed on this host. A retryable
    /// `E_DEVICE_OUT_OF_MEMORY` retries aligned halvings; if no attempted
    /// capacity can hold one record, the last allocation error is returned
    /// unchanged. Other allocation and initialization errors propagate.
    pub(super) fn reserve(
        &mut self,
        session: &mut DeviceSession,
        entry: &str,
    ) -> HostResult<Option<Reservation>> {
        let n_sites = self.slots_for(entry);
        if n_sites == 0 {
            return Ok(None);
        }
        self.reserve_words(session, entry, n_sites, false).map(Some)
    }

    /// Whether `records` KIR fault records do not fit in the rest of the arena
    /// (see [`Self::needs_delivery_first`]).
    pub(super) fn needs_kir_delivery_first(&self, records: u64) -> bool {
        self.used + records * record_size(KIR_RECORD_WORDS) > self.capacity
    }

    /// Reserve a KIR fault record for a launch of `entry` (see
    /// [`Self::reserve`]; the same rules for committing and delivering).
    /// A launch whose stages each bind their own record reserves them in stage
    /// order before any is enqueued: `ahead` is how many it has reserved so
    /// far, so each lands after the last.
    ///
    /// # Errors
    /// As [`Self::reserve`], and `E_INVALID_ARGS` when `ahead` records plus this
    /// one do not fit the arena.
    pub(super) fn reserve_kir(
        &mut self,
        session: &mut DeviceSession,
        entry: &str,
        ahead: u64,
    ) -> HostResult<Reservation> {
        let mut record = self.reserve_words(session, entry, KIR_RECORD_WORDS, true)?;
        record.offset += ahead * record.size;
        if record.offset + record.size > self.capacity {
            return Err(HostError::invalid_args(format!(
                "kernel `{entry}`: {} fault records exceed the {}-byte fault arena",
                ahead + 1,
                self.capacity
            )));
        }
        Ok(record)
    }

    fn reserve_words(
        &mut self,
        session: &mut DeviceSession,
        entry: &str,
        n_sites: u32,
        kir: bool,
    ) -> HostResult<Reservation> {
        let size = record_size(n_sites);
        if size > self.capacity {
            return Err(HostError::invalid_args(format!(
                "kernel `{entry}`: fault record of {size} bytes exceeds the {}-byte fault arena",
                self.capacity
            )));
        }
        let arena = if let Some(arena) = self.arena {
            arena
        } else {
            let mut requested = self.capacity;
            let (arena, capacity) = loop {
                match session.alloc_zeroed(requested) {
                    Ok(arena) => break (arena, requested),
                    Err(error) if error.code == E_DEVICE_OUT_OF_MEMORY && error.retryable => {
                        let alignment = BUFFER_BINDING_ALIGNMENT_BYTES;
                        let smaller = (requested / 2 / alignment) * alignment;
                        if smaller < size || smaller >= requested {
                            return Err(error);
                        }
                        requested = smaller;
                    }
                    Err(error) => return Err(error),
                }
            };
            self.capacity = capacity;
            self.arena = Some(arena);
            arena
        };
        Ok(Reservation {
            arena,
            offset: self.used,
            size,
            n_sites,
            kir,
        })
    }

    fn intern_entry(&mut self, entry: &str) -> Arc<str> {
        if let Some(cached) = self.entry_names.get(entry) {
            return Arc::clone(cached);
        }
        let arc: Arc<str> = Arc::from(entry);
        self.entry_names.insert(entry.to_owned(), Arc::clone(&arc));
        arc
    }

    /// Commit a reservation for a single launch once encoded, avoiding any `Vec`
    /// allocation for its launch id.
    pub(super) fn enqueue_one(
        &mut self,
        function: MirFunctionId,
        entry: &str,
        call_span: Span,
        reservation: Reservation,
        launch_id: LaunchId,
    ) {
        self.enqueue_with_ids(
            function,
            entry,
            call_span,
            reservation,
            LaunchIds::One(launch_id),
        );
    }

    /// Commit a reservation once its launches are encoded: advance the bump
    /// pointer past the record and queue the launch, tagged with the owner
    /// currently in force. The reservation must be this channel's current
    /// uncommitted reservation, used once, with enough arena space already
    /// established by the caller. Empty `launch_ids` are preserved unchanged.
    pub(super) fn enqueue(
        &mut self,
        function: MirFunctionId,
        entry: &str,
        call_span: Span,
        reservation: Reservation,
        launch_ids: Vec<LaunchId>,
    ) {
        self.enqueue_with_ids(
            function,
            entry,
            call_span,
            reservation,
            LaunchIds::from_vec(launch_ids),
        );
    }

    fn enqueue_with_ids(
        &mut self,
        function: MirFunctionId,
        entry: &str,
        call_span: Span,
        reservation: Reservation,
        launch_ids: LaunchIds,
    ) {
        let entry = self.intern_entry(entry);
        self.used = reservation.offset + reservation.size;
        self.pending.push(PendingLaunch {
            seq: self.next_seq,
            function,
            entry,
            call_span,
            record_offset: reservation.offset,
            n_sites: reservation.n_sites,
            kir: reservation.kir,
            launch_ids,
            owner: self.owner,
            call: self.call,
        });
        self.next_seq += 1;
    }

    /// Tag the launches enqueued from now on; `None` clears handler ownership.
    /// Existing queued records retain their old tag.
    pub(super) const fn set_owner(&mut self, owner: Option<u64>) {
        self.owner = owner;
    }

    /// Tag the launches enqueued from now on with their source-level call ordinal.
    /// Existing queued records retain their old tag, so a delivery walk keeps each
    /// launch's own position regardless of delivery timing.
    pub(super) const fn set_call(&mut self, call: Option<u64>) {
        self.call = call;
    }

    /// Transfer the arena handle for the dispatcher to release, or `None`
    /// if no arena is held. This does not deliver or clear queued records;
    /// the dispatcher calls it after flushing during final cleanup.
    pub(super) const fn take_arena(&mut self) -> Option<SessionHandle> {
        self.arena.take()
    }

    /// Whether delivery will read the arena and synchronize queued work.
    pub(super) fn has_pending(&self) -> bool {
        self.arena.is_some() && !self.pending.is_empty()
    }

    /// Deliver: consume the queue and reset the bump pointer, read the used
    /// arena range, attempt a stream-ordered device clear to re-zero it, then
    /// choose the first fault in launch order. The read commits any
    /// still-pending command buffer, so call this at a delivery point. With
    /// nothing queued it performs no device access (the arena stays allocated
    /// for the next faultable launch). `None`
    /// means no queued fault fired or there was no work. Only one fault is
    /// returned; the rest of this delivery's records are discarded.
    ///
    /// # Errors
    /// Returns arena read/clear errors. Queue removal and bump reset precede
    /// I/O. The clear is skipped when every byte read is already zero, but is
    /// still attempted after a failed read, and a read error wins over a clear
    /// error; failure does not restore the consumed queue.
    #[cfg(test)]
    pub(super) fn deliver(&mut self, session: &mut DeviceSession) -> HostResult<Option<Delivered>> {
        self.deliver_tracked(session, &mut false)
    }

    pub(super) fn deliver_tracked(
        &mut self,
        session: &mut DeviceSession,
        settlement_proven: &mut bool,
    ) -> HostResult<Option<Delivered>> {
        let Some(arena) = self.arena else {
            return Ok(None);
        };
        if self.pending.is_empty() {
            self.used = 0;
            return Ok(None);
        }
        let used = self.used;
        let mut queue = std::mem::take(&mut self.pending_scratch);
        queue.clear();
        std::mem::swap(&mut self.pending, &mut queue);
        self.used = 0;
        let read = session.read(arena, 0, used);
        let bytes = match read {
            Ok(bytes) => bytes,
            Err(error) => {
                *settlement_proven = false;
                session.clear_range(arena, 0, used).ok();
                queue.clear();
                self.pending_scratch = queue;
                return Err(error);
            }
        };
        let result = if bytes.iter().all(|&byte| byte == 0) {
            Ok(None)
        } else {
            *settlement_proven = false;
            match session.clear_range(arena, 0, used) {
                Ok(()) => Ok(self.first_fault(&queue, &bytes)),
                Err(error) => Err(error),
            }
        };
        queue.clear();
        self.pending_scratch = queue;
        result
    }

    /// The first fault among `queue`'s records: the first launch in order
    /// whose record has a firing slot, with that record's lowest faulting
    /// lane (see `lowest_fault_slot`). `None` when every slot read zero.
    fn first_fault(&self, queue: &[PendingLaunch], bytes: &[u8]) -> Option<Delivered> {
        queue.iter().find_map(|record| {
            if record.kir {
                return self.describe_kir(record, bytes);
            }
            let (slot, word) = lowest_fault_slot(record, bytes)?;
            Some(self.describe(record, slot, u64::from(word - 1)))
        })
    }

    /// The fault a KIR record holds, if its lane word is set: the code names
    /// a fatal class or a reflected site of the entry.
    fn describe_kir(&self, record: &PendingLaunch, bytes: &[u8]) -> Option<Delivered> {
        let at = usize::try_from(record.record_offset).ok()?;
        let bytes = bytes.get(at..)?.get(..FAULT_RECORD_BYTES as usize)?;
        let lane = fault_lane_word(bytes)?.checked_sub(1)?;
        let code = u32::from_le_bytes(bytes[..4].try_into().ok()?);
        if code & 0x8000_0000 == 0 {
            // A site number of the entry's reflected table.
            return Some(self.describe(record, code, lane));
        }
        let text = if code == radix_kir::FAULT_FATAL_BOUNDS {
            BOUNDS_TEXT.to_owned()
        } else if code == radix_kir::FAULT_FATAL_ARITHMETIC {
            ARITHMETIC_TEXT.to_owned()
        } else if code == radix_kir::FAULT_FATAL_CROSS_ENTROPY_ZERO_WEIGHT {
            "integer cross-entropy has zero total weight".to_owned()
        } else if code == radix_kir::FAULT_FATAL_GATHER_BOUNDS
            || code == radix_kir::FAULT_FATAL_GATHER_SIGNED_BOUNDS
        {
            let detail = u64::from_le_bytes(bytes[16..24].try_into().ok()?);
            let signed_id = code == radix_kir::FAULT_FATAL_GATHER_SIGNED_BOUNDS;
            let (text, facts) = gather_bounds_text(detail, signed_id);
            return Some(self.fatal(record, text, lane, facts));
        } else {
            format!("fault class {code:#x}")
        };
        Some(self.fatal(record, text, lane, Vec::new()))
    }

    /// A fatal fault of `text` at `lane` of `record`'s launch, with `facts`
    /// beside the kernel, lane and fault words when the record carries them.
    fn fatal(
        &self,
        record: &PendingLaunch,
        text: String,
        lane: u64,
        facts: Vec<(&'static str, String)>,
    ) -> Delivered {
        let message = format!(
            "kernel `{}` {text} (lane {lane}), launched at bytes {}..{}",
            record.entry, record.call_span.start, record.call_span.end
        );
        let error = HostError::device_kernel_fault(message, record.launch_ids.to_vec());
        let mut fault = device_error(record.call_span, &error);
        // Structured facts of the fault (the message above is their prose
        // rendering): tests and tooling identify a fault by these args, not
        // by the wording.
        fault.args.extend([
            ("kernel".to_owned(), record.entry.as_ref().to_owned()),
            ("lane".to_owned(), lane.to_string()),
            ("fault".to_owned(), text),
        ]);
        if let Some(call) = record.call {
            fault.args.push(("call".to_owned(), call.to_string()));
        }
        fault.args.extend(
            facts
                .into_iter()
                .map(|(name, value)| (name.to_owned(), value)),
        );
        Delivered::Fatal(fault)
    }

    /// Turn one firing slot of `record` into a delivered fault. A site whose
    /// table entry is recoverable yields its text and the launch record for
    /// the caller to route; anything else — a fatal site, or a slot with no
    /// table entry — is a fatal error. The error's named args carry the
    /// kernel, lane and fault text: tests and tooling identify a fault by
    /// those args, never by the prose message.
    fn describe(&self, record: &PendingLaunch, slot: u32, lane: u64) -> Delivered {
        let site = self
            .sites
            .get(record.entry.as_ref())
            .and_then(|sites| sites.iter().find(|site| site.id == slot));
        if let Some(FaultSite {
            kind: FaultKind::Recoverable(recoverable),
            ..
        }) = site
        {
            return Delivered::Recoverable {
                text: recoverable.clone(),
                launch: record.to_record(),
                lane,
            };
        }
        let text = site.map_or_else(|| format!("fault site {slot}"), |site| site.text.clone());
        self.fatal(record, text, lane, Vec::new())
    }
}
