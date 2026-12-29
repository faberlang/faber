//! Resumable producers: the runtime half of lazy generator streams.
//!
//! The registry supports two execution modes. A threaded producer registers
//! dormant; its first pull allocates a worker and zero-capacity rendezvous
//! channels. The body runs on that worker and yields one value at a time to
//! the consumer. A worker spawn failure traps as an operating-system error.
//! A stackless producer instead invokes a direct resume callback on the thread
//! that registered it; it never starts a worker. Neither mode holds the
//! registry lock while executing producer code, so callbacks may drive nested
//! producers.
//!
//! Finishing an unread producer runs no body or callback. For a threaded
//! producer, finishing or resetting a registered parked entry drops its
//! rendezvous channels; a body parked at yield receives `YIELD_CANCELLED` and
//! must clean up without further user effects. The runtime joins that worker
//! before returning. An in-flight pull handles its entry when it returns. For a stackless
//! producer that has yielded, finishing or owner-thread reset invokes its
//! callback with the cancellation flag set, so the frame can clean up without
//! further user effects. On completion or failure the callback must perform
//! terminal cleanup itself; it does not receive cancellation afterward. The
//! caller owns the frame storage.
//!
//! Stackless callbacks and their frames are confined to the registering thread.
//! Foreign `next` and `finish` calls fail closed without taking the entry, and
//! a foreign reset preserves it for its owner. The caller must keep the frame
//! and its arena alive through completion or owner-thread cancellation and
//! destroy the arena on that thread after cleanup.
//!
//! `producer_next` reports status separately from its output: `1` yields bits,
//! `0` means completion or an inaccessible handle, and `-1` reports an error
//! payload, including zero. A threaded body normally returns zero for completion
//! or a nonzero error payload; `producer_fail` records an explicit payload,
//! including zero. A stackless callback returns the status and writes the raw
//! yielded value or error payload to its output cell.
//!
//! Handles are run-scoped like conversation handles: a generation plus a
//! one-based index, with `0` the fail-closed "no producer" value. The ABI table
//! in `crates/radix-mir-clif` owns the signatures and export identity, and its
//! `tests/abi_symbols.rs` keeps table and export in agreement.

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;

/// A producer body: runs once on the producer's own thread with `env`, hands
/// values to the consumer through [`__faber_clif_v1_producer_yield`], and
/// ends by returning — `0` for normal completion, any other return as the
/// error payload carried to the consumer's next.
pub type ProducerFn = unsafe extern "C" fn(env: *mut c_void) -> i64;
/// Direct callback with independent status and raw payload.
pub type StacklessProducerFn = unsafe extern "C" fn(*mut u8, *mut i64, i8) -> i8;

/// `producer_next` status: a value crossed into the out cell.
const NEXT_VALUE: i8 = 1;
/// `producer_next` status: the producer is exhausted (completed normally, or
/// an unknown, stale or already finished handle: fail closed).
const NEXT_DONE: i8 = 0;
/// `producer_next` status: the producer ended with an error; the out cell
/// holds its payload.
const NEXT_ERROR: i8 = -1;
/// `producer_yield` outcome: the value was handed off and the body resumed.
const YIELD_RESUMED: i8 = 1;
/// `producer_yield` outcome: no producer context on this thread (a contract
/// violation by generated code; the value is dropped, not delivered).
const YIELD_ORPHANED: i8 = 0;
/// `producer_yield` outcome: the consumer abandoned the producer; the body
/// must exit cleanly without running further effects.
const YIELD_CANCELLED: i8 = -1;

/// Number of live OS threads currently owned by resumable producers.
static ACTIVE_PRODUCER_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Decrements [`ACTIVE_PRODUCER_THREADS`] when a producer thread exits.
struct ActiveThreadGuard;

impl Drop for ActiveThreadGuard {
    fn drop(&mut self) {
        ACTIVE_PRODUCER_THREADS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Current number of live producer OS threads (used by tests to verify
/// abandoned producers terminate and are reclaimed without process exit).
#[cfg(test)]
pub(crate) fn active_producer_threads() -> usize {
    ACTIVE_PRODUCER_THREADS.load(Ordering::Acquire)
}

/// What a producer delivers back to the consumer.
enum Outcome {
    /// One yielded value.
    Yield(i64),
    /// The body returned `0`: the stream is exhausted.
    Done,
    /// The body returned the payload: the producer errored.
    Error(i64),
}

/// The producer-side channel ends, held in a thread-local so
/// [`__faber_clif_v1_producer_yield`] can reach them from inside the body.
struct ProducerSide {
    /// Where the body parks waiting for the consumer's next resume.
    resume: Receiver<()>,
    /// Where each yield and the terminal outcome are delivered.
    deliver: SyncSender<Outcome>,
    /// Explicit error payload recorded by [`__faber_clif_v1_producer_fail`],
    /// taking precedence over the body's `i64` return code so `0` payloads
    /// are distinguishable from normal completion.
    error: Option<i64>,
}

thread_local! {
    static SIDE: RefCell<Option<ProducerSide>> = const { RefCell::new(None) };
    static STACKLESS_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    #[cfg(test)]
    static FAIL_WORKER_START: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// One producer, dormant until first demand.
struct ProducerEntry {
    /// The generation the handle was issued with; a restore after a reset
    /// drops the entry instead of aliasing a future handle.
    generation: u32,
    order: u64,
    owner: Option<std::thread::ThreadId>,
    state: ProducerState,
}

struct StacklessGuard;
impl StacklessGuard {
    fn enter() -> Self {
        STACKLESS_DEPTH.with(|depth| depth.set(depth.get() + 1));
        Self
    }
}
impl Drop for StacklessGuard {
    fn drop(&mut self) {
        STACKLESS_DEPTH.with(|depth| depth.set(depth.get() - 1));
    }
}
impl ProducerEntry {
    fn accessible(&self) -> bool {
        self.owner
            .is_none_or(|owner| owner == std::thread::current().id())
    }
}

enum ProducerState {
    Stackless {
        body: StacklessProducerFn,
        env: SendPtr,
        yielded: bool,
    },
    Dormant {
        body: ProducerFn,
        env: SendPtr,
    },
    Running {
        resume: SyncSender<()>,
        outcome: Receiver<Outcome>,
        join: JoinHandle<()>,
    },
}

/// One table slot. A slot whose producer is mid-rendezvous stays reserved:
/// the body running inside that `producer_next` may start producers of its own,
/// and none of them may be issued the in-flight handle.
enum Slot {
    /// No producer: a later start may reuse this index.
    Free,
    /// A resumable producer, parked between steps.
    Live(Box<ProducerEntry>),
    /// Taken out by a `producer_next` that is running its body now.
    InFlight(u32, Option<std::thread::ThreadId>),
}

/// The process-global producer table. Handles combine a per-slot generation with a
/// one-based slot index, so a reset cannot make an old handle resolve to a
/// producer installed by a later run, and an in-flight slot is never reissued,
/// so a nested producer cannot alias the producer whose body started it.
struct ProducerTable {
    slots: Vec<Slot>,
    /// Last issued generation for each slot, retained across resets.
    generations: Vec<u32>,
    free: Vec<usize>,
    next_order: u64,
}

const HANDLE_INDEX_MASK: u64 = u32::MAX as u64;
const MAX_HANDLE_GENERATION: u32 = (i64::MAX as u64 >> 32) as u32;

impl ProducerTable {
    const fn new() -> Self {
        Self {
            slots: Vec::new(),
            generations: Vec::new(),
            free: Vec::new(),
            next_order: 0,
        }
    }

    /// Take accessible registered entries for cancellation and invalidate their
    /// handles. In-flight entries are invalidated and handled by their pull on
    /// return; foreign-owned stackless entries and reservations stay intact.
    /// Close returned entries after releasing the lock. Retain generation
    /// high-water marks to prevent stale handle reuse.
    #[cfg(test)]
    fn reset(&mut self) -> Vec<Box<ProducerEntry>> {
        let (handles, mut entries) = self.reset_handles();
        for handle in handles {
            if let Some(entry) = self.cancel(handle) {
                entries.push(entry);
            }
        }
        entries
    }

    /// Install an entry and return its run-scoped handle, or return the entry
    /// back when the generation or slot index cannot be represented by the ABI
    /// handle so the caller can cancel and join it outside the table lock.
    fn register(&mut self, mut entry: ProducerEntry) -> Result<i64, ProducerEntry> {
        let Some(order) = self.next_order.checked_add(1) else {
            return Err(entry);
        };
        let slot = self.free.last().copied().unwrap_or(self.slots.len());
        let Some(index) = u32::try_from(slot)
            .ok()
            .and_then(|index| index.checked_add(1))
        else {
            return Err(entry);
        };
        let generation = self.generations.get(slot).copied().unwrap_or(0) + 1;
        let encoded = (u64::from(generation) << 32) | u64::from(index);
        let Ok(handle) = i64::try_from(encoded) else {
            return Err(entry);
        };
        entry.generation = generation;
        entry.order = order;
        self.next_order = order;
        if slot == self.slots.len() {
            self.slots.push(Slot::Live(Box::new(entry)));
            self.generations.push(generation);
        } else {
            self.free.pop();
            self.slots[slot] = Slot::Live(Box::new(entry));
            self.generations[slot] = generation;
        }
        Ok(handle)
    }

    /// Invalidate in-flight reservations, but leave parked entries reachable
    /// until their turn. Parents register before children, so cancellation of a
    /// parent can synchronously finish a child through its ordinary handle.
    fn reset_handles(&mut self) -> (Vec<i64>, Vec<Box<ProducerEntry>>) {
        let mut handles = Vec::new();
        let mut threaded = Vec::new();
        for (index, slot) in self.slots.iter_mut().enumerate() {
            match slot {
                Slot::Live(entry) if entry.owner.is_some() && entry.accessible() => {
                    let encoded = (u64::from(entry.generation) << 32) | (index as u64 + 1);
                    handles.push((entry.order, encoded as i64));
                }
                Slot::Live(entry) if entry.owner.is_none() => {
                    if let Slot::Live(entry) = std::mem::replace(slot, Slot::Free) {
                        threaded.push(entry);
                        if self.generations[index] < MAX_HANDLE_GENERATION {
                            self.free.push(index);
                        }
                    }
                }
                Slot::InFlight(_, owner)
                    if owner.is_none_or(|owner| owner == std::thread::current().id()) =>
                {
                    *slot = Slot::Free;
                    if self.generations[index] < MAX_HANDLE_GENERATION {
                        self.free.push(index);
                    }
                }
                _ => {}
            }
        }
        handles.sort_unstable_by_key(|(order, _)| *order);
        (
            handles.into_iter().map(|(_, handle)| handle).collect(),
            threaded,
        )
    }

    /// Decode a handle's slot index; the slot validates its generation.
    fn decode(handle: i64) -> Option<(usize, u32)> {
        let encoded = u64::try_from(handle).ok()?;
        let generation = u32::try_from(encoded >> 32).ok()?;
        if generation == 0 {
            return None;
        }
        let index = usize::try_from(encoded & HANDLE_INDEX_MASK)
            .ok()?
            .checked_sub(1)?;
        Some((index, generation))
    }

    /// Take a live entry out for one rendezvous, leaving its slot reserved
    /// as in flight, with its slot index for a later [`ProducerTable::restore`]
    /// or [`ProducerTable::release`].
    ///
    /// `None` for handle 0, a negative handle, a handle from another
    /// generation, or a slot not live (a finished or in-flight handle).
    fn resume(&mut self, handle: i64) -> Option<(usize, Box<ProducerEntry>)> {
        let (index, generation) = Self::decode(handle)?;
        let slot = self.slots.get_mut(index)?;
        if !matches!(slot, Slot::Live(entry) if entry.generation == generation && entry.accessible())
        {
            return None;
        }
        let owner = match slot {
            Slot::Live(entry) => entry.owner,
            _ => None,
        };
        match std::mem::replace(slot, Slot::InFlight(generation, owner)) {
            Slot::Live(entry) => Some((index, entry)),
            Slot::Free | Slot::InFlight(_, _) => None,
        }
    }

    /// Remove a live entry for good (a cancel), freeing its slot. An
    /// in-flight or free slot is left as it is.
    fn cancel(&mut self, handle: i64) -> Option<Box<ProducerEntry>> {
        let (index, generation) = Self::decode(handle)?;
        let slot = self.slots.get_mut(index)?;
        if !matches!(slot, Slot::Live(entry) if entry.generation == generation && entry.accessible())
        {
            return None;
        }
        match std::mem::replace(slot, Slot::Free) {
            Slot::Live(entry) => {
                if generation < MAX_HANDLE_GENERATION {
                    self.free.push(index);
                }
                Some(entry)
            }
            Slot::Free | Slot::InFlight(_, _) => None,
        }
    }

    /// Put a still-resumable entry back after a yield. A slot that is no
    /// longer this entry's in-flight reservation (a reset happened meanwhile)
    /// hands the entry back so the caller cancels and joins it outside the
    /// table lock rather than aliasing a live handle.
    fn restore(&mut self, index: usize, entry: Box<ProducerEntry>) -> Option<Box<ProducerEntry>> {
        if let Some(slot) = self.slots.get_mut(index)
            && matches!(slot, Slot::InFlight(generation, _) if *generation == entry.generation)
        {
            *slot = Slot::Live(entry);
            None
        } else {
            Some(entry)
        }
    }

    /// Free an in-flight reservation whose producer reached its terminal
    /// outcome.
    fn release(&mut self, index: usize, generation: u32) {
        if let Some(slot) = self.slots.get_mut(index)
            && matches!(slot, Slot::InFlight(slot_generation, _) if *slot_generation == generation)
        {
            *slot = Slot::Free;
            if generation < MAX_HANDLE_GENERATION {
                self.free.push(index);
            }
        }
    }
}

static PRODUCERS: Mutex<ProducerTable> = Mutex::new(ProducerTable::new());

fn table() -> std::sync::MutexGuard<'static, ProducerTable> {
    PRODUCERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Cancel accessible registered entries and join their parked workers outside
/// the registry lock. In-flight entries are handled when their pull returns;
/// foreign-owned stackless entries remain registered for their owner. Call at
/// run boundaries before freeing arenas referenced by the entries being reset.
pub(crate) fn reset_producers() {
    let (handles, threaded) = table().reset_handles();
    for handle in handles {
        let entry = table().cancel(handle);
        if let Some(entry) = entry {
            close_entry(*entry);
        }
    }
    for entry in threaded {
        close_entry(*entry);
    }
}

/// Run one producer body on its own thread: park before the first effect,
/// run the body only on a resume, then deliver the terminal outcome.
fn run_body(body: ProducerFn, env: SendPtr, resume: Receiver<()>, deliver: SyncSender<Outcome>) {
    SIDE.with(|cell| {
        *cell.borrow_mut() = Some(ProducerSide {
            resume,
            deliver,
            error: None,
        });
    });
    // EDGE: abandoned before the first resume — exit without running the
    // body at all, exactly as an unread lazy stream is never forced.
    if SIDE.with_borrow(|side| {
        side.as_ref()
            .is_some_and(|side| side.resume.recv().is_err())
    }) {
        SIDE.with_borrow_mut(|side| *side = None);
        return;
    }
    // SAFETY: the caller of producer_start supplied the body and its env.
    let code = unsafe { body(env.0) };
    let side = SIDE.with_borrow_mut(std::option::Option::take);
    if let Some(side) = side {
        // A send error here means the consumer finished without reading the
        // outcome: the body's effects are already done, so exit quietly.
        let outcome = match side.error {
            Some(payload) => Outcome::Error(payload),
            None => outcome_of(code),
        };
        let _ = side.deliver.send(outcome);
    }
}

/// A body's return code as the outcome it delivers.
const fn outcome_of(code: i64) -> Outcome {
    if code == 0 {
        Outcome::Done
    } else {
        Outcome::Error(code)
    }
}

/// The environment pointer crossing into the producer's thread. The body
/// owns what it points at; only the pointer crosses, so this is the one
/// `Send` a producer start needs.
#[derive(Clone, Copy)]
struct SendPtr(*mut c_void);

// SAFETY: the pointer is never dereferenced on any thread but the producer's
// own, inside the body the consumer supplied for exactly that thread.
unsafe impl Send for SendPtr {}

/// Start a dormant producer. A null body or unavailable handle returns 0.
/// Thread allocation is deferred until the first pull; failure traps as an
/// operating-system spawn failure rather than returning a user error.
///
/// # Safety
///
/// `body` must stay callable for the producer's lifetime and treat `env` as
/// its own; the body runs on another thread, never this one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_producer_start(
    _arena: *const super::Arena,
    body: Option<ProducerFn>,
    env: *mut c_void,
) -> i64 {
    let Some(body) = body else {
        return 0;
    };
    let entry = ProducerEntry {
        generation: 0,
        order: 0,
        owner: STACKLESS_DEPTH
            .with(|depth| (depth.get() != 0).then(|| std::thread::current().id())),
        state: ProducerState::Dormant {
            body,
            env: SendPtr(env),
        },
    };
    let registered = table().register(entry);
    match registered {
        Ok(handle) => handle,
        Err(entry) => {
            close_entry(entry);
            0
        }
    }
}

/// Start a stackless producer without running it or starting a thread.
///
/// # Safety
/// The callback and caller-owned environment must remain valid until completion or finish,
/// and their arena must be destroyed on the creating thread only after cleanup.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_producer_start_stackless(
    _arena: *const super::Arena,
    body: Option<StacklessProducerFn>,
    env: *mut u8,
) -> i64 {
    let Some(body) = body else {
        return 0;
    };
    let entry = ProducerEntry {
        generation: 0,
        order: 0,
        owner: Some(std::thread::current().id()),
        state: ProducerState::Stackless {
            body,
            env: SendPtr(env.cast()),
            yielded: false,
        },
    };
    match table().register(entry) {
        Ok(handle) => handle,
        Err(entry) => {
            close_entry(entry);
            0
        }
    }
}

/// Write `bits` through the consumer's out cell; a null cell discards.
fn write_value(cell: *mut i64, bits: i64) {
    if !cell.is_null() {
        // SAFETY: the C contract makes a non-null out cell a writable i64.
        unsafe { *cell = bits };
    }
}

/// Release a producer: drop the consumer's channel ends (waking any parked
/// receive/yield as disconnection) and join the producer's OS thread.
fn close_entry(entry: ProducerEntry) {
    match entry.state {
        ProducerState::Running {
            resume,
            outcome,
            join,
        } => {
            drop((resume, outcome));
            let _ = join.join();
        }
        ProducerState::Stackless {
            body,
            env,
            yielded: true,
            ..
        } => {
            let mut ignored = 0;
            let _guard = StacklessGuard::enter();
            // SAFETY: a yielded frame is live until cancellation returns.
            unsafe { body(env.0.cast(), &mut ignored, 1) };
        }
        ProducerState::Stackless { yielded: false, .. } | ProducerState::Dormant { .. } => {}
    }
}

/// Allocate the rendezvous and worker only on first demand.
fn start_worker(body: ProducerFn, env: SendPtr, owned: bool) -> std::io::Result<ProducerState> {
    #[cfg(test)]
    if FAIL_WORKER_START.with(|fail| fail.replace(false)) {
        return Err(std::io::Error::other("injected worker start failure"));
    }
    let (resume, resume_of_body) = sync_channel(0);
    let (deliver_of_body, outcome) = sync_channel(0);
    ACTIVE_PRODUCER_THREADS.fetch_add(1, Ordering::AcqRel);
    let result = std::thread::Builder::new()
        .name("faber-producer".to_owned())
        .spawn(move || {
            let _guard = ActiveThreadGuard;
            let _owner_scope = owned.then(StacklessGuard::enter);
            run_body(body, env, resume_of_body, deliver_of_body);
        });
    match result {
        Ok(join) => Ok(ProducerState::Running {
            resume,
            outcome,
            join,
        }),
        Err(error) => {
            ACTIVE_PRODUCER_THREADS.fetch_sub(1, Ordering::AcqRel);
            Err(error)
        }
    }
}

impl ProducerState {
    fn step(&mut self, owned: bool) -> Option<Outcome> {
        match self {
            Self::Stackless {
                body, env, yielded, ..
            } => {
                let mut bits = 0;
                let _guard = StacklessGuard::enter();
                // SAFETY: the callback and frame remain valid for this producer's lifetime.
                let status = unsafe { body(env.0.cast(), &mut bits, 0) };
                *yielded = status == NEXT_VALUE;
                Some(match status {
                    NEXT_VALUE => Outcome::Yield(bits),
                    NEXT_ERROR => Outcome::Error(bits),
                    _ => Outcome::Done,
                })
            }
            Self::Dormant { body, env } => {
                *self = start_worker(*body, *env, owned).unwrap_or_else(|error| {
                    super::exit_trap(
                        &format!("could not start producer worker: {error}"),
                        super::TrapKind::OsSpawn,
                    )
                });
                self.step(owned)
            }
            Self::Running {
                resume, outcome, ..
            } => resume.send(()).ok().and_then(|()| outcome.recv().ok()),
        }
    }
}

/// Resume the producer one step: 1 ([`NEXT_VALUE`]) with the yielded value in
/// the out cell, 0 ([`NEXT_DONE`]) when the producer completed normally or
/// the handle names no live producer, -1 ([`NEXT_ERROR`]) with the error
/// payload in the out cell when the producer ended with an error. A terminal
/// outcome (done or error) frees the handle; its later reads are exhausted.
///
/// # Safety
///
/// `value` is null or addresses a writable `i64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_producer_next(
    _arena: *const super::Arena,
    handle: i64,
    value: *mut i64,
) -> i8 {
    // The entry is taken out for the whole rendezvous: no lock is held while
    // the body runs, so a producer body may itself start and drive nested
    // producers through these same entries.
    let Some((index, mut entry)) = table().resume(handle) else {
        write_value(value, 0);
        return NEXT_DONE;
    };
    let outcome = entry.state.step(entry.owner.is_some());
    match outcome {
        Some(Outcome::Yield(bits)) => {
            let orphaned = table().restore(index, entry);
            if let Some(orphaned) = orphaned {
                close_entry(*orphaned);
            }
            write_value(value, bits);
            NEXT_VALUE
        }
        Some(Outcome::Error(bits)) => {
            table().release(index, entry.generation);
            close_entry(*entry);
            write_value(value, bits);
            NEXT_ERROR
        }
        // The stream is over: a normal completion, or (EDGE) a thread that
        // ended without an outcome, which it cannot short of the process-wide
        // abort an extern "C" panic already is. Both free the handle and read
        // exhausted.
        Some(Outcome::Done) | None => {
            table().release(index, entry.generation);
            close_entry(*entry);
            write_value(value, 0);
            NEXT_DONE
        }
    }
}

/// Hand one value to the consumer and suspend until its next
/// `producer_next`. Called from inside a producer body, on the producer's own
/// thread: it returns 1 ([`YIELD_RESUMED`]) once the consumer resumed the
/// body, -1 ([`YIELD_CANCELLED`]) when the consumer abandoned the producer
/// (the caller must exit cleanly without running further effects), or 0
/// ([`YIELD_ORPHANED`]) when called outside any producer context (the value is
/// dropped).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_producer_yield(
    _arena: *const super::Arena,
    value: i64,
) -> i8 {
    SIDE.with_borrow(|side| match side {
        None => YIELD_ORPHANED,
        Some(side) => {
            // A send or receive error means the consumer abandoned the producer:
            // report cancellation across the C-ABI boundary so the body exits
            // cleanly without unwinding an `extern "C"` frame.
            if side.deliver.send(Outcome::Yield(value)).is_err() || side.resume.recv().is_err() {
                return YIELD_CANCELLED;
            }
            YIELD_RESUMED
        }
    })
}

/// Record an explicit error payload for the current producer before its body
/// returns, so zero-bit payloads (such as `0`, `false`, or unit) are not
/// confused with normal completion.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_producer_fail(_arena: *const super::Arena, payload: i64) {
    SIDE.with_borrow_mut(|side| {
        if let Some(side) = side.as_mut() {
            side.error = Some(payload);
        }
    });
}

/// Cancel a producer the consumer abandons, free its handle, and join its OS
/// thread: every later `producer_next` on the handle reads exhausted, and a
/// producer parked inside [`__faber_clif_v1_producer_yield`] wakes with
/// [`YIELD_CANCELLED`] and exits cleanly before this call returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_producer_finish(_arena: *const super::Arena, handle: i64) {
    // Release the table lock before closing/joining so a cancelling producer's
    // frame teardown can finish any nested producers it owns without deadlock.
    let entry = table().cancel(handle);
    if let Some(entry) = entry {
        close_entry(*entry);
    }
}

#[cfg(test)]
#[path = "producer_test.rs"]
mod producer_test;
