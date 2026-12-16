//! The worker pool: N std threads that execute the chunks of a launch.

use std::any::Any;
use std::cell::UnsafeCell;
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::channel;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// The scheduling class of a worker thread.
///
/// [`apply_priority`] is the one place a class is applied, on the worker
/// thread itself, before it takes work. The calls are best-effort: a refused
/// libc call leaves the operating system default in place and never fails a
/// launch. Single-chunk launches instead run at the caller's priority and use
/// the caller thread's native scratch pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum WorkerPriority {
    /// The operating system's default class: no change is made.
    #[default]
    Normal,
    /// Below interactive programs: the Utility `QoS` class on macOS and
    /// `nice + 10` on Linux. This is the CPU device default, for an explicit
    /// `--threads N` as much as for the default worker count.
    Reduced,
}

/// Apply `priority` to the calling worker thread.
fn apply_priority(priority: WorkerPriority) {
    match priority {
        WorkerPriority::Normal => {}
        WorkerPriority::Reduced => apply_reduced_priority(),
    }
}

/// Decide the reduced-priority nice target from a `getpriority` result.
///
/// WHY: -1 is a valid nice value, so only errno decides between a real query
/// failure and a successful read of nice -1.
#[cfg(target_os = "linux")]
pub(crate) fn reduced_nice(returned: libc::c_int, errno: libc::c_int) -> Option<libc::c_int> {
    if returned == -1 && errno != 0 {
        None
    } else {
        Some(returned.saturating_add(10).min(19))
    }
}

/// Lower the calling thread below interactive programs, where the platform
/// rules a class; other targets keep the operating system default.
fn apply_reduced_priority() {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `SYS_gettid` takes no arguments and cannot fail; it returns
        // the calling thread's TID, which the priority calls accept as a
        // process selector.
        let tid = unsafe { libc::syscall(libc::SYS_gettid) };
        let Ok(tid) = libc::id_t::try_from(tid) else {
            return;
        };
        // SAFETY: `__errno_location` returns the calling thread's errno slot;
        // clearing it first keeps a stale value from masquerading as the
        // getpriority error.
        unsafe { *libc::__errno_location() = 0 };
        // SAFETY: `getpriority` only reads the nice value of the thread
        // identified by `tid`; a failure is reported as -1 with errno set and
        // ignored (priority is best-effort, never a launch failure).
        let current = unsafe { libc::getpriority(libc::PRIO_PROCESS, tid) };
        let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        let Some(target) = reduced_nice(current, errno) else {
            return;
        };
        // SAFETY: `setpriority` only raises the nice value of the thread
        // identified by `tid`; a failure is ignored (priority is
        // best-effort, never a launch failure).
        unsafe { libc::setpriority(libc::PRIO_PROCESS, tid, target) };
    }
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `pthread_set_qos_class_self_np` only sets the QoS class of
        // the calling thread; a failure is reported as an error code and
        // ignored (priority is best-effort, never a launch failure).
        unsafe { libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_UTILITY, 0) };
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        // Other targets have no ruled class: keep the operating system
        // default.
    }
}

/// How long a thread polls for the next generation before it parks.
///
/// A queue of launches runs one launch at a time with a few microseconds of
/// host work between them. Single-chunk launches run inline at the caller's
/// priority, using the caller thread's native scratch pool, so they never reach
/// the pool. A parked hand-off is the operating system's thread wake, several
/// times the work of a small launch; a worker that spin-loads the generation
/// through the gap between two launches skips it. Past the budget (the queue
/// ended, or one chunk runs long) the thread parks on the condition variable,
/// so an idle pool uses no processor.
const HANDOFF_SPIN: Duration = Duration::from_micros(100);

/// A published dispatch's job: the caller's `Fn(u64)` that runs one chunk and
/// stores its outcome, with its caller lifetime erased. It is valid only for
/// the dispatch that published it: the caller collects the dispatch, and
/// clears this pointer, only after every participant retired.
type ErasedJob = *const (dyn Fn(u64) + Sync + 'static);

/// A raw pointer shared with the pool's threads.
///
/// WHY: the dispatch keeps the pointee alive for every worker that can reach
/// it (each participant holds a share of the captured work, and the result
/// slots live on the caller's frame until the dispatch is collected), so
/// sharing the pointer across threads is sound even though `*const T` is not
/// `Sync`.
struct SharedPtr<T>(*const T);

// SAFETY: see the type comment: the pointee outlives every use, and every use
// is a read of a shared reference.
unsafe impl<T: Sync> Sync for SharedPtr<T> {}

impl<T> SharedPtr<T> {
    /// # Safety
    /// The pointee must outlive the returned reference: while any chunk runs,
    /// the participant running it holds a share of the captured work.
    unsafe fn get(&self) -> &T {
        unsafe { &*self.0 }
    }
}

/// The caller's result slots: one per chunk index, written by the chunk that
/// claimed that index and read by the caller once the dispatch is collected.
struct Slots<T>(Vec<UnsafeCell<Option<Result<T, String>>>>);

// SAFETY: the chunk cursor hands every index to exactly one chunk, so no two
// threads write one slot, and the caller reads the slots only after every
// participant retired.
unsafe impl<T: Send> Sync for Slots<T> {}

impl<T> Slots<T> {
    fn new(count: usize) -> Self {
        Self((0..count).map(|_| UnsafeCell::new(None)).collect())
    }

    /// Store the outcome of `index`. Only the chunk that claimed `index` calls
    /// this, so the slot is written once.
    fn store(&self, index: u64, outcome: Result<T, String>) {
        let Ok(index) = usize::try_from(index) else {
            return;
        };
        if let Some(slot) = self.0.get(index) {
            // SAFETY: `index` was claimed from the chunk cursor by this chunk,
            // and no other chunk claims it.
            unsafe { slot.get().write(Some(outcome)) };
        }
    }

    /// The outcomes in chunk order. An index no chunk reported lost its worker
    /// mid-chunk, so it is the lost-worker error.
    fn finish(self) -> Vec<Result<T, String>> {
        self.0
            .into_iter()
            .map(|slot| slot.into_inner().unwrap_or_else(lost_chunk))
            .collect()
    }
}

fn lost_chunk<T>() -> Result<T, String> {
    Err("chunk was not executed (worker lost)".to_owned())
}

/// One participant's owned share of the captured work. The last share to be
/// released drops the capture, on a worker thread: a capture that panics on
/// drop therefore loses its worker, which is the pool's worker-loss case.
type Share = Arc<dyn Any + Send + Sync>;

/// The shared fork-join state of the pool: one published dispatch at a time.
struct Shared {
    /// The published generation. A worker runs the job published for the
    /// generation it observes; the pool's drop advances it once more so a
    /// parked worker wakes and sees `shutdown`.
    generation: AtomicU64,
    shutdown: AtomicBool,
    /// The job published for `generation`: written by the caller before it
    /// advances the generation, read by a worker after it observes it, and
    /// cleared before the caller returns.
    job: UnsafeCell<Option<ErasedJob>>,
    /// The next chunk index to claim, and the chunk count of the dispatch.
    cursor: AtomicU64,
    chunks: AtomicU64,
    /// Participants that retired for the published generation: the count
    /// records completion, and per-worker flags publish retirement after all
    /// completion accounting, including for workers subsequently lost.
    completed: AtomicU64,
    retired: Vec<AtomicBool>,
    /// Workers that announced their exit and will serve no later dispatch: a
    /// worker whose capture panicked on drop publishes its flag before it
    /// retires, so the next launch cannot select the worker while it unwinds
    /// and leave its share of that launch to be dropped by the caller. The
    /// flags are monotonic: a worker that exited never returns.
    exiting: Vec<AtomicBool>,
    /// Participants' shares of the captured work, claimed through
    /// `share_ticket` so each participant takes exactly one, and how many were
    /// published.
    share_ticket: AtomicU64,
    shares_published: AtomicU64,
    shares: Vec<UnsafeCell<Option<Share>>>,
    /// Workers park here between launches; the caller parks here while it waits
    /// for the dispatch to complete.
    park: Mutex<()>,
    wake: Condvar,
    /// Serialises concurrent `run_chunks` callers: the pool publishes one
    /// dispatch at a time.
    dispatch: Mutex<()>,
}

// SAFETY: the caller writes every `UnsafeCell` in `Shared` while it holds
// `dispatch` and before it advances the generation (or, for a share, before a
// participant claims it through `share_ticket`), and a worker reads them only
// after it observes that generation's Release store, so each access is ordered.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    fn new(workers: usize) -> Self {
        Self {
            generation: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            job: UnsafeCell::new(None),
            cursor: AtomicU64::new(0),
            chunks: AtomicU64::new(0),
            completed: AtomicU64::new(0),
            retired: (0..workers).map(|_| AtomicBool::new(false)).collect(),
            exiting: (0..workers).map(|_| AtomicBool::new(false)).collect(),
            share_ticket: AtomicU64::new(0),
            shares_published: AtomicU64::new(0),
            shares: (0..workers).map(|_| UnsafeCell::new(None)).collect(),
            park: Mutex::new(()),
            wake: Condvar::new(),
            dispatch: Mutex::new(()),
        }
    }

    /// Wake every parked thread. Taking the lock first closes the window
    /// between a waiter's predicate check and its wait.
    fn wake_all(&self) {
        let guard = self.park.lock().unwrap_or_else(PoisonError::into_inner);
        self.wake.notify_all();
        drop(guard);
    }

    /// The published generation. Pairs with the publisher's Release store, so a
    /// worker that sees a new generation sees the whole dispatch it published.
    fn load_generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// The job published for the generation a worker observed.
    ///
    /// Only valid while the dispatch that published it is not collected, which
    /// the participant count guarantees: the caller collects after every
    /// participant retired, and a worker calls this before it retires.
    fn job(&self) -> Option<&(dyn Fn(u64) + Sync)> {
        // SAFETY: the caller holds the dispatch lock while it writes or clears
        // this pointer, and every worker that reads it does so between
        // observing the published generation and retiring from it.
        unsafe { (*self.job.get()).map(|job| &*job) }
    }

    /// Take the next published share, if the claim is inside the participant
    /// count.
    fn claim_share(&self) -> Option<Share> {
        let ticket = self.share_ticket.fetch_add(1, Ordering::Relaxed);
        if ticket >= self.shares_published.load(Ordering::Relaxed) {
            return None;
        }
        let slot = self.shares.get(usize::try_from(ticket).ok()?)?;
        // SAFETY: the ticket counter hands each slot to exactly one worker.
        unsafe { (*slot.get()).take() }
    }
}

/// Wait for a generation the worker has not seen, spinning for
/// [`HANDOFF_SPIN`] on the generation itself and then parking. `None` once the
/// pool is shutting down.
fn wait_for_generation(shared: &Shared, seen: u64) -> Option<u64> {
    let started = Instant::now();
    loop {
        if shared.shutdown.load(Ordering::Acquire) {
            return None;
        }
        let generation = shared.load_generation();
        if generation != seen {
            return Some(generation);
        }
        if started.elapsed() >= HANDOFF_SPIN {
            break;
        }
        std::hint::spin_loop();
    }
    let mut guard = shared.park.lock().unwrap_or_else(PoisonError::into_inner);
    loop {
        if shared.shutdown.load(Ordering::Acquire) {
            return None;
        }
        let generation = shared.load_generation();
        if generation != seen {
            return Some(generation);
        }
        guard = shared
            .wake
            .wait(guard)
            .unwrap_or_else(PoisonError::into_inner);
    }
}

/// Run the chunk indexes of the published dispatch, then release the share and
/// retire. A capture that panics on drop costs its worker after it announces
/// its exit and retires, so the caller still counts the work it completed and
/// no later dispatch selects the worker while it unwinds.
fn run_dispatch(shared: &Shared, worker: usize) {
    let Some(job) = shared.job() else {
        return;
    };
    let share = shared.claim_share();
    let chunks = shared.chunks.load(Ordering::Relaxed);
    loop {
        let index = shared.cursor.fetch_add(1, Ordering::Relaxed);
        if index >= chunks {
            break;
        }
        job(index);
    }
    let lost = catch_unwind(AssertUnwindSafe(|| drop(share))).err();
    if lost.is_some() {
        // Announce the exit before any retirement accounting: the caller may
        // collect as soon as it observes retirement, and a launch that then
        // selected this still-unwinding worker would leave its share to be
        // dropped by that caller, letting a capture that panics on drop escape
        // `run_chunks`. Retirement is observed with `Acquire`, so every later
        // selection also observes this `Release` store.
        shared.exiting[worker].store(true, Ordering::Release);
    }
    shared.completed.fetch_add(1, Ordering::Release);
    // This is the final per-dispatch write: collection may reset the counter
    // as soon as it observes every participant's retirement.
    shared.retired[worker].store(true, Ordering::Release);
    shared.wake_all();
    if let Some(payload) = lost {
        // The capture's drop panicked: lose this worker, as a lost worker is
        // exactly a thread that stopped serving the pool.
        std::panic::resume_unwind(payload);
    }
}

/// The worker thread body: serve one published dispatch per generation.
fn worker_loop(shared: &Shared, worker: usize) {
    let mut seen = 0;
    while let Some(generation) = wait_for_generation(shared, seen) {
        seen = generation;
        run_dispatch(shared, worker);
    }
}

/// The generation handoff as a pure state machine: no threads, atomics or I/O.
///
/// It is the model of [`Shared`], and `pool_proof_test.rs` walks every
/// transition order of it. The caller publishes one dispatch; a participant
/// that observed the published generation claims chunk indexes from the
/// cursor, releases its share of the captured work, then retires; the caller
/// collects the dispatch, and with it the job pointer, only once every
/// participant retired.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Handoff {
    /// No dispatch is published: the job pointer is clear.
    Idle { generation: u64 },
    /// A dispatch is published for `generation`: its job pointer is valid.
    Dispatching(Published),
}

/// The published dispatch a [`Handoff`] carries.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Published {
    /// The generation the published job belongs to.
    pub(crate) generation: u64,
    pub(crate) chunks: u64,
    pub(crate) cursor: u64,
    pub(crate) participants: u64,
    /// Participants that have not released their share yet.
    pub(crate) holding: u64,
    /// Participants that released their share but have not retired.
    pub(crate) released: u64,
    pub(crate) retired: u64,
}

#[cfg(test)]
impl Handoff {
    pub(crate) const fn idle() -> Self {
        Self::Idle { generation: 0 }
    }

    /// Publish a dispatch, returning the generation whose job pointer is now
    /// valid. `None` when a dispatch is already published or the dispatch is
    /// empty.
    pub(crate) fn publish(&self, chunks: u64, participants: u64) -> Option<(Self, u64)> {
        let Self::Idle { generation } = self else {
            return None;
        };
        if chunks == 0 || participants == 0 {
            return None;
        }
        let generation = generation + 1;
        let published = Published {
            generation,
            chunks,
            cursor: 0,
            participants,
            holding: participants,
            released: 0,
            retired: 0,
        };
        Some((Self::Dispatching(published), generation))
    }

    /// Claim the next chunk index of the generation a participant observed.
    pub(crate) fn claim(&mut self, observed: u64) -> Option<u64> {
        let Self::Dispatching(published) = self else {
            return None;
        };
        if published.generation != observed || published.cursor >= published.chunks {
            return None;
        }
        let index = published.cursor;
        published.cursor += 1;
        Some(index)
    }

    /// Release a participant's share of the captured work.
    pub(crate) fn release(&mut self, observed: u64) -> bool {
        let Self::Dispatching(published) = self else {
            return false;
        };
        if published.generation != observed || published.holding == 0 {
            return false;
        }
        published.holding -= 1;
        published.released += 1;
        true
    }

    /// Retire a participant that released its share: `Some(last)` when the
    /// retire happened, `last` being whether it was the last participant, so
    /// the caller may collect.
    pub(crate) fn retire(&mut self, observed: u64) -> Option<bool> {
        let Self::Dispatching(published) = self else {
            return None;
        };
        // A participant retires only once the cursor is exhausted: the worker
        // loop breaks on `claim` returning no index, never before.
        if published.generation != observed
            || published.released == 0
            || published.cursor < published.chunks
        {
            return None;
        }
        published.released -= 1;
        published.retired += 1;
        Some(published.retired == published.participants)
    }

    /// Collect the dispatch, clearing the job pointer. `None` until every
    /// participant retired and released its share.
    pub(crate) fn collect(&mut self) -> Option<u64> {
        let Self::Dispatching(published) = self else {
            return None;
        };
        if published.retired != published.participants || published.holding != 0 {
            return None;
        }
        let generation = published.generation;
        *self = Self::Idle { generation };
        Some(generation)
    }
}

fn observed_priority() -> String {
    #[cfg(target_os = "macos")]
    {
        let mut class = libc::qos_class_t::QOS_CLASS_UNSPECIFIED;
        let mut relative = 0;
        // SAFETY: valid output pointers and the calling thread's live handle.
        let status = unsafe {
            libc::pthread_get_qos_class_np(libc::pthread_self(), &raw mut class, &raw mut relative)
        };
        if status == 0 {
            return format!("macos-qos={},relative={relative}", class as u32);
        }
        format!("unavailable:macos-qos-query={status}")
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: both operations concern only this calling thread.
        let tid = unsafe { libc::syscall(libc::SYS_gettid) };
        let Ok(tid) = libc::id_t::try_from(tid) else {
            return "unavailable:linux-tid".into();
        };
        // SAFETY: errno is thread-local; getpriority reads this live thread.
        unsafe { *libc::__errno_location() = 0 };
        let nice = unsafe { libc::getpriority(libc::PRIO_PROCESS, tid) };
        let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        if nice != -1 || errno == 0 {
            return format!("linux-nice={nice}");
        }
        format!("unavailable:linux-priority-query={errno}")
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        "unavailable:unsupported-platform".into()
    }
}

/// A fixed pool of worker threads. Dropping the pool joins them.
pub struct WorkerPool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    workers: NonZeroUsize,
    priority_observations: Vec<String>,
}

impl WorkerPool {
    /// Start `workers` threads at `priority`.
    #[must_use]
    pub fn new(workers: NonZeroUsize, priority: WorkerPriority) -> Self {
        let shared = Arc::new(Shared::new(workers.get()));
        let (priority_tx, priority_rx) = channel();
        let handles = (0..workers.get())
            .map(|worker| {
                let shared = Arc::clone(&shared);
                let priority_tx = priority_tx.clone();
                std::thread::spawn(move || {
                    apply_priority(priority);
                    drop(priority_tx.send(observed_priority()));
                    drop(priority_tx);
                    worker_loop(&shared, worker);
                })
            })
            .collect();
        drop(priority_tx);
        let priority_observations = priority_rx.into_iter().collect();
        Self {
            shared,
            handles,
            workers,
            priority_observations,
        }
    }

    /// The number of worker threads.
    #[must_use]
    pub fn workers(&self) -> usize {
        self.workers.get()
    }

    /// Scheduling classes queried on the actual pool threads after applying
    /// the requested policy. Query failure is explicit, never a policy claim.
    #[must_use]
    pub fn priority_observations(&self) -> Vec<String> {
        self.priority_observations.clone()
    }

    /// Run `work(i)` for every chunk index `0..chunks` across the workers and
    /// return the outputs **ordered by chunk index**, whatever the worker
    /// count or completion order. A panic inside `work` becomes `Err` for
    /// that chunk; it never takes a worker down.
    ///
    /// One chunk runs inline on the caller's thread. Any other count publishes
    /// one fork-join dispatch: the workers claim indexes from an atomic cursor
    /// and the caller returns only after every worker released the job.
    #[must_use]
    pub fn run_chunks<T, F>(&self, chunks: u64, work: F) -> Vec<Result<T, String>>
    where
        T: Send + 'static,
        F: Fn(u64) -> T + Send + Sync + 'static,
    {
        let Ok(count) = usize::try_from(chunks) else {
            return vec![Err("chunk count exceeds the address space".to_owned())];
        };
        if count == 0 {
            return Vec::new();
        }
        if count == 1 {
            // One chunk runs at the caller's priority, on the caller's thread,
            // with the caller thread's native scratch pool.
            return vec![
                catch_unwind(AssertUnwindSafe(|| work(0)))
                    .map_err(|payload| panic_message(payload.as_ref())),
            ];
        }
        let slots = Slots::new(count);
        let _dispatch = self
            .shared
            .dispatch
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        // A worker that announced its exit is as gone as a finished thread:
        // selecting it would publish a share no live thread claims, and the
        // caller would drop that share — the capture included — itself.
        let participants: Vec<usize> = (0..self.workers.get())
            .filter(|worker| {
                !self.shared.exiting[*worker].load(Ordering::Acquire)
                    && !self.handles[*worker].is_finished()
            })
            .collect();
        let shared = &self.shared;
        if participants.is_empty() || shared.shutdown.load(Ordering::Acquire) {
            return slots.finish();
        }
        let work = Arc::new(work);
        let work_ptr = SharedPtr(Arc::as_ptr(&work));
        let job = |index: u64| {
            // SAFETY: every chunk runs on a participant that holds a share of
            // `work` for as long as it can run one, so the pointee outlives the
            // call.
            let outcome = catch_unwind(AssertUnwindSafe(|| unsafe { work_ptr.get()(index) }))
                .map_err(|payload| panic_message(payload.as_ref()));
            slots.store(index, outcome);
        };
        // SAFETY: only a worker of the dispatch published below reads this
        // pointer, and `job` (with the slots it borrows) stays on this frame
        // until the dispatch is collected, so only the lifetime is erased.
        let erased = unsafe { std::mem::transmute::<&(dyn Fn(u64) + Sync), ErasedJob>(&job) };
        for ticket in 0..participants.len() {
            let share: Share = Arc::clone(&work) as Share;
            // SAFETY: the dispatch lock is held, so no worker claims a share.
            unsafe { *shared.shares[ticket].get() = Some(share) };
        }
        shared.cursor.store(0, Ordering::Relaxed);
        shared.chunks.store(chunks, Ordering::Relaxed);
        shared.completed.store(0, Ordering::Relaxed);
        for retired in &shared.retired {
            retired.store(false, Ordering::Relaxed);
        }
        shared.share_ticket.store(0, Ordering::Relaxed);
        shared
            .shares_published
            .store(participants.len() as u64, Ordering::Relaxed);
        // SAFETY: the dispatch lock is held, so the pointer is written only
        // here, and it is cleared below once every participant retired.
        unsafe { *shared.job.get() = Some(erased) };
        // Transfer ownership before publishing: workers may finish immediately.
        drop(work);
        shared.generation.fetch_add(1, Ordering::Release);
        shared.wake_all();
        self.wait_for_completion(&participants);
        // SAFETY: every participant retired or lost its thread before it could
        // retire, so no worker reads the job pointer from here on.
        unsafe { *shared.job.get() = None };
        for slot in &shared.shares {
            // A participant that died before claiming its share leaves it
            // here. SAFETY: the dispatch is collected, so no worker claims it.
            drop(unsafe { (*slot.get()).take() });
        }
        slots.finish()
    }

    /// Wait until every participant of the published dispatch retired or lost
    /// its thread, spinning briefly first and then parking.
    fn wait_for_completion(&self, participants: &[usize]) {
        let started = Instant::now();
        while !self.participants_done(participants) {
            if started.elapsed() >= HANDOFF_SPIN {
                let mut guard = self
                    .shared
                    .park
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                while !self.participants_done(participants) {
                    guard = self
                        .shared
                        .wake
                        .wait_timeout(guard, HANDOFF_SPIN)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0;
                }
                return;
            }
            std::hint::spin_loop();
        }
    }

    /// Whether every participant retired, or lost its thread before it could.
    /// The counter alone cannot establish retirement: a worker can be
    /// preempted between incrementing it and publishing its retirement flag.
    fn participants_done(&self, participants: &[usize]) -> bool {
        participants.iter().all(|worker| {
            self.shared.retired[*worker].load(Ordering::Acquire)
                || self.handles[*worker].is_finished()
        })
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        // Advance the generation so a worker that already passed the shutdown
        // check before parking still wakes and sees it.
        self.shared.generation.fetch_add(1, Ordering::Release);
        self.shared.wake_all();
        for handle in self.handles.drain(..) {
            drop(handle.join());
        }
    }
}

fn panic_message(payload: &dyn Any) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        format!("kernel panicked: {message}")
    } else if let Some(message) = payload.downcast_ref::<String>() {
        format!("kernel panicked: {message}")
    } else {
        "kernel panicked".to_owned()
    }
}

#[cfg(test)]
#[path = "pool_proof_test.rs"]
mod proof_tests;

#[cfg(test)]
#[path = "pool_test.rs"]
mod tests;
