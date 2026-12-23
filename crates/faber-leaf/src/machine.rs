//! Deadline-aware host telemetry for `machina:specimen`, with a cached interval snapshot.
//!
//! One nonnegative integer deadline in milliseconds enters `serve`; a map containing `stale`,
//! `age_ms`, `cores`, `memory`, and `procs` leaves it. CPU values are interval nanoseconds, not
//! lifetime counters or percentages; memory values are current byte counts. Raw counters and the
//! last rendered interval live together in a process-global previous-sample slot.
//!
//! Positive deadlines start a worker and bound the channel wait, not total scheduling or syscall
//! time. A timeout replays the previous render while an uncancelled read may update it later.
//! Zero only replays the cache and starts no read. Generations and timestamps reject older arrivals;
//! baseline selection and publication share a critical section. Resetting the cache neither
//! cancels nor joins workers, so execution boundaries must account for outstanding reads before
//! clearing it.
//!
//! Native collection is macOS-only and reads memory, Mach CPU counters, and best-effort process
//! rows. Unsupported hosts and required-query failures return `LeafError` when received in time;
//! timed-out worker errors are discarded. There is no diagnostic rendering or process mutation.
//! Process CPU scaling assumes libproc returns Mach ticks; that unit assumption is not verified.
//! [`crate::serve`] owns registration and [`crate::reset_execution_state`] coordinates resets;
//! [`Reply`] carries the rendered data without compiler identities or a per-caller baseline.

#[cfg(test)]
#[path = "machine_test.rs"]
mod tests;

use crate::error::LeafError;
use crate::value::{Arg, Reply};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// The single host-snapshot route; unsupported names must remain unclaimed.
const ROUTE: &str = "machina:specimen";

/// Route names this leaf serves. Must match the `serve` match arms below.
pub(crate) const ROUTES: &[&str] = &[ROUTE, "machina:capability"];

/// Maximum process rows in a rendered snapshot: 64.
///
/// Rows are ordered by descending interval CPU time, then ascending pid on ties. The raw baseline
/// retains all collected rows, so truncation does not discard counters needed by the next sample.
/// This limits output size, not the number of pids the collector queries or keeps as a baseline.
pub const MAX_PROCS: usize = 64;

/// One named core's cumulative finite-width state counters and scheduling-tick rate.
/// Names, not positions, match cores across samples; rollover is differenced per state.
struct CoreTicks {
    /// Matching key; native enumeration spells this `cpu{index}`, not a persistent hardware id.
    name: String,
    /// Cumulative user scheduling ticks, wrapping at the native counter width.
    user_ticks: u32,
    /// Cumulative kernel scheduling ticks at the same width and rate as the user counter.
    system_ticks: u32,
    /// Cumulative idle scheduling ticks; included in total but not busy time.
    idle_ticks: u32,
    /// Cumulative nice-priority user scheduling ticks; included in busy time.
    nice_ticks: u32,
    /// Scheduling ticks per second used to convert this core's interval, not Mach absolute time.
    tick_hz: u64,
}

/// One process row's cumulative CPU nanoseconds and current resident bytes.
/// Matching uses only pid, not a process start identity; a reused pid can share an old baseline.
struct ProcTicks {
    /// OS process id used as the entire matching key; no start-time discriminator is retained.
    pid: i64,
    /// Best-effort short process name, not a command line or executable path.
    command: String,
    /// Cumulative user plus system CPU after the collector's assumed native-unit conversion.
    cpu_ns: u64,
    /// Current resident size in bytes, without subtracting a previous memory sample.
    mem_bytes: u64,
}

/// Raw counters and memory values from one worker read, before interval rendering.
///
/// Native collection stamps `taken_at` after memory queries and before CPU/process queries; it is
/// an ordering/age marker, not an atomic sample timestamp or a read-completion guarantee.
pub(crate) struct Collected {
    /// Monotonic age marker used to reject a later baseline for a late read.
    taken_at: Instant,
    /// Host-order CPU counters; an empty vector supplies no CPU interval information.
    cores: Vec<CoreTicks>,
    /// Wired, active, and compressed memory converted to bytes by the native collector.
    used_bytes: u64,
    /// Physical memory bytes reported by the host query.
    total_bytes: u64,
    /// All readable process rows; inaccessible or vanished processes may be absent.
    procs: Vec<ProcTicks>,
}

/// One core's busy/total nanoseconds across the sampling interval.
struct IntervalCore {
    /// Matching name copied from the fresh sample, retaining native enumeration order.
    name: String,
    /// User plus system plus nice elapsed CPU, clamped to a nonnegative signed integer.
    busy_ns: i64,
    /// Busy plus idle elapsed CPU; zero when no matching baseline exists.
    total_ns: i64,
}

/// One process row's interval CPU nanoseconds and current, not differenced, resident bytes.
struct IntervalProc {
    /// Current pid, also the ascending tie-breaker for equal CPU intervals.
    pid: i64,
    /// Name from the current read; not used for baseline identity.
    command: String,
    /// Nonnegative CPU difference; zero for new pids or a decreasing cumulative counter.
    cpu_ns: i64,
    /// Current resident bytes, clamped to fit the reply integer.
    mem_bytes: i64,
}

/// The rendered snapshot a reply replays, in interval units.
struct Rendered {
    /// Already differenced cores in fresh host order.
    cores: Vec<IntervalCore>,
    /// Current active, wired, and compressed memory bytes, clamped for the reply carrier.
    used_bytes: i64,
    /// Current physical memory bytes, clamped independently of used memory.
    total_bytes: i64,
    /// Ranked and capped process intervals; raw baseline rows remain in `Previous`.
    procs: Vec<IntervalProc>,
}

/// The last completed sample: absolutes for differencing, render for replay.
struct Previous {
    /// Issue order of the read that produced this snapshot. A straggler whose
    /// generation is older than the slot's is rejected on arrival.
    generation: u64,
    /// Age marker of this collection, independent of the order in which workers completed.
    taken_at: Instant,
    /// Full cumulative per-core state, before interval conversion and signed clamping.
    cores_ticks: Vec<CoreTicks>,
    /// All collected process counters, including rows omitted from the capped render.
    proc_ticks: Vec<ProcTicks>,
    /// Interval computed at publication; replay must not difference these counters again.
    rendered: Rendered,
}

/// `None` means no cached sample; replay then returns empty rows and zero memory.
static PREVIOUS: Mutex<Option<Previous>> = Mutex::new(None);

/// Test-only callback type for deterministic host-collection fixtures.
#[cfg(test)]
pub(crate) type CollectOverride =
    std::sync::Arc<dyn Fn() -> Result<Collected, LeafError> + Send + Sync>;

#[cfg(test)]
static COLLECT_OVERRIDE: Mutex<Option<CollectOverride>> = Mutex::new(None);

/// Issue counter used to reject older cache writes, independently of the age marker taken during
/// collection.
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// Recover a poisoned cache lock so one failed caller does not disable later sampling.
fn slot() -> MutexGuard<'static, Option<Previous>> {
    match PREVIOUS.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Clear the raw baseline and cached render without collecting a new sample.
///
/// The next cache-only call returns stale, empty data with age zero. The issue counter is not
/// reset, and outstanding workers are neither cancelled nor joined: they can repopulate the
/// slot afterward. Coordinate this with execution boundaries and other sampler users.
pub fn reset_previous() {
    *slot() = None;
}

/// Replace the worker's host collector for deterministic tests; `None` restores native reads.
/// Tests must serialize access and finish their workers before removing an override.
#[cfg(test)]
pub(crate) fn set_collect_override(f: Option<CollectOverride>) {
    match COLLECT_OVERRIDE.lock() {
        Ok(mut guard) => *guard = f,
        Err(poisoned) => *poisoned.into_inner() = f,
    }
}

/// Whether `route` belongs to this leaf. Pure name lookup; samples nothing.
///
/// Resolve an operation name under `faber:machine/<op>` to its registered legacy route string.
#[must_use]
pub(crate) fn legacy_route_for_op(op: &str) -> Option<&'static str> {
    ROUTES.iter().copied().find(|route| {
        route
            .split_once(':')
            .is_some_and(|(_, suffix)| suffix == op)
    })
}

/// The name is recognized on every platform, including those where native collection is
/// unavailable. This does not inspect the previous-sample cache or establish host support.
#[must_use]
pub fn is_route(route: &str) -> bool {
    ROUTES.contains(&route)
}

/// Sample or replay `machina:specimen`; unknown routes return `None` without reading the host.
///
/// Requires exactly one nonnegative integer `deadline_ms`. Zero starts no worker; a positive
/// value waits for a collection result, then either returns fresh data or replays the cache.
/// Fresh replies have `stale: false` and `age_ms: 0`; replay has `stale: true` and the elapsed
/// milliseconds since the cached age marker. With no cache, replay has age zero, zero memory,
/// and empty core/process lists. Age and unsigned host quantities clamp at `i64::MAX`.
///
/// The reply map has `cores` rows `{name, busy_ns, total_ns}`, a `memory` map
/// `{used_bytes, total_bytes}`, and `procs` rows `{pid, command, cpu_ns, mem_bytes}`. Missing
/// baselines yield zero CPU intervals. Processes sort by descending CPU interval then pid and
/// are capped at `MAX_PROCS`; cores preserve host order. A stale reply reuses the already rendered
/// interval rather than subtracting counters a second time. Names and pids are the matching keys;
/// exited pids disappear, decreasing process counters yield zero, and core states use wrapping
/// differences. The native collector's assumption about process CPU units is not verified; the
/// scaling helper and its arithmetic test do not establish the libproc API's unit contract.
///
/// The deadline bounds only the channel wait after starting the reader. It is not a sampling
/// period, a whole-call time bound, or worker cancellation. Timeout/disconnection returns a stale
/// reply, and a successful late read can update the shared cache for any caller. Cache-only reads
/// do not advance the baseline. There is no per-execution or per-caller sampling history.
///
/// # Errors
///
/// Known routes return `Some(Err(_))` for invalid deadline arguments or a host collection error
/// received before the wait expires. Native collection on non-macOS hosts is unavailable. Timeout
/// itself is successful stale data; a later worker failure is not reported to this caller.
///
/// # Panics
///
/// Starting a reader or late-result watcher can panic if the OS cannot create a thread.
pub fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    let result = match route {
        "machina:specimen" => sample(args),
        "machina:capability" => capability(args),
        _ => return None,
    };
    Some(result)
}

/// Host-supplied point-in-time device report. The host owns discovery and admission;
/// the leaf does not link to any device backend.
pub type DeviceProvider = fn() -> Result<Reply, LeafError>;

static DEVICE_PROVIDER: Mutex<Option<DeviceProvider>> = Mutex::new(None);

/// Install or remove the process-wide device capability provider.
/// The host must coordinate changes with concurrent executions.
pub fn install_device_provider(provider: Option<DeviceProvider>) {
    *DEVICE_PROVIDER.lock().unwrap_or_else(|e| e.into_inner()) = provider;
}

fn capability(args: &[Arg]) -> Result<Reply, LeafError> {
    const CAPABILITY: &str = "machina:capability";
    if !args.is_empty() {
        return Err(LeafError::invalid_argument(
            CAPABILITY,
            "expected no arguments",
        ));
    }
    // Copy the function pointer before invoking host code; do not hold the lock across a probe.
    let provider = *DEVICE_PROVIDER.lock().unwrap_or_else(|e| e.into_inner());
    match provider {
        Some(probe) => probe(),
        None => Err(LeafError::unavailable(
            CAPABILITY,
            "device capability provider not installed",
        )),
    }
}

/// Separate cache-only reads from worker reads, then retain timed-out receivers for late success.
/// A disconnected channel takes the same stale fallback as a timeout.
fn sample(args: &[Arg]) -> Result<Reply, LeafError> {
    let deadline_ms = match args {
        [Arg::Int(ms)] => *ms,
        [] => return Err(LeafError::invalid_argument(ROUTE, "missing deadline_ms")),
        _ => {
            return Err(LeafError::invalid_argument(
                ROUTE,
                "deadline_ms must be int",
            ));
        }
    };
    if deadline_ms < 0 {
        return Err(LeafError::invalid_argument(
            ROUTE,
            "deadline_ms must be non-negative",
        ));
    }
    // WHY: 0 means "never wait" — no thread is spawned, so the reply is the
    // slot's contents by construction and deadline-0 stays deterministic.
    if deadline_ms == 0 {
        return Ok(previous_reply());
    }
    // WHY: the generation is taken before the read starts, so a straggler that
    // started first can never outrank a snapshot that started later.
    let generation = GENERATION.fetch_add(1, Ordering::SeqCst) + 1;
    let (tx, rx) = std::sync::mpsc::channel::<Result<Collected, LeafError>>();
    std::thread::spawn(move || {
        // The timeout path hands the receiver to a watcher instead of cancelling this worker.
        // If no receiver survives, dropping the send result also drops the unobserved sample.
        let _sent = tx.send(read_host());
    });
    let wait = Duration::from_millis(u64::try_from(deadline_ms).unwrap_or(u64::MAX));
    match rx.recv_timeout(wait) {
        Ok(Ok(fresh)) => Ok(store_and_render(generation, fresh)),
        Ok(Err(error)) => Err(error),
        Err(_timeout) => {
            // A separate watcher owns the receiver after this call returns; the collector keeps
            // running. Only a successful late read is a candidate to replace the cache.
            std::thread::spawn(move || {
                if let Ok(Ok(late)) = rx.recv() {
                    store_late(generation, late);
                }
            });
            Ok(previous_reply())
        }
    }
}

/// Render a timely result and publish it only if both its generation and timestamp advance.
fn store_and_render(generation: u64, fresh: Collected) -> Reply {
    let mut guard = slot();
    let accepted = guard
        .as_ref()
        .is_none_or(|prev| prev.generation < generation && prev.taken_at <= fresh.taken_at);
    let rendered = render_intervals(guard.as_ref().filter(|_| accepted), &fresh);
    let reply = snapshot_reply(&rendered, false, 0);
    if accepted {
        *guard = Some(make_previous(generation, fresh, Some(rendered)));
    }
    reply
}

/// Seed a cache snapshot in tests without bypassing its ordering rules.
#[cfg(test)]
fn store_if_newer(previous: Previous) {
    let mut guard = slot();
    if guard.as_ref().is_none_or(|prev| {
        prev.generation < previous.generation && prev.taken_at <= previous.taken_at
    }) {
        *guard = Some(previous);
    }
}

/// Store a late collection against the snapshot that is current when it lands.
/// A late read never had a slot of its own, so the stored snapshot is the only
/// interval baseline available; rendering against `None` would drop the CPU
/// signal from every replay even though the counters moved. A slot with a
/// newer generation or timestamp rejects the straggler outright.
fn store_late(generation: u64, collected: Collected) {
    let mut guard = slot();
    let accepted = guard
        .as_ref()
        .is_none_or(|prev| prev.generation < generation && prev.taken_at <= collected.taken_at);
    if !accepted {
        return;
    }
    let rendered = render_intervals(guard.as_ref(), &collected);
    *guard = Some(make_previous(generation, collected, Some(rendered)));
}

/// Keep raw counters for the next difference and the completed interval for cache replay.
/// `None` renders without a baseline, producing zero CPU intervals rather than lifetime usage.
fn make_previous(generation: u64, collected: Collected, rendered: Option<Rendered>) -> Previous {
    let rendered = rendered.unwrap_or_else(|| render_intervals(None, &collected));
    Previous {
        generation,
        taken_at: collected.taken_at,
        cores_ticks: collected.cores,
        proc_ticks: collected.procs,
        rendered,
    }
}

/// Construct a memory-only sample at the current age marker for portable worker tests.
#[cfg(test)]
pub(crate) fn collected_for_test(used_bytes: u64) -> Collected {
    Collected {
        taken_at: Instant::now(),
        cores: Vec::new(),
        used_bytes,
        total_bytes: 0,
        procs: Vec::new(),
    }
}

/// Difference CPU counters while retaining current memory, clamping unsigned reply values.
/// `old`, when present, must not be stamped later than `fresh`.
fn render_intervals(old: Option<&Previous>, fresh: &Collected) -> Rendered {
    Rendered {
        cores: interval_cores(old, fresh),
        used_bytes: i64::try_from(fresh.used_bytes).unwrap_or(i64::MAX),
        total_bytes: i64::try_from(fresh.total_bytes).unwrap_or(i64::MAX),
        procs: interval_procs(old, fresh),
    }
}

/// Match by core name, preserving fresh order and zeroing intervals with no matching baseline.
/// Busy time includes user, system, and nice states; total additionally includes idle time.
fn interval_cores(old: Option<&Previous>, fresh: &Collected) -> Vec<IntervalCore> {
    debug_assert!(old.is_none_or(|previous| previous.taken_at <= fresh.taken_at));
    fresh
        .cores
        .iter()
        .map(|core| {
            let previous = old.and_then(|previous| {
                previous
                    .cores_ticks
                    .iter()
                    .find(|previous_core| previous_core.name == core.name)
            });
            let (busy_ns, total_ns) = previous.map_or((0, 0), |previous_core| {
                // WHY: Mach exposes each CPU state as a finite-width counter.
                // Difference each state before summing so one state's rollover
                // cannot erase progress in another (or make total < busy).
                let user_ticks = core.user_ticks.wrapping_sub(previous_core.user_ticks);
                let system_ticks = core.system_ticks.wrapping_sub(previous_core.system_ticks);
                let idle_ticks = core.idle_ticks.wrapping_sub(previous_core.idle_ticks);
                let nice_ticks = core.nice_ticks.wrapping_sub(previous_core.nice_ticks);
                let busy_ticks =
                    u64::from(user_ticks) + u64::from(system_ticks) + u64::from(nice_ticks);
                let total_ticks = busy_ticks + u64::from(idle_ticks);
                (
                    ticks_to_ns(busy_ticks, core.tick_hz),
                    ticks_to_ns(total_ticks, core.tick_hz),
                )
            });
            IntervalCore {
                name: core.name.clone(),
                busy_ns: i64::try_from(busy_ns).unwrap_or(i64::MAX),
                total_ns: i64::try_from(total_ns).unwrap_or(i64::MAX),
            }
        })
        .collect()
}

/// Difference CPU by pid, clamp counter decreases to zero, then rank and truncate the rows.
/// Only current processes are emitted. Pid reuse is not distinguished from continued execution.
fn interval_procs(old: Option<&Previous>, fresh: &Collected) -> Vec<IntervalProc> {
    debug_assert!(old.is_none_or(|previous| previous.taken_at <= fresh.taken_at));
    let mut rows = fresh
        .procs
        .iter()
        .map(|proc_row| {
            let previous = old.and_then(|previous| {
                previous
                    .proc_ticks
                    .iter()
                    .find(|previous_proc| previous_proc.pid == proc_row.pid)
            });
            let cpu_ns = previous.map_or(0, |previous_proc| {
                i64::try_from(proc_row.cpu_ns.saturating_sub(previous_proc.cpu_ns))
                    .unwrap_or(i64::MAX)
            });
            IntervalProc {
                pid: proc_row.pid,
                command: proc_row.command.clone(),
                cpu_ns,
                mem_bytes: i64::try_from(proc_row.mem_bytes).unwrap_or(i64::MAX),
            }
        })
        .collect::<Vec<_>>();
    rows.sort_by(|left, right| {
        right
            .cpu_ns
            .cmp(&left.cpu_ns)
            .then_with(|| left.pid.cmp(&right.pid))
    });
    rows.truncate(MAX_PROCS);
    rows
}

/// Replay a stored interval without modifying its baseline; no cache is stale empty data.
fn previous_reply() -> Reply {
    match slot().as_ref() {
        Some(previous) => {
            let age_ms =
                i64::try_from(Instant::now().duration_since(previous.taken_at).as_millis())
                    .unwrap_or(i64::MAX);
            snapshot_reply(&previous.rendered, true, age_ms)
        }
        None => snapshot_reply(
            &Rendered {
                cores: Vec::new(),
                used_bytes: 0,
                total_bytes: 0,
                procs: Vec::new(),
            },
            true,
            0,
        ),
    }
}

/// Assemble the route's fixed field names; list order comes from the rendered snapshot.
fn snapshot_reply(rendered: &Rendered, stale: bool, age_ms: i64) -> Reply {
    Reply::Map(vec![
        ("stale".to_owned(), Reply::Bool(stale)),
        ("age_ms".to_owned(), Reply::Int(age_ms)),
        (
            "cores".to_owned(),
            Reply::List(rendered.cores.iter().map(core_reply).collect()),
        ),
        (
            "memory".to_owned(),
            Reply::Map(vec![
                ("used_bytes".to_owned(), Reply::Int(rendered.used_bytes)),
                ("total_bytes".to_owned(), Reply::Int(rendered.total_bytes)),
            ]),
        ),
        (
            "procs".to_owned(),
            Reply::List(rendered.procs.iter().map(proc_reply).collect()),
        ),
    ])
}

/// Encode one named CPU interval in nanoseconds, without calculating a percentage.
fn core_reply(core: &IntervalCore) -> Reply {
    Reply::Map(vec![
        ("name".to_owned(), Reply::Str(core.name.clone())),
        ("busy_ns".to_owned(), Reply::Int(core.busy_ns)),
        ("total_ns".to_owned(), Reply::Int(core.total_ns)),
    ])
}

/// Encode one ranked process interval with its current resident byte count.
fn proc_reply(proc_row: &IntervalProc) -> Reply {
    Reply::Map(vec![
        ("pid".to_owned(), Reply::Int(proc_row.pid)),
        ("command".to_owned(), Reply::Str(proc_row.command.clone())),
        ("cpu_ns".to_owned(), Reply::Int(proc_row.cpu_ns)),
        ("mem_bytes".to_owned(), Reply::Int(proc_row.mem_bytes)),
    ])
}

/// The reader thread's host read. Tests substitute `COLLECT_OVERRIDE`; every
/// other build reaches `collect()` unchanged.
fn read_host() -> Result<Collected, LeafError> {
    #[cfg(test)]
    {
        // WHY: the Arc is cloned out and the guard dropped at this `;` before
        // the closure runs. Holding the lock across a blocking read would
        // deadlock a second reader.
        let override_fn = match COLLECT_OVERRIDE.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        if let Some(f) = override_fn {
            return f();
        }
    }
    collect()
}

/// Gather required memory/CPU data and best-effort processes; these queries are not atomic.
/// Failure of a required query aborts this read rather than caching a partial snapshot.
#[cfg(target_os = "macos")]
fn collect() -> Result<Collected, LeafError> {
    let total_bytes = total_memory()?;
    let used_bytes = used_memory()?;
    Ok(Collected {
        taken_at: Instant::now(),
        cores: collect_cores()?,
        used_bytes,
        total_bytes,
        procs: collect_procs(),
    })
}

/// Mach absolute-time tick-to-nanosecond ratio. A failed query or zero denominator falls back to
/// 1:1, retaining the process table at a potentially wrong scale instead of failing the read.
#[cfg(target_os = "macos")]
#[allow(deprecated)]
fn mach_timebase() -> (u32, u32) {
    let mut info = std::mem::MaybeUninit::<libc::mach_timebase_info>::zeroed();
    // SAFETY: `mach_timebase_info` writes one timebase struct to `info`.
    let status = unsafe { libc::mach_timebase_info(info.as_mut_ptr()) };
    if status != 0 {
        return (1, 1);
    }
    // SAFETY: a successful call initialized the full timebase struct.
    let info = unsafe { info.assume_init() };
    if info.denom == 0 {
        (1, 1)
    } else {
        (info.numer, info.denom)
    }
}

/// Apply the native timebase ratio with integer truncation; a zero denominator returns zero.
/// The `u128` intermediate covers the full `u64 * u32` product; results above `u64::MAX` clamp.
#[cfg(target_os = "macos")]
fn scale_mach_ticks(ticks: u64, numer: u32, denom: u32) -> u64 {
    if denom == 0 {
        0
    } else {
        u64::try_from(u128::from(ticks) * u128::from(numer) / u128::from(denom)).unwrap_or(u64::MAX)
    }
}

/// Enumerate libproc pids with bounded buffer-growth retries and read each row independently.
/// A listing failure yields no rows; a short per-pid read skips that process. CPU totals are scaled
/// with the Mach timebase, names are decoded lossily, and resident memory is retained in bytes.
/// The assumption that these libproc CPU totals use Mach ticks is not verified; the tests only
/// pin the scaling arithmetic.
#[cfg(target_os = "macos")]
fn collect_procs() -> Vec<ProcTicks> {
    // `PROC_ALL_PIDS` is defined by libproc.h but is not exported by libc.
    const PROC_ALL_PIDS: u32 = 1;

    // SAFETY: a null buffer with size zero asks libproc for the required size.
    let initial_size = unsafe { libc::proc_listpids(PROC_ALL_PIDS, 0, std::ptr::null_mut(), 0) };
    if initial_size < 0 {
        // Process rows are best-effort: a failed listing costs the snapshot
        // its process table, not its memory and CPU.
        return Vec::new();
    }
    let pid_size = std::mem::size_of::<u32>();
    let initial_pids = usize::try_from(initial_size).unwrap_or(0) / pid_size;
    let mut pids = vec![0_u32; initial_pids.saturating_add(64)];
    let mut retries = 0;
    // WHY: a listing that exactly fills the buffer cannot be told apart from a
    // truncated one, so the buffer keeps slack and a full listing is retried
    // larger.
    let pid_count = loop {
        let buffer_bytes = pids.len().saturating_mul(pid_size);
        let buffer_size = i32::try_from(buffer_bytes).unwrap_or(i32::MAX);
        // SAFETY: `pids` is writable for `buffer_size` bytes.
        let listed =
            unsafe { libc::proc_listpids(PROC_ALL_PIDS, 0, pids.as_mut_ptr().cast(), buffer_size) };
        if listed < 0 {
            return Vec::new();
        }
        let listed_bytes = usize::try_from(listed).unwrap_or(usize::MAX);
        if listed_bytes < usize::try_from(buffer_size).unwrap_or(0) {
            break (listed_bytes / pid_size).min(pids.len());
        }
        if retries == 3 {
            break pids.len();
        }
        retries += 1;
        let required_pids = listed_bytes / pid_size;
        pids.resize(required_pids.saturating_add(64), 0);
    };

    let (numer, denom) = mach_timebase();
    let info_size =
        i32::try_from(std::mem::size_of::<libc::proc_taskallinfo>()).unwrap_or(i32::MAX);
    let mut procs = Vec::with_capacity(pid_count);
    for &pid in &pids[..pid_count] {
        let mut info = std::mem::MaybeUninit::<libc::proc_taskallinfo>::zeroed();
        // SAFETY: `info` is writable for the exact task-all-info structure size.
        let read = unsafe {
            libc::proc_pidinfo(
                pid.cast_signed(),
                libc::PROC_PIDTASKALLINFO,
                0,
                info.as_mut_ptr().cast(),
                info_size,
            )
        };
        if read != info_size {
            continue;
        }
        // SAFETY: `proc_pidinfo` returned the exact structure size.
        let info = unsafe { info.assume_init() };
        let name = if info.pbsd.pbi_name[0] != 0 {
            &info.pbsd.pbi_name[..]
        } else {
            &info.pbsd.pbi_comm[..]
        };
        let command_bytes = name
            .iter()
            .take_while(|&&byte| byte != 0)
            .map(|&byte| byte.cast_unsigned())
            .collect::<Vec<_>>();
        procs.push(ProcTicks {
            pid: i64::from(pid),
            command: String::from_utf8_lossy(&command_bytes).into_owned(),
            cpu_ns: scale_mach_ticks(
                info.ptinfo
                    .pti_total_user
                    .saturating_add(info.ptinfo.pti_total_system),
                numer,
                denom,
            ),
            mem_bytes: info.ptinfo.pti_resident_size,
        });
    }
    procs
}

/// Scheduling-tick rate of the host CPU counters, in Hz. `_SC_CLK_TCK` is the
/// scale `host_processor_info` publishes its counters against.
#[cfg(target_os = "macos")]
fn tick_hz() -> u64 {
    // SAFETY: `sysconf` takes a scalar selector and writes no output buffer.
    let hz = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    if hz <= 0 {
        100
    } else {
        u64::try_from(hz).unwrap_or(100)
    }
}

/// Convert host processor counters, whose unit is one scheduling tick, to ns.
/// Multiplication saturates before division, and zero Hz returns zero; huge inputs may therefore
/// understate the mathematical result. This scale is separate from process Mach-time conversion.
fn ticks_to_ns(ticks: u64, hz: u64) -> u64 {
    // `checked_div` yields `None` exactly when `hz` is zero, so a host that
    // publishes no tick scale reports 0 instead of dividing.
    ticks
        .saturating_mul(1_000_000_000)
        .checked_div(hz)
        .unwrap_or(0)
}

/// Copy validated Mach CPU-load records, then attempt to release the kernel-allocated array.
/// The release is attempted after successful copying and on checked rejection paths; its return
/// status is ignored. A malformed array or failed query is unavailable, not an empty success.
// The deprecated libc binding still provides the Mach host port required by this API.
#[cfg(target_os = "macos")]
#[allow(deprecated)]
fn collect_cores() -> Result<Vec<CoreTicks>, LeafError> {
    let mut count: libc::natural_t = 0;
    let mut info: libc::processor_info_array_t = std::ptr::null_mut();
    let mut info_count: libc::mach_msg_type_number_t = 0;
    // SAFETY: `count` and `info_count` each point to one output integer of
    // their declared type, and `info` points to one output array pointer; on
    // success the kernel fills the array whose length is `info_count` words.
    let status = unsafe {
        libc::host_processor_info(
            libc::mach_host_self(),
            libc::PROCESSOR_CPU_LOAD_INFO,
            std::ptr::from_mut(&mut count),
            std::ptr::from_mut(&mut info),
            std::ptr::from_mut(&mut info_count),
        )
    };
    if status != libc::KERN_SUCCESS {
        if !info.is_null() {
            // SAFETY: if the failed call returned an allocated `info` array,
            // `info_count` gives its length in integer_t words.
            let _deallocated = unsafe {
                libc::vm_deallocate(
                    libc::mach_task_self(),
                    info as libc::vm_address_t,
                    usize::try_from(info_count)
                        .unwrap_or(usize::MAX)
                        .saturating_mul(std::mem::size_of::<libc::integer_t>()),
                )
            };
        }
        return Err(LeafError::unavailable(
            ROUTE,
            format!("host_processor_info failed ({status})"),
        ));
    }

    let cores = (|| {
        let processor_count = usize::try_from(count).unwrap_or(usize::MAX);
        let info_words = usize::try_from(info_count).unwrap_or(usize::MAX);
        let words_per_record = std::mem::size_of::<libc::processor_cpu_load_info>()
            / std::mem::size_of::<libc::integer_t>();
        let Some(required_words) = processor_count.checked_mul(words_per_record) else {
            return Err(LeafError::unavailable(
                ROUTE,
                "host_processor_info returned an invalid CPU array",
            ));
        };
        if (processor_count > 0 && info.is_null()) || required_words > info_words {
            return Err(LeafError::unavailable(
                ROUTE,
                "host_processor_info returned an invalid CPU array",
            ));
        }

        let records: &[libc::processor_cpu_load_info] = if processor_count == 0 {
            &[]
        } else {
            // SAFETY: successful `host_processor_info` returned `count`
            // records, and the validated `info_count` covers their full size.
            unsafe { std::slice::from_raw_parts(info.cast(), processor_count) }
        };
        let hz = tick_hz();
        let user_index = usize::try_from(libc::CPU_STATE_USER).unwrap_or(0);
        let system_index = usize::try_from(libc::CPU_STATE_SYSTEM).unwrap_or(0);
        let idle_index = usize::try_from(libc::CPU_STATE_IDLE).unwrap_or(0);
        let nice_index = usize::try_from(libc::CPU_STATE_NICE).unwrap_or(0);
        Ok(records
            .iter()
            .enumerate()
            .map(|(index, record)| CoreTicks {
                name: format!("cpu{index}"),
                user_ticks: record.cpu_ticks[user_index],
                system_ticks: record.cpu_ticks[system_index],
                idle_ticks: record.cpu_ticks[idle_index],
                nice_ticks: record.cpu_ticks[nice_index],
                tick_hz: hz,
            })
            .collect())
    })();

    if !info.is_null() {
        // SAFETY: `info` is the kernel-allocated array returned above, and
        // `info_count` gives its length in integer_t words.
        let _deallocated = unsafe {
            libc::vm_deallocate(
                libc::mach_task_self(),
                info as libc::vm_address_t,
                usize::try_from(info_count)
                    .unwrap_or(usize::MAX)
                    .saturating_mul(std::mem::size_of::<libc::integer_t>()),
            )
        };
    }
    cores
}

/// Query physical memory bytes with `HW_MEMSIZE`; propagate a failed sysctl as unavailable.
#[cfg(target_os = "macos")]
fn total_memory() -> Result<u64, LeafError> {
    let mut mib = [libc::CTL_HW, libc::HW_MEMSIZE];
    let mut total: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    // SAFETY: `mib` names the HW_MEMSIZE query; the kernel writes one u64
    // into `total`, and `size` is that buffer's size in bytes.
    let status = unsafe {
        libc::sysctl(
            mib.as_mut_ptr(),
            2,
            std::ptr::from_mut(&mut total).cast(),
            std::ptr::from_mut(&mut size),
            std::ptr::null_mut(),
            0,
        )
    };
    if status != 0 {
        return Err(LeafError::unavailable(
            ROUTE,
            format!(
                "sysctl HW_MEMSIZE failed: {}",
                std::io::Error::last_os_error()
            ),
        ));
    }
    Ok(total)
}

// WHY: libc omits `host_page_size`; the Mach declaration is stable and the
// symbol lives in libSystem, which every macOS binary links.
#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn host_page_size(
        host_priv: libc::host_t,
        out_page_size: *mut libc::vm_size_t,
    ) -> libc::kern_return_t;
}

/// Count active, wired, and compressed pages as used, excluding inactive/free/speculative pages.
/// Both VM statistics and page-size queries are required; page-to-byte multiplication saturates.
// The deprecated libc binding still provides the Mach host port required by this API.
#[cfg(target_os = "macos")]
#[allow(deprecated)]
fn used_memory() -> Result<u64, LeafError> {
    let mut stats = std::mem::MaybeUninit::<libc::vm_statistics64_data_t>::zeroed();
    let mut count = libc::HOST_VM_INFO64_COUNT;
    // SAFETY: `HOST_VM_INFO64` fixes the struct type; the kernel writes a
    // `vm_statistics64_data_t` into `stats` and its word count into `count`.
    let statistics_status = unsafe {
        libc::host_statistics64(
            libc::mach_host_self(),
            libc::HOST_VM_INFO64,
            stats.as_mut_ptr().cast(),
            std::ptr::from_mut(&mut count),
        )
    };
    if statistics_status != libc::KERN_SUCCESS {
        return Err(LeafError::unavailable(
            ROUTE,
            format!("host_statistics64 failed ({statistics_status})"),
        ));
    }
    // SAFETY: the call above returned KERN_SUCCESS, so the whole
    // `vm_statistics64_data_t` was written.
    let stats = unsafe { stats.assume_init() };
    let mut page_size: libc::vm_size_t = 0;
    // SAFETY: `host_page_size` writes one `vm_size_t` into `page_size`.
    let page_size_status =
        unsafe { host_page_size(libc::mach_host_self(), std::ptr::from_mut(&mut page_size)) };
    if page_size_status != libc::KERN_SUCCESS {
        return Err(LeafError::unavailable(
            ROUTE,
            format!("host_page_size failed ({page_size_status})"),
        ));
    }
    // Used = wired (unswappable) + active + compressed. Inactive, free, and
    // speculative pages count as available, not used.
    let pages = u64::from(stats.active_count)
        + u64::from(stats.wire_count)
        + u64::from(stats.compressor_page_count);
    Ok(pages.saturating_mul(u64::try_from(page_size).unwrap_or(u64::MAX)))
}

/// Refuse native collection on unsupported hosts; cache-only calls do not reach this function.
#[cfg(not(target_os = "macos"))]
fn collect() -> Result<Collected, LeafError> {
    Err(LeafError::unavailable(
        ROUTE,
        "host snapshot leaf is macOS-only in this cut",
    ))
}
