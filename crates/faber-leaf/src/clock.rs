//! Blocking host clocks and one-shot sleeping for the `tempus:*` routes.
//!
//! Positional `Arg` values become integer clock readings in nanoseconds or a unit sleep reply.
//! Clock reads accept no arguments; sleep reads a nonnegative millisecond count at position zero
//! and ignores trailing arguments. Invalid arguments return `LeafError` without taking the effect.
//! Wall time clamps pre-epoch dates to zero; nanosecond readings saturate at `i64::MAX`.
//! Wall time may move backwards with host adjustments; it is not an elapsed-time clock. Monotonic
//! time starts at the first monotonic read in the process, not at each execution, and persists
//! through execution-state resets.
//! Process CPU time uses the Unix process clock, with zero for an unavailable clock or other hosts.
//!
//! Sleep blocks the calling thread. Runtime bridges needing cancellation use `sleep_interruptible`
//! rather than `serve`; neither path spawns a worker. Civil datetime and the repeating Norma ticker
//! live above this wire. The crate dispatcher selects this leaf; `crate::error` owns failure facts.

#[cfg(test)]
#[path = "clock_test.rs"]
mod tests;

use crate::error::LeafError;
use crate::value::{Arg, Reply};
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

// Set by the first `tempus:monotonicum` call, so the reading is
// process-relative, not host uptime.
static MONOTONIC_ORIGIN: OnceLock<Instant> = OnceLock::new();

/// Route names this leaf serves. Must match the `serve` match arms below.
pub(crate) const ROUTES: &[&str] = &[
    "tempus:nunc",
    "tempus:monotonicum",
    "tempus:activum",
    "tempus:dormiet",
];

/// Whether `route` belongs to this leaf. Pure name lookup; reads no clock.
#[must_use]
pub fn is_route(route: &str) -> bool {
    ROUTES.contains(&route)
}

/// Classify the three clock reads eligible for inline runtime dispatch, excluding sleeping.
///
/// This is only a route-name test: unknown names return false and no clock is read. Read routes
/// do not sleep, invoke callbacks, or honor cancellation, so a bridge can answer them without a
/// handler thread or reentering its conversation lock. "Pure" describes that scheduling contract,
/// not referential transparency: readings change, and the first monotonic call initializes shared
/// state. `tempus:dormiet` must retain a blocking, cancellation-aware dispatch path.
#[must_use]
pub fn is_pure_read(route: &str) -> bool {
    matches!(
        route,
        "tempus:nunc" | "tempus:monotonicum" | "tempus:activum"
    )
}

/// Read a host clock or block for a one-shot sleep, according to `route`.
///
/// Returns `None` for an unknown name without inspecting `args`. Clock routes return `Reply::Int`
/// nanoseconds; wall time has Unix-epoch origin, monotonic time has a lazy process-local origin,
/// and active time measures CPU usage across the process. Equal readings are valid. CPU zero may
/// mean no measured usage, an unsupported host, or a failed clock read. `tempus:dormiet` returns
/// `Reply::Unit` and does not support cancellation here.
///
/// # Errors
///
/// The inner result is `InvalidArgument` for arguments to a clock read, or for a missing,
/// non-integer, or negative sleep duration. Unavailable CPU clocks produce zero, not an error.
///
/// # Panics
///
/// Sleeping can panic if adding the duration exceeds the host's representable `Instant` range.
pub fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    let result = match route {
        "tempus:nunc" => now(args),
        "tempus:monotonicum" => monotonic(args),
        "tempus:activum" => active(args),
        "tempus:dormiet" => sleep(args, &|| false),
        _ => return None,
    };
    Some(result)
}

/// Sleep for the millisecond count at `args[0]`, polling `is_cancelled` on the calling thread.
///
/// Trailing arguments are ignored. Zero returns unit without consulting the callback. Positive
/// sleeps poll before each sleep of at most 5 ms and once after the deadline; scheduler delays
/// mean this is not a hard upper bound on cancellation latency. The callback must return promptly.
///
/// # Errors
///
/// Returns `InvalidArgument` when the duration is missing, not an integer, or negative, and
/// `Cancelled` when a positive sleep observes cancellation before returning.
///
/// # Panics
///
/// Panics if the duration overflows the host's `Instant` range, or if `is_cancelled` panics.
pub fn sleep_interruptible(
    args: &[Arg],
    is_cancelled: &dyn Fn() -> bool,
) -> Result<Reply, LeafError> {
    sleep(args, is_cancelled)
}

/// Read one required integer position; callers decide whether extra positions are allowed.
fn expect_int(
    route: &'static str,
    args: &[Arg],
    index: usize,
    name: &str,
) -> Result<i64, LeafError> {
    match args.get(index) {
        Some(Arg::Int(value)) => Ok(*value),
        Some(_) => Err(LeafError::invalid_argument(
            route,
            format!("{name} must be numerus"),
        )),
        None => Err(LeafError::invalid_argument(
            route,
            format!("missing {name}"),
        )),
    }
}

/// Require exact zero arity before reading a clock.
fn empty_ok(route: &'static str, args: &[Arg]) -> Result<(), LeafError> {
    if args.is_empty() {
        Ok(())
    } else {
        Err(LeafError::invalid_argument(route, "unexpected arguments"))
    }
}

/// Return Unix-epoch wall nanoseconds, clamping pre-epoch and out-of-range readings.
fn now(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "tempus:nunc";
    empty_ok(ROUTE, args)?;
    // A system clock set before the epoch reports 0 rather than faulting.
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| {
            i64::try_from(elapsed.as_nanos()).unwrap_or(i64::MAX)
        });
    Ok(Reply::Int(nanos))
}

/// Lazily establish a process-wide origin; execution resets deliberately do not affect it.
fn monotonic(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "tempus:monotonicum";
    empty_ok(ROUTE, args)?;
    let origin = MONOTONIC_ORIGIN.get_or_init(Instant::now);
    let nanos = i64::try_from(origin.elapsed().as_nanos()).unwrap_or(i64::MAX);
    Ok(Reply::Int(nanos))
}

/// Expose process-wide CPU nanoseconds, not elapsed wall time or thread-local CPU time.
fn active(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "tempus:activum";
    empty_ok(ROUTE, args)?;
    Ok(Reply::Int(process_cpu_nanos()))
}

/// Use zero as the unsupported/failed CPU-clock sentinel on every platform.
fn process_cpu_nanos() -> i64 {
    #[cfg(unix)]
    {
        unix_process_cpu_nanos().unwrap_or(0)
    }
    #[cfg(windows)]
    {
        windows_process_cpu_nanos().unwrap_or(0)
    }
    #[cfg(not(any(unix, windows)))]
    {
        0
    }
}

/// Read the Windows process CPU clock (`kernel + user` 100-ns FILETIME ticks); `None` means the
/// system call failed or overflowed `i64`.
#[cfg(windows)]
fn windows_process_cpu_nanos() -> Option<i64> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FileTime {
        low_date_time: u32,
        high_date_time: u32,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn GetProcessTimes(
            h_process: *mut std::ffi::c_void,
            lp_creation_time: *mut FileTime,
            lp_exit_time: *mut FileTime,
            lp_kernel_time: *mut FileTime,
            lp_user_time: *mut FileTime,
        ) -> i32;
    }
    let zero = FileTime {
        low_date_time: 0,
        high_date_time: 0,
    };
    let mut creation = zero;
    let mut exit = zero;
    let mut kernel = zero;
    let mut user = zero;
    // SAFETY: `GetCurrentProcess` returns a pseudo-handle valid for the current process, and all
    // four output pointers point to valid local `FileTime` storage.
    let ok = unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &raw mut creation,
            &raw mut exit,
            &raw mut kernel,
            &raw mut user,
        )
    };
    if ok == 0 {
        return None;
    }
    let to_u64 = |ft: FileTime| (u64::from(ft.high_date_time) << 32) | u64::from(ft.low_date_time);
    let total_ticks_100ns = to_u64(kernel).saturating_add(to_u64(user));
    let total_nanos = total_ticks_100ns.saturating_mul(100);
    Some(i64::try_from(total_nanos).unwrap_or(i64::MAX))
}

/// Read the Unix process CPU clock; `None` means the system call failed.
// `time_t` and `c_long` are 32-bit on some Unix hosts, so the widening is
// real there and a no-op on 64-bit ones.
#[cfg(unix)]
#[allow(clippy::useless_conversion)]
fn unix_process_cpu_nanos() -> Option<i64> {
    let mut spec = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `spec` is a valid, writable `timespec` for the whole call, and
    // `clock_gettime` writes nothing else.
    let status = unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &raw mut spec) };
    if status != 0 {
        return None;
    }
    let seconds = i64::from(spec.tv_sec);
    let nanos = i64::from(spec.tv_nsec);
    Some(seconds.saturating_mul(1_000_000_000).saturating_add(nanos))
}

/// Validate before blocking; positive sleeps use a monotonic deadline to avoid wall-clock jumps.
fn sleep(args: &[Arg], is_cancelled: &dyn Fn() -> bool) -> Result<Reply, LeafError> {
    const ROUTE: &str = "tempus:dormiet";
    let ms = expect_int(ROUTE, args, 0, "ms")?;
    if ms < 0 {
        return Err(LeafError::invalid_argument(
            ROUTE,
            "ms must be non-negative",
        ));
    }
    if ms == 0 {
        return Ok(Reply::Unit);
    }
    // A monotonic deadline ignores wall-clock changes; addition may panic if Instant overflows.
    let deadline = Instant::now() + Duration::from_millis(ms.unsigned_abs());
    while Instant::now() < deadline {
        if is_cancelled() {
            return Err(LeafError::cancelled(ROUTE));
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        thread::sleep(remaining.min(Duration::from_millis(5)));
    }
    // Re-checked here: a cancel that lands during the last poll must not be
    // reported as a completed sleep.
    if is_cancelled() {
        return Err(LeafError::cancelled(ROUTE));
    }
    Ok(Reply::Unit)
}
