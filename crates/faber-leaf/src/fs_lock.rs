//! Advisory locks on separately opened sidecar files. Handles own file descriptors.
use crate::error::FsError;
use crate::value::{Arg, Reply};
#[cfg(unix)]
use std::collections::HashMap;
#[cfg(unix)]
use std::fs::{File, OpenOptions};
#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(unix)]
use std::sync::Mutex;
#[cfg(unix)]
use std::sync::atomic::{AtomicI64, Ordering};
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
static NEXT: AtomicI64 = AtomicI64::new(1);
#[cfg(unix)]
static LOCKS: Mutex<Option<HashMap<i64, File>>> = Mutex::new(None);

#[cfg(unix)]
fn with_locks<T>(f: impl FnOnce(&mut HashMap<i64, File>) -> T) -> T {
    let mut guard = LOCKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(guard.get_or_insert_with(HashMap::new))
}

pub(crate) fn reset() {
    #[cfg(unix)]
    with_locks(HashMap::clear);
}

#[cfg(unix)]
pub(crate) fn acquire(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "seratura:acquire";
    let path = match args.first() {
        Some(Arg::Str(path)) => path,
        _ => return Err(FsError::invalid_argument(ROUTE, "path must be text")),
    };
    let shared = match args.get(1) {
        Some(Arg::Bool(shared)) => *shared,
        _ => return Err(FsError::invalid_argument(ROUTE, "shared must be bool")),
    };
    let timeout = match args.get(2) {
        Some(Arg::Int(ms)) if *ms >= 0 => Duration::from_millis(*ms as u64),
        _ => {
            return Err(FsError::invalid_argument(
                ROUTE,
                "timeout must be nonnegative milliseconds",
            ));
        }
    };
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(|e| FsError::from_io(ROUTE, path, &e))?;
    let start = Instant::now();
    let mode = if shared { libc::LOCK_SH } else { libc::LOCK_EX };
    loop {
        // SAFETY: file owns a live descriptor for the duration of this call.
        if unsafe { libc::flock(file.as_raw_fd(), mode | libc::LOCK_NB) } == 0 {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            with_locks(|locks| {
                locks.insert(id, file);
            });
            return Ok(Reply::Int(id));
        }
        let error = std::io::Error::last_os_error();
        if error.kind() != std::io::ErrorKind::WouldBlock
            && error.kind() != std::io::ErrorKind::Interrupted
        {
            return Err(FsError::from_io(ROUTE, path, &error));
        }
        let elapsed = start.elapsed();
        if elapsed >= timeout {
            return Err(FsError::from_io(
                ROUTE,
                path,
                &std::io::Error::new(std::io::ErrorKind::TimedOut, "lock acquisition timed out"),
            ));
        }
        std::thread::sleep((timeout - elapsed).min(Duration::from_millis(10)));
    }
}

#[cfg(not(unix))]
pub(crate) fn acquire(_args: &[Arg]) -> Result<Reply, FsError> {
    Err(FsError::unavailable(
        "seratura:acquire",
        "advisory locks unavailable",
    ))
}

pub(crate) fn release(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "seratura:release";
    #[cfg(unix)]
    let id = match args.first() {
        Some(Arg::Int(id)) => *id,
        _ => return Err(FsError::invalid_argument(ROUTE, "id must be integer")),
    };
    #[cfg(unix)]
    {
        // Dropping the file releases its flock even on an error or execution reset.
        if with_locks(|locks| locks.remove(&id)).is_none() {
            return Err(FsError::closed(ROUTE, "lock closed"));
        }
        Ok(Reply::Unit)
    }
    #[cfg(not(unix))]
    {
        if !matches!(args.first(), Some(Arg::Int(_))) {
            return Err(FsError::invalid_argument(ROUTE, "id must be integer"));
        }
        Err(FsError::unavailable(ROUTE, "advisory locks unavailable"))
    }
}
