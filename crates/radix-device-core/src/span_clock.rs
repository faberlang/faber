//! Wall-clock effect for sync accounting, kept outside span transitions.
use std::time::Instant;

pub(super) fn measure<T>(operation: impl FnOnce() -> T) -> (T, u64) {
    let started = Instant::now();
    let result = operation();
    let elapsed = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    (result, elapsed)
}
