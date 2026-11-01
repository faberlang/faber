//! Cooperative serialization for tests that share native-effect state.
//!
//! This module exists only in test builds. A guard keeps participating test bodies from resetting
//! or inspecting each other's process-global tables and sampler state; production leaf mutexes
//! still protect individual operations. Tests must retain the guard until their workers finish.
//! Poisoning is recovered to avoid cascading failures, but acquisition does not reset any state.

use std::sync::{Mutex, MutexGuard, PoisonError};

/// One lock across participating leaf tests, rather than one lock per resource table.
static LOCK: Mutex<()> = Mutex::new(());

/// Block until no other participating test holds the shared-state guard.
///
/// Keep the returned guard alive for the whole test, including worker completion and cleanup.
/// The guard excludes only callers of this helper; it neither locks production tables nor clears
/// them. A poisoned lock is recovered without a panic. Acquisition is not reentrant: requesting
/// another guard while retaining this one can deadlock.
pub(crate) fn handle_table_guard() -> MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}
