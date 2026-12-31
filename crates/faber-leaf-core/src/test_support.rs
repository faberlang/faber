//! Cooperative serialization for tests that share native-effect state.
//!
//! This module exists only in test builds. A guard keeps participating test bodies from resetting
//! or inspecting each other's process-global tables and sampler state; production leaf mutexes
//! still protect individual operations. Those per-table locks cannot protect a whole test's
//! setup, network exchange, and reset sequence from another test's cleanup. Tests must retain the
//! guard until their workers finish. This is in-process coordination, not a reservation of ports,
//! files, or other external resources against unrelated processes.
//! Poisoning is recovered to avoid cascading failures, but acquisition does not reset any state.
//! TCP, HTTP, WebSocket, database, and machine tests use this guard before their own setup and
//! cleanup. It is independent of `crate::TEST_LOCK`; taking that other lock does not participate.

use std::fs::OpenOptions;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

/// One lock across participating leaf tests, rather than one lock per resource table.
/// The protected value is empty: guard lifetime carries exclusion, not a snapshot of leaf state.
static LOCK: Mutex<()> = Mutex::new(());

/// Serializes tests that mutate shared process-global leaf state (entropy, channels, mesh).
pub static TEST_LOCK: Mutex<()> = Mutex::new(());

/// Create a uniquely reserved temp file path for tests that share a temp directory across runners.
///
/// The exclusive create matters because separate test processes can have identical PIDs when they
/// run in isolated namespaces while still sharing the host temp directory.
pub fn reserve_temp_file(prefix: &str, label: &str, extension: &str) -> PathBuf {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);

    loop {
        let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "{prefix}-{label}-{}-{timestamp}-{sequence}.{extension}",
            std::process::id()
        ));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => {
                drop(file);
                return path;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => panic!("reserve temporary test file {}: {error}", path.display()),
        }
    }
}

/// Block until no other participating test holds the shared-state guard.
///
/// Keep the returned guard alive for the whole test, including worker completion and cleanup.
/// The guard excludes only callers of this helper; it neither locks production tables nor clears
/// them. A poisoned lock is recovered without a panic, so the preceding test may have left dirty
/// state; each test must still establish its own initial conditions. Acquisition is not reentrant:
/// requesting another guard while retaining this one can deadlock. A worker joined by the guard
/// owner must not acquire this guard either; workers use the production locks, not this test lock.
/// Dropping the guard releases only test exclusion: it does not join workers or call any leaf's
/// reset. `tcp_test.rs`'s `handle_table_guard_serializes_tests` exercises this shared exclusion
/// directly; resource cleanup remains the responsibility of each participating test.
pub fn handle_table_guard() -> MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}
