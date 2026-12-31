//! Core error, value, database-fault wire, entropy, capability, and readiness primitives
//! shared across `faber-leaf`, `faber-leaf-db`, `faber-leaf-net`, and device runtimes without
//! pulling in SQLite or TLS/HTTP stacks.

/// Structured database failure record carried inside [`LeafError`].
pub mod db_fault;
/// Generic monotonic min-heap deadline scheduler shared by native reactors.
#[doc(hidden)]
pub mod deadline_heap;
/// Seedable random draws and OS-backed bytes/UUIDs for `aleator:*`.
pub mod entropy;
/// Failure identity shared by native effect leaves and their runtime bridges.
pub mod error;
/// Host-installed device capability provider and neutral carrier.
pub mod machine_capability;
/// Shared Unix command-queue wakeup, drain/recheck, and shutdown coordination over reactors.
#[doc(hidden)]
pub mod reactor_wake;
/// Cancellable source readiness subscriptions, wait sets, and lock-safe wake batches.
pub mod readiness;
/// Owner-local generational registration table with an intrusive deduplicated FIFO ready queue.
#[doc(hidden)]
pub mod ready_queue;
/// Minimal SHA-256 helper shared across WebSocket handshakes and leaf internals.
#[doc(hidden)]
pub mod sha256;
/// Cooperative test-serialization and temp-file helpers shared across leaf test suites.
#[doc(hidden)]
pub mod test_support;
/// Owned positional input and result carriers.
pub mod value;

pub use db_fault::DbFault;
pub use error::{FsError, FsErrorKind, LeafError, LeafErrorKind};
#[doc(hidden)]
pub use test_support::TEST_LOCK;
pub use value::{Arg, Reply};
