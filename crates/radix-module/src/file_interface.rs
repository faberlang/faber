//! Public facade for portable file-as-namespace declaration contracts.
//!
//! [`radix_semantic::file_interface`] owns the records and conversions re-exported here; discovery,
//! namespace installation, and package linking live elsewhere. `FileInterface` is an owned export
//! surface, not a loaded source module or proof that its declarations passed analysis. Empty
//! export, availability, and route maps mean no corresponding facts were supplied.
//!
//! Snapshots carry owned names and structural types instead of borrowing the exporting unit's
//! arenas. Import produces consumer-local IDs: supply coherent consumer arenas and register
//! nominal shells before importing recursive payloads. Canonical identity misses do not fall back
//! to unrelated short names. A callable signature alone supplies neither an implementation body
//! nor evidence that a device backend can use it; eligibility and body-channel records are
//! separate.
//!
//! Conversions return `FileInterfaceError` for unsupported facts. Snapshot APIs assume valid
//! producer IDs and can panic on invalid arena references. Imports can extend consumer arenas
//! before failing and do not roll back. This facade adds no diagnostics or I/O; the driver passes
//! contracts to semantic analysis, where `Resolver` installs namespaces before resolution and
//! lowering. The defining conversion functions document their individual error and panic cases.

/// Declaration snapshots and arena conversion APIs owned by `radix_semantic::file_interface`.
///
/// These are the defining crate's types and functions, not wrappers or a second serialization
/// format. See that module for snapshot/import preconditions and nominal-identity rules.
pub use radix_semantic::file_interface::*;

#[cfg(test)]
#[path = "file_interface_test.rs"]
mod tests;
