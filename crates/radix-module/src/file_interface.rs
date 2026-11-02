//! Public facade for portable file-as-namespace declaration contracts.
//!
//! [`radix_semantic::file_interface`] owns the records and conversions re-exported here; discovery,
//! namespace installation, and package linking live elsewhere. Snapshots carry owned names and
//! structural types instead of borrowing the exporting unit's arenas. Importers must supply
//! coherent consumer arenas and register nominal shells before importing recursive payloads;
//! canonical identity misses do not fall back to unrelated short names.
//!
//! Conversions return `FileInterfaceError` for unsupported facts. Imports can extend arenas before
//! failing and do not roll back. This facade adds no diagnostics or I/O; the driver supplies these
//! contracts to semantic analysis, and the local tests exercise that integration.

/// Declaration snapshots and arena conversion APIs owned by `radix_semantic::file_interface`.
pub use radix_semantic::file_interface::*;

#[cfg(test)]
#[path = "file_interface_test.rs"]
mod tests;
