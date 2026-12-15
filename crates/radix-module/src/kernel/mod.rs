//! Module-facing recognition of the residual `faber:` import namespace.
//!
//! `radix_semantic::kernel` owns exact-prefix recognition, the immutable manifest, and structured
//! path errors. Recognition is not availability: the current manifest is empty, individual names
//! fail lookup, and semantic import handling expands a named glob separately. No filesystem
//! provider is loaded here. Re-exports add no validation, diagnostics, or I/O; the semantic
//! kernel-namespace pass attaches source spans and diagnostic identities. Companion tests keep
//! that import behavior connected to the module driver.

/// Manifest identities, recognition predicates, and resolution errors owned by `radix-semantic`.
pub use radix_semantic::kernel::*;

#[cfg(test)]
#[path = "kernel_namespace_test.rs"]
mod tests;
