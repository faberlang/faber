//! Package-integrated incremental IR caching, frontend-skip analysis, lazy provider reload,
//! comptime-read/template-dependency tracking, and dual/standalone HIR export for Radix.

/// Summary-backed incremental package analysis skipping frontend semantic analysis for
/// eligible unchanged declaration-only callers.
pub mod analyze_frontend_skip;
/// Versioned identities, derivation keys, invalidation planning, lazy reload, and manifest
/// contracts for the package-local IR cache store.
pub mod ir_cache;

pub(crate) mod analyze {
    #[cfg(test)]
    pub use crate::analyze_frontend_skip::*;
    pub use radix_program::analyze::*;
}

#[cfg(test)]
pub(crate) use radix_program::PackageFile;
pub(crate) use radix_program::{
    LibraryImportBinding, MANIFEST_FILE, artifact_plan, discovery, file_interface, library,
    manifest, paths, qualify, route_table, source_files, test_sections,
};
pub(crate) use radix_program_core::package_diagnostic_error;
#[cfg(test)]
pub(crate) mod test_support;
