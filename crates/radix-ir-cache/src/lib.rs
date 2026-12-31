//! Core local IR cache store, content-addressed blob storage, generation manifests,
//! declaration summaries, semantic digests, diagnostic replay, and host/KIR/AIR caches.

pub use radix_program_core::{
    LibraryImportBinding, MANIFEST_FILE, PackageFile, analyze_phase_counts, discovery,
    file_interface, frontmatter, import_graph, library, lockfile, manifest, member_path,
    missing_local_interface_error, modules, package_diagnostic_error, paths, read_observer,
    source_files, stdlib_bundle, test_sections,
};

pub mod ir_cache;
pub use ir_cache::*;
