//! Whole-package analysis and artifact assembly over the single-module compiler.
//!
//! [`discovery`] resolves explicit input paths into a package specification. [`source_files`]
//! preserves each parsed body, interner, frontmatter, and reader locale in [`PackageFile`];
//! [`import_graph`] routes imports and composes CLI mounts before [`analyze`] constructs an
//! `analyze::AnalyzedProgram`. [`qualify`] applies target-dependent checks and compile-time
//! evaluation to analyzed graphs. [`artifact_plan`] describes supported output routes; [`emit`]
//! and feature-gated builders assemble source units, analyzed-HIR artifacts, or linked/validated
//! MIR. Plan support, a compiled-in backend, and an implemented package route are separate facts.
//! Lexing, parsing, semantic passes, and individual backend emission remain owned by the module
//! compiler and its leaf crates, not reimplemented here.
//!
//! Package inputs must use the discovered path context, and symbols, HIR/type IDs, resolver facts,
//! and source spans must travel with the module that owns them. Independently analyzed units need
//! linking/remapping before their arena-local identities can be combined. `PackageFile` is parsed
//! input, not evidence of typechecking or permission to emit; consumers use analyzed carriers.
//! Loader errors suppress the file vector, and analysis errors suppress the analyzed graph;
//! successful analysis can still carry warnings and later fail target qualification or emission.
//!
//! Discovery/loading and interface resolution read files. Analysis and artifact builders return
//! diagnostics on refusal rather than rendering them or terminating the process. Some builders
//! write artifact files under explicit output roots, while others return owned code or images;
//! consult each builder's contract for effects and partial-write behavior. Product-supplied seams
//! carry locale, library, and output policy. Analysis and qualification can evaluate compile-time
//! initializers; the product owns external tool invocation and launching the resulting program.
//!
//! # State lifetimes
//!
//! Package graphs and library-interface caches are caller-owned. Module-driver `Session` re-wraps
//! share run-scoped import-target, provider-analysis, namespace-parse, and package-root memos.
//! Import-target and namespace keys include reader-pack identity and path; provider keys also
//! distinguish raw source from a peeled body. Package-root walks also fill intermediate directory
//! entries, including misses. Dropping the last shared handle releases these cells; source, reader
//! packs, and policy omitted from the keys must remain coherent while a run reuses them. A changed
//! source snapshot requires a new session, not a re-wrap. See `radix_module::driver::Session` and
//! `radix_module::driver::SessionMemos` for the owning state boundary.
//!
//! This is not a guarantee that dependencies have no process state. The module import resolver
//! retains a process-wide configured library home and a provider-name memo keyed by library home
//! and provider segment. That memo includes misses and has no production invalidation; changing
//! installed layouts during the process is outside its caching assumptions. Package graph library
//! resolution uses the explicit resolver in `library`, rather than discovering a package store.

#[cfg(feature = "package-mir")]
/// Shared post-lowering canonicalization of direct package MIR callees.
mod mir_canonicalize;

/// Package discovery, source-graph loading, and coherent per-module semantic analysis.
pub mod analyze;
/// Inspectable package/output dependency plans and target-route admission.
pub mod artifact_plan;
/// Read-only, non-mutating package dependency closure queries over direct dependency facts.
pub mod dependency_closure;
/// Resolve source package entrypoints and derive output build layouts from explicit paths.
pub use radix_program_core::discovery;
/// Package compilation dispatch, output carriers, and product-supplied emission seams.
pub mod emit;
#[cfg(feature = "hir-fhir")]
/// Analyzed-HIR package artifact construction, including source/content identity metadata.
pub mod fhir;
/// Portable declaration/interface snapshots derived from analyzed module facts.
pub use radix_program_core::file_interface;
/// Parsed frontmatter/manifest conflict checks and entry test-selection defaults.
pub use radix_program_core::frontmatter;
/// Local/library import routing, local cycle detection, and CLI mount plans.
pub use radix_program_core::import_graph;
/// Versioned identities, derivation keys, and manifest contract for the local IR cache store.
pub mod ir_cache;
/// Explicit library resolution, dependency expansion, and analyzed interface caches.
pub use radix_program_core::library;
/// Compiler consumption and validation of installed dependency paths in `faber.lock`.
pub use radix_program_core::lockfile;
/// Compiler-relevant projection, parsing, and validation of `faber.toml`.
pub use radix_program_core::manifest;
/// Canonical containment checks for manifest-relative package member paths.
pub use radix_program_core::member_path;
#[cfg(feature = "package-mir")]
/// Package MIR preparation, linking, lowering, validation, and portable-image assembly.
pub mod mir;
/// Logical module identity derivation and source-name collision diagnostics.
pub use radix_program_core::modules;
#[cfg(all(feature = "hir-fhir", feature = "package-mir"))]
/// Build-time precompilation of `native/norma` into stamped `+++ sexp hir` / `+++ sexp mir` copies.
pub use radix_program_core::norma_precompile;
#[cfg(feature = "hir-fhir")]
/// Package device declaration metadata and canonical MIR sidecar construction.
pub mod nucleum;
/// Lexical path normalization for graph keys, not a filesystem containment check.
pub use radix_program_core::paths;
/// Import-effect queries over analyzed package/library bodies for compile-time evaluation.
pub mod praefixum_imports;
/// Target-dependent qualification and deferred compile-time evaluation over analyzed graphs.
pub mod qualify;
#[cfg(test)]
pub(crate) mod read_observer;
/// Package-wide route-provider collection and duplicate-provider diagnostics.
pub mod route_table;
/// Bounded source discovery, frontmatter peeling, reader selection, and parsing.
pub use radix_program_core::source_files;
/// Shared cross-module specialization helpers (inference, witness rehoming, numeric concrete gates).
pub(crate) mod specialize_support;
/// In-memory standard library bundle and virtual source paths.
pub use radix_program_core::stdlib_bundle;
/// Parse-only test inventory discovery for `faber test --list`.
pub mod test_list;
/// Test-unit classification, single-inventory accounting, and package-wide focus planning.
pub mod test_plan;
/// Include/exclude path matching for selecting package test-source roots.
pub use radix_program_core::test_sections;
pub mod test_source_filter;
#[cfg(test)]
/// Package fixtures and analysis seams shared by this crate's focused tests.
pub(crate) mod test_support;

pub use radix_program_core::{LibraryImportBinding, PYTHON_ENTRY_FILE, PackageFile};
pub(crate) use radix_program_core::{
    MANIFEST_FILE, missing_local_interface_error, package_diagnostic_error,
};

#[cfg(test)]
#[path = "browser_compute_vox_proof_test.rs"]
mod browser_compute_vox_proof_test;

#[cfg(test)]
#[path = "wasm_glue_test.rs"]
mod wasm_glue_test;

#[cfg(test)]
#[path = "bounded_param_pkg001_test.rs"]
mod bounded_param_pkg001_test;

#[cfg(test)]
mod deprecated_io_native_route_test;
#[cfg(test)]
mod deprecated_io_rewrite_test;

#[cfg(all(test, feature = "mir-clif"))]
mod clif_baseline_test;

#[cfg(all(test, feature = "mir-clif"))]
mod native_cli_dispatch_test;

#[cfg(test)]
mod file_interface_map_test;
#[cfg(test)]
mod library_air_import_boundary_test;
#[cfg(all(test, feature = "hir-fhir"))]
mod library_bundle_test;
#[cfg(test)]
mod library_test;
#[cfg(test)]
mod library_transitive_nominal_test;
#[cfg(test)]
mod manifest_test;
#[cfg(all(test, feature = "hir-fhir", feature = "package-mir"))]
mod norma_precompile_test;
#[cfg(test)]
mod test_sections_test;
