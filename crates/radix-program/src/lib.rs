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

use std::path::PathBuf;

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
pub mod discovery;
/// Package compilation dispatch, output carriers, and product-supplied emission seams.
pub mod emit;
#[cfg(feature = "hir-fhir")]
/// Analyzed-HIR package artifact construction, including source/content identity metadata.
pub mod fhir;
/// Portable declaration/interface snapshots derived from analyzed module facts.
pub mod file_interface;
/// Parsed frontmatter/manifest conflict checks and entry test-selection defaults.
pub mod frontmatter;
/// Local/library import routing, local cycle detection, and CLI mount plans.
pub mod import_graph;
/// Versioned identities, derivation keys, and manifest contract for the local IR cache store.
pub mod ir_cache;
/// Explicit library resolution, dependency expansion, and analyzed interface caches.
pub mod library;
/// Compiler consumption and validation of installed dependency paths in `faber.lock`.
pub mod lockfile;
/// Compiler-relevant projection, parsing, and validation of `faber.toml`.
pub mod manifest;
/// Canonical containment checks for manifest-relative package member paths.
pub mod member_path;
#[cfg(feature = "package-mir")]
/// Package MIR preparation, linking, lowering, validation, and portable-image assembly.
pub mod mir;
/// Logical module identity derivation and source-name collision diagnostics.
pub mod modules;
#[cfg(all(feature = "hir-fhir", feature = "package-mir"))]
/// Build-time precompilation of `native/norma` into stamped `+++ sexp hir` / `+++ sexp mir` copies.
pub mod norma_precompile;
#[cfg(feature = "hir-fhir")]
/// Package device declaration metadata and canonical MIR sidecar construction.
pub mod nucleum;
/// Lexical path normalization for graph keys, not a filesystem containment check.
pub mod paths;
/// Import-effect queries over analyzed package/library bodies for compile-time evaluation.
pub mod praefixum_imports;
/// Target-dependent qualification and deferred compile-time evaluation over analyzed graphs.
pub mod qualify;
#[cfg(test)]
pub(crate) mod read_observer;
/// Package-wide route-provider collection and duplicate-provider diagnostics.
pub mod route_table;
/// Bounded source discovery, frontmatter peeling, reader selection, and parsing.
pub mod source_files;
/// Shared cross-module specialization helpers (inference, witness rehoming, numeric concrete gates).
pub(crate) mod specialize_support;
/// In-memory standard library bundle and virtual source paths.
pub mod stdlib_bundle;
/// Parse-only test inventory discovery for `faber test --list`.
pub mod test_list;
/// Test-unit classification, single-inventory accounting, and package-wide focus planning.
pub mod test_plan;
/// Include/exclude path matching for selecting package test-source roots.
pub mod test_sections;
pub mod test_source_filter;
#[cfg(test)]
/// Package fixtures and analysis seams shared by this crate's focused tests.
pub(crate) mod test_support;

#[cfg(test)]
#[path = "browser_compute_vox_proof_test.rs"]
mod browser_compute_vox_proof_test;

#[cfg(test)]
#[path = "wasm_glue_test.rs"]
mod wasm_glue_test;

/// Manifest filename shared by discovery and package-relative probes.
pub(crate) const MANIFEST_FILE: &str = "faber.toml";

/// Reserved output filename for a Python package's entry module.
///
/// Available even without Python emission so product writers can share the same filename.
/// This is the relative basename `main.py`, not a path under a particular output directory.
/// Product-side Python assembly rejects siblings that would write this path: writers emit siblings
/// before the entry, so accepting such a collision would silently overwrite a module. Merely using
/// this constant does not perform that collision check.
pub const PYTHON_ENTRY_FILE: &str = "main.py";

/// Parsed package input with the source, reader context, and import bindings needed for analysis.
///
/// `source`, `program`, and `interner` must describe the same peeled body and reader selection.
/// Syntax symbols belong to this interner; body-relative byte spans require `body_byte_offset`
/// when mapped back to `raw_source`. The package loader fills library bindings and default import
/// names before returning files. It checks derived module-name collisions and resolvable local
/// import cycles; records constructed through these public fields do not run those checks or prove
/// successful semantic analysis. Keep paths consistent with the discovered spec and graph records.
///
/// The module driver later reparses the body under its import contract. Changes to parsed import
/// names must therefore be reflected in `default_import_names` as well as `program`. Mixing another
/// file's interner, reader pack, or offsets can silently change names or diagnostic locations.
pub struct PackageFile {
    /// Lexically normalized source path used as a graph key; not necessarily canonical on disk.
    /// Must match import-target keys and, for the entry file, the discovered entry path. Symlink
    /// aliases are not collapsed into one identity by lexical normalization.
    pub path: PathBuf,
    /// Ordered, sanitized logical module segments, possibly overridden by frontmatter `group`.
    /// Empty denotes the source-root module, not necessarily the package's selected entry file.
    /// These form logical graph identity, not source paths; sanitization alone proves neither
    /// uniqueness nor target-specific keyword/filename validity.
    pub module_segments: Vec<String>,
    /// Original on-disk source, including optional `+++` frontmatter.
    #[allow(dead_code)] // retained for future package inspect/diagnostic surfaces
    pub raw_source: String,
    /// Peeled Faber body used for parse spans and semantic analysis; may be empty.
    /// Byte contents agree with the suffix of `raw_source` starting at `body_byte_offset`.
    pub source: String,
    /// Byte offset of `source` within [`PackageFile::raw_source`]; zero when no prefix was peeled.
    pub body_byte_offset: u32,
    /// Whether this unit is an authored program body; synthesized test units are not.
    pub has_program: bool,
    /// Portable IR payload ranges and marker digests, indexed into `raw_source`.
    /// Synthesized test-section units do not inherit the program's IR.
    pub ir_sections: Vec<radix_module::driver::SourceIrSectionRange>,
    /// Non-fatal pre-lex section findings (`W0005`, `W0006`) recorded while splitting `raw_source`.
    /// Retained so package analysis surfaces them once per file even though the module driver
    /// receives the peeled body rather than `raw_source`.
    pub section_warnings: Vec<radix_module::driver::SectionWarning>,
    /// Parsed `+++` metadata, or `None` when absent; an empty metadata table can still be `Some`.
    pub frontmatter: Option<radix_module::driver::FileFrontmatter>,
    /// Reader pack selected before lexing, also reused for semantic analysis. Normal package
    /// loading supplies a resolved pack, including the default, and may merge imported library
    /// member rows before returning the record. `None` records that no pack was supplied with a
    /// caller-constructed record; bare lexing uses the Latin surface, whereas subsequent driver
    /// analysis still follows its configured/default reader policy.
    pub locale_pack: Option<radix_module::locale::LocalePack>,
    /// Whether this file's pack came from a source declaration, the package
    /// manifest, or `--locale` rather than the product default. The per-file
    /// analysis re-wrap installs a declared pack as an explicit caller
    /// selection; an undeclared default stays second-guessable by the
    /// wrong-locale advisory.
    pub locale_declared: bool,
    /// Active Faber language edition resolved for this file's frontend analysis.
    pub edition: radix_module::diagnostics::Edition,
    /// Parsed body, with default import names already applied by the package loader.
    pub program: radix_module::syntax::Program,
    /// Symbol arena for `program`; must not be replaced by another file's interner.
    pub interner: radix_module::lexer::Interner,
    /// Direct provider-library bindings in source declaration order; empty when none were found.
    /// Selective imports use a path lookup key rather than a namespace alias. Local imports,
    /// provider-qualified self-imports routed locally, and target-qualified imports are excluded.
    pub library_imports: Vec<LibraryImportBinding>,
    /// Transitive closure of [`PackageFile::library_imports`], including those direct imports,
    /// dependencies first and deduplicated by library identity. Dependency bindings retain their
    /// producer's spelling rather than creating additional authored imports in this file.
    /// Empty also represents failed expansion; loader diagnostics distinguish failure from a file
    /// with no library imports and prevent returning an error-bearing graph.
    pub expanded_library_imports: Vec<LibraryImportBinding>,
    /// Import path to target `regio` name for default-named imports. Already applied to
    /// [`PackageFile::program`] and passed to driver import contracts so re-parsing binds the same
    /// names. Empty means no such overrides were recorded, not that the file has no imports.
    pub default_import_names: std::collections::BTreeMap<String, String>,
}

/// An import's visible binding or lookup key paired with its resolved library source identity.
///
/// Direct bindings originate in the owning parsed file. Expanded bindings can originate in a
/// dependency's source, so their span must not automatically be interpreted in the consumer file.
/// Resolution does not imply that the library interface has been analyzed or is target-supported.
/// Cloning copies the binding and source descriptor, not a parsed interface or an analysis cache.
#[derive(Clone)]
pub struct LibraryImportBinding {
    /// Visible alias/name for a namespace import, or the specifier lookup key for a selective one.
    pub binding: String,
    /// Whether the binding is a selective-import lookup key rather than a namespace.
    pub selective: bool,
    /// Source import visibility, preserved for file-namespace re-export wiring.
    #[allow(dead_code)]
    pub visibility: radix_module::syntax::Visibility,
    /// Byte span of the import declaration in its originating peeled source body.
    pub import_span: radix_module::lexer::Span,
    /// Provider/module identity and interface-source path, not a generated runtime artifact.
    pub module: crate::library::ResolvedLibraryModule,
}

/// Construct an error-severity package diagnostic with code `PKG001` and the supplied message.
/// Callers attach file, phase, span/source context, and stable issue arguments as appropriate.
/// The diagnostic initially retains the shared constructor's tool-phase attribution, no source
/// location, and no named arguments; a package code alone does not identify the failing phase.
/// This helper neither renders the message nor reports it to a sink.
pub(crate) fn package_diagnostic_error(
    message: impl Into<String>,
) -> radix_module::diagnostics::Diagnostic {
    radix_module::diagnostics::Diagnostic::from_id_bridged_with_message(
        radix_module::diagnostics::DiagnosticId::PackageBuildFailed,
        message,
    )
}

pub(crate) fn missing_local_interface_error(
    import_path: &str,
    path: &std::path::Path,
    span: radix_module::lexer::Span,
) -> radix_module::diagnostics::Diagnostic {
    package_diagnostic_error(format!(
        "local import `{import_path}` interface was not analyzed before importer"
    ))
    .with_arg("issue", "local_import_not_analyzed_before_importer")
    .with_file(path.display().to_string())
    .with_span(span)
}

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
