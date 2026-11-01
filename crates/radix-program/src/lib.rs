//! Whole-package analysis and artifact assembly over the single-module compiler.
//!
//! Discovery resolves explicit input paths into a package specification. Source loading preserves
//! each parsed body, interner, frontmatter, and locale in `PackageFile`; import resolution and
//! `analyze` compose module analyses into `analyze::AnalyzedProgram`. `artifact_plan` describes
//! supported output routes, and feature-gated builders assemble source units, analyzed-HIR
//! artifacts, or linked/validated MIR. A target name or module's presence is not proof that its
//! package route is supported. Lexing, parsing, semantic passes, and individual backend emission
//! remain owned by the module compiler and its leaf crates, not reimplemented here.
//!
//! Package inputs must use the discovered path context, and symbols, HIR/type IDs, resolver facts,
//! and source spans must travel with the module that owns them. Independently analyzed units need
//! linking/remapping before their arena-local identities can be combined. `PackageFile` is parsed
//! input, not evidence of typechecking or permission to emit; consumers use analyzed carriers.
//!
//! Discovery/loading and interface resolution read files. Analysis and artifact builders return
//! diagnostics on refusal rather than rendering them or terminating the process. Some builders
//! write artifact files under explicit output roots, while others return owned code or images;
//! consult each builder's contract for effects and partial-write behavior. Product-supplied seams
//! carry locale, library, and output policy; the product owns external tools and execution.
//!
//! # State lifetimes
//!
//! Package graphs and library-interface caches are caller-owned. Module-driver `Session` re-wraps
//! share import-target and package-root memos: the former is keyed by optional reader-pack ID and
//! target path, the latter by starting directory (also filling intermediate directories). Dropping
//! the last shared handle invalidates these memos; files and reader-pack contents must remain
//! stable while a run reuses them. See `radix_module::driver::Session` for that boundary.
//!
//! This is not a guarantee that dependencies have no process state. The module import resolver
//! retains a process-wide configured library home and a provider-name memo keyed by library home
//! and provider segment. That memo includes misses and has no production invalidation; changing
//! installed layouts during the process is outside its caching assumptions. Package graph library
//! resolution uses the explicit resolver in `library`, rather than discovering a package store.

use std::path::PathBuf;

#[cfg(any(feature = "mir-llvm", feature = "package-mir"))]
/// Shared post-lowering canonicalization of direct package MIR callees.
mod mir_canonicalize;

/// Package discovery, source-graph loading, and coherent per-module semantic analysis.
pub mod analyze;
/// Inspectable package/output dependency plans and target-route admission.
pub mod artifact_plan;
#[cfg(feature = "hir-c")]
/// Per-module C translation-unit assembly; host compilation/linking belongs to the product.
pub mod c;
#[cfg(feature = "hir-rust")]
/// Deterministic nesting and text assembly of generated Rust package modules.
pub mod codegen;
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
#[cfg(any(feature = "mir-wasm", feature = "mir-llvm"))]
/// Shared native-effect target gate for package builders that bypass module emission dispatch.
pub(crate) mod leaf_gate;
/// Explicit library resolution, dependency expansion, and analyzed interface caches.
pub mod library;
#[cfg(feature = "mir-llvm")]
/// Independent LLVM module emission and link-manifest construction, without invoking a linker.
pub mod llvm;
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
#[cfg(feature = "hir-fhir")]
/// Package device declaration metadata and canonical MIR sidecar construction.
pub mod nucleum;
/// Lexical path normalization for graph keys, not a filesystem containment check.
pub mod paths;
/// Import-effect queries over analyzed package/library bodies for compile-time evaluation.
pub mod praefixum_imports;
#[cfg(feature = "hir-python")]
/// Python module-set assembly with filenames/imports derived from analyzed identities.
pub mod python;
/// Apply target qualification and supported deferred evaluation to neutral analyzed packages.
pub mod qualify;
/// Package-wide route-provider collection and duplicate-provider diagnostics.
pub mod route_table;
#[cfg(feature = "hir-rust")]
/// Rust package/library source generation using analyzed import and runtime facts.
pub mod rust_target;
/// Bounded source discovery, frontmatter peeling, reader selection, and parsing.
pub mod source_files;
/// Include/exclude path matching for selecting package test-source roots.
pub mod test_source_filter;
#[cfg(test)]
/// Package fixtures and analysis seams shared by this crate's focused tests.
pub(crate) mod test_support;
#[cfg(feature = "mir-wasm")]
/// Whole-package WebAssembly assembly and artifact writing under caller-supplied output paths.
pub mod wasm;

/// Manifest filename shared by discovery and package-relative probes.
pub(crate) const MANIFEST_FILE: &str = "faber.toml";

/// Reserved output filename for a Python package's entry module.
///
/// Available even without Python emission so product writers can share the same filename.
/// Python assembly rejects siblings that would write this path: writers emit siblings before
/// the entry, so accepting such a collision would silently overwrite a module.
pub const PYTHON_ENTRY_FILE: &str = "main.py";

/// Parsed package input with the source, reader context, and import bindings needed for analysis.
///
/// `source`, `program`, and `interner` must describe the same peeled body and reader selection.
/// Syntax symbols belong to this interner; body-relative byte spans require `body_byte_offset`
/// when mapped back to `raw_source`. The package loader fills library bindings and default import
/// names before returning files. Construction alone does not prove successful semantic analysis.
pub struct PackageFile {
    /// Lexically normalized source path used as a graph key; not necessarily canonical on disk.
    pub path: PathBuf,
    /// Ordered, sanitized logical module segments, possibly overridden by frontmatter `group`.
    /// Empty denotes the source-root module, not necessarily the package's selected entry file.
    pub module_segments: Vec<String>,
    /// Original on-disk source, including optional `+++` frontmatter.
    #[allow(dead_code)] // retained for future package inspect/diagnostic surfaces
    pub raw_source: String,
    /// Peeled Faber body used for parse spans and semantic analysis.
    pub source: String,
    /// Byte offset of `source` within [`PackageFile::raw_source`]; zero when no prefix was peeled.
    pub body_byte_offset: u32,
    /// Parsed `+++` metadata, or `None` when absent; an empty metadata table can still be `Some`.
    pub frontmatter: Option<radix_module::driver::FileFrontmatter>,
    /// Reader pack selected before lexing, also reused for semantic analysis. Normal package
    /// loading supplies a resolved pack, including the default. `None` records that no pack was
    /// supplied with a caller-constructed record; bare lexing uses the Latin surface, whereas
    /// subsequent driver analysis still follows its configured/default reader policy.
    pub locale_pack: Option<radix_module::locale::LocalePack>,
    /// Whether this file's pack came from a source declaration, the package
    /// manifest, or `--locale` rather than the product default. The per-file
    /// analysis re-wrap installs a declared pack as an explicit caller
    /// selection; an undeclared default stays second-guessable by the
    /// wrong-locale advisory.
    pub locale_declared: bool,
    /// Parsed body, with default import names already applied by the package loader.
    pub program: radix_module::syntax::Program,
    /// Symbol arena for `program`; must not be replaced by another file's interner.
    pub interner: radix_module::lexer::Interner,
    /// Direct provider-library bindings in source declaration order; empty when none were found.
    /// Selective imports use a path lookup key rather than a namespace alias.
    pub library_imports: Vec<LibraryImportBinding>,
    /// Transitive closure of [`PackageFile::library_imports`], dependencies first and deduplicated
    /// by library identity. Empty also represents failed expansion; loader diagnostics distinguish
    /// failure from a file with no library imports and prevent returning an error-bearing graph.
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
#[derive(Clone)]
pub struct LibraryImportBinding {
    /// Visible alias/name for a namespace import, or the specifier lookup key for a selective one.
    pub binding: String,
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
/// This helper neither renders the message nor reports it to a sink.
pub(crate) fn package_diagnostic_error(
    message: impl Into<String>,
) -> radix_module::diagnostics::Diagnostic {
    radix_module::diagnostics::Diagnostic::error(message).with_code("PKG001")
}

#[cfg(test)]
#[path = "bounded_param_pkg001_test.rs"]
mod bounded_param_pkg001_test;

#[cfg(all(test, feature = "hir-c"))]
#[path = "c_test.rs"]
mod c_test;
