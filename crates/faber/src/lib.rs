//! Product policy and package orchestration shared by the `faber` CLI and library consumers.
//!
//! This library is named `faber_cli`. It owns input routing, library/locale discovery, package
//! workflows, artifact postprocessing, reference rendering, and diagnostic exit classification.
//! Command-line parsing and dispatch live in the binary's `cli` and `commands` modules, not here.
//! Compiler parsing, semantic analysis, coherent analyzed HIR, and validated MIR are owned by the
//! module/program APIs exposed through `radix`; this layer supplies product policy to those APIs.
//!
//! There is no single crate-wide success token: each public operation documents its own inputs,
//! diagnostics, and optional results. Package operations can read/write files, materialize embedded
//! support, launch tools, or execute programs; reference rendering itself constructs strings.
//! `exit_status` provides both pure classifiers and explicitly terminating wrappers. Importing the
//! library does not parse process arguments or start a compilation. Reader-locale selection,
//! diagnostic-message locale selection, and backend availability are separate policies; none can
//! be inferred from the presence of a module or a named target alone. Start with `package` for an
//! end-to-end product workflow, or `explain` for a reference-only request.

mod explain_locale;
mod explain_render;
// Shared with `build.rs` (which includes the same file); in the lib the code
// is live only for the contract tests.
#[cfg_attr(not(test), allow(dead_code))]
mod build_env;
#[cfg(test)]
#[path = "build_env_test.rs"]
mod build_env_tests;
/// Filesystem-shape hints for command routing and locale eligibility, not input validation.
pub mod input_shape;
/// Best-effort prompt and in-memory rendering writes.
pub mod io_buf;
/// Ambient library-home selection and provider checkout classification.
pub mod library;
/// Discovery and execution of foreign-source lifters.
#[path = "commands/lift.rs"]
pub mod lift;

mod reference_parse;

/// Shared CLI argument records used by `faber` and external device-runtime plugins.
#[doc(hidden)]
pub mod cli_surface;
/// Shared external emitter plugin protocol used by `faber` and external device-runtime plugins.
#[doc(hidden)]
pub use faber_emitter_protocol as emitter_protocol;
/// Re-exported CLIF host runtime symbols for external device-runtime plugins.
#[doc(hidden)]
#[cfg(feature = "mir-clif")]
pub use faber_rt_clif;
/// Shared schema for the build-time embedded corpus index and archive.
pub mod corpus_index;
/// In-tree device, GPU, and cluster CLI execution runtime.
#[cfg(all(feature = "run", feature = "device-runtime"))]
#[doc(hidden)]
pub mod device_cli;
/// Diagnostic code/issue reference lookup in embedded or supplied locale packs.
pub mod diagnostic_explain;
/// Embedded opt-in corpus index, search, source lookup, and cache materialization.
pub mod embedded_corpus;
#[cfg(test)]
#[path = "embedded_corpus_test.rs"]
mod embedded_corpus_test;
/// Host JIT decline refusal and interpreter-route diagnostics (`ENGINE001`, `ENGINE002`).
pub mod engine_route;
/// Tool failure classes, diagnostic classification, and explicit process exits.
pub mod exit_status;
/// Validated reference registry, lookup/search results, and text/JSON rendering.
pub mod explain;
/// Embedded EBNF grammar catalog and locale projection for `faber explain`.
pub mod explain_grammar;
/// File and directory extraction of `+++ latex explain` sections for `faber explain --path`.
pub mod explain_path;
/// Deterministic, collision-free flat URL slugs for `faber explain` entries.
pub mod explain_slug;
/// Package discovery, locale policy, compilation, build, and execution workflows.
pub mod package;
/// Product-level handling of emitted artifacts and external postprocessing tools.
pub mod postprocess;
/// Embedded exempla term table and construction of explain registries.
pub mod reference;
/// Shared JSON artifact schema and sinks for `faber run --stats` / `--stats-file`.
#[cfg(feature = "run")]
#[doc(hidden)]
pub mod run_stats;
#[doc(hidden)]
pub mod source_probe;
/// Shared target spelling catalog and feature-derived rows used by `faber targets`.
pub mod target_catalog;

/// Stable code for product/package diagnostics constructed by [`package_diagnostic_error`].
///
/// The code alone does not identify an exit class; callers attach structured arguments or use the
/// classified constructors in [`exit_status`] when the failure class is known.
pub const PACKAGE_DIAGNOSTIC_CODE: &str = "PKG001";

/// Construct an error-severity product diagnostic carrying [`PACKAGE_DIAGNOSTIC_CODE`].
///
/// Produces a tool-phase diagnostic with empty filename and arguments, and no span, captured
/// source line, typed error kind, or help. The message is preserved without catalog validation;
/// no source location, issue, or exit-class argument is inferred. This only constructs data:
/// rendering and process exit are the caller's responsibility.
pub fn package_diagnostic_error(
    message: impl Into<String>,
) -> radix::module::diagnostics::Diagnostic {
    radix::module::diagnostics::Diagnostic::from_id_bridged_with_message(
        radix::module::diagnostics::DiagnosticId::PackageBuildFailed,
        message,
    )
}

/// A package diagnostic for a feature this crate will never support (language
/// rule, target or ABI limit, or operator ruling). Built exactly as
/// [`package_diagnostic_error`] builds it.
pub fn package_impossible(message: impl Into<String>) -> radix::module::diagnostics::Diagnostic {
    package_diagnostic_error(message)
}

/// A package diagnostic for a valid feature this crate has not implemented yet.
///
/// Built as [`package_diagnostic_error`] builds it, plus the stable issue
/// `package_feature_not_yet` so the renderer and callers can tell a designed gap
/// from the issue-less [`package_impossible`] refusal.
pub fn package_not_yet(message: impl Into<String>) -> radix::module::diagnostics::Diagnostic {
    radix::module::diagnostics::Diagnostic::from_id_bridged_with_message(
        radix::module::diagnostics::DiagnosticId::PackageFeatureNotYet,
        message,
    )
}

#[cfg(test)]
mod check_stdin_locale_test;
#[cfg(test)]
mod diagnostic_explain_test;
#[cfg(all(test, feature = "hir-faber"))]
mod explain_example_test;
#[cfg(test)]
mod explain_grammar_test;
#[cfg(test)]
mod explain_locale_test;
#[cfg(test)]
mod explain_path_test;
#[cfg(test)]
mod explain_test;
#[cfg(test)]
mod input_shape_test;
#[cfg(test)]
mod package_not_yet_test;
#[cfg(test)]
mod reference_parse_test;
#[cfg(test)]
mod reference_test;
