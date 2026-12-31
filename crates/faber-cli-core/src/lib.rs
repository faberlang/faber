//! Product policy, package orchestration, and CLI runtime for `faber`.
//!
//! This library is named `faber_cli`. It owns input routing, library/locale discovery, package
//! workflows, artifact postprocessing, reference rendering, diagnostic exit classification, and
//! the reusable [`run_cli`] entry point linked by `faber` and composable `faber-bundle` binaries.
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
//! end-to-end product workflow, `explain` for a reference-only request, or [`run_cli`] to launch
//! the CLI after registering any in-process emitters with `faber_emitter_api`.

extern crate self as faber_cli;

/// Prepare and run an agent with a caller-composed host.
#[cfg(feature = "agent")]
pub mod agent;

mod cli;
mod cli_reentry;
pub use cli_reentry::{CliReentry, configure_cli_reentry};
use cli_reentry::{cli_command_for, cli_reentry_command, cli_reentry_configured};

mod cli_invocation;
mod commands;
pub use cli_invocation::CliInvocation;
mod explain_locale;
mod explain_render;
/// Construct the product-configured compiler tools for in-process hosts.
pub mod mcp_service;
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

#[doc(hidden)]
pub mod runtime_cache;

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
/// Shared command routing, validation, and package orchestration for `faber test`.
#[cfg(feature = "run")]
pub(crate) mod test_command;
/// Shared parse-only test discovery, scoping, and standalone file routing for `faber test`.
#[cfg(feature = "run")]
pub(crate) mod test_discovery;
/// Shared case execution, worker scaling, and package test-unit orchestration for `faber test`.
#[cfg(feature = "run")]
pub(crate) mod test_execution;
/// Shared result accounting and text/JSON reporting for `faber test`.
#[cfg(feature = "run")]
pub(crate) mod test_report;
/// Shared selection predicates and common run options for `faber test`.
#[cfg(feature = "run")]
pub(crate) mod test_selection;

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

/// Run the `faber` command-line interface for the current process.
///
/// Restores default `SIGPIPE` handling on Unix, registers the linked CLIF runtime when `mir-clif`
/// is enabled, and dispatches `std::env::args_os()` through the CLI command handlers. Callers that
/// link in-process emitter libraries (such as `faber-bundle`) register them with
/// `faber_emitter_api::register` before calling this entry point.
///
/// No error value is translated here: the dispatcher owns parse failures and unavailable commands,
/// and each handler reports failure or terminates explicitly rather than returning it to the caller.
pub fn run_cli() {
    run_cli_with_args(std::env::args_os());
}

/// Run the process-owning CLI with an explicit OS argument vector.
///
/// The first element is the invoked program name, as in `args_os()`. Its file stem
/// selects the `fsh` multicall interface; the next element selects a command (or
/// an internal worker). An empty vector has no program name or command. Arguments
/// are retained as OS strings, including paths that are not UTF-8.
///
/// This has the same process-wide effects, standard streams, and terminating error
/// paths as [`run_cli`]. Register linked emitters first; callers needing reusable,
/// non-terminating results should use the compiler or package service APIs instead.
pub fn run_cli_with_args<I, T>(args: I)
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString>,
{
    run_cli_with_args_filtered(args, |_| true);
}

/// Parse and dispatch an invocation only if `allow` accepts its classification.
///
/// Returns `false` when declined and `true` when a handler returns normally.
/// As with [`run_cli_with_args`], handlers and clap may terminate the process.
/// The callback is not called for clap help or malformed arguments. Internal workers
/// and the `fsh` multicall entry are classified before their handlers execute.
pub fn run_cli_with_args_filtered<I, T, F>(args: I, allow: F) -> bool
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString>,
    F: FnOnce(CliInvocation) -> bool,
{
    let args: Vec<std::ffi::OsString> = args.into_iter().map(Into::into).collect();
    let _invocation = commands::InvocationGuard::new(args);
    let args = commands::invocation_args();
    if args.get(1).map(std::ffi::OsString::as_os_str)
        == Some(std::ffi::OsStr::new("--internal-metal-worker"))
    {
        if !allow(CliInvocation::InternalMetalWorker) {
            return false;
        }
        if let Err(error) = commands::corpus::metal_worker::run() {
            eprintln!("metal worker: {error}");
            std::process::exit(1);
        }
        return true;
    }
    if args.get(1).map(std::ffi::OsString::as_os_str)
        == Some(std::ffi::OsStr::new("--internal-corpus-worker"))
    {
        if !allow(CliInvocation::InternalCorpusWorker) {
            return false;
        }
        if let Err(error) = commands::corpus::unified_worker::run() {
            eprintln!("corpus worker: {error}");
            std::process::exit(1);
        }
        return true;
    }
    if args.get(1).map(std::ffi::OsString::as_os_str)
        == Some(std::ffi::OsStr::new("--internal-corpus-compile-worker"))
    {
        if !allow(CliInvocation::InternalCorpusWorker) {
            return false;
        }
        if let Err(error) = commands::corpus::mesh::compile_worker::run_from_args(&args[2..]) {
            eprintln!("corpus compile worker: {error}");
            std::process::exit(1);
        }
        return true;
    }
    restore_default_sigpipe();
    // The CLIF runtime is linked into this binary; hand its entry points to the compiler so
    // build-time `praefixum` evaluation runs on the Cranelift JIT with the linked runtime.
    #[cfg(feature = "mir-clif")]
    package::register_clif_runtime();
    commands::run_with_args_filtered(allow)
}

/// Restore the default `SIGPIPE` disposition for the rest of the process.
///
/// The Rust runtime ignores `SIGPIPE` before `main`, so a reader that closes its end of a pipeline
/// (`faber corpus list | head`) makes the next `println!` fail with `EPIPE`, which the print macros
/// report as a panic and a backtrace on stderr. Restoring the default disposition ends the process
/// on that first write to the closed pipe, the way other command-line tools leave a closed pipeline.
#[cfg(unix)]
fn restore_default_sigpipe() {
    // SAFETY: `libc::signal` with `SIG_DFL` installs no handler and touches no memory; it only
    // restores the disposition the kernel gives a newly executed process.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
}

/// Outside Unix there is no `SIGPIPE` to restore; a closed pipe surfaces there as an ordinary
/// write error instead.
#[cfg(not(unix))]
fn restore_default_sigpipe() {}

#[cfg(test)]
mod check_stdin_locale_test;
#[cfg(all(test, feature = "hir-faber"))]
#[path = "cli_test.rs"]
mod cli_test;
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
#[cfg(all(test, feature = "run"))]
mod test_command_test;
#[cfg(all(test, feature = "run"))]
mod test_discovery_test;
#[cfg(all(test, feature = "run"))]
mod test_execution_test;
#[cfg(all(test, feature = "run"))]
mod test_report_test;
#[cfg(all(test, feature = "run"))]
mod test_selection_test;
