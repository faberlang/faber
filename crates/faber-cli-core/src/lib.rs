//! Product policy, package orchestration, and CLI runtime for `faber`.
//!
//! This library is named `faber_cli`. It owns CLI command routing, device CLI dispatch, test
//! execution, MCP/LSP wiring, and the reusable [`run_cli`] entry point linked by `faber` and
//! composable `faber-bundle` binaries. Package orchestration and embedded runtimes live in
//! [`faber_package`]; reference rendering and embedded explain/corpus indexes live in
//! [`faber_explain`]; the corpus runner and mesh workers live in `faber-corpus`.

extern crate self as faber_cli;

/// Prepare and run an agent with a caller-composed host.
#[cfg(feature = "agent")]
pub mod agent;

#[doc(hidden)]
pub mod cli;
#[doc(hidden)]
pub mod commands;
#[doc(hidden)]
pub mod corpus_hook;
#[doc(hidden)]
pub mod corpus_shared;
#[doc(hidden)]
pub mod device_hook;

mod cli_invocation;
pub use cli_invocation::CliInvocation;

/// Construct the product-configured compiler tools for in-process hosts.
pub mod mcp_service;

/// Discovery and execution of foreign-source lifters.
#[path = "commands/lift.rs"]
pub mod lift;

/// Shared CLI argument records used by `faber` and external device-runtime plugins.
#[doc(hidden)]
pub use faber_ir_driver::cli_surface;

/// Shared IR driver orchestration used by `faber` integration tests.
#[doc(hidden)]
pub use faber_ir_driver as ir_driver;

/// Shared JSON artifact schema and sinks for `faber run --stats` / `--stats-file`.
#[cfg(feature = "run")]
#[doc(hidden)]
pub mod run_stats;

/// Shared command routing, validation, and package orchestration for `faber test`.
#[cfg(feature = "run")]
#[doc(hidden)]
pub mod test_command;
/// Shared parse-only test discovery, scoping, and standalone file routing for `faber test`.
#[cfg(feature = "run")]
#[doc(hidden)]
pub mod test_discovery;
/// Shared case execution, worker scaling, and package test-unit orchestration for `faber test`.
#[cfg(feature = "run")]
#[doc(hidden)]
pub mod test_execution;
/// Shared result accounting and text/JSON reporting for `faber test`.
#[cfg(feature = "run")]
#[doc(hidden)]
pub mod test_report;
/// Shared selection predicates and common run options for `faber test`.
#[cfg(feature = "run")]
#[doc(hidden)]
pub mod test_selection;

// Re-export faber-package surfaces for source compatibility.
#[cfg(feature = "mir-clif")]
#[doc(hidden)]
pub use faber_package::faber_rt_clif;
pub use faber_package::{
    CliReentry, PACKAGE_DIAGNOSTIC_CODE, cli_reentry, configure_cli_reentry, emitter_protocol,
    engine_route, exit_status, input_shape, io_buf, library, package, package_diagnostic_error,
    package_impossible, package_not_yet, postprocess, runtime_cache, source_probe, target_catalog,
};
#[allow(unused_imports)]
pub(crate) use faber_package::{cli_command_for, cli_reentry_command, cli_reentry_configured};

// Re-export faber-explain surfaces for source compatibility.
pub use faber_explain::{
    corpus_index, diagnostic_explain, embedded_corpus, explain, explain_grammar, explain_path,
    explain_render, explain_slug, reference,
};

/// Run the `faber` command-line interface for the current process.
pub fn run_cli() {
    run_cli_with_args(std::env::args_os());
}

/// Run the process-owning CLI with an explicit OS argument vector.
pub fn run_cli_with_args<I, T>(args: I)
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString>,
{
    run_cli_with_args_filtered(args, |_| true);
}

/// Parse and dispatch an invocation only if `allow` accepts its classification.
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
        if let Err(error) = corpus_hook::run_metal_worker() {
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
        if let Err(error) = corpus_hook::run_unified_worker() {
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
        if let Err(error) = corpus_hook::run_compile_worker(&args[2..]) {
            eprintln!("corpus compile worker: {error}");
            std::process::exit(1);
        }
        return true;
    }
    restore_default_sigpipe();
    #[cfg(feature = "mir-clif")]
    package::register_clif_runtime();
    commands::run_with_args_filtered(allow)
}

#[cfg(unix)]
fn restore_default_sigpipe() {
    // SAFETY: `libc::signal` with `SIG_DFL` installs no handler and touches no memory; it only
    // restores the disposition the kernel gives a newly executed process.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
}

#[cfg(not(unix))]
fn restore_default_sigpipe() {}

#[cfg(test)]
mod check_stdin_locale_test;
#[cfg(all(test, feature = "hir-faber"))]
#[path = "cli_test.rs"]
mod cli_test;
#[cfg(test)]
#[path = "pass_args_test.rs"]
mod pass_args_test;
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
