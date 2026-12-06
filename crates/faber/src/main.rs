//! Process entry point for the `faber` project and package tool.
//!
//! This binary declares argument shapes in `cli`, dispatch and handlers in `commands`, and script
//! support in `script` (interpreter builds only). Shared package policy and rendering live in the `faber_cli` library;
//! compiler analysis and output generation live behind `radix` module/program APIs.
//!
//! `main` passes control to `commands::run` for argument parsing and command/eval dispatch. The
//! inline-evaluation route is handled before ordinary subcommands and requires execution support;
//! ordinary dispatch installs the command's library-home policy before calling a handler. Handlers
//! own diagnostics, files, tool execution, and explicit exit statuses; returning normally from the
//! entry point means process success. This layer does not construct HIR/MIR or certify that a
//! selected target is compiled into the binary.

mod cli;
mod commands;
#[cfg(feature = "interpreter")]
mod script;
#[cfg(feature = "run")]
mod source_probe;

#[cfg(all(test, feature = "hir-faber"))]
#[path = "cli_test.rs"]
mod cli_test;

#[cfg(all(test, feature = "interpreter"))]
#[path = "script_test.rs"]
mod script_test;

/// Keep process startup separate from argument parsing and command-specific effects.
///
/// No error value is translated here: the dispatcher owns parse failures and unavailable commands,
/// and each handler must report failure or terminate explicitly rather than return it to `main`.
fn main() {
    restore_default_sigpipe();
    // The CLIF runtime is linked into this binary; hand its entry points to the compiler so
    // build-time `praefixum` evaluation runs on the Cranelift JIT with the linked runtime.
    #[cfg(feature = "mir-clif")]
    faber_cli::package::register_clif_runtime();
    commands::run();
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
