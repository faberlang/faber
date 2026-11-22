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
    // The CLIF runtime is linked into this binary; hand its entry points to the compiler so
    // build-time `praefixum` evaluation runs on the Cranelift JIT with the linked runtime.
    #[cfg(feature = "mir-clif")]
    radix::module::install_clif_runtime(radix::module::ClifRuntimeTable::new(
        faber_rt_clif::runtime_symbols(),
    ));
    commands::run();
}
