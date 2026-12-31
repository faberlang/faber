//! Package discovery, locale policy, embedded runtimes, build recipes, and exit status
//! contracts for `faber`.

extern crate self as faber_cli;

/// Shared build-environment policy helper (also included by `build.rs`).
#[cfg_attr(not(test), allow(dead_code))]
#[doc(hidden)]
pub mod build_env;
#[cfg(test)]
#[path = "build_env_test.rs"]
mod build_env_tests;

/// Re-entry command configuration for spawning subprocesses of the running binary.
#[doc(hidden)]
pub mod cli_reentry;
pub use cli_reentry::{
    CliReentry, cli_command_for, cli_reentry_command, cli_reentry_configured, configure_cli_reentry,
};

/// Shared external emitter plugin protocol used by `faber` and external device-runtime plugins.
#[doc(hidden)]
pub use faber_emitter_protocol as emitter_protocol;

/// Re-exported CLIF host runtime symbols for external device-runtime plugins.
#[doc(hidden)]
#[cfg(feature = "mir-clif")]
pub use faber_rt_clif;

/// Diagnostic code/issue reference lookup in embedded or supplied locale packs.
pub mod diagnostic_explain;
/// Host JIT decline refusal and interpreter-route diagnostics (`ENGINE001`, `ENGINE002`).
pub mod engine_route;
/// Tool failure classes, diagnostic classification, and explicit process exits.
pub mod exit_status;
/// Filesystem-shape hints for command routing and locale eligibility, not input validation.
pub mod input_shape;
/// Best-effort prompt and in-memory rendering writes.
pub mod io_buf;
/// Ambient library-home selection and provider checkout classification.
pub mod library;
/// Package discovery, locale policy, compilation, build, and execution workflows.
pub mod package;
/// Product-level handling of emitted artifacts and external postprocessing tools.
pub mod postprocess;
/// Runtime build cache hook for sharing compiled host runtime archives.
#[doc(hidden)]
pub mod runtime_cache;
/// Lightweight source frontmatter and target probing helpers.
#[doc(hidden)]
pub mod source_probe;
/// Shared target spelling catalog and feature-derived rows used by `faber targets`.
pub mod target_catalog;

/// Stable code for product/package diagnostics constructed by [`package_diagnostic_error`].
pub const PACKAGE_DIAGNOSTIC_CODE: &str = "PKG001";

/// Source commit SHA embedded at build time via `FABER_BUILD_COMMIT`, if non-empty.
#[doc(hidden)]
pub const EMBEDDED_BUILD_COMMIT: Option<&str> = option_env!("FABER_BUILD_COMMIT");

/// Construct an error-severity product diagnostic carrying [`PACKAGE_DIAGNOSTIC_CODE`].
pub fn package_diagnostic_error(
    message: impl Into<String>,
) -> radix::module::diagnostics::Diagnostic {
    radix::module::diagnostics::Diagnostic::from_id_bridged_with_message(
        radix::module::diagnostics::DiagnosticId::PackageBuildFailed,
        message,
    )
}

/// A package diagnostic for a feature this crate will never support (language
/// rule, target or ABI limit, or operator ruling).
pub fn package_impossible(message: impl Into<String>) -> radix::module::diagnostics::Diagnostic {
    package_diagnostic_error(message)
}

/// A package diagnostic for a valid feature this crate has not implemented yet.
pub fn package_not_yet(message: impl Into<String>) -> radix::module::diagnostics::Diagnostic {
    radix::module::diagnostics::Diagnostic::from_id_bridged_with_message(
        radix::module::diagnostics::DiagnosticId::PackageFeatureNotYet,
        message,
    )
}

#[cfg(test)]
mod diagnostic_explain_test;
#[cfg(test)]
mod input_shape_test;
#[cfg(test)]
mod package_not_yet_test;
