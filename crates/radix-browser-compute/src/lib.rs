//! Browser compute loader assets, embedded browser WASM host bundle, and WASM glue validation.

/// Opt-in browser compute asset generation.
pub mod browser_compute;
/// Validate Wasm imports and generate browser application glue.
pub mod wasm_glue;

pub(crate) fn package_diagnostic_error(
    message: impl Into<String>,
) -> radix_diagnostics::Diagnostic {
    radix_diagnostics::Diagnostic::from_id_bridged_with_message(
        radix_diagnostics::DiagnosticId::PackageBuildFailed,
        message,
    )
}
