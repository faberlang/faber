//! Thin package-MIR wrapper around `faber_device_runtime::device_kernels`.

pub use faber_device_runtime::device_kernels::{
    determinism as determinism_for_flag, emit_ptx_lowered, print, printed_text, render,
    render_printed,
};

/// Map compiler config determinism setting to KIR determinism mode.
pub fn determinism(config: &radix::module::Config) -> radix_kir::Determinism {
    determinism_for_flag(config.deterministic_kernels)
}

/// Inspect every kernel on every built-in KIR target, without executing it.
///
/// # Errors
/// Source/package diagnostics or device-program construction diagnostics.
pub fn inspect(
    config: &radix::module::Config,
    input: &std::path::Path,
) -> Result<String, Vec<radix::module::diagnostics::Diagnostic>> {
    let determinism = determinism(config);
    crate::package::mir::with_check_lowered_package_mir(config, input, |lowered| {
        render(lowered, determinism, &radix_kir::Target::builtins())
    })?
}

/// Emit PTX for every lowered device kernel, without executing the host program.
///
/// # Errors
/// Source/package diagnostics or PTX emission diagnostics.
pub fn emit_ptx(
    config: &radix::module::Config,
    input: &std::path::Path,
) -> Result<String, Vec<radix::module::diagnostics::Diagnostic>> {
    let determinism = determinism(config);
    crate::package::mir::with_check_lowered_package_mir(config, input, |lowered| {
        emit_ptx_lowered(lowered, determinism)
    })?
}

#[cfg(test)]
#[path = "device_kernels_transpose_fold_test.rs"]
mod transpose_fold_tests;
