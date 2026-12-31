//! Device, cluster, and GPU runtime CLI execution module.
//!
//! Houses device-session, cluster, GPU, and KIR-inspection CLI execution,
//! sharing CLI argument definitions and host-tensor ABI primitives with `faber_cli`.

pub mod clif_device;
pub mod commands;
pub mod cpu_proba;
pub mod device_advice;
pub mod device_kernels;
pub mod metal_text;
pub mod mir_session;
pub mod run_cmd;
pub mod run_stats;
pub mod test_cmd;

#[cfg(test)]
#[path = "cross_entropy_integer_device_test.rs"]
mod cross_entropy_integer_device_test;

#[cfg(all(feature = "device", feature = "device-runtime"))]
pub use faber_device_runtime::device::metal_schedule;

pub use clif_device::device_test_hooks;
pub use faber_cluster_runtime as cluster;
pub use faber_device_runtime::{
    device, device_kernels_metal, host_factory, prepared_cpu, receipt, registry_source, session,
    system_registry,
};

/// Validate `--allow`, `--warn`, and `--deny` selectors identically to `faber`.
pub fn validate_diagnostic_args(diagnostics: &crate::cli_surface::DiagnosticsArgs) {
    for (flag, selectors) in [
        ("--allow", &diagnostics.allow),
        ("--warn", &diagnostics.warn),
        ("--deny", &diagnostics.deny),
    ] {
        for selector in selectors {
            if !radix::module::is_known_diagnostic_selector(selector) {
                eprintln!("error: unknown diagnostic code or group '{selector}' passed to {flag}");
                crate::exit_status::exit_usage();
            }
        }
    }
}

/// Refuse a test-only source file (`+++ faber test` with no program section).
pub fn refuse_test_only_source(name: &str, source: &str) {
    if radix::module::driver::split_frontmatter(source).is_ok_and(|split| split.is_test_only()) {
        let diagnostic = radix::module::diagnostics::Diagnostic::from_id_bridged_with_message(
            radix::module::diagnostics::DiagnosticId::TestOnlySource,
            format!(
                "{name}: this file holds only a `+++ faber test` section; there is no program to check, build, or run"
            ),
        )
        .with_file(name.to_owned())
        .with_arg("remediation", "use_faber_test")
        .with_help("run its tests with `faber test`");
        crate::postprocess::print_diagnostics(
            std::slice::from_ref(&diagnostic),
            radix::services::DiagnosticMode::Diagnostics,
            None,
        );
        crate::exit_status::exit_for_diagnostic(&diagnostic);
    }
}
