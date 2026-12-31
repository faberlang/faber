//! Device, cluster, and GPU runtime CLI execution crate.
//!
//! Houses device-session, cluster, GPU, and KIR-inspection CLI execution,
//! sharing CLI argument definitions and host-tensor ABI primitives with `faber_cli_core`.

#[cfg(feature = "run")]
pub mod clif_device;
#[cfg(feature = "run")]
pub mod commands;
#[cfg(feature = "run")]
pub mod cpu_proba;
#[cfg(feature = "run")]
pub mod device_advice;
#[cfg(feature = "run")]
pub mod device_kernels;
#[cfg(feature = "run")]
pub mod metal_text;
#[cfg(feature = "run")]
pub mod mir_session;
#[cfg(feature = "run")]
pub mod run_cmd;
#[cfg(feature = "run")]
pub mod run_stats;
#[cfg(feature = "run")]
pub mod test_cmd;

#[cfg(all(test, feature = "run"))]
#[path = "cross_entropy_integer_device_test.rs"]
mod cross_entropy_integer_device_test;

#[cfg(all(test, feature = "run"))]
#[path = "test_adapter_parity_test.rs"]
mod test_adapter_parity_test;

#[cfg(feature = "run")]
pub(crate) mod device_cli {
    pub use crate::*;
}

#[cfg(all(test, feature = "run"))]
pub(crate) use faber_cli_core::test_discovery;
#[cfg(feature = "run")]
pub(crate) use faber_cli_core::{
    cli_surface, engine_route, exit_status, faber_rt_clif, input_shape, library, package,
    package_diagnostic_error, postprocess, source_probe, test_command, test_execution, test_report,
    test_selection,
};

#[cfg(all(feature = "run", feature = "device", feature = "device-runtime"))]
pub use faber_device_runtime::device::metal_schedule;

#[cfg(feature = "run")]
pub use clif_device::device_test_hooks;
#[cfg(feature = "run")]
pub use faber_cluster_runtime as cluster;
#[cfg(feature = "run")]
pub use faber_device_runtime::{
    device, device_kernels_metal, host_factory, prepared_cpu, receipt, registry_source, session,
    system_registry,
};

/// Install the process-wide in-tree device CLI callbacks into `faber_cli_core`.
#[cfg(feature = "run")]
pub fn install_device_cli_hooks() {
    faber_cli_core::device_hook::install(faber_cli_core::device_hook::DeviceCliHooks {
        cmd_run: run_cmd::cmd_run,
        cmd_test: test_cmd::cmd_test,
        cmd_shell_raw: commands::cmd_shell_raw,
        cmd_debug_device_kernels: commands::cmd_debug_device_kernels,
        cmd_build_metal_text: commands::cmd_build_metal_text,
        cmd_worker: commands::cmd_worker,
        cmd_controller: commands::cmd_controller,
        cmd_emit_ptx: commands::cmd_emit_ptx,
        cmd_emit_metal_text: commands::cmd_emit_metal_text,
        cmd_check_device: commands::cmd_check_device,
    });
}

/// Validate `--allow`, `--warn`, and `--deny` selectors identically to `faber`.
#[cfg(feature = "run")]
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
#[cfg(feature = "run")]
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
