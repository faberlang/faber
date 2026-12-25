//! Argument validation and structured refusal exits for external emitter plugins.
//!
//! Keeps CLI policy checks for `faber emit --target <external>` and
//! `faber build --target <external>` out of the main plugin transport module.

use super::{canonical_external_target, exit_with};

/// Exit status for an external-emit CLI usage error.
pub(super) fn refuse(message: &str) -> ! {
    eprintln!("error: {message}");
    exit_with(faber_cli::exit_status::USAGE)
}

/// Refuse a capability an external target cannot honor yet with a structured
/// refusal record and availability exit so corpus and tooling distinguish it
/// from a CLI usage error.
pub(super) fn refuse_not_yet(shape: &str, message: &str) -> ! {
    eprintln!("error: : [not_yet] {message} [{shape}]");
    exit_with(faber_cli::exit_status::UNAVAILABLE)
}

pub(super) fn validate_emit_args(target: &str, args: &crate::cli::EmitArgs) {
    if args.hir_format.is_some() {
        refuse(
            "`--hir-format` is supported only for `emit --target hir` and is not negotiated by \
             external plugins",
        );
    }
    if args.internal_standalone_air
        || args.internal_mir_arena
        || args.internal_hir_host_float_widen
        || args.internal_hir_canonical
        || args.internal_lir_canonical
    {
        refuse("HIR, MIR and AIR lowering options are negotiated by the plugin descriptor");
    }
    if args.kir_target.is_some() {
        refuse(
            "`--kir-target` is negotiated by the plugin descriptor, not selectable for an \
             external target",
        );
    }
    if args.format || args.linter || args.reflection {
        refuse(
            "external emit targets accept no `--format`, `--linter` or `--reflection`; \
             the plugin defines its own output",
        );
    }
    if args.routing.no_package {
        refuse("`--no-package` is not supported for an external emit target");
    }
    if args.source.locale.is_some()
        && !matches!(canonical_external_target(target), "isa" | "wasm32" | "llvm")
    {
        refuse("`--locale` is not supported for an external emit target");
    }
    let diagnostics = &args.diagnostics;
    if diagnostics.no_diagnostics
        || diagnostics.diagnostics_locale.is_some()
        || diagnostics.deny_warnings
        || diagnostics.deny_deprecated
        || !diagnostics.allow.is_empty()
        || !diagnostics.warn.is_empty()
        || !diagnostics.deny.is_empty()
    {
        refuse("diagnostic presentation policy is not supported for an external emit target");
    }
    let kernel = &args.kernel;
    if kernel.safe
        || kernel.deterministic
        || kernel.providers.is_some()
        || kernel.device_mode != crate::cli::DeviceMode::Explicit
    {
        refuse(
            "kernel lowering policy (`--safe`, `--deterministic`, `--providers`, \
             `--device-mode`) is not supported for an external emit target",
        );
    }
    if args.input.len() > 1 {
        refuse("an external emit target accepts at most one input");
    }
    if args.threads.is_some() {
        refuse_not_yet(
            "external_emit_threads_not_yet",
            &format!(
                "external emit target `{}` cannot honor `--threads`; the plugin defines its own output",
                canonical_external_target(target)
            ),
        );
    }
}

pub(super) fn validate_build_args<'a>(args: &'a crate::cli::BuildArgs) -> &'a str {
    if args
        .target
        .as_deref()
        .is_some_and(|name| canonical_external_target(name) == "stablehlo")
    {
        refuse("stablehlo is an emit-only target; use faber emit --target stablehlo");
    }
    if args.routing.no_package {
        refuse("`--no-package` is not supported for an external build target");
    }
    let is_isa_build = args
        .target
        .as_deref()
        .is_some_and(|name| canonical_external_target(name) == "isa");
    let is_llvm_build = args
        .target
        .as_deref()
        .is_some_and(|name| canonical_external_target(name) == "llvm");
    let is_lir_wasm_build = args
        .target
        .as_deref()
        .is_some_and(|name| canonical_external_target(name) == "wasm32");
    let is_native_lir_build = is_isa_build || is_llvm_build;
    if (!is_native_lir_build && (args.release || args.linker.is_some()))
        || (!is_native_lir_build && !is_lir_wasm_build && args.source.locale.is_some())
        || args.format
        || args.linter
    {
        refuse(
            "external build cannot honor release, linker, formatting, linting or locale options",
        );
    }
    let diagnostics = &args.diagnostics;
    if diagnostics.no_diagnostics
        || diagnostics.diagnostics_locale.is_some()
        || diagnostics.deny_warnings
        || diagnostics.deny_deprecated
        || !diagnostics.allow.is_empty()
        || !diagnostics.warn.is_empty()
        || !diagnostics.deny.is_empty()
    {
        refuse("diagnostic presentation policy is not supported for an external build target");
    }
    let kernel = &args.kernel;
    if kernel.safe
        || kernel.deterministic
        || kernel.providers.is_some()
        || kernel.device_mode != crate::cli::DeviceMode::Explicit
    {
        refuse("kernel lowering policy is not supported for an external build target");
    }
    if args.input == "-" {
        refuse("external build requires a named input file");
    }
    let Some(target) = args.target.as_deref() else {
        refuse("external build requires a target");
    };
    if args.threads.is_some() {
        refuse_not_yet(
            "external_build_threads_not_yet",
            &format!(
                "external build target `{}` cannot honor `--threads`; the plugin defines its own output",
                canonical_external_target(target)
            ),
        );
    }
    target
}
