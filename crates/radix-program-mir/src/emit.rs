//! Package CLIF object and JIT compilation over linked, validated package MIR.

use crate::MirSeams;
use radix_module::CompileResult;
use radix_module::codegen::Target;
use radix_module::diagnostics::Diagnostic;
use radix_module::driver::Config;
use radix_program::emit::compile_failure;
use std::path::Path;

/// Refuse a native effect leaf the `clif` target does not declare, before
/// the capability classifier runs.
#[cfg(feature = "mir-clif")]
fn clif_leaf_gate(lowered: &crate::LoweredMirUnit<'_>, input: &Path) -> Option<Diagnostic> {
    let routes =
        radix_mir_clif::capability::sermo_opened_routes(&lowered.validated, &lowered.interner);
    radix_codegen_shared::reject_unsupported_leaf(&routes, Target::MirClif)
        .err()
        .map(|error| {
            crate::package_diagnostic_error(error.message.clone())
                .with_file(input.display().to_string())
                .with_phase(radix_module::diagnostics::DiagnosticPhase::Codegen)
                .with_args(error.args.clone())
        })
}

#[cfg(feature = "mir-clif")]
fn clif_refusal_diagnostic(input: &Path, error: radix_mir_clif::ClifError) -> Diagnostic {
    let diagnostic = if error.category == "clif-policy" {
        Diagnostic::from_id_bridged_with_message(
            radix_module::diagnostics::DiagnosticId::CodegenUnsupportedNotYet,
            error.message,
        )
        .with_phase(radix_module::diagnostics::DiagnosticPhase::Codegen)
    } else {
        crate::package_diagnostic_error(error.message)
    };
    diagnostic
        .with_file(input.display().to_string())
        .with_arg("issue", error.category.clone())
        .with_arg("category", error.category)
        .with_arg("shape", error.shape)
        .with_arg("detail", error.detail)
}

/// Emit a native object or JIT image from linked, validated package MIR.
#[cfg(feature = "mir-clif")]
#[must_use]
pub fn compile_package_clif(config: &Config, input: &Path, mir_seams: &MirSeams) -> CompileResult {
    compile_package_clif_with_arguments(config, input, mir_seams, &[])
}

/// Compile a package for CLIF with concrete run arguments.
#[cfg(feature = "mir-clif")]
#[must_use]
pub fn compile_package_clif_with_arguments(
    config: &Config,
    input: &Path,
    mir_seams: &MirSeams,
    argumenta: &[String],
) -> CompileResult {
    compile_package_clif_with_arguments_and_host_mir_cache(
        config, input, mir_seams, argumenta, None,
    )
}

/// Compile a package for CLIF with concrete run arguments and an optional plain-host local MIR
/// cache context.
#[cfg(feature = "mir-clif")]
#[must_use]
pub fn compile_package_clif_with_arguments_and_host_mir_cache(
    config: &Config,
    input: &Path,
    mir_seams: &MirSeams,
    argumenta: &[String],
    host_mir_cache: Option<&crate::ir_cache::HostMirCacheContext<'_>>,
) -> CompileResult {
    let mut analysis_diagnostics: Vec<Diagnostic> = Vec::new();
    let emitted = crate::with_interpreted_lowered_package_mir_and_native_help_with_host_mir_cache(
        config,
        input,
        argumenta,
        mir_seams,
        host_mir_cache,
        |lowered, native_help, retained| {
            analysis_diagnostics = retained.to_vec();
            if let Some(diagnostic) = clif_leaf_gate(lowered, input) {
                return Err(vec![diagnostic]);
            }
            let declined =
                |error: radix_mir_clif::ClifError| vec![clif_refusal_diagnostic(input, error)];
            match &config.clif_engine {
                radix_module::ClifEngine::Object => {
                    let route = radix_mir_clif::capability::DeviceRoute::default();
                    radix_mir_clif::emit_object_with_cli_help(
                        &lowered.validated,
                        &lowered.interner,
                        &route,
                        native_help.map(str::to_owned),
                    )
                    .map(|object| {
                        radix_module::Output::ClifObject(radix_module::ClifObjectOutput {
                            bytes: object.bytes,
                        })
                    })
                    .map_err(declined)
                }
                radix_module::ClifEngine::Jit(runtime) => radix_mir_clif::emit_jit(
                    &lowered.validated,
                    &lowered.interner,
                    &runtime.symbols(),
                )
                .map(|program| {
                    radix_module::Output::ClifJit(radix_module::ClifJitOutput { program })
                })
                .map_err(declined),
            }
        },
    );
    match emitted {
        Ok(Ok(output)) => CompileResult {
            output: Some(output),
            diagnostics: analysis_diagnostics,
        },
        Ok(Err(diagnostics)) | Err(diagnostics) => compile_failure(diagnostics).compile_result,
    }
}

/// An accepted timed package CLIF compile.
#[cfg(feature = "mir-clif")]
pub struct TimedClifCompile {
    /// The compiled object bytes or JIT program.
    pub output: radix_module::Output,
    /// Package-analysis and MIR-preparation timings.
    pub timing: crate::MirPreparationTiming,
    /// Host backend compile time in nanoseconds.
    pub host_compile_ns: u64,
    /// Non-error diagnostics retained by package analysis; empty when none were retained.
    pub diagnostics: Vec<Diagnostic>,
}

/// Compile a package to CLIF while preserving source-analysis, MIR-preparation, and backend-emission
/// timings for host-JIT run statistics.
#[cfg(feature = "mir-clif")]
#[must_use]
pub fn compile_package_clif_with_timing(
    config: &Config,
    input: &Path,
    mir_seams: &MirSeams,
    argumenta: &[String],
) -> Result<TimedClifCompile, Vec<Diagnostic>> {
    let emitted = crate::with_interpreted_lowered_package_mir_with_timing_and_retained(
        config,
        input,
        argumenta,
        mir_seams,
        |lowered, timing, retained| {
            if let Some(diagnostic) = clif_leaf_gate(lowered, input) {
                return Err(vec![diagnostic]);
            }
            let started = std::time::Instant::now();
            let declined =
                |error: radix_mir_clif::ClifError| vec![clif_refusal_diagnostic(input, error)];
            let output = match &config.clif_engine {
                radix_module::ClifEngine::Object => {
                    radix_mir_clif::emit_object(&lowered.validated, &lowered.interner)
                        .map(|object| {
                            radix_module::Output::ClifObject(radix_module::ClifObjectOutput {
                                bytes: object.bytes,
                            })
                        })
                        .map_err(declined)
                }
                radix_module::ClifEngine::Jit(runtime) => radix_mir_clif::emit_jit(
                    &lowered.validated,
                    &lowered.interner,
                    &runtime.symbols(),
                )
                .map(|program| {
                    radix_module::Output::ClifJit(radix_module::ClifJitOutput { program })
                })
                .map_err(declined),
            };
            let host_compile_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            output.map(|output| TimedClifCompile {
                output,
                timing,
                host_compile_ns,
                diagnostics: retained.to_vec(),
            })
        },
    );
    match emitted {
        Ok(result) => result,
        Err(diagnostics) => Err(diagnostics),
    }
}

#[cfg(feature = "mir-clif")]
#[path = "emit_deprecated_io.rs"]
pub(crate) mod emit_deprecated_io;
#[cfg(feature = "mir-clif")]
pub use emit_deprecated_io::compile_file_clif;
