//! The old Metal emitter's text through the driver's retired Metal text lane, for the tests of
//! that emitter.
//!
//! A Metal launch goes only through KIR, so [`Target::MirMetal`](crate::codegen::Target::MirMetal)
//! refuses in the production driver and no product path emits this text. The tests of the emitter
//! still read it here: this module runs the same analysis, qualification and lowering the lane
//! ran and then calls the emitter's text probe. It is compiled for the crate's own tests and for
//! the `test-support` feature (`mir-emit-harness`), never for a product build, and it is deleted
//! with the emitter.

use super::{
    AnalyzeRequest, AnalyzedModule, CompileResult, DeviceMode, ModuleCompileRequest, Session, analyze_source,
    apply_warn_policy, codegen, compile_cli_program, compile_codegen_error, imported_entry_error_spanned,
    lower_mir_with_context_for_target, merged_target_entry_roles, prepare_mir_lowering_interner,
    reject_kernel_target_requirements, reject_saturating_word_target,
};
use crate::codegen::Target;
use crate::diagnostics::{Diagnostic, DiagnosticArg, Severity};

/// The old emitter's text and reflection for one validated program.
///
/// The export seam's tests reach the emitter through this helper so that no
/// production module names or calls it.
pub(crate) fn emit_metal_text_probe(
    roles_by_def: &handroll::FxHashMap<crate::hir::DefId, crate::mir::MirDeviceRole>,
    metadata: &crate::mir::MirDeviceFunctionMetadataMap,
    validated: &crate::mir::ValidatedMir<'_>,
    interner: &crate::lexer::Interner,
) -> Result<crate::mir::MirMetalTextProbeOutput, crate::mir::MirMetalTextProbeError> {
    radix_mir_metal::emit_metal_text_probe_with_reflection_and_function_metadata(
        roles_by_def,
        metadata,
        validated,
        interner,
    )
}

/// Compile one source unit the way the retired Metal text lane did and keep the result carrier.
///
/// This mirrors [`super::compile`] through qualification and the lane's own target gates, so a
/// test sees the lane's diagnostics and no-output contract, not only the probe's refusal.
pub(crate) fn compile_metal_text_probe(session: &Session, name: &str, source: &str) -> CompileResult {
    let ModuleCompileRequest { contract, package_identities, provider_units } = ModuleCompileRequest::default();
    let mut analysis = match analyze_source(session, name, source, AnalyzeRequest { cli_program: None, contract }) {
        Ok(mut analysis) => {
            analysis.package_import_identities = package_identities;
            analysis.provider_units = provider_units;
            analysis
        }
        Err(mut diagnostics) => {
            apply_warn_policy(&mut diagnostics, &session.config.warn_policy);
            return CompileResult { output: None, diagnostics };
        }
    };
    apply_warn_policy(&mut analysis.diagnostics, &session.config.warn_policy);
    if analysis.diagnostics.iter().any(Diagnostic::is_error) {
        return CompileResult { output: None, diagnostics: analysis.diagnostics };
    }
    if let Err(error) = super::evm_contract::reject_wrong_target(&analysis, session.config.target) {
        return compile_codegen_error(analysis, name, source, error);
    }
    if let Err(qualify_errors) = super::qualify::qualify_for_target(&mut analysis, &session.config, name, source) {
        let has_errors = qualify_errors
            .iter()
            .any(|diagnostic| diagnostic.severity == Severity::Error);
        analysis.diagnostics.extend(qualify_errors);
        if has_errors {
            return CompileResult { output: None, diagnostics: analysis.diagnostics };
        }
    }
    if analysis.cli_program.is_some() {
        return compile_cli_program(&session.config, name, source, analysis);
    }
    if let Err(error) = reject_kernel_target_requirements(&analysis, "Metal text", Target::MirMetal) {
        return compile_codegen_error(analysis, name, source, error);
    }
    if let Err(error) = reject_saturating_word_target(&analysis, "Metal text") {
        return compile_codegen_error(analysis, name, source, error.into());
    }
    match generate_metal_text_probe(&mut analysis, session.config.no_fuse, session.config.device_mode) {
        Ok(output) => CompileResult { output: Some(output), diagnostics: analysis.diagnostics },
        Err(error) => compile_codegen_error(analysis, name, source, error),
    }
}

/// Lower a compute module and return the emitter's source plus its reflection.
fn generate_metal_text_probe(
    analysis: &mut AnalyzedModule,
    no_fuse: bool,
    device_mode: DeviceMode,
) -> Result<crate::Output, super::SpannedCodegenError> {
    prepare_mir_lowering_interner(analysis);
    let local_device_roles = crate::mir::device_entry_roles_from_hir(&analysis.hir, &analysis.interner);
    let mir = lower_mir_with_context_for_target(analysis, no_fuse, device_mode)?;
    // Target-role handoff: concrete imported registrations join the local
    // entry map before the probe, exactly as the retired lane did.
    let device_roles =
        merged_target_entry_roles(local_device_roles, &mir).map_err(|error| imported_entry_error_spanned(&error))?;
    let output = radix_mir_metal::emit_metal_text_probe_with_reflection_and_function_metadata(
        &device_roles,
        &mir.device_function_metadata,
        &mir.validated,
        &mir.interner,
    )
    .map_err(|error| codegen::CodegenError {
        message: error.message,
        args: vec![
            DiagnosticArg::new("issue", error.issue),
            DiagnosticArg::new("shape", error.shape),
        ],
    })?;
    Ok(crate::Output::MetalText(crate::MetalTextOutput {
        code: output.source,
        reflection: Some(output.reflection),
    }))
}

#[cfg(test)]
mod tests {
    use super::compile_metal_text_probe;
    use crate::Output;
    use crate::codegen::Target;
    use crate::driver::{Config, Session};

    /// A kernel function for the Metal text lane (requires the `@ nucleum` annotation).
    const KERNEL_SOURCE: &str = r"
@ nucleum
@ publica
functio add_one(f32 x) → f32 {
    redde x + 1.0
}
";

    fn metal_session() -> Session {
        Session::new(
            Config::default()
                .with_target(Target::MirMetal)
                .with_latin_locale(),
        )
    }

    fn compile_kernel() -> String {
        let result = compile_metal_text_probe(&metal_session(), "smoke.fab", KERNEL_SOURCE);
        assert!(result.success(), "compile failed: {:?}", result.diagnostics);
        let Output::MetalText(output) = result.output.expect("Metal output missing") else {
            panic!("expected MetalText output");
        };
        output.code
    }

    #[test]
    fn metal_text_emits_nonempty_output() {
        assert!(!compile_kernel().is_empty(), "Metal text output is empty");
    }

    #[test]
    fn metal_text_contains_kernel_declaration() {
        let code = compile_kernel();
        assert!(
            code.contains("kernel void"),
            "Metal output should contain a kernel declaration:\n{code}"
        );
    }
}
