//! AIR to StableHLO text emission.

use super::{AnalyzedModule, DiagnosticArg, SpannedCodegenError, air_backward};
use radix_air_stablehlo::{StableHloError, emit_module};

pub(super) fn generate(
    analysis: &mut AnalyzedModule,
    module_name: Option<&str>,
) -> Result<crate::Output, SpannedCodegenError> {
    if analysis.hir.entry.is_some() {
        return Err(super::codegen::not_yet(
            "StableHLO does not emit host entry blocks",
            "stablehlo_host_entry_unsupported",
        )
        .into());
    }
    if analysis.hir.items.iter().any(|item| matches!(&item.kind, crate::hir::HirItemKind::Function(_) if analysis.radix_lanes.lane_for(item.def_id) != Some(super::RadixLane::Air))) {
        return Err(super::codegen::not_yet("StableHLO requires AIR-lane functions", "stablehlo_host_function_unsupported").into());
    }
    let air = if analysis.radix_lanes.has_backward() {
        let bundle = air_backward::prepare_air_backward_bundle(analysis)?
            .ok_or_else(|| super::codegen::not_yet("no concrete AIR backward program", "stablehlo_backward_empty"))?;
        let primals = air_backward::backward_primal_metadata(analysis, &bundle.air_program)?;
        let defs = primals.iter().map(|p| p.primal_def_id).collect::<Vec<_>>();
        let names = primals
            .iter()
            .map(|p| (p.primal_def_id, p.companion_name))
            .collect();
        let predeclared = primals
            .iter()
            .map(|p| (p.primal_def_id, p.companion_def_id))
            .collect();
        let mut allocator = crate::air::AirNameAllocator::new();
        let selected: handroll::FxHashMap<crate::hir::DefId, Vec<crate::hir::DefId>> = primals
            .iter()
            .filter(|primal| primal.explicit_wrt)
            .map(|primal| (primal.primal_def_id, primal.selected_param_sources.clone()))
            .collect();
        let generated = crate::air::reverse_ad_callgraph::generate_companions_bottom_up_selected(
            &bundle.air_program,
            &defs,
            &names,
            &predeclared,
            &mut allocator,
            &analysis.types,
            &bundle.matmul_transpose_types,
            &mut analysis.interner,
            &selected,
        )
        .map_err(|errors| SpannedCodegenError {
            message: format!(
                "call-graph companion generation failed: {}",
                errors
                    .iter()
                    .map(|e| e.message.as_str())
                    .collect::<Vec<_>>()
                    .join("; ")
            ),
            args: vec![DiagnosticArg::new(
                "issue",
                air_backward::call_graph_generation_issue(&errors),
            )],
            span: None,
        })?;
        let mut air = bundle.air_program;
        air.functions.extend(generated.annotated_companions);
        air.functions.extend(generated.unannotated_companions);
        air
    } else {
        crate::air::lower_program_with_imports(
            &analysis.hir,
            &analysis.radix_lanes,
            &analysis.interner,
            &analysis.types,
            &[],
        )
        .map_err(|errors| super::air_lower_errors_to_spanned(&errors))?
    };
    if air.functions.is_empty() {
        return Err(
            super::codegen::not_yet("StableHLO requires a concrete AIR function", "stablehlo_empty_program").into(),
        );
    }
    crate::air::validate_program(&air).map_err(|errors| super::air_validation_errors_to_spanned(&errors))?;
    let code = emit_module(&air, &analysis.types, &analysis.interner, module_name.unwrap_or("main"))
        .map_err(stablehlo_error)?;
    Ok(crate::Output::AirStableHlo(crate::AirStableHloOutput { code }))
}

fn stablehlo_error(error: StableHloError) -> SpannedCodegenError {
    use StableHloError as E;
    let (span, issue, not_yet) = match &error {
        E::NotYetImplemented { span } | E::TensorOpNotYetImplemented { span, .. } => {
            (*span, "stablehlo_op_unsupported", true)
        }
        E::UnsupportedType { span } => (*span, "stablehlo_unsupported_type", true),
        E::UnsupportedElementWidth { span } => (*span, "stablehlo_unsupported_element_width", true),
        E::DynamicShape { span } => (*span, "stablehlo_dynamic_shape", true),
        E::UnsupportedNode { span } => (*span, "stablehlo_unsupported_node", true),
        E::UnsupportedLiteral { span } => (*span, "stablehlo_unsupported_literal", true),
        E::UnsupportedParamMode { span } => (*span, "stablehlo_unsupported_param_mode", true),
        E::DuplicateFunction { span } => (*span, "stablehlo_duplicate_function", false),
        E::DuplicateValue { span } => (*span, "stablehlo_duplicate_value", false),
        E::UnknownValue { span } => (*span, "stablehlo_unknown_value", false),
        E::TypeMismatch { span } => (*span, "stablehlo_type_mismatch", false),
        E::MissingBlockResult { span } => (*span, "stablehlo_missing_block_result", false),
    };
    let message = format!("StableHLO emission failed: {error:?}");
    let args = vec![DiagnosticArg::new("issue", issue)];
    let error = if not_yet {
        super::codegen::CodegenError::not_yet(message, args)
    } else {
        super::codegen::CodegenError::impossible(message, args)
    };
    SpannedCodegenError { message: error.message, args: error.args, span: Some(span) }
}

#[cfg(test)]
#[path = "stablehlo_output_test.rs"]
mod tests;

#[cfg(test)]
#[path = "stablehlo_parity_test.rs"]
mod parity_tests;
