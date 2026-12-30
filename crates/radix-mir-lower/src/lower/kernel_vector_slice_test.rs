#![cfg(feature = "private-tests")]
//! MIR lowering tests for kernel-only direct rank-1 `slice<size N>(off)` ↔ `vector<T, [N]>` bridges.

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

fn try_lower_kernel_source(
    source: &str,
) -> (Option<Result<MirProgram, Vec<MirError>>>, Vec<radix_diagnostics::DiagnosticId>) {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load English pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed source");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    if !analysis.success() {
        let ids = analysis
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .filter_map(|d| d.diagnostic_id)
            .collect();
        return (None, ids);
    }
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
        hir,
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &function_facts,
        resolved_uses: &resolved_uses,
        qualified_identities: &qualified_identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display_tokens,
        interner: &parsed.interner,
    };
    let result =
        lower_analyzed_unit(view, MirLoweringOptions::default()).map(|lowered| lowered.validated.program().clone());
    (Some(result), Vec::new())
}

fn lower_kernel_source(source: &str) -> Result<MirProgram, Vec<MirError>> {
    let (lowered, semantic_errors) = try_lower_kernel_source(source);
    assert!(semantic_errors.is_empty(), "semantic analysis failed: {semantic_errors:?}");
    lowered.expect("lowering result when semantic succeeded")
}

fn collection_ops(program: &MirProgram) -> Vec<(MirCollectionOp, Vec<MirOperand>)> {
    program
        .functions
        .iter()
        .flat_map(|f| f.blocks.iter())
        .flat_map(|b| b.statements.iter())
        .filter_map(|stmt| match &stmt.kind {
            MirStatementKind::RuntimeCall {
                call: MirRuntimeCall { intrinsic: MirIntrinsic::Collection(op), args, .. },
                ..
            } => Some((*op, args.clone())),
            _ => None,
        })
        .collect()
}

#[test]
fn kernel_vector_slice_bridge_lowers_and_preserves_refusals() {
    for width in [2_i64, 3, 4] {
        let lanes = (0..width)
            .map(|i| format!("v[{i}] * 2.0"))
            .collect::<Vec<_>>()
            .join(", ");
        let source = format!(
            "@ kernel\n@ public\nfn scale(mut tf32[16] out, tf32[16] row, i32 off) → void {{\n    let vector<f32, [{width}]> v ↤ row.slice<size {width}>(off)\n    let vector<f32, [{width}]> w ← [{lanes}] ↦ vector<f32, [{width}]>\n    out.slice<size {width}>(off) ⇇ w\n}}\n"
        );
        let program =
            lower_kernel_source(&source).unwrap_or_else(|errors| panic!("width {width} failed to lower: {errors:?}"));
        let ops = collection_ops(&program);
        let loads: Vec<_> = ops
            .iter()
            .filter(|(op, _)| *op == MirCollectionOp::TensorSliceVectorLoad)
            .collect();
        let stores: Vec<_> = ops
            .iter()
            .filter(|(op, _)| *op == MirCollectionOp::TensorSliceVectorStore)
            .collect();
        assert_eq!(loads.len(), 1, "width {width} loads: {ops:?}");
        assert_eq!(loads[0].1.len(), 3);
        assert_eq!(loads[0].1[2], MirOperand::Constant(MirConstant::Int(width)));
        assert_eq!(stores.len(), 1, "width {width} stores: {ops:?}");
        assert_eq!(stores[0].1.len(), 4);
        assert_eq!(stores[0].1[2], MirOperand::Constant(MirConstant::Int(width)));
        assert!(
            !ops.iter()
                .any(|(op, _)| matches!(op, MirCollectionOp::TensorFlatten | MirCollectionOp::TensorSliceView)),
            "bridge must bypass flatten and host TensorSliceView: {ops:?}"
        );
    }

    // Other kernel slice windows keep their existing refusals.
    let mir_refused = "@ kernel\n@ public\nfn f(mut tf32[16] out, tf32[4] src, i32 off) → void {\n    out.slice<size 4>(off) ⇇ src\n}\n";
    let errors = lower_kernel_source(mir_refused).expect_err("tensor-into-slice must keep kernel window refusal");
    assert!(
        errors
            .iter()
            .any(|e| e.issue == "unsupported_mir_lowering_kernel_tensor_slice_used_as_a_value"),
        "tensor-into-slice: unexpected errors {errors:?}"
    );
    for (label, source) in [
        (
            "width-5-slice",
            "@ kernel\n@ public\nfn f(tf32[16] row, i32 off) → void {\n    let vector<f32, [5]> v ↤ row.slice<size 5>(off)\n}\n",
        ),
        (
            "standalone-slice",
            "@ kernel\n@ public\nfn f(tf32[16] row, i32 off) → void {\n    let tf32[4] s ← row.slice<size 4>(off)\n}\n",
        ),
    ] {
        let (lowered, semantic_errors) = try_lower_kernel_source(source);
        match lowered {
            None => assert!(
                semantic_errors.contains(&radix_diagnostics::DiagnosticId::TensorViewEscape),
                "{label}: expected TensorViewEscape, got {semantic_errors:?}"
            ),
            Some(Err(errors)) => assert!(
                errors
                    .iter()
                    .any(|e| e.issue == "unsupported_mir_lowering_kernel_tensor_slice_used_as_a_value"),
                "{label}: unexpected MIR errors {errors:?}"
            ),
            Some(Ok(_)) => panic!("{label} must keep kernel window refusal"),
        }
    }
}
