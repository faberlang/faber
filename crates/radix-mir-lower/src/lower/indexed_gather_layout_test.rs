#![cfg(feature = "private-tests")]
//! Static-axis gather through the real HIR-to-MIR lowering: `gather(axis 1,
//! ids)` must reach validated MIR as `[source, ids, axis]`, the operand order
//! `validate_tensor_indexed` reads (ids at `args[1]`, the axis constant
//! trailing). The corpus body is lowered by `lower_analyzed_unit` alone, the
//! path the driver takes for an AIR-lane forward function that carries no
//! indexed scatter, so a swapped `[source, axis, ids]` layout fails validation
//! with the dual "tensor indexed ids" / "tensor indexed axis" rejection.

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

/// The `+++ faber` section of a behavior case, through its end or the end of the file.
fn case_body(source: &str) -> &str {
    source
        .split_once("+++ faber\n")
        .map(|(_, body)| body.split_once("\n+++ ").map_or(body, |(body, _)| body))
        .expect("behavior case has a Faber source section")
}

/// Parse, analyze, lower and validate one case body through the ordinary
/// HIR-to-MIR lowering, then hand the validated MIR to `inspect`. Requires an
/// analysis success and no lowering or validation errors.
fn with_lowered_case<R>(source: &str, locale: &str, inspect: impl FnOnce(&MirProgram) -> R) -> R {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed source");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "semantic analysis failed: {:?}", analysis.diagnostics);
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
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("indexed gather MIR lowering failed: {errors:?}"));
    let (program, _context) = lowered.validated.into_parts();
    inspect(&program)
}

/// The gather-only axis-one case lowers and validates, and its indexed gather
/// call carries the receiver, the ids operand, then the axis `1` constant.
#[test]
fn axis_one_gather_lowers_ids_before_trailing_axis_constant() {
    let case = include_str!("../../../../corpus/behavior/indexed-tensor/axis-one-bounds-clif/main.fab");
    let gathers = with_lowered_case(case_body(case), "en", |program| {
        program
            .functions
            .iter()
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.statements)
            .filter_map(|statement| match &statement.kind {
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorIndexedGather) =>
                {
                    Some(call.args.clone())
                }
                _ => None,
            })
            .collect::<Vec<_>>()
    });
    assert_eq!(gathers.len(), 1, "the case gathers once, in `pick`");
    let args = &gathers[0];
    assert_eq!(args.len(), 3, "indexed gather layout is [source, ids, axis]: {args:?}");
    assert!(
        !matches!(args[1], MirOperand::Constant(_)),
        "ids must stay at args[1], not the axis constant: {args:?}"
    );
    assert_eq!(
        args[2],
        MirOperand::Constant(MirConstant::Int(1)),
        "axis 1 must be the trailing constant"
    );
}
