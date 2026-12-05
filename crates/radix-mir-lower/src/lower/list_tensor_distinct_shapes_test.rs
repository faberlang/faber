//! A program whose flat list literals feed three distinct tensor shapes, and whose
//! public kernel reduces all three, lowers every conversion through its own
//! `TensorFromFlat` shape on the clif path. The analysis adoption row for untyped
//! flat literals (`flat_literal_adopts_tensor_element`) and this lowering share the
//! verdict, so this pins the three-sums corpus case at the MIR boundary.

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

fn corpus_body(case: &str) -> &str {
    let (_, rest) = case
        .split_once("+++ faber\n")
        .expect("behavior case has a Faber source section");
    let end = rest.find("\n+++ ").unwrap_or(rest.len());
    &rest[..end]
}

fn lower_case(case: &str) -> (MirProgram, radix_types::TypeTable) {
    let source = corpus_body(case);
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load English locale pack");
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
        .unwrap_or_else(|errors| panic!("three-sums case failed to lower: {errors:?}"));
    (
        lowered.validated.program().clone(),
        lowered.validated.validation().types.as_table().clone(),
    )
}

/// The ordered integer fields of the `Array` construction that defines `temp`,
/// which is how a literal flat tensor shape is materialized.
fn constructed_extents(function: &MirFunction, temp: MirTempId) -> Option<Vec<i64>> {
    function.blocks.iter().find_map(|block| {
        block.statements.iter().find_map(|statement| {
            let MirStatementKind::Construct { destination, aggregate } = &statement.kind else {
                return None;
            };
            if destination.base != MirPlaceBase::Temp(temp) || aggregate.kind != MirAggregateKind::Array {
                return None;
            }
            let MirAggregateFields::Ordered(fields) = &aggregate.fields else {
                return None;
            };
            fields
                .iter()
                .map(|field| match field {
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(value))) => Some(*value),
                    MirAggregateItem::Operand(_) | MirAggregateItem::Spread(_) => None,
                })
                .collect()
        })
    })
}

fn intrinsic_count(function: &MirFunction, intrinsic: MirIntrinsic) -> usize {
    function
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .filter(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == intrinsic
            )
        })
        .count()
}

#[test]
fn three_flat_literals_with_distinct_shapes_lower_through_tensor_from_flat() {
    let (program, _) = lower_case(include_str!(
        "../../../../corpus/behavior/kernel-launch/three-sums-distinct-shapes/main.fab"
    ));
    let mut converted_extents: Vec<Vec<i64>> = Vec::new();
    for function in &program.functions {
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                    continue;
                };
                if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat) {
                    continue;
                }
                let MirOperand::Temp(shape_temp) = call
                    .args
                    .get(2)
                    .expect("TensorFromFlat carries a shape operand")
                else {
                    panic!("flat literal shape must be a constructed literal array");
                };
                converted_extents.push(
                    constructed_extents(function, *shape_temp)
                        .unwrap_or_else(|| panic!("missing shape construction for {shape_temp:?}")),
                );
            }
        }
    }
    converted_extents.sort();
    assert_eq!(
        converted_extents,
        vec![vec![2, 3], vec![4, 2], vec![5, 3]],
        "each distinct-shaped flat literal must lower through its own TensorFromFlat shape"
    );
    let kernel = program
        .functions
        .iter()
        .find(|function| function.shader_stage.is_some())
        .expect("lowered kernel function");
    assert_eq!(
        intrinsic_count(kernel, MirIntrinsic::Collection(MirCollectionOp::Sum)),
        3,
        "the public kernel must keep all three whole-tensor reductions"
    );
}

#[test]
fn caller_witness_call_cases_lower() {
    for case in [
        include_str!("../../../../corpus/reference/operator-group/range/ranged-witness-caller-callable.fab"),
        include_str!("../../../../corpus/reference/operator-group/range/ranged-witness-caller-generic.fab"),
        include_str!("../../../../corpus/reference/operator-group/range/ranged-witness-caller-direct.fab"),
        include_str!("../../../../corpus/reference/operator-group/range/ranged-witness-caller-direct-trap.fab"),
        include_str!("../../../../corpus/reference/operator-group/range/ranged-witness-caller-generic-trap.fab"),
        include_str!("../../../../corpus/reference/operator-group/range/ranged-witness-caller-type-shadow.fab"),
        include_str!("../../../../corpus/reference/operator-group/range/ranged-witness-call-shadow.fab"),
        include_str!("../../../../corpus/reference/operator-group/range/ranged-witness-call-shadow-trap.fab"),
    ] {
        lower_case(case);
    }
}

#[test]
fn optional_tensor_conversion_returns_and_local_validate() {
    let (program, _) = lower_case(include_str!(
        "../../../../corpus/behavior/optional/composite-tensor-present-absent-fallback/main.fab"
    ));
    let count: usize = program
        .functions
        .iter()
        .map(|function| intrinsic_count(function, MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat)))
        .sum();
    assert!(count >= 3, "all tensor literals must lower through TensorFromFlat: {count}");
    let (neighbor, _) = lower_case(include_str!(
        "../../../../corpus/behavior/optional/tensor-conversion-local/main.fab"
    ));
    assert!(
        neighbor
            .functions
            .iter()
            .any(|function| intrinsic_count(function, MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat)) > 0)
    );
}

#[test]
fn real_lowered_literal_reshape_candidates_have_no_static_provenance() {
    let (program, types) = lower_case(
        r#"+++ faber
@ kernel
@ public
fn static_view(tf32[4] x) → tf32[2, 2] {
    let tf32[2, 2] y ← x.view<tf32[2, 2]>()
    return -y
}

@ kernel
@ public
fn inferred_view(tf32[4] x) → tf32[2, 2] {
    let tf32[2, 2] y ← x.view<_>()
    return -y
}

@ public
fn runtime_shape(tf32[4] x) → tf32[2, 2] {
    let tf32[2, 2] y ← x.reshape([2, 2])
    return -y
}
"#,
    );
    let validation = radix_mir::MirValidationContext::new(&types);
    let counts: Vec<_> = program
        .functions
        .iter()
        .map(|function| radix_mir::resident_view::static_resident_views(function, &validation).len())
        .filter(|&count| count > 0)
        .collect();
    assert_eq!(
        counts.len(),
        3,
        "both view spellings and a runtime reshape are literal-shape candidates"
    );
}
