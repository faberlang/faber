//! Source-to-MIR dispatch of `cross_entropy` by resolved argument type.
//!
//! The one-argument registry row is the dense peer recipe; the ruled
//! integer-target overload shares that arity and must lower to its own
//! distinct operation, with the optional row weights as a third operand.

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::AnalysisStamp;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

/// Lower one Latin function and return the intrinsic and operand count of
/// every collection call in its body.
fn collection_calls(source: &str) -> Vec<(MirIntrinsic, usize)> {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("la")).expect("load Latin locale pack");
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
        stamp: AnalysisStamp::from_persisted(1),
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
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default()).expect("lowered MIR");
    let program = lowered.validated.program();
    program
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => Some((call.intrinsic.clone(), call.args.len())),
            _ => None,
        })
        .collect()
}

fn loss_function(ids: &str, args: &str) -> String {
    format!(
        "functio amittit(tf32[2, 3] logits, {ids} ids) → f32 {{\n    redde logits.cross_entropy({args})\n}}\nincipit {{}}"
    )
}

fn assert_single_call(calls: &[(MirIntrinsic, usize)], op: MirCollectionOp, operands: usize) {
    assert_eq!(
        calls,
        &[(MirIntrinsic::Collection(op), operands)],
        "expected one {op:?} call with {operands} operands"
    );
}

#[test]
fn integer_ids_lower_to_the_distinct_integer_cross_entropy() {
    for ids in ["tensor<i32, [2]>", "tensor<u32, [2]>"] {
        let calls = collection_calls(&loss_function(ids, "ids"));
        assert_single_call(&calls, MirCollectionOp::TensorCruxEntropiaInteger, 2);
    }
}

#[test]
fn weighted_integer_ids_carry_the_weights_operand() {
    let source = "functio amittit(tf32[2, 3] logits, tensor<u32, [2]> ids, tf32[2] pondera) → f32 {
    redde logits.cross_entropy(ids, pondera)
}
incipit {}";
    let calls = collection_calls(source);
    assert_single_call(&calls, MirCollectionOp::TensorCruxEntropiaInteger, 3);
}

#[test]
fn dense_peer_keeps_the_dense_cross_entropy() {
    let source = "functio amittit(tf32[2, 3] logits, tf32[2, 3] targets) → f32 {
    redde logits.cross_entropy(targets)
}
incipit {}";
    let calls = collection_calls(source);
    assert_single_call(&calls, MirCollectionOp::TensorCruxEntropia, 2);
}
