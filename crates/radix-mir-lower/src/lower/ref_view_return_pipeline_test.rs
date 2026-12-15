#![cfg(feature = "private-tests")]
//! `ref` bounded-view ternary returns through the real MIR pipeline.
//!
//! The `ref-bounded-view-return-{en,la}` behavior cases return `flag ✓ a ✗ b`
//! from a function whose declared return type is a `ref` bounded view. MIR
//! signatures describe storage, and storage keeps an access-marked return's
//! payload, so the shared `si` result temp must store the payload too: the
//! ternary's HIR type keeps the `ref` marker, and an unpeeled temp made the
//! return operand fail validation with `invalid MIR: return type mismatch`.
//! These tests parse, analyze, and lower each corpus source for the clif
//! target — validation runs inside lowering — and check the returned operand
//! stores the declared payload, not a `ref` wrapper.

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;
use radix_types::TypeTable;
use std::collections::HashMap;

/// One behavior case lowered for the clif target: the validated MIR program,
/// the arena interpreting its semantic type IDs, and a function-ID →
/// source-name map built while the lowering interner is alive.
struct LoweredCase {
    program: MirProgram,
    types: TypeTable,
    names: HashMap<MirFunctionId, String>,
}

fn corpus_body(case: &str) -> &str {
    let (_, rest) = case
        .split_once("+++ faber\n")
        .expect("behavior case has a Faber source section");
    let end = rest.find("\n+++ ").unwrap_or(rest.len());
    &rest[..end]
}

/// Parse, analyze, and lower one behavior case for the clif target.
fn lower_case(case: &str, locale: &str) -> LoweredCase {
    let source = corpus_body(case);
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("load locale pack");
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
        .unwrap_or_else(|errors| panic!("ref bounded-view ternary return failed to lower: {errors:?}"));
    let types = lowered.validated.validation().types.as_table().clone();
    let mut names = HashMap::new();
    for function in lowered.validated.program().functions.iter() {
        if let Some(symbol) = function.name {
            names.insert(function.id, lowered.interner.resolve(symbol).to_owned());
        }
    }
    LoweredCase { program: lowered.validated.program().clone(), types, names }
}

/// The single `ref` bounded-view chooser each corpus case defines.
fn chooser<'a>(case: &'a LoweredCase, name: &str) -> &'a MirFunction {
    case.program
        .functions
        .iter()
        .find(|function| {
            case.names
                .get(&function.id)
                .is_some_and(|found| found == name)
        })
        .unwrap_or_else(|| panic!("no lowered function named {name}"))
}

/// Assert every value return in `function` stores the function's declared
/// payload return type in a temp, with no access-marker wrapper.
fn assert_returns_store_the_payload(case: &LoweredCase, function: &MirFunction) {
    let mut returns = 0;
    for block in &function.blocks {
        let MirTerminatorKind::Return(Some(MirOperand::Temp(temp))) = &block.terminator.kind else {
            continue;
        };
        returns += 1;
        let operand_ty = function
            .temps
            .iter()
            .find(|candidate| candidate.id == *temp)
            .expect("return operand temp is declared")
            .ty
            .semantic_id();
        let return_ty = function.return_ty.semantic_id();
        assert!(
            matches!(case.types.get(operand_ty), Type::BoundedArray { .. }),
            "ternary return operand must store the bounded payload, got {:?}",
            case.types.get(operand_ty)
        );
        assert!(
            case.types.equals(operand_ty, return_ty),
            "ternary return operand must equal the declared return payload"
        );
    }
    assert!(returns > 0, "chooser has no value return");
}

#[test]
fn english_ref_bounded_view_ternary_return_lowers_and_validates() {
    let case = lower_case(
        include_str!("../../../../corpus/behavior/ref-bounded-view-return-en/main.fab"),
        "en",
    );
    let choose = chooser(&case, "choose");
    assert_returns_store_the_payload(&case, choose);
}

#[test]
fn latin_ref_bounded_view_ternary_return_lowers_and_validates() {
    let case = lower_case(
        include_str!("../../../../corpus/behavior/ref-bounded-view-return-la/main.fab"),
        "la",
    );
    let elige = chooser(&case, "elige");
    assert_returns_store_the_payload(&case, elige);
}
