#![cfg(feature = "private-tests")]
use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;
use std::collections::HashMap;

fn corpus_body(case: &str) -> &str {
    let (_, rest) = case
        .split_once("+++ faber\n")
        .expect("reference case has a Faber source section");
    let end = rest.find("\n+++ ").unwrap_or(rest.len());
    &rest[..end]
}

/// One reference case lowered for the clif target: the MIR program plus a
/// function-ID → source-name map built while the lowering interner is alive.
pub(super) struct LoweredCase {
    pub(super) program: MirProgram,
    pub(super) names: HashMap<MirFunctionId, String>,
    /// Lowering-owned interner: resolves diagnostic template symbols on MIR.
    pub(super) interner: radix_lexer::Interner,
}

/// Parse, analyze, and lower one reference case for the clif target.
pub(super) fn lower_case(case: &str) -> LoweredCase {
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
        .unwrap_or_else(|errors| panic!("failable copy case failed to lower: {errors:?}"));
    let mut names = HashMap::new();
    for function in lowered.validated.program().functions.iter() {
        if let Some(symbol) = function.name {
            names.insert(function.id, lowered.interner.resolve(symbol).to_owned());
        }
    }
    LoweredCase { program: lowered.validated.program().clone(), names, interner: lowered.interner }
}

/// One lowered function by its source name.
pub(super) fn function_named<'a>(case: &'a LoweredCase, name: &str) -> &'a MirFunction {
    case.program
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|_| case.names.get(&function.id).is_some_and(|n| n == name))
        })
        .unwrap_or_else(|| panic!("missing lowered function {name}"))
}

#[test]
fn empty_error_channel_call_uses_infallible_mir_signature() {
    let case = lower_case(
        "+++ faber\ntype Empty = never\n\
        fn value() → signed ⇥ Empty { return 42 }\n\
        fn caller() → signed { return value() }\n",
    );
    let value = function_named(&case, "value");
    let caller = function_named(&case, "caller");
    assert_eq!(value.error_ty, None);
    assert_eq!(caller.error_ty, None);
    assert!(
        caller
            .blocks
            .iter()
            .flat_map(|b| &b.statements)
            .any(|s| matches!(&s.kind, MirStatementKind::Call { .. }))
    );
    assert!(
        !caller
            .blocks
            .iter()
            .any(|b| matches!(b.terminator.kind, MirTerminatorKind::TryCall { .. }))
    );
}
