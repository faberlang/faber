//! Regression coverage for return operand types emitted from distinct HIR spellings.

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::AnalysisStamp;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

fn corpus_body(case: &str) -> &str {
    case.split_once("+++ faber\n")
        .map(|(_, body)| body)
        .expect("behavior case has a Faber source section")
}

fn lower_source(source: &str, expected: &[&str]) -> Result<(), Vec<MirError>> {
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
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default())?;
    for name in expected {
        let function = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function| {
                function
                    .name
                    .is_some_and(|symbol| lowered.interner.resolve(symbol) == *name)
            })
            .unwrap_or_else(|| panic!("missing lowered function {name}"));
        assert!(
            function
                .blocks
                .iter()
                .any(|block| matches!(block.terminator.kind, MirTerminatorKind::Return(Some(_)))),
            "{name} has no value return"
        );
    }
    Ok(())
}

#[test]
fn ref_return_from_reference_parameters_validates() {
    let source = include_str!(
        "../../../../corpus/behavior/const-share-into-var/reference-result-alias-free-function-two-reference-params-over-fresh-locals-is-accepted/main.fab"
    );
    lower_source(corpus_body(source), &["pick", "f"])
        .unwrap_or_else(|errors| panic!("reference return MIR failed: {errors:?}"));
}

#[test]
fn pinned_unknown_message_access_validates_as_a_return() {
    let source = include_str!(
        "../../../../corpus/behavior/fieldless-type-access/pinned-exception-message-on-unknown-is-accepted/main.fab"
    );
    lower_source(corpus_body(source), &["f"])
        .unwrap_or_else(|errors| panic!("pinned unknown message MIR failed: {errors:?}"));
}

#[test]
fn other_pinned_field_access_exceptions_still_validate() {
    for source in [
        include_str!(
            "../../../../corpus/behavior/fieldless-type-access/pinned-exception-nuntius-on-textus-is-accepted/main.fab"
        ),
        include_str!(
            "../../../../corpus/behavior/fieldless-type-access/pinned-exception-map-dot-key-lookup-is-accepted/main.fab"
        ),
    ] {
        lower_source(corpus_body(source), &["f"])
            .unwrap_or_else(|errors| panic!("pinned field access MIR failed: {errors:?}"));
    }
}

#[test]
fn named_type_trailing_defaults_validate_at_returns() {
    let source = include_str!(
        "../../../../corpus/behavior/named-type-defaults/zero-argument-named-types-apply-trailing-defaults/main.fab"
    );
    lower_source(corpus_body(source), &["use_alias", "make_box", "make_maybe", "use_contract"])
        .unwrap_or_else(|errors| panic!("defaulted named type MIR failed: {errors:?}"));
}

#[test]
fn stored_failable_async_future_validates_at_return() {
    let source = include_str!(
        "../../../../corpus/behavior/typecheck/accepts-stored-failable-async-future-without-immediate-alternate-exit/main.fab"
    );
    lower_source(corpus_body(source), &["store"])
        .unwrap_or_else(|errors| panic!("async future return MIR failed: {errors:?}"));
}

#[test]
fn return_shapes_with_callers_validate() {
    let reference = include_str!(
        "../../../../corpus/behavior/const-share-into-var/reference-result-alias-free-function-two-reference-params-over-fresh-locals-is-accepted/main.fab"
    );
    let reference = corpus_body(reference).replace("incipit {\n}", "incipit {\n    adfirma f() ≡ 1\n}");
    lower_source(&reference, &["pick", "f"])
        .unwrap_or_else(|errors| panic!("reference return with caller MIR failed: {errors:?}"));

    let defaults = include_str!(
        "../../../../corpus/behavior/named-type-defaults/zero-argument-named-types-apply-trailing-defaults/main.fab"
    );
    let defaults = format!(
        "{}\nincipit {{\n    adfirma make_box().value ≡ \"salve\"\n}}\n",
        corpus_body(defaults)
    );
    lower_source(&defaults, &["use_alias", "make_box", "make_maybe", "use_contract"])
        .unwrap_or_else(|errors| panic!("defaulted returns with callers MIR failed: {errors:?}"));
}

#[test]
fn nested_default_alias_return_validates() {
    let source = r#"
typus Words<T = textus> = lista<T>
functio use_words(Words value) → lista<textus> {
    redde value
}
functio make_words(lista<textus> value) → Words {
    redde value
}
typus Counts<T = numerus> = tabula<textus, T>
functio make_counts(tabula<textus, numerus> value) → Counts {
    redde value
}
incipit {}
"#;
    lower_source(source, &["use_words", "make_words", "make_counts"])
        .unwrap_or_else(|errors| panic!("nested default alias return MIR failed: {errors:?}"));
}
