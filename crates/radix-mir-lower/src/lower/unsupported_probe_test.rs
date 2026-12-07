//! Probes for aggregate sources refused by semantic analysis or MIR lowering.

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::AnalysisStamp;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

/// Lower one source, panicking when analysis refuses it.
fn lower_source(source: &str) -> Result<(), Vec<String>> {
    match probe_source(source) {
        ProbeOutcome::Lowered => Ok(()),
        ProbeOutcome::Lowering(errors) => Err(errors),
        ProbeOutcome::Semantic(errors) => panic!("semantic analysis failed: {errors:?}"),
    }
}

fn assert_semantic_aggregate_refusal(source: &str) {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("la")).expect("load Latin locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
    let errors: Vec<_> = analysis
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .collect();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(radix_semantic::semantic_spec(errors[0].kind).code, "SEM011");
    assert_eq!(errors[0].issue(), Some("verte_source_not_constructor"));
}

macro_rules! aggregate_probe {
    ($name:ident, $source:expr) => {
        #[test]
        fn $name() {
            assert_semantic_aggregate_refusal($source);
        }
    };
}

/// A non-constructor source ascribed to a ledger is refused, never left
/// silent for MIR. The ledger gate owns ledger ascriptions and replaces the
/// shape guard's narrower diagnostic for that span, so the named refusal is
/// `ledger_operation_not_implemented` (SEM010, E0938).
#[test]
fn unsupported_probe_list_source_to_ledger_refuses() {
    let source = "incipit { sit lista<numerus> xs ← [1] sit _ x ← xs ∷ tabulae<textus, numerus> }";
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("la")).expect("load Latin locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
    let errors: Vec<_> = analysis
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .collect();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(radix_semantic::semantic_spec(errors[0].kind).code, "SEM010");
    assert_eq!(
        errors[0].diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::LedgerOperationNotImplemented)
    );
}

/// An error-typed source stays silent for the aggregate shape guard: the
/// analysis keeps exactly the source's own diagnostics and no SEM011.
#[test]
fn unsupported_probe_error_source_stays_silent() {
    let source = "genus Punctum { sit numerus g } incipit { sit Punctum p ← Punctum { g = 1 } sit _ x ← p.nihil ∷ lista<numerus> }";
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("la")).expect("load Latin locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
    assert!(!analysis.success());
    let codes: Vec<_> = analysis
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| radix_semantic::semantic_spec(d.kind).code)
        .collect();
    assert!(!codes.iter().any(|code| *code == "SEM011"), "{codes:?}");
}

aggregate_probe!(unsupported_probe_array_source, "incipit { sit _ x ← 1 ∷ lista<numerus> }");
aggregate_probe!(unsupported_probe_record, "incipit { sit _ x ← 1 ∷ ratio<g: numerus> }");
aggregate_probe!(unsupported_probe_map, "incipit { sit _ x ← 1 ∷ tabula<textus, numerus> }");
aggregate_probe!(unsupported_probe_vector, "incipit { sit _ x ← 1 ∷ vector<f32, magnitudo 4> }");
aggregate_probe!(unsupported_probe_set, "incipit { sit _ x ← 1 ∷ copia<numerus> }");
aggregate_probe!(
    unsupported_probe_enum,
    "discretio Color { ruber } incipit { sit _ x ← 1 ∷ Color }"
);
aggregate_probe!(unsupported_probe_complex, "incipit { sit _ x ← 1 ∷ complexus<f32> }");
aggregate_probe!(
    unsupported_probe_struct,
    "genus Punctum { sit numerus g } incipit { sit _ x ← 1 ∷ Punctum }"
);
aggregate_probe!(
    unsupported_probe_call_to_list,
    "functio f() → numerus { redde 1 } incipit { sit _ x ← f() ∷ lista<numerus> }"
);
aggregate_probe!(
    unsupported_probe_call_to_record,
    "functio f() → numerus { redde 1 } incipit { sit _ x ← f() ∷ ratio<g: numerus> }"
);
aggregate_probe!(
    unsupported_probe_call_to_complex,
    "functio f() → f32 { redde 1.0 } incipit { sit _ x ← f() ∷ complexus<f32> }"
);
aggregate_probe!(
    unsupported_probe_text_to_list,
    "incipit { sit _ x ← \"quinque\" ∷ lista<numerus> }"
);
aggregate_probe!(
    unsupported_probe_variant_call_to_non_enum_target,
    "discretio Color { ruber } incipit { sit _ x ← finge Color.ruber {} ∷ ratio<g: numerus> }"
);
aggregate_probe!(
    unsupported_probe_param_source_to_list,
    "functio f<T>(T x) → lista<numerus> { redde x ∷ lista<numerus> }"
);

/// A nested ascription carrying object entries gets no blanket exemption:
/// pointed at a foreign genus, the entries check refuses by name (SEM010)
/// instead of staying silent for MIR.
#[test]
fn unsupported_probe_nested_constructor_to_other_target() {
    let source = "genus Punctum { sit numerus g } genus Altera { sit textus t } incipit { sit _ x ← ({ g = 1 } ∷ Punctum) ∷ Altera }";
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("la")).expect("load Latin locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
    let errors: Vec<_> = analysis
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .collect();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(radix_semantic::semantic_spec(errors[0].kind).code, "SEM010");
    assert_eq!(
        errors[0].diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::ExpressionTypeMismatch)
    );
}

#[test]
fn unsupported_probe_existing_list_value_is_identity() {
    lower_source("incipit { sit lista<numerus> xs ← [1, 2] sit _ ys ← xs ∷ lista<numerus> }")
        .unwrap_or_else(|errors| panic!("identity ascription failed: {errors:?}"));
}

#[test]
fn unsupported_probe_array_literal_accepts() {
    lower_source("incipit { sit _ x ← [1, 2] ∷ lista<numerus> }")
        .unwrap_or_else(|errors| panic!("array literal ascription failed: {errors:?}"));
}

#[test]
fn unsupported_probe_array_literal_to_map_keeps_cross_kind_law() {
    // An array-family source ascribed to a map is owned by the
    // array_ascription_to_map law (SEM016), not the aggregate shape guard.
    let source = "incipit { sit _ x ← [1] ∷ tabula<textus, numerus> }";
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("la")).expect("load Latin locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
    let errors: Vec<_> = analysis
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .collect();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(radix_semantic::semantic_spec(errors[0].kind).code, "SEM016");
    assert_eq!(
        errors[0].diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::ArrayAscriptionToMap)
    );
}

#[test]
fn unsupported_probe_json_object_accepts_for_map() {
    lower_source("incipit { sit _ m ← { \"k\": 1 } ∷ tabula<textus, numerus> }")
        .unwrap_or_else(|errors| panic!("json object ascription failed: {errors:?}"));
}

#[test]
fn unsupported_probe_generic_call_refines_list_target() {
    lower_source("functio mk<T>(T v) → lista<T> { redde [v] } incipit { sit _ x ← mk(1) ∷ lista<numerus> }")
        .unwrap_or_else(|errors| panic!("generic refinement failed: {errors:?}"));
}

#[test]
fn unsupported_probe_variant_call_to_own_enum_accepts() {
    lower_source("discretio Color { ruber } incipit { sit _ x ← finge Color.ruber {} ∷ Color }")
        .unwrap_or_else(|errors| panic!("variant construction failed: {errors:?}"));
}

#[test]
fn unsupported_probe_narrowed_variant_ascribes_to_parent_enum() {
    lower_source(
        "genus Detalia { varia textus corpus } \
         discretio Porta { DetaliaPorta { Detalia detalia }, TextusPorta { textus textus } } \
         functio proba(Porta p) → Porta { adfirma p est DetaliaPorta redde p ∷ Porta }",
    )
    .unwrap_or_else(|errors| panic!("narrowed variant ascription failed: {errors:?}"));
}

#[test]
fn unsupported_probe_wrong_target_variant_call_is_refused() {
    // A variant call to a non-matching nominal target is refused during the
    // source check (expected-target mismatch), never left silent for MIR.
    let source =
        "discretio Color { ruber } genus Altera { sit numerus g } incipit { sit _ x ← finge Color.ruber {} ∷ Altera }";
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("la")).expect("load Latin locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
    assert!(!analysis.success(), "wrong-target variant call must refuse");
}

/// The semantic guard leaves `ignotum` sources silent by design, so an
/// `ignotum` value ascribed to each aggregate target is a checked source that
/// still reaches that target's MIR refusal. This proves the nine lower_verte
/// sites are reachable, not internal, and the inventory records them that way.
#[test]
fn unsupported_probe_ignotum_sources_reach_aggregate_lowering() {
    for (target, source, issue) in [
        (
            "record",
            "incipit { sit ignotum raw ← 1 sit _ x ← raw ∷ ratio<g: numerus> }",
            "unsupported_mir_lowering_record_construction_without_object_entries_before_aggregate_mir_lowering",
        ),
        (
            "map",
            "incipit { sit ignotum raw ← 1 sit _ x ← raw ∷ tabula<textus, numerus> }",
            "unsupported_mir_lowering_map_construction_without_object_entries_before_aggregate_mir_lowering",
        ),
        (
            "array",
            "incipit { sit ignotum raw ← 1 sit _ x ← raw ∷ lista<numerus> }",
            "unsupported_mir_lowering_array_construction_from_non_array_source_before_aggregate_mir_lowering",
        ),
        (
            "vector",
            "incipit { sit ignotum raw ← 1 sit _ x ← raw ∷ vector<f32, magnitudo 4> }",
            "unsupported_mir_lowering_vector_construction_from_non_array_source_before_aggregate_mir_lowering",
        ),
        (
            "set",
            "incipit { sit ignotum raw ← 1 sit _ x ← raw ∷ copia<numerus> }",
            "unsupported_mir_lowering_set_construction_from_non_array_source_before_aggregate_mir_lowering",
        ),
        (
            "enum source",
            "discretio Color { ruber } incipit { sit ignotum raw ← 1 sit _ x ← raw ∷ Color }",
            "unsupported_mir_lowering_enum_construction_from_non_variant_source_before_aggregate_mir_lowering",
        ),
        (
            "enum call",
            "discretio Color { ruber } functio f() → ignotum { redde 1 } incipit { sit _ x ← f() ∷ Color }",
            "unsupported_mir_lowering_enum_construction_from_non_variant_call_before_aggregate_mir_lowering",
        ),
        (
            "complex",
            "incipit { sit ignotum raw ← 1 sit _ x ← raw ∷ complexus<f32> }",
            "unsupported_mir_lowering_complex_construction_source_shape_unsupported_before_mir_lowering",
        ),
        (
            "struct",
            "genus Punctum { sit numerus g } incipit { sit ignotum raw ← 1 sit _ x ← raw ∷ Punctum }",
            "unsupported_mir_lowering_struct_construction_without_object_entries_before_aggregate_mir_lowering",
        ),
    ] {
        let Err(errors) = lower_source(source) else {
            panic!("{target}: expected a MIR refusal");
        };
        assert_eq!(errors.len(), 1, "{target}: {errors:?}");
        assert_eq!(errors[0], issue, "{target}");
    }
}

/// Outcome of lowering one checked source, used to classify a refusal site.
#[derive(Debug)]
enum ProbeOutcome {
    Lowered,
    /// Semantic analysis refused it; each entry is `code:issue`.
    Semantic(Vec<String>),
    /// Semantic analysis accepted and MIR lowering refused it; each entry is its issue id.
    Lowering(Vec<String>),
}

fn probe_source(source: &str) -> ProbeOutcome {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("la")).expect("load Latin locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed source");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    if !analysis.success() {
        return ProbeOutcome::Semantic(
            analysis
                .diagnostics
                .iter()
                .filter(|diagnostic| diagnostic.is_error())
                .map(|diagnostic| {
                    format!(
                        "{}:{}",
                        radix_semantic::semantic_spec(diagnostic.kind).code,
                        diagnostic.issue().unwrap_or("<none>")
                    )
                })
                .collect(),
        );
    }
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
    match lower_analyzed_unit(view, MirLoweringOptions::default()) {
        Ok(_) => ProbeOutcome::Lowered,
        Err(errors) => ProbeOutcome::Lowering(errors.into_iter().map(|error| error.issue).collect()),
    }
}

/// A JSON object literal ascribed to a map lowers; the map branch's
/// non-object refusal is therefore never reached from a parsed root literal.
#[test]
fn unsupported_probe_json_object_to_map_lowers() {
    assert!(matches!(
        probe_source("incipit { sit _ m ← { \"k\": 1 } ∷ tabula<textus, numerus> }"),
        ProbeOutcome::Lowered
    ));
}

/// A JSON object literal declared as `json` lowers through the document branch.
#[test]
fn unsupported_probe_json_object_to_document_lowers() {
    assert!(matches!(
        probe_source("incipit { sit json j ← { \"k\": 1 } }"),
        ProbeOutcome::Lowered
    ));
}

/// An object literal ascribed to a list is refused by the aggregate shape guard
/// before MIR lowering, so the array branch's non-array refusal stays internal.
#[test]
fn unsupported_probe_json_object_to_list_refuses_in_semantics() {
    let outcome = probe_source("incipit { sit _ x ← { \"k\": 1 } ∷ lista<numerus> }");
    let ProbeOutcome::Semantic(errors) = outcome else {
        panic!("expected a semantic refusal, got {outcome:?}");
    };
    assert_eq!(errors, vec!["SEM011:verte_source_not_constructor".to_owned()]);
}

/// An object literal ascribed to `textus` lowers, so the fallback refusal for
/// a JSON literal without an aggregate target type is never reached here.
#[test]
fn unsupported_probe_json_object_to_text_lowers() {
    assert!(matches!(
        probe_source("incipit { sit _ x ← { \"k\": 1 } ∷ textus }"),
        ProbeOutcome::Lowered
    ));
}

/// Non-aggregate and wrapper targets give a JSON object literal no unhandled
/// type: an alias and `numerus` lower, `valor` is refused by the valor
/// ascription law (SEM010), and a collection is refused by the aggregate shape
/// guard (SEM011). The fallback refusal therefore stays internal.
#[test]
fn unsupported_probe_json_object_other_targets() {
    assert!(matches!(
        probe_source("typus Doc = json incipit { sit Doc d ← { \"k\": 1 } }"),
        ProbeOutcome::Lowered
    ));
    assert!(matches!(
        probe_source("incipit { sit _ x ← { \"k\": 1 } ∷ numerus }"),
        ProbeOutcome::Lowered
    ));
    let ProbeOutcome::Semantic(valor) = probe_source("incipit { sit valor v ← { \"k\": 1 } }") else {
        panic!("valor target must refuse in semantics");
    };
    assert!(!valor.is_empty(), "{valor:?}");
    let ProbeOutcome::Semantic(collection) = probe_source("incipit { sit _ x ← { \"k\": 1 } ∷ copia<textus> }")
    else {
        panic!("set target must refuse in semantics");
    };
    assert_eq!(collection, vec!["SEM011:verte_source_not_constructor".to_owned()]);
}

/// Bare payload variants are refused before lowering, but constructors and
/// unit variants still pass the complete checked-source lowering pipeline.
#[test]
fn payload_variant_paths() {
    let declaration = "discretio Porta { PortaNumerus { numerus numerus }, sine } ";
    let outcome = probe_source(&format!("{declaration} incipit {{ sit _ x ← Porta.PortaNumerus }}"));
    let ProbeOutcome::Semantic(errors) = outcome else {
        panic!("expected a semantic refusal, got {outcome:?}");
    };
    assert_eq!(errors, vec!["SEM011:payload_variant_requires_constructor".to_owned()]);
    assert_eq!(
        lower_source(&format!(
            "{declaration} incipit {{ sit _ x ← finge Porta.PortaNumerus {{ numerus = 1 }} }}"
        )),
        Ok(())
    );
    assert_eq!(
        lower_source(&format!("{declaration} incipit {{ sit _ x ← PortaNumerus(1) }}")),
        Ok(())
    );
    assert_eq!(
        lower_source(&format!("{declaration} incipit {{ sit _ x ← Porta.sine }}")),
        Ok(())
    );
}

/// This particular expression is refused by analysis (SEM001).
#[test]
fn unsupported_probe_empty_discretio_refuses_in_semantics() {
    let outcome = probe_source("discretio Vana {} incipit { sit Vana v ← Vana }");
    let ProbeOutcome::Semantic(errors) = outcome else {
        panic!("expected a semantic refusal, got {outcome:?}");
    };
    assert_eq!(errors, vec!["SEM001:<none>".to_owned()]);
}

/// An empty declaration is accepted, and a zero-initialized binding reaches
/// the empty-enum MIR refusal even though the grammar calls for a variant.
#[test]
fn unsupported_probe_empty_discretio_reaches_zero_lowering() {
    let outcome = probe_source("discretio Vana {} incipit { varia Vana v }");
    let ProbeOutcome::Lowering(errors) = outcome else {
        panic!("expected a MIR refusal, got {outcome:?}");
    };
    assert_eq!(
        errors,
        vec![
            "unsupported_mir_lowering_enum_type_zero_init_before_mir_lowering_completed_enum_has_no_variants"
                .to_owned()
        ]
    );
}

#[test]
fn map_fields_record_lowers_through_real_pipeline() {
    let source = "functio copia(ratio<nomen: textus, aetas: numerus> r) → ratio<nomen: textus, aetas: numerus> { redde mapa ex r sit x { redde x } }";
    assert_eq!(lower_source(source), Ok(()));
}

#[test]
fn map_fields_class_lowers_with_static_field_excluded() {
    let source =
        "genus P { sit numerus a fixum numerus k = 3 } functio copia(P p) → P { redde mapa ex p sit x { redde x } }";
    assert_eq!(lower_source(source), Ok(()));
}

#[test]
fn map_fields_rebuilds_from_captured_locals() {
    let source = "functio copia(ratio<a: numerus, b: numerus> r) → ratio<a: numerus, b: numerus> { redde mapa ex r sit x { redde x } }";
    super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner(
        source,
        "la",
        false,
        true,
        |mir, interner| {
            let function = mir
                .program()
                .functions
                .iter()
                .find(|f| f.name.is_some_and(|n| interner.resolve(n) == "copia"))
                .unwrap();
            let fields = function
                .blocks
                .iter()
                .flat_map(|b| &b.statements)
                .find_map(|s| match &s.kind {
                    MirStatementKind::Construct { aggregate, .. } if aggregate.kind == MirAggregateKind::Record => {
                        match &aggregate.fields {
                            MirAggregateFields::Named(fields) => Some(fields),
                            _ => None,
                        }
                    }
                    _ => None,
                })
                .expect("rebuilt record");
            assert_eq!(fields.len(), 2);
            let mut locals = Vec::new();
            for field in fields {
                let MirOperand::Place(place) = &field.value else {
                    panic!("expected captured local")
                };
                assert!(place.projections.is_empty());
                let radix_mir::MirPlaceBase::Local(local) = place.base else {
                    panic!("expected local")
                };
                assert!(
                    function
                        .locals
                        .iter()
                        .any(|decl| decl.id == local && decl.mutable && decl.name.is_none())
                );
                assert!(function.blocks.iter().flat_map(|b| &b.statements).any(
                    |s| matches!(&s.kind, MirStatementKind::Assign { place: destination, .. } if *destination == *place)
                ));
                locals.push(local);
            }
            assert_ne!(locals[0], locals[1]);
        },
    );
}

#[test]
fn map_fields_source_once_corpus_lowers() {
    let case = include_str!("../../../../corpus/behavior/map-fields/source-once/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout")
        .unwrap()
        .0;
    super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner(
        source,
        "en",
        false,
        true,
        |mir, interner| {
            let functions = &mir.program().functions;
            let source_fn = functions
                .iter()
                .find(|f| f.name.is_some_and(|n| interner.resolve(n) == "source"))
                .unwrap();
            let transform = functions
                .iter()
                .find(|f| f.name.is_some_and(|n| interner.resolve(n) == "transform"))
                .unwrap();
            let calls = transform
                .blocks
                .iter()
                .flat_map(|b| &b.statements)
                .filter(|s| match &s.kind {
                    MirStatementKind::Call { callee: MirCallee::Definition { source, .. }, .. } => {
                        Some(*source) == source_fn.source
                    }
                    MirStatementKind::Call { callee: MirCallee::Function(id), .. } => *id == source_fn.id,
                    _ => false,
                })
                .count();
            assert_eq!(calls, 1, "the mapped source is evaluated once");
        },
    );
}

#[test]
fn map_fields_lockstep_conversion_and_name_lower_through_pipeline() {
    let case = include_str!("../../../../corpus/behavior/map-fields/lockstep-name/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout")
        .unwrap()
        .0;
    super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner(
        source,
        "en",
        false,
        true,
        |mir, interner| {
            let f = mir
                .program()
                .functions
                .iter()
                .find(|f| f.name.is_some_and(|n| interner.resolve(n) == "names"))
                .unwrap();
            let statements: Vec<_> = f.blocks.iter().flat_map(|b| &b.statements).collect();
            assert!(statements.iter().any(|s| matches!(&s.kind, MirStatementKind::Construct { aggregate, .. } if aggregate.kind == MirAggregateKind::Record)));
            for label in ["a", "b"] {
                assert!(statements.iter().any(|s| matches!(&s.kind, MirStatementKind::Assign { value: radix_mir::MirValue { kind: radix_mir::MirValueKind::Operand(MirOperand::Constant(radix_mir::MirConstant::String(name))), .. }, .. } if interner.resolve(*name) == label)), "missing {label}");
            }
        },
    );
}

#[test]
fn map_fields_new_corpus_cases_lower_through_pipeline() {
    for case in [
        include_str!("../../../../corpus/behavior/map/conversion/main.fab"),
        include_str!("../../../../corpus/behavior/map-fields/default-pass-through/main.fab"),
        include_str!("../../../../corpus/behavior/map-fields/carried-squared-norm/main.fab"),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stdout")
            .unwrap()
            .0;
        super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner(source, "en", false, true, |_, _| {});
    }
}

#[test]
fn map_fields_class_corpus_constructs_class_and_conversion_record() {
    for (case, locale) in [
        (include_str!("../../../../corpus/behavior/map-fields/class-en/main.fab"), "en"),
        (include_str!("../../../../corpus/behavior/map-fields/class-la/main.fab"), "la"),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stdout")
            .unwrap()
            .0;
        super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner(
            source,
            locale,
            false,
            true,
            |mir, interner| {
                for (name, is_record) in [
                    (if locale == "en" { "copy" } else { "copia" }, false),
                    (if locale == "en" { "convert" } else { "converte" }, true),
                ] {
                    let function = mir
                        .program()
                        .functions
                        .iter()
                        .find(|f| f.name.is_some_and(|n| interner.resolve(n) == name))
                        .unwrap();
                    assert!(function.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(&s.kind, MirStatementKind::Construct { aggregate, .. } if matches!(aggregate.kind, MirAggregateKind::Record) == is_record)), "{name}");
                }
            },
        );
    }
}

#[test]
fn recursive_generic_map_corpus_lowers() {
    let case = include_str!("../../../../corpus/behavior/map-fields/recursive-sgd/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout")
        .unwrap()
        .0;
    super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner(source, "en", true, true, |_, _| {});
}
