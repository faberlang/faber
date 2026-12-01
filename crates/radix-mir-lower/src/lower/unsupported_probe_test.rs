//! Probes for aggregate sources accepted by semantic analysis but refused in MIR.

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::AnalysisStamp;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

fn lower_source(source: &str) -> Result<(), Vec<MirError>> {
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
    lower_analyzed_unit(view, MirLoweringOptions::default()).map(|_| ())
}

#[test]
fn unsupported_probe_array_source() {
    let errors = lower_source("incipit { sit _ x ← 1 ∷ lista<numerus> }").unwrap_err();
    assert_eq!(
        errors[0].issue,
        "unsupported_mir_lowering_array_construction_from_non_array_source_before_aggregate_mir_lowering"
    );
}

macro_rules! aggregate_probe {
    ($name:ident, $source:expr, $issue:expr) => {
        #[test]
        fn $name() {
            let errors = lower_source($source).unwrap_err();
            assert_eq!(errors[0].issue, $issue);
        }
    };
}

aggregate_probe!(
    unsupported_probe_record,
    "incipit { sit _ x ← 1 ∷ ratio<g: numerus> }",
    "unsupported_mir_lowering_record_construction_without_object_entries_before_aggregate_mir_lowering"
);
aggregate_probe!(
    unsupported_probe_map,
    "incipit { sit _ x ← 1 ∷ tabula<textus, numerus> }",
    "unsupported_mir_lowering_map_construction_without_object_entries_before_aggregate_mir_lowering"
);
aggregate_probe!(
    unsupported_probe_vector,
    "incipit { sit _ x ← 1 ∷ vector<f32, magnitudo 4> }",
    "unsupported_mir_lowering_vector_construction_from_non_array_source_before_aggregate_mir_lowering"
);
aggregate_probe!(
    unsupported_probe_set,
    "incipit { sit _ x ← 1 ∷ copia<numerus> }",
    "unsupported_mir_lowering_set_construction_from_non_array_source_before_aggregate_mir_lowering"
);
aggregate_probe!(
    unsupported_probe_enum,
    "discretio Color { ruber } incipit { sit _ x ← 1 ∷ Color }",
    "unsupported_mir_lowering_enum_construction_from_non_variant_source_before_aggregate_mir_lowering"
);
aggregate_probe!(
    unsupported_probe_complex,
    "incipit { sit _ x ← 1 ∷ complexus<f32> }",
    "unsupported_mir_lowering_complex_construction_source_shape_unsupported_before_mir_lowering"
);
aggregate_probe!(
    unsupported_probe_struct,
    "genus Punctum { sit numerus g } incipit { sit _ x ← 1 ∷ Punctum }",
    "unsupported_mir_lowering_struct_construction_without_object_entries_before_aggregate_mir_lowering"
);

#[test]
fn unsupported_probe_enum_non_variant_call() {
    let source = "discretio Color { ruber } functio f() → numerus { redde 1 } incipit { sit _ x ← f() ∷ Color }";
    let errors = lower_source(source).unwrap_err();
    assert_eq!(
        errors[0].issue,
        "unsupported_mir_lowering_enum_construction_from_non_variant_call_before_aggregate_mir_lowering"
    );
}

#[test]
fn unsupported_probe_existing_list_value_is_identity() {
    lower_source("incipit { sit lista<numerus> xs ← [1, 2] sit _ ys ← xs ∷ lista<numerus> }")
        .unwrap_or_else(|errors| panic!("identity ascription failed: {errors:?}"));
}
