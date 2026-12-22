//! Conversion syntax supplies the built-in family metadata to MIR without spelling its name.

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};

#[test]
fn unspelled_conversion_fault_metadata_reaches_mir() {
    let source = "functio g(textus s) → signatus {\n    fac { redde s ↦ signatus } cape err { redde 0 }\n}\n";
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("la")).unwrap();
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let program = parsed.program.as_ref().unwrap();
    let mut config = PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let family_name = parsed.interner.lookup("ConversioFault").unwrap();
    let family = radix_semantic::builtins::faults::def_id(
        &analysis.resolver,
        &parsed.interner,
        radix_semantic::builtins::faults::FaultFamilyKind::Conversio,
    )
    .unwrap();
    assert_eq!(analysis.resolver.lookup_type(family_name), Some(family));
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().unwrap(),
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
        .unwrap_or_else(|errors| panic!("MIR lowering failed: {errors:?}"));
    let metadata = lowered.validated.validation();
    assert!(metadata.conversion_faults.contains(&family));
    let variants = metadata
        .enum_variants
        .get(&family)
        .expect("conversion family in MIR");
    assert_eq!(variants.len(), 2);
    for (variant, expected) in variants.iter().zip(["Failed", "OutOfRange"]) {
        let symbol = parsed.interner.lookup(expected).unwrap();
        assert_eq!(analysis.resolver.variant_child(family, symbol), Some(*variant));
        let fields = metadata
            .variant_fields
            .get(variant)
            .expect("variant payload fields");
        for name in ["from", "to"] {
            let name = lowered.interner.lookup(name).unwrap();
            let ty = fields.get(&name).expect("site label field");
            assert!(matches!(
                metadata.types.get(ty.semantic_id()),
                Type::Primitive(Primitive::String)
            ));
        }
        assert_eq!(fields.len(), 2);
    }
}
