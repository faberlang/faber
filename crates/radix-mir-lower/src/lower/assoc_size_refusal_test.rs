#![cfg(feature = "private-tests")]
use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

#[test]
fn assoc_size_projection_explicit_missing_evidence_refused() {
    assert_missing_evidence_refused(
        r#"
importa ex "./lib" sit { Forma, Item }
functio consume<magnitudo D>(signatus x) → signatus { redde D }
functio forward<T implet Forma>(T x) → signatus { redde consume<magnitudo T.N>(1) }
functio call(Item value) → signatus { redde forward(value) }
"#,
    );
}

#[test]
fn assoc_size_projection_read_missing_evidence_refused() {
    assert_missing_evidence_refused(
        r#"
importa ex "./lib" sit { Forma, Item }
functio forward<T implet Forma>(T x) → signatus { redde magnitudo T.N }
functio call(Item value) → signatus { redde forward(value) }
"#,
    );
}

fn assert_missing_evidence_refused(source: &str) {
    use radix_semantic::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceNominalExport, InterfaceNominalKind, InterfaceNominalType,
        InterfaceStructExport, InterfaceTypeSnapshot,
    };
    use radix_semantic::passes::visibility_annotation::VisibilityTier;
    use std::collections::BTreeMap;

    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("la")).unwrap();
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Forma".into(),
        kind: FileExportKind::Interface(InterfaceNominalExport {
            name: "Forma".into(),
            params: vec![],
            methods: vec![],
            variants: vec![],
            shared_fields: vec![],
            radix_contract: None,
        }),
    });
    interface
        .assoc_size_requirements
        .insert("Forma".into(), vec!["N".into()]);
    // The imported conformance is known, but its associated-size supplies are unavailable.
    interface.insert(FileExport {
        name: "Item".into(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            name: "Item".into(),
            is_json: false,
            implements: vec![InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
                kind: InterfaceNominalKind::Interface,
                name: "Forma".into(),
                identity: None,
                kind_guessed: false,
            })],
            params: vec![],
            fields: vec![],
            methods: vec![],
            annotation_contract: None,
        }),
    });
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    config.namespace_exports = BTreeMap::from([(
        "./lib".into(),
        BTreeMap::from([
            ("Forma".into(), VisibilityTier::Public),
            ("Item".into(), VisibilityTier::Public),
        ]),
    )]);
    config.file_interfaces.insert("./lib".into(), interface);
    let analysis = radix_semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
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
    let errors = match lower_analyzed_unit(view, MirLoweringOptions::default()) {
        Err(errors) => errors,
        Ok(_) => panic!("missing checked evidence must not produce an instance"),
    };
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "invalid_mir_associated_size_projection_has_no_checked_witness"),
        "{errors:?}"
    );
}
