#![cfg(feature = "mir-clif")]

use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_semantic::analyzed_application::AnalyzedModuleApplicationView;

#[test]
fn corpus_route_signed_width_replies_execute() {
    use radix_hir::LibraryRegistry;
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{
        FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex,
        capability::FunctionProvenanceTable,
    };
    use radix_target::Target;

    let case = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../corpus/behavior/ad-serve/a-prelaunch-throw-in-a-launched-kernel-is-the-handlers-error/main.fab"
    ));
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    let neighbors = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../corpus/behavior/ad-serve/signed-width-reply-materialization/main.fab"
    ));
    let helpers = neighbors
        .split_once("# helper-begin\n")
        .unwrap()
        .1
        .split_once("\n# helper-end")
        .unwrap()
        .0;
    let source = format!("{source}\n{helpers}");
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("la")).expect("Latin locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&source, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "analysis: {:?}", analysis.diagnostics);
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
        .unwrap_or_else(|errors| panic!("corpus route failed MIR validation: {errors:?}"));
    let program = lowered.validated.program();
    let entry = radix_mir::MirNames::new(
        program,
        lowered.validated.validation().types.as_table(),
        &lowered.interner,
    )
    .explicit_entry_function()
    .map(|function| function.id);
    let lowerability = radix_mir_clif::capability::classify_clif_reachable(
        &lowered.validated,
        entry,
        &lowered.interner,
        None,
    );
    assert!(
        matches!(lowerability, radix_types::vocabulary::Lowerability::Capable),
        "corpus route must be CLIF-capable: {lowerability:?}"
    );
    radix_mir_clif::emit_object(&lowered.validated, &lowered.interner)
        .expect("corpus route emits a CLIF object");
    let names = radix_mir::MirNames::new(
        program,
        lowered.validated.validation().types.as_table(),
        &lowered.interner,
    );
    for (name, expected_int, expected_text) in [
        ("probatio_bene", Some(2), None),
        ("probatio_recupera", Some(-1), None),
        ("probatio_error", None, Some("praerequitur")),
        ("probatio_i8_min", Some(-128), None),
        ("probatio_i8_max", Some(127), None),
        ("probatio_i8_large", Some(-7), None),
        ("probatio_i8_small", Some(-7), None),
    ] {
        let function = program
            .functions
            .iter()
            .find(|f| names.function(f) == name)
            .expect(name);
        let image = radix_mir_clif::emit_jit_value(
            &lowered.validated,
            &lowered.interner,
            &faber_rt_clif::runtime_symbols(),
            function.id,
        )
        .expect("CLIF JIT");
        // The image uses the matching runtime's symbols and remains alive through the run;
        // text handles are read before the arena is released.
        unsafe {
            faber_rt_clif::with_run_arena(Vec::new(), |arena| {
                let mut cell = [0_i64; 2];
                assert_eq!((image.value_entry())(arena, cell.as_mut_ptr()), 0);
                if let Some(expected) = expected_int {
                    assert_eq!(cell[0], radix_mir_clif::abi::TAG_INT, "{name}");
                    assert_eq!(cell[1], expected, "{name}");
                }
                if let Some(expected) = expected_text {
                    assert_eq!(cell[0], radix_mir_clif::abi::TAG_TEXT, "{name}");
                    assert_eq!(
                        faber_rt_clif::text_string(cell[1] as *const u8),
                        expected,
                        "{name}"
                    );
                }
            })
        };
    }
}
