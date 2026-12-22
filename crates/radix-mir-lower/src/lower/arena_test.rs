//! Verify `MirFunction::is_arena` lowering for top-level functions and genus methods.

use super::*;
use radix_hir::LibraryRegistry;
use radix_lexer::Interner;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

fn lower_arena_source(source: &str, locale: &str) -> (MirProgram, Interner) {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed program");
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
        .unwrap_or_else(|errors| panic!("MIR lowering failed: {errors:?}"));
    (lowered.validated.program().clone(), lowered.interner)
}

#[test]
fn lowers_is_arena_for_functions_and_genus_methods() {
    let source = r#"
class Counter {
    let signed value
    fn arena_method() arena → signed {
        return self.value
    }
    fn plain_method() → signed {
        return self.value
    }
}

fn arena_top(signed x) arena → signed {
    return x
}

fn plain_top(signed x) → signed {
    return x
}
"#;
    let (program, interner) = lower_arena_source(source, "en");
    let flag_for = |wanted: &str| {
        program
            .functions
            .iter()
            .find(|func| func.name.is_some_and(|sym| interner.resolve(sym) == wanted))
            .unwrap_or_else(|| panic!("missing MIR function {wanted}"))
            .is_arena
    };
    assert!(flag_for("arena_top"));
    assert!(!flag_for("plain_top"));
    assert!(flag_for("arena_method"));
    assert!(!flag_for("plain_method"));
}
