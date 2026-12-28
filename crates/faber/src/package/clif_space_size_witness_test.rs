//! Execute runtime space size witnesses through the real host tensor bridge.

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex,
    capability::FunctionProvenanceTable,
};
use radix_target::Target;

#[test]
fn space_size_witness_image_matches_literal_generic_calls() {
    let case = include_str!("../../../../corpus/behavior/space-size-witness-image/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .expect("Faber section")
        .1
        .split_once("\n+++ text stdout")
        .expect("stdout section")
        .0;
    run_source(source);
}

#[test]
fn space_size_nonspace_widened_arithmetic() {
    run_source(
        r#"
fn runtime() → unsigned { return 2 }
main {
    let unsigned n ← runtime()
    let size N ← n * n
    assert N ≡ 4
}
"#,
    );
}

#[test]
fn space_size_nonspace_unsigned_high_bit() {
    run_source(
        r#"
fn runtime() → unsigned { return 9223372036854775808 }
main {
    let size N ← runtime()
    assert N ≡ 9223372036854775808
}
"#,
    );
}

fn run_source(source: &str) {
    let pack =
        LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().expect("program"),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "analysis: {:?}", analysis.diagnostics);
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().expect("HIR"),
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
        qualified_identities: &identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display_tokens,
        interner: &parsed.interner,
    };
    let lowered = radix_mir_lower::lower::lower_analyzed_unit(view, Default::default())
        .expect("MIR lowering");
    let validated = &lowered.validated;
    let interner = &lowered.interner;
    let mut symbols = faber_rt_clif::runtime_symbols();
    symbols.extend(bridge_symbols());
    let route = radix_mir_clif::capability::DeviceRoute::default();
    let image = radix_mir_clif::emit_jit_with_device(validated, interner, &symbols, &route)
        .expect("space size witness CLIF JIT");
    install_host_tensors_with_record_specs(
        validated,
        interner,
        Vec::new(),
        PathBuf::from("space-size-witness-image"),
        FailureRendering {
            mode: radix::services::DiagnosticMode::Normal,
            pack: None,
        },
    );
    // SAFETY: the emitted entry and registered tensor bridge remain live during the call.
    let status = unsafe { faber_rt_clif::run_program(Vec::new(), image.incipit()) };
    BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
    assert_eq!(status, 0, "space size witness program failed");
}
