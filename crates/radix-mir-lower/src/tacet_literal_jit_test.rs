//! End-to-end MIR lowering and Cranelift JIT execution coverage for `pass` (`tacet`)
//! as the unit value literal of type `void` (`vacuum`), including inline `⊥ pass`
//! recovery on failable `void` calls.

use crate::clif_jit_test::{ClifJitHost, clif_jit_symbols};
use crate::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, function_facts::analyze_function_facts,
};
use radix_target::Target;

#[test]
fn void_pass_literal_executes_inline_fault_recovery_and_conditionals_on_clif_jit() {
    let source = r#"
fn step_or_fail(bool fail, mut list<signed> log, signed tag) → void ⇥ string {
    if fail {
        throw "fault"
    }
    log.append(tag)
}

fn probe() → signed {
    mut list<signed> log ← empty
    let void unit ← pass
    step_or_fail(false, mut log, 10) ⊥ pass
    step_or_fail(true, mut log, 99) ⊥ pass
    when true then step_or_fail(false, mut log, 20) ⊥ pass else pass
    when false then step_or_fail(false, mut log, 88) ⊥ pass else pass
    return log[0] + log[1] + log.length()
}
"#;

    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load en pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed program");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().expect("analyzed HIR");

    let libraries = LibraryRegistry::default();
    let function_facts: FunctionFactTable = analyze_function_facts(hir, &analysis.types);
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
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default()).expect("lowered MIR");
    let validated = &lowered.validated;
    let probe = validated
        .program()
        .functions
        .iter()
        .find(|f| {
            f.name
                .is_some_and(|n| parsed.interner.resolve(n) == "probe")
        })
        .expect("probe function");

    let symbols = clif_jit_symbols();
    let image =
        radix_mir_clif::emit_jit_value(validated, &parsed.interner, &symbols, probe.id).expect("CLIF JIT compile");
    let mut cell = [0_i64; 2];
    let mut host = ClifJitHost::default();
    // SAFETY: `value_entry` takes a valid host arena pointer and a two-i64 result buffer.
    unsafe { (image.value_entry())((&raw mut host).cast(), cell.as_mut_ptr()) };
    assert_eq!(cell[0], 0, "probe must succeed without fault status");
    assert_eq!(cell[1], 32, "10 + 20 + length(2) == 32");
}
