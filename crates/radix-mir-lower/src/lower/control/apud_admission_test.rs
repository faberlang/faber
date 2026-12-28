//! MIR lowering and validation tests for `#177a` `at [...]` coordinate admission:
//! nonzero/stepped/reverse/unbounded/comma-head ranges, `ref` iteration sources
//! (list, tensor, matrix, scalar/tuple map), and unindexed iterables (set, string,
//! ascii, queue, stack, bounded list, enum) including `continue`.

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

fn lower_en(source: &str) {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale pack");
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
    assert!(!lowered.validated.program().functions.is_empty(), "expected lowered functions");
}

#[test]
fn lowers_admitted_range_ref_and_unindexed_apud_loops() {
    lower_en(
        r#"
enum Color { Red, Green, Blue }

fn range_cases() → signed {
    mut signed sum ← 0
    for range 5 ‥ 10 at [i] {
        sum ← sum + i
    }
    for range 2 … 10 step 3 at [i] let x {
        sum ← sum + i + x
    }
    for reverse 0 … 6 step 2 at [i] {
        sum ← sum + i
    }
    for ∞ step 2 at [i] {
        if i ≽ 6 { break }
        sum ← sum + i
    }
    for range 1 ‥ 3, range 10 ‥ 12 at [i, j] {
        sum ← sum + i + j
    }
    return sum
}

fn ref_cases(
    list<signed> xs,
    tensor<f32, [2, 3]> g,
    matrix<f32, [2, 2]> m,
    map<string, signed> ms,
    map<tuple<string, signed>, signed> mt
) → signed {
    mut signed sum ← 0
    for ref xs at [i] let idx {
        if i ≡ 1 { continue }
        sum ← sum + i + idx
    }
    for ref g at [r, c] let flat {
        sum ← sum + r + c + flat
    }
    for ref m at [r, c] let flat {
        sum ← sum + r + c + flat
    }
    for ref ms at [k] let key {
        if k ≡ key { sum ← sum + 1 }
    }
    for ref mt at [label, n] let key {
        if label ≡ key[0] { sum ← sum + n }
    }
    return sum
}

fn unindexed_cases(
    set<signed> s,
    string text,
    ascii a,
    queue<signed> q,
    stack<signed> st,
    list<signed, size 4> bounded
) → signed {
    mut signed sum ← 0
    for from s at [i] let x {
        if i ≡ 1 { continue }
        sum ← sum + i + x
    }
    for from text at [i] let ch {
        if i ≡ 1 { continue }
        sum ← sum + i
    }
    for from a at [i] let ch {
        sum ← sum + i
    }
    for from q at [i] let x {
        if i ≡ 1 { continue }
        sum ← sum + i + x
    }
    for from st at [i] let x {
        if i ≡ 1 { continue }
        sum ← sum + i + x
    }
    for from bounded at [i] let x {
        if i ≡ 1 { continue }
        sum ← sum + i + x
    }
    for from Color at [i] let c {
        sum ← sum + i
    }
    return sum
}
"#,
    );
}
