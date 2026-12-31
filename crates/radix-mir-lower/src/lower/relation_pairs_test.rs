//! Focused MIR lowering and CLIF JIT execution tests for relation `.pairs()` / `.paria()`.

use crate::lower::{
    AnalyzedModuleApplicationView, LoweredMirUnit, MirError, MirFunction, MirLoweringOptions, lower_analyzed_unit,
};
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, SemanticResult,
    capability::FunctionProvenanceTable,
};
use radix_target::Target;

fn find_fn<'a>(unit: &'a LoweredMirUnit<'static>, name: &str) -> &'a MirFunction {
    unit.validated
        .program()
        .functions
        .iter()
        .find(|func| {
            func.name
                .is_some_and(|sym| unit.interner.resolve(sym) == name)
        })
        .unwrap_or_else(|| panic!("MIR function `{name}` not found"))
}

fn try_lower_source_to_mir(
    source: &str,
    options: MirLoweringOptions,
) -> Result<LoweredMirUnit<'static>, Vec<MirError>> {
    try_lower_with_locale(source, "en", options)
}

fn lower_source_to_mir(source: &str) -> LoweredMirUnit<'static> {
    try_lower_with_locale(source, "en", MirLoweringOptions::default()).expect("MIR lowering")
}

fn lower_source_with_locale(source: &str, locale: &str) -> LoweredMirUnit<'static> {
    try_lower_with_locale(source, locale, MirLoweringOptions::default()).expect("MIR lowering")
}

fn try_lower_with_locale(
    source: &str,
    locale: &str,
    options: MirLoweringOptions,
) -> Result<LoweredMirUnit<'static>, Vec<MirError>> {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed program");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis: SemanticResult = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "semantic analysis failed: {:?}", analysis.diagnostics);
    let analysis_box = Box::leak(Box::new(analysis));
    let interner_box = Box::leak(Box::new(parsed.interner));
    let libraries = Box::leak(Box::new(LibraryRegistry::default()));
    let function_facts = Box::leak(Box::new(FunctionFactTable::default()));
    let resolved_uses = Box::leak(Box::new(ResolvedUseIndex::default()));
    let qualified_identities = Box::leak(Box::new(QualifiedIdentityTable::default()));
    let provenance = Box::leak(Box::new(FunctionProvenanceTable::default()));
    let display_tokens = Box::leak(Box::new(DisplayTokens::latin()));
    let view = AnalyzedModuleApplicationView {
        stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
        hir: analysis_box.hir.as_ref().expect("analyzed HIR"),
        types: &analysis_box.types,
        shape_obligations: &analysis_box.shape_obligations,
        kernel_requirements: &analysis_box.kernel_requirements,
        kernel_eligibility: &analysis_box.kernel_eligibility,
        tensor_edge_policies: &analysis_box.tensor_edge_policies,
        resolver: &analysis_box.resolver,
        annotation_contracts: &analysis_box.annotation_contracts,
        libraries,
        function_facts,
        resolved_uses,
        qualified_identities,
        package_import_identities: None,
        provenance,
        radix_lanes: &analysis_box.radix_lanes,
        gpu_builtins: &analysis_box.gpu_builtins,
        cli_program: None,
        display_tokens,
        interner: interner_box,
    };
    lower_analyzed_unit(view, options)
}

#[test]
fn relation_pairs_all_64_match_scalar_oracle_on_clif_jit() {
    let source = r#"
space Left { axis unsigned i ∈ 0 ‥ 3 }
space Right { axis unsigned j ∈ 0 ‥ 2 }
space Rel = Left ↔ Right

fn bit_at(signed value, signed shift) → bool {
    mut signed rem ← value
    for range 0 ‥ shift {
        rem ← rem / 2
    }
    return (rem % 2) ≡ 1
}

fn demo() → signed {
    # Verify all 64 canonical 3x2 relations (including empty=0, asymmetric=38, full=63).
    for range 0 ‥ 64 let k {
        let point<Rel> r ← Rel[k]
        let _ ps ← r.pairs()

        # Build independent scalar oracle in canonical right-fastest order.
        mut signed expected_len ← 0
        mut signed expected_sum ← 0
        mut list<signed> expected_k ← []
        for range 0 ‥ 3 let i {
            for range 0 ‥ 2 let j {
                let signed pair_ord ← i * 2 + j
                if bit_at(k, 5 - pair_ord) {
                    expected_len ← expected_len + 1
                    expected_sum ← expected_sum + pair_ord
                    expected_k.append(pair_ord)
                }
            }
        }

        if ps.length() ≢ expected_len { return 100 + k }
        if r.pairs().length() ≢ expected_len { return 200 + k }

        # Indexing & membership match exact order and each true pair appears once.
        for range 0 ‥ expected_len let pos {
            let _ p ← ps[pos]
            let signed actual_ord ← p.left.ordinal() * 2 + p.right.ordinal()
            if actual_ord ≢ expected_k[pos] { return 300 + k }
            if ¬(p ∈ ps) { return 400 + k }
            if ¬ps.contains(p) { return 500 + k }
        }

        # Iteration visits each true pair once in canonical right-fastest order.
        mut signed iter_idx ← 0
        mut signed iter_sum ← 0
        for from r.pairs() let p {
            let signed actual_ord ← p.left.ordinal() * 2 + p.right.ordinal()
            if actual_ord ≢ expected_k[iter_idx] { return 700 + k }
            iter_sum ← iter_sum + actual_ord
            iter_idx ← iter_idx + 1
        }
        if iter_idx ≢ expected_len { return 800 + k }
        if iter_sum ≢ expected_sum { return 900 + k }

        # Carried reduction over r.pairs() matches scalar oracle sum.
        let signed red_sum ← reduce from r.pairs() carry 0 as acc let p ∴ acc + p.left.ordinal() * 2 + p.right.ordinal()
        if red_sum ≢ expected_sum { return 1000 + k }
    }

    # Explicit spot check for asymmetric relation 38 = 100110_2: {(0,0), (1,1), (2,0)}.
    mut point<Rel> r_snap ← Rel[38]
    let _ snap ← r_snap.pairs()
    r_snap ← Rel[0]
    if snap.length() ≢ 3 { return 2001 }
    if r_snap.pairs().length() ≢ 0 { return 2002 }
    if snap[0].left.i ≢ 0 or snap[0].right.j ≢ 0 { return 2003 }
    if snap[1].left.i ≢ 1 or snap[1].right.j ≢ 1 { return 2004 }
    if snap[2].left.i ≢ 2 or snap[2].right.j ≢ 0 { return 2005 }
    if Rel[0].pairs().length() ≢ 0 { return 2006 }
    if Rel[63].pairs().length() ≢ 6 { return 2007 }
    return 0
}
"#;
    let lowered = lower_source_to_mir(source);
    let demo = find_fn(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn relation_pairs_empty_diagonal_asymmetric_filtered_and_wide_on_clif_jit() {
    let source = r#"
space Empty { axis unsigned e ∈ 0 ‥ 0 }
space Tag { axis unsigned code ∈ 0 ‥ 3 }
space Big { axis size x ∈ 0 ‥ 5000 }
space HugeMap = Big → Tag
space LeftEmpty = Empty ↔ HugeMap
space RightEmpty = HugeMap ↔ Empty
space EmptyBoth = Empty ↔ Empty

space Node { axis unsigned id ∈ [0, 2, 5] }
space SelfRel = Node ↔ Node

space Base { axis unsigned i ∈ 0 ‥ 4 }
space Filtered = Base { without i ≡ 1 }
space FilteredSelf = Filtered ↔ Filtered
space InlineFilteredSelf = Base { without i ≡ 1 } ↔ Base { without i ≡ 1 }

space Worker {
    axis unsigned team ∈ exclusive 4
    axis unsigned slot ∈ exclusive 8
}
space WorkerRel = Worker ↔ Worker

fn pow2(unsigned n) → inf {
    mut inf acc ← 1
    for range 0 ‥ n {
        acc ← acc * 2
    }
    return acc
}

fn demo() → signed {
    # Empty endpoints yield empty pair domains without scanning unmaterializable opposites.
    if LeftEmpty[0].pairs().length() ≢ 0 { return 1 }
    if RightEmpty[0].pairs().length() ≢ 0 { return 2 }
    if EmptyBoth[0].pairs().length() ≢ 0 { return 3 }

    # Present zero (Node[0], Node[0]) at ordinal 256 vs absent empty relation at ordinal 0.
    let _ zero_pairs ← SelfRel[256].pairs()
    if zero_pairs.length() ≢ 1 { return 4 }
    if zero_pairs[0].left.id ≢ 0 or zero_pairs[0].right.id ≢ 0 { return 5 }
    if SelfRel[0].pairs().length() ≢ 0 { return 6 }

    # Diagonal 3x3 self-relation: {(0,0), (1,1), (2,2)} = 2^8 + 2^4 + 2^0 = 273.
    let _ diag ← SelfRel[273].pairs()
    if diag.length() ≢ 3 { return 7 }
    for range 0 ‥ 3 let d {
        if diag[d].left.ordinal() ≢ d { return 10 + d }
        if diag[d].right.ordinal() ≢ d { return 20 + d }
        if diag[d].left.id ≢ Node[d].id { return 30 + d }
        if diag[d].right.id ≢ Node[d].id { return 40 + d }
    }

    # Asymmetric self-relation keeps distinct left and right projections despite shared axis `id`.
    let _ asym ← SelfRel[128 + 16].pairs() # (0,1) weight 128, (1,1) weight 16
    if asym.length() ≢ 2 { return 50 }
    if asym[0].left.ordinal() ≢ 0 or asym[0].right.ordinal() ≢ 1 { return 51 }
    if asym[0].left.id ≢ 0 or asym[0].right.id ≢ 2 { return 52 }
    if asym[1].left.ordinal() ≢ 1 or asym[1].right.ordinal() ≢ 1 { return 53 }
    let _ rev_edge ← SelfRel[32].pairs() # (1,0) weight 32
    if rev_edge.length() ≢ 1 { return 54 }
    if rev_edge[0].left.ordinal() ≢ 1 or rev_edge[0].right.ordinal() ≢ 0 { return 55 }
    if rev_edge[0] ∈ asym { return 56 }
    if ¬(asym[0] ∈ asym) { return 57 }

    # Filtered endpoints (named and inline): ordinal & positional round trips through holes.
    # Filtered admitted coordinates are [0, 2, 3] (i=1 excluded).
    # Pick pairs (0, 2) [k=2, w=64], (1, 0) [k=3, w=32], (2, 1) [k=7, w=2].
    let _ fp ← FilteredSelf[98].pairs()
    let _ ip ← InlineFilteredSelf[98].pairs()
    if fp.length() ≢ 3 or ip.length() ≢ 3 { return 60 }
    let list<signed> exp_l ← [0, 1, 2]
    let list<signed> exp_r ← [2, 0, 1]
    let list<signed> exp_li ← [0, 2, 3]
    let list<signed> exp_ri ← [3, 0, 2]
    for range 0 ‥ 3 let p {
        let _ pair ← fp[p]
        let _ ipair ← ip[p]
        if pair.left.ordinal() ≢ exp_l[p] { return 70 + p }
        if pair.right.ordinal() ≢ exp_r[p] { return 80 + p }
        if Filtered.ordinal(pair.left) ≢ exp_l[p] { return 90 + p }
        if Filtered.ordinal(pair.right) ≢ exp_r[p] { return 100 + p }
        if pair.left.i ≢ exp_li[p] or pair.right.i ≢ exp_ri[p] { return 110 + p }
        if Filtered.indices(pair.left)[0] ≢ exp_li[p] { return 120 + p }
        if Filtered.indices(pair.right)[0] ≢ exp_ri[p] { return 130 + p }
        if ipair.left.i ≢ exp_li[p] or ipair.right.i ≢ exp_ri[p] { return 140 + p }
    }

    # Wide 32x32 relation (2^1024 possible relations, 1024 pair grid): walks bits, not 2^1024.
    let _ single_hi ← WorkerRel[1].pairs()
    if single_hi.length() ≢ 1 { return 150 }
    if single_hi[0].left.ordinal() ≢ 31 or single_hi[0].right.ordinal() ≢ 31 { return 151 }
    let _ two_ends ← WorkerRel[pow2(1023) + 1].pairs()
    if two_ends.length() ≢ 2 { return 152 }
    if two_ends[0].left.ordinal() ≢ 0 or two_ends[0].right.ordinal() ≢ 0 { return 153 }
    if two_ends[1].left.ordinal() ≢ 31 or two_ends[1].right.ordinal() ≢ 31 { return 154 }
    return 0
}
"#;
    let lowered = lower_source_to_mir(source);
    let demo = find_fn(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn relation_paria_latin_executes_on_clif_jit() {
    let source = r#"
spatium Sinistra { axis insignatus i ∈ 0 ‥ 3 }
spatium Dextra { axis insignatus j ∈ 0 ‥ 2 }
spatium Rel = Sinistra ↔ Dextra

functio demo() → signatus {
    sit punctum<Rel> r ← Rel[38]
    sit _ ps ← r.paria()
    si ps.longitudo() ≢ 3 { redde 1 }
    si ps[0].left.i ≢ 0 aut ps[0].right.j ≢ 0 { redde 2 }
    si ps[1].left.i ≢ 1 aut ps[1].right.j ≢ 1 { redde 3 }
    si ps[2].left.i ≢ 2 aut ps[2].right.j ≢ 0 { redde 4 }
    redde 0
}
"#;
    let lowered = lower_source_with_locale(source, "la");
    let demo = find_fn(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn relation_pairs_refuses_unaffordable_scan_and_device_lowering() {
    let wide_grid = r#"
space WideA { axis unsigned i ∈ 0 ‥ 100 }
space WideB { axis unsigned j ∈ 0 ‥ 100 }
space WideRel = WideA ↔ WideB

fn demo() → signed {
    return WideRel[1].pairs().length()
}
"#;
    let err = try_lower_source_to_mir(wide_grid, crate::lower::MirLoweringOptions::default())
        .expect_err("10000-pair grid scan must be refused before execution");
    assert!(
        err.iter()
            .any(|e| e.issue == "relation_pairs_scan_budget" && e.message.contains("10000")),
        "expected relation_pairs_scan_budget for 10000 pairs, got: {err:?}"
    );

    let dense_filtered = r#"
space HugeBase { axis unsigned i ∈ 0 ‥ 5000 }
space SmallFiltered = HugeBase { with i ≺ 2 }
space Tag { axis unsigned j ∈ 0 ‥ 2 }
space FilteredRel = SmallFiltered ↔ Tag

fn demo() → signed {
    return FilteredRel[1].pairs().length()
}
"#;
    let err = try_lower_source_to_mir(dense_filtered, crate::lower::MirLoweringOptions::default())
        .expect_err("filtered endpoint exceeding dense scan limit must be refused before execution");
    assert!(
        err.iter()
            .any(|e| e.issue == "relation_pairs_scan_budget" && e.message.contains("5000")),
        "expected relation_pairs_scan_budget for 5000 dense capacity, got: {err:?}"
    );

    let device = r#"
space Left { axis unsigned i ∈ 0 ‥ 3 }
space Right { axis unsigned j ∈ 0 ‥ 2 }
space Rel = Left ↔ Right
kernel k(point<Rel> r) → u64 {
    return r.pairs().length()
}
"#;
    let options = crate::lower::MirLoweringOptions {
        kernel_lowering: crate::lower::KernelLowering::Device,
        ..crate::lower::MirLoweringOptions::default()
    };
    let err = try_lower_source_to_mir(device, options).expect_err("device relation pairs must be refused");
    assert!(
        err.iter()
            .any(|e| e.message.contains("device relation pairs") && e.issue.ends_with("_not_yet")),
        "expected MirError::not_yet for device relation pairs, got: {err:?}"
    );

    // All six HIR source emitters refuse r.pairs() explicitly via space_loop_gate.
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en locale pack");
    let source = r#"
space Left { axis unsigned i ∈ 0 ‥ 3 }
space Right { axis unsigned j ∈ 0 ‥ 2 }
space Rel = Left ↔ Right
fn demo(point<Rel> r) → signed {
    return r.pairs().length()
}
"#;
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(parsed.program.as_ref().expect("program"), &config, &mut parsed.interner);
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().expect("HIR");
    for target in [
        Target::HirRust,
        Target::HirC,
        Target::HirGo,
        Target::HirPython,
        Target::HirSwift,
        Target::HirTypeScript,
    ] {
        let err = radix_codegen_shared::reject_space_loop(hir, &analysis.types, target)
            .expect_err("source target must refuse relation pairs");
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == "function_space_target_unsupported_not_yet"),
            "{target}: expected function_space_target_unsupported_not_yet, got {err:?}"
        );
    }
}
