//! Focused MIR lowering and CLIF JIT execution tests for relation fibers
//! (`left_fiber`/`fibra_sinistra`, `right_fiber`/`fibra_dextra`) and bounded
//! finite-mapping inverse images (`f.right_fiber(b)`/`f.fibra_dextra(b)`).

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
fn relation_fibers_all_64_match_filtered_loops_and_double_counting_on_clif_jit() {
    let source = r#"
space Left { axis unsigned i ∈ 0 ‥ 3 }
space Right { axis unsigned j ∈ 0 ‥ 2 }
space Rel = Left ↔ Right

fn demo() → signed {
    for range 0 ‥ 64 let k {
        let point<Rel> r ← Rel[k]
        mut signed left_sum ← 0
        mut signed right_sum ← 0

        for range 0 ‥ 3 let i {
            let point<Left> a ← Left[i]
            let list<point<Right>> lf ← r.left_fiber(a)
            mut list<signed> expected ← []
            for from Right let b {
                if r(a, b) {
                    expected.append(b.ordinal())
                }
            }
            if lf.length() ≢ expected.length() { return 100 + k }
            for range 0 ‥ expected.length() let pos {
                if lf[pos].ordinal() ≢ expected[pos] { return 200 + k }
            }
            left_sum ← left_sum + lf.length()
        }

        for range 0 ‥ 2 let j {
            let point<Right> b ← Right[j]
            let list<point<Left>> rf ← r.right_fiber(b)
            mut list<signed> expected ← []
            for from Left let a {
                if r(a, b) {
                    expected.append(a.ordinal())
                }
            }
            if rf.length() ≢ expected.length() { return 300 + k }
            for range 0 ‥ expected.length() let pos {
                if rf[pos].ordinal() ≢ expected[pos] { return 400 + k }
            }
            right_sum ← right_sum + rf.length()
        }

        let signed pair_count ← r.pairs().length()
        if left_sum ≢ pair_count { return 500 + k }
        if right_sum ≢ pair_count { return 600 + k }
    }

    # Explicit asymmetric spot check for r = 38 = 100110_2: {(0,0), (1,1), (2,0)}.
    mut point<Rel> snap_rel ← Rel[38]
    let list<point<Right>> lf0 ← snap_rel.left_fiber(Left[0])
    let list<point<Left>> rf0 ← snap_rel.right_fiber(Right[0])
    let list<point<Left>> rf1 ← snap_rel.right_fiber(Right[1])
    snap_rel ← Rel[0]
    if lf0.length() ≢ 1 or lf0[0].j ≢ 0 { return 701 }
    if rf0.length() ≢ 2 or rf0[0].i ≢ 0 or rf0[1].i ≢ 2 { return 702 }
    if rf1.length() ≢ 1 or rf1[0].i ≢ 1 { return 703 }
    if snap_rel.left_fiber(Left[0]).length() ≢ 0 { return 704 }
    if snap_rel.right_fiber(Right[0]).length() ≢ 0 { return 705 }
    return 0
}
"#;
    let lowered = lower_source_to_mir(source);
    let demo = find_fn(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn mapping_inverse_images_cover_zero_one_many_closures_and_fiber_sum_on_clif_jit() {
    let source = r#"
space Input { axis unsigned i ∈ 0 ‥ 4 }
space Output { axis unsigned j ∈ 0 ‥ 3 }
space OneOut { axis unsigned j ∈ 0 ‥ 1 }
space F = Input → Output
space ConstMap = Input → OneOut

space Flagged {
    axis bool flag ∈ [false, true]
    axis unsigned k ∈ 0 ‥ 2
}
space Out4 { axis unsigned v ∈ 0 ‥ 4 }
space BranchMap = Flagged → Out4
space IdMap = Out4 → Out4

fn demo() → signed {
    # f(0)=0, f(1)=2, f(2)=0, f(3)=0 -> base-3 digits [0,2,0,0] = 2 * 9 = 18.
    mut point<F> f ← F[18]
    let list<point<Input>> p0 ← f.right_fiber(Output[0])
    let list<point<Input>> p1 ← f.right_fiber(Output[1])
    let list<point<Input>> p2 ← f.right_fiber(Output[2])

    # Snapshot identity: rebinding f does not affect captured preimages.
    f ← F[0]
    if p1.length() ≢ 0 { return 1 } # zero preimages
    if p2.length() ≢ 1 or p2[0].i ≢ 1 { return 2 } # one preimage
    if p0.length() ≢ 3 { return 3 } # multiple preimages (including leading zero!)
    if p0[0].i ≢ 0 or p0[1].i ≢ 2 or p0[2].i ≢ 3 { return 4 }
    if p0.length() + p1.length() + p2.length() ≢ 4 { return 5 }

    # Zero-ordinal mapping has all inputs in Output[0]'s fiber and none elsewhere.
    if f.right_fiber(Output[0]).length() ≢ 4 { return 6 }
    if f.right_fiber(Output[1]).length() ≢ 0 { return 7 }
    if f.right_fiber(Output[2]).length() ≢ 0 { return 8 }

    # Singleton codomain (outputs == 1): every input maps to OneOut[0].
    let list<point<Input>> all_one ← ConstMap[0].right_fiber(OneOut[0])
    if all_one.length() ≢ 4 { return 9 }
    for range 0 ‥ 4 let i {
        if all_one[i].ordinal() ≢ i { return 10 + i }
    }

    # Closure-backed mappings: constant, identity, and bool-branch closures.
    let point<BranchMap> const_fn ← fn (point<Flagged> x) ∴ Out4[3]
    if const_fn.right_fiber(Out4[0]).length() ≢ 0 { return 20 }
    if const_fn.right_fiber(Out4[3]).length() ≢ 4 { return 21 }

    let point<BranchMap> branch_fn ← fn (point<Flagged> x) ∴ when x.flag then Out4[2] else Out4[0]
    let list<point<Flagged>> b0 ← branch_fn.right_fiber(Out4[0])
    let list<point<Flagged>> b1 ← branch_fn.right_fiber(Out4[1])
    let list<point<Flagged>> b2 ← branch_fn.right_fiber(Out4[2])
    if b1.length() ≢ 0 { return 22 }
    if b0.length() ≢ 2 or b0[0].ordinal() ≢ 0 or b0[1].ordinal() ≢ 1 { return 23 }
    if b2.length() ≢ 2 or b2[0].ordinal() ≢ 2 or b2[1].ordinal() ≢ 3 { return 24 }
    if b0.length() + b1.length() + b2.length() + branch_fn.right_fiber(Out4[3]).length() ≢ 4 { return 25 }

    let point<IdMap> id_fn ← fn (point<Out4> x) ∴ x
    mut signed id_sum ← 0
    for range 0 ‥ 4 let v {
        let list<point<Out4>> pre ← id_fn.right_fiber(Out4[v])
        if pre.length() ≢ 1 or pre[0].v ≢ v { return 30 + v }
        id_sum ← id_sum + pre.length()
    }
    if id_sum ≢ 4 { return 39 }
    return 0
}
"#;
    let lowered = lower_source_to_mir(source);
    let demo = find_fn(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn fiber_subdomain_witnesses_holes_parent_indices_empty_wide_and_latin_on_clif_jit() {
    let source = r#"
space Empty { axis unsigned e ∈ 0 ‥ 0 }
space Tag { axis unsigned code ∈ 0 ‥ 2 }
space LeftEmpty = Empty ↔ Tag
space RightEmpty = Tag ↔ Empty
space EmptyMap = Empty → Tag

space Base { axis unsigned i ∈ 0 ‥ 5 }
space Sub = Base { without i ≡ 1 or i ≡ 3 }       # admitted: [0, 2, 4] -> local ordinals [0, 1, 2]
space SubSub = Sub { without i ≡ 0 }                # admitted: [2, 4] -> local ordinals [0, 1], Sub ordinals [1, 2]
space RelSub = Sub ↔ Tag
space MapSub = Sub → Tag

space Node { axis unsigned id ∈ [0, 2, 5] }
space NodeRel = Node ↔ Node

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
    # Empty opposite endpoints yield empty fibers after validating the fixed key.
    if LeftEmpty[0].right_fiber(Tag[0]).length() ≢ 0 { return 1 }
    if RightEmpty[0].left_fiber(Tag[0]).length() ≢ 0 { return 2 }
    if EmptyMap[0].right_fiber(Tag[0]).length() ≢ 0 { return 3 }

    # Empty fixed endpoint lowers cleanly without hitting checked_sub underflow.
    for from Empty let e {
        if LeftEmpty[0].left_fiber(e).length() ≢ 0 { return 91 }
        if RightEmpty[0].right_fiber(e).length() ≢ 0 { return 92 }
    }

    # Valid zero association vs absent relation on sparse coordinate values [0, 2, 5].
    let list<point<Node>> zlf ← NodeRel[256].left_fiber(Node[0])
    let list<point<Node>> zrf ← NodeRel[256].right_fiber(Node[0])
    if zlf.length() ≢ 1 or zlf[0].id ≢ 0 { return 4 }
    if zrf.length() ≢ 1 or zrf[0].id ≢ 0 { return 5 }
    if NodeRel[0].left_fiber(Node[0]).length() ≢ 0 { return 6 }

    # Subdomain witness key k has local ordinal 0 in SubSub, but coordinate i=2 (ordinal 1 in Sub, index 2 in Base).
    # Relation pairs: (Sub[1], Tag[0]) [k=2, w=8] and (Sub[2], Tag[0]) [k=4, w=2] -> ord = 10.
    let point<RelSub> r ← RelSub[10]
    let point<SubSub> k ← SubSub[0]
    if k.i ≢ 2 or k.ordinal() ≢ 0 { return 10 }
    if Sub.ordinal(k) ≢ 1 or Base.indices(k)[0] ≢ 2 { return 11 }
    let list<point<Tag>> lf_k ← r.left_fiber(k)
    if lf_k.length() ≢ 1 or lf_k[0].code ≢ 0 { return 12 }
    if r.left_fiber(Sub[0]).length() ≢ 0 { return 13 }

    # Returned members preserve holes, parent indices, and local compact ordinals.
    let list<point<Sub>> rf0 ← r.right_fiber(Tag[0])
    if rf0.length() ≢ 2 { return 14 }
    if rf0[0].i ≢ 2 or rf0[0].ordinal() ≢ 1 or Base.indices(rf0[0])[0] ≢ 2 { return 15 }
    if rf0[1].i ≢ 4 or rf0[1].ordinal() ≢ 2 or Base.indices(rf0[1])[0] ≢ 4 { return 16 }

    # Mapping inverse image over a filtered domain preserves holes and parent indices.
    # m: Sub -> Tag with m(Sub[0])=1, m(Sub[1])=0, m(Sub[2])=0 -> 1*4 + 0*2 + 0*1 = 4.
    let list<point<Sub>> mrf ← MapSub[4].right_fiber(Tag[0])
    if mrf.length() ≢ 2 { return 17 }
    if mrf[0].i ≢ 2 or mrf[0].ordinal() ≢ 1 or Base.indices(mrf[0])[0] ≢ 2 { return 18 }
    if mrf[1].i ≢ 4 or mrf[1].ordinal() ≢ 2 or Base.indices(mrf[1])[0] ≢ 4 { return 19 }

    # Wide 32x32 relation fibers avoid 64-bit shift overflow and 2^1024 enumeration.
    let point<WorkerRel> wr ← WorkerRel[pow2(1023) + 1]
    let list<point<Worker>> wlf0 ← wr.left_fiber(Worker[0])
    let list<point<Worker>> wrf31 ← wr.right_fiber(Worker[31])
    if wlf0.length() ≢ 1 or wlf0[0].ordinal() ≢ 0 { return 20 }
    if wrf31.length() ≢ 1 or wrf31[0].ordinal() ≢ 31 { return 21 }
    if wr.left_fiber(Worker[1]).length() ≢ 0 { return 22 }
    return 0
}
"#;
    let lowered = lower_source_to_mir(source);
    let demo = find_fn(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());

    // Latin spellings execute end-to-end on CLIF JIT.
    let la_source = r#"
spatium Sinistra { axis insignatus i ∈ 0 ‥ 3 }
spatium Dextra { axis insignatus j ∈ 0 ‥ 2 }
spatium Rel = Sinistra ↔ Dextra
spatium Tab = Sinistra → Dextra

functio demo() → signatus {
    sit punctum<Rel> r ← Rel[38]
    sit _ lf ← r.fibra_sinistra(Sinistra[0])
    sit _ rf ← r.fibra_dextra(Dextra[0])
    sit _ mf ← Tab[4].fibra_dextra(Dextra[0])
    si lf.longitudo() ≢ 1 aut lf[0].j ≢ 0 { redde 1 }
    si rf.longitudo() ≢ 2 aut rf[0].i ≢ 0 aut rf[1].i ≢ 2 { redde 2 }
    si mf.longitudo() ≢ 2 { redde 3 }
    redde 0
}
"#;
    let la_lowered = lower_source_with_locale(la_source, "la");
    let la_demo = find_fn(&la_lowered, "demo");
    let la_stdout =
        crate::clif_jit_test::run_clif_jit_function(&la_lowered.validated, &la_lowered.interner, la_demo.id);
    assert!(la_stdout.is_empty());
}

#[test]
fn fibers_refuse_over_budget_device_and_source_emitters() {
    let wide_rel = r#"
space WideA { axis unsigned i ∈ 0 ‥ 5000 }
space SmallB { axis unsigned j ∈ 0 ‥ 2 }
space WideRel = WideA ↔ SmallB
fn demo(point<WideRel> r, point<SmallB> b) → signed {
    return r.right_fiber(b).length()
}
"#;
    let err = try_lower_source_to_mir(wide_rel, MirLoweringOptions::default())
        .expect_err("5000x2 right_fiber must be refused by pair-count budget");
    assert!(
        err.iter()
            .any(|e| e.issue == "relation_fiber_scan_budget" && e.message.contains("10000")),
        "expected relation_fiber_scan_budget for 10000 pair positions, got: {err:?}"
    );

    let dense_filtered_rel = r#"
space HugeBase { axis unsigned i ∈ 0 ‥ 5000 }
space SmallFiltered = HugeBase { with i ≺ 2 }
space Tag { axis unsigned j ∈ 0 ‥ 2 }
space FilteredRel = SmallFiltered ↔ Tag
fn demo(point<FilteredRel> r, point<Tag> b) → signed {
    return r.right_fiber(b).length()
}
"#;
    let err = try_lower_source_to_mir(dense_filtered_rel, MirLoweringOptions::default())
        .expect_err("filtered endpoint exceeding dense scan limit must be refused");
    assert!(
        err.iter()
            .any(|e| e.issue == "relation_fiber_scan_budget" && e.message.contains("5000")),
        "expected relation_fiber_scan_budget for 5000 dense capacity, got: {err:?}"
    );

    let wide_map = r#"
space WideA { axis unsigned i ∈ 0 ‥ 5000 }
space SmallB { axis unsigned j ∈ 0 ‥ 2 }
space WideMap = WideA → SmallB
fn demo(point<WideMap> f, point<SmallB> b) → signed {
    return f.right_fiber(b).length()
}
"#;
    let err = try_lower_source_to_mir(wide_map, MirLoweringOptions::default())
        .expect_err("5000-position mapping inverse image scan must be refused");
    assert!(
        err.iter()
            .any(|e| e.issue == "relation_fiber_scan_budget" && e.message.contains("5000")),
        "expected relation_fiber_scan_budget for 5000 positions, got: {err:?}"
    );

    // Large fixed endpoint with small opposite still exceeds the pair-count budget
    // before `mapping_pow2_runtime` can build a 10000-bit exponent.
    let wide_fixed_left = r#"
space WideA { axis unsigned i ∈ 0 ‥ 5000 }
space SmallB { axis unsigned j ∈ 0 ‥ 2 }
space WideRel = WideA ↔ SmallB
fn demo(point<WideRel> r, point<WideA> a) → signed {
    return r.left_fiber(a).length()
}
"#;
    let err = try_lower_source_to_mir(wide_fixed_left, MirLoweringOptions::default())
        .expect_err("5000x2 left_fiber must be refused before pow2 exponentiation");
    assert!(
        err.iter()
            .any(|e| e.issue == "relation_fiber_scan_budget" && e.message.contains("10000")),
        "expected relation_fiber_scan_budget for 10000 pair positions, got: {err:?}"
    );

    // Nonempty mapping domain with empty codomain refuses before emitting div/mod by 0.
    let empty_codomain_map = r#"
space NonEmpty { axis unsigned i ∈ 0 ‥ 2 }
space EmptyOut { axis unsigned j ∈ 0 ‥ 0 }
space VoidMap = NonEmpty → EmptyOut
fn demo(point<VoidMap> f, point<EmptyOut> b) → signed {
    return f.right_fiber(b).length()
}
"#;
    let err = try_lower_source_to_mir(empty_codomain_map, MirLoweringOptions::default())
        .expect_err("mapping inverse image over empty codomain must be refused");
    assert!(
        err.iter().any(|e| e
            .message
            .contains("inverse image of empty mapping codomain")
            && e.issue.ends_with("_not_yet")),
        "expected MirError::not_yet for empty mapping codomain, got: {err:?}"
    );

    let device_rel = r#"
space Left { axis unsigned i ∈ 0 ‥ 3 }
space Right { axis unsigned j ∈ 0 ‥ 2 }
space Rel = Left ↔ Right
kernel k(point<Rel> r, point<Left> a) → u64 {
    return r.left_fiber(a).length()
}
"#;
    let dev_opts =
        MirLoweringOptions { kernel_lowering: crate::lower::KernelLowering::Device, ..MirLoweringOptions::default() };
    let err = try_lower_source_to_mir(device_rel, dev_opts).expect_err("device relation fiber must be refused");
    assert!(
        err.iter()
            .any(|e| e.message.contains("device relation fiber") && e.issue.ends_with("_not_yet")),
        "expected MirError::not_yet for device relation fiber, got: {err:?}"
    );

    let device_map = r#"
space Left { axis unsigned i ∈ 0 ‥ 3 }
space Right { axis unsigned j ∈ 0 ‥ 2 }
space Map = Left → Right
kernel k(point<Map> f, point<Right> b) → u64 {
    return f.right_fiber(b).length()
}
"#;
    let dev_opts =
        MirLoweringOptions { kernel_lowering: crate::lower::KernelLowering::Device, ..MirLoweringOptions::default() };
    let err = try_lower_source_to_mir(device_map, dev_opts).expect_err("device mapping inverse image must be refused");
    assert!(
        err.iter()
            .any(|e| e.message.contains("device mapping inverse image") && e.issue.ends_with("_not_yet")),
        "expected MirError::not_yet for device mapping inverse image, got: {err:?}"
    );

    // Empty fixed endpoint with explicit parameter lowers cleanly (returns empty list
    // after key validation rather than returning None on checked_sub underflow).
    let empty_fixed_src = r#"
space Empty { axis unsigned e ∈ 0 ‥ 0 }
space Tag { axis unsigned code ∈ 0 ‥ 2 }
space LeftEmpty = Empty ↔ Tag
space RightEmpty = Tag ↔ Empty
fn demo(point<LeftEmpty> l, point<RightEmpty> r, point<Empty> e) → signed {
    return l.left_fiber(e).length() + r.right_fiber(e).length()
}
"#;
    assert!(
        try_lower_source_to_mir(empty_fixed_src, MirLoweringOptions::default()).is_ok(),
        "empty fixed endpoint fiber must lower cleanly without returning None"
    );

    // All six HIR source emitters refuse relation fibers explicitly via space_loop_gate.
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en locale pack");
    let source = r#"
space Left { axis unsigned i ∈ 0 ‥ 3 }
space Right { axis unsigned j ∈ 0 ‥ 2 }
space Rel = Left ↔ Right
fn demo(point<Rel> r, point<Left> a) → signed {
    return r.left_fiber(a).length()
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
            .expect_err("source target must refuse relation fiber");
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == "function_space_target_unsupported_not_yet"),
            "{target}: expected function_space_target_unsupported_not_yet, got {err:?}"
        );
    }
}
