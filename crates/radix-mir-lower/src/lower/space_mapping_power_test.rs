//! Focused MIR lowering and CLIF JIT execution tests for finite mapping powers (`#4690`).

use crate::lower::{
    AnalyzedModuleApplicationView, LoweredMirUnit, MirAggregateKind, MirBinOp, MirConstant, MirError, MirFunction,
    MirLoweringOptions, MirStatementKind, MirTerminatorKind, lower_analyzed_unit,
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
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale pack");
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

fn lower_source_to_mir(source: &str) -> LoweredMirUnit<'static> {
    try_lower_source_to_mir(source, MirLoweringOptions::default()).expect("MIR lowering")
}

#[test]
fn mapping_power_all_256_endomaps_match_direct_step_oracle_on_clif_jit() {
    let source = r#"
space S { axis u64 i ∈ 0 ‥ 4 }
space Endo = S → S

fn direct_step(u64 ord, u64 exp, u64 seed) → u64 {
    mut u64 cur ← seed
    for exclusive exp let ? {
        let u64 shift ← (3 - cur) * 2
        cur ← (ord ⇒ shift) ∧ 3
    }
    return cur
}

fn verify_archetype(u64 ord) → void {
    let point<Endo> f ← Endo[ord]
    for inclusive 8 let e {
        let point<Endo> g ← f.power(e)
        for exclusive 4 let s {
            let point<S> got ← g(S[s])
            let u64 expected ← direct_step(ord, e, s)
            assert got.i ≡ expected
        }
        let inf g_ord ← g.ordinal()
        mut inf expected_ord ← 0
        for exclusive 4 let s {
            let u64 y ← direct_step(ord, e, s)
            expected_ord ← expected_ord * 4 + (y ↦ inf)
        }
        assert g_ord ≡ expected_ord
    }
}

fn demo() → void {
    mut u64 checks ← 0
    for exclusive 256 let ord {
        let point<Endo> f ← Endo[ord]
        for inclusive 8 let e {
            let point<Endo> g ← f.power(e)
            for exclusive 4 let s {
                let point<S> got ← g(S[s])
                let u64 expected ← direct_step(ord, e, s)
                assert got.i ≡ expected
                checks ← checks + 1
            }
        }
    }
    assert checks ≡ 9216

    verify_archetype(27)
    verify_archetype(170)
    verify_archetype(110)
    verify_archetype(111)
    verify_archetype(108)

    let point<Endo> cyc ← Endo[108]
    assert cyc.power(2).power(3)(S[0]).i ≡ cyc.power(6)(S[0]).i
    assert cyc.power(2).power(3).ordinal() ≡ cyc.power(6).ordinal()
    assert cyc.power(0).ordinal() ≡ 27
    assert cyc.power(1).ordinal() ≡ 108
}
"#;
    let lowered = lower_source_to_mir(source);
    let demo = find_fn(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty(), "unexpected stdout: {stdout:?}");
}

#[test]
fn mapping_power_empty_filtered_computed_and_closures_on_clif_jit() {
    let source = r#"
space Empty { axis u64 i ∈ 0 ‥ 0 }
space EmptyEndo = Empty → Empty

space Even { axis u64 i ∈ 0 ‥ 8 with i % 2 ≡ 0 }
space EvenEndo = Even → Even

space Bit { axis bool flag ∈ [false, true] }
space BitEndo = Bit → Bit

fn compute_exp(u64 a, u64 b) → u64 {
    return a + b
}

fn direct_even(u64 ord, u64 exp, u64 seed_pos) → u64 {
    mut u64 cur ← seed_pos
    for exclusive exp let ? {
        let u64 shift ← (3 - cur) * 2
        cur ← (ord ⇒ shift) ∧ 3
    }
    return cur * 2
}

fn demo() → void {
    let point<EmptyEndo> empty_f ← EmptyEndo[0]
    assert empty_f.power(0).ordinal() ≡ 0
    assert empty_f.power(1).ordinal() ≡ 0
    assert empty_f.power(5).ordinal() ≡ 0

    let point<EvenEndo> even_cyc ← EvenEndo[108]
    let u64 zero_exp ← 0
    let signed one_exp ← 1
    let u8 four_exp ← 4
    let inf five_exp ← 5
    assert even_cyc.power(zero_exp)(Even[1]).i ≡ 2
    assert even_cyc.power(one_exp)(Even[1]).i ≡ 4
    assert even_cyc.power(four_exp)(Even[1]).i ≡ 2
    assert even_cyc.power(five_exp)(Even[1]).i ≡ 4
    assert even_cyc.power(compute_exp(2, 1))(Even[0]).i ≡ 6
    for inclusive 8 let e {
        let point<EvenEndo> g ← even_cyc.power(e)
        for exclusive 4 let pos {
            assert g(Even[pos]).i ≡ direct_even(108, e, pos)
        }
    }

    let point<BitEndo> id_fn ← fn(point<Bit> p) → point<Bit> { return p }
    let point<BitEndo> const_true ← fn(point<Bit> p) → point<Bit> { return Bit[1] }
    let point<BitEndo> flip ← fn(point<Bit> p) ∴ when p.flag then Bit[0] else Bit[1]

    assert id_fn.power(0)(Bit[0]).flag ≡ false
    assert id_fn.power(7)(Bit[1]).flag ≡ true
    assert const_true.power(0)(Bit[0]).flag ≡ false
    assert const_true.power(0).ordinal() ≡ 1
    assert const_true.power(1)(Bit[0]).flag ≡ true
    assert const_true.power(5)(Bit[0]).flag ≡ true
    assert const_true.power(5).ordinal() ≡ 3
    assert flip.power(0)(Bit[0]).flag ≡ false
    assert flip.power(0).ordinal() ≡ 1
    assert flip.power(1)(Bit[0]).flag ≡ true
    assert flip.power(2)(Bit[0]).flag ≡ false
    assert flip.power(5)(Bit[0]).flag ≡ true
    assert flip.power(5).ordinal() ≡ 2
    assert flip.power(6).ordinal() ≡ 1
    assert flip.power(2).power(3)(Bit[0]).flag ≡ false
    assert flip.power(3).power(3)(Bit[0]).flag ≡ true
}
"#;
    let lowered = lower_source_to_mir(source);
    let demo = find_fn(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty(), "unexpected stdout: {stdout:?}");
}

#[test]
fn mapping_power_works_without_inversion_and_zero_skips_underlying_map() {
    let source = r#"
space Big {
    axis bool flag ∈ [false, true]
    axis u64 i ∈ 0 ‥ 1000
}
space BigEndo = Big → Big

space Huge { axis u64 i ∈ 0 ‥ 10000000000000000000 }
space HugeEndo = Huge → Huge

fn make_flip() → point<BigEndo> {
    return fn(point<Big> p) ∴ when p.flag then Big[0] else Big[1000]
}

fn demo() → void {
    let point<BigEndo> f ← make_flip()
    let u64 zero ← 0
    assert f.power(0)(Big[42]).i ≡ 42
    assert f.power(0)(Big[42]).flag ≡ false
    assert f.power(zero)(Big[1042]).i ≡ 42
    assert f.power(zero)(Big[1042]).flag ≡ true
    assert f.power(1)(Big[0]).flag ≡ true
    assert f.power(1)(Big[0]).i ≡ 0
    assert f.power(2)(Big[0]).flag ≡ false
    assert f.power(2)(Big[0]).i ≡ 0
    assert f.power(5)(Big[0]).flag ≡ true
    assert f.power(5)(Big[0]).i ≡ 0
    let u64 half ← 9223372036854775808
    assert f.power(half).power(0)(Big[77]).i ≡ 77

    let point<HugeEndo> h ← HugeEndo[7]
    assert h.power(0)(Huge[42]).i ≡ 42
    assert h.power(zero)(Huge[999]).i ≡ 999
}

fn force_unaffordable_inverse() → void {
    let point<BigEndo> f ← make_flip()
    let inf ? ← f.power(5).ordinal()
}
"#;
    let lowered = lower_source_to_mir(source);
    let demo = find_fn(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty(), "unexpected stdout: {stdout:?}");

    let inverse = find_fn(&lowered, "force_unaffordable_inverse");
    let err =
        crate::clif_jit_test::run_clif_jit_function_catch_abort(&lowered.validated, &lowered.interner, inverse.id)
            .expect_err("inversion of BigEndo closure power must hit budget");
    assert!(
        err.contains("256 input/dense-position"),
        "expected mapping_inverse_budget abort, got: {err}"
    );
}

#[test]
fn mapping_power_evaluates_receiver_and_exponent_once_and_preserves_lifetime() {
    let source = r#"
space S { axis u64 i ∈ 0 ‥ 4 }
space Endo = S → S

class Counter {
    mut u64 recv_calls = 0
    mut u64 exp_calls = 0
}

fn next_map(mut Counter c, u64 ord) → point<Endo> {
    c.recv_calls ← c.recv_calls + 1
    return Endo[ord]
}

fn next_exp(mut Counter c, u64 e) → u64 {
    c.exp_calls ← c.exp_calls + 1
    return e
}

fn make_powered(u64 ord, u64 e) → point<Endo> {
    let point<Endo> base ← Endo[ord]
    return base.power(e)
}

fn apply_twice(point<Endo> g, point<S> s) → point<S> {
    return g(g(s))
}

fn demo() → void {
    mut Counter c ← Counter {}
    let point<Endo> g ← next_map(mut c, 108).power(next_exp(mut c, 3))
    assert c.recv_calls ≡ 1
    assert c.exp_calls ≡ 1
    assert g(S[0]).i ≡ 3
    assert g(S[1]).i ≡ 0
    assert g(S[2]).i ≡ 1
    assert g(S[3]).i ≡ 2
    assert c.recv_calls ≡ 1
    assert c.exp_calls ≡ 1

    let point<S> inline_res ← next_map(mut c, 108).power(next_exp(mut c, 2))(S[1])
    assert inline_res.i ≡ 3
    assert c.recv_calls ≡ 2
    assert c.exp_calls ≡ 2

    let point<Endo> z ← next_map(mut c, 108).power(0)
    assert z(S[2]).i ≡ 2
    assert c.recv_calls ≡ 3

    let point<Endo> o ← next_map(mut c, 108).power(1)
    assert o(S[2]).i ≡ 3
    assert c.recv_calls ≡ 4

    let point<Endo> returned ← make_powered(108, 3)
    assert returned(S[0]).i ≡ 3
    assert apply_twice(returned, S[0]).i ≡ 2

    let list<point<Endo>> table ← [returned, returned.power(2), z]
    assert table[0](S[0]).i ≡ 3
    assert table[1](S[0]).i ≡ 2
    assert table[2](S[0]).i ≡ 0
}
"#;
    let lowered = lower_source_to_mir(source);
    let demo = find_fn(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty(), "unexpected stdout: {stdout:?}");
}

#[test]
fn mapping_power_runtime_negative_and_budget_overflow_trap_explicitly() {
    let source = r#"
space S { axis u64 i ∈ 0 ‥ 4 }
space Endo = S → S

fn neg_runtime() → void {
    let point<Endo> f ← Endo[108]
    let signed neg ← -1
    let point<Endo> ? ← f.power(neg)
}

fn oversized_exp() → void {
    let point<Endo> f ← Endo[108]
    let inf too_big ← 18446744073709551616
    let point<Endo> ? ← f.power(too_big)
}

fn chained_overflow() → void {
    let point<Endo> f ← Endo[108]
    let u64 half ← 9223372036854775808
    let point<Endo> ? ← f.power(half).power(2)
}
"#;
    let lowered = lower_source_to_mir(source);

    let neg = find_fn(&lowered, "neg_runtime");
    let neg_err =
        crate::clif_jit_test::run_clif_jit_function_catch_abort(&lowered.validated, &lowered.interner, neg.id)
            .expect_err("runtime negative exponent must trap");
    assert!(
        neg_err.contains("negative"),
        "expected negative exponent abort message, got: {neg_err}"
    );

    let big = find_fn(&lowered, "oversized_exp");
    let big_err =
        crate::clif_jit_test::run_clif_jit_function_catch_abort(&lowered.validated, &lowered.interner, big.id)
            .expect_err("oversized exponent >= 2^64 must trap");
    assert!(
        big_err.contains("64-bit host budget"),
        "expected mapping_power_exponent_budget abort message, got: {big_err}"
    );

    let chain = find_fn(&lowered, "chained_overflow");
    let chain_err =
        crate::clif_jit_test::run_clif_jit_function_catch_abort(&lowered.validated, &lowered.interner, chain.id)
            .expect_err("chained exponent overflow >= 2^64 must trap");
    assert!(
        chain_err.contains("64-bit host budget"),
        "expected chained mapping_power_exponent_budget abort message, got: {chain_err}"
    );
}

#[test]
fn mapping_power_lowering_structure_zero_is_direct_identity_and_bound_reuses_carrier() {
    let source = r#"
space S { axis u64 i ∈ 0 ‥ 4 }
space Endo = S → S

fn zero_power(point<Endo> f, point<S> seed) → point<S> {
    return f.power(0)(seed)
}

fn direct_call(point<Endo> f, point<S> seed) → point<S> {
    return f.power(2)(seed)
}

fn bound_power(point<Endo> f, u64 n, point<S> seed) → point<S> {
    let point<Endo> g ← f.power(n)
    return g(seed)
}
"#;
    let lowered = lower_source_to_mir(source);

    let zero_fn = find_fn(&lowered, "zero_power");
    let zero_constructs: Vec<_> = zero_fn
        .blocks
        .iter()
        .flat_map(|b| &b.statements)
        .filter_map(|s| match &s.kind {
            MirStatementKind::Construct { aggregate, .. } if aggregate.kind == MirAggregateKind::Point => {
                Some(&aggregate.fields)
            }
            _ => None,
        })
        .collect();
    assert!(!zero_constructs.is_empty(), "expected identity point construct in zero_power");
    let has_id_tag = zero_fn.blocks.iter().flat_map(|b| &b.statements).any(|s| {
        matches!(
            &s.kind,
            MirStatementKind::Construct { aggregate, .. }
                if aggregate.kind == MirAggregateKind::Point
                    && matches!(
                        &aggregate.fields,
                        crate::lower::MirAggregateFields::Ordered(items)
                            if matches!(
                                items.first(),
                                Some(crate::lower::MirAggregateItem::Operand(
                                    crate::lower::MirOperand::Constant(MirConstant::Int(1))
                                ))
                            )
                    )
        )
    });
    assert!(has_id_tag, "zero_power must construct identity tag=1 directly");
    let zero_has_pack_mul = zero_fn.blocks.iter().flat_map(|b| &b.statements).any(|s| {
        matches!(
            &s.kind,
            MirStatementKind::Assign { value, .. }
                if matches!(value.kind, crate::lower::MirValueKind::Binary { op: MirBinOp::Mul, .. })
        )
    });
    assert!(!zero_has_pack_mul, "zero_power must not pack or multiply exponent");

    let direct_fn = find_fn(&lowered, "direct_call");
    let direct_blocks = direct_fn.blocks.len();
    assert!(direct_blocks > 4, "direct_call should lower power packing + apply CFG");
    let bound_fn = find_fn(&lowered, "bound_power");
    let bound_calls_or_loops = bound_fn
        .blocks
        .iter()
        .any(|b| matches!(b.terminator.kind, MirTerminatorKind::Branch { .. }));
    assert!(bound_calls_or_loops, "bound_power should branch on runtime exponent and tag");

    // Emit readable summary for lowering inspection in test stdout when `--nocapture` is passed.
    for func in [zero_fn, direct_fn, bound_fn] {
        let name = func
            .name
            .map(|s| lowered.interner.resolve(s))
            .unwrap_or("<anon>");
        eprintln!(
            "MIR[{name}]: blocks={}, locals={}, temps={}",
            func.blocks.len(),
            func.locals.len(),
            func.temps.len()
        );
    }
}

#[test]
fn mapping_power_right_fiber_returns_exact_preimages_on_clif_jit() {
    let source = r#"
space S { axis u64 i ∈ 0 ‥ 4 }
space Endo = S → S

space Bit { axis bool flag ∈ [false, true] }
space BitEndo = Bit → Bit

fn demo() → void {
    let point<Endo> cyc ← Endo[108]
    assert cyc.power(0).right_fiber(S[1]).length() ≡ 1
    assert cyc.power(0).right_fiber(S[1])[0].i ≡ 1
    assert cyc.power(1).right_fiber(S[1]).length() ≡ 1
    assert cyc.power(1).right_fiber(S[1])[0].i ≡ 0
    assert cyc.power(2).right_fiber(S[1]).length() ≡ 1
    assert cyc.power(2).right_fiber(S[1])[0].i ≡ 3
    assert cyc.power(3).right_fiber(S[0]).length() ≡ 1
    assert cyc.power(3).right_fiber(S[0])[0].i ≡ 1

    let point<Endo> tail ← Endo[111]
    assert tail.power(0).right_fiber(S[0]).length() ≡ 1
    assert tail.power(0).right_fiber(S[0])[0].i ≡ 0
    assert tail.power(2).right_fiber(S[0]).length() ≡ 0
    assert tail.power(2).right_fiber(S[1]).length() ≡ 0
    assert tail.power(2).right_fiber(S[2]).length() ≡ 1
    assert tail.power(2).right_fiber(S[2])[0].i ≡ 0
    let list<point<S>> pre3 ← tail.power(2).right_fiber(S[3])
    assert pre3.length() ≡ 3
    assert pre3[0].i ≡ 1
    assert pre3[1].i ≡ 2
    assert pre3[2].i ≡ 3

    let point<BitEndo> flip ← fn(point<Bit> p) ∴ when p.flag then Bit[0] else Bit[1]
    assert flip.power(0).right_fiber(Bit[0]).length() ≡ 1
    assert flip.power(0).right_fiber(Bit[0])[0].flag ≡ false
    assert flip.power(1).right_fiber(Bit[0]).length() ≡ 1
    assert flip.power(1).right_fiber(Bit[0])[0].flag ≡ true
    assert flip.power(2).right_fiber(Bit[0]).length() ≡ 1
    assert flip.power(2).right_fiber(Bit[0])[0].flag ≡ false
    assert flip.power(3).right_fiber(Bit[0]).length() ≡ 1
    assert flip.power(3).right_fiber(Bit[0])[0].flag ≡ true

    let point<BitEndo> ctrue ← fn(point<Bit> p) ∴ Bit[1]
    assert ctrue.power(0).right_fiber(Bit[0]).length() ≡ 1
    assert ctrue.power(0).right_fiber(Bit[0])[0].flag ≡ false
    assert ctrue.power(2).right_fiber(Bit[0]).length() ≡ 0
    assert ctrue.power(2).right_fiber(Bit[1]).length() ≡ 2

    let list<point<S>> pre_chain ← cyc.power(2).power(3).right_fiber(S[2])
    assert pre_chain.length() ≡ 1
    assert pre_chain[0].i ≡ 0
}
"#;
    let lowered = lower_source_to_mir(source);
    let demo = find_fn(&lowered, "demo");
    let stdout =
        crate::clif_jit_test::run_clif_jit_function_catch_abort(&lowered.validated, &lowered.interner, demo.id)
            .expect("right_fiber on powered mappings must not trap");
    assert!(stdout.is_empty(), "unexpected stdout: {stdout:?}");
}

#[test]
fn mapping_power_superscript_matches_direct_step_oracle_and_method_on_clif_jit() {
    let source = r#"
space S { axis u64 i ∈ 0 ‥ 4 }
space Endo = S → S

space Bit { axis bool flag ∈ [false, true] }
space BitEndo = Bit → Bit

fn direct_step(u64 ord, u64 exp, u64 seed) → u64 {
    mut u64 cur ← seed
    for exclusive exp let ? {
        let u64 shift ← (3 - cur) * 2
        cur ← (ord ⇒ shift) ∧ 3
    }
    return cur
}

fn demo() → void {
    # Disjoint 2-cycles (ordinal 78: 0↔1, 2↔3): square returns without fixed point.
    let point<Endo> swap ← Endo[78]
    let point<Endo> swap_b2 ← swap²
    let point<Endo> swap_b10 ← swap¹⁰
    assert swap¹.ordinal() ≡ 78
    assert swap².ordinal() ≡ 27
    assert swap².ordinal() ≢ swap¹.ordinal()
    assert swap_b2.ordinal() ≡ swap.power(2).ordinal()
    assert swap_b10.ordinal() ≡ swap.power(10).ordinal()

    # 4-cycle (ordinal 108: 0→1→2→3→0) and tail-into-fixed-point (ordinal 111: 0→1→2→3→3).
    let point<Endo> cyc ← Endo[108]
    let point<Endo> tail ← Endo[111]
    let point<Endo> cyc_b2 ← cyc²
    let point<Endo> cyc_b10 ← cyc¹⁰
    let point<Endo> tail_b10 ← tail¹⁰
    let u64 exp_two ← 2
    let u64 exp_three ← 3

    for exclusive 4 let s {
        let point<S> pt ← S[s]

        assert swap⁰(pt).i ≡ direct_step(78, 0, s)
        assert swap¹(pt).i ≡ direct_step(78, 1, s)
        assert swap²(pt).i ≡ direct_step(78, 2, s)
        assert swap¹⁰(pt).i ≡ direct_step(78, 10, s)
        assert swap²(pt).i ≡ swap_b2(pt).i
        assert swap_b2(pt).i ≡ swap.power(2)(pt).i
        assert swap¹⁰(pt).i ≡ swap_b10(pt).i
        assert swap_b10(pt).i ≡ swap.power(10)(pt).i
        assert swap¹(pt).i ≢ pt.i
        assert swap²(pt).i ≡ pt.i

        assert cyc⁰(pt).i ≡ direct_step(108, 0, s)
        assert cyc¹(pt).i ≡ direct_step(108, 1, s)
        assert cyc²(pt).i ≡ direct_step(108, 2, s)
        assert cyc¹⁰(pt).i ≡ direct_step(108, 10, s)
        assert cyc²(pt).i ≡ cyc_b2(pt).i
        assert cyc_b2(pt).i ≡ cyc.power(2)(pt).i
        assert cyc¹⁰(pt).i ≡ cyc_b10(pt).i
        assert cyc_b10(pt).i ≡ cyc.power(10)(pt).i

        # Iteration addition and multiplication laws across both spellings.
        assert cyc.power(exp_two + exp_three)(pt).i ≡ cyc²(cyc³(pt)).i
        assert cyc.power(exp_two + exp_three)(pt).i ≡ direct_step(108, 5, s)
        assert (cyc²)³(pt).i ≡ cyc⁶(pt).i
        assert cyc.power(2).power(3)(pt).i ≡ cyc.power(6)(pt).i
        assert cyc⁶(pt).i ≡ direct_step(108, 6, s)

        assert tail⁰(pt).i ≡ direct_step(111, 0, s)
        assert tail¹(pt).i ≡ direct_step(111, 1, s)
        assert tail²(pt).i ≡ direct_step(111, 2, s)
        assert tail¹⁰(pt).i ≡ direct_step(111, 10, s)
        assert tail¹⁰(pt).i ≡ tail_b10(pt).i
        assert tail_b10(pt).i ≡ tail.power(10)(pt).i
    }

    assert (cyc²)³.ordinal() ≡ cyc⁶.ordinal()
    assert cyc.power(2).power(3).ordinal() ≡ cyc.power(6).ordinal()

    # Closure-backed 2-cycle on Bit in both spellings.
    let point<BitEndo> flip ← fn(point<Bit> p) ∴ when p.flag then Bit[0] else Bit[1]
    assert flip⁰(Bit[0]).flag ≡ false
    assert flip¹(Bit[0]).flag ≡ true
    assert flip²(Bit[0]).flag ≡ false
    assert flip¹⁰(Bit[0]).flag ≡ false
    assert flip¹⁰.ordinal() ≡ flip.power(10).ordinal()
}
"#;
    let lowered = lower_source_to_mir(source);
    let demo = find_fn(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty(), "unexpected stdout: {stdout:?}");
}
