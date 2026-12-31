//! Host CLIF JIT execution and refusal tests for mixed-radix dependent product
//! sections (`∏ t ∈ B { F(t) }`, `#4427`).

use super::super::space::tests::{find_mir_function, lower_source_to_mir, try_lower_source_to_mir};
use radix_diagnostics::DiagnosticId;
use radix_semantic::PassConfig;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_target::Target;

fn analyze_with_target(source: &str, target: Target) -> (radix_semantic::SemanticResult, radix_lexer::Interner) {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed program");
    let mut config = PassConfig::for_target(target);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    (analysis, parsed.interner)
}

#[test]
fn enumerates_all_24_sections_verifies_projection_law_and_roundtrips_23() {
    let lowered = lower_source_to_mir(
        r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Roster(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
    without t.id ≡ 0 and slot ≽ 2
    without t.id ≡ 1 and slot ≽ 3
}
space CompleteSchedules = ∏ t ∈ Team { Roster(t) }

fn verify() {
    assert CompleteSchedules.length() ≡ 24
    let point<Team> t0 ← Team[0]
    let point<Team> t1 ← Team[1]
    let point<Team> t2 ← Team[2]

    # Direct ordinal selection for all 24 sections (last base member changes fastest).
    for range 0 ‥ 24 let k {
        let point<CompleteSchedules> s ← CompleteSchedules[k]
        let point<Roster(t0)> p0 ← s(t0)
        let point<Roster(t1)> p1 ← s(t1)
        let point<Roster(t2)> p2 ← s(t2)
        assert p0.slot ≡ k / 12
        assert p1.slot ≡ (k / 4) % 3
        assert p2.slot ≡ k % 4
        assert p0.slot ≺ 2
        assert p1.slot ≺ 3
        assert p2.slot ≺ 4
        assert CompleteSchedules.ordinal(s) ≡ k
        assert s.ordinal() ≡ k
    }

    # Explicit check of (1, 2, 3) at ordinal 23 and (0, 0, 1) at ordinal 1.
    let point<CompleteSchedules> first_step ← CompleteSchedules[1]
    assert first_step(t0).slot ≡ 0
    assert first_step(t1).slot ≡ 0
    assert first_step(t2).slot ≡ 1
    assert first_step.ordinal() ≡ 1

    let point<CompleteSchedules> last ← CompleteSchedules[23]
    assert last(t0).slot ≡ 1
    assert last(t1).slot ≡ 2
    assert last(t2).slot ≡ 3
    assert last.ordinal() ≡ 23
    assert CompleteSchedules.ordinal(last) ≡ 23

    # Full iteration yields the same 24 sections in mixed-radix ordinal order.
    mut signed seen ← 0
    for from CompleteSchedules let s {
        assert s.ordinal() ≡ seen
        assert CompleteSchedules.ordinal(s) ≡ seen
        assert s(t0).slot ≡ seen / 12
        assert s(t1).slot ≡ (seen / 4) % 3
        assert s(t2).slot ≡ seen % 4
        seen ← seen + 1
    }
    assert seen ≡ 24
}

fn oob_selection() {
    let point<CompleteSchedules> bad ← CompleteSchedules[24]
    assert bad.ordinal() ≡ 24
}

fn neg_selection() {
    let point<CompleteSchedules> bad ← CompleteSchedules[-1]
    assert bad.ordinal() ≡ -1
}
"#,
    );
    let verify = find_mir_function(&lowered, "verify");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, verify.id);
    assert!(stdout.is_empty());

    for bad in ["oob_selection", "neg_selection"] {
        let func = find_mir_function(&lowered, bad);
        let aborted =
            crate::clif_jit_test::run_clif_jit_function_catch_abort(&lowered.validated, &lowered.interner, func.id);
        assert!(aborted.is_err(), "expected trap for {bad}");
    }
}

#[test]
fn constant_family_product_matches_function_space_for_all_64() {
    let lowered = lower_source_to_mir(
        r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Slot { axis unsigned slot ∈ exclusive 4 }
space ConstantSlots(point<Team> t) { axis unsigned slot ∈ exclusive 4 }
space ConstSpaceProd = ∏ t ∈ Team { Slot }
space ConstFamProd = ∏ t ∈ Team { ConstantSlots(t) }
space PlainMap = Team → Slot

fn verify() {
    assert ConstSpaceProd.length() ≡ 64
    assert ConstFamProd.length() ≡ 64
    assert PlainMap.length() ≡ 64

    let point<Team> t0 ← Team[0]
    let point<Team> t1 ← Team[1]
    let point<Team> t2 ← Team[2]

    for range 0 ‥ 64 let k {
        let point<ConstSpaceProd> sp ← ConstSpaceProd[k]
        let point<ConstFamProd> fp ← ConstFamProd[k]
        let point<PlainMap> mp ← PlainMap[k]

        assert sp(t0).slot ≡ mp(t0).slot
        assert sp(t1).slot ≡ mp(t1).slot
        assert sp(t2).slot ≡ mp(t2).slot
        assert fp(t0).slot ≡ mp(t0).slot
        assert fp(t1).slot ≡ mp(t1).slot
        assert fp(t2).slot ≡ mp(t2).slot

        assert sp.ordinal() ≡ mp.ordinal()
        assert fp.ordinal() ≡ mp.ordinal()
        assert ConstSpaceProd.ordinal(sp) ≡ PlainMap.ordinal(mp)
        assert ConstFamProd.ordinal(fp) ≡ PlainMap.ordinal(mp)
    }
}
"#,
    );
    let verify = find_mir_function(&lowered, "verify");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, verify.id);
    assert!(stdout.is_empty());
}

#[test]
fn empty_base_unique_section_and_empty_fiber_zero_sections() {
    let lowered = lower_source_to_mir(
        r#"
space EmptyBase { axis unsigned id ∈ exclusive 0 }
space EmptyRoster(point<EmptyBase> t) { axis unsigned slot ∈ exclusive 4 }
space EmptyBaseProd = ∏ t ∈ EmptyBase { EmptyRoster(t) }

space Team { axis unsigned id ∈ exclusive 3 }
space Roster204(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
    without t.id ≡ 0 and slot ≽ 2
    without t.id ≡ 1
}
space EmptyFiberProd = ∏ t ∈ Team { Roster204(t) }

fn verify() {
    # Empty base has unique empty section (count = 1, ordinal = 0).
    assert EmptyBaseProd.length() ≡ 1
    let point<EmptyBaseProd> empty_sec ← EmptyBaseProd[0]
    assert empty_sec.ordinal() ≡ 0
    assert EmptyBaseProd.ordinal(empty_sec) ≡ 0
    mut signed base_count ← 0
    for from EmptyBaseProd let s {
        assert s.ordinal() ≡ 0
        base_count ← base_count + 1
    }
    assert base_count ≡ 1

    # Empty fiber yields zero sections and empty iteration.
    assert EmptyFiberProd.length() ≡ 0
    mut signed fiber_count ← 0
    for from EmptyFiberProd let s {
        fiber_count ← fiber_count + 1
    }
    assert fiber_count ≡ 0
}

fn empty_base_oob() {
    let point<EmptyBaseProd> bad ← EmptyBaseProd[1]
    assert bad.ordinal() ≡ 1
}

fn empty_fiber_oob() {
    let point<EmptyFiberProd> bad ← EmptyFiberProd[0]
    assert bad.ordinal() ≡ 0
}
"#,
    );
    let verify = find_mir_function(&lowered, "verify");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, verify.id);
    assert!(stdout.is_empty());

    for bad in ["empty_base_oob", "empty_fiber_oob"] {
        let func = find_mir_function(&lowered, bad);
        let aborted =
            crate::clif_jit_test::run_clif_jit_function_catch_abort(&lowered.validated, &lowered.interner, func.id);
        assert!(aborted.is_err(), "expected trap for {bad}");
    }
}

#[test]
fn refuses_oversized_products_unavailable_counts_and_dependent_sums() {
    // Oversized product (> u64): 2^65 sections refused cleanly in host section lowering.
    let oversized = try_lower_source_to_mir(
        r#"
space Base65 { axis unsigned i ∈ exclusive 65 }
space Bit { axis bool b ∈ [false, true] }
space HugeProd = ∏ t ∈ Base65 { Bit }
fn bad() {
    let point<HugeProd> s ← HugeProd[0]
    assert s.ordinal() ≡ 0
}
"#,
        crate::lower::MirLoweringOptions::default(),
    );
    let errs = oversized.expect_err("expected bounded failure for > u64 section product");
    assert!(
        errs.iter().any(|e| e.message.contains("u64")),
        "expected u64 limit refusal, got: {errs:?}"
    );

    // Over-budget fiber enumeration fails cleanly.
    let over_budget = try_lower_source_to_mir(
        r#"
space Base100 { axis unsigned i ∈ exclusive 100 }
space SparseFiber(point<Base100> t) {
    axis unsigned slot ∈ exclusive 1000
    with slot ≡ t.i
}
space OverBudgetProd = ∏ t ∈ Base100 { SparseFiber(t) }
fn bad() {
    let point<OverBudgetProd> s ← OverBudgetProd[0]
    assert s.ordinal() ≡ 0
}
"#,
        crate::lower::MirLoweringOptions::default(),
    );
    assert!(over_budget.is_err(), "expected bounded failure for over-budget fiber counts");

    // Host dependent sum (∑) lookup is admitted by #4426; nested sums remain refused.
    let (nested_sum_analysis, _) = analyze_with_target(
        r#"
space Team { axis unsigned id ∈ exclusive 2 }
space Slot { axis unsigned s ∈ exclusive 2 }
space Nested = ∑ t ∈ Team { ∑ u ∈ Team { Slot } }
fn bad() {
    let point<Nested> p ← Nested[0]
}
"#,
        Target::MirClif,
    );
    assert!(
        nested_sum_analysis
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::SpaceBinderLiveUnsupported)),
        "expected SpaceBinderLiveUnsupported for nested dependent sum lookup, got: {:?}",
        nested_sum_analysis.diagnostics
    );

    // Non-host source emitter and device targets refuse live section operations.
    let section_src = r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Roster(point<Team> t) { axis unsigned slot ∈ exclusive 4 }
space Schedules = ∏ t ∈ Team { Roster(t) }
fn bad(point<Team> t) {
    let point<Schedules> s ← Schedules[0]
    let point<Roster(t)> p ← s(t)
    let signed ord ← s.ordinal()
}
"#;
    for target in [Target::HirC, Target::HirRust, Target::HirGo, Target::MirMetal] {
        let (analysis, _) = analyze_with_target(section_src, target);
        assert!(
            analysis
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::SpaceBinderLiveUnsupported)),
            "expected SpaceBinderLiveUnsupported for {target:?}, got: {:?}",
            analysis.diagnostics
        );
    }
}

#[test]
fn filtered_point_axis_fiber_uses_admitted_cardinality_on_clif_jit() {
    let lowered = lower_source_to_mir(
        r#"
space Filtered {
    axis unsigned v ∈ exclusive 3
    without v ≡ 1
}
space Team { axis unsigned id ∈ exclusive 2 }
# For t.id == 0: admitted = 2 (tag == 0, f in {0, 2}).
# For t.id == 1: fiber predicate folds to true; admitted = 4 (f in {0, 2} × tag in {0, 1}),
# NOT 6 (capacity 3 × 2).
space FilteredFiber(point<Team> t) {
    axis point<Filtered> f ∈ Filtered
    axis unsigned tag ∈ exclusive 2
    without t.id ≡ 0 and tag ≽ 1
}
space MixedFiltered = ∏ t ∈ Team { FilteredFiber(t) }

# Pure predicate-true fiber over a filtered point-valued axis: admitted = 2 × 2 = 4, NOT 9.
space PureFilteredFiber(point<Team> t) {
    axis point<Filtered> f ∈ Filtered
}
space PureFiltered = ∏ t ∈ Team { PureFilteredFiber(t) }

fn verify() {
    assert Filtered.capacity() ≡ 3
    assert Filtered.length() ≡ 2
    assert MixedFiltered.length() ≡ 8
    assert PureFiltered.length() ≡ 4

    let point<Team> t0 ← Team[0]
    let point<Team> t1 ← Team[1]

    # Enumerate all 8 sections of MixedFiltered (radices [2, 4], last base member fastest).
    mut signed seen_mixed ← 0
    for from MixedFiltered let s {
        let signed k ← s.ordinal()
        assert k ≡ seen_mixed
        assert MixedFiltered.ordinal(s) ≡ k
        let signed d0 ← k / 4
        let signed d1 ← k % 4
        let unsigned expected_v0 ← when d0 ≡ 0 then 0 else 2
        let unsigned expected_f1_idx ← d1 / 2
        let unsigned expected_v1 ← when expected_f1_idx ≡ 0 then 0 else 2
        let unsigned expected_tag1 ← d1 % 2
        let point<FilteredFiber(t0)> p0 ← s(t0)
        let point<FilteredFiber(t1)> p1 ← s(t1)
        assert p0.f.v ≡ expected_v0
        assert p0.tag ≡ 0
        assert p1.f.v ≡ expected_v1
        assert p1.tag ≡ expected_tag1
        let point<MixedFiltered> roundtrip ← MixedFiltered[k]
        assert roundtrip.ordinal() ≡ k
        assert roundtrip(t0).f.v ≡ expected_v0
        assert roundtrip(t1).f.v ≡ expected_v1
        assert roundtrip(t1).tag ≡ expected_tag1
        seen_mixed ← seen_mixed + 1
    }
    assert seen_mixed ≡ 8

    # Enumerate all 4 sections of PureFiltered (radices [2, 2]).
    mut signed seen_pure ← 0
    for from PureFiltered let s {
        let signed k ← s.ordinal()
        assert k ≡ seen_pure
        assert PureFiltered.ordinal(s) ≡ k
        let unsigned ev0 ← when (k / 2) ≡ 0 then 0 else 2
        let unsigned ev1 ← when (k % 2) ≡ 0 then 0 else 2
        assert s(t0).f.v ≡ ev0
        assert s(t1).f.v ≡ ev1
        seen_pure ← seen_pure + 1
    }
    assert seen_pure ≡ 4
}

fn mixed_oob() {
    let point<MixedFiltered> bad ← MixedFiltered[8]
    assert bad.ordinal() ≡ 8
}

fn pure_oob() {
    let point<PureFiltered> bad ← PureFiltered[4]
    assert bad.ordinal() ≡ 4
}
"#,
    );
    let verify = find_mir_function(&lowered, "verify");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, verify.id);
    assert!(stdout.is_empty());

    for bad in ["mixed_oob", "pure_oob"] {
        let func = find_mir_function(&lowered, bad);
        let aborted =
            crate::clif_jit_test::run_clif_jit_function_catch_abort(&lowered.validated, &lowered.interner, func.id);
        assert!(aborted.is_err(), "expected trap for {bad}");
    }
}
