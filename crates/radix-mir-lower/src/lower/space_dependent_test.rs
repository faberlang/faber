//! End-to-end host (CLIF JIT) tests and target-refusal checks for bound space families
//! and direct dependent-axis space declarations (`#4422`).

use super::super::space::tests::{find_mir_function, lower_source_to_mir};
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
fn bound_family_enumerates_lengths_2_3_4_and_evaluates_arg_once() {
    let lowered = lower_source_to_mir(
        r#"
space DirectSlots(unsigned n) {
    axis unsigned slot ∈ exclusive n
    with slot ≺ n
}

space ConstantSlots(unsigned n) {
    axis unsigned slot ∈ exclusive 3
}

space PaddedSlots(unsigned n) {
    axis unsigned slot ∈ exclusive (n + 2)
}

space FilteredSlots(unsigned n) {
    axis unsigned slot ∈ exclusive 8
    with slot ≺ n
}

fn next(mut list<unsigned> counter, unsigned v) → unsigned {
    counter[0] ← counter[0] + 1
    return v
}

fn demo() {
    mut list<unsigned> counter ← [0]

    # Lengths 2, 3, 4 with single argument evaluation per application.
    mut unsigned sum2 ← 0
    mut unsigned cnt2 ← 0
    for from DirectSlots(next(mut counter, 2)) let p {
        cnt2 ← cnt2 + 1
        sum2 ← sum2 + p.slot
    }
    assert counter[0] ≡ 1
    assert cnt2 ≡ 2
    assert sum2 ≡ 1

    mut unsigned sum3 ← 0
    mut unsigned cnt3 ← 0
    for from DirectSlots(next(mut counter, 3)) let p {
        cnt3 ← cnt3 + 1
        sum3 ← sum3 + p.slot
    }
    assert counter[0] ≡ 2
    assert cnt3 ≡ 3
    assert sum3 ≡ 3

    mut unsigned sum4 ← 0
    mut unsigned cnt4 ← 0
    for from DirectSlots(next(mut counter, 4)) let p {
        cnt4 ← cnt4 + 1
        sum4 ← sum4 + p.slot
    }
    assert counter[0] ≡ 3
    assert cnt4 ≡ 4
    assert sum4 ≡ 6

    # length(), capacity(), rank(), lookup, membership each evaluate arg once.
    assert DirectSlots(next(mut counter, 3)).length() ≡ 3
    assert counter[0] ≡ 4
    assert DirectSlots(next(mut counter, 3)).capacity() ≡ 3
    assert counter[0] ≡ 5
    assert DirectSlots(next(mut counter, 3)).rank() ≡ 1
    assert counter[0] ≡ 6

    assert DirectSlots(next(mut counter, 4))[2].slot ≡ 2
    assert counter[0] ≡ 7
    assert DirectSlots(next(mut counter, 4))[2] ∈ DirectSlots(next(mut counter, 3))
    assert counter[0] ≡ 9
    assert DirectSlots(next(mut counter, 4))[2] ∉ DirectSlots(next(mut counter, 2))
    assert counter[0] ≡ 11

    # Empty (n = 0) variant.
    mut unsigned cnt0 ← 0
    for from DirectSlots(next(mut counter, 0)) let p {
        cnt0 ← cnt0 + 1
    }
    assert counter[0] ≡ 12
    assert cnt0 ≡ 0
    assert DirectSlots(next(mut counter, 0)).length() ≡ 0
    assert counter[0] ≡ 13
    assert DirectSlots(next(mut counter, 0)).capacity() ≡ 0
    assert counter[0] ≡ 14

    # Padded (n + 2) variant.
    mut unsigned pad_cnt ← 0
    for from PaddedSlots(next(mut counter, 0)) let p {
        pad_cnt ← pad_cnt + 1
    }
    assert counter[0] ≡ 15
    assert pad_cnt ≡ 2
    assert PaddedSlots(next(mut counter, 2)).length() ≡ 4
    assert counter[0] ≡ 16

    # Filtered envelope (M = 8, slot < n): capacity stays 8, length is min(8, n).
    assert FilteredSlots(next(mut counter, 10)).capacity() ≡ 8
    assert counter[0] ≡ 17
    assert FilteredSlots(next(mut counter, 10)).length() ≡ 8
    assert counter[0] ≡ 18
    assert FilteredSlots(next(mut counter, 2)).capacity() ≡ 8
    assert counter[0] ≡ 19
    assert FilteredSlots(next(mut counter, 2)).length() ≡ 2
    assert counter[0] ≡ 20
    assert FilteredSlots(next(mut counter, 0)).capacity() ≡ 8
    assert counter[0] ≡ 21
    assert FilteredSlots(next(mut counter, 0)).length() ≡ 0
    assert counter[0] ≡ 22

    # Constant family still evaluates its argument exactly once.
    mut unsigned const_cnt ← 0
    for from ConstantSlots(next(mut counter, 99)) let p {
        const_cnt ← const_cnt + 1
    }
    assert counter[0] ≡ 23
    assert const_cnt ≡ 3
}
"#,
    );
    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn specialized_family_loop_source_and_method_extent_execute_clif() {
    let lowered = lower_source_to_mir(
        r#"
space Team {
    axis unsigned id ∈ exclusive 3
    fn max_slots() → unsigned ∴ id + 2
}

space Worker<size Max>(point<Team> t) {
    axis unsigned slot ∈ exclusive Max
    with slot ≺ t.max_slots()
}

space Staff = Worker<size 4>

space MethodSlots(point<Team> t) {
    axis unsigned slot ∈ exclusive t.max_slots()
}

fn demo() {
    let point<Team> t0 ← Team[0]
    let point<Team> t1 ← Team[1]
    let point<Team> t2 ← Team[2]

    # Partial alias application: Staff(t0) -> 2, Staff(t1) -> 3, Staff(t2) -> 4.
    mut unsigned c0 ← 0
    for from Staff(t0) let p { c0 ← c0 + 1 }
    assert c0 ≡ 2
    assert Staff(t0).length() ≡ 2
    assert Staff(t0).capacity() ≡ 4

    mut unsigned c1 ← 0
    for from Staff(t1) let p { c1 ← c1 + 1 }
    assert c1 ≡ 3

    mut unsigned c2 ← 0
    for from Staff(t2) let p { c2 ← c2 + 1 }
    assert c2 ≡ 4

    # Direct specialized + applied loop source (reusing #3281 transport).
    mut unsigned sc ← 0
    for from Worker<size 4>(t1) let p {
        sc ← sc + 1
    }
    assert sc ≡ 3

    # Point-method dependent extent.
    mut unsigned mc ← 0
    mut unsigned ms ← 0
    for from MethodSlots(t2) let p {
        mc ← mc + 1
        ms ← ms + p.slot
    }
    assert mc ≡ 4
    assert ms ≡ 6
}
"#,
    );
    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn direct_dependent_axis_triangle_executes_clif() {
    let lowered = lower_source_to_mir(
        r#"
space Triangle {
    axis unsigned row ∈ exclusive 4
    axis unsigned col ∈ exclusive row
}

fn demo() {
    assert Triangle.rank() ≡ 2
    assert Triangle.length() ≡ 6

    mut unsigned cnt ← 0
    mut unsigned row_sum ← 0
    mut unsigned col_sum ← 0
    for from Triangle let p {
        assert p.col ≺ p.row
        cnt ← cnt + 1
        row_sum ← row_sum + p.row
        col_sum ← col_sum + p.col
    }
    # (1,0), (2,0), (2,1), (3,0), (3,1), (3,2)
    assert cnt ≡ 6
    assert row_sum ≡ 14
    assert col_sum ≡ 4

    mut unsigned dcnt ← 0
    for from Triangle let [r, c] {
        assert c ≺ r
        dcnt ← dcnt + 1
    }
    assert dcnt ≡ 6

    let point<Triangle> first ← Triangle[0]
    assert first.row ≡ 1
    assert first.col ≡ 0
    let point<Triangle> last ← Triangle[5]
    assert last.row ≡ 3
    assert last.col ≡ 2

    assert first ∈ Triangle
    assert last ∈ Triangle
}
"#,
    );
    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());
}

#[test]
fn duplicate_after_substitution_fails_before_traversal() {
    // Static duplicate after substitution `[r, r]`.
    let dup_rr = lower_source_to_mir(
        r#"
space DupFamily(unsigned r) {
    axis unsigned c ∈ [r, r]
}
fn demo() {
    for from DupFamily(5) let p {
        assert false
    }
}
"#,
    );
    let demo = find_mir_function(&dup_rr, "demo");
    let err = crate::clif_jit_test::run_clif_jit_function_catch_abort(&dup_rr.validated, &dup_rr.interner, demo.id)
        .expect_err("duplicate [r, r] must trap before traversal");
    assert!(err.contains("duplicate"), "unexpected trap message: {err}");

    // Dynamic collision `[a, b]` with `a == b`.
    let dup_ab = lower_source_to_mir(
        r#"
space DupPair(unsigned a, unsigned b) {
    axis unsigned c ∈ [a, b]
}
fn collide() {
    let unsigned x ← 7
    let unsigned y ← 7
    for from DupPair(x, y) let p {
        assert false
    }
}
fn distinct() {
    let unsigned x ← 7
    let unsigned y ← 9
    mut unsigned s ← 0
    for from DupPair(x, y) let p {
        s ← s + p.c
    }
    assert s ≡ 16
}
"#,
    );
    let collide = find_mir_function(&dup_ab, "collide");
    let err = crate::clif_jit_test::run_clif_jit_function_catch_abort(&dup_ab.validated, &dup_ab.interner, collide.id)
        .expect_err("dynamic collision [7, 7] must trap before traversal");
    assert!(err.contains("duplicate"), "unexpected trap message: {err}");
    let distinct = find_mir_function(&dup_ab, "distinct");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&dup_ab.validated, &dup_ab.interner, distinct.id);
    assert!(stdout.is_empty());

    // Ragged duplicate `[r, r]` fails before loop body executes.
    let ragged_dup = lower_source_to_mir(
        r#"
space RaggedDup {
    axis unsigned r ∈ exclusive 2
    axis unsigned c ∈ [r, r]
}
fn demo() {
    for from RaggedDup let p {
        assert false
    }
}
"#,
    );
    let demo = find_mir_function(&ragged_dup, "demo");
    let err =
        crate::clif_jit_test::run_clif_jit_function_catch_abort(&ragged_dup.validated, &ragged_dup.interner, demo.id)
            .expect_err("ragged duplicate [r, r] must trap before body");
    assert!(err.contains("duplicate"), "unexpected trap message: {err}");

    // Non-ragged duplicate axis traps even when another axis is empty (`n = 0`).
    let dup_empty = lower_source_to_mir(
        r#"
space DupWithEmpty(unsigned n, unsigned x) {
    axis unsigned i ∈ exclusive n
    axis unsigned c ∈ [x, x]
}
fn demo() {
    for from DupWithEmpty(0, 3) let p {
        assert false
    }
}
"#,
    );
    let demo = find_mir_function(&dup_empty, "demo");
    let err =
        crate::clif_jit_test::run_clif_jit_function_catch_abort(&dup_empty.validated, &dup_empty.interner, demo.id)
            .expect_err("duplicate [x, x] must trap even when n = 0");
    assert!(err.contains("duplicate"), "unexpected trap message: {err}");
}

#[test]
fn unsupported_escapes_mutable_witnesses_and_non_host_targets_are_refused() {
    // 1. Escaping / first-class family application rejected with E2054.
    for escape_src in [
        r#"
space DirectSlots(unsigned n) { axis unsigned slot ∈ exclusive n }
fn bad(unsigned n) → void { let unsigned s ← DirectSlots(n) }
"#,
        r#"
space DirectSlots(unsigned n) { axis unsigned slot ∈ exclusive n }
fn bad(unsigned n) → unsigned { return DirectSlots(n) }
"#,
        r#"
space DirectSlots(unsigned n) { axis unsigned slot ∈ exclusive n }
fn take(unsigned x) → void {}
fn bad(unsigned n) → void { take(DirectSlots(n)) }
"#,
    ] {
        let (analysis, _) = analyze_with_target(escape_src, Target::MirClif);
        assert!(
            analysis
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::SpaceFamilyWitnessEscape)),
            "expected E2054 for:\n{escape_src}\ngot: {:?}",
            analysis.diagnostics
        );
    }

    // 2. Mutable witness argument rejected with E2053.
    let (mut_analysis, _) = analyze_with_target(
        r#"
space DirectSlots(unsigned n) { axis unsigned slot ∈ exclusive n }
fn bad() → unsigned {
    mut unsigned n ← 2
    return DirectSlots(n).length()
}
"#,
        Target::MirClif,
    );
    assert!(
        mut_analysis
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::SpaceFamilyWitnessMismatch)),
        "expected E2053 for mutable witness, got: {:?}",
        mut_analysis.diagnostics
    );

    // 3. Ragged capacity() / shape() refused with E2052.
    for ragged_src in [
        r#"
space Triangle {
    axis unsigned row ∈ exclusive 4
    axis unsigned col ∈ exclusive row
}
fn bad() → unsigned { return Triangle.capacity() }
"#,
        r#"
space Triangle {
    axis unsigned row ∈ exclusive 4
    axis unsigned col ∈ exclusive row
}
fn bad() → void { let list<unsigned> sh ← Triangle.shape() }
"#,
    ] {
        let (analysis, _) = analyze_with_target(ragged_src, Target::MirClif);
        assert!(
            analysis
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::SpaceFamilyLiveUnsupported)),
            "expected E2052 for:\n{ragged_src}\ngot: {:?}",
            analysis.diagnostics
        );
    }

    // 4. Non-host source emitter targets explicitly refuse live bound-family execution with E2052.
    let host_src = r#"
space DirectSlots(unsigned n) { axis unsigned slot ∈ exclusive n }
fn len(unsigned n) → unsigned { return DirectSlots(n).length() }
"#;
    for target in [Target::HirC, Target::HirRust, Target::HirGo] {
        let (analysis, _) = analyze_with_target(host_src, target);
        assert!(
            analysis
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::SpaceFamilyLiveUnsupported)),
            "expected E2052 for target {target:?}, got: {:?}",
            analysis.diagnostics
        );
    }
}

#[test]
fn symbolic_size_arithmetic_in_specialized_applied_loop_source_does_not_ice() {
    let source = r#"
space Team {
    axis unsigned id ∈ exclusive 3
    fn max_slots() → unsigned ∴ id + 2
}

space Worker<size Max>(point<Team> t) {
    axis unsigned slot ∈ exclusive (Max + 1)
    with slot ≺ t.max_slots()
}

fn demo<size Max>(point<Team> t) → unsigned {
    mut unsigned cnt ← 0
    for from Worker<size Max>(t) let p {
        cnt ← cnt + 1
    }
    return cnt
}
"#;
    // Must not panic with a dangling IndexId ICE; readonly specialization returns
    // an explicit MirError::not_yet for compound symbolic arithmetic.
    let res = super::super::space::tests::try_lower_source_to_mir(source, crate::lower::MirLoweringOptions::default());
    let errors = match res {
        Err(errs) => errs,
        Ok(_) => panic!("expected explicit MirError for unspecialized symbolic Max + 1"),
    };
    assert!(
        !errors.is_empty(),
        "expected non-empty MirError list for compound symbolic size arithmetic"
    );
    assert!(
        errors
            .iter()
            .any(|e| e.message.contains("symbolic size arithmetic")),
        "expected explicit symbolic size arithmetic refusal, got: {errors:?}"
    );
}

#[test]
fn pure_size_specialized_loop_source_lowers_and_executes_without_silent_none() {
    let lowered = lower_source_to_mir(
        r#"
space Grid<size N> {
    axis unsigned i ∈ exclusive N
}

fn demo() {
    mut unsigned cnt ← 0
    mut unsigned total ← 0
    for from Grid<size 4> let p {
        cnt ← cnt + 1
        total ← total + p.i
    }
    assert cnt ≡ 4
    assert total ≡ 6
}
"#,
    );
    let demo = find_mir_function(&lowered, "demo");
    let stdout = crate::clif_jit_test::run_clif_jit_function(&lowered.validated, &lowered.interner, demo.id);
    assert!(stdout.is_empty());

    // Direct specialized non-family dependent-axis declaration without value args
    // must report an explicit MirError rather than failing silently.
    let dep_res = super::super::space::tests::try_lower_source_to_mir(
        r#"
space SymTriangle<size N> {
    axis unsigned row ∈ exclusive N
    axis unsigned col ∈ exclusive row
}

fn demo<size N>() {
    for from SymTriangle<size N> let p {
        assert p.col ≺ p.row
    }
}
"#,
        crate::lower::MirLoweringOptions::default(),
    );
    let errors = match dep_res {
        Err(errs) => errs,
        Ok(_) => panic!("expected explicit MirError for unspecialized SymTriangle<size N>"),
    };
    assert!(!errors.is_empty(), "expected explicit diagnostic instead of silent None");
}
