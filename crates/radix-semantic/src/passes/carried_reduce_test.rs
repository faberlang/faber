#![cfg(feature = "private-tests")]
//! Semantic lowering, typing, return-path, and purity tests for carried-state reductions.

use crate::catalog_semantic::semantic_spec;
use crate::locale::LocalePack;
use crate::test_support::{AnalyzedFixture, analyze_source_la, analyze_source_with_config};
use crate::{PassConfig, SemanticError};
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{HirExpression, HirExpressionKind, HirStatement, HirStatementKind};
use radix_target::Target;

fn analyze_source_en(source: &str) -> AnalyzedFixture {
    let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("load English locale pack");
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(pack);
    analyze_source_with_config(source, config)
}

fn assert_ok_en(source: &str) {
    let result = analyze_source_en(source);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
}

fn assert_ok_la(source: &str) {
    let result = analyze_source_la(source);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
}

fn has_code_and_id(diag: &SemanticError, code: &str, expected: DiagnosticId) -> bool {
    semantic_spec(diag.kind).code == code && diag.diagnostic_id == Some(expected)
}

fn assert_code_id_la(source: &str, code: &str, expected: DiagnosticId) {
    let result = analyze_source_la(source);
    assert!(
        result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .any(|d| has_code_and_id(d, code, expected)),
        "expected {code} {expected:?}, got: {:?}",
        result.diagnostics
    );
}

fn assert_code_id_en(source: &str, code: &str, expected: DiagnosticId) {
    let result = analyze_source_en(source);
    assert!(
        result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .any(|d| has_code_and_id(d, code, expected)),
        "expected {code} {expected:?}, got: {:?}",
        result.diagnostics
    );
}

fn assert_effect_reason_la(source: &str, reason: &str) {
    let result = analyze_source_la(source);
    assert!(
        result.diagnostics.iter().filter(|d| d.is_error()).any(|d| {
            has_code_and_id(d, "SEM010", DiagnosticId::ReductionBodyEffect)
                && d.args
                    .iter()
                    .any(|a| a.name == "reason" && a.value == reason)
        }),
        "expected SEM010:reducta_body_effect reason={reason}, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn carried_reduce_lockstep_sources_lower_through_the_lockstep_node() {
    let fixture = analyze_source_la(
        r"
functio plica(lista<signatus> xs, lista<signatus> ys) → signatus {
    redde reducta ex [1, 2, 3] cum [10, 20, 30] fer 0 ut acc sit x cum y {
        si x ≡ 3 {
            siste
        }
        redde acc + x * y
    }
}
",
    );
    let errors: Vec<_> = fixture
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .collect();
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");

    #[derive(Default)]
    struct NestProbe {
        carried: usize,
        lockstep_sources: Option<usize>,
        lockstep_in_carried: bool,
    }
    impl HirVisitor for NestProbe {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::CarriedReduce { nest, .. } = &expr.kind {
                self.carried += 1;
                if let HirExpressionKind::ForLockstep { sources, .. } = &nest.kind {
                    self.lockstep_in_carried = true;
                    self.lockstep_sources = Some(sources.len());
                }
            }
            walk_expr(self, expr);
        }
    }

    let mut probe = NestProbe::default();
    let hir = fixture.hir.as_ref().expect("lowered HIR");
    radix_hir::visit::walk_program(&mut probe, hir);
    assert_eq!(probe.carried, 1);
    assert!(
        probe.lockstep_in_carried,
        "lockstep head must keep its node"
    );
    assert_eq!(probe.lockstep_sources, Some(2));
}

#[test]
fn carried_reduce_lockstep_mismatch_is_refused_at_check_time() {
    assert_code_id_la(
        r"
functio plica() → signatus {
    redde reducta ex [1, 2] cum [10, 20, 30] fer 0 ut acc sit x cum y {
        redde acc + x * y
    }
}
",
        "SEM010",
        DiagnosticId::ForLoopLockstepLengthMismatch,
    );
}

#[test]
fn carried_reduce_lockstep_unproven_lengths_are_refused_at_check_time() {
    assert_code_id_la(
        r"
functio plica(lista<signatus> xs, lista<signatus> ys) → signatus {
    redde reducta ex xs cum ys fer 0 ut acc sit x cum y {
        redde acc + x * y
    }
}
",
        "SEM010",
        DiagnosticId::ForLoopLockstepLengthUnproven,
    );
}

#[test]
fn carried_reduce_lockstep_tensor_alias_is_refused_as_storage_unproven() {
    assert_code_id_la(
        r"
functio plica(tensor<signatus, [3]> xs) → signatus {
    redde reducta ex xs cum xs fer 0 ut acc sit x cum y {
        redde acc + x * y
    }
}
",
        "SEM010",
        DiagnosticId::LaneIndependenceUnproven,
    );
}

#[test]
fn carried_reduce_lockstep_equal_shape_distinct_tensors_are_admitted() {
    assert_ok_la(
        r"
functio plica(tensor<signatus, [3]> xs, tensor<signatus, [3]> ys) → signatus {
    redde reducta ex xs cum ys fer 0 ut acc sit x cum y {
        redde acc + x * y
    }
}
",
    );
}

#[test]
fn carried_reduce_joined_range_head_lowers_through_the_lockstep_node() {
    let fixture = analyze_source_la(
        r"
functio plica() → signatus {
    redde reducta ante 4 cum usque 3 fer 0 ut acc sit i cum j {
        redde acc + i + j
    }
}
",
    );
    let errors: Vec<_> = fixture
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .collect();
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");

    #[derive(Default)]
    struct NestProbe {
        carried: usize,
        range_lockstep_in_carried: bool,
        lockstep_sources: Option<usize>,
    }
    impl HirVisitor for NestProbe {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::CarriedReduce { nest, .. } = &expr.kind {
                self.carried += 1;
                if let HirExpressionKind::ForLockstep { sources, .. } = &nest.kind {
                    self.range_lockstep_in_carried = sources
                        .iter()
                        .all(|source| matches!(source.kind, HirExpressionKind::Range { .. }));
                    self.lockstep_sources = Some(sources.len());
                }
            }
            walk_expr(self, expr);
        }
    }

    let mut probe = NestProbe::default();
    let hir = fixture.hir.as_ref().expect("lowered HIR");
    radix_hir::visit::walk_program(&mut probe, hir);
    assert_eq!(probe.carried, 1);
    assert!(
        probe.range_lockstep_in_carried,
        "joined range head must keep its aligned sources: {:?}",
        probe.lockstep_sources
    );
    assert_eq!(probe.lockstep_sources, Some(2));
}

#[test]
fn carried_reduce_joined_range_lengths_are_refused_at_check_time() {
    assert_code_id_la(
        r"
functio plica() → signatus {
    redde reducta ante 4 cum usque 2 fer 0 ut acc sit i cum j {
        redde acc + i + j
    }
}
",
        "SEM010",
        DiagnosticId::ForLoopLockstepLengthMismatch,
    );
    assert_code_id_la(
        r"
functio plica(signatus m, signatus n) → signatus {
    redde reducta ab 0‥m cum 0‥n fer 0 ut acc sit i cum j {
        redde acc + i + j
    }
}
",
        "SEM010",
        DiagnosticId::ForLoopLockstepLengthUnproven,
    );
}

#[test]
fn carried_reduce_mixed_source_lengths_are_checked() {
    let result = analyze_source_la(
        r"
functio plica() → signatus {
    redde reducta ex [1, 2] cum ante 0 fer 0 ut acc sit i cum j {
        redde acc + i + j
    }
}
",
    );
    assert!(
        result.diagnostics.iter().any(|d| d.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch)),
        "expected the length mismatch, got: {:?}",
        result.diagnostics
    );
    let dynamic = analyze_source_la(
        r"
functio plica(lista<signatus> xs) → signatus {
    redde reducta ex xs cum ante 3 fer 0 ut acc sit i cum j {
        redde acc + i + j
    }
}
",
    );
    assert!(
        dynamic.diagnostics.iter().any(|d| d.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthUnproven)),
        "expected the remaining dynamic-length refusal, got: {:?}",
        dynamic.diagnostics
    );
}

#[test]
fn carried_reduce_joined_range_head_lowers_in_english_too() {
    assert_ok_en(
        r"
fn aligned() → signed {
    return reduce exclusive 4 with inclusive 3 carry 0 as acc let i with j {
        return acc + i * j
    }
}

fn nested_then_aligned() → signed {
    return reduce exclusive 3, exclusive 3 with inclusive 2 carry 0 as acc let i, j with k {
        return acc + i + j + k
    }
}
",
    );
    assert_code_id_en(
        r"
fn unequal() → signed {
    return reduce exclusive 4 with inclusive 2 carry 0 as acc let i with j {
        return acc + i + j
    }
}
",
        "SEM010",
        DiagnosticId::ForLoopLockstepLengthMismatch,
    );
}

#[test]
fn carried_reduce_builds_hir_node_with_levels_state_ty_next_and_stop() {
    let fixture = analyze_source_la(
        r"
functio plica(lista<lista<signatus>> grid) → signatus {
    redde reducta ex grid, ex row fer 0 ut totum sit row, cell {
        si cell ≡ 0 ergo siste
        redde totum + cell
    }
}
",
    );
    let errors: Vec<_> = fixture
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .collect();
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");

    #[derive(Default)]
    struct ShapeProbe {
        levels: Option<usize>,
        has_state_ty: bool,
        next_count: usize,
        stop_count: usize,
    }
    impl HirVisitor for ShapeProbe {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::CarriedReduce {
                levels, state_ty, ..
            } = &expr.kind
            {
                self.levels = Some(*levels);
                self.has_state_ty = state_ty.is_some();
            }
            walk_expr(self, expr);
        }
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            match &stmt.kind {
                HirStatementKind::ReduceNext(_) => self.next_count += 1,
                HirStatementKind::ReduceStop => self.stop_count += 1,
                _ => {}
            }
            walk_stmt(self, stmt);
        }
    }

    let mut probe = ShapeProbe::default();
    let hir = fixture.hir.as_ref().expect("lowered HIR");
    radix_hir::visit::walk_program(&mut probe, hir);
    assert_eq!(probe.levels, Some(2));
    assert!(probe.has_state_ty);
    assert_eq!(probe.next_count, 1);
    assert_eq!(probe.stop_count, 1);
}

#[test]
fn carried_reduce_admits_destination_nullable_state_and_return_null() {
    assert_ok_en(
        r"
fn find_or_clear(list<signed> xs) → signed ∪ none {
    let signed ∪ none result ← reduce from xs carry 0 as acc let x {
        if x ≡ 0 {
            return null
        }
        if x ≺ 0 {
            stop
        }
        return x
    }
    return result
}
",
    );
}

#[test]
fn carried_reduce_infers_state_from_initializer_when_no_destination() {
    assert_ok_en(
        r"
fn sum_all(list<signed> xs) → signed {
    let _ result ← reduce from xs carry 0 as total let x {
        return total + x
    }
    return result
}
",
    );
}

#[test]
fn carried_reduce_allows_nested_closure_return_inner_for_stop_and_break() {
    assert_ok_en(
        r"
fn nested(list<signed> xs) → signed {
    return reduce from xs carry 0 as acc let x {
        let (signed) → signed bump ← fn (signed v) → signed {
            return v + 1
        }
        for from [1, 2, 3] let step {
            if step ≡ 2 {
                break
            }
            if x ≺ 0 {
                stop
            }
        }
        return bump(acc) + x
    }
}
",
    );
}

#[test]
fn carried_reduce_allows_pure_local_and_recursive_helpers_and_local_mutation() {
    assert_ok_en(
        r"
fn fact(signed n) → signed {
    if n ≼ 1 {
        return 1
    }
    return n * fact(n - 1)
}

fn fold_pure(list<signed> xs) → signed {
    return reduce from xs carry 0 as acc let x {
        mut list<signed> local_buf ← [x]
        local_buf.append(fact(x))
        return acc + local_buf.length()
    }
}
",
    );
}

#[test]
fn carried_reduce_propagates_faults_and_failable_calls_like_for_body() {
    assert_ok_en(
        r#"
fn step(signed x) → signed ⇥ string {
    if x ≺ 0 {
        throw "neg"
    }
    return x + 1
}

fn fold_failable(list<signed> xs) → signed ⇥ string {
    return reduce from xs carry 0 as acc let x {
        if x ≡ 99 {
            throw "boom"
        }
        let signed y ← step(x)
        return acc + y
    }
}
"#,
    );
    assert_code_id_en(
        r#"
fn step(signed x) → signed ⇥ string {
    throw "neg"
}

fn fold_unhandled(list<signed> xs) → signed {
    return reduce from xs carry 0 as acc let x {
        let signed y ← step(x)
        return acc + y
    }
}
"#,
        "SEM011",
        DiagnosticId::FailableCallRequiresHandler,
    );
}

#[test]
fn carried_reduce_refuses_carry_mutation_as_immutable() {
    assert_code_id_en(
        r"
fn bad(list<signed> xs) → signed {
    return reduce from xs carry 0 as acc mut x {
        acc ← x
        return acc
    }
}
",
        "SEM020",
        DiagnosticId::ImmutableSecondAssignment,
    );
}

#[test]
fn carried_reduce_refuses_fallthrough() {
    assert_code_id_en(
        r"
fn bad(list<signed> xs) → signed {
    return reduce from xs carry 0 as acc let x {
        if x ≻ 0 {
            return acc + x
        }
    }
}
",
        "SEM033",
        DiagnosticId::ReductionCarryFallthrough,
    );
    assert_code_id_la(
        r"
functio mala(lista<signatus> xs) → signatus {
    redde reducta ex xs fer 0 ut acc sit x {
        si x ≻ 0 {
            redde acc + x
        }
    }
}
",
        "SEM033",
        DiagnosticId::ReductionCarryFallthrough,
    );
}

#[test]
fn carried_reduce_refuses_bare_return() {
    assert_code_id_en(
        r"
fn bad(list<signed> xs) → signed {
    return reduce from xs carry 0 as acc let x {
        if x ≡ 0 {
            return
        }
        return acc + x
    }
}
",
        "SEM010",
        DiagnosticId::ReductionCarryBareReturn,
    );
}

#[test]
fn carried_reduce_refuses_wrong_next_state_type() {
    assert_code_id_en(
        r#"
fn bad(list<signed> xs) → signed {
    return reduce from xs carry 0 as acc let x {
        return "wrong"
    }
}
"#,
        "SEM010",
        DiagnosticId::ReductionCarryNextType,
    );
}

#[test]
fn carried_reduce_refuses_direct_and_transitive_host_effects_and_outer_writes() {
    assert_effect_reason_la(
        r"
functio mala(lista<signatus> xs) → signatus {
    redde reducta ex xs fer 0 ut acc sit x {
        nota x
        redde acc + x
    }
}
",
        "host_io",
    );
    assert_effect_reason_la(
        r"
functio clama(signatus v) → signatus {
    nota v
    redde v
}

functio mala(lista<signatus> xs) → signatus {
    redde reducta ex xs fer 0 ut acc sit x {
        redde acc + clama(x)
    }
}
",
        "host_io",
    );
    assert_effect_reason_la(
        r"
functio mala(lista<signatus> xs) → signatus {
    varia signatus extra ← 0
    redde reducta ex xs fer 0 ut acc sit x {
        extra ← x
        redde acc + x
    }
}
",
        "outer_write",
    );
    assert_effect_reason_la(
        r"
functio mala(lista<signatus> xs) → signatus {
    varia lista<signatus> extra ← []
    redde reducta ex xs fer 0 ut acc sit x {
        extra.appende(x)
        redde acc + x
    }
}
",
        "outer_write",
    );
    // A helper calling the same mutating callee twice must preserve the callee's
    // summary on the second call site (where the outer mutable argument is passed).
    assert_effect_reason_la(
        r"
functio adde(varia lista<signatus> buf, signatus v) → vacuum {
    buf.appende(v)
}

functio bis(varia lista<signatus> extra, signatus v) → signatus {
    varia lista<signatus> local ← []
    adde(varia local, v)
    adde(varia extra, v)
    redde v
}

functio mala(lista<signatus> xs) → signatus {
    varia lista<signatus> extra ← []
    redde reducta ex xs fer 0 ut acc sit x {
        redde acc + bis(varia extra, x)
    }
}
",
        "outer_write",
    );
    // A recursive helper that swaps its mutable parameters must reach the fixed-point
    // summary and still catch an outer write through the swapped parameter.
    assert_effect_reason_la(
        r"
functio permuta(signatus n, varia lista<signatus> a, varia lista<signatus> b, signatus v) → signatus {
    si n ≼ 0 {
        b.appende(v)
        redde v
    }
    redde permuta(n - 1, varia b, varia a, v)
}

functio mala(lista<signatus> xs) → signatus {
    varia lista<signatus> extra ← []
    redde reducta ex xs fer 0 ut acc sit x {
        varia lista<signatus> local ← []
        redde acc + permuta(1, varia extra, varia local, x)
    }
}
",
        "outer_write",
    );
    // A recursive callee permuting more than 32 mutable parameters (called through a small
    // wrapper) must iterate to full convergence rather than stopping at a fixed cap.
    let n = 35usize;
    let params = (0..n)
        .map(|i| format!("varia lista<signatus> p{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let rotated = (1..n)
        .chain(std::iter::once(0))
        .map(|i| format!("varia p{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let locals = (1..n)
        .map(|i| format!("    varia lista<signatus> l{i} ← []\n"))
        .collect::<String>();
    let call_args = std::iter::once("varia extra".to_owned())
        .chain((1..n).map(|i| format!("varia l{i}")))
        .collect::<Vec<_>>()
        .join(", ");
    let long_cycle = format!(
        "
functio rota(signatus n, {params}, signatus v) → signatus {{
    si n ≼ 0 {{
        p{last}.appende(v)
        redde v
    }}
    redde rota(n - 1, {rotated}, v)
}}

functio involucrum(varia lista<signatus> extra, signatus v) → signatus {{
{locals}    redde rota(34, {call_args}, v)
}}

functio mala(lista<signatus> xs) → signatus {{
    varia lista<signatus> extra ← []
    redde reducta ex xs fer 0 ut acc sit x {{
        redde acc + involucrum(varia extra, x)
    }}
}}
",
        last = n - 1,
    );
    assert_effect_reason_la(&long_cycle, "outer_write");
}

#[test]
fn carried_reduce_refuses_stop_in_closure_in_filum_and_outside_carried() {
    assert_code_id_en(
        r"
fn bad(list<signed> xs) → signed {
    return reduce from xs carry 0 as acc let x {
        let (signed) → signed f ← fn (signed v) → signed {
            stop
            return v
        }
        return f(acc) + x
    }
}
",
        "SEM010",
        DiagnosticId::ReductionStopInClosure,
    );
    assert_code_id_en(
        r"
fn bad(tensor<signed, [4]> xs) → signed {
    return reduce from xs carry 0 as acc let x {
        for from xs at [i] thread lane let y {
            stop
        }
        return acc + x
    }
}
",
        "SEM010",
        DiagnosticId::ReductionStopInLane,
    );
    assert_code_id_en(
        r"
fn bad() → void {
    stop
}
",
        "SEM010",
        DiagnosticId::ReductionStopOutsideCarried,
    );
    assert_code_id_la(
        r"
functio mala() → vacuum {
    siste
}
",
        "SEM010",
        DiagnosticId::ReductionStopOutsideCarried,
    );
    // An in-scope local named `stop` stays an ordinary identifier outside carried bodies.
    assert_ok_en(
        r"
fn ok() → signed {
    let signed stop ← 7
    return stop
}
",
    );
}

#[test]
fn carried_reduce_refuses_break_and_continue_targeting_reduction() {
    assert_code_id_en(
        r"
fn bad(list<signed> xs) → signed {
    return reduce from xs carry 0 as acc let x {
        if x ≡ 0 {
            break
        }
        return acc + x
    }
}
",
        "SEM010",
        DiagnosticId::ReductionCarryBreakRefused,
    );
    // Even inside an outer `for` loop, `break` in a carried body still targets the reduction.
    assert_code_id_en(
        r"
fn bad_nested(list<signed> outer, list<signed> xs) → signed {
    mut signed sum ← 0
    for from outer let o {
        sum ← sum + reduce from xs carry o as acc let x {
            if x ≡ 0 {
                break
            }
            return acc + x
        }
    }
    return sum
}
",
        "SEM010",
        DiagnosticId::ReductionCarryBreakRefused,
    );
    assert_code_id_en(
        r"
fn bad_continue(list<signed> xs) → signed {
    return reduce from xs carry 0 as acc let x {
        if x ≡ 0 {
            continue
        }
        return acc + x
    }
}
",
        "SEM010",
        DiagnosticId::ReductionCarryContinueRefused,
    );
}

#[test]
fn reducta_lockstep_binder_conversio_typechecks_at_its_target() {
    assert_ok_la("incipit { sit _ x ← reducta via summa ante 16 sit j ↦ f32 ∴ j }");
    // A converted lockstep binder now checks like the primary one: the authored name
    // takes the conversion target's type, so the term is a float here and the joined
    // range head is refused later by target qualification, not by name resolution.
    let head = "reducta via summa ante 16 cum ante 16 sit j cum k ↦ f32 ∴ k";
    let source = format!("functio f() → fractus {{ redde {head} }}");
    assert_ok_la(&source);
    assert_ok_la("functio f() → signatus { redde reducta via summa ante 16 sit j ∴ j }");
}

#[test]
fn reducta_binder_conversio_recovery_scope() {
    let fixture = analyze_source_la(
        "functio f() → signatus { redde reducta via summa ante 16 sit j ↦ f32 ⊥ j ∴ j }",
    );
    assert!(
        fixture.diagnostics.iter().any(|d| has_code_and_id(
            d,
            "SEM001",
            DiagnosticId::UnknownIdentifier
        )),
        "recovery must not see its own binder: {:?}",
        fixture.diagnostics
    );

    let outer = analyze_source_la(
        "incipit { sit _ j ← 7 sit _ x ← reducta via summa ante 16 sit j ↦ signatus ⊥ j ∴ j }",
    );
    assert!(
        outer.diagnostics.iter().all(|d| !d.is_error()),
        "recovery should see the outer binding: {:?}",
        outer.diagnostics
    );
}

#[test]
fn reducta_binder_conversio_prelude_shape() {
    for (tail, converted) in [(" ↦ f32", true), ("", false)] {
        let source = format!("incipit {{ sit _ x ← reducta via summa ante 16 sit j{tail} ∴ j }}");
        let fixture = analyze_source_la(&source);
        assert!(
            fixture.diagnostics.iter().all(|d| !d.is_error()),
            "{:?}",
            fixture.diagnostics
        );
        #[derive(Default)]
        struct Probe(Vec<HirExpression>);
        impl HirVisitor for Probe {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if matches!(expr.kind, HirExpressionKind::Reduction { .. }) {
                    self.0.push(expr.clone());
                }
                walk_expr(self, expr);
            }
        }
        let mut probe = Probe::default();
        radix_hir::visit::walk_program(&mut probe, fixture.hir.as_ref().unwrap());
        assert_eq!(probe.0.len(), 1);
        let HirExpressionKind::Reduction {
            binding: Some(binding),
            raw_binding,
            prelude,
            body,
            ..
        } = &probe.0[0].kind
        else {
            panic!("reduction")
        };
        if converted {
            let raw = raw_binding.expect("raw binder");
            assert_ne!(raw.0, binding.0);
            assert_eq!(prelude.len(), 1);
            let HirStatementKind::Local(local) = &prelude[0].kind else {
                panic!("conversion local")
            };
            assert_eq!(local.def_id, binding.0);
            assert!(
                body.as_ref()
                    .unwrap()
                    .statements
                    .iter()
                    .all(|stmt| stmt.id != prelude[0].id)
            );
        } else {
            assert!(raw_binding.is_none());
            assert!(prelude.is_empty());
        }
    }
}

#[test]
fn reducta_binder_conversio_does_not_capture_synthetic_name() {
    fn inspect(name: &str) -> (u32, bool) {
        let source = format!(
            "incipit {{ sit _ {name} ← 7 sit _ x ← reducta via summa ante 16 sit j ↦ signatus ⊥ {name} ∴ j }}"
        );
        let fixture = analyze_source_la(&source);
        assert!(
            fixture.diagnostics.iter().all(|d| !d.is_error()),
            "{:?}",
            fixture.diagnostics
        );
        let entry = fixture.hir.as_ref().unwrap().entry.as_ref().unwrap();
        let HirStatementKind::Local(outer) = &entry.statements[0].kind else {
            panic!("outer")
        };
        #[derive(Default)]
        struct Probe(Vec<HirExpression>);
        impl HirVisitor for Probe {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if matches!(expr.kind, HirExpressionKind::Reduction { .. }) {
                    self.0.push(expr.clone());
                }
                walk_expr(self, expr);
            }
        }
        let mut probe = Probe::default();
        probe.visit_block(entry);
        let HirExpressionKind::Reduction {
            prelude,
            raw_binding: Some(raw),
            ..
        } = &probe.0[0].kind
        else {
            panic!("reduction")
        };
        let HirStatementKind::Local(local) = &prelude[0].kind else {
            panic!("conversion local")
        };
        let HirExpressionKind::Conversion {
            recovery: Some(recovery),
            ..
        } = &local.init.as_ref().unwrap().kind
        else {
            panic!("conversion")
        };
        (
            raw.0.0,
            matches!(recovery.kind, HirExpressionKind::Path(id) if id == outer.def_id),
        )
    }
    let (raw, _) = inspect("placeholder");
    let (again, captures_outer) = inspect(&format!("__reducta_raw_{raw}"));
    assert_eq!(raw, again);
    assert!(
        captures_outer,
        "recovery must refer to the authored outer binding"
    );
}

#[test]
fn carried_reduce_refuses_unbounded_record_field() {
    let fixture = analyze_source_en(
        r"
main {
    let record<history: list<signed>, count: signed> initial ← { history = [1], count = 0 }
    let record<history: list<signed>, count: signed> result ← reduce exclusive 3 carry initial as state let i {
        return { history = state.history, count = state.count + i }
    }
}
",
    );
    assert!(
        fixture.diagnostics.iter().any(|diag| {
            has_code_and_id(diag, "SEM010", DiagnosticId::ReductionCarryUnboundedTrace)
                && diag
                    .args
                    .iter()
                    .any(|arg| arg.name == "field" && arg.value == "history")
        }),
        "expected E1835 naming history, got: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn carried_reduce_record_field_bounds() {
    assert_code_id_en(
        r"
main {
    let record<history: list<signed, size 1 … ∞>> initial ← { history = [1] }
    let record<history: list<signed, size 1 … ∞>> result ← reduce exclusive 3 carry initial as state let i {
        return state
    }
}
",
        "SEM010",
        DiagnosticId::ReductionCarryUnboundedTrace,
    );
    assert_ok_en(
        r"
main {
    let record<history: list<signed, size 1 … 4>> initial ← { history = [1] }
    let record<history: list<signed, size 1 … 4>> result ← reduce exclusive 3 carry initial as state let i {
        return state
    }
}
",
    );
}

#[test]
fn carried_reduce_unbounded_record_field_la() {
    let result = analyze_source_la(
        r"
incipit {
    sit ratio<historia: lista<signatus>> initium ← { historia = [1] }
    sit ratio<historia: lista<signatus>> finis ← reducta ante 3 fer initium ut status sit i {
        redde status
    }
}
",
    );
    assert!(
        result.diagnostics.iter().any(|diag| {
            has_code_and_id(diag, "SEM010", DiagnosticId::ReductionCarryUnboundedTrace)
                && diag
                    .args
                    .iter()
                    .any(|arg| arg.name == "field" && arg.value == "historia")
        }),
        "expected E1835 naming historia, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn carried_reduce_unbounded_aliased_record_fields() {
    let result = analyze_source_en(
        r"
type History = list<signed>
type State = record<history: History, count: signed>
main {
    let State initial ← { history = [1], count = 0 }
    let State result ← reduce exclusive 3 carry initial as state let i {
        return state
    }
}
",
    );
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 1, "unexpected diagnostics: {errors:?}");
    assert!(has_code_and_id(
        errors[0],
        "SEM010",
        DiagnosticId::ReductionCarryUnboundedTrace
    ));
    assert!(
        errors[0]
            .args
            .iter()
            .any(|arg| arg.name == "field" && arg.value == "history")
    );
    assert_ok_en(
        r"
type History = list<signed, size 1 … 4>
type State = record<history: History, count: signed>
main {
    let State initial ← { history = [1], count = 0 }
    let State result ← reduce exclusive 3 carry initial as state let i {
        return state
    }
}
",
    );
}

#[test]
fn carried_reduce_generic_list_field_is_unbounded() {
    let result = analyze_source_en(
        r"
fn fold<T>(record<history: list<T>> initial) → record<history: list<T>> {
    return reduce exclusive 3 carry initial as state let i {
        return state
    }
}
main { }
",
    );
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 1, "unexpected diagnostics: {errors:?}");
    assert!(has_code_and_id(
        errors[0],
        "SEM010",
        DiagnosticId::ReductionCarryUnboundedTrace
    ));
    assert!(
        errors[0]
            .args
            .iter()
            .any(|arg| arg.name == "field" && arg.value == "history")
    );
    assert_ok_en(
        r"
fn fold<T>(record<history: list<T, size 1 … 4>> initial) → record<history: list<T, size 1 … 4>> {
    return reduce exclusive 3 carry initial as state let i {
        return state
    }
}
main { }
",
    );
}

#[test]
fn carried_reduce_checks_backward_companion_primal_effects() {
    assert_ok_en(
        r#"
@ radix { lane = "air" }
@ radix backward "loss_backward"
fn loss(tf32[2] x) → f32 {
    return x.sum()
}
fn helper(tf32[2] x) → tf32[2] {
    let _ gradients ← loss_backward(x, null, 1.0)
    return gradients[0]
}
fn fold(tf32[2] x) → tf32[2] {
    return reduce exclusive 2 carry x as state let i {
        return helper(state)
    }
}
fn direct(tf32[2] x) → tf32[2] {
    return reduce exclusive 2 carry x as state let i {
        let _ gradients ← loss_backward(state, null, 1.0)
        return gradients[0]
    }
}
"#,
    );
    assert_code_id_en(
        r#"
@ radix { lane = "air" }
@ radix backward "bad_backward"
fn bad(tf32[2] x) → f32 {
    print 1
    return x.sum()
}
fn fold(tf32[2] x) → tf32[2] {
    return reduce exclusive 2 carry x as state let i {
        let _ gradients ← bad_backward(state, null, 1.0)
        return gradients[0]
    }
}
"#,
        "SEM010",
        DiagnosticId::ReductionBodyEffect,
    );
    assert_code_id_en(
        r#"
fn fake_backward(signed x) → signed {
    print x
    return x
}
fn fold() → signed {
    return reduce exclusive 2 carry 0 as state let i {
        return fake_backward(state)
    }
}
"#,
        "SEM010",
        DiagnosticId::ReductionBodyEffect,
    );
}

#[test]
fn carried_record_backward_corpus_typechecks() {
    let case =
        include_str!("../../../../corpus/behavior/reduction/carried-record-backward/main.fab");
    let source = case
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    assert_ok_en(source);
}
