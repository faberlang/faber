//! Typechecking, normalization, specialization, and evaluation tests for static
//! `spatium` / `space` membership predicates (`with` / `cum`, `without` / `sine`).
//!
//! Covers issue #3033 requirements:
//! - Conjunction of all `with` predicates and negated whole `without` predicates.
//! - #3018 reference `Patch<size Side>` grid at `Side = 16` and `Side = 6`.
//! - Precedence with conjunctions and disjunctions (`without a && b` is `!(a && b)`,
//!   `without a || b` is `!(a || b)`) and stacked `with`/`without` clauses.
//! - Derived spaces with inline `Refine` constraints and `PointConstruct` inline `Refine`.
//! - Rejection of calls (including `pure static` helpers), hidden runtime inputs,
//!   mutation, and non-Boolean predicates with exact diagnostics at offending spans.

use radix_diagnostics::DiagnosticId;
use radix_hir::{DefId, HirItemKind};
use radix_types::{SpaceAxisValue, SpaceDomainSpec, SpacePredicateEvalError, SpacePredicateExpr};

use super::test_support::{
    AnalyzedFixture, analyze_ok_la, analyze_source_la, analyze_source_with_config,
    args_have_no_legacy_message,
};
use crate::PassConfig;
use crate::locale::LocalePack;

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("workspace en locale pack")
}

fn analyze_source_en(source: &str) -> AnalyzedFixture {
    let mut config = PassConfig::for_checking();
    config.locale_pack = Some(en_pack());
    analyze_source_with_config(source, config)
}

fn analyze_ok_en(source: &str) -> AnalyzedFixture {
    let fixture = analyze_source_en(source);
    assert!(
        fixture.success(),
        "expected English source to analyze cleanly, got diagnostics: {:?}",
        fixture.result.diagnostics
    );
    fixture
}

fn space_def_id(fixture: &AnalyzedFixture, name: &str) -> DefId {
    let hir = fixture.result.hir.as_ref().expect("expected HIR");
    hir.items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(space) if fixture.interner.resolve(space.name) == name => {
                Some(item.def_id)
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("space `{name}` not found in HIR"))
}

fn space_spec<'a>(fixture: &'a AnalyzedFixture, name: &str) -> &'a SpaceDomainSpec {
    let def_id = space_def_id(fixture, name);
    fixture
        .result
        .types
        .space_domain(def_id)
        .unwrap_or_else(|| panic!("space domain spec `{name}` not found"))
}

fn expect_error_diag_at_snippet<'a>(
    fixture: &'a AnalyzedFixture,
    source: &str,
    id: DiagnosticId,
    expected_snippet: &str,
) -> &'a crate::SemanticError {
    let diag = fixture
        .result
        .diagnostics
        .iter()
        .find(|d| d.is_error() && d.diagnostic_id == Some(id))
        .unwrap_or_else(|| {
            panic!(
                "expected error diagnostic {id:?}, got: {:?}",
                fixture.result.diagnostics
            )
        });
    assert!(
        args_have_no_legacy_message(&diag.args),
        "space predicate diagnostic should use structured args without legacy prose: {:?}",
        diag.args
    );
    let actual_slice = &source[diag.span.start as usize..diag.span.end as usize];
    assert_eq!(
        actual_slice, expected_snippet,
        "diagnostic {id:?} span pointed at {actual_slice:?}, expected {expected_snippet:?}"
    );
    diag
}

#[test]
fn reference_patch_grid_evaluates_correctly_at_side_16_and_side_6() {
    let fixture = analyze_ok_en(
        r#"
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 2, 4]

    without edge ≡ 4 and channels ≡ 2
    with edge * 2 ≼ Side
}

space Patch16 = Patch<size 16>
space Patch6 = Patch<size 6>
"#,
    );

    // Unspecialized Patch<Side> still holds unbound `Side`.
    let patch = space_spec(&fixture, "Patch");
    assert_eq!(
        patch.eval_predicate(&[SpaceAxisValue::Int(2), SpaceAxisValue::Int(1)]),
        Err(SpacePredicateEvalError::UnboundSizeParam)
    );

    let edges = [2_i128, 4, 8];
    let channels = [1_i128, 2, 4];

    // At Side = 16, only the center point (edge = 4, channels = 2) is removed.
    let patch16 = space_spec(&fixture, "Patch16");
    let mut survivors_16 = Vec::new();
    for &e in &edges {
        for &c in &channels {
            let expected = !(e == 4 && c == 2) && (e * 2 <= 16);
            let actual = patch16
                .eval_predicate(&[SpaceAxisValue::Int(e), SpaceAxisValue::Int(c)])
                .expect("eval Patch16");
            assert_eq!(actual, expected, "mismatch at Side=16 for ({e}, {c})");
            if actual {
                survivors_16.push((e, c));
            }
        }
    }
    assert_eq!(
        survivors_16,
        vec![
            (2, 1),
            (2, 2),
            (2, 4),
            (4, 1),
            (4, 4),
            (8, 1),
            (8, 2),
            (8, 4),
        ]
    );

    // At Side = 6, only edge = 2 survives, with all three channel choices.
    let patch6 = space_spec(&fixture, "Patch6");
    let mut survivors_6 = Vec::new();
    for &e in &edges {
        for &c in &channels {
            let expected = !(e == 4 && c == 2) && (e * 2 <= 6);
            let actual = patch6
                .eval_predicate(&[SpaceAxisValue::Int(e), SpaceAxisValue::Int(c)])
                .expect("eval Patch6");
            assert_eq!(actual, expected, "mismatch at Side=6 for ({e}, {c})");
            if actual {
                survivors_6.push((e, c));
            }
        }
    }
    assert_eq!(survivors_6, vec![(2, 1), (2, 2), (2, 4)]);
}

#[test]
fn without_negates_whole_conjunction_and_disjunction_and_stacks_clauses() {
    let fixture = analyze_ok_en(
        r#"
space WithoutAnd {
    axis bool a ∈ [false, true]
    axis bool b ∈ [false, true]
    without a and b
}

space WithoutOr {
    axis bool a ∈ [false, true]
    axis bool b ∈ [false, true]
    without a or b
}

space PrecedenceMixed {
    axis bool a ∈ [false, true]
    axis bool b ∈ [false, true]
    axis bool c ∈ [false, true]
    without a or b and c
}

space Stacked {
    axis size x ∈ [1, 2, 3, 4]
    axis size y ∈ [1, 2, 3, 4]
    with x ≽ 2
    without x ≡ 3 and y ≡ 3
    without x ≡ 4 or y ≡ 1
    with (x + y) % 2 ≡ 0
}
"#,
    );

    let bools = [false, true];

    // `without a && b` is `!(a && b)`: [true, true, true, false].
    let without_and = space_spec(&fixture, "WithoutAnd");
    for &a in &bools {
        for &b in &bools {
            let actual = without_and
                .eval_predicate(&[SpaceAxisValue::Bool(a), SpaceAxisValue::Bool(b)])
                .expect("eval WithoutAnd");
            assert_eq!(actual, !(a && b), "WithoutAnd failed for ({a}, {b})");
        }
    }

    // `without a || b` is `!(a || b)`: [true, false, false, false].
    let without_or = space_spec(&fixture, "WithoutOr");
    for &a in &bools {
        for &b in &bools {
            let actual = without_or
                .eval_predicate(&[SpaceAxisValue::Bool(a), SpaceAxisValue::Bool(b)])
                .expect("eval WithoutOr");
            assert_eq!(actual, !(a || b), "WithoutOr failed for ({a}, {b})");
        }
    }

    // `without a || b && c` is `!(a || (b && c))`.
    let mixed = space_spec(&fixture, "PrecedenceMixed");
    for &a in &bools {
        for &b in &bools {
            for &c in &bools {
                let actual = mixed
                    .eval_predicate(&[
                        SpaceAxisValue::Bool(a),
                        SpaceAxisValue::Bool(b),
                        SpaceAxisValue::Bool(c),
                    ])
                    .expect("eval PrecedenceMixed");
                assert_eq!(
                    actual,
                    !(a || (b && c)),
                    "PrecedenceMixed failed for ({a}, {b}, {c})"
                );
            }
        }
    }

    // Stacked positive and negative clauses combine by conjunction in order.
    let stacked = space_spec(&fixture, "Stacked");
    let mut survivors = Vec::new();
    for x in 1_i128..=4 {
        for y in 1_i128..=4 {
            let expected =
                (x >= 2) && !(x == 3 && y == 3) && !(x == 4 || y == 1) && ((x + y) % 2 == 0);
            let actual = stacked
                .eval_predicate(&[SpaceAxisValue::Int(x), SpaceAxisValue::Int(y)])
                .expect("eval Stacked");
            assert_eq!(actual, expected, "Stacked failed for ({x}, {y})");
            if actual {
                survivors.push((x, y));
            }
        }
    }
    assert_eq!(survivors, vec![(2, 2), (2, 4)]);
}

#[test]
fn supports_latin_clauses_constants_membership_short_circuit_and_derived_refinements() {
    let fixture = analyze_ok_la(
        r#"
fixum magnitudo LIMIT = 8
fixum bivalens REQUIRE_EVEN = verum
fixum textus BLOCKED = "drop"

ordo Modus {
    Celer,
    Exactus
}

spatium Base<magnitudo Side> {
    axis magnitudo edge ∈ [0, 2, 4, 8]
    axis textus tag ∈ ["keep", "drop"]
    axis Modus modus ∈ [Modus.Celer, Modus.Exactus]

    cum edge ≢ 0 et Side % edge ≡ 0
    cum edge ≼ LIMIT
    sine REQUIRE_EVEN et (tag ≡ BLOCKED aut modus ≡ Modus.Exactus)
}

spatium Derived = Base<magnitudo 8> {
    cum tag ∈ ["keep", "other"]
    sine tag ≡ "drop"
    sine edge ≡ 8
}

spatium SymbolicDerived<magnitudo M> = Base<magnitudo 8> {
    cum edge ≼ M
}

spatium SymbolicDerived4 = SymbolicDerived<magnitudo 4>

spatium Unconstrained {
    axis magnitudo k ∈ [1, 2]
}
"#,
    );

    let unconstrained = space_spec(&fixture, "Unconstrained");
    assert_eq!(unconstrained.predicate, SpacePredicateExpr::bool(true));
    assert_eq!(
        unconstrained.eval_predicate(&[SpaceAxisValue::Int(1)]),
        Ok(true)
    );

    // Note short-circuit `edge != 0 && 8 % edge == 0`: when edge = 0, does not divide by zero!
    let derived = space_spec(&fixture, "Derived");
    let keep_sym = fixture.interner.lookup("keep").expect("keep");
    let drop_sym = fixture.interner.lookup("drop").expect("drop");
    let base_hir = fixture
        .result
        .hir
        .as_ref()
        .expect("hir")
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(s) if fixture.interner.resolve(s.name) == "Base" => Some(s),
            _ => None,
        })
        .expect("Base");
    let _ = base_hir;

    // Look up enum variant DefIds from resolver.
    let celer_def = fixture
        .result
        .resolver
        .lookup(fixture.interner.lookup("Modus").expect("Modus"))
        .and_then(|_| {
            // Evaluate with matching / non-matching enum variants from axis domain.
            match &derived.axes[2].domain {
                radix_types::SpaceAxisDomain::Values(vals) => {
                    Some((vals[0].clone(), vals[1].clone()))
                }
                _ => None,
            }
        })
        .expect("Modus variants");

    for &edge in &[0_i128, 2, 4, 8] {
        for &(tag_sym, is_drop) in &[(keep_sym, false), (drop_sym, true)] {
            for (modus_val, is_exact) in [(&celer_def.0, false), (&celer_def.1, true)] {
                let expected = (edge != 0 && 8 % edge == 0)
                    && (edge <= 8)
                    && !(true && (is_drop || is_exact))
                    && !is_drop
                    && !is_drop
                    && edge != 8;
                let actual = derived
                    .eval_predicate(&[
                        SpaceAxisValue::Int(edge),
                        SpaceAxisValue::Text(tag_sym),
                        modus_val.clone(),
                    ])
                    .expect("eval Derived");
                assert_eq!(actual, expected);
            }
        }
    }

    let sym4 = space_spec(&fixture, "SymbolicDerived4");
    assert_eq!(
        sym4.eval_predicate(&[
            SpaceAxisValue::Int(4),
            SpaceAxisValue::Text(keep_sym),
            celer_def.0.clone(),
        ]),
        Ok(true)
    );
    assert_eq!(
        sym4.eval_predicate(&[
            SpaceAxisValue::Int(8),
            SpaceAxisValue::Text(keep_sym),
            celer_def.0,
        ]),
        Ok(false)
    );
}

#[test]
fn rejects_calls_including_pure_static_helpers_with_span() {
    let pure_static_en = r#"
fn is_good(u64 x) pure static → bool {
    return x ≻ 2
}

space S {
    axis size edge ∈ [2, 4, 8]
    with is_good(edge)
}
"#;
    let res = analyze_source_en(pure_static_en);
    expect_error_diag_at_snippet(
        &res,
        pure_static_en,
        DiagnosticId::SpacePredicateCallForbidden,
        "is_good(edge)",
    );

    let pure_static_la = r#"
functio proba(u64 x) purus generis → bivalens {
    redde x ≻ 2
}

spatium S {
    axis magnitudo edge ∈ [2, 4, 8]
    cum edge ≡ 4 et proba(edge)
}
"#;
    let res_la = analyze_source_la(pure_static_la);
    expect_error_diag_at_snippet(
        &res_la,
        pure_static_la,
        DiagnosticId::SpacePredicateCallForbidden,
        "proba(edge)",
    );

    let method_call_en = r#"
space S {
    axis signed x ∈ [-2, 0, 2]
    with x.abs() ≡ 2
}
"#;
    let res_method = analyze_source_en(method_call_en);
    expect_error_diag_at_snippet(
        &res_method,
        method_call_en,
        DiagnosticId::SpacePredicateCallForbidden,
        "x.abs()",
    );

    let refine_point_call = r#"
fn ok(u64 x) pure static → bool {
    return x ≡ 4
}

space Base {
    axis size edge ∈ [2, 4]
}

fn make() → void {
    point<Base { with ok(edge) }> { edge ← 4 }
}
"#;
    let res_point = analyze_source_en(refine_point_call);
    expect_error_diag_at_snippet(
        &res_point,
        refine_point_call,
        DiagnosticId::SpacePredicateCallForbidden,
        "ok(edge)",
    );
}

#[test]
fn rejects_hidden_runtime_inputs_mutation_non_boolean_and_unsupported_with_spans() {
    let runtime_local = r#"
space Base {
    axis size edge ∈ [2, 4, 8]
}

fn make(u64 k) → void {
    let u64 limit ← 4
    point<Base { with edge ≼ limit }> { edge ← 2 }
}
"#;
    let res_local = analyze_source_en(runtime_local);
    expect_error_diag_at_snippet(
        &res_local,
        runtime_local,
        DiagnosticId::SpacePredicateRuntimeInput,
        "limit",
    );

    let runtime_param = r#"
space Base {
    axis size edge ∈ [2, 4, 8]
}

fn make(u64 runtime_limit) → void {
    point<Base { without edge ≻ runtime_limit }> { edge ← 2 }
}
"#;
    let res_param = analyze_source_en(runtime_param);
    expect_error_diag_at_snippet(
        &res_param,
        runtime_param,
        DiagnosticId::SpacePredicateRuntimeInput,
        "runtime_limit",
    );

    let runtime_global = r#"
mut u64 runtime_global ← 4

space S {
    axis size edge ∈ [2, 4]
    with edge ≼ runtime_global
}
"#;
    let res_global = analyze_source_en(runtime_global);
    expect_error_diag_at_snippet(
        &res_global,
        runtime_global,
        DiagnosticId::SpacePredicateRuntimeInput,
        "runtime_global",
    );

    let direct_assign = r#"
space S {
    axis size edge ∈ [2, 4, 8]
    with edge ← 4
}
"#;
    let res_assign = analyze_source_en(direct_assign);
    expect_error_diag_at_snippet(
        &res_assign,
        direct_assign,
        DiagnosticId::SpacePredicateMutationForbidden,
        "edge ← 4",
    );

    let paren_assign = r#"
space S {
    axis size edge ∈ [2, 4, 8]
    with (edge ← 4) ≡ 4
}
"#;
    let res_paren_assign = analyze_source_en(paren_assign);
    expect_error_diag_at_snippet(
        &res_paren_assign,
        paren_assign,
        DiagnosticId::SpacePredicateMutationForbidden,
        "(edge ← 4)",
    );

    let global_mutation = r#"
mut u64 runtime_val ← 2

space S {
    axis size edge ∈ [2, 4, 8]
    with (runtime_val ← 4) ≡ 4
}
"#;
    let res_global_mut = analyze_source_en(global_mutation);
    expect_error_diag_at_snippet(
        &res_global_mut,
        global_mutation,
        DiagnosticId::SpacePredicateMutationForbidden,
        "(runtime_val ← 4)",
    );

    let non_bool_arith = r#"
space S {
    axis size edge ∈ [2, 4, 8]
    with edge + 1
}
"#;
    let res_non_bool = analyze_source_en(non_bool_arith);
    expect_error_diag_at_snippet(
        &res_non_bool,
        non_bool_arith,
        DiagnosticId::SpacePredicateNotBoolean,
        "edge + 1",
    );

    let non_bool_literal = r#"
space S {
    axis size edge ∈ [2, 4, 8]
    without 4
}
"#;
    let res_non_bool_lit = analyze_source_en(non_bool_literal);
    expect_error_diag_at_snippet(
        &res_non_bool_lit,
        non_bool_literal,
        DiagnosticId::SpacePredicateNotBoolean,
        "4",
    );

    let non_bool_refine = r#"
space Base {
    axis size edge ∈ [2, 4, 8]
}
space Bad = Base {
    with edge
}
"#;
    let res_non_bool_refine = analyze_source_en(non_bool_refine);
    expect_error_diag_at_snippet(
        &res_non_bool_refine,
        non_bool_refine,
        DiagnosticId::SpacePredicateNotBoolean,
        "edge",
    );

    let unsupported_array = r#"
space S {
    axis size edge ∈ [2, 4, 8]
    with [edge] ≡ [2]
}
"#;
    let res_array = analyze_source_en(unsupported_array);
    expect_error_diag_at_snippet(
        &res_array,
        unsupported_array,
        DiagnosticId::SpacePredicateUnsupportedExpr,
        "[edge]",
    );
}
