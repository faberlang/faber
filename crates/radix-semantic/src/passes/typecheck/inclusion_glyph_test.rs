//! Typecheck and HIR lowering coverage for set inclusion glyphs (`⊂`, `⊆`, `⊃`, `⊇`).
//!
//! All four glyphs admit only matching-element `copia<T>` pairs, lower to the
//! canonical set intrinsics (`subset`, `subseteq`, `supset`, `supseteq`) with
//! `HirExprMarkKind::Glyph`, and reject non-set or mismatched-element operands
//! with structured `SEM010` issues (`inclusion_requires_set`,
//! `inclusion_operand_type_mismatch`).

use crate::locale::LocalePack;
use crate::{PassConfig, SemanticErrorKind};
use radix_diagnostics::{DiagnosticArg, DiagnosticId};
use radix_hir::{HirExprMarkKind, HirExpressionKind, HirItemKind, HirStatementKind};

fn en_pack() -> LocalePack {
    let path = crate::locale::workspace_locale_pack_path("en");
    LocalePack::from_toml_path(&path).expect("installed en pack should load")
}

fn analyze_en(source: &str) -> crate::test_support::AnalyzedFixture {
    let mut config = PassConfig::base();
    config.locale_pack = Some(en_pack());
    crate::test_support::analyze_source_with_config(source, config)
}

fn assert_rejects_inclusion_id(source: &str, expected: DiagnosticId, op: &str) {
    let result = analyze_en(source);
    assert!(
        !result.is_ok(),
        "expected typecheck rejection ({expected:?} for `{op}`), but source was accepted:\n{source}"
    );
    let op_arg = DiagnosticArg::new("op", op);
    assert!(
        result.diagnostics.iter().any(|diag| {
            diag.is_error()
                && diag.kind == SemanticErrorKind::TypeMismatch
                && diag.diagnostic_id == Some(expected)
                && diag.args.contains(&op_arg)
        }),
        "expected TypeMismatch (SEM010) diagnostic {expected:?} with op `{op}`, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn set_inclusion_glyphs_lower_to_canonical_methods_with_glyph_mark() {
    let source = r"fn check(set<signed> a, set<signed> b) → bool {
    let bool s1 ← a ⊂ b
    let bool s2 ← a ⊆ b
    let bool s3 ← a ⊃ b
    let bool s4 ← a ⊇ b
    return s1 and s2 and s3 and s4
}";
    let unit = analyze_en(source);
    assert!(
        unit.is_ok(),
        "expected valid set inclusion glyphs: {:?}",
        unit.diagnostics
    );

    let hir = unit.hir.as_ref().expect("analyzed HIR");
    let func = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(func) => Some(func),
            _ => None,
        })
        .expect("function item");
    let body = func.body.as_ref().expect("function body");

    let expected = ["subset", "subseteq", "supset", "supseteq"];
    let mut found = Vec::new();
    for stmt in &body.statements {
        if let HirStatementKind::Local(local) = &stmt.kind
            && let Some(init) = &local.init
            && let HirExpressionKind::MethodCall(_, method_name, type_args, args, _) = &init.kind
        {
            assert!(type_args.is_empty());
            assert_eq!(args.len(), 1);
            assert!(
                unit.presentation
                    .exprs
                    .has_mark(init.id, HirExprMarkKind::Glyph),
                "expected Glyph mark on lowered inclusion expression"
            );
            found.push(unit.interner.resolve(*method_name));
        }
    }
    assert_eq!(found, expected);
}

#[test]
fn set_inclusion_glyphs_accept_aliases_refs_generics_and_empty_peer() {
    let source = r"type IntSet = set<signed>

fn generic_sub<T>(set<T> a, set<T> b) → bool {
    return a ⊂ b and a ⊆ b and b ⊃ a and b ⊇ a
}

fn mixed(IntSet a, set<signed> b) → bool {
    ref set<signed> r ← a
    return r ⊆ b and empty ⊆ b and a ⊇ empty
}";
    let unit = analyze_en(source);
    assert!(
        unit.is_ok(),
        "expected valid set inclusion variants: {:?}",
        unit.diagnostics
    );
}

#[test]
fn set_inclusion_glyphs_reject_non_set_operands() {
    let cases = [
        (
            "fn f(list<signed> a, list<signed> b) → bool { return a ⊂ b }",
            "⊂",
        ),
        (
            "fn f(set<signed> a, list<signed> b) → bool { return a ⊆ b }",
            "⊆",
        ),
        ("fn f(set<signed> a) → bool { return a ⊆ [1, 2] }", "⊆"),
        ("fn f(set<signed> a) → bool { return [1, 2] ⊆ a }", "⊆"),
        ("fn f(string a, string b) → bool { return a ⊃ b }", "⊃"),
        ("fn f(signed a, signed b) → bool { return a ⊇ b }", "⊇"),
        (
            "fn f(map<string, signed> a, map<string, signed> b) → bool { return a ⊆ b }",
            "⊆",
        ),
        (
            "fn f(set<signed> ∪ none a, set<signed> b) → bool { return a ⊆ b }",
            "⊆",
        ),
        (
            "fn f(set<signed> a, set<signed> ∪ none b) → bool { return a ⊇ b }",
            "⊇",
        ),
        ("fn f() → bool { return empty ⊆ 1 }", "⊆"),
        ("fn f() → bool { return empty ⊂ [1, 2] }", "⊂"),
        ("fn f() → bool { return 1 ⊆ empty }", "⊆"),
        ("fn f() → bool { return [1, 2] ⊇ empty }", "⊇"),
        (
            r"class Box {
    let signed n
    fn subset(Box other) → bool { return self.n ≺ other.n }
}
fn f(Box a, Box b) → bool { return a ⊂ b }",
            "⊂",
        ),
    ];

    for (source, op) in cases {
        assert_rejects_inclusion_id(source, DiagnosticId::InclusionRequiresSet, op);
    }
}

#[test]
fn set_inclusion_glyphs_reject_untyped_empty_pair() {
    let result = analyze_en("fn f() → bool { return empty ⊆ empty }");
    assert!(
        !result.is_ok(),
        "expected untyped `empty ⊆ empty` to be rejected"
    );
}

#[test]
fn inclusion_marker_parser_rejects_unknown_suffixes() {
    use super::ops::InclusionOp;

    assert_eq!(
        InclusionOp::from_marker("__faber_glyph_inclusion:subset"),
        Some(InclusionOp::Subset)
    );
    assert_eq!(
        InclusionOp::from_marker("__faber_glyph_inclusion:subseteq"),
        Some(InclusionOp::SubsetEq)
    );
    assert_eq!(
        InclusionOp::from_marker("__faber_glyph_inclusion:supset"),
        Some(InclusionOp::Supset)
    );
    assert_eq!(
        InclusionOp::from_marker("__faber_glyph_inclusion:supseteq"),
        Some(InclusionOp::SupsetEq)
    );
    assert_eq!(
        InclusionOp::from_marker("__faber_glyph_inclusion:unknown"),
        None
    );
    assert_eq!(InclusionOp::from_marker("subseteq"), None);
}

#[test]
fn set_inclusion_glyphs_reject_mismatched_set_element_types() {
    let cases = [
        (
            "fn f(set<signed> a, set<string> b) → bool { return a ⊂ b }",
            "⊂",
        ),
        (
            "fn f(set<signed> a, set<string> b) → bool { return a ⊆ b }",
            "⊆",
        ),
        ("fn f(set<i32> a, set<i64> b) → bool { return a ⊃ b }", "⊃"),
        (
            "fn f(set<signed> a, set<f64> b) → bool { return a ⊇ b }",
            "⊇",
        ),
    ];

    for (source, op) in cases {
        assert_rejects_inclusion_id(source, DiagnosticId::InclusionOperandTypeMismatch, op);
    }
}

#[test]
fn range_inclusion_glyphs_lower_to_canonical_methods_with_glyph_mark() {
    let source = r"fn check(range<signed> a, range<signed> b) → bool {
    let bool s1 ← a ⊂ b
    let bool s2 ← a ⊆ b
    let bool s3 ← a ⊃ b
    let bool s4 ← a ⊇ b
    return s1 and s2 and s3 and s4
}";
    let unit = analyze_en(source);
    assert!(
        unit.is_ok(),
        "expected valid range inclusion glyphs: {:?}",
        unit.diagnostics
    );

    let hir = unit.hir.as_ref().expect("analyzed HIR");
    let func = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(func) => Some(func),
            _ => None,
        })
        .expect("function item");
    let body = func.body.as_ref().expect("function body");

    let expected = ["subset", "subseteq", "supset", "supseteq"];
    let mut found = Vec::new();
    for stmt in &body.statements {
        if let HirStatementKind::Local(local) = &stmt.kind
            && let Some(init) = &local.init
            && let HirExpressionKind::MethodCall(_, method_name, type_args, args, _) = &init.kind
        {
            assert!(type_args.is_empty());
            assert_eq!(args.len(), 1);
            assert!(
                unit.presentation
                    .exprs
                    .has_mark(init.id, HirExprMarkKind::Glyph),
                "expected Glyph mark on lowered range inclusion expression"
            );
            found.push(unit.interner.resolve(*method_name));
        }
    }
    assert_eq!(found, expected);
}

#[test]
fn range_inclusion_methods_and_glyphs_accept_matching_bounds_and_aliases() {
    let source = r"type Span = range<signed>

fn check(Span a, range<signed> b, range<u8> u1, range<u8> u2) → bool {
    let bool g ← (1 ‥ 5) ⊆ (0 ‥ 10) and a ⊂ b and b ⊃ a and a ⊇ b
    let bool m ← a.subset(b) and a.subseteq(b) and b.supset(a) and b.supseteq(a)
    let bool u ← u1 ⊆ u2 and u1.subset(u2)
    return g and m and u
}";
    let unit = analyze_en(source);
    assert!(
        unit.is_ok(),
        "expected valid range inclusion methods and glyphs: {:?}",
        unit.diagnostics
    );
}

#[test]
fn range_inclusion_glyphs_reject_mismatched_bounds_and_mixed_set_range() {
    let cases = [
        (
            "fn f(range<i32> a, range<i64> b) → bool { return a ⊂ b }",
            "⊂",
        ),
        (
            "fn f(range<i64> a, range<i32> b) → bool { return a ⊆ b }",
            "⊆",
        ),
        (
            "fn f(range<signed> a, range<u8> b) → bool { return a ⊃ b }",
            "⊃",
        ),
        (
            "fn f(set<signed> a, range<signed> b) → bool { return a ⊆ b }",
            "⊆",
        ),
        (
            "fn f(range<signed> a, set<signed> b) → bool { return a ⊇ b }",
            "⊇",
        ),
    ];
    for (source, op) in cases {
        assert_rejects_inclusion_id(source, DiagnosticId::InclusionOperandTypeMismatch, op);
    }
}

#[test]
fn range_inclusion_methods_reject_mismatched_bounds() {
    for source in [
        "fn f(range<i32> a, range<i64> b) → bool { return a.subseteq(b) }",
        "fn f(range<i64> a, range<i32> b) → bool { return a.subset(b) }",
        "fn f(range<signed> a, range<u8> b) → bool { return a.supseteq(b) }",
    ] {
        let result = analyze_en(source);
        assert!(
            !result.is_ok(),
            "expected mismatched range method rejection:\n{source}"
        );
        assert!(
            result.diagnostics.iter().any(|diag| {
                diag.is_error()
                    && diag.kind == SemanticErrorKind::TypeMismatch
                    && diag.diagnostic_id == Some(DiagnosticId::SemanticArgumentTypeMismatch)
            }),
            "expected SemanticArgumentTypeMismatch, got: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn range_inclusion_rejects_stepped_ranges_for_glyphs_and_methods() {
    let cases = [
        "fn f() → bool { return (0 … 10 step 2) ⊆ (0 … 10) }",
        "fn f() → bool { return (0 … 10) ⊇ (0 … 10 step 2) }",
        "fn f() → bool { return (0 … 10 step 2) ⊂ (0 … 10 step 2) }",
        "fn f() → bool { return (0 … 10 step 2).subseteq(0 … 10) }",
        "fn f() → bool { return (0 … 10).supseteq(0 … 10 step 2) }",
    ];
    for source in cases {
        let result = analyze_en(source);
        assert!(
            !result.is_ok(),
            "expected stepped range inclusion rejection:\n{source}"
        );
        assert!(
            result.diagnostics.iter().any(|diag| {
                diag.is_error()
                    && diag.kind == SemanticErrorKind::TypeMismatch
                    && diag.diagnostic_id == Some(DiagnosticId::IntervalValueStepUnsupported)
            }),
            "expected IntervalValueStepUnsupported for `{source}`, got: {:?}",
            result.diagnostics
        );
    }
}
