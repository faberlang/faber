//! A1: numeric `+`, `-`, `*`, and `/` on lists are elementwise.
//!
//! Dynamic list lengths typecheck here; A2 owns the runtime equal-length check.

use crate::Type;
use crate::locale::LocalePack;
use crate::test_support::{analyze_ok_la, assert_rejects_with_issue_la};
use radix_diagnostics::Diagnostic;
use radix_target::Target;

#[test]
fn numeric_list_multiplication_is_broadcast_not_repetition() {
    // The result remains a fresh list expression, not an integer repetition
    // count. A2 supplies the elementwise lowering; A1 only admits its type.
    let fixture = analyze_ok_la(
        r"incipit {
    sit lista<numerus> xs ← [1, 2]
    sit lista<numerus> scaled ← xs * 3
    nota scaled
}",
    );
    let entry = fixture.hir.as_ref().expect("entry HIR");
    let result_ty = entry
        .entry
        .as_ref()
        .expect("entry block")
        .statements
        .iter()
        .find_map(|statement| match &statement.kind {
            radix_hir::HirStatementKind::Local(local)
                if fixture.interner.resolve(local.name) == "scaled" =>
            {
                local.ty
            }
            _ => None,
        })
        .expect("scaled type");
    assert!(matches!(fixture.types.get(result_ty), Type::Array(_)));
}

#[test]
fn numeric_list_operator_law_is_localized_in_en_and_la() {
    let diagnostic = Diagnostic::error("SEM011")
        .with_code("SEM011")
        .with_arg("issue", "numeric_lista_operator_law")
        .with_arg("operator", "+");
    for (locale, expected) in [
        (
            "en",
            "numeric list operator + is elementwise; scalars broadcast on either side, lists must have equal length; use ↦ for explicit width conversion",
        ),
        (
            "la",
            "operator listae numericae + per elementa agit; scalaria utrimque propagantur, listae parem longitudinem requirunt; utere ↦ ad latitudinem convertendam",
        ),
    ] {
        let path = crate::locale::workspace_locale_pack_path(locale);
        let pack = LocalePack::from_toml_path(path).expect("locale pack");
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .expect("diagnostic template")
            .expect("SEM011 row");
        assert_eq!(rendered.message, expected, "locale {locale}");
    }
}

#[test]
fn numeric_list_operator_law_uses_rust_semantic_pipeline() {
    let result = crate::test_support::analyze_source_for_target_la(
        "functio addita(lista<numerus> a, lista<numerus> b) → lista<numerus> { redde a + b }",
        Target::HirRust,
    );
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

// ---- 2026-10-04 aggregate operator rulings --------------------------------

#[test]
fn list_arithmetic_diagnostics_are_localized_in_en_and_la() {
    let cases: [(&str, Vec<(&str, &str)>, &str, &str); 4] = [
        (
            "lista_multiply_requires_glyph",
            vec![],
            "list `*` list is unsupported; use ⊙ (elementwise)",
            "lista `*` lista non licet; utere ⊙ (elementwise)",
        ),
        (
            "lista_divide_requires_glyph",
            vec![],
            "list `/` list is unsupported; use ⊘ (elementwise, like `/`) or ÷ (elementwise true division)",
            "lista `/` lista non licet; utere ⊘ (elementwise, ut `/`) aut ÷ (divisio vera per elementa)",
        ),
        (
            "lista_scalar_required",
            vec![("operator", "%")],
            "list `%` list is unsupported; `%` takes a scalar on one side",
            "lista `%` lista non licet; `%` scalare ex una parte requirit",
        ),
        (
            "lista_capacity_mismatch",
            vec![("operator", "+"), ("lhs", "4"), ("rhs", "8")],
            "list `+` needs equal capacities; found capacity 4 and capacity 8",
            "lista `+` capacitates pares requirit; inventae sunt capacitas 4 et capacitas 8",
        ),
    ];
    for (issue, args, en, la) in cases {
        for (locale, expected) in [("en", en), ("la", la)] {
            let mut diagnostic = Diagnostic::error("SEM011")
                .with_code("SEM011")
                .with_arg("issue", issue);
            for (name, value) in &args {
                diagnostic = diagnostic.with_arg(name, *value);
            }
            let path = crate::locale::workspace_locale_pack_path(locale);
            let pack = LocalePack::from_toml_path(path).expect("locale pack");
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .expect("diagnostic template")
                .expect("SEM011 row");
            assert_eq!(rendered.message, expected, "{issue} in {locale}");
        }
    }
}

#[test]
fn list_bits_whole_equality_only_is_localized_in_en_and_la() {
    let diagnostic = Diagnostic::error("SEM011")
        .with_code("SEM011")
        .with_arg("issue", "lista_bits_whole_equality_only");
    for locale in ["en", "la"] {
        let path = crate::locale::workspace_locale_pack_path(locale);
        let pack = LocalePack::from_toml_path(path).expect("locale pack");
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .expect("diagnostic template")
            .expect("SEM011 row");
        assert!(
            rendered.message.contains(match locale {
                "en" => "whole-value equality only",
                _ => "aequalitatem totius valoris tantum",
            }),
            "{locale}: {}",
            rendered.message
        );
    }
}

// Need A5 (`approx-aggregate-named-reject`): `≈ ≉` over a list, set,
// map or other aggregate that is not a numeric tensor is a named check error,
// never an `invalid MIR` failure at run time.
#[test]
fn approx_over_non_numeric_lists_is_a_named_check_error() {
    for (element, glyph) in [("textus", "≈"), ("bivalens", "≉"), ("lista<numerus>", "≈")] {
        assert_rejects_with_issue_la(
            &format!(
                r"functio near(lista<{element}> a, lista<{element}> b) → bivalens {{
    redde a {glyph} b
}}"
            ),
            "approx_requires_numeric_operands",
        );
    }
}

#[test]
fn approx_requires_numeric_operands_is_localized_in_every_pack() {
    let diagnostic = Diagnostic::error("SEM011")
        .with_code("SEM011")
        .with_arg("issue", "approx_requires_numeric_operands")
        .with_arg("op", "≈")
        .with_arg("kind", "list");
    for locale in ["en", "la", "ar", "hi", "th-TH", "vi", "zh-Hans", "zh-Hant"] {
        let path = crate::locale::workspace_locale_pack_path(locale);
        let pack = LocalePack::from_toml_path(path).expect("locale pack");
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .expect("diagnostic template")
            .expect("SEM011 row");
        assert!(
            rendered.message.contains('≈') && !rendered.message.contains("{op}"),
            "{locale}: {}",
            rendered.message
        );
    }
}

#[test]
fn numeric_list_comparison_capacity_mismatch_adds_no_scalar_operand_diagnostic() {
    for glyph in ["≺", "≅"] {
        let source = format!(
            "functio mismatched(lista<numerus, magnitudo 4> a, lista<numerus, magnitudo 8> b) → lista<bivalens, magnitudo 4> {{
    redde a {glyph} b
}}"
        );
        let issues: Vec<String> = crate::test_support::analyze_and_get_diagnostics_la(&source)
            .iter()
            .filter(|err| err.is_error())
            .filter_map(|err| crate::test_support::issue(err).map(str::to_owned))
            .collect();
        assert_eq!(
            issues
                .iter()
                .filter(|issue| *issue == "lista_capacity_mismatch")
                .count(),
            1,
            "`{glyph}` over mismatched capacities: {issues:?}"
        );
        assert!(
            !issues
                .iter()
                .any(|issue| issue == "numeric_operands_required"),
            "`{glyph}` over mismatched capacities fell through to the scalar path: {issues:?}"
        );
    }
}
