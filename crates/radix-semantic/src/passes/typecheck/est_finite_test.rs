//! The float value class `finite` (la `finitus`) on `est` / `non est`.
//!
//! The target is not a type: it accepts a float scalar only and rewrites to
//! `x.abs() ≺ ∞` (negated for `non est`), so every tier and target lowers an
//! ordinary comparison instead of a type test.

use crate::test_support::{self, assert_accepts_la};

/// Analyze English source with the real workspace `en` reader pack.
fn analyze_en(source: &str) -> test_support::AnalyzedFixture {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack");
    assert_eq!(
        pack.type_binding_kind("finite"),
        Some(crate::locale::TypeBindingKind::ValueClass),
        "the en pack must spell the finite value class"
    );
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(pack);
    test_support::analyze_source_with_config(source, config)
}

#[test]
fn en_finite_and_not_finite_accept_f32_and_f64() {
    let result = analyze_en(
        r#"
fn classify(f64 value) → bool { return value is finite }
fn classify32(f32 value) → bool { return value is finite }
fn reject(f64 value) → bool { return value not is finite }
fn reject32(f32 value) → bool { return value not is finite }
main { }
"#,
    );
    let name = result.interner.lookup("finite").expect("finite interned");
    assert!(
        result.resolver.is_value_class_surface(name),
        "finite must be recorded as a value class"
    );
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn la_finitus_and_non_finitus_accept_f32_and_f64() {
    assert_accepts_la(
        r#"
functio classifica(f64 valor) → bivalens { redde valor est finitus }
functio classifica32(f32 valor) → bivalens { redde valor est finitus }
functio reice(f64 valor) → bivalens { redde valor non est finitus }
functio reice32(f32 valor) → bivalens { redde valor non est finitus }
incipit { tacet }
"#,
    );
}

#[test]
fn non_float_operand_is_refused_by_name() {
    let result = test_support::analyze_source_la(
        r#"
functio malus(numerus valor) → bivalens { redde valor est finitus }
incipit { tacet }
"#,
    );
    assert!(
        !result.is_ok(),
        "expected refusal, got: {:?}",
        result.diagnostics
    );
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|error| test_support::issue(error) == Some("est_finite_requires_float"))
        .expect("est_finite_requires_float");
    assert!(
        diagnostic
            .args
            .iter()
            .any(|arg| arg.name == "type" && !arg.value.is_empty()),
        "the refusal must name the operand type: {:?}",
        diagnostic.args
    );
}

#[test]
fn text_operand_is_refused_with_the_issue() {
    let result = test_support::analyze_source_la(
        r#"
functio malus(textus valor) → bivalens { redde valor est finitus }
incipit { tacet }
"#,
    );
    assert!(
        !result.is_ok(),
        "expected refusal, got: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|error| test_support::issue(error) == Some("est_finite_requires_float")),
        "got: {:?}",
        result.diagnostics
    );
}

#[test]
fn the_finite_test_rewrites_to_an_ordinary_comparison() {
    let result = test_support::analyze_source_la(
        r#"
functio classifica(f64 valor) → bivalens { redde valor est finitus }
incipit { tacet }
"#,
    );
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    let hir = result.hir.as_ref().expect("hir");
    let function = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(function) => Some(function.as_ref()),
            _ => None,
        })
        .expect("classify");
    let returned = function
        .body
        .as_ref()
        .expect("body")
        .statements
        .iter()
        .filter_map(|statement| match &statement.kind {
            radix_hir::HirStatementKind::Redde(Some(expression)) => Some(expression),
            _ => None,
        });
    let mut saw_comparison = false;
    for expression in returned {
        match &expression.kind {
            radix_hir::HirExpressionKind::Binary(radix_hir::HirBinOp::Lt, ..) => {
                saw_comparison = true;
            }
            radix_hir::HirExpressionKind::Literal(_) => {
                panic!("the finite test must not fold to a literal");
            }
            _ => {}
        }
    }
    assert!(saw_comparison, "finite must lower to a `<` comparison");
}
