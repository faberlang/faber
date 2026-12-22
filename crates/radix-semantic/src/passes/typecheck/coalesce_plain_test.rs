//! `coalesce` on a plain (never-none) left operand is refused by identity.
//!
//! `coalesce` supplies a value for an absent operand, so a plain left operand has
//! nothing to default. The refusal is `expression_type_mismatch`, the same identity
//! an incompatible pair reports; an optional or `none` left operand still coalesces.

use crate::PassConfig;
use crate::locale::LocalePack;
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn en_pack() -> LocalePack {
    let path = crate::locale::workspace_locale_pack_path("en");
    LocalePack::from_toml_path(&path).expect("installed en pack should load")
}

fn error_ids(source: &str) -> Vec<Option<DiagnosticId>> {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    let fixture = crate::test_support::analyze_source_with_config(source, config);
    fixture
        .result
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .map(|diagnostic| diagnostic.diagnostic_id)
        .collect()
}

#[test]
fn plain_left_operand_is_refused_by_identity() {
    // A maximum over a literal non-empty shape is plain, so coalescing it is
    // refused as on any plain value (`corpus/reference/reject/reducta-coalesce-en`).
    assert_eq!(
        error_ids(
            "fn peak(tf32[4] xs) → f32 {\n    return reduce via max from xs at [i] let value { return value } coalesce 0.0\n}\n",
        ),
        [Some(DiagnosticId::ExpressionTypeMismatch)],
    );
    assert_eq!(
        error_ids("main {\n    let f32 x ← 1.0\n    let _ y ← x coalesce 0.0\n}\n"),
        [Some(DiagnosticId::ExpressionTypeMismatch)],
    );
}

#[test]
fn optional_left_operand_still_coalesces() {
    let source = "fn pick() → f32 ∪ none {\n    return 1.0\n}\nmain {\n    let f32 fallback ← 0.0\n    let f32 ∪ none highest ← pick()\n    let f32 maximum ← highest coalesce fallback\n}\n";
    assert!(error_ids(source).is_empty());
}

#[test]
fn refined_optional_coalesce_checks_fallback_and_plain_values() {
    let source = "fn pick(signed ∪ none x) → signed {
    if x ≡ null { return 0 }
    return x coalesce 3
}
";
    assert!(error_ids(source).is_empty());
    let bad = source.replace("coalesce 3", "coalesce \"bad\"");
    assert!(!error_ids(&bad).is_empty());
    let plain = "fn pick(signed x) → signed { return x coalesce 3 }";
    assert_eq!(
        error_ids(plain),
        [Some(DiagnosticId::ExpressionTypeMismatch)]
    );
}

#[test]
fn bare_optional_parameter_is_nullable_but_defaulted_parameter_is_plain() {
    let source = r#"
fn choose(signed ∪ none n coalesce null) → signed {
    return n coalesce 10
}
fn already_optional(signed ∪ none n coalesce null) → signed {
    return n coalesce 11
}
fn defaulted(signed n coalesce 12) → signed {
    return n + 1
}
main {
    print choose()
    print choose(2)
    print already_optional()
    print defaulted()
}
"#;
    assert_eq!(error_ids(source), []);
    assert_eq!(
        error_ids("fn f(signed n coalesce 1) → signed { return n coalesce 2 }"),
        [Some(DiagnosticId::ExpressionTypeMismatch)],
    );
    assert_eq!(
        error_ids("fn f(signed ∪ none n coalesce null) → signed { return n }"),
        [Some(DiagnosticId::OptionalIntoPlainCell)],
    );
}

#[test]
fn tensor_extremum_methods_follow_static_nonempty_proof() {
    let good = "fn peak<size N>(tensor<signed, [N]> xs) → signed ∪ none { return xs.max() }\nfn empty(tensor<f32, [0]> xs) → f32 ∪ none { return xs.min() }\nfn full(tensor<signed, [2, 3]> xs) → signed { return xs.min() }";
    assert_eq!(error_ids(good), []);
    let bad = "fn peak<size N>(tensor<signed, [N]> xs) → signed { return xs.max() }";
    assert!(!error_ids(bad).is_empty());
    let plain = "fn peak(tensor<signed, [2]> xs) → signed { return xs.max() coalesce 0 }";
    assert_eq!(
        error_ids(plain),
        [Some(DiagnosticId::ExpressionTypeMismatch)]
    );
}

#[test]
fn bracket_index_coalesce_points_to_optional_get() {
    let map_src =
        "main {\n    mut map<string, int> m ← empty\n    let signed n ← m[\"a\"] coalesce 0\n}\n";
    assert_eq!(
        error_ids(map_src),
        [Some(DiagnosticId::CoalesceOnBracketIndex)]
    );

    let list_src =
        "main {\n    let list<signed> xs ← [1, 2]\n    let signed n ← xs[0] coalesce 0\n}\n";
    assert_eq!(
        error_ids(list_src),
        [Some(DiagnosticId::CoalesceOnBracketIndex)]
    );

    let str_src = "main {\n    let string s ← \"hi\"\n    let char c ← s[0] coalesce '?'\n}\n";
    assert_eq!(
        error_ids(str_src),
        [Some(DiagnosticId::CoalesceOnBracketIndex)]
    );
}

#[test]
fn map_get_error_default_reports_infallible_call_default() {
    let source = "main {\n    mut map<string, int> m ← empty\n    let signed ∪ none n ← m.get(\"a\") ⊥ 0\n}\n";
    assert_eq!(
        error_ids(source),
        [Some(DiagnosticId::CallDefaultOnInfallibleCall)]
    );
}

#[test]
fn defaulted_parameter_body_reads_keep_declared_types() {
    let source = r#"
fn maybe(f64 ∪ none value coalesce null) → f64 ∪ none { return value }
fn flag(bool value coalesce false) → bool { return value }
"#;
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    let fixture = crate::test_support::analyze_source_with_config(source, config);
    assert!(fixture.success(), "{:?}", fixture.result.diagnostics);
    let hir = fixture.result.hir.as_ref().unwrap();
    let functions: Vec<_> = hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(function) => Some(function),
            _ => None,
        })
        .collect();
    assert_eq!(functions.len(), 2);
    for function in functions {
        let radix_hir::HirStatementKind::Return(Some(expr)) =
            &function.body.as_ref().unwrap().statements[0].kind
        else {
            panic!("expected return expression");
        };
        assert_eq!(expr.ty, Some(function.params[0].ty));
    }
}
