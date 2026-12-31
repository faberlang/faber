//! Regression tests for `for`-loop binder vs. leading destructure statement round-trips (#4196).

use super::compile::revalidate_emitted_output;
use crate::diagnostics::DiagnosticId;
use crate::driver::{
    AnalyzeRequest, Config, FormatStyle, Session, analyze_source_with_kernel_template_admissions,
    reemit_faber,
};
use crate::locale::LocalePack;

fn en_pack() -> LocalePack {
    LocalePack::from_toml_str(include_str!("../../../locale/en/pack.toml")).expect("load en pack")
}

fn format_roundtrip(name: &str, source: &str, style: FormatStyle) -> String {
    let pack = en_pack();
    let config = Config::default()
        .with_resolved_locale_pack(pack.clone())
        .with_format_style(style);
    let session = Session::new(config);
    let first = reemit_faber(&session, &pack, name, source);
    assert!(
        first.success(),
        "{name} ({style:?}) first pass failed: {:?}",
        first.diagnostics
    );
    let code = first.output.expect("first output").code;
    let second = reemit_faber(&session, &pack, name, &code);
    assert!(
        second.success(),
        "{name} ({style:?}) second pass failed: {:?}",
        second.diagnostics
    );
    assert_eq!(
        code,
        second.output.expect("second output").code,
        "{name} ({style:?}) not idempotent"
    );
    code
}

#[test]
fn for_loop_leading_destructure_of_call_roundtrips_idempotently() {
    let source = r#"+++ toml
locale = "en"
+++ faber
fn pair(signed n) → tuple<signed, signed> {
    return tuple<signed, signed> [n, n + 1]
}
main {
    let list<signed> items ← [1, 2, 3]
    mut signed total ← 0
    for from items let x {
        let [a, b] ← pair(x)
        total ← total + x + a + b
    }
    assert total ≡ 15
}
"#;
    for style in [FormatStyle::Preserve, FormatStyle::Common] {
        let formatted = format_roundtrip("for-call-destructure.fab", source, style);
        assert!(
            formatted.contains("for from items let x {"),
            "{style:?}:\n{formatted}"
        );
        assert!(
            formatted.contains("let [a, b] ← pair(x)"),
            "{style:?}:\n{formatted}"
        );
    }
}

#[test]
fn for_loop_leading_destructure_of_authored_binder_is_preserved() {
    let source = r#"+++ toml
locale = "en"
+++ faber
main {
    let list<tuple<signed, signed>> pairs ← [tuple<signed, signed> [1, 2]]
    mut signed total ← 0
    for from pairs let p {
        let [a, b] ← p
        total ← total + a + b
    }
    assert total ≡ 3
}
"#;
    for style in [FormatStyle::Preserve, FormatStyle::Common] {
        let formatted = format_roundtrip("for-authored-binder-destructure.fab", source, style);
        assert!(
            formatted.contains("for from pairs let p {"),
            "{style:?}:\n{formatted}"
        );
        assert!(
            formatted.contains("let [a, b] ← p"),
            "{style:?}:\n{formatted}"
        );
    }
}

#[test]
fn for_loop_head_destructure_still_roundtrips_idempotently() {
    let source = r#"+++ toml
locale = "en"
+++ faber
main {
    let list<tuple<signed, signed>> pairs ← [tuple<signed, signed> [1, 2]]
    mut signed total ← 0
    for from pairs let [a, b] {
        total ← total + a + b
    }
    assert total ≡ 3
}
"#;
    for style in [FormatStyle::Preserve, FormatStyle::Common] {
        let formatted = format_roundtrip("for-head-destructure.fab", source, style);
        assert!(
            formatted.contains("for from pairs let [a, b] {"),
            "{style:?}:\n{formatted}"
        );
    }
}

#[test]
fn for_loop_synthetic_binder_unrelated_destructure_is_preserved() {
    let source = r#"+++ toml
locale = "en"
+++ faber
main {
    let tuple<signed, signed> pair ← tuple<signed, signed> [1, 2]
    mut signed total ← 0
    for range 0 ‥ 2 {
        let [a, b] ← pair
        total ← total + a + b
    }
    assert total ≡ 6
}
"#;
    for style in [FormatStyle::Preserve, FormatStyle::Common] {
        let formatted = format_roundtrip("for-range-destructure.fab", source, style);
        assert!(
            formatted.contains("for range 0 ‥ 2 {"),
            "{style:?}:\n{formatted}"
        );
        assert!(
            formatted.contains("let [a, b] ← pair"),
            "{style:?}:\n{formatted}"
        );
    }
}

#[test]
fn for_loop_destructure_rejecting_control_preserves_verification() {
    let pack = en_pack();
    let config = Config::default()
        .with_resolved_locale_pack(pack.clone())
        .with_format_style(FormatStyle::Common);
    let session = Session::new(config);

    // Invalid input referencing an unbound identifier still fails analysis.
    let invalid = r#"+++ toml
locale = "en"
+++ faber
fn pair(signed n) → tuple<signed, signed> {
    return tuple<signed, signed> [n, n + 1]
}
main {
    let list<signed> items ← [1, 2, 3]
    mut signed total ← 0
    for from items let [a, b] {
        total ← total + x + a + b
    }
    assert total ≡ 15
}
"#;
    let refused = reemit_faber(&session, &pack, "invalid-for-destructure.fab", invalid);
    assert!(refused.output.is_none());
    assert!(
        refused
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::UnknownIdentifier)),
        "expected UnknownIdentifier: {:?}",
        refused.diagnostics
    );

    // Revalidation still refuses tampered output whose loop head drops the outer binder.
    let valid = r#"+++ toml
locale = "en"
+++ faber
fn pair(signed n) → tuple<signed, signed> {
    return tuple<signed, signed> [n, n + 1]
}
main {
    let list<signed> items ← [1, 2, 3]
    mut signed total ← 0
    for from items let x {
        let [a, b] ← pair(x)
        total ← total + x + a + b
    }
    assert total ≡ 15
}
"#;
    let mut check_session = Session::new(
        Config::default()
            .with_resolved_locale_pack(pack.clone())
            .with_format_style(FormatStyle::Common),
    );
    check_session.config.keep_authored_constants = true;
    check_session.config.target = crate::codegen::Target::HirFaber;
    let mut analysis = analyze_source_with_kernel_template_admissions(
        &check_session,
        "tampered-for-destructure.fab",
        valid,
        AnalyzeRequest::default(),
        &Default::default(),
    )
    .expect("valid input analyzes");
    crate::hir::presentation_witness::normalize_presentation_witnesses(
        &analysis.hir,
        &mut analysis.presentation,
        &analysis.types,
    );
    let tampered = r#"fn pair(signed n) → tuple<signed, signed> {
    return tuple<signed, signed> [n, n + 1]
}
main {
    let list<signed> items ← [1, 2, 3]
    mut signed total ← 0
    for from items let [a, b] {
        total ← total + x + a + b
    }
    assert total ≡ 15
}
"#;
    let err = revalidate_emitted_output(
        &check_session,
        "tampered-for-destructure.fab",
        tampered,
        &analysis,
        &pack,
    )
    .expect_err("tampered output must be rejected");
    assert_eq!(
        err.diagnostic_id,
        Some(DiagnosticId::VariantPathSpellingReanalysisFailed),
        "{err:?}"
    );
}
