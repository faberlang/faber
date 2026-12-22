//! A suite that holds no test case lowers to no items; it is not an
//! executable statement, so it must not report `unhandled_statement_kind`.

use crate::test_support::analyze_and_get_diagnostics_la;
use radix_diagnostics::DiagnosticId;

fn diagnostic_ids(source: &str) -> Vec<DiagnosticId> {
    analyze_and_get_diagnostics_la(source)
        .iter()
        .filter_map(|diag| diag.diagnostic_id)
        .collect()
}

#[test]
fn empty_probandum_suite_lowers_without_diagnostics() {
    let found = diagnostic_ids(r#"probandum "vacua" { }"#);
    assert!(
        found.is_empty(),
        "empty suite reported {found:?}, expected no diagnostics"
    );
}

#[test]
fn async_test_and_hook_postures_are_per_body() {
    let accepted = r#"
functio fetch() fiet → signatus { redde 1 }
probandum "suite" {
    praeparabit { exspecta fetch() }
    postpara fiet { exspecta fetch() }
    proba "async" fiet { exspecta fetch() }
    proba "sync" { adfirma verum }
}
"#;
    let found = diagnostic_ids(accepted);
    assert!(found.is_empty(), "async contexts rejected: {found:?}");
    for body in [
        "praepara { sit signatus x ↢ fetch() } proba \"x\" {}",
        "postpara { sit signatus x ↢ fetch() } proba \"x\" {}",
        "proba \"x\" { sit signatus x ↢ fetch() }",
    ] {
        let source = format!(
            "functio fetch() fiet → signatus {{ redde 1 }} probandum \"suite\" {{ praeparabit {{}} {body} }}"
        );
        let found = diagnostic_ids(&source);
        assert!(
            found.contains(&DiagnosticId::AwaitBindRequiresAsyncContext),
            "missing E0833: {found:?}"
        );
    }
}

#[test]
fn inherited_async_hooks_preserve_case_posture() {
    let source = r#"
functio fetch() fiet → signatus { redde 1 }
probandum "inherited" {
    praeparabit omnia { exspecta fetch() }
    probandum "nested" { proba "with hook" { adfirma verum } }
}
probandum "not inherited" {
    praeparabit { exspecta fetch() }
    probandum "nested" { proba "without hook" { adfirma verum } }
}
"#;
    let fixture = crate::test_support::analyze_source_la(source);
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let hir = fixture.hir.as_ref().expect("analyzed HIR");
    let cases: Vec<_> = hir
        .items
        .iter()
        .filter_map(|item| {
            let radix_hir::HirItemKind::Function(function) = &item.kind else {
                return None;
            };
            function.test.as_ref().map(|metadata| (function, metadata))
        })
        .collect();
    assert_eq!(cases.len(), 2);
    let find_case = |name| {
        cases
            .iter()
            .find(|(_, metadata)| fixture.interner.resolve(metadata.name) == name)
            .unwrap()
    };
    let (inherited, metadata) = find_case("with hook");
    assert!(inherited.is_async);
    assert!(!metadata.is_async);
    assert_eq!(metadata.hook_bodies.len(), 1);
    assert!(metadata.hook_bodies[0].1);
    let (not_inherited, metadata) = find_case("without hook");
    assert!(!not_inherited.is_async);
    assert!(!metadata.is_async);
    assert!(metadata.hook_bodies.is_empty());

    let rejected = r#"
functio fetch() fiet → signatus { redde 1 }
probandum "outer" {
    praeparabit omnia { exspecta fetch() }
    probandum "nested" { proba "sync" { sit signatus x ↢ fetch() } }
}
"#;
    let found = diagnostic_ids(rejected);
    assert!(
        found.contains(&DiagnosticId::AwaitBindRequiresAsyncContext),
        "missing E0833: {found:?}"
    );
}
