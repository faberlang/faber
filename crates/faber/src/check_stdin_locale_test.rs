//! `check - --locale` selects an embedded reader pack and still reports program diagnostics.

use radix::services::check_diagnostics_for_source_with_config;

fn check_latin(source: &str) -> radix::services::CheckDiagnosticsResult {
    let (config, _) = crate::package::no_package_config_with_locale(
        crate::package::product_locale_base().target,
        Some("la"),
        None,
    )
    .expect("embedded la pack");
    check_diagnostics_for_source_with_config("<stdin>", source, false, None, None, &config)
}

#[test]
fn stdin_explicit_locale_accepts_latin_and_diagnoses_a_type_error() {
    let ok = check_latin("incipit {\n}\n");
    assert!(
        ok.success && ok.diagnostics.iter().all(|diag| !diag.is_error()),
        "latin stdin under --locale la must check: {:?}",
        ok.diagnostics
    );

    let bad = check_latin("incipit {\n    sit signatus x ← \"a\"\n}\n");
    assert!(
        bad.diagnostics.iter().any(|diag| diag.is_error()),
        "a latin type error must be a diagnostic, not a rejected --locale: {:?}",
        bad.diagnostics
            .iter()
            .map(|diag| diag.effective_code())
            .collect::<Vec<_>>()
    );
}
