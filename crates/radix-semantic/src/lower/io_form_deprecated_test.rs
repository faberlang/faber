use crate::test_support::{analyze_and_get_diagnostics_la, issue};
use crate::{SemanticErrorKind, WarningKind};

#[test]
fn io_form_deprecated_warning_identity_and_replacement() {
    for (statement, replacement) in [
        ("nota 1, 2", "console.out"),
        ("scribe 1", "console.out"),
        ("mone 1", "console.err"),
        ("vide 1", "console.err"),
        ("sit _ x ← lege lineam", "console.read_line()"),
    ] {
        let source = format!("incipit {{ {statement} }}");
        let diagnostics = analyze_and_get_diagnostics_la(&source);
        assert!(
            !diagnostics.iter().any(|d| d.is_error()),
            "{source}: {diagnostics:?}"
        );
        let warnings: Vec<_> = diagnostics
            .iter()
            .filter(|d| issue(d) == Some("io_form_deprecated"))
            .collect();
        assert_eq!(warnings.len(), 1, "{source}: {diagnostics:?}");
        assert_eq!(
            warnings[0].kind,
            SemanticErrorKind::Warning(WarningKind::IoFormDeprecated)
        );
        assert_eq!(
            crate::catalog_semantic::semantic_spec(warnings[0].kind).code,
            "WARN041"
        );
        assert!(
            warnings[0]
                .args
                .iter()
                .any(|a| a.name == "replacement" && a.value == replacement)
        );
    }
}

#[test]
fn whole_input_and_shadowed_read_do_not_warn() {
    for source in [
        "incipit { sit _ x ← lege }",
        "incipit { sit textus lege ← \"data\"\n sit _ x ← lege }",
    ] {
        let diagnostics = analyze_and_get_diagnostics_la(source);
        assert!(
            !diagnostics.iter().any(|d| d.is_error()),
            "{source}: {diagnostics:?}"
        );
        assert!(
            !diagnostics
                .iter()
                .any(|d| issue(d) == Some("io_form_deprecated")),
            "{source}: {diagnostics:?}"
        );
    }
}

#[test]
fn repeated_io_forms_each_report_their_own_replacement() {
    let source =
        "incipit { nota 1\n scribe 2\n mone 3\n vide 4\n sit _ x ← lege lineam\n sit _ y ← lege }";
    let diagnostics = analyze_and_get_diagnostics_la(source);
    assert!(!diagnostics.iter().any(|d| d.is_error()), "{diagnostics:?}");
    let replacements: Vec<_> = diagnostics
        .iter()
        .filter(|d| issue(d) == Some("io_form_deprecated"))
        .map(|d| {
            assert_eq!(
                crate::catalog_semantic::semantic_spec(d.kind).code,
                "WARN041"
            );
            d.args
                .iter()
                .find(|a| a.name == "replacement")
                .unwrap()
                .value
                .as_str()
        })
        .collect();
    assert_eq!(
        replacements,
        [
            "console.out",
            "console.out",
            "console.err",
            "console.err",
            "console.read_line()"
        ]
    );
}

#[test]
fn authored_console_without_import_is_rejected() {
    let diagnostics = analyze_and_get_diagnostics_la("incipit { console.read_line() }");
    assert!(
        diagnostics
            .iter()
            .any(|d| d.kind == SemanticErrorKind::VariableUndefined
                && issue(d) == Some("unknown_identifier")),
        "{diagnostics:?}"
    );
}
