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
