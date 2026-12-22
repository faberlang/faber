use crate::locale::LocalePack;
use crate::test_support::{analyze_source_la, analyze_source_with_config, has_arg};
use crate::{PassConfig, SemanticError, SemanticErrorKind, WarningKind};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn warnings(diagnostics: &[SemanticError]) -> Vec<&SemanticError> {
    diagnostics
        .iter()
        .filter(|diag| diag.diagnostic_id == Some(DiagnosticId::BareNumericFamilyTypeParam))
        .collect()
}

fn assert_names(diagnostics: &[SemanticError], expected: &[&str]) {
    let found = warnings(diagnostics);
    assert_eq!(found.len(), expected.len(), "{diagnostics:?}");
    for (diag, name) in found.iter().zip(expected.iter()) {
        assert_eq!(
            diag.kind,
            SemanticErrorKind::Warning(WarningKind::BareNumericFamilyTypeParam)
        );
        assert!(!diag.is_error());
        assert!(has_arg(diag, "name", name), "{:?}", diag.args);
    }
}

fn analyze_en(source: &str) -> Vec<SemanticError> {
    let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("load English locale pack");
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(pack);
    analyze_source_with_config(source, config)
        .diagnostics
        .clone()
}

#[test]
fn latin_bare_family_keywords_warn_and_marked_names_do_not() {
    let source = r#"
functio nuda<fractus, signatus, insignatus, bits, decimalis, verbum, pagina>() → signatus {
    redde 1
}

functio notata<fractus F, signatus I, insignatus U, bits B, decimalis D, verbum W, pagina P>(F x) → F {
    redde x
}

functio ordinaria<T>(T x) → T {
    redde x
}
"#;
    let result = analyze_source_la(source);
    assert_names(
        &result.diagnostics,
        &[
            "fractus",
            "signatus",
            "insignatus",
            "bits",
            "decimalis",
            "verbum",
            "pagina",
        ],
    );
}

#[test]
fn english_bare_family_keywords_warn_and_marked_names_do_not() {
    let source = r#"
fn bare<float, signed, unsigned, bits, decimal, word, page>() → i32 {
    return 1
}

fn marked<float F, signed I, unsigned U, bits B, decimal D, word W, page P>(F x) → F {
    return x
}

fn ordinary<T>(T x) → T {
    return x
}
"#;
    assert_names(
        &analyze_en(source),
        &[
            "float", "signed", "unsigned", "bits", "decimal", "word", "page",
        ],
    );
}

#[test]
fn family_names_with_markers_do_not_warn_but_bare_names_do() {
    for source in [
        "fn f<signed float>(float x) → float { return x }",
        "fn f<float float>(float x) → float { return x }",
    ] {
        assert_names(&analyze_en(source), &[]);
    }
    let latin = "functio f<signatus fractus>(fractus x) → fractus { redde x }";
    assert_names(&analyze_source_la(latin).diagnostics, &[]);

    let bare = "fn f<float>(float x) → float { return x }";
    let diagnostics = analyze_en(bare);
    assert_names(&diagnostics, &["float"]);
    let warning = warnings(&diagnostics)[0];
    assert_eq!((warning.span.start, warning.span.end), (5, 10));
}
