use crate::test_support::analyze_and_get_diagnostics_la;
use crate::{SemanticErrorKind, WarningKind};
use radix_diagnostics::DiagnosticId;

/// The warning is raised during lowering from syntax alone. This harness does
/// not load `norma:console`, so its member reads report as undefined later;
/// end-to-end behavior is covered by `corpus/behavior/deprecated-io/`.
fn discarded_warnings(source: &str) -> Vec<crate::SemanticError> {
    analyze_and_get_diagnostics_la(source)
        .into_iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::DiscardedPureExpression))
        .collect()
}

#[test]
fn console_out_followed_by_text_warns_once_with_identity() {
    // prior work: `console.out "hi"` is two statements, a sink value and a string,
    // and writes nothing.
    let source = "importa ex \"norma:console\"\nincipit { console.out \"hi\" }";
    let warnings = discarded_warnings(source);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert_eq!(
        warnings[0].kind,
        SemanticErrorKind::Warning(WarningKind::DiscardedPureExpression)
    );
    assert_eq!(
        crate::catalog_semantic::semantic_spec(warnings[0].kind).code,
        "WARN045"
    );
    assert_eq!(DiagnosticId::DiscardedPureExpression.code(), "W0066");
    let span = warnings[0].span;
    assert_eq!(
        &source[span.start as usize..span.end as usize],
        "console.out"
    );
}

#[test]
fn non_final_literals_and_member_paths_warn() {
    for (body, expected) in [
        ("1\n console.print(\"a\")", 1),
        ("\"x\"\n console.print(\"a\")", 1),
        ("console.out\n console.err\n console.print(\"a\")", 2),
    ] {
        let source = format!("importa ex \"norma:console\"\nincipit {{ {body} }}");
        assert_eq!(discarded_warnings(&source).len(), expected, "{source}");
    }
}

#[test]
fn calls_sinks_tails_and_bare_names_do_not_warn() {
    for body in [
        "console.print(\"a\")\n console.print(\"b\")",
        "console.out ⇇ \"a\\n\"\n console.print(\"b\")",
        "console.out",
        "\"tail\"",
        "sit signatus x ← 1\n x\n console.print(\"b\")",
    ] {
        let source = format!("importa ex \"norma:console\"\nincipit {{ {body} }}");
        assert!(discarded_warnings(&source).is_empty(), "{source}");
    }
}
