use crate::diagnostics::DiagnosticId;
use crate::services::check_diagnostics_for_source;

#[test]
fn single_source_check_resolves_literal_calls() {
    let valid = "+++\nlocale = \"en\"\n[routes]\nmath = \"@demo/math\"\n+++\n\n@ answer 'math:scale'\nfn scale(signed n) → signed { return n }\nmain {\n    let _ ? ← call 'math:scale' (1)\n    let _ ? ← call 'runtime:echo' (1)\n    let _ ? ← call 'tempus:activum'\n}\n";
    let accepted = check_diagnostics_for_source("<stdin>", valid, false);
    assert!(accepted.success, "{:?}", accepted.diagnostics);

    let source = "+++\nlocale = \"en\"\n[routes]\nmath = \"@demo/math\"\n+++\n\n@ answer 'math:scale'\nfn scale(signed n) → signed { return n }\nmain {\n    let _ ? ← call 'math:scale' (1)\n    let _ ? ← call 'runtime:echo' (1)\n    let _ ? ← call 'tempus:activum'\n    let _ ? ← call 'math:scael' (1)\n}\n";
    let result = check_diagnostics_for_source("<stdin>", source, false);
    let unknown: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::UnknownCallRoute))
        .collect();
    assert!(!result.success);
    assert_eq!(unknown.len(), 1, "{:?}", result.diagnostics);
    assert!(
        unknown[0]
            .args
            .iter()
            .any(|arg| arg.name == "route" && arg.value == "@demo/math:scael")
    );
}

#[test]
fn single_source_check_rejects_unaliased_bare_route_and_accepts_frontmatter_alias() {
    let bare = "+++\nlocale = \"en\"\n+++\n\nmain {\n    let _ ? ← call 'ui:toggle_theme'\n    let _ ? ← call 'ui/other'\n    let _ ? ← call '@org/app:missing'\n}\n";
    let rejected = check_diagnostics_for_source("<stdin>", bare, false);
    assert!(!rejected.success);
    assert!(
        rejected
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::RouteNamespaceRequired)),
        "{:?}",
        rejected.diagnostics
    );

    let unknown: Vec<_> = rejected
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::UnknownCallRoute))
        .collect();
    assert_eq!(unknown.len(), 1, "{:?}", rejected.diagnostics);
    assert!(
        unknown[0]
            .args
            .iter()
            .any(|arg| arg.name == "route" && arg.value == "@org/app:missing")
    );
    assert_eq!(
        rejected
            .diagnostics
            .iter()
            .filter(|d| d.diagnostic_id == Some(DiagnosticId::RouteNamespaceRequired))
            .count(),
        2
    );

    let scoped = "+++\nlocale = \"en\"\n+++\n\n@ answer '@org/app/ui:toggle_theme'\nfn toggle() → signed { return 1 }\nmain {\n    let signed x ← call '@org/app/ui:toggle_theme' ↦ signed\n    assert x ≡ 1\n}\n";
    let ok = check_diagnostics_for_source("<stdin>", scoped, false);
    assert!(ok.success, "{:?}", ok.diagnostics);
}
