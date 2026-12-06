//! Exercise E1419 through the real parser and semantic pipeline, including refused exits.

use crate::test_support::{analyze_source_la, lex_latin};
use crate::{PassConfig, SemanticResult};
use radix_diagnostics::{DiagnosticId, Span};
use radix_hir::{HirExpressionKind, HirStatementKind};
use radix_syntax::{DepthExceeded, Expr, ExprKind, MAX_VISIT_DEPTH, Visitor, walk_expr};

const REFUSAL: DiagnosticId = DiagnosticId::ShapedConversionExecutionUnsupported;

fn assert_refusals(source: &str, result: &SemanticResult) {
    let expected: Vec<_> = source
        .char_indices()
        .filter(|(_, ch)| matches!(ch, '↠' | '↞'))
        .map(|(start, ch)| Span::new(start as u32, (start + ch.len_utf8()) as u32))
        .collect();
    assert!(!expected.is_empty());
    let mut actual: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|diag| diag.diagnostic_id == Some(REFUSAL))
        .map(|diag| diag.span)
        .collect();
    actual.sort_by_key(|span| span.start);
    assert_eq!(actual, expected, "{:?}", result.diagnostics);
    assert!(!result.success());
}

#[test]
fn shaped_conversion_lowering_preserves_tails_and_own_initializer_binding() {
    let source = "incipit {\n    sit f32 dest ↞ (1 ↠ f32 via trunc ⊥ 2) via trunc ⊥ (3 ↠ f32)\n}";
    let fixture = analyze_source_la(source);
    let result = &fixture.result;
    assert_refusals(source, result);
    assert!(
        result
            .diagnostics
            .iter()
            .all(|diag| diag.diagnostic_id == Some(REFUSAL)),
        "{:?}",
        result.diagnostics
    );
    let entry = result.hir.as_ref().unwrap().entry.as_ref().unwrap();
    let HirStatementKind::Local(local) = &entry.statements[0].kind else {
        panic!("expected typed declaration");
    };
    let init = local.init.as_ref().unwrap();
    let HirExpressionKind::ShapedConversionAssign(assign) = &init.kind else {
        panic!("expected shaped initializer");
    };
    assert_eq!(assign.target.kind, HirExpressionKind::Path(local.def_id));
    assert_eq!(
        init.ty.map(|ty| result.types.get(ty)),
        Some(&crate::Type::Error)
    );
    assert_eq!(fixture.interner.resolve(assign.params[0]), "trunc");
    assert_eq!(
        &source[assign.operator_span.start as usize..assign.operator_span.end as usize],
        "↞"
    );
    let HirExpressionKind::ShapedConversion(conversion) = &assign.source.kind else {
        panic!("expected shaped conversion");
    };
    assert_eq!(Some(conversion.target_element), local.ty);
    assert_eq!(fixture.interner.resolve(conversion.params[0]), "trunc");
    assert!(conversion.recovery.is_some());
    assert_eq!(
        &source[conversion.operator_span.start as usize..conversion.operator_span.end as usize],
        "↠"
    );
    assert!(matches!(
        assign.recovery.as_ref().unwrap().kind,
        HirExpressionKind::ShapedConversion(_)
    ));
}

#[test]
fn shaped_conversion_invalid_places_do_not_hide_source_or_fallback_errors() {
    for target in ["f()", "(a+b)"] {
        let source = format!(
            r#"
functio f() → numerus {{ redde 1 }}
functio needs(numerus x) → numerus {{ redde x }}
functio probe(numerus a, numerus b) {{
    {target} ↞ needs("src") via trunc ⊥ needs("fallback")
}}
"#
        );
        let result = analyze_source_la(&source).result;
        assert_refusals(&source, &result);
        let destinations: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|diag| diag.diagnostic_id == Some(DiagnosticId::InvalidAssignmentTarget))
            .map(|diag| &source[diag.span.start as usize..diag.span.end as usize])
            .collect();
        assert_eq!(destinations, [target]);
        let bad_args: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|diag| diag.diagnostic_id == Some(DiagnosticId::SemanticArgumentTypeMismatch))
            .map(|diag| &source[diag.span.start as usize..diag.span.end as usize])
            .collect();
        assert_eq!(
            bad_args,
            ["\"src\"", "\"fallback\""],
            "{:?}",
            result.diagnostics
        );
    }
}

#[test]
fn shaped_conversion_exit_sweep_covers_both_early_returns() {
    for (prefix, prior_error) in [
        (
            "functio twice() {}\nfunctio twice() {}",
            DiagnosticId::DuplicateDefinition,
        ),
        (
            "sit numerus uninitialized",
            DiagnosticId::TopLevelInitializer,
        ),
    ] {
        let source =
            format!("{prefix}\nincipit {{\n    varia f32 dest ← 0\n    dest ↞ (1 ↠ f32)\n}}");
        let result = analyze_source_la(&source).result;
        assert_refusals(&source, &result);
        assert!(result.hir.is_none());
        assert!(
            result
                .diagnostics
                .iter()
                .any(|diag| diag.diagnostic_id == Some(prior_error)),
            "{:?}",
            result.diagnostics
        );
    }
}

#[test]
fn shaped_conversion_exit_sweep_covers_pruned_subtrees() {
    // The invalid destination is rejected without typechecking the shaped node inside it.
    let source = "incipit { (1 ↠ f32) ↞ 2 }";
    let result = analyze_source_la(source).result;
    assert!(result.hir.is_some());
    assert_refusals(source, &result);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::InvalidAssignmentTarget))
    );
}

#[test]
fn shaped_conversion_ledger_survives_beyond_syntax_visitor_depth() {
    struct Scan {
        pruned: bool,
        found: bool,
    }
    impl Visitor for Scan {
        fn visit_expr(&mut self, expr: &Expr) {
            self.found |= matches!(expr.kind, ExprKind::ShapedConversion(_));
            walk_expr(self, expr);
        }
        fn on_depth_exceeded(&mut self, _: DepthExceeded) {
            self.pruned = true;
        }
    }

    // The scalar conversion fold builds this left spine without parser recursion.
    // A lowering error prevents the deep, intentionally pruned AST reaching typecheck.
    let source = format!(
        "sit numerus uninitialized\nsit _ deep ← 1 ↠ f32{}",
        " ↦ f32".repeat(MAX_VISIT_DEPTH + 8)
    );
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            let mut parsed = radix_parser::parse(lex_latin(&source));
            assert!(parsed.success(), "{:?}", parsed.errors);
            let program = parsed.program.unwrap();
            let mut scan = Scan {
                pruned: false,
                found: false,
            };
            scan.visit_program(&program);
            assert!(scan.pruned && !scan.found);
            let result = crate::analyze(
                &program,
                &PassConfig::for_target(radix_target::Target::HirRust),
                &mut parsed.interner,
            );
            assert_refusals(&source, &result);
            assert!(result.hir.is_none());
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn shaped_conversion_corpus_cases_have_only_the_execution_refusal() {
    for case in [
        include_str!("../../../corpus/behavior/shaped-conversio/postfix-refused/main.fab"),
        include_str!("../../../corpus/behavior/shaped-conversio/assign-refused/main.fab"),
    ] {
        let (_, source) = case.split_once("+++ faber\n").unwrap();
        let result = analyze_source_la(source).result;
        assert_refusals(source, &result);
        assert!(
            result
                .diagnostics
                .iter()
                .all(|diag| !diag.is_error() || diag.diagnostic_id == Some(REFUSAL)),
            "{:?}",
            result.diagnostics
        );
    }
}
