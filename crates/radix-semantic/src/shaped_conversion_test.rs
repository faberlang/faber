#![cfg(feature = "private-tests")]
//! Exercise E1419 through the real parser and semantic pipeline, including refused exits.

use crate::test_support::{analyze_source_la, lex_latin};
use crate::{PassConfig, SemanticResult};
use radix_diagnostics::DiagnosticId;
use radix_hir::{HirExpressionKind, HirStatementKind};
use radix_syntax::{DepthExceeded, Expr, ExprKind, MAX_VISIT_DEPTH, Visitor, walk_expr};

const REFUSAL: DiagnosticId = DiagnosticId::ShapedConversionExecutionUnsupported;

fn assert_no_refusal(result: &SemanticResult) {
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(REFUSAL)),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn shaped_conversion_lowering_preserves_tails_and_own_initializer_binding() {
    let source = "incipit {\n    sit f32 dest ↞ (1 ↠ f32 via trunc ⊥ 2) via trunc ⊥ (3 ↠ f32)\n}";
    let fixture = analyze_source_la(source);
    let result = &fixture.result;
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(REFUSAL))
    );
    assert_eq!(
        result
            .diagnostics
            .iter()
            .filter(|d| d.diagnostic_id == Some(DiagnosticId::ShapedConversionOperandInvalid))
            .count(),
        2
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::InitializerAnnotationMismatch))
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
functio f() → signatus {{ redde 1 }}
functio needs(signatus x) → signatus {{ redde x }}
functio probe(signatus a, signatus b) {{
    {target} ↞ needs("src") via trunc ⊥ needs("fallback")
}}
"#
        );
        let result = analyze_source_la(&source).result;
        assert!(
            !result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(REFUSAL))
        );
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
            "sit signatus uninitialized",
            DiagnosticId::TopLevelInitializer,
        ),
    ] {
        let source =
            format!("{prefix}\nincipit {{\n    varia f32 dest ← 0\n    dest ↞ (1 ↠ f32)\n}}");
        let result = analyze_source_la(&source).result;
        assert_no_refusal(&result);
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
    let refusals: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(REFUSAL))
        .collect();
    assert!(refusals.is_empty(), "{:?}", result.diagnostics);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::InvalidAssignmentTarget))
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::ShapedConversionOperandInvalid))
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
        "sit signatus uninitialized\nsit _ deep ← 1 ↠ f32{}",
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
            assert_no_refusal(&result);
            assert!(result.hir.is_none());
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn shaped_conversion_accepted_corpus_cases_have_no_errors() {
    for case in [
        include_str!("../../../corpus/behavior/shaped-conversio/postfix-accepts/main.fab"),
        include_str!("../../../corpus/behavior/shaped-conversio/assign-accepts/main.fab"),
        include_str!("../../../corpus/behavior/shaped-conversio/policy-and-chain-accepts/main.fab"),
    ] {
        let (_, source) = case.split_once("+++ faber\n").unwrap();
        let result = analyze_source_la(source).result;
        assert_no_refusal(&result);
        assert!(
            result.diagnostics.iter().all(|diag| !diag.is_error()),
            "{:?}",
            result.diagnostics
        );
    }
}

#[test]
fn shaped_conversion_rejects_scalar_operand() {
    let source = "incipit { sit _ x ← 1 ↠ f32 }";
    let result = analyze_source_la(source).result;
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::ShapedConversionOperandInvalid)),
        "{:?}",
        result.diagnostics
    );
}

fn shaped_errors(source: &str) -> Vec<DiagnosticId> {
    analyze_source_la(source)
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .filter_map(|d| d.diagnostic_id)
        .collect()
}

#[test]
fn shaped_conversion_admits_each_family_and_preserves_shape() {
    for (source, dest) in [
        ("tensor<i32, [2, 3]>", "tensor<f32, [2, 3]>"),
        ("vector<i32, [4]>", "vector<f32, [4]>"),
        ("matrix<i32, [2, 3]>", "matrix<f32, [2, 3]>"),
    ] {
        for body in [
            format!("functio probe({source} x) → {dest} {{ redde x ↠ f32 }}"),
            format!("functio probe({source} x) → {dest} {{ sit {dest} y ↞ x\n redde y }}"),
        ] {
            assert_eq!(shaped_errors(&body), [], "{body}");
        }
    }
}

#[test]
fn shaped_conversion_rejects_mismatched_family_and_shape_before_execution() {
    for (dest, id) in [
        (
            "vector<f32, [4]>",
            DiagnosticId::ShapedConversionFamilyMismatch,
        ),
        (
            "tensor<f32, [2, 2]>",
            DiagnosticId::ShapedConversionShapeMismatch,
        ),
        (
            "tensor<f32, [6]>",
            DiagnosticId::ShapedConversionShapeMismatch,
        ),
    ] {
        let source = format!("functio probe(tensor<i32, [2, 3]> x) {{ sit {dest} y ↞ x }}");
        let errors = shaped_errors(&source);
        assert!(errors.contains(&id), "{source}: {errors:?}");
        assert!(!errors.contains(&REFUSAL), "{source}: {errors:?}");
    }
}

#[test]
fn shaped_conversion_checks_scalar_tails_before_execution() {
    for (tail, expected) in [
        // An eager default admits the narrowing; the scalar rows own every other tail.
        ("via trunc ⊥ 0", None::<DiagnosticId>),
        (
            "via trunc",
            Some(DiagnosticId::FailableConversionRequiresHandler),
        ),
        ("⊥ 0", Some(DiagnosticId::FloatToIntegerRequiresRounding)),
        (
            "via trunc ⊥ \"bad\"",
            Some(DiagnosticId::ConversionRecoveryTypeMismatch),
        ),
    ] {
        let source = format!(
            "functio probe(vector<f32, [4]> x) → vector<i32, [4]> {{ redde x ↠ i32 {tail} }}"
        );
        let errors = shaped_errors(&source);
        match expected {
            Some(expected) => assert!(errors.contains(&expected), "{source}: {errors:?}"),
            None => assert!(errors.is_empty(), "{source}: {errors:?}"),
        }
        assert!(!errors.contains(&REFUSAL), "{source}: {errors:?}");
    }
}

#[test]
fn shaped_conversion_symbolic_shapes_and_policy_targets() {
    for source in [
        "functio probe<magnitudo N>(tensor<i32, [N, 2]> x) → tensor<f32, [N, 2]> { redde x ↠ f32 }",
        "functio probe<magnitudo N>(tensor<i32, [N, 2]> x) → tensor<f32, [N, 2]> { sit tensor<f32, [N, 2]> y ↞ x\n redde y }",
        "functio probe(vector<i32, [4]> x) → vector<saturatus<i8>, [4]> { redde x ↠ saturatus<i8> }",
    ] {
        assert_eq!(shaped_errors(source), [], "{source}");
    }
    let source = "functio probe<magnitudo N, magnitudo M>(tensor<i32, [N]> x) { sit tensor<f32, [M]> y ↞ x }";
    assert!(shaped_errors(source).contains(&DiagnosticId::ShapedConversionShapeMismatch));
}

#[test]
fn shaped_conversion_rejects_non_numeric_target_and_aggregate_family() {
    for source in [
        "functio probe(vector<i32, [4]> x) { sit _ y ← x ↠ textus }",
        "functio probe(lista<i32> x) { sit _ y ← x ↠ f32 }",
        "functio probe(tensor<textus, [2]> x) { sit _ y ← x ↠ f32 }",
        "functio probe(vector<i32, [4]> x) { sit _ y ← x ↠ vector<f32, [4]> }",
    ] {
        let errors = shaped_errors(source);
        assert!(
            errors.contains(&DiagnosticId::ShapedConversionOperandInvalid),
            "{source}: {errors:?}"
        );
        assert!(!errors.contains(&REFUSAL), "{source}: {errors:?}");
    }
}

#[test]
fn shaped_conversion_new_corpus_cases_have_expected_errors() {
    for (case, expected) in [
        (
            include_str!("../../../corpus/behavior/shaped-conversio/tensor-admission/main.fab"),
            None::<DiagnosticId>,
        ),
        (
            include_str!("../../../corpus/behavior/shaped-conversio/matrix-admission/main.fab"),
            None::<DiagnosticId>,
        ),
        (
            include_str!("../../../corpus/behavior/shaped-conversio/invalid-operand/main.fab"),
            Some(DiagnosticId::ShapedConversionOperandInvalid),
        ),
        (
            include_str!("../../../corpus/behavior/shaped-conversio/family-mismatch/main.fab"),
            Some(DiagnosticId::ShapedConversionFamilyMismatch),
        ),
        (
            include_str!("../../../corpus/behavior/shaped-conversio/shape-mismatch/main.fab"),
            Some(DiagnosticId::ShapedConversionShapeMismatch),
        ),
        (
            include_str!("../../../corpus/behavior/shaped-conversio/rounding-required/main.fab"),
            Some(DiagnosticId::FloatToIntegerRequiresRounding),
        ),
        (
            include_str!("../../../corpus/behavior/shaped-conversio/default-accepts/main.fab"),
            None::<DiagnosticId>,
        ),
        (
            include_str!("../../../corpus/behavior/shaped-conversio/default-mismatch/main.fab"),
            Some(DiagnosticId::ConversionRecoveryTypeMismatch),
        ),
        (
            include_str!("../../../corpus/behavior/shaped-conversio/default-call-refused/main.fab"),
            Some(REFUSAL),
        ),
        (
            include_str!(
                "../../../corpus/behavior/shaped-conversio/default-index-refused/main.fab"
            ),
            Some(REFUSAL),
        ),
    ] {
        // A behavior case's `+++ text` oracle is not Faber source.
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("+++ text")
            .next()
            .unwrap();
        let errors = shaped_errors(source);
        match expected {
            Some(expected) => assert!(errors.contains(&expected), "{source}: {errors:?}"),
            None => assert!(errors.is_empty(), "{source}: {errors:?}"),
        }
        // A read-only `⊥` default (a literal or a named place) on a host shaped cast
        // executes; a calling or indexing default is still refused by name.
        assert_eq!(
            errors.contains(&REFUSAL),
            source.contains("needs(") || source.contains("spares["),
            "{source}: {errors:?}"
        );
    }
}

#[test]
fn shaped_conversion_requires_known_tensor_rank() {
    let source = "functio probe<magnitudo S>(tensor<i32, S> x) { sit _ y ← x ↠ f32 }";
    let errors = shaped_errors(source);
    assert!(
        errors.contains(&DiagnosticId::ShapedConversionOperandInvalid),
        "{errors:?}"
    );
    assert!(!errors.contains(&REFUSAL), "{errors:?}");
}

#[test]
fn shaped_conversion_nested_admitted_operators_each_get_a_gate() {
    let source = "functio probe(vector<i32, [4]> x) → vector<f32, [4]> { redde (x ↠ f32) ↠ f32 }";
    let errors = shaped_errors(source);
    assert_eq!(errors, [], "{errors:?}");
}

#[test]
fn shaped_conversion_assignment_checks_tails() {
    for (tail, expected) in [
        // An eager default admits the narrowing; the scalar rows own every other tail.
        ("via trunc ⊥ 0", None::<DiagnosticId>),
        (
            "via trunc",
            Some(DiagnosticId::FailableConversionRequiresHandler),
        ),
        ("⊥ 0", Some(DiagnosticId::FloatToIntegerRequiresRounding)),
        (
            "via trunc ⊥ \"bad\"",
            Some(DiagnosticId::ConversionRecoveryTypeMismatch),
        ),
    ] {
        let source =
            format!("functio probe(vector<f32, [4]> x) {{ sit vector<i32, [4]> y ↞ x {tail} }}");
        let errors = shaped_errors(&source);
        match expected {
            Some(expected) => assert!(errors.contains(&expected), "{source}: {errors:?}"),
            None => assert!(errors.is_empty(), "{source}: {errors:?}"),
        }
        assert!(!errors.contains(&REFUSAL), "{source}: {errors:?}");
    }
}

#[test]
fn shaped_conversion_numeric_policies_use_scalar_rows() {
    for (expression, expected) in [
        ("x ↠ saturatus<i8>", None::<DiagnosticId>),
        (
            "x ↠ saturatus<i8> ⊥ 0",
            Some(DiagnosticId::WordConversionRecoveryUnsupported),
        ),
        (
            "x ↠ f32 via trunc",
            Some(DiagnosticId::ConversionViaUnknownHint),
        ),
    ] {
        let source = format!("functio probe(vector<i32, [4]> x) {{ sit _ y ← {expression} }}");
        let errors = shaped_errors(&source);
        match expected {
            Some(expected) => assert!(errors.contains(&expected), "{source}: {errors:?}"),
            None => assert!(errors.is_empty(), "{source}: {errors:?}"),
        }
        // The scalar row owns the default's admission; the shaped refusal plays no part.
        assert!(!errors.contains(&REFUSAL), "{source}: {errors:?}");
    }
}

#[test]
fn shaped_conversion_english_reader_reports_the_same_admission_identity() {
    let mut config = PassConfig::for_target(radix_target::Target::HirRust);
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../locale/en/pack.toml");
    config.locale_pack = Some(crate::locale::LocalePack::from_toml_path(path).unwrap());
    let source = "fn probe(signed x) { let _ y ← x ↠ f32 }";
    let result = crate::test_support::analyze_source_with_config(source, config).result;
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ShapedConversionOperandInvalid)),
        "{:?}",
        result.diagnostics
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(REFUSAL))
    );
}

#[test]
fn shaped_conversion_hir_types_keep_family_shape_and_element() {
    for (source, dest) in [
        ("tensor<i32, [2, 3]>", "tensor<f32, [2, 3]>"),
        ("vector<i32, [4]>", "vector<f32, [4]>"),
        ("matrix<i32, [2, 3]>", "matrix<f32, [2, 3]>"),
    ] {
        let program = format!("functio probe({source} x) → {dest} {{ redde x ↠ f32 }}");
        let fixture = analyze_source_la(&program);
        let result = &fixture.result;
        let function = result
            .hir
            .as_ref()
            .unwrap()
            .items
            .iter()
            .find_map(|item| match &item.kind {
                radix_hir::HirItemKind::Function(function) => Some(function),
                _ => None,
            })
            .unwrap();
        let value = function
            .body
            .as_ref()
            .unwrap()
            .statements
            .iter()
            .find_map(|stmt| match &stmt.kind {
                HirStatementKind::Return(Some(value)) => Some(value),
                _ => None,
            })
            .unwrap();
        let actual = value.ty.expect("shaped expression type");
        let expected = function.ret_ty.expect("declared return type");
        assert!(!matches!(result.types.get(actual), crate::Type::Error));
        assert!(
            result.types.equals(actual, expected),
            "{program}: {:?} vs {:?}",
            result.types.get(actual),
            result.types.get(expected)
        );
    }
}

#[test]
fn shaped_conversion_register_assignment_rejects_unequal_shapes() {
    for (source, dest) in [
        ("vector<i32, [4]>", "vector<f32, [3]>"),
        ("matrix<i32, [2, 2]>", "matrix<f32, [2, 3]>"),
    ] {
        let program = format!("functio probe({source} x) {{ sit {dest} y ↞ x }}");
        let errors = shaped_errors(&program);
        assert!(
            errors.contains(&DiagnosticId::ShapedConversionShapeMismatch),
            "{program}: {errors:?}"
        );
        assert!(!errors.contains(&REFUSAL), "{program}: {errors:?}");
    }
}

#[test]
fn shaped_conversion_assignment_requires_concrete_destination() {
    let source = "functio probe(vector<i32, [4]> x) { sit _ y ↞ x }";
    let errors = shaped_errors(source);
    assert!(
        errors.contains(&DiagnosticId::ConversionAssignRequiresConcreteType),
        "{errors:?}"
    );
    assert!(!errors.contains(&REFUSAL), "{errors:?}");
}

#[test]
fn scalar_arrow_refuses_same_family_element_conversions_and_names_the_shaped_arrows() {
    let arrow = DiagnosticId::MatrixConversionRequiresShapedArrow;
    for source in [
        "functio probe(tensor<i32, [2, 3]> x) → tensor<i64, [2, 3]> { redde x ↦ tensor<i64, [2, 3]> }",
        "functio probe(tensor<i32, [2, 3]> x, tensor<i64, [2, 3]> y) { varia tensor<i64, [2, 3]> z ← y\n z ↤ x }",
        "functio probe(vector<u32, [4]> x) → vector<f32, [4]> { redde x ↦ vector<f32, [4]> }",
        "functio probe(vector<u32, [4]> x, vector<f32, [4]> y) { varia vector<f32, [4]> z ← y\n z ↤ x }",
        "functio probe(matrix<i32, [2, 2]> x) → matrix<f32, [2, 2]> { redde x ↦ matrix<f32, [2, 2]> }",
    ] {
        let errors = shaped_errors(source);
        assert!(errors.contains(&arrow), "{source}: {errors:?}");
        assert!(!errors.contains(&REFUSAL), "{source}: {errors:?}");
    }
    for source in [
        "functio probe(tensor<i32, [2, 3]> x) → tensor<i32, [2, 3]> { redde x ↦ tensor<i32, [2, 3]> }",
        "functio probe(vector<u32, [4]> x) → vector<u32, [4]> { redde x ↦ vector<u32, [4]> }",
        "functio probe(matrix<i32, [2, 2]> x) { sit matrix<i32, [2, 2]> y ↤ x }",
        "functio probe(vector<u32, [4]> x) { sit vector<u32, [4]> y ↤ x }",
        "functio probe(tensor<i32, [2, 3]> x) { sit tensor<i32, [2, 3]> y ↤ x }",
    ] {
        assert!(shaped_errors(source).contains(&arrow), "{source}");
    }
    // Unequal shapes and cross-family bridges keep their own rows.
    for (source, expected) in [
        (
            "functio probe(tensor<i32, [2, 3]> x) → tensor<f32, [3, 2]> { redde x ↦ tensor<f32, [3, 2]> }",
            Some(DiagnosticId::TensorShapeMismatch),
        ),
        (
            "functio probe(tensor<i32, [4]> x) → vector<i32, [4]> { redde x ↦ vector<i32, [4]> }",
            None,
        ),
        (
            "functio probe(vector<i32, [4]> x) → tensor<i32, [4]> { redde x ↦ tensor<i32, [4]> }",
            None,
        ),
    ] {
        let errors = shaped_errors(source);
        assert!(!errors.contains(&arrow), "{source}: {errors:?}");
        if let Some(expected) = expected {
            assert!(errors.contains(&expected), "{source}: {errors:?}");
        }
    }
}

#[test]
fn shaped_conversion_in_a_kernel_body_stays_refused_by_name() {
    for body in [
        "nucleum widen(tensor<i32, [4]> src) → tensor<f32, [4]> { redde src ↠ f32 }",
        "nucleum widen(tensor<i32, [4]> src) { sit tensor<f32, [4]> dest ↞ src }",
    ] {
        let errors = shaped_errors(body);
        assert_eq!(errors, vec![REFUSAL], "{body}");
    }
}
