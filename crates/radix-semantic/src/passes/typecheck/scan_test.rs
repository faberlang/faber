//! Semantic laws for ordered prefix scans.

use crate::test_support::compile_and_get_result_la;
use radix_hir::{HirExpressionKind, HirItemKind, HirScanKeyDomain, HirStatementKind};
use radix_types::NumericWidth;

#[test]
fn grouped_scan_carries_a_sized_finite_integer_key_domain() {
    let grouped = compile_and_get_result_la(
        r"
@ nucleum
functio per_key(tensor<f32, [4]> xs, tensor<u8, [4]> keys) → tensor<f32, [4]> {
    redde scan via summa ex xs apud [i] pro keys[i] filum lane sit value { redde value }
}
",
    );
    assert!(
        grouped.success(),
        "diagnostics: {:?}",
        grouped.result.diagnostics
    );
    assert_eq!(
        first_group_domain(&grouped),
        HirScanKeyDomain::IntegerWidth(NumericWidth::U8)
    );
}

#[test]
fn group_domain_uses_coordinate_arithmetic_and_preserves_widened_bounds() {
    let modulo = compile_and_get_result_la(
        r"
@ nucleum
functio modulo(tensor<f32, [8]> xs) → tensor<f32, [8]> {
    redde scan via summa ex xs apud [i] pro i % 4 filum lane sit value { redde value }
}
",
    );
    assert!(
        modulo.success(),
        "diagnostics: {:?}",
        modulo.result.diagnostics
    );
    assert_eq!(
        first_group_domain(&modulo),
        HirScanKeyDomain::IntegerRange { min: 0, max: 3 }
    );

    let widened = compile_and_get_result_la(
        r"
@ nucleum
functio widened(tensor<i32, [4]> xs, tensor<i32, [4]> keys) → tensor<i32, [4]> {
    redde scan via summa ex xs apud [i] pro keys[i] + 1 filum lane sit value { redde value }
}
",
    );
    assert!(
        widened.success(),
        "diagnostics: {:?}",
        widened.result.diagnostics
    );
    assert_eq!(
        first_group_domain(&widened),
        HirScanKeyDomain::IntegerRange {
            min: i128::from(i32::MIN) + 1,
            max: i128::from(i32::MAX) + 1,
        }
    );
}

fn first_group_domain(unit: &crate::test_support::AnalyzedFixture) -> HirScanKeyDomain {
    let function = unit
        .result
        .hir
        .as_ref()
        .expect("analyzed HIR")
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(function) => Some(function),
            _ => None,
        })
        .expect("scan function");
    let HirStatementKind::Return(Some(value)) =
        &function.body.as_ref().expect("body").statements[0].kind
    else {
        panic!("expected scan return expression");
    };
    let HirExpressionKind::Scan {
        group_domain: Some(domain),
        ..
    } = &value.kind
    else {
        panic!("expected proven grouped scan domain: {:?}", value.kind);
    };
    assert_eq!(domain.key_domains.len(), 1);
    domain.key_domains[0]
}

#[test]
fn scan_positional_operators_are_refused_by_typecheck() {
    for word in ["prima", "argmaxima", "argminima"] {
        let source = format!(
            r"
@ nucleum
functio prefixes(tensor<f32, [4]> xs) → tensor<f32, [4]> {{
    redde scan via {word} ex xs apud [i] filum lane sit value {{ redde value }}
}}
"
        );
        let result = compile_and_get_result_la(&source);
        assert!(
            result
                .result
                .diagnostics
                .iter()
                .any(|d| d.kind == crate::SemanticErrorKind::TypeMismatch
                    && d.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::ScanOperatorUnsupported)),
            "{word}: {:?}",
            result.result.diagnostics
        );
    }
}

#[test]
fn symbolic_scan_preserves_the_term_element_type() {
    // Until source lowering admits policy words, exercise the typechecker on
    // a scan produced by the normal pipeline with only its operator replaced.
    let mut fixture = compile_and_get_result_la(
        r"
@ nucleum
functio prefixes(tensor<f32, [4]> xs) → tensor<f32, [4]> {
    redde scan via maxima ex xs apud [i] filum lane sit value { redde value }
}
",
    );
    assert!(fixture.success(), "{:?}", fixture.result.diagnostics);
    let policy = fixture.interner.intern("V");
    let module = fixture.result.hir.as_mut().expect("HIR");
    let function = module
        .items
        .iter_mut()
        .find_map(|item| match &mut item.kind {
            HirItemKind::Function(function) => Some(function),
            _ => None,
        })
        .expect("function");
    let HirStatementKind::Return(Some(value)) =
        &mut function.body.as_mut().unwrap().statements[0].kind
    else {
        panic!("expected return");
    };
    let expected = value.ty.expect("concrete scan type");
    let HirExpressionKind::Scan { op, .. } = &mut value.kind else {
        panic!("expected scan");
    };
    *op = radix_hir::HirReductionOp::Param(policy);
    let mut checker = super::TypeChecker::new(
        &fixture.result.resolver,
        &mut fixture.result.types,
        Some(&fixture.interner),
        radix_target::Target::HirRust,
    );
    checker.check_program(module);
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);
    let function = module
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(function) => Some(function),
            _ => None,
        })
        .unwrap();
    let HirStatementKind::Return(Some(value)) = &function.body.as_ref().unwrap().statements[0].kind
    else {
        panic!("expected return");
    };
    let radix_types::Type::Tensor(expected_element, _) = fixture.result.types.get(expected) else {
        panic!("expected tensor type");
    };
    let radix_types::Type::Tensor(actual_element, _) = fixture.result.types.get(value.ty.unwrap())
    else {
        panic!("expected symbolic scan tensor type");
    };
    assert_eq!(actual_element, expected_element);
}
