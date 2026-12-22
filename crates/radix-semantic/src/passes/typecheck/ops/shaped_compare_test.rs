//! Companion unit tests for square lattice comparisons (`⊏`, `⊑`, `⊐`, `⊒`)
//! and their zero-underscore methods (`below`, `beloweq`, `above`, `aboveeq`).

use crate::PassConfig;
use crate::SemanticErrorKind;
use crate::passes::typecheck::test_support::{
    AnalyzedFixture, analyze_ok_la, analyze_source_la, analyze_source_with_config,
};
use radix_diagnostics::{DiagnosticArg, DiagnosticId};
use radix_hir::{HirExpression, HirExpressionKind, HirItemKind, HirStatementKind};
use radix_types::shaped_compare::{ShapedCompareBroadcast, ShapedCompareOp, ShapedFamily};
use radix_types::{NumericWidth, Primitive, Type};

fn assert_rejects_shaped_compare_la(source: &str, expected: DiagnosticId, op: &str) {
    let fixture = analyze_source_la(source);
    assert!(
        !fixture.is_ok(),
        "expected shaped-compare rejection `{expected:?}` for `{op}`, got ok"
    );
    assert!(
        fixture.diagnostics.iter().any(|diag| {
            diag.is_error()
                && diag.kind == SemanticErrorKind::OperandTypesInvalid
                && diag.diagnostic_id == Some(expected)
                && diag.args.contains(&DiagnosticArg::new("op", op))
        }),
        "expected SEM011 `{expected:?}` with op `{op}`, got: {:?}",
        fixture.diagnostics
    );
}

fn assert_rejects_shaped_compare_en(source: &str, expected: DiagnosticId, op: &str) {
    let pack = crate::locale::LocalePack::from_toml_str(include_str!(
        "../../../../../../locale/en/pack.toml"
    ))
    .expect("en pack parses");
    let config = PassConfig {
        locale_pack: Some(pack),
        ..PassConfig::for_checking()
    };
    let fixture = analyze_source_with_config(source, config);
    assert!(
        !fixture.is_ok(),
        "expected shaped-compare rejection `{expected:?}` for `{op}`, got ok"
    );
    assert!(
        fixture.diagnostics.iter().any(|diag| {
            diag.is_error()
                && diag.kind == SemanticErrorKind::OperandTypesInvalid
                && diag.diagnostic_id == Some(expected)
                && diag.args.contains(&DiagnosticArg::new("op", op))
        }),
        "expected SEM011 `{expected:?}` with op `{op}`, got: {:?}",
        fixture.diagnostics
    );
}

fn first_fn_return_expr(fixture: &AnalyzedFixture) -> &HirExpression {
    let hir = fixture.hir.as_ref().expect("expected HIR");
    let func = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(func) => Some(func),
            _ => None,
        })
        .expect("expected function item");
    let body = func.body.as_ref().expect("expected function body");
    body.statements
        .iter()
        .find_map(|stmt| match &stmt.kind {
            HirStatementKind::Return(Some(expr)) => Some(expr),
            _ => None,
        })
        .expect("expected return expression")
}

#[test]
fn glyph_and_method_forms_lower_to_shared_shaped_compare_with_bool_result_and_operand_order() {
    let families = [
        ("tensor<f32, [4]>", ShapedFamily::Tensor),
        ("vector<f32, magnitudo 4>", ShapedFamily::Vector),
        ("matrix<f32, [2, 2]>", ShapedFamily::Matrix),
    ];
    let ops = [
        ("⊏", "below", ShapedCompareOp::Below),
        ("⊑", "beloweq", ShapedCompareOp::BelowEq),
        ("⊐", "above", ShapedCompareOp::Above),
        ("⊒", "aboveeq", ShapedCompareOp::AboveEq),
    ];

    for (ty_syntax, expected_family) in families {
        for (glyph, method, expected_op) in ops {
            let glyph_src = format!(
                "functio cmp({ty_syntax} left_arg, {ty_syntax} right_arg) → bivalens {{ redde left_arg {glyph} right_arg }}"
            );
            let method_src = format!(
                "functio cmp({ty_syntax} left_arg, {ty_syntax} right_arg) → bivalens {{ redde left_arg.{method}(right_arg) }}"
            );
            for (label, src) in [("glyph", glyph_src), ("method", method_src)] {
                let fixture = analyze_ok_la(&src);
                let expr = first_fn_return_expr(&fixture);
                assert_eq!(
                    fixture.types.get(expr.ty.expect("expr type")),
                    &Type::Primitive(Primitive::Bool),
                    "{label} {ty_syntax} {method} must have scalar bool type"
                );
                let HirExpressionKind::ShapedCompare(compare) = &expr.kind else {
                    panic!(
                        "{label} {ty_syntax} {method} must lower to HirExpressionKind::ShapedCompare"
                    );
                };
                assert_eq!(compare.op, expected_op);
                assert_eq!(compare.ty.family, expected_family);
                assert_eq!(compare.broadcast(), ShapedCompareBroadcast::Shapes);
                assert_eq!(
                    fixture.types.get(compare.ty.element),
                    &Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
                );
                let HirExpressionKind::Path(left_def) = compare.operands.left().kind else {
                    panic!("expected path on left");
                };
                let HirExpressionKind::Path(right_def) = compare.operands.right().kind else {
                    panic!("expected path on right");
                };
                assert_ne!(
                    left_def, right_def,
                    "distinct operands must preserve source order"
                );
                let hir = fixture.hir.as_ref().expect("expected HIR");
                let HirItemKind::Function(func) = &hir.items[0].kind else {
                    panic!("expected function");
                };
                assert_eq!(left_def, func.params[0].def_id);
                assert_eq!(right_def, func.params[1].def_id);
            }
        }
    }
}

#[test]
fn both_scalar_broadcast_directions_propagate_literal_type_and_preserve_order() {
    let shape_scalar =
        analyze_ok_la("functio cmp(tensor<f32, [4]> probs) → bivalens { redde probs ⊒ 0.0 }");
    let expr = first_fn_return_expr(&shape_scalar);
    let HirExpressionKind::ShapedCompare(compare) = &expr.kind else {
        panic!("expected ShapedCompare");
    };
    assert_eq!(compare.op, ShapedCompareOp::AboveEq);
    assert_eq!(compare.broadcast(), ShapedCompareBroadcast::ShapeScalar);
    assert_eq!(
        shape_scalar
            .types
            .get(compare.operands.right().ty.expect("scalar ty")),
        &Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
    );

    let scalar_shape =
        analyze_ok_la("functio cmp(tensor<f32, [4]> probs) → bivalens { redde 0.0 ⊑ probs }");
    let expr = first_fn_return_expr(&scalar_shape);
    let HirExpressionKind::ShapedCompare(compare) = &expr.kind else {
        panic!("expected ShapedCompare");
    };
    assert_eq!(compare.op, ShapedCompareOp::BelowEq);
    assert_eq!(compare.broadcast(), ShapedCompareBroadcast::ScalarShape);
    assert_eq!(
        scalar_shape
            .types
            .get(compare.operands.left().ty.expect("scalar ty")),
        &Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
    );

    let method_scalar =
        analyze_ok_la("functio cmp(vector<i32, magnitudo 3> v) → bivalens { redde v.above(0) }");
    let expr = first_fn_return_expr(&method_scalar);
    let HirExpressionKind::ShapedCompare(compare) = &expr.kind else {
        panic!("expected ShapedCompare");
    };
    assert_eq!(compare.op, ShapedCompareOp::Above);
    assert_eq!(compare.ty.family, ShapedFamily::Vector);
    assert_eq!(compare.broadcast(), ShapedCompareBroadcast::ShapeScalar);
    assert_eq!(
        method_scalar
            .types
            .get(compare.operands.right().ty.expect("scalar ty")),
        &Type::SizedNumeric(Primitive::Int, NumericWidth::I32)
    );
}

#[test]
fn non_shaped_operands_rejected_with_structured_diagnostic() {
    for src in [
        "functio f(copia<signatus> a, copia<signatus> b) → bivalens { redde a ⊏ b }",
        "functio f(intervallum<signatus> a, intervallum<signatus> b) → bivalens { redde a ⊏ b }",
        "functio f(lista<signatus> a, lista<signatus> b) → bivalens { redde a ⊏ b }",
        "functio f(textus a, textus b) → bivalens { redde a ⊏ b }",
        "functio f(signatus a, signatus b) → bivalens { redde a ⊏ b }",
        "functio f(f32 a, f32 b) → bivalens { redde a ⊏ b }",
    ] {
        assert_rejects_shaped_compare_la(src, DiagnosticId::ShapedCompareRequiresShaped, "⊏");
    }
}

#[test]
fn cross_family_and_non_shaped_peer_rejected_with_structured_diagnostic() {
    assert_rejects_shaped_compare_la(
        "functio f(tensor<f32, [4]> a, vector<f32, magnitudo 4> b) → bivalens { redde a ⊏ b }",
        DiagnosticId::ShapedCompareFamilyMismatch,
        "⊏",
    );
    assert_rejects_shaped_compare_la(
        "functio f(vector<f32, magnitudo 4> a, matrix<f32, [2, 2]> b) → bivalens { redde a ⊑ b }",
        DiagnosticId::ShapedCompareFamilyMismatch,
        "⊑",
    );
    assert_rejects_shaped_compare_la(
        "functio f(tensor<f32, [4]> a, lista<f32> b) → bivalens { redde a ⊐ b }",
        DiagnosticId::ShapedCompareFamilyMismatch,
        "⊐",
    );
    assert_rejects_shaped_compare_la(
        "functio f(tensor<f32, [4]> a, vector<f32, magnitudo 4> b) → bivalens { redde a.below(b) }",
        DiagnosticId::ShapedCompareFamilyMismatch,
        "below",
    );
}

#[test]
fn mismatched_shapes_and_element_types_rejected_with_structured_diagnostics() {
    assert_rejects_shaped_compare_la(
        "functio f(tensor<f32, [3]> a, tensor<f32, [4]> b) → bivalens { redde a ⊏ b }",
        DiagnosticId::ShapedCompareShapeMismatch,
        "⊏",
    );
    assert_rejects_shaped_compare_la(
        "functio f(vector<f32, magnitudo 2> a, vector<f32, magnitudo 3> b) → bivalens { redde a ⊑ b }",
        DiagnosticId::ShapedCompareShapeMismatch,
        "⊑",
    );
    assert_rejects_shaped_compare_la(
        "functio f(matrix<f32, [2, 2]> a, matrix<f32, [2, 3]> b) → bivalens { redde a.above(b) }",
        DiagnosticId::ShapedCompareShapeMismatch,
        "above",
    );
    assert_rejects_shaped_compare_la(
        "functio f(tensor<f32, [3]> a, tensor<f64, [3]> b) → bivalens { redde a ⊒ b }",
        DiagnosticId::ShapedCompareElementTypeMismatch,
        "⊒",
    );
    assert_rejects_shaped_compare_la(
        "functio f(tensor<f32, [3]> a) → bivalens { redde a ⊏ 1 }",
        DiagnosticId::ShapedCompareElementTypeMismatch,
        "⊏",
    );
    assert_rejects_shaped_compare_la(
        "functio f(tensor<f32, [3]> a) → bivalens { redde 1 ⊏ a }",
        DiagnosticId::ShapedCompareElementTypeMismatch,
        "⊏",
    );
    assert_rejects_shaped_compare_la(
        "functio f(tensor<f32, [3]> a) → bivalens { redde a.beloweq(1) }",
        DiagnosticId::ShapedCompareElementTypeMismatch,
        "beloweq",
    );
}

#[test]
fn non_numeric_elements_and_scalars_rejected_with_structured_diagnostic() {
    assert_rejects_shaped_compare_la(
        "functio f(tensor<bivalens, [2]> a, tensor<bivalens, [2]> b) → bivalens { redde a ⊏ b }",
        DiagnosticId::ShapedCompareNumericElementRequired,
        "⊏",
    );
    assert_rejects_shaped_compare_la(
        "functio f(tensor<bivalens, [2]> a, tensor<bivalens, [2]> b) → bivalens { redde a.below(b) }",
        DiagnosticId::ShapedCompareNumericElementRequired,
        "below",
    );
    assert_rejects_shaped_compare_la(
        "functio f(tensor<f32, [2]> a) → bivalens { redde a ⊐ verum }",
        DiagnosticId::ShapedCompareNumericElementRequired,
        "⊐",
    );
    assert_rejects_shaped_compare_en(
        "fn f(tensor<bool, [2]> a, tensor<bool, [2]> b) → bool { return a.aboveeq(b) }",
        DiagnosticId::ShapedCompareNumericElementRequired,
        "aboveeq",
    );
}
