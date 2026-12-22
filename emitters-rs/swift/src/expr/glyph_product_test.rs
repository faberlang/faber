use super::*;
use crate::SwiftCodegen;
use radix_hir::{HirCallArg, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

fn test_codegen(table: &TypeTable) -> (SwiftCodegen<'_>, Interner) {
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    let codegen = SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        table,
        Box::leak(Box::new(Interner::new())),
    );
    (codegen, interner)
}

fn typed(v: u64, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Int(v)),
        ty: Some(ty),
        span: Span::new(0, 0),
    }
}

fn emit_bin(
    types: &TypeTable,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: TypeId,
) -> String {
    let (codegen, _) = test_codegen(types);
    let expr = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Binary(op, Box::new(lhs.clone()), Box::new(rhs.clone())),
        ty: Some(result_ty),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    super::super::ops::generate_binary_expr(&codegen, &expr, op, lhs, rhs, &mut writer)
        .expect("glyph product binary should emit");
    writer.finish()
}

#[test]
fn emits_vector_and_matrix_glyph_products() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape3 = types.intern_index(IndexExpr::Literal(3));
    let shape2 = types.intern_index(IndexExpr::Literal(2));
    let shape32 = types.intern_index(IndexExpr::Tuple(vec![shape3, shape2]));
    let shape23 = types.intern_index(IndexExpr::Tuple(vec![shape2, shape3]));
    let shape33 = types.intern_index(IndexExpr::Tuple(vec![shape3, shape3]));
    let vec3 = types.intern(Type::Vector(f32_ty, shape3));
    let vec2 = types.intern(Type::Vector(f32_ty, shape2));
    let mat32 = types.intern(Type::Matrix(f32_ty, shape32));
    let mat23 = types.intern(Type::Matrix(f32_ty, shape23));
    let mat33 = types.intern(Type::Matrix(f32_ty, shape33));

    let dot = emit_bin(
        &types,
        HirBinOp::Dot,
        &typed(1, vec3),
        &typed(2, vec3),
        f32_ty,
    );
    assert!(dot.contains("__left[__i] * __right[__i]"), "got: {dot}");

    let matmul = emit_bin(
        &types,
        HirBinOp::Dot,
        &typed(1, mat32),
        &typed(2, mat23),
        mat33,
    );
    assert!(
        matmul.contains("FaberMatrix(data: __out, rows: __rows, cols: __cols)"),
        "got: {matmul}"
    );

    let matvec = emit_bin(
        &types,
        HirBinOp::Dot,
        &typed(1, mat32),
        &typed(2, vec2),
        vec3,
    );
    assert!(
        matvec.contains("matrix application shape mismatch"),
        "got: {matvec}"
    );

    let vecmat = emit_bin(
        &types,
        HirBinOp::Dot,
        &typed(1, vec3),
        &typed(2, mat32),
        vec2,
    );
    assert!(
        vecmat.contains("__right.data[__i * __cols + __j]"),
        "got: {vecmat}"
    );

    let cross = emit_bin(
        &types,
        HirBinOp::Cross,
        &typed(1, vec3),
        &typed(2, vec3),
        vec3,
    );
    assert!(
        cross.contains("vector transversum shape mismatch"),
        "got: {cross}"
    );

    let outer = emit_bin(
        &types,
        HirBinOp::TensorProduct,
        &typed(1, vec3),
        &typed(2, vec2),
        mat32,
    );
    assert!(
        outer.contains("for __lv in __left { for __rv in __right"),
        "got: {outer}"
    );

    let hadamard_mat = emit_bin(
        &types,
        HirBinOp::Hadamard,
        &typed(1, mat32),
        &typed(2, mat32),
        mat32,
    );
    assert!(
        hadamard_mat.contains("__left.data[__i] * __right.data[__i]"),
        "got: {hadamard_mat}"
    );

    let hadamard_vec_div = emit_bin(
        &types,
        HirBinOp::HadamardDiv,
        &typed(1, vec3),
        &typed(2, vec3),
        vec3,
    );
    assert!(
        hadamard_vec_div.contains("__left[__i] / __right[__i]"),
        "got: {hadamard_vec_div}"
    );
}

#[test]
fn emits_exact_integer_matmul_with_checked_cell_store() {
    let mut types = TypeTable::new();
    let i8_ty = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let shape1 = types.intern_index(IndexExpr::Literal(1));
    let shape2 = types.intern_index(IndexExpr::Literal(2));
    let shape12 = types.intern_index(IndexExpr::Tuple(vec![shape1, shape2]));
    let shape21 = types.intern_index(IndexExpr::Tuple(vec![shape2, shape1]));
    let shape11 = types.intern_index(IndexExpr::Tuple(vec![shape1, shape1]));
    let mat12 = types.intern(Type::Matrix(i8_ty, shape12));
    let mat21 = types.intern(Type::Matrix(i8_ty, shape21));
    let mat11 = types.intern(Type::Matrix(i8_ty, shape11));

    let code = emit_bin(
        &types,
        HirBinOp::Dot,
        &typed(1, mat12),
        &typed(2, mat21),
        mat11,
    );
    assert!(code.contains("faberXMul("), "got: {code}");
    assert!(code.contains("faberXAdd("), "got: {code}");
    assert!(code.contains("faberXStore("), "got: {code}");
    assert!(code.contains("\"collection element\""), "got: {code}");

    let (codegen, _) = test_codegen(&types);
    let expr = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Binary(
            HirBinOp::Dot,
            Box::new(typed(1, mat12)),
            Box::new(typed(2, mat21)),
        ),
        ty: Some(mat11),
        span: Span::new(0, 0),
    };
    assert!(uses_exact_helper(&codegen, &expr));
}

#[test]
fn emits_dot_and_matmul_methods() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape3 = types.intern_index(IndexExpr::Literal(3));
    let shape33 = types.intern_index(IndexExpr::Tuple(vec![shape3, shape3]));
    let vec3 = types.intern(Type::Vector(f32_ty, shape3));
    let mat33 = types.intern(Type::Matrix(f32_ty, shape33));

    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut interner = Interner::new();
    let dot_sym = interner.intern("dot");
    let matmul_sym = interner.intern("matmul");
    let codegen = SwiftCodegen::new(
        Box::leak(Box::new(hir)),
        &types,
        Box::leak(Box::new(interner)),
    );

    let dot_expr = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::MethodCall(
            Box::new(typed(1, vec3)),
            dot_sym,
            vec![],
            vec![HirCallArg {
                name: None,
                expr: typed(2, vec3),
                spread: false,
                marker: None,
                span: Span::new(0, 0),
            }],
            None,
        ),
        ty: Some(f32_ty),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    assert!(
        try_generate_method(
            &codegen,
            &dot_expr,
            &typed(1, vec3),
            dot_sym,
            &[HirCallArg {
                name: None,
                expr: typed(2, vec3),
                spread: false,
                marker: None,
                span: Span::new(0, 0),
            }],
            &mut writer,
        )
        .expect("dot method should emit")
    );
    assert!(writer.finish().contains("vector productum shape mismatch"));

    let matmul_expr = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::MethodCall(
            Box::new(typed(1, mat33)),
            matmul_sym,
            vec![],
            vec![HirCallArg {
                name: None,
                expr: typed(2, mat33),
                spread: false,
                marker: None,
                span: Span::new(0, 0),
            }],
            None,
        ),
        ty: Some(mat33),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    assert!(
        try_generate_method(
            &codegen,
            &matmul_expr,
            &typed(1, mat33),
            matmul_sym,
            &[HirCallArg {
                name: None,
                expr: typed(2, mat33),
                spread: false,
                marker: None,
                span: Span::new(0, 0),
            }],
            &mut writer,
        )
        .expect("matmul method should emit")
    );
    assert!(writer.finish().contains("matrix productum shape mismatch"));
}

#[test]
fn decimal_vector_and_matrix_glyph_products_fail_closed() {
    let mut types = TypeTable::new();
    let d64 = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let shape3 = types.intern_index(IndexExpr::Literal(3));
    let shape33 = types.intern_index(IndexExpr::Tuple(vec![shape3, shape3]));
    let vec3 = types.intern(Type::Vector(d64, shape3));
    let mat33 = types.intern(Type::Matrix(d64, shape33));
    let (codegen, _) = test_codegen(&types);

    for (op, lhs, rhs, res) in [
        (HirBinOp::Dot, vec3, vec3, d64),
        (HirBinOp::Dot, mat33, mat33, mat33),
        (HirBinOp::Cross, vec3, vec3, vec3),
        (HirBinOp::TensorProduct, vec3, vec3, mat33),
        (HirBinOp::Hadamard, vec3, vec3, vec3),
        (HirBinOp::HadamardDiv, mat33, mat33, mat33),
    ] {
        let lhs_expr = typed(1, lhs);
        let rhs_expr = typed(2, rhs);
        let expr = HirExpression {
            id: HirId(10),
            kind: HirExpressionKind::Binary(
                op,
                Box::new(lhs_expr.clone()),
                Box::new(rhs_expr.clone()),
            ),
            ty: Some(res),
            span: Span::new(0, 0),
        };
        let mut writer = CodeWriter::new();
        let err = super::super::ops::generate_binary_expr(
            &codegen,
            &expr,
            op,
            &lhs_expr,
            &rhs_expr,
            &mut writer,
        )
        .unwrap_err();
        let issue = err
            .args
            .iter()
            .find(|arg| arg.name == "issue")
            .map(|arg| arg.value.as_str());
        assert_eq!(issue, Some("swift_glyph_decimal_unsupported_not_yet"));
        assert!(!uses_exact_helper(&codegen, &expr));
    }
}
