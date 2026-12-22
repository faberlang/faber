use super::*;
use crate::SwiftCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::TypeTable;

fn test_codegen(table: &TypeTable) -> SwiftCodegen<'_> {
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    SwiftCodegen::new(
        // Leak a box to get a static reference. This is safe in tests
        // because the program lives for the test duration.
        Box::leak(Box::new(hir)),
        table,
        Box::leak(Box::new(interner)),
    )
}

#[test]
fn unsupported_tensor_arithmetic_uses_the_shared_lift_issue() {
    let mut types = radix_types::TypeTable::new();
    let f32_ty = types.intern(radix_types::Type::SizedNumeric(
        radix_types::Primitive::Float,
        radix_types::NumericWidth::F32,
    ));
    let dim = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![dim]));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let operand = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
        ty: Some(tensor_ty),
        span: Span::new(0, 0),
    };
    let codegen = test_codegen(&types);
    let mut writer = CodeWriter::new();
    let error = generate_binary_expr(
        &codegen,
        &operand,
        HirBinOp::Add,
        &operand,
        &operand,
        &mut writer,
    )
    .expect_err("unsupported tensor arithmetic must fail closed");
    assert!(error.args.iter().any(|arg| {
        arg.name == "issue" && arg.value == "tensor_lift_unsupported_on_target_not_yet"
    }));
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "target" && arg.value == "swift")
    );
}

#[test]
fn coalesce_maps_nullable_tensor_cells_to_the_typed_fallback() {
    let mut types = radix_types::TypeTable::new();
    let number = types.primitive(radix_types::Primitive::Int);
    let nullable = types.option(number);
    let dim = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![dim]));
    let nullable_tensor = types.tensor_with_shape(nullable, shape);
    let result_tensor = types.tensor_with_shape(number, shape);
    let lhs = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
        ty: Some(nullable_tensor),
        span: Span::new(0, 0),
    };
    let rhs = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: None,
        span: Span::new(0, 0),
    };
    let expr = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Binary(
            HirBinOp::Coalesce,
            Box::new(lhs.clone()),
            Box::new(rhs.clone()),
        ),
        ty: Some(result_tensor),
        span: Span::new(0, 0),
    };
    let codegen = test_codegen(&types);
    let mut writer = CodeWriter::new();

    generate_binary_expr(&codegen, &expr, HirBinOp::Coalesce, &lhs, &rhs, &mut writer)
        .expect("typed nullable tensor coalesces elementwise");
    let swift = writer.finish();
    assert!(swift.contains("FaberTensor<Int>"), "{swift}");
    assert!(swift.contains("let _fabr2: Int = 0"), "{swift}");
    assert!(swift.contains("mapCells { l in"), "{swift}");
    assert!(swift.contains("l ?? _fabr"), "{swift}");
}

#[test]
fn tensor_coalesce_with_tensor_fallback_keeps_the_shared_refusal() {
    let mut types = radix_types::TypeTable::new();
    let number = types.primitive(radix_types::Primitive::Int);
    let nullable = types.option(number);
    let dim = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![dim]));
    let lhs_ty = types.tensor_with_shape(nullable, shape);
    let rhs_ty = types.tensor_with_shape(number, shape);
    let lhs = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
        ty: Some(lhs_ty),
        span: Span::new(0, 0),
    };
    let rhs = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: Some(rhs_ty),
        span: Span::new(0, 0),
    };
    let expr = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Binary(
            HirBinOp::Coalesce,
            Box::new(lhs.clone()),
            Box::new(rhs.clone()),
        ),
        ty: Some(rhs_ty),
        span: Span::new(0, 0),
    };
    let codegen = test_codegen(&types);
    let mut writer = CodeWriter::new();

    let error = generate_binary_expr(&codegen, &expr, HirBinOp::Coalesce, &lhs, &rhs, &mut writer)
        .expect_err("tensor fallback is not the supported coalesce lift shape");
    assert!(error.args.iter().any(|arg| {
        arg.name == "issue" && arg.value == "tensor_lift_unsupported_on_target_not_yet"
    }));
}

#[test]
fn widened_signed_256_nested_exact_arithmetic_lowers_through_int128() {
    use radix_hir::DefId;
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let i128_ty = types.intern(Type::SizedNumeric(
        Primitive::Int,
        radix_types::NumericWidth::SignedBits(128),
    ));
    let i256_ty = types.intern(Type::SizedNumeric(
        Primitive::Int,
        radix_types::NumericWidth::SignedBits(256),
    ));
    let mut interner = Interner::new();
    let cp_sym = interner.intern("cp");
    let hex_sym = interner.intern("hex_val");
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = SwiftCodegen::new(&hir, &types, &interner);
    codegen.names.register_def(DefId(1), cp_sym);
    codegen.names.register_def(DefId(2), hex_sym);

    let mul = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Binary(
            HirBinOp::Mul,
            Box::new(HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Path(DefId(1)),
                ty: Some(int_ty),
                span: Span::new(0, 0),
            }),
            Box::new(HirExpression {
                id: HirId(2),
                kind: HirExpressionKind::Literal(HirLiteral::Int(16)),
                ty: Some(int_ty),
                span: Span::new(0, 0),
            }),
        ),
        ty: Some(i128_ty),
        span: Span::new(0, 0),
    };
    let call_rhs = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: HirId(4),
                kind: HirExpressionKind::Path(DefId(2)),
                ty: None,
                span: Span::new(0, 0),
            }),
            vec![],
            vec![],
            None,
        ),
        ty: Some(int_ty),
        span: Span::new(0, 0),
    };
    let add = HirExpression {
        id: HirId(6),
        kind: HirExpressionKind::Binary(HirBinOp::Add, Box::new(mul), Box::new(call_rhs)),
        ty: Some(i256_ty),
        span: Span::new(0, 0),
    };
    let mut writer = CodeWriter::new();
    super::super::generate_expr(&codegen, &add, &mut writer).expect("widened exact add emits");
    let emitted = writer.finish();
    assert!(
        emitted.contains("faberXAddWide(faberXMulWide(Int128(cp), 16), Int128(hex_val()))"),
        "expected Int128 exact arithmetic lowering, got: {emitted}"
    );
}
