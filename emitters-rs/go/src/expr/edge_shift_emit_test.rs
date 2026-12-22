//! Pins Go emission for tensor `disloco` (`shift`), `limes` (`edge<P>`),
//! generic policy forwarding, and shifted-tensor `coalesce`.

use super::*;
use radix_hir::{DefId, HirCallArg, HirExpression, HirExpressionKind, HirId, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{BuiltinTensorEdgePolicy, IndexExpr, Primitive, Type, TypeId, TypeTable};

fn tensor(types: &mut TypeTable, element: TypeId) -> TypeId {
    let dim = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    types.tensor_with_shape(element, shape)
}

fn empty_hir() -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn limes_emits_builtin_param_and_custom_policies() {
    let mut interner = Interner::new();
    let method = interner.intern("limes");
    let mut types = TypeTable::new();
    let f32_ty = types.primitive(Primitive::Float);
    let tensor_ty = tensor(&mut types, f32_ty);

    let receiver = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(tensor_ty),
        span: Span::new(0, 1),
    };

    let param_sym = interner.intern("P");
    let param_ty = types.intern(Type::Param(param_sym));
    let hir = empty_hir();
    let codegen = GoCodegen::new(&hir, &types, &interner);

    for (policy, expected) in [
        (BuiltinTensorEdgePolicy::Clamp, "rt.TensorLimes("),
        (BuiltinTensorEdgePolicy::Reflect, "rt.TensorEdgeReflect{}"),
        (BuiltinTensorEdgePolicy::Wrap, "rt.TensorEdgeWrap{}"),
    ] {
        let mut types_case = TypeTable::new();
        let policy_ty = types_case.tensor_edge_policy(policy);
        let f32_case = types_case.primitive(Primitive::Float);
        let tensor_case = tensor(&mut types_case, f32_case);
        let recv_case = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Path(DefId(1)),
            ty: Some(tensor_case),
            span: Span::new(0, 1),
        };
        let cg = GoCodegen::new(&hir, &types_case, &interner);
        let call = MethodCall {
            method,
            type_args: &[policy_ty],
            args: &[],
            result_ty: Some(tensor_case),
        };
        let mut writer = CodeWriter::new();
        let handled = try_generate_translated_method_call(&cg, &recv_case, &call, &mut writer)
            .expect("builtin limes emits");
        assert!(handled);
        let code = writer.finish();
        assert!(code.contains(expected), "expected `{expected}` in `{code}`");
    }

    let call = MethodCall {
        method,
        type_args: &[param_ty],
        args: &[],
        result_ty: Some(tensor_ty),
    };
    let mut writer = CodeWriter::new();
    let handled = try_generate_translated_method_call(&codegen, &receiver, &call, &mut writer)
        .expect("generic param limes emits");
    assert!(handled);
    let code = writer.finish();
    assert!(
        code.contains("rt.TensorLimes(") && code.contains("*new(P)"),
        "expected `rt.TensorLimes(..., *new(P))` in `{code}`"
    );
}

#[test]
fn generic_call_emits_explicit_edge_policy_type_arg() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let policy_ty = types.tensor_edge_policy(BuiltinTensorEdgePolicy::Clamp);
    let callee = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: None,
        span: Span::new(0, 1),
    };
    let hir = empty_hir();
    let codegen = GoCodegen::new(&hir, &types, &interner);
    let mut writer = CodeWriter::new();
    let args: [HirCallArg; 0] = [];
    generate_call_expr(
        &codegen,
        &callee,
        &[policy_ty],
        &args,
        HirId(2),
        &mut writer,
    )
    .expect("generic call with edge policy emits");
    let code = writer.finish();
    assert!(
        code.contains("[rt.TensorEdgeClamp]()"),
        "expected `[rt.TensorEdgeClamp]()` in `{code}`"
    );
}

#[test]
fn shifted_tensor_coalesce_emits_runtime_coalesce() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let f32_ty = types.primitive(Primitive::Float);
    let opt_f32_ty = types.option(f32_ty);
    let shifted_ty = tensor(&mut types, opt_f32_ty);
    let result_ty = tensor(&mut types, f32_ty);

    let lhs = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(shifted_ty),
        span: Span::new(0, 1),
    };
    let rhs = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Float(0.0)),
        ty: Some(f32_ty),
        span: Span::new(0, 1),
    };
    let expr = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Binary(
            radix_hir::HirBinOp::Coalesce,
            Box::new(lhs.clone()),
            Box::new(rhs.clone()),
        ),
        ty: Some(result_ty),
        span: Span::new(0, 1),
    };

    let hir = empty_hir();
    let codegen = GoCodegen::new(&hir, &types, &interner);
    let mut writer = CodeWriter::new();
    super::option::generate_coalesce_expr(&codegen, &expr, &lhs, &rhs, &mut writer)
        .expect("shifted tensor coalesce emits");
    let code = writer.finish();
    assert!(
        code.contains("rt.TensorCoalesceOptional("),
        "expected `rt.TensorCoalesceOptional(` in `{code}`"
    );

    let disloco_sym = interner.intern("disloco");
    let shifted_call = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::MethodCall(
            Box::new(lhs.clone()),
            disloco_sym,
            Vec::new(),
            Vec::new(),
            None,
        ),
        ty: Some(shifted_ty),
        span: Span::new(0, 1),
    };
    let plain_codegen = GoCodegen::new(&hir, &types, &interner);
    let mut call_writer = CodeWriter::new();
    super::option::generate_coalesce_expr(
        &plain_codegen,
        &expr,
        &shifted_call,
        &rhs,
        &mut call_writer,
    )
    .expect("direct disloco coalesce emits");
    let call_code = call_writer.finish();
    assert!(
        call_code.contains("rt.TensorCoalesceOptional("),
        "expected `rt.TensorCoalesceOptional(` in `{call_code}`"
    );
}

#[test]
fn ordinary_optional_tensor_coalesce_emits_elementwise_helper() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let f32_ty = types.primitive(Primitive::Float);
    let opt_f32_ty = types.option(f32_ty);
    let opt_tensor_ty = tensor(&mut types, opt_f32_ty);
    let result_ty = tensor(&mut types, f32_ty);

    let lhs = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(opt_tensor_ty),
        span: Span::new(0, 1),
    };
    let scalar_rhs = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Float(0.0)),
        ty: Some(f32_ty),
        span: Span::new(0, 1),
    };
    let scalar_expr = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Binary(
            radix_hir::HirBinOp::Coalesce,
            Box::new(lhs.clone()),
            Box::new(scalar_rhs.clone()),
        ),
        ty: Some(result_ty),
        span: Span::new(0, 1),
    };
    let tensor_rhs = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Path(DefId(2)),
        ty: Some(result_ty),
        span: Span::new(0, 1),
    };
    let tensor_expr = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::Binary(
            radix_hir::HirBinOp::Coalesce,
            Box::new(lhs.clone()),
            Box::new(tensor_rhs.clone()),
        ),
        ty: Some(result_ty),
        span: Span::new(0, 1),
    };

    let hir = empty_hir();
    let codegen = GoCodegen::new(&hir, &types, &interner);

    let mut scalar_writer = CodeWriter::new();
    super::option::generate_coalesce_expr(
        &codegen,
        &scalar_expr,
        &lhs,
        &scalar_rhs,
        &mut scalar_writer,
    )
    .expect("ordinary optional tensor scalar coalesce emits");
    let scalar_code = scalar_writer.finish();
    assert!(
        scalar_code.contains("rt.TensorCoalesceOptional("),
        "expected `rt.TensorCoalesceOptional(` in `{scalar_code}`"
    );

    let mut tensor_writer = CodeWriter::new();
    super::option::generate_coalesce_expr(
        &codegen,
        &tensor_expr,
        &lhs,
        &tensor_rhs,
        &mut tensor_writer,
    )
    .expect("ordinary optional tensor tensor coalesce emits");
    let tensor_code = tensor_writer.finish();
    assert!(
        tensor_code.contains("rt.TensorCoalesceOptionalTensor("),
        "expected `rt.TensorCoalesceOptionalTensor(` in `{tensor_code}`"
    );
}

#[test]
fn binding_reassigned_to_shift_uses_per_use_expression_provenance() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let f32_ty = types.primitive(Primitive::Float);
    let opt_f32_ty = types.option(f32_ty);
    let opt_tensor_ty = tensor(&mut types, opt_f32_ty);
    let result_ty = tensor(&mut types, f32_ty);

    let early_use = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(opt_tensor_ty),
        span: Span::new(0, 1),
    };
    let later_use = HirExpression {
        id: HirId(20),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(opt_tensor_ty),
        span: Span::new(0, 1),
    };
    let rhs = HirExpression {
        id: HirId(30),
        kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Float(0.0)),
        ty: Some(f32_ty),
        span: Span::new(0, 1),
    };
    let early_coalesce = HirExpression {
        id: HirId(11),
        kind: HirExpressionKind::Binary(
            radix_hir::HirBinOp::Coalesce,
            Box::new(early_use.clone()),
            Box::new(rhs.clone()),
        ),
        ty: Some(result_ty),
        span: Span::new(0, 1),
    };
    let later_coalesce = HirExpression {
        id: HirId(21),
        kind: HirExpressionKind::Binary(
            radix_hir::HirBinOp::Coalesce,
            Box::new(later_use.clone()),
            Box::new(rhs.clone()),
        ),
        ty: Some(result_ty),
        span: Span::new(0, 1),
    };

    let hir = empty_hir();
    let codegen = GoCodegen::new(&hir, &types, &interner);

    let mut early_writer = CodeWriter::new();
    super::option::generate_coalesce_expr(
        &codegen,
        &early_coalesce,
        &early_use,
        &rhs,
        &mut early_writer,
    )
    .expect("early ordinary coalesce emits");
    let early_code = early_writer.finish();
    assert!(
        early_code.contains("rt.TensorCoalesceOptional("),
        "expected `rt.TensorCoalesceOptional(` for pre-shift use, got `{early_code}`"
    );

    let mut later_writer = CodeWriter::new();
    super::option::generate_coalesce_expr(
        &codegen,
        &later_coalesce,
        &later_use,
        &rhs,
        &mut later_writer,
    )
    .expect("later shifted coalesce emits");
    let later_code = later_writer.finish();
    assert!(
        later_code.contains("rt.TensorCoalesceOptional("),
        "expected `rt.TensorCoalesceOptional(` for post-shift use, got `{later_code}`"
    );
}

#[test]
fn shifting_optional_element_tensor_uses_pointer_carrier_helpers() {
    let mut interner = Interner::new();
    let disloco = interner.intern("disloco");
    let limes = interner.intern("limes");
    let mut types = TypeTable::new();
    let f32_ty = types.primitive(Primitive::Float);
    let opt_f32_ty = types.option(f32_ty);
    let nested_opt_f32_ty = types.option(opt_f32_ty);
    let opt_tensor_ty = tensor(&mut types, opt_f32_ty);
    let shifted_opt_tensor_ty = tensor(&mut types, nested_opt_f32_ty);
    let clamp_ty = types.tensor_edge_policy(BuiltinTensorEdgePolicy::Clamp);

    let receiver = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(opt_tensor_ty),
        span: Span::new(0, 1),
    };
    let shift_arg = HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Path(DefId(2)),
            ty: None,
            span: Span::new(0, 1),
        },
        span: Span::new(0, 1),
    };
    let hir = empty_hir();
    let codegen = GoCodegen::new(&hir, &types, &interner);

    let disloco_call = MethodCall {
        method: disloco,
        type_args: &[],
        args: &[shift_arg],
        result_ty: Some(shifted_opt_tensor_ty),
    };
    let mut disloco_writer = CodeWriter::new();
    let handled = try_generate_translated_method_call(
        &codegen,
        &receiver,
        &disloco_call,
        &mut disloco_writer,
    )
    .expect("disloco on optional-element tensor emits");
    assert!(handled);
    let disloco_code = disloco_writer.finish();
    assert!(
        disloco_code.contains("rt.TensorDislocoPtr("),
        "expected `rt.TensorDislocoPtr(` in `{disloco_code}`"
    );
    assert!(
        !disloco_code.contains("rt.TensorDisloco("),
        "must not emit `rt.TensorDisloco(` in `{disloco_code}`"
    );

    let shifted_receiver = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Path(DefId(3)),
        ty: Some(shifted_opt_tensor_ty),
        span: Span::new(0, 1),
    };
    let limes_call = MethodCall {
        method: limes,
        type_args: &[clamp_ty],
        args: &[],
        result_ty: Some(opt_tensor_ty),
    };
    let mut limes_writer = CodeWriter::new();
    let handled = try_generate_translated_method_call(
        &codegen,
        &shifted_receiver,
        &limes_call,
        &mut limes_writer,
    )
    .expect("limes on shifted optional-element tensor emits");
    assert!(handled);
    let limes_code = limes_writer.finish();
    assert!(
        limes_code.contains("rt.TensorLimesPtr("),
        "expected `rt.TensorLimesPtr(` in `{limes_code}`"
    );

    let scalar_fallback = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Path(DefId(4)),
        ty: Some(opt_f32_ty),
        span: Span::new(0, 1),
    };
    let scalar_coalesce = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::Binary(
            radix_hir::HirBinOp::Coalesce,
            Box::new(shifted_receiver.clone()),
            Box::new(scalar_fallback.clone()),
        ),
        ty: Some(opt_tensor_ty),
        span: Span::new(0, 1),
    };
    let mut scalar_writer = CodeWriter::new();
    super::option::generate_coalesce_expr(
        &codegen,
        &scalar_coalesce,
        &shifted_receiver,
        &scalar_fallback,
        &mut scalar_writer,
    )
    .expect("scalar coalesce on shifted optional-element tensor emits");
    let scalar_code = scalar_writer.finish();
    assert!(
        scalar_code.contains("rt.TensorCoalesceOptionalPtr("),
        "expected `rt.TensorCoalesceOptionalPtr(` in `{scalar_code}`"
    );

    let tensor_fallback = HirExpression {
        id: HirId(6),
        kind: HirExpressionKind::Path(DefId(5)),
        ty: Some(opt_tensor_ty),
        span: Span::new(0, 1),
    };
    let tensor_coalesce = HirExpression {
        id: HirId(7),
        kind: HirExpressionKind::Binary(
            radix_hir::HirBinOp::Coalesce,
            Box::new(shifted_receiver.clone()),
            Box::new(tensor_fallback.clone()),
        ),
        ty: Some(opt_tensor_ty),
        span: Span::new(0, 1),
    };
    let mut tensor_writer = CodeWriter::new();
    super::option::generate_coalesce_expr(
        &codegen,
        &tensor_coalesce,
        &shifted_receiver,
        &tensor_fallback,
        &mut tensor_writer,
    )
    .expect("tensor coalesce on shifted optional-element tensor emits");
    let tensor_code = tensor_writer.finish();
    assert!(
        tensor_code.contains("rt.TensorCoalesceOptionalPtrTensor("),
        "expected `rt.TensorCoalesceOptionalPtrTensor(` in `{tensor_code}`"
    );
}
