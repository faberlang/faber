//! Algorithm edge case tests for `reverse_ad` transform.
//! Verifies single-binding, deep nesting, 3+ inputs, non-tensor param exclusion, ordering, dead bindings.

use crate::test_support::{
    dummy_def_id, dummy_symbol, make_span, setup_scalar, setup_tensor_inner,
};
use crate::{AirToMirContext, to_mir_program};
use handroll::{FxHashMap, FxHashSet};
use radix_air::reverse_ad::{is_tensor_type, transform_reverse_ad};
use radix_air::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirNameAllocator, AirOriginRole,
    AirParam, AirTensorOp, AirValueId, validate_program,
};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_types::{Primitive, Type, TypeId, TypeTable};

// ── Helpers ─────────────────────────────────────────────────────────────

/// Build a `TypeTable` with tensor<f32, [5]> and pre-intern types needed for
/// two-input (x, b) → (`grad_x`, `grad_b`) output. Returns (types, `tensor_ty`).
fn setup_two_tensor() -> (TypeTable, TypeId) {
    let (mut types, tensor_ty) = setup_tensor_inner();
    types.unit();
    types.tuple(vec![tensor_ty, tensor_ty]);
    (types, tensor_ty)
}

/// Build a `TypeTable` with tensor<f32, [5]> and pre-intern types for
/// three-input output.
fn setup_three_tensor() -> (TypeTable, TypeId) {
    let (mut types, tensor_ty) = setup_tensor_inner();
    types.unit();
    types.tuple(vec![tensor_ty, tensor_ty, tensor_ty]);
    (types, tensor_ty)
}

// ── Test 1: Single-binding Add ──────────────────────────────────────────

/// Primal has exactly ONE `TensorOp` binding: `v2 = Add(v0, v1)`, result = v2.
///
/// This is the minimal possible forward pass. It tests the off-by-one boundary
/// on the reverse walk: the companion must have exactly 2 Copy VJP bindings
/// (one per Add operand) and a 2-element result tuple.
#[test]
fn test_transform_single_binding_add() {
    // Pre-intern the gradient tuple (tensor, tensor) for 2-input output.
    let (types, tensor_ty) = setup_two_tensor();

    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(2),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Add,
                    args: vec![AirValueId(0), AirValueId(1)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(2)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("transform should succeed for single-binding Add");

    // ── Signature: x, b, residual, upstream = 4 params ────────────
    assert_eq!(companion.params.len(), 4);
    assert_eq!(
        companion.params[0].value,
        AirValueId(0),
        "first param should be x"
    );
    assert_eq!(
        companion.params[1].value,
        AirValueId(1),
        "second param should be b"
    );

    // ── Return type must be a 2-element tuple ──────────────────────
    let return_ty = types.get(companion.return_ty);
    assert!(matches!(return_ty, Type::Tuple(elems) if elems.len() == 2));

    // ── Replay section: 1 replay binding (the Add) ─────────────────
    let replay_count = primal.body.bindings.len();
    assert_eq!(replay_count, 1);
    assert!(matches!(
        &companion.body.bindings[0].expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Add,
            ..
        }
    ));

    // ── VJP section after replay: exactly 2 Copy bindings ──────────
    // The Add VJP is Copy(upstream) for each operand. With cot[replayed_v2] =
    // seeded as the upstream param, both Copy VJPs reference that value.
    let vjp_before_result =
        &companion.body.bindings[replay_count..companion.body.bindings.len() - 1];
    let copy_bindings: Vec<&AirBinding> = vjp_before_result
        .iter()
        .filter(|b| matches!(&b.expr, AirExpr::Copy(_)))
        .collect();
    assert_eq!(
        copy_bindings.len(),
        2,
        "Add VJP should produce exactly 2 Copy bindings, got {}",
        copy_bindings.len()
    );

    // ── Result tuple has 2 elements ────────────────────────────────
    let last_binding = companion
        .body
        .bindings
        .last()
        .expect("companion should have result binding");
    assert!(
        matches!(last_binding.expr, AirExpr::Tuple(_)),
        "result should be Tuple"
    );
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            2,
            "result tuple should have 2 gradient elements"
        );
    }
}

// ── Test 2: Deeply nested 5+ ops ────────────────────────────────────────

/// Primal with 5 composed `TensorOp` bindings and a Mean result, exercising
/// multi-level cotangent accumulation.
///
/// Chain:
///   v3 = Add(v0, v1)    — uses v0, v1
///   v4 = Mul(v3, v2)    — uses v3, v2
///   v5 = Add(v4, v0)    — uses v4, v0  (v0 used 2nd time)
///   v6 = Mul(v5, v1)    — uses v5, v1  (v1 used 2nd time)
///   v7 = Mean(v6)       — reduces to scalar
///   result = v7
///
/// Verifies replay count, VJP binding count, and Add accumulation for
/// multiply-referenced params.
#[test]
fn test_transform_deeply_nested_5_ops() {
    let (mut types, tensor_ty) = setup_three_tensor();
    let (_, scalar_ty) = setup_scalar();

    // 3 tensor params: v0=x, v1=y, v2=z
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(2),
                source: dummy_def_id(),
                name: Some(Symbol(2)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                // v3 = Add(v0, v1)
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v4 = Mul(v3, v2)
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(3), AirValueId(2)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v5 = Add(v4, v0)  — v0 used again
                AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(4), AirValueId(0)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v6 = Mul(v5, v1)  — v1 used again
                AirBinding {
                    value: AirValueId(6),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(5), AirValueId(1)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v7 = Mean(v6)
                AirBinding {
                    value: AirValueId(7),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(6)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(7)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    // Pre-intern the 3-element gradient tuple type for the return.
    let _grad_tuple_ty = types.tuple(vec![tensor_ty, tensor_ty, tensor_ty]);
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("transform should succeed for deeply nested 5-op primal");

    // ── AIR validation must pass ───────────────────────────────────
    let program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&program).expect("companion should pass AIR validation");

    // ── Exactly 5 replay bindings ──────────────────────────────────
    let replay_count = primal.body.bindings.len();
    assert_eq!(
        replay_count, 5,
        "primal has 5 bindings: Add, Mul, Add, Mul, Mean"
    );

    // ── At least 5 VJP bindings after replay ───────────────────────
    // (Mean VJP = 3 bindings, Mul VJPs = 2-4 bindings, Add VJPs = 0 or 2,
    //  accumulation Adds = variable)
    let total_bindings = companion.body.bindings.len();
    assert!(
        total_bindings > replay_count + 5,
        "expected at least 5 VJP bindings after replay, total={total_bindings}, replay={replay_count}"
    );

    // ── Verify Add accumulation exists for multiply-referenced v0 ──
    // v0 is used in Add(v0,v1) and Add(v4,v0), so the VJP walk produces two
    // Copy contributions for v0 → must accumulate via Add.
    // v1 is used in Add(v0,v1) and Mul(v5,v1) → at least one accumulation.
    let add_accum_bindings: Vec<&AirBinding> = companion.body.bindings[replay_count..]
        .iter()
        .filter(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Add,
                    ..
                }
            )
        })
        .collect();
    assert!(
        !add_accum_bindings.is_empty(),
        "expected at least 1 Add accumulation binding, got {}",
        add_accum_bindings.len()
    );

    // ── Result tuple has 3 elements (grad_x, grad_y, grad_z) ───────
    let last_binding = companion
        .body
        .bindings
        .last()
        .expect("should have result binding");
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            3,
            "result tuple should have 3 gradient elements"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }
}

// ── Test 3: Three inputs, result tuple ──────────────────────────────────

/// Primal with 3 tensor params: `media(x.addita(y).multiplica(z))`.
///
/// All three params are used by the output, so the result tuple must have
/// exactly 3 gradient entries (one per selected input).
#[test]
fn test_transform_three_inputs_result_tuple() {
    let (types, tensor_ty) = setup_three_tensor();
    let (_, scalar_ty) = setup_scalar();

    // x=v0, y=v1, z=v2
    // v3 = Add(v0, v1)
    // v4 = Mul(v3, v2)
    // v5 = Mean(v4)
    // result = v5
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(2),
                source: dummy_def_id(),
                name: Some(Symbol(2)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                // v3 = Add(v0, v1)
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v4 = Mul(v3, v2)
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(3), AirValueId(2)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v5 = Mean(v4)
                AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(4)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(5)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("transform should succeed for 3-input primal");

    // ── Signature: x, y, z, residual, upstream = 5 params ─────────
    assert_eq!(companion.params.len(), 5);
    for (i, &expected_val) in [AirValueId(0), AirValueId(1), AirValueId(2)]
        .iter()
        .enumerate()
    {
        assert_eq!(
            companion.params[i].value, expected_val,
            "param {i} should have value {expected_val:?}"
        );
    }

    // ── Return type must be a 3-element tuple ──────────────────────
    let return_ty = types.get(companion.return_ty);
    assert!(
        matches!(return_ty, Type::Tuple(elems) if elems.len() == 3),
        "return type should be Tuple of 3, got {return_ty:?}"
    );

    // ── Result tuple has 3 elements: (grad_x, grad_y, grad_z) ──────
    let last_binding = companion
        .body
        .bindings
        .last()
        .expect("should have result binding");
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            3,
            "result tuple should have 3 gradient elements (1 per selected input)"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }

    // ── AIR validation must pass ───────────────────────────────────
    let program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&program).expect("companion should pass AIR validation");

    // ── Re-lower to MIR ────────────────────────────────────────────
    let _mir = to_mir_program(&program, &AirToMirContext::new())
        .expect("companion should re-lower to MIR without errors");
}

// ── Test 4: Non-tensor param excluded ───────────────────────────────────

/// Primal with a mix of tensor and non-tensor params. Only tensor-typed params
/// receive gradient bindings in the result tuple.
///
/// Params: x: tensor, flags: i32, y: tensor
/// Body uses only x and y (flags is unused).
#[test]
fn test_transform_non_tensor_param_excluded() {
    let (mut types, tensor_ty) = setup_two_tensor();
    let (_, _scalar_ty) = setup_scalar();

    // Build a Numerus (integer) type for the non-tensor param.
    let i32_ty = types.primitive(radix_types::Primitive::Int);

    // x = v0, flags = v1, y = v2
    // v3 = Add(v0, v2)  — use only x and y
    // result = Mean(v3)
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: i32_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(2),
                source: dummy_def_id(),
                name: Some(Symbol(2)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                // v3 = Add(v0, v2)
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(0), AirValueId(2)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v4 = Mean(v3)
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(3)],
                    },
                    ty: tensor_ty, // use tensor_ty so we don't need scalar setup for this
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(4)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    // Pre-intern the 2-element gradient tuple for (tensor, tensor) output.
    let _grad_tuple_ty = types.tuple(vec![tensor_ty, tensor_ty]);
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("transform should succeed with mixed tensor/non-tensor params");

    // ── Signature: x, flags, y, residual, upstream = 5 params ────
    // flags (v1, i32) is now included as a companion param for safe remapping (F-088).
    assert_eq!(
        companion.params.len(),
        5,
        "5: x, flags, y, residual, upstream"
    );

    // First and third companion params are tensor-typed; second (flags) is i32.
    assert!(
        is_tensor_type(companion.params[0].ty, &types),
        "first companion param (x) should be tensor type"
    );
    assert_eq!(
        companion.params[1].ty, i32_ty,
        "second companion param (flags) should be i32 type"
    );
    assert!(
        is_tensor_type(companion.params[2].ty, &types),
        "third companion param (y) should be tensor type"
    );
    // The last param is upstream (tensor for the output type).
    // The upstream type matches the primal's return_ty (tensor_ty).
    assert!(
        is_tensor_type(companion.params[4].ty, &types),
        "fifth param (upstream) should be tensor type"
    );

    // ── The return type and result tuple have 2 elements (not 3) ────
    //    proving the non-tensor `flags` param is excluded from gradient output.
    let return_ty = types.get(companion.return_ty);
    assert!(
        matches!(return_ty, Type::Tuple(elems) if elems.len() == 2),
        "return type should be Tuple of 2 (only tensor params get gradients), got {return_ty:?}"
    );

    let last_binding = companion
        .body
        .bindings
        .last()
        .expect("should have result binding");
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            2,
            "result tuple should have 2 gradient elements (x, y), not 3"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }

    // ── AIR validation must pass ───────────────────────────────────
    let program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&program).expect("companion should pass AIR validation");
}

// ── Test 4b: Non-tensor param id collision (F-088) ─────────────────────

/// Primal with a non-tensor param that is referenced in the body. The
/// companion must remap ALL primal params to avoid allocator collisions
/// when the fresh allocator (starts at 0) reuses an unmapped param id.
///
/// Params: x: tensor, alpha: f32, y: tensor
/// Body: v3 = Copy(alpha), v4 = Add(x, y), v5 = Mean(v4)
#[test]
fn test_transform_non_tensor_param_ids_remapped() {
    let (mut types, tensor_ty) = setup_two_tensor();
    let (_, _) = setup_scalar();

    // Build a scalar f32 type for the non-tensor param.
    let f32_ty = types.primitive(radix_types::Primitive::Float);

    // x = v0, alpha = v1 (non-tensor), y = v2
    // v3 = Copy(v1)       — forces v1 onto the remap path
    // v4 = Add(v0, v2)
    // v5 = Mean(v4)
    // result = v5
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: f32_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(2),
                source: dummy_def_id(),
                name: Some(Symbol(2)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                // v3 = Copy(v1) — non-tensor param accessed
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::Copy(AirValueId(1)),
                    ty: f32_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v4 = Add(v0, v2)
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(0), AirValueId(2)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v5 = Mean(v4)
                AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(4)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(5)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    // Pre-intern the 2-element gradient tuple for (tensor, tensor) output.
    let _grad_tuple_ty = types.tuple(vec![tensor_ty, tensor_ty]);
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("transform should succeed with non-tensor param reference");

    // F-088: ALL primal params must be remapped, not just tensor ones.
    // The companion must have primal.params.len() + 2 params (all params
    // plus residual and upstream).
    assert_eq!(
        companion.params.len(),
        5,
        "5: x, alpha, y, residual, upstream"
    );

    // The non-tensor alpha param must appear as a companion param with
    // the correct type (scalar Fractus, not tensor).
    let alpha_companion_param = companion
        .params
        .iter()
        .find(|p| p.name == Some(Symbol(1)))
        .expect("alpha param should exist in companion");
    assert_eq!(
        alpha_companion_param.ty, f32_ty,
        "non-tensor alpha param should have scalar f32 type, not tensor type"
    );

    // Verify that no binding in the companion body references a primal
    // value id that was not remapped. Every referenced id in companion
    // bindings must resolve to either a companion param or an earlier
    // companion binding — never to a dropped non-tensor primal id.
    let mut companion_bound: FxHashSet<AirValueId> =
        companion.params.iter().map(|p| p.value).collect();
    for binding in &companion.body.bindings {
        let mut refs: Vec<AirValueId> = Vec::new();
        collect_value_ids(&binding.expr, &mut refs);
        for &r in &refs {
            assert!(
                companion_bound.contains(&r),
                "companion binding a{} references a{} which is not bound",
                binding.value.0,
                r.0
            );
        }
        companion_bound.insert(binding.value);
    }

    // AIR validation must pass.
    let program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&program).expect("companion should pass AIR validation");
}

/// Check whether an `AirBinding` references a specific `AirValueId` anywhere in
/// its expression tree (recursive through args, sub-expressions, etc.).
fn binding_mentions_value(binding: &AirBinding, target: AirValueId) -> bool {
    // Collect all value IDs referenced by the expression.
    let mut ids = Vec::new();
    collect_value_ids(&binding.expr, &mut ids);
    ids.contains(&target)
}

fn collect_value_ids(expr: &AirExpr, ids: &mut Vec<AirValueId>) {
    match expr {
        AirExpr::Copy(v) => ids.push(*v),
        AirExpr::Literal(_) | AirExpr::Unit => {}
        AirExpr::Unary { operand, .. } => ids.push(*operand),
        AirExpr::Binary { lhs, rhs, .. } => {
            ids.push(*lhs);
            ids.push(*rhs);
        }
        AirExpr::Field { object, .. } => ids.push(*object),
        AirExpr::Index { object, index } => {
            ids.push(*object);
            ids.push(*index);
        }
        AirExpr::Range {
            start, end, step, ..
        } => {
            ids.push(*start);
            ids.push(*end);
            if let Some(s) = step {
                ids.push(*s);
            }
        }
        AirExpr::Array(vals) => ids.extend(vals),
        AirExpr::Struct { fields, .. } | AirExpr::Record { fields } => {
            for f in fields {
                ids.push(f.value);
            }
        }
        AirExpr::Tuple(vals) => ids.extend(vals),
        AirExpr::TensorOp { args, .. } => ids.extend(args),
        AirExpr::Block(b) | AirExpr::If { then_block: b, .. }
            if !b.bindings.is_empty() || b.result.is_some() =>
        {
            for binding in &b.bindings {
                collect_value_ids(&binding.expr, ids);
            }
            if let Some(r) = b.result {
                ids.push(r);
            }
        }
        _ => {}
    }
}

// ── Test 5: Replay bindings precede VJP bindings ────────────────────────

/// Verify the invariant that ALL replay bindings appear before ANY VJP
/// bindings (including zero-fills and accumulation) in the companion body.
#[test]
fn test_companion_replay_bindings_precede_vjp_bindings() {
    let (types, tensor_ty) = setup_two_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Build a non-trivial multi-op primal (the MVP).
    // v2 = Add(v0, v1); v3 = Mul(v2, v0); v4 = Mean(v3); result = v4
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(2), AirValueId(0)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(3)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(4)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("transform should succeed for MVP primal");

    let replay_count = primal.body.bindings.len();
    let total = companion.body.bindings.len();

    // The companion body layout must be:
    //   [0..replay_count)        = replay bindings (same ops as primal)
    //   [replay_count..total-1]  = VJP bindings
    //   [total-1]                = result Tuple binding
    assert!(
        total > replay_count,
        "companion must have more bindings than replay count ({total} <= {replay_count})"
    );

    // All replay bindings should be TensorOp variants matching primal ops.
    // All VJP bindings should NOT have the same op as their corresponding replay.
    // Instead, check that every binding in the replay section has a TensorOp expr.
    for (i, binding) in companion.body.bindings[..replay_count].iter().enumerate() {
        assert!(
            matches!(&binding.expr, AirExpr::TensorOp { .. }),
            "replay binding [{i}] should be TensorOp, got {:?}",
            binding.expr
        );
    }

    // VJP bindings include Literal, Binary(Div), TensorOp(Mul/Copy/Fill/Add), Tuple.
    // None of them should look like a replayed primal op. The key invariant:
    // All replay bindings have distinct value IDs vs VJP bindings.
    let replay_values: Vec<AirValueId> = companion.body.bindings[..replay_count]
        .iter()
        .map(|b| b.value)
        .collect();
    let vjp_values: Vec<AirValueId> = companion.body.bindings[replay_count..]
        .iter()
        .map(|b| b.value)
        .collect();

    // No overlap between replay and VJP value IDs.
    for rv in &replay_values {
        assert!(
            !vjp_values.contains(rv),
            "replay value {rv:?} should not appear in VJP section"
        );
    }
}

// ── Test 6: Dead binding skipped ────────────────────────────────────────

/// A dead binding (result never used by the output) must be skipped during the
/// VJP walk. The replay section includes it, but no VJP bindings are emitted
/// for its operands.
///
/// Primal:
///   v2 = Add(v0, v1)   → DEAD: result never used
///   v3 = Mul(v0, v1)   → LIVE: used by Mean
///   v4 = Mean(v3)      → result binding
///   result = v4
///
/// The companion should contain:
///   - 3 replay bindings (Add, Mul, Mean) — dead binding IS replayed
///   - VJP bindings for Mean and Mul ONLY — NO VJP for the dead Add
///   - Since the dead Add would produce Copy VJP bindings (Add VJP rule),
///     the VJP section should have 0 Copy bindings.
#[test]
fn test_transform_skips_dead_binding() {
    let (types, tensor_ty) = setup_two_tensor();
    let (_, scalar_ty) = setup_scalar();

    // v0 = x, v1 = y
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                // DEAD: v2 = Add(v0, v1) — result not used by output
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // LIVE: v3 = Mul(v0, v1) — used by Mean
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // LIVE: v4 = Mean(v3) — result binding
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(3)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(4)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("transform should succeed for dead-binding primal");

    // ── AIR validation must pass ───────────────────────────────────
    let program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&program).expect("companion should pass AIR validation");

    // ── Replay section includes all 3 primal bindings (dead Add included) ─
    let replay_count = primal.body.bindings.len();
    assert_eq!(
        replay_count, 3,
        "primal has 3 bindings: dead Add, live Mul, Mean"
    );
    assert!(
        companion.body.bindings.len() > replay_count,
        "companion must have more than replay bindings"
    );

    // The first 3 bindings are the replay (Add, Mul, Mean).
    let replay_section = &companion.body.bindings[..replay_count];

    // Replay[0] should be the dead Add
    assert!(
        matches!(
            &replay_section[0].expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Add,
                ..
            }
        ),
        "first replay binding should be the dead Add"
    );
    let dead_add_replay_value = replay_section[0].value;

    // Replay[1] should be the live Mul
    assert!(
        matches!(
            &replay_section[1].expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Mul,
                ..
            }
        ),
        "second replay binding should be the live Mul"
    );

    // ── VJP section must NOT contain Copy bindings ─────────────────
    // The dead Add would produce Copy VJP bindings (Add VJP rule). Since it's
    // dead, no Copy bindings should appear. The live ops (Mean, Mul) produce
    // Fill, Mul, Literal, Binary(Div), and Add accumulation bindings — never
    // Copy.
    let vjp_section = &companion.body.bindings[replay_count..companion.body.bindings.len() - 1];
    let copy_bindings: Vec<&AirBinding> = vjp_section
        .iter()
        .filter(|b| matches!(&b.expr, AirExpr::Copy(_)))
        .collect();
    assert!(
        copy_bindings.is_empty(),
        "VJP section should have no Copy bindings (dead Add skipped), found {}",
        copy_bindings.len()
    );

    // ── VJP section must have Mul bindings (from live Mul VJP) ────
    let mul_bindings: Vec<&AirBinding> = vjp_section
        .iter()
        .filter(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Mul,
                    ..
                }
            )
        })
        .collect();
    assert!(
        !mul_bindings.is_empty(),
        "VJP section should have at least 1 Mul binding (from live Mul VJP), got {}",
        mul_bindings.len()
    );

    // ── The dead Add's replayed value must NOT appear in any operand
    //    position in VJP bindings. No VJP binds should reference it. ─────
    let dead_add_mentioned = companion.body.bindings[replay_count..]
        .iter()
        .any(|b| binding_mentions_value(b, dead_add_replay_value));
    assert!(
        !dead_add_mentioned,
        "VJP bindings should not reference the dead Add's replayed value {dead_add_replay_value:?}"
    );

    // ── Result tuple has 2 elements (grad_x, grad_y) ──────────────
    let last_binding = companion
        .body
        .bindings
        .last()
        .expect("should have result binding");
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            2,
            "result tuple should have 2 gradient elements"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }
}

// ── Test 7: Zero tensor params (all non-tensor) ────────────────────────

/// Primal with zero tensor-typed parameters. The transform should produce a
/// companion with the primal param plus upstream and a 0-element result tuple.
#[test]
fn test_transform_zero_tensor_params() {
    let (mut types, _) = setup_two_tensor();
    let i32_ty = types.primitive(radix_types::Primitive::Int);
    // Pre-intern the empty tuple for zero-gradient return.
    types.tuple(Vec::new());

    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![AirParam {
            value: AirValueId(0),
            source: dummy_def_id(),
            name: Some(Symbol(0)),
            ty: i32_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Copy(AirValueId(0)),
                ty: i32_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            make_span(),
        ),
        return_ty: i32_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("transform should succeed for zero-tensor primal");

    // F-088: companion includes ALL primal params (including non-tensor)
    // plus upstream.
    assert_eq!(companion.params.len(), 3);

    // Return type should be 0-element tuple.
    let return_ty = types.get(companion.return_ty);
    assert!(
        matches!(return_ty, Type::Tuple(elems) if elems.is_empty()),
        "return type should be empty Tuple, got {return_ty:?}"
    );
}

// ── Test 8: Single tensor param ────────────────────────────────────────

/// Primal with exactly one tensor-typed parameter. Minimal companion.
#[test]
fn test_transform_single_tensor_param() {
    let (mut types, tensor_ty) = setup_two_tensor();
    // 1-element gradient tuple.
    types.tuple(vec![tensor_ty]);

    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![AirParam {
            value: AirValueId(0),
            source: dummy_def_id(),
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Neg,
                    args: vec![AirValueId(0)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("transform should succeed for single-tensor primal");

    // x, upstream = 2 params.
    assert_eq!(companion.params.len(), 3);

    // Return type should be 1-element tuple.
    let return_ty = types.get(companion.return_ty);
    assert!(
        matches!(return_ty, Type::Tuple(elems) if elems.len() == 1),
        "return type should be Tuple of 1, got {return_ty:?}"
    );
}
