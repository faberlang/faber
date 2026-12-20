//! Control-flow AD integration tests for `reverse_ad`.
//!
//! Sections: block, if, match, nested if, single-arm if, five-arm match,
//! six-arm rejection, companion size linearity, oracle-match finite-difference
//! tests for control-flow companion execution.

// All numeric casts in this module are semantic f64 conversions: the fixed
// element count `N` as a finite-difference divisor.
#![expect(clippy::cast_precision_loss)]

use crate::{AirToMirContext, to_mir_program};
use handroll::FxHashMap;
use radix_air::reverse_ad::{ReverseAdError, transform_reverse_ad, validate_primal};
use radix_air::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral, AirMatchArm,
    AirNameAllocator, AirOriginRole, AirParam, AirPattern, AirTensorOp, AirValueId,
    validate_program,
};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_types::{Type, TypeId};

use crate::reverse_ad_test_support::{FD_STEP, FD_TOLERANCE, N, evaluate_companion};
use crate::test_support::{dummy_def_id, dummy_symbol, make_span, setup_scalar, setup_tensor};

// ── Stage G.1: Control-flow AD integration tests ───────────────────────

/// Block expression: `{ a = x.addita(y); a.multiplica(z) }` with Mean terminal.
#[test]
fn test_block_vjp_transform() {
    let (mut types, tensor_ty) = setup_tensor();
    // Pre-intern 2-element gradient tuple.
    types.tuple(vec![tensor_ty, tensor_ty]);
    let (_, scalar_ty) = setup_scalar();

    // Primal: media({ a = x.addita(y); a.multiplica(y) })
    //   v0 = param x
    //   v1 = param y
    //   v2 = Block { v3 = Add(v0, v1); result = v3 }
    //   v4 = Mean(v2)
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
                    expr: AirExpr::Block(Box::new(AirBlock::new(
                        vec![AirBinding {
                            value: AirValueId(3),
                            expr: AirExpr::TensorOp {
                                op: AirTensorOp::Add,
                                args: vec![AirValueId(0), AirValueId(1)],
                            },
                            ty: tensor_ty,
                            span: make_span(),
                            role: AirOriginRole::Primal,
                        }],
                        Some(AirValueId(3)),
                        make_span(),
                    ))),
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(2)],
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
    .expect("Block transform should succeed");

    // AIR validation + MIR re-lowering.
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("Block companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("Block companion should re-lower to MIR without errors");

    // 4 params: x, y, residual, upstream
    assert_eq!(companion.params.len(), 4);
    // Return type is a 2-element tuple (grad_x, grad_y).
    if let Type::Tuple(elems) = types.get(companion.return_ty) {
        assert_eq!(elems.len(), 2);
    } else {
        panic!("expected Tuple return type");
    }
}

/// If expression: `si (cond) { x.addita(b) } alioqui { x.multiplica(b) }` with Mean terminal.
#[test]
fn test_if_vjp_transform() {
    let (mut types, tensor_ty) = setup_tensor();
    types.tuple(vec![tensor_ty, tensor_ty]);
    let (_, scalar_ty) = setup_scalar();

    // Primal: media(si (cond) { x.addita(b) } alioqui { x.multiplica(b) })
    //   v0 = param x
    //   v1 = param b
    //   v2 = bool literal (cond)
    //   v3 = If(v2) { v4 = Add(v0, v1); v4 } else { v5 = Mul(v0, v1); v5 }
    //   v6 = Mean(v3)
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
                    expr: AirExpr::Literal(AirLiteral::Bool(true)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::If {
                        cond: AirValueId(2),
                        then_block: Box::new(AirBlock::new(
                            vec![AirBinding {
                                value: AirValueId(4),
                                expr: AirExpr::TensorOp {
                                    op: AirTensorOp::Add,
                                    args: vec![AirValueId(0), AirValueId(1)],
                                },
                                ty: tensor_ty,
                                span: make_span(),
                                role: AirOriginRole::Primal,
                            }],
                            Some(AirValueId(4)),
                            make_span(),
                        )),
                        else_block: Some(Box::new(AirBlock::new(
                            vec![AirBinding {
                                value: AirValueId(5),
                                expr: AirExpr::TensorOp {
                                    op: AirTensorOp::Mul,
                                    args: vec![AirValueId(0), AirValueId(1)],
                                },
                                ty: tensor_ty,
                                span: make_span(),
                                role: AirOriginRole::Primal,
                            }],
                            Some(AirValueId(5)),
                            make_span(),
                        ))),
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(6),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(3)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(6)),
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
    .expect("If transform should succeed");

    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("If companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("If companion should re-lower to MIR without errors");

    assert_eq!(companion.params.len(), 4);
    if let Type::Tuple(elems) = types.get(companion.return_ty) {
        assert_eq!(elems.len(), 2);
    } else {
        panic!("expected Tuple return type");
    }
}

/// Match expression: `eligere (n) { 0 => x.addita(b), 1 => x.subtrahe(b), 2 => x.multiplica(b) }`
/// 3-arm Match with Mean terminal.
#[test]
fn test_match_vjp_transform() {
    let (mut types, tensor_ty) = setup_tensor();
    types.tuple(vec![tensor_ty, tensor_ty]);
    let (_, scalar_ty) = setup_scalar();

    // 3-arm Match: 0 => Add, 1 => Sub, 2 => Mul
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
                    expr: AirExpr::Literal(AirLiteral::Int(0)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::Match {
                        scrutinees: vec![AirValueId(2)],
                        arms: vec![
                            AirMatchArm {
                                patterns: vec![AirPattern::Literal(AirLiteral::Int(0))],
                                body: AirBlock::new(
                                    vec![AirBinding {
                                        value: AirValueId(10),
                                        expr: AirExpr::TensorOp {
                                            op: AirTensorOp::Add,
                                            args: vec![AirValueId(0), AirValueId(1)],
                                        },
                                        ty: tensor_ty,
                                        span: make_span(),
                                        role: AirOriginRole::Primal,
                                    }],
                                    Some(AirValueId(10)),
                                    make_span(),
                                ),
                                span: make_span(),
                            },
                            AirMatchArm {
                                patterns: vec![AirPattern::Literal(AirLiteral::Int(1))],
                                body: AirBlock::new(
                                    vec![AirBinding {
                                        value: AirValueId(11),
                                        expr: AirExpr::TensorOp {
                                            op: AirTensorOp::Sub,
                                            args: vec![AirValueId(0), AirValueId(1)],
                                        },
                                        ty: tensor_ty,
                                        span: make_span(),
                                        role: AirOriginRole::Primal,
                                    }],
                                    Some(AirValueId(11)),
                                    make_span(),
                                ),
                                span: make_span(),
                            },
                            AirMatchArm {
                                patterns: vec![AirPattern::Literal(AirLiteral::Int(2))],
                                body: AirBlock::new(
                                    vec![AirBinding {
                                        value: AirValueId(12),
                                        expr: AirExpr::TensorOp {
                                            op: AirTensorOp::Mul,
                                            args: vec![AirValueId(0), AirValueId(1)],
                                        },
                                        ty: tensor_ty,
                                        span: make_span(),
                                        role: AirOriginRole::Primal,
                                    }],
                                    Some(AirValueId(12)),
                                    make_span(),
                                ),
                                span: make_span(),
                            },
                        ],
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
    .expect("Match transform should succeed");

    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("Match companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("Match companion should re-lower to MIR without errors");

    assert_eq!(companion.params.len(), 4);
    if let Type::Tuple(elems) = types.get(companion.return_ty) {
        assert_eq!(elems.len(), 2);
    } else {
        panic!("expected Tuple return type");
    }
}

/// Nested If: `si (c1) { si (c2) { x.addita(b) } alioqui { x.subtrahe(b) } } alioqui { x.multiplica(b) }`
/// 2-deep If with 3 branch paths.
#[test]
fn test_nested_if_vjp_transform() {
    let (mut types, tensor_ty) = setup_tensor();
    types.tuple(vec![tensor_ty, tensor_ty]);
    let (_, scalar_ty) = setup_scalar();

    // 2-deep si: (cond1) ? ((cond2) ? Add : Sub) : Mul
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
                    expr: AirExpr::Literal(AirLiteral::Bool(true)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::Literal(AirLiteral::Bool(false)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::If {
                        cond: AirValueId(2),
                        then_block: Box::new(AirBlock::new(
                            vec![AirBinding {
                                value: AirValueId(5),
                                expr: AirExpr::If {
                                    cond: AirValueId(3),
                                    then_block: Box::new(AirBlock::new(
                                        vec![AirBinding {
                                            value: AirValueId(6),
                                            expr: AirExpr::TensorOp {
                                                op: AirTensorOp::Add,
                                                args: vec![AirValueId(0), AirValueId(1)],
                                            },
                                            ty: tensor_ty,
                                            span: make_span(),
                                            role: AirOriginRole::Primal,
                                        }],
                                        Some(AirValueId(6)),
                                        make_span(),
                                    )),
                                    else_block: Some(Box::new(AirBlock::new(
                                        vec![AirBinding {
                                            value: AirValueId(7),
                                            expr: AirExpr::TensorOp {
                                                op: AirTensorOp::Sub,
                                                args: vec![AirValueId(0), AirValueId(1)],
                                            },
                                            ty: tensor_ty,
                                            span: make_span(),
                                            role: AirOriginRole::Primal,
                                        }],
                                        Some(AirValueId(7)),
                                        make_span(),
                                    ))),
                                },
                                ty: tensor_ty,
                                span: make_span(),
                                role: AirOriginRole::Primal,
                            }],
                            Some(AirValueId(5)),
                            make_span(),
                        )),
                        else_block: Some(Box::new(AirBlock::new(
                            vec![AirBinding {
                                value: AirValueId(8),
                                expr: AirExpr::TensorOp {
                                    op: AirTensorOp::Mul,
                                    args: vec![AirValueId(0), AirValueId(1)],
                                },
                                ty: tensor_ty,
                                span: make_span(),
                                role: AirOriginRole::Primal,
                            }],
                            Some(AirValueId(8)),
                            make_span(),
                        ))),
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(9),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(4)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(9)),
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
    .expect("Nested If transform should succeed");

    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("Nested If companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("Nested If companion should re-lower to MIR without errors");

    assert_eq!(companion.params.len(), 4);
    if let Type::Tuple(elems) = types.get(companion.return_ty) {
        assert_eq!(elems.len(), 2);
    } else {
        panic!("expected Tuple return type");
    }
}

/// Single-arm If (no else): `si (cond) { x.addita(b) }` with Mean terminal.
/// Missing else branch contributes zero cotangent.
#[test]
fn test_single_arm_if_vjp_transform() {
    let (mut types, tensor_ty) = setup_tensor();
    types.tuple(vec![tensor_ty, tensor_ty]);
    let (_, scalar_ty) = setup_scalar();

    // Primal: media(si (cond) { x.addita(b) })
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
                    expr: AirExpr::Literal(AirLiteral::Bool(true)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::If {
                        cond: AirValueId(2),
                        then_block: Box::new(AirBlock::new(
                            vec![AirBinding {
                                value: AirValueId(4),
                                expr: AirExpr::TensorOp {
                                    op: AirTensorOp::Add,
                                    args: vec![AirValueId(0), AirValueId(1)],
                                },
                                ty: tensor_ty,
                                span: make_span(),
                                role: AirOriginRole::Primal,
                            }],
                            Some(AirValueId(4)),
                            make_span(),
                        )),
                        else_block: None,
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(3)],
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
    .expect("Single-arm If transform should succeed");

    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("Single-arm If companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("Single-arm If companion should re-lower to MIR without errors");

    assert_eq!(companion.params.len(), 4);
}

/// 5-arm Match at the boundary of accepted arm count.
#[test]
fn test_match_five_arms_vjp_transform() {
    let (mut types, tensor_ty) = setup_tensor();
    types.tuple(vec![tensor_ty, tensor_ty]);
    let (_, scalar_ty) = setup_scalar();

    // 5-arm Match: 0=>Add, 1=>Sub, 2=>Mul, 3=>Div, 4=>Neg
    let arms: Vec<AirMatchArm> = (0..5)
        .map(|i| {
            let (op, bv) = match i {
                0 => (AirTensorOp::Add, 10u32),
                1 => (AirTensorOp::Sub, 11u32),
                2 => (AirTensorOp::Mul, 12u32),
                3 => (AirTensorOp::Div, 13u32),
                _ => (AirTensorOp::Neg, 14u32),
            };
            AirMatchArm {
                patterns: vec![AirPattern::Literal(AirLiteral::Int(i))],
                body: AirBlock::new(
                    vec![AirBinding {
                        value: AirValueId(bv),
                        expr: AirExpr::TensorOp {
                            op,
                            args: vec![AirValueId(0), AirValueId(1)],
                        },
                        ty: tensor_ty,
                        span: make_span(),
                        role: AirOriginRole::Primal,
                    }],
                    Some(AirValueId(bv)),
                    make_span(),
                ),
                span: make_span(),
            }
        })
        .collect();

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
                    expr: AirExpr::Literal(AirLiteral::Int(0)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::Match {
                        scrutinees: vec![AirValueId(2)],
                        arms,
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
    .expect("5-arm Match transform should succeed");

    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("5-arm Match companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("5-arm Match companion should re-lower to MIR without errors");
}

/// 6-arm Match must be rejected with `ExpressionUnsupported` diagnostic.
#[test]
fn test_match_six_arms_rejected() {
    let (types, tensor_ty) = setup_tensor();
    let (_, _scalar_ty) = setup_scalar();

    // 6-arm Match — exceeds the ≼5 arms gate.
    let arms: Vec<AirMatchArm> = (0..6u32)
        .map(|i| AirMatchArm {
            patterns: vec![AirPattern::Literal(AirLiteral::Int(i64::from(i)))],
            body: AirBlock::new(
                vec![AirBinding {
                    value: AirValueId(10u32 + i),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(0), AirValueId(0)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                }],
                Some(AirValueId(10u32 + i)),
                make_span(),
            ),
            span: make_span(),
        })
        .collect();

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
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Literal(AirLiteral::Int(0)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Match {
                        scrutinees: vec![AirValueId(1)],
                        arms,
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(2)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let result = validate_primal(&primal, &types, None, true);
    assert!(
        result.is_err(),
        "6-arm Match should be rejected by validate_primal"
    );

    let errors = result.unwrap_err();
    let match_err = errors
        .iter()
        .find(|e| matches!(e, ReverseAdError::ExpressionUnsupported { .. }));
    assert!(
        match_err.is_some(),
        "should have ExpressionUnsupported error for 6-arm Match"
    );

    if let ReverseAdError::ExpressionUnsupported { message, issue, .. } = match_err.unwrap() {
        assert!(
            message.contains("6 arms"),
            "message should mention arm count, got: {message}"
        );
        assert_eq!(*issue, "reverse_ad_match_too_many_arms");
    }
}

/// Companion size sanity gate: 2-deep `si` exemplum must produce
/// companion body with ≼2000 bindings.
#[test]
fn test_companion_size_linear() {
    let (mut types, tensor_ty) = setup_tensor();
    types.tuple(vec![tensor_ty, tensor_ty]);
    let (_, scalar_ty) = setup_scalar();

    // 2-deep si: (c1) ? ((c2) ? Add : Sub) : Mul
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
                    expr: AirExpr::Literal(AirLiteral::Bool(true)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::Literal(AirLiteral::Bool(false)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::If {
                        cond: AirValueId(2),
                        then_block: Box::new(AirBlock::new(
                            vec![AirBinding {
                                value: AirValueId(5),
                                expr: AirExpr::If {
                                    cond: AirValueId(3),
                                    then_block: Box::new(AirBlock::new(
                                        vec![AirBinding {
                                            value: AirValueId(6),
                                            expr: AirExpr::TensorOp {
                                                op: AirTensorOp::Add,
                                                args: vec![AirValueId(0), AirValueId(1)],
                                            },
                                            ty: tensor_ty,
                                            span: make_span(),
                                            role: AirOriginRole::Primal,
                                        }],
                                        Some(AirValueId(6)),
                                        make_span(),
                                    )),
                                    else_block: Some(Box::new(AirBlock::new(
                                        vec![AirBinding {
                                            value: AirValueId(7),
                                            expr: AirExpr::TensorOp {
                                                op: AirTensorOp::Sub,
                                                args: vec![AirValueId(0), AirValueId(1)],
                                            },
                                            ty: tensor_ty,
                                            span: make_span(),
                                            role: AirOriginRole::Primal,
                                        }],
                                        Some(AirValueId(7)),
                                        make_span(),
                                    ))),
                                },
                                ty: tensor_ty,
                                span: make_span(),
                                role: AirOriginRole::Primal,
                            }],
                            Some(AirValueId(5)),
                            make_span(),
                        )),
                        else_block: Some(Box::new(AirBlock::new(
                            vec![AirBinding {
                                value: AirValueId(8),
                                expr: AirExpr::TensorOp {
                                    op: AirTensorOp::Mul,
                                    args: vec![AirValueId(0), AirValueId(1)],
                                },
                                ty: tensor_ty,
                                span: make_span(),
                                role: AirOriginRole::Primal,
                            }],
                            Some(AirValueId(8)),
                            make_span(),
                        ))),
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(9),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(4)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(9)),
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
    .expect("2-deep si transform should succeed");

    let binding_count = companion.body.bindings.len();
    assert!(
        binding_count <= 2000,
        "companion body size {binding_count} exceeds 2000-bindings gate for 2-deep si exemplum"
    );
}

// ── G7: Control-flow oracle-match FD tests ─────────────────────────────
//
// These tests verify that control-flow companion gradients match the tape
// oracle via finite-difference comparison. Each test:
//  1. Builds the primal AIR with a literal condition/scrutinee
//  2. Transforms to companion via reverse-mode AD
//  3. Validates AIR + MIR structure
//  4. Evaluates the companion on concrete inputs (real execution)
//  5. Compares dx_compiler and db_compiler against independent FD reference
//
// The companion evaluator (evaluate_companion) processes the straight-line
// companion bindings in order, applying each op on concrete f64 arrays.

/// FD helper for Add branch: f = Mean(x+b), df/dx = df/db = 1/N
fn fd_add_dx(x: &[f64; N], b: &[f64; N], i: usize) -> f64 {
    let n = N as f64;
    let mut xp = *x;
    let mut xm = *x;
    xp[i] += FD_STEP;
    xm[i] -= FD_STEP;
    let fp: f64 = xp.iter().zip(b.iter()).map(|(xi, bi)| xi + bi).sum::<f64>() / n;
    let fm: f64 = xm.iter().zip(b.iter()).map(|(xi, bi)| xi + bi).sum::<f64>() / n;
    (fp - fm) / (2.0 * FD_STEP)
}

fn fd_add_db(x: &[f64; N], b: &[f64; N], i: usize) -> f64 {
    let n = N as f64;
    let mut bp = *b;
    let mut bm = *b;
    bp[i] += FD_STEP;
    bm[i] -= FD_STEP;
    let fp: f64 = x.iter().zip(bp.iter()).map(|(xi, bi)| xi + bi).sum::<f64>() / n;
    let fm: f64 = x.iter().zip(bm.iter()).map(|(xi, bi)| xi + bi).sum::<f64>() / n;
    (fp - fm) / (2.0 * FD_STEP)
}

/// FD helper for Sub branch: f = Mean(x-b), df/dx = 1/N, df/db = -1/N
fn fd_sub_dx(x: &[f64; N], b: &[f64; N], i: usize) -> f64 {
    let n = N as f64;
    let mut xp = *x;
    let mut xm = *x;
    xp[i] += FD_STEP;
    xm[i] -= FD_STEP;
    let fp: f64 = xp.iter().zip(b.iter()).map(|(xi, bi)| xi - bi).sum::<f64>() / n;
    let fm: f64 = xm.iter().zip(b.iter()).map(|(xi, bi)| xi - bi).sum::<f64>() / n;
    (fp - fm) / (2.0 * FD_STEP)
}

fn fd_sub_db(x: &[f64; N], b: &[f64; N], i: usize) -> f64 {
    let n = N as f64;
    let mut bp = *b;
    let mut bm = *b;
    bp[i] += FD_STEP;
    bm[i] -= FD_STEP;
    let fp: f64 = x.iter().zip(bp.iter()).map(|(xi, bi)| xi - bi).sum::<f64>() / n;
    let fm: f64 = x.iter().zip(bm.iter()).map(|(xi, bi)| xi - bi).sum::<f64>() / n;
    (fp - fm) / (2.0 * FD_STEP)
}

// ── Primal constructors for control-flow oracle tests ──────────────────

fn air_if_primal(cond: bool, tensor_ty: TypeId, scalar_ty: TypeId) -> AirFunction {
    AirFunction {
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
                    expr: AirExpr::Literal(AirLiteral::Bool(cond)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::If {
                        cond: AirValueId(2),
                        then_block: Box::new(AirBlock::new(
                            vec![AirBinding {
                                value: AirValueId(4),
                                expr: AirExpr::TensorOp {
                                    op: AirTensorOp::Add,
                                    args: vec![AirValueId(0), AirValueId(1)],
                                },
                                ty: tensor_ty,
                                span: make_span(),
                                role: AirOriginRole::Primal,
                            }],
                            Some(AirValueId(4)),
                            make_span(),
                        )),
                        else_block: Some(Box::new(AirBlock::new(
                            vec![AirBinding {
                                value: AirValueId(5),
                                expr: AirExpr::TensorOp {
                                    op: AirTensorOp::Sub,
                                    args: vec![AirValueId(0), AirValueId(1)],
                                },
                                ty: tensor_ty,
                                span: make_span(),
                                role: AirOriginRole::Primal,
                            }],
                            Some(AirValueId(5)),
                            make_span(),
                        ))),
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(6),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(3)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(6)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

fn air_match_primal(scrutinee: i64, tensor_ty: TypeId, scalar_ty: TypeId) -> AirFunction {
    AirFunction {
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
                    expr: AirExpr::Literal(AirLiteral::Int(scrutinee)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::Match {
                        scrutinees: vec![AirValueId(2)],
                        arms: vec![
                            AirMatchArm {
                                patterns: vec![AirPattern::Literal(AirLiteral::Int(0))],
                                body: AirBlock::new(
                                    vec![AirBinding {
                                        value: AirValueId(10),
                                        expr: AirExpr::TensorOp {
                                            op: AirTensorOp::Add,
                                            args: vec![AirValueId(0), AirValueId(1)],
                                        },
                                        ty: tensor_ty,
                                        span: make_span(),
                                        role: AirOriginRole::Primal,
                                    }],
                                    Some(AirValueId(10)),
                                    make_span(),
                                ),
                                span: make_span(),
                            },
                            AirMatchArm {
                                patterns: vec![AirPattern::Literal(AirLiteral::Int(1))],
                                body: AirBlock::new(
                                    vec![AirBinding {
                                        value: AirValueId(11),
                                        expr: AirExpr::TensorOp {
                                            op: AirTensorOp::Sub,
                                            args: vec![AirValueId(0), AirValueId(1)],
                                        },
                                        ty: tensor_ty,
                                        span: make_span(),
                                        role: AirOriginRole::Primal,
                                    }],
                                    Some(AirValueId(11)),
                                    make_span(),
                                ),
                                span: make_span(),
                            },
                            AirMatchArm {
                                patterns: vec![AirPattern::Literal(AirLiteral::Int(2))],
                                body: AirBlock::new(
                                    vec![AirBinding {
                                        value: AirValueId(12),
                                        expr: AirExpr::TensorOp {
                                            op: AirTensorOp::Mul,
                                            args: vec![AirValueId(0), AirValueId(1)],
                                        },
                                        ty: tensor_ty,
                                        span: make_span(),
                                        role: AirOriginRole::Primal,
                                    }],
                                    Some(AirValueId(12)),
                                    make_span(),
                                ),
                                span: make_span(),
                            },
                        ],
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
    }
}

fn air_nested_if_primal(
    outer_cond: bool,
    inner_cond: bool,
    tensor_ty: TypeId,
    scalar_ty: TypeId,
) -> AirFunction {
    AirFunction {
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
                    expr: AirExpr::Literal(AirLiteral::Bool(outer_cond)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::Literal(AirLiteral::Bool(inner_cond)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::If {
                        cond: AirValueId(2),
                        then_block: Box::new(AirBlock::new(
                            vec![AirBinding {
                                value: AirValueId(5),
                                expr: AirExpr::If {
                                    cond: AirValueId(3),
                                    then_block: Box::new(AirBlock::new(
                                        vec![AirBinding {
                                            value: AirValueId(6),
                                            expr: AirExpr::TensorOp {
                                                op: AirTensorOp::Add,
                                                args: vec![AirValueId(0), AirValueId(1)],
                                            },
                                            ty: tensor_ty,
                                            span: make_span(),
                                            role: AirOriginRole::Primal,
                                        }],
                                        Some(AirValueId(6)),
                                        make_span(),
                                    )),
                                    else_block: Some(Box::new(AirBlock::new(
                                        vec![AirBinding {
                                            value: AirValueId(7),
                                            expr: AirExpr::TensorOp {
                                                op: AirTensorOp::Sub,
                                                args: vec![AirValueId(0), AirValueId(1)],
                                            },
                                            ty: tensor_ty,
                                            span: make_span(),
                                            role: AirOriginRole::Primal,
                                        }],
                                        Some(AirValueId(7)),
                                        make_span(),
                                    ))),
                                },
                                ty: tensor_ty,
                                span: make_span(),
                                role: AirOriginRole::Primal,
                            }],
                            Some(AirValueId(5)),
                            make_span(),
                        )),
                        else_block: Some(Box::new(AirBlock::new(
                            vec![AirBinding {
                                value: AirValueId(8),
                                expr: AirExpr::TensorOp {
                                    op: AirTensorOp::Mul,
                                    args: vec![AirValueId(0), AirValueId(1)],
                                },
                                ty: tensor_ty,
                                span: make_span(),
                                role: AirOriginRole::Primal,
                            }],
                            Some(AirValueId(8)),
                            make_span(),
                        ))),
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(9),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(4)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(9)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

// ── Actual G7 oracle tests: companion runs, compares vs independent FD ──

/// If-then oracle: cond=true → Add executes. dx=db=1/N.
#[test]
fn test_if_then_dx_compiler() {
    let (mut types, tensor_ty) = setup_tensor();
    types.tuple(vec![tensor_ty, tensor_ty]);
    let (_, scalar_ty) = setup_scalar();

    let x_data: Vec<f64> = vec![0.5, 1.0, 2.0, -0.3, 3.5];
    let b_data: Vec<f64> = vec![0.2, 0.8, -1.0, 1.5, 0.1];

    let primal = air_if_primal(true, tensor_ty, scalar_ty);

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
    .expect("if-then transform should succeed");

    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("if-then: companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("if-then: companion should re-lower to MIR");

    let grads = evaluate_companion(
        &companion,
        &[x_data.clone(), b_data.clone()],
        1.0,
        N,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert_eq!(grads.len(), 2, "if-then: should have 2 gradients");
    let dx = &grads[0];
    let db = &grads[1];

    let x_arr: [f64; N] = x_data.as_slice().try_into().unwrap();
    let b_arr: [f64; N] = b_data.as_slice().try_into().unwrap();
    for i in 0..N {
        let fd = fd_add_dx(&x_arr, &b_arr, i);
        assert!(
            (dx[i] - fd).abs() <= FD_TOLERANCE,
            "if-then dx_compiler[{i}]: compiler={}, FD={fd}",
            dx[i]
        );
        let fd = fd_add_db(&x_arr, &b_arr, i);
        assert!(
            (db[i] - fd).abs() <= FD_TOLERANCE,
            "if-then db_compiler[{i}]: compiler={}, FD={fd}",
            db[i]
        );
    }
}

/// If-else oracle: cond=false → Sub executes. dx=1/N, db=-1/N.
#[test]
fn test_if_else_dx_compiler() {
    let (mut types, tensor_ty) = setup_tensor();
    types.tuple(vec![tensor_ty, tensor_ty]);
    let (_, scalar_ty) = setup_scalar();

    let x_data: Vec<f64> = vec![0.5, 1.0, 2.0, -0.3, 3.5];
    let b_data: Vec<f64> = vec![0.2, 0.8, -1.0, 1.5, 0.1];

    // then=Add, else=Sub. cond=false → Sub executes.
    let primal = air_if_primal(false, tensor_ty, scalar_ty);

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
    .expect("if-else transform should succeed");

    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("if-else: companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("if-else: companion should re-lower to MIR");

    let grads = evaluate_companion(
        &companion,
        &[x_data.clone(), b_data.clone()],
        1.0,
        N,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert_eq!(grads.len(), 2, "if-else: should have 2 gradients");
    let dx = &grads[0];
    let db = &grads[1];

    let x_arr: [f64; N] = x_data.as_slice().try_into().unwrap();
    let b_arr: [f64; N] = b_data.as_slice().try_into().unwrap();
    for i in 0..N {
        let fd = fd_sub_dx(&x_arr, &b_arr, i);
        assert!(
            (dx[i] - fd).abs() <= FD_TOLERANCE,
            "if-else dx_compiler[{i}]: compiler={}, FD={fd}",
            dx[i]
        );
        let fd = fd_sub_db(&x_arr, &b_arr, i);
        assert!(
            (db[i] - fd).abs() <= FD_TOLERANCE,
            "if-else db_compiler[{i}]: compiler={}, FD={fd}",
            db[i]
        );
    }
}

/// Match first-arm oracle: scrutinee=0 → Add executes. dx=db=1/N.
#[test]
fn test_match_first_arm_dx_compiler() {
    let (mut types, tensor_ty) = setup_tensor();
    types.tuple(vec![tensor_ty, tensor_ty]);
    let (_, scalar_ty) = setup_scalar();

    let x_data: Vec<f64> = vec![0.5, 1.0, 2.0, -0.3, 3.5];
    let b_data: Vec<f64> = vec![0.2, 0.8, -1.0, 1.5, 0.1];

    let primal = air_match_primal(0, tensor_ty, scalar_ty);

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
    .expect("match-arm-0 transform should succeed");

    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("match-arm-0: companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("match-arm-0: companion should re-lower to MIR");

    let grads = evaluate_companion(
        &companion,
        &[x_data.clone(), b_data.clone()],
        1.0,
        N,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert_eq!(grads.len(), 2, "match-arm-0: should have 2 gradients");
    let dx = &grads[0];
    let db = &grads[1];

    let x_arr: [f64; N] = x_data.as_slice().try_into().unwrap();
    let b_arr: [f64; N] = b_data.as_slice().try_into().unwrap();
    for i in 0..N {
        let fd = fd_add_dx(&x_arr, &b_arr, i);
        assert!(
            (dx[i] - fd).abs() <= FD_TOLERANCE,
            "match-arm-0 dx_compiler[{i}]: compiler={}, FD={fd}",
            dx[i]
        );
        let fd = fd_add_db(&x_arr, &b_arr, i);
        assert!(
            (db[i] - fd).abs() <= FD_TOLERANCE,
            "match-arm-0 db_compiler[{i}]: compiler={}, FD={fd}",
            db[i]
        );
    }
}

/// Match non-first-arm oracle: scrutinee=1 → Sub executes. dx=1/N, db=-1/N.
#[test]
fn test_match_nonfirst_arm_dx_compiler() {
    let (mut types, tensor_ty) = setup_tensor();
    types.tuple(vec![tensor_ty, tensor_ty]);
    let (_, scalar_ty) = setup_scalar();

    let x_data: Vec<f64> = vec![0.5, 1.0, 2.0, -0.3, 3.5];
    let b_data: Vec<f64> = vec![0.2, 0.8, -1.0, 1.5, 0.1];

    let primal = air_match_primal(1, tensor_ty, scalar_ty);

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
    .expect("match-arm-1 transform should succeed");

    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("match-arm-1: companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("match-arm-1: companion should re-lower to MIR");

    let grads = evaluate_companion(
        &companion,
        &[x_data.clone(), b_data.clone()],
        1.0,
        N,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert_eq!(grads.len(), 2, "match-arm-1: should have 2 gradients");
    let dx = &grads[0];
    let db = &grads[1];

    let x_arr: [f64; N] = x_data.as_slice().try_into().unwrap();
    let b_arr: [f64; N] = b_data.as_slice().try_into().unwrap();
    for i in 0..N {
        let fd = fd_sub_dx(&x_arr, &b_arr, i);
        assert!(
            (dx[i] - fd).abs() <= FD_TOLERANCE,
            "match-arm-1 dx_compiler[{i}]: compiler={}, FD={fd}",
            dx[i]
        );
        let fd = fd_sub_db(&x_arr, &b_arr, i);
        assert!(
            (db[i] - fd).abs() <= FD_TOLERANCE,
            "match-arm-1 db_compiler[{i}]: compiler={}, FD={fd}",
            db[i]
        );
    }
}

/// Nested mixed conds oracle: outer=true, inner=false → Sub executes.
/// dx=1/N, db=-1/N.
#[test]
fn test_nested_mixed_conds_dx_compiler() {
    let (mut types, tensor_ty) = setup_tensor();
    types.tuple(vec![tensor_ty, tensor_ty]);
    let (_, scalar_ty) = setup_scalar();

    let x_data: Vec<f64> = vec![0.5, 1.0, 2.0, -0.3, 3.5];
    let b_data: Vec<f64> = vec![0.2, 0.8, -1.0, 1.5, 0.1];

    let primal = air_nested_if_primal(true, false, tensor_ty, scalar_ty);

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
    .expect("nested-mixed transform should succeed");

    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("nested-mixed: companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("nested-mixed: companion should re-lower to MIR");

    let grads = evaluate_companion(
        &companion,
        &[x_data.clone(), b_data.clone()],
        1.0,
        N,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert_eq!(grads.len(), 2, "nested-mixed: should have 2 gradients");
    let dx = &grads[0];
    let db = &grads[1];

    let x_arr: [f64; N] = x_data.as_slice().try_into().unwrap();
    let b_arr: [f64; N] = b_data.as_slice().try_into().unwrap();
    for i in 0..N {
        let fd = fd_sub_dx(&x_arr, &b_arr, i);
        assert!(
            (dx[i] - fd).abs() <= FD_TOLERANCE,
            "nested-mixed dx_compiler[{i}]: compiler={}, FD={fd}",
            dx[i]
        );
        let fd = fd_sub_db(&x_arr, &b_arr, i);
        assert!(
            (db[i] - fd).abs() <= FD_TOLERANCE,
            "nested-mixed db_compiler[{i}]: compiler={}, FD={fd}",
            db[i]
        );
    }
}

// ── ATH-4: handler-shaped reverse-AD branch discipline ────────────────
//
// ATH-2 (8ff401a74) lowers locally-resolved handlers onto the existing
// union/If/Match dataflow: a guarded throw floats into
// `If{cond, then: recovery, else: continuation}` and a throwing `elige`
// arm becomes the recovery arm. These tests prove that dataflow rides the
// existing If/Match reverse-AD discipline unchanged:
//   - replay selects the taken arm (the unselected recovered branch
//     contributes zero through that branch),
//   - unresolved branch conditions fail closed
//     (`reverse_ad_unresolved_branch_condition`),
//   - no new VJP rule is introduced: the companion draws only from the
//     existing op inventory, and an op outside the admission gate inside
//     a recovery arm declines (`reverse_ad_unsupported_op`), never a
//     silent forward-only rule.
//
// Anti-silent-decline guard (known risk): each replay test asserts on the
// companion's outcome — the companion is straight-line (no If/Match, no
// Call survives) AND the gradients match the taken arm's finite-difference
// oracle while mismatching the untaken arm's. Absence of error alone is
// never the assertion.

/// FD oracle for the recovery (catch) arm: f = Mean(x*b), df/dx = b/N.
fn ath4_fd_mul_dx(x: &[f64; N], b: &[f64; N], i: usize) -> f64 {
    let n = N as f64;
    let mut xp = *x;
    let mut xm = *x;
    xp[i] += FD_STEP;
    xm[i] -= FD_STEP;
    let fp: f64 = xp.iter().zip(b.iter()).map(|(xi, bi)| xi * bi).sum::<f64>() / n;
    let fm: f64 = xm.iter().zip(b.iter()).map(|(xi, bi)| xi * bi).sum::<f64>() / n;
    (fp - fm) / (2.0 * FD_STEP)
}

/// FD oracle for the recovery arm: df/db = x/N.
fn ath4_fd_mul_db(x: &[f64; N], b: &[f64; N], i: usize) -> f64 {
    let n = N as f64;
    let mut bp = *b;
    let mut bm = *b;
    bp[i] += FD_STEP;
    bm[i] -= FD_STEP;
    let fp: f64 = x.iter().zip(bp.iter()).map(|(xi, bi)| xi * bi).sum::<f64>() / n;
    let fm: f64 = x.iter().zip(bm.iter()).map(|(xi, bi)| xi * bi).sum::<f64>() / n;
    (fp - fm) / (2.0 * FD_STEP)
}

/// ATH-4: collect every tensor op appearing in a companion body (the
/// companion is straight-line, so a flat scan suffices).
fn ath4_companion_ops(companion: &AirFunction) -> Vec<AirTensorOp> {
    companion
        .body
        .bindings
        .iter()
        .filter_map(|b| match &b.expr {
            AirExpr::TensorOp { op, .. } => Some(*op),
            _ => None,
        })
        .collect()
}

/// ATH-4: a handler-shaped If primal — ATH-2 float shape. `cond` is a Bool
/// literal binding; then = recovery (Mul), else = continuation (Add), Mean
/// terminal.
fn ath4_handler_if_primal(cond: bool, tensor_ty: TypeId, scalar_ty: TypeId) -> AirFunction {
    AirFunction {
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
                    expr: AirExpr::Literal(AirLiteral::Bool(cond)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::If {
                        cond: AirValueId(2),
                        then_block: Box::new(AirBlock::new(
                            vec![AirBinding {
                                value: AirValueId(4),
                                expr: AirExpr::TensorOp {
                                    op: AirTensorOp::Mul,
                                    args: vec![AirValueId(0), AirValueId(1)],
                                },
                                ty: tensor_ty,
                                span: make_span(),
                                role: AirOriginRole::Primal,
                            }],
                            Some(AirValueId(4)),
                            make_span(),
                        )),
                        else_block: Some(Box::new(AirBlock::new(
                            vec![AirBinding {
                                value: AirValueId(5),
                                expr: AirExpr::TensorOp {
                                    op: AirTensorOp::Add,
                                    args: vec![AirValueId(0), AirValueId(1)],
                                },
                                ty: tensor_ty,
                                span: make_span(),
                                role: AirOriginRole::Primal,
                            }],
                            Some(AirValueId(5)),
                            make_span(),
                        ))),
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(6),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(3)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(6)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

/// Assert a handler companion is a genuine straight-line replay (anti
/// silent-decline guard): no If/Match/Call survives, then run the FD check.
fn ath4_assert_replayed_companion(companion: &AirFunction) {
    for binding in &companion.body.bindings {
        assert!(
            !matches!(
                &binding.expr,
                AirExpr::If { .. } | AirExpr::Match { .. } | AirExpr::Call { .. }
            ),
            "ATH-4: companion must be a linearized replay, found {:?}",
            binding.expr
        );
    }
}

/// Handler If, cond=true: the recovery arm (Mul) is taken. Gradients must
/// match the Mul oracle and mismatch the continuation (Add: 1/N).
#[test]
fn ath4_handler_if_recovery_arm_replays_taken_arm() {
    let (mut types, tensor_ty) = setup_tensor();
    types.tuple(vec![tensor_ty, tensor_ty]);
    let (_, scalar_ty) = setup_scalar();

    let x_data: Vec<f64> = vec![0.5, 1.0, 2.0, -0.3, 3.5];
    let b_data: Vec<f64> = vec![0.2, 0.8, -1.0, 1.5, 0.1];

    let primal = ath4_handler_if_primal(true, tensor_ty, scalar_ty);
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
    .expect("handler if transform should succeed");
    ath4_assert_replayed_companion(&companion);

    let grads = evaluate_companion(
        &companion,
        &[x_data.clone(), b_data.clone()],
        1.0,
        N,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert_eq!(grads.len(), 2);
    let (dx, db) = (&grads[0], &grads[1]);

    let x_arr: [f64; N] = x_data.as_slice().try_into().unwrap();
    let b_arr: [f64; N] = b_data.as_slice().try_into().unwrap();
    for i in 0..N {
        let fd = ath4_fd_mul_dx(&x_arr, &b_arr, i);
        assert!(
            (dx[i] - fd).abs() <= FD_TOLERANCE,
            "handler-if recovery dx[{i}]: compiler={}, FD(mul)={fd}",
            dx[i]
        );
        let fd = ath4_fd_mul_db(&x_arr, &b_arr, i);
        assert!(
            (db[i] - fd).abs() <= FD_TOLERANCE,
            "handler-if recovery db[{i}]: compiler={}, FD(mul)={fd}",
            db[i]
        );
        // Taken-arm discrimination: the continuation arm would give 1/N.
        assert!(
            (dx[i] - 1.0 / N as f64).abs() > FD_TOLERANCE,
            "handler-if recovery dx[{i}] must NOT match the untaken Add arm (1/N), got {}",
            dx[i]
        );
    }
}

/// Handler If, cond=false: the continuation (Add) executes and the
/// recovered branch contributes zero — gradients match the Add oracle and
/// mismatch the recovery (Mul) oracle.
#[test]
fn ath4_handler_if_continuation_zero_recovery_contribution() {
    let (mut types, tensor_ty) = setup_tensor();
    types.tuple(vec![tensor_ty, tensor_ty]);
    let (_, scalar_ty) = setup_scalar();

    let x_data: Vec<f64> = vec![0.5, 1.0, 2.0, -0.3, 3.5];
    let b_data: Vec<f64> = vec![0.2, 0.8, -1.0, 1.5, 0.1];

    let primal = ath4_handler_if_primal(false, tensor_ty, scalar_ty);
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
    .expect("handler if (continuation) transform should succeed");
    ath4_assert_replayed_companion(&companion);

    let grads = evaluate_companion(
        &companion,
        &[x_data.clone(), b_data.clone()],
        1.0,
        N,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    let (dx, db) = (&grads[0], &grads[1]);

    let x_arr: [f64; N] = x_data.as_slice().try_into().unwrap();
    let b_arr: [f64; N] = b_data.as_slice().try_into().unwrap();
    for i in 0..N {
        let fd = fd_add_dx(&x_arr, &b_arr, i);
        assert!(
            (dx[i] - fd).abs() <= FD_TOLERANCE,
            "handler-if continuation dx[{i}]: compiler={}, FD(add)={fd}",
            dx[i]
        );
        let fd = fd_add_db(&x_arr, &b_arr, i);
        assert!(
            (db[i] - fd).abs() <= FD_TOLERANCE,
            "handler-if continuation db[{i}]: compiler={}, FD(add)={fd}",
            db[i]
        );
        // Unselected recovered branch contributes zero: the recovery arm
        // would give b_i/N for dx; these b values are never all 1/N.
        let recovery_fd = ath4_fd_mul_dx(&x_arr, &b_arr, i);
        assert!(
            (dx[i] - recovery_fd).abs() > FD_TOLERANCE,
            "handler-if continuation dx[{i}] must not carry recovery-arm gradient: got {}, recovery FD={recovery_fd}",
            dx[i]
        );
    }
}

/// Handler Match (ATH-2 elige shape) primal: the first arm (literal 0) is
/// the recovered throwing arm (Mul), the wildcard arm is the kept arm
/// (Sub). `scrutinee` is the scrutinee literal binding.
fn ath4_handler_match_primal(
    scrutinee: AirLiteral,
    tensor_ty: TypeId,
    scalar_ty: TypeId,
) -> AirFunction {
    AirFunction {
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
                    expr: AirExpr::Literal(scrutinee),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::Match {
                        scrutinees: vec![AirValueId(2)],
                        arms: vec![
                            AirMatchArm {
                                patterns: vec![AirPattern::Literal(AirLiteral::Int(0))],
                                body: AirBlock::new(
                                    vec![AirBinding {
                                        value: AirValueId(4),
                                        expr: AirExpr::TensorOp {
                                            op: AirTensorOp::Mul,
                                            args: vec![AirValueId(0), AirValueId(1)],
                                        },
                                        ty: tensor_ty,
                                        span: make_span(),
                                        role: AirOriginRole::Primal,
                                    }],
                                    Some(AirValueId(4)),
                                    make_span(),
                                ),
                                span: make_span(),
                            },
                            AirMatchArm {
                                patterns: vec![AirPattern::Wildcard],
                                body: AirBlock::new(
                                    vec![AirBinding {
                                        value: AirValueId(5),
                                        expr: AirExpr::TensorOp {
                                            op: AirTensorOp::Sub,
                                            args: vec![AirValueId(0), AirValueId(1)],
                                        },
                                        ty: tensor_ty,
                                        span: make_span(),
                                        role: AirOriginRole::Primal,
                                    }],
                                    Some(AirValueId(5)),
                                    make_span(),
                                ),
                                span: make_span(),
                            },
                        ],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(6),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(3)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(6)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

/// Handler Match replay: scrutinee Int literal 0 selects the former
/// throwing arm, now the recovery arm (Mul); the kept arm (Sub) is
/// unselected and contributes zero.
#[test]
fn ath4_handler_match_recovered_arm_replays() {
    let (mut types, tensor_ty) = setup_tensor();
    types.tuple(vec![tensor_ty, tensor_ty]);
    let (_, scalar_ty) = setup_scalar();

    let x_data: Vec<f64> = vec![0.5, 1.0, 2.0, -0.3, 3.5];
    let b_data: Vec<f64> = vec![0.2, 0.8, -1.0, 1.5, 0.1];

    let primal = ath4_handler_match_primal(AirLiteral::Int(0), tensor_ty, scalar_ty);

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
    .expect("handler match transform should succeed");
    ath4_assert_replayed_companion(&companion);

    let grads = evaluate_companion(
        &companion,
        &[x_data.clone(), b_data.clone()],
        1.0,
        N,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    let (dx, db) = (&grads[0], &grads[1]);

    let x_arr: [f64; N] = x_data.as_slice().try_into().unwrap();
    let b_arr: [f64; N] = b_data.as_slice().try_into().unwrap();
    for i in 0..N {
        let fd = ath4_fd_mul_dx(&x_arr, &b_arr, i);
        assert!(
            (dx[i] - fd).abs() <= FD_TOLERANCE,
            "handler-match recovery dx[{i}]: compiler={}, FD(mul)={fd}",
            dx[i]
        );
        let fd = ath4_fd_mul_db(&x_arr, &b_arr, i);
        assert!(
            (db[i] - fd).abs() <= FD_TOLERANCE,
            "handler-match recovery db[{i}]: compiler={}, FD(mul)={fd}",
            db[i]
        );
        // The unselected kept arm (Sub) contributes zero: dx must not be 1/N
        // (Sub lhs gradient), which differs from b_i/N for these values.
        assert!(
            (dx[i] - 1.0 / N as f64).abs() > FD_TOLERANCE,
            "handler-match recovery dx[{i}] must not carry the kept Sub arm gradient, got {}",
            dx[i]
        );
    }
}

/// ATH-4 fail-closed pin: a handler-shaped If whose guard (branch
/// condition) does not resolve to a Bool literal at transform time is
/// rejected with `reverse_ad_unresolved_branch_condition` — the transform
/// never guesses an arm.
#[test]
fn ath4_handler_unresolved_if_condition_fails_closed() {
    let (mut types, tensor_ty) = setup_tensor();
    types.tuple(vec![tensor_ty, tensor_ty]);
    let (_, scalar_ty) = setup_scalar();

    let mut primal = ath4_handler_if_primal(true, tensor_ty, scalar_ty);
    // Guard is data-dependent (a tensor param), not a literal: shift the
    // If binding's cond to the param value and drop the Bool literal.
    for binding in &mut primal.body.bindings {
        if let AirExpr::If { cond, .. } = &mut binding.expr {
            *cond = AirValueId(0);
        }
    }

    let mut names = AirNameAllocator::new();
    let result = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    );
    let Err(errors) = result else {
        panic!("ATH-4: unresolved handler If condition must fail closed, got a companion");
    };
    assert!(
        errors.iter().any(|e| matches!(
            e,
            ReverseAdError::ExpressionUnsupported {
                issue: "reverse_ad_unresolved_branch_condition",
                ..
            }
        )),
        "expected ExpressionUnsupported with reverse_ad_unresolved_branch_condition, got {errors:?}"
    );
}

/// ATH-4 fail-closed pin: a handler-shaped Match whose scrutinee is a Bool
/// literal (not Int) cannot be resolved and is rejected, not replayed on a
/// guessed arm.
#[test]
fn ath4_handler_unresolved_match_scrutinee_fails_closed() {
    let (mut types, tensor_ty) = setup_tensor();
    types.tuple(vec![tensor_ty, tensor_ty]);
    let (_, scalar_ty) = setup_scalar();

    // The Match fixture from the replay test, with the scrutinee literal
    // swapped to Bool — resolve_scrutinee cannot discharge it.
    let primal = ath4_handler_match_primal(AirLiteral::Bool(true), tensor_ty, scalar_ty);

    let mut names = AirNameAllocator::new();
    let result = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    );
    let Err(errors) = result else {
        panic!("ATH-4: unresolved handler Match scrutinee must fail closed, got a companion");
    };
    assert!(
        errors.iter().any(|e| matches!(
            e,
            ReverseAdError::ExpressionUnsupported {
                issue: "reverse_ad_unresolved_branch_condition",
                ..
            }
        )),
        "expected ExpressionUnsupported with reverse_ad_unresolved_branch_condition, got {errors:?}"
    );
}

/// ATH-4 VJP-rule inventory pin: the handler companion draws only from the
/// pre-existing op inventory (no new VJP rule, no Call), and an op outside
/// the admission gate placed inside the recovery arm declines with
/// `reverse_ad_unsupported_op` — never a silent forward-only rule.
#[test]
fn ath4_handler_no_new_vjp_rule_declines_closed() {
    let (mut types, tensor_ty) = setup_tensor();
    types.tuple(vec![tensor_ty, tensor_ty]);
    let (_, scalar_ty) = setup_scalar();

    // (a) Successful companion stays inside the known inventory.
    let primal = ath4_handler_if_primal(true, tensor_ty, scalar_ty);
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
    .expect("handler if transform should succeed");
    ath4_assert_replayed_companion(&companion);
    for op in ath4_companion_ops(&companion) {
        let known = matches!(
            op,
            AirTensorOp::Add
                | AirTensorOp::Sub
                | AirTensorOp::Mul
                | AirTensorOp::Div
                | AirTensorOp::Neg
                | AirTensorOp::Mean
                | AirTensorOp::Relu
                | AirTensorOp::Sqrt
                | AirTensorOp::Gelu
                | AirTensorOp::Tanh
                | AirTensorOp::MatMul
                | AirTensorOp::Sum
                | AirTensorOp::Exp
                | AirTensorOp::Log
                | AirTensorOp::LayerNorm { .. }
                | AirTensorOp::SumAxis { .. }
                | AirTensorOp::Transpose
                | AirTensorOp::Reshape
                | AirTensorOp::Softmax
                | AirTensorOp::CrossEntropy
                | AirTensorOp::Fill
        );
        assert!(
            known,
            "ATH-4: companion uses op outside the known inventory: {op:?}"
        );
    }

    // (b) An op with no VJP rule (LogSumExpVjp) inside the recovery arm declines
    // fail-closed at the validation gate — `reverse_ad_unsupported_op`:
    // the gate holds nested ops to the same `reverse_ad_op_supported` rule
    // as top-level ops, so the walk's `reverse_ad_no_vjp_rule` decline is
    // never reached for LogSumExpVjp. Handlers get no special-rule treatment:
    // unproven ops in a recovery arm are never silently forward-only.
    let mut primal = ath4_handler_if_primal(true, tensor_ty, scalar_ty);
    for binding in &mut primal.body.bindings {
        if let AirExpr::If { then_block, .. } = &mut binding.expr {
            then_block.bindings[0].expr = AirExpr::TensorOp {
                op: AirTensorOp::LogSumExpVjp { axis: 0 },
                args: vec![AirValueId(0), AirValueId(1)],
            };
        }
    }
    let mut names = AirNameAllocator::new();
    let result = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    );
    let Err(errors) = result else {
        panic!("ATH-4: unadmitted op in a handler recovery arm must decline, got a companion");
    };
    assert!(
        errors.iter().any(|e| matches!(
            e,
            ReverseAdError::OperationUnsupported {
                op: AirTensorOp::LogSumExpVjp { axis: 0 },
                issue: "reverse_ad_unsupported_op",
                ..
            }
        )),
        "expected OperationUnsupported(LogSumExpVjp) with reverse_ad_unsupported_op decline, got {errors:?}"
    );
}
