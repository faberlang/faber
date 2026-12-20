//! MIR validation tests for `MirIntrinsic::ShapedCompare`.

use crate::{
    MirBlock, MirBlockId, MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId,
    MirOperand, MirParam, MirParamMode, MirPlace, MirProgram, MirRuntimeCall, MirShapedCompare,
    MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, validate_program,
};
use radix_lexer::Span;
use radix_types::shaped_compare::{ShapedCompareBroadcast, ShapedCompareOp, ShapedFamily};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

fn make_program(
    left_ty: MirType,
    right_ty: MirType,
    return_ty: MirType,
    compare: MirShapedCompare,
) -> MirProgram {
    let span = Span::default();
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: left_ty,
                    mode: MirParamMode::Owned,
                    span,
                },
                MirParam {
                    local: MirLocalId(1),
                    name: None,
                    ty: right_ty,
                    mode: MirParamMode::Owned,
                    span,
                },
            ],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: left_ty,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: right_ty,
                    mutable: false,
                    span,
                },
            ],
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: return_ty,
                span,
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    span,
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::ShapedCompare(compare),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            ],
                            return_ty,
                        },
                    },
                }],
                terminator: MirTerminator {
                    span,
                    kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                },
                span,
            }],
            return_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
        ..MirProgram::default()
    }
}

#[test]
fn shaped_compare_validates_all_families_ops_and_broadcast_directions() {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f32_ty = MirType::semantic(f32_id);
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let n4 = types.intern_index(IndexExpr::Literal(4));
    let d2 = types.intern_index(IndexExpr::Literal(2));
    let mat_shape = types.intern_index(IndexExpr::Tuple(vec![d2, d2]));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(f32_id, n4));
    let vector_ty = MirType::semantic(types.vector_with_width(f32_id, n4));
    let matrix_ty = MirType::semantic(types.matrix_with_shape(f32_id, mat_shape));

    let families = [
        (ShapedFamily::Tensor, tensor_ty, n4),
        (ShapedFamily::Vector, vector_ty, n4),
        (ShapedFamily::Matrix, matrix_ty, mat_shape),
    ];
    for (family, shaped_ty, shape) in families {
        for op in [
            ShapedCompareOp::Below,
            ShapedCompareOp::BelowEq,
            ShapedCompareOp::Above,
            ShapedCompareOp::AboveEq,
        ] {
            for (broadcast, left, right) in [
                (ShapedCompareBroadcast::Shapes, shaped_ty, shaped_ty),
                (ShapedCompareBroadcast::ShapeScalar, shaped_ty, f32_ty),
                (ShapedCompareBroadcast::ScalarShape, f32_ty, shaped_ty),
            ] {
                let program = make_program(
                    left,
                    right,
                    bool_ty,
                    MirShapedCompare {
                        op,
                        family,
                        broadcast,
                        element: f32_ty,
                        shape,
                    },
                );
                let ctx = MirValidationContext::new(&types);
                validate_program(&program, &ctx)
                    .unwrap_or_else(|e| panic!("{family:?} {op:?} {broadcast:?}: {e:?}"));
            }
        }
    }
}

#[test]
fn shaped_compare_rejects_non_bool_return_non_numeric_element_and_mismatches() {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i32_id = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let bool_id = types.primitive(Primitive::Bool);
    let n4 = types.intern_index(IndexExpr::Literal(4));
    let n3 = types.intern_index(IndexExpr::Literal(3));
    let tensor_f32_4 = MirType::semantic(types.tensor_with_shape(f32_id, n4));
    let tensor_f32_3 = MirType::semantic(types.tensor_with_shape(f32_id, n3));
    let tensor_i32_4 = MirType::semantic(types.tensor_with_shape(i32_id, n4));
    let tensor_bool_4 = MirType::semantic(types.tensor_with_shape(bool_id, n4));
    let vector_f32_4 = MirType::semantic(types.vector_with_width(f32_id, n4));
    let bool_ty = MirType::semantic(bool_id);
    let f32_ty = MirType::semantic(f32_id);
    let ctx = MirValidationContext::new(&types);

    // Non-bool return (would be a mask buffer!)
    let bad_ret = make_program(
        tensor_f32_4,
        tensor_f32_4,
        tensor_bool_4,
        MirShapedCompare {
            op: ShapedCompareOp::Below,
            family: ShapedFamily::Tensor,
            broadcast: ShapedCompareBroadcast::Shapes,
            element: f32_ty,
            shape: n4,
        },
    );
    assert!(validate_program(&bad_ret, &ctx).is_err());

    // Non-numeric element (bool tensor)
    let bad_elem = make_program(
        tensor_bool_4,
        tensor_bool_4,
        bool_ty,
        MirShapedCompare {
            op: ShapedCompareOp::Below,
            family: ShapedFamily::Tensor,
            broadcast: ShapedCompareBroadcast::Shapes,
            element: bool_ty,
            shape: n4,
        },
    );
    assert!(validate_program(&bad_elem, &ctx).is_err());

    // Family mismatch (tensor vs vector)
    let bad_family = make_program(
        tensor_f32_4,
        vector_f32_4,
        bool_ty,
        MirShapedCompare {
            op: ShapedCompareOp::Below,
            family: ShapedFamily::Tensor,
            broadcast: ShapedCompareBroadcast::Shapes,
            element: f32_ty,
            shape: n4,
        },
    );
    assert!(validate_program(&bad_family, &ctx).is_err());

    // Shape mismatch (4 vs 3)
    let bad_shape = make_program(
        tensor_f32_4,
        tensor_f32_3,
        bool_ty,
        MirShapedCompare {
            op: ShapedCompareOp::Below,
            family: ShapedFamily::Tensor,
            broadcast: ShapedCompareBroadcast::Shapes,
            element: f32_ty,
            shape: n4,
        },
    );
    assert!(validate_program(&bad_shape, &ctx).is_err());

    // Element mismatch (f32 vs i32)
    let bad_elem_pair = make_program(
        tensor_f32_4,
        tensor_i32_4,
        bool_ty,
        MirShapedCompare {
            op: ShapedCompareOp::Below,
            family: ShapedFamily::Tensor,
            broadcast: ShapedCompareBroadcast::Shapes,
            element: f32_ty,
            shape: n4,
        },
    );
    assert!(validate_program(&bad_elem_pair, &ctx).is_err());

    // Scalar pair disguised as ShapeScalar
    let bad_scalar_pair = make_program(
        f32_ty,
        f32_ty,
        bool_ty,
        MirShapedCompare {
            op: ShapedCompareOp::Below,
            family: ShapedFamily::Tensor,
            broadcast: ShapedCompareBroadcast::ShapeScalar,
            element: f32_ty,
            shape: n4,
        },
    );
    assert!(validate_program(&bad_scalar_pair, &ctx).is_err());
}
