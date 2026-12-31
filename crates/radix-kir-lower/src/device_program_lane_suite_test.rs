use radix_hir::DefId;
use radix_lexer::Span;
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirIntrinsic,
    MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirRuntimeCall,
    MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType,
    MirUnOp, MirValue, MirValueId, MirValueKind,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

pub(self) fn composed_mlp_real_lowered_function(types: &mut TypeTable) -> MirFunction {
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f32_ty = MirType::semantic(f32_id);
    let rank2_tensor_ty = |types: &mut TypeTable, dims: [u64; 2]| {
        let dim_ids = dims
            .iter()
            .map(|&dim| types.intern_index(IndexExpr::Literal(dim)))
            .collect::<Vec<_>>();
        let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
        MirType::semantic(types.intern(Type::Tensor(f32_id, shape)))
    };
    let input = rank2_tensor_ty(types, [2, 4]);
    let gate_weights = rank2_tensor_ty(types, [4, 3]);
    let up_weights = rank2_tensor_ty(types, [4, 3]);
    let down_weights = rank2_tensor_ty(types, [3, 5]);
    let gate = rank2_tensor_ty(types, [2, 3]);
    let up = rank2_tensor_ty(types, [2, 3]);
    let activated = rank2_tensor_ty(types, [2, 3]);
    let fused = rank2_tensor_ty(types, [2, 3]);
    let down = rank2_tensor_ty(types, [2, 5]);
    let alias = |name: u32, ty: MirType, types: &mut TypeTable| {
        MirType::semantic(types.intern(Type::Alias(DefId(name), ty.semantic_id())))
    };
    let gate_result = alias(100, gate, types);
    let up_result = alias(101, up, types);
    let activated_result = alias(102, activated, types);
    let fused_result = alias(103, fused, types);
    let down_result = alias(104, down, types);
    let span = Span::default();
    let matmul = |left: MirLocalId,
                  right: MirLocalId,
                  destination: MirTempId,
                  return_ty: MirType| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(destination)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMatMul),
                args: vec![
                    MirOperand::Place(MirPlace::local(left)),
                    MirOperand::Place(MirPlace::local(right)),
                ],
                return_ty,
            },
        },
        span,
    };
    let forward = |local: MirLocalId, temp: MirTempId, ty: MirType, id: u32| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(local),
            value: MirValue {
                id: MirValueId(id),
                kind: MirValueKind::Operand(MirOperand::Temp(temp)),
                ty,
                span,
            },
        },
        span,
    };
    let runtime = |op: MirCollectionOp,
                   destination: MirTempId,
                   args: Vec<MirOperand>,
                   return_ty: MirType| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(destination)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args,
                return_ty,
            },
        },
        span,
    };
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: input,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: gate_weights,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(2),
                name: None,
                ty: up_weights,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(3),
                name: None,
                ty: down_weights,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(4),
                name: None,
                ty: down,
                mode: MirParamMode::MutRef,
                span,
            },
            MirParam {
                local: MirLocalId(5),
                name: None,
                ty: f32_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(6),
                name: None,
                ty: gate,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(7),
                name: None,
                ty: up,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(8),
                name: None,
                ty: activated,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(9),
                name: None,
                ty: fused,
                mutable: false,
                span,
            },
        ],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: gate_result,
                span,
            },
            MirTemp {
                id: MirTempId(1),
                ty: up_result,
                span,
            },
            MirTemp {
                id: MirTempId(2),
                ty: activated,
                span,
            },
            MirTemp {
                id: MirTempId(3),
                ty: activated,
                span,
            },
            MirTemp {
                id: MirTempId(4),
                ty: activated,
                span,
            },
            MirTemp {
                id: MirTempId(5),
                ty: activated_result,
                span,
            },
            MirTemp {
                id: MirTempId(6),
                ty: fused_result,
                span,
            },
            MirTemp {
                id: MirTempId(7),
                ty: down_result,
                span,
            },
        ],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                matmul(MirLocalId(0), MirLocalId(1), MirTempId(0), gate_result),
                forward(MirLocalId(6), MirTempId(0), gate, 0),
                matmul(MirLocalId(0), MirLocalId(2), MirTempId(1), up_result),
                forward(MirLocalId(7), MirTempId(1), up, 1),
                runtime(
                    MirCollectionOp::TensorNeg,
                    MirTempId(2),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(6)))],
                    activated,
                ),
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(3)),
                        value: MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Unary {
                                op: MirUnOp::Exp,
                                operand: MirOperand::Temp(MirTempId(2)),
                            },
                            ty: activated,
                            span,
                        },
                    },
                    span,
                },
                runtime(
                    MirCollectionOp::TensorAdd,
                    MirTempId(4),
                    vec![
                        MirOperand::Temp(MirTempId(3)),
                        MirOperand::Constant(MirConstant::Float(1.0)),
                    ],
                    activated,
                ),
                runtime(
                    MirCollectionOp::TensorDiv,
                    MirTempId(5),
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(6))),
                        MirOperand::Temp(MirTempId(4)),
                    ],
                    activated_result,
                ),
                forward(MirLocalId(8), MirTempId(5), activated, 3),
                runtime(
                    MirCollectionOp::TensorMul,
                    MirTempId(6),
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(8))),
                        MirOperand::Place(MirPlace::local(MirLocalId(7))),
                    ],
                    fused_result,
                ),
                forward(MirLocalId(9), MirTempId(6), fused, 4),
                matmul(MirLocalId(9), MirLocalId(3), MirTempId(7), down_result),
                forward(MirLocalId(4), MirTempId(7), down, 5),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

#[path = "device_program/companion_transpose_native_test.rs"]
mod companion_transpose_native_test;
#[path = "device_program/constructor_test.rs"]
pub(super) mod constructor_tests;
#[path = "device_program/empty_quantized_build_test.rs"]
mod empty_quantized_build_test;
#[path = "device_program/pointwise_fusion_program_test.rs"]
mod pointwise_fusion_program_test;
