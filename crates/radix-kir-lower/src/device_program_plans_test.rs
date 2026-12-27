//! Coverage for typed device-program plan mapping and launch descriptors.
//!
//! These tests prove fail-closed recipe mapping, carried-fact agreement, and
//! subchain emission signatures. A folded elementwise prefix must bind the
//! recipe operands, never the first collection statement.

use super::*;
use crate::device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceProgram,
    DeviceProgramError, DeviceProgramLifetime, DeviceResource, KernelLaunchPlan, KernelUnit,
    LaunchId, LaunchUnit, ObservationCadence, ResultBuffer,
};
use crate::kernel_plan::PlanEpsilon;
use crate::kernel_plan::{
    CollectionKernelPlan, MATMUL_SHARED_A_BUFFER_NAME, MATMUL_SHARED_B_BUFFER_NAME, MatMulShapes,
    MatMulSharedMemory, OobPaddingPolicy, ReduceOp, SharedMemoryLayout,
};
use radix_lexer::Span;
use radix_mir::abi::{
    CollectionOpContract, MatMulDispatch, MirKernelDispatchSize, MirKernelResource,
    MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature,
    MirKernelWorkgroupCount, MirWorkgroupSize, collection_op_contract,
};
use radix_mir::layout::MirTensorStorageLayout;
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirIntrinsic, MirLocal,
    MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirUnOp,
    MirValidationContext, MirValue, MirValueId, MirValueKind,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, RuntimeExtentId, Type, TypeTable};

fn test_span() -> Span {
    Span::default()
}

fn f32_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32))
}

fn f64_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F64))
}

fn tensor_ty(types: &mut TypeTable, count: u64) -> MirType {
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let len = types.intern_index(IndexExpr::Literal(count));
    MirType::semantic(types.intern(Type::Tensor(f32_ty, len)))
}

/// A rank-2 `tf32[M, N]` tensor type with static literal dims (the matmul
/// operand shape the contract/plan passes read).
fn rank2_tensor_ty(types: &mut TypeTable, dims: [u64; 2]) -> MirType {
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim_ids = dims
        .iter()
        .map(|&dim| types.intern_index(IndexExpr::Literal(dim)))
        .collect::<Vec<_>>();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    MirType::semantic(types.intern(Type::Tensor(f32_ty, shape)))
}

pub(crate) fn rank3_tensor_ty(types: &mut TypeTable, dims: [u64; 3]) -> MirType {
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim_ids = dims
        .iter()
        .map(|&dim| types.intern_index(IndexExpr::Literal(dim)))
        .collect::<Vec<_>>();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    MirType::semantic(types.intern(Type::Tensor(f32_ty, shape)))
}

/// A rank-2 `float<f64>[M, N]` tensor type — the genuinely f64 operator-graph
/// element that stays fail-closed (S5A-U2: no f64 scalar admits at the device
/// boundary, whatever the tensor graph looks like).
fn rank2_f64_tensor_ty(types: &mut TypeTable, dims: [u64; 2]) -> MirType {
    let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let dim_ids = dims
        .iter()
        .map(|&dim| types.intern_index(IndexExpr::Literal(dim)))
        .collect::<Vec<_>>();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    MirType::semantic(types.intern(Type::Tensor(f64_ty, shape)))
}

// -----------------------------------------------------------------------
// Signature fixtures (the post-contract shapes `apply_collection_op_contract`
// produces — the shape `CollectionKernelPlan::from_contract` requires).
// -----------------------------------------------------------------------

fn reduction_signature(length: u64, workgroup_x: u32, partials: u64) -> MirKernelSignature {
    let mut types = TypeTable::new();
    let element_ty = f32_ty(&mut types);
    MirKernelSignature {
        function: MirFunctionId(0),
        input: MirKernelResource {
            group: 0,
            binding: 0,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty,
            element_count: length,
            source_local: Some(MirLocalId(0)),
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        extra_inputs: Vec::new(),
        output: MirKernelResource {
            group: 0,
            binding: 1,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Output,
            access: MirKernelResourceAccess::Write,
            element_ty,
            element_count: partials,
            source_local: None,
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize {
            x: workgroup_x,
            y: 1,
            z: 1,
        },
        dispatch_size: MirKernelDispatchSize {
            x: length,
            y: 1,
            z: 1,
        },
    }
}

fn matmul_signature(shapes: MatMulShapes, dispatch_x: u64, dispatch_y: u64) -> MirKernelSignature {
    let mut types = TypeTable::new();
    let element_ty = f32_ty(&mut types);
    MirKernelSignature {
        function: MirFunctionId(0),
        input: MirKernelResource {
            group: 0,
            binding: 0,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty,
            element_count: shapes.m * shapes.k,
            source_local: Some(MirLocalId(0)),
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        extra_inputs: vec![MirKernelResource {
            group: 0,
            binding: 1,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty,
            element_count: shapes.k * shapes.n,
            source_local: Some(MirLocalId(1)),
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        }],
        output: MirKernelResource {
            group: 0,
            binding: 2,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Output,
            access: MirKernelResourceAccess::Write,
            element_ty,
            element_count: shapes.m * shapes.n,
            source_local: None,
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 8, y: 8, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: dispatch_x,
            y: dispatch_y,
            z: 1,
        },
    }
}

/// A post-contract transpose signature: workgroup
/// `(TRANSPOSE_WORKGROUP_X, 1, 1)`, dispatch `(M·N, 1, 1)`, input and output
/// each `M·N` elements — the shape `apply_collection_op_contract` produces
/// for a rank-2 `[M,N] → [N,M]` transpose kernel (S5-U1).
fn transpose_signature(m: u64, n: u64) -> MirKernelSignature {
    let mut types = TypeTable::new();
    let element_ty = f32_ty(&mut types);
    MirKernelSignature {
        function: MirFunctionId(0),
        input: MirKernelResource {
            group: 0,
            binding: 0,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty,
            element_count: m * n,
            source_local: Some(MirLocalId(0)),
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        extra_inputs: Vec::new(),
        output: MirKernelResource {
            group: 0,
            binding: 1,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Output,
            access: MirKernelResourceAccess::Write,
            element_ty,
            element_count: m * n,
            source_local: None,
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize {
            x: crate::kernel_plan::TRANSPOSE_WORKGROUP_X,
            y: 1,
            z: 1,
        },
        dispatch_size: MirKernelDispatchSize {
            x: m * n,
            y: 1,
            z: 1,
        },
    }
}

/// A generic-1D transformer signature (S6-P1): workgroup `(1,1,1)`,
/// dispatch `(output_count, 1, 1)`, input/output at the flattened counts —
/// the shape the ABI produces for kernels without a collection-op contract
/// (the transformer recipes have none).
fn transformer_signature(input_count: u64, output_count: u64) -> MirKernelSignature {
    let mut types = TypeTable::new();
    let element_ty = f32_ty(&mut types);
    MirKernelSignature {
        function: MirFunctionId(0),
        input: MirKernelResource {
            group: 0,
            binding: 0,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty,
            element_count: input_count,
            source_local: Some(MirLocalId(0)),
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        extra_inputs: Vec::new(),
        output: MirKernelResource {
            group: 0,
            binding: 1,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Output,
            access: MirKernelResourceAccess::Write,
            element_ty,
            element_count: output_count,
            source_local: None,
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: output_count,
            y: 1,
            z: 1,
        },
    }
}

// -----------------------------------------------------------------------
// Function fixtures (kernel bodies the typed plan mapping scans).
// -----------------------------------------------------------------------

fn reduction_function(types: &mut TypeTable, length: u64) -> MirFunction {
    let tensor = tensor_ty(types, length);
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: tensor,
            mode: MirParamMode::Owned,
            span: test_span(),
        }],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: tensor,
            mutable: false,
            span: test_span(),
        }],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Sum),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: tensor,
                    },
                },
                span: test_span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: tensor,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

fn matmul_function(types: &mut TypeTable) -> MirFunction {
    let left = rank2_tensor_ty(types, [17, 12]);
    let right = rank2_tensor_ty(types, [12, 33]);
    let out = rank2_tensor_ty(types, [17, 33]);
    matmul_function_over(left, right, out)
}

/// A rank-2 `f32` tensor type whose listed axes are run-time extents
/// (`Some(parameter)`) and whose other axes are literal.
fn rank2_tensor_ty_mixed(types: &mut TypeTable, dims: [Result<u64, u32>; 2]) -> MirType {
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim_ids = dims
        .iter()
        .map(|&dim| match dim {
            Ok(count) => types.intern_index(IndexExpr::Literal(count)),
            Err(parameter) => types.intern_index(IndexExpr::Runtime(
                radix_types::RuntimeExtentId::ScalarParameter { parameter },
            )),
        })
        .collect::<Vec<_>>();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    MirType::semantic(types.intern(Type::Tensor(f32_ty, shape)))
}

/// A rank-`N` `f32` tensor type whose listed axes are run-time extents
/// (`Err(parameter)`) and whose other axes are literal — the batched matmul
/// operand shapes (`[B, M, K]`, `[B, K, N]`, `[B, M, N]`).
fn batched_tensor_ty_mixed<const N: usize>(
    types: &mut TypeTable,
    dims: [Result<u64, u32>; N],
) -> MirType {
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim_ids = dims
        .iter()
        .map(|&dim| match dim {
            Ok(count) => types.intern_index(IndexExpr::Literal(count)),
            Err(parameter) => types.intern_index(IndexExpr::Runtime(
                radix_types::RuntimeExtentId::ScalarParameter { parameter },
            )),
        })
        .collect::<Vec<_>>();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    MirType::semantic(types.intern(Type::Tensor(f32_ty, shape)))
}

fn matmul_function_over(left: MirType, right: MirType, out: MirType) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: left,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: right,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: left,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: right,
                mutable: false,
                span: test_span(),
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMatMul),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        ],
                        return_ty: out,
                    },
                },
                span: test_span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: out,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

/// `m1 = matmul(x, w1); m2 = matmul(x, w2); out = add(m1, m2)` — TWO live
/// same-kind recipe statements of identical operand shapes (the trailing add
/// keeps both results live): the deduplicated op scan sees ONE
/// `TensorMatMul` op and would silently adopt one whole-body plan while
/// `kernel_matmul_shapes` reads only the first statement.
fn double_matmul_function(types: &mut TypeTable) -> MirFunction {
    let left = rank2_tensor_ty(types, [17, 12]);
    let right = rank2_tensor_ty(types, [12, 33]);
    let out = rank2_tensor_ty(types, [17, 33]);
    let local = |id: u32, ty: MirType| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: test_span(),
    };
    let matmul = |left: u32, right: u32, destination: u32| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(destination))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMatMul),
                args: vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(left))),
                    MirOperand::Place(MirPlace::local(MirLocalId(right))),
                ],
                return_ty: out,
            },
        },
        span: test_span(),
    };
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: left,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: right,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
            MirParam {
                local: MirLocalId(2),
                name: None,
                ty: right,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
        ],
        locals: vec![
            local(0, left),
            local(1, right),
            local(2, right),
            local(3, out),
            local(4, out),
            local(5, out),
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                matmul(0, 1, 3),
                matmul(0, 2, 4),
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(5))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(3))),
                                MirOperand::Place(MirPlace::local(MirLocalId(4))),
                            ],
                            return_ty: out,
                        },
                    },
                    span: test_span(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(5),
                )))),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: out,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

/// The exact direct-op parent shape emitted by the Faber lowering. The
/// collection calls write result-specific temps, while the following typed
/// assignments forward those results into the declared stage locals. The
/// result temps use an equivalent alias type, which mirrors the real
/// lowering's distinct call-result and declared-local type ids.
pub(crate) fn composed_mlp_real_lowered_function(types: &mut TypeTable) -> MirFunction {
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
        MirType::semantic(types.intern(Type::Alias(radix_hir::DefId(name), ty.semantic_id())))
    };
    let gate_result = alias(100, gate, types);
    let up_result = alias(101, up, types);
    let activated_result = alias(102, activated, types);
    let fused_result = alias(103, fused, types);
    let down_result = alias(104, down, types);
    let span = test_span();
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
                ty: f32_ty(types),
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

fn elementwise_function(types: &mut TypeTable) -> MirFunction {
    let tensor = tensor_ty(types, 4);
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: tensor,
            mode: MirParamMode::Owned,
            span: test_span(),
        }],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: tensor,
            mutable: false,
            span: test_span(),
        }],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                )))),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: tensor,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

/// Build a kernel function whose body is exactly the given collection-op
/// statements. All params and locals share one tensor type (`length`), so
/// the ABI/plan operand scans resolve them; the function returns the last
/// statement's destination local. This is the fixture builder the multi-op
/// and fail-closed plan tests use (N3.2: a kernel body's plan is decided by
/// its complete collection-op set, never the first matching statement).
fn tensor_kernel_function(
    types: &mut TypeTable,
    length: u64,
    param_count: u32,
    ops: &[(MirCollectionOp, Vec<u32>, u32)],
) -> MirFunction {
    let tensor = tensor_ty(types, length);
    let mut max_local = param_count;
    let mut statements = Vec::with_capacity(ops.len());
    let mut return_local = MirLocalId(0);
    for (op, args, destination) in ops {
        max_local = max_local.max(*destination + 1);
        for &arg in args {
            max_local = max_local.max(arg + 1);
        }
        return_local = MirLocalId(*destination);
        statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(*destination))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(*op),
                    args: args
                        .iter()
                        .map(|&local| MirOperand::Place(MirPlace::local(MirLocalId(local))))
                        .collect(),
                    return_ty: tensor,
                },
            },
            span: test_span(),
        });
    }
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: (0..param_count)
            .map(|local| MirParam {
                local: MirLocalId(local),
                name: None,
                ty: tensor,
                mode: MirParamMode::Owned,
                span: test_span(),
            })
            .collect(),
        locals: (0..max_local)
            .map(|id| MirLocal {
                id: MirLocalId(id),
                name: None,
                ty: tensor,
                mutable: false,
                span: test_span(),
            })
            .collect(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    return_local,
                )))),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: tensor,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

/// `t = mul(x, w); s = sum(t)` — the S3-A2 forward shape (elementwise
/// transform + tree reduction in one body).
fn mul_sum_function(types: &mut TypeTable, length: u64) -> MirFunction {
    tensor_kernel_function(
        types,
        length,
        2,
        &[
            (MirCollectionOp::TensorMul, vec![0, 1], 2),
            (MirCollectionOp::Sum, vec![2], 3),
        ],
    )
}

/// `s = sum(x); m = mean(x); t = s + m; return t` — two DISTINCT live recipe
/// ops in one body (both results are consumed by the trailing add, so
/// neither is dead-code-filtered by the S3-A5 plan scan).
fn sum_mean_function(types: &mut TypeTable, length: u64) -> MirFunction {
    let tensor = tensor_ty(types, length);
    let mut function = tensor_kernel_function(
        types,
        length,
        1,
        &[
            (MirCollectionOp::Sum, vec![0], 1),
            (MirCollectionOp::TensorMean, vec![0], 2),
        ],
    );
    // `t = s + m` — both recipe results become live; return `t`.
    let add = MirValue {
        id: MirValueId(0),
        kind: MirValueKind::Binary {
            op: MirBinOp::Add,
            lhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
            rhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
        },
        ty: tensor,
        span: test_span(),
    };
    function.locals.push(MirLocal {
        id: MirLocalId(3),
        name: None,
        ty: tensor,
        mutable: false,
        span: test_span(),
    });
    let block = &mut function.blocks[0];
    block.statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(3)),
            value: add,
        },
        span: test_span(),
    });
    block.terminator = MirTerminator {
        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(3))))),
        span: test_span(),
    };
    function
}

/// `t = mul(x, w); u = softmax(t)` — an elementwise transform feeding the
/// admitted `RowSoftmax` recipe: the body derives the softmax plan (never a
/// silent elementwise floor).
fn mul_softmax_function(types: &mut TypeTable) -> MirFunction {
    tensor_kernel_function(
        types,
        4,
        2,
        &[
            (MirCollectionOp::TensorMul, vec![0, 1], 2),
            (MirCollectionOp::TensorSoftmax, vec![2], 3),
        ],
    )
}

/// `t = tensor_rank(x)` — a genuinely unplannable op (no recipe, not
/// an elementwise transform): the fail-closed example that replaces the
/// former TensorCruxEntropia one (cross-entropy now carries the
/// `CruxEntropia` recipe).
fn tensor_rank_function(types: &mut TypeTable) -> MirFunction {
    tensor_kernel_function(types, 4, 2, &[(MirCollectionOp::TensorRank, vec![0], 1)])
}

/// `t = mul(x, w); u = tensor_rank(t)` — an elementwise op does not
/// excuse an unplannable sibling statement.
fn mul_tensor_rank_function(types: &mut TypeTable) -> MirFunction {
    tensor_kernel_function(
        types,
        4,
        2,
        &[
            (MirCollectionOp::TensorMul, vec![0, 1], 2),
            (MirCollectionOp::TensorRank, vec![2], 3),
        ],
    )
}

/// A single transformer-op kernel over a rank-2 `[dims]` tensor with const
/// trailing operands (the S6-P1 admission fixtures): `t = op(x, consts…)`.
fn rank2_const_op_function(
    types: &mut TypeTable,
    dims: [u64; 2],
    op: MirCollectionOp,
    consts: Vec<MirConstant>,
) -> MirFunction {
    let r2 = rank2_tensor_ty(types, dims);
    let mut args = vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))];
    args.extend(consts.into_iter().map(MirOperand::Constant));
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: r2,
            mode: MirParamMode::Owned,
            span: test_span(),
        }],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: r2,
            mutable: false,
            span: test_span(),
        }],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(op),
                        args,
                        return_ty: r2,
                    },
                },
                span: test_span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: r2,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

/// A rank-2 softmax kernel: `t = softmax(x)` over `[4,4]`.
fn softmax_rank2_function(types: &mut TypeTable) -> MirFunction {
    rank2_const_op_function(types, [4, 4], MirCollectionOp::TensorSoftmax, vec![])
}

/// A rank-2 axis-sum kernel: `t = sum_axis(x, 1)` over `[4,4]`.
fn sum_axis_function(types: &mut TypeTable) -> MirFunction {
    rank2_const_op_function(
        types,
        [4, 4],
        MirCollectionOp::TensorSumAxis,
        vec![MirConstant::Int(1)],
    )
}

/// A rank-2 layer-norm kernel: `t = layernorm(x, 1, 1e-5)` over `[4,4]`.
fn layer_norm_function(types: &mut TypeTable) -> MirFunction {
    rank2_const_op_function(
        types,
        [4, 4],
        MirCollectionOp::TensorLayerNorm,
        vec![MirConstant::Int(1), MirConstant::Float(1e-5)],
    )
}

/// A rank-2 affine layer-norm kernel: `t = layernorm(x, 1, 1e-5, gamma, beta)`
/// over `[4,4]` with rank-1 `[4]` affine peers — the const layout
/// `[x, axis, eps, gamma, beta]`. The `args[3]` gamma occupies the same
/// operand slot `rope_table_local` reads, so this is the non-RoPE shape the
/// `is_rope()` guard (3933dcd00) exists for.
fn layer_norm_affine_function(types: &mut TypeTable) -> MirFunction {
    let input = rank2_tensor_ty(types, [4, 4]);
    let affine = tensor_ty(types, 4);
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
                span: test_span(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: affine,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
            MirParam {
                local: MirLocalId(2),
                name: None,
                ty: affine,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: input,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: affine,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: affine,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: input,
                mutable: false,
                span: test_span(),
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(3))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorLayerNorm),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Constant(MirConstant::Int(1)),
                            MirOperand::Constant(MirConstant::Float(1e-5)),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Place(MirPlace::local(MirLocalId(2))),
                        ],
                        return_ty: input,
                    },
                },
                span: test_span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(3),
                )))),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: input,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

/// `t = transpose(x)` — the S5-U1 transpose-bearing kernel shape over a
/// rank-2 `[4,4]` operand (the MLP 4×4 matmul-VJP transpose).
fn transpose_rank2_function(types: &mut TypeTable) -> MirFunction {
    let tensor = rank2_tensor_ty(types, [4, 4]);
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: tensor,
            mode: MirParamMode::Owned,
            span: test_span(),
        }],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: tensor,
                mutable: false,
                span: test_span(),
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorTranspose),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: tensor,
                    },
                },
                span: test_span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: tensor,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

/// `t = add(x, w); u = mul(x, w)` — elementwise-only multi-op body.
fn add_mul_function(types: &mut TypeTable) -> MirFunction {
    tensor_kernel_function(
        types,
        4,
        2,
        &[
            (MirCollectionOp::TensorAdd, vec![0, 1], 2),
            (MirCollectionOp::TensorMul, vec![0, 1], 3),
        ],
    )
}

/// The `mlp_backward` companion shape (S5-W-A1): `t = x @ w; out = t / s`
/// — a `TiledMatMul` recipe whose data-flow set carries a SCALAR upstream
/// seed (`s`) beyond the two recipe operands (`x`, `w`). The seed's type is
/// the parameter: the generated companion types the seed from the primal's
/// scalar return type (f32 in the fixed MLP fixture, f64 in the latent
/// `float` variant), so the emission signature must admit the kernel
/// scalar surface and fail closed outside it.
fn matmul_scalar_seed_function(types: &mut TypeTable, seed_ty: MirType) -> MirFunction {
    let tensor = rank2_tensor_ty(types, [4, 4]);
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: tensor,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: tensor,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
            MirParam {
                local: MirLocalId(2),
                name: None,
                ty: seed_ty,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: tensor,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: seed_ty,
                mutable: false,
                span: test_span(),
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                // t = x @ w — the recipe statement whose operand locals bind
                // the contract-shaped inputs (0 and 1).
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMatMul),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            ],
                            return_ty: tensor,
                        },
                    },
                    span: test_span(),
                },
                // out = t / s — the scalar seed flows into the elementwise
                // div as the subchain's data-flow input.
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(4))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorDiv),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(3))),
                                MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            ],
                            return_ty: tensor,
                        },
                    },
                    span: test_span(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(4),
                )))),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: tensor,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

fn identity(id: u32, name: &str, role: BufferRole) -> BufferIdentity {
    BufferIdentity {
        id: BufferId(id),
        name: name.to_owned(),
        role,
        storage: MirTensorStorageLayout::DeviceHandle,
        lifetime: BufferLifetime::PerProgram,
    }
}

fn version(number: u32, ty: MirType, count: u64) -> BufferVersion {
    BufferVersion {
        version: number,
        element_ty: ty,
        element_count: count,
        shape: None,
        reduced_projection: None,
    }
}

fn resource(
    identity: BufferIdentity,
    version: BufferVersion,
    binding: u32,
    access: MirKernelResourceAccess,
) -> DeviceResource {
    DeviceResource {
        buffer: identity,
        version,
        binding: Binding { group: 0, binding },
        access,
    }
}

/// The carried plan a materializer stores on a kernel unit, built through the
/// same typed mapping the emitters cross-check against.
fn carried_reduction_plan(length: u64, workgroup_x: u32, partials: u64) -> CollectionKernelPlan {
    let signature = reduction_signature(length, workgroup_x, partials);
    let contract = CollectionOpContract::Reduction {
        length,
        workgroup_x,
        partials,
    };
    plan_for_collection_op(&signature, &contract, MirCollectionOp::Sum, None)
        .expect("Sum under a reduction contract carries a plan")
}

fn elementwise_device_program() -> DeviceProgram {
    let mut types = TypeTable::new();
    let element_ty = f32_ty(&mut types);
    let input = identity(1, "x", BufferRole::Input);
    let output = identity(2, "y", BufferRole::Output);
    let kernel = KernelUnit {
        function: MirFunctionId(0),
        entry: "addita".to_owned(),
        library_operation: crate::device_plan_compiler::LibraryOperation::Generated,
        plan: CollectionKernelPlan::Elementwise,
        resources: vec![
            resource(
                input.clone(),
                version(1, element_ty, 4),
                0,
                MirKernelResourceAccess::Read,
            ),
            resource(
                output.clone(),
                version(1, element_ty, 4),
                1,
                MirKernelResourceAccess::Write,
            ),
        ],
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 8, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 4, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        },
    };
    DeviceProgram {
        loop_launches: Default::default(),
        kernels: vec![kernel],
        launches: vec![LaunchUnit {
            id: LaunchId(1),
            kernel_index: 0,
        }],
        lifetime: DeviceProgramLifetime::SingleRun,
        results: vec![ResultBuffer {
            buffer: output,
            version: version(1, element_ty, 4),
            role: BufferRole::Output,
            produced_by: LaunchId(1),
            cadence: ObservationCadence::EndOfRun,
        }],
    }
}

#[path = "device_program_plans_empty_rope_test.rs"]
mod empty_rope_tests;

#[path = "empty_non_context_attention_geometry_test.rs"]
mod empty_non_context_attention_geometry_test;
#[path = "empty_non_context_attention_test.rs"]
mod empty_non_context_attention_test;

#[path = "device_program_plans_empty_ssm_grouped_test.rs"]
mod empty_ssm_grouped_tests;

#[path = "device_program_plans_test/inference_test.rs"]
mod inference_test;
#[path = "device_program_plans_test/planning_test.rs"]
mod planning_test;
#[path = "device_program_plans_test/runtime_test.rs"]
mod runtime_test;

use inference_test::rope_function;

pub(crate) use inference_test::gather_function;
