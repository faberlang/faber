use super::*;

/// The [`matmul_scalar_seed_function`] companion shape over F64 tensors — the
/// genuinely f64 graph boundary (S5A-U2: fail-closed regardless of shape).

pub(super) fn matmul_f64_tensor_seed_function(
    types: &mut TypeTable,
    seed_ty: MirType,
) -> MirFunction {
    let tensor = rank2_f64_tensor_ty(types, [4, 4]);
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

// -----------------------------------------------------------------------
// D-2b-1: a subchain's additional consumed outputs carry as `extra_outputs`
// in the emission signature.
// -----------------------------------------------------------------------

/// The D-2b-1 lane: `h1 = matmul(x, w1); t = h1 + h1; h2 = matmul(t, w2)`
/// over 4×4 tensors — subchain 0 folds the elementwise Add and its
/// destination `t` is read by subchain 1, so subchain 0's output set is
/// `[h1, t]` (the recipe result plus the consumed elementwise destination).
fn matmul_with_consumed_elementwise_destination(types: &mut TypeTable) -> MirFunction {
    let r2 = rank2_tensor_ty(types, [4, 4]);
    let span = test_span();
    let collection = |op: MirCollectionOp, args: &[u32], destination: u32| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(destination))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args: args
                    .iter()
                    .map(|&local| MirOperand::Place(MirPlace::local(MirLocalId(local))))
                    .collect(),
                return_ty: r2,
            },
        },
        span,
    };
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: [0u32, 1, 5]
            .into_iter()
            .map(|id| MirParam {
                local: MirLocalId(id),
                name: None,
                ty: r2,
                mode: MirParamMode::Owned,
                span,
            })
            .collect(),
        locals: [2u32, 3, 6]
            .into_iter()
            .map(|id| MirLocal {
                id: MirLocalId(id),
                name: None,
                ty: r2,
                mutable: false,
                span,
            })
            .collect(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                collection(MirCollectionOp::TensorMatMul, &[0, 1], 2),
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(3)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            },
                            ty: r2,
                            span,
                        },
                    },
                    span,
                },
                collection(MirCollectionOp::TensorMatMul, &[3, 5], 6),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(6),
                )))),
                span,
            },
            span,
        }],
        return_ty: r2,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

#[test]
fn subchain_additional_outputs_resolve_in_emission_signature() {
    // D-2b-1: a subchain with `outputs = [primary, extra]` resolves an
    // emission signature whose `extra_outputs` carry the extra local's
    // device-view element type and element count — the tuple-return surface
    // the emitters' multi-output tuple-tail paths consume in D-2b-2.
    let mut types = TypeTable::new();
    let function = matmul_with_consumed_elementwise_destination(&mut types);
    // The tuple type is interned from the SOURCE LOCALS' types (the ids the
    // synthetic's `find_tuple` resolves — each `rank2_tensor_ty` call makes a
    // fresh tensor id, so the fixture's locals are the source of truth).
    let local2_ty = function_local_ty(&function, MirLocalId(2)).expect("h1 is typed");
    let local3_ty = function_local_ty(&function, MirLocalId(3)).expect("t is typed");
    let element_ty = {
        let Type::Tensor(element, _) = types.get(local3_ty.semantic_id()) else {
            panic!("t is a tensor");
        };
        MirType::semantic(*element)
    };
    // The synthetic's tuple return type must be interned before the
    // synthetic is built (the decomposition seam holds only `&TypeTable`,
    // mirroring the reverse-AD `find_tuple` pattern).
    types.tuple(vec![local2_ty.semantic_id(), local3_ty.semantic_id()]);
    let validation = MirValidationContext::new(&types);
    let decomposition =
        crate::kernel_decomposition::decompose_kernel_function(&function, &validation)
            .expect("matmul lane with a consumed elementwise destination decomposes");
    assert_eq!(
        decomposition.subchains[0].outputs,
        vec![MirLocalId(2), MirLocalId(3)],
        "subchain 0 exposes the recipe result h1 and the consumed add destination t"
    );

    let synthetic = decomposition.subchain_function(&function, 0, &types);
    let contract = radix_mir::abi::collection_op_contract(&synthetic, &validation)
        .expect("subchain contract resolves")
        .expect("subchain 0 carries a recipe contract");
    let signature = subchain_signature_for_emission(
        &synthetic,
        &contract,
        &validation,
        &decomposition.subchains[0].outputs,
    )
    .expect("the additional output resolves in the emission signature");

    // The primary output stays the contract-shaped recipe output (h1).
    assert_eq!(signature.output.source_local, Some(MirLocalId(2)));
    assert_eq!(signature.output.binding, 2);
    // The consumed elementwise destination binds as the single extra output.
    assert_eq!(signature.extra_outputs.len(), 1);
    let extra = &signature.extra_outputs[0];
    assert_eq!(extra.source_local, Some(MirLocalId(3)));
    assert_eq!(
        extra.binding, 3,
        "the extra output binds after the recipe inputs and the primary output"
    );
    assert_eq!(extra.role, MirKernelResourceRole::Output);
    assert_eq!(extra.access, MirKernelResourceAccess::Write);
    assert_eq!(
        extra.element_ty, element_ty,
        "the extra output carries the tensor's device-view element type"
    );
    assert_eq!(
        extra.element_count, 16,
        "the 4×4 tensor output is 16 elements"
    );

    // `outputs.len() == 1` keeps the existing single-output shape.
    let single =
        subchain_signature_for_emission(&synthetic, &contract, &validation, &[MirLocalId(2)])
            .expect("a single-output subchain keeps the existing shape");
    assert_eq!(single.extra_outputs.len(), 0);
    assert_eq!(single.output.binding, 2);
}

// -----------------------------------------------------------------------
// GI3-1 inference-recipe admission (Gather / RmsNormalization / Rope /
// CausalMaskedSoftmax resolve + validate on the shared plan surface; the
// pinned-shape fixtures prove the pinned row's decoder op surface; SiLU is
// verified as a composition of the admitted elementwise surface + the
// S6-P1 Exp unary — never a recipe).
// -----------------------------------------------------------------------

/// A rank-2 `RMSNorm` kernel: `t = rms_norm(x, 1, 1e-5, gamma)` over `[2, 960]`
/// (the pinned hidden width), gamma `[960]` — the CCI-1 const layout
/// `[x, axis, eps, gamma]` (axis = last, eps = 1e-5, gamma mandatory).
pub(super) fn rms_norm_function(types: &mut TypeTable) -> MirFunction {
    let input = rank2_tensor_ty(types, [2, 960]);
    let gamma = tensor_ty(types, 960);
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
                ty: gamma,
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
                ty: gamma,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(2),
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
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorRmsNorm),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Constant(MirConstant::Int(1)),
                            MirOperand::Constant(MirConstant::Float(1e-5)),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        ],
                        return_ty: input,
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
        return_ty: input,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

/// A rank-2 `RoPE` kernel: `t = rope_norm(x, pos, dim, rope_table)` over
/// `[2, 64]` with the explicit interleaved `[2, 32, 3]` table.
pub(super) fn rope_function(types: &mut TypeTable, pos: i64, dim: i64) -> MirFunction {
    rope_function_for_op(types, pos, dim, MirCollectionOp::TensorRope)
}

fn rope_function_for_op(
    types: &mut TypeTable,
    pos: i64,
    dim: i64,
    op: MirCollectionOp,
) -> MirFunction {
    let input = rank2_tensor_ty(types, [2, 64]);
    let table = rank3_tensor_ty(types, [2, 32, 3]);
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
                ty: table,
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
                ty: table,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: input,
                mutable: true,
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
                        intrinsic: MirIntrinsic::Collection(op),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Constant(MirConstant::Int(pos)),
                            MirOperand::Constant(MirConstant::Int(dim)),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        ],
                        return_ty: input,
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
        return_ty: input,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

/// A row-gather kernel: `t = gather(table, ids)` over the pinned `[960, 49152]`
/// token-embedding table with 9 ids → `[9, 49152]` (the tied output head
/// doubles as the embedding table). The ids vector is a `tensor<u32, [9]>`
/// operand (K7c): its extent is the id count the plan cross-checks against
/// the return-type dims, while the emitted kernel body bounds-checks the
/// runtime token against the table row count (SEC-G1).
pub(crate) fn gather_function(types: &mut TypeTable) -> MirFunction {
    let table = rank2_tensor_ty(types, [960, 49152]);
    let output = rank2_tensor_ty(types, [9, 49152]);
    let ids_element = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let ids_extent = types.intern_index(IndexExpr::Literal(9));
    let ids_shape = types.intern_index(IndexExpr::Tuple(vec![ids_extent]));
    let ids = MirType::semantic(types.intern(Type::Tensor(ids_element, ids_shape)));
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: table,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: ids,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: table,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: ids,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: output,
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
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorGather),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        ],
                        return_ty: output,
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
        return_ty: output,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

/// A rank-2 causal masked-softmax kernel: `t = causal_masked_softmax(x)`
/// over the pinned `[9, 9]` causal score matrix (the 9-token correctness
/// fixture prompt).
fn causal_masked_softmax_function(types: &mut TypeTable) -> MirFunction {
    rank2_const_op_function(
        types,
        [9, 9],
        MirCollectionOp::TensorCausalMaskedSoftmax,
        vec![],
    )
}

/// The gather kernel's transformer-shaped signature: table at binding 0
/// (f32, V·D), the ids vector as the first extra input at binding 1 (u32,
/// T), and the output at binding 2 (f32, T·D) — the shape
/// [`transformer_shape_signature`] synthesizes.
fn gather_signature() -> MirKernelSignature {
    let mut types = TypeTable::new();
    let element_ty = f32_ty(&mut types);
    let ids_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    MirKernelSignature {
        function: MirFunctionId(0),
        input: MirKernelResource {
            group: 0,
            binding: 0,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty,
            element_count: 960 * 49_152,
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
            element_ty: ids_ty,
            element_count: 9,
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
            element_count: 9 * 49_152,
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
            x: 9 * 49_152,
            y: 1,
            z: 1,
        },
    }
}

#[test]
fn rms_norm_function_resolves_rms_normalization_plan() {
    // A TensorRmsNorm-bearing body resolves the RmsNormalization recipe with
    // the axis from the trailing const operand, the eps (as f32 bits) from
    // the const operand, and the width from the operand dims.
    let mut types = TypeTable::new();
    let function = rms_norm_function(&mut types);
    let validation = MirValidationContext::new(&types);
    let signature =
        transformer_shape_signature(&function, MirCollectionOp::TensorRmsNorm, &validation)
            .expect("rms_norm shape signature resolves");
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("rms_norm function facts resolve")
        .expect("rms_norm function carries a recipe plan");
    let CollectionKernelPlan::RmsNormalization(plan) = &derived else {
        panic!("rms_norm body must derive an RMS-normalization plan, got {derived:?}");
    };
    assert_eq!(plan.axis, 1, "RMSNorm normalizes over the last axis");
    assert_eq!(
        plan.epsilon,
        PlanEpsilon::F32((1e-5_f32).to_bits()),
        "eps is the f32 const operand bits (the pinned row's 1e-5)"
    );
    assert_eq!(plan.width, 960, "the normalization width is the hidden dim");
    derived.validate().expect("the derived plan validates");
    let carried =
        CollectionKernelPlan::RmsNormalization(crate::kernel_plan::RmsNormalizationPlan {
            dims: crate::kernel_plan::RowOpDims::Literal {
                rows: 2,
                width: 960,
            },
            axis: 1,
            epsilon: PlanEpsilon::F32((1e-5_f32).to_bits()),
            width: 960,
        });
    assert!(carried_plan_agrees(&carried, Some(&derived)));
}

#[test]
fn rope_function_resolves_rope_plan() {
    // A TensorRope-bearing body resolves the Rope recipe with the pinned
    // NORM consecutive-pair (pos=0, dim=64) and the row width 64.
    let mut types = TypeTable::new();
    let function = rope_function(&mut types, 0, 64);
    let validation = MirValidationContext::new(&types);
    let signature =
        transformer_shape_signature(&function, MirCollectionOp::TensorRope, &validation)
            .expect("rope shape signature resolves");
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("rope function facts resolve")
        .expect("rope function carries a recipe plan");
    let CollectionKernelPlan::Rope(plan) = &derived else {
        panic!("rope body must derive a rope plan, got {derived:?}");
    };
    assert_eq!(
        plan.pos,
        crate::kernel_plan::PlanDim::Literal(0),
        "position comes from the trailing const operand"
    );
    assert_eq!(
        plan.dim,
        crate::kernel_plan::PlanDim::Literal(64),
        "rotated width comes from the const operand"
    );
    assert_eq!(
        plan.width,
        crate::kernel_plan::PlanDim::Literal(64),
        "row width is the last-axis extent"
    );
    assert!(!plan.rotate_half, "TensorRope stays llama consecutive-pair");
    derived.validate().expect("the derived plan validates");
    let carried = CollectionKernelPlan::Rope(crate::kernel_plan::RopePlan {
        pos: crate::kernel_plan::PlanDim::Literal(0),
        dim: crate::kernel_plan::PlanDim::Literal(64),
        width: crate::kernel_plan::PlanDim::Literal(64),
        per_row: true,
        rows: crate::kernel_plan::PlanDim::Literal(2),
        rotate_half: false,
    });
    assert!(carried_plan_agrees(&carried, Some(&derived)));
}

/// A size-generic `RoPE` kernel: `t = rope(x, pos, dim, table)` over a launch-bound
/// `[T, N]` row shape, the launch-bound `[T, dim/2, 3]` table, and a scalar `pos`
/// operand (a decode step carries the token position).
fn runtime_rope_function(types: &mut TypeTable) -> MirFunction {
    let input = rank2_tensor_ty_mixed(types, [Err(0), Err(1)]);
    let table = batched_tensor_ty_mixed::<3>(types, [Err(0), Err(1), Ok(3)]);
    let scalar = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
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
                ty: table,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
            MirParam {
                local: MirLocalId(2),
                name: None,
                ty: scalar,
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
                ty: table,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: scalar,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: input,
                mutable: true,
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
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorRope),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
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

#[test]
fn runtime_rope_selects_the_same_plan_as_the_literal_form() {
    // The run-time form binds `pos`, the row width and the table extent at
    // launch, but selects the same recipe as the literal form: the pairing
    // mode, the per-row table law, and the rotated width's class line up.
    let mut types = TypeTable::new();
    let literal_function = rope_function(&mut types, 0, 64);
    let runtime_function = runtime_rope_function(&mut types);
    let validation = MirValidationContext::new(&types);
    let literal_signature =
        transformer_shape_signature(&literal_function, MirCollectionOp::TensorRope, &validation)
            .expect("literal rope signature resolves");
    let literal = kernel_plan_for_function(&literal_function, &literal_signature, &validation)
        .expect("literal rope facts resolve")
        .expect("literal rope carries a recipe plan");
    let runtime_signature =
        transformer_shape_signature(&runtime_function, MirCollectionOp::TensorRope, &validation)
            .expect("run-time rope signature resolves");
    let runtime = kernel_plan_for_function(&runtime_function, &runtime_signature, &validation)
        .expect("run-time rope facts resolve")
        .expect("run-time rope carries a recipe plan");
    let (CollectionKernelPlan::Rope(literal), CollectionKernelPlan::Rope(runtime)) =
        (&literal, &runtime)
    else {
        panic!("both rope bodies must derive a rope plan, got {literal:?} and {runtime:?}");
    };
    assert_eq!(
        literal.rotate_half, runtime.rotate_half,
        "pairing mode is not an extent fact"
    );
    assert_eq!(
        literal.per_row, runtime.per_row,
        "both forms build the per-row table law"
    );
    assert_eq!(
        literal.pos,
        crate::kernel_plan::PlanDim::Literal(0),
        "the literal form keeps its const position"
    );
    assert_eq!(
        runtime.pos,
        crate::kernel_plan::PlanDim::Runtime,
        "a scalar pos operand is bound at launch"
    );
    assert_eq!(
        runtime.dim,
        crate::kernel_plan::PlanDim::Runtime,
        "a scalar rotated width is bound at launch"
    );
    assert_eq!(
        runtime.width,
        crate::kernel_plan::PlanDim::Runtime,
        "a run-time row axis is bound at launch"
    );
    assert_eq!(
        runtime.rows,
        crate::kernel_plan::PlanDim::Runtime,
        "a run-time table row extent is bound at launch"
    );
    CollectionKernelPlan::Rope(runtime.clone())
        .validate()
        .expect("a launch-bound rope plan has no static extent floor");
}

#[test]
fn rope_half_function_resolves_rotate_half_plan() {
    let mut types = TypeTable::new();
    let function = rope_function_for_op(&mut types, 0, 64, MirCollectionOp::TensorRopeHalf);
    let validation = MirValidationContext::new(&types);
    let signature =
        transformer_shape_signature(&function, MirCollectionOp::TensorRopeHalf, &validation)
            .expect("rope_half shape signature resolves");
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("rope_half function facts resolve")
        .expect("rope_half function carries a recipe plan");
    let CollectionKernelPlan::Rope(plan) = &derived else {
        panic!("rope_half body must derive a rope plan, got {derived:?}");
    };
    assert!(
        plan.rotate_half,
        "TensorRopeHalf must select rotate_half pairing"
    );
    assert_eq!(plan.dim, crate::kernel_plan::PlanDim::Literal(64));
    assert_eq!(plan.width, crate::kernel_plan::PlanDim::Literal(64));
    derived.validate().expect("the derived plan validates");
}

#[test]
fn gather_function_resolves_gather_plan() {
    // A TensorGather-bearing body resolves the Gather recipe over the pinned
    // [960, 49152] table with 9 ids → [9, 49152]. The ids vector binds as
    // the signature's first extra input (binding 1) at the u32 index layout.
    let mut types = TypeTable::new();
    let function = gather_function(&mut types);
    let signature = gather_signature();
    let validation = MirValidationContext::new(&types);
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("gather function facts resolve")
        .expect("gather function carries a recipe plan");
    let CollectionKernelPlan::Gather(plan) = &derived else {
        panic!("gather body must derive a gather plan, got {derived:?}");
    };
    assert_eq!(
        plan.table_rows,
        crate::kernel_plan::PlanDim::Literal(960),
        "table rows V come from the operand dims"
    );
    assert_eq!(
        plan.table_cols,
        crate::kernel_plan::PlanDim::Literal(49_152),
        "table cols D come from the operand dims"
    );
    assert_eq!(
        plan.id_count,
        crate::kernel_plan::PlanDim::Literal(9),
        "id count T comes from the return-type dims"
    );
    derived.validate().expect("the derived plan validates");
    let carried = CollectionKernelPlan::Gather(crate::kernel_plan::GatherPlan {
        outer: 1,
        axis: 0,
        table_rows: crate::kernel_plan::PlanDim::Literal(960),
        table_cols: crate::kernel_plan::PlanDim::Literal(49_152),
        id_count: crate::kernel_plan::PlanDim::Literal(9),
    });
    assert!(carried_plan_agrees(&carried, Some(&derived)));
}

#[test]
fn gather_shape_signature_binds_the_ids_extra_input() {
    // The transformer-shaped signature seam binds the ids vector as the
    // first extra input (binding 1, u32, count 9) with the output at
    // binding 2 — the shape the plan resolution cross-checks and the
    // subchain emission signature preserves.
    let mut types = TypeTable::new();
    let function = gather_function(&mut types);
    let validation = MirValidationContext::new(&types);
    let signature =
        transformer_shape_signature(&function, MirCollectionOp::TensorGather, &validation)
            .expect("the gather seam resolves its transformer-shaped signature");
    assert_eq!(signature.input.element_count, 960 * 49_152);
    assert_eq!(signature.input.source_local, Some(MirLocalId(0)));
    assert_eq!(
        signature.extra_inputs.len(),
        1,
        "the ids bind as the extra input"
    );
    assert_eq!(signature.extra_inputs[0].element_count, 9);
    assert_eq!(signature.extra_inputs[0].binding, 1);
    assert_eq!(signature.extra_inputs[0].source_local, None);
    assert_eq!(signature.output.element_count, 9 * 49_152);
    assert_eq!(signature.output.binding, 2);
    // The plan pass resolves the seam signature exactly as it resolves the
    // whole-function signature — one source of recipe truth.
    let plan = CollectionKernelPlan::from_transformer_op(
        &signature,
        &function,
        &validation,
        MirCollectionOp::TensorGather,
    )
    .expect("the seam signature resolves the gather plan");
    assert!(matches!(plan, CollectionKernelPlan::Gather(_)));
}

#[test]
fn empty_static_gather_resolves_signature_and_plan() {
    for (rows, width, count) in [(4, 3, 0), (4, 0, 2), (0, 3, 0)] {
        let mut types = TypeTable::new();
        let mut function = gather_function(&mut types);
        let table = rank2_tensor_ty(&mut types, [rows, width]);
        let output = rank2_tensor_ty(&mut types, [count, width]);
        let ids_element = types.sized_numeric(Primitive::Int, NumericWidth::U32);
        let extent = types.intern_index(IndexExpr::Literal(count));
        let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
        let ids = MirType::semantic(types.intern(Type::Tensor(ids_element, shape)));
        function.params[0].ty = table;
        function.params[1].ty = ids;
        function.locals[0].ty = table;
        function.locals[1].ty = ids;
        function.locals[2].ty = output;
        function.return_ty = output;
        if let MirStatementKind::RuntimeCall { call, .. } =
            &mut function.blocks[0].statements[0].kind
        {
            call.return_ty = output;
        }
        let validation = MirValidationContext::new(&types);
        let signature =
            transformer_shape_signature(&function, MirCollectionOp::TensorGather, &validation)
                .expect("empty gather signature");
        let plan = CollectionKernelPlan::from_transformer_op(
            &signature,
            &function,
            &validation,
            MirCollectionOp::TensorGather,
        )
        .expect("empty gather plan");
        plan.validate().expect("empty gather plan validates");
        assert_eq!(signature.output.element_count, 0);
    }
}

#[test]
fn gather_runtime_extents_append_axis_resources() {
    use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;

    let mut types = TypeTable::new();
    let mut function = gather_function(&mut types);
    let table = rank2_tensor_ty_mixed(&mut types, [Err(0), Err(1)]);
    let output = rank2_tensor_ty_mixed(&mut types, [Err(2), Err(1)]);
    let ids_element = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let ids_extent = types.intern_index(IndexExpr::Runtime(
        radix_types::RuntimeExtentId::ScalarParameter { parameter: 2 },
    ));
    let ids_shape = types.intern_index(IndexExpr::Tuple(vec![ids_extent]));
    let ids = MirType::semantic(types.intern(Type::Tensor(ids_element, ids_shape)));
    function.params[0].ty = table;
    function.params[1].ty = ids;
    function.locals[0].ty = table;
    function.locals[1].ty = ids;
    function.locals[2].ty = output;
    function.params.push(MirParam {
        local: MirLocalId(2),
        name: None,
        ty: output,
        mode: MirParamMode::MutRef,
        span: test_span(),
    });
    let index_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    function.params.push(MirParam {
        local: MirLocalId(3),
        name: None,
        ty: index_ty,
        mode: MirParamMode::Owned,
        span: test_span(),
    });
    function.locals.push(MirLocal {
        id: MirLocalId(3),
        name: None,
        ty: index_ty,
        mutable: false,
        span: test_span(),
    });
    function.return_ty = MirType::semantic(types.primitive(Primitive::Void));
    function.blocks[0].terminator.kind = MirTerminatorKind::Return(None);
    if let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind {
        call.return_ty = output;
    }

    let mut validation = MirValidationContext::new(&types);
    for ty in [table, ids, output] {
        let view = match validation
            .layouts
            .layout_for_type(ty)
            .map(|layout| layout.kind)
        {
            Ok(radix_mir::MirLayoutKind::DeviceView(view)) => view,
            other => panic!("tensor fixture must resolve as a device view: {other:?}"),
        };
        let mut device_view = radix_mir::MirDeviceViewLayout::device_handle_row_major(
            radix_mir::MirScalarLayout::F32,
            view.rank,
        );
        device_view.element = view.element;
        validation.layouts.set_type_layout(
            ty.semantic_id(),
            radix_mir::MirLayoutKind::DeviceView(device_view),
        );
    }
    let recipe_signature =
        transformer_shape_signature(&function, MirCollectionOp::TensorGather, &validation)
            .expect("run-time gather transformer signature resolves");
    assert_eq!(
        recipe_signature.input.element_count,
        RUNTIME_SHAPED_ELEMENT_COUNT
    );
    assert_eq!(
        recipe_signature.output.element_count,
        RUNTIME_SHAPED_ELEMENT_COUNT
    );
    assert_eq!(
        recipe_signature.extra_inputs[0].element_count,
        RUNTIME_SHAPED_ELEMENT_COUNT
    );
    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect("run-time gather signature resolves with its axis extents");
    assert_eq!(signature.input.element_count, RUNTIME_SHAPED_ELEMENT_COUNT);
    assert_eq!(signature.output.element_count, RUNTIME_SHAPED_ELEMENT_COUNT);
    let ids_input = signature
        .extra_inputs
        .iter()
        .find(|resource| resource.source_local == Some(MirLocalId(1)))
        .expect("the ids tensor remains bound as the second storage input");
    assert_eq!(ids_input.element_count, RUNTIME_SHAPED_ELEMENT_COUNT);
    assert_eq!(ids_input.binding, 1);

    let extents: Vec<_> = signature
        .resources()
        .filter_map(|resource| match resource.kind {
            MirKernelResourceKind::TensorAxisExtent {
                tensor_binding,
                axis,
            } => Some((resource.binding, tensor_binding, axis)),
            _ => None,
        })
        .collect();
    assert_eq!(extents, vec![(3, 0, 0), (4, 0, 1), (5, 1, 0)]);
}

#[test]
fn causal_masked_softmax_function_resolves_causal_masked_softmax_plan() {
    // A TensorCausalMaskedSoftmax-bearing body resolves the
    // CausalMaskedSoftmax recipe over the pinned [9, 9] causal score matrix.
    let mut types = TypeTable::new();
    let function = causal_masked_softmax_function(&mut types);
    let signature = transformer_signature(9 * 9, 9 * 9);
    let validation = MirValidationContext::new(&types);
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("causal masked-softmax function facts resolve")
        .expect("causal masked-softmax function carries a recipe plan");
    let CollectionKernelPlan::CausalMaskedSoftmax(plan) = &derived else {
        panic!(
            "causal masked-softmax body must derive a causal masked-softmax plan, got {derived:?}"
        );
    };
    assert_eq!(plan.rows, 9, "the row (query) extent");
    assert_eq!(plan.cols, 9, "the column (key) extent");
    derived.validate().expect("the derived plan validates");
    let carried =
        CollectionKernelPlan::CausalMaskedSoftmax(crate::kernel_plan::CausalMaskedSoftmaxPlan {
            dims: crate::kernel_plan::RowOpDims::Literal { rows: 9, width: 9 },
            rows: 9,
            cols: 9,
        });
    assert!(carried_plan_agrees(&carried, Some(&derived)));
}

#[test]
fn inference_recipe_kinds_are_typed() {
    assert_eq!(
        RecipeKind::from_plan(&CollectionKernelPlan::Gather(
            crate::kernel_plan::GatherPlan {
                outer: 1,
                axis: 0,
                table_rows: crate::kernel_plan::PlanDim::Literal(960),
                table_cols: crate::kernel_plan::PlanDim::Literal(49_152),
                id_count: crate::kernel_plan::PlanDim::Literal(9),
            }
        )),
        RecipeKind::Gather
    );
    assert_eq!(
        RecipeKind::from_plan(&CollectionKernelPlan::RmsNormalization(
            crate::kernel_plan::RmsNormalizationPlan {
                dims: crate::kernel_plan::RowOpDims::Literal {
                    rows: 1,
                    width: 960,
                },
                axis: 1,
                epsilon: PlanEpsilon::F32((1e-5_f32).to_bits()),
                width: 960,
            }
        )),
        RecipeKind::RmsNormalization
    );
    assert_eq!(
        RecipeKind::from_plan(&CollectionKernelPlan::Rope(crate::kernel_plan::RopePlan {
            pos: crate::kernel_plan::PlanDim::Literal(0),
            dim: crate::kernel_plan::PlanDim::Literal(64),
            width: crate::kernel_plan::PlanDim::Literal(64),
            per_row: false,
            rows: crate::kernel_plan::PlanDim::Literal(0),
            rotate_half: false,
        })),
        RecipeKind::Rope
    );
    assert_eq!(
        RecipeKind::from_plan(&CollectionKernelPlan::CausalMaskedSoftmax(
            crate::kernel_plan::CausalMaskedSoftmaxPlan {
                dims: crate::kernel_plan::RowOpDims::Literal { rows: 9, width: 9 },
                rows: 9,
                cols: 9
            }
        )),
        RecipeKind::CausalMaskedSoftmax
    );
}

#[test]
fn const_violating_inference_ops_fail_closed() {
    // GI3-1 fail-closed: a non-last RMSNorm axis, an odd RoPE dim, and a
    // gather whose return width disagrees with the table stay closed with
    // the typed plan diagnostic — the plan never infers facts (A3).
    let mut types = TypeTable::new();
    let mut bad_axis = rms_norm_function(&mut types);
    // Rewrite the axis const (args[1]) to 0 (not the last axis).
    if let MirStatementKind::RuntimeCall { call, .. } = &mut bad_axis.blocks[0].statements[0].kind {
        call.args[1] = MirOperand::Constant(MirConstant::Int(0));
    }
    let validation = MirValidationContext::new(&types);
    let error = kernel_plan_for_function(
        &bad_axis,
        &transformer_signature(2 * 960, 2 * 960),
        &validation,
    )
    .expect_err("a non-last RMSNorm axis must fail closed");
    assert!(
        error.message.contains("TensorRmsNorm"),
        "the diagnostic names the op: {error}"
    );

    let mut types = TypeTable::new();
    let odd_rope = rope_function(&mut types, 0, 63);
    let validation = MirValidationContext::new(&types);
    let error = kernel_plan_for_function(
        &odd_rope,
        &transformer_signature(2 * 64, 2 * 64),
        &validation,
    )
    .expect_err("an odd RoPE dim must fail closed");
    assert!(
        error.message.contains("TensorRope"),
        "the diagnostic names the op: {error}"
    );

    // A non-admitted collection op (TensorSlice — no recipe, not elementwise)
    // still fails closed with the typed diagnostic.
    let mut types = TypeTable::new();
    let slice = rank2_const_op_function(
        &mut types,
        [4, 4],
        MirCollectionOp::TensorSlice,
        vec![MirConstant::Int(0)],
    );
    let validation = MirValidationContext::new(&types);
    let error = kernel_plan_for_function(&slice, &transformer_signature(16, 16), &validation)
        .expect_err("a non-admitted collection op must fail closed");
    assert!(
        error.message.contains("TensorSlice"),
        "the diagnostic names the op: {error}"
    );
}

/// The `SiLU` composition fixture: `y = x·sigmoid(x)` with
/// `sigmoid(x) = 1/(1+exp(−x))` expressed as the admitted elementwise
/// surface (`TensorNeg` for `−x`, `TensorDiv` for `1/(1+e)`, `TensorMul` for
/// `x·d`) plus the S6-P1 `MirUnOp::Exp` tensor unary — the composition
/// GI3-1 verifies in place of a dedicated activation recipe.
fn silu_composition_function(types: &mut TypeTable) -> MirFunction {
    let r1 = tensor_ty(types, 4);
    let exp = MirValue {
        id: MirValueId(0),
        kind: MirValueKind::Unary {
            op: MirUnOp::Exp,
            operand: MirOperand::Place(MirPlace::local(MirLocalId(1))),
        },
        ty: r1,
        span: test_span(),
    };
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: r1,
            mode: MirParamMode::Owned,
            span: test_span(),
        }],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: r1,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: r1,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: r1,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: r1,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(4),
                name: None,
                ty: r1,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(5),
                name: None,
                ty: r1,
                mutable: false,
                span: test_span(),
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                // n = -x
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorNeg),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            return_ty: r1,
                        },
                    },
                    span: test_span(),
                },
                // e = exp(n) — the S6-P1 tensor unary
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(2)),
                        value: exp,
                    },
                    span: test_span(),
                },
                // a = 1 + e
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
                            args: vec![
                                MirOperand::Constant(MirConstant::Float(1.0)),
                                MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            ],
                            return_ty: r1,
                        },
                    },
                    span: test_span(),
                },
                // d = 1 / a
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(4))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorDiv),
                            args: vec![
                                MirOperand::Constant(MirConstant::Float(1.0)),
                                MirOperand::Place(MirPlace::local(MirLocalId(3))),
                            ],
                            return_ty: r1,
                        },
                    },
                    span: test_span(),
                },
                // y = x * d
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(5))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMul),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Place(MirPlace::local(MirLocalId(4))),
                            ],
                            return_ty: r1,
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
        return_ty: r1,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

#[test]
fn silu_composition_is_elementwise_on_the_admitted_surface() {
    // SiLU(x) = x·sigmoid(x) = x/(1+exp(−x)) is expressible on the admitted
    // elementwise surface (TensorNeg/TensorAdd/TensorDiv/TensorMul) plus the
    // S6-P1 `MirUnOp::Exp` tensor unary — the composition needs NO dedicated
    // activation recipe, so the whole body stays an elementwise kernel
    // (kernel_plan_for_function returns the no-recipe `None`, never a
    // fail-closed diagnostic and never a silent recipe).
    assert!(
        crate::device_program_plans::is_admitted_tensor_unary(MirUnOp::Exp),
        "the S6-P1 Exp unary is admitted on the tensor elementwise surface"
    );
    let mut types = TypeTable::new();
    let function = silu_composition_function(&mut types);
    let signature = transformer_signature(4, 4);
    let validation = MirValidationContext::new(&types);
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("the SiLU composition facts resolve without a fail-closed diagnostic");
    assert_eq!(
        derived, None,
        "the SiLU composition is elementwise (no recipe), so the plan is the no-recipe fallback"
    );
    // The complete collection-op set of the composition is elementwise —
    // the closed-set predicate admits every member.
    for op in radix_mir::collection_ops::collection_ops_for_function(&function) {
        assert!(
            is_elementwise_collection_op(op),
            "the SiLU composition op {op:?} must be elementwise-admitted"
        );
    }
}

// -----------------------------------------------------------------------
// DDCP1-U3: per-output bounds/index domains (contract §Per-output bounds).
// -----------------------------------------------------------------------

/// A kernel writing two outputs of different extents (4 and 2 elements)
/// under one dispatch sized for 4 lanes.
fn dual_output_kernel_program() -> DeviceProgram {
    let mut types = TypeTable::new();
    let element_ty = f32_ty(&mut types);
    let first = identity(1, "out.a", BufferRole::Output);
    let second = identity(2, "out.b", BufferRole::Output);
    let kernel = KernelUnit {
        function: MirFunctionId(0),
        entry: "dual_output".to_owned(),
        library_operation: crate::device_plan_compiler::LibraryOperation::Generated,
        plan: CollectionKernelPlan::Elementwise,
        resources: vec![
            resource(
                first,
                version(1, element_ty, 4),
                1,
                MirKernelResourceAccess::Write,
            ),
            resource(
                second,
                version(1, element_ty, 2),
                2,
                MirKernelResourceAccess::Write,
            ),
        ],
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 4, y: 1, z: 1 },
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
        results: Vec::new(),
    }
}

#[test]
fn per_output_domains_derived_per_output() {
    // Contract §Per-output bounds rule 1: every output has its OWN
    // bounds/index domain — heterogeneous outputs are not collapsed into a
    // single shared extent.
    let program = dual_output_kernel_program();
    let domains = per_output_domains(&program.kernels[0]);
    assert_eq!(domains.len(), 2, "one derived domain per output slot");
    assert_eq!(domains[0].element_count, 4);
    assert_eq!(domains[1].element_count, 2);
    assert_ne!(
        domains[0].element_count, domains[1].element_count,
        "heterogeneous outputs keep distinct per-output extents"
    );
}

#[test]
fn launch_descriptor_carries_per_output_domains() {
    // The launch descriptor exposes each output's own domain so hosts
    // dispatch per output (rule 2/3: no guessed shared extent).
    let program = dual_output_kernel_program();
    let descriptors = launch_descriptors(&program);
    assert_eq!(descriptors[0].output_domains.len(), 2);
    assert_eq!(descriptors[0].output_domains[0].element_count, 4);
    assert_eq!(descriptors[0].output_domains[1].element_count, 2);
}

#[test]
fn valid_program_with_covered_outputs_validates() {
    // A shared dispatch covering every output's own domain is legal.
    let program = elementwise_device_program();
    validate_per_output_domains(&program)
        .expect("an output covered by the dispatched lanes validates");
}

#[test]
fn layer_norm_output_coverage_uses_flat_dispatch_lanes() {
    let mut program = dual_output_kernel_program();
    let kernel = &mut program.kernels[0];
    kernel.plan =
        CollectionKernelPlan::LayerNormalization(crate::kernel_plan::LayerNormalizationPlan {
            dims: crate::kernel_plan::RowOpDims::Literal {
                rows: 1,
                width: 512,
            },
            axis: 1,
            epsilon: PlanEpsilon::F32(1e-5_f32.to_bits()),
        });
    for output in &mut kernel.resources {
        output.version.element_count = 512;
    }
    kernel.launch = KernelLaunchPlan {
        workgroup: MirWorkgroupSize { x: 32, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 32, y: 1, z: 1 },
        workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
    };

    assert!(matches!(
        validate_per_output_domains(&program),
        Err(DeviceProgramError::OutputExtentUnderfilled {
            kernel: 0,
            group: 0,
            binding: 1,
            element_count: 512,
            dispatched: 32,
        })
    ));
}

#[test]
fn underfilled_output_fails_closed() {
    // Contract §Per-output bounds rules 2/3: no shared dispatch extent may
    // under-fill an output — an output larger than the dispatched lanes
    // fails closed.
    let mut program = dual_output_kernel_program();
    program.kernels[0].launch = KernelLaunchPlan {
        workgroup: MirWorkgroupSize { x: 2, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
    };
    assert!(matches!(
        validate_per_output_domains(&program),
        Err(DeviceProgramError::OutputExtentUnderfilled {
            kernel: 0,
            group: 0,
            binding: 1,
            element_count: 4,
            dispatched: 2,
        })
    ));
}

fn quantized_matmul_function(types: &mut TypeTable) -> MirFunction {
    let left = rank2_tensor_ty(types, [8, 16]);
    let right = rank2_tensor_ty(types, [16, 16]);
    let out = rank2_tensor_ty(types, [8, 16]);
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
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorQuantizedMatMul),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Constant(MirConstant::Int(12)),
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

#[test]
fn kernel_plan_for_function_derives_q4k_quantized_matmul_plan() {
    let mut types = TypeTable::new();
    let function = quantized_matmul_function(&mut types);
    let shapes = MatMulShapes {
        m: 8,
        k: 16,
        n: 16,
        left_layout: radix_mir::MirScalarLayout::F32,
        right_layout: radix_mir::MirScalarLayout::F32,
    };
    let signature = matmul_signature(shapes, 2, 1);
    let validation = MirValidationContext::new(&types);
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("Q4_K function facts resolve")
        .expect("Q4_K function carries a packed recipe plan");
    let CollectionKernelPlan::QuantizedMatMul(plan) = &derived else {
        panic!("Q4_K fixture must resolve QuantizedMatMul, got {derived:?}");
    };
    assert_eq!(plan.layout, radix_mir::abi::PackedStorageLayout::Q4_K);
    assert_eq!((plan.m, plan.k, plan.n), (8, 16, 16));
}

#[test]
fn executor_plan_exposes_packed_region_and_decode_gemv_facts() {
    let mut types = TypeTable::new();
    let ty = f32_ty(&mut types);
    let plan = CollectionKernelPlan::QuantizedMatMul(crate::kernel_plan::QuantizedMatMulPlan {
        m: 1,
        k: 32,
        n: 32,
        layout: radix_mir::abi::PackedStorageLayout::Q8_0,
        tile: 8,
        workgroup_x: 8,
        workgroup_y: 8,
    });
    let kernel = KernelUnit {
        function: MirFunctionId(0),
        entry: "qmm".to_owned(),
        library_operation: crate::device_plan_compiler::LibraryOperation::Generated,
        plan,
        resources: vec![
            resource(
                identity(1, "left", BufferRole::InOut),
                version(1, ty, 32),
                0,
                MirKernelResourceAccess::Read,
            ),
            resource(
                identity(2, "weights", BufferRole::Input),
                version(1, ty, 32 * 32),
                1,
                MirKernelResourceAccess::Read,
            ),
            resource(
                identity(3, "out", BufferRole::Output),
                version(1, ty, 32),
                2,
                MirKernelResourceAccess::Write,
            ),
        ],
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 8, y: 8, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        },
    };
    let program = DeviceProgram {
        loop_launches: Default::default(),
        kernels: vec![kernel],
        launches: vec![LaunchUnit {
            id: LaunchId(1),
            kernel_index: 0,
        }],
        lifetime: DeviceProgramLifetime::SingleRun,
        results: Vec::new(),
    };
    let extension = executor_plan_extension(&program);
    extension
        .validate_for_kernel_count(1)
        .expect("packed executor-plan section is well-formed");
    let selection = &extension.selections[0];
    // CTO f083c057: batched is the decode numeric baseline, so the M=1
    // kernel selects the GEMM entry and reports decode_gemv=0 until PB-3
    // re-enables selection with a numeric-identity proof.
    assert_eq!(
        selection.library_entry.as_deref(),
        Some(QUANTIZED_GEMM_ENTRY)
    );
    let packed_bytes = radix_mir::abi::PackedStorageLayout::Q8_0
        .packed_bytes_for_elements(32 * 32)
        .expect("Q8_0 32x32 packs");
    assert_eq!(selection.binds.len(), 3);
    assert_eq!(selection.binds[0].dims, vec![1, 32]);
    assert_eq!(selection.binds[0].strides, vec![32, 1]);
    assert_eq!(selection.binds[1].dims, vec![packed_bytes]);
    assert_eq!(selection.binds[1].strides, vec![1]);
    assert_eq!(selection.binds[2].dims, vec![1, 32]);
    assert_eq!(selection.binds[2].strides, vec![32, 1]);
    assert_eq!(
        selection.offsets,
        vec![
            OffsetBinding {
                name: "buffer0".to_owned(),
                offset_elements: 0,
                strides: vec![32, 1],
            },
            OffsetBinding {
                name: "buffer1".to_owned(),
                offset_elements: 0,
                strides: vec![1],
            },
            OffsetBinding {
                name: "buffer2".to_owned(),
                offset_elements: 0,
                strides: vec![32, 1],
            },
        ]
    );
    assert_eq!(
        selection
            .uniforms
            .iter()
            .find(|uniform| uniform.name == DECODE_GEMV_UNIFORM)
            .map(|uniform| uniform.bits),
        Some(0)
    );
    assert_eq!(
        selection
            .uniforms
            .iter()
            .find(|uniform| uniform.name == PACKED_LAYOUT_GGML_TYPE_ID_UNIFORM)
            .map(|uniform| uniform.bits),
        Some(8)
    );
    assert_eq!(
        selection
            .uniforms
            .iter()
            .find(|uniform| uniform.name == PACKED_BYTES_UNIFORM)
            .map(|uniform| uniform.bits),
        Some(u32::try_from(packed_bytes).expect("packed bytes fit u32"))
    );
    assert_eq!(
        selection.backend_requirements[0].feature,
        QUANTIZED_GEMM_ENTRY
    );
}

#[test]
fn static_executor_plan_remains_v1() {
    let program = elementwise_device_program();
    let extension = executor_plan_extension(&program);
    assert_eq!(extension.abi_version, EXECUTOR_PLAN_BIND_ABI_VERSION);
    extension
        .validate_for_kernel_count(program.kernels.len())
        .expect("legacy static executor plan remains valid");
    let selection = &extension.selections[0];
    assert_eq!(selection.binds.len(), 2);
    for bind in &selection.binds {
        assert_eq!(bind.dims, vec![4]);
        assert_eq!(bind.strides, vec![1]);
        assert_eq!(bind.offset_elements, 0);
    }
    assert_eq!(
        selection.offsets,
        vec![
            OffsetBinding {
                name: "buffer0".to_owned(),
                offset_elements: 0,
                strides: vec![1],
            },
            OffsetBinding {
                name: "buffer1".to_owned(),
                offset_elements: 0,
                strides: vec![1],
            },
        ]
    );
}

fn v2_facts_for_elementwise() -> ExecutorPlanV2Facts {
    let program = elementwise_device_program();
    let input = &program.kernels[0].resources[0].buffer;
    ExecutorPlanV2Facts {
        allocations: vec![AllocationFact {
            buffer: input.clone(),
            dtype: UniformType::F32,
            capacity_bytes: 64,
            lifetime: BufferLifetime::PerProgram,
            initialization: InitializationPolicy::HostProvided,
        }],
        views: vec![
            ViewFact {
                allocation: input.id,
                logical_dims: vec![4],
                strides: vec![1],
                static_base: 0,
                maximum_span: 16,
            },
            // A second view proves that capacity and view extent are separate
            // facts and that two views may share one allocation identity.
            ViewFact {
                allocation: input.id,
                logical_dims: vec![2],
                strides: vec![1],
                static_base: 4,
                maximum_span: 8,
            },
        ],
        launch_bindings: vec![LaunchBinding::new(
            0,
            input.id,
            Binding {
                group: 0,
                binding: 0,
            },
            0,
            16,
            ExecutorPlanSource::runtime(RuntimeSource::Position),
        )],
    }
}

#[test]
fn runtime_bindings_emit_v2_with_typed_sources_and_views() {
    let program = elementwise_device_program();
    let facts = v2_facts_for_elementwise();
    let extension = executor_plan_extension_v2(&program, facts)
        .expect("typed allocation/view facts should produce a v2 plan");

    assert_eq!(
        extension.abi_version,
        EXECUTOR_PLAN_RUNTIME_BIND_ABI_VERSION
    );
    assert_eq!(extension.allocations[0].buffer.id, BufferId(1));
    assert_eq!(extension.allocations[0].capacity_bytes, 64);
    assert_eq!(extension.views.len(), 2);
    assert_eq!(extension.views[1].static_base, 4);
    assert_eq!(extension.views[1].maximum_span, 8);
    assert_eq!(extension.launch_bindings[0].handle, BufferId(1));
    assert_eq!(extension.launch_bindings[0].binding.binding, 0);
    assert_eq!(
        extension.launch_bindings[0].runtime_source,
        ExecutorPlanSource::Runtime(RuntimeSource::Position)
    );
    extension
        .validate_for_kernel_count(program.kernels.len())
        .expect("v2 plan remains valid after production");
}

#[test]
fn overflowing_view_span_fails_before_v2_emission() {
    let program = elementwise_device_program();
    let mut facts = v2_facts_for_elementwise();
    facts.views[0] = ViewFact {
        allocation: BufferId(1),
        logical_dims: vec![u64::MAX],
        strides: vec![2],
        static_base: 0,
        maximum_span: u64::MAX,
    };
    let error = executor_plan_extension_v2(&program, facts)
        .expect_err("overflowing logical span must be rejected before emission");
    assert!(
        error.to_string().contains("overflows"),
        "expected an overflow diagnostic, got {error}"
    );
}

#[test]
fn overflowing_launch_span_fails_before_v2_emission() {
    let program = elementwise_device_program();
    let mut facts = v2_facts_for_elementwise();
    facts.launch_bindings[0].byte_offset = u64::MAX - 1;
    facts.launch_bindings[0].view_span = 2;
    let error = executor_plan_extension_v2(&program, facts)
        .expect_err("overflowing launch span must be rejected before emission");
    assert!(
        error.to_string().contains("overflows"),
        "expected an overflow diagnostic, got {error}"
    );
}

#[test]
fn untagged_static_sources_do_not_claim_v2_runtime_bindings() {
    let program = elementwise_device_program();
    let mut facts = v2_facts_for_elementwise();
    facts.launch_bindings[0].runtime_source = ExecutorPlanSource::constant(UniformType::U32, 7);
    let error = executor_plan_extension_v2(&program, facts)
        .expect_err("a static-only binding set must stay on the v1 producer");
    assert_eq!(error, ExecutorPlanV2Error::MissingRuntimeSource);
}

fn speculative_verification_admission() -> VerificationBlockAdmission {
    VerificationBlockAdmission {
        abi_version: EXECUTOR_PLAN_VERIFICATION_ABI_VERSION,
        prefix_before: 12,
        query_rows: 3,
        candidate_ids: vec![7, 8, 9],
        committed_generation: Some(4),
        transaction_id: Some(19),
        plan: VerificationPlanShape {
            model_shape: vec![4096, 32],
            vocab: 32_000,
            logits_layout: VerificationLogitsLayout::RowMajor,
        },
    }
}

fn speculative_verification_result() -> VerificationBlockResult {
    VerificationBlockResult {
        transaction_id: Some(19),
        committed_generation: Some(4),
        logits_shape: vec![3, 32_000],
        logits_layout: VerificationLogitsLayout::RowMajor,
        accepted_length: 2,
    }
}

#[test]
fn speculative_verification_admits_explicit_block_and_result() {
    let admission = speculative_verification_admission()
        .admit()
        .expect("nonzero prefix and explicit candidate count admit");
    let result = admission
        .admit_result(speculative_verification_result())
        .expect("matching generation, transaction, shape, and r admit");
    assert_eq!(result.accepted_length, 2);
    assert_eq!(admission.static_plan_identity().digest().len(), 71);
}

#[test]
fn speculative_verification_rejects_missing_generation() {
    let mut admission = speculative_verification_admission();
    admission.committed_generation = None;
    assert_eq!(
        admission.admit().expect_err("generation is required"),
        VerificationAdmissionError::MissingGeneration
    );
}

#[test]
fn speculative_verification_rejects_zero_k_and_fresh_prefill() {
    let mut admission = speculative_verification_admission();
    admission.query_rows = 0;
    assert_eq!(
        admission.admit().expect_err("k=0 is not a block"),
        VerificationAdmissionError::InvalidQueryRows
    );

    let mut fresh = speculative_verification_admission();
    fresh.prefix_before = 0;
    assert_eq!(
        fresh
            .admit()
            .expect_err("fresh prefill must not masquerade as verification"),
        VerificationAdmissionError::FreshPrefillMasquerade
    );
}

#[test]
fn speculative_verification_rejects_k_inferred_from_candidate_sequence() {
    let mut admission = speculative_verification_admission();
    admission.query_rows = 2;
    assert_eq!(
        admission
            .admit()
            .expect_err("the explicit k must match candidate rows"),
        VerificationAdmissionError::CandidateCountMismatch {
            declared: 2,
            actual: 3,
        }
    );
}

#[test]
fn speculative_verification_rejects_invalid_accepted_lengths() {
    let admission = speculative_verification_admission();
    for accepted_length in [-1, 4] {
        let mut result = speculative_verification_result();
        result.accepted_length = accepted_length;
        assert!(matches!(
            admission.admit_result(result),
            Err(VerificationAdmissionError::InvalidAcceptedLength { .. })
        ));
    }
}

#[test]
fn speculative_verification_rejects_shape_and_layout_skew() {
    let admission = speculative_verification_admission();
    let mut shape_skew = speculative_verification_result();
    shape_skew.logits_shape = vec![2, 32_000];
    assert!(matches!(
        admission.admit_result(shape_skew),
        Err(VerificationAdmissionError::LogitsShapeSkew { .. })
    ));

    let mut layout_skew = speculative_verification_result();
    layout_skew.logits_layout = VerificationLogitsLayout::ColumnMajor;
    assert!(matches!(
        admission.admit_result(layout_skew),
        Err(VerificationAdmissionError::LogitsLayoutSkew { .. })
    ));
}

#[test]
fn speculative_verification_rejects_stale_generation_and_row_mismatch() {
    let admission = speculative_verification_admission();
    let mut stale = speculative_verification_result();
    stale.committed_generation = Some(3);
    assert!(matches!(
        admission.admit_result(stale),
        Err(VerificationAdmissionError::StaleGeneration { .. })
    ));

    let mut row_mismatch = speculative_verification_result();
    row_mismatch.logits_shape = vec![4, 32_000];
    assert!(matches!(
        admission.admit_result(row_mismatch),
        Err(VerificationAdmissionError::LogitsShapeSkew { .. })
    ));
}

#[test]
fn speculative_verification_static_identity_excludes_live_invocation_facts() {
    let admission = speculative_verification_admission();
    let base = admission.static_plan_identity();
    let mut different_invocation = admission.clone();
    different_invocation.prefix_before = 99;
    different_invocation.query_rows = 1;
    different_invocation.candidate_ids = vec![11];
    different_invocation.committed_generation = Some(88);
    different_invocation.transaction_id = Some(77);
    assert_eq!(base, different_invocation.static_plan_identity());

    let mut different_shape = admission;
    different_shape.plan.vocab += 1;
    assert_ne!(base, different_shape.static_plan_identity());
}

#[test]
fn speculative_verification_version_skew_fails_closed() {
    assert!(
        admit_executor_plan_verification_version(EXECUTOR_PLAN_VERIFICATION_ABI_VERSION).is_ok()
    );
    assert!(matches!(
        admit_executor_plan_verification_version(EXECUTOR_PLAN_VERIFICATION_ABI_VERSION - 1),
        Err(VerificationAdmissionError::UnsupportedVersion { .. })
    ));
}

// -----------------------------------------------------------------------
// Declared distributed sum (SFR-5: `summa ex … filum …` plan entry).
// -----------------------------------------------------------------------
