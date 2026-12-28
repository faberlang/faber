//! Target-aware 1D lane workgroup sizing (`LANE_WORKGROUP` vs
//! `GPU_LANE_WORKGROUP`), budget fallback, reduction-stage extent agreement, and
//! plan validator acceptance/rejection.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "test fixtures over small shapes"
)]

#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::mir_kernel::{Body, Types, int, mir, temp};
use radix_kir::{Determinism, KernelTier, Launch, ScalarType, Size, Target};
use radix_kir_lower::kernel_plan::{
    CollectionKernelPlan, OobPaddingPolicy, PermutePlan, PlanValidationError, ReduceOp,
    ReductionPlan, SharedMemoryLayout,
};
use radix_kir_lower::lane::{
    GPU_LANE_WORKGROUP, LANE_WORKGROUP, LaneKernel, lane_workgroup_for_target, lower_lane_kernel,
    lower_tensor_kernel,
};
use radix_kir_oracle::{Buffer, Memory, run};
use radix_lexer::Span;
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirCollectionOp, MirFunction, MirFunctionId, MirInterner,
    MirIntrinsic, MirKernelBuiltin, MirKernelBuiltinInput, MirKernelDispatchSize,
    MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole,
    MirKernelSignature, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace,
    MirPlaceBase, MirProjection, MirRuntimeCall, MirStatement, MirStatementKind, MirTemp,
    MirTempId, MirTensorPermute, MirTerminator, MirTerminatorKind, MirValidationContext, MirValue,
    MirValueId, MirValueKind, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeId, TypeTable};

fn storage_resource(
    binding: u32,
    role: MirKernelResourceRole,
    access: MirKernelResourceAccess,
    element_count: u64,
    source_local: u32,
    element_ty: TypeId,
) -> MirKernelResource {
    MirKernelResource {
        group: 0,
        binding,
        role,
        kind: MirKernelResourceKind::StorageBuffer,
        access,
        element_count,
        element_ty: mir(element_ty),
        source_local: Some(MirLocalId(source_local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    }
}

fn param(local: u32, ty: TypeId) -> MirParam {
    MirParam {
        local: MirLocalId(local),
        name: None,
        ty: mir(ty),
        mode: MirParamMode::Owned,
        span: Span::default(),
    }
}

fn tensor_type(table: &mut TypeTable, elem: TypeId, dims: &[u64]) -> TypeId {
    let ids: Vec<_> = dims
        .iter()
        .map(|d| table.intern_index(IndexExpr::Literal(*d)))
        .collect();
    let shape = if let [only] = ids.as_slice() {
        *only
    } else {
        table.intern_index(IndexExpr::Tuple(ids))
    };
    table.tensor_with_shape(elem, shape)
}

fn i64_bytes(values: &[i64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_i64s(bytes: &[u8]) -> Vec<i64> {
    bytes
        .chunks_exact(8)
        .map(|chunk| i64::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

/// Build a 1D `thread lane` kernel computing `if lane < count { out[lane] = in[lane] + 7 }`.
fn lane_add_fixture(count: u64) -> (MirFunction, MirKernelSignature, Types) {
    let mut types = Types::new();
    let int_ty = types.int();
    let bool_ty = types.table.primitive(Primitive::Bool);
    let tensor_ty = tensor_type(&mut types.table, int_ty, &[count]);

    let lane_op = MirOperand::Place(MirPlace::local(MirLocalId(2)));
    let mut entry = Body::new();
    let in_bounds = entry.temp(bool_ty);
    entry.binary(
        MirPlace::temp(MirTempId(in_bounds)),
        bool_ty,
        MirBinOp::Lt,
        lane_op.clone(),
        int(count as i64),
    );
    let entry_stmts = std::mem::take(&mut entry.statements);

    let loaded = entry.temp(int_ty);
    entry.copy(
        MirPlace::temp(MirTempId(loaded)),
        int_ty,
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(0)),
            projections: vec![MirProjection::Index(lane_op.clone())],
        }),
    );
    let added = entry.temp(int_ty);
    entry.binary(
        MirPlace::temp(MirTempId(added)),
        int_ty,
        MirBinOp::Add,
        temp(loaded),
        int(7),
    );
    entry.copy(
        MirPlace {
            base: MirPlaceBase::Local(MirLocalId(1)),
            projections: vec![MirProjection::Index(lane_op)],
        },
        int_ty,
        temp(added),
    );

    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, tensor_ty), param(1, tensor_ty), param(2, int_ty)],
        locals: entry.locals,
        temps: entry.temps,
        return_ty: mir(types.table.primitive(Primitive::Void)),
        error_ty: None,
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: entry_stmts,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: temp(in_bounds),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: entry.statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            },
        ],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };

    let signature = MirKernelSignature {
        function: function.id,
        input: storage_resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            count,
            0,
            int_ty,
        ),
        extra_inputs: Vec::new(),
        output: storage_resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            count,
            1,
            int_ty,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: vec![MirKernelBuiltinInput {
            local: MirLocalId(2),
            source_name: None,
            builtin: MirKernelBuiltin::GlobalInvocationX,
            ty: mir(int_ty),
        }],
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: count,
            y: 1,
            z: 1,
        },
    };
    (function, signature, types)
}

#[test]
fn nvptx_and_metal_1d_lane_kernels_emit_128_workgroup_and_match_cpu_results() {
    // Non-multiple of both 64 and 128 so grid ceiling math is exercised on every target.
    const COUNT: u64 = 200;
    let (function, signature, types) = lane_add_fixture(COUNT);
    let mut context = MirValidationContext::new(&types.table);
    context.interner = MirInterner::Borrowed(&types.interner);
    let kernel = LaneKernel {
        name: "lane_add",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };

    let mut narrow_nvptx = Target::nvptx_sm80();
    narrow_nvptx.max_workgroup = 64;
    let mut narrow_metal = Target::metal();
    narrow_metal.max_workgroup = 64;

    let cases = [
        (Target::nvptx_sm80(), GPU_LANE_WORKGROUP),
        (Target::metal(), GPU_LANE_WORKGROUP),
        (Target::metal4(), GPU_LANE_WORKGROUP),
        (Target::cranelift(), LANE_WORKGROUP),
        (Target::amdgcn_gfx942(), LANE_WORKGROUP),
        (narrow_nvptx, LANE_WORKGROUP),
        (narrow_metal, LANE_WORKGROUP),
    ];

    let input: Vec<i64> = (0..COUNT as i64).map(|i| i * 3 - 50).collect();
    let mut reference: Option<Vec<i64>> = None;

    for (target, expected_width) in cases {
        assert_eq!(lane_workgroup_for_target(&target), expected_width);
        let program =
            lower_lane_kernel(&kernel, &target, KernelTier::Default, Determinism::Bounded)
                .unwrap_or_else(|err| panic!("{} lowers: {err}", target.id));
        radix_kir::validate(&program, &target)
            .unwrap_or_else(|err| panic!("{} validates: {err:?}", target.id));
        assert_eq!(
            program.stages[0].launch,
            Launch::linear(
                Size::lit(expected_width),
                Size::lit(COUNT).div_ceil(Size::lit(expected_width)),
            ),
            "target {} launch matches workgroup {expected_width}",
            target.id
        );
        if matches!(
            target.kind,
            radix_kir::TargetKind::Nvptx | radix_kir::TargetKind::Metal
        ) {
            radix_kir::validate(&program, &target).unwrap();
        }
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_bytes(ScalarType::I64, i64_bytes(&input)))
            .with_buffer("b1", Buffer::zeroed(ScalarType::I64, COUNT as usize));
        let execution = run(&program, &mut memory).expect("oracle runs");
        assert!(execution.fault.is_none(), "{:?}", execution.fault);
        let actual = read_i64s(memory.buffer("b1").unwrap().bytes());
        if let Some(expected) = &reference {
            assert_eq!(
                &actual, expected,
                "target {} results match 64-lane baseline",
                target.id
            );
        } else {
            let expected: Vec<i64> = input.iter().map(|v| v + 7).collect();
            assert_eq!(actual, expected);
            reference = Some(actual);
        }
    }
    assert_eq!(lane_workgroup_for_target(&Target::wgsl()), LANE_WORKGROUP);
}

/// Build a computed-operand `TreeReduction`: `q = x + x; sum(q)` over `length`
/// f32 elements into `partials` partial slots.
fn computed_tree_reduction_fixture(
    length: u64,
    workgroup_x: u32,
) -> (
    MirFunction,
    MirKernelSignature,
    CollectionKernelPlan,
    TypeTable,
) {
    let partials = length.div_ceil(u64::from(workgroup_x));
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let in_ty = tensor_type(&mut types, f32_ty, &[length]);
    let out_ty = tensor_type(&mut types, f32_ty, &[partials]);

    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, in_ty), param(1, out_ty)],
        locals: vec![
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: mir(in_ty),
                mutable: false,
                span: Span::default(),
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: mir(out_ty),
                mutable: false,
                span: Span::default(),
            },
        ],
        temps: Vec::new(),
        return_ty: mir(out_ty),
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(2)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            },
                            ty: mir(in_ty),
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::Sum),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                            return_ty: mir(out_ty),
                        },
                    },
                    span: Span::default(),
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                                MirLocalId(3),
                            ))),
                            ty: mir(out_ty),
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };

    let signature = MirKernelSignature {
        function: function.id,
        input: storage_resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            length,
            0,
            f32_ty,
        ),
        extra_inputs: Vec::new(),
        output: storage_resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            partials,
            1,
            f32_ty,
        ),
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
            x: partials,
            y: 1,
            z: 1,
        },
    };
    let plan = CollectionKernelPlan::TreeReduction(ReductionPlan {
        op: ReduceOp::Sum,
        length,
        workgroup_x,
        partials,
        shared_memory: SharedMemoryLayout {
            element_byte_width: 4,
            slot_count: workgroup_x,
            buffer_name: "shared".into(),
        },
        barriers: Vec::new(),
        oob_padding: OobPaddingPolicy::ZeroFill,
    });
    (function, signature, plan, types)
}

#[test]
fn computed_operand_tree_reduction_prologue_uses_target_lane_width_and_preserves_fold_extents() {
    const LENGTH: u64 = 200;
    const REDUCTION_WG: u32 = 128;
    let partials = LENGTH.div_ceil(u64::from(REDUCTION_WG));
    let (function, signature, plan, types) = computed_tree_reduction_fixture(LENGTH, REDUCTION_WG);
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "computed_sum",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };

    let input: Vec<f32> = (0..LENGTH).map(|i| (i % 7) as f32).collect();
    let mut cpu_partials: Option<Vec<f32>> = None;

    for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
        let width = lane_workgroup_for_target(&target);
        let program = lower_tensor_kernel(
            &kernel,
            &plan,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_or_else(|err| panic!("{} lowers: {err}", target.id));
        radix_kir::validate(&program, &target)
            .unwrap_or_else(|err| panic!("{} validates: {err:?}", target.id));
        assert_eq!(program.stages.len(), 2, "operand stage + fold stage");
        assert_eq!(
            program.stages[0].launch,
            Launch::linear(
                Size::lit(width),
                Size::lit(LENGTH).div_ceil(Size::lit(width)),
            ),
            "operand prologue on {} uses lane width {width}",
            target.id
        );
        assert_eq!(
            program.stages[1].launch.grid,
            [Size::lit(partials), Size::lit(1), Size::lit(1)],
            "fold stage preserves reduction partial count on {}",
            target.id
        );
        let expected_fold_wg = if target.kind == radix_kir::TargetKind::Cranelift {
            1
        } else {
            u64::from(REDUCTION_WG)
        };
        assert_eq!(
            program.stages[1].launch.workgroup,
            [Size::lit(expected_fold_wg), Size::lit(1), Size::lit(1)],
            "fold stage matches reduction extent on {}",
            target.id
        );

        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&input))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, partials as usize));
        let execution = run(&program, &mut memory).expect("oracle runs");
        assert!(execution.fault.is_none(), "{:?}", execution.fault);
        let got = memory.buffer("b1").unwrap().f32s().to_vec();
        if let Some(expected) = &cpu_partials {
            assert_eq!(&got, expected, "reduction output matches on {}", target.id);
        } else {
            let total: f32 = got.iter().sum();
            let expected_total: f32 = input.iter().map(|v| v + v).sum();
            assert_eq!(total, expected_total);
            cpu_partials = Some(got);
        }
    }
}

/// Build a rank-3 tensor permute `[2, 5, 13]` -> `[5, 13, 2]` (130 elements,
/// spanning 2 workgroups of 128 or 3 workgroups of 64).
fn permute_fixture() -> (MirFunction, MirKernelSignature, PermutePlan, TypeTable) {
    let dims = vec![2u64, 5, 13];
    let map = vec![1u8, 2, 0];
    let elements = 130u64;
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let out_dims: Vec<_> = map.iter().map(|&axis| dims[axis as usize]).collect();
    let in_ty = tensor_type(&mut types, f32_ty, &dims);
    let out_ty = tensor_type(&mut types, f32_ty, &out_dims);

    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, in_ty), param(1, out_ty)],
        locals: Vec::new(),
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: mir(out_ty),
            span: Span::default(),
        }],
        return_ty: mir(out_ty),
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::TensorPermute(
                                MirTensorPermute::from_usizes(&[1, 2, 0]).unwrap(),
                            ),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            return_ty: mir(out_ty),
                        },
                    },
                    span: Span::default(),
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace::temp(
                                MirTempId(0),
                            ))),
                            ty: mir(out_ty),
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };

    let signature = MirKernelSignature {
        function: function.id,
        input: storage_resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            elements,
            0,
            f32_ty,
        ),
        extra_inputs: Vec::new(),
        output: storage_resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            elements,
            1,
            f32_ty,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize {
            x: LANE_WORKGROUP as u32,
            y: 1,
            z: 1,
        },
        dispatch_size: MirKernelDispatchSize {
            x: elements,
            y: 1,
            z: 1,
        },
    };
    let plan = PermutePlan {
        dims,
        map,
        elements,
        workgroup: LANE_WORKGROUP as u32,
    };
    (function, signature, plan, types)
}

#[test]
fn permute_validators_accept_target_width_and_reject_mismatched_widths() {
    let (function, signature, base_plan, types) = permute_fixture();

    // Target-agnostic validator accepts both 64 and 128 and rejects wrong widths.
    for valid_width in [LANE_WORKGROUP as u32, GPU_LANE_WORKGROUP as u32] {
        let mut plan = base_plan.clone();
        plan.workgroup = valid_width;
        assert_eq!(CollectionKernelPlan::Permute(plan).validate(), Ok(()));
    }
    for wrong_width in [0u32, 32, 96, 256] {
        let mut plan = base_plan.clone();
        plan.workgroup = wrong_width;
        assert_eq!(
            CollectionKernelPlan::Permute(plan).validate(),
            Err(PlanValidationError::PermuteInvalid),
            "validator rejects wrong width {wrong_width}"
        );
    }

    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "permute_130",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 3,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };

    let input: Vec<f32> = (0..base_plan.elements).map(|i| i as f32).collect();
    let cpu_program = lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Permute(base_plan.clone()),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("CPU permute lowers");
    assert_eq!(
        cpu_program.stages[0].launch,
        Launch::linear(
            Size::lit(LANE_WORKGROUP),
            Size::lit(base_plan.elements.div_ceil(LANE_WORKGROUP)),
        )
    );
    let mut cpu_mem = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&input))
        .with_buffer(
            "b1",
            Buffer::zeroed(ScalarType::F32, base_plan.elements as usize),
        );
    assert!(run(&cpu_program, &mut cpu_mem).unwrap().fault.is_none());
    let expected = cpu_mem.buffer("b1").unwrap().f32s().to_vec();

    // NVPTX and Metal accept both the target-agnostic 64-lane plan and an explicit
    // 128-lane plan, emit workgroup=[128, 1, 1], and reject mismatched widths.
    for target in [Target::nvptx_sm80(), Target::metal()] {
        for accepted_width in [LANE_WORKGROUP as u32, GPU_LANE_WORKGROUP as u32] {
            let mut plan = base_plan.clone();
            plan.workgroup = accepted_width;
            let program = lower_tensor_kernel(
                &kernel,
                &CollectionKernelPlan::Permute(plan),
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .unwrap_or_else(|err| {
                panic!("{} accepts plan width {accepted_width}: {err}", target.id)
            });
            radix_kir::validate(&program, &target).unwrap();
            assert_eq!(
                program.stages[0].launch,
                Launch::linear(
                    Size::lit(GPU_LANE_WORKGROUP),
                    Size::lit(base_plan.elements.div_ceil(GPU_LANE_WORKGROUP)),
                )
            );
            let mut memory = Memory::new()
                .with_buffer("b0", Buffer::from_f32(&input))
                .with_buffer(
                    "b1",
                    Buffer::zeroed(ScalarType::F32, base_plan.elements as usize),
                );
            assert!(run(&program, &mut memory).unwrap().fault.is_none());
            assert_eq!(memory.buffer("b1").unwrap().f32s(), expected);
        }
        for wrong_width in [0u32, 32, 256] {
            let mut plan = base_plan.clone();
            plan.workgroup = wrong_width;
            assert!(
                lower_tensor_kernel(
                    &kernel,
                    &CollectionKernelPlan::Permute(plan),
                    &target,
                    KernelTier::Default,
                    Determinism::Bounded,
                )
                .is_err(),
                "{} rejects wrong plan width {wrong_width}",
                target.id
            );
        }
    }

    // Cranelift and budget-constrained GPU targets reject a 128-wide plan.
    let mut narrow_nvptx = Target::nvptx_sm80();
    narrow_nvptx.max_workgroup = 64;
    for target in [Target::cranelift(), Target::amdgcn_gfx942(), narrow_nvptx] {
        let mut wide_plan = base_plan.clone();
        wide_plan.workgroup = GPU_LANE_WORKGROUP as u32;
        assert!(
            lower_tensor_kernel(
                &kernel,
                &CollectionKernelPlan::Permute(wide_plan),
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .is_err(),
            "64-lane target {} rejects 128-wide permute plan",
            target.id
        );
    }
}
