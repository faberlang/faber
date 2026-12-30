//! Exercise the indexed device contract from validated MIR through planning, emission, and KIR.

use radix_kir::{Determinism, KernelTier, Printer, ScalarType, Target, validate};
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
};
use radix_kir_lower::{CollectionKernelPlan, KernelEmission, KernelUnit};
use radix_kir_oracle::{Buffer, FaultKind, Memory, Value, run};
use radix_lexer::{Interner, Span};
use radix_mir::device::{MirCompanionMap, MirDeviceFunctionMetadata, MirRefusedBackends};
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirConstant, MirDeviceRole, MirFunction, MirFunctionId,
    MirFunctionOrigin, MirFunctionVisibility, MirIntrinsic, MirKernelShaderStage, MirLocal,
    MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirProgram, MirRuntimeCall,
    MirStatement, MirStatementKind, MirSyntheticFunctionIdentity, MirTerminator, MirTerminatorKind,
    MirType, MirValidationContext, ValidatedMir,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};
use std::collections::BTreeMap;

fn tensor(types: &mut TypeTable, elem: NumericWidth, dims: &[u64]) -> MirType {
    let primitive = if elem == NumericWidth::F32 {
        Primitive::Float
    } else {
        Primitive::Int
    };
    let elem = types.sized_numeric(primitive, elem);
    let axes: Vec<_> = dims
        .iter()
        .map(|&n| types.intern_index(IndexExpr::Literal(n)))
        .collect();
    let dims = types.intern_index(IndexExpr::Tuple(axes));
    MirType::semantic(types.intern(Type::Tensor(elem, dims)))
}

fn fixture(
    types: &mut TypeTable,
    shape: &[u64],
    axis: usize,
    count: u64,
    signed: bool,
    policy: Option<i64>,
) -> MirFunction {
    let span = Span::default();
    let base = tensor(types, NumericWidth::F32, shape);
    let ids = tensor(
        types,
        if signed {
            NumericWidth::I32
        } else {
            NumericWidth::U32
        },
        &[count],
    );
    let mut selected = shape.to_vec();
    selected[axis] = count;
    let updates = tensor(types, NumericWidth::F32, &selected);
    let mut params = vec![base, ids];
    let (op, ret) = if policy.is_some() {
        params.push(updates);
        (MirCollectionOp::TensorIndexedScatter, base)
    } else {
        (MirCollectionOp::TensorIndexedGather, updates)
    };
    let result = MirLocalId(params.len() as u32);
    let place = |i| MirOperand::Place(MirPlace::local(MirLocalId(i)));
    let mut args: Vec<_> = (0..result.0).map(place).collect();
    args.push(MirOperand::Constant(MirConstant::Int(axis as i64)));
    if let Some(policy) = policy {
        args.push(MirOperand::Constant(MirConstant::Int(policy)));
    }
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: params
            .iter()
            .enumerate()
            .map(|(i, &ty)| MirParam {
                local: MirLocalId(i as u32),
                name: None,
                ty,
                mode: MirParamMode::Owned,
                span,
            })
            .collect(),
        locals: params
            .into_iter()
            .chain([ret])
            .enumerate()
            .map(|(i, ty)| MirLocal {
                id: MirLocalId(i as u32),
                name: None,
                ty,
                mutable: false,
                span,
            })
            .collect(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                span,
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(result)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(op),
                        args,
                        return_ty: ret,
                    },
                },
            }],
            terminator: MirTerminator {
                span,
                kind: MirTerminatorKind::Return(Some(place(result.0))),
            },
            span,
        }],
        return_ty: ret,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: Some(MirKernelShaderStage::Compute),
        span,
    }
}

fn device_fixture(types: &TypeTable, function: MirFunction) -> (KernelUnit, KernelEmission) {
    let id = function.id;
    let metadata = [(
        id,
        MirDeviceFunctionMetadata {
            identity: MirSyntheticFunctionIdentity {
                parent: id,
                ordinal: 0,
            },
            role: MirDeviceRole::Kernel,
            shader_stage: MirKernelShaderStage::Compute,
            visibility: MirFunctionVisibility::Public,
            origin: MirFunctionOrigin::Source,
            lane_domain_local: None,
            lane_domain_field: None,
            lane_region_mode: Default::default(),
            group_outer_axes: None,
            refused_backends: MirRefusedBackends::default(),
            width_refusal: None,
            tier: radix_mir::device::KernelTier::Default,
            prelaunch: None,
            symbol_suffix: None,
            hidden_size_start: None,
        },
    )]
    .into_iter()
    .collect();
    let validated = ValidatedMir::new(
        MirProgram {
            functions: vec![function],
        },
        MirValidationContext::new(types),
    )
    .expect("valid indexed MIR");
    let (program, _, emissions) = build_device_program_with_emissions(
        &validated,
        &Interner::default(),
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &metadata,
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("indexed device program builds");
    let [unit]: [_; 1] = program.kernels.try_into().expect("one indexed unit");
    let [emission]: [_; 1] = emissions.try_into().expect("one indexed emission");
    (unit, emission)
}

fn lower(unit: &KernelUnit, emission: &KernelEmission, target: &Target) -> radix_kir::Program {
    let CollectionKernelPlan::Indexed(plan) = &unit.plan else {
        panic!("{unit:?}");
    };
    let elems = unit
        .resources
        .iter()
        .map(|r| {
            (
                r.binding.binding,
                if r.binding.binding == 1 {
                    plan.ids
                } else {
                    plan.elem
                },
            )
        })
        .collect();
    let [program]: [_; 1] = radix_kir_lower::indexed::lower_kernel(
        "indexed",
        plan,
        emission,
        &elems,
        target,
        KernelTier::Default,
        Determinism::Deterministic,
    )
    .expect("indexed recipe lowers")
    .try_into()
    .expect("one indexed program");
    validate(&program, target).expect("indexed KIR validates");
    if target.kind == radix_kir::TargetKind::Cranelift {
        radix_kir_clif::kir::ClifPrinter
            .print(&program, target)
            .expect("indexed KIR prints to CLIF");
    }
    program
}

const ORDERED_POLICIES: [(i64, [f32; 4]); 5] = [
    (0, [-16_777_216.0, 1.0, -2.0, 1.0]),
    (1, [0.0, 15.0, 10.0, 8.0]),
    (2, [-0.0, 120.0, 160.0, -40.0]),
    (3, [16_777_216.0, 5.0, 5.0, 5.0]),
    (4, [-16_777_216.0, 1.0, -2.0, -2.0]),
];

fn ordered_scatter_fixture(
    policy: i64,
    selected: [f32; 4],
) -> (KernelUnit, KernelEmission, Memory, [f32; 12]) {
    let mut types = TypeTable::new();
    let function = fixture(&mut types, &[2, 3, 2], 1, 4, true, Some(policy));
    let (unit, emission) = device_fixture(&types, function);
    let dst = [
        10.0, 11.0, 0.0, 5.0, 20.0, 21.0, 30.0, 31.0, 4.0, 5.0, 40.0, 41.0,
    ];
    let src = [
        16_777_216.0,
        2.0,
        1.0,
        3.0,
        1.0,
        4.0,
        -16_777_216.0,
        1.0,
        4.0,
        2.0,
        5.0,
        -2.0,
        -1.0,
        2.0,
        -2.0,
        1.0,
    ];
    let memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&dst))
        .with_buffer("b1", Buffer::from_i32(&[1, 1, 1, 1]))
        .with_buffer("b2", Buffer::from_f32(&src))
        .with_buffer("b3", Buffer::from_f32(&[f32::NAN; 12]));
    let mut expected = dst;
    expected[2..4].copy_from_slice(&selected[..2]);
    expected[8..10].copy_from_slice(&selected[2..]);
    (unit, emission, memory, expected)
}

#[test]
fn indexed_scatter_folds_all_policies_from_destination_in_lane_order() {
    for (policy, selected) in ORDERED_POLICIES {
        let (unit, emission, mut memory, expected) = ordered_scatter_fixture(policy, selected);
        let target = Target::cranelift();
        let program = lower(&unit, &emission, &target);
        assert_eq!(run(&program, &mut memory).unwrap().fault, None);
        assert_eq!(
            memory.buffer("b3").unwrap().f32s(),
            expected,
            "policy {policy}"
        );
        for target in [Target::metal(), Target::nvptx_sm80()] {
            let program = lower(&unit, &emission, &target);
            assert_eq!(program.stages.len(), 2);
            radix_kir::validate(&program, &target)
                .unwrap_or_else(|err| panic!("{policy}: {err:?}"));
        }
    }
}

#[test]
fn indexed_gather_preserves_order_with_unsigned_ids_and_nonzero_axis() {
    let mut types = TypeTable::new();
    let function = fixture(&mut types, &[2, 3, 2], 1, 3, false, None);
    let (unit, emission) = device_fixture(&types, function);
    let program = lower(&unit, &emission, &Target::cranelift());
    let mut memory = Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_f32(&[0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11.]),
        )
        .with_buffer("b1", Buffer::from_u32(&[2, 0, 2]))
        .with_buffer("b2", Buffer::from_f32(&[f32::NAN; 12]));
    assert_eq!(run(&program, &mut memory).unwrap().fault, None);
    assert_eq!(
        memory.buffer("b2").unwrap().f32s(),
        [4., 5., 0., 1., 4., 5., 10., 11., 6., 7., 10., 11.]
    );
}

#[test]
fn indexed_empty_ids_leave_destination_unchanged_or_return_empty_gather() {
    for policy in [None, Some(0), Some(1), Some(2), Some(3), Some(4)] {
        let mut types = TypeTable::new();
        let function = fixture(&mut types, &[2, 2], 1, 0, false, policy);
        let (unit, emission) = device_fixture(&types, function);
        let program = lower(&unit, &emission, &Target::cranelift());
        let dst = [1., 2., 3., 4.];
        let memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&dst))
            .with_buffer("b1", Buffer::from_u32(&[]))
            .with_buffer("b2", Buffer::from_f32(&[]));
        let mut memory = if policy.is_some() {
            memory.with_buffer("b3", Buffer::from_f32(&[f32::NAN; 4]))
        } else {
            memory
        };
        assert_eq!(run(&program, &mut memory).unwrap().fault, None);
        if policy.is_some() {
            assert_eq!(memory.buffer("b3").unwrap().f32s(), dst);
        } else {
            assert!(memory.buffer("b2").unwrap().f32s().is_empty());
        }
    }
}

#[test]
fn indexed_bounds_are_named_even_without_live_output_cells() {
    for policy in [None, Some(1)] {
        for (signed, id) in [(true, -1_i32), (true, 3), (false, 3)] {
            let mut types = TypeTable::new();
            let function = fixture(&mut types, &[0, 3], 1, 1, signed, policy);
            let (unit, emission) = device_fixture(&types, function);
            let program = lower(&unit, &emission, &Target::cranelift());
            let ids = if signed {
                Buffer::from_i32(&[id])
            } else {
                Buffer::from_u32(&[id as u32])
            };
            let mut memory = Memory::new()
                .with_buffer("b0", Buffer::from_f32(&[]))
                .with_buffer("b1", ids)
                .with_buffer("b2", Buffer::from_f32(&[]))
                .with_buffer("b3", Buffer::from_f32(&[]));
            assert_eq!(
                run(&program, &mut memory).unwrap().fault.map(|f| f.kind),
                Some(FaultKind::Explicit {
                    code: if signed {
                        radix_kir::FAULT_FATAL_GATHER_SIGNED_BOUNDS
                    } else {
                        radix_kir::FAULT_FATAL_GATHER_BOUNDS
                    },
                    detail: Some(Value::Int((4_i128 << 32) | i128::from(id as u32))),
                })
            );
        }
    }
}

#[test]
fn indexed_operand_contract_rejects_same_count_wrong_shape_and_wrong_binding() {
    let mut types = TypeTable::new();
    let function = fixture(&mut types, &[2, 3, 2], 1, 4, true, Some(1));
    let (unit, mut emission) = device_fixture(&types, function);
    let CollectionKernelPlan::Indexed(plan) = &unit.plan else {
        panic!("{unit:?}");
    };
    assert!(
        plan.check_shapes(&[&[2, 3, 2], &[4], &[2, 4, 2], &[2, 3, 2]])
            .is_ok()
    );
    assert!(
        plan.check_shapes(&[&[2, 3, 2], &[4], &[4, 2, 2], &[2, 3, 2]])
            .is_err()
    );
    emission.signature.extra_inputs[1].source_local = emission.signature.input.source_local;
    let elems = BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::I32),
        (2, ScalarType::F32),
        (3, ScalarType::F32),
    ]);
    let error = radix_kir_lower::indexed::lower_kernel(
        "bad",
        plan,
        &emission,
        &elems,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Deterministic,
    )
    .unwrap_err();
    assert!(matches!(
        error,
        radix_kir_lower::LowerError::Shape {
            reason: "indexed operand bindings differ from the call",
            ..
        }
    ));
}

#[test]
fn indexed_runtime_extents_bind_the_receiver_axis_and_id_count() {
    use radix_types::RuntimeExtentId;
    let mut types = TypeTable::new();
    let mut function = fixture(&mut types, &[2, 3], 1, 2, true, None);
    // MIR lowering interns the ABI's u32 extent word before lowering kernels.
    types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let ty = |param: usize| function.params[param].ty;
    let Type::Tensor(float, _) = *types.get(ty(0).semantic_id()) else {
        panic!("receiver tensor")
    };
    let Type::Tensor(integer, _) = *types.get(ty(1).semantic_id()) else {
        panic!("ids tensor")
    };
    let mut runtime_shape = |elem, dims: &[(u32, u32)]| {
        let axes = dims
            .iter()
            .map(|&(parameter, axis)| {
                types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
                    parameter,
                    axis,
                }))
            })
            .collect();
        let shape = types.intern_index(IndexExpr::Tuple(axes));
        MirType::semantic(types.intern(Type::Tensor(elem, shape)))
    };
    let base = runtime_shape(float, &[(0, 0), (0, 1)]);
    let ids = runtime_shape(integer, &[(1, 0)]);
    let result = runtime_shape(float, &[(0, 0), (1, 0)]);
    function.params[0].ty = base;
    function.params[1].ty = ids;
    for (local, ty) in function.locals.iter_mut().zip([base, ids, result]) {
        local.ty = ty;
    }
    function.return_ty = result;
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        panic!("indexed gather")
    };
    call.return_ty = result;
    let (unit, emission) = device_fixture(&types, function);
    let CollectionKernelPlan::Indexed(plan) = &unit.plan else {
        panic!("{unit:?}");
    };
    assert_eq!(plan.output_shape(&[2, 3], &[2]), Ok(vec![2, 2]));
    assert!(plan.check_shapes(&[&[2, 3], &[2], &[4, 1]]).is_err());
    let target = Target::cranelift();
    let program = lower(&unit, &emission, &target);
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1., 2., 3., 4., 5., 6.]))
        .with_buffer("b1", Buffer::from_i32(&[2, 0]))
        .with_buffer("b2", Buffer::from_f32(&[f32::NAN; 4]))
        .with_extent("b0", 0, 2)
        .with_extent("b0", 1, 3)
        .with_extent("b1", 0, 2);
    assert_eq!(run(&program, &mut memory).unwrap().fault, None);
    assert_eq!(memory.buffer("b2").unwrap().f32s(), [3., 1., 6., 4.]);
}

#[test]
fn indexed_scatter_extrema_propagate_nan_and_order_signed_zero() {
    for (policy, zero) in [(3, 0.0_f32), (4, -0.0_f32)] {
        let mut types = TypeTable::new();
        let function = fixture(&mut types, &[2, 2], 1, 2, false, Some(policy));
        let (unit, emission) = device_fixture(&types, function);
        let target = Target::cranelift();
        let program = lower(&unit, &emission, &target);
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&[0., 9., 0., 8.]))
            .with_buffer("b1", Buffer::from_u32(&[0, 0]))
            .with_buffer("b2", Buffer::from_f32(&[-0.0, 0.0, f32::NAN, 10.]))
            .with_buffer("b3", Buffer::from_f32(&[f32::NAN; 4]));
        assert_eq!(run(&program, &mut memory).unwrap().fault, None);
        let output = memory.buffer("b3").unwrap().f32s();
        assert_eq!(output[0].to_bits(), zero.to_bits());
        assert_eq!(output[1].to_bits(), 9.0_f32.to_bits());
        assert!(output[2].is_nan());
        assert_eq!(output[3].to_bits(), 8.0_f32.to_bits());
    }
}
