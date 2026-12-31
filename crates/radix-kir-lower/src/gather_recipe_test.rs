use crate::CollectionKernelPlan;
use crate::kernel_plan::{GatherPlan, PlanDim};
use crate::recipes::{GatherOperands, gather_operands, gather_spec};
use crate::{KernelEmission, LowerError};
use radix_kir::{Determinism, ScalarType, Size};
use radix_kir_oracle::{Buffer, Memory, run};
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirIntrinsic,
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirLocalId, MirOperand, MirPlace, MirRuntimeCall,
    MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType, MirWorkgroupSize,
};
use std::collections::BTreeMap;

fn plan(table_rows: PlanDim, table_cols: PlanDim, id_count: PlanDim) -> CollectionKernelPlan {
    CollectionKernelPlan::Gather(GatherPlan {
        outer: 1,
        axis: 0,
        table_rows,
        table_cols,
        id_count,
    })
}

fn elems() -> BTreeMap<u32, ScalarType> {
    BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::U32),
        (2, ScalarType::F32),
    ])
}

fn operands() -> GatherOperands {
    GatherOperands {
        table: 0,
        ids: 1,
        output: 2,
    }
}

fn empty_emission() -> KernelEmission {
    let ty = MirType::semantic(radix_types::TypeId(0));
    let resource = |binding, role, access, source_local| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: ty,
        element_count: 1,
        source_local,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    KernelEmission {
        function: MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: Vec::new(),
            temps: Vec::new(),
            blocks: Vec::new(),
            return_ty: ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Default::default(),
        },
        signature: MirKernelSignature {
            function: MirFunctionId(0),
            input: resource(
                0,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::Read,
                None,
            ),
            extra_inputs: Vec::new(),
            output: resource(
                2,
                MirKernelResourceRole::Output,
                MirKernelResourceAccess::Write,
                Some(MirLocalId(2)),
            ),
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        },
        types: None,
    }
}

#[test]
fn literal_gather_plan_maps_each_extent_to_a_literal_size() {
    let spec = gather_spec(
        "literal_gather",
        &plan(
            PlanDim::Literal(5),
            PlanDim::Literal(3),
            PlanDim::Literal(4),
        ),
        &operands(),
        &elems(),
        Determinism::Bounded,
    )
    .expect("literal gather spec");
    assert_eq!(spec.table_rows, Size::lit(5));
    assert_eq!(spec.table_cols, Size::lit(3));
    assert_eq!(spec.id_count, Size::lit(4));
    assert_eq!(spec.ids_name(), Some("b1"));
}

#[test]
fn signed_gather_ids_select_the_i32_operand_contract() {
    let mut signed_elems = elems();
    signed_elems.insert(1, ScalarType::I32);
    let spec = gather_spec(
        "signed_gather",
        &plan(
            PlanDim::Literal(5),
            PlanDim::Literal(3),
            PlanDim::Literal(4),
        ),
        &operands(),
        &signed_elems,
        Determinism::Bounded,
    )
    .expect("signed i32 ids are a supported gather carrier");
    assert!(
        spec.params
            .contains(&crate::gather::GatherParam::SignedIds("b1".into()))
    );
}

#[test]
fn runtime_gather_plan_maps_extents_to_their_resource_axes() {
    let spec = gather_spec(
        "runtime_gather",
        &plan(PlanDim::Runtime, PlanDim::Runtime, PlanDim::Runtime),
        &operands(),
        &elems(),
        Determinism::Bounded,
    )
    .expect("runtime gather spec");
    assert_eq!(spec.table_rows, Size::extent("b0", 0));
    assert_eq!(spec.table_cols, Size::extent("b0", 1));
    assert_eq!(spec.id_count, Size::extent("b1", 0));
}

#[test]
fn fused_gather_body_is_not_yet() {
    let mut emission = empty_emission();
    let ty = emission.function.return_ty;
    let statement = |op, destination, args| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(destination),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args,
                return_ty: ty,
            },
        },
        span: Default::default(),
    };
    emission.function.blocks.push(MirBlock {
        id: MirBlockId(0),
        statements: vec![
            statement(
                MirCollectionOp::TensorGather,
                MirPlace::local(MirLocalId(2)),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
            ),
            statement(
                MirCollectionOp::TensorAdd,
                MirPlace::local(MirLocalId(3)),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                ],
            ),
        ],
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(None),
            span: Default::default(),
        },
        span: Default::default(),
    });
    let error = gather_operands(
        &emission,
        &plan(
            PlanDim::Literal(5),
            PlanDim::Literal(3),
            PlanDim::Literal(4),
        ),
    )
    .expect_err("a body without the single gather operation is unsupported");
    assert!(matches!(error, LowerError::NotYet { .. }), "{error:?}");
}

#[test]
fn non_i32_or_u32_gather_ids_are_a_shape_error() {
    let mut types = elems();
    types.insert(1, ScalarType::I64);
    let error = gather_spec(
        "bad_ids",
        &plan(
            PlanDim::Literal(5),
            PlanDim::Literal(3),
            PlanDim::Literal(4),
        ),
        &operands(),
        &types,
        Determinism::Bounded,
    )
    .expect_err("gather IDs must be i32 or u32");
    assert!(matches!(error, LowerError::Shape { .. }), "{error:?}");
}

fn crux_fixture() -> (KernelEmission, CollectionKernelPlan) {
    use crate::kernel_plan::{ComputePrecision, CruxEntropiaPlan, PlanEpsilon, RowOpDims};
    let mut emission = empty_emission();
    emission.signature.input.source_local = Some(MirLocalId(0));
    emission.signature.input.element_count = 12;
    let mut targets = emission.signature.input.clone();
    targets.binding = 1;
    targets.source_local = Some(MirLocalId(1));
    emission.signature.extra_inputs.push(targets);
    let ty = emission.function.return_ty;
    emission.function.blocks.push(MirBlock {
        id: MirBlockId(0),
        statements: vec![MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorCruxEntropia),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    ],
                    return_ty: ty,
                },
            },
            span: Default::default(),
        }],
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(None),
            span: Default::default(),
        },
        span: Default::default(),
    });
    let plan = CollectionKernelPlan::CruxEntropia(CruxEntropiaPlan {
        dims: RowOpDims::Literal { rows: 3, width: 4 },
        epsilon: PlanEpsilon::literal(1e-7, ComputePrecision::F32),
    });
    (emission, plan)
}

#[test]
fn crux_entropia_operands_bind_and_validate_scalar_route() {
    use crate::recipes::{CruxEntropiaOperands, crux_entropia_operands};
    let (mut emission, plan) = crux_fixture();
    assert_eq!(
        crux_entropia_operands(&emission, &plan).unwrap(),
        CruxEntropiaOperands {
            logits: 0,
            targets: 1,
            output: 2
        }
    );
    emission.signature.output.element_count = 3;
    assert!(matches!(
        crux_entropia_operands(&emission, &plan),
        Err(LowerError::Shape { .. })
    ));
    emission.signature.output.element_count = 1;
    emission.signature.extra_inputs[0].element_count = 11;
    assert!(matches!(
        crux_entropia_operands(&emission, &plan),
        Err(LowerError::Shape { .. })
    ));
}

#[test]
fn crux_entropia_emission_routes_actual_bindings_to_scalar_output() {
    use crate::recipes::{crux_entropia_operands, lower_crux_entropia_kernel};
    use radix_kir::{KernelTier, Target, validate};

    let (emission, plan) = crux_fixture();
    let operands = crux_entropia_operands(&emission, &plan).unwrap();
    let elems = BTreeMap::from([
        (operands.logits, ScalarType::F32),
        (operands.targets, ScalarType::F32),
        (operands.output, ScalarType::F32),
    ]);
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let program = lower_crux_entropia_kernel(
            "isolated_crux",
            &plan,
            &operands,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap();
        validate(&program, &target).unwrap();
        assert_eq!(program.stages.len(), 2);
    }
    let target = Target::cranelift();
    let program = lower_crux_entropia_kernel(
        "isolated_crux",
        &plan,
        &operands,
        &elems,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    validate(&program, &target).unwrap();
    assert_eq!(program.stages.len(), 2);
    assert_eq!(program.scratch[0].len, Size::Literal(3));

    let logits = [
        1.0_f32, -2.0, 0.5, 3.0, -1.0, 2.5, 0.25, -0.5, 2.0, 1.5, -3.0, 0.0,
    ];
    let targets = [
        0.1_f32, 0.2, 0.3, 0.4, 0.4, 0.3, 0.2, 0.1, 0.25, 0.25, 0.25, 0.25,
    ];
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&logits))
        .with_buffer("b1", Buffer::from_f32(&targets))
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 1));
    run(&program, &mut memory).unwrap();
    let actual = f64::from(memory.buffer("b2").unwrap().f32s()[0]);
    let expected = (0..3)
        .map(|row| {
            let x = &logits[row * 4..row * 4 + 4];
            let t = &targets[row * 4..row * 4 + 4];
            let max = x
                .iter()
                .copied()
                .map(f64::from)
                .fold(f64::NEG_INFINITY, f64::max);
            let exp: Vec<_> = x
                .iter()
                .map(|value| (f64::from(*value) - max).exp())
                .collect();
            let sum: f64 = exp.iter().sum();
            -x.iter()
                .zip(t)
                .map(|(value, target)| f64::from(*target) * ((f64::from(*value) - max) - sum.ln()))
                .sum::<f64>()
        })
        .sum::<f64>()
        / 3.0;
    assert!((actual - expected).abs() < 1e-5, "{actual} vs {expected}");
}

#[test]
fn crux_entropia_recipe_refuses_non_f32_and_disagreeing_epsilon() {
    use crate::kernel_plan::{ComputePrecision, CruxEntropiaPlan, PlanEpsilon, RowOpDims};
    use crate::recipes::{crux_entropia_operands, lower_crux_entropia_kernel};
    use radix_kir::{KernelTier, Target};

    let (emission, plan) = crux_fixture();
    let operands = crux_entropia_operands(&emission, &plan).unwrap();
    let elems = BTreeMap::from([
        (operands.logits, ScalarType::F32),
        (operands.targets, ScalarType::F32),
        (operands.output, ScalarType::F32),
    ]);
    let lower = |plan: &CollectionKernelPlan, elems: &BTreeMap<u32, ScalarType>| {
        lower_crux_entropia_kernel(
            "invalid_crux",
            plan,
            &operands,
            elems,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
    };
    let non_f32 = BTreeMap::from([
        (operands.logits, ScalarType::F32),
        (operands.targets, ScalarType::F16),
        (operands.output, ScalarType::F32),
    ]);
    assert!(matches!(
        lower(&plan, &non_f32),
        Err(LowerError::NotYet { .. })
    ));
    let wrong_epsilon = CollectionKernelPlan::CruxEntropia(CruxEntropiaPlan {
        dims: RowOpDims::Literal { rows: 3, width: 4 },
        epsilon: PlanEpsilon::literal(1e-6, ComputePrecision::F32),
    });
    assert!(matches!(
        lower(&wrong_epsilon, &elems),
        Err(LowerError::Shape { .. })
    ));
}

#[test]
fn crux_composed_executes_literal_consumer_after_log_softmax_reduction() {
    use crate::recipes::lower_crux_kernel;
    use radix_kir::{Determinism, KernelTier, ScalarType, Target};
    use radix_mir::{MirBinOp, MirStatementKind, MirValue, MirValueId, MirValueKind};

    let (mut emission, plan) = crux_fixture();
    let scalar_ty = emission.function.return_ty;
    emission.function.temps.push(radix_mir::MirTemp {
        id: radix_mir::MirTempId(0),
        ty: scalar_ty,
        span: Default::default(),
    });
    let block = &mut emission.function.blocks[0];
    let MirStatementKind::RuntimeCall { destination, .. } = &mut block.statements[0].kind else {
        panic!("fixture cross-entropy call")
    };
    *destination = Some(MirPlace::temp(radix_mir::MirTempId(0)));
    block.statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(2)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Binary {
                    op: MirBinOp::Mul,
                    lhs: MirOperand::Temp(radix_mir::MirTempId(0)),
                    rhs: MirOperand::Constant(MirConstant::Float(2.0)),
                },
                ty: scalar_ty,
                span: Default::default(),
            },
        },
        span: Default::default(),
    });
    let elems = BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::F32),
        (2, ScalarType::F32),
    ]);
    let program = lower_crux_kernel(
        "composed_crux",
        &emission,
        &plan,
        &elems,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("literal scalar tail lowers");
    assert_eq!(program.stages.len(), 3, "rows, mean, then consumer");
    let metal_program = lower_crux_kernel(
        "composed_crux",
        &emission,
        &plan,
        &elems,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("Metal accepts the reduction tail");
    radix_kir::validate(&metal_program, &Target::metal()).expect("valid Metal reduction tail");

    let logits = [
        1.0_f32, -2.0, 0.5, 3.0, -1.0, 2.5, 0.25, -0.5, 2.0, 1.5, -3.0, 0.0,
    ];
    let targets = [
        0.1_f32, 0.2, 0.3, 0.4, 0.4, 0.3, 0.2, 0.1, 0.25, 0.25, 0.25, 0.25,
    ];
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&logits))
        .with_buffer("b1", Buffer::from_f32(&targets))
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 1));
    run(&program, &mut memory).expect("oracle executes composed reduction tail");
    let actual = f64::from(memory.buffer("b2").unwrap().f32s()[0]);
    let expected = 2.0
        * (0..3)
            .map(|row| {
                let x = &logits[row * 4..row * 4 + 4];
                let t = &targets[row * 4..row * 4 + 4];
                let max = x
                    .iter()
                    .copied()
                    .map(f64::from)
                    .fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<_> = x
                    .iter()
                    .map(|value| (f64::from(*value) - max).exp())
                    .collect();
                let sum: f64 = exps.iter().sum();
                -x.iter()
                    .zip(t)
                    .map(|(value, target)| {
                        f64::from(*target) * ((f64::from(*value) - max) - sum.ln())
                    })
                    .sum::<f64>()
            })
            .sum::<f64>()
        / 3.0;
    assert!((actual - expected).abs() < 2e-5, "{actual} != {expected}");
}

/// The emitter's shape for a returned consumer: the literal is materialized
/// into its own temporary, the binary reads both temporaries, and the
/// terminator returns the consumer's result — the output resource carries no
/// source local. Both operand orders lower and execute against the epsilon
/// formula.
#[test]
fn crux_composed_executes_returned_consumer_after_log_softmax_reduction() {
    use crate::recipes::lower_crux_kernel;
    use radix_kir::{KernelTier, Target};
    use radix_mir::{
        MirBinOp, MirStatementKind, MirTemp, MirTempId, MirValue, MirValueId, MirValueKind,
    };

    let build = |literal_first: bool| {
        let (mut emission, plan) = crux_fixture();
        let scalar_ty = emission.function.return_ty;
        for id in 0..3 {
            emission.function.temps.push(MirTemp {
                id: MirTempId(id),
                ty: scalar_ty,
                span: Default::default(),
            });
        }
        let block = &mut emission.function.blocks[0];
        let MirStatementKind::RuntimeCall { destination, .. } = &mut block.statements[0].kind
        else {
            panic!("fixture cross-entropy call");
        };
        *destination = Some(MirPlace::temp(MirTempId(0)));
        block.statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(1)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(2.0))),
                    ty: scalar_ty,
                    span: Default::default(),
                },
            },
            span: Default::default(),
        });
        let (lhs, rhs) = if literal_first {
            (
                MirOperand::Temp(MirTempId(1)),
                MirOperand::Temp(MirTempId(0)),
            )
        } else {
            (
                MirOperand::Temp(MirTempId(0)),
                MirOperand::Temp(MirTempId(1)),
            )
        };
        block.statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(2)),
                value: MirValue {
                    id: MirValueId(1),
                    kind: MirValueKind::Binary {
                        op: MirBinOp::Mul,
                        lhs,
                        rhs,
                    },
                    ty: scalar_ty,
                    span: Default::default(),
                },
            },
            span: Default::default(),
        });
        block.terminator.kind = MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(2))));
        // The returned form routes through the terminator: the output resource
        // has no source local, as the emitted signatures do.
        emission.signature.output.source_local = None;
        (emission, plan)
    };
    let elems = BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::F32),
        (2, ScalarType::F32),
    ]);
    let logits = [
        1.0_f32, -2.0, 0.5, 3.0, -1.0, 2.5, 0.25, -0.5, 2.0, 1.5, -3.0, 0.0,
    ];
    let targets = [
        0.1_f32, 0.2, 0.3, 0.4, 0.4, 0.3, 0.2, 0.1, 0.25, 0.25, 0.25, 0.25,
    ];
    let expected = 2.0
        * (0..3)
            .map(|row| {
                let x = &logits[row * 4..row * 4 + 4];
                let t = &targets[row * 4..row * 4 + 4];
                let max = x
                    .iter()
                    .copied()
                    .map(f64::from)
                    .fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<_> = x
                    .iter()
                    .map(|value| (f64::from(*value) - max).exp())
                    .collect();
                let sum: f64 = exps.iter().sum();
                -x.iter()
                    .zip(t)
                    .map(|(value, target)| {
                        f64::from(*target) * ((f64::from(*value) - max) - sum.ln())
                    })
                    .sum::<f64>()
            })
            .sum::<f64>()
        / 3.0;
    for literal_first in [false, true] {
        let (emission, plan) = build(literal_first);
        let program = lower_crux_kernel(
            "composed_crux",
            &emission,
            &plan,
            &elems,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect("the returned scalar tail lowers");
        assert_eq!(program.stages.len(), 3, "rows, mean, then consumer");
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&logits))
            .with_buffer("b1", Buffer::from_f32(&targets))
            .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 1));
        run(&program, &mut memory).expect("the oracle executes the returned tail");
        let actual = f64::from(memory.buffer("b2").unwrap().f32s()[0]);
        assert!((actual - expected).abs() < 2e-5, "{actual} != {expected}");
    }
}

#[test]
fn crux_composed_route_preserves_isolated_reduction() {
    use radix_kir::{Determinism, KernelTier, ScalarType, Target};
    let (emission, plan) = crux_fixture();
    let elems = BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::F32),
        (2, ScalarType::F32),
    ]);
    let program = crate::recipes::lower_crux_kernel(
        "isolated",
        &emission,
        &plan,
        &elems,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("isolated reduction remains supported");
    assert_eq!(program.stages.len(), 2);
}

#[test]
fn crux_composed_refuses_unrelated_scalar_dataflow() {
    use crate::recipes::{crux_composed_operands, lower_crux_kernel};
    use radix_mir::{MirValue, MirValueId, MirValueKind};

    let (mut emission, plan) = crux_fixture();
    emission.function.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(2)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(3.0))),
                ty: emission.function.return_ty,
                span: Default::default(),
            },
        },
        span: Default::default(),
    });
    assert!(matches!(
        crux_composed_operands(&emission, &plan),
        Err(LowerError::NotYet { .. })
    ));
    assert!(matches!(
        lower_crux_kernel(
            "invalid",
            &emission,
            &plan,
            &BTreeMap::new(),
            &radix_kir::Target::cranelift(),
            radix_kir::KernelTier::Default,
            radix_kir::Determinism::Bounded,
        ),
        Err(LowerError::NotYet { .. })
    ));
}

#[test]
fn crux_entropia_operands_refuse_neighbouring_operations() {
    use crate::recipes::crux_entropia_operands;
    let (mut emission, plan) = crux_fixture();
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut emission.function.blocks[0].statements[0].kind
    else {
        panic!()
    };
    call.intrinsic = MirIntrinsic::Collection(MirCollectionOp::TensorGather);
    assert!(matches!(
        crux_entropia_operands(&emission, &plan),
        Err(LowerError::NotYet { .. })
    ));
}

#[test]
fn crux_entropia_operands_refuse_move_before_call() {
    use crate::recipes::crux_entropia_operands;
    let (mut emission, plan) = crux_fixture();
    let ty = emission.function.return_ty;
    emission.function.blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(2)),
                value: radix_mir::MirValue {
                    id: radix_mir::MirValueId(0),
                    kind: radix_mir::MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                        MirLocalId(2),
                    ))),
                    ty,
                    span: Default::default(),
                },
            },
            span: Default::default(),
        },
    );
    assert!(matches!(
        crux_entropia_operands(&emission, &plan),
        Err(LowerError::NotYet { .. })
    ));
}

#[test]
fn crux_entropia_operands_refuse_tuple_overwrites() {
    use crate::recipes::crux_entropia_operands;
    use radix_mir::{MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind};

    for destination in [MirLocalId(2), MirLocalId(3)] {
        let (mut emission, plan) = crux_fixture();
        let block = &mut emission.function.blocks[0];
        let MirStatementKind::RuntimeCall {
            destination: call_destination,
            ..
        } = &mut block.statements[0].kind
        else {
            panic!()
        };
        *call_destination = Some(MirPlace::local(MirLocalId(3)));
        block.terminator.kind =
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(3)))));
        assert!(crux_entropia_operands(&emission, &plan).is_ok());
        let ty = emission.function.return_ty;
        emission.function.blocks[0].statements.push(MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(destination),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Tuple,
                    ty,
                    fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    )]),
                },
            },
            span: Default::default(),
        });
        assert!(matches!(
            crux_entropia_operands(&emission, &plan),
            Err(LowerError::NotYet { .. })
        ));
    }
}

#[test]
fn crux_composed_refuses_out_of_order_literals_and_slot_overwrites() {
    use crate::recipes::crux_composed_operands;
    use radix_mir::{MirBinOp, MirTempId, MirValue, MirValueId, MirValueKind};

    // Literal aliases the reduction, follows its use, overwrites the consumer,
    // or the consumer overwrites the reduction or its literal operand.
    for (literal_slot, consumer_slot, literal_after) in [
        (0, 2, false),
        (1, 2, true),
        (2, 2, true),
        (1, 0, false),
        (1, 1, false),
    ] {
        let (mut emission, plan) = crux_fixture();
        let ty = emission.function.return_ty;
        let block = &mut emission.function.blocks[0];
        let MirStatementKind::RuntimeCall { destination, .. } = &mut block.statements[0].kind
        else {
            panic!("fixture cross-entropy call");
        };
        *destination = Some(MirPlace::temp(MirTempId(0)));
        let literal = MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(literal_slot)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(2.0))),
                    ty,
                    span: Default::default(),
                },
            },
            span: Default::default(),
        };
        let consumer = MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(consumer_slot)),
                value: MirValue {
                    id: MirValueId(1),
                    kind: MirValueKind::Binary {
                        op: MirBinOp::Mul,
                        lhs: MirOperand::Temp(MirTempId(0)),
                        rhs: MirOperand::Temp(MirTempId(literal_slot)),
                    },
                    ty,
                    span: Default::default(),
                },
            },
            span: Default::default(),
        };
        if literal_after {
            block.statements.extend([consumer, literal]);
        } else {
            block.statements.extend([literal, consumer]);
        }
        block.terminator.kind =
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(consumer_slot))));
        emission.signature.output.source_local = None;
        assert!(
            matches!(
                crux_composed_operands(&emission, &plan),
                Err(LowerError::NotYet { .. })
            ),
            "literal={literal_slot}, consumer={consumer_slot}, after={literal_after}"
        );
    }
}

#[test]
fn crux_routes_refuse_a_different_returned_value() {
    use crate::recipes::lower_crux_kernel;
    use radix_mir::{MirBinOp, MirTempId, MirValue, MirValueId, MirValueKind};

    for composed in [false, true] {
        let (mut emission, plan) = crux_fixture();
        let ty = emission.function.return_ty;
        let block = &mut emission.function.blocks[0];
        if composed {
            let MirStatementKind::RuntimeCall { destination, .. } = &mut block.statements[0].kind
            else {
                panic!("fixture cross-entropy call");
            };
            *destination = Some(MirPlace::temp(MirTempId(0)));
            block.statements.push(MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(2)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Mul,
                            lhs: MirOperand::Temp(MirTempId(0)),
                            rhs: MirOperand::Constant(MirConstant::Float(2.0)),
                        },
                        ty,
                        span: Default::default(),
                    },
                },
                span: Default::default(),
            });
        }
        let elems = BTreeMap::from([
            (0, ScalarType::F32),
            (1, ScalarType::F32),
            (2, ScalarType::F32),
        ]);
        let lower = |emission: &KernelEmission| {
            lower_crux_kernel(
                "crux",
                emission,
                &plan,
                &elems,
                &radix_kir::Target::cranelift(),
                radix_kir::KernelTier::Default,
                Determinism::Bounded,
            )
        };
        assert!(lower(&emission).is_ok(), "stored result is supported");
        emission.function.blocks[0].terminator.kind =
            MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Float(42.0))));
        assert!(
            matches!(lower(&emission), Err(LowerError::NotYet { .. })),
            "composed={composed}"
        );
    }
}

#[test]
fn indexed_gather_nonzero_axis_lowers_through_real_plan_and_runs() {
    use crate::device_program_plans::{
        kernel_plan_for_function, resolve_subchain_plan,
        transformer_subchain_signature_for_emission,
    };
    use radix_kir::{KernelTier, Target};
    use radix_lexer::Span;
    use radix_mir::{
        MirBlock, MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId,
        MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace,
        MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
        MirValidationContext,
    };
    use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

    let rank3_tensor_ty = |types: &mut TypeTable, dims: [u64; 3]| {
        let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
        let dim_ids = dims
            .iter()
            .map(|&dim| types.intern_index(IndexExpr::Literal(dim)))
            .collect::<Vec<_>>();
        let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
        MirType::semantic(types.intern(Type::Tensor(f32_ty, shape)))
    };

    for width in [NumericWidth::I32, NumericWidth::U32] {
        let mut types = TypeTable::new();
        let table = rank3_tensor_ty(&mut types, [2, 3, 2]);
        let output = rank3_tensor_ty(&mut types, [2, 2, 2]);
        let elem = types.sized_numeric(Primitive::Int, width);
        let extent = types.intern_index(IndexExpr::Literal(2));
        let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
        let ids = MirType::semantic(types.intern(Type::Tensor(elem, shape)));
        let span = Span::default();
        let function = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: table,
                    mode: MirParamMode::Owned,
                    span,
                },
                MirParam {
                    local: MirLocalId(1),
                    name: None,
                    ty: ids,
                    mode: MirParamMode::Owned,
                    span,
                },
            ],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: table,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: ids,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(2),
                    name: None,
                    ty: output,
                    mutable: false,
                    span,
                },
            ],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(
                                MirCollectionOp::TensorIndexedGather,
                            ),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                MirOperand::Constant(MirConstant::Int(1)),
                            ],
                            return_ty: output,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(2),
                    )))),
                    span,
                },
                span,
            }],
            return_ty: output,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        };
        let validation = MirValidationContext::new(&types);
        let plan = resolve_subchain_plan(&function, &function, &validation).unwrap();
        plan.validate().unwrap();
        let decomposition =
            crate::kernel_decomposition::decompose_kernel_function(&function, &validation).unwrap();
        assert_eq!(decomposition.subchains.len(), 1);
        let signature = transformer_subchain_signature_for_emission(
            &function,
            MirCollectionOp::TensorIndexedGather,
            &validation,
            &[MirLocalId(2)],
        )
        .unwrap();
        let whole = kernel_plan_for_function(&function, &signature, &validation)
            .unwrap()
            .unwrap();
        assert_eq!(whole, plan);
        let emission = crate::KernelEmission {
            function,
            signature,
            types: None,
        };
        let table_binding = emission.signature.input.binding;
        let ids_binding = emission.signature.extra_inputs[0].binding;
        let output_binding = emission.signature.output.binding;
        let crate::kernel_plan::CollectionKernelPlan::Indexed(indexed_plan) = &whole else {
            panic!("explicit gather must use the indexed recipe, not legacy row gather");
        };
        assert_eq!(indexed_plan.axis, 1);
        assert_eq!(indexed_plan.mode, crate::kernel_plan::IndexedMode::Gather);
        assert_eq!(
            indexed_plan.output_shape(&[2, 3, 2], &[2]),
            Ok(vec![2, 2, 2])
        );
        let scalar = if width == NumericWidth::I32 {
            ScalarType::I32
        } else {
            ScalarType::U32
        };
        let elems = BTreeMap::from([
            (table_binding, ScalarType::F32),
            (ids_binding, scalar),
            (output_binding, ScalarType::F32),
        ]);
        let programs = crate::indexed::lower_kernel(
            "indexed",
            indexed_plan,
            &emission,
            &elems,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap();
        assert_eq!(programs.len(), 1);
        assert_eq!(
            programs[0].stages.len(),
            2,
            "validate IDs before gathering cells"
        );
        radix_kir::validate(&programs[0], &Target::cranelift()).unwrap();
        let run_ids = |ids: Buffer| {
            let mut memory = Memory::new()
                .with_buffer(
                    &format!("b{}", table_binding),
                    Buffer::from_f32(&(0..12).map(|x| x as f32).collect::<Vec<_>>()),
                )
                .with_buffer(&format!("b{}", ids_binding), ids)
                .with_buffer(
                    &format!("b{}", output_binding),
                    Buffer::zeroed(ScalarType::F32, 8),
                );
            let execution = run(&programs[0], &mut memory).unwrap();
            (memory, execution)
        };
        let ids = if width == NumericWidth::I32 {
            Buffer::from_i32(&[2, 2])
        } else {
            Buffer::from_u32(&[2, 2])
        };
        let (memory, execution) = run_ids(ids);
        assert_eq!(execution.fault, None);
        assert_eq!(
            memory
                .buffer(&format!("b{}", output_binding))
                .unwrap()
                .f32s(),
            [4., 5., 4., 5., 10., 11., 10., 11.]
        );
        let invalid = if width == NumericWidth::I32 {
            Buffer::from_i32(&[-1, 0])
        } else {
            Buffer::from_u32(&[3, 0])
        };
        assert!(run_ids(invalid).1.fault.is_some());
        if width == NumericWidth::I32 {
            assert!(run_ids(Buffer::from_i32(&[3, 0])).1.fault.is_some());
        }
    }
}
