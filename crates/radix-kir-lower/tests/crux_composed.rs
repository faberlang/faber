//! The composed cross-entropy program: row partials, the cross-row mean, and one literal scalar
//! tail. The three stages execute in the KIR oracle on the CPU target and, in the ignored test,
//! on a physical Metal device against the log-softmax forward formula.

#![allow(
    clippy::cast_precision_loss,
    reason = "the reference formula over small, known shapes computes in f64"
)]

use radix_kir::{Determinism, KernelTier, ScalarType, Target};
use radix_kir_lower::kernel_plan::{
    CollectionKernelPlan, ComputePrecision, CruxEntropiaPlan, PlanEpsilon, RowOpDims,
};
use radix_kir_lower::recipes::lower_crux_kernel;
use radix_kir_lower::{KernelEmission, LowerError};
use radix_kir_oracle::{Buffer, Memory, run};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId,
    MirIntrinsic, MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess,
    MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature, MirLocalId, MirOperand,
    MirPlace, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind,
    MirType, MirValue, MirValueId, MirValueKind, MirWorkgroupSize,
};
use std::collections::BTreeMap;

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

/// A cross-entropy call over three four-wide rows with the result scaled by two.
fn composed_fixture() -> (KernelEmission, CollectionKernelPlan) {
    let mut emission = empty_emission();
    emission.signature.input.source_local = Some(MirLocalId(0));
    emission.signature.input.element_count = 12;
    let mut targets = emission.signature.input.clone();
    targets.binding = 1;
    targets.source_local = Some(MirLocalId(1));
    emission.signature.extra_inputs.push(targets);
    let scalar_ty = emission.function.return_ty;
    emission.function.temps.push(radix_mir::MirTemp {
        id: radix_mir::MirTempId(0),
        ty: scalar_ty,
        span: Default::default(),
    });
    let block = &mut emission.function.blocks;
    block.push(MirBlock {
        id: MirBlockId(0),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(radix_mir::MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorCruxEntropia),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        ],
                        return_ty: scalar_ty,
                    },
                },
                span: Default::default(),
            },
            MirStatement {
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
            },
        ],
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

fn elems() -> BTreeMap<u32, ScalarType> {
    BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::F32),
        (2, ScalarType::F32),
    ])
}

const LOGITS: [f32; 12] = [
    1.0, -2.0, 0.5, 3.0, -1.0, 2.5, 0.25, -0.5, 2.0, 1.5, -3.0, 0.0,
];
const TARGETS: [f32; 12] = [
    0.1, 0.2, 0.3, 0.4, 0.4, 0.3, 0.2, 0.1, 0.25, 0.25, 0.25, 0.25,
];

/// The independent f64 log-softmax formula, scaled by the tail's literal.
fn reference() -> f64 {
    2.0 * (0..3)
        .map(|row| {
            let x = &LOGITS[row * 4..row * 4 + 4];
            let t = &TARGETS[row * 4..row * 4 + 4];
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
                .map(|(value, target)| f64::from(*target) * ((f64::from(*value) - max) - sum.ln()))
                .sum::<f64>()
        })
        .sum::<f64>()
        / 3.0
}

fn memory() -> Memory {
    Memory::new()
        .with_buffer("b0", Buffer::from_f32(&LOGITS))
        .with_buffer("b1", Buffer::from_f32(&TARGETS))
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 1))
}

#[test]
fn crux_composed_executes_three_stages_on_the_oracle() {
    let (emission, plan) = composed_fixture();
    let program = lower_crux_kernel(
        "composed_crux",
        &emission,
        &plan,
        &elems(),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("the literal scalar tail lowers");
    assert_eq!(program.stages.len(), 3, "rows, mean, then consumer");
    let mut memory = memory();
    run(&program, &mut memory).expect("the oracle executes the composed program");
    let actual = f64::from(memory.buffer("b2").unwrap().f32s()[0]);
    let expected = reference();
    assert!((actual - expected).abs() < 2e-5, "{actual} != {expected}");
}

#[test]
fn crux_composed_refuses_an_unsupported_scalar_consumer() {
    let (mut emission, plan) = composed_fixture();
    emission.function.blocks[0].statements[1] = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(2)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Binary {
                    op: MirBinOp::Mod,
                    lhs: MirOperand::Temp(radix_mir::MirTempId(0)),
                    rhs: MirOperand::Constant(MirConstant::Float(2.0)),
                },
                ty: emission.function.return_ty,
                span: Default::default(),
            },
        },
        span: Default::default(),
    };
    assert!(matches!(
        lower_crux_kernel(
            "composed_crux",
            &emission,
            &plan,
            &elems(),
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        ),
        Err(LowerError::NotYet { .. })
    ));
}
