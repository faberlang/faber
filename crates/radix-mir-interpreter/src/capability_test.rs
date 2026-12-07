//! Tests for runner capability classification and runtime dispatch ledger.
//!
//! These tests prove that `classify_runner_lowerability` accepts or
//! rejects MIR programs based on structural capability (fixtures,
//! intrinsic support, terminator gaps) and that every runtime ABI
//! family has an explicit dispatch status in the runner ledger.

use super::{RunnerDispatchStatus, classify_runner_lowerability, runner_dispatch_status};
use radix_lexer::Span;
use radix_mir::{
    Lowerability, MirBlock, MirBlockId, MirConstant, MirFilumCoordinate, MirFilumForm,
    MirFilumReduceOp, MirFunction, MirFunctionId, MirHostLaneCaptureMode, MirHostLaneLaunch,
    MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase,
    MirProgram, MirProjection, MirReduceOp, MirRuntimeAbiFamily, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, MirValue, MirValueId, MirValueKind, ValidatedMir,
};
use radix_types::CapabilityGap;
use radix_types::{IndexExpr, Primitive, Type, TypeTable};

fn test_span() -> Span {
    Span::default()
}

fn rejected_shape(lowerability: &Lowerability) -> &str {
    lowerability
        .first_gap()
        .expect("fixture is rejected")
        .shape()
}

fn ty(types: &TypeTable, primitive: Primitive) -> MirType {
    MirType::semantic(types.primitive(primitive))
}

fn empty_validation(types: &TypeTable) -> MirValidationContext<'_> {
    MirValidationContext::new(types)
}

#[test]
fn classifies_unreachable_terminator_gap() {
    let types = TypeTable::new();
    let vacuum = ty(&types, Primitive::Void);
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: Vec::new(),
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Unreachable,
                    span: test_span(),
                },
                span: test_span(),
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: test_span(),
        }],
    };

    let validated = ValidatedMir::new(program.clone(), empty_validation(&types))
        .expect("unreachable terminator test fixture must validate");
    let lowerability = classify_runner_lowerability(&validated);

    assert_eq!(rejected_shape(&lowerability), "unreachable terminator");
}

#[test]
fn classifies_vector_lane_read_projection_as_capable() {
    // CPU matrix subset (d44fc01): vector construct/lane projection execute in
    // the runner so matrix.applica can product into register vectors.
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Int);
    let width = types.intern_index(IndexExpr::Literal(3));
    let vector = MirType::semantic(types.intern(Type::Vector(element, width)));
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: vector,
                mutable: false,
                span: test_span(),
            }],
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: MirType::semantic(element),
                span: test_span(),
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(0)),
                                projections: vec![MirProjection::VectorLane(0)],
                            })),
                            ty: MirType::semantic(element),
                            span: test_span(),
                        },
                    },
                    span: test_span(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: test_span(),
                },
                span: test_span(),
            }],
            return_ty: ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: test_span(),
        }],
    };

    let validated = ValidatedMir::new(program.clone(), empty_validation(&types))
        .expect("unreachable terminator test fixture must validate");
    let lowerability = classify_runner_lowerability(&validated);

    assert_eq!(lowerability, Lowerability::Capable);
}

#[test]
fn every_runtime_family_has_a_runner_ledger_status() {
    // GUARD: runtime-boundary ledger runner column. Exhaustiveness is also
    // compile-enforced by `runner_dispatch_status`. This table pins every
    // MirRuntimeAbiFamily to its ledger status so a reclassification (or a new
    // family) is a deliberate change visible in this test and in
    // docs/factory/stepper-alignment/stepper-runtime-ledger.md.
    use RunnerDispatchStatus::*;
    let expected: [(MirRuntimeAbiFamily, RunnerDispatchStatus); 29] = [
        (MirRuntimeAbiFamily::RuntimeDiagnostic, Implement),
        (MirRuntimeAbiFamily::RuntimeAssert, Implement),
        (MirRuntimeAbiFamily::RuntimeFormat, Implement),
        (MirRuntimeAbiFamily::RuntimeConvert, Implement),
        (MirRuntimeAbiFamily::RuntimeCollection, Implement),
        (MirRuntimeAbiFamily::RuntimeAtomic, IntentionalReject),
        (MirRuntimeAbiFamily::RuntimePanic, Implement),
        (MirRuntimeAbiFamily::RuntimeReadLine, Implement),
        (MirRuntimeAbiFamily::RuntimeProvider, HostDelegate),
        (MirRuntimeAbiFamily::RuntimeSuspend, Implement),
        (MirRuntimeAbiFamily::RuntimeDeviceBlock, Implement),
        (MirRuntimeAbiFamily::RuntimeEligibilityScope, Implement),
        (MirRuntimeAbiFamily::RuntimeCursorStream, Implement),
        (MirRuntimeAbiFamily::RuntimeChannel, Implement),
        // S5-U1: gradient handles dispatch in-process via runtime.rs
        // eval_gradient (opaque handle storage map); no longer deferred debt.
        (MirRuntimeAbiFamily::RuntimeGradient, Implement),
        // S5-U3: `est <type>` variant-tag checks dispatch in-process via
        // runtime.rs eval_type_check (tag carried by the Value variant).
        (MirRuntimeAbiFamily::RuntimeTypeCheck, Implement),
        (MirRuntimeAbiFamily::RuntimeTensorShapeCheck, Implement),
        (MirRuntimeAbiFamily::RuntimeTensorShapeSize, Implement),
        (MirRuntimeAbiFamily::RuntimeTensorEdgePolicy, Implement),
        // SFR-5: the thread sum declaration is device-lane only; the host script
        // runner rejects it by target policy.
        (MirRuntimeAbiFamily::RuntimeThreadReduce, IntentionalReject),
        (MirRuntimeAbiFamily::RuntimeScan, Implement),
        (MirRuntimeAbiFamily::RuntimeDuplicate, Implement),
        // K4: elementwise operator lift over tensors; the runner is the
        // reference, other lanes reject it.
        (MirRuntimeAbiFamily::RuntimeTensorLift, Implement),
        // IEEE pow over float: the runner evaluates the host libm pow.
        (MirRuntimeAbiFamily::RuntimePow, Implement),
        // A deferred vector op is expanded before any executor runs, so no lane
        // dispatches this family.
        (MirRuntimeAbiFamily::RuntimeVectorOp, IntentionalReject),
        (MirRuntimeAbiFamily::RuntimeShapedCompare, IntentionalReject),
        (MirRuntimeAbiFamily::RuntimeGpuBuiltin, IntentionalReject),
        // Synchronous host lane launches execute sequentially in the runner;
        // projected reference captures carry their own gap instead.
        (MirRuntimeAbiFamily::RuntimeHostLaneLaunch, Implement),
        // The internal axis-permutation carrier has no executor yet; every
        // lane rejects it by target policy.
        (MirRuntimeAbiFamily::RuntimeTensorPermute, IntentionalReject),
    ];
    assert_eq!(
        expected.len(),
        29,
        "ledger must cover all twenty-nine runtime families"
    );
    for (family, want) in expected {
        assert_eq!(
            runner_dispatch_status(family),
            want,
            "ledger status for {family:?}"
        );
    }
}

/// A thread reduction declaration is device-lane only: the host script runner
/// rejects it by target policy (its ledger status is `IntentionalReject`), so
/// the structural verdict is a policy rejection, not a missing shape.
#[test]
fn thread_reduce_is_a_target_policy_rejection() {
    let types = TypeTable::new();
    let numerus = ty(&types, Primitive::Int);
    let fractus = ty(&types, Primitive::Float);
    let filum = MirFilumReduceOp {
        ordered: false,
        op: MirReduceOp::Sum,
        form: MirFilumForm::Declared,
        term_ty: numerus,
        group: None,
        filum_binder: None,
        term_binder: MirLocalId(1),
        term_binder_name: None,
        coordinates: vec![MirFilumCoordinate {
            local: MirLocalId(2),
            name: None,
        }],
        lane_width: 32,
        term_body: Vec::new(),
        term_captures: None,
        term_result: MirLocalId(3),
    };
    let local = |id: u32, ty: MirType| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: true,
        span: test_span(),
    };
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![
                local(0, fractus),
                local(1, numerus),
                local(2, numerus),
                local(3, numerus),
            ],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::ThreadReduce(filum),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                            return_ty: fractus,
                        },
                    },
                    span: test_span(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: test_span(),
                },
                span: test_span(),
            }],
            return_ty: ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: test_span(),
        }],
    };

    let validated = ValidatedMir::new(program, empty_validation(&types))
        .expect("filum reduce classification fixture must validate");
    let Lowerability::Rejected(gaps) = classify_runner_lowerability(&validated) else {
        panic!("a filum reduction must be rejected in host script mode");
    };

    let [gap] = gaps.as_slice() else {
        panic!("expected exactly one gap, got {gaps:?}");
    };
    assert!(
        matches!(gap, CapabilityGap::TargetPolicyRejection { .. }),
        "filum reduce is a policy rejection, got {gap:?}"
    );
}

#[test]
fn host_lane_launch_is_dispatchable() {
    assert_eq!(
        runner_dispatch_status(MirRuntimeAbiFamily::RuntimeHostLaneLaunch),
        RunnerDispatchStatus::Implement
    );
}

/// A projected `Ref`/`MutRef` capture cannot keep its address fixed for the
/// whole launch, so the structural verdict refuses it even though the family
/// dispatches. An identical launch with unprojected captures is capable.
#[test]
fn host_lane_projected_reference_capture_is_a_gap() {
    use MirHostLaneCaptureMode as Mode;
    let types = TypeTable::new();
    let lane = ty(&types, Primitive::Int);
    let boolean = ty(&types, Primitive::Bool);
    let vacuum = ty(&types, Primitive::Void);
    let span = test_span();
    let param = |id, mode| MirParam {
        local: MirLocalId(id),
        name: None,
        ty: if id == 0 { lane } else { boolean },
        mode,
        span,
    };
    let local = MirLocal {
        id: MirLocalId(0),
        name: None,
        ty: boolean,
        mutable: true,
        span,
    };
    let body = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            param(0, MirParamMode::Owned),
            param(1, MirParamMode::MutRef),
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span,
    };
    let projected_capture = MirOperand::Place(MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::SharedCell],
    });
    let call = |capture: MirOperand| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch {
                    body: MirFunctionId(1),
                    captures: vec![Mode::MutRef],
                    min_parallel_lanes: 1,
                }),
                args: vec![MirOperand::Constant(MirConstant::Int(3)), capture],
                return_ty: vacuum,
            },
        },
        span,
    };
    let caller = |statement: MirStatement| MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![local.clone()],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![statement],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span,
    };
    let program = MirProgram {
        functions: vec![caller(call(projected_capture)), body.clone()],
    };
    let validated = ValidatedMir::new(program, empty_validation(&types))
        .expect("projected capture fixture must validate");
    let Lowerability::Rejected(gaps) = classify_runner_lowerability(&validated) else {
        panic!("a projected host lane reference capture must be rejected");
    };
    let [gap] = gaps.as_slice() else {
        panic!("expected exactly one gap, got {gaps:?}");
    };
    assert_eq!(
        gap.shape(),
        "projected host lane reference capture",
        "unexpected gap shape, got {gap:?}"
    );

    // The same launch with an unprojected capture place is capable: the family
    // itself dispatches and only the projected shape is refused.
    let program = MirProgram {
        functions: vec![
            caller(call(MirOperand::Place(MirPlace::local(MirLocalId(0))))),
            body,
        ],
    };
    let validated = ValidatedMir::new(program, empty_validation(&types))
        .expect("unprojected capture fixture must validate");
    assert_eq!(
        classify_runner_lowerability(&validated),
        Lowerability::Capable,
        "unprojected host lane captures must be capable"
    );
}
