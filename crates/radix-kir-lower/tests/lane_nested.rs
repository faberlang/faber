//! Nested-workgroup lane plan refusals and barrier-uniformity validation.
//!
//! Hand-built MIR checks that plans without a reduction site are refused by
//! identity; a synthetic KIR barrier checks the validator's non-uniform hazard.

mod common;

use common::mir_kernel::{Body, Types, int};
use radix_kir::build::expr;
use radix_kir::ir::{CompareOp, FaultRecord, Stmt};
use radix_kir::program::KernelDomain;
use radix_kir::validate::ControlHazard;
use radix_kir::{
    Determinism, Expr, FAULT_FATAL_ARITHMETIC, KernelTier, Launch, Program, Size, Target,
    ValidationError,
};
use radix_kir_lower::lane::{LaneKernel, lower_lane_kernel, lower_spanned_lane_kernel};
use radix_kir_lower::{LowerError, RefusalClass};
use radix_lexer::Span;
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirFilumForm, MirFilumGroupOp, MirFilumReduceOp,
    MirFunction, MirFunctionId, MirInterner, MirIntrinsic, MirKernelBuiltin, MirKernelBuiltinInput,
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirLocal, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirPlaceBase, MirProjection, MirReduceOp, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue,
    MirValueId, MirValueKind, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive};

/// One outer coordinate per cell, and one workgroup per coordinate.
const DOMAIN: u64 = 64;

const INPUT: u32 = 0;
const OUTPUT: u32 = 1;
const LANE: u32 = 2;
const DIVISOR: u32 = 3;

const WIDTH: u32 = 256;

/// What the body computes.
#[derive(Clone, Copy)]
enum Shape {
    /// `out[lane] = in[lane] * 2`, one `i64` cell.
    Copy,
    /// `out[lane] = in[lane] / divisor`, a scalar parameter on binding 2.
    Divide,
    /// `out[lane] = in[lane]` into an `i8` trapping cell.
    Narrow,
}

/// Lower the hand-built kernel `shape` for `target`; `nested` is the plan's
/// cooperative width. `spanned` selects the spanned lowering.
fn lower(
    shape: Shape,
    nested: Option<u32>,
    spanned: bool,
    target: &Target,
) -> Result<Program, LowerError> {
    let mut types = Types::new();
    let int_ty = types.int();
    let out_ty = match shape {
        Shape::Narrow => types.sized(NumericWidth::I8),
        _ => int_ty,
    };
    let tensor_of = |types: &mut Types, elem| {
        let axis = types.table.intern_index(IndexExpr::Literal(DOMAIN));
        types.table.tensor_with_shape(elem, axis)
    };
    let in_tensor = tensor_of(&mut types, int_ty);
    let out_tensor = tensor_of(&mut types, out_ty);
    let lane = MirOperand::Place(MirPlace::local(MirLocalId(LANE)));
    let cell = |param| MirPlace {
        base: MirPlaceBase::Local(MirLocalId(param)),
        projections: vec![MirProjection::ProvenIndex(lane.clone())],
    };
    let mut body = Body::new();
    match shape {
        Shape::Copy => body.binary(
            cell(OUTPUT),
            int_ty,
            MirBinOp::Mul,
            MirOperand::Place(cell(INPUT)),
            int(2),
        ),
        Shape::Divide => body.binary(
            cell(OUTPUT),
            int_ty,
            MirBinOp::Div,
            MirOperand::Place(cell(INPUT)),
            MirOperand::Place(MirPlace::local(MirLocalId(DIVISOR))),
        ),
        Shape::Narrow => body.copy(cell(OUTPUT), out_ty, MirOperand::Place(cell(INPUT))),
    }
    let mir = |ty| MirType::semantic(ty);
    let mut params = vec![
        MirParam {
            local: MirLocalId(INPUT),
            name: None,
            ty: mir(in_tensor),
            mode: MirParamMode::Owned,
            span: Span::default(),
        },
        MirParam {
            local: MirLocalId(OUTPUT),
            name: None,
            ty: mir(out_tensor),
            mode: MirParamMode::Owned,
            span: Span::default(),
        },
        MirParam {
            local: MirLocalId(LANE),
            name: None,
            ty: mir(int_ty),
            mode: MirParamMode::Owned,
            span: Span::default(),
        },
    ];
    if matches!(shape, Shape::Divide) {
        params.push(MirParam {
            local: MirLocalId(DIVISOR),
            name: None,
            ty: mir(int_ty),
            mode: MirParamMode::Owned,
            span: Span::default(),
        });
    }
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals: body.locals,
        temps: body.temps,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: body.statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: mir(types.table.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let resource = |binding, role, access, local: u32, element, count| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: mir(element),
        element_count: count,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let mut extra_inputs = vec![];
    if matches!(shape, Shape::Divide) {
        extra_inputs.push(resource(
            2,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            DIVISOR,
            int_ty,
            1,
        ));
    }
    let signature = MirKernelSignature {
        function: function.id,
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            INPUT,
            int_ty,
            DOMAIN,
        ),
        extra_inputs,
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            OUTPUT,
            out_ty,
            DOMAIN,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: vec![MirKernelBuiltinInput {
            local: MirLocalId(LANE),
            source_name: None,
            builtin: MirKernelBuiltin::GlobalInvocationX,
            ty: mir(int_ty),
        }],
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: DOMAIN,
            y: 1,
            z: 1,
        },
    };
    let mut context = MirValidationContext::new(&types.table);
    context.interner = MirInterner::Borrowed(&types.interner);
    let kernel = LaneKernel {
        name: "nested",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: nested,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    if spanned {
        lower_spanned_lane_kernel(&kernel, target, KernelTier::Default, Determinism::default())
    } else {
        lower_lane_kernel(&kernel, target, KernelTier::Default, Determinism::default())
    }
}

#[test]
fn a_nested_plan_without_a_reduce_is_refused_by_identity() {
    for target in [Target::cranelift(), Target::metal()] {
        assert_eq!(
            lower(Shape::Copy, Some(WIDTH), false, &target).unwrap_err(),
            LowerError::Unsupported {
                form: "a nested-workgroup plan with no nested reduction".into(),
                class: RefusalClass::NotYet,
            }
        );
    }
}

#[test]
fn a_faulting_body_without_a_nested_reduction_site_is_refused() {
    for target in [Target::cranelift(), Target::metal()] {
        assert_eq!(
            lower(Shape::Divide, Some(WIDTH), false, &target).unwrap_err(),
            LowerError::Unsupported {
                form: "a nested-workgroup plan with no nested reduction".into(),
                class: RefusalClass::NotYet,
            }
        );
    }
}

#[test]
fn a_narrowing_store_without_a_nested_reduction_site_is_refused() {
    for target in [Target::cranelift(), Target::metal()] {
        assert_eq!(
            lower(Shape::Narrow, Some(WIDTH), false, &target).unwrap_err(),
            LowerError::Unsupported {
                form: "a nested-workgroup plan with no nested reduction".into(),
                class: RefusalClass::NotYet,
            }
        );
    }
}

#[test]
fn nested_forms_are_refused_by_form_identity() {
    let target = Target::cranelift();
    assert_eq!(
        lower(Shape::Copy, Some(3), false, &target)
            .expect_err("a width that is not a power of two is refused"),
        LowerError::Unsupported {
            form: "a nested workgroup width that is not a power of two".into(),
            class: RefusalClass::Internal,
        }
    );
    assert_eq!(
        lower(Shape::Copy, Some(WIDTH), true, &target)
            .expect_err("nested workgroups are not spanned"),
        LowerError::Unsupported {
            form: "a spanned nested-workgroup lane launch".into(),
            class: RefusalClass::NotYet,
        }
    );
}

#[test]
fn a_grouped_nested_reduction_is_refused_by_identity() {
    for target in [Target::cranelift(), Target::metal()] {
        let mut types = Types::new();
        let int_ty = types.int();
        let axis = types.table.intern_index(IndexExpr::Literal(DOMAIN));
        let in_tensor = types.table.tensor_with_shape(int_ty, axis);
        let out_tensor = types.table.tensor_with_shape(int_ty, axis);
        let scalar = MirType::semantic(int_ty);
        let reduce = MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(3))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::ThreadReduce(MirFilumReduceOp {
                        virtual_domain: None,
                        ordered: false,
                        op: MirReduceOp::Sum,
                        form: MirFilumForm::Nested,
                        filum_binder: None,
                        term_binder: MirLocalId(0),
                        term_binder_name: None,
                        coordinates: Vec::new(),
                        lane_width: WIDTH,
                        term_body: Vec::new(),
                        term_captures: None,
                        term_result: MirLocalId(0),
                        term_ty: scalar,
                        group: Some(MirFilumGroupOp {
                            dimensions: vec![1],
                            result_element_ty: scalar,
                            keys: Vec::new(),
                        }),
                    }),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(INPUT)))],
                    return_ty: scalar,
                },
            },
            span: Span::default(),
        };
        let store = MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace {
                    base: MirPlaceBase::Local(MirLocalId(OUTPUT)),
                    projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                        MirConstant::Int(0),
                    ))],
                },
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(3)))),
                    ty: scalar,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        };
        let mir = |ty| MirType::semantic(ty);
        let function = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![
                MirParam {
                    local: MirLocalId(INPUT),
                    name: None,
                    ty: mir(in_tensor),
                    mode: MirParamMode::Owned,
                    span: Span::default(),
                },
                MirParam {
                    local: MirLocalId(OUTPUT),
                    name: None,
                    ty: mir(out_tensor),
                    mode: MirParamMode::Owned,
                    span: Span::default(),
                },
            ],
            locals: vec![MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: scalar,
                mutable: true,
                span: Span::default(),
            }],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![reduce, store],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: mir(types.table.primitive(Primitive::Void)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        };
        let resource = |binding, role, access, local: u32, element, count| MirKernelResource {
            group: 0,
            binding,
            kind: MirKernelResourceKind::StorageBuffer,
            role,
            access,
            element_ty: mir(element),
            element_count: count,
            source_local: Some(MirLocalId(local)),
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        };
        let signature = MirKernelSignature {
            function: MirFunctionId(0),
            input: resource(
                0,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::Read,
                INPUT,
                int_ty,
                DOMAIN,
            ),
            extra_inputs: Vec::new(),
            output: resource(
                1,
                MirKernelResourceRole::Output,
                MirKernelResourceAccess::Write,
                OUTPUT,
                int_ty,
                DOMAIN,
            ),
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize {
                x: DOMAIN,
                y: 1,
                z: 1,
            },
        };
        let mut context = MirValidationContext::new(&types.table);
        context.interner = MirInterner::Borrowed(&types.interner);
        let kernel = LaneKernel {
            name: "grouped_nested",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 1,
            nested_workgroup: Some(WIDTH),
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        assert_eq!(
            lower_lane_kernel(
                &kernel,
                &target,
                KernelTier::Default,
                Determinism::default()
            )
            .unwrap_err(),
            LowerError::Unsupported {
                form: "a grouped nested reduction".into(),
                class: RefusalClass::NotYet,
            }
        );
    }
}

#[test]
fn a_barrier_after_a_thread_conditional_exit_is_not_uniform() {
    let block: radix_kir::Block = vec![
        Stmt::If {
            cond: Expr::compare(CompareOp::Eq, expr::thread_x(), expr::lit_u32(0)),
            then_block: vec![Stmt::Return],
            else_block: Vec::new(),
        },
        Stmt::Barrier,
        Stmt::Fault(FaultRecord {
            code: FAULT_FATAL_ARITHMETIC,
            detail: None,
        }),
    ];
    let stage = radix_kir::Kernel {
        signature: Vec::new(),
        domain: KernelDomain::Cooperative,
        name: "barrier_after_exit".to_owned(),
        params: Vec::new(),
        shared: Vec::new(),
        private: Vec::new(),
        body: block,
        assumptions: Vec::new(),
    };
    let target = Target::metal();
    let mut builder =
        radix_kir::build::ProgramBuilder::new("barrier_after_exit", &target, KernelTier::Default);
    builder.stage(
        stage,
        Launch::linear(Size::lit(u64::from(WIDTH)), Size::lit(1)),
    );
    let program = builder.build();
    let errors = radix_kir::validate(&program, &target)
        .expect_err("a barrier after a divergent exit is refused");
    assert!(
        errors.iter().any(|error| matches!(
            error,
            ValidationError::BarrierNotUniform {
                hazard: ControlHazard::AfterDivergentExit,
                ..
            }
        )),
        "the barrier is non-uniform: {errors:?}"
    );
}
