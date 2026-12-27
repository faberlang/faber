use super::*;
use crate::grid_recipe::{GridForm, grid_form, grid_operands};
use crate::lane::{LaneKernel, ReducedRead, single_lane_stage};
use crate::{LowerError, RefusalClass};
use radix_kir::build::ProgramBuilder;
use radix_kir::capability::Feature;
use radix_kir::printer::Printer;
use radix_kir::{KernelTier, ScalarType, SpanReason, StageSpan, Target, ValidationError};
use radix_kir_clif::kir::ClifPrinter;
use radix_kir_oracle::{Buffer, Memory, run};
use radix_mir::{MirBinOp, MirCallee, MirUnOp, MirValue, MirValueId, MirValueKind};

fn tail_fixture(
    op: MirReduceOp,
    integer: bool,
) -> (KernelEmission, CollectionKernelPlan, TypeTable, MirFunction) {
    tail_fixture_with_neg_source(op, integer, MirTempId(2))
}

fn tail_fixture_with_neg_source(
    op: MirReduceOp,
    integer: bool,
    neg_source: MirTempId,
) -> (KernelEmission, CollectionKernelPlan, TypeTable, MirFunction) {
    let (mut emission, mut plan, mut types, mut helper) =
        reduction_conversion_emission(op, true, false);
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i64_id = types.primitive(Primitive::Int);
    let scalar_id = if integer { i64_id } else { f32_id };
    let scalar = MirType::semantic(scalar_id);
    let input_shape = types.intern_index(IndexExpr::Literal(5));
    let out_shape = types.intern_index(IndexExpr::Literal(3));
    let input_tensor = MirType::semantic(types.tensor_with_shape(scalar_id, input_shape));
    let out_tensor = MirType::semantic(types.tensor_with_shape(scalar_id, out_shape));
    let function = &mut emission.function;
    for param in &mut function.params {
        param.ty = if param.local == MirLocalId(0) {
            input_tensor
        } else {
            out_tensor
        };
    }
    for local in &mut function.locals {
        local.ty = if local.id == MirLocalId(0) {
            input_tensor
        } else {
            out_tensor
        };
    }
    function.temps[0].ty = scalar;
    function.temps.extend((1..=3).map(|id| MirTemp {
        id: MirTempId(id),
        ty: scalar,
        span: function.span,
    }));
    if let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind {
        call.return_ty = scalar;
        if integer && let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic {
            reduce.term_ty = scalar;
        }
    }
    if integer {
        for param in &mut helper.params {
            param.ty = scalar;
        }
        for local in &mut helper.locals {
            local.ty = scalar;
        }
        helper.return_ty = scalar;
        if let CollectionKernelPlan::GridReduce { partial_layout, .. } = &mut plan {
            *partial_layout = crate::kernel_plan::GridReducePartialLayout::for_op(op, 8, 1);
        }
    }
    if op == MirReduceOp::Max || op == MirReduceOp::Min {
        if let MirStatementKind::RuntimeCall { call, .. } =
            &mut function.blocks[0].statements[0].kind
        {
            call.args
                .insert(2, MirOperand::Constant(MirConstant::Float(0.0)));
        }
    }
    let mut statements = vec![function.blocks[0].statements[0].clone()];
    let assign = |place, id, kind| MirStatement {
        kind: MirStatementKind::Assign {
            place,
            value: MirValue {
                id: MirValueId(id),
                kind,
                ty: scalar,
                span: function.span,
            },
        },
        span: function.span,
    };
    statements.push(assign(
        MirPlace::temp(MirTempId(1)),
        0,
        MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
    ));
    statements.push(assign(
        MirPlace::temp(MirTempId(2)),
        1,
        MirValueKind::Binary {
            op: MirBinOp::Mul,
            lhs: MirOperand::Temp(MirTempId(1)),
            rhs: MirOperand::Constant(if integer {
                MirConstant::Int(2)
            } else {
                MirConstant::Float(2.0)
            }),
        },
    ));
    statements.push(assign(
        MirPlace::temp(MirTempId(3)),
        2,
        MirValueKind::Unary {
            op: MirUnOp::Neg,
            operand: MirOperand::Temp(neg_source),
        },
    ));
    for (index, source) in [1, 2, 3].into_iter().enumerate() {
        statements.push(assign(
            MirPlace {
                base: MirPlaceBase::Local(MirLocalId(1)),
                projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                    MirConstant::Int(index as i64),
                ))],
            },
            (index + 3) as u32,
            MirValueKind::Operand(MirOperand::Temp(MirTempId(source))),
        ));
    }
    function.blocks[0].statements = statements;
    function.blocks[0].terminator.kind = MirTerminatorKind::Return(None);
    emission.signature.input.element_ty = scalar;
    emission.signature.output.element_ty = scalar;
    emission.signature.output.element_count = 3;
    (emission, plan, types, helper)
}

fn tail_lowering(
    op: MirReduceOp,
    integer: bool,
    target: &Target,
) -> (
    Vec<radix_kir::Program>,
    BTreeMap<u32, ScalarType>,
    (usize, usize),
) {
    tail_lowering_with_neg_source(op, integer, target, MirTempId(2))
}

fn tail_lowering_with_neg_source(
    op: MirReduceOp,
    integer: bool,
    target: &Target,
    neg_source: MirTempId,
) -> (
    Vec<radix_kir::Program>,
    BTreeMap<u32, ScalarType>,
    (usize, usize),
) {
    let (emission, plan, types, helper) = tail_fixture_with_neg_source(op, integer, neg_source);
    let context = MirValidationContext::new(&types);
    let functions = [emission.function.clone(), helper];
    let GridForm::Tail {
        operands,
        at,
        destination,
    } = grid_form(&emission, &plan, &functions, &context).expect("reduce-then-tail form")
    else {
        panic!("expected a tail")
    };
    assert_eq!(at, (0, 0));
    assert_eq!(destination, MirPlace::temp(MirTempId(0)));
    assert_eq!(operands.out_index, super::super::OutOperand::Scratch);
    let scalar_elem = if integer {
        ScalarType::I64
    } else {
        ScalarType::F32
    };
    let elems = BTreeMap::from([(0, scalar_elem), (1, scalar_elem)]);
    let spec = crate::grid_recipe::grid_spec(
        "reduce_tail",
        &operands,
        &elems,
        Determinism::Bounded,
        target,
    )
    .expect("scratch reduction spec");
    assert_eq!(spec.output_elem, scalar_elem);
    assert_eq!(spec.out_index, crate::grid_reduce::OutIndex::Scratch);
    let fold_stages = crate::grid_reduce::build(&spec, target, KernelTier::Default)
        .expect("fold program")
        .stages
        .len();
    let kernel = LaneKernel {
        name: "reduce_tail",
        function: &emission.function,
        signature: &emission.signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let programs = crate::reduce_tail::lower_reduce_tail(
        &kernel,
        &operands,
        at,
        &elems,
        target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("lower reduce tail");
    assert_eq!(
        programs[0].stages.len(),
        fold_stages + 1,
        "fold stages plus one tail stage"
    );
    (programs, elems, at)
}

#[test]
fn float_sum_tail_builds_prints_and_runs_on_the_oracle() {
    let (programs, _, _) = tail_lowering(MirReduceOp::Sum, false, &Target::metal());
    let program = &programs[0];
    assert_eq!(
        program.stages.len(),
        2,
        "one single-pass fold stage plus one tail stage"
    );
    assert!(
        program
            .scratch
            .iter()
            .any(|scratch| scratch.name == "grid_reduced")
    );
    for (printer, target) in [
        (None, Target::metal()),
        (None, Target::nvptx_sm80()),
        (None, Target::amdgcn_gfx942()),
        (Some(&ClifPrinter as &dyn Printer), Target::cranelift()),
    ] {
        let (target_programs, _, _) = tail_lowering(MirReduceOp::Sum, false, &target);
        radix_kir::validate(&target_programs[0], &target)
            .unwrap_or_else(|error| panic!("{}: {error:?}", target.id));
        if let Some(printer) = printer {
            printer
                .print(&target_programs[0], &target)
                .expect("target printing");
        }
    }

    let (cpu_programs, _, _) = tail_lowering(MirReduceOp::Sum, false, &Target::cranelift());
    let input = [1.25_f32, -2.0, 3.5, 4.0, -0.75];
    let sum = input.iter().sum::<f32>();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&input))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 3))
        .with_extent("b0", 0, input.len() as u64);
    run(&cpu_programs[0], &mut memory).expect("oracle executes reduce tail");
    let actual = memory.buffer("b1").unwrap().f32s();
    let expected = [sum, sum * 2.0, -sum * 2.0];
    for (actual, expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-4, "{actual} != {expected}");
    }
}

#[test]
fn max_with_coalesce_and_integer_sum_tails_build_and_print() {
    for (op, integer, neg_source) in [
        (MirReduceOp::Max, false, MirTempId(2)),
        // Negating `t1` directly avoids an unproven `t1 * 2` wide intermediate in `Neg`.
        (MirReduceOp::Sum, true, MirTempId(1)),
    ] {
        for (printer, target) in [
            (None, Target::metal()),
            (None, Target::nvptx_sm80()),
            (None, Target::amdgcn_gfx942()),
            (Some(&ClifPrinter as &dyn Printer), Target::cranelift()),
        ] {
            let (programs, _, _) = tail_lowering_with_neg_source(op, integer, &target, neg_source);
            assert!(
                programs[0]
                    .scratch
                    .iter()
                    .any(|scratch| scratch.name == "grid_reduced")
            );
            radix_kir::validate(&programs[0], &target)
                .unwrap_or_else(|error| panic!("{op:?}, {target:?}: {error:?}"));
            if let Some(printer) = printer {
                printer
                    .print(&programs[0], &target)
                    .unwrap_or_else(|error| panic!("{op:?}, {target:?}: {error}"));
            }
        }
    }
}

#[test]
fn a_bound_coalesce_constant_before_the_reduction_keeps_the_tail_form() {
    // A max/min `coalesce` identity reaches the reduction through a bound float constant, which is
    // data of the fold, not tail work.
    let (mut emission, plan, types, helper) = tail_fixture(MirReduceOp::Max, false);
    let function = &mut emission.function;
    let ty = function.temps[0].ty;
    let span = function.span;
    function.temps.push(MirTemp {
        id: MirTempId(4),
        ty,
        span,
    });
    function.blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(4)),
                value: MirValue {
                    id: MirValueId(7),
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
                    ty,
                    span,
                },
            },
            span,
        },
    );
    let context = MirValidationContext::new(&types);
    let functions = [emission.function.clone(), helper];
    let GridForm::Tail { at, .. } =
        grid_form(&emission, &plan, &functions, &context).expect("reduce-then-tail form")
    else {
        panic!("expected a tail")
    };
    assert_eq!(at, (0, 1));
    assert_eq!(
        grid_operands(&emission, &plan, &functions, &context).unwrap_err(),
        LowerError::NotYet {
            recipe: "a grid reduction inside a larger kernel body"
        }
    );
}

#[test]
fn a_typed_local_of_the_coalesce_constant_before_the_reduction_keeps_the_tail_form() {
    // A typed `f32` local of the `coalesce` identity is a whole-slot copy of the
    // constant's typed temp: two bindings of fold data, not tail work.
    let (mut emission, plan, types, helper) = tail_fixture(MirReduceOp::Max, false);
    let function = &mut emission.function;
    let ty = function.temps[0].ty;
    let span = function.span;
    let local = MirLocalId(2);
    function.locals.push(MirLocal {
        id: local,
        name: None,
        ty,
        mutable: false,
        span,
    });
    function.temps.push(MirTemp {
        id: MirTempId(4),
        ty,
        span,
    });
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        panic!("the fixture starts with the reduction")
    };
    call.args[2] = MirOperand::Place(MirPlace::local(local));
    let assign = |place, id, kind| MirStatement {
        kind: MirStatementKind::Assign {
            place,
            value: MirValue {
                id: MirValueId(id),
                kind,
                ty,
                span,
            },
        },
        span,
    };
    function.blocks[0].statements.insert(
        0,
        assign(
            MirPlace::local(local),
            8,
            MirValueKind::Operand(MirOperand::Temp(MirTempId(4))),
        ),
    );
    function.blocks[0].statements.insert(
        0,
        assign(
            MirPlace::temp(MirTempId(4)),
            7,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
        ),
    );
    let context = MirValidationContext::new(&types);
    let functions = [emission.function.clone(), helper];
    let GridForm::Tail { operands, at, .. } =
        grid_form(&emission, &plan, &functions, &context).expect("reduce-then-tail form")
    else {
        panic!("expected a tail")
    };
    assert_eq!(at, (0, 2));
    assert_eq!(
        grid_operands(&emission, &plan, &functions, &context).unwrap_err(),
        LowerError::NotYet {
            recipe: "a grid reduction inside a larger kernel body"
        }
    );

    let kernel = LaneKernel {
        name: "typed_coalesce_tail",
        function: &emission.function,
        signature: &emission.signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::F32)]);
    let programs = crate::reduce_tail::lower_reduce_tail(
        &kernel,
        &operands,
        at,
        &elems,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("typed coalesce tail lowers");
    // A max tail's grid fold stage is beyond the oracle, so this checks the
    // lowered program's shape and its CPU printing; the behavior case runs it.
    assert!(
        programs[0]
            .scratch
            .iter()
            .any(|scratch| scratch.name == "grid_reduced")
    );
    ClifPrinter
        .print(&programs[0], &Target::cranelift())
        .expect("typed coalesce tail prints");
}

#[test]
fn a_typed_local_of_a_computed_value_before_the_reduction_still_refuses() {
    // Only fold data crosses the pre-reduction prefix: a local computed from it
    // is work the reduction does not carry.
    let (mut emission, plan, types, helper) = tail_fixture(MirReduceOp::Max, false);
    let function = &mut emission.function;
    let ty = function.temps[0].ty;
    let span = function.span;
    let local = MirLocalId(2);
    function.locals.push(MirLocal {
        id: local,
        name: None,
        ty,
        mutable: false,
        span,
    });
    function.temps.push(MirTemp {
        id: MirTempId(4),
        ty,
        span,
    });
    function.blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(local),
                value: MirValue {
                    id: MirValueId(8),
                    kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(4))),
                    ty,
                    span,
                },
            },
            span,
        },
    );
    function.blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(4)),
                value: MirValue {
                    id: MirValueId(7),
                    kind: MirValueKind::Binary {
                        op: MirBinOp::Mul,
                        lhs: MirOperand::Constant(MirConstant::Float(0.0)),
                        rhs: MirOperand::Constant(MirConstant::Float(2.0)),
                    },
                    ty,
                    span,
                },
            },
            span,
        },
    );
    let context = MirValidationContext::new(&types);
    let functions = [emission.function.clone(), helper];
    assert_eq!(
        grid_form(&emission, &plan, &functions, &context).unwrap_err(),
        LowerError::NotYet {
            recipe: "a grid reduction inside a larger kernel body"
        }
    );
}

#[test]
fn integer_sum_tail_negating_product_refuses_wide_integer_carrier() {
    let (emission, plan, types, helper) = tail_fixture(MirReduceOp::Sum, true);
    let context = MirValidationContext::new(&types);
    let functions = [emission.function.clone(), helper];
    let GridForm::Tail { operands, at, .. } =
        grid_form(&emission, &plan, &functions, &context).expect("reduce-then-tail form")
    else {
        panic!("expected a tail")
    };
    let elems = BTreeMap::from([(0, ScalarType::I64), (1, ScalarType::I64)]);
    let kernel = LaneKernel {
        name: "reduce_tail",
        function: &emission.function,
        signature: &emission.signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };

    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let spec = crate::grid_recipe::grid_spec(
            "reduce_tail",
            &operands,
            &elems,
            Determinism::Bounded,
            &target,
        )
        .expect("scratch reduction spec");
        assert_eq!(
            crate::reduce_tail::lower_reduce_tail(
                &kernel,
                &operands,
                at,
                &elems,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .unwrap_err(),
            LowerError::NotYet {
                recipe: "a grid reduction tail program rejected by KIR validation",
            }
        );

        let mut builder = ProgramBuilder::new(kernel.name, &target, KernelTier::Default);
        builder.determinism(Determinism::Bounded);
        crate::grid_reduce::build_into_with_tier(&spec, &mut builder, &target, KernelTier::Default)
            .expect("fold stages");
        let (tail, launch) = single_lane_stage(
            &kernel,
            ReducedRead {
                at,
                scalar: ScalarType::I64,
            },
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect("single-lane tail stage");
        builder.stage(tail, launch);
        builder.span(StageSpan::First {
            reason: SpanReason::Staged,
        });
        let program = builder.build();

        let validation_errors =
            radix_kir::validate(&program, &target).expect_err("KIR validation must refuse");
        assert!(
            validation_errors.iter().any(|error| matches!(
                error,
                ValidationError::Unsupported { missing, .. }
                    if missing
                        .iter()
                        .any(|requirement| requirement.feature == Feature::WideIntegerCarrier)
            )),
            "{}: expected WideIntegerCarrier validation refusal, got {validation_errors:?}",
            target.id
        );
    }
}

#[test]
fn reduce_tail_refusals_keep_their_error_identities() {
    let (emission, plan, types, helper) = tail_fixture(MirReduceOp::Sum, false);
    let context = MirValidationContext::new(&types);
    let functions = [emission.function.clone(), helper];
    let GridForm::Tail {
        mut operands, at, ..
    } = grid_form(&emission, &plan, &functions, &context).unwrap()
    else {
        panic!()
    };
    let kernel = LaneKernel {
        name: "refused_tail",
        function: &emission.function,
        signature: &emission.signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::F32)]);
    let expected = |recipe| LowerError::NotYet { recipe };
    let wgsl_programs = crate::reduce_tail::lower_reduce_tail(
        &kernel,
        &operands,
        at,
        &elems,
        &Target::wgsl(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("WGSL float sum tail lowers");
    radix_kir::validate(&wgsl_programs[0], &Target::wgsl()).expect("WGSL float sum tail validates");
    operands.group = Some(crate::scan::ScanGroup { axes: Vec::new() });
    assert_eq!(
        crate::reduce_tail::lower_reduce_tail(
            &kernel,
            &operands,
            at,
            &elems,
            &Target::metal(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_err(),
        expected("a grouped or arg grid reduction followed by more body")
    );
    operands.group = None;
    operands.op = MirReduceOp::ArgMax;
    assert_eq!(
        crate::reduce_tail::lower_reduce_tail(
            &kernel,
            &operands,
            at,
            &elems,
            &Target::metal(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_err(),
        expected("a grouped or arg grid reduction followed by more body")
    );

    operands.group = None;
    operands.op = MirReduceOp::Sum;
    let mut narrow = emission.clone();
    let mut narrow_types = types.clone();
    let i16_ty = MirType::semantic(narrow_types.sized_numeric(Primitive::Int, NumericWidth::I16));
    narrow.function.temps[0].ty = i16_ty;
    if let MirStatementKind::RuntimeCall { call, .. } =
        &mut narrow.function.blocks[0].statements[0].kind
    {
        call.return_ty = i16_ty;
    }
    let narrow_context = MirValidationContext::new(&narrow_types);
    let narrow_kernel = LaneKernel {
        function: &narrow.function,
        context: &narrow_context,
        ..kernel
    };
    assert_eq!(
        crate::reduce_tail::lower_reduce_tail(
            &narrow_kernel,
            &operands,
            at,
            &elems,
            &Target::metal(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_err(),
        LowerError::Unsupported {
            form: "a grid reduction result narrower than its fold".into(),
            class: RefusalClass::NotYet,
        },
    );

    let mut unsupported = emission.clone();
    unsupported.function.blocks[0]
        .statements
        .push(MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Value(MirOperand::Constant(MirConstant::Unit)),
                args: Vec::new(),
            },
            span: unsupported.function.span,
        });
    let bad_kernel = LaneKernel {
        function: &unsupported.function,
        ..kernel
    };
    let err = crate::reduce_tail::lower_reduce_tail(
        &bad_kernel,
        &operands,
        at,
        &elems,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_err();
    assert_eq!(
        err,
        LowerError::Unsupported {
            form: "a call statement".into(),
            class: RefusalClass::NotYet,
        }
    );
}

#[test]
fn grid_operands_keeps_the_whole_form_tail_refusal() {
    let (emission, plan, types, helper) = tail_fixture(MirReduceOp::Sum, false);
    let context = MirValidationContext::new(&types);
    let functions = [emission.function.clone(), helper];
    assert_eq!(
        grid_operands(&emission, &plan, &functions, &context).unwrap_err(),
        LowerError::NotYet {
            recipe: "a grid reduction inside a larger kernel body"
        }
    );
}

#[test]
fn grid_form_tail_errors_do_not_leak_into_grid_operands() {
    let (emission, plan, types, _helper) = tail_fixture(MirReduceOp::Sum, false);
    let context = MirValidationContext::new(&types);
    let functions = [emission.function.clone()];
    assert_eq!(
        grid_form(&emission, &plan, &functions, &context).unwrap_err(),
        LowerError::Shape {
            reason: "the reduction's term helper is not in the program",
            class: RefusalClass::Internal,
        }
    );
    assert_eq!(
        grid_operands(&emission, &plan, &functions, &context).unwrap_err(),
        LowerError::NotYet {
            recipe: "a grid reduction inside a larger kernel body"
        }
    );
}

#[test]
fn grid_form_refuses_arg_reduction_tails_by_identity() {
    for op in [MirReduceOp::ArgMax, MirReduceOp::ArgMin] {
        let (mut emission, plan, types, helper) = tail_fixture(op, false);
        let i64_id = types.primitive(Primitive::Int);
        let i64_ty = MirType::semantic(i64_id);
        if let MirStatementKind::RuntimeCall { call, .. } =
            &mut emission.function.blocks[0].statements[0].kind
        {
            call.return_ty = i64_ty;
        }
        let context = MirValidationContext::new(&types);
        let functions = [emission.function.clone(), helper];
        assert_eq!(
            grid_form(&emission, &plan, &functions, &context).unwrap_err(),
            LowerError::NotYet {
                recipe: "a grouped or arg grid reduction followed by more body"
            }
        );
    }
}

#[test]
fn grid_form_refuses_grouped_tail_before_key_capture_analysis() {
    let (mut emission, mut plan, mut types, helper) = tail_fixture(MirReduceOp::Sum, false);
    let scalar = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    if let MirStatementKind::RuntimeCall { call, .. } =
        &mut emission.function.blocks[0].statements[0].kind
        && let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic
    {
        reduce.group = Some(radix_mir::MirFilumGroupOp {
            dimensions: vec![3],
            result_element_ty: scalar,
            keys: vec![radix_mir::MirFilumGroupKey {
                captures: 1,
                key_ty: scalar,
            }],
        });
    } else {
        panic!("expected reduction");
    }
    if let CollectionKernelPlan::GridReduce { group_shape, .. } = &mut plan {
        *group_shape = Some(vec![3]);
    } else {
        panic!("expected grid plan");
    }
    let context = MirValidationContext::new(&types);
    let functions = [emission.function.clone(), helper];
    assert_eq!(
        grid_form(&emission, &plan, &functions, &context).unwrap_err(),
        LowerError::NotYet {
            recipe: "a grouped or arg grid reduction followed by more body"
        }
    );
}
