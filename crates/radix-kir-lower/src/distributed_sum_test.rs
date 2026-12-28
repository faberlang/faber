//! Declared distributed sums (`MirFilumForm::Declared`): whole-form and tail
//! lowering, cross-target printing (Metal, PTX, AMDGCN, WGSL, Cranelift),
//! oracle execution, and named refusals.

use crate::CollectionKernelPlan;
use crate::KernelEmission;
use crate::LowerError;
use crate::distributed_sum::source_ordinal;
use crate::grid_recipe::{GridForm, grid_form, lower_grid_kernel};
use crate::lane::LaneKernel;
use crate::reduce_tail::lower_reduce_tail;
use radix_kir::printer::Printer;
use radix_kir::{Determinism, KernelTier, ScalarType, Target};
use radix_kir_clif::kir::ClifPrinter;
use radix_kir_oracle::{Buffer, Memory, run};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirFilumCoordinate, MirFilumForm,
    MirFilumGroupKey, MirFilumGroupOp, MirFilumReduceOp, MirFunction, MirFunctionId, MirIntrinsic,
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirLocal, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirPlaceBase, MirProjection, MirReduceOp, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, MirValue, MirValueId, MirValueKind, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};
use std::collections::BTreeMap;

/// A declared `reduce via sum ... let s { return s * 1.5 }` kernel, stored
/// once (whole) or feeding an alias and multi-store arithmetic (tail).
fn declared_sum_emission(tail: bool) -> (KernelEmission, CollectionKernelPlan, TypeTable) {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let int_id = types.primitive(Primitive::Int);
    let vacuum_id = types.primitive(Primitive::Void);
    let f32_ty = MirType::semantic(f32_id);
    let int_ty = MirType::semantic(int_id);
    let vacuum = MirType::semantic(vacuum_id);
    let input_shape = types.intern_index(IndexExpr::Literal(4));
    let output_shape = types.intern_index(IndexExpr::Literal(if tail { 2 } else { 1 }));
    let input_tensor = MirType::semantic(types.tensor_with_shape(f32_id, input_shape));
    let output_tensor = MirType::semantic(types.tensor_with_shape(f32_id, output_shape));
    let span = radix_lexer::Span::default();
    let param = |local, ty, mode| MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode,
        span,
    };
    let local_decl = |id, ty, mutable| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span,
    };
    let out_cell = |index: i64| MirPlace {
        base: MirPlaceBase::Local(MirLocalId(1)),
        projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
            MirConstant::Int(index),
        ))],
    };
    let assign = |place, id, kind, ty| MirStatement {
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
    let reduce = MirFilumReduceOp {
        virtual_domain: None,
        ordered: false,
        op: MirReduceOp::Sum,
        form: MirFilumForm::Declared,
        filum_binder: None,
        term_binder: MirLocalId(3),
        term_binder_name: None,
        coordinates: vec![MirFilumCoordinate {
            local: MirLocalId(2),
            name: None,
        }],
        lane_width: 32,
        term_body: vec![assign(
            MirPlace::local(MirLocalId(4)),
            0,
            MirValueKind::Binary {
                op: MirBinOp::Mul,
                lhs: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                rhs: MirOperand::Constant(MirConstant::Float(1.5)),
            },
            f32_ty,
        )],
        term_captures: None,
        term_result: MirLocalId(4),
        term_ty: f32_ty,
        group: None,
    };
    let mut locals = vec![
        local_decl(0, input_tensor, false),
        local_decl(1, output_tensor, true),
        local_decl(2, int_ty, false),
        local_decl(3, f32_ty, false),
        local_decl(4, f32_ty, true),
        local_decl(5, f32_ty, true),
    ];
    let mut statements = vec![
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(0))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::ThreadReduce(reduce.clone()),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: f32_ty,
                },
            },
            span,
        },
        assign(
            MirPlace::local(MirLocalId(5)),
            1,
            MirValueKind::Operand(MirOperand::Place(MirPlace::temp(MirTempId(0)))),
            f32_ty,
        ),
    ];
    if tail {
        locals.push(local_decl(6, f32_ty, true));
        statements.push(assign(
            MirPlace::local(MirLocalId(6)),
            2,
            MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(5)))),
            f32_ty,
        ));
        statements.push(assign(
            out_cell(0),
            3,
            MirValueKind::Binary {
                op: MirBinOp::Mul,
                lhs: MirOperand::Place(MirPlace::local(MirLocalId(5))),
                rhs: MirOperand::Constant(MirConstant::Float(2.0)),
            },
            f32_ty,
        ));
        statements.push(assign(
            out_cell(1),
            4,
            MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(6)))),
            f32_ty,
        ));
    } else {
        statements.push(assign(
            out_cell(0),
            2,
            MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(5)))),
            f32_ty,
        ));
    }
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            param(0, input_tensor, MirParamMode::Owned),
            param(1, output_tensor, MirParamMode::MutRef),
        ],
        locals,
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: f32_ty,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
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
        is_arena: false,
        shader_stage: None,
        span,
    };
    let resource =
        |binding, role, access, element_ty, element_count, source_local| MirKernelResource {
            group: 0,
            binding,
            kind: MirKernelResourceKind::StorageBuffer,
            role,
            access,
            element_ty,
            element_count,
            source_local,
            source_name: Some(format!("b{binding}")),
            reduced_projection: None,
            class_origin: None,
        };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            f32_ty,
            4,
            Some(MirLocalId(0)),
        ),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            f32_ty,
            if tail { 2 } else { 1 },
            Some(MirLocalId(1)),
        ),
        extra_inputs: Vec::new(),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 32, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let plan = CollectionKernelPlan::from_filum_summa(&reduce, 4).expect("declared sum plan");
    (
        KernelEmission {
            function,
            signature,
            types: None,
        },
        plan,
        types,
    )
}

#[test]
fn declared_sum_lowers_and_prints_across_all_targets_and_runs_on_oracle() {
    for tail in [false, true] {
        let (emission, plan, types) = declared_sum_emission(tail);
        let context = MirValidationContext::new(&types);
        let functions = [emission.function.clone()];
        let form = grid_form(&emission, &plan, &functions, &context)
            .unwrap_or_else(|error| panic!("tail={tail}: {error}"));
        let (operands, at) = match &form {
            GridForm::Whole(operands) => (operands.clone(), None),
            GridForm::Tail { operands, at, .. } => (operands.clone(), Some(*at)),
        };
        assert_eq!(
            source_ordinal(&emission, operands.source.expect("tensor source")),
            Some(0)
        );
        assert!(operands.term.is_some(), "tail={tail}");
        assert_eq!(at.is_some(), tail, "tail={tail}");
        let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::F32)]);
        let lower = |target: &Target| match at {
            None => lower_grid_kernel(
                "declared",
                &operands,
                &elems,
                target,
                KernelTier::Default,
                Determinism::Bounded,
            ),
            Some(at) => {
                let kernel = LaneKernel {
                    name: "declared",
                    function: &emission.function,
                    signature: &emission.signature,
                    context: &context,
                    domain: Some(0),
                    rank: operands.rank,
                    nested_workgroup: None,
                    functions: &[],
                    recoverable: &[],
                    checked_slots: &[],
                };
                lower_reduce_tail(
                    &kernel,
                    &operands,
                    at,
                    &elems,
                    target,
                    KernelTier::Default,
                    Determinism::Bounded,
                )
            }
        };

        for (printer, target) in [
            (None, Target::metal()),
            (None, Target::nvptx_sm80()),
            (None, Target::amdgcn_gfx942()),
            (Some(&ClifPrinter as &dyn Printer), Target::cranelift()),
        ] {
            let programs = lower(&target)
                .unwrap_or_else(|error| panic!("tail={tail}, {}: {error}", target.id));
            assert_eq!(programs.len(), 1, "tail={tail}, {}", target.id);
            assert_eq!(
                programs[0].scratch.iter().any(|s| s.name == "grid_reduced"),
                tail,
                "tail={tail}, {}",
                target.id
            );
            radix_kir::validate(&programs[0], &target)
                .unwrap_or_else(|error| panic!("tail={tail}, {}: {error:?}", target.id));
            if let Some(printer) = printer {
                printer
                    .print(&programs[0], &target)
                    .unwrap_or_else(|error| panic!("tail={tail}, {}: {error}", target.id));
            }
        }

        // WGSL lowers and prints both direct-store and arithmetic-tail declared sums.
        let wgsl_programs = lower(&Target::wgsl())
            .unwrap_or_else(|error| panic!("tail={tail}, wgsl lower: {error}"));
        assert_eq!(wgsl_programs.len(), 1, "tail={tail}, wgsl");
        assert_eq!(
            wgsl_programs[0]
                .scratch
                .iter()
                .any(|s| s.name == "grid_reduced"),
            tail,
            "tail={tail}, wgsl"
        );
        radix_kir::validate(&wgsl_programs[0], &Target::wgsl())
            .unwrap_or_else(|errors| panic!("tail={tail}, wgsl validate: {errors:?}"));

        // Oracle execution verifies numerical agreement for both direct and tail forms.
        let programs = lower(&Target::cranelift()).expect("cranelift program");
        let input = [1.0_f32, 2.0, 3.0, 4.0];
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&input))
            .with_buffer(
                "b1",
                Buffer::zeroed(ScalarType::F32, if tail { 2 } else { 1 }),
            )
            .with_extent("b0", 0, input.len() as u64);
        run(&programs[0], &mut memory).unwrap_or_else(|error| panic!("tail={tail}: {error}"));
        let actual = memory.buffer("b1").unwrap().f32s();
        let total = input.iter().sum::<f32>() * 1.5;
        let expected = if tail {
            vec![total * 2.0, total]
        } else {
            vec![total]
        };
        for (actual, expected) in actual.iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 1e-4,
                "tail={tail}: {actual} != {expected}"
            );
        }
    }
}

#[test]
fn declared_sum_identity_terms_need_no_term_stage() {
    // Both an empty identity term body and a single `term_result = term_binder`
    // forward copy elide the separate term stage.
    for forwarding_copy in [false, true] {
        let (mut emission, plan, types) = declared_sum_emission(false);
        let MirStatementKind::RuntimeCall { call, .. } =
            &mut emission.function.blocks[0].statements[0].kind
        else {
            panic!("expected reduction");
        };
        let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic else {
            panic!("expected thread reduction");
        };
        if forwarding_copy {
            let MirStatementKind::Assign { value, .. } = &mut reduce.term_body[0].kind else {
                panic!("expected assign");
            };
            value.kind =
                MirValueKind::Operand(MirOperand::Place(MirPlace::local(reduce.term_binder)));
        } else {
            reduce.term_body.clear();
            reduce.term_result = reduce.term_binder;
        }
        let context = MirValidationContext::new(&types);
        let functions = [emission.function.clone()];
        let GridForm::Whole(operands) =
            grid_form(&emission, &plan, &functions, &context).expect("identity sum")
        else {
            panic!("expected whole reduction");
        };
        assert!(operands.term.is_none(), "forwarding_copy={forwarding_copy}");
    }
}

#[test]
fn declared_sum_without_coordinate_clause_derives_source_rank() {
    let (mut emission, plan, types) = declared_sum_emission(true);
    if let MirStatementKind::RuntimeCall { call, .. } =
        &mut emission.function.blocks[0].statements[0].kind
        && let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic
    {
        reduce.coordinates.clear();
    } else {
        panic!("expected declared reduction");
    }
    let context = MirValidationContext::new(&types);
    let functions = [emission.function.clone()];
    let GridForm::Tail { operands, .. } =
        grid_form(&emission, &plan, &functions, &context).expect("coordinate-less declared sum")
    else {
        panic!("expected tail form");
    };
    assert_eq!(operands.rank, 1);
    assert!(
        operands
            .term
            .as_ref()
            .is_some_and(|term| term.stage.coords.is_empty())
    );
}

#[test]
fn declared_sum_refusals_keep_named_identities() {
    // 1. Runtime-shaped source.
    {
        let (mut emission, plan, types) = declared_sum_emission(false);
        emission.signature.input.element_count = radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;
        let context = MirValidationContext::new(&types);
        let functions = [emission.function.clone()];
        assert_eq!(
            grid_form(&emission, &plan, &functions, &context).unwrap_err(),
            LowerError::NotYet {
                recipe: "a runtime-shaped declared distributed sum source",
            }
        );
    }

    // 2. Non-Sum op.
    {
        let (mut emission, plan, types) = declared_sum_emission(false);
        if let MirStatementKind::RuntimeCall { call, .. } =
            &mut emission.function.blocks[0].statements[0].kind
            && let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic
        {
            reduce.op = MirReduceOp::Product;
        }
        let context = MirValidationContext::new(&types);
        let functions = [emission.function.clone()];
        assert_eq!(
            grid_form(&emission, &plan, &functions, &context).unwrap_err(),
            LowerError::NotYet {
                recipe: "a declared distributed sum other than a sum",
            }
        );
    }

    // 3. Grouped declared sum.
    {
        let (mut emission, plan, types) = declared_sum_emission(false);
        let f32_ty = emission.signature.input.element_ty;
        if let MirStatementKind::RuntimeCall { call, .. } =
            &mut emission.function.blocks[0].statements[0].kind
            && let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic
        {
            reduce.group = Some(MirFilumGroupOp {
                dimensions: vec![2],
                result_element_ty: f32_ty,
                keys: vec![MirFilumGroupKey {
                    captures: 0,
                    key_ty: f32_ty,
                }],
            });
        }
        let context = MirValidationContext::new(&types);
        let functions = [emission.function.clone()];
        assert_eq!(
            grid_form(&emission, &plan, &functions, &context).unwrap_err(),
            LowerError::NotYet {
                recipe: "a grouped declared distributed sum",
            }
        );
    }

    // 4. Function term.
    {
        let (mut emission, plan, types) = declared_sum_emission(false);
        if let MirStatementKind::RuntimeCall { call, .. } =
            &mut emission.function.blocks[0].statements[0].kind
            && let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic
        {
            reduce.term_captures = Some(0);
        }
        let context = MirValidationContext::new(&types);
        let functions = [emission.function.clone()];
        assert_eq!(
            grid_form(&emission, &plan, &functions, &context).unwrap_err(),
            LowerError::NotYet {
                recipe: "a declared distributed sum term that is a function",
            }
        );
    }

    // 5. Foreign outer-local read inside flat term body.
    {
        let (mut emission, plan, types) = declared_sum_emission(false);
        if let MirStatementKind::RuntimeCall { call, .. } =
            &mut emission.function.blocks[0].statements[0].kind
            && let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic
            && let MirStatementKind::Assign { value, .. } = &mut reduce.term_body[0].kind
            && let MirValueKind::Binary { rhs, .. } = &mut value.kind
        {
            // Local 5 is an outer kernel local, not a term parameter or term-local write.
            *rhs = MirOperand::Place(MirPlace::local(MirLocalId(5)));
        }
        let context = MirValidationContext::new(&types);
        let functions = [emission.function.clone()];
        assert_eq!(
            grid_form(&emission, &plan, &functions, &context).unwrap_err(),
            LowerError::NotYet {
                recipe: "a declared distributed sum term referencing an outer local",
            }
        );
    }

    // 6. Tail with its own lane loop (nested workgroup or lane builtin read).
    {
        let (emission, plan, types) = declared_sum_emission(true);
        let context = MirValidationContext::new(&types);
        let functions = [emission.function.clone()];
        let GridForm::Tail { operands, at, .. } =
            grid_form(&emission, &plan, &functions, &context).expect("tail form")
        else {
            panic!("expected tail form");
        };
        let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::F32)]);
        let kernel = LaneKernel {
            name: "declared_nested_tail",
            function: &emission.function,
            signature: &emission.signature,
            context: &context,
            domain: Some(0),
            rank: operands.rank,
            nested_workgroup: Some(32),
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        assert_eq!(
            lower_reduce_tail(
                &kernel,
                &operands,
                at,
                &elems,
                &Target::metal(),
                KernelTier::Default,
                Determinism::Bounded,
            )
            .unwrap_err(),
            LowerError::NotYet {
                recipe: "a grid reduction tail with its own lane loop",
            }
        );
    }
}

#[test]
fn declared_sum_captures_read_only_tensor_and_refuses_writable_tensor() {
    let (mut emission, plan, types) = declared_sum_emission(false);
    let mut param = emission.function.params[0].clone();
    param.local = MirLocalId(6);
    emission.function.params.push(param);
    let mut local = emission.function.locals[0].clone();
    local.id = MirLocalId(6);
    emission.function.locals.push(local);
    let mut resource = emission.signature.input.clone();
    resource.binding = 2;
    resource.source_local = Some(MirLocalId(6));
    emission.signature.extra_inputs.push(resource);
    if let MirStatementKind::RuntimeCall { call, .. } =
        &mut emission.function.blocks[0].statements[0].kind
        && let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic
        && let MirStatementKind::Assign { value, .. } = &mut reduce.term_body[0].kind
        && let MirValueKind::Binary { rhs, .. } = &mut value.kind
    {
        *rhs = MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(6)),
            projections: vec![MirProjection::ProvenIndex(MirOperand::Place(
                MirPlace::local(MirLocalId(2)),
            ))],
        });
    } else {
        panic!("expected sum term");
    }
    let context = MirValidationContext::new(&types);
    let functions = [emission.function.clone()];
    let GridForm::Whole(operands) = grid_form(&emission, &plan, &functions, &context).unwrap()
    else {
        panic!("expected whole form");
    };
    let term = operands.term.as_ref().unwrap();
    assert_eq!(term.stage.captures.len(), 1);
    assert!(matches!(
        &term.stage.captures[0],
        crate::grid_reduce::TermCapture::Tensor { .. }
    ));
    let elems = BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::F32),
        (2, ScalarType::F32),
    ]);
    for (printer, target) in [
        (None, Target::metal()),
        (None, Target::nvptx_sm80()),
        (None, Target::amdgcn_gfx942()),
        (Some(&ClifPrinter as &dyn Printer), Target::cranelift()),
    ] {
        let programs = lower_grid_kernel(
            "declared_capture",
            &operands,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect("capture target lowering");
        for program in &programs {
            radix_kir::validate(program, &target).expect("capture target validation");
            if let Some(printer) = printer {
                printer
                    .print(program, &target)
                    .expect("capture target printing");
            }
        }
    }
    let target = Target::cranelift();
    let programs = lower_grid_kernel(
        "declared_capture",
        &operands,
        &BTreeMap::from([
            (0, ScalarType::F32),
            (1, ScalarType::F32),
            (2, ScalarType::F32),
        ]),
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("capture lowering");
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 1))
        .with_buffer("b2", Buffer::from_f32(&[0.5, 1.5, 2.5, 3.5]))
        .with_extent("b0", 0, 4)
        .with_extent("b2", 0, 4);
    for program in &programs {
        run(program, &mut memory).expect("capture execution");
    }
    assert_eq!(memory.buffer("b1").unwrap().f32s(), vec![25.0]);
    // A source can also be captured by its own term: bind its buffer only once.
    let mut same_source = emission.clone();
    if let MirStatementKind::RuntimeCall { call, .. } =
        &mut same_source.function.blocks[0].statements[0].kind
        && let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic
        && let MirStatementKind::Assign { value, .. } = &mut reduce.term_body[0].kind
        && let MirValueKind::Binary {
            rhs: MirOperand::Place(place),
            ..
        } = &mut value.kind
    {
        place.base = MirPlaceBase::Local(MirLocalId(0));
    } else {
        panic!("expected tensor read");
    }
    let same_functions = [same_source.function.clone()];
    let GridForm::Whole(same_operands) =
        grid_form(&same_source, &plan, &same_functions, &context).unwrap()
    else {
        panic!("expected whole form");
    };
    let same_programs = lower_grid_kernel(
        "same_source",
        &same_operands,
        &elems,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    for program in &same_programs {
        radix_kir::validate(program, &target).expect("no duplicate source binding");
    }
    let mut same_memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 1))
        .with_extent("b0", 0, 4);
    for program in &same_programs {
        run(program, &mut same_memory).unwrap();
    }
    assert_eq!(same_memory.buffer("b1").unwrap().f32s(), vec![30.0]);
    let mut writing = emission.clone();
    if let MirStatementKind::RuntimeCall { call, .. } =
        &mut writing.function.blocks[0].statements[0].kind
        && let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic
        && let MirStatementKind::Assign { place, .. } = &mut reduce.term_body[0].kind
    {
        *place = MirPlace {
            base: MirPlaceBase::Local(MirLocalId(6)),
            projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                MirConstant::Int(0),
            ))],
        };
    } else {
        panic!("expected sum term");
    }
    assert_eq!(
        grid_form(&writing, &plan, &functions, &context).unwrap_err(),
        LowerError::NotYet {
            recipe: "a declared distributed sum term writing a kernel parameter"
        }
    );
    emission.signature.extra_inputs[0].access = MirKernelResourceAccess::ReadWrite;
    assert_eq!(
        grid_form(&emission, &plan, &functions, &context).unwrap_err(),
        LowerError::NotYet {
            recipe: "a grid reduction term capturing a tensor the kernel writes",
        }
    );
}
