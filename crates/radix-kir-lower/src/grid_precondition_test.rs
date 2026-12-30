//! Checked leading precondition prefix tests for grouped partial-sum output.

use super::{GridForm, grid_form, lower_grid_kernel};
use crate::{CollectionKernelPlan, KernelEmission, LowerError};
use radix_kir::{Determinism, FAULT_FATAL_BOUNDS, KernelTier, ScalarType, Target};
use radix_kir_oracle::{Buffer, FaultKind, Memory, Value, run};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirFilumCoordinate, MirFilumForm,
    MirFilumGroupKey, MirFilumGroupOp, MirFilumReduceOp, MirFunction, MirFunctionId, MirIntrinsic,
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirLocal, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirProjection, MirReduceOp, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirUnOp,
    MirValidationContext, MirValue, MirValueId, MirValueKind, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};
use std::collections::BTreeMap;

const FUSED_REFUSAL: &str = "a grid reduction inside a larger kernel body";
const GROUPED_TAIL_REFUSAL: &str = "a grouped or arg grid reduction followed by more body";
const SENTINEL: f32 = -999.0;

fn assert_stmt(args: Vec<MirOperand>, void_ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Assert,
                args,
                return_ty: void_ty,
            },
        },
        span: radix_lexer::Span::default(),
    }
}

fn temp_assign(temp: u32, id: u32, kind: MirValueKind, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(temp)),
            value: MirValue {
                id: MirValueId(id),
                kind,
                ty,
                span: radix_lexer::Span::default(),
            },
        },
        span: radix_lexer::Span::default(),
    }
}

fn grouped_sum_copy_fixture(
    rows: u64,
    cols: u64,
    op: MirReduceOp,
    scalar_ty: Option<(Primitive, Option<NumericWidth>)>,
) -> (
    KernelEmission,
    CollectionKernelPlan,
    TypeTable,
    MirFunction,
    MirType,
    MirType,
    MirType,
) {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i64_id = types.primitive(Primitive::Int);
    let bool_id = types.primitive(Primitive::Bool);
    let void_id = types.primitive(Primitive::Void);
    let f32_ty = MirType::semantic(f32_id);
    let i64_ty = MirType::semantic(i64_id);
    let bool_ty = MirType::semantic(bool_id);
    let void_ty = MirType::semantic(void_id);
    let row_dim = types.intern_index(IndexExpr::Literal(rows));
    let col_dim = types.intern_index(IndexExpr::Literal(cols));
    let in_shape = types.intern_index(IndexExpr::Tuple(vec![row_dim, col_dim]));
    let out_shape = types.intern_index(IndexExpr::Literal(rows));
    let input_tensor = MirType::semantic(types.tensor_with_shape(f32_id, in_shape));
    let output_tensor = MirType::semantic(types.tensor_with_shape(f32_id, out_shape));
    let span = radix_lexer::Span::default();
    let param = |local, ty, mode| MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode,
        span,
    };

    let mut params = vec![
        param(0, input_tensor, MirParamMode::Owned),
        param(1, output_tensor, MirParamMode::MutRef),
    ];
    let mut locals = vec![
        MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: input_tensor,
            mutable: false,
            span,
        },
        MirLocal {
            id: MirLocalId(1),
            name: None,
            ty: output_tensor,
            mutable: true,
            span,
        },
    ];
    let mut extra_inputs = Vec::new();
    if let Some((prim, width)) = scalar_ty {
        let scalar_id = match width {
            Some(width) => types.sized_numeric(prim, width),
            None => types.primitive(prim),
        };
        let s_ty = MirType::semantic(scalar_id);
        params.push(param(2, s_ty, MirParamMode::Owned));
        locals.push(MirLocal {
            id: MirLocalId(2),
            name: None,
            ty: s_ty,
            mutable: false,
            span,
        });
        extra_inputs.push(MirKernelResource {
            group: 0,
            binding: 2,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty: s_ty,
            element_count: 1,
            source_local: Some(MirLocalId(2)),
            source_name: Some("b2".to_owned()),
            reduced_projection: None,
            class_origin: None,
        });
    }

    let mut reduce_args = vec![
        MirOperand::Place(MirPlace::local(MirLocalId(0))),
        MirOperand::Constant(MirConstant::Int(rows as i64)),
        MirOperand::Constant(MirConstant::Int(cols as i64)),
    ];
    if matches!(op, MirReduceOp::Max | MirReduceOp::Min) {
        let fallback = if op == MirReduceOp::Max {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        reduce_args.push(MirOperand::Constant(MirConstant::Float(fallback)));
    }
    reduce_args.push(MirOperand::Constant(MirConstant::Function(MirFunctionId(
        1,
    ))));

    let kernel = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals,
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: output_tensor,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::ThreadReduce(MirFilumReduceOp {
                                virtual_domain: None,
                                ordered: false,
                                op,
                                form: MirFilumForm::Grid,
                                filum_binder: None,
                                term_binder: MirLocalId(5),
                                term_binder_name: None,
                                coordinates: vec![
                                    MirFilumCoordinate {
                                        local: MirLocalId(3),
                                        name: None,
                                    },
                                    MirFilumCoordinate {
                                        local: MirLocalId(4),
                                        name: None,
                                    },
                                ],
                                lane_width: 256,
                                term_body: Vec::new(),
                                term_captures: None,
                                term_result: MirLocalId(5),
                                term_ty: f32_ty,
                                group: Some(MirFilumGroupOp {
                                    dimensions: vec![rows],
                                    result_element_ty: f32_ty,
                                    keys: vec![MirFilumGroupKey {
                                        captures: 0,
                                        key_ty: i64_ty,
                                    }],
                                }),
                            }),
                            args: reduce_args,
                            return_ty: output_tensor,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                            ty: output_tensor,
                            span,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let key = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            param(0, i64_ty, MirParamMode::Owned),
            param(1, i64_ty, MirParamMode::Owned),
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: i64_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: i64_ty,
                mutable: false,
                span,
            },
        ],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: i64_ty,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                            MirLocalId(0),
                        ))),
                        ty: i64_ty,
                        span,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span,
            },
            span,
        }],
        return_ty: i64_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let resource = |binding, role, access, element_count, source_local| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: f32_ty,
        element_count,
        source_local: Some(MirLocalId(source_local)),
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
            rows * cols,
            0,
        ),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            rows,
            1,
        ),
        extra_inputs,
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };

    let emission = KernelEmission {
        function: kernel,
        signature,
        types: None,
    };
    let plan = CollectionKernelPlan::GridReduce {
        source_resource: Some(0),
        virtual_extents: None,
        result_presence: None,
        rank: 2,
        group_shape: Some(vec![rows]),
        workgroup: 256,
        partials_cap: 1024,
        partial_layout: crate::kernel_plan::GridReducePartialLayout::for_op(op, 4, 2),
    };
    (emission, plan, types, key, bool_ty, i64_ty, void_ty)
}

fn prepend_stmts(
    emission: &mut KernelEmission,
    stmts: Vec<MirStatement>,
    temps: Vec<(u32, MirType)>,
) {
    let span = radix_lexer::Span::default();
    for (id, ty) in temps {
        emission.function.temps.push(MirTemp {
            id: MirTempId(id),
            ty,
            span,
        });
    }
    let mut combined = stmts;
    combined.append(&mut emission.function.blocks[0].statements);
    emission.function.blocks[0].statements = combined;
}

fn expected_row_sums(rows: usize, cols: usize) -> (Vec<f32>, Vec<f32>) {
    let input: Vec<f32> = (0..(rows * cols)).map(|i| (i + 1) as f32).collect();
    let mut sums = vec![0.0_f32; rows];
    for r in 0..rows {
        for c in 0..cols {
            sums[r] += input[r * cols + c];
        }
    }
    (input, sums)
}

fn assert_refused(label: &str, result: Result<GridForm, LowerError>, want: &str) {
    assert!(
        matches!(result, Err(LowerError::NotYet { recipe }) if recipe == want),
        "{label}: expected NotYet({want:?}), got {result:?}"
    );
}

fn assert_fused(label: &str, result: Result<GridForm, LowerError>) {
    assert_refused(label, result, FUSED_REFUSAL);
}

#[test]
fn checked_literal_precondition_validates_and_traps_before_output() {
    // Concrete [1024, 128] with bare `assert true` validates on all three GPU targets.
    let (mut big, big_plan, big_types, big_key, _, _, void_ty) =
        grouped_sum_copy_fixture(1024, 128, MirReduceOp::Sum, None);
    prepend_stmts(
        &mut big,
        vec![assert_stmt(
            vec![MirOperand::Constant(MirConstant::Bool(true))],
            void_ty,
        )],
        Vec::new(),
    );
    let big_ctx = MirValidationContext::new(&big_types);
    let big_fns = [big.function.clone(), big_key];
    let GridForm::Whole(big_ops) =
        grid_form(&big, &big_plan, &big_fns, &big_ctx).expect("guarded [1024, 128] sum")
    else {
        panic!("expected GridForm::Whole");
    };
    assert_eq!(big_ops.preconditions.len(), 1);
    let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::F32)]);
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let [program] = lower_grid_kernel(
            "combine_partials",
            &big_ops,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_or_else(|e| panic!("{}: {e}", target.id))
        .try_into()
        .expect("one program");
        let stages: Vec<&str> = program.stages.iter().map(|s| s.name()).collect();
        assert_eq!(
            stages,
            [
                "combine_partials.precondition",
                "combine_partials.init",
                "combine_partials.chunks",
                "combine_partials.combine",
            ]
        );
        radix_kir::validate(&program, &target)
            .unwrap_or_else(|e| panic!("{}: invalid KIR: {e:?}", target.id));
    }

    // Passing extracted temp `t = true; assert t` and failing `t = false; assert t` in oracle.
    let (input, expected) = expected_row_sums(3, 5);
    for (flag, should_pass) in [(true, true), (false, false)] {
        let (mut em, plan, types, key, bool_ty, _, void_ty) =
            grouped_sum_copy_fixture(3, 5, MirReduceOp::Sum, None);
        prepend_stmts(
            &mut em,
            vec![
                temp_assign(
                    10,
                    10,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Bool(flag))),
                    bool_ty,
                ),
                assert_stmt(vec![MirOperand::Temp(MirTempId(10))], void_ty),
            ],
            vec![(10, bool_ty)],
        );
        let ctx = MirValidationContext::new(&types);
        let fns = [em.function.clone(), key];
        let GridForm::Whole(ops) =
            grid_form(&em, &plan, &fns, &ctx).expect("extracted literal guard")
        else {
            panic!("expected GridForm::Whole");
        };
        let mut programs = lower_grid_kernel(
            "combine_partials",
            &ops,
            &elems,
            &Target::metal(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect("lower guarded sum");
        let program = &mut programs[0];
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&input))
            .with_buffer("b1", Buffer::from_f32(&[SENTINEL; 3]))
            .with_extent("b0", 0, 3)
            .with_extent("b0", 1, 5)
            .with_extent("b1", 0, 3);
        let result = run(program, &mut memory);
        let exec = result.expect("oracle executes precondition");
        if should_pass {
            assert_eq!(exec.fault, None, "passing precondition must not fault");
            assert_eq!(memory.buffer("b1").unwrap().f32s(), expected);
        } else {
            assert_eq!(
                exec.fault.map(|f| f.kind),
                Some(FaultKind::Explicit {
                    code: FAULT_FATAL_BOUNDS,
                    detail: Some(Value::Int(0)),
                })
            );
            assert_eq!(
                memory.buffer("b1").unwrap().f32s(),
                vec![SENTINEL; 3],
                "failing precondition must fault before output is modified"
            );
        }
    }
}

#[test]
fn checked_extent_and_scalar_preconditions_preserve_fault_order() {
    let (mut em, plan, types, key, bool_ty, i64_ty, void_ty) =
        grouped_sum_copy_fixture(3, 4, MirReduceOp::Sum, Some((Primitive::Int, None)));
    let span = radix_lexer::Span::default();
    prepend_stmts(
        &mut em,
        vec![
            // Shared extent temps used by both precondition and reduction call.
            temp_assign(
                9,
                9,
                MirValueKind::TensorExtent {
                    tensor: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    axis: 0,
                },
                i64_ty,
            ),
            // First check: partials.extent(1) == 4 (reusing temp 10 as fold extent arg below)
            temp_assign(
                10,
                10,
                MirValueKind::TensorExtent {
                    tensor: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    axis: 1,
                },
                i64_ty,
            ),
            temp_assign(
                11,
                11,
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(4))),
                i64_ty,
            ),
            temp_assign(
                12,
                12,
                MirValueKind::Binary {
                    op: MirBinOp::Eq,
                    lhs: MirOperand::Temp(MirTempId(10)),
                    rhs: MirOperand::Temp(MirTempId(11)),
                },
                bool_ty,
            ),
            assert_stmt(
                vec![
                    MirOperand::Temp(MirTempId(12)),
                    MirOperand::Constant(MirConstant::String(radix_lexer::Symbol(0))),
                ],
                void_ty,
            ),
            // Second check: !(k_parts != 4) && true
            temp_assign(
                13,
                13,
                MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
                i64_ty,
            ),
            temp_assign(
                14,
                14,
                MirValueKind::Binary {
                    op: MirBinOp::NotEq,
                    lhs: MirOperand::Temp(MirTempId(13)),
                    rhs: MirOperand::Temp(MirTempId(11)),
                },
                bool_ty,
            ),
            temp_assign(
                15,
                15,
                MirValueKind::Unary {
                    op: MirUnOp::Not,
                    operand: MirOperand::Temp(MirTempId(14)),
                },
                bool_ty,
            ),
            temp_assign(
                16,
                16,
                MirValueKind::Binary {
                    op: MirBinOp::And,
                    lhs: MirOperand::Temp(MirTempId(15)),
                    rhs: MirOperand::Constant(MirConstant::Bool(true)),
                },
                bool_ty,
            ),
            assert_stmt(vec![MirOperand::Temp(MirTempId(16))], void_ty),
        ],
        vec![
            (9, i64_ty),
            (10, i64_ty),
            (11, i64_ty),
            (12, bool_ty),
            (13, i64_ty),
            (14, bool_ty),
            (15, bool_ty),
            (16, bool_ty),
        ],
    );
    // Also prove shared TensorExtent temps can feed the reduction call's extent args.
    let reduce_idx = em.function.blocks[0].statements.len() - 2;
    if let MirStatementKind::RuntimeCall { call, .. } =
        &mut em.function.blocks[0].statements[reduce_idx].kind
    {
        call.args[1] = MirOperand::Temp(MirTempId(9));
        call.args[2] = MirOperand::Temp(MirTempId(10));
    }
    em.function.blocks[0].statements[0].span = span;

    let ctx = MirValidationContext::new(&types);
    let fns = [em.function.clone(), key];
    let GridForm::Whole(ops) =
        grid_form(&em, &plan, &fns, &ctx).expect("extent + scalar preconditions")
    else {
        panic!("expected GridForm::Whole");
    };
    assert_eq!(ops.preconditions.len(), 2);

    let elems = BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::F32),
        (2, ScalarType::I64),
    ]);
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
        Target::cranelift(),
    ] {
        let [program] = lower_grid_kernel(
            "checked_combine",
            &ops,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_or_else(|e| panic!("{}: {e}", target.id))
        .try_into()
        .expect("one program");
        radix_kir::validate(&program, &target)
            .unwrap_or_else(|e| panic!("{}: invalid KIR: {e:?}", target.id));
    }

    let (input, expected) = expected_row_sums(3, 4);
    let mut program = lower_grid_kernel(
        "checked_combine",
        &ops,
        &elems,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("lower checked_combine")
    .remove(0);

    // Both pass -> exact sums.
    let mut pass_mem = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&input))
        .with_buffer("b1", Buffer::from_f32(&[SENTINEL; 3]))
        .with_extent("b0", 0, 3)
        .with_extent("b0", 1, 4)
        .with_extent("b1", 0, 3)
        .with_scalar("b2", Value::Int(4));
    let pass_exec = run(&mut program, &mut pass_mem).expect("passing checks execute reduction");
    assert_eq!(pass_exec.fault, None, "passing checks must not fault");
    assert_eq!(pass_mem.buffer("b1").unwrap().f32s(), expected);

    // Both fail -> first precondition (detail = 0) wins and output is untouched.
    let mut both_fail_mem = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&input))
        .with_buffer("b1", Buffer::from_f32(&[SENTINEL; 3]))
        .with_extent("b0", 0, 3)
        .with_extent("b0", 1, 2)
        .with_extent("b1", 0, 3)
        .with_scalar("b2", Value::Int(2));
    let both_fail_exec = run(&mut program, &mut both_fail_mem).expect("oracle runs both-fail");
    assert_eq!(
        both_fail_exec.fault.map(|f| f.kind),
        Some(FaultKind::Explicit {
            code: FAULT_FATAL_BOUNDS,
            detail: Some(Value::Int(0)),
        })
    );
    assert_eq!(
        both_fail_mem.buffer("b1").unwrap().f32s(),
        vec![SENTINEL; 3]
    );

    // First passes, second fails -> second precondition (detail = 1) wins and output is untouched.
    let mut second_fail_mem = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&input))
        .with_buffer("b1", Buffer::from_f32(&[SENTINEL; 3]))
        .with_extent("b0", 0, 3)
        .with_extent("b0", 1, 4)
        .with_extent("b1", 0, 3)
        .with_scalar("b2", Value::Int(2));
    let second_fail_exec =
        run(&mut program, &mut second_fail_mem).expect("oracle runs second-fail");
    assert_eq!(
        second_fail_exec.fault.map(|f| f.kind),
        Some(FaultKind::Explicit {
            code: FAULT_FATAL_BOUNDS,
            detail: Some(Value::Int(1)),
        })
    );
    assert_eq!(
        second_fail_mem.buffer("b1").unwrap().f32s(),
        vec![SENTINEL; 3]
    );
}

#[test]
fn checked_precondition_preserves_refusals() {
    let (base, plan, types, key, bool_ty, i64_ty, void_ty) =
        grouped_sum_copy_fixture(3, 4, MirReduceOp::Sum, Some((Primitive::Int, None)));
    let ctx = MirValidationContext::new(&types);
    let fns_of = |em: &KernelEmission| [em.function.clone(), key.clone()];

    // Assert after ThreadReduce (before store) stays refused as a grouped tail.
    let mut after_reduce = base.clone();
    after_reduce.function.blocks[0].statements.insert(
        1,
        assert_stmt(vec![MirOperand::Constant(MirConstant::Bool(true))], void_ty),
    );
    assert_refused(
        "assert after reduce",
        grid_form(&after_reduce, &plan, &fns_of(&after_reduce), &ctx),
        GROUPED_TAIL_REFUSAL,
    );

    // Assert after output store stays refused as a grouped tail.
    let mut after_store = base.clone();
    after_store.function.blocks[0].statements.push(assert_stmt(
        vec![MirOperand::Constant(MirConstant::Bool(true))],
        void_ty,
    ));
    assert_refused(
        "assert after store",
        grid_form(&after_store, &plan, &fns_of(&after_store), &ctx),
        GROUPED_TAIL_REFUSAL,
    );

    // Non-boolean assert condition, zero args, >2 args, and non-constant message stay refused.
    for (label, args) in [
        ("empty assert", Vec::new()),
        (
            "non-bool assert",
            vec![MirOperand::Constant(MirConstant::Int(1))],
        ),
        (
            "non-constant message",
            vec![
                MirOperand::Constant(MirConstant::Bool(true)),
                MirOperand::Place(MirPlace::local(MirLocalId(2))),
            ],
        ),
        (
            "too many args",
            vec![
                MirOperand::Constant(MirConstant::Bool(true)),
                MirOperand::Constant(MirConstant::String(radix_lexer::Symbol(0))),
                MirOperand::Constant(MirConstant::String(radix_lexer::Symbol(1))),
            ],
        ),
    ] {
        let mut em = base.clone();
        prepend_stmts(&mut em, vec![assert_stmt(args, void_ty)], Vec::new());
        assert_fused(label, grid_form(&em, &plan, &fns_of(&em), &ctx));
    }

    // Dead/unused comparison temp before ThreadReduce stays refused.
    let mut unused_cmp = base.clone();
    prepend_stmts(
        &mut unused_cmp,
        vec![temp_assign(
            10,
            10,
            MirValueKind::Binary {
                op: MirBinOp::Eq,
                lhs: MirOperand::Constant(MirConstant::Int(1)),
                rhs: MirOperand::Constant(MirConstant::Int(1)),
            },
            bool_ty,
        )],
        vec![(10, bool_ty)],
    );
    assert_fused(
        "unused comparison temp",
        grid_form(&unused_cmp, &plan, &fns_of(&unused_cmp), &ctx),
    );

    // Arithmetic inside precondition prefix stays refused.
    let mut arith = base.clone();
    prepend_stmts(
        &mut arith,
        vec![
            temp_assign(
                10,
                10,
                MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: MirOperand::Constant(MirConstant::Int(1)),
                    rhs: MirOperand::Constant(MirConstant::Int(2)),
                },
                i64_ty,
            ),
            assert_stmt(vec![MirOperand::Constant(MirConstant::Bool(true))], void_ty),
        ],
        vec![(10, i64_ty)],
    );
    assert_fused(
        "arithmetic in precondition",
        grid_form(&arith, &plan, &fns_of(&arith), &ctx),
    );

    // Escaping precondition bool-constant temp into reduce call stays refused.
    let mut escaping_bool = base.clone();
    prepend_stmts(
        &mut escaping_bool,
        vec![
            temp_assign(
                10,
                10,
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Bool(true))),
                bool_ty,
            ),
            assert_stmt(vec![MirOperand::Temp(MirTempId(10))], void_ty),
        ],
        vec![(10, bool_ty)],
    );
    if let MirStatementKind::RuntimeCall { call, .. } =
        &mut escaping_bool.function.blocks[0].statements[2].kind
    {
        call.args[2] = MirOperand::Temp(MirTempId(10));
    }
    assert_fused(
        "escaping bool temp",
        grid_form(&escaping_bool, &plan, &fns_of(&escaping_bool), &ctx),
    );

    // Assert reading mutable output tensor extent stays refused.
    let mut output_extent = base.clone();
    prepend_stmts(
        &mut output_extent,
        vec![
            temp_assign(
                10,
                10,
                MirValueKind::TensorExtent {
                    tensor: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    axis: 0,
                },
                i64_ty,
            ),
            temp_assign(
                11,
                11,
                MirValueKind::Binary {
                    op: MirBinOp::Eq,
                    lhs: MirOperand::Temp(MirTempId(10)),
                    rhs: MirOperand::Constant(MirConstant::Int(3)),
                },
                bool_ty,
            ),
            assert_stmt(vec![MirOperand::Temp(MirTempId(11))], void_ty),
        ],
        vec![(10, i64_ty), (11, bool_ty)],
    );
    assert_fused(
        "mutable output extent in precondition",
        grid_form(&output_extent, &plan, &fns_of(&output_extent), &ctx),
    );

    // Precondition before grouped Max or Product stays refused.
    for (op, expected_refusal) in [
        (MirReduceOp::Max, FUSED_REFUSAL),
        (
            MirReduceOp::Product,
            "a grid reduction whose term is a declared body",
        ),
    ] {
        let (mut em, p, t, k, _, _, v) = grouped_sum_copy_fixture(3, 4, op, None);
        prepend_stmts(
            &mut em,
            vec![assert_stmt(
                vec![MirOperand::Constant(MirConstant::Bool(true))],
                v,
            )],
            Vec::new(),
        );
        let c = MirValidationContext::new(&t);
        let fns = [em.function.clone(), k];
        assert_refused(
            "non-sum grouped op with precondition",
            grid_form(&em, &p, &fns, &c),
            expected_refusal,
        );
    }

    // Signed/unsigned mismatch (U64 scalar vs negative Int literal) stays refused.
    let (mut u64_em, u64_plan, u64_types, u64_key, u64_bool, u64_i64, u64_void) =
        grouped_sum_copy_fixture(
            3,
            4,
            MirReduceOp::Sum,
            Some((Primitive::Int, Some(NumericWidth::U64))),
        );
    prepend_stmts(
        &mut u64_em,
        vec![
            temp_assign(
                10,
                10,
                MirValueKind::Binary {
                    op: MirBinOp::Lt,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    rhs: MirOperand::Constant(MirConstant::Int(-1)),
                },
                u64_bool,
            ),
            assert_stmt(vec![MirOperand::Temp(MirTempId(10))], u64_void),
        ],
        vec![(10, u64_bool), (11, u64_i64)],
    );
    let u64_ctx = MirValidationContext::new(&u64_types);
    let u64_fns = [u64_em.function.clone(), u64_key];
    assert_fused(
        "u64 vs negative literal",
        grid_form(&u64_em, &u64_plan, &u64_fns, &u64_ctx),
    );

    // Non-direct-store (projected store) remains refused even with a valid leading assert.
    let mut projected = base.clone();
    prepend_stmts(
        &mut projected,
        vec![assert_stmt(
            vec![MirOperand::Constant(MirConstant::Bool(true))],
            void_ty,
        )],
        Vec::new(),
    );
    let MirStatementKind::Assign { place, .. } =
        &mut projected.function.blocks[0].statements[2].kind
    else {
        unreachable!()
    };
    place
        .projections
        .push(MirProjection::Index(MirOperand::Constant(
            MirConstant::Int(0),
        )));
    assert_fused(
        "projected store with precondition",
        grid_form(&projected, &plan, &fns_of(&projected), &ctx),
    );

    // WGSL target refuses grouped partial-sum preconditions by name.
    let mut wgsl_em = base;
    prepend_stmts(
        &mut wgsl_em,
        vec![assert_stmt(
            vec![MirOperand::Constant(MirConstant::Bool(true))],
            void_ty,
        )],
        Vec::new(),
    );
    let GridForm::Whole(wgsl_ops) =
        grid_form(&wgsl_em, &plan, &fns_of(&wgsl_em), &ctx).expect("parse guarded sum")
    else {
        panic!("expected GridForm::Whole");
    };
    let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::F32)]);
    assert!(matches!(
        lower_grid_kernel(
            "combine_partials",
            &wgsl_ops,
            &elems,
            &Target::wgsl(),
            KernelTier::Default,
            Determinism::Bounded,
        ),
        Err(LowerError::NotYet { recipe })
            if recipe == "a grouped or arg grid reduction followed by more body"
                || recipe == "a grouped grid reduction precondition on WGSL"
    ));
}

#[test]
fn prepend_preconditions_preserves_selection_extent_map_and_wide_buffers() {
    use super::precondition::{GridPrecondExpr, GridPrecondition, prepend_preconditions};
    use radix_kir::Launch;
    use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
    use radix_kir::ir::CompareOp;
    use radix_kir::param::{Access, ExtentBinding};
    use radix_kir::program::{ClassPredicate, INDEX_LIMIT, SpanReason, StageSpan};
    use radix_kir::size::{NamedExtents, Size};

    let target = Target::metal();
    let selection = ClassPredicate::Compare {
        lhs: Size::extent("b0", 0),
        op: CompareOp::Ge,
        rhs: Size::lit(1),
    };

    let mut builder = ProgramBuilder::new("meta_keep", &target, KernelTier::Default);
    builder.determinism(Determinism::Deterministic);
    builder.select(selection.clone());
    // Seed a remapped extent for b0 axis 1 (same axis the precondition queries)
    // and an unrelated entry that no precondition touches.
    builder.extent_remapped(("b0", 1), ("b0", 0));
    builder.extent_remapped(("b3", 0), ("b3", 1));

    // Stage A declares b0, b1, and b2; marks b0 and b2 as wide.
    let mut stage_a = KernelBuilder::new("meta_keep.stage_a");
    stage_a.buffer("b0", ScalarType::F32, Access::Read);
    let b1 = stage_a.buffer("b1", ScalarType::F32, Access::Write);
    stage_a.buffer("b2", ScalarType::F32, Access::Read);
    stage_a.extent("b0", 1);
    stage_a.store(b1.at(expr::lit_u32(0)), expr::lit_f32(0.0));
    builder.stage(stage_a.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    builder.span(StageSpan::First {
        reason: SpanReason::Staged,
    });
    builder.wide_buffer("b0");
    builder.wide_buffer("b2");

    // Stage B declares b0 (wide) and b2 (NOT wide) and b3 (for the remapped extent).
    let mut stage_b = KernelBuilder::new("meta_keep.stage_b");
    stage_b.buffer("b0", ScalarType::F32, Access::Read);
    stage_b.buffer("b2", ScalarType::F32, Access::Read);
    stage_b.buffer("b3", ScalarType::F32, Access::Read);
    stage_b.extent("b3", 0);
    builder.stage(stage_b.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    builder.span(StageSpan::First {
        reason: SpanReason::Staged,
    });
    builder.wide_buffer("b0");

    let original = builder.build();
    // Precondition references b0 axis 1 (already remapped!) and b2 axis 0 (new extent!).
    let preconditions = vec![GridPrecondition {
        cond: GridPrecondExpr::Compare {
            op: CompareOp::Eq,
            compare_ty: ScalarType::I64,
            lhs: Box::new(GridPrecondExpr::Extent { buffer: 0, axis: 1 }),
            rhs: Box::new(GridPrecondExpr::Extent { buffer: 2, axis: 0 }),
        },
    }];
    let elems = BTreeMap::from([(0, ScalarType::F32), (2, ScalarType::F32)]);
    let rebuilt = prepend_preconditions(original, &preconditions, &elems, &target)
        .expect("rebuild preserves selection, extent_map, and wide_buffers");

    // 1. Selection predicate preserved verbatim.
    assert_eq!(rebuilt.selection, Some(selection));
    // 2. Determinism preserved.
    assert_eq!(rebuilt.determinism, Determinism::Deterministic);
    // 3. Remapped extent_map entries preserved without clobbering, and new
    //    precondition extent b2 axis 0 receives an identity entry.
    assert_eq!(
        rebuilt.extent_map.binding("b0", 1),
        Some(&ExtentBinding {
            logical: ("b0".to_owned(), 1),
            physical: ("b0".to_owned(), 0),
        })
    );
    assert_eq!(
        rebuilt.extent_map.binding("b3", 0),
        Some(&ExtentBinding {
            logical: ("b3".to_owned(), 0),
            physical: ("b3".to_owned(), 1),
        })
    );
    assert_eq!(
        rebuilt.extent_map.binding("b2", 0),
        Some(&ExtentBinding {
            logical: ("b2".to_owned(), 0),
            physical: ("b2".to_owned(), 0),
        })
    );
    // 4. Per-stage wide_buffers preserved verbatim on downstream stages, and
    //    the precondition stage only inherits buffers wide in every declaring stage.
    assert_eq!(rebuilt.stages.len(), 3);
    assert_eq!(rebuilt.stages[0].name(), "meta_keep.precondition");
    assert_eq!(rebuilt.stages[0].wide_buffers, vec!["b0".to_owned()]);
    assert_eq!(
        rebuilt.stages[1].wide_buffers,
        vec!["b0".to_owned(), "b2".to_owned()]
    );
    assert_eq!(rebuilt.stages[2].wide_buffers, vec!["b0".to_owned()]);

    // 5. Wide b0 (> INDEX_LIMIT elements, each axis <= INDEX_LIMIT) passes index domain.
    let wide_extents = NamedExtents::new()
        .with("b0", 0, 100_000)
        .with("b0", 1, 100_000)
        .with("b2", 0, 16);
    assert!(100_000_u64 * 100_000 > INDEX_LIMIT);
    rebuilt
        .check_index_domain(&wide_extents)
        .expect("b0 is wide in every stage including precondition");

    // 6. Narrow b2 on stage_b is still rejected when > INDEX_LIMIT.
    let narrow_b2_extents = wide_extents
        .clone()
        .with("b2", 0, 100_000)
        .with("b2", 1, 100_000);
    assert!(rebuilt.check_index_domain(&narrow_b2_extents).is_err());

    radix_kir::validate(&rebuilt, &target).expect("rebuilt program validates");
}
