//! Pure-Rust MIR/KIR/oracle unit tests for grouped `[B, D]` row-owner `argmin` / `argmax`.

use crate::CollectionKernelPlan;
use crate::KernelEmission;
use crate::grid_recipe::{
    GridPrecondExpr, GridPrecondition, OutOperand, RetainedPrefix, grid_operands, grid_spec,
    lower_grid_kernel,
};
use crate::grid_reduce::{
    ArgCoords, GridCombine, GridReduceSpec, OutIndex, TermCapture, TermStage, build, check,
};
use crate::lane::ReduceValue;
use crate::scan::{KEY_VAR_BASE, KeyAxis, ScanGroup};
use radix_kir::build::expr::{convert, lit_f32};
use radix_kir::ir::StorePolicy;
use radix_kir::program::{INDEX_LIMIT, KernelDomain, StageWork};
use radix_kir::{Determinism, Expr, FoldOp, KernelTier, ScalarType, Size, Target, VarId};
use radix_kir_oracle::{Buffer, Memory, run};
use radix_mir::{
    MirBlock, MirBlockId, MirConstant, MirFilumCoordinate, MirFilumForm, MirFilumGroupKey,
    MirFilumGroupOp, MirFilumReduceOp, MirFunction, MirFunctionId, MirIntrinsic,
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirLocal, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirReduceOp, MirRuntimeCall, MirStatement, MirStatementKind, MirTemp,
    MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue,
    MirValueId, MirValueKind, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};
use std::collections::BTreeMap;

fn axis0_group(rows: u64) -> ScanGroup {
    let coord0 = VarId(KEY_VAR_BASE);
    let coord1 = VarId(KEY_VAR_BASE + 1);
    ScanGroup {
        axes: vec![KeyAxis {
            min: 0,
            extent: rows,
            value: convert(Expr::Var(coord0), ScalarType::I64),
            coords: vec![coord0, coord1],
            block: Vec::new(),
        }],
    }
}

fn grouped_arg_spec(op: FoldOp, rows: u64, cols: u64, group_empty: Option<f64>) -> GridReduceSpec {
    GridReduceSpec {
        ordered: false,
        name: "grouped_arg".into(),
        op,
        elem: ScalarType::F32,
        value: ReduceValue::Number,
        term: None,
        virtual_domain: None,
        group: Some(axis0_group(rows)),
        group_captures: Vec::new(),
        group_empty,
        input: "x".into(),
        output: "out".into(),
        output_elem: ScalarType::I32,
        output_policy: StorePolicy::Plain,
        out_index: OutIndex::Const(0),
        arg_coords: ArgCoords::Flat,
        count: Size::lit(rows * cols),
        determinism: Determinism::Bounded,
        combine: GridCombine::TwoStage,
    }
}

fn assert_single_stage_row_owner_plan(program: &radix_kir::Program, target: &Target) {
    radix_kir::validate(program, target)
        .unwrap_or_else(|errors| panic!("{}: invalid KIR: {errors:?}", target.id));
    assert!(
        program.scratch.is_empty(),
        "expected zero scratch buffers, got {:?}",
        program.scratch
    );
    assert_eq!(program.stages.len(), 1, "expected single-stage program");
    let StageWork::Kernel(kernel) = &program.stages[0].work else {
        panic!("expected kernel stage");
    };
    assert_eq!(kernel.domain, KernelDomain::Lane);
    assert_eq!(
        kernel.params.len(),
        2,
        "expected only input and output buffers, got {:?}",
        kernel.params
    );
}

fn run_spec(op: FoldOp, rows: u64, cols: u64, input: &[f32]) -> Vec<i32> {
    assert_eq!(input.len(), (rows * cols) as usize);
    let spec = grouped_arg_spec(op, rows, cols, Some(-1.0));
    let mut results = Vec::new();
    for target in [Target::cranelift(), Target::metal()] {
        let program = build(&spec, &target, KernelTier::Default)
            .unwrap_or_else(|err| panic!("{}: {err}", target.id));
        assert_single_stage_row_owner_plan(&program, &target);
        let mut memory = Memory::new()
            .with_buffer("x", Buffer::from_f32(input))
            .with_buffer("out", Buffer::zeroed(ScalarType::I32, rows as usize));
        run(&program, &mut memory).unwrap_or_else(|err| panic!("{}: {err}", target.id));
        let got = memory.buffer("out").unwrap().i32s().to_vec();
        if results.is_empty() {
            results = got;
        } else {
            assert_eq!(results, got, "CPU vs Metal oracle mismatch");
        }
    }
    results
}

#[allow(clippy::too_many_arguments)]
fn grouped_arg_mir_emission(
    op: MirReduceOp,
    rows: u64,
    cols: u64,
    key_axis: usize,
    use_term_helper: bool,
    identity_term: bool,
    fallback: Option<i64>,
) -> (
    KernelEmission,
    CollectionKernelPlan,
    TypeTable,
    Vec<MirFunction>,
) {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i32_id = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i64_id = types.primitive(Primitive::Int);
    let f32_ty = MirType::semantic(f32_id);
    let i32_ty = MirType::semantic(i32_id);
    let i64_ty = MirType::semantic(i64_id);
    let d0 = types.intern_index(IndexExpr::Literal(rows));
    let d1 = types.intern_index(IndexExpr::Literal(cols));
    let input_shape = types.intern_index(IndexExpr::Tuple(vec![d0, d1]));
    let output_shape = types.intern_index(IndexExpr::Literal(rows));
    let input_tensor = MirType::semantic(types.tensor_with_shape(f32_id, input_shape));
    let output_tensor = MirType::semantic(types.tensor_with_shape(i32_id, output_shape));
    let span = radix_lexer::Span::default();
    let param = |local, ty, mode| MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode,
        span,
    };

    let mut args = vec![
        MirOperand::Place(MirPlace::local(MirLocalId(0))),
        MirOperand::Constant(MirConstant::Int(rows as i64)),
        MirOperand::Constant(MirConstant::Int(cols as i64)),
    ];
    if let Some(value) = fallback {
        args.push(MirOperand::Constant(MirConstant::Int(value)));
    }
    let mut extra_functions = Vec::new();
    if use_term_helper {
        args.push(MirOperand::Constant(MirConstant::Function(MirFunctionId(
            2,
        ))));
        let term_body_stmt = if identity_term {
            Vec::new()
        } else {
            vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: radix_mir::MirBinOp::Add,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                            rhs: MirOperand::Constant(MirConstant::Float(1.0)),
                        },
                        ty: f32_ty,
                        span,
                    },
                },
                span,
            }]
        };
        let term_ret = if identity_term {
            MirOperand::Place(MirPlace::local(MirLocalId(3)))
        } else {
            MirOperand::Temp(MirTempId(0))
        };
        let term_temps = if identity_term {
            Vec::new()
        } else {
            vec![MirTemp {
                id: MirTempId(0),
                ty: f32_ty,
                span,
            }]
        };
        extra_functions.push(MirFunction {
            id: MirFunctionId(2),
            source: None,
            name: None,
            params: vec![
                param(1, i64_ty, MirParamMode::Owned),
                param(2, i64_ty, MirParamMode::Owned),
                param(3, f32_ty, MirParamMode::Owned),
            ],
            locals: vec![
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: i64_ty,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(2),
                    name: None,
                    ty: i64_ty,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(3),
                    name: None,
                    ty: f32_ty,
                    mutable: false,
                    span,
                },
            ],
            temps: term_temps,
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: term_body_stmt,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(term_ret)),
                    span,
                },
                span,
            }],
            return_ty: f32_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        });
    }
    args.push(MirOperand::Constant(MirConstant::Function(MirFunctionId(
        1,
    ))));

    let kernel = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, input_tensor, MirParamMode::Owned)],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: input_tensor,
            mutable: false,
            span,
        }],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: output_tensor,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ThreadReduce(MirFilumReduceOp {
                            virtual_domain: None,
                            ordered: false,
                            op,
                            form: MirFilumForm::Grid,
                            filum_binder: None,
                            term_binder: MirLocalId(3),
                            term_binder_name: None,
                            coordinates: vec![
                                MirFilumCoordinate {
                                    local: MirLocalId(1),
                                    name: None,
                                },
                                MirFilumCoordinate {
                                    local: MirLocalId(2),
                                    name: None,
                                },
                            ],
                            lane_width: 256,
                            term_body: Vec::new(),
                            term_captures: use_term_helper.then_some(0),
                            term_result: MirLocalId(3),
                            term_ty: f32_ty,
                            group: Some(MirFilumGroupOp {
                                dimensions: vec![rows],
                                result_element_ty: i32_ty,
                                keys: vec![MirFilumGroupKey {
                                    captures: 0,
                                    key_ty: i64_ty,
                                }],
                            }),
                        }),
                        args,
                        return_ty: output_tensor,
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
        return_ty: output_tensor,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let key_coord = if key_axis == 0 {
        MirLocalId(1)
    } else {
        MirLocalId(2)
    };
    let key = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            param(1, i64_ty, MirParamMode::Owned),
            param(2, i64_ty, MirParamMode::Owned),
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: i64_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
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
                        kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(key_coord))),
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
            rows * cols,
            Some(MirLocalId(0)),
        ),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            i32_ty,
            rows,
            None,
        ),
        extra_inputs: Vec::new(),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let mut functions = vec![kernel.clone(), key];
    functions.extend(extra_functions);
    (
        KernelEmission {
            function: kernel,
            signature,
            types: None,
        },
        CollectionKernelPlan::GridReduce {
            source_resource: Some(0),
            virtual_extents: None,
            result_presence: None,
            rank: 2,
            group_shape: Some(vec![rows]),
            workgroup: 256,
            partials_cap: 1024,
            partial_layout: crate::kernel_plan::GridReducePartialLayout::for_op(op, 4, 1),
        },
        types,
        functions,
    )
}

#[test]
fn grouped_arg_acceptance_rows_ties_signed_zero_nan_and_width_one() {
    // 1. Primary example rows [4.0, 4.0, 25.0] and [13.0, 1.0, 4.0].
    let primary = [4.0, 4.0, 25.0, 13.0, 1.0, 4.0];
    assert_eq!(run_spec(FoldOp::ArgMin, 2, 3, &primary), [0, 1]);
    assert_eq!(run_spec(FoldOp::ArgMax, 2, 3, &primary), [2, 0]);

    // 2. Later ties: first matching column wins.
    assert_eq!(run_spec(FoldOp::ArgMin, 1, 3, &[10.0, 2.0, 2.0]), [1]);
    assert_eq!(run_spec(FoldOp::ArgMax, 1, 3, &[1.0, 5.0, 5.0]), [1]);

    // 3. Width one: zero loop iterations, immediate column 0.
    assert_eq!(run_spec(FoldOp::ArgMin, 2, 1, &[42.0, -7.0]), [0, 0]);
    assert_eq!(run_spec(FoldOp::ArgMax, 2, 1, &[42.0, -7.0]), [0, 0]);

    // 4. Signed-zero ties: -0.0 and +0.0 compare equal, so column 0 wins.
    assert_eq!(
        run_spec(FoldOp::ArgMin, 2, 2, &[-0.0, 0.0, 0.0, -0.0]),
        [0, 0]
    );
    assert_eq!(
        run_spec(FoldOp::ArgMax, 2, 2, &[-0.0, 0.0, 0.0, -0.0]),
        [0, 0]
    );

    // 5. Mixed NaN / finite / infinite rows.
    let mixed = [
        f32::NAN,
        5.0,
        2.0,
        f32::NAN,
        -3.0,
        f32::NAN,
        f32::INFINITY,
        f32::NAN,
        f32::NEG_INFINITY,
    ];
    assert_eq!(run_spec(FoldOp::ArgMin, 3, 3, &mixed), [2, 1, 2]);
    assert_eq!(run_spec(FoldOp::ArgMax, 3, 3, &mixed), [1, 1, 0]);

    // 6. All-NaN row keeps column 0.
    let all_nan = [f32::NAN, f32::NAN, f32::NAN, f32::NAN, f32::NAN, f32::NAN];
    assert_eq!(run_spec(FoldOp::ArgMin, 2, 3, &all_nan), [0, 0]);
    assert_eq!(run_spec(FoldOp::ArgMax, 2, 3, &all_nan), [0, 0]);
}

#[test]
fn grouped_arg_multi_workgroup_rows_validate_and_execute() {
    let rows = 300u64;
    let cols = 4u64;
    let mut input = Vec::with_capacity((rows * cols) as usize);
    let mut expected_min = Vec::with_capacity(rows as usize);
    let mut expected_max = Vec::with_capacity(rows as usize);
    for r in 0..rows {
        let base = (r % 5) as i32;
        let row = match base {
            0 => [1.0, 2.0, 3.0, 4.0],
            1 => [5.0, -2.0, 9.0, 9.0],
            2 => [f32::NAN, 7.0, 7.0, -1.0],
            3 => [f32::NAN, f32::NAN, f32::NAN, f32::NAN],
            _ => [8.0, 8.0, 10.0, 1.0],
        };
        input.extend_from_slice(&row);
        expected_min.push(match base {
            0 => 0,
            1 => 1,
            2 => 3,
            3 => 0,
            _ => 3,
        });
        expected_max.push(match base {
            0 => 3,
            1 => 2,
            2 => 1,
            3 => 0,
            _ => 2,
        });
    }
    assert_eq!(run_spec(FoldOp::ArgMin, rows, cols, &input), expected_min);
    assert_eq!(run_spec(FoldOp::ArgMax, rows, cols, &input), expected_max);
}

#[test]
fn grouped_arg_mir_identity_and_declared_paths_lower_and_run() {
    let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::I32)]);
    let input = [4.0, 4.0, 25.0, 13.0, 1.0, 4.0];

    for op in [MirReduceOp::ArgMin, MirReduceOp::ArgMax] {
        for (use_term_helper, fallback) in [(false, None), (true, Some(-1))] {
            let (emission, plan, types, functions) =
                grouped_arg_mir_emission(op, 2, 3, 0, use_term_helper, true, fallback);
            let context = MirValidationContext::new(&types);
            let operands = grid_operands(&emission, &plan, &functions, &context)
                .unwrap_or_else(|err| panic!("{op:?}, helper={use_term_helper}: {err}"));
            assert_eq!(operands.op, op);
            assert!(operands.term.is_none());
            assert_eq!(
                operands.retained_prefix,
                Some(RetainedPrefix {
                    dims: vec![2, 3],
                    retained: 1,
                    rows: 2,
                    width: 3,
                })
            );
            assert_eq!(operands.group_empty, fallback.map(|v| v as f64));

            for target in [Target::cranelift(), Target::metal()] {
                let spec = grid_spec("nearest", &operands, &elems, Determinism::Bounded, &target)
                    .unwrap_or_else(|err| panic!("{}: {err}", target.id));
                check(&spec).unwrap_or_else(|err| panic!("{}: {err}", target.id));
                let [program] = lower_grid_kernel(
                    "nearest",
                    &operands,
                    &elems,
                    &target,
                    KernelTier::Default,
                    Determinism::Bounded,
                )
                .unwrap_or_else(|err| panic!("{}: {err}", target.id))
                .try_into()
                .unwrap();
                assert_single_stage_row_owner_plan(&program, &target);

                let mut memory = Memory::new()
                    .with_buffer("b0", Buffer::from_f32(&input))
                    .with_buffer("b1", Buffer::zeroed(ScalarType::I32, 2));
                run(&program, &mut memory).unwrap_or_else(|err| panic!("{}: {err}", target.id));
                let expected = if op == MirReduceOp::ArgMin {
                    [0, 1]
                } else {
                    [2, 0]
                };
                assert_eq!(memory.buffer("b1").unwrap().i32s(), &expected);
            }
        }
    }
}

#[test]
fn grouped_arg_rejects_invalid_specs_operands_and_mir_fail_closed() {
    let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::I32)]);

    // 1. Direct spec rejections across build_arg_rows / build / check.
    let mut missing_group = grouped_arg_spec(FoldOp::ArgMin, 2, 3, None);
    missing_group.group = None;
    let valid_prefix = RetainedPrefix {
        dims: vec![2, 3],
        retained: 1,
        rows: 2,
        width: 3,
    };
    assert!(
        super::arg_rows::build_arg_rows(
            &missing_group,
            &valid_prefix,
            &Target::cranelift(),
            KernelTier::Default,
        )
        .is_err()
    );
    let mut empty_group = grouped_arg_spec(FoldOp::ArgMin, 2, 3, None);
    empty_group.group = Some(ScanGroup { axes: Vec::new() });
    assert!(check(&empty_group).is_err());
    assert!(build(&empty_group, &Target::cranelift(), KernelTier::Default).is_err());

    let empty_row = grouped_arg_spec(FoldOp::ArgMin, 2, 0, None);
    assert!(check(&empty_row).is_err());
    assert!(build(&empty_row, &Target::metal(), KernelTier::Default).is_err());

    let empty_batch = grouped_arg_spec(FoldOp::ArgMax, 0, 3, None);
    assert!(check(&empty_batch).is_err());
    assert!(build(&empty_batch, &Target::cranelift(), KernelTier::Default).is_err());

    for bad_out in [ScalarType::F32, ScalarType::I64, ScalarType::U32] {
        let mut s = grouped_arg_spec(FoldOp::ArgMin, 2, 3, None);
        s.output_elem = bad_out;
        assert!(
            check(&s).is_err(),
            "expected refusal for output {bad_out:?}"
        );
        assert!(build(&s, &Target::cranelift(), KernelTier::Default).is_err());
    }

    for bad_src in [ScalarType::F64, ScalarType::I32, ScalarType::I64] {
        let mut s = grouped_arg_spec(FoldOp::ArgMin, 2, 3, None);
        s.elem = bad_src;
        assert!(
            check(&s).is_err(),
            "expected refusal for source {bad_src:?}"
        );
        assert!(build(&s, &Target::metal(), KernelTier::Default).is_err());
    }

    let mut key_j = grouped_arg_spec(FoldOp::ArgMin, 2, 3, None);
    key_j.group.as_mut().unwrap().axes[0].value = Expr::Var(VarId(KEY_VAR_BASE + 1));
    assert!(check(&key_j).is_err());
    assert!(build(&key_j, &Target::cranelift(), KernelTier::Default).is_err());

    let mut captured = grouped_arg_spec(FoldOp::ArgMin, 2, 3, None);
    captured.group_captures.push(TermCapture::Scalar {
        name: "k".into(),
        ty: ScalarType::I32,
    });
    assert!(check(&captured).is_err());
    assert!(build(&captured, &Target::cranelift(), KernelTier::Default).is_err());

    let mut with_term = grouped_arg_spec(FoldOp::ArgMin, 2, 3, None);
    with_term.term = Some(TermStage {
        coords: vec![VarId(100), VarId(101)],
        element: VarId(102),
        element_scalar: ScalarType::F32,
        element_lanes: 1,
        block: Vec::new(),
        value: lit_f32(1.0),
        value_scalar: ScalarType::F32,
        captures: Vec::new(),
    });
    assert!(check(&with_term).is_err());
    assert!(build(&with_term, &Target::cranelift(), KernelTier::Default).is_err());

    let unrepresentable_col = grouped_arg_spec(FoldOp::ArgMin, 1, (i32::MAX as u64) + 2, None);
    assert!(check(&unrepresentable_col).is_err());
    assert!(
        build(
            &unrepresentable_col,
            &Target::cranelift(),
            KernelTier::Default
        )
        .is_err()
    );

    let over_index_limit = grouped_arg_spec(FoldOp::ArgMin, 4, (INDEX_LIMIT / 4) + 1, None);
    assert!(check(&over_index_limit).is_err());
    assert!(build(&over_index_limit, &Target::cranelift(), KernelTier::Default).is_err());

    let mut nonzero_out = grouped_arg_spec(FoldOp::ArgMin, 2, 3, None);
    nonzero_out.out_index = OutIndex::Const(1);
    assert!(check(&nonzero_out).is_err());
    assert!(build(&nonzero_out, &Target::cranelift(), KernelTier::Default).is_err());

    let mut ordered = grouped_arg_spec(FoldOp::ArgMin, 2, 3, None);
    ordered.ordered = true;
    assert!(check(&ordered).is_err());
    assert!(build(&ordered, &Target::cranelift(), KernelTier::Default).is_err());

    for bad_fallback in [
        f64::NAN,
        f64::INFINITY,
        1.5,
        (i32::MAX as f64) + 1.0,
        (i32::MIN as f64) - 1.0,
    ] {
        let bad = grouped_arg_spec(FoldOp::ArgMin, 2, 3, Some(bad_fallback));
        assert!(check(&bad).is_err(), "bad fallback {bad_fallback}");
        assert!(build(&bad, &Target::cranelift(), KernelTier::Default).is_err());
    }

    let mut bad_rank = grouped_arg_spec(FoldOp::ArgMin, 2, 3, None);
    bad_rank.group.as_mut().unwrap().axes[0]
        .coords
        .push(VarId(KEY_VAR_BASE + 2));
    assert!(check(&bad_rank).is_err());
    assert!(build(&bad_rank, &Target::cranelift(), KernelTier::Default).is_err());

    let mut symbolic_count = grouped_arg_spec(FoldOp::ArgMin, 2, 3, None);
    symbolic_count.count = Size::Mul(
        Box::new(Size::extent("x", 0)),
        Box::new(Size::extent("x", 1)),
    );
    assert!(check(&symbolic_count).is_err());
    assert!(build(&symbolic_count, &Target::cranelift(), KernelTier::Default).is_err());

    // Lossy key conversion chains (narrowing I8 or float F32 round-trip) must fail closed.
    for lossy_ty in [ScalarType::I8, ScalarType::F32] {
        let mut lossy_key = grouped_arg_spec(FoldOp::ArgMin, 2, 3, None);
        let coord0 = VarId(KEY_VAR_BASE);
        lossy_key.group.as_mut().unwrap().axes[0].value =
            convert(convert(Expr::Var(coord0), lossy_ty), ScalarType::I64);
        assert!(check(&lossy_key).is_err(), "lossy {lossy_ty:?} key");
        assert!(
            build(&lossy_key, &Target::cranelift(), KernelTier::Default).is_err(),
            "lossy {lossy_ty:?} key build"
        );
    }

    // Non-Plain StorePolicy must fail closed in spec check/build and operand lowering.
    for policy in [
        StorePolicy::Trapping,
        StorePolicy::Wrapping,
        StorePolicy::Saturating,
    ] {
        let mut bad_policy = grouped_arg_spec(FoldOp::ArgMin, 2, 3, None);
        bad_policy.output_policy = policy;
        assert!(check(&bad_policy).is_err(), "policy {policy:?}");
        assert!(
            build(&bad_policy, &Target::cranelift(), KernelTier::Default).is_err(),
            "policy {policy:?} build"
        );
    }

    // 2. Operand-level rejections (rank != 2, missing retained_prefix, nonzero out_index, etc.).
    let (emission, plan, types, functions) =
        grouped_arg_mir_emission(MirReduceOp::ArgMin, 2, 3, 0, true, true, Some(-1));
    let context = MirValidationContext::new(&types);
    let base_operands = grid_operands(&emission, &plan, &functions, &context).unwrap();

    for target in [Target::cranelift(), Target::metal()] {
        let mut lossy_op = base_operands.clone();
        let coord0 = VarId(KEY_VAR_BASE);
        lossy_op.group.as_mut().unwrap().axes[0].value =
            convert(convert(Expr::Var(coord0), ScalarType::I8), ScalarType::I64);
        assert!(
            lower_grid_kernel(
                "k",
                &lossy_op,
                &elems,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .is_err()
        );

        for policy in [StorePolicy::Wrapping, StorePolicy::Saturating] {
            let mut bad_policy_op = base_operands.clone();
            bad_policy_op.output_policy = policy;
            assert!(
                lower_grid_kernel(
                    "k",
                    &bad_policy_op,
                    &elems,
                    &target,
                    KernelTier::Default,
                    Determinism::Bounded,
                )
                .is_err()
            );
        }

        let mut record_op = base_operands.clone();
        record_op.input_record = true;
        assert!(
            lower_grid_kernel(
                "k",
                &record_op,
                &elems,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .is_err()
        );

        let mut precond_op = base_operands.clone();
        precond_op.preconditions.push(GridPrecondition {
            cond: GridPrecondExpr::Bool(false),
        });
        assert!(
            lower_grid_kernel(
                "k",
                &precond_op,
                &elems,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .is_err()
        );
        let mut missing_prefix = base_operands.clone();
        missing_prefix.retained_prefix = None;
        assert!(
            lower_grid_kernel(
                "k",
                &missing_prefix,
                &elems,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .is_err()
        );

        let mut bad_rank_operands = base_operands.clone();
        bad_rank_operands.rank = 3;
        bad_rank_operands.retained_prefix = Some(RetainedPrefix {
            dims: vec![2, 3, 1],
            retained: 1,
            rows: 2,
            width: 3,
        });
        assert!(
            lower_grid_kernel(
                "k",
                &bad_rank_operands,
                &elems,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .is_err()
        );

        let mut nonzero_out_op = base_operands.clone();
        nonzero_out_op.out_index = OutOperand::Const(1);
        assert!(
            lower_grid_kernel(
                "k",
                &nonzero_out_op,
                &elems,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .is_err()
        );

        let mut cpu_key = base_operands.clone();
        cpu_key.cpu_only_group_key = true;
        assert!(
            lower_grid_kernel(
                "k",
                &cpu_key,
                &elems,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .is_err()
        );

        let mut copy_op = base_operands.clone();
        copy_op.cpu_only_group_copy = true;
        assert!(
            lower_grid_kernel(
                "k",
                &copy_op,
                &elems,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .is_err()
        );
    }

    // 3. MIR-level rejections: key [j] and non-identity term helper fail closed.
    let (bad_key_em, bad_key_plan, bad_key_types, bad_key_fns) =
        grouped_arg_mir_emission(MirReduceOp::ArgMin, 2, 3, 1, false, true, None);
    let bad_key_ctx = MirValidationContext::new(&bad_key_types);
    assert!(grid_operands(&bad_key_em, &bad_key_plan, &bad_key_fns, &bad_key_ctx).is_err());

    let (bad_term_em, bad_term_plan, bad_term_types, bad_term_fns) =
        grouped_arg_mir_emission(MirReduceOp::ArgMin, 2, 3, 0, true, false, None);
    let bad_term_ctx = MirValidationContext::new(&bad_term_types);
    assert!(grid_operands(&bad_term_em, &bad_term_plan, &bad_term_fns, &bad_term_ctx).is_err());
}
