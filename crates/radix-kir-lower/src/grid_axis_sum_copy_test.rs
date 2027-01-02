//! Direct-store typed axis sums written to a mutable output buffer.

use super::{GridForm, grid_form, lower_grid_kernel};
use crate::grid_reduce::{TERM_VAR_BASE, TermCapture, TermStage};
use crate::{CollectionKernelPlan, KernelEmission, LowerError};
use radix_kir::{Determinism, Expr, KernelTier, ScalarType, Target, VarId};
use radix_kir_oracle::{Buffer, Memory, run};
use radix_mir::{
    MirBlock, MirBlockId, MirConstant, MirFilumCoordinate, MirFilumForm, MirFilumGroupKey,
    MirFilumGroupOp, MirFilumReduceOp, MirFunction, MirFunctionId, MirIntrinsic,
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirLocal, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirProjection, MirReduceOp, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, MirValue, MirValueId, MirValueKind, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};
use std::collections::BTreeMap;

/// Build a rank-2 typed axis sum written directly to a mutable output buffer.
fn axis_sum_copy_fixture(
    rows: u64,
    cols: u64,
    axis: u8,
) -> (KernelEmission, CollectionKernelPlan, TypeTable, MirFunction) {
    assert!(axis <= 1);
    let kept_dim = if axis == 1 { rows } else { cols };
    let kept_param = if axis == 1 { 0 } else { 1 };

    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i64_id = types.primitive(Primitive::Int);
    let void_id = types.primitive(Primitive::Void);
    let f32_ty = MirType::semantic(f32_id);
    let i64 = MirType::semantic(i64_id);
    let void_ty = MirType::semantic(void_id);
    let row_dim = types.intern_index(IndexExpr::Literal(rows));
    let col_dim = types.intern_index(IndexExpr::Literal(cols));
    let in_shape = types.intern_index(IndexExpr::Tuple(vec![row_dim, col_dim]));
    let out_shape = types.intern_index(IndexExpr::Literal(kept_dim));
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

    let kernel = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            param(0, input_tensor, MirParamMode::Owned),
            param(1, output_tensor, MirParamMode::MutRef),
        ],
        locals: vec![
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
        ],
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
                                op: MirReduceOp::Sum,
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
                                    dimensions: vec![kept_dim],
                                    result_element_ty: f32_ty,
                                    keys: vec![MirFilumGroupKey {
                                        captures: 0,
                                        key_ty: i64,
                                    }],
                                }),
                            }),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Constant(MirConstant::Int(rows as i64)),
                                MirOperand::Constant(MirConstant::Int(cols as i64)),
                                MirOperand::Constant(MirConstant::Function(MirFunctionId(1))),
                            ],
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
            param(0, i64, MirParamMode::Owned),
            param(1, i64, MirParamMode::Owned),
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: i64,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: i64,
                mutable: false,
                span,
            },
        ],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: i64,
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
                            MirLocalId(kept_param),
                        ))),
                        ty: i64,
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
        return_ty: i64,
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
            kept_dim,
            1,
        ),
        extra_inputs: Vec::new(),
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
        group_shape: Some(vec![kept_dim]),
        workgroup: 256,
        partials_cap: 1024,
        partial_layout: crate::kernel_plan::GridReducePartialLayout::for_op(MirReduceOp::Sum, 4, 2),
    };
    (emission, plan, types, key)
}

fn assert_gpu_oracle_sum(rows: u64, cols: u64, axis: u8) {
    let (emission, plan, types, key) = axis_sum_copy_fixture(rows, cols, axis);
    let context = MirValidationContext::new(&types);
    let functions = [emission.function.clone(), key];
    let GridForm::Whole(operands) =
        grid_form(&emission, &plan, &functions, &context).expect("direct-store axis sum")
    else {
        panic!("expected GridForm::Whole for direct-store axis sum");
    };
    assert!(operands.declared_body);
    assert!(operands.cpu_only_group_copy);
    assert!(!operands.cpu_only_group_key);

    let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::F32)]);
    let input: Vec<f32> = (0..(rows * cols)).map(|i| (i + 1) as f32).collect();
    let out_len = if axis == 1 { rows } else { cols } as usize;
    let mut expected = vec![0.0_f32; out_len];
    for r in 0..rows as usize {
        for c in 0..cols as usize {
            let bucket = if axis == 1 { r } else { c };
            expected[bucket] += input[r * cols as usize + c];
        }
    }

    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let mut programs = lower_grid_kernel(
            "sum_axis_mut",
            &operands,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_or_else(|error| panic!("{}: unexpected refusal: {error}", target.id));
        assert_eq!(programs.len(), 1);
        let program = &mut programs[0];
        let stages: Vec<&str> = program.stages.iter().map(|stage| stage.name()).collect();
        assert_eq!(
            stages,
            [
                "sum_axis_mut.init",
                "sum_axis_mut.chunks",
                "sum_axis_mut.combine"
            ]
        );
        radix_kir::validate(program, &target)
            .unwrap_or_else(|error| panic!("{}: invalid KIR: {error:?}", target.id));

        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&input))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, out_len))
            .with_extent("b0", 0, rows)
            .with_extent("b0", 1, cols)
            .with_extent("b1", 0, out_len as u64);
        run(program, &mut memory).expect("oracle runs grouped direct-store axis sum");
        let got: Vec<f32> = memory.buffer("b1").expect("output buffer").f32s();
        assert_eq!(
            got, expected,
            "{} [{rows}, {cols}] axis {axis}: wrong sums",
            target.id
        );
    }
}

fn assert_refused_recipe(
    label: &str,
    result: Result<Vec<radix_kir::Program>, LowerError>,
    want: &str,
) {
    assert!(
        matches!(result, Err(LowerError::NotYet { recipe }) if recipe == want),
        "{label}: expected NotYet({want:?}), got {result:?}"
    );
}

#[test]
fn direct_gpu_grouped_axis_sum_copy_validates_and_preserves_refusals() {
    // Concrete [64, 4096] -> [64] validates on all three GPU targets.
    let (big_emission, big_plan, big_types, big_key) = axis_sum_copy_fixture(64, 4096, 1);
    let big_context = MirValidationContext::new(&big_types);
    let big_functions = [big_emission.function.clone(), big_key];
    let GridForm::Whole(big_operands) =
        grid_form(&big_emission, &big_plan, &big_functions, &big_context)
            .expect("direct-store [64, 4096] axis 1")
    else {
        panic!("expected GridForm::Whole for [64, 4096] axis 1");
    };
    let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::F32)]);
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let programs = lower_grid_kernel(
            "sum_typed_axis1",
            &big_operands,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_or_else(|error| panic!("{}: [64, 4096] refused: {error}", target.id));
        assert_eq!(programs.len(), 1);
        radix_kir::validate(&programs[0], &target)
            .unwrap_or_else(|error| panic!("{}: invalid KIR: {error:?}", target.id));
    }

    // Rectangular oracle verification across both axes and reversed dimensions.
    assert_gpu_oracle_sum(3, 5, 1);
    assert_gpu_oracle_sum(5, 3, 1);
    assert_gpu_oracle_sum(3, 5, 0);
    assert_gpu_oracle_sum(5, 3, 0);

    // Proven positional copy-into identity sums lower linearly without the
    // rescan bucket cap; non-positional copy-into forms still refuse > 8 buckets.
    let cpu_big = lower_grid_kernel(
        "sum_typed_axis1",
        &big_operands,
        &elems,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("cpu positional copy-into identity sum lowers linearly for > 8 buckets");
    assert_eq!(cpu_big.len(), 1);
    radix_kir::validate(&cpu_big[0], &Target::cranelift()).expect("cpu big KIR validates");
    assert_eq!(
        cpu_big[0]
            .stages
            .iter()
            .map(|stage| stage.name())
            .collect::<Vec<_>>(),
        ["sum_typed_axis1.exact", "sum_typed_axis1.publish"]
    );
    let mut non_positional_big = big_operands.clone();
    non_positional_big.cpu_only_group_key = true;
    assert_refused_recipe(
        "cpu non-positional > 8 buckets",
        lower_grid_kernel(
            "sum_typed_axis1",
            &non_positional_big,
            &elems,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        ),
        "an exact grouped sum with too many buckets for CPU rescans",
    );
    let (small_emission, small_plan, small_types, small_key) = axis_sum_copy_fixture(3, 5, 1);
    let small_context = MirValidationContext::new(&small_types);
    let small_functions = [small_emission.function.clone(), small_key];
    let GridForm::Whole(small_operands) = grid_form(
        &small_emission,
        &small_plan,
        &small_functions,
        &small_context,
    )
    .unwrap() else {
        panic!("expected GridForm::Whole");
    };
    let cpu_programs = lower_grid_kernel(
        "sum_small_axis1",
        &small_operands,
        &elems,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("cpu <= 8 buckets lowers via exact grouped sum");
    radix_kir::validate(&cpu_programs[0], &Target::cranelift()).expect("cpu KIR validates");

    // Non-qualifying direct-copy forms keep their exact refusals on GPU.
    let copy_refusal = "a grouped or arg grid reduction followed by more body";
    let mut non_sum = small_operands.clone();
    non_sum.op = MirReduceOp::Max;
    assert_refused_recipe(
        "max copy",
        lower_grid_kernel(
            "k",
            &non_sum,
            &elems,
            &Target::metal(),
            KernelTier::Default,
            Determinism::Bounded,
        ),
        copy_refusal,
    );
    let mut arg_op = small_operands.clone();
    arg_op.op = MirReduceOp::ArgMax;
    assert_refused_recipe(
        "argmax copy",
        lower_grid_kernel(
            "k",
            &arg_op,
            &elems,
            &Target::metal(),
            KernelTier::Default,
            Determinism::Bounded,
        ),
        copy_refusal,
    );
    let mut cpu_key = small_operands.clone();
    cpu_key.cpu_only_group_key = true;
    assert_refused_recipe(
        "unproven key copy",
        lower_grid_kernel(
            "k",
            &cpu_key,
            &elems,
            &Target::metal(),
            KernelTier::Default,
            Determinism::Bounded,
        ),
        copy_refusal,
    );
    let mut ordered = small_operands.clone();
    ordered.ordered = true;
    assert_refused_recipe(
        "ordered copy",
        lower_grid_kernel(
            "k",
            &ordered,
            &elems,
            &Target::metal(),
            KernelTier::Default,
            Determinism::Bounded,
        ),
        copy_refusal,
    );
    let mut with_term = small_operands.clone();
    with_term.term = Some(super::GridTerm {
        stage: TermStage {
            coords: vec![VarId(TERM_VAR_BASE), VarId(TERM_VAR_BASE + 1)],
            element: VarId(TERM_VAR_BASE + 2),
            element_scalar: ScalarType::F32,
            element_lanes: 1,
            block: Vec::new(),
            value: Expr::Var(VarId(TERM_VAR_BASE + 2)),
            value_scalar: ScalarType::F32,
            captures: Vec::new(),
        },
    });
    assert_refused_recipe(
        "computed term copy",
        lower_grid_kernel(
            "k",
            &with_term,
            &elems,
            &Target::metal(),
            KernelTier::Default,
            Determinism::Bounded,
        ),
        copy_refusal,
    );
    let mut with_capture = small_operands.clone();
    with_capture.group_captures.push(TermCapture::Scalar {
        name: "c0".to_owned(),
        ty: ScalarType::F32,
    });
    assert_refused_recipe(
        "captured key copy",
        lower_grid_kernel(
            "k",
            &with_capture,
            &elems,
            &Target::metal(),
            KernelTier::Default,
            Determinism::Bounded,
        ),
        copy_refusal,
    );
    let f64_elems = BTreeMap::from([(0, ScalarType::F64), (1, ScalarType::F64)]);
    assert_refused_recipe(
        "f64 copy",
        lower_grid_kernel(
            "k",
            &small_operands,
            &f64_elems,
            &Target::metal(),
            KernelTier::Default,
            Determinism::Bounded,
        ),
        copy_refusal,
    );
    let i32_elems = BTreeMap::from([(0, ScalarType::I32), (1, ScalarType::I32)]);
    assert_refused_recipe(
        "i32 copy",
        lower_grid_kernel(
            "k",
            &small_operands,
            &i32_elems,
            &Target::metal(),
            KernelTier::Default,
            Determinism::Bounded,
        ),
        copy_refusal,
    );
    assert_refused_recipe(
        "wgsl copy",
        lower_grid_kernel(
            "k",
            &small_operands,
            &elems,
            &Target::wgsl(),
            KernelTier::Default,
            Determinism::Bounded,
        ),
        copy_refusal,
    );

    // Returned (non-copy) declared rank-2 1-axis f32 sum now lowers on Metal,
    // while non-Metal GPU targets keep their refusal.
    let mut returned_declared = small_operands.clone();
    returned_declared.cpu_only_group_copy = false;
    let metal_programs = lower_grid_kernel(
        "k",
        &returned_declared,
        &elems,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("returned declared rank-2 f32 axis sum lowers on Metal");
    assert_eq!(metal_programs.len(), 1);
    radix_kir::validate(&metal_programs[0], &Target::metal())
        .expect("returned declared rank-2 f32 Metal KIR validates");
    for non_metal in [
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
        Target::wgsl(),
    ] {
        assert_refused_recipe(
            &format!("returned declared rank-2 axis sum on {}", non_metal.id),
            lower_grid_kernel(
                "k",
                &returned_declared,
                &elems,
                &non_metal,
                KernelTier::Default,
                Determinism::Bounded,
            ),
            "a grid reduction whose term is a declared body",
        );
    }

    // Non-direct-store bodies remain refused by `grid_form`.
    let mut projected = small_emission.clone();
    let MirStatementKind::Assign { place, .. } =
        &mut projected.function.blocks[0].statements[1].kind
    else {
        unreachable!()
    };
    place
        .projections
        .push(MirProjection::Index(MirOperand::Constant(
            MirConstant::Int(0),
        )));
    assert!(matches!(
        grid_form(&projected, &small_plan, &[projected.function.clone(), small_functions[1].clone()], &small_context),
        Err(LowerError::NotYet { recipe }) if recipe == copy_refusal
    ));

    let mut extra_stmt = small_emission.clone();
    extra_stmt.function.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(1)),
            value: MirValue {
                id: MirValueId(1),
                kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                ty: extra_stmt.function.temps[0].ty,
                span: extra_stmt.function.span,
            },
        },
        span: extra_stmt.function.span,
    });
    assert!(matches!(
        grid_form(&extra_stmt, &small_plan, &[extra_stmt.function.clone(), small_functions[1].clone()], &small_context),
        Err(LowerError::NotYet { recipe }) if recipe == copy_refusal
    ));

    let mut wrong_count = small_emission;
    wrong_count.signature.output.element_count = 99;
    assert!(matches!(
        grid_form(&wrong_count, &small_plan, &[wrong_count.function.clone(), small_functions[1].clone()], &small_context),
        Err(LowerError::NotYet { recipe }) if recipe == copy_refusal
    ));
}
