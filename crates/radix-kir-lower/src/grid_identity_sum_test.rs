//! Pure MIR/KIR plan-identity invariant tests for grouped identity axis sums (`#4892` / `#4894`).

use super::{
    GridForm, grid_form, grid_operands, grid_spec, lower_grid_kernel, returns_its_element,
};
use crate::{CollectionKernelPlan, KernelEmission, LowerError};
use radix_kir::{Determinism, KernelTier, ScalarType, Target};
use radix_kir_oracle::{Buffer, Memory, run};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirConversion, MirConversionFlavor,
    MirFilumCoordinate, MirFilumForm, MirFilumGroupKey, MirFilumGroupOp, MirFilumReduceOp,
    MirFunction, MirFunctionId, MirIntrinsic, MirKernelDispatchSize, MirKernelResource,
    MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature,
    MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirProjection, MirReduceOp,
    MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId, MirValueKind,
    MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
enum TermSpelling {
    Declared,
    DirectReturn,
    CopyChain,
    ComputedSquare,
}

fn param(local: u32, ty: MirType, mode: MirParamMode) -> MirParam {
    MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode,
        span: radix_lexer::Span::default(),
    }
}

fn local_decl(id: u32, ty: MirType, mutable: bool) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span: radix_lexer::Span::default(),
    }
}

fn local_place(id: u32) -> MirPlace {
    MirPlace::local(MirLocalId(id))
}

fn temp_place(id: u32) -> MirPlace {
    MirPlace::temp(MirTempId(id))
}

fn resource(
    binding: u32,
    role: MirKernelResourceRole,
    access: MirKernelResourceAccess,
    element_ty: MirType,
    element_count: u64,
    source_local: Option<MirLocalId>,
) -> MirKernelResource {
    MirKernelResource {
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
    }
}

/// Build a returned grouped sum fixture over `shape` keeping `kept_axes` (`[0]` for axis 1 on
/// rank 2, `[1]` for axis 0 on rank 2, `[0, 1]` for axis 2 on rank 3).
fn grouped_axis_sum_fixture(
    shape: &[u64],
    kept_axes: &[usize],
    elem_prim: Primitive,
    elem_width: Option<NumericWidth>,
    spelling: TermSpelling,
) -> (
    KernelEmission,
    CollectionKernelPlan,
    TypeTable,
    Vec<MirFunction>,
) {
    let mut types = TypeTable::new();
    let elem_id = match elem_width {
        Some(width) => types.sized_numeric(elem_prim, width),
        None => types.primitive(elem_prim),
    };
    let i64_id = types.primitive(Primitive::Int);
    let elem_ty = MirType::semantic(elem_id);
    let i64_ty = MirType::semantic(i64_id);
    let span = radix_lexer::Span::default();

    let in_dims: Vec<_> = shape
        .iter()
        .map(|&d| types.intern_index(IndexExpr::Literal(d)))
        .collect();
    let in_shape = types.intern_index(IndexExpr::Tuple(in_dims));
    let out_dims: Vec<_> = kept_axes
        .iter()
        .map(|&axis| types.intern_index(IndexExpr::Literal(shape[axis])))
        .collect();
    let out_shape = if let [only] = out_dims.as_slice() {
        *only
    } else {
        types.intern_index(IndexExpr::Tuple(out_dims))
    };
    let input_tensor = MirType::semantic(types.tensor_with_shape(elem_id, in_shape));
    let output_tensor = MirType::semantic(types.tensor_with_shape(elem_id, out_shape));

    let rank = shape.len();
    let group_dims: Vec<u64> = kept_axes.iter().map(|&axis| shape[axis]).collect();
    let out_count: u64 = group_dims.iter().product();
    let in_count: u64 = shape.iter().product();

    let term_captures = match spelling {
        TermSpelling::Declared => None,
        TermSpelling::DirectReturn | TermSpelling::CopyChain | TermSpelling::ComputedSquare => {
            Some(0)
        }
    };
    let coordinates: Vec<_> = (0..rank)
        .map(|axis| MirFilumCoordinate {
            local: MirLocalId(10 + axis as u32),
            name: None,
        })
        .collect();
    let term_binder = MirLocalId(10 + rank as u32);

    let mut args = vec![MirOperand::Place(local_place(0))];
    for &dim in shape {
        args.push(MirOperand::Constant(MirConstant::Int(dim as i64)));
    }
    if term_captures.is_some() {
        args.push(MirOperand::Constant(MirConstant::Function(MirFunctionId(
            1,
        ))));
    }
    let key_base_id = 2u32;
    for idx in 0..kept_axes.len() {
        args.push(MirOperand::Constant(MirConstant::Function(MirFunctionId(
            key_base_id + idx as u32,
        ))));
    }

    let kernel = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, input_tensor, MirParamMode::Owned)],
        locals: vec![local_decl(0, input_tensor, false)],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: output_tensor,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(temp_place(0)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ThreadReduce(MirFilumReduceOp {
                            virtual_domain: None,
                            ordered: false,
                            op: MirReduceOp::Sum,
                            form: MirFilumForm::Grid,
                            filum_binder: None,
                            term_binder,
                            term_binder_name: None,
                            coordinates,
                            lane_width: 256,
                            term_body: Vec::new(),
                            term_captures,
                            term_result: term_binder,
                            term_ty: elem_ty,
                            group: Some(MirFilumGroupOp {
                                dimensions: group_dims.clone(),
                                result_element_ty: elem_ty,
                                keys: kept_axes
                                    .iter()
                                    .map(|_| MirFilumGroupKey {
                                        captures: 0,
                                        key_ty: i64_ty,
                                    })
                                    .collect(),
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

    let mut functions = vec![kernel.clone()];

    if term_captures.is_some() {
        let mut params = Vec::with_capacity(rank + 1);
        let mut locals = Vec::with_capacity(rank + 2);
        for axis in 0..rank as u32 {
            params.push(param(axis, i64_ty, MirParamMode::Owned));
            locals.push(local_decl(axis, i64_ty, false));
        }
        let elem_local = rank as u32;
        params.push(param(elem_local, elem_ty, MirParamMode::Owned));
        locals.push(local_decl(elem_local, elem_ty, false));

        let (temps, statements, returned) = match spelling {
            TermSpelling::Declared => unreachable!(),
            TermSpelling::DirectReturn => (
                Vec::new(),
                Vec::new(),
                MirOperand::Place(local_place(elem_local)),
            ),
            TermSpelling::CopyChain => {
                let copy_local = elem_local + 1;
                locals.push(local_decl(copy_local, elem_ty, false));
                let temps = vec![MirTemp {
                    id: MirTempId(0),
                    ty: elem_ty,
                    span,
                }];
                let statements = vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: temp_place(0),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Place(local_place(
                                    elem_local,
                                ))),
                                ty: elem_ty,
                                span,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: local_place(copy_local),
                            value: MirValue {
                                id: MirValueId(1),
                                kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                                ty: elem_ty,
                                span,
                            },
                        },
                        span,
                    },
                ];
                (
                    temps,
                    statements,
                    MirOperand::Place(local_place(copy_local)),
                )
            }
            TermSpelling::ComputedSquare => {
                let temps = vec![MirTemp {
                    id: MirTempId(0),
                    ty: elem_ty,
                    span,
                }];
                let statements = vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: temp_place(0),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Mul,
                                lhs: MirOperand::Place(local_place(elem_local)),
                                rhs: MirOperand::Place(local_place(elem_local)),
                            },
                            ty: elem_ty,
                            span,
                        },
                    },
                    span,
                }];
                (temps, statements, MirOperand::Temp(MirTempId(0)))
            }
        };

        functions.push(MirFunction {
            id: MirFunctionId(1),
            source: None,
            name: None,
            params,
            locals,
            temps,
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(returned)),
                    span,
                },
                span,
            }],
            return_ty: elem_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        });
    }

    for (idx, &kept_axis) in kept_axes.iter().enumerate() {
        let params: Vec<_> = (0..rank as u32)
            .map(|axis| param(axis, i64_ty, MirParamMode::Owned))
            .collect();
        let locals: Vec<_> = (0..rank as u32)
            .map(|axis| local_decl(axis, i64_ty, false))
            .collect();
        functions.push(MirFunction {
            id: MirFunctionId(key_base_id + idx as u32),
            source: None,
            name: None,
            params,
            locals,
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(local_place(
                        kept_axis as u32,
                    )))),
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
        });
    }

    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            elem_ty,
            in_count,
            Some(MirLocalId(0)),
        ),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            elem_ty,
            out_count,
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

    let emission = KernelEmission {
        function: kernel,
        signature,
        types: None,
    };
    let plan = CollectionKernelPlan::GridReduce {
        source_resource: Some(0),
        virtual_extents: None,
        result_presence: None,
        rank: rank as u8,
        group_shape: Some(group_dims),
        workgroup: 256,
        partials_cap: 1024,
        partial_layout: crate::kernel_plan::GridReducePartialLayout::for_op(
            MirReduceOp::Sum,
            4,
            rank as u8,
        ),
    };
    (emission, plan, types, functions)
}

#[test]
fn returns_its_element_accepts_pure_copy_chains_and_rejects_anything_else() {
    let (_, _, _, direct_fns) = grouped_axis_sum_fixture(
        &[2, 3],
        &[0],
        Primitive::Float,
        Some(NumericWidth::F32),
        TermSpelling::DirectReturn,
    );
    let direct = &direct_fns[1];
    assert!(returns_its_element(direct, 2));
    assert!(!returns_its_element(direct, 1));

    let (_, _, _, copy_fns) = grouped_axis_sum_fixture(
        &[2, 3],
        &[0],
        Primitive::Float,
        Some(NumericWidth::F32),
        TermSpelling::CopyChain,
    );
    let copy_chain = &copy_fns[1];
    assert!(returns_its_element(copy_chain, 2));

    let (_, _, _, sq_fns) = grouped_axis_sum_fixture(
        &[2, 3],
        &[0],
        Primitive::Float,
        Some(NumericWidth::F32),
        TermSpelling::ComputedSquare,
    );
    assert!(!returns_its_element(&sq_fns[1], 2));

    // Returning a coordinate instead of the trailing element is not identity.
    let mut coord_ret = direct.clone();
    coord_ret.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Place(local_place(0))));
    assert!(!returns_its_element(&coord_ret, 2));

    // Extra unused assignment breaks exact single-chain purity.
    let mut dead_assign = copy_chain.clone();
    let f32_ty = dead_assign.return_ty;
    dead_assign.temps.push(MirTemp {
        id: MirTempId(1),
        ty: f32_ty,
        span: dead_assign.span,
    });
    dead_assign.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: temp_place(1),
            value: MirValue {
                id: MirValueId(99),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(1.0))),
                ty: f32_ty,
                span: dead_assign.span,
            },
        },
        span: dead_assign.span,
    });
    assert!(!returns_its_element(&dead_assign, 2));

    // Overwriting the element parameter is rejected even if a chain reads it.
    let mut overwrite_param = direct.clone();
    overwrite_param.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: local_place(2),
            value: MirValue {
                id: MirValueId(99),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
                ty: f32_ty,
                span: overwrite_param.span,
            },
        },
        span: overwrite_param.span,
    });
    assert!(!returns_its_element(&overwrite_param, 2));

    // Type mismatch or conversion is rejected.
    let mut types = TypeTable::new();
    let f64_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F64));
    let mut convert_chain = direct.clone();
    convert_chain.return_ty = f64_ty;
    convert_chain.temps.push(MirTemp {
        id: MirTempId(0),
        ty: f64_ty,
        span: convert_chain.span,
    });
    convert_chain.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(temp_place(0)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Cast,
                    source_ty: f32_ty,
                    target_ty: f64_ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Place(local_place(2))],
                return_ty: f64_ty,
            },
        },
        span: convert_chain.span,
    });
    convert_chain.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0))));
    assert!(!returns_its_element(&convert_chain, 2));

    // Multi-block helper is rejected.
    let mut two_blocks = direct.clone();
    let extra = two_blocks.blocks[0].clone();
    two_blocks.blocks.push(extra);
    assert!(!returns_its_element(&two_blocks, 2));

    // Projected place in a copy chain is rejected.
    let mut projected = copy_chain.clone();
    let MirStatementKind::Assign { place, .. } = &mut projected.blocks[0].statements[0].kind else {
        unreachable!()
    };
    place
        .projections
        .push(MirProjection::Index(MirOperand::Constant(
            MirConstant::Int(0),
        )));
    assert!(!returns_its_element(&projected, 2));

    // Out-of-order copy chain (use before def) is rejected.
    let mut out_of_order = copy_chain.clone();
    out_of_order.blocks[0].statements.reverse();
    assert!(!returns_its_element(&out_of_order, 2));
}

#[test]
fn identity_sum_spellings_produce_identical_spec_and_program_on_cpu_and_metal() {
    let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::F32)]);
    let shapes: [(&[u64], &[usize], &[f32], &[f32]); 3] = [
        (
            &[2, 3],
            &[0],
            &[100_000_000.0, 1.0, -100_000_000.0, 4.0, 5.0, 6.0],
            &[1.0, 15.0],
        ),
        (
            &[3, 2],
            &[1],
            &[100_000_000.0, 2.0, 1.0, 3.0, -100_000_000.0, 4.0],
            &[1.0, 9.0],
        ),
        (
            &[2, 2, 3],
            &[0, 1],
            &[
                100_000_000.0,
                1.0,
                -100_000_000.0,
                2.0,
                3.0,
                4.0,
                5.0,
                6.0,
                7.0,
                8.0,
                9.0,
                10.0,
            ],
            &[1.0, 9.0, 18.0, 27.0],
        ),
    ];

    for (shape, kept, cpu_cancel_input, cpu_cancel_expected) in shapes {
        let mut specs_and_programs = Vec::new();
        for spelling in [
            TermSpelling::Declared,
            TermSpelling::DirectReturn,
            TermSpelling::CopyChain,
        ] {
            let (emission, plan, types, functions) = grouped_axis_sum_fixture(
                shape,
                kept,
                Primitive::Float,
                Some(NumericWidth::F32),
                spelling,
            );
            let context = MirValidationContext::new(&types);
            let operands = grid_operands(&emission, &plan, &functions, &context)
                .expect("identity axis sum operands");
            assert!(operands.term.is_none());
            specs_and_programs.push(operands);
        }

        for target in [Target::cranelift(), Target::metal()] {
            for determinism in [Determinism::Bounded, Determinism::Deterministic] {
                let specs: Vec<_> = specs_and_programs
                    .iter()
                    .map(|ops| {
                        grid_spec("totals", ops, &elems, determinism, &target)
                            .expect("identity spec")
                    })
                    .collect();
                assert_eq!(specs[0], specs[1], "{shape:?} {target:?} {determinism:?}");
                assert_eq!(specs[1], specs[2], "{shape:?} {target:?} {determinism:?}");

                let programs: Vec<_> = specs_and_programs
                    .iter()
                    .map(|ops| {
                        lower_grid_kernel(
                            "totals",
                            ops,
                            &elems,
                            &target,
                            KernelTier::Default,
                            determinism,
                        )
                        .expect("identity programs")
                    })
                    .collect();
                assert_eq!(
                    format!("{:?}", programs[0]),
                    format!("{:?}", programs[1]),
                    "{shape:?} {target:?} {determinism:?}"
                );
                assert_eq!(
                    format!("{:?}", programs[1]),
                    format!("{:?}", programs[2]),
                    "{shape:?} {target:?} {determinism:?}"
                );
                assert_eq!(programs[0].len(), 1);
                radix_kir::validate(&programs[0][0], &target)
                    .unwrap_or_else(|e| panic!("{target:?} {determinism:?}: {e:?}"));

                let out_len = cpu_cancel_expected.len();
                if target == Target::cranelift() {
                    let mut memory = Memory::new()
                        .with_buffer("b0", Buffer::from_f32(cpu_cancel_input))
                        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, out_len));
                    for (axis, &dim) in shape.iter().enumerate() {
                        memory = memory.with_extent("b0", axis as u8, dim);
                    }
                    run(&programs[0][0], &mut memory).expect("CPU oracle exact axis sum");
                    assert_eq!(
                        memory.buffer("b1").unwrap().f32s(),
                        cpu_cancel_expected,
                        "CPU exact cancellation {shape:?} {determinism:?}"
                    );
                } else {
                    let ordinary: Vec<f32> =
                        (1..=cpu_cancel_input.len()).map(|i| i as f32).collect();
                    let mut memory = Memory::new()
                        .with_buffer("b0", Buffer::from_f32(&ordinary))
                        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, out_len));
                    for (axis, &dim) in shape.iter().enumerate() {
                        memory = memory.with_extent("b0", axis as u8, dim);
                    }
                    run(&programs[0][0], &mut memory).expect("Metal oracle grouped axis sum");
                    let expected: Vec<f32> = if kept == &[1] {
                        let rows = shape[0] as usize;
                        let cols = shape[1] as usize;
                        (0..cols)
                            .map(|c| (0..rows).map(|r| ordinary[r * cols + c]).sum())
                            .collect()
                    } else {
                        let width = shape.iter().product::<u64>() as usize / out_len;
                        (0..out_len)
                            .map(|bucket| {
                                ordinary[bucket * width..(bucket + 1) * width].iter().sum()
                            })
                            .collect()
                    };
                    assert_eq!(
                        memory.buffer("b1").unwrap().f32s(),
                        expected,
                        "Metal oracle grouped axis sum {shape:?} {determinism:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn computed_term_and_scatter_keys_keep_distinct_paths() {
    let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::F32)]);
    let (emission, plan, types, functions) = grouped_axis_sum_fixture(
        &[2, 3],
        &[0],
        Primitive::Float,
        Some(NumericWidth::F32),
        TermSpelling::ComputedSquare,
    );
    let context = MirValidationContext::new(&types);
    let operands = grid_operands(&emission, &plan, &functions, &context).unwrap();
    assert!(operands.term.is_some());
    for target in [Target::cranelift(), Target::metal()] {
        let [program] = lower_grid_kernel(
            "sq_sum",
            &operands,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap()
        .try_into()
        .unwrap();
        assert_eq!(program.stages.len(), 1);
        assert_eq!(program.stages[0].name(), "sq_sum.rows");
    }

    // A non-positional scatter key (`per [i % 4]`) with an identity term keeps
    // the staged `build_grouped` path on CPU rather than `build_exact_grouped_sum`.
    let (mut scatter_em, mut scatter_plan, scatter_types, mut scatter_fns) =
        grouped_axis_sum_fixture(
            &[8],
            &[],
            Primitive::Float,
            Some(NumericWidth::F32),
            TermSpelling::DirectReturn,
        );
    let i64_ty = scatter_fns[1].params[0].ty;
    let span = scatter_em.function.span;
    if let CollectionKernelPlan::GridReduce { group_shape, .. } = &mut scatter_plan {
        *group_shape = Some(vec![4]);
    }
    if let MirStatementKind::RuntimeCall { call, .. } =
        &mut scatter_em.function.blocks[0].statements[0].kind
    {
        if let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic {
            reduce.group = Some(MirFilumGroupOp {
                dimensions: vec![4],
                result_element_ty: reduce.term_ty,
                keys: vec![MirFilumGroupKey {
                    captures: 0,
                    key_ty: i64_ty,
                }],
            });
        }
        call.args
            .push(MirOperand::Constant(MirConstant::Function(MirFunctionId(
                2,
            ))));
    }
    scatter_em.signature.output.element_count = 4;
    scatter_fns.push(MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: None,
        params: vec![param(0, i64_ty, MirParamMode::Owned)],
        locals: vec![local_decl(0, i64_ty, false)],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: i64_ty,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: temp_place(0),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Mod,
                            lhs: MirOperand::Place(local_place(0)),
                            rhs: MirOperand::Constant(MirConstant::Int(4)),
                        },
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
    });
    scatter_fns[0] = scatter_em.function.clone();
    let scatter_ctx = MirValidationContext::new(&scatter_types);
    let scatter_ops = grid_operands(&scatter_em, &scatter_plan, &scatter_fns, &scatter_ctx)
        .expect("scatter identity operands");
    let [scatter_prog] = lower_grid_kernel(
        "scatter_sum",
        &scatter_ops,
        &elems,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("scatter CPU lowering")
    .try_into()
    .unwrap();
    let stages: Vec<_> = scatter_prog.stages.iter().map(|s| s.name()).collect();
    assert_eq!(
        stages,
        [
            "scatter_sum.init",
            "scatter_sum.chunks",
            "scatter_sum.combine"
        ]
    );

    // Mismatched bucket extent on a direct coordinate key (`[2, 3]` into `[5]`)
    // is not classified as an identity axis sum.
    let (mut mismatch_em, mut mismatch_plan, mut mismatch_types, mismatch_fns) =
        grouped_axis_sum_fixture(
            &[2, 3],
            &[0],
            Primitive::Float,
            Some(NumericWidth::F32),
            TermSpelling::DirectReturn,
        );
    let f32_id = mismatch_em.signature.input.element_ty.semantic_id();
    let five_dim = mismatch_types.intern_index(IndexExpr::Literal(5));
    let five_tensor = MirType::semantic(mismatch_types.tensor_with_shape(f32_id, five_dim));
    mismatch_em.function.temps[0].ty = five_tensor;
    mismatch_em.function.return_ty = five_tensor;
    if let MirStatementKind::RuntimeCall { call, .. } =
        &mut mismatch_em.function.blocks[0].statements[0].kind
    {
        if let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic {
            reduce.group.as_mut().expect("grouped").dimensions = vec![5];
        }
        call.return_ty = five_tensor;
    }
    mismatch_em.signature.output.element_count = 5;
    if let CollectionKernelPlan::GridReduce { group_shape, .. } = &mut mismatch_plan {
        *group_shape = Some(vec![5]);
    }
    let mut mismatch_all_fns = mismatch_fns;
    mismatch_all_fns[0] = mismatch_em.function.clone();
    let mismatch_ctx = MirValidationContext::new(&mismatch_types);
    let mismatch_ops = grid_operands(
        &mismatch_em,
        &mismatch_plan,
        &mismatch_all_fns,
        &mismatch_ctx,
    )
    .expect("mismatched bucket extent operands");
    let [mismatch_prog] = lower_grid_kernel(
        "mismatch_sum",
        &mismatch_ops,
        &elems,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("mismatched extent CPU lowering")
    .try_into()
    .unwrap();
    let mismatch_stages: Vec<_> = mismatch_prog.stages.iter().map(|s| s.name()).collect();
    assert_eq!(
        mismatch_stages,
        [
            "mismatch_sum.init",
            "mismatch_sum.chunks",
            "mismatch_sum.combine"
        ]
    );

    // Multi-axis positional reduction (`rank = 3, axes.len() = 1`) is not
    // misclassified as a single-axis identity sum.
    let (multi_em, multi_plan, multi_types, multi_fns) = grouped_axis_sum_fixture(
        &[2, 2, 3],
        &[0],
        Primitive::Float,
        Some(NumericWidth::F32),
        TermSpelling::DirectReturn,
    );
    let multi_ctx = MirValidationContext::new(&multi_types);
    let multi_ops = grid_operands(&multi_em, &multi_plan, &multi_fns, &multi_ctx)
        .expect("multi-axis positional operands");
    let [multi_prog] = lower_grid_kernel(
        "multi_axis",
        &multi_ops,
        &elems,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("multi-axis CPU lowering")
    .try_into()
    .unwrap();
    let multi_stages: Vec<_> = multi_prog.stages.iter().map(|s| s.name()).collect();
    assert_eq!(
        multi_stages,
        ["multi_axis.init", "multi_axis.chunks", "multi_axis.combine"]
    );
}

#[test]
fn unsupported_non_metal_and_non_f32_declared_cases_refuse_cleanly() {
    let f32_elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::F32)]);
    let (emission, plan, types, functions) = grouped_axis_sum_fixture(
        &[2, 3],
        &[0],
        Primitive::Float,
        Some(NumericWidth::F32),
        TermSpelling::Declared,
    );
    let context = MirValidationContext::new(&types);
    let operands = grid_operands(&emission, &plan, &functions, &context).unwrap();
    for target in [
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
        Target::wgsl(),
    ] {
        let error = lower_grid_kernel(
            "totals",
            &operands,
            &f32_elems,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect_err("non-Metal GPU refuses declared rank-2 sum");
        assert!(
            matches!(
                error,
                LowerError::NotYet {
                    recipe: "a grid reduction whose term is a declared body"
                }
            ),
            "{}: {error:?}",
            target.id
        );
    }

    // Non-f32 declared sum refuses on CPU, while explicit i64 identity sum lowers.
    for (width, scalar) in [
        (Some(NumericWidth::I32), ScalarType::I32),
        (None, ScalarType::I64),
    ] {
        let int_elems = BTreeMap::from([(0, scalar), (1, scalar)]);
        let (decl_em, decl_plan, decl_types, decl_fns) =
            grouped_axis_sum_fixture(&[2, 3], &[0], Primitive::Int, width, TermSpelling::Declared);
        let decl_ctx = MirValidationContext::new(&decl_types);
        let decl_ops = grid_operands(&decl_em, &decl_plan, &decl_fns, &decl_ctx).unwrap();
        let error = lower_grid_kernel(
            "int_decl",
            &decl_ops,
            &int_elems,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect_err("CPU refuses non-f32 declared grouped sum");
        assert!(
            matches!(
                error,
                LowerError::NotYet {
                    recipe: "a grouped declared sum over elements other than f32"
                }
            ),
            "{scalar:?}: {error:?}"
        );
    }

    let i64_elems = BTreeMap::from([(0, ScalarType::I64), (1, ScalarType::I64)]);
    let (id_em, id_plan, id_types, id_fns) = grouped_axis_sum_fixture(
        &[2, 3],
        &[0],
        Primitive::Int,
        None,
        TermSpelling::DirectReturn,
    );
    let id_ctx = MirValidationContext::new(&id_types);
    let id_ops = grid_operands(&id_em, &id_plan, &id_fns, &id_ctx).unwrap();
    let [i64_prog] = lower_grid_kernel(
        "i64_identity",
        &id_ops,
        &i64_elems,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("explicit i64 grouped identity sum lowers on CPU")
    .try_into()
    .unwrap();
    assert_eq!(i64_prog.stages.len(), 3);
    assert_eq!(i64_prog.stages[1].name(), "i64_identity.chunks");
    assert!(matches!(
        grid_form(&id_em, &id_plan, &id_fns, &id_ctx),
        Ok(GridForm::Whole(_))
    ));
}
