//! Unit tests for automatic 4-rows/workgroup `FoldScope::Subgroup` scheduling
//! of pure-reduce strict-prefix `thread group` bodies (`#2752`).

use super::super::{LaneKernel, lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment};
use super::{subgroup_eligible_group, subgroup_rows_per_group};
use radix_kir::fold::{FoldOrder, FoldScope};
use radix_kir::size::Size;
use radix_kir::{Determinism, Feature, KernelTier, ScalarType, Stmt, Target};
use radix_kir_oracle::{Buffer, Memory};
use radix_lexer::Span;
use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;
use radix_mir::*;
use radix_types::{IndexExpr, NumericWidth, Primitive, RuntimeExtentId, TypeTable};

fn pure_reduce_group_fixture(
    types: &mut TypeTable,
    store_kind: StoreKind,
    with_loop: bool,
) -> (MirFunction, MirKernelSignature) {
    let f32_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let unit_ty = MirType::semantic(types.primitive(Primitive::Void));
    let sym = |types: &mut TypeTable, id| {
        types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarParameter {
            parameter: id,
        }))
    };
    let d0 = sym(types, 0);
    let d1 = sym(types, 1);
    let src_shape = types.intern_index(IndexExpr::Tuple(vec![d0, d1]));
    let src_ty = MirType::semantic(types.tensor_with_shape(f32_ty.semantic_id(), src_shape));
    let dst_ty = MirType::semantic(types.tensor_with_shape(f32_ty.semantic_id(), d0));
    let span = Span::default();

    let mut temps = vec![MirTemp {
        id: MirTempId(0),
        ty: int_ty,
        span,
    }];
    let mut stmts = vec![
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(0)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::TensorExtent {
                        tensor: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        axis: 1,
                    },
                    ty: int_ty,
                    span,
                },
            },
            span,
        },
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(5))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::ThreadReduce(MirFilumReduceOp {
                        virtual_domain: None,
                        ordered: false,
                        op: MirReduceOp::Sum,
                        form: MirFilumForm::Nested,
                        filum_binder: None,
                        term_binder: MirLocalId(19),
                        term_binder_name: None,
                        coordinates: vec![MirFilumCoordinate {
                            local: MirLocalId(20),
                            name: None,
                        }],
                        lane_width: crate::kernel_plan::GRID_REDUCE_WORKGROUP,
                        term_body: Vec::new(),
                        term_captures: None,
                        term_result: MirLocalId(5),
                        term_ty: f32_ty,
                        group: None,
                    }),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Temp(MirTempId(0)),
                    ],
                    return_ty: f32_ty,
                },
            },
            span,
        },
    ];

    let store_index = match store_kind {
        StoreKind::OuterRow => MirOperand::Place(MirPlace::local(MirLocalId(2))),
        StoreKind::ConstZero => MirOperand::Constant(MirConstant::Int(0)),
        StoreKind::ShiftedRow => {
            temps.push(MirTemp {
                id: MirTempId(1),
                ty: int_ty,
                span,
            });
            stmts.push(MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(1)),
                    value: MirValue {
                        id: MirValueId(1),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            rhs: MirOperand::Constant(MirConstant::Int(1)),
                        },
                        ty: int_ty,
                        span,
                    },
                },
                span,
            });
            MirOperand::Temp(MirTempId(1))
        }
    };

    stmts.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace {
                base: MirPlaceBase::Local(MirLocalId(1)),
                projections: vec![MirProjection::ProvenIndex(store_index)],
            },
            value: MirValue {
                id: MirValueId(2),
                kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(5)))),
                ty: f32_ty,
                span,
            },
        },
        span,
    });

    let blocks = if with_loop {
        temps.push(MirTemp {
            id: MirTempId(2),
            ty: MirType::semantic(types.primitive(Primitive::Bool)),
            span,
        });
        let cond_stmt = MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(2)),
                value: MirValue {
                    id: MirValueId(3),
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Bool(false))),
                    ty: MirType::semantic(types.primitive(Primitive::Bool)),
                    span,
                },
            },
            span,
        };
        vec![
            MirBlock {
                id: MirBlockId(0),
                statements: stmts,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(1)),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![cond_stmt],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(2)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(2),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            },
        ]
    } else {
        vec![MirBlock {
            id: MirBlockId(0),
            statements: stmts,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }]
    };

    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: src_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: dst_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(2),
                name: None,
                ty: int_ty,
                mode: MirParamMode::Lane,
                span,
            },
        ],
        locals: vec![MirLocal {
            id: MirLocalId(5),
            name: None,
            ty: f32_ty,
            mutable: false,
            span,
        }],
        temps,
        blocks,
        return_ty: unit_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let resource = |binding, local, role, access| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: f32_ty,
        element_count: RUNTIME_SHAPED_ELEMENT_COUNT,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: vec![MirKernelBuiltinInput {
            local: MirLocalId(2),
            source_name: None,
            builtin: MirKernelBuiltin::GlobalInvocationX,
            ty: int_ty,
        }],
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize {
            x: crate::kernel_plan::GRID_REDUCE_WORKGROUP,
            y: 1,
            z: 1,
        },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    (function, signature)
}

#[derive(Clone, Copy)]
enum StoreKind {
    OuterRow,
    ConstZero,
    ShiftedRow,
}

fn has_barrier(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|stmt| match stmt {
        Stmt::Barrier => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => has_barrier(then_block) || has_barrier(else_block),
        Stmt::For { body, .. } | Stmt::Loop { body } => has_barrier(body),
        _ => false,
    })
}

fn find_store_guard(stmts: &[Stmt]) -> Option<&radix_kir::Expr> {
    for stmt in stmts {
        if let Stmt::If {
            cond, then_block, ..
        } = stmt
        {
            if then_block.iter().any(|s| {
                matches!(
                    s,
                    Stmt::Store {
                        target: radix_kir::Place::Buffer { .. },
                        ..
                    }
                )
            }) {
                return Some(cond);
            }
            if let Some(found) = find_store_guard(then_block) {
                return Some(found);
            }
        }
    }
    None
}

#[test]
fn subgroup_rows_per_group_matches_target_capabilities() {
    assert_eq!(subgroup_rows_per_group(&Target::metal()), Some(4));
    assert_eq!(subgroup_rows_per_group(&Target::nvptx_sm80()), Some(4));
    assert_eq!(subgroup_rows_per_group(&Target::amdgcn_gfx942()), Some(2));
    assert_eq!(subgroup_rows_per_group(&Target::cranelift()), None);
    assert_eq!(subgroup_rows_per_group(&Target::wgsl()), None);

    let mut narrow_wg = Target::metal();
    narrow_wg.max_workgroup = 64;
    assert_eq!(subgroup_rows_per_group(&narrow_wg), None);

    let mut bad_subgroup = Target::metal();
    bad_subgroup.subgroup_width = 48;
    assert_eq!(subgroup_rows_per_group(&bad_subgroup), None);

    let mut scalar_subgroup = Target::metal();
    scalar_subgroup.subgroup_width = 1;
    assert_eq!(subgroup_rows_per_group(&scalar_subgroup), None);

    let mut no_subgroup_fold = Target::metal();
    no_subgroup_fold
        .features
        .retain(|f| *f != Feature::SubgroupFold);
    assert_eq!(subgroup_rows_per_group(&no_subgroup_fold), None);
}

#[test]
fn pure_reduce_group_schedules_subgroup_and_matches_oracle_for_odd_row_counts() {
    let mut types = TypeTable::new();
    let (function, signature) = pure_reduce_group_fixture(&mut types, StoreKind::OuterRow, false);
    let context = radix_mir::MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "pure_reduce_subgroup",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    assert!(subgroup_eligible_group(&kernel, 1));

    // Reference baseline: a target with subgroup_width = 1 stays on FoldScope::Workgroup.
    let mut wg_target = Target::metal();
    wg_target.subgroup_width = 1;
    let wg_program = lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
        &kernel,
        None,
        &wg_target,
        KernelTier::Default,
        Determinism::Bounded,
        1,
        1,
    )
    .expect("workgroup baseline lowers");
    let wg_stage = &wg_program.stages[0];
    assert_eq!(
        wg_stage.launch.workgroup[0],
        Size::lit(u64::from(crate::kernel_plan::GRID_REDUCE_WORKGROUP))
    );
    assert_eq!(wg_stage.launch.grid[0], Size::extent("b0", 0));
    let wg_fold = wg_stage
        .kernel()
        .unwrap()
        .body
        .iter()
        .find_map(|s| match s {
            Stmt::Fold(f) => Some(f),
            _ => None,
        })
        .expect("workgroup fold");
    assert_eq!(wg_fold.scope, FoldScope::Workgroup);
    assert_eq!(
        wg_fold.order,
        FoldOrder::defined(crate::kernel_plan::GRID_REDUCE_WORKGROUP)
    );

    for target in [Target::metal(), Target::nvptx_sm80()] {
        let program = lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
            &kernel,
            None,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
            1,
            1,
        )
        .unwrap_or_else(|e| panic!("{}: {e:?}", target.id));
        radix_kir::validate(&program, &target).expect("KIR validates");
        assert!(program.scratch.is_empty(), "zero scratch allocations");

        let stage = &program.stages[0];
        assert_eq!(
            stage.launch.workgroup,
            [Size::lit(128), Size::lit(1), Size::lit(1)],
            "{}: workgroup must be GROUP_LANES (128)",
            target.id
        );
        assert_eq!(
            stage.launch.grid,
            [
                Size::DivCeil(Box::new(Size::extent("b0", 0)), Box::new(Size::lit(4))),
                Size::lit(1),
                Size::lit(1),
            ],
            "{}: grid must be ceil(Out / 4)",
            target.id
        );
        let body = &stage.kernel().expect("kernel stage").body;
        assert!(!has_barrier(body), "{}: zero barriers", target.id);
        let fold = body
            .iter()
            .find_map(|s| match s {
                Stmt::Fold(f) => Some(f),
                _ => None,
            })
            .expect("emit Stmt::Fold");
        assert_eq!(fold.scope, FoldScope::Subgroup);
        assert_eq!(fold.order, FoldOrder::defined(32));

        let guard = find_store_guard(body).expect("buffer store must be guarded");
        // `simplify` strength-reduces `thread_x() / 32` to `>> 5` and
        // `thread_x() % 32` to `& 31`.
        assert!(
            matches!(
                guard,
                radix_kir::Expr::Arith(radix_kir::ir::ArithOp::And, lhs, rhs)
                    if matches!(lhs.as_ref(), radix_kir::Expr::Compare(radix_kir::ir::CompareOp::Lt, _, _))
                        && matches!(
                            rhs.as_ref(),
                            radix_kir::Expr::Compare(radix_kir::ir::CompareOp::Eq, op, zero)
                                if (matches!(
                                    op.as_ref(),
                                    radix_kir::Expr::Arith(radix_kir::ir::ArithOp::BitAnd, _, mask)
                                        if matches!(mask.as_ref(), radix_kir::Expr::Const(radix_kir::ir::Constant::Int { value: 31, .. }))
                                ) || matches!(
                                    op.as_ref(),
                                    radix_kir::Expr::Arith(radix_kir::ir::ArithOp::Rem, _, d)
                                        if matches!(d.as_ref(), radix_kir::Expr::Const(radix_kir::ir::Constant::Int { value: 32, .. }))
                                )) && matches!(zero.as_ref(), radix_kir::Expr::Const(radix_kir::ir::Constant::Int { value: 0, .. }))
                        )
            ),
            "{}: expected `live && ((thread_x() & 31) == 0)` guard, got {guard:?}",
            target.id
        );

        let cols = 70u64;
        for rows in [1u64, 3, 5, 7] {
            // Exact integer-valued floats so Workgroup (256-partial) and
            // Subgroup (32-partial) baselines match bit-for-bit.
            let data: Vec<f32> = (0..rows * cols).map(|i| ((i % 13) + 1) as f32).collect();
            let mut sg_mem = Memory::new()
                .with_buffer("b0", Buffer::from_f32(&data))
                .with_extent("b0", 0, rows)
                .with_extent("b0", 1, cols)
                .with_buffer("b1", Buffer::zeroed(ScalarType::F32, rows as usize))
                .with_extent("b1", 0, rows);
            let mut wg_mem = Memory::new()
                .with_buffer("b0", Buffer::from_f32(&data))
                .with_extent("b0", 0, rows)
                .with_extent("b0", 1, cols)
                .with_buffer("b1", Buffer::zeroed(ScalarType::F32, rows as usize))
                .with_extent("b1", 0, rows);
            let sg_run = radix_kir_oracle::run_legalized(&program, &target, &mut sg_mem)
                .expect("subgroup oracle");
            let wg_run = radix_kir_oracle::run_legalized(&wg_program, &wg_target, &mut wg_mem)
                .expect("workgroup oracle");
            assert_eq!(sg_run.fault, None);
            assert_eq!(wg_run.fault, None);
            let sg_bits: Vec<u32> = sg_mem
                .buffer("b1")
                .unwrap()
                .f32s()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            let wg_bits: Vec<u32> = wg_mem
                .buffer("b1")
                .unwrap()
                .f32s()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(
                sg_bits, wg_bits,
                "{}: rows={rows} subgroup bits must match workgroup baseline bit-for-bit",
                target.id
            );
        }
    }
}

#[test]
fn non_eligible_group_bodies_stay_on_workgroup() {
    for (name, store_kind, with_loop) in [
        ("const_zero_store", StoreKind::ConstZero, false),
        ("shifted_row_store", StoreKind::ShiftedRow, false),
        ("body_with_loop", StoreKind::OuterRow, true),
    ] {
        let mut types = TypeTable::new();
        let (function, signature) = pure_reduce_group_fixture(&mut types, store_kind, with_loop);
        let context = radix_mir::MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name,
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        assert!(
            !subgroup_eligible_group(&kernel, 1),
            "{name} must not be classified subgroup-eligible"
        );
        if with_loop {
            continue;
        }
        let target = Target::metal();
        let program = lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
            &kernel,
            None,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
            1,
            1,
        )
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let stage = &program.stages[0];
        assert_eq!(
            stage.launch.workgroup[0],
            Size::lit(u64::from(crate::kernel_plan::GRID_REDUCE_WORKGROUP)),
            "{name}: must keep workgroup width 256"
        );
        assert_eq!(
            stage.launch.grid[0],
            Size::extent("b0", 0),
            "{name}: must keep 1 workgroup per outer row"
        );
        let fold = stage
            .kernel()
            .unwrap()
            .body
            .iter()
            .find_map(|s| match s {
                Stmt::Fold(f) => Some(f),
                _ => None,
            })
            .expect("emit Stmt::Fold");
        assert_eq!(fold.scope, FoldScope::Workgroup, "{name}");
    }
}
