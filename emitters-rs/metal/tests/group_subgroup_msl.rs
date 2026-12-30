//! Metal MSL inspection for subgroup-scheduled pure-reduce `thread group`
//! structured-shape Q4 GEMV kernels (`#2752`).

use faber_emit_metal::kir::MetalPrinter;
use radix_kir::fold::{FoldOrder, FoldScope};
use radix_kir::printer::Printer;
use radix_kir::size::Size;
use radix_kir::{Determinism, KernelTier, Stmt, Target};
use radix_kir_lower::lane::{
    LaneKernel, lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment,
};
use radix_lexer::Span;
use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;
use radix_mir::*;
use radix_types::{IndexExpr, NumericWidth, Primitive, RuntimeExtentId, TypeTable};

/// Builds a structured-shape Q4 GEMV kernel:
/// - `weight: tensor<u32, [Out, Groups, Wpg]>` (packed 8x 4-bit weights per word)
/// - `scales: tensor<bf16, [Out, Groups]>`
/// - `x: tensor<f32, [Groups, Wpg, 8]>`
/// - `y: mut tensor<f32, [Out]>`
fn structured_q4_gemv_fixture(
    types: &mut TypeTable,
) -> (MirFunction, Vec<MirFunction>, MirKernelSignature) {
    let u32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let bf16_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::BF16));
    let f32_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let unit_ty = MirType::semantic(types.primitive(Primitive::Void));

    let sym = |types: &mut TypeTable, id| {
        types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarParameter {
            parameter: id,
        }))
    };
    let out_d = sym(types, 0);
    let groups_d = sym(types, 1);
    let wpg_d = sym(types, 2);
    let eight_d = types.intern_index(IndexExpr::Literal(8));

    let w_shape = types.intern_index(IndexExpr::Tuple(vec![out_d, groups_d, wpg_d]));
    let s_shape = types.intern_index(IndexExpr::Tuple(vec![out_d, groups_d]));
    let x_shape = types.intern_index(IndexExpr::Tuple(vec![groups_d, wpg_d, eight_d]));

    let w_ty = MirType::semantic(types.tensor_with_shape(u32_ty.semantic_id(), w_shape));
    let s_ty = MirType::semantic(types.tensor_with_shape(bf16_ty.semantic_id(), s_shape));
    let x_ty = MirType::semantic(types.tensor_with_shape(f32_ty.semantic_id(), x_shape));
    let y_ty = MirType::semantic(types.tensor_with_shape(f32_ty.semantic_id(), out_d));

    let span = Span::default();

    // Term helper: `(row, scales, x, g, wg, w) -> f32`
    // Computes `scale * sum_{k=0..8} (((w >> (4*k)) & 15) as f32) * x[[g, wg, k]]`.
    let mut h_temps = Vec::new();
    let mut h_stmts = Vec::new();
    let mut next_t = 0u32;
    let mut next_v = 0u32;
    let mut push_temp = |ty: MirType| {
        let id = MirTempId(next_t);
        next_t += 1;
        h_temps.push(MirTemp { id, ty, span });
        id
    };
    let mut push_val =
        |h_stmts: &mut Vec<MirStatement>, dest: MirTempId, kind: MirValueKind, ty: MirType| {
            let vid = MirValueId(next_v);
            next_v += 1;
            h_stmts.push(MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(dest),
                    value: MirValue {
                        id: vid,
                        kind,
                        ty,
                        span,
                    },
                },
                span,
            });
            MirOperand::Temp(dest)
        };
    let cast = |source_ty: MirType, target_ty: MirType| MirConversion {
        store: None,
        flavor: MirConversionFlavor::Cast,
        source_ty,
        target_ty,
        params: Vec::new(),
        recovery: None,
        recovery_block: None,
        struct_defaults: Vec::new(),
    };

    let row_op = MirOperand::Place(MirPlace::local(MirLocalId(0)));
    let g_op = MirOperand::Place(MirPlace::local(MirLocalId(3)));
    let wg_op = MirOperand::Place(MirPlace::local(MirLocalId(4)));
    let w_op = MirOperand::Place(MirPlace::local(MirLocalId(5)));

    // Extents: `groups = scales.extent(1)`, `wpg = x.extent(1)`.
    let s_groups_t = push_temp(int_ty);
    let s_groups = push_val(
        &mut h_stmts,
        s_groups_t,
        MirValueKind::TensorExtent {
            tensor: MirOperand::Place(MirPlace::local(MirLocalId(1))),
            axis: 1,
        },
        int_ty,
    );
    let x_wpg_t = push_temp(int_ty);
    let x_wpg = push_val(
        &mut h_stmts,
        x_wpg_t,
        MirValueKind::TensorExtent {
            tensor: MirOperand::Place(MirPlace::local(MirLocalId(2))),
            axis: 1,
        },
        int_ty,
    );

    let w_u32_ty =
        MirType::semantic(types.intern(radix_types::Type::ModularWord(NumericWidth::U32)));
    let u32_cast = |src: MirType| MirConversion {
        store: None,
        flavor: MirConversionFlavor::Cast,
        source_ty: src,
        target_ty: w_u32_ty,
        params: Vec::new(),
        recovery: None,
        recovery_block: None,
        struct_defaults: Vec::new(),
    };
    let s_groups_t = push_temp(w_u32_ty);
    h_stmts.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(s_groups_t)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(u32_cast(int_ty)),
                args: vec![s_groups],
                return_ty: w_u32_ty,
            },
        },
        span,
    });
    let s_groups = MirOperand::Temp(s_groups_t);
    let x_wpg_t = push_temp(w_u32_ty);
    h_stmts.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(x_wpg_t)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(u32_cast(int_ty)),
                args: vec![x_wpg],
                return_ty: w_u32_ty,
            },
        },
        span,
    });
    let x_wpg = MirOperand::Temp(x_wpg_t);
    let row_u32_t = push_temp(w_u32_ty);
    h_stmts.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(row_u32_t)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(u32_cast(int_ty)),
                args: vec![row_op],
                return_ty: w_u32_ty,
            },
        },
        span,
    });
    let row_u32 = MirOperand::Temp(row_u32_t);
    let g_u32_t = push_temp(w_u32_ty);
    h_stmts.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(g_u32_t)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(u32_cast(int_ty)),
                args: vec![g_op.clone()],
                return_ty: w_u32_ty,
            },
        },
        span,
    });
    let g_u32 = MirOperand::Temp(g_u32_t);
    let wg_u32_t = push_temp(w_u32_ty);
    h_stmts.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(wg_u32_t)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(u32_cast(int_ty)),
                args: vec![wg_op],
                return_ty: w_u32_ty,
            },
        },
        span,
    });
    let wg_u32 = MirOperand::Temp(wg_u32_t);

    // `scales[row * groups + g]`
    let s_row_base_t = push_temp(w_u32_ty);
    let s_row_base = push_val(
        &mut h_stmts,
        s_row_base_t,
        MirValueKind::Binary {
            op: MirBinOp::Mul,
            lhs: row_u32,
            rhs: s_groups,
        },
        w_u32_ty,
    );
    let s_idx_t = push_temp(w_u32_ty);
    let s_idx = push_val(
        &mut h_stmts,
        s_idx_t,
        MirValueKind::Binary {
            op: MirBinOp::Add,
            lhs: s_row_base,
            rhs: g_u32.clone(),
        },
        w_u32_ty,
    );
    let scale_bf16_t = push_temp(bf16_ty);
    let scale_bf16 = push_val(
        &mut h_stmts,
        scale_bf16_t,
        MirValueKind::Operand(MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(1)),
            projections: vec![MirProjection::ProvenIndex(s_idx)],
        })),
        bf16_ty,
    );
    let scale_f32_t = push_temp(f32_ty);
    h_stmts.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(scale_f32_t)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(cast(bf16_ty, f32_ty)),
                args: vec![scale_bf16],
                return_ty: f32_ty,
            },
        },
        span,
    });
    let scale_f32 = MirOperand::Temp(scale_f32_t);

    // `x_base = (g * wpg + wg) * 8`
    let x_row_t = push_temp(w_u32_ty);
    let x_row = push_val(
        &mut h_stmts,
        x_row_t,
        MirValueKind::Binary {
            op: MirBinOp::Mul,
            lhs: g_u32,
            rhs: x_wpg,
        },
        w_u32_ty,
    );
    let x_wg_t = push_temp(w_u32_ty);
    let x_wg = push_val(
        &mut h_stmts,
        x_wg_t,
        MirValueKind::Binary {
            op: MirBinOp::Add,
            lhs: x_row,
            rhs: wg_u32,
        },
        w_u32_ty,
    );
    let x_base_t = push_temp(w_u32_ty);
    let x_base = push_val(
        &mut h_stmts,
        x_base_t,
        MirValueKind::Binary {
            op: MirBinOp::Mul,
            lhs: x_wg,
            rhs: MirOperand::Constant(MirConstant::Int(8)),
        },
        w_u32_ty,
    );

    let mut acc: Option<MirOperand> = None;
    for k in 0..8i64 {
        let shifted = if k == 0 {
            w_op.clone()
        } else {
            let shifted_t = push_temp(u32_ty);
            push_val(
                &mut h_stmts,
                shifted_t,
                MirValueKind::Binary {
                    op: MirBinOp::Shr,
                    lhs: w_op.clone(),
                    rhs: MirOperand::Constant(MirConstant::Int(k * 4)),
                },
                u32_ty,
            )
        };
        let nib_t = push_temp(u32_ty);
        let nib = push_val(
            &mut h_stmts,
            nib_t,
            MirValueKind::Binary {
                op: MirBinOp::BitAnd,
                lhs: shifted,
                rhs: MirOperand::Constant(MirConstant::Int(0xF)),
            },
            u32_ty,
        );
        let nf_t = push_temp(f32_ty);
        h_stmts.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(nf_t)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(cast(u32_ty, f32_ty)),
                    args: vec![nib],
                    return_ty: f32_ty,
                },
            },
            span,
        });
        let nf = MirOperand::Temp(nf_t);
        let x_idx = if k == 0 {
            x_base.clone()
        } else {
            let x_idx_t = push_temp(w_u32_ty);
            push_val(
                &mut h_stmts,
                x_idx_t,
                MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: x_base.clone(),
                    rhs: MirOperand::Constant(MirConstant::Int(k)),
                },
                w_u32_ty,
            )
        };
        let xk_t = push_temp(f32_ty);
        let xk = push_val(
            &mut h_stmts,
            xk_t,
            MirValueKind::Operand(MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(MirLocalId(2)),
                projections: vec![MirProjection::ProvenIndex(x_idx)],
            })),
            f32_ty,
        );
        let prod_t = push_temp(f32_ty);
        let prod = push_val(
            &mut h_stmts,
            prod_t,
            MirValueKind::Binary {
                op: MirBinOp::Mul,
                lhs: nf,
                rhs: xk,
            },
            f32_ty,
        );
        acc = Some(match acc {
            None => prod,
            Some(prev) => {
                let sum_t = push_temp(f32_ty);
                push_val(
                    &mut h_stmts,
                    sum_t,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: prev,
                        rhs: prod,
                    },
                    f32_ty,
                )
            }
        });
    }
    let out_t = push_temp(f32_ty);
    let out_op = push_val(
        &mut h_stmts,
        out_t,
        MirValueKind::Binary {
            op: MirBinOp::Mul,
            lhs: scale_f32,
            rhs: acc.unwrap(),
        },
        f32_ty,
    );

    let helper = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: int_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: s_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(2),
                name: None,
                ty: x_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(3),
                name: None,
                ty: int_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(4),
                name: None,
                ty: int_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(5),
                name: None,
                ty: u32_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: Vec::new(),
        temps: h_temps,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: h_stmts,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(out_op)),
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
    };

    let statements = vec![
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
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(1)),
                value: MirValue {
                    id: MirValueId(1),
                    kind: MirValueKind::TensorExtent {
                        tensor: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        axis: 2,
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
                        coordinates: vec![
                            MirFilumCoordinate {
                                local: MirLocalId(20),
                                name: None,
                            },
                            MirFilumCoordinate {
                                local: MirLocalId(21),
                                name: None,
                            },
                        ],
                        lane_width: radix_kir_lower::kernel_plan::GRID_REDUCE_WORKGROUP,
                        term_body: Vec::new(),
                        term_captures: Some(3),
                        term_result: MirLocalId(5),
                        term_ty: f32_ty,
                        group: None,
                    }),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Temp(MirTempId(0)),
                        MirOperand::Temp(MirTempId(1)),
                        MirOperand::Place(MirPlace::local(MirLocalId(4))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        MirOperand::Place(MirPlace::local(MirLocalId(2))),
                        MirOperand::Constant(MirConstant::Function(MirFunctionId(1))),
                    ],
                    return_ty: f32_ty,
                },
            },
            span,
        },
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace {
                    base: MirPlaceBase::Local(MirLocalId(3)),
                    projections: vec![MirProjection::ProvenIndex(MirOperand::Place(
                        MirPlace::local(MirLocalId(4)),
                    ))],
                },
                value: MirValue {
                    id: MirValueId(2),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(5)))),
                    ty: f32_ty,
                    span,
                },
            },
            span,
        },
    ];

    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: w_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: s_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(2),
                name: None,
                ty: x_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(3),
                name: None,
                ty: y_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(4),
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
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: int_ty,
                span,
            },
            MirTemp {
                id: MirTempId(1),
                ty: int_ty,
                span,
            },
        ],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: unit_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let resource = |binding, local, element_ty, role, access| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty,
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
            u32_ty,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        ),
        extra_inputs: vec![
            resource(
                1,
                1,
                bf16_ty,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::Read,
            ),
            resource(
                2,
                2,
                x_ty,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::Read,
            ),
        ],
        output: resource(
            3,
            3,
            f32_ty,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: vec![MirKernelBuiltinInput {
            local: MirLocalId(4),
            source_name: None,
            builtin: MirKernelBuiltin::GlobalInvocationX,
            ty: int_ty,
        }],
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize {
            x: radix_kir_lower::kernel_plan::GRID_REDUCE_WORKGROUP,
            y: 1,
            z: 1,
        },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };

    (function, vec![helper], signature)
}

#[test]
fn structured_q4_gemv_emits_subgroup_msl_without_barriers_or_shared_memory() {
    let mut types = TypeTable::new();
    let (function, functions, signature) = structured_q4_gemv_fixture(&mut types);
    let context = radix_mir::MirValidationContext::new(&types);
    let target = Target::metal();
    let kernel = LaneKernel {
        name: "q4_gemv_subgroup",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 3,
        nested_workgroup: None,
        functions: &functions,
        recoverable: &[],
        checked_slots: &[],
    };
    let program = lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
        &kernel,
        None,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
        16,
        1,
    )
    .expect("structured Q4 GEMV lowers");
    radix_kir::validate(&program, &target).expect("KIR validates");
    assert!(program.scratch.is_empty(), "zero scratch allocations");

    let stage = &program.stages[0];
    assert_eq!(stage.launch.workgroup[0], Size::lit(128));
    assert_eq!(
        stage.launch.grid[0],
        Size::DivCeil(Box::new(Size::extent("b0", 0)), Box::new(Size::lit(4)))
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
    assert_eq!(fold.scope, FoldScope::Subgroup);
    assert_eq!(fold.order, FoldOrder::defined(32));

    let printed = MetalPrinter.print(&program, &target).expect("prints MSL");
    let msl = printed.artifact.text().expect("MSL text");

    assert!(
        !msl.contains("threadgroup "),
        "must allocate zero threadgroup memory:\n{msl}"
    );
    assert!(
        !msl.contains("threadgroup_barrier"),
        "must emit zero threadgroup_barrier:\n{msl}"
    );
    assert!(
        msl.contains("simd_shuffle_down"),
        "must reduce with simd_shuffle_down:\n{msl}"
    );
    assert!(
        msl.contains("simd_broadcast_first"),
        "must broadcast subgroup result with simd_broadcast_first:\n{msl}"
    );
    assert!(
        !msl.contains("kir_fault"),
        "must bind zero kir_fault buffer:\n{msl}"
    );
}
