use super::*;
use radix_kir::ScalarType;
use radix_kir::param::AlignFact;
use radix_kir_oracle::{Buffer, Memory, run};
use radix_mir::{
    MirBlock, MirBlockId, MirFunction, MirFunctionId, MirKernelDispatchSize, MirKernelResource,
    MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature,
    MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirProjection,
    MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

fn collect_buffer_loads(block: &[Stmt], into: &mut Vec<(String, AccessWidth, AlignFact)>) {
    fn walk(value: &Expr, into: &mut Vec<(String, AccessWidth, AlignFact)>) {
        if let Expr::Load {
            from: Place::Buffer { param, .. },
            width,
            align,
        } = value
        {
            into.push((param.clone(), *width, *align));
        }
        for child in value.children() {
            walk(child, into);
        }
    }
    for stmt in block {
        match stmt {
            Stmt::Let { value, .. } | Stmt::Assign { value, .. } => walk(value, into),
            Stmt::Store { target, value, .. } => {
                walk(value, into);
                walk(target.index(), into);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                walk(cond, into);
                collect_buffer_loads(then_block, into);
                collect_buffer_loads(else_block, into);
            }
            _ => {}
        }
    }
}

fn tensor_expand_elementwise_fixture(
    x_dims: &[u64],
    means_dims: &[u64],
    out_dims: &[u64],
    elem_primitive: Primitive,
    elem_width: NumericWidth,
    writable_source: bool,
    return_output: bool,
) -> (MirFunction, MirKernelSignature, TypeTable) {
    let mut types = TypeTable::new();
    let elem_id = types.sized_numeric(elem_primitive, elem_width);
    let void_id = types.primitive(Primitive::Void);
    let make_tensor = |types: &mut TypeTable, dims: &[u64]| {
        let index_dims = dims
            .iter()
            .map(|d| types.intern_index(IndexExpr::Literal(*d)))
            .collect();
        let shape = types.intern_index(IndexExpr::Tuple(index_dims));
        MirType::semantic(types.tensor_with_shape(elem_id, shape))
    };
    let x_ty = make_tensor(&mut types, x_dims);
    let means_ty = make_tensor(&mut types, means_dims);
    let out_ty = make_tensor(&mut types, out_dims);
    let elem_ty = MirType::semantic(elem_id);
    let void_ty = MirType::semantic(void_id);
    let span = radix_lexer::Span::default();

    let x_count: u64 = x_dims.iter().product();
    let means_count: u64 = means_dims.iter().product();
    let out_count: u64 = out_dims.iter().product();

    let mut params = vec![MirParam {
        local: MirLocalId(0),
        name: None,
        ty: x_ty,
        mode: MirParamMode::Owned,
        span,
    }];
    if !writable_source {
        params.push(MirParam {
            local: MirLocalId(1),
            name: None,
            ty: means_ty,
            mode: MirParamMode::Owned,
            span,
        });
    }
    let out_local = if writable_source {
        MirLocalId(0)
    } else {
        MirLocalId(2)
    };
    if !return_output {
        params.push(MirParam {
            local: out_local,
            name: None,
            ty: out_ty,
            mode: MirParamMode::MutRef,
            span,
        });
    }

    let mut locals = vec![MirLocal {
        id: MirLocalId(0),
        name: None,
        ty: x_ty,
        mutable: writable_source,
        span,
    }];
    if !writable_source {
        locals.push(MirLocal {
            id: MirLocalId(1),
            name: None,
            ty: means_ty,
            mutable: false,
            span,
        });
        locals.push(MirLocal {
            id: MirLocalId(2),
            name: None,
            ty: out_ty,
            mutable: !return_output,
            span,
        });
    }

    let source_local = if writable_source {
        MirLocalId(0)
    } else {
        MirLocalId(1)
    };
    let statements = vec![
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(0))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorExpand),
                    args: vec![
                        MirOperand::Place(MirPlace::local(source_local)),
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    ],
                    return_ty: x_ty,
                },
            },
            span,
        },
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(out_local)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSub),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Temp(MirTempId(0)),
                    ],
                    return_ty: out_ty,
                },
            },
            span,
        },
    ];
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals,
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: x_ty,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(
                    return_output.then_some(MirOperand::Place(MirPlace::local(out_local))),
                ),
                span,
            },
            span,
        }],
        return_ty: if return_output { out_ty } else { void_ty },
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let resource = |binding, role, access, count, source_local| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: elem_ty,
        element_count: count,
        source_local,
        source_name: Some(format!("b{binding}")),
        reduced_projection: None,
        class_origin: None,
    };
    let signature = if writable_source {
        MirKernelSignature {
            function: MirFunctionId(0),
            input: resource(
                0,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::ReadWrite,
                x_count,
                Some(MirLocalId(0)),
            ),
            extra_inputs: Vec::new(),
            output: resource(
                0,
                MirKernelResourceRole::Output,
                MirKernelResourceAccess::ReadWrite,
                out_count,
                Some(MirLocalId(0)),
            ),
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 64, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize {
                x: out_count.div_ceil(4),
                y: 1,
                z: 1,
            },
        }
    } else {
        MirKernelSignature {
            function: MirFunctionId(0),
            input: resource(
                0,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::Read,
                x_count,
                Some(MirLocalId(0)),
            ),
            extra_inputs: vec![resource(
                1,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::Read,
                means_count,
                Some(MirLocalId(1)),
            )],
            output: resource(
                2,
                MirKernelResourceRole::Output,
                if return_output {
                    MirKernelResourceAccess::Write
                } else {
                    MirKernelResourceAccess::ReadWrite
                },
                out_count,
                if return_output {
                    None
                } else {
                    Some(MirLocalId(2))
                },
            ),
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 64, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize {
                x: out_count.div_ceil(4),
                y: 1,
                z: 1,
            },
        }
    };
    (function, signature, types)
}

fn assert_not_yet(error: crate::LowerError, expected_form: &str) {
    assert!(
        matches!(
            &error,
            crate::LowerError::Unsupported {
                class: crate::RefusalClass::NotYet,
                form,
            } if form == expected_form
        ),
        "expected NotYet({expected_form:?}), got {error:?}"
    );
}

#[test]
fn tensor_expand_elementwise_projects_rows_cols_singleton_and_never_uses_wide_reads() {
    let cases = [
        (
            "row_center_2x3",
            &[2_u64, 3][..],
            &[2_u64, 1][..],
            &[3.0_f32, 8.0][..],
            vec![-2.0_f32, 2.0, 0.0, 0.0, 0.0, 0.0],
        ),
        (
            "transposed_col_center_2x3",
            &[2_u64, 3][..],
            &[1_u64, 3][..],
            &[1.0_f32, 5.0, 3.0][..],
            vec![0.0_f32, 0.0, 0.0, 7.0, 3.0, 5.0],
        ),
        (
            "singleton_center_2x3",
            &[2_u64, 3][..],
            &[1_u64, 1][..],
            &[3.0_f32][..],
            vec![-2.0_f32, 2.0, 0.0, 5.0, 5.0, 5.0],
        ),
        (
            "divisible_by_four_row_center_2x4",
            &[2_u64, 4][..],
            &[2_u64, 1][..],
            &[3.0_f32, 8.0][..],
            vec![-2.0_f32, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ),
    ];

    for (name, x_dims, means_dims, means_vals, expected) in cases {
        let (function, signature, types) = tensor_expand_elementwise_fixture(
            x_dims,
            means_dims,
            x_dims,
            Primitive::Float,
            NumericWidth::F32,
            false,
            false,
        );
        let context = MirValidationContext::new(&types);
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
        let total = x_dims.iter().product::<u64>() as usize;
        let mut x_vals = vec![1.0_f32, 5.0, 3.0];
        if total == 8 {
            x_vals.push(3.0);
        }
        x_vals.extend(vec![8.0_f32; total - x_vals.len()]);

        for target in [Target::cranelift(), Target::metal()] {
            let program = lower_tensor_kernel(
                &kernel,
                &CollectionKernelPlan::Elementwise,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .unwrap_or_else(|error| panic!("{name} on {:?} lowers: {error}", target.kind));
            radix_kir::validate(&program, &target)
                .unwrap_or_else(|error| panic!("{name} on {:?} validates: {error:?}", target.kind));
            assert_eq!(program.stages.len(), 1);
            assert!(program.scratch.is_empty());
            let stage_kernel = program.stages[0].kernel().unwrap();
            assert!(stage_kernel.shared.is_empty());

            let mut all_loads = Vec::new();
            collect_buffer_loads(&stage_kernel.body, &mut all_loads);
            let b1_loads: Vec<_> = all_loads
                .iter()
                .filter(|(param, _, _)| param == "b1")
                .collect();
            assert!(!b1_loads.is_empty(), "{name}: expected loads from b1");
            assert!(
                b1_loads
                    .iter()
                    .all(|(_, w, a)| *w == AccessWidth::W1 && *a == AlignFact::Element),
                "{name} on {:?}: expanded source b1 must use scalar W1 + Element align only, got {b1_loads:?}",
                target.kind
            );
            if total == 8 {
                let b0_loads: Vec<_> = all_loads
                    .iter()
                    .filter(|(param, _, _)| param == "b0")
                    .collect();
                assert!(
                    b0_loads.iter().any(|(_, w, _)| *w == AccessWidth::W4),
                    "{name}: unstretched aligned input b0 should still permit W4, got {b0_loads:?}"
                );
            }

            let mut memory = Memory::new()
                .with_buffer("b0", Buffer::from_f32(&x_vals))
                .with_buffer("b1", Buffer::from_f32(means_vals))
                .with_buffer("b2", Buffer::zeroed(ScalarType::F32, total));
            run(&program, &mut memory)
                .unwrap_or_else(|error| panic!("{name} on {:?} runs: {error}", target.kind));
            assert_eq!(
                memory.buffer("b2").unwrap().f32s(),
                expected,
                "{name} on {:?}",
                target.kind
            );
        }
    }
}

#[test]
fn tensor_expand_live_skips_unread_computed_witness_producer() {
    let (mut function, signature, types) = tensor_expand_elementwise_fixture(
        &[2, 3],
        &[2, 1],
        &[2, 3],
        Primitive::Float,
        NumericWidth::F32,
        false,
        false,
    );
    let span = radix_lexer::Span::default();
    let x_ty = function.params[0].ty;
    function.locals.push(MirLocal {
        id: MirLocalId(3),
        name: None,
        ty: x_ty,
        mutable: false,
        span,
    });
    function.blocks[0].statements = vec![
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(3))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    ],
                    return_ty: x_ty,
                },
            },
            span,
        },
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorExpand),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        MirOperand::Place(MirPlace::local(MirLocalId(3))),
                    ],
                    return_ty: x_ty,
                },
            },
            span,
        },
    ];
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "unread_witness",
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
    let program = lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("unread witness lowers cleanly");
    let mut all_loads = Vec::new();
    collect_buffer_loads(&program.stages[0].kernel().unwrap().body, &mut all_loads);
    let b0_reads: Vec<_> = all_loads
        .into_iter()
        .filter(|(param, _, _)| param == "b0")
        .collect();
    assert!(
        b0_reads.is_empty(),
        "shape-witness producer must not become live: {b0_reads:?}"
    );
}

#[test]
fn tensor_expand_refuses_non_f32_writable_non_parameter_mismatched_and_non_elementwise() {
    // 1. Non-f32 source
    {
        let (function, signature, types) = tensor_expand_elementwise_fixture(
            &[2, 3],
            &[2, 1],
            &[2, 3],
            Primitive::Int,
            NumericWidth::I32,
            false,
            false,
        );
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "i32_expand",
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
        let error = lower_tensor_kernel(
            &kernel,
            &CollectionKernelPlan::Elementwise,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect_err("i32 TensorExpand must refuse");
        assert_not_yet(error, "a tensor expansion over elements that are not f32");
    }
    // 2. Written/aliased source conflict (source is also the written output)
    {
        let (function, signature, types) = tensor_expand_elementwise_fixture(
            &[2, 3],
            &[2, 3],
            &[2, 3],
            Primitive::Float,
            NumericWidth::F32,
            true,
            false,
        );
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "writable_expand",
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
        let error = lower_tensor_kernel(
            &kernel,
            &CollectionKernelPlan::Elementwise,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect_err("written/aliased TensorExpand source must refuse");
        assert_not_yet(
            error,
            "a tensor expansion over a written or aliased tensor source",
        );
    }
    // 3. Writable MutRef source parameter (unwritten itself, but marked MutRef)
    {
        let (mut function, signature, types) = tensor_expand_elementwise_fixture(
            &[2, 3],
            &[2, 1],
            &[2, 3],
            Primitive::Float,
            NumericWidth::F32,
            false,
            false,
        );
        function.params[1].mode = MirParamMode::MutRef;
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "mutref_source_expand",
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
        let error = lower_tensor_kernel(
            &kernel,
            &CollectionKernelPlan::Elementwise,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect_err("MutRef source TensorExpand must refuse");
        assert_not_yet(error, "a tensor expansion over a writable tensor parameter");
    }
    // 4. Equal-count shape mismatch between expansion result ([2, 3]) and output ([3, 2])
    {
        let (function, signature, types) = tensor_expand_elementwise_fixture(
            &[2, 3],
            &[2, 1],
            &[3, 2],
            Primitive::Float,
            NumericWidth::F32,
            false,
            false,
        );
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "shape_mismatch_expand",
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
        let error = lower_tensor_kernel(
            &kernel,
            &CollectionKernelPlan::Elementwise,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect_err("equal-count shape mismatch must refuse");
        assert_not_yet(
            error,
            "a tensor expansion whose result shape disagrees with the kernel output shape",
        );
    }
    // 5. Returned-tensor output form (`out.parameter == false, out.local == None`)
    {
        let (function, signature, types) = tensor_expand_elementwise_fixture(
            &[2, 3],
            &[2, 1],
            &[2, 3],
            Primitive::Float,
            NumericWidth::F32,
            false,
            true,
        );
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "return_buffer_expand",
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
        let x_vals = [1.0_f32, 5.0, 3.0, 8.0, 8.0, 8.0];
        let means_vals = [3.0_f32, 8.0];
        let expected = vec![-2.0_f32, 2.0, 0.0, 0.0, 0.0, 0.0];
        for target in [Target::cranelift(), Target::metal()] {
            let program = lower_tensor_kernel(
                &kernel,
                &CollectionKernelPlan::Elementwise,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .unwrap_or_else(|error| panic!("return-buffer on {:?} lowers: {error}", target.kind));
            radix_kir::validate(&program, &target).unwrap_or_else(|error| {
                panic!("return-buffer on {:?} validates: {error:?}", target.kind)
            });
            assert_eq!(program.stages.len(), 1);
            assert!(program.scratch.is_empty());
            let stage_kernel = program.stages[0].kernel().unwrap();
            assert!(stage_kernel.shared.is_empty());

            let mut all_loads = Vec::new();
            collect_buffer_loads(&stage_kernel.body, &mut all_loads);
            let b1_loads: Vec<_> = all_loads
                .iter()
                .filter(|(param, _, _)| param == "b1")
                .collect();
            assert!(!b1_loads.is_empty(), "expected scalar loads from b1");
            assert!(
                b1_loads
                    .iter()
                    .all(|(_, w, a)| *w == AccessWidth::W1 && *a == AlignFact::Element),
                "expanded source b1 on {:?} must use scalar W1 + Element align: {b1_loads:?}",
                target.kind
            );

            let mut memory = Memory::new()
                .with_buffer("b0", Buffer::from_f32(&x_vals))
                .with_buffer("b1", Buffer::from_f32(&means_vals))
                .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 6));
            run(&program, &mut memory)
                .unwrap_or_else(|error| panic!("return-buffer on {:?} runs: {error}", target.kind));
            assert_eq!(
                memory.buffer("b2").unwrap().f32s(),
                expected,
                "return-buffer on {:?}",
                target.kind
            );
        }

        // Returned-buffer form with mismatched return shape still refuses.
        let (mut bad_ret_function, bad_ret_signature, bad_ret_types) =
            tensor_expand_elementwise_fixture(
                &[2, 3],
                &[2, 1],
                &[3, 2],
                Primitive::Float,
                NumericWidth::F32,
                false,
                true,
            );
        bad_ret_function.locals[2].ty = bad_ret_function.params[0].ty;
        if let MirStatementKind::RuntimeCall { call, .. } =
            &mut bad_ret_function.blocks[0].statements[1].kind
        {
            call.return_ty = bad_ret_function.params[0].ty;
        }
        let bad_ret_context = MirValidationContext::new(&bad_ret_types);
        let bad_ret_kernel = LaneKernel {
            name: "return_buffer_shape_mismatch",
            function: &bad_ret_function,
            signature: &bad_ret_signature,
            context: &bad_ret_context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let error = lower_tensor_kernel(
            &bad_ret_kernel,
            &CollectionKernelPlan::Elementwise,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect_err("returned-tensor shape mismatch must refuse");
        assert_not_yet(
            error,
            "a tensor expansion whose result shape disagrees with the kernel output shape",
        );

        // Extra output alongside returned output refuses as non-single returned delivery.
        let mut extra_out_signature = signature.clone();
        extra_out_signature.extra_outputs.push(MirKernelResource {
            group: 0,
            binding: 3,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Output,
            access: MirKernelResourceAccess::Write,
            element_ty: signature.output.element_ty,
            element_count: 6,
            source_local: None,
            source_name: Some("b3".to_owned()),
            reduced_projection: None,
            class_origin: None,
        });
        let extra_out_kernel = LaneKernel {
            name: "return_buffer_extra_out",
            function: &function,
            signature: &extra_out_signature,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let error = lower_tensor_kernel(
            &extra_out_kernel,
            &CollectionKernelPlan::Elementwise,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect_err("multi-output returned TensorExpand must refuse");
        assert_not_yet(
            error,
            "a tensor expansion without a mutable output or proven returned tensor",
        );

        // (a) Returned output with a MutRef parameter must refuse.
        let mut mutref_param_fn = function.clone();
        mutref_param_fn.params[0].mode = MirParamMode::MutRef;
        let mutref_param_kernel = LaneKernel {
            name: "return_buffer_with_mutref_param",
            function: &mutref_param_fn,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let error = lower_tensor_kernel(
            &mutref_param_kernel,
            &CollectionKernelPlan::Elementwise,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect_err("returned output with MutRef param must refuse");
        assert_not_yet(
            error,
            "a tensor expansion without a mutable output or proven returned tensor",
        );

        // (b) Returned output with ReadWrite access or non-None source_local must refuse.
        let mut rw_output_sig = signature.clone();
        rw_output_sig.output.access = MirKernelResourceAccess::ReadWrite;
        let rw_output_kernel = LaneKernel {
            name: "return_buffer_readwrite_output",
            function: &function,
            signature: &rw_output_sig,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let error = lower_tensor_kernel(
            &rw_output_kernel,
            &CollectionKernelPlan::Elementwise,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect_err("ReadWrite returned output must refuse");
        assert_not_yet(
            error,
            "a tensor expansion without a mutable output or proven returned tensor",
        );

        let mut sourced_output_sig = signature.clone();
        sourced_output_sig.output.source_local = Some(MirLocalId(99));
        let sourced_output_kernel = LaneKernel {
            name: "return_buffer_sourced_output",
            function: &function,
            signature: &sourced_output_sig,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let error = lower_tensor_kernel(
            &sourced_output_kernel,
            &CollectionKernelPlan::Elementwise,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect_err("returned output with source_local must refuse");
        assert_not_yet(
            error,
            "a tensor expansion without a mutable output or proven returned tensor",
        );

        // (c) Mixed mutable parameter + returned output (`outs = [mut_param, return_buf]`) must refuse.
        let mut mixed_sig = signature.clone();
        mixed_sig.input.access = MirKernelResourceAccess::ReadWrite;
        let mixed_kernel = LaneKernel {
            name: "return_buffer_mixed_outs",
            function: &function,
            signature: &mixed_sig,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let error = lower_tensor_kernel(
            &mixed_kernel,
            &CollectionKernelPlan::Elementwise,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect_err("mixed mutable + returned outputs must refuse");
        assert_not_yet(
            error,
            "a tensor expansion without a mutable output or proven returned tensor",
        );
    }
    // 6. Non-parameter (computed local) source
    {
        let (mut function, signature, types) = tensor_expand_elementwise_fixture(
            &[2, 3],
            &[2, 1],
            &[2, 3],
            Primitive::Float,
            NumericWidth::F32,
            false,
            false,
        );
        let span = radix_lexer::Span::default();
        let means_ty = function.params[1].ty;
        function.locals.push(MirLocal {
            id: MirLocalId(3),
            name: None,
            ty: means_ty,
            mutable: false,
            span,
        });
        function.blocks[0].statements.insert(
            0,
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(3))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorNeg),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                        return_ty: means_ty,
                    },
                },
                span,
            },
        );
        if let MirStatementKind::RuntimeCall { call, .. } =
            &mut function.blocks[0].statements[1].kind
        {
            call.args[0] = MirOperand::Place(MirPlace::local(MirLocalId(3)));
        }
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "non_param_expand",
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
        let error = lower_tensor_kernel(
            &kernel,
            &CollectionKernelPlan::Elementwise,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect_err("non-parameter source TensorExpand must refuse");
        assert_not_yet(
            error,
            "a tensor expansion over a value that is not a tensor parameter",
        );
    }
    // 7. Projected source operand
    {
        let (mut function, signature, types) = tensor_expand_elementwise_fixture(
            &[2, 3],
            &[2, 1],
            &[2, 3],
            Primitive::Float,
            NumericWidth::F32,
            false,
            false,
        );
        if let MirStatementKind::RuntimeCall { call, .. } =
            &mut function.blocks[0].statements[0].kind
        {
            call.args[0] = MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(MirLocalId(1)),
                projections: vec![MirProjection::Index(MirOperand::Constant(
                    MirConstant::UInt(0),
                ))],
            });
        }
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "projected_expand",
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
        let error = lower_tensor_kernel(
            &kernel,
            &CollectionKernelPlan::Elementwise,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect_err("projected source TensorExpand must refuse");
        assert_not_yet(
            error,
            "a tensor expansion without an exact compatible static tensor witness",
        );
    }
    // 8. Non-Elementwise kernel plan (TreeReduction computed operand)
    {
        let (mut function, mut signature, mut types) = tensor_expand_elementwise_fixture(
            &[2, 3],
            &[2, 1],
            &[2, 3],
            Primitive::Float,
            NumericWidth::F32,
            false,
            false,
        );
        let span = radix_lexer::Span::default();
        let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
        let scalar_shape = types.intern_index(IndexExpr::Literal(1));
        let scalar_tensor_ty = MirType::semantic(types.tensor_with_shape(f32_id, scalar_shape));
        let x_ty = function.params[0].ty;
        function.locals[2].ty = scalar_tensor_ty;
        function.params[2].ty = scalar_tensor_ty;
        function.locals.push(MirLocal {
            id: MirLocalId(3),
            name: None,
            ty: x_ty,
            mutable: false,
            span,
        });
        if let MirStatementKind::RuntimeCall { destination, .. } =
            &mut function.blocks[0].statements[1].kind
        {
            *destination = Some(MirPlace::local(MirLocalId(3)));
        }
        function.blocks[0].statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Sum),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(3)))],
                    return_ty: scalar_tensor_ty,
                },
            },
            span,
        });
        signature.output.element_count = 1;
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "reduction_expand",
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
        let plan = CollectionKernelPlan::TreeReduction(crate::kernel_plan::ReductionPlan {
            op: crate::kernel_plan::ReduceOp::Sum,
            length: 6,
            workgroup_x: 64,
            partials: 1,
            shared_memory: crate::kernel_plan::SharedMemoryLayout {
                element_byte_width: 4,
                slot_count: 64,
                buffer_name: "shared".into(),
            },
            barriers: Vec::new(),
            oob_padding: crate::kernel_plan::OobPaddingPolicy::ZeroFill,
        });
        let error = lower_tensor_kernel(
            &kernel,
            &plan,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect_err("non-Elementwise plan TensorExpand must refuse");
        assert_not_yet(
            error,
            "a tensor expansion outside a pointwise elementwise kernel",
        );
    }
}
