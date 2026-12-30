use crate::CollectionKernelPlan;
use crate::KernelEmission;
use crate::LowerError;
use crate::kernel_plan::{
    MatMulClass, MatMulDims, MatMulPlan, MatMulSharedMemory, OobPaddingPolicy, SharedMemoryLayout,
};
use crate::product::RightLayout;
use crate::product_recipe::{
    OperandRanks, ProductOperands, lower_product_kernel, product_operands, product_spec,
};
use radix_kir::{Determinism, KernelTier, ScalarType, Size, Target, validate};
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirFunction, MirFunctionId, MirIntrinsic,
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirLocalId, MirOperand, MirPlace, MirRuntimeCall,
    MirScalarLayout, MirStatement, MirStatementKind, MirTempId, MirTerminator, MirTerminatorKind,
    MirType, MirValue, MirValueId, MirValueKind, MirWorkgroupSize,
};
use std::collections::BTreeMap;

fn shared(name: &str) -> SharedMemoryLayout {
    SharedMemoryLayout {
        element_byte_width: 4,
        slot_count: 16,
        buffer_name: name.to_owned(),
    }
}

fn runtime_transposed_plan() -> CollectionKernelPlan {
    CollectionKernelPlan::TiledMatMul(MatMulPlan {
        dims: MatMulDims::Runtime {
            class: MatMulClass::Tiled,
        },
        m: 0,
        k: 0,
        n: 0,
        left_layout: MirScalarLayout::F32,
        right_layout: MirScalarLayout::F32,
        tile: 16,
        workgroup_x: 16,
        workgroup_y: 16,
        shared_memory: MatMulSharedMemory {
            shared_a: shared("a"),
            shared_b: shared("b"),
        },
        barriers: Vec::new(),
        oob_padding: OobPaddingPolicy::ZeroFill,
        batch: 1,
        right_batch: 1,
        right_transposed: true,
        right_view: None,
    })
}

fn xxt_emission() -> KernelEmission {
    let ty = MirType::semantic(radix_types::TypeId(0));
    let span = Default::default();
    let input = MirKernelResource {
        group: 0,
        binding: 0,
        kind: MirKernelResourceKind::StorageBuffer,
        role: MirKernelResourceRole::Input,
        access: MirKernelResourceAccess::Read,
        element_ty: ty,
        element_count: 6,
        source_local: Some(MirLocalId(0)),
        source_name: Some("x".to_owned()),
        reduced_projection: None,
        class_origin: None,
    };
    let output = MirKernelResource {
        group: 0,
        binding: 1,
        kind: MirKernelResourceKind::StorageBuffer,
        role: MirKernelResourceRole::Output,
        access: MirKernelResourceAccess::Write,
        element_ty: ty,
        element_count: 4,
        source_local: Some(MirLocalId(1)),
        source_name: Some("gram".to_owned()),
        reduced_projection: None,
        class_origin: None,
    };
    let statements = vec![
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(0))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorTranspose),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: ty,
                },
            },
            span,
        },
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMatMul),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Temp(MirTempId(0)),
                    ],
                    return_ty: ty,
                },
            },
            span,
        },
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(1)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(1))),
                    ty,
                    span,
                },
            },
            span,
        },
    ];
    KernelEmission {
        function: MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: Vec::new(),
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            }],
            return_ty: ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        },
        signature: MirKernelSignature {
            function: MirFunctionId(0),
            input,
            extra_inputs: Vec::new(),
            output,
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 16, y: 16, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        },
        types: None,
    }
}

#[test]
fn permuted_product_recipe_binds_swap_source_and_refuses_other_maps() {
    let mut emission = xxt_emission();
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut emission.function.blocks[0].statements[0].kind
    else {
        panic!("expected view call");
    };
    call.intrinsic =
        MirIntrinsic::TensorPermute(radix_mir::MirTensorPermute::from_usizes(&[1, 0]).unwrap());
    let operands = product_operands(&emission, &runtime_transposed_plan()).unwrap();
    assert_eq!((operands.left, operands.right, operands.output), (0, 0, 1));
    assert_eq!(operands.layout, RightLayout::OutIn);

    let MirStatementKind::RuntimeCall { call, .. } =
        &mut emission.function.blocks[0].statements[0].kind
    else {
        unreachable!();
    };
    call.intrinsic =
        MirIntrinsic::TensorPermute(radix_mir::MirTensorPermute::from_usizes(&[0, 1]).unwrap());
    assert!(matches!(
        product_operands(&emission, &runtime_transposed_plan()),
        Err(LowerError::NotYet { .. })
    ));
    // A permute over a projected source (a view with a non-zero offset) cannot bind
    // the whole source resource, so it stays refused rather than folded.
    {
        let MirStatementKind::RuntimeCall { call, .. } =
            &mut emission.function.blocks[0].statements[0].kind
        else {
            unreachable!();
        };
        call.intrinsic =
            MirIntrinsic::TensorPermute(radix_mir::MirTensorPermute::from_usizes(&[1, 0]).unwrap());
        let MirOperand::Place(source) = &mut call.args[0] else {
            unreachable!();
        };
        source
            .projections
            .push(radix_mir::MirProjection::Index(MirOperand::Constant(
                radix_mir::MirConstant::Int(1),
            )));
    }
    assert!(matches!(
        product_operands(&emission, &runtime_transposed_plan()),
        Err(LowerError::NotYet { .. })
    ));
}

#[test]
fn transposed_self_product_recipe_keeps_source_binding_runtime_extents_and_output() {
    let plan = runtime_transposed_plan();
    let operands = product_operands(&xxt_emission(), &plan).expect("X times X-transpose");
    assert_eq!(operands.left, 0);
    assert_eq!(
        operands.right, 0,
        "resident transpose resolves to source binding"
    );
    assert_eq!(operands.output, 1);
    assert_eq!(operands.layout, RightLayout::OutIn);

    let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::F32)]);
    let spec = product_spec(
        "gram",
        &plan,
        operands,
        Some(OperandRanks { left: 2, right: 2 }),
        &elems,
        Determinism::Bounded,
    )
    .expect("runtime rectangular self-product spec");
    assert_eq!(spec.left, ("b0".to_owned(), ScalarType::F32));
    assert_eq!(spec.right, ("b0".to_owned(), ScalarType::F32));
    assert_eq!(spec.output, ("b1".to_owned(), ScalarType::F32));
    assert_eq!(spec.layout, RightLayout::OutIn);
    assert_eq!(
        spec.m,
        Size::Extent {
            buffer: "b0".to_owned(),
            axis: 0
        }
    );
    assert_eq!(
        spec.k,
        Size::Extent {
            buffer: "b0".to_owned(),
            axis: 1
        }
    );
    assert_eq!(
        spec.n,
        Size::Extent {
            buffer: "b0".to_owned(),
            axis: 0
        }
    );
}

fn runtime_row_major_plan() -> CollectionKernelPlan {
    CollectionKernelPlan::TiledMatMul(MatMulPlan {
        dims: MatMulDims::Runtime {
            class: MatMulClass::Tiled,
        },
        m: 0,
        k: 0,
        n: 0,
        left_layout: MirScalarLayout::F32,
        right_layout: MirScalarLayout::F32,
        tile: 16,
        workgroup_x: 16,
        workgroup_y: 16,
        shared_memory: MatMulSharedMemory {
            shared_a: shared("a"),
            shared_b: shared("b"),
        },
        barriers: Vec::new(),
        oob_padding: OobPaddingPolicy::ZeroFill,
        batch: 1,
        right_batch: 1,
        right_transposed: false,
        right_view: None,
    })
}

#[test]
fn runtime_matrix_vector_product_lowers_to_aligned_and_fallback_gemv_classes() {
    let plan = runtime_row_major_plan();
    let operands = ProductOperands {
        left: 0,
        left_count: 4,
        right: 1,
        output: 2,
        layout: RightLayout::RowMajor,
        left_widened: false,
        right_widened: false,
        scaled: None,
        bias: None,
    };
    let elems = BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::F32),
        (2, ScalarType::F32),
    ]);
    let spec = product_spec(
        "gemv",
        &plan,
        operands.clone(),
        Some(OperandRanks { left: 2, right: 1 }),
        &elems,
        Determinism::Bounded,
    )
    .expect("runtime [M, K] * [K] product spec");
    assert_eq!(spec.m, Size::extent("b0", 0));
    assert_eq!(spec.k, Size::extent("b0", 1));
    assert_eq!(spec.n, Size::lit(1));
    assert_eq!(spec.batch, Size::lit(1));
    assert_eq!(spec.right_batch, Size::lit(1));

    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
        Target::cranelift(),
    ] {
        let bounded = lower_product_kernel(
            "gemv",
            &plan,
            operands.clone(),
            Some(OperandRanks { left: 2, right: 1 }),
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_or_else(|error| panic!("{}: {error}", target.id));
        assert_eq!(
            bounded.len(),
            2,
            "{}: aligned and fallback GEMV classes",
            target.id
        );
        assert_eq!(bounded[0].name, "gemv.gemv_aligned");
        assert!(bounded[0].selection.is_some());
        assert_eq!(bounded[1].name, "gemv.gemv");
        assert!(bounded[1].selection.is_none());
        for program in &bounded {
            validate(program, &target)
                .unwrap_or_else(|error| panic!("{} {}: {error:?}", target.id, program.name));
        }

        let deterministic = lower_product_kernel(
            "gemv",
            &plan,
            operands.clone(),
            Some(OperandRanks { left: 2, right: 1 }),
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Deterministic,
        )
        .unwrap_or_else(|error| panic!("{} deterministic: {error}", target.id));
        assert_eq!(
            deterministic.len(),
            1,
            "{}: deterministic GEMV uses single scalar fold class",
            target.id
        );
        assert_eq!(deterministic[0].name, "gemv.gemv");
        assert!(deterministic[0].selection.is_none());
        validate(&deterministic[0], &target)
            .unwrap_or_else(|error| panic!("{} deterministic: {error:?}", target.id));
    }
}

#[test]
fn runtime_vector_product_rejects_unsupported_ranks_and_transposed_vector() {
    let plan = runtime_row_major_plan();
    let operands = ProductOperands {
        left: 0,
        left_count: 4,
        right: 1,
        output: 2,
        layout: RightLayout::RowMajor,
        left_widened: false,
        right_widened: false,
        scaled: None,
        bias: None,
    };
    let elems = BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::F32),
        (2, ScalarType::F32),
    ]);
    for ranks in [
        OperandRanks { left: 1, right: 2 },
        OperandRanks { left: 1, right: 1 },
        OperandRanks { left: 3, right: 1 },
    ] {
        let error = product_spec(
            "gemv",
            &plan,
            operands.clone(),
            Some(ranks),
            &elems,
            Determinism::Bounded,
        )
        .expect_err("unsupported runtime vector ranks");
        assert_eq!(
            error,
            LowerError::NotYet {
                recipe: "a run-time product with a vector operand",
            },
            "{ranks:?}"
        );
    }

    let transposed = runtime_transposed_plan();
    let error = product_spec(
        "gemv_t",
        &transposed,
        ProductOperands {
            layout: RightLayout::OutIn,
            ..operands
        },
        Some(OperandRanks { left: 2, right: 1 }),
        &elems,
        Determinism::Bounded,
    )
    .expect_err("vector right operand cannot carry a resident transpose");
    assert!(matches!(error, LowerError::Shape { .. }), "{error:?}");
}

#[test]
fn literal_outer_update_is_admitted_but_gemv_still_refused() {
    let mut plan = runtime_transposed_plan();
    let CollectionKernelPlan::TiledMatMul(mm) = &mut plan else {
        unreachable!()
    };
    mm.right_transposed = false;
    mm.dims = MatMulDims::Literal { m: 4, k: 1, n: 1 };
    let operands = ProductOperands {
        left: 0,
        left_count: 4,
        right: 1,
        output: 2,
        layout: RightLayout::RowMajor,
        left_widened: false,
        right_widened: false,
        scaled: None,
        bias: None,
    };
    let elems = BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::F32),
        (2, ScalarType::F32),
    ]);
    let spec = product_spec(
        "outer",
        &plan,
        operands.clone(),
        None,
        &elems,
        Determinism::Bounded,
    )
    .unwrap();
    let classes =
        crate::product::build_classes(&spec, &Target::cranelift(), KernelTier::Default).unwrap();
    assert_eq!(classes[0].name, "outer.outer_update");
    let CollectionKernelPlan::TiledMatMul(mm) = &mut plan else {
        unreachable!()
    };
    mm.dims = MatMulDims::Literal { m: 4, k: 2, n: 1 };
    assert!(matches!(
        product_spec("gemv", &plan, operands, None, &elems, Determinism::Bounded),
        Err(LowerError::NotYet {
            recipe: "a matrix times vector (the GEMV recipe's)"
        })
    ));
}

/// A literal plan's permuted product takes whole buffers of its extents: the swap
/// source resource backing a buffer larger than `k * n` (the element-count window,
/// the non-zero-offset form) stays refused rather than folded.
#[test]
fn permuted_product_recipe_refuses_a_source_window_of_a_larger_buffer() {
    let mut emission = xxt_emission();
    let mut source = emission.signature.input.clone();
    source.binding = 2;
    source.source_local = Some(MirLocalId(2));
    source.source_name = Some("source".to_owned());
    emission.signature.extra_inputs.push(source);
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut emission.function.blocks[0].statements[0].kind
    else {
        panic!("expected view call");
    };
    call.intrinsic =
        MirIntrinsic::TensorPermute(radix_mir::MirTensorPermute::from_usizes(&[1, 0]).unwrap());
    call.args[0] = MirOperand::Place(MirPlace::local(MirLocalId(2)));
    let mut plan = runtime_transposed_plan();
    let CollectionKernelPlan::TiledMatMul(mm) = &mut plan else {
        unreachable!();
    };
    // Both distinct inputs are whole buffers of their plan extents (6 elements),
    // and the output has 4 elements.
    mm.dims = MatMulDims::Literal { m: 2, k: 3, n: 2 };
    let operands = product_operands(&emission, &plan).unwrap();
    assert_eq!((operands.left, operands.right, operands.output), (0, 2, 1));
    assert_eq!(operands.layout, RightLayout::OutIn);
    // Enlarge only the swap source, so the right-operand window check must refuse it.
    emission.signature.extra_inputs[0].element_count = 8;
    assert!(matches!(
        product_operands(&emission, &plan),
        Err(LowerError::NotYet { recipe })
            if recipe == "a matrix product over a window of a larger buffer"
    ));
}

#[test]
fn mixed_narrow_f32_gemv_and_gemm_lower_to_metal_with_f32_accumulation() {
    let gemv_plan = runtime_row_major_plan();
    let gemm_plan = runtime_transposed_plan();

    for narrow in [ScalarType::F16, ScalarType::Bf16] {
        for (left_elem, right_elem) in [(narrow, ScalarType::F32), (ScalarType::F32, narrow)] {
            let elems = BTreeMap::from([(0, left_elem), (1, right_elem), (2, ScalarType::F32)]);

            // GEMV: [M, K] * [K] -> [M]
            let gemv_operands = ProductOperands {
                left: 0,
                left_count: 4,
                right: 1,
                output: 2,
                layout: RightLayout::RowMajor,
                left_widened: false,
                right_widened: false,
                scaled: None,
                bias: None,
            };
            let gemv_programs = lower_product_kernel(
                "gemv_mixed",
                &gemv_plan,
                gemv_operands,
                Some(OperandRanks { left: 2, right: 1 }),
                &elems,
                &Target::metal(),
                KernelTier::Default,
                Determinism::Bounded,
            )
            .expect("mixed narrow/f32 GEMV lowers to Metal");
            assert!(!gemv_programs.is_empty());
            for program in &gemv_programs {
                validate(program, &Target::metal()).expect("valid Metal KIR");
            }

            // GEMM with transposed weight: [M, K] * [N, K]^T -> [M, N]
            let gemm_operands = ProductOperands {
                left: 0,
                left_count: 4,
                right: 1,
                output: 2,
                layout: RightLayout::OutIn,
                left_widened: false,
                right_widened: false,
                scaled: None,
                bias: None,
            };
            let gemm_programs = lower_product_kernel(
                "gemm_mixed_t",
                &gemm_plan,
                gemm_operands,
                Some(OperandRanks { left: 2, right: 2 }),
                &elems,
                &Target::metal(),
                KernelTier::Default,
                Determinism::Bounded,
            )
            .expect("mixed narrow/f32 transposed GEMM lowers to Metal");
            assert!(!gemm_programs.is_empty());
            for program in &gemm_programs {
                validate(program, &Target::metal()).expect("valid Metal KIR");
            }
        }
    }
}

#[path = "product_bias_recipe_test.rs"]
mod product_bias_recipe_test;
#[path = "scaled_contraction_recipe_test.rs"]
mod scaled_contraction_recipe_test;

#[test]
fn symmetric_batch_prefix_recipe_tracks_physical_left_and_output_batches() {
    let mut emission = xxt_emission();
    let mut right = emission.signature.input.clone();
    right.binding = 2;
    right.source_local = Some(MirLocalId(2));
    right.element_count = 256 * 4 * 512;
    emission.signature.extra_inputs.push(right);
    emission.signature.input.element_count = 16;
    emission.signature.output.element_count = 256 * 4 * 512;
    emission.function.blocks[0].statements.remove(0);
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut emission.function.blocks[0].statements[0].kind
    else {
        panic!("expected product");
    };
    call.args[1] = MirOperand::Place(MirPlace::local(MirLocalId(2)));
    let mut plan = runtime_row_major_plan();
    let CollectionKernelPlan::TiledMatMul(mm) = &mut plan else {
        unreachable!()
    };
    mm.dims = MatMulDims::Literal { m: 4, k: 4, n: 512 };
    mm.m = 4;
    mm.k = 4;
    mm.n = 512;
    mm.batch = 256;
    mm.right_batch = 256;
    let operands = product_operands(&emission, &plan).expect("whole left operand is not a window");
    let elems = BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::F32),
        (2, ScalarType::F32),
    ]);
    let spec = product_spec("batch", &plan, operands, None, &elems, Determinism::Bounded).unwrap();
    assert_eq!(
        (spec.batch, spec.left_batch, spec.right_batch),
        (Size::lit(256), Size::lit(1), Size::lit(256))
    );
    let runtime = runtime_row_major_plan();
    let operands = product_operands(&emission, &runtime).unwrap();
    let spec = product_spec(
        "generic",
        &runtime,
        operands,
        Some(OperandRanks { left: 3, right: 4 }),
        &elems,
        Determinism::Bounded,
    )
    .unwrap();
    assert_eq!(spec.left_batch, Size::extent("b0", 0));
    assert_eq!(
        spec.batch,
        Size::Mul(
            Box::new(Size::extent("b2", 0)),
            Box::new(Size::extent("b2", 1))
        )
    );
    emission.signature.input.element_count = 17;
    assert!(
        matches!(product_operands(&emission, &plan), Err(LowerError::NotYet { recipe }) if recipe == "a matrix product over a window of a larger buffer")
    );
}
