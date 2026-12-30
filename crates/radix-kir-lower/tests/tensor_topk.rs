//! KIR selection recipe, offline target validation (Cranelift/Metal/CUDA),
//! CPU oracle execution, and two-output contract tests for `MirCollectionOp::TensorTopk`.

use std::collections::BTreeMap;

use radix_kir::{Determinism, KernelTier, ScalarType, Size, Target, validate};
use radix_kir_lower::device_program_plans::kernel_plan_for_function;
use radix_kir_lower::kernel_plan::{CollectionKernelPlan, PlanDim, TopkPlan};
use radix_kir_lower::recipes::{Recipe, recipe_of_plan};
use radix_kir_lower::tensor_topk::{TopkParam, TopkSpec, build};
use radix_kir_lower::tensor_topk_recipe::lower_kernel;
use radix_kir_lower::{KernelEmission, LowerError};
use radix_kir_oracle::{Buffer, Memory, run};
use radix_lexer::Span;
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirIntrinsic,
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirLocal, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, MirWorkgroupSize,
};
use radix_runtime_contract::tensor_topk::{TopkKey, compute_topk_layout, select_topk_indices};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

fn synthetic_topk_emission(
    dims: &[u64],
    axis: usize,
    k: u64,
    descending: bool,
    elem_prim: Primitive,
    elem_width: NumericWidth,
) -> (TypeTable, KernelEmission) {
    let mut types = TypeTable::new();
    let elem = types.sized_numeric(elem_prim, elem_width);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let mut out_dims = dims.to_vec();
    out_dims[axis] = k;

    let mut make_tensor = |ty_id, ds: &[u64]| {
        let ids = ds
            .iter()
            .map(|&d| types.intern_index(IndexExpr::Literal(d)))
            .collect();
        let shape = types.intern_index(IndexExpr::Tuple(ids));
        types.tensor_with_shape(ty_id, shape)
    };
    let in_ty = MirType::semantic(make_tensor(elem, dims));
    let vals_ty = make_tensor(elem, &out_dims);
    let idxs_ty = make_tensor(u32_ty, &out_dims);
    let tuple_ty = MirType::semantic(types.intern(Type::Tuple(vec![vals_ty, idxs_ty])));

    let input_count: u64 = dims.iter().product();
    let output_count: u64 = out_dims.iter().product();
    let span = Span::default();

    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: in_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![MirLocal {
            id: MirLocalId(1),
            name: None,
            ty: tuple_ty,
            mutable: false,
            span,
        }],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorTopk),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Constant(MirConstant::Int(i64::try_from(k).unwrap())),
                            MirOperand::Constant(MirConstant::Int(i64::try_from(axis).unwrap())),
                            MirOperand::Constant(MirConstant::Bool(descending)),
                        ],
                        return_ty: tuple_ty,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span,
            },
            span,
        }],
        return_ty: tuple_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let resource = |binding, local, element_count, role, access, ty| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: ty,
        element_count,
        source_local: local,
        source_name: None,
        class_origin: None,
        reduced_projection: None,
    };
    let signature = MirKernelSignature {
        function: function.id,
        input: resource(
            0,
            Some(MirLocalId(0)),
            input_count,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            MirType::semantic(elem),
        ),
        extra_inputs: vec![],
        output: resource(
            1,
            Some(MirLocalId(1)),
            output_count,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            MirType::semantic(elem),
        ),
        extra_outputs: vec![resource(
            2,
            None,
            output_count,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            MirType::semantic(u32_ty),
        )],
        accumulation_buffers: vec![],
        builtin_inputs: vec![],
        called_builtins: vec![],
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: output_count,
            y: 1,
            z: 1,
        },
    };
    (
        types,
        KernelEmission {
            function,
            signature,
            types: None,
        },
    )
}

#[test]
fn tensor_topk_kir_oracle_matches_reference_for_ties_signed_zeros_nans_and_axes() {
    let nan_a = f32::from_bits(0x7fc0_0001);
    let nan_b = f32::from_bits(0x7fc0_0002);
    let data = vec![
        nan_a,
        -0.0_f32,
        f32::NEG_INFINITY,
        0.0_f32,
        f32::INFINITY,
        nan_b,
        -0.0_f32,
        5.0_f32,
        5.0_f32,
    ];
    let shape = [data.len() as i64];
    let keys: Vec<TopkKey> = data.iter().copied().map(TopkKey::F32).collect();

    for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
        for descending in [true, false] {
            for k in [1_u64, 4, data.len() as u64] {
                let (types, emission) = synthetic_topk_emission(
                    &[data.len() as u64],
                    0,
                    k,
                    descending,
                    Primitive::Float,
                    NumericWidth::F32,
                );
                let validation = MirValidationContext::new(&types);
                let plan =
                    kernel_plan_for_function(&emission.function, &emission.signature, &validation)
                        .expect("plan")
                        .expect("topk plan");
                assert_eq!(recipe_of_plan(&plan), Ok(Recipe::Topk));
                let CollectionKernelPlan::Topk(topk_plan) = &plan else {
                    panic!("expected Topk plan");
                };
                assert!(topk_plan.is_valid());

                let elems = BTreeMap::from([
                    (0_u32, ScalarType::F32),
                    (1_u32, ScalarType::F32),
                    (2_u32, ScalarType::U32),
                ]);
                let program = lower_kernel(
                    "topk_float",
                    &emission,
                    topk_plan,
                    &elems,
                    &target,
                    KernelTier::Default,
                    Determinism::Deterministic,
                )
                .expect("lower")
                .expect("non-empty program");
                validate(&program, &target).expect("KIR valid");

                let mut memory = Memory::new()
                    .with_buffer("b0", Buffer::from_f32(&data))
                    .with_buffer("b1", Buffer::zeroed(ScalarType::F32, k as usize))
                    .with_buffer("b2", Buffer::zeroed(ScalarType::U32, k as usize));
                run(&program, &mut memory).expect("oracle run");

                let actual_vals: Vec<u32> = memory
                    .buffer("b1")
                    .unwrap()
                    .f32s()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                let actual_idxs: Vec<u32> = memory.buffer("b2").unwrap().u32s().to_vec();

                let layout = compute_topk_layout(&shape, k as i64, 0).unwrap();
                let expected = select_topk_indices(&layout, descending, |off| keys[off]);
                let expected_vals: Vec<u32> = expected
                    .iter()
                    .map(|&(off, _)| data[off].to_bits())
                    .collect();
                let expected_idxs: Vec<u32> = expected.iter().map(|&(_, idx)| idx).collect();
                assert_eq!(
                    actual_vals, expected_vals,
                    "values mismatch target={} desc={descending} k={k}",
                    target.id
                );
                assert_eq!(
                    actual_idxs, expected_idxs,
                    "indices mismatch target={} desc={descending} k={k}",
                    target.id
                );
            }
        }
    }
}

#[test]
fn tensor_topk_kir_all_nan_and_non_innermost_rank3_axes() {
    // All-NaN slice: both directions must return indices [0, 1, 2] with exact payload bits.
    let all_nans = vec![
        f32::from_bits(0x7fc0_0011),
        f32::from_bits(0x7fc0_0022),
        f32::from_bits(0x7fc0_0033),
    ];
    for descending in [true, false] {
        let spec = TopkSpec {
            name: "all_nan".into(),
            outer: Size::lit(1),
            width: 3,
            inner: Size::lit(1),
            k: 3,
            runtime_width: None,
            descending,
            elem: ScalarType::F32,
            params: vec![
                TopkParam::Input("b0".into(), ScalarType::F32),
                TopkParam::ValuesOut("b1".into(), ScalarType::F32),
                TopkParam::IndicesOut("b2".into()),
            ],
            determinism: Determinism::Deterministic,
        };
        for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
            let program = build(&spec, &target, KernelTier::Default).unwrap().unwrap();
            validate(&program, &target).unwrap();
            let mut memory = Memory::new()
                .with_buffer("b0", Buffer::from_f32(&all_nans))
                .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 3))
                .with_buffer("b2", Buffer::zeroed(ScalarType::U32, 3));
            run(&program, &mut memory).unwrap();
            let got_vals: Vec<u32> = memory
                .buffer("b1")
                .unwrap()
                .f32s()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let got_idxs = memory.buffer("b2").unwrap().u32s().to_vec();
            assert_eq!(
                got_vals,
                all_nans.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(got_idxs, vec![0, 1, 2]);
        }
    }

    // Rank-3 [2, 4, 3]: test leading (axis 0), middle (axis 1), trailing (axis 2)
    let data: Vec<f32> = vec![
        1.0, 9.0, 3.0, 7.0, 2.0, 3.0, 7.0, 9.0, -1.0, 0.0, 5.0, 3.0, // outer 0
        4.0, -2.0, 8.0, 4.0, -2.0, 1.0, 2.0, 6.0, 8.0, 9.0, 6.0, 0.0, // outer 1
    ];
    let dims = [2_u64, 4, 3];
    let shape_i64 = [2_i64, 4, 3];
    let keys: Vec<TopkKey> = data.iter().copied().map(TopkKey::F32).collect();

    for axis in 0..3 {
        let k = if axis == 1 { 2 } else { dims[axis] };
        let mut out_dims = dims;
        out_dims[axis] = k;
        let out_len: usize = out_dims.iter().product::<u64>() as usize;
        for descending in [true, false] {
            let (types, emission) = synthetic_topk_emission(
                &dims,
                axis,
                k,
                descending,
                Primitive::Float,
                NumericWidth::F32,
            );
            let validation = MirValidationContext::new(&types);
            let plan =
                kernel_plan_for_function(&emission.function, &emission.signature, &validation)
                    .unwrap()
                    .unwrap();
            let CollectionKernelPlan::Topk(topk_plan) = &plan else {
                panic!("expected Topk plan");
            };
            let elems = BTreeMap::from([
                (0_u32, ScalarType::F32),
                (1_u32, ScalarType::F32),
                (2_u32, ScalarType::U32),
            ]);
            for target in [Target::cranelift(), Target::metal()] {
                let program = lower_kernel(
                    "topk_rank3",
                    &emission,
                    topk_plan,
                    &elems,
                    &target,
                    KernelTier::Default,
                    Determinism::Deterministic,
                )
                .unwrap()
                .unwrap();
                validate(&program, &target).unwrap();
                let mut memory = Memory::new()
                    .with_buffer("b0", Buffer::from_f32(&data))
                    .with_buffer("b1", Buffer::zeroed(ScalarType::F32, out_len))
                    .with_buffer("b2", Buffer::zeroed(ScalarType::U32, out_len));
                run(&program, &mut memory).unwrap();

                let layout = compute_topk_layout(&shape_i64, k as i64, axis as i64).unwrap();
                let expected = select_topk_indices(&layout, descending, |off| keys[off]);
                let expected_vals: Vec<u32> = expected
                    .iter()
                    .map(|&(off, _)| data[off].to_bits())
                    .collect();
                let expected_idxs: Vec<u32> = expected.iter().map(|&(_, idx)| idx).collect();
                let actual_vals: Vec<u32> = memory
                    .buffer("b1")
                    .unwrap()
                    .f32s()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                let actual_idxs = memory.buffer("b2").unwrap().u32s().to_vec();
                assert_eq!(actual_vals, expected_vals, "axis={axis} desc={descending}");
                assert_eq!(actual_idxs, expected_idxs, "axis={axis} desc={descending}");
            }
        }
    }
}

#[test]
fn tensor_topk_kir_runtime_unselected_extent_and_zero_dispatch_skip() {
    // Symbolic outer extent [M, 4], axis 1, k = 2 -> runtime extent("b0", 0)
    let spec = TopkSpec {
        name: "topk_runtime_outer".into(),
        outer: Size::extent("b0", 0),
        width: 4,
        inner: Size::lit(1),
        k: 2,
        runtime_width: None,
        descending: true,
        elem: ScalarType::I64,
        params: vec![
            TopkParam::Input("b0".into(), ScalarType::I64),
            TopkParam::ValuesOut("b1".into(), ScalarType::I64),
            TopkParam::IndicesOut("b2".into()),
            TopkParam::Extent {
                buffer: "b0".into(),
                axis: 0,
            },
        ],
        determinism: Determinism::Deterministic,
    };
    let big = 1_i64 << 55;
    let data = vec![
        big,
        big + 2,
        big + 1,
        i64::MIN, // row 0 -> (big+2@1, big+1@2)
        i64::MAX,
        5,
        5,
        -10, // row 1 -> (MAX@0, 5@1)
    ];
    let target = Target::cranelift();
    let program = build(&spec, &target, KernelTier::Default).unwrap().unwrap();
    validate(&program, &target).unwrap();
    let i64_bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_bytes(ScalarType::I64, i64_bytes))
        .with_buffer("b1", Buffer::zeroed(ScalarType::I64, 4))
        .with_buffer("b2", Buffer::zeroed(ScalarType::U32, 4))
        .with_extent("b0", 0, 2);
    run(&program, &mut memory).unwrap();
    let got_i64s: Vec<i64> = memory
        .buffer("b1")
        .unwrap()
        .bytes()
        .chunks_exact(8)
        .map(|chunk| i64::from_le_bytes(chunk.try_into().unwrap()))
        .collect();
    assert_eq!(got_i64s, vec![big + 2, big + 1, i64::MAX, 5]);
    assert_eq!(memory.buffer("b2").unwrap().u32s(), &[1, 2, 0, 1]);

    // K = 0 and zero unselected extent produce Ok(None) (no selection kernel dispatched)
    let (types, emission_k0) =
        synthetic_topk_emission(&[2, 5], 1, 0, true, Primitive::Float, NumericWidth::F32);
    let validation = MirValidationContext::new(&types);
    let plan_k0 =
        kernel_plan_for_function(&emission_k0.function, &emission_k0.signature, &validation)
            .unwrap()
            .unwrap();
    let CollectionKernelPlan::Topk(topk_k0) = &plan_k0 else {
        panic!("expected Topk plan");
    };
    assert!(topk_k0.is_zero_volume());
    let elems = BTreeMap::from([
        (0_u32, ScalarType::F32),
        (1_u32, ScalarType::F32),
        (2_u32, ScalarType::U32),
    ]);
    assert!(
        lower_kernel(
            "topk_k0",
            &emission_k0,
            topk_k0,
            &elems,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Deterministic,
        )
        .unwrap()
        .is_none(),
        "K = 0 must not emit a selection kernel"
    );

    let (types_zero, emission_zero_outer) =
        synthetic_topk_emission(&[0, 5], 1, 2, true, Primitive::Float, NumericWidth::F32);
    let validation_zero = MirValidationContext::new(&types_zero);
    let plan_zero = kernel_plan_for_function(
        &emission_zero_outer.function,
        &emission_zero_outer.signature,
        &validation_zero,
    )
    .unwrap()
    .unwrap();
    let CollectionKernelPlan::Topk(topk_zero) = &plan_zero else {
        panic!("expected Topk plan");
    };
    assert!(topk_zero.is_zero_volume());
    assert!(
        lower_kernel(
            "topk_zero_outer",
            &emission_zero_outer,
            topk_zero,
            &elems,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Deterministic,
        )
        .unwrap()
        .is_none(),
        "zero unselected extent must not emit a selection kernel"
    );
}

#[test]
fn tensor_topk_kir_rejects_mismatched_output_bindings_and_types() {
    let (_types, mut emission) =
        synthetic_topk_emission(&[4], 0, 2, true, Primitive::Float, NumericWidth::F32);
    let plan = TopkPlan {
        dims: vec![PlanDim::Literal(4)],
        axis: 0,
        selection: radix_mir::abi::recipe_shape::TopkSelection::Fixed(2),
        descending: true,
        indices_only: false,
    };

    // 1. Wrong indices element type (I32 instead of U32)
    let bad_idx_elems = BTreeMap::from([
        (0_u32, ScalarType::F32),
        (1_u32, ScalarType::F32),
        (2_u32, ScalarType::I32),
    ]);
    assert!(matches!(
        lower_kernel(
            "bad_idx",
            &emission,
            &plan,
            &bad_idx_elems,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Deterministic,
        ),
        Err(LowerError::Shape { .. })
    ));

    // 2. Wrong values output element type (F64 instead of F32)
    let bad_val_elems = BTreeMap::from([
        (0_u32, ScalarType::F32),
        (1_u32, ScalarType::F64),
        (2_u32, ScalarType::U32),
    ]);
    assert!(matches!(
        lower_kernel(
            "bad_val",
            &emission,
            &plan,
            &bad_val_elems,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Deterministic,
        ),
        Err(LowerError::Shape { .. })
    ));

    // 3. Colliding output binding numbers
    let good_elems = BTreeMap::from([
        (0_u32, ScalarType::F32),
        (1_u32, ScalarType::F32),
        (2_u32, ScalarType::U32),
    ]);
    emission.signature.extra_outputs[0].binding = 1;
    assert!(matches!(
        lower_kernel(
            "bad_binding",
            &emission,
            &plan,
            &good_elems,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Deterministic,
        ),
        Err(LowerError::Shape { .. })
    ));

    // 4. Missing extra output
    emission.signature.extra_outputs.clear();
    assert!(matches!(
        lower_kernel(
            "missing_extra",
            &emission,
            &plan,
            &good_elems,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Deterministic,
        ),
        Err(LowerError::Shape { .. })
    ));
}

#[test]
fn tensor_topk_max_coordinate_lowering() {
    let target = Target::cranelift();
    let spec = TopkSpec {
        name: "topk_max_coordinate".into(),
        outer: Size::lit(1),
        width: u64::from(u32::MAX) + 1,
        inner: Size::lit(1),
        k: u64::from(u32::MAX) + 1,
        runtime_width: None,
        descending: false,
        elem: ScalarType::I32,
        params: vec![
            TopkParam::Input("b0".into(), ScalarType::I32),
            TopkParam::ValuesOut("b1".into(), ScalarType::I32),
            TopkParam::IndicesOut("b2".into()),
        ],
        determinism: Determinism::Deterministic,
    };
    let program = build(&spec, &target, KernelTier::Default).unwrap().unwrap();
    validate(&program, &target).unwrap();
    // The exclusive-bound loop alone contains MAX too. Compare with the
    // MAX-wide program: the larger one must emit extra candidate and output
    // bodies for coordinate MAX, not merely the same loop with a MAX bound.
    let mut smaller = spec.clone();
    smaller.width -= 1;
    smaller.k -= 1;
    let smaller_program = build(&smaller, &target, KernelTier::Default)
        .unwrap()
        .unwrap();
    fn stores(block: &[radix_kir::ir::Stmt]) -> usize {
        use radix_kir::ir::Stmt;
        block
            .iter()
            .map(|stmt| match stmt {
                Stmt::Store { .. } => 1,
                Stmt::For { body, .. } | Stmt::Loop { body } => stores(body),
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => stores(then_block) + stores(else_block),
                _ => 0,
            })
            .sum()
    }
    let radix_kir::program::StageWork::Kernel(kernel) = &program.stages[0].work else {
        panic!("kernel")
    };
    let radix_kir::program::StageWork::Kernel(smaller_kernel) = &smaller_program.stages[0].work
    else {
        panic!("kernel")
    };
    assert_eq!(stores(&kernel.body), 2 * stores(&smaller_kernel.body));
    let text = format!("{program:?}");
    let smaller_text = format!("{smaller_program:?}");
    assert!(text.matches("4294967295").count() > smaller_text.matches("4294967295").count() + 2);
    let mut empty = spec.clone();
    empty.k = 0;
    assert!(
        build(&empty, &target, KernelTier::Default)
            .unwrap()
            .is_none()
    );
    let mut overflow = spec;
    overflow.width += 1;
    assert!(build(&overflow, &target, KernelTier::Default).is_err());
}

#[test]
fn tensor_argsort_runtime_width_kir_oracle() {
    let target = Target::cranelift();
    for descending in [false, true] {
        let spec = TopkSpec {
            name: "full_axis_runtime".into(),
            outer: Size::lit(1),
            width: 0,
            inner: Size::lit(1),
            k: 0,
            runtime_width: Some(Size::extent("b0", 0)),
            descending,
            elem: ScalarType::F32,
            params: vec![
                TopkParam::Input("b0".into(), ScalarType::F32),
                TopkParam::ValuesOut("b1".into(), ScalarType::F32),
                TopkParam::IndicesOut("b2".into()),
                TopkParam::Extent {
                    buffer: "b0".into(),
                    axis: 0,
                },
            ],
            determinism: Determinism::Deterministic,
        };
        let program = build(&spec, &target, KernelTier::Default).unwrap().unwrap();
        validate(&program, &target).unwrap();
        let data = [f32::NAN, 2.0, -0.0, 2.0, 0.0];
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&data))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, data.len()))
            .with_buffer("b2", Buffer::zeroed(ScalarType::U32, data.len()))
            .with_extent("b0", 0, data.len() as u64);
        run(&program, &mut memory).unwrap();
        let expected: &[u32] = if descending {
            &[1, 3, 2, 4, 0]
        } else {
            &[2, 4, 1, 3, 0]
        };
        assert_eq!(memory.buffer("b2").unwrap().u32s(), expected);
    }
}

#[test]
fn subgroup_parallel_topk_256_k8_validates_and_matches_reference() {
    let spec = TopkSpec {
        name: "moe_topk256".into(),
        outer: Size::lit(2),
        width: 256,
        inner: Size::lit(1),
        k: 8,
        runtime_width: None,
        descending: true,
        elem: ScalarType::F32,
        params: vec![
            TopkParam::Input("b0".into(), ScalarType::F32),
            TopkParam::ValuesOut("b1".into(), ScalarType::F32),
            TopkParam::IndicesOut("b2".into()),
        ],
        determinism: Determinism::Bounded,
    };
    let mut data = Vec::with_capacity(512);
    for slice in 0..2usize {
        for i in 0..256usize {
            let v = match (slice, i) {
                (0, 7) | (0, 199) => 9.5f32, // exact tie across different lanes
                (0, 13) => f32::NAN,
                (0, 42) => f32::NEG_INFINITY,
                (1, 0) => -0.0f32,
                (1, 64) => 0.0f32,
                (1, 255) => f32::INFINITY,
                _ => ((i as i32 * 37 + slice as i32 * 19) % 251 - 125) as f32 * 0.05,
            };
            data.push(v);
        }
    }
    let layout = compute_topk_layout(&[2, 256], 8, 1).unwrap();
    let expected = select_topk_indices(&layout, true, |off| TopkKey::F32(data[off]));
    let expected_vals: Vec<u32> = expected
        .iter()
        .map(|&(off, _)| data[off].to_bits())
        .collect();
    let expected_indices: Vec<u32> = expected.iter().map(|&(_, idx)| idx).collect();

    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let program = build(&spec, &target, KernelTier::Default).unwrap().unwrap();
        validate(&program, &target).unwrap_or_else(|e| panic!("{}: {e:?}", target.id));
        assert_eq!(
            program.stages[0].launch.workgroup[0].literal().unwrap(),
            Some(u64::from(target.subgroup_width)),
            "{}: expected subgroup-parallel topk launch",
            target.id
        );
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&data))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 16))
            .with_buffer("b2", Buffer::zeroed(ScalarType::U32, 16));
        run(&program, &mut memory).unwrap_or_else(|e| panic!("oracle {}: {e}", target.id));
        assert_eq!(
            memory.buffer("b2").unwrap().u32s(),
            expected_indices.as_slice(),
            "{}: subgroup topk indices mismatch",
            target.id
        );
        let got_vals: Vec<u32> = memory
            .buffer("b1")
            .unwrap()
            .f32s()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(
            got_vals, expected_vals,
            "{}: subgroup topk value bits mismatch",
            target.id
        );
    }
}

#[test]
fn subgroup_parallel_topk_rank3_non_divisible_width_matches_reference() {
    let outer = 2usize;
    let width = 250usize;
    let inner = 3usize;
    let k = 8usize;
    let out_len = outer * k * inner;

    for descending in [true, false] {
        let extreme_tie = if descending { 10.0f32 } else { -10.0f32 };
        let sign = if descending { 1.0f32 } else { -1.0f32 };
        let mut data = vec![0.0f32; outer * width * inner];
        for o in 0..outer {
            for i in 0..width {
                for inn in 0..inner {
                    let base = ((i as i32 * 37 + o as i32 * 19 + inn as i32 * 53) % 241 - 120)
                        as f32
                        * 0.05;
                    let v = match (o, inn, i) {
                        // Tail tie and tail NaN in the final partial iteration.
                        (0, 0, 247 | 248) => extreme_tie,
                        (0, 0, 249) => f32::NAN,
                        // Cross-iteration tie between an early lane and the tail, plus tail NaN.
                        (0, 1, 5 | 248) => extreme_tie,
                        (0, 1, 247) => f32::NAN,
                        // Infinities and NaN in the tail.
                        (0, 2, 246) => f32::NAN,
                        (0, 2, 248) => f32::INFINITY,
                        (0, 2, 249) => f32::NEG_INFINITY,
                        // Signed-zero tie in the tail; all other entries strictly worse than 0.0
                        // so any leaked zero_val from inactive tail lanes also fails.
                        (1, 0, 247) => -0.0f32,
                        (1, 0, 248) => 0.0f32,
                        (1, 0, 249) => f32::NAN,
                        (1, 0, _) => -sign * (i as f32 + 1.0) * 0.01,
                        // Winning tie straddling a tail NaN.
                        (1, 1, 244 | 249) => extreme_tie,
                        (1, 1, 245) => f32::NAN,
                        // All-NaN slice: catches any leaked zero_val and verifies NaN tie order.
                        (1, 2, _) => f32::NAN,
                        _ => base,
                    };
                    data[(o * width + i) * inner + inn] = v;
                }
            }
        }

        let spec = TopkSpec {
            name: "rank3_topk250".into(),
            outer: Size::lit(outer as u64),
            width: width as u64,
            inner: Size::lit(inner as u64),
            k: k as u64,
            runtime_width: None,
            descending,
            elem: ScalarType::F32,
            params: vec![
                TopkParam::Input("b0".into(), ScalarType::F32),
                TopkParam::ValuesOut("b1".into(), ScalarType::F32),
                TopkParam::IndicesOut("b2".into()),
            ],
            determinism: Determinism::Bounded,
        };
        let layout =
            compute_topk_layout(&[outer as i64, width as i64, inner as i64], k as i64, 1).unwrap();
        let expected = select_topk_indices(&layout, descending, |off| TopkKey::F32(data[off]));
        let expected_vals: Vec<u32> = expected
            .iter()
            .map(|&(off, _)| data[off].to_bits())
            .collect();
        let expected_indices: Vec<u32> = expected.iter().map(|&(_, idx)| idx).collect();

        for target in [
            Target::metal(),
            Target::nvptx_sm80(),
            Target::amdgcn_gfx942(),
        ] {
            assert_ne!(
                width % target.subgroup_width as usize,
                0,
                "{}: width must not be divisible by subgroup_width",
                target.id
            );
            let program = build(&spec, &target, KernelTier::Default).unwrap().unwrap();
            validate(&program, &target).unwrap_or_else(|e| panic!("{}: {e:?}", target.id));
            assert_eq!(
                program.stages[0].launch.workgroup[0].literal().unwrap(),
                Some(u64::from(target.subgroup_width)),
                "{}: expected subgroup-parallel topk launch",
                target.id
            );
            let mut memory = Memory::new()
                .with_buffer("b0", Buffer::from_f32(&data))
                .with_buffer("b1", Buffer::zeroed(ScalarType::F32, out_len))
                .with_buffer("b2", Buffer::zeroed(ScalarType::U32, out_len));
            run(&program, &mut memory)
                .unwrap_or_else(|e| panic!("oracle {} descending={descending}: {e}", target.id));
            assert_eq!(
                memory.buffer("b2").unwrap().u32s(),
                expected_indices.as_slice(),
                "{} descending={descending}: subgroup topk indices mismatch",
                target.id
            );
            let got_vals: Vec<u32> = memory
                .buffer("b1")
                .unwrap()
                .f32s()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(
                got_vals, expected_vals,
                "{} descending={descending}: subgroup topk value bits mismatch",
                target.id
            );
        }
    }
}
