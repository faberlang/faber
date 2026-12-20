//! Fused shaped-comparison KIR lowering and oracle verification tests.
//!
//! Proves that `MirIntrinsic::ShapedCompare` lowers to a single-stage KIR
//! `FoldOp::All` program with zero `Program.scratch` and no boolean mask buffer
//! in its bindings, refuses non-CPU targets in Part 1, and agrees with both
//! `radix_kir_oracle` and `radix_types::shaped_compare::shaped_compare_all` across
//! all four predicates, strict equality edges, NaN, empty shapes, both scalar
//! broadcast directions, integer/float element types, and runtime extents.

use crate::LowerError;
use crate::shaped_compare::{ShapedCompareSpec, build, lower_mir_function};
use radix_kir::fold::{FoldOp, FoldScope};
use radix_kir::param::{Access, Param};
use radix_kir::types::ElemType;
use radix_kir::{Determinism, KernelTier, ScalarType, Size, Stmt, Target, validate};
use radix_kir_oracle::{Buffer, Memory, Value, run};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId,
    MirOperand, MirParam, MirParamMode, MirPlace, MirProgram, MirRuntimeCall, MirShapedCompare,
    MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext,
};
use radix_types::shaped_compare::{
    ShapedCompareBroadcast, ShapedCompareOp, ShapedFamily, ShapedOperand, shaped_compare_all,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

const ALL_OPS: [ShapedCompareOp; 4] = [
    ShapedCompareOp::Below,
    ShapedCompareOp::BelowEq,
    ShapedCompareOp::Above,
    ShapedCompareOp::AboveEq,
];

fn assert_no_mask_buffer_with_scope(program: &radix_kir::Program, expected_scope: FoldScope) {
    assert!(
        program.scratch.is_empty(),
        "fused shaped compare must allocate zero scratch buffers, found: {:?}",
        program.scratch
    );
    assert_eq!(program.stages.len(), 1);
    let kernel = program.stages[0].kernel().expect("stage has kernel");
    let bool_buffers: Vec<_> = kernel
        .params
        .iter()
        .filter(|param| {
            matches!(
                param,
                Param::Buffer {
                    elem: ElemType::Value(radix_kir::Type::Scalar(ScalarType::Bool)),
                    ..
                }
            )
        })
        .collect();
    assert_eq!(
        bool_buffers.len(),
        1,
        "only the single scalar output buffer may have Bool type; no boolean mask buffer allowed"
    );
    assert!(matches!(
        bool_buffers[0],
        Param::Buffer {
            access: Access::Write,
            ..
        }
    ));
    assert!(
        kernel.body.iter().any(|stmt| matches!(
            stmt,
            Stmt::Fold(fold)
                if fold.op == FoldOp::All
                    && fold.ty == ScalarType::Bool
                    && fold.scope == expected_scope
        )),
        "expected a {expected_scope:?} FoldOp::All over ScalarType::Bool"
    );
}

fn assert_no_mask_buffer(program: &radix_kir::Program) {
    assert_no_mask_buffer_with_scope(program, FoldScope::Serial);
}

fn run_oracle_bool(program: &radix_kir::Program, mut memory: Memory) -> bool {
    let _execution = run(program, &mut memory).expect("oracle execution succeeds");
    assert_eq!(memory.buffers["out"].bytes().len(), 1);
    memory.buffers["out"].bytes()[0] != 0
}

fn build_mir_compare_fn(
    types: &mut TypeTable,
    interner: &mut Interner,
    op: ShapedCompareOp,
    broadcast: ShapedCompareBroadcast,
    elem_ty: radix_types::TypeId,
    dims: &[u64],
) -> MirProgram {
    let axes = dims
        .iter()
        .map(|d| types.intern_index(IndexExpr::Literal(*d)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(axes));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(elem_ty, shape));
    let scalar_ty = MirType::semantic(elem_ty);
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));

    let (left_ty, right_ty) = match broadcast {
        ShapedCompareBroadcast::Shapes => (tensor_ty, tensor_ty),
        ShapedCompareBroadcast::ShapeScalar => (tensor_ty, scalar_ty),
        ShapedCompareBroadcast::ScalarShape => (scalar_ty, tensor_ty),
    };
    let span = Span::default();
    let fn_name = interner.intern("compare_fn");
    let left_name = interner.intern("left");
    let right_name = interner.intern("right");

    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: Some(fn_name),
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: Some(left_name),
                ty: left_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: Some(right_name),
                ty: right_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: Some(left_name),
                ty: left_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: Some(right_name),
                ty: right_ty,
                mutable: false,
                span,
            },
        ],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: bool_ty,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                span,
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ShapedCompare(MirShapedCompare {
                            op,
                            family: ShapedFamily::Tensor,
                            broadcast,
                            element: scalar_ty,
                            shape,
                        }),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        ],
                        return_ty: bool_ty,
                    },
                },
            }],
            terminator: MirTerminator {
                span,
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
            },
            span,
        }],
        return_ty: bool_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    MirProgram {
        functions: vec![function],
        ..MirProgram::default()
    }
}

#[test]
fn shaped_compare_mir_to_kir_validates_and_allocates_no_mask() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    for op in ALL_OPS {
        for broadcast in [
            ShapedCompareBroadcast::Shapes,
            ShapedCompareBroadcast::ShapeScalar,
            ShapedCompareBroadcast::ScalarShape,
        ] {
            let program_mir =
                build_mir_compare_fn(&mut types, &mut interner, op, broadcast, f32_ty, &[2, 3]);
            let mut ctx = MirValidationContext::new(&types);
            ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
            let validated = radix_mir::ValidatedMir::new(program_mir, ctx).expect("MIR validates");
            let kir = lower_mir_function(
                &validated,
                MirFunctionId(0),
                &Target::cranelift(),
                KernelTier::Default,
                Determinism::Bounded,
            )
            .expect("MIR lowers to KIR");
            validate(&kir, &Target::cranelift()).expect("KIR validates");
            assert_no_mask_buffer(&kir);
        }
    }
}

#[test]
fn shaped_compare_refuses_unsupported_gpu_targets_and_metal_f64() {
    let spec = ShapedCompareSpec {
        name: "gpu_refusal".to_owned(),
        op: ShapedCompareOp::Below,
        broadcast: ShapedCompareBroadcast::Shapes,
        elem: ScalarType::F32,
        count: Size::lit(4),
        left: "left".to_owned(),
        right: "right".to_owned(),
        output: "out".to_owned(),
        extents: Vec::new(),
        determinism: Determinism::Bounded,
    };
    for target in [Target::amdgcn_gfx942(), Target::wgsl()] {
        assert!(matches!(
            build(&spec, &target, KernelTier::Default),
            Err(LowerError::NotYet { .. })
        ));
    }

    let f64_spec = ShapedCompareSpec {
        elem: ScalarType::F64,
        ..spec
    };
    assert!(matches!(
        build(&f64_spec, &Target::metal(), KernelTier::Default),
        Err(LowerError::NotYet { .. })
    ));
    let cuda_f64 =
        build(&f64_spec, &Target::nvptx_sm80(), KernelTier::Default).expect("CUDA supports f64");
    validate(&cuda_f64, &Target::nvptx_sm80()).expect("CUDA f64 KIR validates");
    assert_no_mask_buffer_with_scope(&cuda_f64, FoldScope::Subgroup);
}

#[test]
fn shaped_compare_metal_and_cuda_lower_validate_and_match_oracle() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let u32_alias = types.intern(radix_types::Type::Alias(radix_types::DefId(1), u32_ty));

    for target in [Target::metal(), Target::nvptx_sm80()] {
        for op in ALL_OPS {
            for broadcast in [
                ShapedCompareBroadcast::Shapes,
                ShapedCompareBroadcast::ShapeScalar,
                ShapedCompareBroadcast::ScalarShape,
            ] {
                // Small static shape (<= subgroup_width) -> Subgroup fold.
                let mir_small =
                    build_mir_compare_fn(&mut types, &mut interner, op, broadcast, f32_ty, &[3]);
                let kir_small = {
                    let mut ctx = MirValidationContext::new(&types);
                    ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
                    let validated =
                        radix_mir::ValidatedMir::new(mir_small, ctx).expect("MIR validates");
                    lower_mir_function(
                        &validated,
                        MirFunctionId(0),
                        &target,
                        KernelTier::Default,
                        Determinism::Bounded,
                    )
                    .expect("MIR lowers for GPU")
                };
                validate(&kir_small, &target).expect("small GPU KIR validates");
                assert_no_mask_buffer_with_scope(&kir_small, FoldScope::Subgroup);
                // Broadcast scalar must be hoisted into a Stmt::Let before the fold.
                if broadcast != ShapedCompareBroadcast::Shapes {
                    let body = &kir_small.stages[0].kernel().expect("kernel").body;
                    assert!(
                        matches!(
                            body.first(),
                            Some(Stmt::Let {
                                value: radix_kir::Expr::ScalarOf(_),
                                ..
                            })
                        ),
                        "expected hoisted scalar register binding before fold: {body:?}"
                    );
                }

                // Oracle check on strict edge, NaN, and normal values.
                let values = [1.0f32, 2.0, 3.0];
                let other = [2.0f32, 2.0, 4.0];
                let mem = match broadcast {
                    ShapedCompareBroadcast::Shapes => Memory::new()
                        .with_buffer("left", Buffer::from_f32(&values))
                        .with_buffer("right", Buffer::from_f32(&other))
                        .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 1)),
                    ShapedCompareBroadcast::ShapeScalar => Memory::new()
                        .with_buffer("left", Buffer::from_f32(&values))
                        .with_scalar("right", Value::F32(3.0))
                        .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 1)),
                    ShapedCompareBroadcast::ScalarShape => Memory::new()
                        .with_scalar("left", Value::F32(0.0))
                        .with_buffer("right", Buffer::from_f32(&values))
                        .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 1)),
                };
                let got = run_oracle_bool(&kir_small, mem);
                let want = match broadcast {
                    ShapedCompareBroadcast::Shapes => shaped_compare_all(
                        op,
                        ShapedOperand::Shaped {
                            family: ShapedFamily::Tensor,
                            shape: &[3],
                            values: &values,
                        },
                        ShapedOperand::Shaped {
                            family: ShapedFamily::Tensor,
                            shape: &[3],
                            values: &other,
                        },
                    )
                    .expect("ref"),
                    ShapedCompareBroadcast::ShapeScalar => shaped_compare_all(
                        op,
                        ShapedOperand::Shaped {
                            family: ShapedFamily::Tensor,
                            shape: &[3],
                            values: &values,
                        },
                        ShapedOperand::Scalar(&3.0f32),
                    )
                    .expect("ref"),
                    ShapedCompareBroadcast::ScalarShape => shaped_compare_all(
                        op,
                        ShapedOperand::Scalar(&0.0f32),
                        ShapedOperand::Shaped {
                            family: ShapedFamily::Tensor,
                            shape: &[3],
                            values: &values,
                        },
                    )
                    .expect("ref"),
                };
                assert_eq!(
                    got, want,
                    "target={} op={op:?} broadcast={broadcast:?}",
                    target.id
                );

                // NaN must always return false on GPU kernels too.
                let nan_values = [1.0f32, f32::NAN, 3.0];
                let nan_mem = match broadcast {
                    ShapedCompareBroadcast::Shapes => Memory::new()
                        .with_buffer("left", Buffer::from_f32(&nan_values))
                        .with_buffer("right", Buffer::from_f32(&other))
                        .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 1)),
                    ShapedCompareBroadcast::ShapeScalar => Memory::new()
                        .with_buffer("left", Buffer::from_f32(&nan_values))
                        .with_scalar("right", Value::F32(3.0))
                        .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 1)),
                    ShapedCompareBroadcast::ScalarShape => Memory::new()
                        .with_scalar("left", Value::F32(f32::NAN))
                        .with_buffer("right", Buffer::from_f32(&values))
                        .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 1)),
                };
                assert!(
                    !run_oracle_bool(&kir_small, nan_mem),
                    "NaN must yield false for target={} op={op:?} broadcast={broadcast:?}",
                    target.id
                );
            }

            // Empty shape -> vacuous true.
            let mir_empty = build_mir_compare_fn(
                &mut types,
                &mut interner,
                op,
                ShapedCompareBroadcast::Shapes,
                f32_ty,
                &[2, 0],
            );
            let kir_empty = {
                let mut ctx = MirValidationContext::new(&types);
                ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
                let validated =
                    radix_mir::ValidatedMir::new(mir_empty, ctx).expect("MIR validates");
                lower_mir_function(
                    &validated,
                    MirFunctionId(0),
                    &target,
                    KernelTier::Default,
                    Determinism::Deterministic,
                )
                .expect("empty GPU KIR lowers")
            };
            validate(&kir_empty, &target).expect("empty GPU KIR validates");
            assert_no_mask_buffer_with_scope(&kir_empty, FoldScope::Subgroup);
            let empty_mem = Memory::new()
                .with_buffer("left", Buffer::from_f32(&[]))
                .with_buffer("right", Buffer::from_f32(&[]))
                .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 1));
            assert!(
                run_oracle_bool(&kir_empty, empty_mem),
                "empty reduction must be vacuously true"
            );
        }

        // Large static shape (> 32) with alias-wrapped unsigned element -> Workgroup fold.
        let mir_large = build_mir_compare_fn(
            &mut types,
            &mut interner,
            ShapedCompareOp::Above,
            ShapedCompareBroadcast::ShapeScalar,
            u32_alias,
            &[300],
        );
        let kir_large = {
            let mut ctx = MirValidationContext::new(&types);
            ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
            let validated = radix_mir::ValidatedMir::new(mir_large, ctx).expect("MIR validates");
            lower_mir_function(
                &validated,
                MirFunctionId(0),
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .expect("large alias GPU KIR lowers")
        };
        validate(&kir_large, &target).expect("large GPU KIR validates");
        assert_no_mask_buffer_with_scope(&kir_large, FoldScope::Workgroup);
        let high_u32: Vec<u32> = (0..300u32).map(|i| u32::MAX - 300 + i).collect();
        let bytes: Vec<u8> = high_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mem_large = Memory::new()
            .with_buffer("left", Buffer::from_bytes(ScalarType::U32, bytes))
            .with_scalar("right", Value::Int(i128::from(10u32)))
            .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 1));
        assert!(run_oracle_bool(&kir_large, mem_large));
    }
}

#[test]
fn shaped_compare_f32_all_strict_nan_empty_and_both_broadcasts_match_reference() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let cases: &[(&[f32], &[f32], &[u64])] = &[
        (&[1.0, 2.0, 3.0], &[2.0, 3.0, 4.0], &[3]),
        (&[1.0, 2.0, 3.0], &[2.0, 2.0, 4.0], &[3]),
        (&[2.0, 2.0, 2.0], &[2.0, 2.0, 2.0], &[3]),
        (&[4.0, 3.0, 2.0], &[3.0, 2.0, 1.0], &[3]),
        (&[1.0, f32::NAN, 3.0], &[2.0, 3.0, 4.0], &[3]),
        (&[1.0, 2.0, 3.0], &[2.0, 3.0, f32::NAN], &[3]),
        (&[], &[], &[0]),
        (&[], &[], &[2, 0]),
    ];

    for op in ALL_OPS {
        for &(left, right, dims) in cases {
            let mir = build_mir_compare_fn(
                &mut types,
                &mut interner,
                op,
                ShapedCompareBroadcast::Shapes,
                f32_ty,
                dims,
            );
            let mut ctx = MirValidationContext::new(&types);
            ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
            let validated = radix_mir::ValidatedMir::new(mir, ctx).expect("MIR validates");
            let kir = lower_mir_function(
                &validated,
                MirFunctionId(0),
                &Target::cranelift(),
                KernelTier::Default,
                Determinism::Bounded,
            )
            .expect("KIR");
            assert_no_mask_buffer(&kir);
            let mem = Memory::new()
                .with_buffer("left", Buffer::from_f32(left))
                .with_buffer("right", Buffer::from_f32(right))
                .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 1));
            let got = run_oracle_bool(&kir, mem);
            let shape_usize: Vec<usize> = dims.iter().map(|d| *d as usize).collect();
            let want = shaped_compare_all(
                op,
                ShapedOperand::Shaped {
                    family: ShapedFamily::Tensor,
                    shape: &shape_usize,
                    values: left,
                },
                ShapedOperand::Shaped {
                    family: ShapedFamily::Tensor,
                    shape: &shape_usize,
                    values: right,
                },
            )
            .expect("reference");
            assert_eq!(got, want, "Shapes op={op:?} left={left:?} right={right:?}");
        }

        // Both broadcast directions including strict edges, NaN scalar, NaN element, and empty shape.
        for &(values, dims) in &[
            (&[1.0f32, 2.0, 3.0][..], &[3u64][..]),
            (&[2.0f32, 2.0, 2.0][..], &[3u64][..]),
            (&[1.0f32, f32::NAN, 3.0][..], &[3u64][..]),
            (&[][..], &[0u64][..]),
        ] {
            let shape_usize: Vec<usize> = dims.iter().map(|d| *d as usize).collect();
            for scalar in [0.0f32, 1.0, 2.0, 3.0, 4.0, f32::NAN] {
                // ShapeScalar: values op scalar
                let mir_ss = build_mir_compare_fn(
                    &mut types,
                    &mut interner,
                    op,
                    ShapedCompareBroadcast::ShapeScalar,
                    f32_ty,
                    dims,
                );
                let kir_ss = {
                    let mut ctx = MirValidationContext::new(&types);
                    ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
                    let validated =
                        radix_mir::ValidatedMir::new(mir_ss, ctx).expect("MIR validates");
                    lower_mir_function(
                        &validated,
                        MirFunctionId(0),
                        &Target::cranelift(),
                        KernelTier::Default,
                        Determinism::Bounded,
                    )
                    .expect("KIR ShapeScalar")
                };
                assert_no_mask_buffer(&kir_ss);
                let mem_ss = Memory::new()
                    .with_buffer("left", Buffer::from_f32(values))
                    .with_scalar("right", Value::F32(scalar))
                    .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 1));
                let got_ss = run_oracle_bool(&kir_ss, mem_ss);
                let want_ss = shaped_compare_all(
                    op,
                    ShapedOperand::Shaped {
                        family: ShapedFamily::Tensor,
                        shape: &shape_usize,
                        values,
                    },
                    ShapedOperand::Scalar(&scalar),
                )
                .expect("ref ShapeScalar");
                assert_eq!(
                    got_ss, want_ss,
                    "ShapeScalar op={op:?} values={values:?} scalar={scalar}"
                );

                // ScalarShape: scalar op values
                let mir_sc = build_mir_compare_fn(
                    &mut types,
                    &mut interner,
                    op,
                    ShapedCompareBroadcast::ScalarShape,
                    f32_ty,
                    dims,
                );
                let kir_sc = {
                    let mut ctx = MirValidationContext::new(&types);
                    ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
                    let validated =
                        radix_mir::ValidatedMir::new(mir_sc, ctx).expect("MIR validates");
                    lower_mir_function(
                        &validated,
                        MirFunctionId(0),
                        &Target::cranelift(),
                        KernelTier::Default,
                        Determinism::Bounded,
                    )
                    .expect("KIR ScalarShape")
                };
                assert_no_mask_buffer(&kir_sc);
                let mem_sc = Memory::new()
                    .with_scalar("left", Value::F32(scalar))
                    .with_buffer("right", Buffer::from_f32(values))
                    .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 1));
                let got_sc = run_oracle_bool(&kir_sc, mem_sc);
                let want_sc = shaped_compare_all(
                    op,
                    ShapedOperand::Scalar(&scalar),
                    ShapedOperand::Shaped {
                        family: ShapedFamily::Tensor,
                        shape: &shape_usize,
                        values,
                    },
                )
                .expect("ref ScalarShape");
                assert_eq!(
                    got_sc, want_sc,
                    "ScalarShape op={op:?} scalar={scalar} values={values:?}"
                );
            }
        }
    }
}

#[test]
fn shaped_compare_signed_and_unsigned_integers_and_runtime_extents() {
    // Signed i32 with negative numbers and strict edge
    let spec_i32 = ShapedCompareSpec {
        name: "i32_runtime".to_owned(),
        op: ShapedCompareOp::Below,
        broadcast: ShapedCompareBroadcast::Shapes,
        elem: ScalarType::I32,
        count: Size::Mul(
            Box::new(Size::extent("left", 0)),
            Box::new(Size::extent("left", 1)),
        ),
        left: "left".to_owned(),
        right: "right".to_owned(),
        output: "out".to_owned(),
        extents: vec![("left".to_owned(), 0), ("left".to_owned(), 1)],
        determinism: Determinism::Bounded,
    };
    let kir_i32 = build(&spec_i32, &Target::cranelift(), KernelTier::Default).expect("KIR i32");
    validate(&kir_i32, &Target::cranelift()).expect("valid KIR i32");
    assert_no_mask_buffer(&kir_i32);

    let mem_pass = Memory::new()
        .with_buffer("left", Buffer::from_i32(&[-10, -5, 0, 7]))
        .with_buffer("right", Buffer::from_i32(&[-9, -4, 1, 8]))
        .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 1))
        .with_extent("left", 0, 2)
        .with_extent("left", 1, 2);
    assert!(run_oracle_bool(&kir_i32, mem_pass));

    let mem_empty = Memory::new()
        .with_buffer("left", Buffer::from_i32(&[]))
        .with_buffer("right", Buffer::from_i32(&[]))
        .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 1))
        .with_extent("left", 0, 2)
        .with_extent("left", 1, 0);
    assert!(run_oracle_bool(&kir_i32, mem_empty));

    // Unsigned u64 with high bit set (> i64::MAX)
    let spec_u64 = ShapedCompareSpec {
        name: "u64_above".to_owned(),
        op: ShapedCompareOp::Above,
        broadcast: ShapedCompareBroadcast::ShapeScalar,
        elem: ScalarType::U64,
        count: Size::lit(2),
        left: "left".to_owned(),
        right: "right".to_owned(),
        output: "out".to_owned(),
        extents: Vec::new(),
        determinism: Determinism::Bounded,
    };
    let kir_u64 = build(&spec_u64, &Target::cranelift(), KernelTier::Default).expect("KIR u64");
    validate(&kir_u64, &Target::cranelift()).expect("valid KIR u64");
    assert_no_mask_buffer(&kir_u64);
    let high_a = u64::MAX - 1;
    let high_b = u64::MAX;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&high_a.to_le_bytes());
    bytes.extend_from_slice(&high_b.to_le_bytes());
    let mem_u64 = Memory::new()
        .with_buffer("left", Buffer::from_bytes(ScalarType::U64, bytes))
        .with_scalar("right", Value::Int(i128::from(1u64)))
        .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 1));
    assert!(run_oracle_bool(&kir_u64, mem_u64));
}
