//! Native CPU execution tests for `MirIntrinsic::ShapedCompare` through both
//! `KernelLowerer` (`compile_lane_kernel`) and host `FunctionLower` (`lower_program`).

use crate::abi as host_abi;
use crate::kernel::*;
use crate::lower::{ProgramInput, StructMeta, lower_program};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirFunction, MirFunctionId, MirInterner, MirIntrinsic, MirLocal,
    MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirProgram, MirRuntimeCall,
    MirShapedCompare, MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, ValidatedMir, validate_program,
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

fn compile_compare_kernel(
    op: ShapedCompareOp,
    broadcast: ShapedCompareBroadcast,
    elem_ty_kind: CellCodec,
) -> LaneKernelJit {
    compile_compare_kernel_with_elem(op, broadcast, elem_ty_kind, |types| match elem_ty_kind {
        CellCodec::F32 => types.sized_numeric(Primitive::Float, NumericWidth::F32),
        CellCodec::F64 => types.sized_numeric(Primitive::Float, NumericWidth::F64),
        CellCodec::I64 => types.sized_numeric(Primitive::Int, NumericWidth::I64),
        CellCodec::U64 => types.sized_numeric(Primitive::Int, NumericWidth::U64),
        other => panic!("unexpected test codec {other:?}"),
    })
}

fn compile_compare_kernel_with_elem(
    op: ShapedCompareOp,
    broadcast: ShapedCompareBroadcast,
    elem_ty_kind: CellCodec,
    make_elem_id: impl FnOnce(&mut TypeTable) -> radix_types::TypeId,
) -> LaneKernelJit {
    let span = Span::default();
    let mut types = TypeTable::new();
    let elem_id = make_elem_id(&mut types);
    let elem_ty = MirType::semantic(elem_id);
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let n_dim = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![n_dim]));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(elem_id, shape));

    let (left_ty, right_ty) = match broadcast {
        ShapedCompareBroadcast::Shapes => (tensor_ty, tensor_ty),
        ShapedCompareBroadcast::ShapeScalar => (tensor_ty, elem_ty),
        ShapedCompareBroadcast::ScalarShape => (elem_ty, tensor_ty),
    };

    let param = |id: u32, ty: MirType| MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span,
    };
    let local_decl = |id: u32, ty: MirType| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span,
    };

    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, left_ty), param(1, right_ty)],
        locals: vec![local_decl(0, left_ty), local_decl(1, right_ty)],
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
                            element: elem_ty,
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

    let program = MirProgram {
        functions: vec![function],
        ..MirProgram::default()
    };
    let interner = Interner::new();
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(program, ctx).expect("MIR validates");

    // Layout:
    // - Shapes:      [Tensor(left, ext=3), Tensor(right, ext=4), Output(Bool), Scalar(ext_l), Scalar(ext_r)]
    // - ShapeScalar: [Tensor(left, ext=3), Scalar(right), Output(Bool), Scalar(ext_l)]
    // - ScalarShape: [Scalar(left), Tensor(right, ext=3), Output(Bool), Scalar(ext_r)]
    let (bindings, params) = match broadcast {
        ShapedCompareBroadcast::Shapes => (
            vec![
                BindingFact::Tensor {
                    codec: elem_ty_kind,
                    extent_args: vec![3],
                },
                BindingFact::Tensor {
                    codec: elem_ty_kind,
                    extent_args: vec![4],
                },
                BindingFact::Output {
                    codec: CellCodec::Bool,
                },
                BindingFact::Scalar {
                    codec: CellCodec::U32,
                },
                BindingFact::Scalar {
                    codec: CellCodec::U32,
                },
            ],
            vec![
                ParamSeed::Tensor {
                    local: MirLocalId(0),
                    binding: 0,
                },
                ParamSeed::Tensor {
                    local: MirLocalId(1),
                    binding: 1,
                },
            ],
        ),
        ShapedCompareBroadcast::ShapeScalar => (
            vec![
                BindingFact::Tensor {
                    codec: elem_ty_kind,
                    extent_args: vec![3],
                },
                BindingFact::Scalar {
                    codec: elem_ty_kind,
                },
                BindingFact::Output {
                    codec: CellCodec::Bool,
                },
                BindingFact::Scalar {
                    codec: CellCodec::U32,
                },
            ],
            vec![
                ParamSeed::Tensor {
                    local: MirLocalId(0),
                    binding: 0,
                },
                ParamSeed::Scalar {
                    local: MirLocalId(1),
                    binding: 1,
                },
            ],
        ),
        ShapedCompareBroadcast::ScalarShape => (
            vec![
                BindingFact::Scalar {
                    codec: elem_ty_kind,
                },
                BindingFact::Tensor {
                    codec: elem_ty_kind,
                    extent_args: vec![3],
                },
                BindingFact::Output {
                    codec: CellCodec::Bool,
                },
                BindingFact::Scalar {
                    codec: CellCodec::U32,
                },
            ],
            vec![
                ParamSeed::Scalar {
                    local: MirLocalId(0),
                    binding: 0,
                },
                ParamSeed::Tensor {
                    local: MirLocalId(1),
                    binding: 1,
                },
            ],
        ),
    };

    let request = LaneKernelRequest {
        validated: &validated,
        types: &types,
        interner: &interner,
        function: MirFunctionId(0),
        params,
        bindings,
        recoverable: Vec::new(),
        checked_slots: Vec::new(),
    };

    compile_lane_kernel(&request).expect("shaped compare kernel compiles on CPU")
}

fn run_shapes<T>(kernel: &LaneKernelJit, left: &[T], right: &[T]) -> bool {
    let read = |ptr, len| abi::PackedArgRepr {
        read: ptr,
        scratch: std::ptr::null_mut(),
        len,
        element: 0,
    };
    let ext_l = u32::try_from(left.len()).expect("small slice");
    let ext_r = u32::try_from(right.len()).expect("small slice");
    let mut out: [u32; 1] = [0xDEAD_BEEF];
    let mut args = [
        read(left.as_ptr().cast(), std::mem::size_of_val(left)),
        read(right.as_ptr().cast(), std::mem::size_of_val(right)),
        abi::PackedArgRepr {
            read: out.as_ptr().cast(),
            scratch: out.as_mut_ptr().cast(),
            len: 4,
            element: 4,
        },
        read(std::ptr::from_ref(&ext_l).cast(), 4),
        read(std::ptr::from_ref(&ext_r).cast(), 4),
    ];
    let mut status = [99_u32; 3];
    // SAFETY: all descriptors and backing buffers outlive the call; output is disjoint.
    unsafe {
        (kernel.entry())(0, 1, args.as_mut_ptr(), args.len(), status.as_mut_ptr());
    }
    assert_eq!(status[0], abi::STATUS_OK, "status={status:?}");
    (out[0] & 0xFF) != 0
}

fn run_shape_scalar<T>(kernel: &LaneKernelJit, left: &[T], scalar: &T) -> bool {
    let read = |ptr, len| abi::PackedArgRepr {
        read: ptr,
        scratch: std::ptr::null_mut(),
        len,
        element: 0,
    };
    let ext = u32::try_from(left.len()).expect("small slice");
    let mut out: [u32; 1] = [0xDEAD_BEEF];
    let mut args = [
        read(left.as_ptr().cast(), std::mem::size_of_val(left)),
        read(std::ptr::from_ref(scalar).cast(), std::mem::size_of::<T>()),
        abi::PackedArgRepr {
            read: out.as_ptr().cast(),
            scratch: out.as_mut_ptr().cast(),
            len: 4,
            element: 4,
        },
        read(std::ptr::from_ref(&ext).cast(), 4),
    ];
    let mut status = [99_u32; 3];
    // SAFETY: all descriptors and backing buffers outlive the call; output is disjoint.
    unsafe {
        (kernel.entry())(0, 1, args.as_mut_ptr(), args.len(), status.as_mut_ptr());
    }
    assert_eq!(status[0], abi::STATUS_OK, "status={status:?}");
    (out[0] & 0xFF) != 0
}

fn run_scalar_shape<T>(kernel: &LaneKernelJit, scalar: &T, right: &[T]) -> bool {
    let read = |ptr, len| abi::PackedArgRepr {
        read: ptr,
        scratch: std::ptr::null_mut(),
        len,
        element: 0,
    };
    let ext = u32::try_from(right.len()).expect("small slice");
    let mut out: [u32; 1] = [0xDEAD_BEEF];
    let mut args = [
        read(std::ptr::from_ref(scalar).cast(), std::mem::size_of::<T>()),
        read(right.as_ptr().cast(), std::mem::size_of_val(right)),
        abi::PackedArgRepr {
            read: out.as_ptr().cast(),
            scratch: out.as_mut_ptr().cast(),
            len: 4,
            element: 4,
        },
        read(std::ptr::from_ref(&ext).cast(), 4),
    ];
    let mut status = [99_u32; 3];
    // SAFETY: all descriptors and backing buffers outlive the call; output is disjoint.
    unsafe {
        (kernel.entry())(0, 1, args.as_mut_ptr(), args.len(), status.as_mut_ptr());
    }
    assert_eq!(status[0], abi::STATUS_OK, "status={status:?}");
    (out[0] & 0xFF) != 0
}

#[test]
fn mir_clif_kernel_shaped_compare_executes_f32_f64_i64_u64_nan_empty_and_broadcasts() {
    for op in ALL_OPS {
        // f32 Shapes: strict, equality edge, NaN, empty
        let k_f32_shapes =
            compile_compare_kernel(op, ShapedCompareBroadcast::Shapes, CellCodec::F32);
        for &(left, right) in &[
            (&[1.0f32, 2.0, 3.0][..], &[2.0f32, 3.0, 4.0][..]),
            (&[1.0, 2.0, 3.0], &[2.0, 2.0, 4.0]),
            (&[2.0, 2.0, 2.0], &[2.0, 2.0, 2.0]),
            (&[4.0, 3.0, 2.0], &[3.0, 2.0, 1.0]),
            (&[1.0, f32::NAN, 3.0], &[2.0, 3.0, 4.0]),
            (&[1.0, 2.0, 3.0], &[2.0, 3.0, f32::NAN]),
            (&[], &[]),
        ] {
            let got = run_shapes(&k_f32_shapes, left, right);
            let shape = [left.len()];
            let want = shaped_compare_all(
                op,
                ShapedOperand::Shaped {
                    family: ShapedFamily::Tensor,
                    shape: &shape,
                    values: left,
                },
                ShapedOperand::Shaped {
                    family: ShapedFamily::Tensor,
                    shape: &shape,
                    values: right,
                },
            )
            .expect("ref");
            assert_eq!(
                got, want,
                "kernel f32 Shapes op={op:?} left={left:?} right={right:?}"
            );
        }

        // f64 ShapeScalar & ScalarShape (both broadcast directions, NaN, empty)
        let k_f64_ss =
            compile_compare_kernel(op, ShapedCompareBroadcast::ShapeScalar, CellCodec::F64);
        let k_f64_sc =
            compile_compare_kernel(op, ShapedCompareBroadcast::ScalarShape, CellCodec::F64);
        for &values in &[&[1.0f64, 2.0, 3.0][..], &[1.0, f64::NAN, 3.0], &[]] {
            let shape = [values.len()];
            for scalar in [0.0f64, 1.0, 2.0, 3.0, 4.0, f64::NAN] {
                let got_ss = run_shape_scalar(&k_f64_ss, values, &scalar);
                let want_ss = shaped_compare_all(
                    op,
                    ShapedOperand::Shaped {
                        family: ShapedFamily::Tensor,
                        shape: &shape,
                        values,
                    },
                    ShapedOperand::Scalar(&scalar),
                )
                .expect("ref ss");
                assert_eq!(
                    got_ss, want_ss,
                    "kernel f64 ShapeScalar op={op:?} v={values:?} s={scalar}"
                );

                let got_sc = run_scalar_shape(&k_f64_sc, &scalar, values);
                let want_sc = shaped_compare_all(
                    op,
                    ShapedOperand::Scalar(&scalar),
                    ShapedOperand::Shaped {
                        family: ShapedFamily::Tensor,
                        shape: &shape,
                        values,
                    },
                )
                .expect("ref sc");
                assert_eq!(
                    got_sc, want_sc,
                    "kernel f64 ScalarShape op={op:?} s={scalar} v={values:?}"
                );
            }
        }

        // Signed i64 and unsigned u64 (including values > i64::MAX)
        let k_i64 = compile_compare_kernel(op, ShapedCompareBroadcast::Shapes, CellCodec::I64);
        let a_i64 = [-10_i64, -1, 0, 5];
        let b_i64 = [-5_i64, 0, 1, 10];
        let want_i64 = shaped_compare_all(
            op,
            ShapedOperand::Shaped {
                family: ShapedFamily::Tensor,
                shape: &[4],
                values: &a_i64,
            },
            ShapedOperand::Shaped {
                family: ShapedFamily::Tensor,
                shape: &[4],
                values: &b_i64,
            },
        )
        .expect("ref i64");
        assert_eq!(run_shapes(&k_i64, &a_i64, &b_i64), want_i64);

        let k_u64 = compile_compare_kernel(op, ShapedCompareBroadcast::ShapeScalar, CellCodec::U64);
        let high_u64 = [u64::MAX - 2, u64::MAX - 1, u64::MAX];
        let small_u64 = 1_u64;
        let want_u64 = shaped_compare_all(
            op,
            ShapedOperand::Shaped {
                family: ShapedFamily::Tensor,
                shape: &[3],
                values: &high_u64,
            },
            ShapedOperand::Scalar(&small_u64),
        )
        .expect("ref u64");
        assert_eq!(run_shape_scalar(&k_u64, &high_u64, &small_u64), want_u64);
    }
}

#[test]
fn mir_clif_host_lowers_tensor_vector_and_matrix_shaped_compare_without_mask_symbol() {
    let mut types = TypeTable::new();
    let f64_id = types.primitive(Primitive::Float);
    let f64_ty = MirType::semantic(f64_id);
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let n3 = types.intern_index(IndexExpr::Literal(3));
    let d2 = types.intern_index(IndexExpr::Literal(2));
    let mat_shape = types.intern_index(IndexExpr::Tuple(vec![d2, d2]));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(f64_id, n3));
    let vector_ty = MirType::semantic(types.vector_with_width(f64_id, n3));
    let matrix_ty = MirType::semantic(types.matrix_with_shape(f64_id, mat_shape));
    let span = Span::default();
    let interner = Interner::new();

    for (family, shaped_ty, shape) in [
        (ShapedFamily::Tensor, tensor_ty, n3),
        (ShapedFamily::Vector, vector_ty, n3),
        (ShapedFamily::Matrix, matrix_ty, mat_shape),
    ] {
        for (broadcast, left_ty, right_ty) in [
            (ShapedCompareBroadcast::Shapes, shaped_ty, shaped_ty),
            (ShapedCompareBroadcast::ShapeScalar, shaped_ty, f64_ty),
            (ShapedCompareBroadcast::ScalarShape, f64_ty, shaped_ty),
        ] {
            let func = MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: Vec::new(),
                locals: vec![
                    MirLocal {
                        id: MirLocalId(0),
                        name: None,
                        ty: left_ty,
                        mutable: false,
                        span,
                    },
                    MirLocal {
                        id: MirLocalId(1),
                        name: None,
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
                                    op: ShapedCompareOp::Below,
                                    family,
                                    broadcast,
                                    element: f64_ty,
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
            let program = MirProgram {
                functions: vec![func],
                ..MirProgram::default()
            };
            let mut ctx = MirValidationContext::new(&types);
            ctx.interner = MirInterner::Borrowed(&interner);
            validate_program(&program, &ctx).expect("MIR validates");
            let route = crate::capability::DeviceRoute::default();
            let verdict =
                crate::capability::classify_with_types_and_device(&program, &types, &route);
            assert!(
                verdict.is_capable(),
                "capability check must admit {family:?} {broadcast:?}: {verdict:?}"
            );
            let structs = StructMeta::default();
            let input = ProgramInput {
                structs: &structs,
                program: &program,
                types: &types,
                interner: &interner,
                entry: Some(MirFunctionId(0)),
                tokens: [
                    "true".to_owned(),
                    "false".to_owned(),
                    "none".to_owned(),
                    "()".to_owned(),
                ],
                cli_help: None,
                device: Some(&route),
            };
            let object = lower_program(&input).unwrap_or_else(|e| {
                panic!("host lower failed for {family:?} {broadcast:?}: {e:?}")
            });
            let contains_symbol = |sym: &str| {
                object
                    .windows(sym.len())
                    .any(|window| window == sym.as_bytes())
            };
            // Prove no mask-allocating tensor lift or list construction symbol is called.
            assert!(
                !contains_symbol(host_abi::device::TENSOR_LIFT.name),
                "shaped compare must not call TENSOR_LIFT mask allocation"
            );
            assert!(
                !contains_symbol(host_abi::LIST_WITH_CAPACITY.name),
                "shaped compare must not allocate a mask list"
            );
            if family == ShapedFamily::Matrix {
                assert!(
                    !contains_symbol(host_abi::LIST_LEN.name),
                    "matrix comparison derives cell count from its literal shape"
                );
            }
            if family == ShapedFamily::Tensor {
                assert!(
                    contains_symbol(host_abi::device::TENSOR_SHAPED_COMPARE.name),
                    "tensor shaped compare should dispatch to TENSOR_SHAPED_COMPARE"
                );
            }
        }
    }
}

#[test]
fn mir_clif_kernel_shaped_compare_resolves_unsigned_and_u64_aliases() {
    use radix_types::{DefId, Type};

    let high = [1_u64 << 63, u64::MAX - 1, u64::MAX];
    let low = [0_u64, 1, 2];
    let small_scalar = 1_u64;

    let alias_builders: &[(&str, fn(&mut TypeTable) -> radix_types::TypeId)] = &[
        ("alias(u64)", |types| {
            let base = types.sized_numeric(Primitive::Int, NumericWidth::U64);
            types.intern(Type::Alias(DefId(91_001), base))
        }),
        ("alias(alias(u64))", |types| {
            let base = types.sized_numeric(Primitive::Int, NumericWidth::U64);
            let a1 = types.intern(Type::Alias(DefId(91_002), base));
            types.intern(Type::Alias(DefId(91_003), a1))
        }),
        ("alias(unsigned)", |types| {
            let base = types.primitive(Primitive::Unsigned);
            types.intern(Type::Alias(DefId(91_004), base))
        }),
        ("alias(alias(unsigned))", |types| {
            let base = types.primitive(Primitive::Unsigned);
            let a1 = types.intern(Type::Alias(DefId(91_005), base));
            types.intern(Type::Alias(DefId(91_006), a1))
        }),
    ];

    for &(label, make_elem) in alias_builders {
        for op in ALL_OPS {
            // Shapes: high op low (would invert under signed comparison since high bit is set)
            let k_shapes = compile_compare_kernel_with_elem(
                op,
                ShapedCompareBroadcast::Shapes,
                CellCodec::U64,
                make_elem,
            );
            let want_shapes = shaped_compare_all(
                op,
                ShapedOperand::Shaped {
                    family: ShapedFamily::Tensor,
                    shape: &[3],
                    values: &high,
                },
                ShapedOperand::Shaped {
                    family: ShapedFamily::Tensor,
                    shape: &[3],
                    values: &low,
                },
            )
            .expect("ref shapes");
            assert_eq!(
                run_shapes(&k_shapes, &high, &low),
                want_shapes,
                "{label} Shapes op={op:?}"
            );

            // ShapeScalar: high op 1
            let k_ss = compile_compare_kernel_with_elem(
                op,
                ShapedCompareBroadcast::ShapeScalar,
                CellCodec::U64,
                make_elem,
            );
            let want_ss = shaped_compare_all(
                op,
                ShapedOperand::Shaped {
                    family: ShapedFamily::Tensor,
                    shape: &[3],
                    values: &high,
                },
                ShapedOperand::Scalar(&small_scalar),
            )
            .expect("ref ss");
            assert_eq!(
                run_shape_scalar(&k_ss, &high, &small_scalar),
                want_ss,
                "{label} ShapeScalar op={op:?}"
            );

            // ScalarShape: 1 op high
            let k_sc = compile_compare_kernel_with_elem(
                op,
                ShapedCompareBroadcast::ScalarShape,
                CellCodec::U64,
                make_elem,
            );
            let want_sc = shaped_compare_all(
                op,
                ShapedOperand::Scalar(&small_scalar),
                ShapedOperand::Shaped {
                    family: ShapedFamily::Tensor,
                    shape: &[3],
                    values: &high,
                },
            )
            .expect("ref sc");
            assert_eq!(
                run_scalar_shape(&k_sc, &small_scalar, &high),
                want_sc,
                "{label} ScalarShape op={op:?}"
            );
        }
    }
}
