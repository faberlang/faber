use super::*;

fn fold_f64(op: i32, buckets: i64, terms: &[(i64, f64)]) -> Vec<Option<f64>> {
    let state = faber_grouped_new(op, 1, buckets);
    assert!(!state.is_null());
    for (bucket, value) in terms {
        // SAFETY: `state` is live until the free below.
        assert_eq!(unsafe { faber_grouped_add_f64(state, *bucket, *value) }, OK);
    }
    let results = (0..buckets)
        .map(|bucket| {
            let mut out = 0.0;
            // SAFETY: `state` is live and `out` is a local.
            match unsafe { faber_grouped_result_f64(state, bucket, &raw mut out) } {
                OK => Some(out),
                FAILED => None,
                other => panic!("invalid read: {other}"),
            }
        })
        .collect();
    // SAFETY: freed once.
    unsafe { faber_grouped_free(state) };
    results
}

#[test]
fn a_float_sum_bucket_is_the_exact_sum_rounded_once() {
    // 1e16 + 1 - 1e16 is 0 in left-to-right binary64 but exactly 1.
    let sums = fold_f64(OP_SUM, 3, &[(0, 1.0e16), (0, 1.0), (0, -1.0e16), (2, 0.5)]);
    assert_eq!(sums, [Some(1.0), Some(0.0), Some(0.5)]);
}

#[test]
fn an_extremum_bucket_seeds_with_its_first_term_and_a_number_beats_nan() {
    let max = fold_f64(
        OP_MAX,
        3,
        &[(0, f64::NAN), (0, -2.0), (1, 3.0), (1, f64::NAN), (1, 5.0)],
    );
    assert_eq!(max[0], Some(-2.0));
    assert_eq!(max[1], Some(5.0));
    assert_eq!(max[2], None, "an untouched bucket takes the identity");
    let min = fold_f64(OP_MIN, 1, &[(0, 4.0), (0, -1.5), (0, 2.0)]);
    assert_eq!(min, [Some(-1.5)]);
}

#[test]
fn integer_sums_check_overflow_and_counts_add_one_per_true_term() {
    let state = faber_grouped_new(OP_SUM, 0, 1);
    // SAFETY: `state` is live until the free below.
    unsafe {
        assert_eq!(faber_grouped_add_i64(state, 0, i64::MAX), OK);
        assert_eq!(faber_grouped_add_i64(state, 0, 1), FAILED);
        faber_grouped_free(state);
    }
    let state = faber_grouped_new(OP_COUNT, 0, 2);
    // SAFETY: `state` is live until the free below.
    unsafe {
        for value in [1, 0, 1, 1] {
            assert_eq!(faber_grouped_add_i64(state, 1, value), OK);
        }
        let mut out = 0;
        assert_eq!(faber_grouped_result_i64(state, 1, &raw mut out), OK);
        assert_eq!(out, 3);
        assert_eq!(faber_grouped_result_i64(state, 0, &raw mut out), OK);
        assert_eq!(out, 0);
        assert_eq!(
            faber_grouped_add_i64(state, 2, 1),
            INVALID,
            "a bucket past the end"
        );
        faber_grouped_free(state);
    }
}

#[test]
fn scan_buckets_allocate_only_observed_keys_even_for_a_large_domain() {
    let state = faber_grouped_new(OP_SCAN_SUM, 1, i64::MAX);
    assert!(!state.is_null());
    // SAFETY: the state is live throughout the block; the scalar output is writable.
    unsafe {
        let mut out = -1.0;
        assert_eq!(faber_grouped_result_f64(state, 42, &raw mut out), OK);
        assert_eq!(out, 0.0, "an exclusive prefix starts at zero");
        for value in [1.0e20, 1.0, -1.0e20] {
            assert_eq!(faber_grouped_add_f64(state, 42, value), OK);
        }
        assert_eq!(faber_grouped_result_f64(state, 42, &raw mut out), OK);
        assert_eq!(out, 1.0);
        assert_eq!(faber_grouped_result_f64(state, 43, &raw mut out), OK);
        assert_eq!(out, 0.0, "keys never share an accumulator");
        assert_eq!(faber_grouped_add_f64(state, i64::MAX, 1.0), INVALID);
        assert_eq!(faber_grouped_add_f64(state, -1, 1.0), INVALID);
        let GroupedState::SparseFloatSum { sums, .. } = &*state else {
            panic!("scan uses sparse state");
        };
        assert_eq!(sums.len(), 1);
        faber_grouped_free(state);
    }
}

#[test]
fn faber_grouped_slots_exposes_inline_buffers_and_rejects_null_and_exact_float_sums() {
    let mut values_ptr: *mut u8 = std::ptr::null_mut();
    let mut seen_ptr: *mut u8 = std::ptr::null_mut();
    let mut len: usize = 99;

    // Null state or any null out-pointer returns INVALID.
    // SAFETY: passing null pointers is explicitly handled by returning INVALID.
    unsafe {
        assert_eq!(
            faber_grouped_slots(
                std::ptr::null_mut(),
                &raw mut values_ptr,
                &raw mut seen_ptr,
                &raw mut len,
            ),
            INVALID
        );
    }

    let int_sum = faber_grouped_new(OP_SUM, 0, 3);
    assert!(!int_sum.is_null());
    // SAFETY: `int_sum` is live until freed below.
    unsafe {
        assert_eq!(
            faber_grouped_slots(
                int_sum,
                std::ptr::null_mut(),
                &raw mut seen_ptr,
                &raw mut len,
            ),
            INVALID
        );
        assert_eq!(
            faber_grouped_slots(
                int_sum,
                &raw mut values_ptr,
                std::ptr::null_mut(),
                &raw mut len,
            ),
            INVALID
        );
        assert_eq!(
            faber_grouped_slots(
                int_sum,
                &raw mut values_ptr,
                &raw mut seen_ptr,
                std::ptr::null_mut(),
            ),
            INVALID
        );
        assert_eq!(
            faber_grouped_slots(
                int_sum,
                &raw mut values_ptr,
                &raw mut seen_ptr,
                &raw mut len
            ),
            OK
        );
        assert!(!values_ptr.is_null());
        assert!(seen_ptr.is_null());
        assert_eq!(len, 3);
        values_ptr.cast::<i64>().add(1).write(42);
        let mut out = 0_i64;
        assert_eq!(faber_grouped_result_i64(int_sum, 1, &raw mut out), OK);
        assert_eq!(out, 42);
        faber_grouped_free(int_sum);
    }

    let count = faber_grouped_new(OP_COUNT, 0, 2);
    assert!(!count.is_null());
    // SAFETY: `count` is live until freed below.
    unsafe {
        assert_eq!(
            faber_grouped_slots(count, &raw mut values_ptr, &raw mut seen_ptr, &raw mut len),
            OK
        );
        assert!(!values_ptr.is_null());
        assert!(seen_ptr.is_null());
        assert_eq!(len, 2);
        faber_grouped_free(count);
    }

    for (op, float) in [(OP_MAX, 0), (OP_MIN, 0), (OP_MAX, 1), (OP_MIN, 1)] {
        let state = faber_grouped_new(op, float, 3);
        assert!(!state.is_null());
        // SAFETY: `state` is live until freed below.
        unsafe {
            assert_eq!(
                faber_grouped_slots(state, &raw mut values_ptr, &raw mut seen_ptr, &raw mut len),
                OK
            );
            assert!(!values_ptr.is_null());
            assert!(!seen_ptr.is_null());
            assert_eq!(len, 3);
            assert_eq!(std::slice::from_raw_parts(seen_ptr, len), &[0, 0, 0]);
            faber_grouped_free(state);
        }
    }

    // Zero-bucket inline state succeeds with len == 0.
    let zero_buckets = faber_grouped_new(OP_SUM, 0, 0);
    assert!(!zero_buckets.is_null());
    // SAFETY: `zero_buckets` is live until freed below.
    unsafe {
        assert_eq!(
            faber_grouped_slots(
                zero_buckets,
                &raw mut values_ptr,
                &raw mut seen_ptr,
                &raw mut len,
            ),
            OK
        );
        assert_eq!(len, 0);
        faber_grouped_free(zero_buckets);
    }

    // Exact float sums stay out-of-line and reject slot access.
    for op in [OP_SUM, OP_SCAN_SUM] {
        let float_sum = faber_grouped_new(op, 1, 2);
        assert!(!float_sum.is_null());
        // SAFETY: `float_sum` is live until freed below.
        unsafe {
            assert_eq!(
                faber_grouped_slots(
                    float_sum,
                    &raw mut values_ptr,
                    &raw mut seen_ptr,
                    &raw mut len,
                ),
                INVALID
            );
            faber_grouped_free(float_sum);
        }
    }
}

mod inline_kernel_tests {
    use crate::kernel::abi::{self, PackedArgRepr};
    use crate::kernel::lower::{ChunkInspection, inspect_chunk};
    use crate::kernel::{
        BindingFact, CellCodec, LaneKernelJit, LaneKernelRequest, ParamSeed, compile_lane_kernel,
    };
    use radix_lexer::{Interner, Span};
    use radix_mir::{
        MirBlock, MirBlockId, MirConstant, MirFilumCoordinate, MirFilumForm, MirFilumGroupKey,
        MirFilumGroupOp, MirFilumReduceOp, MirFunction, MirFunctionId, MirInterner, MirIntrinsic,
        MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase,
        MirProgram, MirProjection, MirReduceOp, MirRuntimeCall, MirStatement, MirStatementKind,
        MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValidationContext,
        MirValue, MirValueId, MirValueKind, ValidatedMir,
    };
    use radix_types::{IndexExpr, NumericWidth, Primitive, TypeId, TypeTable};

    #[derive(Clone, Copy)]
    enum SourceKind {
        I64,
        F64,
        Bool,
    }

    struct GroupedFixture {
        types: TypeTable,
        interner: Interner,
        program: MirProgram,
        params: Vec<ParamSeed>,
        bindings: Vec<BindingFact>,
    }

    impl GroupedFixture {
        fn new(
            op: MirReduceOp,
            source_kind: SourceKind,
            source_len: u64,
            buckets: u64,
            identity: Option<MirConstant>,
        ) -> Self {
            let span = Span::default();
            let mut types = TypeTable::new();
            let i64_id = types.sized_numeric(Primitive::Int, NumericWidth::I64);
            let f64_id = types.sized_numeric(Primitive::Float, NumericWidth::F64);
            let bool_id = types.primitive(Primitive::Bool);
            let int_id = types.primitive(Primitive::Int);
            let (source_elem_id, source_codec) = match source_kind {
                SourceKind::I64 => (i64_id, CellCodec::I64),
                SourceKind::F64 => (f64_id, CellCodec::F64),
                SourceKind::Bool => (bool_id, CellCodec::Bool),
            };
            let (result_elem_id, result_codec) = match source_kind {
                SourceKind::F64 => (f64_id, CellCodec::F64),
                SourceKind::I64 | SourceKind::Bool => (i64_id, CellCodec::I64),
            };
            let tensor_ty = |types: &mut TypeTable, elem: TypeId, len: u64| {
                let axis = types.intern_index(IndexExpr::Literal(len));
                let shape = types.intern_index(IndexExpr::Tuple(vec![axis]));
                MirType::semantic(types.tensor_with_shape(elem, shape))
            };
            let source_ty = tensor_ty(&mut types, source_elem_id, source_len);
            let keys_ty = tensor_ty(&mut types, i64_id, source_len);
            let result_ty = tensor_ty(&mut types, result_elem_id, buckets);
            let int_ty = MirType::semantic(int_id);
            let i64_ty = MirType::semantic(i64_id);
            let term_ty = MirType::semantic(source_elem_id);
            let result_elem_ty = MirType::semantic(result_elem_id);

            let key_fn_id = MirFunctionId(1);
            let param = |id, ty, mode| MirParam {
                local: MirLocalId(id),
                name: None,
                ty,
                mode,
                span,
            };
            let local = |id, ty| MirLocal {
                id: MirLocalId(id),
                name: None,
                ty,
                mutable: false,
                span,
            };

            let extent_stmt = MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::TensorExtent {
                            tensor: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            axis: 0,
                        },
                        ty: int_ty,
                        span,
                    },
                },
                span,
            };
            let mut reduce_args = vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Temp(MirTempId(0)),
            ];
            if let Some(identity) = identity {
                reduce_args.push(MirOperand::Constant(identity));
            }
            reduce_args.push(MirOperand::Place(MirPlace::local(MirLocalId(1))));
            reduce_args.push(MirOperand::Constant(MirConstant::Function(key_fn_id)));

            let reduce_stmt = MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ThreadReduce(MirFilumReduceOp {
                            virtual_domain: None,
                            ordered: false,
                            op,
                            form: MirFilumForm::Grid,
                            filum_binder: None,
                            term_binder: MirLocalId(0),
                            term_binder_name: None,
                            coordinates: vec![MirFilumCoordinate {
                                local: MirLocalId(0),
                                name: None,
                            }],
                            lane_width: 256,
                            term_body: Vec::new(),
                            term_captures: None,
                            term_result: MirLocalId(0),
                            term_ty,
                            group: Some(MirFilumGroupOp {
                                dimensions: vec![buckets],
                                result_element_ty: result_elem_ty,
                                keys: vec![MirFilumGroupKey {
                                    captures: 1,
                                    key_ty: i64_ty,
                                }],
                            }),
                        }),
                        args: reduce_args,
                        return_ty: result_ty,
                    },
                },
                span,
            };

            let kernel = MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![
                    param(0, source_ty, MirParamMode::Ref),
                    param(1, keys_ty, MirParamMode::Ref),
                ],
                locals: vec![local(0, source_ty), local(1, keys_ty)],
                temps: vec![
                    MirTemp {
                        id: MirTempId(0),
                        ty: int_ty,
                        span,
                    },
                    MirTemp {
                        id: MirTempId(1),
                        ty: result_ty,
                        span,
                    },
                ],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![extent_stmt, reduce_stmt],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
                        span,
                    },
                    span,
                }],
                return_ty: result_ty,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span,
            };

            // Group key helper: (captured keys tensor, coord 0) -> keys[coord 0].
            let key_read = MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![MirProjection::Index(MirOperand::Place(
                                MirPlace::local(MirLocalId(1)),
                            ))],
                        })),
                        ty: i64_ty,
                        span,
                    },
                },
                span,
            };
            let key_fn = MirFunction {
                id: key_fn_id,
                source: None,
                name: None,
                params: vec![
                    param(0, keys_ty, MirParamMode::Ref),
                    param(1, int_ty, MirParamMode::Owned),
                ],
                locals: vec![local(0, keys_ty), local(1, int_ty)],
                temps: vec![MirTemp {
                    id: MirTempId(0),
                    ty: i64_ty,
                    span,
                }],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![key_read],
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

            Self {
                types,
                interner: Interner::new(),
                program: MirProgram {
                    functions: vec![kernel, key_fn],
                },
                params: vec![
                    ParamSeed::Tensor {
                        local: MirLocalId(0),
                        binding: 0,
                    },
                    ParamSeed::Tensor {
                        local: MirLocalId(1),
                        binding: 1,
                    },
                ],
                bindings: vec![
                    BindingFact::Tensor {
                        codec: source_codec,
                        extent_args: vec![2],
                    },
                    BindingFact::Tensor {
                        codec: CellCodec::I64,
                        extent_args: vec![3],
                    },
                    BindingFact::Scalar {
                        codec: CellCodec::U32,
                    },
                    BindingFact::Scalar {
                        codec: CellCodec::U32,
                    },
                    BindingFact::Output {
                        codec: result_codec,
                    },
                ],
            }
        }

        fn with_request<T>(&self, f: impl FnOnce(&LaneKernelRequest<'_>) -> T) -> T {
            let mut context = MirValidationContext::new(&self.types);
            context.interner = MirInterner::Borrowed(&self.interner);
            let validated = ValidatedMir::new(self.program.clone(), context)
                .unwrap_or_else(|errors| panic!("grouped MIR fixture rejected: {errors:?}"));
            let request = LaneKernelRequest {
                validated: &validated,
                types: &self.types,
                interner: &self.interner,
                function: MirFunctionId(0),
                params: self.params.clone(),
                bindings: self.bindings.clone(),
                recoverable: Vec::new(),
                checked_slots: Vec::new(),
            };
            f(&request)
        }

        fn compile(&self) -> LaneKernelJit {
            self.with_request(|request| {
                compile_lane_kernel(request)
                    .unwrap_or_else(|reason| panic!("grouped lane lowering declined: {reason}"))
            })
        }

        fn inspect(&self) -> ChunkInspection {
            self.with_request(|request| {
                inspect_chunk(request)
                    .unwrap_or_else(|reason| panic!("grouped lane inspection failed: {reason}"))
            })
        }
    }

    fn run_grouped<S, R: Default + Copy>(
        jit: &LaneKernelJit,
        source: &[S],
        keys: &[i64],
        buckets: usize,
        result_codec: CellCodec,
    ) -> ([u32; 3], Vec<R>) {
        assert_eq!(source.len(), keys.len());
        let mut output = vec![R::default(); buckets];
        let extent = u32::try_from(source.len()).expect("fixture extent fits u32");
        let args = [
            PackedArgRepr {
                read: source.as_ptr().cast(),
                scratch: std::ptr::null_mut(),
                len: std::mem::size_of_val(source),
                element: 0,
            },
            PackedArgRepr {
                read: keys.as_ptr().cast(),
                scratch: std::ptr::null_mut(),
                len: std::mem::size_of_val(keys),
                element: 0,
            },
            PackedArgRepr {
                read: (&raw const extent).cast(),
                scratch: std::ptr::null_mut(),
                len: std::mem::size_of::<u32>(),
                element: 0,
            },
            PackedArgRepr {
                read: (&raw const extent).cast(),
                scratch: std::ptr::null_mut(),
                len: std::mem::size_of::<u32>(),
                element: 0,
            },
            PackedArgRepr {
                read: output.as_ptr().cast(),
                scratch: output.as_mut_ptr().cast(),
                len: std::mem::size_of_val(output.as_slice()),
                element: result_codec.width(),
            },
        ];
        let mut status = [u32::MAX; 3];
        // SAFETY: all argument descriptors point to live slices for the duration of the call,
        // and the output scratch and status record are writable.
        unsafe { (jit.entry())(0, 1, args.as_ptr(), args.len(), status.as_mut_ptr()) };
        (status, output)
    }

    #[test]
    fn grouped_inline_ops_drop_add_imports_while_float_sum_keeps_add_f64() {
        let inline_cases = [
            (
                "IntSum",
                MirReduceOp::Sum,
                SourceKind::I64,
                None,
                "sadd_overflow",
            ),
            (
                "Count",
                MirReduceOp::Count,
                SourceKind::I64,
                None,
                "sadd_overflow",
            ),
            (
                "IntMax",
                MirReduceOp::Max,
                SourceKind::I64,
                Some(MirConstant::Int(0)),
                "smax",
            ),
            (
                "IntMin",
                MirReduceOp::Min,
                SourceKind::I64,
                Some(MirConstant::Int(0)),
                "smin",
            ),
            (
                "FloatMax",
                MirReduceOp::Max,
                SourceKind::F64,
                Some(MirConstant::Float(0.0)),
                "fcmp",
            ),
            (
                "FloatMin",
                MirReduceOp::Min,
                SourceKind::F64,
                Some(MirConstant::Float(0.0)),
                "fcmp",
            ),
        ];
        for (label, op, source_kind, identity, expected_ir) in inline_cases {
            let inspection = GroupedFixture::new(op, source_kind, 4, 3, identity).inspect();
            assert!(
                !inspection
                    .imports
                    .iter()
                    .any(|name| name == "faber_grouped_add_i64" || name == "faber_grouped_add_f64"),
                "{label} must not import add helpers, got imports {:?}",
                inspection.imports
            );
            assert!(
                !inspection
                    .calls
                    .iter()
                    .any(|name| name == "faber_grouped_add_i64" || name == "faber_grouped_add_f64"),
                "{label} must not call add helpers, got calls {:?}",
                inspection.calls
            );
            assert!(
                inspection
                    .imports
                    .iter()
                    .any(|name| name == "faber_grouped_slots"),
                "{label} should import faber_grouped_slots, got imports {:?}",
                inspection.imports
            );
            assert!(
                inspection
                    .calls
                    .iter()
                    .any(|name| name == "faber_grouped_slots"),
                "{label} should call faber_grouped_slots, got calls {:?}",
                inspection.calls
            );
            assert!(
                inspection
                    .calls
                    .iter()
                    .any(|name| name == "faber_grouped_free"),
                "{label} must keep faber_grouped_free on exits"
            );
            assert!(
                inspection.ir.contains(expected_ir),
                "{label} lowered IR should contain `{expected_ir}`:\n{}",
                inspection.ir
            );
        }

        let float_sum =
            GroupedFixture::new(MirReduceOp::Sum, SourceKind::F64, 4, 3, None).inspect();
        assert!(
            float_sum
                .imports
                .iter()
                .any(|name| name == "faber_grouped_add_f64"),
            "FloatSum must keep faber_grouped_add_f64 import"
        );
        assert!(
            float_sum
                .calls
                .iter()
                .any(|name| name == "faber_grouped_add_f64"),
            "FloatSum must keep faber_grouped_add_f64 call"
        );
        assert!(
            !float_sum
                .imports
                .iter()
                .any(|name| name == "faber_grouped_slots" || name == "faber_grouped_add_i64"),
            "FloatSum should not import slots or add_i64, got {:?}",
            float_sum.imports
        );
    }

    #[test]
    fn grouped_int_sum_inline_folds_buckets_empty_bucket_and_overflow_fault() {
        let jit = GroupedFixture::new(MirReduceOp::Sum, SourceKind::I64, 4, 3, None).compile();
        let (status, out) =
            run_grouped::<i64, i64>(&jit, &[10, -3, 25, 4], &[0, 2, 0, 2], 3, CellCodec::I64);
        assert_eq!(status[abi::STATUS_KIND], abi::STATUS_OK);
        assert_eq!(out, vec![35, 0, 1]);

        // Signed positive overflow reports fatal arithmetic and frees state.
        let (status, _) =
            run_grouped::<i64, i64>(&jit, &[i64::MAX, 1, 0, 0], &[0, 0, 1, 2], 3, CellCodec::I64);
        assert_eq!(status[abi::STATUS_KIND], abi::STATUS_FATAL);
        assert_eq!(status[abi::STATUS_DETAIL], abi::FATAL_ARITHMETIC);

        // Signed negative overflow reports fatal arithmetic and frees state.
        let (status, _) = run_grouped::<i64, i64>(
            &jit,
            &[i64::MIN, -1, 0, 0],
            &[2, 2, 1, 0],
            3,
            CellCodec::I64,
        );
        assert_eq!(status[abi::STATUS_KIND], abi::STATUS_FATAL);
        assert_eq!(status[abi::STATUS_DETAIL], abi::FATAL_ARITHMETIC);

        // Out-of-range keys (negative or >= bucket count) fault cleanly.
        for bad_key in [-1_i64, 3_i64] {
            let (status, _) = run_grouped::<i64, i64>(
                &jit,
                &[1, 2, 3, 4],
                &[0, bad_key, 1, 2],
                3,
                CellCodec::I64,
            );
            assert_eq!(status[abi::STATUS_KIND], abi::STATUS_FATAL);
            assert_eq!(status[abi::STATUS_DETAIL], abi::FATAL_BOUNDS);
        }
    }

    #[test]
    fn grouped_count_inline_counts_nonzero_terms_and_empty_bucket() {
        let int_jit =
            GroupedFixture::new(MirReduceOp::Count, SourceKind::I64, 6, 3, None).compile();
        let (status, out) = run_grouped::<i64, i64>(
            &int_jit,
            &[0, 1, 0, 5, -2, 0],
            &[0, 0, 2, 2, 0, 2],
            3,
            CellCodec::I64,
        );
        assert_eq!(status[abi::STATUS_KIND], abi::STATUS_OK);
        assert_eq!(out, vec![2, 0, 1]);

        let bool_jit =
            GroupedFixture::new(MirReduceOp::Count, SourceKind::Bool, 4, 3, None).compile();
        let (status, out) =
            run_grouped::<u32, i64>(&bool_jit, &[0, 1, 1, 0], &[0, 0, 2, 2], 3, CellCodec::I64);
        assert_eq!(status[abi::STATUS_KIND], abi::STATUS_OK);
        assert_eq!(out, vec![1, 0, 1]);
    }

    #[test]
    fn grouped_int_extremum_inline_handles_negatives_ties_and_empty_bucket() {
        let max_jit = GroupedFixture::new(
            MirReduceOp::Max,
            SourceKind::I64,
            6,
            3,
            Some(MirConstant::Int(-999)),
        )
        .compile();
        let (status, out) = run_grouped::<i64, i64>(
            &max_jit,
            &[-10, -5, -5, 7, i64::MAX, 7],
            &[0, 0, 0, 2, 2, 2],
            3,
            CellCodec::I64,
        );
        assert_eq!(status[abi::STATUS_KIND], abi::STATUS_OK);
        assert_eq!(out, vec![-5, -999, i64::MAX]);

        let min_jit = GroupedFixture::new(
            MirReduceOp::Min,
            SourceKind::I64,
            6,
            3,
            Some(MirConstant::Int(999)),
        )
        .compile();
        let (status, out) = run_grouped::<i64, i64>(
            &min_jit,
            &[10, 4, 4, -3, i64::MIN, -3],
            &[0, 0, 0, 2, 2, 2],
            3,
            CellCodec::I64,
        );
        assert_eq!(status[abi::STATUS_KIND], abi::STATUS_OK);
        assert_eq!(out, vec![4, 999, i64::MIN]);
    }

    #[test]
    fn grouped_float_extremum_inline_handles_nan_first_nan_later_ties_and_empty_bucket() {
        // Buckets:
        // 0: NaN-first then negative number -> -2.0 (number beats NaN and initial 0.0)
        // 1: number, NaN-later, better number -> 5.0 (max) / -1.5 (min)
        // 2: signed-zero tie [-0.0, +0.0] -> keeps earlier -0.0
        // 3: signed-zero tie [+0.0, -0.0] -> keeps earlier +0.0
        // 4: all NaN -> NaN
        // 5: empty bucket -> coalesce identity
        let max_jit = GroupedFixture::new(
            MirReduceOp::Max,
            SourceKind::F64,
            11,
            6,
            Some(MirConstant::Float(-42.5)),
        )
        .compile();
        let (status, out) = run_grouped::<f64, f64>(
            &max_jit,
            &[
                f64::NAN,
                -2.0,
                3.0,
                f64::NAN,
                5.0,
                -0.0,
                0.0,
                0.0,
                -0.0,
                f64::NAN,
                f64::NAN,
            ],
            &[0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4],
            6,
            CellCodec::F64,
        );
        assert_eq!(status[abi::STATUS_KIND], abi::STATUS_OK);
        assert_eq!(out[0], -2.0);
        assert_eq!(out[1], 5.0);
        assert_eq!(out[2].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(out[3].to_bits(), (0.0_f64).to_bits());
        assert!(out[4].is_nan());
        assert_eq!(out[5], -42.5);

        let min_jit = GroupedFixture::new(
            MirReduceOp::Min,
            SourceKind::F64,
            11,
            6,
            Some(MirConstant::Float(42.5)),
        )
        .compile();
        let (status, out) = run_grouped::<f64, f64>(
            &min_jit,
            &[
                f64::NAN,
                -2.0,
                4.0,
                f64::NAN,
                -1.5,
                -0.0,
                0.0,
                0.0,
                -0.0,
                f64::NAN,
                f64::NAN,
            ],
            &[0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4],
            6,
            CellCodec::F64,
        );
        assert_eq!(status[abi::STATUS_KIND], abi::STATUS_OK);
        assert_eq!(out[0], -2.0);
        assert_eq!(out[1], -1.5);
        assert_eq!(out[2].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(out[3].to_bits(), (0.0_f64).to_bits());
        assert!(out[4].is_nan());
        assert_eq!(out[5], 42.5);
    }

    #[test]
    fn grouped_float_sum_keeps_exact_cancellation_via_helper() {
        let jit = GroupedFixture::new(MirReduceOp::Sum, SourceKind::F64, 4, 3, None).compile();
        let (status, out) = run_grouped::<f64, f64>(
            &jit,
            &[1.0e16, 1.0, -1.0e16, 0.5],
            &[0, 0, 0, 2],
            3,
            CellCodec::F64,
        );
        assert_eq!(status[abi::STATUS_KIND], abi::STATUS_OK);
        assert_eq!(out, vec![1.0, 0.0, 0.5]);
    }
}
